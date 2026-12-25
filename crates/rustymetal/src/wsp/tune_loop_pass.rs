//! One Exact suffix arm. Layer views are lease-local and pass-1 KV snapshots die at pass 2.

use super::discover_pass::run_dsa_step_exact;
use super::edit_bundle::EditModule;
use super::guards::{RouterDriftConfig, check_kl_guard_t0, moe_router_drift_t0};
use super::prelude::PreludeBundle;
use super::prelude_glm5::{
    GlmLoopPreludeCfg, load_glm_loop_dsa, load_glm_loop_ffn, load_linear, load_norm,
};
use super::stream_ring::{LayerLoadPlan, RingLease, StreamRing};
use super::tune_loop_quant::Format;
use crate::glm5::DsaIndexShareCache;
use crate::glm5::loop_core::{Glm5LoopGate, LoopStep, apply_loop_region_gate};
use crate::lora::{LoraLayer, feed_forward_direct};
use crate::nn::{FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::{Array, BinaryOp, Device, Error, MatmulImpl, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

const EXACT: MatmulImpl = MatmulImpl::Exact;
const LOGIT_CHUNK: usize = 32;
const FFN_CHUNK: usize = 8192;

pub(super) type Overlay = BTreeMap<(usize, EditModule), LoraLayer>;

pub(super) struct Pass<'a> {
    pub cfg: &'a GlmLoopPreludeCfg,
    pub prefix: &'a str,
    pub steps: &'a [LoopStep],
    pub plans: &'a [LayerLoadPlan],
    pub prelude: &'a PreludeBundle,
    pub gates: &'a [Glm5LoopGate],
    pub norm: RmsNorm,
    pub head: Linear,
    pub mtp_embed: Option<Array>,
    pub vocab: usize,
    pub device: Device,
    pub spine: Arc<BTreeMap<String, Format>>,
}

type Routes = Vec<Vec<(u16, f32)>>;

pub(super) struct Arm {
    pub trunk: Vec<f32>,
    pub mtp: Vec<f32>,
    pub routes: Routes,
    pub peak_kv_banks: usize,
}

impl Arm {
    pub(super) fn score(
        &self,
        other: &Self,
        vocab: usize,
        max_kl: f64,
        max_js: f64,
    ) -> Result<(f64, f64, bool)> {
        let mut n = 0usize;
        let mut sum = 0.0_f64;
        for (base, cand) in [(&self.trunk, &other.trunk), (&self.mtp, &other.mtp)] {
            if base.len() != cand.len() {
                return Err(Error::Internal("wsp tune-loop: unaligned logits".into()));
            }
            for (a, b) in base.chunks_exact(vocab).zip(cand.chunks_exact(vocab)) {
                sum += check_kl_guard_t0(a, b, max_kl)?.kl;
                n += 1;
            }
        }
        let kl = sum / n as f64;
        let (js, route_passes) = if self.routes.is_empty() && other.routes.is_empty() {
            (0.0, true)
        } else {
            let drift = moe_router_drift_t0(&self.routes, &other.routes)?;
            (
                drift.mean_d_js_nats,
                drift.passes(&RouterDriftConfig {
                    min_jaccard: 0.0,
                    max_tv: 1.0,
                    max_d_js_nats: max_js,
                })?,
            )
        };
        Ok((kl, js, kl.is_finite() && kl <= max_kl && route_passes))
    }
}

fn valid_rows(lens: &[u32], width: usize, shift: u32) -> impl Iterator<Item = usize> + '_ {
    lens.iter().enumerate().flat_map(move |(row, &n)| {
        let start = row * width;
        start..start + n.saturating_sub(shift) as usize
    })
}

fn project(head: &Linear, x: &Array, lens: &[u32], shift: u32, vocab: usize) -> Result<Vec<f32>> {
    let &[b, s, d] = x.shape() else {
        return Err(Error::Internal(
            "wsp tune-loop: expected [B,S,D] for head".into(),
        ));
    };
    let flat = x.try_reshape(&[b * s, d])?;
    let mut result = Vec::new();
    let rows: Vec<_> = valid_rows(lens, s, shift).collect();
    result
        .try_reserve_exact(rows.len().saturating_mul(vocab))
        .map_err(|e| Error::Io(format!("wsp tune-loop: cannot reserve logits: {e}")))?;
    let mut logits = Vec::new();
    for chunk in rows.chunks(LOGIT_CHUNK) {
        let views = chunk
            .iter()
            .map(|&row| flat.try_slice(0, row, row + 1))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<_> = views.iter().collect();
        let h = Array::try_concatenate(&refs, 0)?;
        head.forward_with(&h, EXACT)?.read_f32_into(&mut logits)?;
        result.extend_from_slice(&logits);
    }
    Ok(result)
}

fn routed_ffn(
    ffn: &FeedForward,
    input: &Array,
    down: Option<&LoraLayer>,
    lens: &[u32],
    shift: u32,
    routes: &mut Routes,
) -> Result<Array> {
    let &[b, s, d] = input.shape() else {
        return Err(Error::Internal(
            "wsp tune-loop: expected [B,S,D] for MoE".into(),
        ));
    };
    let FeedForward::Moe(moe) = ffn else {
        return ffn.forward_with(input, EXACT);
    };
    let flat = input.try_reshape(&[b * s, d])?;
    let mut chunks = Vec::new();
    let mut rows = valid_rows(lens, s, shift).peekable();
    for start in (0..b * s).step_by(FFN_CHUNK) {
        let end = (start + FFN_CHUNK).min(b * s);
        let h = flat.try_slice(0, start, end)?;
        let (idx, weights) = moe.route_tokens(&h)?;
        let y = feed_forward_direct(ffn, &h, [None; 3], [None, None, down], EXACT)?;
        crate::eval(&[&y, &idx, &weights])?;
        let experts = idx.to_bits()?;
        let weights = weights.to_vec()?;
        while let Some(row) = rows.next_if(|&row| row < end) {
            let offset = (row - start) * moe.top_k;
            let slice = offset..offset + moe.top_k;
            let selected = experts[slice.clone()]
                .iter()
                .zip(&weights[slice])
                .map(|(&id, &w)| {
                    let id = u16::try_from(id).map_err(|_| {
                        Error::Format("wsp tune-loop: router expert ID exceeds u16".into())
                    })?;
                    Ok((id, w))
                })
                .collect::<Result<Vec<_>>>()?;
            routes.push(selected);
        }
        chunks.push(y);
    }
    let refs: Vec<_> = chunks.iter().collect();
    Array::try_concatenate(&refs, 0)?.try_reshape(&[b, s, d])
}

struct Banks {
    share: DsaIndexShareCache,
    kv: Vec<Option<Array>>,
    topk: Vec<Option<Array>>,
    peak: usize,
}

impl Banks {
    fn new(core: usize) -> Self {
        Self {
            share: DsaIndexShareCache::new(),
            kv: vec![None; core],
            topk: vec![None; core],
            peak: 0,
        }
    }

    fn finish_step(&mut self, step: LoopStep) -> Result<()> {
        let Some(j) = step.core_idx else {
            return Ok(());
        };
        let live = self.kv.iter().flatten().count() + usize::from(step.is_pass2);
        self.peak = self.peak.max(live);
        if step.is_pass2 {
            self.kv[j] = None;
            self.topk[j] = None;
        } else {
            for item in [&self.kv[j], &self.topk[j]].into_iter().flatten() {
                item.eval()?;
            }
        }
        Ok(())
    }
}

impl Pass<'_> {
    pub(super) fn run(&self, ring: &mut StreamRing, overlay: &Overlay) -> Result<Arm> {
        let mut x = self.prelude.x0.clone();
        let lens = self.prelude.seq_lens.to_bits()?;
        let s = self.prelude.meta.seq_len;
        let cfg = self.cfg;
        let (cos, sin) = self.rope(s)?;
        let mut banks = Banks::new(cfg.loop_end - cfg.loop_start);
        let mut routes = Vec::new();
        let mut cycle = None;
        let mut submit = self.plans.iter();
        for p in submit.by_ref().take(2) {
            ring.submit(p.clone())?;
        }
        for &step in self.steps {
            let mut lease = ring.acquire()?;
            lease.set_spine_formats(&self.spine);
            if step.is_cycle_start {
                cycle = Some(x.clone());
            }
            let mut next = self.layer(
                &lease,
                &x,
                &cos,
                &sin,
                Some(step),
                &mut banks,
                overlay,
                &lens,
                &mut routes,
            )?;
            if let Some(c) = step.exit_gate_cycle {
                let entry = cycle
                    .take()
                    .ok_or_else(|| Error::Internal("wsp tune-loop: missing cycle entry".into()))?;
                next = apply_loop_region_gate(
                    &entry,
                    &next,
                    &self.gates[c],
                    cfg.loop_gate_norm_cast_bf16,
                )?;
            }
            next.eval()?;
            banks.finish_step(step)?;
            ring.recycle(lease)?;
            x = next;
            if let Some(p) = submit.next() {
                ring.submit(p.clone())?;
            }
        }
        if banks.kv.iter().any(Option::is_some) {
            return Err(Error::Internal(
                "wsp tune-loop: retained pass-1 KV after suffix".into(),
            ));
        }
        let normed = self.norm.forward(&x)?;
        normed.eval()?;
        let trunk = project(&self.head, &normed, &lens, 0, self.vocab)?;
        let mtp = if let Some(emb) = &self.mtp_embed {
            let mut lease = ring.acquire()?;
            lease.set_spine_formats(&self.spine);
            let result = self.mtp(
                &lease,
                emb,
                &normed,
                &lens,
                overlay,
                &mut banks,
                &mut routes,
            )?;
            ring.recycle(lease)?;
            result
        } else {
            Vec::new()
        };
        Ok(Arm {
            trunk,
            mtp,
            routes,
            peak_kv_banks: banks.peak,
        })
    }

    fn rope(&self, s: usize) -> Result<(Array, Array)> {
        crate::rope::scaled_tables(
            0,
            s,
            self.cfg.mla.qk_rope_head_dim,
            self.cfg.rope_theta,
            &self.cfg.rope_scaling,
            s as u64,
            self.device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        lease: &RingLease,
        x: &Array,
        cos: &Array,
        sin: &Array,
        step: Option<LoopStep>,
        banks: &mut Banks,
        overlay: &Overlay,
        lens: &[u32],
        routes: &mut Routes,
    ) -> Result<Array> {
        let i = lease.layer_idx();
        let lp = format!("{}layers.{i}", self.prefix);
        let cfg = self.cfg;
        let group = step.and_then(|_| cfg.share_groups[i]);
        let full = step.is_some_and(|st| !st.is_pass2 && cfg.indexer_is_full[i]);
        let dsa = load_glm_loop_dsa(lease, &lp, i, cfg, group, full)?;
        let b = x.shape()[0];
        let s = x.shape()[1];
        let h = load_norm(lease, &format!("{lp}.input_layernorm"), cfg.rms_eps)?.forward(x)?;
        let (_, attn) = run_dsa_step_exact(
            &dsa,
            &h,
            cfg,
            cos,
            sin,
            b,
            s,
            step,
            &mut banks.share,
            &mut banks.kv,
            &mut banks.topk,
            self.device,
            overlay.get(&(i, EditModule::AttnOut)),
        )?;
        let res = x.try_binary(&attn, BinaryOp::Add)?;
        let post = load_norm(
            lease,
            &format!("{lp}.post_attention_layernorm"),
            cfg.rms_eps,
        )?
        .forward(&res)?;
        let mlp = if step.is_none() && !lease.contains(&format!("{lp}.mlp.gate.weight")) {
            let g = load_linear(lease, &format!("{lp}.mlp.gate_proj"))?;
            let u = load_linear(lease, &format!("{lp}.mlp.up_proj"))?;
            let down = load_linear(lease, &format!("{lp}.mlp.down_proj"))?;
            FeedForward::Dense(Mlp {
                gate_up: Projections::Separate(vec![g, u]),
                down,
            })
        } else {
            load_glm_loop_ffn(lease, &lp, i, cfg, self.device)?
        };
        let y = routed_ffn(
            &mlp,
            &post,
            overlay.get(&(i, EditModule::SharedExpert)),
            lens,
            u32::from(step.is_none()),
            routes,
        )?;
        let out = res.try_binary(&y, BinaryOp::Add)?;
        // Drop leased FFN/DSA views only after the residual graph is evaluated.
        out.eval()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp(
        &self,
        lease: &RingLease,
        emb: &Array,
        normed: &Array,
        lens: &[u32],
        overlay: &Overlay,
        banks: &mut Banks,
        routes: &mut Routes,
    ) -> Result<Vec<f32>> {
        let lp = format!("{}layers.{}", self.prefix, lease.layer_idx());
        let eps = self.cfg.rms_eps;
        let s = emb.shape()[1];
        let en = load_norm(lease, &format!("{lp}.enorm"), eps)?.forward(emb)?;
        let hn =
            load_norm(lease, &format!("{lp}.hnorm"), eps)?.forward(&normed.try_slice(1, 0, s)?)?;
        let eh = Array::try_concatenate(&[&en, &hn], 2)?;
        let x = load_linear(lease, &format!("{lp}.eh_proj"))?.forward_with(&eh, EXACT)?;
        let (cos, sin) = self.rope(s)?;
        // A shifted MTP sequence has its own causal index domain.
        banks.share.clear();
        let h = self.layer(lease, &x, &cos, &sin, None, banks, overlay, lens, routes)?;
        let hn = format!("{lp}.shared_head.norm");
        let h = if lease.contains(&format!("{hn}.weight")) {
            load_norm(lease, &hn, eps)?.forward(&h)?
        } else {
            self.norm.forward(&h)?
        };
        let hp = format!("{lp}.shared_head.head");
        if lease.contains(&format!("{hp}.weight")) {
            project(&load_linear(lease, &hp)?, &h, lens, 1, self.vocab)
        } else {
            project(&self.head, &h, lens, 1, self.vocab)
        }
    }
}
