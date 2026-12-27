//! Trainable open-extent overlay forward, `0..L_start` prefix-cache split, and Nemotron-H / LFM2
//! activation-checkpointing loop (`approved-spec.md` §§1–2; `docs/FP_CONTRACT_EXTENT.md`).
//!
//! Lives under `nn` (M3) so `extent` (M5) and `checkpoint` (M5) reuse `nn`'s existing architecture
//! dispatch boundary without adding cross-layer M5 -> M4 shortcuts.

use super::extent_gemma4::{
    prepare_gemma4_env, prepare_gemma4_env_for_resume, run_gemma4_layer_with_overlay,
};
use super::extent_qwen4::{forward_qwen4_prefix_until, forward_qwen4_with_overlay};
use super::{FeedForward, Linear, LlamaModel};
use crate::checkpoint;
use crate::moe::{Experts, SplitExperts, combine, route, route_v3};
use crate::nemotron_h::{
    NemotronHExtra, NhMixer, NhUncachedEnv, prepare_uncached_env, run_uncached_block,
};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};
use std::collections::BTreeMap;

pub use super::extent_gemma4::{
    check_gemma4_yoco_boundary, check_gemma4_yoco_prefix_cache, gemma4_yoco_required_donors,
};
pub(crate) use super::extent_qwen4::{for_each_backward_linear_gguf, nh_first_moe_compat};

/// Materialized `0..L_start` prefix-cache outputs (`no_grad`, T2 `Exact`).
#[derive(Clone)]
pub struct PrefixCacheState {
    /// Residual boundary `h_{L_start}`: `[1, T, D]` (LFM2 / Gemma 4) or `[1, T, hc, D]` (Qwen4).
    pub h: Array,
    /// Cached Gemma 4 YOCO donor `(donor_slot, K_d [1, hkv, T, hd], V_d [1, hkv, T, hd])` (`<= 2`).
    pub yoco_donors: Vec<(usize, Array, Array)>,
    /// Cached Gemma 4 PLE slice `ple_all[:, :, L_start..N, :]` (`[1, T, N - L_start, ple_dim]`).
    pub ple_slice: Option<Array>,
}

/// Borrowed prefix-cache resume state passed into [`forward_with_extent_overlay_prefix`].
#[derive(Clone, Copy)]
pub struct PrefixResumeState<'a> {
    pub h: &'a Array,
    pub l_start: usize,
    pub yoco_donors: &'a [(usize, Array, Array)],
    pub ple_slice: Option<&'a Array>,
}

/// Whether reverse-mode gradient tracing is currently active (forwarded through `checkpoint`).
pub(crate) fn is_grad_tracing() -> bool {
    checkpoint::is_tracing()
}

/// Open trainable parameters for one target MoE layer `layer`.
#[derive(Clone)]
pub struct OpenLayerParams {
    pub layer: usize,
    pub delta_e: usize,
    /// `F32 [ΔE, D]` trainable leaf.
    pub router_w: Array,
    /// `F32 [ΔE]` trainable leaf.
    pub router_b: Array,
    /// Gemma 4 `F32 [ΔE]` trainable leaf (`None` on LFM2).
    pub down_exps_scale: Option<Array>,
    /// LFM2 `F32 [ΔE]` off-tape bias (excluded from AdamW; `None` on Gemma 4).
    pub exp_probs_b: Option<Array>,
    /// `BF16 [ΔE, I, D]` trainable leaf.
    pub gate: Array,
    /// `BF16 [ΔE, I, D]` trainable leaf.
    pub up: Array,
    /// `BF16 [ΔE, D, I]` trainable leaf.
    pub down: Array,
}

impl OpenLayerParams {
    /// Push all AdamW-trainable leaves of this layer in canonical order
    /// (`router_w`, `router_b`, optional `down_exps_scale`, `gate`, `up`, `down`).
    /// Note: `exp_probs_b` is strictly off-tape and excluded from AdamW!
    pub fn push_trainable_leaves(&self, out: &mut Vec<Array>) {
        out.push(self.router_w.clone());
        out.push(self.router_b.clone());
        if let Some(ref sc) = self.down_exps_scale {
            out.push(sc.clone());
        }
        out.push(self.gate.clone());
        out.push(self.up.clone());
        out.push(self.down.clone());
    }
}

/// Captured per-layer routing tensors from one forward pass (for `L_margin`, `L_router`,
/// `exp_probs_b` update, step-0 check, and T0 `moe_router_drift_t0`).
#[derive(Clone)]
pub struct LayerRouteCapture {
    pub layer: usize,
    pub e_core: usize,
    pub top_k: usize,
    /// Raw pre-`top-k` `F32 [T, E_tot]` router logits.
    pub raw_logits_f32: Array,
    /// Selected expert IDs `U32 [T, top_k]`.
    pub idx: Array,
    /// Pre-round combine weights `F32 [T, top_k]`.
    pub weights_f32: Array,
}

/// Captured per-layer expert inputs for local staging-only `imatrix` (`extent seal --imatrix`).
#[derive(Clone)]
pub struct LayerImatrixTap {
    pub layer: usize,
    pub e_core: usize,
    pub delta_e: usize,
    pub idx: Array,
    /// Pre-gate/up activation `[T, top_k, D]`.
    pub h_in: Array,
    /// Post-activation (pre-down) activation `[T, top_k, I]`.
    pub act_in: Array,
}

fn collect_split_leaves(ex: &Experts, out: &mut Vec<Array>) {
    if let Experts::Split(s) = ex {
        s.collect_dense_extra_leaves(out);
    }
}

impl LlamaModel {
    /// Collect trainable open-extent Bucket B dense leaves inside layers `[lo, hi)`.
    pub(crate) fn extent_chunk_leaves(&self, lo: usize, hi: usize) -> Vec<Array> {
        let mut out = Vec::new();
        if let Some(g4) = self.gemma4.as_deref() {
            for gl in g4.layers.get(lo..hi.min(g4.layers.len())).unwrap_or(&[]) {
                if let Some(m) = &gl.moe {
                    collect_split_leaves(&m.gate_exps, &mut out);
                    collect_split_leaves(&m.up_exps, &mut out);
                    collect_split_leaves(&m.down_exps, &mut out);
                }
            }
            return out;
        }
        if let Some(nh) = self.nemotron_h.as_deref() {
            for blk in nh.layers.get(lo..hi.min(nh.layers.len())).unwrap_or(&[]) {
                match &blk.mixer {
                    NhMixer::Ffn(FeedForward::Moe(m)) => {
                        collect_split_leaves(&m.gate, &mut out);
                        collect_split_leaves(&m.up, &mut out);
                        collect_split_leaves(&m.down, &mut out);
                    }
                    NhMixer::Moe(m) => {
                        collect_split_leaves(&m.up, &mut out);
                        collect_split_leaves(&m.down, &mut out);
                    }
                    _ => {}
                }
            }
            return out;
        }
        for blk in self.layers.get(lo..hi.min(self.layers.len())).unwrap_or(&[]) {
            if let FeedForward::Moe(m) = &blk.mlp {
                collect_split_leaves(&m.gate, &mut out);
                collect_split_leaves(&m.up, &mut out);
                collect_split_leaves(&m.down, &mut out);
            }
        }
        out
    }

    pub(crate) fn has_extent_trainable_leaves(&self) -> bool {
        let n = if let Some(g4) = self.gemma4.as_deref() {
            g4.layers.len()
        } else if let Some(nh) = self.nemotron_h.as_deref() {
            nh.layers.len()
        } else {
            self.layers.len()
        };
        !self.extent_chunk_leaves(0, n).is_empty()
    }

    pub(crate) fn has_offloaded_nh_experts(&self) -> bool {
        self.nemotron_h.as_deref().is_some_and(|nh| {
            nh.layers.iter().any(|b| match &b.mixer {
                NhMixer::Ffn(FeedForward::Moe(m)) => {
                    matches!(m.gate, Experts::Offloaded(_))
                        || matches!(m.up, Experts::Offloaded(_))
                        || matches!(m.down, Experts::Offloaded(_))
                }
                NhMixer::Moe(m) => {
                    matches!(m.up, Experts::Offloaded(_)) || matches!(m.down, Experts::Offloaded(_))
                }
                _ => false,
            })
        })
    }

    /// Toggle proactive cold-extent prefetch elision on any offloaded MoE store attached to `self`.
    pub(crate) fn set_moe_exclude_extent_prefetch(&self, exclude: bool) {
        let apply = |ex: &Experts| {
            if let Experts::Offloaded(h) = ex {
                h.store.set_exclude_extent_prefetch(exclude);
            }
        };
        for blk in &self.layers {
            if let FeedForward::Moe(m) = &blk.mlp {
                apply(&m.down);
            }
        }
        if let Some(g4) = self.gemma4.as_deref() {
            for gl in &g4.layers {
                if let Some(m) = &gl.moe {
                    apply(&m.down_exps);
                }
            }
        }
        if let Some(nh) = self.nemotron_h.as_deref() {
            for blk in &nh.layers {
                match &blk.mixer {
                    NhMixer::Ffn(FeedForward::Moe(m)) => apply(&m.down),
                    NhMixer::Moe(m) => apply(&m.down),
                    _ => {}
                }
            }
        }
    }
}

/// Uncached Nemotron-H / LFM2 decoder loop with per-`N`-block activation checkpointing
/// (`docs/FP_CONTRACT_EXTENT.md`).
pub(crate) fn hidden_nemotron_h(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    tokens: &[u32],
    b: usize,
) -> Result<Array> {
    model.check_replay_supported()?;
    let (mut x, env) = prepare_uncached_env(model, nh, tokens, b)?;
    let n = nh.layers.len();
    let step = if nh.config.lfm2.is_some() {
        model.checkpoint_every.max(1).saturating_mul(2)
    } else {
        model.checkpoint_every.max(1)
    };
    let mut lo = 0;
    while lo < n {
        let hi = (lo + step).min(n);
        let x_in = x;
        let mut xc = x_in.clone();
        for i in lo..hi {
            xc = run_uncached_block(model, nh, &env, &xc, i)?;
        }
        let env_c = env.clone();
        checkpoint::register_chunk(model, lo, hi, &x_in, &xc, move |snap, xin| {
            let nhc = snap
                .nemotron_h
                .as_deref()
                .ok_or_else(|| Error::Internal("checkpoint replay lost Nemotron-H / LFM2 extra".into()))?;
            let mut y = xin.clone();
            for i in lo..hi {
                y = run_uncached_block(snap, nhc, &env_c, &y, i)?;
            }
            Ok(y)
        })?;
        x = xc;
        lo = hi;
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}

pub(super) fn split_router_logits_f32(
    router_core: &Linear,
    r_in: &Array,
    open: Option<&OpenLayerParams>,
) -> Result<Array> {
    let z_core = crate::moe::split::router_forward_with(router_core, r_in, MatmulImpl::Exact)?
        .try_astype(Dtype::F32)?;
    let Some(op) = open else {
        return Ok(z_core);
    };
    let r_f32 = if r_in.dtype() == Dtype::F32 {
        r_in.clone()
    } else {
        r_in.try_astype(Dtype::F32)?
    };
    let z_ext = r_f32
        .try_matmul(&op.router_w.try_t()?)?
        .try_binary(&op.router_b, BinaryOp::Add)?;
    Array::try_concatenate(&[&z_core, &z_ext], -1)
}

/// Run `0..l_start` prefix layers (`no_grad`, `ExecMode::Exact`) returning `h_{L_start}` plus any
/// cached Gemma 4 YOCO donor `(K_d, V_d)` pairs (`<= 2`) and `ple_all[:, :, L_start..N, :]`.
pub fn forward_prefix_state_until(
    model: &LlamaModel,
    tokens: &[u32],
    l_start: usize,
) -> Result<PrefixCacheState> {
    if model.exec_mode != crate::ExecMode::Exact || model.matmul_impl != MatmulImpl::Exact {
        return Err(Error::InvalidArgument(
            "extent step requires ExecMode::Exact (T2)".into(),
        ));
    }
    if let Some(nh) = model.nemotron_h.as_deref() {
        let (mut x, env) = prepare_uncached_env(model, nh, tokens, 1)?;
        let end_blk = if nh.config.lfm2.is_some() {
            l_start.checked_mul(2).unwrap_or(nh.layers.len()).min(nh.layers.len())
        } else {
            l_start.min(nh.layers.len())
        };
        for i in 0..end_blk {
            x = run_uncached_block(model, nh, &env, &x, i)?;
        }
        return Ok(PrefixCacheState { h: x, yoco_donors: Vec::new(), ple_slice: None });
    }
    if let Some(g4) = model.gemma4.as_deref() {
        let required_donors = gemma4_yoco_required_donors(model, l_start)?;
        let (mut x, env) = prepare_gemma4_env(model, g4, tokens)?;
        let n = model.layers.len();
        let end = l_start.min(n);
        let mut kv_buf = vec![None; g4.topology.cache_layers];
        for i in 0..end {
            x = run_gemma4_layer_with_overlay(model, g4, &env, &x, i, &mut kv_buf, None, None, None)?;
        }
        let mut yoco_donors = Vec::with_capacity(required_donors.len());
        for d in required_donors {
            let (k, v) = kv_buf.get(d).and_then(Option::as_ref).ok_or_else(|| {
                Error::Internal(format!("Gemma 4 prefix cache missing donor KV {d}"))
            })?;
            yoco_donors.push((d, k.try_contiguous()?, v.try_contiguous()?));
        }
        let ple_slice = match &env.ple_all {
            Some(pa) if end < n => Some(pa.try_slice(2, end, n)?.try_contiguous()?),
            _ => None,
        };
        return Ok(PrefixCacheState { h: x, yoco_donors, ple_slice });
    }
    if let Some(q4) = model.qwen4.as_deref() {
        let h = forward_qwen4_prefix_until(model, q4, tokens, l_start)?;
        return Ok(PrefixCacheState { h, yoco_donors: Vec::new(), ple_slice: None });
    }
    Err(Error::Unsupported(format!(
        "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
        model.arch_id().canonical_label()
    )))
}

/// Run `0..l_start` prefix layers (`no_grad`, `ExecMode::Exact`) returning `h_{L_start}`.
pub fn forward_prefix_until(model: &LlamaModel, tokens: &[u32], l_start: usize) -> Result<Array> {
    Ok(forward_prefix_state_until(model, tokens, l_start)?.h)
}

#[allow(clippy::too_many_arguments)]
fn run_lfm2_block_with_overlay(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    env: &NhUncachedEnv,
    x: &Array,
    blk_idx: usize,
    open: Option<&OpenLayerParams>,
    mut captures: Option<&mut Vec<LayerRouteCapture>>,
    imatrix_taps: Option<&mut Vec<LayerImatrixTap>>,
) -> Result<Array> {
    let blk = &nh.layers[blk_idx];
    let NhMixer::Ffn(FeedForward::Moe(m)) = &blk.mixer else {
        return run_uncached_block(model, nh, env, x, blk_idx);
    };
    let layer = if nh.config.lfm2.is_some() { blk_idx / 2 } else { blk_idx };
    let (t, d, dev) = (env.t, model.config.hidden_size, model.device);
    let h = blk.norm.forward(x)?;
    let h2 = h.try_reshape(&[t, d])?;
    let dt = h2.dtype();
    let e_core = m.router.out_features();
    let logits_f32 = split_router_logits_f32(&m.router, &h2, open)?;
    let epb_concat = match (&m.exp_probs_b, open.and_then(|o| o.exp_probs_b.as_ref())) {
        (Some(cb), Some(eb)) => Some(Array::try_concatenate(&[cb, eb], 0)?),
        (Some(cb), None) => Some(cb.clone()),
        (None, Some(eb)) => {
            let zc = Array::scalar(0.0, dev)?.try_broadcast_to(&[e_core])?;
            Some(Array::try_concatenate(&[&zc, eb], 0)?)
        }
        (None, None) => None,
    };
    let (idx, w_f32) = if m.v3_routing.is_active() || epb_concat.is_some() {
        route_v3(&logits_f32, m.top_k, m.norm_topk_prob, &m.v3_routing, epb_concat.as_ref(), Dtype::F32)?
    } else {
        route(&logits_f32, m.top_k, m.norm_topk_prob, Dtype::F32)?
    };
    let w_dt = if dt == Dtype::F32 { w_f32.clone() } else { w_f32.try_astype(dt)? };
    if let Some(ref mut caps) = captures {
        caps.push(LayerRouteCapture {
            layer,
            e_core,
            top_k: m.top_k,
            raw_logits_f32: logits_f32,
            idx: idx.clone(),
            weights_f32: w_f32,
        });
    }
    let hb = h2.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, m.top_k, d])?;
    let (gate_ex, up_ex, down_ex) = if let Some(op) = open {
        (
            Experts::Split(SplitExperts::new(m.gate.clone(), Experts::Dense { w: op.gate.clone() }, dev)?),
            Experts::Split(SplitExperts::new(m.up.clone(), Experts::Dense { w: op.up.clone() }, dev)?),
            Experts::Split(SplitExperts::new(m.down.clone(), Experts::Dense { w: op.down.clone() }, dev)?),
        )
    } else {
        (m.gate.clone(), m.up.clone(), m.down.clone())
    };
    let act = Array::try_swiglu(
        &gate_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?,
        &up_ex.forward_with(&hb, &idx, MatmulImpl::Exact)?,
    )?;
    if let (Some(taps), Some(op)) = (imatrix_taps, open) {
        taps.push(LayerImatrixTap {
            layer,
            e_core,
            delta_e: op.delta_e,
            idx: idx.clone(),
            h_in: hb.clone(),
            act_in: act.clone(),
        });
    }
    let y = down_ex.forward_with(&act, &idx, MatmulImpl::Exact)?;
    let mut routed = combine(&w_dt, &y)?;
    if let Some(sh) = &m.shared {
        let mut sh_out = sh.mlp.forward_with(&h2, MatmulImpl::Exact)?;
        if let Some(g) = &sh.gate {
            let gv = g.forward_with(&h2, MatmulImpl::Exact)?;
            let sig = crate::moe::sigmoid(&gv.try_astype(Dtype::F32)?, dt)?;
            sh_out = sig.try_binary(&sh_out, BinaryOp::Mul)?;
        }
        routed = routed.try_binary(&sh_out, BinaryOp::Add)?;
    }
    let out = routed.try_reshape(&[1, t, d])?;
    x.try_binary(&out.try_astype(env.dt)?, BinaryOp::Add)
}

/// Run layers `l_start..N` from `h_start` (or full `0..N` from `tokens` when `h_start` is `None`)
/// with optional open-extent overlay, optional checkpointing, and optional route / imatrix taps.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_extent_overlay(
    model: &LlamaModel,
    tokens: &[u32],
    h_start: Option<(&Array, usize)>,
    overlay: &BTreeMap<usize, OpenLayerParams>,
    capture_layers: &[usize],
    collect_imatrix: bool,
) -> Result<(Array, Vec<LayerRouteCapture>, Vec<LayerImatrixTap>)> {
    let resume = h_start.map(|(h, l_start)| PrefixResumeState {
        h,
        l_start,
        yoco_donors: &[],
        ple_slice: None,
    });
    forward_with_extent_overlay_prefix(
        model,
        tokens,
        resume.as_ref(),
        overlay,
        capture_layers,
        collect_imatrix,
    )
}

/// Run layers `l_start..N` from [`PrefixResumeState`] (including Gemma 4 YOCO donor `(K_d, V_d)`
/// with `ple_all[:, :, L_start..N, :]` and Qwen4 `hc = 4` `[1, T, 4, D]`), or full `0..N` when
/// `resume` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_extent_overlay_prefix(
    model: &LlamaModel,
    tokens: &[u32],
    resume: Option<&PrefixResumeState<'_>>,
    overlay: &BTreeMap<usize, OpenLayerParams>,
    capture_layers: &[usize],
    collect_imatrix: bool,
) -> Result<(Array, Vec<LayerRouteCapture>, Vec<LayerImatrixTap>)> {
    let h_start = resume.map(|r| (r.h, r.l_start));
    let mut captures = Vec::new();
    let mut taps = Vec::new();
    let t = tokens.len();
    let d = model.config.hidden_size;
    let want_cap = |l: usize| capture_layers.contains(&l);

    if let Some(q4) = model.qwen4.as_deref() {
        return forward_qwen4_with_overlay(
            model, q4, tokens, resume, overlay, capture_layers, collect_imatrix,
        );
    }

    if let Some(nh) = model.nemotron_h.as_deref() {
        let (x0, env) = match h_start {
            Some((h, _)) => {
                let (_, mut e) = prepare_uncached_env(model, nh, tokens, 1)?;
                e.dt = h.dtype();
                (h.clone(), e)
            }
            None => prepare_uncached_env(model, nh, tokens, 1)?,
        };
        let mut start_blk = match h_start {
            Some((_, ls)) => if nh.config.lfm2.is_some() { ls * 2 } else { ls },
            None => 0,
        };
        let n_blk = nh.layers.len();
        let mut x = x0;
        // Run frozen prefix blocks `0..first_open_blk` under `without_tracing` so `--no-prefix-cache`
        // matches `forward_prefix_until` at 0-ULP and skips dead autograd graph nodes.
        if h_start.is_none()
            && checkpoint::is_tracing()
            && let Some(&first_open_l) = overlay.keys().next()
            && !capture_layers.iter().any(|&l| l < first_open_l)
        {
            let first_open_blk = if nh.config.lfm2.is_some() { first_open_l * 2 } else { first_open_l }.min(n_blk);
            if start_blk < first_open_blk {
                x = checkpoint::without_tracing(|| -> Result<Array> {
                    let mut y = x;
                    for bi in start_blk..first_open_blk {
                        y = run_uncached_block(model, nh, &env, &y, bi)?;
                    }
                    Ok(y)
                })?;
                x = checkpoint::stop_grad(&x)?;
                start_blk = first_open_blk;
            }
        }
        let ck = model.checkpoint_every > 0 && checkpoint::is_tracing() && !collect_imatrix;
        if ck {
            let step = if nh.config.lfm2.is_some() { model.checkpoint_every * 2 } else { model.checkpoint_every };
            let mut lo = start_blk;
            while lo < n_blk {
                let hi = (lo + step).min(n_blk);
                let x_in = x;
                let mut xc = x_in.clone();
                let mut chunk_leaves = Vec::new();
                let mut chunk_ov = BTreeMap::new();
                let mut chunk_caps = Vec::new();
                let mut chunk_cap_blocks = Vec::new();
                for bi in lo..hi {
                    let l = if nh.config.lfm2.is_some() { bi / 2 } else { bi };
                    let is_ffn = nh.config.lfm2.is_none() || bi % 2 == 1;
                    let op = if is_ffn { overlay.get(&l) } else { None };
                    if let Some(o) = op {
                        o.push_trainable_leaves(&mut chunk_leaves);
                        chunk_ov.insert(bi, o.clone());
                    }
                    let cap_this = is_ffn && want_cap(l);
                    if cap_this {
                        chunk_cap_blocks.push(bi);
                    }
                    let cap_opt = cap_this.then_some(&mut chunk_caps);
                    xc = run_lfm2_block_with_overlay(model, nh, &env, &xc, bi, op, cap_opt, None)?;
                }
                let mut chunk_outs = Vec::with_capacity(1 + chunk_caps.len() * 2);
                chunk_outs.push(xc.clone());
                for c in &chunk_caps {
                    chunk_outs.push(c.raw_logits_f32.clone());
                    chunk_outs.push(c.weights_f32.clone());
                }
                captures.extend(chunk_caps);
                let env_c = env.clone();
                checkpoint::register_chunk_multi_with_leaves(
                    model,
                    lo,
                    hi,
                    chunk_leaves,
                    &x_in,
                    &chunk_outs,
                    move |snap, xin| {
                        let nhc = snap.nemotron_h.as_deref().ok_or_else(|| Error::Internal("lost nh".into()))?;
                        let mut y = xin.clone();
                        let mut rcaps = Vec::new();
                        for bi in lo..hi {
                            let cap_opt = chunk_cap_blocks.contains(&bi).then_some(&mut rcaps);
                            y = run_lfm2_block_with_overlay(snap, nhc, &env_c, &y, bi, chunk_ov.get(&bi), cap_opt, None)?;
                        }
                        let mut outs = Vec::with_capacity(1 + rcaps.len() * 2);
                        outs.push(y);
                        for c in rcaps {
                            outs.push(c.raw_logits_f32);
                            outs.push(c.weights_f32);
                        }
                        Ok(outs)
                    },
                )?;
                x = xc;
                lo = hi;
            }
        } else {
            for bi in start_blk..n_blk {
                let l = if nh.config.lfm2.is_some() { bi / 2 } else { bi };
                let is_ffn = nh.config.lfm2.is_none() || bi % 2 == 1;
                let op = if is_ffn { overlay.get(&l) } else { None };
                let cap_opt = (is_ffn && want_cap(l)).then_some(&mut captures);
                let tap_opt = (is_ffn && collect_imatrix && op.is_some()).then_some(&mut taps);
                x = run_lfm2_block_with_overlay(model, nh, &env, &x, bi, op, cap_opt, tap_opt)?;
            }
        }
        return Ok((x.try_reshape(&[t, d])?, captures, taps));
    }

    if let Some(g4) = model.gemma4.as_deref() {
        let mut kv_buf = vec![None; g4.topology.cache_layers];
        let (x0, env) = match resume {
            Some(r) => {
                let req_donors = gemma4_yoco_required_donors(model, r.l_start)?;
                for &(slot, ref k, ref v) in r.yoco_donors {
                    if let Some(entry) = kv_buf.get_mut(slot) {
                        *entry = Some((k.clone(), v.clone()));
                    }
                }
                for d in req_donors {
                    if kv_buf.get(d).and_then(Option::as_ref).is_none() {
                        check_gemma4_yoco_boundary(model, r.l_start, false)?;
                    }
                }
                let e = prepare_gemma4_env_for_resume(model, g4, tokens, r.h.dtype(), r.l_start, r.ple_slice)?;
                (r.h.clone(), e)
            }
            None => prepare_gemma4_env(model, g4, tokens)?,
        };
        let mut start_l = resume.map_or(0, |r| r.l_start);
        let n = model.layers.len();
        let mut x = x0;
        if resume.is_none()
            && checkpoint::is_tracing()
            && g4.config.num_kv_shared_layers == 0
            && g4.config.hidden_size_per_layer_input == 0
            && let Some(&first_open_l) = overlay.keys().next()
            && !capture_layers.iter().any(|&l| l < first_open_l)
            && start_l < first_open_l
        {
            let mut pref_kv = vec![None; g4.topology.cache_layers];
            x = checkpoint::without_tracing(|| -> Result<Array> {
                let mut y = x;
                for i in start_l..first_open_l.min(n) {
                    y = run_gemma4_layer_with_overlay(model, g4, &env, &y, i, &mut pref_kv, None, None, None)?;
                }
                Ok(y)
            })?;
            x = checkpoint::stop_grad(&x)?;
            start_l = first_open_l.min(n);
        }
        let has_live_yoco_split = g4.config.num_kv_shared_layers > 0
            && (start_l..n).any(|l| {
                l >= g4.topology.cache_layers && g4.topology.kv_slot[l] >= start_l
            });
        let ck = model.checkpoint_every > 0
            && checkpoint::is_tracing()
            && !has_live_yoco_split
            && !collect_imatrix;
        if ck {
            let mut lo = start_l;
            while lo < n {
                let hi = (lo + model.checkpoint_every).min(n);
                let x_in = x;
                let mut xc = x_in.clone();
                let mut chunk_leaves = Vec::new();
                let mut chunk_ov = BTreeMap::new();
                let mut chunk_caps = Vec::new();
                let mut chunk_cap_layers = Vec::new();
                let kv_init = kv_buf.clone();
                for i in lo..hi {
                    let op = overlay.get(&i);
                    if let Some(o) = op {
                        o.push_trainable_leaves(&mut chunk_leaves);
                        chunk_ov.insert(i, o.clone());
                    }
                    let cap_this = want_cap(i);
                    if cap_this {
                        chunk_cap_layers.push(i);
                    }
                    let cap_opt = cap_this.then_some(&mut chunk_caps);
                    xc = run_gemma4_layer_with_overlay(model, g4, &env, &xc, i, &mut kv_buf, op, cap_opt, None)?;
                }
                let mut chunk_outs = Vec::with_capacity(1 + chunk_caps.len() * 2);
                chunk_outs.push(xc.clone());
                for c in &chunk_caps {
                    chunk_outs.push(c.raw_logits_f32.clone());
                    chunk_outs.push(c.weights_f32.clone());
                }
                captures.extend(chunk_caps);
                let env_c = env.clone();
                checkpoint::register_chunk_multi_with_leaves(
                    model,
                    lo,
                    hi,
                    chunk_leaves,
                    &x_in,
                    &chunk_outs,
                    move |snap, xin| {
                        let g4c = snap.gemma4.as_deref().ok_or_else(|| Error::Internal("lost g4".into()))?;
                        let mut y = xin.clone();
                        let mut dk = kv_init.clone();
                        let mut rcaps = Vec::new();
                        for i in lo..hi {
                            let cap_opt = chunk_cap_layers.contains(&i).then_some(&mut rcaps);
                            y = run_gemma4_layer_with_overlay(snap, g4c, &env_c, &y, i, &mut dk, chunk_ov.get(&i), cap_opt, None)?;
                        }
                        let mut outs = Vec::with_capacity(1 + rcaps.len() * 2);
                        outs.push(y);
                        for c in rcaps {
                            outs.push(c.raw_logits_f32);
                            outs.push(c.weights_f32);
                        }
                        Ok(outs)
                    },
                )?;
                x = xc;
                lo = hi;
            }
        } else {
            for i in start_l..n {
                let op = overlay.get(&i);
                let cap_opt = want_cap(i).then_some(&mut captures);
                let tap_opt = (collect_imatrix && op.is_some()).then_some(&mut taps);
                x = run_gemma4_layer_with_overlay(model, g4, &env, &x, i, &mut kv_buf, op, cap_opt, tap_opt)?;
            }
        }
        return Ok((x.try_reshape(&[t, d])?, captures, taps));
    }

    Err(Error::Unsupported(format!(
        "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
        model.arch_id().canonical_label()
    )))
}
