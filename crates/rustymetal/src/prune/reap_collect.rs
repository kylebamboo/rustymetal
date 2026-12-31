//! Exact-tier (`ExecMode::Exact`) read-only MoE activation tapping and T0 host `f64`
//! `rustymetal.reap/1` accumulator (`docs/FP_CONTRACT_PRUNE.md` §§2–3).

use super::reap::{
    REAP_SCHEMA, ReapArtifact, ReapBlock, ReapCriterionMeta, ReapModelMeta, TokenWeight,
    check_gguf_trailing_blocks, precheck_gguf_unloaded_mtp,
};
use super::safetensors_stream::write_atomic_bytes;
use crate::gguf::keys::{SEP_ID_ALIAS, SEP_ID_LEGACY};
use crate::gguf::{Gguf, GgufLoadOptions, Value};
use crate::gguf_write::{check_interrupt, check_output};
use crate::json::{self, Json};
use crate::moe::{SparseMoe, V3RoutingConfig, route, route_v3};
use crate::nemotron_h::{NhKind, NhMixer, NhMoe};
use crate::nn::{FeedForward, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Dtype, Error, ExecMode, MatmulImpl, Result};
use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Relaxed atomic counter so normal inference pays a single predicted-false load with zero overhead.
static REAP_ACTIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn is_active() -> bool {
    REAP_ACTIVE_COUNT.load(Ordering::Relaxed) != 0 && SESSION.with(|c| c.borrow().is_some())
}

/// Options for [`collect_reap_model`] and [`collect_reap_path`].
#[derive(Clone, Debug)]
pub struct ReapCollectOptions {
    pub ctx: usize,
    pub max_tokens: Option<usize>,
    pub token_weight: TokenWeight,
    pub arch_override: Option<String>,
}

impl Default for ReapCollectOptions {
    fn default() -> Self {
        Self { ctx: 512, max_tokens: None, token_weight: TokenWeight::None, arch_override: None }
    }
}

/// Token-level normalization mode for [`accumulate_reap_step_t0`].
pub enum ReapNormMode<'a> {
    None,
    /// `inkling2_loop` pre-`ffn_norm` FFN input `h_ffn` `[T_chunk, D]` (`eps = f64::from(1e-6_f32)`).
    Inkling2PassNorm { h_pre_norm: &'a [f32], d_hidden: usize },
    /// `--token-weight post-norm` layer MoE output `[T_chunk, D]` (`eps = f64::from(1e-6_f32)`).
    PostNorm { y_combined: &'a [f32], d_hidden: usize },
}

/// Pure T0 host `f64` REAP step accumulator (`0-ULP` deterministic across machines):
/// - Plain IEEE-754 `f64` `+`, `*`, `/` and [`reference::ops::sqrt_f64`] only (zero FMA / libm).
/// - Strictly ascending token `t = 0..t_chunk`, slot `m = 0..top_k`, and channel `k = 0..d_out`.
/// - Left-associated `contrib = ((w_dt as f64) * (|scale_e| as f64)) * norm_me`.
/// - Fails closed on any non-finite value (`E2.15`) or integer overflow without mutating `block_out`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_reap_step_t0(
    block_out: &mut ReapBlock, block_idx: usize, global_token_offset: u64, t_chunk: usize,
    top_k: usize, d_out: usize, expert_count: usize, idx: &[u32], w_dt: &[f32],
    y_pre_scale: &[f32], down_scale: Option<&[f32]>, norm_mode: ReapNormMode<'_>,
) -> Result<()> {
    let slots = t_chunk.checked_mul(top_k).ok_or_else(|| Error::InvalidArgument("reap-collect: t_chunk * top_k overflow".into()))?;
    let y_need = slots.checked_mul(d_out).ok_or_else(|| Error::InvalidArgument("reap-collect: expert output size overflow".into()))?;
    if idx.len() != slots || w_dt.len() != slots || y_pre_scale.len() != y_need {
        return Err(Error::InvalidArgument(format!("reap-collect: buffer shape mismatch at block {block_idx} (t={t_chunk}, k={top_k}, d={d_out})")));
    }
    if block_out.fire.len() != expert_count || block_out.wsum.len() != expert_count {
        return Err(Error::InvalidArgument(format!("reap-collect: block {block_idx} accumulator length != expert_count {expert_count}")));
    }
    if down_scale.is_some_and(|sc| sc.len() != expert_count) {
        return Err(Error::InvalidArgument(format!("reap-collect: down_scale length mismatch with expert_count {expert_count} at block {block_idx}")));
    }
    let check_aux = |buf: &[f32], d_h: usize, kind: &str| -> Result<()> {
        if d_h == 0 || buf.len() != t_chunk.saturating_mul(d_h) {
            return Err(Error::InvalidArgument(format!("reap-collect: {kind} shape mismatch at block {block_idx}")));
        }
        Ok(())
    };
    match norm_mode {
        ReapNormMode::None => {}
        ReapNormMode::Inkling2PassNorm { h_pre_norm, d_hidden } => check_aux(h_pre_norm, d_hidden, "pass_norm")?,
        ReapNormMode::PostNorm { y_combined, d_hidden } => check_aux(y_combined, d_hidden, "post_norm")?,
    }

    let non_finite = |val: f64, stage: &str, expert: usize, tok: u64| -> Error {
        Error::Format(format!(
            "reap-collect: non-finite value ({val}) in {stage} at block {block_idx} (expert {expert}, token {tok}); aborting without writing output"
        ))
    };
    let sum_sq_row = |row: &[f32], stage: &str, expert: usize, tok: u64| -> Result<f64> {
        let mut s = 0.0_f64;
        for &v in row {
            let vf = f64::from(v);
            if !vf.is_finite() {
                return Err(non_finite(vf, stage, expert, tok));
            }
            s += vf * vf;
        }
        if !s.is_finite() {
            return Err(non_finite(s, stage, expert, tok));
        }
        Ok(s)
    };

    let eps = f64::from(1e-6_f32);
    let mut fire_next = block_out.fire.clone();
    let mut wsum_next = block_out.wsum.clone();

    for t in 0..t_chunk {
        let global_t = global_token_offset.checked_add(t as u64).ok_or_else(|| Error::InvalidArgument(format!("reap-collect: global_token_offset overflow at block {block_idx}")))?;
        let e_first = idx.get(t * top_k).map_or(0, |&x| x as usize);
        let tok_denom = match norm_mode {
            ReapNormMode::None => None,
            ReapNormMode::Inkling2PassNorm { h_pre_norm, d_hidden } => {
                let s_h = sum_sq_row(&h_pre_norm[t * d_hidden..(t + 1) * d_hidden], "pass_norm", e_first, global_t)?;
                Some(reference::ops::sqrt_f64(s_h) + eps)
            }
            ReapNormMode::PostNorm { y_combined, d_hidden } => {
                let s_y = sum_sq_row(&y_combined[t * d_hidden..(t + 1) * d_hidden], "post_norm", e_first, global_t)?;
                Some(reference::ops::sqrt_f64(s_y / (d_hidden as f64)) + eps)
            }
        };

        for m in 0..top_k {
            let slot = t * top_k + m;
            let e = idx[slot] as usize;
            if e >= expert_count {
                return Err(Error::Format(format!(
                    "reap-collect: routed expert index {e} >= expert_count {expert_count} at block {block_idx}"
                )));
            }
            let w_val = f64::from(w_dt[slot]);
            if !w_val.is_finite() {
                return Err(non_finite(w_val, "router_weight", e, global_t));
            }
            let scale_abs = f64::from(down_scale.map_or(1.0_f32, |s| s[e]).abs());
            if !scale_abs.is_finite() {
                return Err(non_finite(scale_abs, "expert_scale", e, global_t));
            }
            let sum_sq = sum_sq_row(&y_pre_scale[slot * d_out..(slot + 1) * d_out], "expert_output", e, global_t)?;
            let mut norm_me = reference::ops::sqrt_f64(sum_sq);
            if let Some(denom) = tok_denom {
                norm_me /= denom;
                if !norm_me.is_finite() {
                    return Err(non_finite(norm_me, "token_weight", e, global_t));
                }
            }
            let ws = w_val * scale_abs;
            let contrib = ws * norm_me;
            if !contrib.is_finite() {
                return Err(non_finite(contrib, "reap_contrib", e, global_t));
            }
            let next_w = wsum_next[e] + contrib;
            if !next_w.is_finite() {
                return Err(non_finite(next_w, "wsum", e, global_t));
            }
            fire_next[e] = fire_next[e].checked_add(1).ok_or_else(|| Error::InvalidArgument(format!("reap-collect: fire counter overflow at block {block_idx} (expert {e})")))?;
            wsum_next[e] = next_w;
        }
    }

    let token_passes = block_out.token_passes.checked_add(t_chunk as u64).ok_or_else(|| Error::InvalidArgument(format!("reap-collect: token_passes overflow at block {block_idx}")))?;
    block_out.token_passes = token_passes;
    block_out.fire = fire_next;
    block_out.wsum = wsum_next;
    Ok(())
}

struct ActiveSession {
    expert_count: usize,
    token_weight: TokenWeight,
    is_inkling2_loop: bool,
    chunk_token_offset: u64,
    current_block: Option<usize>,
    inkling2_pre_norm: Option<Array>,
    qwen4_res_hc: Option<Array>,
    glm5_streams: Option<Array>,
    blocks: Vec<Option<ReapBlock>>,
    scratch_w: Vec<f32>,
    scratch_y: Vec<f32>,
    scratch_scale: Vec<f32>,
    scratch_aux: Vec<f32>,
    scratch_u16: Vec<u16>,
}

thread_local! {
    static SESSION: RefCell<Option<ActiveSession>> = const { RefCell::new(None) };
}

struct SessionGuard;

impl SessionGuard {
    fn install(s: ActiveSession) -> Self {
        REAP_ACTIVE_COUNT.fetch_add(1, Ordering::SeqCst);
        SESSION.with(|cell| *cell.borrow_mut() = Some(s));
        SessionGuard
    }

    fn take_blocks(&self) -> Result<Vec<Option<ReapBlock>>> {
        SESSION.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .map(|s| std::mem::take(&mut s.blocks))
                .ok_or_else(|| Error::Internal("reap-collect: active session disappeared".into()))
        })
    }
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        SESSION.with(|cell| *cell.borrow_mut() = None);
        REAP_ACTIVE_COUNT.fetch_sub(1, Ordering::SeqCst);
    }
}

#[must_use]
pub(crate) struct BlockScope {
    prev: Option<usize>,
    active: bool,
}

impl Drop for BlockScope {
    fn drop(&mut self) {
        if self.active {
            SESSION.with(|cell| {
                if let Some(s) = cell.borrow_mut().as_mut() {
                    s.current_block = self.prev;
                    s.inkling2_pre_norm = None;
                }
            });
        }
    }
}

#[inline]
pub(crate) fn enter_block(block_idx: usize) -> BlockScope {
    if !is_active() {
        return BlockScope { prev: None, active: false };
    }
    SESSION.with(|cell| match cell.borrow_mut().as_mut() {
        Some(s) => {
            let prev = s.current_block.replace(block_idx);
            BlockScope { prev, active: true }
        }
        None => BlockScope { prev: None, active: false },
    })
}

#[inline]
pub(crate) fn enter_inkling2_ffn(block_idx: usize, is_loop: bool, h_pre_norm: &Array) -> BlockScope {
    if !is_active() {
        return BlockScope { prev: None, active: false };
    }
    SESSION.with(|cell| match cell.borrow_mut().as_mut() {
        Some(s) => {
            let prev = s.current_block.replace(block_idx);
            s.inkling2_pre_norm = is_loop.then(|| h_pre_norm.clone());
            BlockScope { prev, active: true }
        }
        None => BlockScope { prev: None, active: false },
    })
}

pub(crate) fn record_qwen4_res_hc(res_hc: &Array) {
    SESSION.with(|c| if let Some(s) = c.borrow_mut().as_mut() { s.qwen4_res_hc = Some(res_hc.clone()); });
}

pub(crate) fn record_glm5_streams(streams: &Array) {
    SESSION.with(|c| if let Some(s) = c.borrow_mut().as_mut() { s.glm5_streams = Some(streams.clone()); });
}

fn take_qwen4_res_hc() -> Option<Array> {
    SESSION.with(|c| c.borrow_mut().as_mut().and_then(|s| s.qwen4_res_hc.take()))
}

fn take_glm5_streams() -> Option<Array> {
    SESSION.with(|c| c.borrow_mut().as_mut().and_then(|s| s.glm5_streams.take()))
}

fn set_chunk_offset(offset: u64) {
    SESSION.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            s.chunk_token_offset = offset;
            s.qwen4_res_hc = None;
            s.glm5_streams = None;
        }
    });
}

fn record_moe_arrays(
    idx: &Array,
    w_reap: &Array,
    y_pre_scale: &Array,
    down_scale: Option<&Array>,
    y_combined: &Array,
) -> Result<()> {
    let &[t_chunk, top_k, d_out] = y_pre_scale.shape() else {
        return Err(Error::Internal(format!(
            "reap-collect: expected 3-D expert output [T, K, D], got {:?}",
            y_pre_scale.shape()
        )));
    };
    let (need_post, pre_norm_opt) = SESSION.with(|c| match c.borrow().as_ref() {
        Some(s) => (!s.is_inkling2_loop && s.token_weight == TokenWeight::PostNorm, s.inkling2_pre_norm.clone()),
        None => (false, None),
    });
    let mut roots: Vec<&Array> = vec![idx, w_reap, y_pre_scale, y_combined];
    if let Some(ds) = down_scale {
        roots.push(ds);
    }
    if let Some(ref pn) = pre_norm_opt {
        roots.push(pn);
    }
    crate::eval(&roots)?;
    let idx_u32 = idx.to_bits()?;

    SESSION.with(|cell| -> Result<()> {
        let mut guard = cell.borrow_mut();
        let Some(s) = guard.as_mut() else { return Ok(()) };
        let block_idx = s.current_block.ok_or_else(|| {
            Error::Internal("reap-collect: MoE tap fired without active block index".into())
        })?;
        w_reap.read_f32_with_scratch(&mut s.scratch_w, &mut s.scratch_u16)?;
        y_pre_scale.read_f32_with_scratch(&mut s.scratch_y, &mut s.scratch_u16)?;
        let has_scale = if let Some(ds) = down_scale {
            ds.read_f32_with_scratch(&mut s.scratch_scale, &mut s.scratch_u16)?;
            true
        } else {
            false
        };
        let norm_kind = if let Some(ref pn) = pre_norm_opt {
            pn.read_f32_with_scratch(&mut s.scratch_aux, &mut s.scratch_u16)?;
            Some((true, pn.shape().last().copied().unwrap_or(0)))
        } else if need_post {
            y_combined.read_f32_with_scratch(&mut s.scratch_aux, &mut s.scratch_u16)?;
            Some((false, y_combined.shape().last().copied().unwrap_or(0)))
        } else {
            None
        };
        let blk = s.blocks.get_mut(block_idx).and_then(Option::as_mut).ok_or_else(|| {
            Error::Internal(format!("reap-collect: block {block_idx} is not registered as an MoE block"))
        })?;
        let norm_mode = match norm_kind {
            None => ReapNormMode::None,
            Some((true, d_h)) => ReapNormMode::Inkling2PassNorm { h_pre_norm: &s.scratch_aux, d_hidden: d_h },
            Some((false, d_h)) => ReapNormMode::PostNorm { y_combined: &s.scratch_aux, d_hidden: d_h },
        };
        accumulate_reap_step_t0(
            blk, block_idx, s.chunk_token_offset, t_chunk, top_k, d_out, s.expert_count,
            &idx_u32, &s.scratch_w, &s.scratch_y, has_scale.then_some(s.scratch_scale.as_slice()), norm_mode,
        )
    })
}

pub(crate) fn tap_sparse_moe(
    moe: &SparseMoe, logits: &Array, idx: &Array, w_fwd: &Array, y: &Array, out: &Array, dt: Dtype,
) -> Result<()> {
    let w_reap = if moe.sigmoid_pre_input {
        Array::scalar(1.0, w_fwd.device())?.try_broadcast_to(w_fwd.shape())?.try_astype(dt)?
    } else if moe.norm_topk_prob {
        w_fwd.clone()
    } else if moe.v3_routing.is_active() || moe.exp_probs_b.is_some() {
        route_v3(logits, moe.top_k, true, &moe.v3_routing, moe.exp_probs_b.as_ref(), dt)?.1
    } else {
        route(logits, moe.top_k, true, dt)?.1
    };
    record_moe_arrays(idx, &w_reap, y, None, out)
}

pub(crate) fn tap_nh_moe(
    moe: &NhMoe, logits: &Array, idx: &Array, w_fwd: &Array, y: &Array, out: &Array, dt: Dtype,
) -> Result<()> {
    let w_reap = if moe.norm_topk_prob {
        w_fwd.clone()
    } else {
        let cfg = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: moe.scale, n_group: 1, topk_group: 1 };
        route_v3(logits, moe.top_k, true, &cfg, Some(&moe.exp_probs_b), dt)?.1
    };
    record_moe_arrays(idx, &w_reap, y, None, out)
}

pub(crate) fn tap_direct_moe(idx: &Array, w: &Array, y: &Array, down_scale: Option<&Array>, out: &Array) -> Result<()> {
    record_moe_arrays(idx, w, y, down_scale, out)
}

struct LoadedMoeGeometry {
    default_arch: &'static str,
    block_count: usize,
    expert_count: usize,
    expert_used_count: usize,
    block_is_moe: Vec<bool>,
    moe_mtp_depth: usize,
    is_gemma4: bool,
    is_inkling2_loop: bool,
    is_nemotron_h_latent: bool,
}
impl LoadedMoeGeometry {
    fn plain(arch: &'static str, block_is_moe: Vec<bool>, e: usize, k: usize) -> Result<Self> {
        if e == 0 || !block_is_moe.iter().any(|&m| m) {
            return Err(Error::Unsupported("reap-collect: model has no sparse MoE blocks".into()));
        }
        Ok(Self {
            default_arch: arch, block_count: block_is_moe.len(), expert_count: e,
            expert_used_count: k, block_is_moe, moe_mtp_depth: 0,
            is_gemma4: false, is_inkling2_loop: false, is_nemotron_h_latent: false,
        })
    }
}

fn first_moe_pair<'a>(mut it: impl Iterator<Item = &'a FeedForward>) -> Option<(usize, usize)> {
    it.find_map(|ff| match ff {
        FeedForward::Moe(m) => Some((m.router.out_features(), m.top_k)),
        FeedForward::Dense(_) => None,
    })
}

fn inspect_loaded_model(model: &LlamaModel) -> Result<LoadedMoeGeometry> {
    if let Some(nc) = &model.nemochonk {
        let (experts, top_k) = model.moe_geometry();
        return LoadedMoeGeometry::plain("nemochonk", nc.moe_block_mask(), experts, top_k)
            .map(|g| LoadedMoeGeometry { is_nemotron_h_latent: true, ..g });
    }
    if let Some(nh) = &model.nemotron_h {
        let (e, k) = (nh.config.num_experts, nh.config.num_experts_per_tok);
        if nh.config.lfm2.is_some() {
            let mask = (0..nh.layers.len() / 2)
                .map(|b| matches!(&nh.layers[2 * b + 1].mixer, NhMixer::Ffn(FeedForward::Moe(_))))
                .collect();
            return LoadedMoeGeometry::plain("lfm2moe", mask, e, k);
        }
        let mask = nh.config.kinds.iter().map(|&kd| kd == NhKind::Moe).collect();
        let mut g = LoadedMoeGeometry::plain("nemotron_h", mask, e, k)?;
        g.is_nemotron_h_latent = nh.layers.iter().any(|b| matches!(&b.mixer, NhMixer::Moe(m) if m.latent.is_some()));
        return Ok(g);
    }
    if let Some(ink) = &model.inkling2 {
        let first = ink.layers.first().ok_or_else(|| Error::Unsupported("reap-collect: empty Inkling 2 model".into()))?;
        let is_loop = ink.config.loop_cfg.is_some();
        let arch = if is_loop { "inkling2_loop" } else { "inkling2" };
        let mut g = LoadedMoeGeometry::plain(arch, vec![true; ink.layers.len()], first.moe.router.out_features(), first.moe.top_k)?;
        g.is_inkling2_loop = is_loop;
        return Ok(g);
    }
    if let Some(g4) = &model.gemma4 {
        let mask = g4.layers.iter().map(|l| l.moe.is_some()).collect();
        let mut g = LoadedMoeGeometry::plain("gemma4", mask, g4.config.num_experts, g4.config.num_experts_per_tok)?;
        g.is_gemma4 = true;
        return Ok(g);
    }
    let cfg_ek = model.config.moe.as_ref().map(|m| (m.num_experts, m.num_experts_per_tok));
    if let Some(ds) = &model.deepseek2 {
        let mut mask: Vec<bool> = ds.layers.iter().map(|l| matches!(l.mlp, FeedForward::Moe(_))).collect();
        let mut mtp_depth = 0;
        if let Some(mtp) = &ds.mtp {
            for (m, b) in mtp.blocks.iter().enumerate() {
                let is_m = matches!(b.block.mlp, FeedForward::Moe(_));
                if is_m { mtp_depth = m + 1; }
                mask.push(is_m);
            }
        }
        let (e, k) = cfg_ek.or_else(|| first_moe_pair(ds.layers.iter().map(|l| &l.mlp).chain(ds.mtp.iter().flat_map(|m| m.blocks.iter().map(|b| &b.block.mlp))))).unwrap_or((0, 0));
        let mut g = LoadedMoeGeometry::plain("deepseek2", mask, e, k)?;
        g.moe_mtp_depth = mtp_depth;
        return Ok(g);
    }
    if let Some(g5) = &model.glm5 {
        let mut mask: Vec<bool> = g5.layers.iter().map(|l| matches!(l.mlp, FeedForward::Moe(_))).collect();
        let mut mtp_depth = 0;
        if let Some(mtp) = &g5.mtp {
            for (m, b) in mtp.blocks.iter().enumerate() {
                let is_m = matches!(b.mlp, FeedForward::Moe(_));
                if is_m { mtp_depth = m + 1; }
                mask.push(is_m);
            }
        }
        let (e, k) = cfg_ek.or_else(|| first_moe_pair(g5.layers.iter().map(|l| &l.mlp).chain(g5.mtp.iter().flat_map(|m| m.blocks.iter().map(|b| &b.mlp))))).unwrap_or((0, 0));
        let mut g = LoadedMoeGeometry::plain("glm5next", mask, e, k)?;
        g.moe_mtp_depth = mtp_depth;
        return Ok(g);
    }
    if let Some(q4) = &model.qwen4 {
        let mut mask: Vec<bool> = model.layers.iter().map(|l| matches!(l.mlp, FeedForward::Moe(_))).collect();
        let mtp_moe = q4.mtp.as_ref().is_some_and(|mtp| matches!(mtp.ffn, FeedForward::Moe(_)));
        if q4.mtp.is_some() {
            mask.push(mtp_moe);
        }
        let (e, k) = cfg_ek.or_else(|| first_moe_pair(model.layers.iter().map(|l| &l.mlp).chain(q4.mtp.iter().map(|m| &m.ffn)))).unwrap_or((0, 0));
        let mut g = LoadedMoeGeometry::plain("qwen4exp", mask, e, k)?;
        g.moe_mtp_depth = usize::from(mtp_moe);
        return Ok(g);
    }
    let mask = model.layers.iter().map(|l| matches!(l.mlp, FeedForward::Moe(_))).collect();
    let (e, k) = if let Some(go) = &model.gpt_oss {
        (go.config.num_experts, go.config.num_experts_per_tok)
    } else {
        cfg_ek.or_else(|| first_moe_pair(model.layers.iter().map(|l| &l.mlp))).unwrap_or((0, 0))
    };
    let arch = if model.gpt_oss.is_some() { "gpt-oss" } else if model.llama4.is_some() { "llama4" } else { "qwen3_moe" };
    LoadedMoeGeometry::plain(arch, mask, e, k)
}

/// Filter BOS, EOS, PAD, SEP, and special/template control tokens out of `raw_ids` into compact
/// ascending document order before chunking (`docs/FP_CONTRACT_PRUNE.md` §2).
pub fn filter_valid_calibration_tokens(tok: &Tokenizer, raw_ids: &[u32], extra_excluded: &[u32]) -> Vec<u32> {
    let mut excluded: HashSet<u32> = extra_excluded.iter().copied().collect();
    if let Some(bos) = tok.adds_bos() {
        excluded.insert(bos);
    }
    let cm = tok.chat_meta();
    for s in [cm.bos_token.as_deref(), cm.eos_token.as_deref(), cm.pad_token.as_deref(), cm.sep_token.as_deref()].into_iter().flatten() {
        if let Some(id) = tok.token_to_id(s) {
            excluded.insert(id);
        }
    }
    raw_ids.iter().copied().filter(|&id| !tok.is_special_token(id) && !excluded.contains(&id)).collect()
}

/// Collect a `rustymetal.reap/1` calibration artifact on an already-loaded [`LlamaModel`] across
/// pre-filtered `valid_tokens` under `ExecMode::Exact` (`E2.17`).
pub fn collect_reap_model(model: &LlamaModel, valid_tokens: &[u32], opts: &ReapCollectOptions) -> Result<ReapArtifact> {
    if model.exec_mode == ExecMode::Fast {
        return Err(Error::Unsupported("reap-collect: ExecMode::Fast is outside the T2 contract; use the default Exact mode".into()));
    }
    if model.matmul_impl != MatmulImpl::Exact || model.attn_impl != crate::AttnImpl::Exact {
        return Err(Error::Unsupported("reap-collect: non-Exact matmul_impl or attn_impl is outside the T2 contract".into()));
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported("reap-collect: merge LoRA adapters before collecting REAP statistics".into()));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("reap-collect: residual steering is not supported during REAP calibration".into()));
    }
    if opts.ctx == 0 || opts.max_tokens == Some(0) {
        return Err(Error::InvalidArgument("reap-collect: --ctx and --max-tokens must be >= 1".into()));
    }
    let geom = inspect_loaded_model(model)?;
    if geom.is_inkling2_loop && opts.token_weight != TokenWeight::None {
        return Err(Error::Unsupported("reap-collect: --token-weight post-norm is not supported on inkling2_loop".into()));
    }
    let usable = match opts.max_tokens {
        Some(m) if m < valid_tokens.len() => &valid_tokens[..m],
        _ => valid_tokens,
    };
    if usable.is_empty() {
        return Err(Error::InvalidArgument("reap-collect: calibration file yielded 0 usable tokens".into()));
    }
    if geom.moe_mtp_depth > 0 && (opts.ctx <= geom.moe_mtp_depth || usable.len() <= geom.moe_mtp_depth) {
        return Err(Error::InvalidArgument(format!(
            "reap-collect: MoE MTP depth {} requires --ctx > {0} and > {0} usable tokens (got ctx={}, tokens={})",
            geom.moe_mtp_depth, opts.ctx, usable.len()
        )));
    }

    let init_blocks = geom.block_is_moe.iter().map(|&m| m.then(|| ReapBlock::new_zeroed(geom.expert_count))).collect();
    let guard = SessionGuard::install(ActiveSession {
        expert_count: geom.expert_count,
        token_weight: opts.token_weight,
        is_inkling2_loop: geom.is_inkling2_loop,
        chunk_token_offset: 0,
        current_block: None,
        inkling2_pre_norm: None,
        qwen4_res_hc: None,
        glm5_streams: None,
        blocks: init_blocks,
        scratch_w: Vec::new(),
        scratch_y: Vec::new(),
        scratch_scale: Vec::new(),
        scratch_aux: Vec::new(),
        scratch_u16: Vec::new(),
    });

    let mut global_offset = 0u64;
    for chunk in usable.chunks(opts.ctx) {
        check_interrupt()?;
        set_chunk_offset(global_offset);
        let h_main = model.hidden_states(chunk)?;
        crate::eval(&[&h_main])?;

        let t_len = chunk.len();
        if let Some(q4) = &model.qwen4
            && let Some(mtp) = &q4.mtp
            && t_len >= 2
            && let Some(res_hc) = take_qwen4_res_hc()
        {
            let (res_mtp, _) = mtp.forward_step(model, &res_hc.try_slice(1, 0, t_len - 1)?, &chunk[1..], None, false)?;
            crate::eval(&[&res_mtp])?;
        }
        if let Some(ds) = &model.deepseek2
            && let Some(mtp) = &ds.mtp
            && t_len >= 2
        {
            let main_l = ds.layers.len();
            let mut h_cur = model.norm.forward(&h_main)?.try_reshape(&[1, t_len, model.config.hidden_size])?;
            for (m, blk) in mtp.blocks.iter().enumerate().take_while(|(m, _)| t_len > m + 1) {
                let span = t_len - 1 - m;
                let _blk_scope = enter_block(main_l + m);
                let (h_next, _) = blk.forward_step(model, &ds.config, &h_cur.try_slice(1, 0, span)?, &chunk[m + 1..m + 1 + span], None, false)?;
                crate::eval(&[&h_next])?;
                h_cur = h_next;
            }
        }
        if let Some(g5) = &model.glm5
            && let Some(mtp) = &g5.mtp
            && t_len >= 2
        {
            let main_l = g5.layers.len();
            let mut h_cur = match (mtp.uses_multi_stream_hnorm(), take_glm5_streams()) {
                (true, Some(st)) => st,
                _ => model.norm.forward(&h_main)?.try_reshape(&[1, t_len, model.config.hidden_size])?,
            };
            for (m, blk) in mtp.blocks.iter().enumerate().take_while(|(m, _)| t_len > m + 1) {
                let span = if h_cur.ndim() == 4 { h_cur.shape()[1] - 1 } else { t_len - 1 - m };
                let _blk_scope = enter_block(main_l + m);
                let (h_next, _) = blk.forward_step(model, &g5.config, &h_cur.try_slice(1, 0, span)?, &chunk[m + 1..m + 1 + span], None, None, false)?;
                crate::eval(&[&h_next])?;
                h_cur = h_next;
            }
        }
        global_offset = global_offset.checked_add(t_len as u64).ok_or_else(|| Error::InvalidArgument("reap-collect: global_token_offset overflow".into()))?;
    }

    let blocks = guard.take_blocks()?;
    if let Some((b, _)) = blocks.iter().enumerate().find(|(_, blk)| blk.as_ref().is_some_and(|rb| rb.token_passes == 0)) {
        return Err(Error::InvalidArgument(format!("reap-collect: MoE block {b} recorded 0 token_passes")));
    }
    let arch = opts.arch_override.clone().unwrap_or_else(|| geom.default_arch.to_string());
    Ok(ReapArtifact {
        schema: REAP_SCHEMA.into(),
        model: ReapModelMeta {
            arch, block_count: geom.block_count, expert_count: geom.expert_count,
            expert_used_count: geom.expert_used_count, hidden_size: model.config.hidden_size,
        },
        total_tokens: usable.len() as u64,
        criterion_meta: ReapCriterionMeta {
            renormalize_router_weights: true, gemma4_single_scale: geom.is_gemma4,
            inkling2_loop_pass_norm: geom.is_inkling2_loop, nemotron_h_latent_norm: geom.is_nemotron_h_latent,
            token_weight: opts.token_weight,
        },
        blocks,
    })
}

fn push_json_token_ids(obj: &Json, key: &str, out: &mut Vec<u32>) {
    match obj.get(key) {
        Some(Json::Array(items)) => items.iter().filter_map(Json::as_u64).filter_map(|v| u32::try_from(v).ok()).for_each(|id| out.push(id)),
        Some(v) => {
            if let Some(id) = v.as_u64().and_then(|x| u32::try_from(x).ok()) {
                out.push(id);
            }
        }
        None => {}
    }
}

/// Load a `.gguf` file or HF Safetensors directory on `device` in `ExecMode::Exact`, tokenize and
/// pre-filter `calib_path`, run [`collect_reap_model`], enforce the `1 MiB` JSON cap (`E2.13`),
/// and write `output_path` atomically.
pub fn collect_reap_path(
    model_path: &Path, calib_path: &Path, output_path: &Path, device: Device, opts: &ReapCollectOptions,
) -> Result<ReapArtifact> {
    check_output(output_path)?;
    let calib_text = std::fs::read_to_string(calib_path).map_err(|e| Error::Io(format!("{}: {e}", calib_path.display())))?;
    let mut canonical_inputs = Vec::new();
    if let Ok(c) = std::fs::canonicalize(calib_path) {
        canonical_inputs.push(c);
    }
    let is_gguf = model_path.is_file() || model_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let (mut model, tok, extra_excluded, arch_name, pad_gguf_bc) = if is_gguf {
        if let Ok(c) = std::fs::canonicalize(model_path) {
            canonical_inputs.push(c);
        }
        let g = Gguf::open(model_path, device)?;
        for sp in g.shard_paths() {
            if let Ok(cp) = std::fs::canonicalize(sp) && !canonical_inputs.contains(&cp) {
                canonical_inputs.push(cp);
            }
        }
        precheck_gguf_unloaded_mtp(&g)?;
        let arch = g.get("general.architecture").and_then(Value::as_str).map(str::to_string);
        let mut excl = Vec::new();
        for key in [
            "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
            SEP_ID_LEGACY, SEP_ID_ALIAS,
        ] {
            if let Some(id) = g.get(key).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()) {
                excl.push(id);
            }
        }
        let loaded = g.load_model_with(GgufLoadOptions::default())?;
        let pad_bc = if loaded.nemochonk.is_some() { None }
            else { check_gguf_trailing_blocks(&g, inspect_loaded_model(&loaded)?.block_count)? };
        (loaded, Tokenizer::from_gguf(&g)?, excl, arch, pad_bc)
    } else {
        if !model_path.is_dir() {
            return Err(Error::Io(format!("{}: no such GGUF file or HF directory", model_path.display())));
        }
        for entry in std::fs::read_dir(model_path).map_err(|e| Error::Io(format!("{}: {e}", model_path.display())))? {
            if let Ok(ent) = entry && let Ok(cp) = std::fs::canonicalize(ent.path()) {
                canonical_inputs.push(cp);
            }
        }
        let cfg_bytes = std::fs::read(model_path.join("config.json"))
            .map_err(|e| Error::Io(format!("{}/config.json: {e}", model_path.display())))?;
        let root = json::parse_bytes(&cfg_bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let arch = tc.get("model_type").or_else(|| root.get("model_type")).and_then(Json::as_str).map(str::to_string);
        let mut excl = Vec::new();
        for k in ["bos_token_id", "eos_token_id", "pad_token_id"] {
            push_json_token_ids(&root, k, &mut excl);
            push_json_token_ids(tc, k, &mut excl);
        }
        (LlamaModel::load(model_path, device)?, Tokenizer::from_file(model_path.join("tokenizer.json"))?, excl, arch, None)
    };

    model.exec_mode = ExecMode::Exact;
    model.attn_impl = crate::AttnImpl::Exact;
    model.matmul_impl = MatmulImpl::Exact;

    let raw_ids = tok.encode(&calib_text, false)?;
    let valid_ids = filter_valid_calibration_tokens(&tok, &raw_ids, &extra_excluded);
    let mut run_opts = opts.clone();
    if run_opts.arch_override.is_none() {
        run_opts.arch_override = arch_name;
    }
    let mut artifact = collect_reap_model(&model, &valid_ids, &run_opts)?;
    if let Some(gguf_bc) = pad_gguf_bc {
        artifact.pad_trailing_dense_blocks(gguf_bc);
    }
    let json_bytes = artifact.to_json_bytes()?;
    write_atomic_bytes(output_path, &json_bytes, &canonical_inputs)?;
    Ok(artifact)
}

#[cfg(test)]
pub(crate) fn with_test_session<R>(model: &LlamaModel, f: impl FnOnce() -> Result<R>) -> Result<(R, Vec<Option<ReapBlock>>)> {
    let geom = inspect_loaded_model(model)?;
    let blocks = geom.block_is_moe.iter().map(|&m| m.then(|| ReapBlock::new_zeroed(geom.expert_count))).collect();
    let g = SessionGuard::install(ActiveSession {
        expert_count: geom.expert_count, token_weight: TokenWeight::None, is_inkling2_loop: geom.is_inkling2_loop,
        chunk_token_offset: 0, current_block: None, inkling2_pre_norm: None, qwen4_res_hc: None, glm5_streams: None,
        blocks, scratch_w: Vec::new(), scratch_y: Vec::new(), scratch_scale: Vec::new(), scratch_aux: Vec::new(), scratch_u16: Vec::new(),
    });
    Ok((f()?, g.take_blocks()?))
}
