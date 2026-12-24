//! Streaming per-layer execution, bounded `< 25 MiB` incremental contrastive accumulator with
//! retroactive `F64 -> F32` carry compaction, and catalog loop-gate validation for
//! [`super::discover::run_streaming_discover_dir`] (`approved-spec.md` Slice 3).

use super::discover_format::{DiscoverRegion, LowRankEditTarget, MAX_DISCOVER_ACCUM_BYTES};
use super::discover_svd::{
    IncrementalContrastSketch, build_pq_factors_exact, select_weight_aware_carry_t0,
    weight_aware_contrastive_svd_t0,
};
use super::edit_bundle::EditModule;
use super::prelude_glm5::GlmLoopPreludeCfg;
use super::stream_ring::{LayerLoadPlan, ShardCatalog};
use crate::glm5::loop_core::{
    Glm5LoopGate, LoopStep, full_prefix_indices, parse_loop_gate_alias, require_pass1_snapshot,
};
use crate::glm5::model::Glm5DsaBlock;
use crate::glm5::{DsaIndexShareCache, dsa_sparse_mla};
use crate::mla::two_bank::{dsa_two_bank_sparse_mla, up_project_f32_to_dt};
use crate::nn::{FeedForward, Linear};
use crate::{Array, Device, Dtype, Error, MatmulImpl, Result};
use std::collections::BTreeMap;

/// Maximum number of contrastive sample vectors streamed per cohort (`<= 64`).
const MAX_CONTRASTIVE_SAMPLES: usize = 64;
/// Upper bound on incremental QR basis columns per active target (`<= 32`).
const MAX_SKETCH_BASIS_COLS: usize = 32;

enum CarrySketch {
    F64(Vec<Vec<f64>>),
    F32(Vec<Vec<f32>>),
}

impl CarrySketch {
    fn byte_len(&self) -> usize {
        match self {
            CarrySketch::F64(cols) => cols.iter().map(|c| c.len() * 8).sum(),
            CarrySketch::F32(cols) => cols.iter().map(|c| c.len() * 4).sum(),
        }
    }

    fn compact_to_f32(&mut self) -> usize {
        if let CarrySketch::F64(cols) = self {
            let old = cols.iter().map(|c| c.len() * 8).sum::<usize>();
            let f32_cols: Vec<Vec<f32>> =
                cols.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect();
            let new = f32_cols.iter().map(|c| c.len() * 4).sum::<usize>();
            *self = CarrySketch::F32(f32_cols);
            old.saturating_sub(new)
        } else {
            0
        }
    }

    fn to_f64_cols(&self) -> Vec<Vec<f64>> {
        match self {
            CarrySketch::F64(cols) => cols.clone(),
            CarrySketch::F32(cols) => {
                cols.iter().map(|c| c.iter().map(|&v| f64::from(v)).collect()).collect()
            }
        }
    }
}

/// Exact worst-case simultaneous live host bytes for one target with basis cap `q_cap`.
pub(super) fn target_transient_peak_bytes(
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    q_cap: usize,
) -> Option<usize> {
    // Phase 1: IncrementalContrastSketch (Q + working vec + 3 m*m mats) + mu_b (in_dim * 8) + 1 vec.
    let sk = IncrementalContrastSketch::peak_bytes_for(in_dim, q_cap)?;
    let p1 = sk.checked_add(in_dim.checked_mul(16)?)?;
    // Phase 2: apply_linear_cols_exact: q_pos (q*in*8) + x_f32 (q*in*4) + c_cols (q*out*8).
    let p2 = q_cap
        .checked_mul(in_dim.checked_mul(12)?.checked_add(out_dim.checked_mul(8)?)?)?;
    // Phase 3: thin_qr(c_cols) + v_out: q_pos (q*in*8) + c_cols + q_y (q*out*16) + v_out (rank*in*8).
    let p3 = q_cap
        .checked_mul(in_dim.checked_mul(8)?.checked_add(out_dim.checked_mul(16)?)?)?
        .checked_add(rank.checked_mul(in_dim)?.checked_mul(8)?)?;
    Some(p1.max(p2).max(p3))
}

/// Pre-ring accumulator budget check: verifies minimum F32 loop carry across all looped targets
/// plus minimum streaming QR/SVD transient workspace fits strictly within `25 MiB`
/// (`MAX_DISCOVER_ACCUM_BYTES`), returning `Error::InvalidArgument` BEFORE `StreamRing::open` if not.
pub(super) fn preflight_discover_accum_budget(
    loop_target_dims: &[(usize, usize)],
    all_target_dims: &[(usize, usize)],
    rank: usize,
) -> Result<usize> {
    let mut min_loop_carry: usize = 0;
    for &(_out_d, in_d) in loop_target_dims {
        let entry = in_d
            .checked_mul(rank)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::InvalidArgument("wsp discover: loop carry byte size overflow".into()))?;
        min_loop_carry = min_loop_carry
            .checked_add(entry)
            .ok_or_else(|| Error::InvalidArgument("wsp discover: loop carry byte total overflow".into()))?;
    }
    let mut max_in = 1usize;
    let mut max_out = 1usize;
    for &(out_d, in_d) in all_target_dims {
        max_out = max_out.max(out_d);
        max_in = max_in.max(in_d);
    }
    let q_min = rank.max(2);
    let min_transient = target_transient_peak_bytes(max_in, max_out, rank, q_min)
        .ok_or_else(|| Error::InvalidArgument("wsp discover: transient workspace size overflow".into()))?;
    let min_total = min_loop_carry
        .checked_add(min_transient)
        .ok_or_else(|| Error::InvalidArgument("wsp discover: accumulator budget overflow".into()))?;
    if min_total >= MAX_DISCOVER_ACCUM_BYTES {
        return Err(Error::InvalidArgument(format!(
            "wsp discover: rank={rank} requires at least {min_total} accumulator bytes ({min_loop_carry} loop carry + {min_transient} transient) >= {} byte (25 MiB) budget",
            MAX_DISCOVER_ACCUM_BYTES
        )));
    }
    Ok(min_loop_carry)
}

pub(super) struct AccumBudget {
    carry: BTreeMap<(usize, EditModule), CarrySketch>,
    carry_bytes: usize,
    pub(super) peak_bytes: usize,
}

impl AccumBudget {
    pub(super) fn new() -> Self {
        Self { carry: BTreeMap::new(), carry_bytes: 0, peak_bytes: 0 }
    }

    /// Retroactively compact existing `CarrySketch::F64` entries to `F32` in deterministic key
    /// order until `self.carry_bytes + needed < MAX_DISCOVER_ACCUM_BYTES` (or none remain).
    fn compact_for(&mut self, needed: usize) {
        if self.carry_bytes.saturating_add(needed) < MAX_DISCOVER_ACCUM_BYTES {
            return;
        }
        for sk in self.carry.values_mut() {
            let freed = sk.compact_to_f32();
            self.carry_bytes = self.carry_bytes.saturating_sub(freed);
            if self.carry_bytes.saturating_add(needed) < MAX_DISCOVER_ACCUM_BYTES {
                break;
            }
        }
    }

    /// Choose the largest `q_cap in rank.max(2)..=MAX_SKETCH_BASIS_COLS` whose exact simultaneous
    /// peak transient bytes fit strictly inside `MAX_DISCOVER_ACCUM_BYTES - carry_bytes` (after
    /// retroactive `F64 -> F32` compaction if needed), failing BEFORE allocation if `q_min` fails.
    pub(super) fn plan_q_cap(&mut self, in_dim: usize, out_dim: usize, rank: usize) -> Result<usize> {
        let q_min = rank.max(2);
        let min_need = target_transient_peak_bytes(in_dim, out_dim, rank, q_min)
            .ok_or_else(|| Error::InvalidArgument("wsp discover: transient size overflow".into()))?;
        self.compact_for(min_need);
        let avail = MAX_DISCOVER_ACCUM_BYTES.saturating_sub(self.carry_bytes);
        if min_need >= avail {
            return Err(Error::InvalidArgument(format!(
                "wsp discover: transient workspace {min_need} + carry {} reaches {} byte (25 MiB) budget",
                self.carry_bytes, MAX_DISCOVER_ACCUM_BYTES
            )));
        }
        let mut chosen = q_min;
        for q in (q_min + 1)..=MAX_SKETCH_BASIS_COLS {
            if let Some(need) = target_transient_peak_bytes(in_dim, out_dim, rank, q)
                && need < avail
            {
                chosen = q;
            } else {
                break;
            }
        }
        let peak_need = target_transient_peak_bytes(in_dim, out_dim, rank, chosen).unwrap_or(min_need);
        let total = self.carry_bytes.saturating_add(peak_need);
        if total > self.peak_bytes {
            self.peak_bytes = total;
        }
        Ok(chosen)
    }

    fn take_carry(&mut self, key: (usize, EditModule)) -> Option<Vec<Vec<f64>>> {
        let sk = self.carry.remove(&key)?;
        self.carry_bytes = self.carry_bytes.saturating_sub(sk.byte_len());
        Some(sk.to_f64_cols())
    }

    pub(super) fn insert_carry(
        &mut self,
        key: (usize, EditModule),
        cols: Vec<Vec<f64>>,
        reserved_headroom: usize,
    ) -> Result<()> {
        if let Some(old) = self.carry.remove(&key) {
            self.carry_bytes = self.carry_bytes.saturating_sub(old.byte_len());
        }
        let f64_bytes: usize = cols.iter().map(|c| c.len() * 8).sum();
        let f32_bytes = f64_bytes / 2;
        let limit = MAX_DISCOVER_ACCUM_BYTES.saturating_sub(reserved_headroom);
        let sketch = if self.carry_bytes.saturating_add(f64_bytes) < limit {
            CarrySketch::F64(cols)
        } else {
            self.compact_for(f32_bytes.saturating_add(reserved_headroom));
            let compact: Vec<Vec<f32>> =
                cols.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect();
            CarrySketch::F32(compact)
        };
        let added = sketch.byte_len();
        let next = self.carry_bytes.saturating_add(added);
        if next >= MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::InvalidArgument(format!(
                "wsp discover: loop carry accumulator {next} reaches {} byte (25 MiB) budget",
                MAX_DISCOVER_ACCUM_BYTES
            )));
        }
        self.carry_bytes = next;
        if self.carry_bytes > self.peak_bytes {
            self.peak_bytes = self.carry_bytes;
        }
        self.carry.insert(key, sketch);
        Ok(())
    }
}

/// Compute benign global token mean `μ_b ∈ R^{in_dim}` in T0 `f64` across all valid rows (`sl > 0`).
/// Returns `(mu_b, total_valid_tokens)` — rows with `sl == 0` are strictly skipped (never clamped).
fn compute_benign_mean_t0(act_b: &Array, seq_lens_b: &[u32]) -> Result<(Vec<f64>, usize)> {
    let &[bb, s, dim] = act_b.shape() else {
        return Err(Error::Internal(format!("discover: expected 3-D benign act, got {:?}", act_b.shape())));
    };
    let mut sum = Vec::new();
    sum.try_reserve_exact(dim)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve benign mean ({dim}): {e}")))?;
    sum.resize(dim, 0.0_f64);
    let mut total_toks = 0usize;
    for (r, &sl) in seq_lens_b.iter().enumerate().take(bb) {
        let valid = (sl as usize).min(s);
        if valid == 0 {
            continue;
        }
        let row = act_b.try_slice(0, r, r + 1)?.try_slice(1, 0, valid)?.try_astype(Dtype::F32)?;
        crate::eval(&[&row])?;
        let vals = row.to_vec()?;
        for t in 0..valid {
            let slice = &vals[t * dim..(t + 1) * dim];
            for (dst, &v) in sum.iter_mut().zip(slice) {
                let vf = f64::from(v);
                if !vf.is_finite() {
                    return Err(Error::Format("wsp discover: non-finite benign activation".into()));
                }
                *dst += vf;
            }
        }
        total_toks += valid;
    }
    if total_toks > 0 {
        let inv = 1.0_f64 / (total_toks as f64);
        for dst in &mut sum {
            *dst *= inv;
        }
    }
    Ok((sum, total_toks))
}

/// Stream prompt-level (or sub-chunked when valid prompt count `< min_cols`) centered vectors
/// `x - μ_b` one prompt at a time directly into `sketch` (zero `[B, dim]` cohort buffer).
fn stream_cohort_into_sketch(
    sketch: &mut IncrementalContrastSketch,
    act: &Array,
    seq_lens: &[u32],
    mu_b: &[f64],
    min_cols: usize,
    is_harmful: bool,
) -> Result<usize> {
    let &[b, s, dim] = act.shape() else {
        return Err(Error::Internal(format!("discover: expected 3-D act, got {:?}", act.shape())));
    };
    let valid_prompts = seq_lens.iter().take(b).filter(|&&sl| (sl as usize).min(s) > 0).count();
    if valid_prompts == 0 {
        return Ok(0);
    }
    let target_cols = min_cols.clamp(1, MAX_CONTRASTIVE_SAMPLES);
    let splits_per_prompt =
        if valid_prompts >= target_cols { 1 } else { target_cols.div_ceil(valid_prompts) };

    let mut mean = Vec::new();
    mean.try_reserve_exact(dim)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve cohort mean ({dim}): {e}")))?;
    mean.resize(dim, 0.0_f64);

    let mut pushed = 0usize;
    for (r, &sl) in seq_lens.iter().enumerate().take(b) {
        if pushed >= MAX_CONTRASTIVE_SAMPLES {
            break;
        }
        let valid = (sl as usize).min(s);
        if valid == 0 {
            continue;
        }
        let row = act.try_slice(0, r, r + 1)?.try_slice(1, 0, valid)?.try_astype(Dtype::F32)?;
        crate::eval(&[&row])?;
        let vals = row.to_vec()?;
        let chunks = splits_per_prompt.min(valid);
        for c in 0..chunks {
            if pushed >= MAX_CONTRASTIVE_SAMPLES {
                break;
            }
            let t0 = (c * valid) / chunks;
            let t1 = ((c + 1) * valid) / chunks;
            let cnt = t1.saturating_sub(t0);
            if cnt == 0 {
                continue;
            }
            let inv = 1.0_f64 / (cnt as f64);
            mean.fill(0.0_f64);
            for t in t0..t1 {
                let slice = &vals[t * dim..(t + 1) * dim];
                for (dst, &v) in mean.iter_mut().zip(slice) {
                    let vf = f64::from(v);
                    if !vf.is_finite() {
                        return Err(Error::Format("wsp discover: non-finite activation".into()));
                    }
                    *dst += vf;
                }
            }
            for (dst, &mb) in mean.iter_mut().zip(mu_b) {
                *dst = (*dst * inv) - mb;
            }
            if is_harmful {
                sketch.push_harmful(&mean)?;
            } else {
                sketch.push_benign(&mean)?;
            }
            pushed += 1;
        }
    }
    Ok(pushed)
}

pub(super) fn push_zero_target(
    results: &mut Vec<LowRankEditTarget>,
    layer: usize,
    module: EditModule,
    region: DiscoverRegion,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
) -> Result<()> {
    let p_len = out_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover zero P overflow".into()))?;
    let q_len = in_dim.checked_mul(rank).ok_or_else(|| Error::Format("discover zero Q overflow".into()))?;
    let mut p_f32 = Vec::new();
    p_f32.try_reserve_exact(p_len).map_err(|e| Error::Format(format!("discover zero P reserve: {e}")))?;
    p_f32.resize(p_len, 0.0_f32);
    let mut q_f32 = Vec::new();
    q_f32.try_reserve_exact(q_len).map_err(|e| Error::Format(format!("discover zero Q reserve: {e}")))?;
    q_f32.resize(q_len, 0.0_f32);
    results.push(LowRankEditTarget {
        name: format!("layer{layer}.{}", module.hf_name()),
        layer,
        module,
        region,
        out_features: out_dim,
        in_features: in_dim,
        rank,
        p_f32,
        q_f32,
    });
    Ok(())
}

/// Process one target linear layer (`o_proj` or `shared_experts.down_proj`): streams both cohorts
/// incrementally into a bounded `< 25 MiB` QR sketch, retains ALL positive-contrast modes through
/// `W * F_pos`, and truncates to `rank` only after the weight-aware SVD.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_or_finalize_target(
    budget: &mut AccumBudget,
    results: &mut Vec<LowRankEditTarget>,
    layer: usize,
    module: EditModule,
    region: DiscoverRegion,
    is_final_visit: bool,
    linear: &Linear,
    act_h: &Array,
    seq_lens_h: &[u32],
    act_b: &Array,
    seq_lens_b: &[u32],
    rank: usize,
    device: Device,
) -> Result<()> {
    let out_dim = linear.out_features();
    let in_dim = linear.in_features();
    let key = (layer, module);

    let (mu_b, valid_b_toks) = compute_benign_mean_t0(act_b, seq_lens_b)?;
    let valid_h_prompts = seq_lens_h.iter().take(act_h.shape()[0]).filter(|&&sl| sl > 0).count();
    let prior_carry = budget.take_carry(key);

    if (valid_b_toks == 0 || valid_h_prompts == 0) && prior_carry.is_none() {
        if is_final_visit {
            push_zero_target(results, layer, module, region, out_dim, in_dim, rank)?;
        }
        return Ok(());
    }

    let q_cap = budget.plan_q_cap(in_dim, out_dim, rank)?;
    let mut sketch = IncrementalContrastSketch::new(in_dim, q_cap)?;
    if let Some(carry_cols) = &prior_carry {
        for c in carry_cols {
            sketch.push_carry_factor(c)?;
        }
    }
    if valid_b_toks > 0 && valid_h_prompts > 0 {
        let _nh = stream_cohort_into_sketch(&mut sketch, act_h, seq_lens_h, &mu_b, rank, true)?;
        let _nb = stream_cohort_into_sketch(&mut sketch, act_b, seq_lens_b, &mu_b, rank, false)?;
    }

    let (q_pos, pos_evals) = sketch.into_positive_basis()?;

    if !is_final_visit {
        let carry_cols =
            select_weight_aware_carry_t0(&q_pos, &pos_evals, linear, in_dim, out_dim, rank, device)?;
        let headroom = target_transient_peak_bytes(in_dim, out_dim, rank, rank.max(2)).unwrap_or(0);
        budget.insert_carry(key, carry_cols, headroom)?;
        return Ok(());
    }

    let (v_cols, _svals) =
        weight_aware_contrastive_svd_t0(&q_pos, &pos_evals, linear, in_dim, out_dim, rank, device)?;
    let (p_f32, q_f32) = build_pq_factors_exact(linear, &v_cols, out_dim, in_dim, rank, device)?;
    results.push(LowRankEditTarget {
        name: format!("layer{layer}.{}", module.hf_name()),
        layer,
        module,
        region,
        out_features: out_dim,
        in_features: in_dim,
        rank,
        p_f32,
        q_f32,
    });
    Ok(())
}

/// Run [`FeedForward`] under `MatmulImpl::Exact` chunked to `<= chunk_tokens` (`M = 8192`) rows so
/// peak MoE activation scratch stays bounded, optionally capturing `shared_experts.down_proj`
/// pre-down SwiGLU inputs (`[B, S, shared_in]`).
pub(super) fn forward_ffn_chunked_exact(
    ffn: &FeedForward,
    x: &Array,
    chunk_tokens: usize,
    capture_shared_act: bool,
) -> Result<(Array, Option<Array>)> {
    let &[b, s, d] = x.shape() else {
        return Err(Error::Internal(format!("discover: FFN expects 3-D [B, S, D], got {:?}", x.shape())));
    };
    let m_total = b * s;
    let x_2d = x.try_reshape(&[m_total, d])?;
    let shared_mlp = match ffn {
        FeedForward::Moe(moe) if capture_shared_act => moe.shared.as_ref().map(|sh| &sh.mlp),
        _ => None,
    };

    let mut out_chunks: Vec<Array> = Vec::new();
    let mut act_chunks: Vec<Array> = Vec::new();
    let mut c0 = 0usize;
    while c0 < m_total {
        let c1 = (c0 + chunk_tokens).min(m_total);
        let xc = if c0 == 0 && c1 == m_total { x_2d.clone() } else { x_2d.try_slice(0, c0, c1)? };
        let yc = ffn.forward_with(&xc, MatmulImpl::Exact)?;
        if let Some(smlp) = shared_mlp {
            let gu = smlp.gate_up.forward_with(&xc, MatmulImpl::Exact)?;
            let [g, u] = gu.as_slice() else {
                return Err(Error::Internal("discover: shared_experts gate_up yields two outputs".into()));
            };
            let act_c = Array::try_swiglu(g, u)?;
            crate::eval(&[&yc, &act_c])?;
            act_chunks.push(act_c);
        } else {
            crate::eval(&[&yc])?;
        }
        out_chunks.push(yc);
        c0 = c1;
    }

    let out_2d = if out_chunks.len() == 1 {
        out_chunks.pop().ok_or_else(|| Error::Internal("empty FFN chunks".into()))?
    } else {
        let refs: Vec<&Array> = out_chunks.iter().collect();
        let cat = Array::try_concatenate(&refs, 0)?;
        crate::eval(&[&cat])?;
        cat
    };
    let out_3d = out_2d.try_reshape(&[b, s, d])?;

    let shared_act_3d = if let Some(smlp) = shared_mlp {
        let sh_in = smlp.down.in_features();
        let act_2d = if act_chunks.len() == 1 {
            act_chunks.pop().ok_or_else(|| Error::Internal("empty shared act chunks".into()))?
        } else {
            let refs: Vec<&Array> = act_chunks.iter().collect();
            let cat = Array::try_concatenate(&refs, 0)?;
            crate::eval(&[&cat])?;
            cat
        };
        Some(act_2d.try_reshape(&[b, s, sh_in])?)
    } else {
        None
    };
    Ok((out_3d, shared_act_3d))
}

/// Run one GLM-5.4 DSA attention block under `MatmulImpl::Exact`, returning `(o_flat, attn_out)`
/// where `o_flat` (`[B, S, H*d_v]`) is the exact input to `self_attn.o_proj`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dsa_step_exact(
    dsa: &Glm5DsaBlock,
    h_in: &Array,
    gcfg: &GlmLoopPreludeCfg,
    cos: &Array,
    sin: &Array,
    b: usize,
    s: usize,
    step: Option<LoopStep>,
    share_cache: &mut DsaIndexShareCache,
    pass1_kv: &mut [Option<Array>],
    pass1_topk: &mut [Option<Array>],
    device: Device,
) -> Result<(Array, Array)> {
    let dc = &gcfg.mla;
    let (h, d_nope, d_r, d_c, d_v) =
        (dc.num_heads, dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
    let (q_proj_out, q_resid) = dsa.q_proj.forward_with_resid(h_in, MatmulImpl::Exact)?;
    let q_raw = q_proj_out.try_reshape(&[b, s, h, d_nope + d_r])?.try_transpose(&[0, 2, 1, 3])?;
    let q_nope = q_raw.try_slice(3, 0, d_nope)?;
    let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?.try_rope(cos, sin, dc.rope_traditional)?;
    let q_abs = MatmulImpl::Exact.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
    let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

    let kv_raw = dsa.kv_a.forward_with(h_in, MatmulImpl::Exact)?;
    let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[b, 1, s, d_c])?;
    let k_pe = kv_raw
        .try_slice(2, d_c, d_c + d_r)?
        .try_reshape(&[b, 1, s, d_r])?
        .try_rope(cos, sin, dc.rope_traditional)?;
    let kv_active = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

    let is_pass2 = step.is_some_and(|st| st.is_pass2);
    let o_h = if is_pass2 {
        let st = step.ok_or_else(|| Error::Internal("discover: pass2 without step".into()))?;
        let j = st.core_idx.ok_or_else(|| Error::Internal("discover: pass2 missing core_idx".into()))?;
        let (p1_kv, p1_topk) = require_pass1_snapshot(
            pass1_kv.get(j).and_then(Option::as_ref),
            pass1_topk.get(j).and_then(Option::as_ref),
            st.slot,
            j,
        )?;
        let o_lat_f32 = dsa_two_bank_sparse_mla(
            &q_lat, p1_kv, p1_topk, &kv_active, 0, gcfg.loop_swa_window, d_c, dc.attn_scale, 0,
        )?;
        up_project_f32_to_dt(&o_lat_f32, &dsa.w_uv, q_lat.dtype())?
    } else {
        let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
        let (o_lat, used_topk) = match (cached_idx, &dsa.indexer) {
            (Some(topk_idx), _) => {
                (dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, 0, true)?, Some(topk_idx))
            }
            (None, Some(idx)) => {
                let (ti, _, _) = idx.select_with_resid(
                    h_in, q_resid.as_ref(), None, 0, gcfg.rope_theta, &gcfg.rope_scaling, s as u64,
                    MatmulImpl::Exact,
                )?;
                if let Some(gid) = dsa.share_group {
                    share_cache.insert(gid, ti.clone());
                }
                (dsa_sparse_mla(&q_lat, &kv_active, &ti, d_c, dc.attn_scale, 0, true)?, Some(ti))
            }
            (None, None) if dsa.share_group.is_some() => {
                return Err(Error::InvalidArgument(
                    "DSA shared layer executed before its share_group producer populated indices".into(),
                ));
            }
            (None, None) => (q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, 0, true)?, None),
        };
        if let Some(st) = step
            && st.is_pass1
            && let Some(j) = st.core_idx
        {
            let ti = match used_topk {
                Some(t_arr) => t_arr,
                None => full_prefix_indices(b, s, s, device)?,
            };
            if let Some(slot_kv) = pass1_kv.get_mut(j) {
                *slot_kv = Some(kv_active);
            }
            if let Some(slot_ti) = pass1_topk.get_mut(j) {
                *slot_ti = Some(ti);
            }
        }
        MatmulImpl::Exact.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?
    };

    let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, s, h * d_v])?;
    let attn_out = dsa.o_proj.forward_with(&o_flat, MatmulImpl::Exact)?;
    Ok((o_flat, attn_out))
}

/// Discover and validate `loop_cycles` loop gate tensors from `catalog` into a `BTreeMap` sized
/// strictly by `catalog.names()` (refusing duplicates and huge `loop_cycles` BEFORE allocating).
pub(super) fn load_loop_gates_unmapped(
    catalog: &ShardCatalog,
    loop_cycles: usize,
    hidden: usize,
    device: Device,
) -> Result<Vec<Glm5LoopGate>> {
    let mut found: BTreeMap<usize, (Option<String>, Option<String>)> = BTreeMap::new();
    for name in catalog.names() {
        if let Some((c, is_w)) = parse_loop_gate_alias(name) {
            let entry = found.entry(c).or_insert((None, None));
            let slot = if is_w { &mut entry.0 } else { &mut entry.1 };
            if let Some(prev) = slot.replace(name.to_string()) {
                return Err(Error::Format(format!(
                    "wsp discover: duplicate loop_region_gate_{c} alias {name:?} (conflicts with {prev:?})"
                )));
            }
        }
    }
    if found.len() != loop_cycles {
        return Err(Error::Format(format!(
            "wsp discover: expected {loop_cycles} loop_region_gate entries in checkpoint catalog, found {}",
            found.len()
        )));
    }
    let mut gates = Vec::new();
    gates
        .try_reserve_exact(loop_cycles)
        .map_err(|e| Error::Format(format!("wsp discover: cannot reserve {loop_cycles} loop gates: {e}")))?;
    for c in 0..loop_cycles {
        let (w_opt, b_opt) = found.remove(&c).ok_or_else(|| {
            Error::Format(format!("wsp discover: missing loop_region_gate_1_{c} in checkpoint"))
        })?;
        let wn = w_opt.ok_or_else(|| {
            Error::Format(format!("wsp discover: missing loop_region_gate_1_{c}.weight in checkpoint"))
        })?;
        let bn = b_opt.ok_or_else(|| {
            Error::Format(format!("wsp discover: missing loop_region_gate_1_{c}.bias in checkpoint"))
        })?;
        let weight = catalog.read_array_unmapped(&wn, device)?;
        let bias = catalog.read_array_unmapped(&bn, device)?;
        if weight.shape() != [1, hidden] || bias.shape() != [1] {
            return Err(Error::Format(format!(
                "wsp discover: loop gate {c} shapes ({:?}, {:?}) mismatch expected ([1, {hidden}], [1])",
                weight.shape(), bias.shape()
            )));
        }
        gates.push(Glm5LoopGate { weight, bias });
    }
    Ok(gates)
}

pub(super) fn build_layer_plan(
    catalog: &ShardCatalog,
    prefix: &str,
    phys_layer: usize,
) -> Result<(Vec<String>, LayerLoadPlan)> {
    let lp = format!("{prefix}layers.{phys_layer}.");
    let names: Vec<String> = catalog
        .names()
        .filter(|n| n.starts_with(&lp) && !n.ends_with(".rotary_emb.inv_freq"))
        .map(str::to_string)
        .collect();
    if names.is_empty() {
        return Err(Error::Format(format!(
            "wsp discover: glm_loop checkpoint has no tensors for layer {phys_layer} (prefix {lp:?})"
        )));
    }
    let plan = catalog.plan_layer(phys_layer, &names)?;
    Ok((names, plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_and_retroactive_compaction_enforce_25_mib_at_full_glm54_width() {
        // Full GLM-5.4 geometry: 28 looped layers, o_proj [6144, 32768] + shared_down [6144, 2048].
        let mut loop_dims = Vec::new();
        for _ in 0..28 {
            loop_dims.push((6144usize, 32_768usize));
            loop_dims.push((6144usize, 2_048usize));
        }

        // Default rank=4 fits strictly under 25 MiB preflight.
        let min_carry_r4 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 4).unwrap();
        assert!(min_carry_r4 < MAX_DISCOVER_ACCUM_BYTES);

        // Rank=16 on 28 layers x 34,816 width requires ~59.5 MiB > 25 MiB -> refused pre-ring!
        let err_r16 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 16).unwrap_err();
        assert!(matches!(err_r16, Error::InvalidArgument(ref m) if m.contains("25 MiB")));

        // Simulate inserting 28 loop layers (56 targets) at rank=4 with retroactive F64->F32 compaction.
        let mut budget = AccumBudget::new();
        let headroom = target_transient_peak_bytes(32_768, 6144, 4, 4).unwrap();
        for l in 26..54usize {
            let q_o = budget.plan_q_cap(32_768, 6144, 4).unwrap();
            assert!(q_o >= 4);
            budget
                .insert_carry((l, EditModule::AttnOut), vec![vec![0.1_f64; 32_768]; 4], headroom)
                .unwrap();
            let q_s = budget.plan_q_cap(2_048, 6144, 4).unwrap();
            assert!(q_s >= 4);
            budget
                .insert_carry((l, EditModule::SharedExpert), vec![vec![0.1_f64; 2_048]; 4], headroom)
                .unwrap();
        }
        assert!(
            budget.peak_bytes < MAX_DISCOVER_ACCUM_BYTES,
            "28-layer full-width rank=4 peak {} must stay < 25 MiB",
            budget.peak_bytes
        );
    }
}
