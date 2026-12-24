//! Streaming per-layer execution, bounded `< 25 MiB` feature-strip Gram-space accumulator with
//! column-by-column retroactive `F64 -> F32` carry compaction, and catalog loop-gate validation for
//! [`super::discover::run_streaming_discover_dir`] (`approved-spec.md` Slice 3).

use super::discover_format::{DiscoverRegion, LowRankEditTarget, MAX_DISCOVER_ACCUM_BYTES};
use super::discover_svd::{
    CarrySketch, GramSolveOutcome, HostBudgetTracker, StripBatch, build_pq_factors_exact,
    gram_transient_peak_bytes, solve_gram_contrastive_t0,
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
use crate::{Array, Device, Error, MatmulImpl, Result};
use std::collections::BTreeMap;

/// Pre-ring accumulator budget check: verifies minimum `F32` loop carry across all looped targets
/// plus exact worst-case simultaneous feature-strip Gram/SVD transient workspace (including
/// `seq_len` / strip readback, `N x N` Gram/Jacobi, `F_pos` micro-batch, `C_full`, `V_r`/`P`, and
/// carry compaction scratch) fits strictly within `25 MiB` (`MAX_DISCOVER_ACCUM_BYTES`), returning
/// `Error::InvalidArgument` BEFORE `StreamRing::open` if not.
pub(super) fn preflight_discover_accum_budget(
    loop_target_dims: &[(usize, usize)],
    all_target_dims: &[(usize, usize)],
    rank: usize,
    bh: usize,
    bb: usize,
    seq_len: usize,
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
    let mut max_transient = 0usize;
    for &(out_d, in_d) in all_target_dims {
        let tr = gram_transient_peak_bytes(in_d, out_d, rank, bh, bb, seq_len)
            .ok_or_else(|| Error::InvalidArgument("wsp discover: transient workspace size overflow".into()))?;
        max_transient = max_transient.max(tr);
    }
    let min_total = min_loop_carry
        .checked_add(max_transient)
        .ok_or_else(|| Error::InvalidArgument("wsp discover: accumulator budget overflow".into()))?;
    if min_total >= MAX_DISCOVER_ACCUM_BYTES {
        return Err(Error::InvalidArgument(format!(
            "wsp discover: rank={rank} requires at least {min_total} accumulator bytes ({min_loop_carry} loop carry + {max_transient} transient) >= {} byte (25 MiB) budget",
            MAX_DISCOVER_ACCUM_BYTES
        )));
    }
    Ok(min_loop_carry)
}

/// Live host-RAM budget tracker accounting for all stored loop carries, any active Pass-2 carry
/// borrowed by the current target, conversion scratch, and every live transient solver allocation.
pub(super) struct AccumBudget {
    carry: BTreeMap<(usize, EditModule), CarrySketch>,
    carry_bytes: usize,
    active_carry_bytes: usize,
    transient_bytes: usize,
    pub(super) peak_bytes: usize,
}

impl AccumBudget {
    pub(super) fn new() -> Self {
        Self {
            carry: BTreeMap::new(),
            carry_bytes: 0,
            active_carry_bytes: 0,
            transient_bytes: 0,
            peak_bytes: 0,
        }
    }

    #[inline]
    fn live_total(&self) -> usize {
        self.carry_bytes
            .saturating_add(self.active_carry_bytes)
            .saturating_add(self.transient_bytes)
    }

    #[inline]
    fn record_peak(&mut self, bytes: usize) {
        if bytes > self.peak_bytes {
            self.peak_bytes = bytes;
        }
    }

    /// Retroactively compact stored `CarrySketch::F64` entries to `F32` one entry (and one column)
    /// at a time in deterministic key order until `carry_bytes + needed_non_carry < 25 MiB`,
    /// failing closed BEFORE allocating if compaction scratch would reach `25 MiB`.
    fn compact_for(&mut self, needed_non_carry: usize) -> Result<()> {
        if self.carry_bytes.saturating_add(needed_non_carry) < MAX_DISCOVER_ACCUM_BYTES {
            return Ok(());
        }
        let current_non_carry = self.active_carry_bytes.saturating_add(self.transient_bytes);
        for sk in self.carry.values_mut() {
            let col_scratch = sk.col_f32_scratch_bytes();
            if col_scratch == 0 {
                continue;
            }
            let during = self
                .carry_bytes
                .saturating_add(current_non_carry)
                .saturating_add(col_scratch);
            if during >= MAX_DISCOVER_ACCUM_BYTES {
                return Err(Error::InvalidArgument(format!(
                    "wsp discover: carry compaction scratch {during} reaches {} byte (25 MiB) budget",
                    MAX_DISCOVER_ACCUM_BYTES
                )));
            }
            if during > self.peak_bytes {
                self.peak_bytes = during;
            }
            let freed = sk.compact_to_f32_col_by_col()?;
            self.carry_bytes = self.carry_bytes.saturating_sub(freed);
            if self.carry_bytes.saturating_add(needed_non_carry) < MAX_DISCOVER_ACCUM_BYTES {
                break;
            }
        }
        Ok(())
    }

    /// Take Pass-1 carry for `key` by value, transferring its footprint from `carry_bytes` to
    /// `active_carry_bytes` until the caller explicitly releases it after dropping the carry.
    fn take_active_carry(&mut self, key: (usize, EditModule)) -> Option<CarrySketch> {
        let sk = self.carry.remove(&key)?;
        let b = sk.byte_len();
        self.carry_bytes = self.carry_bytes.saturating_sub(b);
        self.active_carry_bytes = self.active_carry_bytes.saturating_add(b);
        self.record_peak(self.live_total());
        Some(sk)
    }

    fn release_active_carry(&mut self, carry: Option<CarrySketch>) {
        if let Some(sk) = carry {
            let b = sk.byte_len();
            drop(sk);
            self.active_carry_bytes = self.active_carry_bytes.saturating_sub(b);
        }
    }

    /// Store Pass-1 `cols` (`f64`, already accounted for inside `self.transient_bytes`) into
    /// `self.carry` as `F64` or column-by-column compacted `F32`, releasing `cols` from
    /// `self.transient_bytes` and enforcing `< MAX_DISCOVER_ACCUM_BYTES`.
    pub(super) fn insert_carry(
        &mut self,
        key: (usize, EditModule),
        cols: Vec<Vec<f64>>,
        reserved_headroom: usize,
        already_in_transient: bool,
    ) -> Result<()> {
        if let Some(old) = self.carry.remove(&key) {
            self.carry_bytes = self.carry_bytes.saturating_sub(old.byte_len());
        }
        let f64_bytes: usize = cols.iter().map(|c| c.len() * 8).sum();
        let f32_bytes = f64_bytes / 2;
        let col_scratch = cols.first().map_or(0, |c| c.len() * 4);
        let limit = MAX_DISCOVER_ACCUM_BYTES.saturating_sub(reserved_headroom);

        let sketch = if self.carry_bytes.saturating_add(f64_bytes) < limit {
            CarrySketch::F64(cols)
        } else {
            let needed = f32_bytes.saturating_add(reserved_headroom).max(
                self.active_carry_bytes
                    .saturating_add(self.transient_bytes)
                    .saturating_add(col_scratch),
            );
            self.compact_for(needed)?;
            // Convert column-by-column using fallible reserve, checking `< 25 MiB` BEFORE each alloc.
            let mut f32_cols = Vec::with_capacity(cols.len());
            let mut rem_f64 = f64_bytes;
            let mut built_f32 = 0usize;
            for col in cols {
                let c_f64 = col.len() * 8;
                let c_f32 = col.len() * 4;
                let base_tr = if already_in_transient {
                    self.transient_bytes.saturating_sub(f64_bytes)
                } else {
                    self.transient_bytes
                };
                let during = self
                    .carry_bytes
                    .saturating_add(self.active_carry_bytes)
                    .saturating_add(base_tr)
                    .saturating_add(rem_f64)
                    .saturating_add(built_f32)
                    .saturating_add(c_f32);
                if during >= MAX_DISCOVER_ACCUM_BYTES {
                    return Err(Error::InvalidArgument(format!(
                        "wsp discover: carry compaction {during} reaches {} byte (25 MiB) budget",
                        MAX_DISCOVER_ACCUM_BYTES
                    )));
                }
                self.record_peak(during);
                let mut c32 = Vec::new();
                c32.try_reserve_exact(col.len()).map_err(|e| {
                    Error::Format(format!("wsp discover: cannot reserve carry f32 ({}): {e}", col.len()))
                })?;
                for v in col {
                    c32.push(v as f32);
                }
                rem_f64 = rem_f64.saturating_sub(c_f64);
                built_f32 = built_f32.saturating_add(c_f32);
                f32_cols.push(c32);
            }
            CarrySketch::F32(f32_cols)
        };

        if already_in_transient {
            self.transient_bytes = self.transient_bytes.saturating_sub(f64_bytes);
        }
        let added = sketch.byte_len();
        let next_carry = self.carry_bytes.saturating_add(added);
        let total = next_carry
            .saturating_add(self.active_carry_bytes)
            .saturating_add(self.transient_bytes);
        if total >= MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::InvalidArgument(format!(
                "wsp discover: loop carry accumulator {total} reaches {} byte (25 MiB) budget",
                MAX_DISCOVER_ACCUM_BYTES
            )));
        }
        self.carry_bytes = next_carry;
        self.record_peak(self.live_total());
        self.carry.insert(key, sketch);
        Ok(())
    }
}

impl HostBudgetTracker for AccumBudget {
    fn reserve_transient(&mut self, bytes: usize) -> Result<()> {
        let next_non_carry = self
            .active_carry_bytes
            .saturating_add(self.transient_bytes)
            .saturating_add(bytes);
        // Proactively compact stored F64 carries before approaching the 25 MiB ceiling.
        self.compact_for(next_non_carry)?;
        let total = self.carry_bytes.saturating_add(next_non_carry);
        if total >= MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::InvalidArgument(format!(
                "wsp discover: live host accumulator {total} (carry {} + active {} + transient {}) reaches {} byte (25 MiB) budget",
                self.carry_bytes,
                self.active_carry_bytes,
                self.transient_bytes.saturating_add(bytes),
                MAX_DISCOVER_ACCUM_BYTES
            )));
        }
        self.transient_bytes = self.transient_bytes.saturating_add(bytes);
        self.record_peak(total);
        Ok(())
    }

    fn release_transient(&mut self, bytes: usize) {
        self.transient_bytes = self.transient_bytes.saturating_sub(bytes);
    }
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

/// Process one target linear layer (`o_proj` or `shared_experts.down_proj`) using the exact
/// feature-strip Gram-space algorithm under strict `< 25 MiB` live host RAM accounting.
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
    let prior_carry = budget.take_active_carry(key);
    let (batch, use_cur) = match StripBatch::from_arrays(
        act_h, seq_lens_h, act_b, seq_lens_b, prior_carry.as_ref(), in_dim, rank,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            budget.release_active_carry(prior_carry);
            return Err(e);
        }
    };
    let bh = act_h.shape()[0];
    let bb = act_b.shape()[0];
    let s_h = act_h.shape()[1];

    if !use_cur && prior_carry.is_none() {
        if is_final_visit {
            push_zero_target(results, layer, module, region, out_dim, in_dim, rank)?;
        }
        return Ok(());
    }

    let outcome = solve_gram_contrastive_t0(&batch, linear, out_dim, rank, is_final_visit, device, budget);
    drop(batch);
    // Drop prior_carry immediately once strip passes finish (before build_pq or insert_carry).
    budget.release_active_carry(prior_carry);
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => {
            budget.transient_bytes = 0;
            return Err(e);
        }
    };

    match outcome {
        GramSolveOutcome::Carry { carry_cols } => {
            let headroom =
                gram_transient_peak_bytes(in_dim, out_dim, rank, bh, bb, s_h).unwrap_or(0);
            if let Err(e) = budget.insert_carry(key, carry_cols, headroom, true) {
                budget.transient_bytes = 0;
                return Err(e);
            }
            Ok(())
        }
        GramSolveOutcome::Final { v_cols, svals } => {
            let v_bytes = v_cols.len() * in_dim * 8;
            if svals.iter().any(|s| !s.is_finite()) {
                drop(v_cols);
                budget.release_transient(v_bytes);
                return Err(Error::Format("wsp discover: non-finite singular value".into()));
            }
            let pq_res = build_pq_factors_exact(linear, &v_cols, out_dim, in_dim, rank, device, budget);
            drop(v_cols);
            budget.release_transient(v_bytes);
            let (p_f32, q_f32) = pq_res?;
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
    }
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
    fn preflight_and_full_width_128tok_28layer_accumulator_path_stay_under_25_mib() {
        // Full GLM-5.4 geometry: 28 looped layers, o_proj [6144, 32768] + shared_down [6144, 2048].
        let mut loop_dims = Vec::new();
        for _ in 0..28 {
            loop_dims.push((6144usize, 32_768usize));
            loop_dims.push((6144usize, 2_048usize));
        }

        // Default rank=4 at full 64+64 batch, 128 tokens fits strictly under 25 MiB (incl. 1 MiB W band).
        let worst_tr = gram_transient_peak_bytes(32_768, 6144, 4, 64, 64, 128).unwrap();
        assert!(
            worst_tr < 5 * 1024 * 1024,
            "GLM-5.4 worst-case TSQR+banded transient {worst_tr} must stay < 5 MiB"
        );
        let min_carry_r4 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 4, 64, 64, 128).unwrap();
        assert!(min_carry_r4 + worst_tr < MAX_DISCOVER_ACCUM_BYTES);

        // Rank=16 on 28 layers x 34,816 width requires ~59.5 MiB > 25 MiB -> refused pre-ring!
        let err_r16 = preflight_discover_accum_budget(&loop_dims, &loop_dims, 16, 64, 64, 128).unwrap_err();
        assert!(matches!(err_r16, Error::InvalidArgument(ref m) if m.contains("25 MiB")));

        // Actual accumulator-path fixture (Must-fix #2): 128 valid tokens/prompt, in_dim=32,768,
        // BF16 weight with out_dim=16 > band_rows=8 (2 bands of 1 MiB), and full 28-layer carry residency.
        let mut budget = AccumBudget::new();
        let headroom = gram_transient_peak_bytes(32_768, 6144, 4, 64, 64, 128).unwrap();
        for l in 26..54usize {
            budget
                .insert_carry((l, EditModule::AttnOut), vec![vec![0.05_f64; 32_768]; 4], headroom, false)
                .unwrap();
            budget
                .insert_carry((l, EditModule::SharedExpert), vec![vec![0.05_f64; 2_048]; 4], headroom, false)
                .unwrap();
        }
        let min_f32_carry = 28 * (32_768 + 2_048) * 4 * 4;
        assert!(
            budget.carry_bytes >= min_f32_carry && budget.carry_bytes + headroom < MAX_DISCOVER_ACCUM_BYTES,
            "28-layer carry bytes {} must stay >= {min_f32_carry} and leave transient headroom {headroom}",
            budget.carry_bytes
        );

        let (out_d, in_d, s, rank) = (16usize, 32_768usize, 128usize, 4usize);
        let mut h_vals = vec![0.0_f32; s * in_d];
        let mut b_vals = vec![0.0_f32; s * in_d];
        for t in 0..s {
            h_vals[t * in_d + (t % 4)] = 1.5_f32 + (t as f32) * 0.01;
            h_vals[t * in_d + 32_760 + (t % 4)] = -0.75_f32;
            b_vals[t * in_d + 16_384 + (t % 4)] = 0.25_f32;
        }
        let act_h = Array::from_slice(&h_vals, &[1, s, in_d], Device::Cpu).unwrap();
        let act_b = Array::from_slice(&b_vals, &[1, s, in_d], Device::Cpu).unwrap();
        let mut w_vals = vec![0.0_f32; out_d * in_d];
        for r in 0..out_d {
            w_vals[r * in_d + (r % 4)] = 1.0_f32 + (r as f32) * 0.125;
            w_vals[r * in_d + 32_760 + (r % 4)] = 2.0_f32 - (r as f32) * 0.0625;
        }
        let w_bf16 = Array::from_slice(&w_vals, &[out_d, in_d], Device::Cpu)
            .unwrap()
            .try_astype(crate::Dtype::BF16)
            .unwrap();
        crate::eval(&[&w_bf16]).unwrap();
        let lin = Linear::Dense { w: w_bf16.clone(), bias: None };
        let mut results = Vec::new();
        accumulate_or_finalize_target(
            &mut budget, &mut results, 53, EditModule::AttnOut, DiscoverRegion::Loop, true,
            &lin, &act_h, &[128], &act_b, &[128], rank, Device::Cpu,
        )
        .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(budget.transient_bytes, 0, "transient bytes must return to 0 after finalize");
        assert_eq!(budget.active_carry_bytes, 0, "active carry must drop after finalize");
        assert!(
            budget.peak_bytes < MAX_DISCOVER_ACCUM_BYTES,
            "real 128-tok x 32,768-wide BF16 banded + 28-layer carry peak {} must stay < 25 MiB",
            budget.peak_bytes
        );
        // Verify 0-ULP parity of banded BF16 projection against unbanded F32 Exact matmul.
        let w_ref = w_bf16.try_astype(crate::Dtype::F32).unwrap();
        let q_arr = Array::from_slice(&results[0].q_f32, &[in_d, rank], Device::Cpu).unwrap();
        let p_ref = MatmulImpl::Exact.matmul(&w_ref, &q_arr).unwrap();
        crate::eval(&[&p_ref]).unwrap();
        let ref_bits: Vec<u32> = p_ref
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| (if v == 0.0 { 0.0_f32 } else { -v }).to_bits())
            .collect();
        let got_bits: Vec<u32> = results[0].p_f32.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, ref_bits, "banded BF16 projection must match unbanded F32 Exact 0-ULP");
    }
}
