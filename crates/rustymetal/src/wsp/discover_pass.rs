//! Streaming per-layer execution and bounded `< 25 MiB` contrastive accumulator helpers for
//! [`super::discover::run_streaming_discover_dir`] (`approved-spec.md` Slice 3).

use super::discover_format::{DiscoverRegion, LowRankEditTarget, MAX_DISCOVER_ACCUM_BYTES};
use super::discover_svd::{
    apply_linear_cols_exact, build_pq_factors_exact, compress_input_sketch_t0,
    contrastive_lowrank_svd_t0, positive_contrast_input_factors_t0,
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
use reference::ops::sqrt_f64;
use std::collections::BTreeMap;

/// Maximum number of contrastive sample columns retained transiently per active layer (`<= 64`).
const MAX_CONTRASTIVE_SAMPLES: usize = 64;
/// Threshold above which Pass-1 -> Pass-2 loop carry sketches compact to F32 to stay `< 25 MiB`.
const F64_CARRY_SOFT_LIMIT_BYTES: usize = 16 * 1024 * 1024;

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

    fn to_f64_cols(&self) -> Vec<Vec<f64>> {
        match self {
            CarrySketch::F64(cols) => cols.clone(),
            CarrySketch::F32(cols) => {
                cols.iter().map(|c| c.iter().map(|&v| f64::from(v)).collect()).collect()
            }
        }
    }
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

    fn observe_transient(&mut self, transient_bytes: usize) -> Result<()> {
        let total = self.carry_bytes.saturating_add(transient_bytes);
        if total > self.peak_bytes {
            self.peak_bytes = total;
        }
        if total > MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::Unsupported(format!(
                "wsp discover: accumulator RAM {total} exceeds {} byte (25 MiB) budget",
                MAX_DISCOVER_ACCUM_BYTES
            )));
        }
        Ok(())
    }

    fn take_carry(&mut self, key: (usize, EditModule)) -> Option<Vec<Vec<f64>>> {
        let sk = self.carry.remove(&key)?;
        self.carry_bytes = self.carry_bytes.saturating_sub(sk.byte_len());
        Some(sk.to_f64_cols())
    }

    fn insert_carry(&mut self, key: (usize, EditModule), cols: Vec<Vec<f64>>) -> Result<()> {
        if let Some(old) = self.carry.remove(&key) {
            self.carry_bytes = self.carry_bytes.saturating_sub(old.byte_len());
        }
        let f64_bytes: usize = cols.iter().map(|c| c.len() * 8).sum();
        let sketch = if self.carry_bytes.saturating_add(f64_bytes) <= F64_CARRY_SOFT_LIMIT_BYTES {
            CarrySketch::F64(cols)
        } else {
            let compact: Vec<Vec<f32>> =
                cols.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect();
            CarrySketch::F32(compact)
        };
        let added = sketch.byte_len();
        let next = self.carry_bytes.saturating_add(added);
        if next > MAX_DISCOVER_ACCUM_BYTES {
            return Err(Error::Unsupported(format!(
                "wsp discover: loop carry accumulator {next} exceeds {} byte (25 MiB) budget",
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

/// Extract benign global token mean `μ_b ∈ R^{in_dim}` in T0 `f64`, reading one prompt at a time
/// so transient host memory stays `<= S * in_dim * 4` bytes.
fn compute_benign_mean_t0(act_b: &Array, seq_lens_b: &[u32]) -> Result<Vec<f64>> {
    let &[bb, s, dim] = act_b.shape() else {
        return Err(Error::Internal(format!("discover: expected 3-D benign act, got {:?}", act_b.shape())));
    };
    let mut sum = vec![0.0_f64; dim];
    let mut total_toks = 0usize;
    for (r, &sl) in seq_lens_b.iter().enumerate().take(bb) {
        let valid = (sl as usize).clamp(1, s);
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
    Ok(sum)
}

/// Extract up to `MAX_CONTRASTIVE_SAMPLES` mean-centered displacement columns `Δx = x - μ_b` in
/// T0 `f64` for a batch `act` (`[B, S, dim]`). When `B < min_cols`, splits valid tokens of each
/// prompt into contiguous chunks so small batches can still populate rank `r` deterministically.
fn extract_centered_cols_t0(
    act: &Array,
    seq_lens: &[u32],
    mu_b: &[f64],
    min_cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let &[b, s, dim] = act.shape() else {
        return Err(Error::Internal(format!("discover: expected 3-D act, got {:?}", act.shape())));
    };
    let target_cols = min_cols.clamp(1, MAX_CONTRASTIVE_SAMPLES);
    let splits_per_prompt = if b >= target_cols { 1 } else { target_cols.div_ceil(b) };

    let mut cols: Vec<Vec<f64>> = Vec::new();
    let max_prompts = b.min(MAX_CONTRASTIVE_SAMPLES);
    for (r, &sl) in seq_lens.iter().enumerate().take(max_prompts) {
        let valid = (sl as usize).clamp(1, s);
        let row = act.try_slice(0, r, r + 1)?.try_slice(1, 0, valid)?.try_astype(Dtype::F32)?;
        crate::eval(&[&row])?;
        let vals = row.to_vec()?;
        let chunks = splits_per_prompt.min(valid);
        for c in 0..chunks {
            if cols.len() >= MAX_CONTRASTIVE_SAMPLES {
                break;
            }
            let t0 = (c * valid) / chunks;
            let t1 = ((c + 1) * valid) / chunks;
            let cnt = t1.saturating_sub(t0);
            if cnt == 0 {
                continue;
            }
            let inv = 1.0_f64 / (cnt as f64);
            let mut mean = vec![0.0_f64; dim];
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
            cols.push(mean);
        }
    }
    Ok(cols)
}

/// Process one target linear layer (`o_proj` or `shared_experts.down_proj`): either accumulate its
/// Pass-1 positive-contrast carry sketch or finalize `(P, Q)` via T0 `f64` SVD + `Exact` matmul.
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
    let mu_b = compute_benign_mean_t0(act_b, seq_lens_b)?;
    let dx_h = extract_centered_cols_t0(act_h, seq_lens_h, &mu_b, rank)?;
    let dx_b = extract_centered_cols_t0(act_b, seq_lens_b, &mu_b, rank)?;
    budget.observe_transient((dx_h.len() + dx_b.len()) * in_dim * 8)?;
    let cur_pos = positive_contrast_input_factors_t0(&dx_h, &dx_b, in_dim, rank)?;
    let key = (layer, module);

    if !is_final_visit {
        let mut combined = budget.take_carry(key).unwrap_or_default();
        combined.extend(cur_pos);
        budget.observe_transient(combined.len() * in_dim * 8)?;
        let sketch = if combined.len() <= rank {
            combined
        } else {
            compress_input_sketch_t0(&combined, in_dim, rank)?
        };
        budget.insert_carry(key, sketch)?;
        return Ok(());
    }

    let dx_all = match budget.take_carry(key) {
        None => cur_pos,
        Some(carry_cols) => {
            let mut merged = Vec::with_capacity(carry_cols.len() + cur_pos.len());
            let inv_sqrt2 = 1.0_f64 / sqrt_f64(2.0_f64);
            for col in carry_cols {
                merged.push(col.into_iter().map(|v| v * inv_sqrt2).collect());
            }
            for col in cur_pos {
                merged.push(col.into_iter().map(|v| v * inv_sqrt2).collect());
            }
            merged
        }
    };
    budget.observe_transient(dx_all.len() * (in_dim + out_dim) * 8)?;
    let dy_all = apply_linear_cols_exact(linear, &dx_all, in_dim, out_dim, device)?;
    let (v_cols, _svals) = contrastive_lowrank_svd_t0(&dx_all, &dy_all, in_dim, out_dim, rank)?;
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
            &q_lat,
            p1_kv,
            p1_topk,
            &kv_active,
            0,
            gcfg.loop_swa_window,
            d_c,
            dc.attn_scale,
            0,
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
                    h_in,
                    q_resid.as_ref(),
                    None,
                    0,
                    gcfg.rope_theta,
                    &gcfg.rope_scaling,
                    s as u64,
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

pub(super) fn load_loop_gates_unmapped(
    catalog: &ShardCatalog,
    loop_cycles: usize,
    hidden: usize,
    device: Device,
) -> Result<Vec<Glm5LoopGate>> {
    let mut names: Vec<(Option<String>, Option<String>)> = vec![(None, None); loop_cycles];
    for name in catalog.names() {
        if let Some((c, is_w)) = parse_loop_gate_alias(name)
            && c < loop_cycles
        {
            if is_w {
                names[c].0 = Some(name.to_string());
            } else {
                names[c].1 = Some(name.to_string());
            }
        }
    }
    let mut gates = Vec::with_capacity(loop_cycles);
    for (c, (w_opt, b_opt)) in names.into_iter().enumerate() {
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
