//! Streaming covariance accumulator (`wsp build-cov`) producing `.cov` (`RMXWCOV\0` v1) caches:
//! - Dense `down_proj` (`wsp-cov-dense-mm32-v1`): strip-triangular T2 `try_matmul_f32` over
//!   `strip_rows in {1024, 512, 256, 128, 64}` (`0-ULP` strip-height invariant).
//! - MoE `down_exps[e]` (`wsp-cov-moe-f64-v1`): T0 host `f64` token-then-slot accumulation with
//!   `sigmoid_pre_input` double-weight guard (`r_eff = 1.0` when true).

use super::cov::{
    ALGO_DENSE_MM32, ALGO_MOE_F64, COV_MAX_DIM, COV_MICROBATCH_TOKENS, COV_TILE_BYTES,
    CovHeader, CovStreamingWriter, checked_num_tiles, cov_corpus_sha256,
};
use super::mutate::check_wsp_supported;
use super::state::MISSING_W0_IDENTITY_ERR;
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel};
use crate::preflight::{self, Facts, Need};
use crate::steer::MlpActivationKind;
use crate::{Array, Device, Dtype, Error, Result};
use reference::cholesky::{NB, PackedTileCholesky};
use std::path::Path;

/// Strip-height candidates for Dense `down_proj` T2 `try_matmul_f32` Gram accumulation.
pub const WSP_COV_STRIP_CANDIDATES: [usize; 5] = [1024, 512, 256, 128, 64];

/// Per-layer packed Gram threshold (`512 MiB`) at which adaptive `--layer-chunk` defaults to `1`.
const ADAPTIVE_CHUNK_ONE_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;

/// Target family selector for `wsp build-cov`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CovTargetMode {
    Dense,
    Moe,
    Auto,
}

/// Configuration for [`build_cov_cache`].
#[derive(Clone, Debug)]
pub struct CovBuildConfig {
    pub target_mode: CovTargetMode,
    pub layers: Option<Vec<usize>>,
    pub layer_chunk: Option<usize>,
    pub ctx: usize,
    pub max_tokens: Option<usize>,
    pub strip_budget_override: Option<u64>,
    pub skip_preflight: bool,
}

impl Default for CovBuildConfig {
    fn default() -> Self {
        Self {
            target_mode: CovTargetMode::Auto,
            layers: None,
            layer_chunk: None,
            ctx: COV_MICROBATCH_TOKENS,
            max_tokens: None,
            strip_budget_override: None,
            skip_preflight: false,
        }
    }
}

/// Summary returned by [`build_cov_cache`].
#[derive(Clone, Debug)]
pub struct CovBuildReport {
    pub header: CovHeader,
    pub effective_layer_chunk: usize,
    pub strip_rows: usize,
}

/// Deterministically select `strip_rows in {1024, 512, 256, 128, 64}` for `[strip_rows, d_ff] f32`.
pub fn select_wsp_cov_strip_rows(
    d_ff: usize,
    budget_bytes: u64,
) -> Result<(usize, Option<String>)> {
    let bytes_for = |s: usize| -> u64 { (s as u64).saturating_mul(d_ff as u64).saturating_mul(4) };
    let initial = WSP_COV_STRIP_CANDIDATES[0];
    for &cand in &WSP_COV_STRIP_CANDIDATES {
        if bytes_for(cand) <= budget_bytes {
            let note = (cand < initial).then(|| {
                format!(
                    "wsp build-cov: note: reducing gram strip_rows from {initial} to {cand} to fit preflight buffer budget"
                )
            });
            return Ok((cand, note));
        }
    }
    Err(Error::Unsupported(format!(
        "wsp build-cov: strip buffer [64, {d_ff}] f32 exceeds device allocation limit"
    )))
}

/// Adaptive `--layer-chunk` default and hard width caps (`approved-spec.md` §2.1).
pub fn resolve_cov_layer_chunk(
    per_layer_bytes: u64,
    max_dim: usize,
    num_layers: usize,
    requested: Option<usize>,
) -> Result<usize> {
    if num_layers == 0 {
        return Err(Error::InvalidArgument("model has zero layers".into()));
    }
    let chunk = match requested {
        Some(n) => {
            if n == 0 || n > num_layers {
                return Err(Error::InvalidArgument(format!(
                    "wsp build-cov: --layer-chunk {n} must be in 1..={num_layers}"
                )));
            }
            if max_dim >= 28_672 && n > 1 {
                return Err(Error::InvalidArgument(format!(
                    "wsp build-cov: --layer-chunk {n} exceeds maximum 1 for d_ff={max_dim} (>= 28672)"
                )));
            }
            if max_dim >= 14_336 && n > 4 {
                return Err(Error::InvalidArgument(format!(
                    "wsp build-cov: --layer-chunk {n} exceeds maximum 4 for d_ff={max_dim} (>= 14336)"
                )));
            }
            n
        }
        None => {
            let def = if per_layer_bytes >= ADAPTIVE_CHUNK_ONE_THRESHOLD_BYTES || max_dim >= 28_672 {
                1
            } else {
                2
            };
            def.min(num_layers)
        }
    };
    Ok(chunk)
}

fn non_finite_cov_err(val: f64, stage: &str, layer: usize, target: &str) -> Error {
    Error::Format(format!(
        "wsp build-cov: non-finite value ({val}) in {stage} at layer {layer} target {target}; aborting without writing cache"
    ))
}

/// Accumulate one microbatch of dense pre-`down` activations (`[B, d_ff]`) into lower-triangular
/// packed `f64` tiles via strip-triangular T2 `try_matmul_f32` (`wsp-cov-dense-mm32-v1`).
/// Bit-exact (`0-ULP`) across all `strip_rows in {1024, 512, 256, 128, 64}`.
pub fn accumulate_dense_gram_strip_t2(
    gram: &mut PackedTileCholesky,
    act: &Array,
    strip_rows: usize,
    layer: usize,
    target_name: &str,
) -> Result<()> {
    let &[b_tokens, d_ff] = act.shape() else {
        return Err(Error::InvalidArgument(format!(
            "accumulate_dense_gram_strip_t2 expects [B, d_ff], got {:?}",
            act.shape()
        )));
    };
    if d_ff != gram.dim() {
        return Err(Error::InvalidArgument(format!(
            "accumulate_dense_gram_strip_t2: act d_ff {d_ff} != gram dim {}",
            gram.dim()
        )));
    }
    if b_tokens == 0 {
        return Ok(());
    }
    if strip_rows == 0 {
        return Err(Error::InvalidArgument("strip_rows must be >= 1".into()));
    }

    let z_t = act.try_t()?.try_contiguous()?;
    let mut scratch_f32: Vec<f32> = Vec::new();
    let mut scratch_u16: Vec<u16> = Vec::new();
    let mut r0 = 0usize;
    while r0 < d_ff {
        let r1 = (r0 + strip_rows).min(d_ff);
        let a_strip = z_t.try_slice(0, r0, r1)?;
        let b_cols = z_t.try_slice(0, 0, r1)?.try_t()?;
        let g_strip = a_strip.try_matmul_f32(&b_cols)?;
        crate::eval(&[&g_strip])?;
        g_strip.read_f32_with_scratch(&mut scratch_f32, &mut scratch_u16)?;
        if let Some(&bad) = scratch_f32.iter().find(|v| !v.is_finite()) {
            return Err(non_finite_cov_err(f64::from(bad), "dense_gram_strip", layer, target_name));
        }

        let bi_start = r0 / NB;
        let bi_end = r1.div_ceil(NB);
        for bi in bi_start..bi_end {
            let ib = (d_ff - bi * NB).min(NB);
            for bj in 0..=bi {
                let jb = (d_ff - bj * NB).min(NB);
                let tile = gram.tile_mut(bi, bj);
                for r in 0..ib {
                    let i_global = bi * NB + r;
                    if i_global < r0 || i_global >= r1 {
                        continue;
                    }
                    let i_loc = i_global - r0;
                    let c_lim = if bi == bj { r + 1 } else { jb };
                    let g_row = &scratch_f32[i_loc * r1..(i_loc + 1) * r1];
                    for c in 0..c_lim {
                        let j = bj * NB + c;
                        let next = tile[r * NB + c] + f64::from(g_row[j]);
                        if !next.is_finite() {
                            return Err(non_finite_cov_err(next, "dense_gram_acc", layer, target_name));
                        }
                        tile[r * NB + c] = next;
                    }
                }
            }
        }
        r0 = r1;
    }
    Ok(())
}

/// Host T0 `f64` MoE Gram accumulator (`wsp-cov-moe-f64-v1`) in strictly ascending token-then-slot
/// `0..K` order, enforcing `r_eff = 1.0` when `sigmoid_pre_input == true` (never double-weighting).
/// Zero-fire experts remain `+0.0`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_moe_gram_t0(
    grams: &mut [PackedTileCholesky],
    idx_u32: &[u32],
    weights_f32: &[f32],
    expert_act_f32: &[f32],
    b_tokens: usize,
    top_k: usize,
    d_ff_exp: usize,
    sigmoid_pre_input: bool,
    layer: usize,
) -> Result<()> {
    let n_slots = b_tokens
        .checked_mul(top_k)
        .ok_or_else(|| Error::InvalidArgument("MoE Gram b_tokens * top_k overflow".into()))?;
    if idx_u32.len() != n_slots
        || weights_f32.len() != n_slots
        || expert_act_f32.len() != n_slots.saturating_mul(d_ff_exp)
    {
        return Err(Error::InvalidArgument(
            "accumulate_moe_gram_t0: slice shape mismatch".into(),
        ));
    }
    for t in 0..b_tokens {
        for s in 0..top_k {
            let flat = t * top_k + s;
            let e = idx_u32[flat] as usize;
            let Some(gram) = grams.get_mut(e) else {
                return Err(Error::InvalidArgument(format!(
                    "accumulate_moe_gram_t0: expert {e} out of range ({})",
                    grams.len()
                )));
            };
            if gram.dim() != d_ff_exp {
                return Err(Error::InvalidArgument(format!(
                    "accumulate_moe_gram_t0: expert {e} gram dim {} != {d_ff_exp}",
                    gram.dim()
                )));
            }
            let w_raw = weights_f32[flat];
            if !w_raw.is_finite() {
                return Err(non_finite_cov_err(
                    f64::from(w_raw),
                    "moe_router_weight",
                    layer,
                    "moe_down",
                ));
            }
            let act_row = &expert_act_f32[flat * d_ff_exp..(flat + 1) * d_ff_exp];
            if let Some(&bad) = act_row.iter().find(|v| !v.is_finite()) {
                return Err(non_finite_cov_err(
                    f64::from(bad),
                    "moe_expert_act",
                    layer,
                    "moe_down",
                ));
            }
            let r_eff = if sigmoid_pre_input { 1.0_f64 } else { f64::from(w_raw) };
            if r_eff <= 0.0 {
                continue;
            }
            let nt = gram.num_tile_blocks();
            for bj in 0..nt {
                let jb = (d_ff_exp - bj * NB).min(NB);
                for bi in bj..nt {
                    let ib = (d_ff_exp - bi * NB).min(NB);
                    let tile = gram.tile_mut(bi, bj);
                    for r in 0..ib {
                        let ki = f64::from(act_row[bi * NB + r]);
                        let c_lim = if bi == bj { r + 1 } else { jb };
                        for c in 0..c_lim {
                            let kj = f64::from(act_row[bj * NB + c]);
                            let prod = ki * kj;
                            let next = tile[r * NB + c] + r_eff * prod;
                            if !next.is_finite() {
                                return Err(non_finite_cov_err(
                                    next,
                                    "moe_gram_acc",
                                    layer,
                                    "moe_down",
                                ));
                            }
                            tile[r * NB + c] = next;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

enum LayerPlan {
    Dense { layer: usize, d_ff: usize },
    Moe { layer: usize, num_experts: usize, d_ff_exp: usize, target_kind: &'static str, sigmoid_pre_input: bool },
}

impl LayerPlan {
    fn layer(&self) -> usize {
        match self {
            LayerPlan::Dense { layer, .. } | LayerPlan::Moe { layer, .. } => *layer,
        }
    }

    fn dim(&self) -> usize {
        match self {
            LayerPlan::Dense { d_ff, .. } => *d_ff,
            LayerPlan::Moe { d_ff_exp, .. } => *d_ff_exp,
        }
    }

    fn packed_bytes(&self) -> Result<u64> {
        let tiles = checked_num_tiles(self.dim())? as u64;
        let per_mat = tiles
            .checked_mul(COV_TILE_BYTES)
            .ok_or_else(|| Error::InvalidArgument("cov packed_bytes overflow".into()))?;
        let count = match self {
            LayerPlan::Dense { .. } => 1u64,
            LayerPlan::Moe { num_experts, .. } => *num_experts as u64,
        };
        per_mat
            .checked_mul(count)
            .ok_or_else(|| Error::InvalidArgument("cov packed_bytes overflow".into()))
    }
}

fn plan_cov_layers(model: &LlamaModel, mode: CovTargetMode, layers: Option<&[usize]>) -> Result<Vec<LayerPlan>> {
    let n = super::detach::wsp_num_layers(model);
    let layer_list: Vec<usize> = match layers {
        Some(ls) => {
            if ls.is_empty() {
                return Err(Error::InvalidArgument("wsp build-cov: --layers must be non-empty".into()));
            }
            let mut v = ls.to_vec();
            v.sort_unstable();
            v.dedup();
            for &l in &v {
                if l >= n {
                    return Err(Error::InvalidArgument(format!(
                        "wsp build-cov: layer {l} out of range for model with {n} layers"
                    )));
                }
            }
            v
        }
        None => (0..n).collect(),
    };

    let mut plans = if let Some(nh_res) = crate::nn::probes_nh::plan_nh_cov_layers(model, mode != CovTargetMode::Moe, mode != CovTargetMode::Dense, &layer_list, layers.is_some()) {
        nh_res?.into_iter().map(|p| match p {
            crate::nn::probes_nh::NhCovPlan::Dense { layer, d_ff } => LayerPlan::Dense { layer, d_ff },
            crate::nn::probes_nh::NhCovPlan::Moe { layer, num_experts, d_ff_exp, sigmoid_pre_input } => LayerPlan::Moe { layer, num_experts, d_ff_exp, target_kind: "moe_down", sigmoid_pre_input },
        }).collect()
    } else { Vec::with_capacity(layer_list.len()) };
    for l in if model.nemotron_h.is_some() { Vec::new() } else { layer_list } {
        if let Some(ink) = &model.inkling2 {
            if mode == CovTargetMode::Dense {
                return Err(Error::InvalidArgument(format!(
                    "wsp build-cov: --target dense refused on Inkling 2 MoE layer {l}"
                )));
            }
            let Experts::Dense { w } = &ink.layers[l].moe.down else {
                return Err(Error::Unsupported(format!(
                    "wsp build-cov: layer {l} Inkling 2 MoE down requires float Experts::Dense"
                )));
            };
            let &[num_e, _, d_ff_exp] = w.shape() else {
                return Err(Error::Internal("expected 3-D expert weight".into()));
            };
            plans.push(LayerPlan::Moe {
                layer: l,
                num_experts: num_e,
                d_ff_exp,
                target_kind: "moe_down",
                sigmoid_pre_input: false,
            });
            continue;
        }
        if let Some(g4) = &model.gemma4 {
            let gl = &g4.layers[l];
            let has_moe = gl.moe.as_ref().is_some_and(|m| matches!(m.down_exps, Experts::Dense { .. }));
            let has_dense = matches!(&model.layers[l].mlp, FeedForward::Dense(m) if matches!(m.down, Linear::Dense { .. }));
            let use_moe = match mode {
                CovTargetMode::Moe => true,
                CovTargetMode::Dense => false,
                CovTargetMode::Auto => has_moe,
            };
            if use_moe {
                let Some(moe) = &gl.moe else {
                    return Err(Error::InvalidArgument(format!("layer {l} has no MoE branch")));
                };
                let Experts::Dense { w } = &moe.down_exps else {
                    return Err(Error::Unsupported(format!(
                        "wsp build-cov: layer {l} MoE down_exps is not float Experts::Dense"
                    )));
                };
                let &[num_e, _, d_ff_exp] = w.shape() else {
                    return Err(Error::Internal("expected 3-D expert weight".into()));
                };
                plans.push(LayerPlan::Moe {
                    layer: l,
                    num_experts: num_e,
                    d_ff_exp,
                    target_kind: "moe_down_parallel",
                    sigmoid_pre_input: false,
                });
            } else {
                if !has_dense {
                    return Err(Error::Unsupported(format!(
                        "wsp build-cov: layer {l} dense down_proj is not Linear::Dense"
                    )));
                }
                let FeedForward::Dense(mlp) = &model.layers[l].mlp else { unreachable!() };
                let Linear::Dense { w, .. } = &mlp.down else { unreachable!() };
                let &[_, d_ff] = w.shape() else {
                    return Err(Error::Internal("expected 2-D dense weight".into()));
                };
                plans.push(LayerPlan::Dense { layer: l, d_ff });
            }
            continue;
        }
        let ffn = super::detach::wsp_layer_ffn(model, l).ok_or_else(|| {
            Error::InvalidArgument(format!("wsp build-cov: layer {l} out of range for model with {n} layers"))
        })?;
        match ffn {
            FeedForward::Dense(mlp) => {
                if mode == CovTargetMode::Moe {
                    return Err(Error::InvalidArgument(format!(
                        "wsp build-cov: --target moe refused on dense layer {l}"
                    )));
                }
                let Linear::Dense { w, .. } = &mlp.down else {
                    return Err(Error::Unsupported(format!(
                        "wsp build-cov: layer {l} dense down_proj requires Linear::Dense"
                    )));
                };
                let &[_, d_ff] = w.shape() else {
                    return Err(Error::Internal("expected 2-D dense weight".into()));
                };
                plans.push(LayerPlan::Dense { layer: l, d_ff });
            }
            FeedForward::Moe(moe) => {
                if mode == CovTargetMode::Dense {
                    return Err(Error::InvalidArgument(format!(
                        "wsp build-cov: --target dense refused on MoE layer {l}"
                    )));
                }
                let Experts::Dense { w } = &moe.down else {
                    return Err(Error::Unsupported(format!(
                        "wsp build-cov: layer {l} MoE down requires float Experts::Dense"
                    )));
                };
                let &[num_e, _, d_ff_exp] = w.shape() else {
                    return Err(Error::Internal("expected 3-D expert weight".into()));
                };
                plans.push(LayerPlan::Moe {
                    layer: l,
                    num_experts: num_e,
                    d_ff_exp,
                    target_kind: "moe_down",
                    sigmoid_pre_input: moe.sigmoid_pre_input,
                });
            }
        }
    }
    for p in &plans {
        if p.dim() == 0 || p.dim() > COV_MAX_DIM {
            return Err(Error::InvalidArgument(format!(
                "wsp build-cov: layer {} dim {} exceeds max {COV_MAX_DIM}",
                p.layer(),
                p.dim()
            )));
        }
        let _ = checked_num_tiles(p.dim())?;
    }
    Ok(plans)
}

const COV_ADAPTER_ERR: &str =
    "wsp cov-build: active LoRA/IA³ adapter override is unsupported for base-W0 covariance cache";
const COV_MUTATED_ERR: &str =
    "wsp cov-build: WSP-mutated weights or active PLE damping overlay are unsupported for base-W0 covariance cache";

fn capture_clean_ple_overlay_gens(model: &LlamaModel) -> Result<(Option<u64>, Option<u64>)> {
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(COV_ADAPTER_ERR.into()));
    }
    if model.wsp_mutated || model.wsp_patch_digest.is_some() {
        return Err(Error::Unsupported(COV_MUTATED_ERR.into()));
    }
    let check = |tbl: &crate::ple::PleTable| -> Result<u64> {
        let (len, ver) = tbl.overlay_state();
        if len > 0 { Err(Error::Unsupported(COV_MUTATED_ERR.into())) } else { Ok(ver) }
    };
    let g4 = model.gemma4.as_ref().and_then(|g| g.ple.as_ref()).map(|p| check(&p.table)).transpose()?;
    let q4 = model.qwen4.as_ref().and_then(|q| q.ple_table.as_ref()).map(check).transpose()?;
    Ok((g4, q4))
}

/// Build a `.cov` (`RMXWCOV\0` v1) covariance cache from `tokens` for `model` and atomically write
/// it to `save_cov_path`.
pub fn build_cov_cache(
    model: &LlamaModel, tokens: &[u32], model_path: Option<&Path>, save_cov_path: &Path, active_inputs: &[&Path], cfg: &CovBuildConfig,
) -> Result<CovBuildReport> {
    build_cov_cache_with_hook(model, tokens, model_path, save_cov_path, active_inputs, cfg, None)
}

#[doc(hidden)]
pub fn build_cov_cache_with_hook(
    model: &LlamaModel, tokens: &[u32], model_path: Option<&Path>, save_cov_path: &Path, active_inputs: &[&Path], cfg: &CovBuildConfig,
    mut on_after_batch: Option<&mut dyn FnMut(usize)>,
) -> Result<CovBuildReport> {
    check_wsp_supported(model)?;
    let start_ple_gens = capture_clean_ple_overlay_gens(model)?;
    if tokens.is_empty() {
        return Err(Error::InvalidArgument("wsp build-cov: corpus produced 0 tokens".into()));
    }
    let w0_sha256 = model
        .w0_identity()
        .ok_or_else(|| Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?
        .w0_sha256
        .clone();
    let eff_tokens: &[u32] = match cfg.max_tokens {
        Some(m) if m > 0 => &tokens[..tokens.len().min(m)],
        _ => tokens,
    };
    let plans = plan_cov_layers(model, cfg.target_mode, cfg.layers.as_deref())?;
    if plans.is_empty() {
        return Err(Error::InvalidArgument("wsp build-cov: no target layers selected".into()));
    }

    let mut max_per_layer_bytes = 0u64;
    let mut max_dim = 0usize;
    let mut max_dense_dim = 0usize;
    for p in &plans {
        max_per_layer_bytes = max_per_layer_bytes.max(p.packed_bytes()?);
        max_dim = max_dim.max(p.dim());
        if matches!(p, LayerPlan::Dense { .. }) {
            max_dense_dim = max_dense_dim.max(p.dim());
        }
    }
    let eff_chunk = resolve_cov_layer_chunk(
        max_per_layer_bytes,
        max_dim,
        plans.len(),
        cfg.layer_chunk,
    )?;

    // Upfront preflight + strip_rows selection BEFORE the first `PackedTileCholesky::new_zeroed`.
    let facts: Facts = if model.device == Device::Cpu {
        preflight::probe_cpu()
    } else {
        preflight::probe()
    };
    let max_buf = if model.device == Device::Cpu {
        u64::MAX / 4
    } else {
        crate::device_info().map_or(16 << 30, |d| d.max_buffer_length as u64)
    };
    let strip_rows = if max_dense_dim > 0 {
        let budget = cfg.strip_budget_override.unwrap_or(max_buf).min(max_buf);
        let (sr, note) = select_wsp_cov_strip_rows(max_dense_dim, budget)?;
        if let Some(msg) = note {
            eprintln!("{msg}");
        }
        sr
    } else {
        WSP_COV_STRIP_CANDIDATES[0]
    };

    let raw_weights = model_path
        .and_then(|p| preflight::estimate_weight_bytes(p).ok())
        .unwrap_or(0);
    let base_weight_bytes = raw_weights.saturating_mul(preflight::weight_multiplier());
    let chunk_gram_bytes = max_per_layer_bytes.saturating_mul(eff_chunk as u64);
    let g_strip_bytes = (strip_rows as u64)
        .saturating_mul(max_dense_dim as u64)
        .saturating_mul(4);
    let need = Need {
        base_weight_bytes,
        trainable_state_bytes: chunk_gram_bytes,
        activation_bytes: g_strip_bytes,
        pool_bytes: crate::alloc::max_cached_bytes() as u64,
    };
    preflight::run_with_facts(&need, &facts, cfg.skip_preflight, false)?;

    let mut writer = CovStreamingWriter::new(save_cov_path, active_inputs)?;
    let step_len = cfg.ctx.clamp(1, COV_MICROBATCH_TOKENS);

    for chunk in plans.chunks(eff_chunk) {
        let chunk_layers: Vec<usize> = chunk.iter().map(LayerPlan::layer).collect();
        enum ChunkAcc {
            Dense(PackedTileCholesky),
            Moe(Vec<PackedTileCholesky>),
        }
        let mut accs: Vec<ChunkAcc> = Vec::with_capacity(chunk.len());
        for p in chunk {
            match p {
                LayerPlan::Dense { d_ff, .. } => {
                    accs.push(ChunkAcc::Dense(PackedTileCholesky::new_zeroed(*d_ff)));
                }
                LayerPlan::Moe { num_experts, d_ff_exp, .. } => {
                    let mut v = Vec::with_capacity(*num_experts);
                    for _ in 0..*num_experts {
                        v.push(PackedTileCholesky::new_zeroed(*d_ff_exp));
                    }
                    accs.push(ChunkAcc::Moe(v));
                }
            }
        }

        for (batch_idx, batch) in eff_tokens.chunks(step_len).enumerate() {
            if model.active_adapter().is_some() {
                return Err(Error::Unsupported(COV_ADAPTER_ERR.into()));
            }
            if model.inkling2.is_some() {
                let slot_taps = crate::inkling2::wsp_probe::probe_inkling2_moe_cov_taps(
                    model,
                    batch,
                    &chunk_layers,
                )?;
                for tap in slot_taps {
                    let Some(pos) = chunk_layers.iter().position(|&l| l == tap.phys_layer) else {
                        continue;
                    };
                    let (
                        LayerPlan::Moe { layer, d_ff_exp, sigmoid_pre_input, .. },
                        ChunkAcc::Moe(grams),
                    ) = (&chunk[pos], &mut accs[pos])
                    else {
                        return Err(Error::Internal(
                            "wsp build-cov: tap kind mismatch against layer plan".into(),
                        ));
                    };
                    let &[b_tok, top_k] = tap.w_eff.shape() else {
                        return Err(Error::Internal("expected 2-D MoE router weights".into()));
                    };
                    let idx_u32 = tap.idx.to_bits()?;
                    let w_f32 = tap.w_eff.try_astype(Dtype::F32)?.to_vec()?;
                    let act_f32 = tap.act.try_astype(Dtype::F32)?.to_vec()?;
                    accumulate_moe_gram_t0(
                        grams,
                        &idx_u32,
                        &w_f32,
                        &act_f32,
                        b_tok,
                        top_k,
                        *d_ff_exp,
                        *sigmoid_pre_input,
                        *layer,
                    )?;
                }
            } else {
                let taps = super::probe_mlp_activations(model, batch, &chunk_layers, None, eff_chunk)?;
                for ((plan, acc), tap) in chunk.iter().zip(accs.iter_mut()).zip(taps.iter()) {
                    match (plan, acc, &tap.kind) {
                        (
                            LayerPlan::Dense { layer, .. },
                            ChunkAcc::Dense(gram),
                            MlpActivationKind::Dense { act }
                            | MlpActivationKind::Gemma4Parallel { dense_act: act, .. },
                        ) => {
                            accumulate_dense_gram_strip_t2(gram, act, strip_rows, *layer, "dense_mlp")?;
                        }
                        (
                            LayerPlan::Moe { layer, d_ff_exp, sigmoid_pre_input, .. },
                            ChunkAcc::Moe(grams),
                            MlpActivationKind::Moe { idx, weights, expert_act, .. }
                            | MlpActivationKind::Gemma4Parallel { idx, weights, expert_act, .. },
                        ) => {
                            let &[b_tok, top_k] = weights.shape() else {
                                return Err(Error::Internal("expected 2-D MoE router weights".into()));
                            };
                            let idx_u32 = idx.to_bits()?;
                            let w_f32 = weights.try_astype(Dtype::F32)?.to_vec()?;
                            let act_f32 = expert_act.try_astype(Dtype::F32)?.to_vec()?;
                            accumulate_moe_gram_t0(
                                grams,
                                &idx_u32,
                                &w_f32,
                                &act_f32,
                                b_tok,
                                top_k,
                                *d_ff_exp,
                                *sigmoid_pre_input,
                                *layer,
                            )?;
                        }
                        _ => {
                            return Err(Error::Internal(
                                "wsp build-cov: tap kind mismatch against layer plan".into(),
                            ));
                        }
                    }
                }
            }
            if let Some(hook) = on_after_batch.as_deref_mut() {
                hook(batch_idx);
            }
        }

        for (plan, acc) in chunk.iter().zip(accs) {
            match (plan, acc) {
                (LayerPlan::Dense { layer, .. }, ChunkAcc::Dense(gram)) => {
                    writer.push_entry(*layer, "dense_mlp", None, ALGO_DENSE_MM32, &gram)?;
                }
                (LayerPlan::Moe { layer, target_kind, .. }, ChunkAcc::Moe(grams)) => {
                    for (e, gram) in grams.iter().enumerate() {
                        writer.push_entry(*layer, target_kind, Some(e), ALGO_MOE_F64, gram)?;
                    }
                }
                _ => unreachable!(),
            }
        }
        crate::alloc::clear_cache();
    }

    if capture_clean_ple_overlay_gens(model)? != start_ple_gens {
        return Err(Error::Unsupported(COV_MUTATED_ERR.into()));
    }
    let corpus_sha = cov_corpus_sha256(eff_tokens, cfg.ctx, cfg.max_tokens);
    let header = writer.finish(
        save_cov_path,
        &w0_sha256,
        &corpus_sha,
        eff_tokens.len() as u64,
        active_inputs,
    )?;
    Ok(CovBuildReport {
        header,
        effective_layer_chunk: eff_chunk,
        strip_rows,
    })
}
