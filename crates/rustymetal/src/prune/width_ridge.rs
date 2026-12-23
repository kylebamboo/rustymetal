//! Dense MLP intermediate-width Delta-Ridge pruner (`rustymetal prune width-ridge`,
//! `docs/FP_CONTRACT_PRUNE.md` §5):
//! - Unconditional `new_d_ff % 256 == 0` alignment (`E3.3–E3.5`), `lambda_0 in [0.01, 0.10]`
//!   (`E3.6`), exact `2 * n_eff >= 5 * keep_dim` calibration sample floor (`E3.7`), uniform scalar
//!   `feed_forward_length` (`E3.1`, `E3.2`, `E3.8`), and `ExecMode::Exact` enforcement (`E3.13`).
//! - Deterministic preflight-selected strip-triangular `S_strip in {1024, 512, 256, 128, 64}`
//!   reusing T2 `Prim::Matmul` (`matmul_f32`) with zero new MSL (`E3.14` below `64`).
//! - T0 host `f64` Pass-1 diagonal saliency, T0 `PackedTileCholesky` Delta-Ridge solve (`NB = 64`,
//!   `R_BLK in 1..=32`, `E3.10–E3.12`, `E3.15`), single RNE `f64 -> f32 -> Dtype::store`
//!   write-back, rolling `BF16` `H_l` layer-by-layer error compensation, and streaming atomic
//!   GGUF / HF Safetensors output.

use super::reap::TokenWeight;
use super::reap_collect::filter_valid_calibration_tokens;
use super::width_ridge_inspect::{inspect_checkpoint_dense_mlp, load_calib_model_and_tokenizer};
use super::width_ridge_io::PreparedWriter;
use super::width_ridge_pass::run_width_ridge_layers;
use crate::gguf_write::InterruptScope;
use crate::hf_to_gguf::TensorHook;
use crate::nn::LlamaModel;
use crate::preflight::{self, Facts, Need};
use crate::prune_ridge::{CholeskyError, DEFAULT_R_BLK, MAX_R_BLK, NB};
use crate::{AttnImpl, Device, Error, ExecMode, MatmulImpl, Result};
use std::path::Path;

/// Unpadded calibration microbatch ceiling (`B = 512`, `docs/FP_CONTRACT_PRUNE.md` §5.1).
pub const MICROBATCH_TOKENS: usize = 512;

/// Mandatory intermediate-width alignment across all float dtypes (`Q4_K`/`Q6_K` 256-wide blocks,
/// `NB = 64` Cholesky tiles, and coalesced `float4` loads).
pub const WIDTH_ALIGNMENT: usize = 256;

/// Default scale-invariant relative damping factor `lambda_0`.
pub const DEFAULT_LAMBDA_0: f64 = 0.05;

/// Lower inclusive bound on `lambda_0` (`E3.6`).
pub const MIN_LAMBDA_0: f64 = 0.01;

/// Upper inclusive bound on `lambda_0` (`E3.6`).
pub const MAX_LAMBDA_0: f64 = 0.10;

/// Deterministic preflight strip-height candidates for strip-triangular T2 `matmul_f32` Gram.
pub const GRAM_STRIP_CANDIDATES: [usize; 5] = [1024, 512, 256, 128, 64];

/// Target intermediate width specification (`--keep-d-ff N` or `--prune-ratio F`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WidthTarget {
    /// Explicit 256-aligned width `N` in `256..=d_ff` (`E3.3`, `E3.4`).
    KeepDff(usize),
    /// Fractional prune ratio `0 < F < 1`, resolving to `floor(d_ff * (1 - F) / 256) * 256` (`E3.5`).
    PruneRatio(f64),
    /// Invalid simultaneous combination of both flags, refused with `E3.9`.
    Combined { keep_d_ff: usize, prune_ratio: f64 },
}

/// Options for [`width_ridge_dry_run_path`] and [`width_ridge_path`].
#[derive(Clone, Debug)]
pub struct WidthRidgeOptions {
    pub target: WidthTarget,
    pub lambda_0: f64,
    pub token_weight: TokenWeight,
    pub low_mem: bool,
    pub threads: usize,
    pub r_blk: usize,
    pub skip_preflight: bool,
    /// Optional explicit byte budget override for `S_strip` `[strip, |S|]` `f32` buffer selection
    /// (used by unit tests to exercise deterministic halving and `E3.14` without multi-GiB tensors).
    pub gram_strip_budget_bytes: Option<u64>,
    pub on_tensor: Option<TensorHook>,
}

impl WidthRidgeOptions {
    /// Default options for `target` (`lambda_0 = 0.05`, `TokenWeight::None`, `r_blk = 32`,
    /// `threads = available_parallelism()`).
    pub fn new(target: WidthTarget) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            target,
            lambda_0: DEFAULT_LAMBDA_0,
            token_weight: TokenWeight::None,
            low_mem: false,
            threads,
            r_blk: DEFAULT_R_BLK,
            skip_preflight: false,
            gram_strip_budget_bytes: None,
            on_tensor: None,
        }
    }
}

/// Resolved target geometry returned by `--dry-run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthRidgeDryRun {
    pub old_d_ff: usize,
    pub new_d_ff: usize,
    pub dropped_d_ff: usize,
    pub dense_layers: usize,
}

impl WidthRidgeDryRun {
    /// Verbatim `--dry-run` JSON line: `{"keep":new_d_ff,"dropped":d_ff-new_d_ff,"layers":n}`.
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"keep\":{},\"dropped\":{},\"layers\":{}}}",
            self.new_d_ff, self.dropped_d_ff, self.dense_layers
        )
    }
}

/// Execution summary returned by [`width_ridge_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WidthRidgeReport {
    pub old_d_ff: usize,
    pub new_d_ff: usize,
    pub dense_layers_pruned: usize,
    pub total_layers: usize,
    pub usable_tokens: usize,
    pub gram_strip_rows: usize,
    pub sliced_tensors: usize,
    pub copied_tensors: usize,
    pub streamed_bytes: u64,
    pub released_bytes: u64,
}

/// Validate options that do not depend on checkpoint headers (`E3.9`, `E3.6`, `E3.15`, `E3.3`).
pub fn validate_pre_load_options(opts: &WidthRidgeOptions) -> Result<()> {
    match opts.target {
        WidthTarget::Combined { .. } => {
            return Err(Error::InvalidArgument(
                "width-ridge: --keep-d-ff and --prune-ratio cannot be combined".into(),
            ));
        }
        WidthTarget::KeepDff(n) if n > 0 && !n.is_multiple_of(WIDTH_ALIGNMENT) => {
            return Err(Error::InvalidArgument(format!(
                "width-ridge: --keep-d-ff {n} is not a multiple of 256"
            )));
        }
        WidthTarget::KeepDff(_) => {}
        WidthTarget::PruneRatio(r) => {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(Error::InvalidArgument(format!(
                    "width-ridge: --prune-ratio {r} must be finite and in (0, 1)"
                )));
            }
        }
    }
    if !opts.lambda_0.is_finite() {
        return Err(Error::InvalidArgument(
            "width-ridge: --lambda0 is not finite".into(),
        ));
    }
    if !(MIN_LAMBDA_0..=MAX_LAMBDA_0).contains(&opts.lambda_0) {
        return Err(Error::InvalidArgument(format!(
            "width-ridge: --lambda0 {} is outside [0.01, 0.10]",
            opts.lambda_0
        )));
    }
    if opts.r_blk == 0 || opts.r_blk > MAX_R_BLK {
        return Err(Error::InvalidArgument(format!(
            "width-ridge: invalid row block size {} (expected 1..=32)",
            opts.r_blk
        )));
    }
    if opts.threads == 0 {
        return Err(Error::InvalidArgument(
            "width-ridge: --threads must be >= 1".into(),
        ));
    }
    Ok(())
}

/// Resolve and validate `new_d_ff` against the checkpoint's uniform `old_d_ff` (`E3.3–E3.5`, `E3.9`).
pub fn resolve_target_width(old_d_ff: usize, target: WidthTarget) -> Result<usize> {
    match target {
        WidthTarget::Combined { .. } => Err(Error::InvalidArgument(
            "width-ridge: --keep-d-ff and --prune-ratio cannot be combined".into(),
        )),
        WidthTarget::KeepDff(n) => {
            if n > 0 && !n.is_multiple_of(WIDTH_ALIGNMENT) {
                return Err(Error::InvalidArgument(format!(
                    "width-ridge: --keep-d-ff {n} is not a multiple of 256"
                )));
            }
            if !(WIDTH_ALIGNMENT..=old_d_ff).contains(&n) {
                return Err(Error::InvalidArgument(format!(
                    "width-ridge: --keep-d-ff {n} is outside 256..={old_d_ff}"
                )));
            }
            Ok(n)
        }
        WidthTarget::PruneRatio(r) => {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(Error::InvalidArgument(format!(
                    "width-ridge: --prune-ratio {r} must be finite and in (0, 1)"
                )));
            }
            let raw_blocks = ((old_d_ff as f64) * (1.0_f64 - r) / (WIDTH_ALIGNMENT as f64)).floor();
            let blocks = if raw_blocks.is_finite() && raw_blocks >= 0.0 {
                raw_blocks as usize
            } else {
                0
            };
            let new_d_ff = blocks.saturating_mul(WIDTH_ALIGNMENT).min(old_d_ff);
            if new_d_ff < WIDTH_ALIGNMENT {
                return Err(Error::InvalidArgument(format!(
                    "width-ridge: --prune-ratio {r} leaves new_d_ff {new_d_ff} below 256"
                )));
            }
            Ok(new_d_ff)
        }
    }
}

/// Enforce the exact integer calibration sample floor `2 * n_eff >= 5 * keep_dim` (`E3.7`).
pub fn validate_calibration_token_floor(n_eff: usize, keep_dim: usize) -> Result<()> {
    let lhs = 2_u128 * (n_eff as u128);
    let rhs = 5_u128 * (keep_dim as u128);
    if lhs < rhs {
        let floor = rhs.div_ceil(2);
        return Err(Error::InvalidArgument(format!(
            "width-ridge: insufficient calibration tokens: got {n_eff} usable tokens, need >= {floor} (2.5 * |S| for |S|={keep_dim})"
        )));
    }
    Ok(())
}

/// Enforce `ExecMode::Exact`, `AttnImpl::Exact`, and `MatmulImpl::Exact` (`E3.13`).
pub fn check_model_exact_contract(model: &LlamaModel) -> Result<()> {
    if model.exec_mode == ExecMode::Fast {
        return Err(Error::Unsupported(
            "width-ridge: ExecMode::Fast is outside the T2 contract; use the default Exact mode".into(),
        ));
    }
    if model.matmul_impl != MatmulImpl::Exact || model.attn_impl != AttnImpl::Exact {
        return Err(Error::Unsupported(
            "width-ridge: non-Exact matmul_impl or attn_impl is outside the T2 contract".into(),
        ));
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(
            "width-ridge: merge LoRA adapters before structural width pruning".into(),
        ));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "width-ridge: residual steering is not supported during width-ridge calibration".into(),
        ));
    }
    Ok(())
}

/// Deterministically select `S_strip in {1024, 512, 256, 128, 64}` up front so a `[strip, keep_dim]`
/// `f32` strip Gram buffer fits within `budget_bytes` (`docs/FP_CONTRACT_PRUNE.md` §5.1).
/// Returns `(strip_rows, optional_stderr_note)`, or fails closed with `E3.14` below `64`.
pub fn select_gram_strip_rows(keep_dim: usize, budget_bytes: u64) -> Result<(usize, Option<String>)> {
    let bytes_for = |strip: usize| -> u64 {
        (strip as u64).saturating_mul(keep_dim as u64).saturating_mul(4)
    };
    let initial = GRAM_STRIP_CANDIDATES[0];
    for &cand in &GRAM_STRIP_CANDIDATES {
        if bytes_for(cand) <= budget_bytes {
            let note = (cand < initial).then(|| {
                format!(
                    "width-ridge: note: reducing gram strip_rows from {initial} to {cand} to fit preflight buffer budget"
                )
            });
            return Ok((cand, note));
        }
    }
    Err(Error::Unsupported(format!(
        "width-ridge: strip buffer [64, {keep_dim}] f32 exceeds device allocation limit"
    )))
}

pub(crate) fn non_finite_err(val: f64, stage: &str, layer: usize, tensor: &str) -> Error {
    Error::Format(format!(
        "width-ridge: non-finite value ({val}) in {stage} at layer {layer} (tensor {tensor}); aborting without writing output"
    ))
}

/// Map [`CholeskyError`] from [`crate::prune_ridge::PackedTileCholesky::apply_relative_damping_t0`]
/// into canonical `E3.11` / `E3.12` [`Error`] strings.
pub fn map_cholesky_damping_err(err: CholeskyError, layer: usize, tensor_name: &str) -> Error {
    match err {
        CholeskyError::InvalidDamping { trace, .. } if !trace.is_finite() => {
            non_finite_err(trace, "gram_trace", layer, tensor_name)
        }
        CholeskyError::InvalidDamping { .. } => Error::InvalidArgument(format!(
            "width-ridge: Gram trace is zero at layer {layer} (degenerate calibration)"
        )),
        other => Error::Internal(format!("width-ridge: unexpected damping error: {other}")),
    }
}

/// Map [`CholeskyError`] from [`crate::prune_ridge::PackedTileCholesky::factorize_t0`]
/// into canonical `E3.10` [`Error`] string.
pub fn map_cholesky_factorize_err(err: CholeskyError, layer: usize) -> Error {
    match err {
        CholeskyError::NotPositiveDefinite { index, diag } => Error::InvalidArgument(format!(
            "width-ridge: Cholesky failed (NotPositiveDefinite) at layer {layer}, pivot col {index} (diag={diag:e}); increase --lambda0 or calibration tokens"
        )),
        other => Error::Internal(format!("width-ridge: unexpected factorize error: {other}")),
    }
}

/// Pass-1 T0 host `f64` diagonal saliency (`E_k = energy_sum[k] / N_valid`,
/// `w2_k = sum_m (g_m * W_down[m, k] as f64)^2`, `score_k = E_k * w2_k`), returning
/// `(keep_s_ascending, pruned_p_ascending, scores)` (`E3.11` on any non-finite value).
/// When `post_norm_gain` is `None`, `g_m = 1.0`.
#[allow(clippy::too_many_arguments)]
pub fn select_saliency_columns_t0(
    energy_sum: &[f64],
    w_down_f32: &[f32],
    d_model: usize,
    d_ff: usize,
    n_valid: usize,
    keep_dim: usize,
    layer: usize,
    tensor_name: &str,
    post_norm_gain: Option<&[f64]>,
) -> Result<(Vec<usize>, Vec<usize>, Vec<f64>)> {
    if energy_sum.len() != d_ff
        || d_model.checked_mul(d_ff) != Some(w_down_f32.len())
        || post_norm_gain.is_some_and(|g| g.len() != d_model)
        || n_valid == 0
        || keep_dim == 0
        || keep_dim > d_ff
    {
        return Err(Error::InvalidArgument(format!(
            "width-ridge: invalid saliency dimensions at layer {layer} (d_model={d_model}, d_ff={d_ff}, keep={keep_dim}, n_valid={n_valid})"
        )));
    }
    let mut w2 = vec![0.0_f64; d_ff];
    for m in 0..d_model {
        let g_m = match post_norm_gain {
            Some(g) => {
                let gm = g[m];
                if !gm.is_finite() {
                    return Err(non_finite_err(gm, "post_norm_gain", layer, tensor_name));
                }
                Some(gm)
            }
            None => None,
        };
        let row = &w_down_f32[m * d_ff..(m + 1) * d_ff];
        for k in 0..d_ff {
            let wf = f64::from(row[k]);
            if !wf.is_finite() {
                return Err(non_finite_err(wf, "down_weight", layer, tensor_name));
            }
            let gw = match g_m {
                Some(gm) => {
                    let prod = gm * wf;
                    if !prod.is_finite() {
                        return Err(non_finite_err(prod, "down_weight_norm", layer, tensor_name));
                    }
                    prod
                }
                None => wf,
            };
            let next = w2[k] + gw * gw;
            if !next.is_finite() {
                return Err(non_finite_err(next, "down_weight_norm", layer, tensor_name));
            }
            w2[k] = next;
        }
    }
    let n_f64 = n_valid as f64;
    let mut scores = Vec::with_capacity(d_ff);
    for k in 0..d_ff {
        let es = energy_sum[k];
        if !es.is_finite() {
            return Err(non_finite_err(es, "pass1_energy", layer, tensor_name));
        }
        let e_k = es / n_f64;
        let sc = e_k * w2[k];
        if !sc.is_finite() {
            return Err(non_finite_err(sc, "pass1_score", layer, tensor_name));
        }
        scores.push(sc);
    }
    let mut order: Vec<usize> = (0..d_ff).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let mut keep_s = order[..keep_dim].to_vec();
    let mut pruned_p = order[keep_dim..].to_vec();
    keep_s.sort_unstable();
    pruned_p.sort_unstable();
    Ok((keep_s, pruned_p, scores))
}

/// Inspect checkpoint headers without loading weights and return the `--dry-run` geometry.
pub fn width_ridge_dry_run_path(
    input: &Path,
    calib: &Path,
    opts: &WidthRidgeOptions,
) -> Result<WidthRidgeDryRun> {
    validate_pre_load_options(opts)?;
    let _ = std::fs::metadata(calib).map_err(|e| Error::Io(format!("{}: {e}", calib.display())))?;
    let spec = inspect_checkpoint_dense_mlp(input)?;
    let new_d_ff = resolve_target_width(spec.old_d_ff, opts.target)?;
    Ok(WidthRidgeDryRun {
        old_d_ff: spec.old_d_ff,
        new_d_ff,
        dropped_d_ff: spec.old_d_ff - new_d_ff,
        dense_layers: spec.dense_layers.len(),
    })
}

/// Exact concurrent fixed (strip-independent) Pass-2 GPU graph buffer footprint in bytes for one
/// microbatch of `b_tok` tokens (`docs/FP_CONTRACT_PRUNE.md` §5.2):
/// - Always live: `z_w` (`[B, old_d_ff] f32`) + `z_wt` (`[old_d_ff, B] f32`) + `z_st` (`[keep_dim, B] f32`).
/// - Live iff `keep_dim < old_d_ff`: `z_pt` (`[old_d_ff - keep_dim, B] f32`) + `rt` (`[B, d_model] f32`)
///   + `w_old_p_arr` (`[d_model, old_d_ff - keep_dim] f32`).
pub fn pass2_fixed_scratch_bytes(
    b_tok: usize,
    d_model: usize,
    old_d_ff: usize,
    keep_dim: usize,
) -> u64 {
    let b = b_tok as u64;
    let dm = d_model as u64;
    let old_ff = old_d_ff as u64;
    let keep_ff = keep_dim as u64;
    let base_z = b
        .saturating_mul(old_ff.saturating_mul(2).saturating_add(keep_ff))
        .saturating_mul(4);
    if keep_dim < old_d_ff {
        let n_p = (old_d_ff - keep_dim) as u64;
        let z_pt = b.saturating_mul(n_p).saturating_mul(4);
        let rt = b.saturating_mul(dm).saturating_mul(4);
        let w_old_p = dm.saturating_mul(n_p).saturating_mul(4);
        base_z.saturating_add(z_pt).saturating_add(rt).saturating_add(w_old_p)
    } else {
        base_z
    }
}

/// Convert remaining Pass-2 memory headroom (`lim - fixed`, where both `g_strip` `[strip, keep_dim]`
/// and, when `keep_dim < old_d_ff`, `rs` `[strip, d_model]` are simultaneously live in
/// `eval(&[&g_strip, &rs])`) and `max_buf` into an equivalent `[strip, keep_dim] f32` byte budget
/// for [`select_gram_strip_rows`].
pub fn auto_gram_strip_budget_bytes(
    avail_after_fixed: Option<u64>,
    max_buf: u64,
    d_model: usize,
    old_d_ff: usize,
    keep_dim: usize,
) -> u64 {
    let rs_cols = if keep_dim < old_d_ff { d_model as u64 } else { 0 };
    let g_row_bytes = (keep_dim as u64).saturating_mul(4);
    let per_strip_row_bytes = (keep_dim as u64).saturating_add(rs_cols).saturating_mul(4);
    let max_buf_for_g = if rs_cols > 0 {
        max_buf.min((max_buf / (rs_cols * 4)).saturating_mul(g_row_bytes))
    } else {
        max_buf
    };
    match avail_after_fixed {
        Some(avail) => {
            let max_rows = avail / per_strip_row_bytes.max(1);
            max_rows.saturating_mul(g_row_bytes).min(max_buf_for_g)
        }
        None => max_buf_for_g,
    }
}

fn compute_preflight_and_strip(
    input: &Path,
    device: Device,
    d_model: usize,
    old_d_ff: usize,
    keep_dim: usize,
    n_eff: usize,
    opts: &WidthRidgeOptions,
) -> Result<usize> {
    let facts: Facts = if device == Device::Cpu {
        preflight::probe_cpu()
    } else {
        preflight::probe()
    };
    let max_buf = if device == Device::Cpu {
        u64::MAX / 4
    } else {
        crate::device_info().map_or(16 << 30, |d| d.max_buffer_length as u64)
    };
    let h_l_bytes = (n_eff as u64).saturating_mul(d_model as u64).saturating_mul(2);
    let nt = keep_dim.div_ceil(NB) as u64;
    let num_tiles = nt.saturating_mul(nt + 1) / 2;
    let g_ss_bytes = num_tiles.saturating_mul((NB * NB * 8) as u64);
    let rhs_bytes = (d_model as u64).saturating_mul(keep_dim as u64).saturating_mul(8);
    let solver_host_bytes = h_l_bytes.saturating_add(g_ss_bytes).saturating_add(rhs_bytes);

    // Phase-A resident weight estimate + pool cap + all concurrent Pass-2 microbatch buffers.
    let raw_weights = preflight::estimate_weight_bytes(input)?;
    let base_weight_bytes = raw_weights.saturating_mul(preflight::weight_multiplier());
    let pool_bytes = crate::alloc::max_cached_bytes() as u64;
    let b_tok = n_eff.min(MICROBATCH_TOKENS);
    let pass2_fixed_scratch = pass2_fixed_scratch_bytes(b_tok, d_model, old_d_ff, keep_dim);
    let fixed = base_weight_bytes
        .saturating_add(solver_host_bytes)
        .saturating_add(pool_bytes)
        .saturating_add(pass2_fixed_scratch);
    let avail_after_fixed = facts
        .effective_wired_limit()
        .or(facts.physical_memory)
        .map(|lim| lim.saturating_sub(fixed));
    let auto_strip_budget =
        auto_gram_strip_budget_bytes(avail_after_fixed, max_buf, d_model, old_d_ff, keep_dim);
    let strip_budget = match opts.gram_strip_budget_bytes {
        Some(override_bytes) => override_bytes.min(max_buf),
        None => auto_strip_budget,
    };
    let (strip_rows, note) = select_gram_strip_rows(keep_dim, strip_budget)?;

    let rs_cols = if keep_dim < old_d_ff { d_model as u64 } else { 0 };
    let g_strip_bytes = (strip_rows as u64).saturating_mul(keep_dim as u64).saturating_mul(4);
    let rs_strip_bytes = (strip_rows as u64).saturating_mul(rs_cols).saturating_mul(4);
    let need = Need {
        base_weight_bytes,
        trainable_state_bytes: solver_host_bytes,
        activation_bytes: pass2_fixed_scratch
            .saturating_add(g_strip_bytes)
            .saturating_add(rs_strip_bytes),
        pool_bytes,
    };
    preflight::run_with_facts(&need, &facts, opts.skip_preflight, false)?;
    if let Some(msg) = note {
        eprintln!("{msg}");
    }
    Ok(strip_rows)
}

/// Run end-to-end dense MLP width Delta-Ridge pruning on a `.gguf` file or HF Safetensors directory
/// (`docs/FP_CONTRACT_PRUNE.md` §5).
pub fn width_ridge_path(
    input: &Path,
    output: &Path,
    calib: &Path,
    device: Device,
    opts: &WidthRidgeOptions,
) -> Result<WidthRidgeReport> {
    let _scope = InterruptScope::enter();
    validate_pre_load_options(opts)?;
    if opts.low_mem && crate::alloc::max_cached_bytes() > (256 << 20) {
        crate::alloc::set_max_cached_bytes(256 << 20);
    }

    let calib_text = std::fs::read_to_string(calib)
        .map_err(|e| Error::Io(format!("{}: {e}", calib.display())))?;
    let mut extra_canon = Vec::new();
    if let Ok(c) = std::fs::canonicalize(calib) {
        extra_canon.push(c);
    }

    let spec = inspect_checkpoint_dense_mlp(input)?;
    let new_d_ff = resolve_target_width(spec.old_d_ff, opts.target)?;
    let prepared = PreparedWriter::prepare(
        input,
        output,
        &spec,
        new_d_ff,
        &extra_canon,
        opts.on_tensor.clone(),
    )?;

    let (mut model, tok, extra_excluded) = load_calib_model_and_tokenizer(input, device)?;
    model.exec_mode = ExecMode::Exact;
    model.attn_impl = AttnImpl::Exact;
    model.matmul_impl = MatmulImpl::Exact;
    check_model_exact_contract(&model)?;

    let raw_ids = tok.encode(&calib_text, false)?;
    let valid_ids = filter_valid_calibration_tokens(&tok, &raw_ids, &extra_excluded);
    validate_calibration_token_floor(valid_ids.len(), new_d_ff)?;

    let strip_rows = compute_preflight_and_strip(
        input,
        device,
        model.config.hidden_size,
        spec.old_d_ff,
        new_d_ff,
        valid_ids.len(),
        opts,
    )?;

    let io_stats = prepared.execute(|writer| {
        run_width_ridge_layers(
            &mut model,
            &spec,
            &valid_ids,
            new_d_ff,
            strip_rows,
            opts,
            writer,
        )
    })?;

    Ok(WidthRidgeReport {
        old_d_ff: spec.old_d_ff,
        new_d_ff,
        dense_layers_pruned: spec.dense_layers.len(),
        total_layers: spec.total_layers,
        usable_tokens: valid_ids.len(),
        gram_strip_rows: strip_rows,
        sliced_tensors: io_stats.sliced_tensors,
        copied_tensors: io_stats.copied_tensors,
        streamed_bytes: io_stats.streamed_bytes,
        released_bytes: io_stats.released_bytes,
    })
}
