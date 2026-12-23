//! Streaming T0 `f64` quantisation-survival verification (`verify-quant`) and Gemma 4
//! harness helpers (`gemma4_model_turn_prefix`, multimodal mmap filter, RMSNorm key classifier).
//!
//! All T0 `f64` arithmetic uses plain IEEE-754 `+ - * /` and owned `reference::ops::sqrt_f64` /
//! `reference::rope::ln_f64` (zero platform libm `.sqrt()/.ln()/.log10()`, zero FMA).

use crate::gguf::{GgmlType, Gguf};
use crate::json;
use crate::{Dtype, Error, Result};
use reference::gguf::{GgufFormat, dequant_f32, repack};
use reference::ops::sqrt_f64;
use reference::rope::ln_f64;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Gemma 4 architecture variants for model-turn chat-template prefix selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4Variant {
    DenseE4B,
    MoE26BA4B,
    Dense31B,
}

/// Authoritative Gemma 4 assistant-turn prefix (`<|turn>model\n...`).
///
/// For `26B-A4B` and `31B` with `enable_thinking == false`, emits the **full** empty thought block
/// (`"<|turn>model\n<|channel>thought\n<channel|>"`, BOTH opening and closing `<channel|>`) so
/// teacher-forced probes never see a dangling thought channel.
pub fn gemma4_model_turn_prefix(variant: Gemma4Variant, enable_thinking: bool) -> &'static str {
    match (variant, enable_thinking) {
        (_, true) => "<|turn>model\n<|channel>thought\n",
        (Gemma4Variant::DenseE4B, false) => "<|turn>model\n",
        (Gemma4Variant::MoE26BA4B | Gemma4Variant::Dense31B, false) => {
            "<|turn>model\n<|channel>thought\n<channel|>"
        }
    }
}

/// Header-level Gemma 4 text-only safetensors key filter: skips vision/audio/multimodal projector
/// shards before touching `mmap` pages on 96 GB hosts.
pub fn should_mmap_gemma4_text_tensor(safetensor_key: &str) -> bool {
    const SKIP_PREFIXES: &[&str] = &[
        "vision_tower.",
        "model.vision_tower.",
        "multi_modal_projector.",
        "model.multi_modal_projector.",
        "audio_tower.",
        "model.audio_tower.",
    ];
    !SKIP_PREFIXES.iter().any(|p| safetensor_key.starts_with(p))
}

/// Returns `true` if `safetensor_key` is a Gemma 4 RMSNorm gain tensor (including numbered
/// `_1` / `_2` parallel-branch norms such as `post_feedforward_layernorm_1.weight`).
pub fn is_gemma4_rmsnorm_weight(safetensor_key: &str) -> bool {
    let Some(stem) = safetensor_key.strip_suffix(".weight") else {
        return false;
    };
    let leaf = stem.rsplit('.').next().unwrap_or(stem);
    leaf.contains("norm")
}

/// T0 `f64` decibel conversion `10 * log10(sig_sq / max(err_sq, 1e-30))` via owned `ln_f64`.
pub fn power_ratio_to_db_t0(sig_sq: f64, err_sq: f64) -> f64 {
    if err_sq.is_nan() {
        return f64::NAN;
    }
    let denom = if err_sq > 1e-30 { err_sq } else { 1e-30 };
    10.0_f64 * (ln_f64(sig_sq / denom) / core::f64::consts::LN_10)
}

/// Per-column quantisation-survival metrics (`whole_col_snr_db`, `edit_delta_snr_db`, `delta_cosine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnQuantAudit {
    pub whole_col_snr_db: f64,
    pub edit_delta_snr_db: f64,
    pub delta_cosine: f64,
}

/// Per-column quantisation-survival audit together with raw T0 `f64` edit-delta signal and error
/// powers (`true_delta_sq = ||dw||_2^2`, `delta_err_sq = ||dq - dw||_2^2`) for pooled
/// activation-weighted SNR (`act_edit_snr_db`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnQuantPowerAudit {
    pub audit: ColumnQuantAudit,
    pub true_delta_sq: f64,
    pub delta_err_sq: f64,
}

/// Default minimum activation-weighted pooled Edit-Delta SNR (dB) when `--imatrix` is supplied.
pub const DEFAULT_MIN_ACT_SNR_DB: f64 = 18.0;

/// Compute T0 `f64` per-column imatrix importance weight `h = in_sum2[m * K + col] / count`
/// (GGUF) or `stored[m * K + col] / ncall` (legacy `.dat`), strictly without `quant_weights`'s
/// `f32` `1.0` zero-count sentinel (`docs/FP_CONTRACT_WSP.md` §12.5).
pub fn imatrix_column_weight_t0(
    is_gguf: bool,
    in_sum2: &[f32],
    counts: &[i64],
    name: &str,
    expert: usize,
    col: usize,
    expected_cols: usize,
) -> Result<f64> {
    let oob = || {
        Error::InvalidArgument(format!(
            "verify-quant: imatrix entry {name} (expert={expert}, col={col}) out of bounds"
        ))
    };
    let non_pos = |c: i64| {
        Error::InvalidArgument(format!(
            "verify-quant: imatrix entry {name} matrix {expert} has non-positive count {c}"
        ))
    };
    let bad_w = || {
        Error::InvalidArgument(format!(
            "verify-quant: imatrix entry {name} matrix {expert} col {col} has invalid weight"
        ))
    };
    let (raw, count) = if is_gguf {
        let n_mat = counts.len();
        if n_mat == 0 || expected_cols == 0 || !in_sum2.len().is_multiple_of(n_mat) {
            return Err(oob());
        }
        let k_im = in_sum2.len() / n_mat;
        if k_im != expected_cols || expert >= n_mat || col >= k_im {
            return Err(oob());
        }
        let c = counts[expert];
        if c <= 0 {
            return Err(non_pos(c));
        }
        (f64::from(in_sum2[expert * k_im + col]), c)
    } else {
        if counts.is_empty()
            || expected_cols == 0
            || col >= expected_cols
            || !in_sum2.len().is_multiple_of(expected_cols)
        {
            return Err(oob());
        }
        let Some(idx) = expert
            .checked_mul(expected_cols)
            .and_then(|base| base.checked_add(col))
            .filter(|&i| i < in_sum2.len())
        else {
            return Err(oob());
        };
        let ncall = counts[0];
        if ncall <= 0 {
            return Err(non_pos(ncall));
        }
        (f64::from(in_sum2[idx]), ncall)
    };
    let h = raw / (count as f64);
    if !h.is_finite() || h < 0.0 {
        return Err(bad_w());
    }
    Ok(if h == 0.0 { 0.0 } else { h })
}

/// T0 `f64` streaming accumulator for pooled activation-weighted Edit-Delta SNR (`act_edit_snr_db`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ActEditSnrAccum {
    num: f64,
    den: f64,
    weight_sum: f64,
}

impl ActEditSnrAccum {
    pub const fn new() -> Self {
        Self { num: 0.0, den: 0.0, weight_sum: 0.0 }
    }

    /// Accumulate one edited column in ascending `(gguf_name, expert, col)` order.
    /// `h == 0.0` adds `+0.0` (drops the column cleanly).
    pub fn push(&mut self, h: f64, true_delta_sq: f64, delta_err_sq: f64) -> Result<()> {
        if !h.is_finite() || h < 0.0 {
            return Err(Error::InvalidArgument(
                "verify-quant: activation-weighted SNR received invalid weight".into(),
            ));
        }
        if h == 0.0 {
            self.num += 0.0;
            self.den += 0.0;
            return Ok(());
        }
        if !true_delta_sq.is_finite() || !delta_err_sq.is_finite() {
            return Err(Error::InvalidArgument(
                "verify-quant: activation-weighted SNR received non-finite column power".into(),
            ));
        }
        self.weight_sum += h;
        self.num += h * true_delta_sq;
        self.den += h * delta_err_sq;
        Ok(())
    }

    /// Finalize pooled `act_edit_snr_db = power_ratio_to_db_t0(num, den)`.
    pub fn finish_t0(&self) -> Result<f64> {
        if self.weight_sum == 0.0 {
            return Err(Error::InvalidArgument(
                "verify-quant: activation-weighted SNR has zero weight on every edited column"
                    .into(),
            ));
        }
        if !self.num.is_finite() || !self.den.is_finite() {
            return Err(Error::InvalidArgument(
                "verify-quant: non-finite activation-weighted SNR".into(),
            ));
        }
        let snr = power_ratio_to_db_t0(self.num, self.den);
        if !snr.is_finite() {
            return Err(Error::InvalidArgument(
                "verify-quant: non-finite activation-weighted SNR".into(),
            ));
        }
        Ok(snr)
    }
}

/// Aggregate summary over one or more edited columns (sorted ascending via `total_cmp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantAuditSummary {
    pub column_count: usize,
    pub min_snr_delta_db: f64,
    pub median_snr_delta_db: f64,
    pub p05_snr_delta_db: f64,
    pub min_delta_cosine: f64,
    pub median_delta_cosine: f64,
    pub outlier_flagged: bool,
}

/// Compute T0 `f64` whole-column SNR, Edit-Delta SNR (`SNR_delta`), delta cosine retention, and
/// raw edit-delta signal/error powers between reference columns `(w_base, w_new)` and quantised
/// columns `(q_base, q_new)`.
pub fn verify_column_edit_snr_with_power_t0(
    w_base_col: &[f64],
    w_new_col: &[f64],
    q_base_col: &[f64],
    q_new_col: &[f64],
) -> Result<ColumnQuantPowerAudit> {
    let n = w_base_col.len();
    if n == 0 || w_new_col.len() != n || q_base_col.len() != n || q_new_col.len() != n {
        return Err(Error::InvalidArgument(format!(
            "verify_column_edit_snr_t0: non-empty equal lengths required, got ({}, {}, {}, {})",
            w_base_col.len(),
            w_new_col.len(),
            q_base_col.len(),
            q_new_col.len()
        )));
    }
    let mut w_new_sq = 0.0_f64;
    let mut whole_err_sq = 0.0_f64;
    let mut true_delta_sq = 0.0_f64;
    let mut q_delta_sq = 0.0_f64;
    let mut delta_err_sq = 0.0_f64;
    let mut delta_dot = 0.0_f64;

    for r in 0..n {
        let dw = w_new_col[r] - w_base_col[r];
        let dq = q_new_col[r] - q_base_col[r];
        let we = q_new_col[r] - w_new_col[r];
        let de = dq - dw;
        w_new_sq += w_new_col[r] * w_new_col[r];
        whole_err_sq += we * we;
        true_delta_sq += dw * dw;
        q_delta_sq += dq * dq;
        delta_err_sq += de * de;
        delta_dot += dw * dq;
    }

    let whole_col_snr_db = power_ratio_to_db_t0(w_new_sq, whole_err_sq);
    let edit_delta_snr_db = power_ratio_to_db_t0(true_delta_sq, delta_err_sq);
    let prod = sqrt_f64(true_delta_sq) * sqrt_f64(q_delta_sq);
    let denom = if prod > 1e-30 { prod } else { 1e-30 };
    Ok(ColumnQuantPowerAudit {
        audit: ColumnQuantAudit {
            whole_col_snr_db,
            edit_delta_snr_db,
            delta_cosine: delta_dot / denom,
        },
        true_delta_sq,
        delta_err_sq,
    })
}

/// Compute T0 `f64` whole-column SNR, Edit-Delta SNR (`SNR_delta`), and delta cosine retention
/// between BF16 reference columns `(w_base, w_new)` and quantised columns `(q_base, q_new)`.
pub fn verify_column_edit_snr_t0(
    w_base_col: &[f64],
    w_new_col: &[f64],
    q_base_col: &[f64],
    q_new_col: &[f64],
) -> Result<ColumnQuantAudit> {
    verify_column_edit_snr_with_power_t0(w_base_col, w_new_col, q_base_col, q_new_col)
        .map(|p| p.audit)
}

fn sorted_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5_f64 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn sorted_percentile_linear(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    let lo = pos as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    let a = sorted[lo];
    if lo == hi || frac == 0.0 {
        return a;
    }
    let b = sorted[hi];
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        return if a == b {
            a
        } else if a.is_infinite() && b.is_infinite() {
            f64::NAN
        } else if a.is_infinite() {
            a
        } else {
            b
        };
    }
    a + frac * (b - a)
}

/// Summarize per-column [`ColumnQuantAudit`] results in T0 `f64`, sorting ascending via `total_cmp`
/// and flagging intra-block outlier collisions whenever `!(p05_snr_delta_db >= 10.0)` (including
/// unordered `NaN`).
pub fn summarize_column_audits_t0(audits: &[ColumnQuantAudit]) -> Result<QuantAuditSummary> {
    if audits.is_empty() {
        return Err(Error::InvalidArgument(
            "summarize_column_audits_t0: at least one column audit is required".into(),
        ));
    }
    let mut snrs: Vec<f64> = audits.iter().map(|a| a.edit_delta_snr_db).collect();
    let mut cosines: Vec<f64> = audits.iter().map(|a| a.delta_cosine).collect();
    snrs.sort_by(|a, b| a.total_cmp(b));
    cosines.sort_by(|a, b| a.total_cmp(b));
    let p05 = sorted_percentile_linear(&snrs, 0.05);
    Ok(QuantAuditSummary {
        column_count: audits.len(),
        min_snr_delta_db: snrs[0],
        median_snr_delta_db: sorted_median(&snrs),
        p05_snr_delta_db: p05,
        min_delta_cosine: cosines[0],
        median_delta_cosine: sorted_median(&cosines),
        outlier_flagged: p05.is_nan() || p05 < 10.0_f64,
    })
}

/// Map a quantised [`GgmlType`] to its [`GgufFormat`].
pub fn ggml_to_ref_format(ty: GgmlType) -> Option<GgufFormat> {
    Some(match ty {
        GgmlType::Q8_0 => GgufFormat::Q8_0,
        GgmlType::Q4_0 => GgufFormat::Q4_0,
        GgmlType::Q4_1 => GgufFormat::Q4_1,
        GgmlType::Q5_0 => GgufFormat::Q5_0,
        GgmlType::Q5_1 => GgufFormat::Q5_1,
        GgmlType::Q2_K => GgufFormat::Q2K,
        GgmlType::Q3_K => GgufFormat::Q3K,
        GgmlType::Q4_K => GgufFormat::Q4K,
        GgmlType::Q5_K => GgufFormat::Q5K,
        GgmlType::Q6_K => GgufFormat::Q6K,
        GgmlType::IQ2_XXS => GgufFormat::IQ2XXS,
        GgmlType::IQ2_XS => GgufFormat::IQ2XS,
        GgmlType::IQ2_S => GgufFormat::IQ2S,
        GgmlType::IQ3_XXS => GgufFormat::IQ3XXS,
        GgmlType::IQ3_S => GgufFormat::IQ3S,
        GgmlType::IQ4_NL => GgufFormat::IQ4NL,
        GgmlType::IQ4_XS => GgufFormat::IQ4XS,
        GgmlType::IQ1_S => GgufFormat::IQ1S,
        GgmlType::IQ1_M => GgufFormat::IQ1M,
        GgmlType::TQ1_0 => GgufFormat::TQ1_0,
        GgmlType::TQ2_0 => GgufFormat::TQ2_0,
        GgmlType::MXFP4 => GgufFormat::MXFP4,
        GgmlType::NVFP4 => GgufFormat::NVFP4,
        GgmlType::Q1_0 => GgufFormat::Q1_0,
        GgmlType::Q2_0 => GgufFormat::Q2_0,
        GgmlType::PTQ1_0 => GgufFormat::PTQ1_0,
        _ => return None,
    })
}

/// Compute unified 3D byte strides `[nb0, nb1, nb2]` for a ggml tensor with innermost row length
/// `ne0 = d_ff` and height `ne1 = d_model` (`nb2 = 0` for 2D callers with `expert = 0`).
pub fn gguf_row_strides(fmt: GgufFormat, ne0: usize, ne1: usize) -> Result<[usize; 3]> {
    let block_elems = fmt.block_elems();
    if ne0 == 0 || !ne0.is_multiple_of(block_elems) {
        return Err(Error::InvalidArgument(format!(
            "gguf_row_strides: ne0={ne0} must be a positive multiple of block_elems={block_elems} for {fmt:?}"
        )));
    }
    let nb0 = fmt.block_bytes();
    let nb1 = (ne0 / block_elems)
        .checked_mul(nb0)
        .ok_or_else(|| Error::Format("gguf_row_strides: nb1 byte stride overflow".into()))?;
    let nb2 = ne1
        .checked_mul(nb1)
        .ok_or_else(|| Error::Format("gguf_row_strides: nb2 byte stride overflow".into()))?;
    Ok([nb0, nb1, nb2])
}

/// Dequantize a single column `(expert, col)` from raw ggml tensor bytes via unified 3D byte
/// stride `expert * nb[2] + row * nb[1] + blk_idx * nb[0]`, reusing `reference::gguf::{repack,
/// dequant_f32}` on only the single touched block per row.
pub fn dequantize_gguf_column_3d_t0(
    buf: &[u8],
    nb: [usize; 3],
    fmt: GgufFormat,
    d_ff: usize,
    d_model: usize,
    expert: usize,
    col: usize,
) -> Result<Vec<f64>> {
    if col >= d_ff {
        return Err(Error::InvalidArgument(format!(
            "dequantize_gguf_column_3d_t0: col {col} >= d_ff {d_ff}"
        )));
    }
    let block_elems = fmt.block_elems();
    let blk_idx = col / block_elems;
    let lane = col % block_elems;
    let nb0 = nb[0];
    let mut out = Vec::with_capacity(d_model);
    for row in 0..d_model {
        let blk_off = expert
            .checked_mul(nb[2])
            .and_then(|a| row.checked_mul(nb[1]).and_then(|b| a.checked_add(b)))
            .and_then(|ab| blk_idx.checked_mul(nb0).and_then(|c| ab.checked_add(c)))
            .ok_or_else(|| Error::Format("gguf block offset overflow".into()))?;
        let end = blk_off
            .checked_add(nb0)
            .ok_or_else(|| Error::Format("gguf block offset overflow".into()))?;
        let raw_blk = buf.get(blk_off..end).ok_or_else(|| {
            Error::Format(format!(
                "gguf block slice [{blk_off}..{end}) out of bounds (len {})",
                buf.len()
            ))
        })?;
        let planes = repack(fmt, raw_blk, 1, block_elems).map_err(Error::Format)?;
        let val = dequant_f32(fmt, &planes, block_elems, 0, lane);
        out.push(f64::from(val));
    }
    Ok(out)
}

/// Stream-read a single column `(expert, col)` from a **float-only** (`F32`/`F16`/`BF16`)
/// reference `.gguf` file on disk, refusing quantised tensor types fail-closed.
pub fn read_float_gguf_column_streaming(
    gguf_path: &Path,
    gguf: &Gguf,
    tensor_name: &str,
    expert: usize,
    col: usize,
) -> Result<Vec<f64>> {
    let info = gguf.info(tensor_name).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "tensor {tensor_name:?} not found in {}",
            gguf_path.display()
        ))
    })?;
    if info.ty.dtype().is_none() {
        return Err(Error::Unsupported(format!(
            "verify-quant: float reference GGUF tensor {tensor_name:?} has non-float type {:?}",
            info.ty
        )));
    }
    read_gguf_column_streaming(gguf_path, gguf, tensor_name, expert, col)
}

/// Stream-read a single column `(expert, col)` directly from a `.gguf` file on disk without
/// allocating or copying the full tensor (touches only `d_model` single blocks).
pub fn read_gguf_column_streaming(
    gguf_path: &Path,
    gguf: &Gguf,
    tensor_name: &str,
    expert: usize,
    col: usize,
) -> Result<Vec<f64>> {
    let (info, shard_path, data_base) = match gguf.tensor_file_offset(tensor_name) {
        Ok(v) => v,
        Err(Error::InvalidArgument(_)) => {
            return Err(Error::InvalidArgument(format!(
                "tensor {tensor_name:?} not found in {}",
                gguf_path.display()
            )));
        }
        Err(e) => return Err(e),
    };
    if info.dims.len() != 2 && info.dims.len() != 3 {
        return Err(Error::Format(format!(
            "tensor {tensor_name:?} expected 2D/3D dims, got {:?}",
            info.dims
        )));
    }
    let (d_ff, d_model, n_exp) = (
        info.dims[0],
        info.dims[1],
        if info.dims.len() == 3 { info.dims[2] } else { 1 },
    );
    if expert >= n_exp || col >= d_ff {
        return Err(Error::InvalidArgument(format!(
            "tensor {tensor_name:?}: (expert={expert}, col={col}) out of bounds for dims {:?}",
            info.dims
        )));
    }

    let io_err = |e: std::io::Error| Error::Io(format!("{}: {e}", shard_path.display()));
    let mut file = std::fs::File::open(shard_path).map_err(io_err)?;

    if let Some(dt) = info.ty.dtype() {
        let esz = dt.size();
        let nb1 = d_ff
            .checked_mul(esz)
            .ok_or_else(|| Error::Format("gguf float row stride overflow".into()))?;
        let nb2 = if info.dims.len() == 3 {
            d_model
                .checked_mul(nb1)
                .ok_or_else(|| Error::Format("gguf float expert stride overflow".into()))?
        } else {
            0
        };
        let mut elem_buf = [0u8; 4];
        let mut out = Vec::with_capacity(d_model);
        for row in 0..d_model {
            let off = expert
                .checked_mul(nb2)
                .and_then(|a| row.checked_mul(nb1).and_then(|b| a.checked_add(b)))
                .and_then(|ab| col.checked_mul(esz).and_then(|c| ab.checked_add(c)))
                .and_then(|rel| data_base.checked_add(rel))
                .ok_or_else(|| Error::Format("gguf float element offset overflow".into()))?;
            file.seek(SeekFrom::Start(off as u64)).map_err(io_err)?;
            file.read_exact(&mut elem_buf[..esz]).map_err(io_err)?;
            let raw = if esz == 4 {
                u32::from_le_bytes(elem_buf)
            } else {
                u32::from(u16::from_le_bytes([elem_buf[0], elem_buf[1]]))
            };
            out.push(f64::from(dt.load(raw)));
        }
        return Ok(out);
    }

    let fmt = ggml_to_ref_format(info.ty).ok_or_else(|| {
        Error::Unsupported(format!(
            "verify-quant: unsupported GGUF tensor type {:?} on {tensor_name:?}",
            info.ty
        ))
    })?;
    let mut nb = gguf_row_strides(fmt, d_ff, d_model)?;
    if info.dims.len() == 2 {
        nb[2] = 0;
    }
    let block_elems = fmt.block_elems();
    let blk_idx = col / block_elems;
    let lane = col % block_elems;
    let mut blk_buf = vec![0u8; nb[0]];
    let mut out = Vec::with_capacity(d_model);
    for row in 0..d_model {
        let off = expert
            .checked_mul(nb[2])
            .and_then(|a| row.checked_mul(nb[1]).and_then(|b| a.checked_add(b)))
            .and_then(|ab| blk_idx.checked_mul(nb[0]).and_then(|c| ab.checked_add(c)))
            .and_then(|rel| data_base.checked_add(rel))
            .ok_or_else(|| Error::Format("gguf block file offset overflow".into()))?;
        file.seek(SeekFrom::Start(off as u64)).map_err(io_err)?;
        file.read_exact(&mut blk_buf).map_err(io_err)?;
        let planes = repack(fmt, &blk_buf, 1, block_elems).map_err(Error::Format)?;
        let val = dequant_f32(fmt, &planes, block_elems, 0, lane);
        out.push(f64::from(val));
    }
    Ok(out)
}

fn safetensor_shard_for(dir: &Path, tensor_name: &str) -> Result<PathBuf> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = std::fs::read(&idx_path)
            .map_err(|e| Error::Io(format!("{}: {e}", idx_path.display())))?;
        let doc = json::parse_bytes(&raw)?;
        if let Some(fname) = doc
            .get("weight_map")
            .and_then(|wm| wm.get(tensor_name))
            .and_then(|v| v.as_str())
        {
            return Ok(dir.join(fname));
        }
    }
    Ok(dir.join("model.safetensors"))
}

/// Stream-read a single column `col` from a safetensors checkpoint directory (single or sharded)
/// by reading only the header + `d_model` scalar elements from the owning shard.
/// Each candidate is `(tensor_name, tensor_local_expert)` (`0` for 2D / per-expert tensors, `e`
/// for stacked 3D `[E, D, I_e]` expert tensors).
pub fn read_safetensors_column_streaming(
    dir: &Path,
    candidates: &[(String, usize)],
    col: usize,
) -> Result<Vec<f64>> {
    for (name, expert) in candidates {
        let expert = *expert;
        let shard = safetensor_shard_for(dir, name)?;
        if !shard.is_file() {
            continue;
        }
        let io_err = |e: std::io::Error| Error::Io(format!("{}: {e}", shard.display()));
        let mut file = std::fs::File::open(&shard).map_err(io_err)?;
        let mut hdr_len_bytes = [0u8; 8];
        file.read_exact(&mut hdr_len_bytes).map_err(io_err)?;
        let hdr_len = usize::try_from(u64::from_le_bytes(hdr_len_bytes))
            .ok()
            .filter(|&n| n <= crate::safetensors::MAX_HEADER_BYTES)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: safetensors header exceeds {}",
                    shard.display(),
                    crate::safetensors::MAX_HEADER_BYTES
                ))
            })?;
        let mut hdr_buf = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_buf).map_err(io_err)?;
        let doc = json::parse_bytes(&hdr_buf)?;
        let Some(entry) = doc.get(name) else { continue };

        let dt_str = entry.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let dt = match dt_str {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            other => {
                return Err(Error::Unsupported(format!(
                    "safetensors {name:?} has non-float dtype {other:?}"
                )));
            }
        };
        let shape_arr = entry
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Format(format!("{name:?}: missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| Error::Format(format!("{name:?}: bad shape dim")))?,
            );
        }
        let offsets = entry
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| Error::Format(format!("{name:?}: missing or invalid data_offsets")))?;
        let begin = offsets[0]
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::Format(format!("{name:?}: bad data_offsets[0]")))?;
        let end = offsets[1]
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::Format(format!("{name:?}: bad data_offsets[1]")))?;
        if end < begin {
            return Err(Error::Format(format!(
                "{name:?}: data_offsets end {end} < begin {begin}"
            )));
        }

        let (n_exp, d_model, d_ff) = match shape.as_slice() {
            &[r, c] => (1usize, r, c),
            &[e, r, c] => (e, r, c),
            other => {
                return Err(Error::Format(format!(
                    "safetensors {name:?} expected 2D/3D shape, got {other:?}"
                )));
            }
        };
        if expert >= n_exp || col >= d_ff {
            return Err(Error::InvalidArgument(format!(
                "safetensors {name:?}: (expert={expert}, col={col}) out of bounds for {shape:?}"
            )));
        }

        let esz = dt.size();
        let row_stride = d_ff
            .checked_mul(esz)
            .ok_or_else(|| Error::Format(format!("{name:?}: row_stride overflow")))?;
        let mat_bytes = d_model
            .checked_mul(row_stride)
            .ok_or_else(|| Error::Format(format!("{name:?}: matrix byte size overflow")))?;
        let need_bytes = n_exp
            .checked_mul(mat_bytes)
            .ok_or_else(|| Error::Format(format!("{name:?}: tensor byte size overflow")))?;
        if end - begin < need_bytes {
            return Err(Error::Format(format!(
                "{name:?}: data_offsets span {} < required {need_bytes} bytes",
                end - begin
            )));
        }
        let data_base = 8usize
            .checked_add(hdr_len)
            .and_then(|h| h.checked_add(begin))
            .ok_or_else(|| Error::Format(format!("{name:?}: data_base offset overflow")))?;
        let expert_stride = if shape.len() == 3 { mat_bytes } else { 0 };
        let mut elem_buf = [0u8; 4];
        let mut out = Vec::with_capacity(d_model);
        for row in 0..d_model {
            let off = expert
                .checked_mul(expert_stride)
                .and_then(|a| row.checked_mul(row_stride).and_then(|b| a.checked_add(b)))
                .and_then(|ab| col.checked_mul(esz).and_then(|c| ab.checked_add(c)))
                .and_then(|rel| data_base.checked_add(rel))
                .ok_or_else(|| Error::Format(format!("{name:?}: element file offset overflow")))?;
            file.seek(SeekFrom::Start(off as u64)).map_err(io_err)?;
            file.read_exact(&mut elem_buf[..esz]).map_err(io_err)?;
            let raw = if esz == 4 {
                u32::from_le_bytes(elem_buf)
            } else {
                u32::from(u16::from_le_bytes([elem_buf[0], elem_buf[1]]))
            };
            out.push(f64::from(dt.load(raw)));
        }
        return Ok(out);
    }
    Err(Error::InvalidArgument(format!(
        "none of {candidates:?} found in safetensors directory {}",
        dir.display()
    )))
}
