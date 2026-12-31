//! Pure-Rust `C0` 3-way quantisation transcode codecs and machine-checked fidelity proofs.
//!
//! Covers bit-layout swizzles (`swizzle`), affine group proofs and split/coalesce (`affine`),
//! strip-streamed bounded-scratch CUDA un-shufflers (`cuda_pack`), and microscaling / FP8
//! transcoders (`microscale`). Contract: `docs/fp-contract/quant.md`.
//!
//! All `f32` arithmetic goes through [`crate::ops`]; zero `unsafe`, zero external dependencies.

pub mod affine;
pub mod cuda_pack;
pub mod exl2;
pub mod exl3;
pub mod microscale;
pub mod stq;
pub mod swizzle;

#[cfg(test)]
mod tests;

use crate::dtype::Dtype;
use std::fmt;

/// Verbatim base strings emitted by [`TranscodeError`]'s [`fmt::Display`] implementation.
pub const ERR_UNSUPPORTED_LAYOUT: &str = "unsupported quantized layout";
pub const ERR_INVALID_SCALE: &str = "invalid quantization scale";
pub const ERR_NON_FINITE_VALUE: &str = "non-finite decoded value";
pub const ERR_REQUIRES_REQUANT: &str = "conversion requires requantization";
pub const ERR_FIDELITY_MISMATCH: &str = "requested fidelity cannot preserve decoded weights";
pub const ERR_UNSUPPORTED_EXL3_CODEBOOK: &str = "unsupported EXL3 codebook";
pub const ERR_INVALID_EXL3_TENSOR_LAYOUT: &str = "invalid EXL3 tensor layout";
pub const ERR_INVALID_EXL2_TENSOR_LAYOUT: &str = "invalid EXL2 tensor layout";
pub const ERR_UNSUPPORTED_STQ_CODEBOOK: &str = "unsupported STQ codebook";
pub const ERR_STQ_CODEBOOK_TABLE_MISMATCH: &str = "STQ codebook table mismatch";
pub const ERR_INVALID_STQ_TENSOR_LAYOUT: &str = "invalid STQ tensor layout";
pub const ERR_UNSUPPORTED_SEPARATE_STQ_GLOBAL_SCALE: &str = "unsupported separate STQ global scale";
pub const ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE: &str = "non-finite decoded weight or scale";

/// Typed error returned by all `reference::transcode` codecs and certificates.
///
/// [`fmt::Display`] always emits ONLY the verbatim contract base string even when diagnostic
/// detail is attached; inspect [`TranscodeError::detail`] for context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranscodeError {
    UnsupportedLayout { detail: String },
    InvalidScale { detail: String },
    NonFiniteValue { detail: String },
    RequiresRequant { detail: String },
    FidelityMismatch { detail: String },
    UnsupportedExl3Codebook { detail: String },
    InvalidExl3TensorLayout { detail: String },
    InvalidExl2TensorLayout { detail: String },
    UnsupportedStqCodebook { detail: String },
    StqCodebookTableMismatch { detail: String },
    InvalidStqTensorLayout { detail: String },
    UnsupportedSeparateStqGlobalScale { detail: String },
    NonFiniteDecodedWeightOrScale { detail: String },
}

impl TranscodeError {
    pub fn unsupported_layout(detail: impl Into<String>) -> Self {
        Self::UnsupportedLayout { detail: detail.into() }
    }

    pub fn invalid_scale(detail: impl Into<String>) -> Self {
        Self::InvalidScale { detail: detail.into() }
    }

    pub fn non_finite_value(detail: impl Into<String>) -> Self {
        Self::NonFiniteValue { detail: detail.into() }
    }

    pub fn requires_requant(detail: impl Into<String>) -> Self {
        Self::RequiresRequant { detail: detail.into() }
    }

    pub fn fidelity_mismatch(detail: impl Into<String>) -> Self {
        Self::FidelityMismatch { detail: detail.into() }
    }

    pub fn unsupported_exl3_codebook(detail: impl Into<String>) -> Self {
        Self::UnsupportedExl3Codebook { detail: detail.into() }
    }

    pub fn invalid_exl3_tensor_layout(detail: impl Into<String>) -> Self {
        Self::InvalidExl3TensorLayout { detail: detail.into() }
    }

    pub fn invalid_exl2_tensor_layout(detail: impl Into<String>) -> Self {
        Self::InvalidExl2TensorLayout { detail: detail.into() }
    }

    pub fn unsupported_stq_codebook(detail: impl Into<String>) -> Self {
        Self::UnsupportedStqCodebook { detail: detail.into() }
    }

    pub fn stq_codebook_table_mismatch(detail: impl Into<String>) -> Self {
        Self::StqCodebookTableMismatch { detail: detail.into() }
    }

    pub fn invalid_stq_tensor_layout(detail: impl Into<String>) -> Self {
        Self::InvalidStqTensorLayout { detail: detail.into() }
    }

    pub fn unsupported_separate_stq_global_scale(detail: impl Into<String>) -> Self {
        Self::UnsupportedSeparateStqGlobalScale { detail: detail.into() }
    }

    pub fn non_finite_decoded_weight_or_scale(detail: impl Into<String>) -> Self {
        Self::NonFiniteDecodedWeightOrScale { detail: detail.into() }
    }

    /// Diagnostic detail attached to this error (kept separate from [`fmt::Display`]).
    pub fn detail(&self) -> &str {
        match self {
            Self::UnsupportedLayout { detail }
            | Self::InvalidScale { detail }
            | Self::NonFiniteValue { detail }
            | Self::RequiresRequant { detail }
            | Self::FidelityMismatch { detail }
            | Self::UnsupportedExl3Codebook { detail }
            | Self::InvalidExl3TensorLayout { detail }
            | Self::InvalidExl2TensorLayout { detail }
            | Self::UnsupportedStqCodebook { detail }
            | Self::StqCodebookTableMismatch { detail }
            | Self::InvalidStqTensorLayout { detail }
            | Self::UnsupportedSeparateStqGlobalScale { detail }
            | Self::NonFiniteDecodedWeightOrScale { detail } => detail,
        }
    }

    /// Verbatim base contract string for this error variant.
    pub const fn base_message(&self) -> &'static str {
        match self {
            Self::UnsupportedLayout { .. } => ERR_UNSUPPORTED_LAYOUT,
            Self::InvalidScale { .. } => ERR_INVALID_SCALE,
            Self::NonFiniteValue { .. } => ERR_NON_FINITE_VALUE,
            Self::RequiresRequant { .. } => ERR_REQUIRES_REQUANT,
            Self::FidelityMismatch { .. } => ERR_FIDELITY_MISMATCH,
            Self::UnsupportedExl3Codebook { .. } => ERR_UNSUPPORTED_EXL3_CODEBOOK,
            Self::InvalidExl3TensorLayout { .. } => ERR_INVALID_EXL3_TENSOR_LAYOUT,
            Self::InvalidExl2TensorLayout { .. } => ERR_INVALID_EXL2_TENSOR_LAYOUT,
            Self::UnsupportedStqCodebook { .. } => ERR_UNSUPPORTED_STQ_CODEBOOK,
            Self::StqCodebookTableMismatch { .. } => ERR_STQ_CODEBOOK_TABLE_MISMATCH,
            Self::InvalidStqTensorLayout { .. } => ERR_INVALID_STQ_TENSOR_LAYOUT,
            Self::UnsupportedSeparateStqGlobalScale { .. } => ERR_UNSUPPORTED_SEPARATE_STQ_GLOBAL_SCALE,
            Self::NonFiniteDecodedWeightOrScale { .. } => ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        }
    }
}

impl fmt::Display for TranscodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.base_message())
    }
}

impl std::error::Error for TranscodeError {}

/// Requested or achieved transcode fidelity class (`docs/fp-contract/quant.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FidelityClass {
    /// `0-ULP` (`max_abs_err == 0.0` in `f64`), signed-zero exact decoded `f32` bits, exact
    /// metadata widen-back, and exact store dtype bits.
    LosslessRepack,
    /// Unchanged codes and bit-exact preserved scale, with a finite rounded `F16` offset certified
    /// per used code to stay finite, sign-consistent at zero, and within `<= 2` monotonic F16
    /// steps of the source decode graph.
    ExactNibblesFp16Offset,
}

/// Floating-point domain in which [`FidelityReport::max_ulp`] is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UlpDomain {
    F32,
    F16,
}

/// Quantitative audit produced by every fidelity certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FidelityReport {
    pub achieved: FidelityClass,
    pub max_abs_err: f64,
    pub max_ulp: u64,
    pub ulp_domain: UlpDomain,
}

impl FidelityReport {
    pub const LOSSLESS: Self = Self {
        achieved: FidelityClass::LosslessRepack,
        max_abs_err: 0.0,
        max_ulp: 0,
        ulp_domain: UlpDomain::F32,
    };
}

/// Named decode schedule distinguishing Apple-GPU FTZ/DAZ semantics from IEEE binary64->binary32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeSchedule {
    /// IEEE-754 RNE with Apple-GPU signed DAZ/FTZ (`reference::ops`, two-step `e < 2`).
    T2AppleGpuF32,
    /// Exact `f64` product narrowed once to binary32 (`reference::mxfp8::decode_mxfp8_block32`).
    IeeeF64ToRn32,
}

/// Underlying packed storage carrier for adjacent-pair 4-bit weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedCarrier {
    U8,
    U32,
    I32,
}

/// Declared `compressed-tensors` integer weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtFormat {
    /// Raw signed `I8[N, K]`.
    IntQuantized,
    /// Little-endian packed unsigned `I32[N, K/pack]` with `+2^(b-1)` offset.
    PackQuantized,
}

/// Guard every dense or metadata [`Dtype`] boundary against non-float carriers (`Dtype::U32`).
#[inline]
pub fn require_float_dtype(dt: Dtype, role: &str) -> Result<(), TranscodeError> {
    if !dt.is_float() {
        return Err(TranscodeError::unsupported_layout(format!(
            "{role} requires float dtype, got {}",
            dt.name()
        )));
    }
    Ok(())
}

/// Exact power of two `2^exp` in normal `f64` (`-1022 <= exp <= 1023`), avoiding forbidden
/// `.powi`/`.powf` methods.
#[inline]
pub const fn f64_pow2(exp: i32) -> Option<f64> {
    if exp < -1022 || exp > 1023 {
        None
    } else {
        Some(f64::from_bits(((exp + 1023) as u64) << 52))
    }
}

/// Monotonic IEEE-754 binary16 step distance between two finite F16 bit patterns, folding `-0.0`
/// and `+0.0` to `0` for step counting. Returns `None` if either operand is NaN or infinite.
#[inline]
pub const fn f16_monotonic_steps(a: u16, b: u16) -> Option<u16> {
    if (a & 0x7c00) == 0x7c00 || (b & 0x7c00) == 0x7c00 {
        return None;
    }
    let ka = f16_monotonic_key(a);
    let kb = f16_monotonic_key(b);
    Some((ka - kb).unsigned_abs() as u16)
}

#[inline]
const fn f16_monotonic_key(h: u16) -> i32 {
    let mag = (h & 0x7fff) as i32;
    if mag == 0 {
        0
    } else if (h & 0x8000) != 0 {
        -mag
    } else {
        mag
    }
}

/// Certify a dense floating-point element cast (`F32`/`F16`/`BF16`) as `LosslessRepack` by
/// verifying float dtypes, finiteness, and exact widen-back `f32` bits (signed-zero aware).
pub fn certify_dense_cast_lossless(
    src_dt: Dtype,
    dst_dt: Dtype,
    src_bits: u32,
) -> Result<u32, TranscodeError> {
    require_float_dtype(src_dt, "dense source")?;
    require_float_dtype(dst_dt, "dense destination")?;
    let src_f = src_dt.load(src_bits);
    if !src_f.is_finite() {
        return Err(TranscodeError::non_finite_value(format!(
            "dense source {} bits {src_bits:#010x} is non-finite",
            src_dt.name()
        )));
    }
    let dst_bits = dst_dt.store(src_f);
    let back = dst_dt.load(dst_bits);
    if !back.is_finite() || back.to_bits() != src_f.to_bits() {
        return Err(TranscodeError::requires_requant(format!(
            "dense cast {} -> {} lost precision on bits {src_bits:#010x}",
            src_dt.name(),
            dst_dt.name()
        )));
    }
    Ok(dst_bits)
}

#[cfg(test)]
#[test]
fn affine_exact_killer() {
    tests::run_affine_exact_killer();
}

#[cfg(test)]
#[test]
fn microscale_exact_killer() {
    tests::run_microscale_exact_killer();
}

#[cfg(test)]
#[test]
fn layout_killer() {
    tests::run_layout_killer();
}
