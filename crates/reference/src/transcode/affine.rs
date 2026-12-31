//! Affine group fidelity certificates, centered <-> MLX conversions, and group split/coalesce.

mod rows;
pub use rows::{
    mlx4_to_q4_0_row, mlx4_to_q4_1_row, mlx8_to_q8_0_row, q4_0_to_mlx4_row, q4_1_to_mlx4_row,
    q8_0_to_mlx8_row,
};

use super::{
    FidelityClass, FidelityReport, TranscodeError, UlpDomain, f16_monotonic_steps,
    require_float_dtype,
};
use crate::dtype::Dtype;
use crate::fp::{f16_to_f32, f32_to_f16};
use crate::ops::{add, fma, mul};

/// Zero-allocation bitmask over quantised integer codes `0..=255`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct UsedCodes([u64; 4]);

impl UsedCodes {
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    pub const fn all_for_bits(bits: u32) -> Self {
        match bits {
            4 => Self([0xffff, 0, 0, 0]),
            8 => Self([u64::MAX, u64::MAX, u64::MAX, u64::MAX]),
            _ => Self([0; 4]),
        }
    }

    #[inline]
    pub fn insert(&mut self, code: u8) {
        let word = (code >> 6) as usize;
        let bit = (code & 63) as u32;
        self.0[word] |= 1u64 << bit;
    }

    #[inline]
    pub const fn contains(&self, code: u8) -> bool {
        let word = (code >> 6) as usize;
        let bit = (code & 63) as u32;
        ((self.0[word] >> bit) & 1) != 0
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    /// Validate that `self` is non-empty and contains no code exceeding `max_code`.
    pub fn validate_domain(&self, max_code: u8) -> Result<(), TranscodeError> {
        if self.is_empty() {
            return Err(TranscodeError::unsupported_layout(
                "used_codes mask must be non-empty",
            ));
        }
        if max_code < 255 {
            let max_word = (max_code >> 6) as usize;
            let max_bit = (max_code & 63) as u32;
            let allowed = if max_bit == 63 { u64::MAX } else { (1u64 << (max_bit + 1)) - 1 };
            if (self.0[max_word] & !allowed) != 0 {
                return Err(TranscodeError::unsupported_layout(format!(
                    "used_codes contains code exceeding max_code={max_code}"
                )));
            }
            for &word in &self.0[(max_word + 1)..] {
                if word != 0 {
                    return Err(TranscodeError::unsupported_layout(format!(
                        "used_codes contains code exceeding max_code={max_code}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Collect all used 4-bit nibbles from adjacent-pair packed bytes.
    pub fn from_pair_u4_bytes(bytes: &[u8]) -> Self {
        let mut out = Self::empty();
        for &b in bytes {
            out.insert(b & 0x0f);
            out.insert(b >> 4);
        }
        out
    }

    /// Collect all used 8-bit unsigned codes from packed bytes.
    pub fn from_u8_codes(bytes: &[u8]) -> Self {
        let mut out = Self::empty();
        for &b in bytes {
            out.insert(b);
        }
        out
    }
}

/// Exact scalar decode graph for one affine/centered group (`reference::ops` T2 semantics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AffineGraph {
    /// Centered `Q4_0`/`Q8_0`/CUDA decode: `ops::mul((q - z) as f32, d_f32)`.
    Centered { bits: u32, z: u16, d_f32: f32 },
    /// GGUF `Q4_1` decode: `ops::add(ops::mul(q as f32, d_f32), m_f32)`.
    Q41AddMul { d_f32: f32, m_f32: f32 },
    /// MLX affine decode: `ops::fma(s_f32, q as f32, b_f32)`.
    MlxFma { s_f32: f32, b_f32: f32 },
}

impl AffineGraph {
    #[inline]
    pub fn decode(&self, q: u8) -> f32 {
        match *self {
            Self::Centered { z, d_f32, .. } => mul((i32::from(q) - i32::from(z)) as f32, d_f32),
            Self::Q41AddMul { d_f32, m_f32 } => add(mul(f32::from(q), d_f32), m_f32),
            Self::MlxFma { s_f32, b_f32 } => fma(s_f32, f32::from(q), b_f32),
        }
    }

    #[inline]
    pub const fn max_code(&self) -> u8 {
        match *self {
            Self::Centered { bits: 8, .. } => 255,
            Self::Centered { .. } | Self::Q41AddMul { .. } => 15,
            Self::MlxFma { .. } => 255,
        }
    }

    #[inline]
    pub const fn scale(&self) -> f32 {
        match *self {
            Self::Centered { d_f32, .. } | Self::Q41AddMul { d_f32, .. } => d_f32,
            Self::MlxFma { s_f32, .. } => s_f32,
        }
    }

    #[inline]
    pub fn validate(&self) -> Result<(), TranscodeError> {
        if let Self::Centered { bits, z, .. } = *self
            && (!matches!(bits, 4 | 8) || u32::from(z) > (1u32 << bits))
        {
            return Err(TranscodeError::unsupported_layout(format!(
                "invalid centered affine graph params bits={bits} z={z}"
            )));
        }
        Ok(())
    }
}

/// Pre-audit metadata widen-back check specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetadataWidenCheck {
    pub src_scale_f32: f32,
    pub dst_scale_dt: Dtype,
    pub src_bias_f32: Option<f32>,
    pub dst_bias_dt: Option<Dtype>,
    pub allow_f16_offset_rounding: bool,
}

/// Independently verify float dtypes, finiteness, and exact widen-back bits on every unchanged
/// scale and bias **before** auditing used codes.
///
/// Returns `(dst_scale_bits, dst_bias_bits, bias_rounded_in_f16)`.
pub fn certify_metadata_exact(
    meta: &MetadataWidenCheck,
) -> Result<(u32, Option<u32>, bool), TranscodeError> {
    require_float_dtype(meta.dst_scale_dt, "destination scale")?;
    if let Some(b_dt) = meta.dst_bias_dt {
        require_float_dtype(b_dt, "destination bias")?;
    }
    if meta.src_bias_f32.is_some() != meta.dst_bias_dt.is_some() {
        return Err(TranscodeError::unsupported_layout(
            "metadata check requires src_bias_f32 and dst_bias_dt together",
        ));
    }
    if !meta.src_scale_f32.is_finite() {
        return Err(TranscodeError::invalid_scale("non-finite source scale"));
    }
    let s_bits = meta.dst_scale_dt.store(meta.src_scale_f32);
    let s_back = meta.dst_scale_dt.load(s_bits);
    if !s_back.is_finite() || s_back.to_bits() != meta.src_scale_f32.to_bits() {
        return Err(TranscodeError::requires_requant(format!(
            "scale {} does not widen back bit-identically in {}",
            meta.src_scale_f32,
            meta.dst_scale_dt.name()
        )));
    }

    let (b_bits_opt, bias_rounded) = match (meta.src_bias_f32, meta.dst_bias_dt) {
        (Some(b), Some(b_dt)) => {
            if !b.is_finite() {
                return Err(TranscodeError::invalid_scale("non-finite source bias"));
            }
            let b_bits = b_dt.store(b);
            let b_back = b_dt.load(b_bits);
            if !b_back.is_finite() {
                return Err(TranscodeError::requires_requant(format!(
                    "bias {b} overflows {}",
                    b_dt.name()
                )));
            }
            if b_back.to_bits() == b.to_bits() {
                (Some(b_bits), false)
            } else if meta.allow_f16_offset_rounding
                && meta.dst_scale_dt == Dtype::F16
                && b_dt == Dtype::F16
            {
                (Some(b_bits), true)
            } else {
                return Err(TranscodeError::requires_requant(format!(
                    "bias {b} does not widen back bit-identically in {}",
                    b_dt.name()
                )));
            }
        }
        _ => (None, false),
    };
    Ok((s_bits, b_bits_opt, bias_rounded))
}

/// Bind and certify scale/bias metadata directly from `(src, dst)` and `meta`.
///
/// Returns `true` ONLY when `(src, dst)` is a genuine `Centered -> MlxFma` conversion whose
/// scale bits are unchanged and whose non-zero exact offset rounds finitely in `Dtype::F16`
/// under `meta.allow_f16_offset_rounding`.
fn verify_graph_metadata(
    src: AffineGraph,
    dst: AffineGraph,
    meta: &MetadataWidenCheck,
) -> Result<bool, TranscodeError> {
    require_float_dtype(meta.dst_scale_dt, "destination scale")?;
    if let Some(b_dt) = meta.dst_bias_dt {
        require_float_dtype(b_dt, "destination bias")?;
    }
    if meta.src_bias_f32.is_some() != meta.dst_bias_dt.is_some() {
        return Err(TranscodeError::unsupported_layout(
            "metadata check requires src_bias_f32 and dst_bias_dt together",
        ));
    }

    let src_scale = src.scale();
    if !src_scale.is_finite() {
        return Err(TranscodeError::invalid_scale("non-finite source scale"));
    }
    let s_bits = meta.dst_scale_dt.store(src_scale);
    let s_back = meta.dst_scale_dt.load(s_bits);
    if !s_back.is_finite() || s_back.to_bits() != src_scale.to_bits() {
        return Err(TranscodeError::requires_requant(format!(
            "source scale {src_scale} does not widen back bit-identically in {}",
            meta.dst_scale_dt.name()
        )));
    }
    let dst_scale = dst.scale();
    if !dst_scale.is_finite() || dst_scale.to_bits() != s_back.to_bits() {
        return Err(TranscodeError::requires_requant(
            "destination graph scale does not match verified stored scale bits",
        ));
    }
    if meta.src_scale_f32.to_bits() != src_scale.to_bits() {
        return Err(TranscodeError::unsupported_layout(
            "metadata src_scale_f32 does not match source graph scale",
        ));
    }

    match (src, dst) {
        (AffineGraph::Centered { z, d_f32, .. }, AffineGraph::MlxFma { b_f32: dst_b, .. }) => {
            let Some(b_dt) = meta.dst_bias_dt else {
                return Err(TranscodeError::unsupported_layout(
                    "MLX destination graph requires dst_bias_dt metadata",
                ));
            };
            let b_exact = -(f64::from(z)) * f64::from(d_f32);
            if !b_exact.is_finite() || !dst_b.is_finite() {
                return Err(TranscodeError::requires_requant("non-finite centered offset"));
            }
            if b_exact == 0.0 {
                if dst_b != 0.0 {
                    return Err(TranscodeError::requires_requant(
                        "zero centered offset requires zero destination bias",
                    ));
                }
                let b_back = b_dt.load(b_dt.store(dst_b));
                if !b_back.is_finite() || b_back.to_bits() != dst_b.to_bits() {
                    return Err(TranscodeError::requires_requant(
                        "zero destination bias did not widen back identically",
                    ));
                }
                if meta.src_bias_f32.is_none_or(|mb| mb.to_bits() != dst_b.to_bits()) {
                    return Err(TranscodeError::unsupported_layout(
                        "metadata src_bias_f32 does not match zero centered offset",
                    ));
                }
                Ok(false)
            } else {
                let b_cand = b_exact as f32;
                if !b_cand.is_finite() {
                    return Err(TranscodeError::requires_requant("centered offset overflows f32"));
                }
                let b_back = b_dt.load(b_dt.store(b_cand));
                if !b_back.is_finite() {
                    return Err(TranscodeError::requires_requant(format!(
                        "centered offset overflows {}",
                        b_dt.name()
                    )));
                }
                if dst_b.to_bits() != b_back.to_bits() {
                    return Err(TranscodeError::requires_requant(
                        "destination bias does not match verified stored centered offset",
                    ));
                }
                if meta.src_bias_f32.is_none_or(|mb| {
                    !mb.is_finite()
                        || (mb.to_bits() != b_cand.to_bits() && mb.to_bits() != b_back.to_bits())
                }) {
                    return Err(TranscodeError::unsupported_layout(
                        "metadata src_bias_f32 does not match centered offset",
                    ));
                }
                if f64::from(b_back).to_bits() == b_exact.to_bits() {
                    Ok(false)
                } else if meta.allow_f16_offset_rounding
                    && meta.dst_scale_dt == Dtype::F16
                    && b_dt == Dtype::F16
                {
                    Ok(true)
                } else {
                    Err(TranscodeError::requires_requant(format!(
                        "centered offset {b_exact} is not exact in {}",
                        b_dt.name()
                    )))
                }
            }
        }
        (AffineGraph::Centered { z, d_f32, .. }, AffineGraph::Q41AddMul { m_f32: dst_b, .. }) => {
            let Some(b_dt) = meta.dst_bias_dt else {
                return Err(TranscodeError::unsupported_layout(
                    "Q4_1 destination graph requires dst_bias_dt metadata",
                ));
            };
            let b_exact = -(f64::from(z)) * f64::from(d_f32);
            if !b_exact.is_finite() || !dst_b.is_finite() {
                return Err(TranscodeError::requires_requant("non-finite centered offset"));
            }
            let b_cand = if b_exact == 0.0 { dst_b } else { b_exact as f32 };
            if (b_exact == 0.0 && dst_b != 0.0) || !b_cand.is_finite() {
                return Err(TranscodeError::requires_requant("invalid Q4_1 centered offset"));
            }
            let b_back = b_dt.load(b_dt.store(b_cand));
            if !b_back.is_finite()
                || dst_b.to_bits() != b_back.to_bits()
                || (b_exact != 0.0 && f64::from(b_back).to_bits() != b_exact.to_bits())
            {
                return Err(TranscodeError::requires_requant(
                    "Q4_1 min does not match exact centered offset",
                ));
            }
            if meta.src_bias_f32.is_none_or(|mb| mb.to_bits() != b_cand.to_bits()) {
                return Err(TranscodeError::unsupported_layout(
                    "metadata src_bias_f32 does not match centered offset",
                ));
            }
            Ok(false)
        }
        (
            AffineGraph::Q41AddMul { m_f32: src_b, .. } | AffineGraph::MlxFma { b_f32: src_b, .. },
            AffineGraph::Q41AddMul { m_f32: dst_b, .. } | AffineGraph::MlxFma { b_f32: dst_b, .. },
        ) => {
            let Some(b_dt) = meta.dst_bias_dt else {
                return Err(TranscodeError::unsupported_layout(
                    "destination bias graph requires dst_bias_dt metadata",
                ));
            };
            if !src_b.is_finite() {
                return Err(TranscodeError::invalid_scale("non-finite source bias"));
            }
            let b_back = b_dt.load(b_dt.store(src_b));
            if !b_back.is_finite() || b_back.to_bits() != src_b.to_bits() {
                return Err(TranscodeError::requires_requant(format!(
                    "source bias {src_b} does not widen back bit-identically in {}",
                    b_dt.name()
                )));
            }
            if !dst_b.is_finite() || dst_b.to_bits() != b_back.to_bits() {
                return Err(TranscodeError::requires_requant(
                    "destination graph bias does not match verified stored bias bits",
                ));
            }
            if meta.src_bias_f32.is_none_or(|mb| mb.to_bits() != src_b.to_bits()) {
                return Err(TranscodeError::unsupported_layout(
                    "metadata src_bias_f32 does not match source graph bias",
                ));
            }
            Ok(false)
        }
        (
            AffineGraph::Q41AddMul { m_f32: src_b, .. } | AffineGraph::MlxFma { b_f32: src_b, .. },
            AffineGraph::Centered { z, d_f32, .. },
        ) => {
            if meta.dst_bias_dt.is_some() {
                return Err(TranscodeError::unsupported_layout(
                    "centered destination graph must not specify dst_bias_dt",
                ));
            }
            if !src_b.is_finite() {
                return Err(TranscodeError::invalid_scale("non-finite source bias"));
            }
            let expected_b = -(f64::from(z)) * f64::from(d_f32);
            if f64::from(src_b) != expected_b {
                return Err(TranscodeError::requires_requant(format!(
                    "source bias {src_b} does not match centered offset {expected_b}"
                )));
            }
            Ok(false)
        }
        (
            AffineGraph::Centered { z: src_z, d_f32: src_d, .. },
            AffineGraph::Centered { z: dst_z, d_f32: dst_d, .. },
        ) => {
            if meta.dst_bias_dt.is_some() {
                return Err(TranscodeError::unsupported_layout(
                    "centered destination graph must not specify dst_bias_dt",
                ));
            }
            if -(f64::from(src_z)) * f64::from(src_d) != -(f64::from(dst_z)) * f64::from(dst_d) {
                return Err(TranscodeError::requires_requant(
                    "centered destination offset does not match source centered offset",
                ));
            }
            Ok(false)
        }
    }
}

/// Certify one affine group conversion across all used codes.
///
/// Validates code domain and graph-bound metadata widen-back first, then audits every active
/// code in `used`.
pub fn certify_affine_group(
    src: AffineGraph,
    dst: AffineGraph,
    used: &UsedCodes,
    meta: &MetadataWidenCheck,
    store_dt: Dtype,
    requested: FidelityClass,
) -> Result<FidelityReport, TranscodeError> {
    require_float_dtype(store_dt, "affine store dtype")?;
    src.validate()?;
    dst.validate()?;
    let max_q = src.max_code().min(dst.max_code());
    used.validate_domain(max_q)?;
    let bias_rounded = verify_graph_metadata(src, dst, meta)?;
    let mut lossless_ok = !bias_rounded;
    let mut bounded_ok = bias_rounded;
    let mut max_abs_err = 0.0_f64;
    let mut max_f16_steps = 0u64;

    for q in 0..=max_q {
        if !used.contains(q) {
            continue;
        }
        let w_src = src.decode(q);
        if !w_src.is_finite() {
            return Err(TranscodeError::non_finite_value(format!(
                "source affine graph decoded non-finite value at q={q}"
            )));
        }
        let w_dst = dst.decode(q);
        if !w_dst.is_finite() {
            return Err(TranscodeError::requires_requant(format!(
                "target affine graph decoded non-finite value at q={q}"
            )));
        }
        let s_src = store_dt.store(w_src);
        let s_dst = store_dt.store(w_dst);
        if !store_dt.load(s_src).is_finite() {
            return Err(TranscodeError::non_finite_value(format!(
                "stored source value non-finite in {} at q={q}",
                store_dt.name()
            )));
        }
        if !store_dt.load(s_dst).is_finite() {
            return Err(TranscodeError::requires_requant(format!(
                "stored target value non-finite in {} at q={q}",
                store_dt.name()
            )));
        }

        if w_src.to_bits() != w_dst.to_bits() || s_src != s_dst {
            lossless_ok = false;
        }

        let err = (f64::from(w_src) - f64::from(w_dst)).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }

        if bounded_ok {
            let h_src = f32_to_f16(w_src);
            let h_dst = f32_to_f16(w_dst);
            let both_zero = (h_src & 0x7fff) == 0 && (h_dst & 0x7fff) == 0;
            if both_zero && h_src != h_dst {
                bounded_ok = false;
            } else {
                match f16_monotonic_steps(h_src, h_dst) {
                    Some(steps) if steps <= 2 => {
                        let s64 = u64::from(steps);
                        if s64 > max_f16_steps {
                            max_f16_steps = s64;
                        }
                    }
                    _ => bounded_ok = false,
                }
            }
        }
    }

    if lossless_ok {
        return Ok(FidelityReport::LOSSLESS);
    }
    if bounded_ok {
        return match requested {
            FidelityClass::ExactNibblesFp16Offset => Ok(FidelityReport {
                achieved: FidelityClass::ExactNibblesFp16Offset,
                max_abs_err,
                max_ulp: max_f16_steps,
                ulp_domain: UlpDomain::F16,
            }),
            FidelityClass::LosslessRepack => Err(TranscodeError::fidelity_mismatch(format!(
                "affine group only satisfies ExactNibblesFp16Offset (max_ulp={max_f16_steps})"
            ))),
        };
    }
    Err(TranscodeError::requires_requant(
        "affine group failed both LosslessRepack and ExactNibblesFp16Offset certificates",
    ))
}

/// Convert one centered group `(bits, z, d_f32)` to MLX `(scale_bits, bias_bits)` in `dst_dt`,
/// returning the certified [`FidelityReport`].
pub fn centered_to_mlx_group(
    bits: u32,
    z: u16,
    d_f32: f32,
    used: &UsedCodes,
    dst_dt: Dtype,
    requested: FidelityClass,
) -> Result<(u32, u32, FidelityReport), TranscodeError> {
    if !matches!(bits, 4 | 8) || u32::from(z) > (1u32 << bits) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid centered params bits={bits} z={z}"
        )));
    }
    require_float_dtype(dst_dt, "MLX destination")?;
    used.validate_domain(if bits == 8 { 255 } else { 15 })?;
    if !d_f32.is_finite() {
        return Err(TranscodeError::invalid_scale("centered scale is non-finite"));
    }
    let b_exact = -(f64::from(z)) * f64::from(d_f32);
    if !b_exact.is_finite() {
        return Err(TranscodeError::requires_requant("centered offset overflows f64"));
    }

    let src = AffineGraph::Centered { bits, z, d_f32 };
    let s_bits = dst_dt.store(d_f32);
    let s_back = dst_dt.load(s_bits);
    if !s_back.is_finite() || s_back.to_bits() != d_f32.to_bits() {
        return Err(TranscodeError::requires_requant(format!(
            "scale {d_f32} is not bit-exact in {}",
            dst_dt.name()
        )));
    }

    let candidates: [f32; 2] = if b_exact == 0.0 {
        [0.0_f32, -0.0_f32]
    } else {
        [b_exact as f32, b_exact as f32]
    };
    let count = if b_exact == 0.0 { 2 } else { 1 };
    let mut last_err = TranscodeError::requires_requant("centered offset certificate failed");

    for &b_cand in &candidates[..count] {
        if !b_cand.is_finite() {
            return Err(TranscodeError::requires_requant("centered offset overflows f32"));
        }
        let b_bits = dst_dt.store(b_cand);
        let b_back = dst_dt.load(b_bits);
        if !b_back.is_finite() {
            return Err(TranscodeError::requires_requant(format!(
                "centered offset overflows {}",
                dst_dt.name()
            )));
        }
        let exact_in_dst = if b_exact == 0.0 {
            b_back == 0.0
        } else {
            f64::from(b_back).to_bits() == b_exact.to_bits()
        };
        if !exact_in_dst && dst_dt != Dtype::F16 {
            return Err(TranscodeError::requires_requant(format!(
                "centered offset {b_exact} is not exact in {}",
                dst_dt.name()
            )));
        }
        let meta = MetadataWidenCheck {
            src_scale_f32: d_f32,
            dst_scale_dt: dst_dt,
            src_bias_f32: Some(if exact_in_dst { b_back } else { b_cand }),
            dst_bias_dt: Some(dst_dt),
            allow_f16_offset_rounding: dst_dt == Dtype::F16 && !exact_in_dst,
        };
        let dst = AffineGraph::MlxFma { s_f32: s_back, b_f32: b_back };
        match certify_affine_group(src, dst, used, &meta, dst_dt, requested) {
            Ok(report) => return Ok((s_bits, b_bits, report)),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

/// Certify converting a `Q4_1` group `(d_h, m_h)` into a centered W4A16 group `(z in 0..=15, d)`.
pub fn q4_1_to_w4a16_centered_group(
    d_h: u16,
    m_h: u16,
    used: &UsedCodes,
    dst_dt: Dtype,
    requested: FidelityClass,
) -> Result<(u8, u32, FidelityReport), TranscodeError> {
    require_float_dtype(dst_dt, "W4A16 destination")?;
    used.validate_domain(15)?;
    let d_f32 = f16_to_f32(d_h);
    let m_f32 = f16_to_f32(m_h);
    if !d_f32.is_finite() || !m_f32.is_finite() {
        return Err(TranscodeError::invalid_scale("Q4_1 scale or min is non-finite"));
    }
    let meta = MetadataWidenCheck {
        src_scale_f32: d_f32,
        dst_scale_dt: dst_dt,
        src_bias_f32: None,
        dst_bias_dt: None,
        allow_f16_offset_rounding: false,
    };
    let (s_bits, _, _) = certify_metadata_exact(&meta)?;
    let s_back = dst_dt.load(s_bits);
    let src = AffineGraph::Q41AddMul { d_f32, m_f32 };
    for z in 0u8..=15u8 {
        if -(f64::from(z)) * f64::from(d_f32) != f64::from(m_f32) {
            continue;
        }
        let dst = AffineGraph::Centered { bits: 4, z: u16::from(z), d_f32: s_back };
        if let Ok(rep) = certify_affine_group(src, dst, used, &meta, dst_dt, requested) {
            return Ok((z, s_bits, rep));
        }
    }
    Err(TranscodeError::requires_requant(
        "Q4_1 group has no exact integer zero point z in 0..=15",
    ))
}

/// Split MLX affine groups `g_src in {64, 128}` -> `32` by repeating `(scale, bias)` headers.
pub fn split_mlx_groups(
    scales: &[u32],
    biases: &[u32],
    k: usize,
    g_src: usize,
    out_scales: &mut [u32],
    out_biases: &mut [u32],
) -> Result<(), TranscodeError> {
    if !matches!(g_src, 64 | 128) || k == 0 || !k.is_multiple_of(g_src) {
        return Err(TranscodeError::unsupported_layout(format!(
            "split_mlx_groups requires g_src in {{64, 128}} dividing k>0, got g_src={g_src} k={k}"
        )));
    }
    let src_groups = k / g_src;
    let factor = g_src / 32;
    let dst_groups = k / 32;
    if scales.len() != src_groups
        || biases.len() != src_groups
        || out_scales.len() != dst_groups
        || out_biases.len() != dst_groups
    {
        return Err(TranscodeError::unsupported_layout("split_mlx_groups slice length mismatch"));
    }
    for g in 0..src_groups {
        for r in 0..factor {
            out_scales[g * factor + r] = scales[g];
            out_biases[g * factor + r] = biases[g];
        }
    }
    Ok(())
}

/// Coalesce MLX affine groups `g_src == 32` -> `g_dst in {64, 128}` only if `k % g_dst == 0`
/// and every coalesced sub-group header `(scale, bias)` is bit-identical (else `RequiresRequant`).
pub fn coalesce_mlx_groups(
    scales: &[u32],
    biases: &[u32],
    k: usize,
    g_dst: usize,
    out_scales: &mut [u32],
    out_biases: &mut [u32],
) -> Result<(), TranscodeError> {
    if !matches!(g_dst, 64 | 128) || k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!(
            "coalesce_mlx_groups requires g_dst in {{64, 128}} and k%32==0, got g_dst={g_dst} k={k}"
        )));
    }
    let src_groups = k / 32;
    if scales.len() != src_groups || biases.len() != src_groups {
        return Err(TranscodeError::unsupported_layout(
            "coalesce_mlx_groups source slice length mismatch",
        ));
    }
    if !k.is_multiple_of(g_dst) {
        return Err(TranscodeError::requires_requant(format!(
            "cannot coalesce group 32 -> {g_dst}: k={k} is not divisible by {g_dst}"
        )));
    }
    let dst_groups = k / g_dst;
    let factor = g_dst / 32;
    if out_scales.len() != dst_groups || out_biases.len() != dst_groups {
        return Err(TranscodeError::unsupported_layout(
            "coalesce_mlx_groups output slice length mismatch",
        ));
    }
    for g in 0..dst_groups {
        let s0 = scales[g * factor];
        let b0 = biases[g * factor];
        for r in 1..factor {
            if scales[g * factor + r] != s0 || biases[g * factor + r] != b0 {
                return Err(TranscodeError::requires_requant(format!(
                    "coalesce_mlx_groups sub-group mismatch in coalesced group {g}"
                )));
            }
        }
        out_scales[g] = s0;
        out_biases[g] = b0;
    }
    Ok(())
}
