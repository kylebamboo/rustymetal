//! Row-level affine transcoders (`Q4_0`, `Q4_1`, `Q8_0` <-> MLX 4b/8b).

use super::{
    AffineGraph, MetadataWidenCheck, UsedCodes, centered_to_mlx_group, certify_affine_group,
    certify_metadata_exact,
};
use crate::dtype::Dtype;
use crate::fp::{f16_to_f32, f32_to_f16};
use crate::transcode::swizzle::{
    mlx_u32_to_q8_0_block, q8_0_block_to_mlx_u32, swizzle_pair_to_split32, swizzle_split32_to_pair,
};
use crate::transcode::{
    FidelityClass, FidelityReport, TranscodeError, UlpDomain, require_float_dtype,
};

fn merge_reports(acc: FidelityReport, next: FidelityReport) -> FidelityReport {
    let achieved = match (acc.achieved, next.achieved) {
        (FidelityClass::LosslessRepack, FidelityClass::LosslessRepack) => {
            FidelityClass::LosslessRepack
        }
        _ => FidelityClass::ExactNibblesFp16Offset,
    };
    let ulp_domain = match achieved {
        FidelityClass::LosslessRepack => UlpDomain::F32,
        FidelityClass::ExactNibblesFp16Offset => UlpDomain::F16,
    };
    let max_abs_err = if next.max_abs_err > acc.max_abs_err {
        next.max_abs_err
    } else {
        acc.max_abs_err
    };
    let max_ulp = if next.max_ulp > acc.max_ulp { next.max_ulp } else { acc.max_ulp };
    FidelityReport { achieved, max_abs_err, max_ulp, ulp_domain }
}

/// Transcode one GGUF `Q4_0` row (`18 B / 32` weights) into MLX 4-bit `G = 32` row buffers.
pub fn q4_0_to_mlx4_row(
    q4_0_row: &[u8],
    k: usize,
    dst_dt: Dtype,
    requested: FidelityClass,
    out_words: &mut [u32],
    out_scales: &mut [u32],
    out_biases: &mut [u32],
) -> Result<FidelityReport, TranscodeError> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q4_0 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(18)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q4_0 byte length overflow"))?;
    if q4_0_row.len() != expect_bytes
        || out_words.len() != nb * 4
        || out_scales.len() != nb
        || out_biases.len() != nb
    {
        return Err(TranscodeError::unsupported_layout("Q4_0 -> MLX4 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let blk = &q4_0_row[b * 18..(b + 1) * 18];
        let d_f32 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&blk[2..18]);
        let pair = swizzle_split32_to_pair(&qs);
        let used = UsedCodes::from_pair_u4_bytes(&pair);
        let (s_bits, b_bits, rep) = centered_to_mlx_group(4, 8, d_f32, &used, dst_dt, requested)?;
        out_scales[b] = s_bits;
        out_biases[b] = b_bits;
        for w in 0..4 {
            let o = w * 4;
            out_words[b * 4 + w] =
                u32::from_le_bytes([pair[o], pair[o + 1], pair[o + 2], pair[o + 3]]);
        }
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}

/// Transcode one MLX 4-bit `G = 32` row into GGUF `Q4_0` (`18 B / 32` weights).
pub fn mlx4_to_q4_0_row(
    words: &[u32],
    scales: &[u32],
    biases: &[u32],
    k: usize,
    src_dt: Dtype,
    requested: FidelityClass,
    out_q4_0: &mut [u8],
) -> Result<FidelityReport, TranscodeError> {
    require_float_dtype(src_dt, "MLX4 source")?;
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q4_0 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(18)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q4_0 byte length overflow"))?;
    if words.len() != nb * 4
        || scales.len() != nb
        || biases.len() != nb
        || out_q4_0.len() != expect_bytes
    {
        return Err(TranscodeError::unsupported_layout("MLX4 -> Q4_0 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let s_f32 = src_dt.load(scales[b]);
        let b_f32 = src_dt.load(biases[b]);
        if !s_f32.is_finite() || !b_f32.is_finite() {
            return Err(TranscodeError::invalid_scale("MLX4 non-finite scale or bias"));
        }
        let d_h = f32_to_f16(s_f32);
        let d_f32 = f16_to_f32(d_h);
        let mut pair = [0u8; 16];
        for w in 0..4 {
            let le = words[b * 4 + w].to_le_bytes();
            pair[w * 4..w * 4 + 4].copy_from_slice(&le);
        }
        let used = UsedCodes::from_pair_u4_bytes(&pair);
        let src = AffineGraph::MlxFma { s_f32, b_f32 };
        let dst = AffineGraph::Centered { bits: 4, z: 8, d_f32 };
        let meta = MetadataWidenCheck {
            src_scale_f32: s_f32,
            dst_scale_dt: Dtype::F16,
            src_bias_f32: None,
            dst_bias_dt: None,
            allow_f16_offset_rounding: false,
        };
        let rep = certify_affine_group(src, dst, &used, &meta, Dtype::F16, requested)?;
        let qs = swizzle_pair_to_split32(&pair);
        let blk = &mut out_q4_0[b * 18..(b + 1) * 18];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..18].copy_from_slice(&qs);
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}

/// Transcode one GGUF `Q4_1` row (`20 B / 32` weights) into MLX 4-bit `G = 32` row buffers.
pub fn q4_1_to_mlx4_row(
    q4_1_row: &[u8],
    k: usize,
    dst_dt: Dtype,
    requested: FidelityClass,
    out_words: &mut [u32],
    out_scales: &mut [u32],
    out_biases: &mut [u32],
) -> Result<FidelityReport, TranscodeError> {
    require_float_dtype(dst_dt, "MLX4 destination")?;
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q4_1 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(20)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q4_1 byte length overflow"))?;
    if q4_1_row.len() != expect_bytes
        || out_words.len() != nb * 4
        || out_scales.len() != nb
        || out_biases.len() != nb
    {
        return Err(TranscodeError::unsupported_layout("Q4_1 -> MLX4 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let blk = &q4_1_row[b * 20..(b + 1) * 20];
        let d_f32 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m_f32 = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&blk[4..20]);
        let pair = swizzle_split32_to_pair(&qs);
        let used = UsedCodes::from_pair_u4_bytes(&pair);
        let meta = MetadataWidenCheck {
            src_scale_f32: d_f32,
            dst_scale_dt: dst_dt,
            src_bias_f32: Some(m_f32),
            dst_bias_dt: Some(dst_dt),
            allow_f16_offset_rounding: false,
        };
        let (s_bits, b_bits_opt, _) = certify_metadata_exact(&meta)?;
        let b_bits = b_bits_opt
            .ok_or_else(|| TranscodeError::unsupported_layout("missing Q4_1 bias metadata"))?;
        let src = AffineGraph::Q41AddMul { d_f32, m_f32 };
        let dst = AffineGraph::MlxFma { s_f32: dst_dt.load(s_bits), b_f32: dst_dt.load(b_bits) };
        let rep = certify_affine_group(src, dst, &used, &meta, dst_dt, requested)?;
        out_scales[b] = s_bits;
        out_biases[b] = b_bits;
        for w in 0..4 {
            let o = w * 4;
            out_words[b * 4 + w] =
                u32::from_le_bytes([pair[o], pair[o + 1], pair[o + 2], pair[o + 3]]);
        }
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}

/// Transcode one MLX 4-bit `G = 32` row into GGUF `Q4_1` (`20 B / 32` weights).
pub fn mlx4_to_q4_1_row(
    words: &[u32],
    scales: &[u32],
    biases: &[u32],
    k: usize,
    src_dt: Dtype,
    requested: FidelityClass,
    out_q4_1: &mut [u8],
) -> Result<FidelityReport, TranscodeError> {
    require_float_dtype(src_dt, "MLX4 source")?;
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q4_1 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(20)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q4_1 byte length overflow"))?;
    if words.len() != nb * 4
        || scales.len() != nb
        || biases.len() != nb
        || out_q4_1.len() != expect_bytes
    {
        return Err(TranscodeError::unsupported_layout("MLX4 -> Q4_1 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let s_f32 = src_dt.load(scales[b]);
        let b_f32 = src_dt.load(biases[b]);
        let mut pair = [0u8; 16];
        for w in 0..4 {
            pair[w * 4..w * 4 + 4].copy_from_slice(&words[b * 4 + w].to_le_bytes());
        }
        let used = UsedCodes::from_pair_u4_bytes(&pair);
        let meta = MetadataWidenCheck {
            src_scale_f32: s_f32,
            dst_scale_dt: Dtype::F16,
            src_bias_f32: Some(b_f32),
            dst_bias_dt: Some(Dtype::F16),
            allow_f16_offset_rounding: false,
        };
        let (d_bits, m_bits_opt, _) = certify_metadata_exact(&meta)?;
        let m_bits = m_bits_opt
            .ok_or_else(|| TranscodeError::unsupported_layout("missing Q4_1 min metadata"))?;
        let src = AffineGraph::MlxFma { s_f32, b_f32 };
        let dst = AffineGraph::Q41AddMul {
            d_f32: Dtype::F16.load(d_bits),
            m_f32: Dtype::F16.load(m_bits),
        };
        let rep = certify_affine_group(src, dst, &used, &meta, Dtype::F16, requested)?;
        let qs = swizzle_pair_to_split32(&pair);
        let blk = &mut out_q4_1[b * 20..(b + 1) * 20];
        blk[0..2].copy_from_slice(&(d_bits as u16).to_le_bytes());
        blk[2..4].copy_from_slice(&(m_bits as u16).to_le_bytes());
        blk[4..20].copy_from_slice(&qs);
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}

/// Transcode one GGUF `Q8_0` row (`34 B / 32` weights) into MLX 8-bit `G = 32` row buffers.
pub fn q8_0_to_mlx8_row(
    q8_0_row: &[u8],
    k: usize,
    dst_dt: Dtype,
    requested: FidelityClass,
    out_words: &mut [u32],
    out_scales: &mut [u32],
    out_biases: &mut [u32],
) -> Result<FidelityReport, TranscodeError> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q8_0 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(34)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q8_0 byte length overflow"))?;
    if q8_0_row.len() != expect_bytes
        || out_words.len() != nb * 8
        || out_scales.len() != nb
        || out_biases.len() != nb
    {
        return Err(TranscodeError::unsupported_layout("Q8_0 -> MLX8 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let blk = &q8_0_row[b * 34..(b + 1) * 34];
        let d_f32 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut qs = [0i8; 32];
        let mut u_bytes = [0u8; 32];
        for i in 0..32 {
            qs[i] = blk[2 + i] as i8;
            u_bytes[i] = blk[2 + i] ^ 0x80;
        }
        let used = UsedCodes::from_u8_codes(&u_bytes);
        let (s_bits, b_bits, rep) = centered_to_mlx_group(8, 128, d_f32, &used, dst_dt, requested)?;
        let words = q8_0_block_to_mlx_u32(&qs);
        out_words[b * 8..b * 8 + 8].copy_from_slice(&words);
        out_scales[b] = s_bits;
        out_biases[b] = b_bits;
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}

/// Transcode one MLX 8-bit `G = 32` row into GGUF `Q8_0` (`34 B / 32` weights).
/// True asymmetric affine-8 groups (`b != -128 * s` or failing centered audit) return
/// `RequiresRequant`.
pub fn mlx8_to_q8_0_row(
    words: &[u32],
    scales: &[u32],
    biases: &[u32],
    k: usize,
    src_dt: Dtype,
    requested: FidelityClass,
    out_q8_0: &mut [u8],
) -> Result<FidelityReport, TranscodeError> {
    require_float_dtype(src_dt, "MLX8 source")?;
    if k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!("Q8_0 requires k%32==0, got {k}")));
    }
    let nb = k / 32;
    let expect_bytes = nb
        .checked_mul(34)
        .ok_or_else(|| TranscodeError::unsupported_layout("Q8_0 byte length overflow"))?;
    if words.len() != nb * 8
        || scales.len() != nb
        || biases.len() != nb
        || out_q8_0.len() != expect_bytes
    {
        return Err(TranscodeError::unsupported_layout("MLX8 -> Q8_0 buffer length mismatch"));
    }
    let mut agg = FidelityReport::LOSSLESS;
    for b in 0..nb {
        let s_f32 = src_dt.load(scales[b]);
        let b_f32 = src_dt.load(biases[b]);
        if !s_f32.is_finite() || !b_f32.is_finite() {
            return Err(TranscodeError::invalid_scale("MLX8 non-finite scale or bias"));
        }
        let d_h = f32_to_f16(s_f32);
        let d_f32 = f16_to_f32(d_h);
        let mut blk_words = [0u32; 8];
        blk_words.copy_from_slice(&words[b * 8..b * 8 + 8]);
        let mut u_bytes = [0u8; 32];
        for w in 0..8 {
            u_bytes[w * 4..w * 4 + 4].copy_from_slice(&blk_words[w].to_le_bytes());
        }
        let used = UsedCodes::from_u8_codes(&u_bytes);
        if f64::from(b_f32) != -128.0 * f64::from(s_f32) {
            return Err(TranscodeError::requires_requant(
                "asymmetric affine-8 group cannot map losslessly to Q8_0",
            ));
        }
        let src = AffineGraph::MlxFma { s_f32, b_f32 };
        let dst = AffineGraph::Centered { bits: 8, z: 128, d_f32 };
        let meta = MetadataWidenCheck {
            src_scale_f32: s_f32,
            dst_scale_dt: Dtype::F16,
            src_bias_f32: None,
            dst_bias_dt: None,
            allow_f16_offset_rounding: false,
        };
        let rep = certify_affine_group(src, dst, &used, &meta, Dtype::F16, requested)?;
        let qs = mlx_u32_to_q8_0_block(&blk_words);
        let blk = &mut out_q8_0[b * 34..(b + 1) * 34];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = qs[i] as u8;
        }
        agg = merge_reports(agg, rep);
    }
    Ok(agg)
}
