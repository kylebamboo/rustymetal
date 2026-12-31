//! Inkling-2 `NVFP4`/`MXFP8` `is_w13` remaps/expansions and `FP8`/`MXFP8` scalar decoders.

use super::{
    Nvfp4OuterScale, resolve_nvfp4_outer_scale, validate_e8m0_scale, validate_ue4m3_scale,
};
use crate::gguf::ue4m3_to_f32;
use crate::mxfp8::decode_e4m3fn;
use crate::ops::mul;
use crate::transcode::swizzle::{swizzle_pair_to_split16_block64, validate_gguf_nvfp4_k};
use crate::transcode::{DecodeSchedule, TranscodeError, f64_pow2};

/// Inkling-2 expert row map (`is_w13` de-interleaves `[gate_0, up_0, ...]` -> `[gate..., up...]`).
#[inline]
pub fn inkling2_src_row(dst_r: usize, n: usize, is_w13: bool) -> Result<usize, TranscodeError> {
    if n == 0 || dst_r >= n {
        return Err(TranscodeError::unsupported_layout(format!(
            "inkling2_src_row out of range: dst_r={dst_r} n={n}"
        )));
    }
    if !is_w13 {
        return Ok(dst_r);
    }
    if !n.is_multiple_of(2) {
        return Err(TranscodeError::unsupported_layout(format!(
            "inkling2 is_w13 requires even n, got n={n}"
        )));
    }
    let half = n / 2;
    Ok(if dst_r < half { 2 * dst_r } else { 2 * (dst_r - half) + 1 })
}

/// Repack one Inkling-2 `NVFP4` expert (`U8[N, K/2]` + `F8_E4M3[N, K/16]`) with optional `is_w13`
/// de-interleave into GGUF `NVFP4` (`36 B / 64`), returning the validated outer `s2`.
pub fn inkling2_nvfp4_expert_to_gguf(
    n: usize,
    k: usize,
    is_w13: bool,
    weight_pair: &[u8],
    scales_ue4m3: &[u8],
    outer: Nvfp4OuterScale,
    out_gguf: &mut [u8],
) -> Result<f32, TranscodeError> {
    validate_gguf_nvfp4_k(k)?;
    if n == 0 || (is_w13 && !n.is_multiple_of(2)) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid Inkling-2 NVFP4 shape n={n} k={k} is_w13={is_w13}"
        )));
    }
    let s_outer = resolve_nvfp4_outer_scale(outer)?;
    let row_pair = k / 2;
    let row_sc = k / 16;
    let nv_bpr = k / 64;
    let exp_w = n
        .checked_mul(row_pair)
        .ok_or_else(|| TranscodeError::unsupported_layout("Inkling-2 weight len overflow"))?;
    let exp_s = n
        .checked_mul(row_sc)
        .ok_or_else(|| TranscodeError::unsupported_layout("Inkling-2 scale len overflow"))?;
    let exp_out = n
        .checked_mul(nv_bpr)
        .and_then(|v| v.checked_mul(36))
        .ok_or_else(|| TranscodeError::unsupported_layout("Inkling-2 GGUF out overflow"))?;
    if weight_pair.len() != exp_w || scales_ue4m3.len() != exp_s || out_gguf.len() != exp_out {
        return Err(TranscodeError::unsupported_layout("Inkling-2 NVFP4 buffer length mismatch"));
    }
    for &d in scales_ue4m3 {
        validate_ue4m3_scale(d)?;
        let eff = mul(ue4m3_to_f32(d), s_outer);
        if !eff.is_finite() || (d != 0 && eff <= 0.0) {
            return Err(TranscodeError::invalid_scale(format!(
                "Inkling-2 NVFP4 effective scale non-finite or underflowed ({eff})"
            )));
        }
    }
    for dst_r in 0..n {
        let src_r = inkling2_src_row(dst_r, n, is_w13)?;
        for nb in 0..nv_bpr {
            let mut pair64 = [0u8; 32];
            let w_off = src_r * row_pair + nb * 32;
            pair64.copy_from_slice(&weight_pair[w_off..w_off + 32]);
            let nv_qs = swizzle_pair_to_split16_block64(&pair64);
            let s_off = src_r * row_sc + nb * 4;
            let dst = &mut out_gguf[(dst_r * nv_bpr + nb) * 36..(dst_r * nv_bpr + nb + 1) * 36];
            dst[0..4].copy_from_slice(&scales_ue4m3[s_off..s_off + 4]);
            dst[4..36].copy_from_slice(&nv_qs);
        }
    }
    Ok(s_outer)
}

/// Expand Inkling-2 `MXFP8` 2-D tile scales `[E, N/32, K/32]` into per-row `[E, N, K/32]` scales
/// across `is_w13` de-interleave (`scale_1d[e, dst_r, kb] = scale_2d[e, src_r / 32, kb]`).
/// Rejects `0xff` scales (`InvalidScale`) and `0x7f`/`0xff` weights (`NonFiniteValue`).
pub fn expand_inkling2_mxfp8_scales(
    e: usize,
    n: usize,
    k: usize,
    is_w13: bool,
    weights_e4m3: &[u8],
    scales_2d: &[u8],
    out_scales_1d: &mut [u8],
) -> Result<(), TranscodeError> {
    if e == 0 || n == 0 || !n.is_multiple_of(32) || k == 0 || !k.is_multiple_of(32) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid Inkling-2 MXFP8 shape e={e} n={n} k={k}"
        )));
    }
    let n_tiles = n / 32;
    let k_blk = k / 32;
    let exp_w = e
        .checked_mul(n)
        .and_then(|v| v.checked_mul(k))
        .ok_or_else(|| TranscodeError::unsupported_layout("MXFP8 weights len overflow"))?;
    let exp_s2d = e
        .checked_mul(n_tiles)
        .and_then(|v| v.checked_mul(k_blk))
        .ok_or_else(|| TranscodeError::unsupported_layout("MXFP8 2-D scale len overflow"))?;
    let exp_s1d = e
        .checked_mul(n)
        .and_then(|v| v.checked_mul(k_blk))
        .ok_or_else(|| TranscodeError::unsupported_layout("MXFP8 1-D scale len overflow"))?;
    if weights_e4m3.len() != exp_w || scales_2d.len() != exp_s2d || out_scales_1d.len() != exp_s1d {
        return Err(TranscodeError::unsupported_layout("Inkling-2 MXFP8 buffer length mismatch"));
    }
    for &sb in scales_2d {
        validate_e8m0_scale(sb)?;
    }
    if weights_e4m3.iter().any(|&b| b == 0x7f || b == 0xff) {
        return Err(TranscodeError::non_finite_value("Inkling-2 MXFP8 contains E4M3FN NaN byte"));
    }
    for ei in 0..e {
        for dst_r in 0..n {
            let src_r = inkling2_src_row(dst_r, n, is_w13)?;
            let src_off = (ei * n_tiles + src_r / 32) * k_blk;
            let dst_off = (ei * n + dst_r) * k_blk;
            out_scales_1d[dst_off..dst_off + k_blk]
                .copy_from_slice(&scales_2d[src_off..src_off + k_blk]);
        }
    }
    Ok(())
}

/// Decode one `FP8 E4M3FN` element with multiplicative `weight_scale_inv` (`decode_e4m3fn(q) * scale`,
/// never `1 / scale`). Rejects `scale <= 0`/non-finite (`InvalidScale`) and NaN weights / non-finite
/// products (`NonFiniteValue`).
pub fn decode_fp8_block_scale(q: u8, scale: f32) -> Result<f32, TranscodeError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(TranscodeError::invalid_scale(format!(
            "FP8 weight_scale_inv must be positive finite, got {scale}"
        )));
    }
    if q == 0x7f || q == 0xff {
        return Err(TranscodeError::non_finite_value(format!("FP8 E4M3FN NaN byte {q:#04x}")));
    }
    let w = mul(decode_e4m3fn(q), scale);
    if !w.is_finite() {
        return Err(TranscodeError::non_finite_value("FP8 decoded product overflowed to Inf"));
    }
    Ok(w)
}

/// Decode one `MXFP8` (`E4M3FN` + `UE8M0`) element under the named [`DecodeSchedule`].
/// Rejects `e == 0xff` (`InvalidScale`) and `q in {0x7f, 0xff}` or overflow (`NonFiniteValue`).
pub fn decode_mxfp8_elem(q: u8, e: u8, schedule: DecodeSchedule) -> Result<f32, TranscodeError> {
    validate_e8m0_scale(e)?;
    if q == 0x7f || q == 0xff {
        return Err(TranscodeError::non_finite_value(format!("MXFP8 E4M3FN NaN byte {q:#04x}")));
    }
    let w = match schedule {
        DecodeSchedule::IeeeF64ToRn32 => {
            let s = f64_pow2(i32::from(e) - 127)
                .ok_or_else(|| TranscodeError::invalid_scale("E8M0 exponent out of range"))?;
            (f64::from(decode_e4m3fn(q)) * s) as f32
        }
        DecodeSchedule::T2AppleGpuF32 => {
            let qf = decode_e4m3fn(q);
            if e < 2 {
                let step1 = mul(qf, f32::from_bits(63 << 23));
                mul(step1, f32::from_bits((u32::from(e) + 64) << 23))
            } else {
                mul(qf, f32::from_bits(u32::from(e) << 23))
            }
        }
    };
    if !w.is_finite() {
        return Err(TranscodeError::non_finite_value(format!(
            "MXFP8 decoded product non-finite at q={q:#04x} e={e:#04x}"
        )));
    }
    Ok(w)
}
