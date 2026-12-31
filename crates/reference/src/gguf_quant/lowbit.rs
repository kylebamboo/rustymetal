//! GGUF `NVFP4`, `Q1_0`, `Q2_0`, `PTQ1_0`, `TQ1_0` and `TQ2_0` encoders: the GGUF reference's
//! `quantize_row_{nvfp4,q1_0,q2_0,ptq1_0,tq1_0,tq2_0}_ref` (the matching `quantize_*` entry points
//! ignore importance weights, as here).

use super::{OutBuf, mxfp4::best_index_mxfp4, prepare, prepare_weights, scale16};
use crate::gguf::{ue4m3_to_f32, GgufFormat};
use crate::ops::ieee::{add, div, mul, round};

/// GGUF reference `ggml_fp32_to_ue4m3` for a non-negative `x`: round-half-up to a 3-bit mantissa,
/// saturating at 0x7e (448) from E4M3 exponent 15 on, so (as in ggml) any x >= 256 encodes as 448, subnormals (`man * 2^-9`) for exponents below the E4M3 range.
fn f32_to_ue4m3(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = if x > 448.0 { 448.0 } else { x };
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127 + 7;
    let man = ((bits >> 20) & 7) as i32;
    if e <= 0 {
        let m = (mul(x, 512.0) + 0.5) as i32; // truncating conversion of the (positive) sum
        return if m < 1 { 0 } else { m.min(7) as u8 };
    }
    if e >= 15 {
        return 0x7e;
    }
    let m = man + ((bits >> 19) & 1) as i32;
    let (m, e) = if m > 7 { (0, e + 1) } else { (m, e) };
    if e >= 15 { 0x7e } else { ((e << 3) | m) as u8 }
}

/// `NVFP4` blocks of `row`: 36 bytes per 64 values (`d[4]`, `qs[32]`).
pub fn quantize_nvfp4(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::NVFP4;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 64 * 36];
    quantize_nvfp4_into(x, &mut OutBuf::new(&mut out));
    Ok(out)
}

pub(super) fn quantize_nvfp4_into(x: &[f32], out: &mut OutBuf<'_>) {
    for blk in x.as_chunks::<64>().0 {
        let mut qs = [0u8; 32];
        for (s, sub) in blk.as_chunks::<16>().0.iter().enumerate() {
            let amax = sub.iter().fold(0.0f32, |m, &v| if m < v.abs() { v.abs() } else { m });
            let ue = f32_to_ue4m3(div(amax, 6.0));
            out.push(ue);
            let d = ue4m3_to_f32(ue);
            for j in 0..8 {
                qs[8 * s + j] = best_index_mxfp4(sub[j], d) | (best_index_mxfp4(sub[j + 8], d) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
}

/// `Q1_0` blocks: 18 bytes per 128 values: `d` = mean |x| (f16), then one sign bit per value (set for x >= 0).
pub fn quantize_q1_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q1_0;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 128 * 18];
    quantize_q1_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_q1_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::Q1_0;
    for (b, blk) in x.as_chunks::<128>().0.iter().enumerate() {
        let sum = blk.iter().fold(0.0f32, |s, &v| add(s, v.abs()));
        out.extend_from_slice(&scale16(fmt, div(sum, 128.0), b, "scale")?.to_le_bytes());
        let mut bits = [0u8; 16];
        for (j, &v) in blk.iter().enumerate() {
            if v >= 0.0 {
                bits[j / 8] |= 1 << (j % 8);
            }
        }
        out.extend_from_slice(&bits);
    }
    Ok(())
}

/// `Q2_0` blocks: 18 bytes per 64 values: `d` = max |x| (f16, the unrounded value drives the codes),
/// then `round(x / d) + 1` clamped to 0..3 at 2 bits per value.
pub fn quantize_q2_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q2_0;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 64 * 18];
    quantize_q2_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_q2_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::Q2_0;
    for (b, blk) in x.as_chunks::<64>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
        let id = if amax > 0.0 { div(1.0, amax) } else { 0.0 };
        out.extend_from_slice(&scale16(fmt, amax, b, "scale")?.to_le_bytes());
        let mut qs = [0u8; 16];
        for (j, &v) in blk.iter().enumerate() {
            let q = (round(mul(v, id)) as i32 + 1).clamp(0, 3) as u8;
            qs[j / 4] |= q << (2 * (j % 4));
        }
        out.extend_from_slice(&qs);
    }
    Ok(())
}

/// `PTQ1_0` blocks: 28 bytes per 128 values: `qs[24]`, `qh[2]` (base-3 digits `round(x / d) + 1`, packed as
/// ceil(256 t / 243) so the decoder's `(b * 3^n mod 256) * 3 >> 8` recovers them), then `d` = max |x| (f16).
pub fn quantize_ptq1_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::PTQ1_0;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 128 * 28];
    quantize_ptq1_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_ptq1_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::PTQ1_0;
    for (b, blk) in x.as_chunks::<128>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
        let id = if amax != 0.0 { div(1.0, amax) } else { 0.0 };
        let trit = |v: f32| (round(mul(v, id)) as i32 + 1) as u32;
        let ceil243 = |q: u32| (q * 256).div_ceil(243) as u8;
        // 16-byte stage (5 digits per byte, elements 16n + m), then the 8-byte stage from element 80
        for (c, base, bytes) in [(16usize, 0usize, 16usize), (8, 80, 8)] {
            for m in 0..bytes {
                let q = (0..5).fold(0u32, |q, n| q * 3 + trit(blk[base + m + n * c]));
                out.push(ceil243(q));
            }
        }
        for h in 0..2 {
            let q = (0..4).fold(0u32, |q, m| q * 3 + trit(blk[120 + h + m * 2]));
            out.push(ceil243(q * 3));
        }
        out.extend_from_slice(&scale16(fmt, amax, b, "scale")?.to_le_bytes());
    }
    Ok(())
}

#[inline]
fn tq_trit(v: f32, amax: f32, id: f32) -> u32 {
    let scaled = if id.is_finite() { mul(v, id) } else { div(v, amax) };
    (round(scaled) as i32 + 1) as u32
}

/// `TQ1_0` blocks: 54 bytes per 256 values: `qs[48]`, `qh[4]` (base-3 digits `round(x / d) + 1`,
/// packed as `ceil(256 * q / 243)`), then `d` = max |x| (f16, unrounded `amax` drives trits).
pub fn quantize_tq1_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::TQ1_0;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 54];
    quantize_tq1_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_tq1_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::TQ1_0;
    let ceil243 = |q: u32| (q * 256).div_ceil(243) as u8;
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
        let id = if amax != 0.0 { div(1.0, amax) } else { 0.0 };
        let trit = |v: f32| tq_trit(v, amax, id);
        for (c, base, bytes) in [(32usize, 0usize, 32usize), (16, 160, 16)] {
            for m in 0..bytes {
                let q = (0..5).fold(0u32, |q, n| q * 3 + trit(blk[base + m + n * c]));
                out.push(ceil243(q));
            }
        }
        for h in 0..4 {
            let q = (0..4).fold(0u32, |q, n| q * 3 + trit(blk[240 + h + n * 4]));
            out.push(ceil243(q * 3));
        }
        out.extend_from_slice(&scale16(fmt, amax, b, "scale")?.to_le_bytes());
    }
    Ok(())
}

/// `TQ2_0` blocks: 66 bytes per 256 values: `qs[64]` (2-bit codes `round(x / d) + 1` in `{0, 1, 2}`
/// at layout `128*h + 32*t + m`), then `d` = max |x| (f16, unrounded `amax` drives trits).
pub fn quantize_tq2_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::TQ2_0;
    let _ = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * 66];
    quantize_tq2_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

pub(super) fn quantize_tq2_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    let fmt = GgufFormat::TQ2_0;
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
        let id = if amax != 0.0 { div(1.0, amax) } else { 0.0 };
        let trit = |v: f32| tq_trit(v, amax, id);
        for h in 0..2 {
            for m in 0..32 {
                let mut byte = 0u8;
                for t in 0..4 {
                    byte |= ((trit(blk[128 * h + 32 * t + m]) & 3) as u8) << (2 * t);
                }
                out.push(byte);
            }
        }
        out.extend_from_slice(&scale16(fmt, amax, b, "scale")?.to_le_bytes());
    }
    Ok(())
}
