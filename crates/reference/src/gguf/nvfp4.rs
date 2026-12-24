//! NVFP4 (ggml_type 40, NVIDIA FP4): 64 weights per 36-byte block, `d[4]` (one UE4M3 scale per 16
//! weights) then `qs[32]` (E2M1 nibbles; within each 16-weight sub-block element j < 8 is the low
//! nibble of byte j and element j + 8 its high nibble). The values are the doubled E2M1 integers of
//! `KVALUES_MXFP4`; the scale decode halves to compensate (`ggml_ue4m3_to_fp32`).
//!
//! A GGUF NVFP4 tensor travels with an F32 per-tensor scale tensor (`<name>.scale`, the model's
//! second-level scale; scalar, one per output row, or one per expert) that the GGUF reference
//! applies to the matmul output. Here it is stored per row in a compact `META: U32 [N, 1 + K/64]`
//! plane (`4.508 bpw` at `K = 4096`): word `0` of each row holds `row_scale_2.to_bits()` (`1.0f32`
//! at repack, multiplied in place by [`apply_nvfp4_scales`]), and words `1 .. 1 + K/64` hold the
//! 4 raw `u8` `UE4M3` block scales packed little-endian (`u32::from_le_bytes([d0, d1, d2, d3])`).
//! Dequantization computes `scale = mul(ue4m3_to_f32(d), row_scale_2)` and `w = R(mul(kv, scale))`,
//! staying `0-ULP` identical to the expanded layout without FP16 scale underflow. The activation-side
//! `input_scale` of the reference cancels (the activations are not quantised here) and is not read.

use crate::ops::mul;

/// GGUF reference `ggml_ue4m3_to_fp32`: unsigned E4M3 scale halved, as f32 (exact; the sign bit is
/// ignored, 0 and 0x7f decode to 0).
#[inline]
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (exp, man) = ((x >> 3) as u32 & 0xf, (x & 7) as u32);
    let raw = if exp == 0 { man as f32 * f32::from_bits(0x3b00_0000) } else { f32::from_bits(((exp + 120) << 23) | (man << 20)) };
    raw * 0.5
}

/// The f32 value of `kv` (an entry of `KVALUES_MXFP4`) times the f32 scale `scale`.
#[inline]
pub fn nvfp4_value(scale: u32, kv: i8) -> f32 {
    mul(kv as f32, f32::from_bits(scale))
}

/// One NVFP4 block -> 8 words of nibbles in element order (element e at bits 4(e mod 8) of word
/// e / 8) and returns the packed 4-byte LE `u32` of raw `UE4M3` block scales `d[0..4]`.
pub(super) fn repack_nvfp4(blk: &[u8], qs: &mut [u32]) -> u32 {
    qs[..8].fill(0);
    for e in 0..64 {
        let (s, j) = (e / 16, e % 16);
        let b = blk[4 + 8 * s + j % 8];
        let q = if j < 8 { b & 0xf } else { b >> 4 };
        qs[e / 8] |= (q as u32) << (4 * (e % 8));
    }
    u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]])
}

/// Multiply the per-row `row_scale_2` word (word `0` of each row) of a repacked compact NVFP4 meta
/// plane (`n` rows of `1 + k / 64` words; `scales` holds one f32 per row, or one per
/// `n / scales.len()` consecutive rows, or a single value) in place: the tensor scale of a GGUF
/// NVFP4 tensor. Error when `scales.len()` does not divide `n`.
pub fn apply_nvfp4_scales(meta: &mut [u32], n: usize, k: usize, scales: &[f32]) -> Result<(), String> {
    if scales.is_empty() || !n.is_multiple_of(scales.len()) {
        return Err(format!("nvfp4: {} scales for {n} rows", scales.len()));
    }
    let per_row = 1 + k / 64;
    if k == 0 || !k.is_multiple_of(64) || meta.len() != n * per_row {
        return Err(format!("nvfp4: meta plane of {} words for [{n}, {k}]", meta.len()));
    }
    let rows_per = n / scales.len();
    for (r, row) in meta.chunks_exact_mut(per_row).enumerate() {
        let s = scales[r / rows_per];
        row[0] = mul(f32::from_bits(row[0]), s).to_bits();
    }
    Ok(())
}
