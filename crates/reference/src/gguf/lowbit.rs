//! Q1_0 (ggml_type 41), Q2_0 (42) and PTQ1_0 (143): 1-bit, 2-bit and ternary formats with one f16 `d`
//! per 128 / 64 / 128 weights. Q1_0 keeps its sign bits verbatim. Q2_0 and PTQ1_0 repack like
//! TQ1_0 / TQ2_0 into 2-bit codes `c` in element order (16 per word) with `w = R(mul(c - 1, d))`.
//!
//! - Q1_0 (18 B / 128): `d`, `qs[16]`, element j is bit j % 8 of byte j / 8, `w = +d` for a set bit
//!   and `-d` otherwise.
//! - Q2_0 (18 B / 64): `d`, `qs[16]`, element j is bits 2(j % 4) of byte j / 4; `q - 1` in {-1, 0, 1, 2}.
//! - PTQ1_0 (28 B / 128): `qs[24]` (five base-3 digits per byte), `qh[2]` (four digits per byte), `d`;
//!   the digit order is the TQ1_0 one with 16- then 8-byte stages (`ptq1_0_stages`), the digit of a
//!   byte `b` at power `n` being `((b * 3^n mod 256) * 3) >> 8`.
//!
//! Q2_K and Q3_K also keep their GGUF super-blocks verbatim.

use super::{GgufFormat, Planes, byte, le16};
use crate::{fp::f16_to_f32, ops::{mul, sub}};

#[inline]
pub(super) fn dequant_q1_0(p: &Planes, k: usize, row: usize, col: usize) -> f32 {
    let block = row * GgufFormat::Q1_0.qs_per_row(k) + 9 * (col / 128);
    let word = p.qs[block + 1 + (col % 128) / 16];
    let sign = if (word >> (col % 16)) & 1 == 0 { -1.0 } else { 1.0 };
    mul(sign, f16_to_f32(p.qs[block] as u16))
}

#[inline]
pub(super) fn dequant_q4_0(p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    let block = n * GgufFormat::Q4_0.qs_per_row(k_total) + 9 * (kk / 32);
    let kb = kk % 32;
    let packed = p.qs[block + 1 + (kb % 16) / 2];
    let code = (packed >> (8 * (kb % 2) + 4 * (kb / 16))) & 0xf;
    mul((code as i32 - 8) as f32, f16_to_f32(p.qs[block] as u16))
}

#[inline]
pub(super) fn dequant_q8_0(p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    // Verbatim 34-byte blocks as 17 zero-extended LE u16 elements per 32 weights:
    // d[0] (f16), qs[1..17] (32 i8).
    let b = n * GgufFormat::Q8_0.qs_per_row(k_total) + 17 * (kk / 32);
    let kb = kk % 32;
    let d = f16_to_f32(p.qs[b] as u16);
    let q = ((p.qs[b + 1 + kb / 2] >> (8 * (kb % 2))) as u8 as i8) as f32;
    mul(d, q)
}

#[inline]
pub(super) fn dequant_q6_k(p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    // Verbatim 210-byte super-blocks as 105 zero-extended LE u16 elements per 256 weights:
    // ql[0..64] (128 B), qh[64..96] (64 B), scales[96..104] (16 i8), d[104] (f16).
    let b = n * GgufFormat::Q6K.qs_per_row(k_total) + 105 * (kk / 256);
    let kb = kk % 256;
    let h = kb / 128;
    let t = (kb % 128) / 32;
    let l = kb % 32;
    let ql_byte_idx = 64 * h + 32 * (t & 1) + l;
    let ql_byte = (p.qs[b + ql_byte_idx / 2] >> (8 * (ql_byte_idx % 2))) & 0xff;
    let lo4 = (ql_byte >> (4 * (t / 2))) & 0xf;
    let qh_byte_idx = 32 * h + l;
    let qh_byte = (p.qs[b + 64 + qh_byte_idx / 2] >> (8 * (qh_byte_idx % 2))) & 0xff;
    let hi2 = (qh_byte >> (2 * t)) & 3;
    let q = lo4 | (hi2 << 4);
    let s = kb / 16;
    let sc_byte = (p.qs[b + 96 + s / 2] >> (8 * (s % 2))) & 0xff;
    let sc = (sc_byte as u8 as i8) as f32;
    let d = f16_to_f32(p.qs[b + 104] as u16);
    mul(mul(d, sc), (q as i32 - 32) as f32)
}

#[inline]
pub(super) fn dequant_q2_k(p: &Planes, k: usize, row: usize, col: usize) -> f32 {
    let b = row * GgufFormat::Q2K.qs_per_row(k) + 21 * (col / 256);
    let block = &p.qs[b..b + 21];
    let kb = col % 256;
    let sc = byte(block, kb / 16);
    let d = f16_to_f32(block[20] as u16);
    let dmin = f16_to_f32((block[20] >> 16) as u16);
    let qi = 32 * (kb / 128) + kb % 32;
    let q = (byte(&block[4..20], qi) >> (2 * ((kb / 32) % 4))) & 3;
    sub(mul(mul(d, (sc & 15) as f32), q as f32), mul(dmin, (sc >> 4) as f32))
}

#[inline]
pub(super) fn dequant_q3_k(p: &Planes, k: usize, row: usize, col: usize) -> f32 {
    let b = row * GgufFormat::Q3K.qs_per_row(k) + 55 * (col / 256);
    let block = &p.qs[b..b + 55];
    let byte16 = |offset: usize| (block[offset / 2] >> (8 * (offset % 2))) & 0xff;
    let kb = col % 256;
    let i = kb / 16;
    let low4 = (byte16(96 + i % 8) >> (4 * (i / 8))) & 15;
    let high2 = (byte16(104 + i % 4) >> (2 * (i / 4))) & 3;
    let s = (low4 | (high2 << 4)) as i32 - 32;
    let hbit = (byte16(kb % 32) >> (kb / 32)) & 1;
    let qi = 32 * (kb / 128) + kb % 32;
    let lo = (byte16(32 + qi) >> (2 * ((kb / 32) % 4))) & 3;
    let q = lo as i32 - if hbit == 0 { 4 } else { 0 };
    mul(mul(f16_to_f32(block[54] as u16), s as f32), q as f32)
}

pub(super) fn repack_q2_0(blk: &[u8], out: &mut [u32]) -> u32 {
    for (w, o) in out[..4].iter_mut().enumerate() {
        *o = u32::from_le_bytes([blk[2 + 4 * w], blk[3 + 4 * w], blk[4 + 4 * w], blk[5 + 4 * w]]);
    }
    le16(blk)
}

pub(super) fn repack_ptq1_0(blk: &[u8], out: &mut [u32]) -> u32 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let digit = |b: u8, n: usize| ((b.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as u32;
    out[..8].fill(0);
    let mut put = |e: usize, c: u32| out[e / 16] |= c << (2 * (e % 16));
    for n in 0..5 {
        for (m, &b) in blk[..16].iter().enumerate() {
            put(16 * n + m, digit(b, n));
        }
        for (m, &b) in blk[16..24].iter().enumerate() {
            put(80 + 8 * n + m, digit(b, n));
        }
    }
    for n in 0..4 {
        for (h, &b) in blk[24..26].iter().enumerate() {
            put(120 + 2 * n + h, digit(b, n));
        }
    }
    le16(&blk[26..])
}
