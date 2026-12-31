//! Marlin `16x64` bounded-scratch un-shufflers and scale/zero-point inverse permutations.

use super::{
    MAX_UNSHUFFLE_SCRATCH_BYTES, check_strip_range, check_strip_scratch, checked_prod,
};
use crate::transcode::TranscodeError;

/// Fixed tile scratch for Marlin `16x64` (`perm: [u16; 1024]` + `q_tile: [[u8; 16]; 64]`).
pub const MARLIN_TILE_SCRATCH_BYTES: usize = 2048 + 1024;

const MARLIN_INTERLEAVE_4: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
const MARLIN_INTERLEAVE_8: [usize; 4] = [0, 2, 1, 3];

/// Declared Marlin `16x64` layout variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarlinVariant {
    pub bits: u32,
    pub group_size: usize,
    pub sym: bool,
    pub has_g_idx_sort: bool,
}

impl MarlinVariant {
    fn validate(&self, k: usize, n: usize, has_g_idx: bool) -> Result<(), TranscodeError> {
        if self.has_g_idx_sort {
            return if has_g_idx {
                Err(TranscodeError::requires_requant("Marlin g_idx_sort requires requantization"))
            } else {
                Err(TranscodeError::unsupported_layout(
                    "Marlin has_g_idx_sort without g_idx is unsupported",
                ))
            };
        }
        if !matches!(self.bits, 4 | 8)
            || k == 0
            || !k.is_multiple_of(16)
            || n == 0
            || !n.is_multiple_of(64)
        {
            return Err(TranscodeError::unsupported_layout(format!(
                "invalid Marlin shape bits={} k={k} n={n}",
                self.bits
            )));
        }
        let valid_group = (matches!(self.group_size, 32 | 64 | 128) && k.is_multiple_of(self.group_size))
            || self.group_size == k;
        if !valid_group {
            return Err(TranscodeError::unsupported_layout(format!(
                "invalid Marlin group_size={} for k={k}",
                self.group_size
            )));
        }
        Ok(())
    }
}

const fn build_marlin_weight_perm(bits: u32) -> [u16; 1024] {
    let mut perm = [0u16; 1024];
    let mut i = 0usize;
    while i < 32 {
        let col = i / 4;
        let r0 = i % 4;
        let rows = [2 * r0, 2 * r0 + 1, 2 * (r0 + 4), 2 * (r0 + 4) + 1];
        let mut p1 = [0u16; 8];
        let mut blk = 0usize;
        while blk < 2 {
            let mut ri = 0usize;
            while ri < 4 {
                p1[blk * 4 + ri] = (16 * rows[ri] + col + 8 * blk) as u16;
                ri += 1;
            }
            blk += 1;
        }
        let mut j = 0usize;
        while j < 4 {
            let idx = 32 * i + 8 * j;
            let offset = (256 * j) as u16;
            if bits == 4 {
                let mut s = 0usize;
                while s < 8 {
                    perm[idx + s] = p1[MARLIN_INTERLEAVE_4[s]] + offset;
                    s += 1;
                }
            } else {
                let mut half = 0usize;
                while half < 2 {
                    let mut s = 0usize;
                    while s < 4 {
                        perm[idx + half * 4 + s] = p1[half * 4 + MARLIN_INTERLEAVE_8[s]] + offset;
                        s += 1;
                    }
                    half += 1;
                }
            }
            j += 1;
        }
        i += 1;
    }
    perm
}

static MARLIN_PERM_4: [u16; 1024] = build_marlin_weight_perm(4);
static MARLIN_PERM_8: [u16; 1024] = build_marlin_weight_perm(8);

/// Exact `perm[1024]` bijection for one Marlin `16x64` tile (`bits in {4, 8}`).
pub fn marlin_weight_perm(bits: u32) -> Result<[u16; 1024], TranscodeError> {
    match bits {
        4 => Ok(MARLIN_PERM_4),
        8 => Ok(MARLIN_PERM_8),
        _ => Err(TranscodeError::unsupported_layout(format!(
            "Marlin supports bits in {{4, 8}}, got {bits}"
        ))),
    }
}

/// Marlin grouped `scale_perm` (64-element block): `scale_perm[8*i + j] = i + 8*j`.
pub const fn marlin_scale_perm() -> [usize; 64] {
    let mut p = [0usize; 64];
    let mut i = 0usize;
    while i < 8 {
        let mut j = 0usize;
        while j < 8 {
            p[8 * i + j] = i + 8 * j;
            j += 1;
        }
        i += 1;
    }
    p
}

/// Marlin channelwise `scale_perm_single` (32-element block).
pub const fn marlin_scale_perm_single() -> [usize; 32] {
    const OFFSETS: [usize; 8] = [0, 1, 8, 9, 16, 17, 24, 25];
    let mut p = [0usize; 32];
    let mut i = 0usize;
    while i < 4 {
        let mut m = 0usize;
        while m < 8 {
            p[8 * i + m] = 2 * i + OFFSETS[m];
            m += 1;
        }
        i += 1;
    }
    p
}

/// Un-shuffle a bounded `(n_start..n_start+n_tile, k_start..k_start+k_tile)` Marlin `16x64` slab
/// into row-major adjacent-pair LE `u32` `[n_tile, k_tile / pack]`.
#[allow(clippy::too_many_arguments)]
pub fn unshuffle_marlin_k_strip(
    variant: MarlinVariant,
    k: usize,
    n: usize,
    n_start: usize,
    n_tile: usize,
    k_start: usize,
    k_tile: usize,
    b_packed: &[i32],
    has_g_idx: bool,
    out_qweight: &mut [u32],
) -> Result<(), TranscodeError> {
    variant.validate(k, n, has_g_idx)?;
    check_strip_range(n_start, n_tile, n, 64, "Marlin N")?;
    check_strip_range(k_start, k_tile, k, 16, "Marlin K")?;

    let pack = 32 / variant.bits as usize;
    let k_tile_words = k_tile / pack;
    let _ = check_strip_scratch(
        n_tile,
        k_tile_words,
        MARLIN_TILE_SCRATCH_BYTES,
        MAX_UNSHUFFLE_SCRATCH_BYTES,
    )?;

    let tile_words = 1024 / pack;
    let n_tiles_total = n / 64;
    let k_tiles_total = k / 16;
    let row_words = checked_prod(n_tiles_total, tile_words, "Marlin B row words")?;
    let exp_b = checked_prod(k_tiles_total, row_words, "Marlin B len")?;
    let exp_out = checked_prod(n_tile, k_tile_words, "Marlin out_qweight len")?;
    if b_packed.len() != exp_b || out_qweight.len() != exp_out {
        return Err(TranscodeError::unsupported_layout("Marlin strip buffer length mismatch"));
    }

    let perm: &[u16; 1024] = if variant.bits == 4 { &MARLIN_PERM_4 } else { &MARLIN_PERM_8 };
    let mask = (1u32 << variant.bits) - 1;
    let words_per_k16 = 16 / pack;
    let mut q_tile = [[0u8; 16]; 64];

    let nt_start = n_start / 64;
    let nt_count = n_tile / 64;
    let kt_start = k_start / 16;
    let kt_count = k_tile / 16;

    for local_nt in 0..nt_count {
        let nt = nt_start + local_nt;
        for local_kt in 0..kt_count {
            let kt = kt_start + local_kt;
            let b_base = kt * row_words + nt * tile_words;
            for w in 0..tile_words {
                let word = b_packed[b_base + w] as u32;
                for s in 0..pack {
                    let src = perm[w * pack + s] as usize;
                    let j = src >> 8;
                    let r = (src >> 4) & 15;
                    let c = src & 15;
                    q_tile[16 * j + c][r] = ((word >> ((s as u32) * variant.bits)) & mask) as u8;
                }
            }
            for (local_c, row_qs) in q_tile.iter().enumerate() {
                let dst_row = local_nt * 64 + local_c;
                let dst_base = dst_row * k_tile_words + local_kt * words_per_k16;
                for wk in 0..words_per_k16 {
                    let mut packed_w = 0u32;
                    for slot in 0..pack {
                        let q = u32::from(row_qs[wk * pack + slot]);
                        packed_w |= q << ((slot as u32) * variant.bits);
                    }
                    out_qweight[dst_base + wk] = packed_w;
                }
            }
        }
    }
    Ok(())
}

/// Un-shuffle a full-`K` column strip `[n_start .. n_start + n_tile]` of a Marlin `16x64` tensor.
#[allow(clippy::too_many_arguments)]
pub fn unshuffle_marlin_strip(
    variant: MarlinVariant,
    k: usize,
    n: usize,
    n_start: usize,
    n_tile: usize,
    b_packed: &[i32],
    has_g_idx: bool,
    out_qweight: &mut [u32],
) -> Result<(), TranscodeError> {
    unshuffle_marlin_k_strip(variant, k, n, n_start, n_tile, 0, k, b_packed, has_g_idx, out_qweight)
}

/// Inverse-permute Marlin scales `[K/G, N]` into logical `[K/G, N]` order: grouped uses 64-block
/// `scale_perm`, channelwise (`group_size == k`) uses 32-block `scale_perm_single`.
pub fn unpermute_marlin_scales(
    variant: MarlinVariant,
    k: usize,
    n: usize,
    scales: &[u16],
    out_scales: &mut [u16],
) -> Result<(), TranscodeError> {
    variant.validate(k, n, false)?;
    let n_groups = k / variant.group_size;
    let exp = checked_prod(n_groups, n, "Marlin scales len")?;
    if scales.len() != exp || out_scales.len() != exp {
        return Err(TranscodeError::unsupported_layout("Marlin scales length mismatch"));
    }
    if variant.group_size == k {
        let p = marlin_scale_perm_single();
        for g in 0..n_groups {
            let row_off = g * n;
            for blk in 0..(n / 32) {
                let base = row_off + blk * 32;
                for (t, &dst_t) in p.iter().enumerate() {
                    out_scales[base + dst_t] = scales[base + t];
                }
            }
        }
    } else {
        let p = marlin_scale_perm();
        for g in 0..n_groups {
            let row_off = g * n;
            for blk in 0..(n / 64) {
                let base = row_off + blk * 64;
                for (t, &dst_t) in p.iter().enumerate() {
                    out_scales[base + dst_t] = scales[base + t];
                }
            }
        }
    }
    Ok(())
}

/// Unpack, un-interleave, and inverse-permute Marlin `qzeros: I32[K/G, N/pack]` into logical
/// `u8[K/G, N]` strictly using 64-block `scale_perm` (never `scale_perm_single`).
pub fn unpermute_marlin_qzeros(
    variant: MarlinVariant,
    k: usize,
    n: usize,
    qzeros: &[i32],
    out_qzeros: &mut [u8],
) -> Result<(), TranscodeError> {
    variant.validate(k, n, false)?;
    if variant.sym {
        return Err(TranscodeError::unsupported_layout("Marlin symmetric variant has no qzeros"));
    }
    let pack = 32 / variant.bits as usize;
    let n_groups = k / variant.group_size;
    let n_words = n / pack;
    let exp_in = checked_prod(n_groups, n_words, "Marlin qzeros len")?;
    let exp_out = checked_prod(n_groups, n, "Marlin out_qzeros len")?;
    if qzeros.len() != exp_in || out_qzeros.len() != exp_out {
        return Err(TranscodeError::unsupported_layout("Marlin qzeros length mismatch"));
    }
    let mask = (1u32 << variant.bits) - 1;
    let sp = marlin_scale_perm();
    let words_per_64 = 64 / pack;
    let mut zp_perm = [0u8; 64];

    for g in 0..n_groups {
        let in_row = g * n_words;
        let out_row = g * n;
        for blk in 0..(n / 64) {
            let w_base = in_row + blk * words_per_64;
            for w in 0..words_per_64 {
                let word = qzeros[w_base + w] as u32;
                if variant.bits == 4 {
                    for (s, &inter) in MARLIN_INTERLEAVE_4.iter().enumerate() {
                        zp_perm[w * 8 + inter] = ((word >> ((s as u32) * 4)) & mask) as u8;
                    }
                } else {
                    for (s, &inter) in MARLIN_INTERLEAVE_8.iter().enumerate() {
                        zp_perm[w * 4 + inter] = ((word >> ((s as u32) * 8)) & mask) as u8;
                    }
                }
            }
            let dst_base = out_row + blk * 64;
            for (t, &dst_t) in sp.iter().enumerate() {
                out_qzeros[dst_base + dst_t] = zp_perm[t];
            }
        }
    }
    Ok(())
}
