//! Strip-streamed bounded-scratch CUDA un-shufflers: AutoAWQ `gemm`, GPTQ `V1`/`V2`, Marlin `16x64`.
//!
//! Every entry point validates checked shape products, fail-closed aligned offset bounds, exact
//! slice lengths, and scratch budgets (`<= 1 MiB` un-shuffler scratch incl. tile scratch) before
//! writing a single byte to any output slice.

mod marlin;
pub use marlin::{
    MARLIN_TILE_SCRATCH_BYTES, MarlinVariant, marlin_scale_perm, marlin_scale_perm_single,
    marlin_weight_perm, unpermute_marlin_qzeros, unpermute_marlin_scales, unshuffle_marlin_k_strip,
    unshuffle_marlin_strip,
};

use super::TranscodeError;

/// Hard scratch ceiling (`1 MiB`) for any CUDA un-shuffler strip plus tile scratch.
pub const MAX_UNSHUFFLE_SCRATCH_BYTES: usize = 1024 * 1024;

/// Hard scratch ceiling (`4 MiB`) for an entire transcode pipeline.
pub const MAX_TRANSCODE_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

/// Fixed tile scratch for AutoAWQ `8x8` un-interleave (`8` input + `8` output `u32` words).
pub const AWQ_TILE_SCRATCH_BYTES: usize = 64;

/// Fixed tile scratch for GPTQ direct streaming word transpose.
pub const GPTQ_TILE_SCRATCH_BYTES: usize = 0;

/// AutoAWQ `gemm` column interleave order (`slot` -> logical column in `0..8`).
pub const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// AutoAWQ `gemm` bit shift for each logical column `0..8` inside a packed `i32` word.
pub const AWQ_SHIFT: [u32; 8] = [0, 16, 4, 20, 8, 24, 12, 28];

/// Bounded 2-D `(n_tile, k_tile)` strip geometry selected within a scratch budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripTile {
    pub n_tile: usize,
    pub k_tile: usize,
    pub strip_bytes: usize,
    pub total_scratch_bytes: usize,
}

#[inline]
pub(super) fn checked_prod(a: usize, b: usize, what: &str) -> Result<usize, TranscodeError> {
    a.checked_mul(b)
        .ok_or_else(|| TranscodeError::unsupported_layout(format!("{what} overflows usize")))
}

#[inline]
pub(super) fn check_strip_range(
    start: usize,
    tile: usize,
    total: usize,
    align: usize,
    axis: &str,
) -> Result<(), TranscodeError> {
    if tile == 0 || !tile.is_multiple_of(align) || !start.is_multiple_of(align) {
        return Err(TranscodeError::unsupported_layout(format!(
            "{axis} strip alignment invalid: start={start} tile={tile} align={align}"
        )));
    }
    if !start.checked_add(tile).is_some_and(|end| end <= total) {
        return Err(TranscodeError::unsupported_layout(format!(
            "{axis} strip range overflow or out of bounds: start={start} tile={tile} total={total}"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn check_strip_scratch(
    n_tile: usize,
    k_words: usize,
    tile_scratch_bytes: usize,
    max_bytes: usize,
) -> Result<usize, TranscodeError> {
    let words = checked_prod(n_tile, k_words, "strip word count")?;
    let strip_bytes = checked_prod(words, 4, "strip byte size")?;
    if !strip_bytes
        .checked_add(tile_scratch_bytes)
        .is_some_and(|tot| tot <= max_bytes)
    {
        return Err(TranscodeError::unsupported_layout(format!(
            "strip scratch {strip_bytes} + {tile_scratch_bytes} exceeds limit {max_bytes}"
        )));
    }
    Ok(strip_bytes)
}

/// Choose the largest full-`K` `n_tile` aligned to `n_align` (`n_align <= n_tile <= n`) such that
/// `n_tile * (k * bits / 8) + tile_scratch_bytes <= max_bytes`. Returns `UnsupportedLayout` if
/// even one aligned strip (`n_align`) exceeds the scratch budget.
pub fn choose_strip_n_tile(
    n: usize,
    k: usize,
    bits: u32,
    n_align: usize,
    tile_scratch_bytes: usize,
    max_bytes: usize,
) -> Result<usize, TranscodeError> {
    if !matches!(bits, 4 | 8) || n == 0 || k == 0 || n_align == 0 || !n.is_multiple_of(n_align) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid strip shape n={n} k={k} bits={bits} n_align={n_align}"
        )));
    }
    let pack = 32 / bits as usize;
    if !k.is_multiple_of(pack) {
        return Err(TranscodeError::unsupported_layout(format!(
            "k={k} is not a multiple of pack={pack}"
        )));
    }
    let avail = max_bytes.checked_sub(tile_scratch_bytes).ok_or_else(|| {
        TranscodeError::unsupported_layout("tile_scratch_bytes exceeds max_bytes")
    })?;
    let row_bytes = checked_prod(k / pack, 4, "row bytes")?;
    let min_strip = checked_prod(n_align, row_bytes, "minimum aligned strip")?;
    if min_strip > avail {
        return Err(TranscodeError::unsupported_layout(format!(
            "minimum full-K strip {min_strip} + {tile_scratch_bytes} exceeds {max_bytes}"
        )));
    }
    let max_rows = (avail / row_bytes).min(n);
    let n_tile = (max_rows / n_align) * n_align;
    let _ = check_strip_scratch(n_tile, k / pack, tile_scratch_bytes, max_bytes)?;
    Ok(n_tile)
}

/// Choose a bounded 2-D `(n_tile, k_tile)` strip tile within `max_bytes`.
pub fn choose_strip_tile(
    n: usize,
    k: usize,
    bits: u32,
    n_align: usize,
    k_align: usize,
    tile_scratch_bytes: usize,
    max_bytes: usize,
) -> Result<StripTile, TranscodeError> {
    if !matches!(bits, 4 | 8)
        || n == 0
        || k == 0
        || n_align == 0
        || k_align == 0
        || !n.is_multiple_of(n_align)
        || !k.is_multiple_of(k_align)
    {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid 2-D strip shape n={n} k={k} bits={bits} align=({n_align},{k_align})"
        )));
    }
    let pack = 32 / bits as usize;
    if !k_align.is_multiple_of(pack) {
        return Err(TranscodeError::unsupported_layout(format!(
            "k_align={k_align} is not a multiple of pack={pack}"
        )));
    }
    if let Ok(n_tile) = choose_strip_n_tile(n, k, bits, n_align, tile_scratch_bytes, max_bytes) {
        let strip_bytes = check_strip_scratch(n_tile, k / pack, tile_scratch_bytes, max_bytes)?;
        let total = strip_bytes.checked_add(tile_scratch_bytes).ok_or_else(|| {
            TranscodeError::unsupported_layout("strip total scratch overflow")
        })?;
        return Ok(StripTile { n_tile, k_tile: k, strip_bytes, total_scratch_bytes: total });
    }
    let avail = max_bytes.checked_sub(tile_scratch_bytes).ok_or_else(|| {
        TranscodeError::unsupported_layout("tile_scratch_bytes exceeds max_bytes")
    })?;
    let unit_row_bytes = checked_prod(k_align / pack, 4, "k_align row bytes")?;
    let unit_strip_bytes = checked_prod(n_align, unit_row_bytes, "minimum 2-D strip bytes")?;
    if unit_strip_bytes == 0 || unit_strip_bytes > avail {
        return Err(TranscodeError::unsupported_layout(format!(
            "even minimum ({n_align}, {k_align}) strip {unit_strip_bytes} + {tile_scratch_bytes} exceeds {max_bytes}"
        )));
    }
    let k_units = (avail / unit_strip_bytes).min(k / k_align);
    let k_tile = checked_prod(k_units, k_align, "k_tile")?;
    let strip_bytes = check_strip_scratch(n_align, k_tile / pack, tile_scratch_bytes, max_bytes)?;
    let total = strip_bytes
        .checked_add(tile_scratch_bytes)
        .ok_or_else(|| TranscodeError::unsupported_layout("strip total scratch overflow"))?;
    Ok(StripTile { n_tile: n_align, k_tile, strip_bytes, total_scratch_bytes: total })
}

/// Un-shuffle one column strip `[n_start .. n_start + n_tile]` of an AutoAWQ `gemm` 4-bit tensor
/// into row-major adjacent-pair LE `u32` weights `[n_tile, K/8]`, true zeros `[n_tile, K/G]`, and
/// scales `[n_tile, K/G]`. Refuses `version != "gemm"`.
#[allow(clippy::too_many_arguments)]
pub fn unshuffle_awq_gemm_strip(
    version: &str,
    k: usize,
    n: usize,
    group_size: usize,
    n_start: usize,
    n_tile: usize,
    qweight: &[i32],
    qzeros: &[i32],
    scales: &[u16],
    out_qweight: &mut [u32],
    out_qzeros: &mut [u8],
    out_scales: &mut [u16],
) -> Result<(), TranscodeError> {
    if version != "gemm" {
        return Err(TranscodeError::unsupported_layout(format!(
            "AutoAWQ only supports version \"gemm\", got {version:?}"
        )));
    }
    if !matches!(group_size, 32 | 64 | 128)
        || k == 0
        || !k.is_multiple_of(group_size)
        || n == 0
        || !n.is_multiple_of(8)
    {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid AutoAWQ shape k={k} n={n} group_size={group_size}"
        )));
    }
    check_strip_range(n_start, n_tile, n, 8, "AWQ N")?;
    let n_groups = k / group_size;
    let n_packed = n / 8;
    let k_words = k / 8;
    let _ = check_strip_scratch(n_tile, k_words, AWQ_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES)?;
    let exp_qw = checked_prod(k, n_packed, "AWQ qweight len")?;
    let exp_qz = checked_prod(n_groups, n_packed, "AWQ qzeros len")?;
    let exp_sc = checked_prod(n_groups, n, "AWQ scales len")?;
    let exp_out_qw = checked_prod(n_tile, k_words, "AWQ out_qweight len")?;
    let exp_out_meta = checked_prod(n_tile, n_groups, "AWQ out_meta len")?;
    if qweight.len() != exp_qw
        || qzeros.len() != exp_qz
        || scales.len() != exp_sc
        || out_qweight.len() != exp_out_qw
        || out_qzeros.len() != exp_out_meta
        || out_scales.len() != exp_out_meta
    {
        return Err(TranscodeError::unsupported_layout("AutoAWQ strip buffer length mismatch"));
    }

    let nb_start = n_start / 8;
    let nb_count = n_tile / 8;
    let mut in_tile = [0u32; 8];
    let mut out_tile = [0u32; 8];

    for local_nb in 0..nb_count {
        let nb = nb_start + local_nb;
        for kb in 0..k_words {
            for r in 0..8 {
                in_tile[r] = qweight[(kb * 8 + r) * n_packed + nb] as u32;
            }
            for c in 0..8 {
                let shift = AWQ_SHIFT[c];
                let mut w = 0u32;
                for (r, &src_w) in in_tile.iter().enumerate() {
                    w |= ((src_w >> shift) & 0xf) << (4 * r);
                }
                out_tile[c] = w;
            }
            for (c, &w) in out_tile.iter().enumerate() {
                out_qweight[(local_nb * 8 + c) * k_words + kb] = w;
            }
        }
        for g in 0..n_groups {
            let zw = qzeros[g * n_packed + nb] as u32;
            for c in 0..8 {
                let dst_row = local_nb * 8 + c;
                out_qzeros[dst_row * n_groups + g] = ((zw >> AWQ_SHIFT[c]) & 0xf) as u8;
                out_scales[dst_row * n_groups + g] = scales[g * n + nb * 8 + c];
            }
        }
    }
    Ok(())
}

/// Declared GPTQ checkpoint version (`V1` stores `z - 1`; `V2` stores `z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptqVersion {
    V1,
    V2,
}

/// Validated GPTQ zero-point mode: only explicit `sym = true, qzeros = None` permits midpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptqZeros<'a> {
    Symmetric,
    Asymmetric(&'a [i32]),
}

impl<'a> GptqZeros<'a> {
    pub fn from_metadata(
        sym: bool,
        qzeros: Option<&'a [i32]>,
        k: usize,
        n: usize,
        group_size: usize,
        bits: u32,
    ) -> Result<Self, TranscodeError> {
        if !matches!(bits, 4 | 8)
            || !matches!(group_size, 32 | 64 | 128)
            || k == 0
            || !k.is_multiple_of(group_size)
            || n == 0
        {
            return Err(TranscodeError::unsupported_layout(format!(
                "invalid GPTQ zeros metadata bits={bits} k={k} n={n} group={group_size}"
            )));
        }
        let pack = 32 / bits as usize;
        match (sym, qzeros) {
            (true, None) => Ok(Self::Symmetric),
            (false, None) => Err(TranscodeError::unsupported_layout(
                "GPTQ asymmetric format requires qzeros tensor",
            )),
            (_, Some(slice)) => {
                if !n.is_multiple_of(pack) {
                    return Err(TranscodeError::unsupported_layout(format!(
                        "GPTQ qzeros requires n % {pack} == 0, got n={n}"
                    )));
                }
                let expected = checked_prod(k / group_size, n / pack, "GPTQ qzeros len")?;
                if slice.len() != expected {
                    return Err(TranscodeError::unsupported_layout(format!(
                        "GPTQ qzeros len {} != expected {expected}",
                        slice.len()
                    )));
                }
                Ok(Self::Asymmetric(slice))
            }
        }
    }
}

/// Validate optional GPTQ `g_idx` (`len == k`): out-of-range values return `UnsupportedLayout`;
/// any non-identity `g_idx[kk] != (kk / group_size) as i32` returns `RequiresRequant`.
pub fn validate_gptq_g_idx(
    g_idx: Option<&[i32]>,
    k: usize,
    group_size: usize,
) -> Result<(), TranscodeError> {
    let Some(g) = g_idx else {
        return Ok(());
    };
    if group_size == 0 || k == 0 || !k.is_multiple_of(group_size) || g.len() != k {
        return Err(TranscodeError::unsupported_layout(format!(
            "GPTQ g_idx len {} invalid for k={k} group={group_size}",
            g.len()
        )));
    }
    let n_groups = k / group_size;
    for (kk, &v) in g.iter().enumerate() {
        if v < 0 || (v as usize) >= n_groups {
            return Err(TranscodeError::unsupported_layout(format!(
                "GPTQ g_idx[{kk}] = {v} out of range 0..{n_groups}"
            )));
        }
    }
    for (kk, &v) in g.iter().enumerate() {
        if (v as usize) != kk / group_size {
            return Err(TranscodeError::requires_requant(format!(
                "GPTQ non-identity g_idx[{kk}] = {v} (expected {})",
                kk / group_size
            )));
        }
    }
    Ok(())
}

#[inline]
fn unpack_gptq_qzero_slot(
    word: i32,
    slot: usize,
    bits: u32,
    version: GptqVersion,
) -> Result<u8, TranscodeError> {
    let mask = (1u32 << bits) - 1;
    let stored = ((word as u32) >> ((slot as u32) * bits)) & mask;
    let z = match version {
        GptqVersion::V1 => stored + 1,
        GptqVersion::V2 => stored,
    };
    if z > mask {
        return Err(TranscodeError::invalid_scale(format!(
            "GPTQ {version:?} zero point {z} exceeds {bits}-bit max {mask} at slot {slot}"
        )));
    }
    Ok(z as u8)
}

/// Carry-safe per-field unpack of one GPTQ `qzeros` word (`V1`: `z = stored + 1`, never
/// `+ 0x1111_1111`; refuses `z > (1 << bits) - 1` with `InvalidScale`).
pub fn unpack_gptq_qzeros_word(
    word: i32,
    bits: u32,
    version: GptqVersion,
    out: &mut [u8],
) -> Result<(), TranscodeError> {
    if !matches!(bits, 4 | 8) {
        return Err(TranscodeError::unsupported_layout(format!(
            "GPTQ supports bits in {{4, 8}}, got {bits}"
        )));
    }
    let pack = 32 / bits as usize;
    if out.len() != pack {
        return Err(TranscodeError::unsupported_layout(format!(
            "GPTQ qzeros unpack buffer len {} != {pack}",
            out.len()
        )));
    }
    for (slot, dst) in out.iter_mut().enumerate() {
        *dst = unpack_gptq_qzero_slot(word, slot, bits, version)?;
    }
    Ok(())
}

/// Un-shuffle one column strip `[n_start .. n_start + n_tile]` of a GPTQ `V1`/`V2` tensor
/// (`bits in {4, 8}`, `group_size in {32, 64, 128}`) into row-major MLX-order `[n_tile, K/pack]`.
#[allow(clippy::too_many_arguments)]
pub fn unshuffle_gptq_strip(
    version: GptqVersion,
    bits: u32,
    k: usize,
    n: usize,
    group_size: usize,
    n_start: usize,
    n_tile: usize,
    qweight: &[i32],
    zeros: GptqZeros<'_>,
    scales: &[u16],
    g_idx: Option<&[i32]>,
    out_qweight: &mut [u32],
    out_qzeros: &mut [u8],
    out_scales: &mut [u16],
) -> Result<(), TranscodeError> {
    if !matches!(bits, 4 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || k == 0
        || !k.is_multiple_of(group_size)
        || n == 0
        || !n.is_multiple_of(8)
    {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid GPTQ shape bits={bits} k={k} n={n} group={group_size}"
        )));
    }
    check_strip_range(n_start, n_tile, n, 8, "GPTQ N")?;
    let pack = 32 / bits as usize;
    let k_words = k / pack;
    let n_groups = k / group_size;
    let _ = check_strip_scratch(n_tile, k_words, GPTQ_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES)?;
    let exp_qw = checked_prod(k_words, n, "GPTQ qweight len")?;
    let exp_sc = checked_prod(n_groups, n, "GPTQ scales len")?;
    let exp_out_qw = checked_prod(n_tile, k_words, "GPTQ out_qweight len")?;
    let exp_out_meta = checked_prod(n_tile, n_groups, "GPTQ out_meta len")?;
    if qweight.len() != exp_qw
        || scales.len() != exp_sc
        || out_qweight.len() != exp_out_qw
        || out_qzeros.len() != exp_out_meta
        || out_scales.len() != exp_out_meta
    {
        return Err(TranscodeError::unsupported_layout("GPTQ strip buffer length mismatch"));
    }
    validate_gptq_g_idx(g_idx, k, group_size)?;

    if let GptqZeros::Asymmetric(qz) = zeros {
        let n_z_words = n / pack;
        let exp_qz = checked_prod(n_groups, n_z_words, "GPTQ qzeros len")?;
        if qz.len() != exp_qz {
            return Err(TranscodeError::unsupported_layout("GPTQ qzeros length mismatch"));
        }
        let zw_start = n_start / pack;
        let zw_count = n_tile / pack;
        for g in 0..n_groups {
            for lw in 0..zw_count {
                let word = qz[g * n_z_words + zw_start + lw];
                for slot in 0..pack {
                    let _ = unpack_gptq_qzero_slot(word, slot, bits, version)?;
                }
            }
        }
    }

    for local_r in 0..n_tile {
        let col = n_start + local_r;
        for kw in 0..k_words {
            out_qweight[local_r * k_words + kw] = qweight[kw * n + col] as u32;
        }
        for g in 0..n_groups {
            out_scales[local_r * n_groups + g] = scales[g * n + col];
        }
    }

    match zeros {
        GptqZeros::Symmetric => {
            let mid = (1u32 << (bits - 1)) as u8;
            out_qzeros.fill(mid);
        }
        GptqZeros::Asymmetric(qz) => {
            let n_z_words = n / pack;
            let zw_start = n_start / pack;
            let zw_count = n_tile / pack;
            for g in 0..n_groups {
                for lw in 0..zw_count {
                    let word = qz[g * n_z_words + zw_start + lw];
                    for slot in 0..pack {
                        let z = unpack_gptq_qzero_slot(word, slot, bits, version)?;
                        out_qzeros[(lw * pack + slot) * n_groups + g] = z;
                    }
                }
            }
        }
    }
    Ok(())
}
