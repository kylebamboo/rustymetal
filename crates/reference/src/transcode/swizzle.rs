//! Bit-layout swizzles (adjacent-pair, non-involutive split-half-32/16) and `Q8_0` / CT repacks.

use super::{CtFormat, PackedCarrier, TranscodeError};

/// Validate adjacent-pair 4-bit packed tensor byte length for `[n, k]`.
pub fn validate_pair_bytes(
    n: usize,
    k: usize,
    carrier: PackedCarrier,
    raw_len: usize,
) -> Result<usize, TranscodeError> {
    if n == 0 || k == 0 || !k.is_multiple_of(2) {
        return Err(TranscodeError::unsupported_layout(format!(
            "invalid adjacent-pair shape [{n}, {k}]"
        )));
    }
    if matches!(carrier, PackedCarrier::U32 | PackedCarrier::I32) && !k.is_multiple_of(8) {
        return Err(TranscodeError::unsupported_layout(format!(
            "{carrier:?} adjacent-pair carrier requires k % 8 == 0, got k={k}"
        )));
    }
    let expected = n
        .checked_mul(k / 2)
        .ok_or_else(|| TranscodeError::unsupported_layout("adjacent-pair byte size overflow"))?;
    if raw_len != expected {
        return Err(TranscodeError::unsupported_layout(format!(
            "adjacent-pair byte length {raw_len} != expected {expected} for [{n}, {k}]"
        )));
    }
    Ok(expected)
}

/// GGUF `NVFP4` requires 64-weight super-blocks (`k > 0 && k % 64 == 0`).
pub fn validate_gguf_nvfp4_k(k: usize) -> Result<(), TranscodeError> {
    if k == 0 || !k.is_multiple_of(64) {
        return Err(TranscodeError::unsupported_layout(format!(
            "GGUF NVFP4 requires k > 0 and k % 64 == 0, got k={k}"
        )));
    }
    Ok(())
}

/// Non-involutive forward riffle: 32 adjacent-pair nibbles (`16 B`) -> GGUF split-half-32
/// (`Q4_0`, `Q4_1`, `MXFP4`), where `qs[j] = (q[j] & 0xf) | ((q[j + 16] & 0xf) << 4)`.
#[inline]
pub const fn swizzle_pair_to_split32(pair: &[u8; 16]) -> [u8; 16] {
    let mut qs = [0u8; 16];
    let mut m = 0usize;
    while m < 8 {
        let lo = pair[m];
        let hi = pair[8 + m];
        qs[2 * m] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        qs[2 * m + 1] = (lo >> 4) | (hi & 0xf0);
        m += 1;
    }
    qs
}

/// Non-involutive inverse riffle: GGUF split-half-32 (`16 B`) -> 32 adjacent-pair nibbles.
#[inline]
pub const fn swizzle_split32_to_pair(qs: &[u8; 16]) -> [u8; 16] {
    let mut pair = [0u8; 16];
    let mut m = 0usize;
    while m < 8 {
        let a = qs[2 * m];
        let b = qs[2 * m + 1];
        pair[m] = (a & 0x0f) | ((b & 0x0f) << 4);
        pair[8 + m] = (a >> 4) | (b & 0xf0);
        m += 1;
    }
    pair
}

/// Non-involutive forward riffle: 16 adjacent-pair nibbles (`8 B`) -> GGUF split-half-16
/// (`NVFP4` sub-block), where `qs[j] = (q[j] & 0xf) | ((q[j + 8] & 0xf) << 4)`.
#[inline]
pub const fn swizzle_pair_to_split16(pair: &[u8; 8]) -> [u8; 8] {
    let mut qs = [0u8; 8];
    let mut m = 0usize;
    while m < 4 {
        let lo = pair[m];
        let hi = pair[4 + m];
        qs[2 * m] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        qs[2 * m + 1] = (lo >> 4) | (hi & 0xf0);
        m += 1;
    }
    qs
}

/// Non-involutive inverse riffle: GGUF split-half-16 (`8 B`) -> 16 adjacent-pair nibbles.
#[inline]
pub const fn swizzle_split16_to_pair(qs: &[u8; 8]) -> [u8; 8] {
    let mut pair = [0u8; 8];
    let mut m = 0usize;
    while m < 4 {
        let a = qs[2 * m];
        let b = qs[2 * m + 1];
        pair[m] = (a & 0x0f) | ((b & 0x0f) << 4);
        pair[4 + m] = (a >> 4) | (b & 0xf0);
        m += 1;
    }
    pair
}

/// Apply [`swizzle_pair_to_split16`] across all four 16-weight sub-blocks of a 64-weight `NVFP4`
/// block (`32 B`).
pub fn swizzle_pair_to_split16_block64(pair: &[u8; 32]) -> [u8; 32] {
    let mut qs = [0u8; 32];
    for s in 0..4 {
        let off = s * 8;
        let sub: [u8; 8] = [
            pair[off],
            pair[off + 1],
            pair[off + 2],
            pair[off + 3],
            pair[off + 4],
            pair[off + 5],
            pair[off + 6],
            pair[off + 7],
        ];
        let out = swizzle_pair_to_split16(&sub);
        qs[off..off + 8].copy_from_slice(&out);
    }
    qs
}

/// Apply [`swizzle_split16_to_pair`] across all four 16-weight sub-blocks of a 64-weight `NVFP4`
/// block (`32 B`).
pub fn swizzle_split16_to_pair_block64(qs: &[u8; 32]) -> [u8; 32] {
    let mut pair = [0u8; 32];
    for s in 0..4 {
        let off = s * 8;
        let sub: [u8; 8] = [
            qs[off],
            qs[off + 1],
            qs[off + 2],
            qs[off + 3],
            qs[off + 4],
            qs[off + 5],
            qs[off + 6],
            qs[off + 7],
        ];
        let out = swizzle_split16_to_pair(&sub);
        pair[off..off + 8].copy_from_slice(&out);
    }
    pair
}

/// Exact bijection `Q8_0` signed `i8` (`-128..=127`) -> unsigned `u8` (`0..=255`, `q + 128`).
/// Never clamps `-128`.
#[inline]
pub const fn q8_i8_to_u8(q: i8) -> u8 {
    (q as u8) ^ 0x80
}

/// Exact inverse bijection unsigned `u8` (`0..=255`) -> `Q8_0` signed `i8` (`-128..=127`).
#[inline]
pub const fn q8_u8_to_i8(u: u8) -> i8 {
    (u ^ 0x80) as i8
}

/// Repack one 32-weight `Q8_0` block (`[i8; 32]`) into 8 little-endian MLX `u32` words (`u = q ^ 0x80`).
pub fn q8_0_block_to_mlx_u32(qs: &[i8; 32]) -> [u32; 8] {
    let mut words = [0u32; 8];
    for (w, out) in words.iter_mut().enumerate() {
        let base = w * 4;
        *out = u32::from_le_bytes([
            q8_i8_to_u8(qs[base]),
            q8_i8_to_u8(qs[base + 1]),
            q8_i8_to_u8(qs[base + 2]),
            q8_i8_to_u8(qs[base + 3]),
        ]);
    }
    words
}

/// Repack 8 little-endian MLX 8-bit `u32` words into one 32-weight `Q8_0` block (`[i8; 32]`).
pub fn mlx_u32_to_q8_0_block(words: &[u32; 8]) -> [i8; 32] {
    let mut qs = [0i8; 32];
    for (w, &word) in words.iter().enumerate() {
        let b = word.to_le_bytes();
        let base = w * 4;
        qs[base] = q8_u8_to_i8(b[0]);
        qs[base + 1] = q8_u8_to_i8(b[1]);
        qs[base + 2] = q8_u8_to_i8(b[2]);
        qs[base + 3] = q8_u8_to_i8(b[3]);
    }
    qs
}

/// Convert one `compressed-tensors` row into little-endian MLX `u32` words.
///
/// - [`CtFormat::IntQuantized`]: `bits == 8`, raw `I8[K]` mapped via `u8 = (q as u8) ^ 0x80`.
/// - [`CtFormat::PackQuantized`]: `bits in {4, 8}`, LE `I32[K/pack]` copied as unsigned `u32`.
pub fn ct_pack_to_mlx_row(
    format: CtFormat,
    bits: u32,
    k: usize,
    packed: &[u8],
    out_words: &mut [u32],
) -> Result<(), TranscodeError> {
    if k == 0 {
        return Err(TranscodeError::unsupported_layout("compressed-tensors k must be > 0"));
    }
    match format {
        CtFormat::IntQuantized => {
            if bits != 8 || !k.is_multiple_of(4) {
                return Err(TranscodeError::unsupported_layout(format!(
                    "compressed-tensors int-quantized requires bits=8 and k%4==0, got bits={bits} k={k}"
                )));
            }
            let expected_words = k / 4;
            if packed.len() != k || out_words.len() != expected_words {
                return Err(TranscodeError::unsupported_layout(format!(
                    "compressed-tensors int-quantized len mismatch: packed={} out_words={} for k={k}",
                    packed.len(),
                    out_words.len()
                )));
            }
            for (w, out) in out_words.iter_mut().enumerate() {
                let b = w * 4;
                *out = u32::from_le_bytes([
                    q8_i8_to_u8(packed[b] as i8),
                    q8_i8_to_u8(packed[b + 1] as i8),
                    q8_i8_to_u8(packed[b + 2] as i8),
                    q8_i8_to_u8(packed[b + 3] as i8),
                ]);
            }
            Ok(())
        }
        CtFormat::PackQuantized => {
            if !matches!(bits, 4 | 8) {
                return Err(TranscodeError::unsupported_layout(format!(
                    "compressed-tensors pack-quantized requires bits in {{4, 8}}, got {bits}"
                )));
            }
            let pack = 32 / bits as usize;
            if !k.is_multiple_of(pack) {
                return Err(TranscodeError::unsupported_layout(format!(
                    "compressed-tensors pack-quantized requires k % {pack} == 0, got k={k}"
                )));
            }
            let expected_words = k / pack;
            let expected_bytes = expected_words
                .checked_mul(4)
                .ok_or_else(|| TranscodeError::unsupported_layout("CT row byte overflow"))?;
            if packed.len() != expected_bytes || out_words.len() != expected_words {
                return Err(TranscodeError::unsupported_layout(format!(
                    "compressed-tensors pack-quantized len mismatch: packed={} out_words={} for k={k}",
                    packed.len(),
                    out_words.len()
                )));
            }
            for (w, out) in out_words.iter_mut().enumerate() {
                let b = w * 4;
                *out = u32::from_le_bytes([packed[b], packed[b + 1], packed[b + 2], packed[b + 3]]);
            }
            Ok(())
        }
    }
}

/// Reject any non-zero trailing pad bits in packed `compressed-tensors` `weight_zero_point` rows.
pub fn validate_ct_zero_point_pad(
    words: &[i32],
    cols: usize,
    bits: u32,
) -> Result<(), TranscodeError> {
    if !matches!(bits, 4 | 8) || cols == 0 {
        return Err(TranscodeError::unsupported_layout(format!(
            "CT zero-point validation requires bits in {{4, 8}} and cols > 0, got bits={bits} cols={cols}"
        )));
    }
    let pack = 32 / bits as usize;
    let words_per_row = cols.div_ceil(pack);
    if words.is_empty() || !words.len().is_multiple_of(words_per_row) {
        return Err(TranscodeError::unsupported_layout(format!(
            "CT zero-point word count {} not a positive multiple of {words_per_row}",
            words.len()
        )));
    }
    let rem = cols % pack;
    if rem == 0 {
        return Ok(());
    }
    let used_bits = (rem as u32) * bits;
    let pad_mask = !((1u32 << used_bits) - 1);
    for (row_idx, row) in words.chunks_exact(words_per_row).enumerate() {
        let tail = row[words_per_row - 1] as u32;
        if (tail & pad_mask) != 0 {
            return Err(TranscodeError::unsupported_layout(format!(
                "CT zero-point row {row_idx} has non-zero pad bits {tail:#010x} (mask {pad_mask:#010x})"
            )));
        }
    }
    Ok(())
}
