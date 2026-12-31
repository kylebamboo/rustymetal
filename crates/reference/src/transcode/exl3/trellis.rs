//! EXL3 rate admission, circular tail-biting ring unpack, and `16 × 16` lane bijection.
//!
//! Pinned to `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
//! (`pack.cu:28-56,121-135` and `exl3_dq.cuh:15-29,267-319`).

use crate::transcode::TranscodeError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RateKind {
    /// Integer rate `b in 1..=8` (`W = 16 * b`, `two_k = 2 * b`).
    Integer(u8),
    /// Alternating fractional rate `a + 0.5` for `a in 1..=3` (`W = 16 * a + 8`, `two_k = 2 * a + 1`).
    Fractional(u8),
}

/// Validated, opaque EXL3 trellis bit-rate derived from the third dimension `W` of `.trellis`.
///
/// Constructible only via [`Rate::try_from_width`] so out-of-range or zero rates cannot exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate(RateKind);

impl Rate {
    /// Parse a `.trellis` last-axis width `W` (in `i16` elements) into an admitted rate.
    pub fn try_from_width(w: usize) -> Result<Self, TranscodeError> {
        if (16..=128).contains(&w) && w.is_multiple_of(16) {
            return Ok(Self(RateKind::Integer((w / 16) as u8)));
        }
        match w {
            24 => Ok(Self(RateKind::Fractional(1))),
            40 => Ok(Self(RateKind::Fractional(2))),
            56 => Ok(Self(RateKind::Fractional(3))),
            _ => Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "unsupported EXL3 trellis width W={w}"
            ))),
        }
    }

    /// Width `W` in 16-bit halfwords per `16 × 16` subtile (`2 * W` bytes).
    #[inline]
    pub const fn width(self) -> usize {
        match self.0 {
            RateKind::Integer(b) => 16 * (b as usize),
            RateKind::Fractional(a) => 16 * (a as usize) + 8,
        }
    }

    /// Doubled bits-per-weight (`2 * b` for integer, `2 * a + 1` for fractional).
    #[inline]
    pub const fn two_k_bits(self) -> u8 {
        match self.0 {
            RateKind::Integer(b) => 2 * b,
            RateKind::Fractional(a) => 2 * a + 1,
        }
    }

    /// Returns `true` for fractional rates `1.5`, `2.5`, `3.5` (strictly `Mul1`-only).
    #[inline]
    pub const fn is_fractional(self) -> bool {
        matches!(self.0, RateKind::Fractional(_))
    }

    /// Circular ring period in bits (`16 * W`) for one `16 × 16` subtile.
    #[inline]
    pub const fn bit_period(self) -> usize {
        16 * self.width()
    }

    /// Byte count per `16 × 16` subtile (`2 * W`).
    #[inline]
    pub const fn tile_bytes(self) -> usize {
        2 * self.width()
    }
}

/// Build the exact 256-slot lane scatter bijection `perm[8 * l + j] = (row, col)` into a
/// row-major `16 × 16` subtile (`exl3_dq.cuh`).
pub const fn build_lane_perm() -> [(u8, u8); 256] {
    let mut perm = [(0u8, 0u8); 256];
    let mut l = 0usize;
    while l < 32 {
        let r = 2 * (l % 4);
        let rows = [r as u8, (r + 1) as u8, (r + 8) as u8, (r + 9) as u8];
        let c0 = (l / 4) as u8;
        let mut j = 0usize;
        while j < 8 {
            let row = rows[j & 3];
            let col = if j < 4 { c0 } else { c0 + 8 };
            perm[8 * l + j] = (row, col);
            j += 1;
        }
        l += 1;
    }
    perm
}

/// Precomputed `16 × 16` lane bijection shared by every subtile unpack.
pub const LANE_PERM: [(u8, u8); 256] = build_lane_perm();

#[inline]
fn read_le_u32(bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Extract the 16-bit trellis state for element `i in 0..256` from one subtile's circular ring.
///
/// Reads LE `u32` words MSB-first (matching upstream `pack.cu`'s adjacent-`u16` swap) and wraps
/// bits `[e - 16, e)` modulo `16 * W` strictly within the subtile.
pub(crate) fn state_at(tile_bytes: &[u8], rate: Rate, i: usize) -> Result<u16, TranscodeError> {
    if tile_bytes.len() != rate.tile_bytes() || i >= 256 {
        return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
            "EXL3 subtile state_at out of bounds (len={}, expected={}, i={i})",
            tile_bytes.len(),
            rate.tile_bytes()
        )));
    }
    let period = rate.bit_period();
    let word_count = rate.width() / 2;
    let end = match rate.0 {
        RateKind::Integer(b) => (i + 1) * usize::from(b),
        RateKind::Fractional(a) => (i + 1) * usize::from(a) + i.div_ceil(2),
    };
    let start = (period + end - 16) % period;
    let word_idx = start / 32;
    let bit_off = start % 32;
    let w0 = read_le_u32(tile_bytes, word_idx);
    let state = if bit_off <= 16 {
        (w0 >> (16 - bit_off)) & 0xffff
    } else {
        let w1 = read_le_u32(tile_bytes, (word_idx + 1) % word_count);
        ((w0 << (bit_off - 16)) | (w1 >> (48 - bit_off))) & 0xffff
    };
    Ok(state as u16)
}

/// Unpack one `16 × 16` subtile into `dst` (a `128 × 128` `[K_local, N_local]` macro-tile)
/// at `(row_off, col_off)`.
pub(super) fn unpack_subtile(
    tile_bytes: &[u8],
    rate: Rate,
    lut: &[u16; 65_536],
    dst: &mut [u16; 128 * 128],
    row_off: usize,
    col_off: usize,
) -> Result<(), TranscodeError> {
    if tile_bytes.len() != rate.tile_bytes() || row_off + 16 > 128 || col_off + 16 > 128 {
        return Err(TranscodeError::invalid_exl3_tensor_layout(
            "EXL3 subtile unpack bounds error",
        ));
    }
    for (i, &(r, c)) in LANE_PERM.iter().enumerate() {
        let state = state_at(tile_bytes, rate, i)?;
        let dst_idx = (row_off + usize::from(r)) * 128 + (col_off + usize::from(c));
        dst[dst_idx] = lut[usize::from(state)];
    }
    Ok(())
}
