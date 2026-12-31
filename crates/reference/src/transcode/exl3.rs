//! Pure-Rust `C0` EXL3 dense-plane decoder (`reference::transcode::exl3`).
//!
//! Pins `ExLlamaV3` (`a7c9ade2940f58281d77a556699ccb3c1bfe8454`) `reconstruct_had_tile` scalar
//! fallback at `0-ULP` bit equality. Contract: `docs/FP_CONTRACT_EXL3.md`.

pub mod codebook;
pub mod fwht;
pub mod trellis;

#[cfg(test)]
mod tests;

use crate::ops::half::is_finite_f16;
use crate::transcode::TranscodeError;

pub use codebook::{Codebook, CodebookMarkers, build_lut, lut_for, try_select_codebook};
pub use fwht::{INV_SQRT_128_F16, fwht_128_norm};
pub use trellis::{LANE_PERM, Rate, build_lane_perm};
#[cfg(test)]
use trellis::state_at;

/// Number of elements along each axis of one EXL3 dense Hadamard macro-tile.
pub const EXL3_TILE_DIM: usize = 128;
/// Number of binary16 elements in one `128 × 128` macro-tile (`16_384`, `32 KiB`).
pub const EXL3_TILE_ELEMS: usize = EXL3_TILE_DIM * EXL3_TILE_DIM;

/// Declared storage carrier dtype for `.trellis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrellisDtype {
    I16,
    Other,
}

/// Declared storage carrier dtype for modern `.suh`/`.svh` scale vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleF16Dtype {
    F16,
    Other,
}

/// Declared storage carrier dtype for legacy `.su`/`.sv` packed sign vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacySignDtype {
    I16,
    U16,
    Other,
}

/// Borrowed view of a modern `.suh` or `.svh` finite F16 scale vector.
#[derive(Clone, Copy, Debug)]
pub struct ScaleF16View<'a> {
    pub dtype: ScaleF16Dtype,
    pub len: usize,
    pub bytes: &'a [u8],
}

/// Borrowed view of a legacy `.su` or `.sv` packed 16-bit sign word vector.
#[derive(Clone, Copy, Debug)]
pub struct LegacySignView<'a> {
    pub dtype: LegacySignDtype,
    pub len: usize,
    pub bytes: &'a [u8],
}

/// Borrowed input views for one EXL3 dense weight plane (or one individual expert plane).
#[derive(Clone, Copy, Debug)]
pub struct Exl3Input<'a> {
    pub k: usize,
    pub n: usize,
    pub trellis_shape: [usize; 3],
    pub trellis_dtype: TrellisDtype,
    pub trellis: &'a [u8],
    pub markers: CodebookMarkers,
    pub suh: Option<ScaleF16View<'a>>,
    pub su: Option<LegacySignView<'a>>,
    pub svh: Option<ScaleF16View<'a>>,
    pub sv: Option<LegacySignView<'a>>,
}

/// Borrowed, preflight-validated scale carrier for one EXL3 axis (`suh`/`su` or `svh`/`sv`).
///
/// Stores zero heap copies: modern F16 vectors are scanned in-place during construction and only
/// the active `128` scales for a tile are materialized onto the stack in `try_decode_tile`.
#[derive(Clone, Copy, Debug)]
enum AxisScaleView<'a> {
    ModernF16(&'a [u8]),
    LegacySign(&'a [u8]),
}

impl<'a> AxisScaleView<'a> {
    fn load_tile_scales(
        self,
        start: usize,
        dst: &mut [u16; EXL3_TILE_DIM],
    ) -> Result<(), TranscodeError> {
        match self {
            Self::ModernF16(bytes) => {
                let off = checked_mul(start, 2, "modern scale byte offset")?;
                let end = off.checked_add(EXL3_TILE_DIM * 2).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 modern scale end overflow")
                })?;
                let window = bytes.get(off..end).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 modern scale slice out of bounds")
                })?;
                for (slot, chunk) in dst.iter_mut().zip(window.as_chunks::<2>().0.iter()) {
                    *slot = u16::from_le_bytes(*chunk);
                }
                Ok(())
            }
            Self::LegacySign(bytes) => {
                let word_start = start / 16;
                let off = checked_mul(word_start, 2, "legacy sign byte offset")?;
                let end = off.checked_add((EXL3_TILE_DIM / 16) * 2).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 legacy sign end overflow")
                })?;
                let window = bytes.get(off..end).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 legacy sign slice out of bounds")
                })?;
                for (w_idx, chunk) in window.as_chunks::<2>().0.iter().enumerate() {
                    let word = u16::from_le_bytes(*chunk);
                    let base = w_idx * 16;
                    for bit in 0..16 {
                        dst[base + bit] = if ((word >> bit) & 1) != 0 { 0xbc00 } else { 0x3c00 };
                    }
                }
                Ok(())
            }
        }
    }
}

/// Validated EXL3 dense-plane decoder holding borrowed trellis and axis scale views.
#[derive(Debug)]
pub struct Exl3Decoder<'a> {
    k: usize,
    n: usize,
    rate: Rate,
    codebook: Codebook,
    lut: &'static [u16; 65_536],
    trellis: &'a [u8],
    suh: AxisScaleView<'a>,
    svh: AxisScaleView<'a>,
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, TranscodeError> {
    a.checked_mul(b)
        .ok_or_else(|| TranscodeError::invalid_exl3_tensor_layout(format!("EXL3 {what} overflow")))
}

fn validate_axis_scales<'a>(
    axis_name: &str,
    dim: usize,
    modern: Option<ScaleF16View<'a>>,
    legacy: Option<LegacySignView<'a>>,
) -> Result<AxisScaleView<'a>, TranscodeError> {
    match (modern, legacy) {
        (Some(_), Some(_)) => Err(TranscodeError::invalid_exl3_tensor_layout(format!(
            "EXL3 {axis_name} axis provides both modern F16 and legacy sign carriers"
        ))),
        (None, None) => Err(TranscodeError::invalid_exl3_tensor_layout(format!(
            "EXL3 {axis_name} axis missing scale carrier"
        ))),
        (Some(view), None) => {
            if view.dtype != ScaleF16Dtype::F16 {
                return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                    "EXL3 {axis_name} modern scale carrier must be F16"
                )));
            }
            let expected_bytes = checked_mul(dim, 2, "axis scale bytes")?;
            if view.len != dim || view.bytes.len() != expected_bytes {
                return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                    "EXL3 {axis_name} scale length mismatch: declared {}, bytes {}, expected {dim} ({expected_bytes} B)",
                    view.len,
                    view.bytes.len()
                )));
            }
            for (idx, chunk) in view.bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes(*chunk);
                if !is_finite_f16(bits) {
                    return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                        "EXL3 {axis_name} scale[{idx}] is non-finite ({bits:#06x})"
                    )));
                }
            }
            Ok(AxisScaleView::ModernF16(view.bytes))
        }
        (None, Some(view)) => {
            if !matches!(view.dtype, LegacySignDtype::I16 | LegacySignDtype::U16) {
                return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                    "EXL3 {axis_name} legacy sign carrier must be I16 or U16"
                )));
            }
            let expected_words = dim / 16;
            let expected_bytes = checked_mul(expected_words, 2, "legacy sign bytes")?;
            if view.len != expected_words || view.bytes.len() != expected_bytes {
                return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                    "EXL3 {axis_name} legacy sign length mismatch: declared {}, bytes {}, expected {expected_words} ({expected_bytes} B)",
                    view.len,
                    view.bytes.len()
                )));
            }
            Ok(AxisScaleView::LegacySign(view.bytes))
        }
    }
}

impl<'a> Exl3Decoder<'a> {
    /// Validate EXL3 dense geometry, codebook admission, trellis shape/bytes, and both axis
    /// scale vectors before initializing any LUT or decoding any tile.
    pub fn try_new(input: Exl3Input<'a>) -> Result<Self, TranscodeError> {
        if input.k == 0
            || input.n == 0
            || !input.k.is_multiple_of(EXL3_TILE_DIM)
            || !input.n.is_multiple_of(EXL3_TILE_DIM)
        {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 dense K={} N={} must be nonzero multiples of 128",
                input.k, input.n
            )));
        }
        if input.trellis_dtype != TrellisDtype::I16 {
            return Err(TranscodeError::invalid_exl3_tensor_layout(
                "EXL3 .trellis dtype must be I16",
            ));
        }
        let k_tiles = input.k / 16;
        let n_tiles = input.n / 16;
        let [s0, s1, w] = input.trellis_shape;
        if s0 != k_tiles || s1 != n_tiles {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 .trellis shape [{s0}, {s1}, {w}] does not match [{k_tiles}, {n_tiles}, W]"
            )));
        }
        let rate = Rate::try_from_width(w)?;
        let codebook = try_select_codebook(input.markers, rate)?;
        let total_subtiles = checked_mul(k_tiles, n_tiles, "subtile count")?;
        let expected_bytes = checked_mul(total_subtiles, rate.tile_bytes(), "trellis bytes")?;
        if input.trellis.len() != expected_bytes {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 .trellis byte length {} != expected {expected_bytes}",
                input.trellis.len()
            )));
        }
        let suh = validate_axis_scales("suh/su", input.k, input.suh, input.su)?;
        let svh = validate_axis_scales("svh/sv", input.n, input.svh, input.sv)?;
        let lut = lut_for(codebook);
        Ok(Self {
            k: input.k,
            n: input.n,
            rate,
            codebook,
            lut,
            trellis: input.trellis,
            suh,
            svh,
        })
    }

    #[inline]
    pub const fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub const fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub const fn rate(&self) -> Rate {
        self.rate
    }

    #[inline]
    pub const fn codebook(&self) -> Codebook {
        self.codebook
    }

    /// Decode one `128 × 128` macro-tile at `128`-aligned absolute coordinates `(k_start, n_start)`
    /// into transposed `[N_local = 128, K_local = 128]` binary16 bits in `out_nk`.
    ///
    /// On any layout or non-finite error, `out_nk` is left completely untouched.
    pub fn try_decode_tile(
        &self,
        k_start: usize,
        n_start: usize,
        out_nk: &mut [u16],
    ) -> Result<(), TranscodeError> {
        if out_nk.len() != EXL3_TILE_ELEMS {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 tile output length {} != {EXL3_TILE_ELEMS}",
                out_nk.len()
            )));
        }
        if !k_start.is_multiple_of(EXL3_TILE_DIM) || !n_start.is_multiple_of(EXL3_TILE_DIM) {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 tile starts ({k_start}, {n_start}) must be 128-aligned"
            )));
        }
        let k_end = k_start.checked_add(EXL3_TILE_DIM).ok_or_else(|| {
            TranscodeError::invalid_exl3_tensor_layout("EXL3 k_start + 128 overflow")
        })?;
        let n_end = n_start.checked_add(EXL3_TILE_DIM).ok_or_else(|| {
            TranscodeError::invalid_exl3_tensor_layout("EXL3 n_start + 128 overflow")
        })?;
        if k_end > self.k || n_end > self.n {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 tile ({k_start}..{k_end}, {n_start}..{n_end}) exceeds ({}, {})",
                self.k, self.n
            )));
        }

        let mut tile = Box::new([0u16; EXL3_TILE_ELEMS]);
        let n_tiles = self.n / 16;
        let k_tile_base = k_start / 16;
        let n_tile_base = n_start / 16;
        let subtile_bytes = self.rate.tile_bytes();

        for tr in 0..8 {
            for tc in 0..8 {
                let row_idx = checked_mul(k_tile_base + tr, n_tiles, "subtile row stride")?;
                let sub_idx = row_idx.checked_add(n_tile_base + tc).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 subtile index overflow")
                })?;
                let byte_off = checked_mul(sub_idx, subtile_bytes, "subtile byte offset")?;
                let byte_end = byte_off.checked_add(subtile_bytes).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 subtile byte end overflow")
                })?;
                let sub_slice = self.trellis.get(byte_off..byte_end).ok_or_else(|| {
                    TranscodeError::invalid_exl3_tensor_layout("EXL3 subtile slice out of bounds")
                })?;
                trellis::unpack_subtile(sub_slice, self.rate, self.lut, &mut tile, tr * 16, tc * 16)?;
            }
        }
        let mut suh_tile = [0u16; EXL3_TILE_DIM];
        let mut svh_tile = [0u16; EXL3_TILE_DIM];
        self.suh.load_tile_scales(k_start, &mut suh_tile)?;
        self.svh.load_tile_scales(n_start, &mut svh_tile)?;
        fwht::transform_and_scale_tile(&mut tile, &suh_tile, &svh_tile, k_start, n_start, out_nk)
    }

    /// Stream one `[128, N]` macro-strip (`[8, N/16]` subtiles) across `128`-column windows,
    /// reusing a single `32 KiB` output buffer.
    pub fn try_decode_macro_strip(
        &self,
        k_start: usize,
        mut on_tile: impl FnMut(usize, &[u16; EXL3_TILE_ELEMS]) -> Result<(), TranscodeError>,
    ) -> Result<(), TranscodeError> {
        if !k_start.is_multiple_of(EXL3_TILE_DIM)
            || k_start.checked_add(EXL3_TILE_DIM).is_none_or(|end| end > self.k)
        {
            return Err(TranscodeError::invalid_exl3_tensor_layout(format!(
                "EXL3 macro-strip k_start={k_start} out of range for K={}",
                self.k
            )));
        }
        let mut out_tile = Box::new([0u16; EXL3_TILE_ELEMS]);
        let mut n_start = 0usize;
        while n_start < self.n {
            self.try_decode_tile(k_start, n_start, &mut out_tile[..])?;
            on_tile(n_start, &out_tile)?;
            n_start += EXL3_TILE_DIM;
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn exact_killer() {
    tests::run_exact_killer();
}
