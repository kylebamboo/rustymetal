//! Checked STQ bank layout validation, direct `Pack`/`PairMajor` subtile addressing, and
//! zero-LUT circular bit-ring unpack + codeword decode.

pub mod names;

use super::tables::{
    EffectiveWindow, Pair1Row, STQ_HASH_MASK_SCALE_F16, Spec1Row, StqCodebook, StqCodebookRow,
    StqScope, StqTable, StqWindow, validate_n_halfwords,
};
use crate::ops::half::{f16_add_rn, f16_mul_rn, is_finite_f16};
use crate::transcode::TranscodeError;
use crate::transcode::exl3::trellis::LANE_PERM;

/// `16 × 16` STQ subtile side length.
pub const STQ_TILE_DIM: usize = 16;
/// Number of weights in one `16 × 16` STQ subtile (`256`).
pub const STQ_TILE_ELEMS: usize = STQ_TILE_DIM * STQ_TILE_DIM;
/// `128 × 128` STQ Hadamard macro-tile side length.
pub const STQ_HAD_DIM: usize = 128;
/// Number of elements in one `128 × 128` STQ macro-tile (`16_384`).
pub const STQ_MACRO_ELEMS: usize = STQ_HAD_DIM * STQ_HAD_DIM;

/// On-disk tile layout order of an STQ trellis tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqTileOrder {
    /// `[IT, OT, n]` or `[E, IT, OT, n]` (`.trellis`).
    Pack,
    /// `[OT/2, IT, 2, n]` or `[E, OT/2, IT, 2, n]` (`.trellis_pm`).
    PairMajor,
}

/// Declared carrier dtype for STQ `.trellis` / `.trellis_pm` (strictly LE `U16`, never EXL3 `I16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqTrellisDtype {
    U16,
    Other,
}

/// Declared carrier dtype for STQ `.suh` / `.svh` scale tensors (strictly LE `F16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqScaleDtype {
    F16,
    Other,
}

/// Validated descriptor for one STQ dense or routed-expert bank (omits `g_scale` by contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StqBankDesc {
    pub trellis_off: u64,
    pub suh_off: u64,
    pub svh_off: u64,
    pub experts: usize,
    pub pad_in: usize,
    pub pad_out: usize,
    pub orig_in: usize,
    pub orig_out: usize,
    pub n_halfwords: u8,
    pub codebook: StqCodebook,
    pub table: StqTable,
    pub scope: StqScope,
    pub window: StqWindow,
    pub tile_order: StqTileOrder,
    pub transposed: bool,
}

/// Borrowed backing byte buffers for an STQ bank.
#[derive(Clone, Copy, Debug)]
pub enum StqBankBuffers<'a> {
    /// Exact per-tensor slices (`trellis_off`, `suh_off`, `svh_off` must all be `0`; refuses both
    /// short and oversized slices).
    Exact { trellis: &'a [u8], suh: &'a [u8], svh: &'a [u8] },
    /// Backing buffers addressed at `desc.{trellis_off, suh_off, svh_off}` with checked ends
    /// (supports nonzero and off-16KiB-page offsets into shared or separate buffers).
    Backed { trellis: &'a [u8], suh: &'a [u8], svh: &'a [u8] },
}

#[inline]
pub(super) fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, TranscodeError> {
    a.checked_mul(b)
        .ok_or_else(|| TranscodeError::invalid_stq_tensor_layout(format!("STQ {what} overflow")))
}

#[inline]
pub(super) fn checked_add(a: usize, b: usize, what: &str) -> Result<usize, TranscodeError> {
    a.checked_add(b)
        .ok_or_else(|| TranscodeError::invalid_stq_tensor_layout(format!("STQ {what} overflow")))
}

/// Validate a trellis tensor shape against `order`, `has_expert_axis`, `(experts, pad_in, pad_out)`,
/// and `n_halfwords`, returning `(it, ot)` with checked `ot_half * 2 == ot` for `PairMajor`.
pub fn validate_trellis_shape(
    order: StqTileOrder,
    shape: &[usize],
    has_expert_axis: bool,
    experts: usize,
    pad_in: usize,
    pad_out: usize,
    n_halfwords: u8,
) -> Result<(usize, usize), TranscodeError> {
    let n = usize::from(validate_n_halfwords(n_halfwords)?);
    if experts == 0
        || pad_in == 0
        || pad_out == 0
        || !pad_in.is_multiple_of(STQ_HAD_DIM)
        || !pad_out.is_multiple_of(STQ_HAD_DIM)
    {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ invalid grid: experts={experts}, pad_in={pad_in}, pad_out={pad_out}"
        )));
    }
    let expected_it = pad_in / STQ_TILE_DIM;
    let expected_ot = pad_out / STQ_TILE_DIM;
    let body = if has_expert_axis {
        if shape.first().copied() != Some(experts) {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ trellis expert axis mismatch: shape {shape:?}, expected experts={experts}"
            )));
        }
        &shape[1..]
    } else {
        if experts != 1 {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ unbatched trellis requires experts=1, got {experts}"
            )));
        }
        shape
    };
    match order {
        StqTileOrder::Pack => match body {
            &[it, ot, n_dim] if it == expected_it && ot == expected_ot && n_dim == n => {
                Ok((it, ot))
            }
            _ => Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ Pack trellis shape {shape:?} != [{expected_it}, {expected_ot}, {n}]"
            ))),
        },
        StqTileOrder::PairMajor => match body {
            &[ot_half, it, pair_dim, n_dim] => {
                if pair_dim != 2 {
                    return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                        "STQ PairMajor inner pair axis must be 2, got {pair_dim}"
                    )));
                }
                let ot = checked_mul(ot_half, 2, "PairMajor OT/2 * 2")?;
                if it == expected_it && ot == expected_ot && n_dim == n {
                    Ok((it, ot))
                } else {
                    Err(TranscodeError::invalid_stq_tensor_layout(format!(
                        "STQ PairMajor shape {shape:?} != [{}, {expected_it}, 2, {n}]",
                        expected_ot / 2
                    )))
                }
            }
            _ => Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ PairMajor trellis shape {shape:?} has wrong rank"
            ))),
        },
    }
}

fn slice_checked<'a>(
    buf: &'a [u8],
    off_u64: u64,
    total_bytes: usize,
    exact: bool,
    role: &str,
) -> Result<&'a [u8], TranscodeError> {
    if exact {
        if off_u64 != 0 {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ Exact {role} buffer requires offset 0, got {off_u64}"
            )));
        }
        if buf.len() != total_bytes {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ {role} byte length {} != expected {total_bytes}",
                buf.len()
            )));
        }
        return Ok(buf);
    }
    let off = usize::try_from(off_u64).map_err(|_| {
        TranscodeError::invalid_stq_tensor_layout(format!("STQ {role} offset {off_u64} exceeds usize"))
    })?;
    let end = checked_add(off, total_bytes, &format!("{role} byte end"))?;
    buf.get(off..end).ok_or_else(|| {
        TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ {role} range {off}..{end} exceeds backing len {}",
            buf.len()
        ))
    })
}

/// Validated borrowed byte slices for a single STQ expert.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertSlices<'a> {
    pub(super) trellis: &'a [u8],
    pub(super) suh: &'a [u8],
    pub(super) svh: &'a [u8],
}

/// Immutable, preflight-validated bank views with checked expert strides (`0 B` unpack copy).
#[derive(Clone, Copy, Debug)]
pub(super) struct ValidatedBank<'a> {
    trellis: &'a [u8],
    suh: &'a [u8],
    svh: &'a [u8],
    it: usize,
    ot: usize,
    subtile_bytes: usize,
    trellis_expert_bytes: usize,
    suh_expert_bytes: usize,
    svh_expert_bytes: usize,
}

impl<'a> ValidatedBank<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_new(
        desc: &StqBankDesc,
        buffers: StqBankBuffers<'a>,
        trellis_dtype: StqTrellisDtype,
        trellis_shape: &[usize],
        suh_dtype: StqScaleDtype,
        suh_shape: &[usize],
        svh_dtype: StqScaleDtype,
        svh_shape: &[usize],
    ) -> Result<Self, TranscodeError> {
        let n = usize::from(validate_n_halfwords(desc.n_halfwords)?);
        if desc.experts == 0
            || desc.pad_in == 0
            || desc.pad_out == 0
            || !desc.pad_in.is_multiple_of(STQ_HAD_DIM)
            || !desc.pad_out.is_multiple_of(STQ_HAD_DIM)
            || desc.orig_in == 0
            || desc.orig_out == 0
            || desc.orig_in > desc.pad_in
            || desc.orig_out > desc.pad_out
        {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "invalid STQ bank geometry: experts={}, pad=({},{}), orig=({},{})",
                desc.experts, desc.pad_in, desc.pad_out, desc.orig_in, desc.orig_out
            )));
        }
        if trellis_dtype != StqTrellisDtype::U16 {
            return Err(TranscodeError::invalid_stq_tensor_layout(
                "STQ trellis carrier dtype must be U16",
            ));
        }
        if suh_dtype != StqScaleDtype::F16 || svh_dtype != StqScaleDtype::F16 {
            return Err(TranscodeError::invalid_stq_tensor_layout(
                "STQ suh/svh scale carrier dtype must be F16",
            ));
        }
        let expected_unbatched_rank = match desc.tile_order {
            StqTileOrder::Pack => 3,
            StqTileOrder::PairMajor => 4,
        };
        let has_expert_axis = if trellis_shape.len() == expected_unbatched_rank + 1 {
            true
        } else if trellis_shape.len() == expected_unbatched_rank {
            false
        } else {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ trellis rank {} invalid for {:?}",
                trellis_shape.len(),
                desc.tile_order
            )));
        };
        let (it, ot) = validate_trellis_shape(
            desc.tile_order,
            trellis_shape,
            has_expert_axis,
            desc.experts,
            desc.pad_in,
            desc.pad_out,
            desc.n_halfwords,
        )?;
        let expected_suh = if has_expert_axis { &[desc.experts, desc.pad_in][..] } else { &[desc.pad_in][..] };
        let expected_svh = if has_expert_axis { &[desc.experts, desc.pad_out][..] } else { &[desc.pad_out][..] };
        if suh_shape != expected_suh || svh_shape != expected_svh {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ scale shapes ({suh_shape:?}, {svh_shape:?}) != ({expected_suh:?}, {expected_svh:?})"
            )));
        }

        let subtile_bytes = checked_mul(n, 2, "subtile bytes")?;
        let grid_tiles = checked_mul(it, ot, "tile grid count")?;
        let trellis_expert_bytes = checked_mul(grid_tiles, subtile_bytes, "trellis expert stride")?;
        let suh_expert_bytes = checked_mul(desc.pad_in, 2, "suh expert stride")?;
        let svh_expert_bytes = checked_mul(desc.pad_out, 2, "svh expert stride")?;
        let total_trellis = checked_mul(desc.experts, trellis_expert_bytes, "total trellis bytes")?;
        let total_suh = checked_mul(desc.experts, suh_expert_bytes, "total suh bytes")?;
        let total_svh = checked_mul(desc.experts, svh_expert_bytes, "total svh bytes")?;

        let (exact, t_buf, suh_buf, svh_buf) = match buffers {
            StqBankBuffers::Exact { trellis, suh, svh } => (true, trellis, suh, svh),
            StqBankBuffers::Backed { trellis, suh, svh } => (false, trellis, suh, svh),
        };
        let trellis = slice_checked(t_buf, desc.trellis_off, total_trellis, exact, "trellis")?;
        let suh = slice_checked(suh_buf, desc.suh_off, total_suh, exact, "suh")?;
        let svh = slice_checked(svh_buf, desc.svh_off, total_svh, exact, "svh")?;
        Ok(Self {
            trellis,
            suh,
            svh,
            it,
            ot,
            subtile_bytes,
            trellis_expert_bytes,
            suh_expert_bytes,
            svh_expert_bytes,
        })
    }

    pub(super) fn expert_slices(
        &self,
        expert: usize,
        experts: usize,
    ) -> Result<ExpertSlices<'a>, TranscodeError> {
        if expert >= experts {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ expert {expert} out of range (experts={experts})"
            )));
        }
        let t_off = checked_mul(expert, self.trellis_expert_bytes, "expert trellis offset")?;
        let t_end = checked_add(t_off, self.trellis_expert_bytes, "expert trellis end")?;
        let u_off = checked_mul(expert, self.suh_expert_bytes, "expert suh offset")?;
        let u_end = checked_add(u_off, self.suh_expert_bytes, "expert suh end")?;
        let v_off = checked_mul(expert, self.svh_expert_bytes, "expert svh offset")?;
        let v_end = checked_add(v_off, self.svh_expert_bytes, "expert svh end")?;
        let trellis = self.trellis.get(t_off..t_end).ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout("expert trellis slice out of bounds")
        })?;
        let suh = self.suh.get(u_off..u_end).ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout("expert suh slice out of bounds")
        })?;
        let svh = self.svh.get(v_off..v_end).ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout("expert svh slice out of bounds")
        })?;
        Ok(ExpertSlices { trellis, suh, svh })
    }

    #[inline]
    pub(super) const fn it(&self) -> usize {
        self.it
    }

    #[inline]
    pub(super) const fn ot(&self) -> usize {
        self.ot
    }

    #[inline]
    pub(super) const fn subtile_bytes(&self) -> usize {
        self.subtile_bytes
    }
}

/// Preflight both active-expert F16 scale planes (including padding lanes) for NaN/sNaN/Inf.
pub(super) fn preflight_expert_scales(suh: &[u8], svh: &[u8]) -> Result<(), TranscodeError> {
    for (idx, chunk) in suh.as_chunks::<2>().0.iter().enumerate() {
        let bits = u16::from_le_bytes(*chunk);
        if !is_finite_f16(bits) {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "STQ suh[{idx}] is non-finite ({bits:#06x})"
            )));
        }
    }
    for (idx, chunk) in svh.as_chunks::<2>().0.iter().enumerate() {
        let bits = u16::from_le_bytes(*chunk);
        if !is_finite_f16(bits) {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "STQ svh[{idx}] is non-finite ({bits:#06x})"
            )));
        }
    }
    Ok(())
}

/// Direct expert-relative byte offset for `16 × 16` subtile `(tk, tn)` (`0 B` unpack buffer).
pub fn subtile_byte_offset(
    order: StqTileOrder,
    it: usize,
    ot: usize,
    tk: usize,
    tn: usize,
    subtile_bytes: usize,
) -> Result<usize, TranscodeError> {
    if tk >= it || tn >= ot {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ subtile ({tk}, {tn}) out of grid ({it}, {ot})"
        )));
    }
    let tile_idx = match order {
        StqTileOrder::Pack => checked_add(checked_mul(tk, ot, "pack tile row")?, tn, "pack tile")?,
        StqTileOrder::PairMajor => {
            let pair_row = checked_mul(tn >> 1, it, "pair_major pair row")?;
            let pair_col = checked_add(pair_row, tk, "pair_major pair col")?;
            checked_add(checked_mul(pair_col, 2, "pair_major lane")?, tn & 1, "pair_major tile")?
        }
    };
    checked_mul(tile_idx, subtile_bytes, "subtile byte offset")
}

/// `D(T) = f16_mul_rn(f16_add_rn(T as u16, (T >> 16) as u16), 0x6c00)` using exact `i128` dyadics.
#[inline]
pub const fn decode_half_sum_scaled(masked: u32) -> u16 {
    let sum = f16_add_rn(masked as u16, (masked >> 16) as u16);
    f16_mul_rn(sum, STQ_HASH_MASK_SCALE_F16)
}

/// Decode one `SPEC1` masked codeword into its binary16 bit pattern.
#[inline]
pub const fn decode_spec1_state(cw: u32, row: Spec1Row) -> u16 {
    decode_half_sum_scaled(cw.wrapping_mul(row.mult) & row.mask)
}

/// Decode one `PAIR1` masked codeword into its ordered binary16 pair `[w_{2j}, w_{2j+1}]`.
#[inline]
pub const fn decode_pair1_state(cw: u32, row: Pair1Row) -> [u16; 2] {
    let p = cw.wrapping_mul(row.mult);
    let w0 = decode_half_sum_scaled(p & row.mask0);
    let w1 = decode_half_sum_scaled(p.rotate_left(row.rot as u32) & row.mask1);
    [w0, w1]
}

#[inline]
fn read_word_u32(tile_bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    let lo = u16::from_le_bytes([tile_bytes[off], tile_bytes[off + 1]]);
    let hi = u16::from_le_bytes([tile_bytes[off + 2], tile_bytes[off + 3]]);
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Unpack one `16 × 16` STQ subtile directly from its `2 * n` LE bytes into row-major F16 bits
/// using `0 B` LUT and `LANE_PERM` scatter.
pub fn unpack_subtile(
    tile_bytes: &[u8],
    n_halfwords: u8,
    window: EffectiveWindow,
    row: StqCodebookRow,
    dst_f16: &mut [u16; STQ_TILE_ELEMS],
) -> Result<(), TranscodeError> {
    let n = usize::from(validate_n_halfwords(n_halfwords)?);
    if tile_bytes.len() != n * 2 {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ subtile byte length {} != expected {}",
            tile_bytes.len(),
            n * 2
        )));
    }
    let words = n / 2;
    let total = 16 * n;
    match (window, row) {
        (EffectiveWindow::W18, StqCodebookRow::Pair1(pr)) => {
            let mask = window.mask();
            for j in 0..128usize {
                let end = ((2 * j + 2) * n) >> 4;
                let last = (end - 1) / 32;
                let prev = if last == 0 { words - 1 } else { last - 1 };
                let shift = (32 * (last + 1) - end) as u32;
                debug_assert!(shift < 32);
                let merged = (u64::from(read_word_u32(tile_bytes, prev)) << 32)
                    | u64::from(read_word_u32(tile_bytes, last));
                let cw = ((merged >> shift) as u32) & mask;
                let [w0, w1] = decode_pair1_state(cw, pr);
                let (r0, c0) = LANE_PERM[2 * j];
                let (r1, c1) = LANE_PERM[2 * j + 1];
                dst_f16[usize::from(r0) * STQ_TILE_DIM + usize::from(c0)] = w0;
                dst_f16[usize::from(r1) * STQ_TILE_DIM + usize::from(c1)] = w1;
            }
            Ok(())
        }
        (EffectiveWindow::W15 | EffectiveWindow::W16, StqCodebookRow::Spec1(sr)) => {
            let mask = window.mask();
            for j in 0..128usize {
                let e0 = ((2 * j + 1) * n) >> 4;
                let e1 = ((2 * j + 2) * n) >> 4;
                let bit0 = e0 + total - 16;
                let bit2 = e1 + total;
                let i0 = bit0 / 32;
                let i1 = (bit2 - 1) / 32;
                let shift = ((i1 + 1) * 32 - bit2) as u32;
                let fresh = (e1 - e0) as u32;
                debug_assert!(shift < 32 && fresh < 32);
                let merged = (u64::from(read_word_u32(tile_bytes, i0 % words)) << 32)
                    | u64::from(read_word_u32(tile_bytes, i1 % words));
                let funnel = (merged >> shift) as u32;
                let cw0 = (funnel >> fresh) & mask;
                let cw1 = funnel & mask;
                let (r0, c0) = LANE_PERM[2 * j];
                let (r1, c1) = LANE_PERM[2 * j + 1];
                dst_f16[usize::from(r0) * STQ_TILE_DIM + usize::from(c0)] =
                    decode_spec1_state(cw0, sr);
                dst_f16[usize::from(r1) * STQ_TILE_DIM + usize::from(c1)] =
                    decode_spec1_state(cw1, sr);
            }
            Ok(())
        }
        (EffectiveWindow::W16, StqCodebookRow::Pair1(pr)) => {
            let mask = window.mask();
            for j in 0..128usize {
                let e0 = ((2 * j + 1) * n) >> 4;
                let e1 = ((2 * j + 2) * n) >> 4;
                let bit0 = e0 + total - 16;
                let bit2 = e1 + total;
                let i0 = bit0 / 32;
                let i1 = (bit2 - 1) / 32;
                let shift = ((i1 + 1) * 32 - bit2) as u32;
                debug_assert!(shift < 32);
                let merged = (u64::from(read_word_u32(tile_bytes, i0 % words)) << 32)
                    | u64::from(read_word_u32(tile_bytes, i1 % words));
                let funnel = (merged >> shift) as u32;
                let cw1 = funnel & mask;
                let [w0, w1] = decode_pair1_state(cw1, pr);
                let (r0, c0) = LANE_PERM[2 * j];
                let (r1, c1) = LANE_PERM[2 * j + 1];
                dst_f16[usize::from(r0) * STQ_TILE_DIM + usize::from(c0)] = w0;
                dst_f16[usize::from(r1) * STQ_TILE_DIM + usize::from(c1)] = w1;
            }
            Ok(())
        }
        _ => Err(TranscodeError::unsupported_stq_codebook(format!(
            "incompatible STQ effective window W{} for codebook row",
            window.bits()
        ))),
    }
}
