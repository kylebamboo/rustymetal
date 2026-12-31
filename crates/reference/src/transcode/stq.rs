//! Pure-Rust `C0` Sushi STQ decoder (`reference::transcode::stq`).
//!
//! Pins MIT `beamivalice/sushi@0a692570748786dbfa4b176230b47bda1916ab97` (`bento dequant --dtype f32`)
//! at `0-ULP` raw F32 bit equality (including `-0.0`). Contract: `docs/FP_CONTRACT_STQ.md`.

pub mod tables;
pub mod unpack;

#[cfg(test)]
mod tests;

use crate::fp::{f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::ops::half::is_finite_f16;
use crate::ops::ieee;
use crate::transcode::TranscodeError;

pub use tables::{
    EffectiveWindow, Pair1Row, ResolvedStqCodebook, STQ_HASH_MASK_SCALE_F16, STQ_MAX_N, STQ_MIN_N,
    STQ_MIXED_W18_MIN_N, Spec1Row, StqCodebook, StqCodebookRow, StqScope, StqStamp, StqTable,
    StqWindow, check_pack_shard_v3_stamp, resolve_stq_codebook, select_row, validate_n_halfwords,
};
pub use unpack::names::{
    Mistral5GroupMeta, STQ_MAX_GROUPS, STQ_PAGE_BYTES, StqLayerEntry, StqMistral5Proj,
    StqRoutedLayerSummary, StqRoutedProj, StqTensorKind, StqTensorRole, classify_stq_tensor_name,
    is_stq_pad_tensor, normalize_standalone_orig_shape, parse_mistral5_pair1_meta,
    validate_routed_moe_layer_entries,
};
pub use unpack::{
    STQ_HAD_DIM, STQ_MACRO_ELEMS, STQ_TILE_DIM, STQ_TILE_ELEMS, StqBankBuffers, StqBankDesc,
    StqScaleDtype, StqTileOrder, StqTrellisDtype, decode_half_sum_scaled, decode_pair1_state,
    decode_spec1_state, subtile_byte_offset, unpack_subtile, validate_trellis_shape,
};

use unpack::{ValidatedBank, checked_add, checked_mul, preflight_expert_scales};

/// Exact F32 bits of `RN32(1 / sqrt(128))` (`0.08838834764831845f32`).
pub const STQ_HAD_SCALE_BITS: u32 = 0x3db5_04f3;
/// Maximum F32 output strip budget enforced by [`StqDecoder::try_decode_out_strip`] (`64 MiB`).
pub const SLAB_BUDGET_BYTES: usize = 64 * 1024 * 1024;
/// Explicit per-macro-tile decode scratch (`65,536 + 512 + 1,024 = 67,072 B <= 72 KiB`).
pub const STQ_TILE_SCRATCH_BYTES: usize =
    STQ_MACRO_ELEMS * 4 + STQ_TILE_ELEMS * 2 + STQ_HAD_DIM * 4 * 2;

/// Borrowed input bundle for constructing an [`StqDecoder`].
#[derive(Clone, Copy, Debug)]
pub struct StqInput<'a, 'b> {
    pub desc: StqBankDesc,
    pub buffers: StqBankBuffers<'a>,
    pub trellis_dtype: StqTrellisDtype,
    pub trellis_shape: &'b [usize],
    pub suh_dtype: StqScaleDtype,
    pub suh_shape: &'b [usize],
    pub svh_dtype: StqScaleDtype,
    pub svh_shape: &'b [usize],
    pub tensor_stamp: StqStamp<'b>,
    pub enclosing_stamp: StqStamp<'b>,
}

/// Exact ordered F32 `H128` dot-product schedule matching Sushi `expert_trellis.zig:433-475`.
///
/// Accumulates `out[r] = sum_{k=0..128} H[r, k] * src[k]` starting at `+0.0f32` in ascending `k`
/// order via `ops::ieee::{mul, add}` (zero FMA contraction, no butterfly reassociation).
pub fn hadamard128_ordered_f32(src: &[f32; STQ_HAD_DIM], dst: &mut [f32; STQ_HAD_DIM]) {
    for (r, slot) in dst.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (k, &x) in src.iter().enumerate() {
            let sign = ((r & k).count_ones() & 1) << 31;
            let h = f32::from_bits(STQ_HAD_SCALE_BITS ^ sign);
            acc = ieee::add(acc, ieee::mul(h, x));
        }
        *slot = acc;
    }
}

/// Checked F32 strip byte budget helper (`rows * orig_in * 4 <= min(max_bytes, 64 MiB)`).
pub fn checked_strip_f32_bytes(
    rows: usize,
    orig_in: usize,
    max_bytes: usize,
) -> Result<usize, TranscodeError> {
    let elems = checked_mul(rows, orig_in, "strip element count")?;
    let bytes = checked_mul(elems, 4, "strip F32 byte count")?;
    let limit = max_bytes.min(SLAB_BUDGET_BYTES);
    if bytes > limit {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ output strip {bytes} B exceeds budget {limit} B (cap {SLAB_BUDGET_BYTES} B)"
        )));
    }
    Ok(bytes)
}

/// Narrow finite F32 values once (RNE) into binary16 bits, rejecting any non-finite input or
/// overflow to `±Inf`/`NaN` without touching `dst`.
pub fn try_narrow_f32_to_f16(src: &[f32], dst: &mut [u16]) -> Result<(), TranscodeError> {
    if src.len() != dst.len() {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "F16 narrow len mismatch: src {} != dst {}",
            src.len(),
            dst.len()
        )));
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "F16 narrow source[{idx}] is non-finite ({:#010x})",
                x.to_bits()
            )));
        }
        let h = f32_to_f16(x);
        if !is_finite_f16(h) {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "F16 narrow source[{idx}] ({x}) overflowed binary16 ({h:#06x})"
            )));
        }
    }
    for (slot, &x) in dst.iter_mut().zip(src.iter()) {
        *slot = f32_to_f16(x);
    }
    Ok(())
}

/// Narrow finite F32 values once (RNE) into bfloat16 bits, rejecting any non-finite input or
/// overflow to `±Inf`/`NaN` without touching `dst`.
pub fn try_narrow_f32_to_bf16(src: &[f32], dst: &mut [u16]) -> Result<(), TranscodeError> {
    if src.len() != dst.len() {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "BF16 narrow len mismatch: src {} != dst {}",
            src.len(),
            dst.len()
        )));
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "BF16 narrow source[{idx}] is non-finite ({:#010x})",
                x.to_bits()
            )));
        }
        let b = f32_to_bf16(x);
        if (b & 0x7f80) == 0x7f80 {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "BF16 narrow source[{idx}] ({x}) overflowed bfloat16 ({b:#06x})"
            )));
        }
    }
    for (slot, &x) in dst.iter_mut().zip(src.iter()) {
        *slot = f32_to_bf16(x);
    }
    Ok(())
}

struct TileScratch {
    tile_f32: Box<[f32; STQ_MACRO_ELEMS]>,
    subtile_f16: [u16; STQ_TILE_ELEMS],
    line_in: [f32; STQ_HAD_DIM],
    line_out: [f32; STQ_HAD_DIM],
}

impl TileScratch {
    fn new() -> Self {
        Self {
            tile_f32: Box::new([0.0_f32; STQ_MACRO_ELEMS]),
            subtile_f16: [0u16; STQ_TILE_ELEMS],
            line_in: [0.0_f32; STQ_HAD_DIM],
            line_out: [0.0_f32; STQ_HAD_DIM],
        }
    }
}

/// Validated, zero-copy Sushi STQ decoder supporting direct `Pack` and `PairMajor` streaming.
#[derive(Debug)]
pub struct StqDecoder<'a> {
    desc: StqBankDesc,
    resolved: ResolvedStqCodebook,
    bank: ValidatedBank<'a>,
}

impl<'a> StqDecoder<'a> {
    /// Validate codebook stamps, table/window admission, carrier dtypes, tensor shapes, and byte
    /// extents before any tile decode.
    pub fn try_new(input: StqInput<'a, '_>) -> Result<Self, TranscodeError> {
        let desc = input.desc;
        let resolved = resolve_stq_codebook(
            desc.scope,
            desc.n_halfwords,
            input.tensor_stamp,
            input.enclosing_stamp,
        )?;
        if resolved.codebook != desc.codebook
            || resolved.table != desc.table
            || resolved.declared_window != desc.window
        {
            return Err(TranscodeError::stq_codebook_table_mismatch(format!(
                "StqBankDesc ({:?}, {:?}, {:?}) disagrees with resolved stamps ({:?}, {:?}, {:?})",
                desc.codebook,
                desc.table,
                desc.window,
                resolved.codebook,
                resolved.table,
                resolved.declared_window
            )));
        }
        let bank = ValidatedBank::try_new(
            &desc,
            input.buffers,
            input.trellis_dtype,
            input.trellis_shape,
            input.suh_dtype,
            input.suh_shape,
            input.svh_dtype,
            input.svh_shape,
        )?;
        Ok(Self { desc, resolved, bank })
    }

    #[inline]
    pub const fn desc(&self) -> &StqBankDesc {
        &self.desc
    }

    #[inline]
    pub const fn resolved(&self) -> ResolvedStqCodebook {
        self.resolved
    }

    fn decode_macro_tile_into_scratch(
        &self,
        trellis_e: &[u8],
        suh_e: &[u8],
        svh_e: &[u8],
        k0: usize,
        n0: usize,
        scratch: &mut TileScratch,
    ) -> Result<(), TranscodeError> {
        let tk_base = k0 / STQ_TILE_DIM;
        let tn_base = n0 / STQ_TILE_DIM;
        let sub_bytes = self.bank.subtile_bytes();

        for tr in 0..8usize {
            for tc in 0..8usize {
                let off = subtile_byte_offset(
                    self.desc.tile_order,
                    self.bank.it(),
                    self.bank.ot(),
                    tk_base + tr,
                    tn_base + tc,
                    sub_bytes,
                )?;
                let end = checked_add(off, sub_bytes, "subtile byte end")?;
                let sub_slice = trellis_e.get(off..end).ok_or_else(|| {
                    TranscodeError::invalid_stq_tensor_layout("STQ subtile slice out of bounds")
                })?;
                unpack_subtile(
                    sub_slice,
                    self.desc.n_halfwords,
                    self.resolved.effective_window,
                    self.resolved.row,
                    &mut scratch.subtile_f16,
                )?;
                for r in 0..STQ_TILE_DIM {
                    let dst_row = (tr * STQ_TILE_DIM + r) * STQ_HAD_DIM + tc * STQ_TILE_DIM;
                    let src_row = r * STQ_TILE_DIM;
                    for c in 0..STQ_TILE_DIM {
                        scratch.tile_f32[dst_row + c] = f16_to_f32(scratch.subtile_f16[src_row + c]);
                    }
                }
            }
        }

        // Stage 1: input axis H128 (column-wise over `r in 0..128` at fixed output `c`).
        for c in 0..STQ_HAD_DIM {
            for r in 0..STQ_HAD_DIM {
                scratch.line_in[r] = scratch.tile_f32[r * STQ_HAD_DIM + c];
            }
            hadamard128_ordered_f32(&scratch.line_in, &mut scratch.line_out);
            for r in 0..STQ_HAD_DIM {
                scratch.tile_f32[r * STQ_HAD_DIM + c] = scratch.line_out[r];
            }
        }

        // Stage 2: output axis H128 (row-wise over `c in 0..128` at fixed input `r`).
        for r in 0..STQ_HAD_DIM {
            let row_off = r * STQ_HAD_DIM;
            scratch.line_in.copy_from_slice(&scratch.tile_f32[row_off..row_off + STQ_HAD_DIM]);
            hadamard128_ordered_f32(&scratch.line_in, &mut scratch.line_out);
            scratch.tile_f32[row_off..row_off + STQ_HAD_DIM].copy_from_slice(&scratch.line_out);
        }

        // Stage 3: folded scales applied LAST: `RN32(v * RN32(widen(suh[i]) * widen(svh[o])))`.
        // Reuse completed H128 `line_in` for widened `svh` so explicit scratch stays `67,072 B`.
        for (c, slot) in scratch.line_in.iter_mut().enumerate() {
            let off = (n0 + c) * 2;
            *slot = f16_to_f32(u16::from_le_bytes([svh_e[off], svh_e[off + 1]]));
        }
        for r in 0..STQ_HAD_DIM {
            let u_off = (k0 + r) * 2;
            let su = f16_to_f32(u16::from_le_bytes([suh_e[u_off], suh_e[u_off + 1]]));
            let row_off = r * STQ_HAD_DIM;
            for (c, &sv) in scratch.line_in.iter().enumerate() {
                let s = ieee::mul(su, sv);
                let out = ieee::mul(scratch.tile_f32[row_off + c], s);
                if !out.is_finite() {
                    return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                        "STQ decoded weight at (in={}, out={}) is non-finite ({:#010x})",
                        k0 + r,
                        n0 + c,
                        out.to_bits()
                    )));
                }
                scratch.tile_f32[row_off + c] = out;
            }
        }
        Ok(())
    }

    /// Decode one `128`-aligned macro-tile at `(k0, n0)` into logical row-major
    /// `[clipped_out, clipped_in]` F32 output, returning `(clipped_out, clipped_in)`.
    ///
    /// Leaves `out_f32` completely untouched on any layout or non-finite refusal.
    pub fn try_decode_tile(
        &self,
        expert: usize,
        k0: usize,
        n0: usize,
        out_f32: &mut [f32],
    ) -> Result<(usize, usize), TranscodeError> {
        let exp = self.bank.expert_slices(expert, self.desc.experts)?;
        if !k0.is_multiple_of(STQ_HAD_DIM) || !n0.is_multiple_of(STQ_HAD_DIM) {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ tile starts ({k0}, {n0}) must be {STQ_HAD_DIM}-aligned"
            )));
        }
        let k_end = checked_add(k0, STQ_HAD_DIM, "tile k0 + 128")?;
        let n_end = checked_add(n0, STQ_HAD_DIM, "tile n0 + 128")?;
        if k_end > self.desc.pad_in || n_end > self.desc.pad_out {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ tile ({k0}..{k_end}, {n0}..{n_end}) exceeds padded ({}, {})",
                self.desc.pad_in, self.desc.pad_out
            )));
        }
        let clipped_in = self.desc.orig_in.saturating_sub(k0).min(STQ_HAD_DIM);
        let clipped_out = self.desc.orig_out.saturating_sub(n0).min(STQ_HAD_DIM);
        let expected_elems = checked_mul(clipped_out, clipped_in, "clipped tile elements")?;
        if out_f32.len() != expected_elems {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ tile output len {} != clipped {expected_elems} ({clipped_out}x{clipped_in})",
                out_f32.len()
            )));
        }
        preflight_expert_scales(exp.suh, exp.svh)?;
        let mut scratch = TileScratch::new();
        self.decode_macro_tile_into_scratch(exp.trellis, exp.suh, exp.svh, k0, n0, &mut scratch)?;
        for ro in 0..clipped_out {
            let dst_row = ro * clipped_in;
            for ri in 0..clipped_in {
                out_f32[dst_row + ri] = scratch.tile_f32[ri * STQ_HAD_DIM + ro];
            }
        }
        Ok((clipped_out, clipped_in))
    }

    /// Stream up to `128` logical output rows starting at `128`-aligned `n0` across all `orig_in`
    /// columns into row-major `[rows, orig_in]` F32 output, returning `rows`.
    ///
    /// Enforces `rows * orig_in * 4 <= min(max_bytes, 64 MiB)` and uses a single `<= 72 KiB`
    /// scratch tile. Leaves `out_f32` completely untouched on any error.
    pub fn try_decode_out_strip(
        &self,
        expert: usize,
        n0: usize,
        max_bytes: usize,
        out_f32: &mut [f32],
    ) -> Result<usize, TranscodeError> {
        let exp = self.bank.expert_slices(expert, self.desc.experts)?;
        if !n0.is_multiple_of(STQ_HAD_DIM) {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ strip start n0={n0} must be {STQ_HAD_DIM}-aligned"
            )));
        }
        let n_end = checked_add(n0, STQ_HAD_DIM, "strip n0 + 128")?;
        if n_end > self.desc.pad_out || n0 >= self.desc.orig_out {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ strip n0={n0} out of range (orig_out={}, pad_out={})",
                self.desc.orig_out, self.desc.pad_out
            )));
        }
        let rows = (self.desc.orig_out - n0).min(STQ_HAD_DIM);
        let strip_bytes = checked_strip_f32_bytes(rows, self.desc.orig_in, max_bytes)?;
        let expected_elems = strip_bytes / 4;
        if out_f32.len() != expected_elems {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ strip output len {} != expected {expected_elems} ({rows}x{})",
                out_f32.len(),
                self.desc.orig_in
            )));
        }
        preflight_expert_scales(exp.suh, exp.svh)?;
        let mut scratch = TileScratch::new();
        // Pass 1: validate every macro-tile before touching `out_f32`.
        let mut k0 = 0usize;
        while k0 < self.desc.orig_in {
            self.decode_macro_tile_into_scratch(exp.trellis, exp.suh, exp.svh, k0, n0, &mut scratch)?;
            k0 += STQ_HAD_DIM;
        }
        // Pass 2: replay deterministic per-tile kernel and publish validated rows.
        k0 = 0;
        while k0 < self.desc.orig_in {
            self.decode_macro_tile_into_scratch(exp.trellis, exp.suh, exp.svh, k0, n0, &mut scratch)?;
            let clipped_in = (self.desc.orig_in - k0).min(STQ_HAD_DIM);
            for ro in 0..rows {
                let dst_base = ro * self.desc.orig_in + k0;
                for ri in 0..clipped_in {
                    out_f32[dst_base + ri] = scratch.tile_f32[ri * STQ_HAD_DIM + ro];
                }
            }
            k0 += STQ_HAD_DIM;
        }
        Ok(rows)
    }
}

#[cfg(test)]
#[test]
fn exact_killer() {
    tests::run_exact_killer();
}

#[cfg(test)]
#[test]
fn layout_killer() {
    tests::run_layout_killer();
}
