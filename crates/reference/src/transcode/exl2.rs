//! Pure-Rust `C0` EXL2 pre-shuffle serialized strip decoder (`reference::transcode::exl2`).
//!
//! Pins `ExLlamaV2` (`7dc12af3a81f34ac3f27cd7602ed539b638933ca`) serialized reconstruction at
//! `0-ULP` bit equality, preserving all three binary16 rounding points (including subnormal `h`),
//! 32-column exporter padding trim, and bijective `q_invperm` un-permutation.
//! Contract: `docs/fp-contract/quant.md`.

pub mod layout;

#[cfg(test)]
mod tests;

use crate::ops::half::{f16_mul_rn, i16_to_f16_exact, is_finite_f16};
use crate::transcode::TranscodeError;

pub use layout::{
    EXL2_MAX_GROUP_DECODED_ROWS, EXL2_MAX_K, EXL2_PRESCALE_F16, Exl2GroupDtype, Exl2PermDtype,
    Exl2PermView, Exl2Profile, Exl2ScaleMaxDtype, Exl2WordDtype, Group,
};

use layout::{
    GroupsRaw, checked_mul, checked_n_pad, read_le_u32, validate_groups, validate_permutation,
};

/// Maximum output columns decoded in one EXL2 strip (`<= 256`).
pub const EXL2_MAX_STRIP_COLS: usize = 256;

/// Borrowed serialized inputs for one EXL2 dense weight plane (or individual expert plane).
#[derive(Clone, Copy, Debug)]
pub struct Exl2Input<'a> {
    pub profile: Exl2Profile,
    pub k: usize,
    pub n: usize,
    pub q_weight_shape: [usize; 2],
    pub q_weight_dtype: Exl2WordDtype,
    pub q_weight: &'a [u8],
    pub q_groups_len: usize,
    pub q_groups_dtype: Exl2GroupDtype,
    pub q_groups: &'a [u8],
    pub q_scale_shape: [usize; 2],
    pub q_scale_dtype: Exl2WordDtype,
    pub q_scale: &'a [u8],
    pub q_scale_max_len: usize,
    pub q_scale_max_dtype: Exl2ScaleMaxDtype,
    pub q_scale_max: &'a [u8],
    pub q_invperm: Exl2PermView<'a>,
    pub q_perm: Option<Exl2PermView<'a>>,
}

/// Validated EXL2 pre-shuffle serialized strip decoder.
#[derive(Debug)]
pub struct Exl2Decoder<'a> {
    k: usize,
    n: usize,
    n_pad: usize,
    q_weight: &'a [u8],
    q_scale: &'a [u8],
    groups: Vec<Group>,
    packed_to_logical: Vec<u16>,
}

/// Compute the per-column, per-group binary16 scale `s = RN16(((nibble + 1)^2) * h)`.
#[inline]
pub(crate) fn decode_scale(
    q_scale: &[u8],
    n_pad: usize,
    group_idx: usize,
    h_f16: u16,
    col: usize,
) -> Result<u16, TranscodeError> {
    if n_pad == 0 || !n_pad.is_multiple_of(8) || col >= n_pad {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 decode_scale invalid col={col} for n_pad={n_pad}"
        )));
    }
    let words_per_group = n_pad / 8;
    let row_off = checked_mul(group_idx, words_per_group, "q_scale row offset")?;
    let word_idx = row_off
        .checked_add(col / 8)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 q_scale index overflow"))?;
    let word = read_le_u32(q_scale, word_idx)?;
    let nibble = ((word >> (4 * (col % 8))) & 0x0f) as i16;
    let factor = (nibble + 1) * (nibble + 1);
    let factor_f16 = i16_to_f16_exact(factor);
    let s = f16_mul_rn(factor_f16, h_f16);
    if !is_finite_f16(s) {
        return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
            "EXL2 non-finite scale at group {group_idx}, col {col}: s={s:#06x}"
        )));
    }
    Ok(s)
}

/// Unpack the `b`-bit unsigned code at group-local decoded row `j` and output column `col`.
#[inline]
pub(crate) fn unpack_code(
    q_weight: &[u8],
    n_pad: usize,
    group: &Group,
    local_row: usize,
    col: usize,
) -> Result<u16, TranscodeError> {
    if !matches!(group.bits(), 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 unpack_code illegal group bit-width {}",
            group.bits()
        )));
    }
    if n_pad == 0
        || group.packed_start() >= group.packed_end()
        || local_row >= group.decoded_rows()
        || col >= n_pad
    {
        return Err(TranscodeError::invalid_exl2_tensor_layout(
            "EXL2 unpack_code coordinates out of bounds",
        ));
    }
    let b = usize::from(group.bits());
    let bit_pos = checked_mul(local_row, b, "bit position")?;
    let word_rel = bit_pos / 32;
    let bit_off = bit_pos % 32;
    let packed_row = group
        .packed_start()
        .checked_add(word_rel)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 packed_row overflow"))?;
    if packed_row >= group.packed_end() {
        return Err(TranscodeError::invalid_exl2_tensor_layout(
            "EXL2 unpack_code first word exceeds group packed_end",
        ));
    }
    let idx0 = checked_mul(packed_row, n_pad, "q_weight row stride")?
        .checked_add(col)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 q_weight idx overflow"))?;
    let w0 = read_le_u32(q_weight, idx0)?;
    let mask = (1u32 << b) - 1;
    let code = if bit_off + b <= 32 {
        (w0 >> bit_off) & mask
    } else {
        let next_row = packed_row.checked_add(1).ok_or_else(|| {
            TranscodeError::invalid_exl2_tensor_layout("EXL2 packed_row next overflow")
        })?;
        if next_row >= group.packed_end() {
            return Err(TranscodeError::invalid_exl2_tensor_layout(
                "EXL2 unpack_code crossed past group packed_end",
            ));
        }
        let idx1 = checked_mul(next_row, n_pad, "q_weight next row stride")?
            .checked_add(col)
            .ok_or_else(|| {
                TranscodeError::invalid_exl2_tensor_layout("EXL2 q_weight next idx overflow")
            })?;
        let w1 = read_le_u32(q_weight, idx1)?;
        ((w0 >> bit_off) | (w1 << (32 - bit_off))) & mask
    };
    Ok(code as u16)
}

impl<'a> Exl2Decoder<'a> {
    /// Validate EXL2 profile, geometry, padding, groups, finite `q_scale_max`, and bijective
    /// permutation before decoding any strip.
    pub fn try_new(input: Exl2Input<'a>) -> Result<Self, TranscodeError> {
        if input.profile != Exl2Profile::RawSerialized {
            return Err(TranscodeError::invalid_exl2_tensor_layout(
                "EXL2 decoder admits RawSerialized profile only",
            ));
        }
        if input.k == 0 || input.k > EXL2_MAX_K {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 logical K={} must be in 1..={EXL2_MAX_K}",
                input.k
            )));
        }
        let n_pad = checked_n_pad(input.n)?;
        if input.q_weight_dtype != Exl2WordDtype::I32 {
            return Err(TranscodeError::invalid_exl2_tensor_layout(
                "EXL2 q_weight dtype must be I32",
            ));
        }
        let [k_packed, w_cols] = input.q_weight_shape;
        if k_packed == 0 || w_cols != n_pad {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_weight shape [{k_packed}, {w_cols}] invalid for Npad={n_pad}"
            )));
        }
        let w_words = checked_mul(k_packed, n_pad, "q_weight elements")?;
        let w_bytes = checked_mul(w_words, 4, "q_weight bytes")?;
        if input.q_weight.len() != w_bytes {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_weight byte length {} != expected {w_bytes}",
                input.q_weight.len()
            )));
        }

        let groups = validate_groups(
            input.k,
            k_packed,
            GroupsRaw {
                q_groups_len: input.q_groups_len,
                q_groups_dtype: input.q_groups_dtype,
                q_groups: input.q_groups,
                q_scale_max_len: input.q_scale_max_len,
                q_scale_max_dtype: input.q_scale_max_dtype,
                q_scale_max: input.q_scale_max,
            },
        )?;
        let g_count = groups.len();

        if input.q_scale_dtype != Exl2WordDtype::I32 {
            return Err(TranscodeError::invalid_exl2_tensor_layout(
                "EXL2 q_scale dtype must be I32",
            ));
        }
        let expected_scale_cols = n_pad / 8;
        if input.q_scale_shape != [g_count, expected_scale_cols] {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_scale shape {:?} != [{g_count}, {expected_scale_cols}]",
                input.q_scale_shape
            )));
        }
        let s_words = checked_mul(g_count, expected_scale_cols, "q_scale elements")?;
        let s_bytes = checked_mul(s_words, 4, "q_scale bytes")?;
        if input.q_scale.len() != s_bytes {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_scale byte length {} != expected {s_bytes}",
                input.q_scale.len()
            )));
        }

        let packed_to_logical = validate_permutation(input.k, input.q_invperm, input.q_perm)?;

        Ok(Self {
            k: input.k,
            n: input.n,
            n_pad,
            q_weight: input.q_weight,
            q_scale: input.q_scale,
            groups,
            packed_to_logical,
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
    pub const fn n_pad(&self) -> usize {
        self.n_pad
    }

    #[inline]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// Compute the number of output columns decoded for `(n_start, max_bytes)`:
    /// `min(256, N - n_start, max_bytes / (K * 2))`.
    pub fn choose_strip_width(
        &self,
        n_start: usize,
        max_bytes: usize,
    ) -> Result<usize, TranscodeError> {
        if n_start >= self.n {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 strip n_start={n_start} out of range 0..{}",
                self.n
            )));
        }
        let row_bytes = checked_mul(self.k, 2, "strip row bytes")?;
        let cap_cols = max_bytes / row_bytes;
        if cap_cols == 0 {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 strip cap {max_bytes} B is smaller than one output column ({row_bytes} B)"
            )));
        }
        Ok(EXL2_MAX_STRIP_COLS.min(self.n - n_start).min(cap_cols))
    }

    /// Decode a bounded, trimmed, un-permuted `[strip_n, K]` F16 strip starting at `n_start`.
    ///
    /// Returns `(strip_n, values)` in row-major `[strip_n, K]` order (`values.len() == strip_n * K`).
    /// On error, returns `Err` and publishes no buffer.
    pub fn try_decode_strip(
        &self,
        n_start: usize,
        max_bytes: usize,
    ) -> Result<(usize, Vec<u16>), TranscodeError> {
        let strip_n = self.choose_strip_width(n_start, max_bytes)?;
        let n_end = n_start.checked_add(strip_n).ok_or_else(|| {
            TranscodeError::invalid_exl2_tensor_layout("EXL2 strip end overflow")
        })?;
        if n_end > self.n {
            return Err(TranscodeError::invalid_exl2_tensor_layout(
                "EXL2 strip end exceeds logical N",
            ));
        }
        let total_elems = checked_mul(strip_n, self.k, "strip element count")?;
        let mut out = vec![0u16; total_elems];

        for local_c in 0..strip_n {
            let col = n_start + local_c;
            let dst_col = &mut out[local_c * self.k..(local_c + 1) * self.k];
            for group in &self.groups {
                let s = decode_scale(self.q_scale, self.n_pad, group.index(), group.h_f16(), col)?;
                let half_center = 1i16 << (group.bits() - 1);
                for j in 0..group.decoded_rows() {
                    let code = unpack_code(self.q_weight, self.n_pad, group, j, col)?;
                    let centered = i16_to_f16_exact((code as i16) - half_center);
                    let v = f16_mul_rn(centered, s);
                    if !is_finite_f16(v) {
                        return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                            "EXL2 non-finite decoded weight at col {col}, group {}, row {j}: v={v:#06x}",
                            group.index()
                        )));
                    }
                    let logical_k = usize::from(self.packed_to_logical[group.decoded_start() + j]);
                    dst_col[logical_k] = v;
                }
            }
        }
        Ok((strip_n, out))
    }
}

#[cfg(test)]
#[test]
fn exact_killer() {
    tests::run_exact_killer();
}
