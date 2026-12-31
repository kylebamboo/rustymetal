//! EXL2 serialized tensor layout validation, group table parsing, and permutation inversion.
//!
//! Pinned to `turboderp-org/exllamav2` commit `7dc12af3a81f34ac3f27cd7602ed539b638933ca`
//! (`adaptivegptq.py:565-672`, `ext.py:301-350`, `q_matrix.cu:131-150,349-430`).

use crate::ops::half::{f16_mul_rn, is_finite_f16};
use crate::transcode::TranscodeError;

/// Maximum supported aggregate logical input dimension `K` (`u16` index space `0..=65_535`).
pub const EXL2_MAX_K: usize = 65_536;
/// Maximum supported decoded rows for a single EXL2 group: largest multiple of `32` fitting in
/// stock ExLlamaV2's nonzero 16-bit `q_group_map` remaining-row counter (`ext_qmatrix.cpp:341-360`,
/// `q_matrix.cu:389-401`, where `65_536` narrows to `0`).
pub const EXL2_MAX_GROUP_DECODED_ROWS: usize = 65_504;
/// Binary16 constant `2^-8` (`0x1c00`) used for raw EXL2 group prescaling (`h = RN16(max * 2^-8)`).
pub const EXL2_PRESCALE_F16: u16 = 0x1c00;

/// Source profile carried by the caller; only raw pre-shuffle serialized weights are admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl2Profile {
    /// Raw on-disk serialized EXL2 safetensors layout (pre-shuffle, un-prescaled `q_scale_max`).
    RawSerialized,
    /// Runtime-prescaled / shuffled loader buffer (explicitly deferred & refused).
    RuntimePrescaled,
}

/// Carrier dtype for `q_weight` and `q_scale` (`I32` only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl2WordDtype {
    I32,
    Other,
}

/// Carrier dtype for `q_groups` (`U16` or raw `I16` bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl2GroupDtype {
    I16,
    U16,
    Other,
}

/// Carrier dtype for `q_scale_max` (`F16` only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl2ScaleMaxDtype {
    F16,
    Other,
}

/// Carrier dtype for `q_invperm` and optional `q_perm` (`I32`, `U16`, or raw `I16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl2PermDtype {
    I32,
    U16,
    I16,
    Other,
}

/// Borrowed view of an EXL2 permutation tensor (`q_invperm` or optional `q_perm`).
#[derive(Clone, Copy, Debug)]
pub struct Exl2PermView<'a> {
    pub dtype: Exl2PermDtype,
    pub len: usize,
    pub bytes: &'a [u8],
}

/// One validated, opaque EXL2 quantization group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    index: usize,
    bits: u8,
    packed_start: usize,
    packed_end: usize,
    decoded_start: usize,
    decoded_rows: usize,
    /// Precomputed `h = RN16(raw_max * 2^-8)` (subnormals preserved).
    h_f16: u16,
}

impl Group {
    #[inline]
    pub const fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub const fn bits(&self) -> u8 {
        self.bits
    }

    #[inline]
    pub const fn packed_start(&self) -> usize {
        self.packed_start
    }

    #[inline]
    pub const fn packed_end(&self) -> usize {
        self.packed_end
    }

    #[inline]
    pub const fn decoded_start(&self) -> usize {
        self.decoded_start
    }

    #[inline]
    pub const fn decoded_rows(&self) -> usize {
        self.decoded_rows
    }

    #[inline]
    pub const fn h_f16(&self) -> u16 {
        self.h_f16
    }

    #[cfg(test)]
    pub(super) const fn forged_for_test(
        index: usize,
        bits: u8,
        packed_start: usize,
        packed_end: usize,
        decoded_start: usize,
        decoded_rows: usize,
        h_f16: u16,
    ) -> Self {
        Self { index, bits, packed_start, packed_end, decoded_start, decoded_rows, h_f16 }
    }
}

pub(super) fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, TranscodeError> {
    a.checked_mul(b)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout(format!("EXL2 {what} overflow")))
}

/// Compute exporter-padded column stride `Npad = ceil(N / 32) * 32` with overflow checking.
pub(super) fn checked_n_pad(n: usize) -> Result<usize, TranscodeError> {
    if n == 0 {
        return Err(TranscodeError::invalid_exl2_tensor_layout("EXL2 logical N must be > 0"));
    }
    let rounded = n
        .checked_add(31)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 Npad overflow"))?;
    Ok((rounded / 32) * 32)
}

#[inline]
pub(super) fn read_le_u32(bytes: &[u8], elem_idx: usize) -> Result<u32, TranscodeError> {
    let off = checked_mul(elem_idx, 4, "u32 byte offset")?;
    let end = off
        .checked_add(4)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 u32 byte end overflow"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| TranscodeError::invalid_exl2_tensor_layout("EXL2 u32 read out of bounds"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Borrowed group table and group-max views passed into [`validate_groups`].
#[derive(Clone, Copy, Debug)]
pub(super) struct GroupsRaw<'a> {
    pub q_groups_len: usize,
    pub q_groups_dtype: Exl2GroupDtype,
    pub q_groups: &'a [u8],
    pub q_scale_max_len: usize,
    pub q_scale_max_dtype: Exl2ScaleMaxDtype,
    pub q_scale_max: &'a [u8],
}

/// Validate `q_groups` and `q_scale_max` and produce the precomputed group table.
pub(super) fn validate_groups(
    k: usize,
    k_packed: usize,
    raw: GroupsRaw<'_>,
) -> Result<Vec<Group>, TranscodeError> {
    let GroupsRaw {
        q_groups_len,
        q_groups_dtype,
        q_groups,
        q_scale_max_len,
        q_scale_max_dtype,
        q_scale_max,
    } = raw;
    if !matches!(q_groups_dtype, Exl2GroupDtype::I16 | Exl2GroupDtype::U16) {
        return Err(TranscodeError::invalid_exl2_tensor_layout(
            "EXL2 q_groups dtype must be I16 or U16",
        ));
    }
    if q_groups_len < 2 || !q_groups_len.is_multiple_of(2) {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 q_groups length {q_groups_len} must be a positive even integer"
        )));
    }
    let g_count = q_groups_len / 2;
    if g_count > k / 32 {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 group count {g_count} exceeds K/32 ({})",
            k / 32
        )));
    }
    let expected_group_bytes = checked_mul(q_groups_len, 2, "q_groups bytes")?;
    if q_groups.len() != expected_group_bytes {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 q_groups byte length {} != expected {expected_group_bytes}",
            q_groups.len()
        )));
    }
    if q_scale_max_dtype != Exl2ScaleMaxDtype::F16 {
        return Err(TranscodeError::invalid_exl2_tensor_layout(
            "EXL2 q_scale_max dtype must be F16",
        ));
    }
    let expected_max_bytes = checked_mul(g_count, 2, "q_scale_max bytes")?;
    if q_scale_max_len != g_count || q_scale_max.len() != expected_max_bytes {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 q_scale_max length mismatch: declared {q_scale_max_len}, bytes {}, expected {g_count}",
            q_scale_max.len()
        )));
    }

    let mut raw_pairs = Vec::with_capacity(g_count);
    for g in 0..g_count {
        let base = g * 4;
        let bits = u16::from_le_bytes([q_groups[base], q_groups[base + 1]]);
        let start = u16::from_le_bytes([q_groups[base + 2], q_groups[base + 3]]);
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 group {g} has illegal bit-width {bits}"
            )));
        }
        let start_us = usize::from(start);
        if start_us >= k_packed {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 group {g} start {start_us} >= K' ({k_packed})"
            )));
        }
        if g == 0 {
            if start_us != 0 {
                return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                    "EXL2 first group start {start_us} != 0"
                )));
            }
        } else {
            let (prev_bits, prev_start): (u8, usize) = raw_pairs[g - 1];
            if (bits as u8) > prev_bits {
                return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                    "EXL2 group {g} bit-width {bits} increases over previous {prev_bits}"
                )));
            }
            if start_us <= prev_start {
                return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                    "EXL2 group {g} start {start_us} is not strictly greater than {prev_start}"
                )));
            }
        }
        raw_pairs.push((bits as u8, start_us));
    }

    let mut groups = Vec::with_capacity(g_count);
    let mut decoded_acc = 0usize;
    for g in 0..g_count {
        let (bits, packed_start) = raw_pairs[g];
        let packed_end = if g + 1 < g_count { raw_pairs[g + 1].1 } else { k_packed };
        let span_words = packed_end - packed_start;
        let span_bits = checked_mul(span_words, 32, "group span bits")?;
        let b_us = usize::from(bits);
        if !span_bits.is_multiple_of(b_us) {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 group {g} span bits {span_bits} not divisible by b={bits}"
            )));
        }
        let decoded_rows = span_bits / b_us;
        if decoded_rows == 0
            || !decoded_rows.is_multiple_of(32)
            || decoded_rows > EXL2_MAX_GROUP_DECODED_ROWS
        {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 group {g} decoded length {decoded_rows} must be a positive multiple of 32 <= {EXL2_MAX_GROUP_DECODED_ROWS}"
            )));
        }
        let next_acc = decoded_acc.checked_add(decoded_rows).ok_or_else(|| {
            TranscodeError::invalid_exl2_tensor_layout("EXL2 aggregate decoded K overflow")
        })?;
        let raw_max = u16::from_le_bytes([q_scale_max[g * 2], q_scale_max[g * 2 + 1]]);
        if !is_finite_f16(raw_max) {
            return Err(TranscodeError::non_finite_decoded_weight_or_scale(format!(
                "EXL2 q_scale_max[{g}] is non-finite ({raw_max:#06x})"
            )));
        }
        let h_f16 = f16_mul_rn(raw_max, EXL2_PRESCALE_F16);
        groups.push(Group {
            index: g,
            bits,
            packed_start,
            packed_end,
            decoded_start: decoded_acc,
            decoded_rows,
            h_f16,
        });
        decoded_acc = next_acc;
    }

    if decoded_acc != k {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 aggregate group decoded rows {decoded_acc} != logical K ({k})"
        )));
    }
    Ok(groups)
}

fn validate_perm_view(view: Exl2PermView<'_>, k: usize, name: &str) -> Result<usize, TranscodeError> {
    let elem_bytes = match view.dtype {
        Exl2PermDtype::I32 => 4usize,
        Exl2PermDtype::U16 | Exl2PermDtype::I16 => 2usize,
        Exl2PermDtype::Other => {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 {name} dtype must be I32, U16, or raw I16"
            )));
        }
    };
    let expected_bytes = checked_mul(k, elem_bytes, "permutation bytes")?;
    if view.len != k || view.bytes.len() != expected_bytes {
        return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 {name} length mismatch: declared {}, bytes {}, expected {k} ({expected_bytes} B)",
            view.len,
            view.bytes.len()
        )));
    }
    Ok(elem_bytes)
}

/// Read element `idx` from a validated permutation view, rejecting negative `I32` values.
#[inline]
pub(super) fn read_perm_index(
    view: Exl2PermView<'_>,
    idx: usize,
    name: &str,
) -> Result<usize, TranscodeError> {
    match view.dtype {
        Exl2PermDtype::I32 => {
            let off = idx * 4;
            let v = i32::from_le_bytes([
                view.bytes[off],
                view.bytes[off + 1],
                view.bytes[off + 2],
                view.bytes[off + 3],
            ]);
            if v < 0 {
                return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                    "EXL2 {name}[{idx}] is negative ({v})"
                )));
            }
            Ok(v as usize)
        }
        Exl2PermDtype::U16 | Exl2PermDtype::I16 => {
            let off = idx * 2;
            Ok(usize::from(u16::from_le_bytes([view.bytes[off], view.bytes[off + 1]])))
        }
        Exl2PermDtype::Other => Err(TranscodeError::invalid_exl2_tensor_layout(format!(
            "EXL2 {name} dtype must be I32, U16, or raw I16"
        ))),
    }
}

/// Validate bijective `q_invperm` (and consistency with optional `q_perm`), returning the
/// packed-to-logical scatter table `packed_to_logical[packed_row] = logical_k` (`<= 128 KiB`).
pub(super) fn validate_permutation(
    k: usize,
    invperm: Exl2PermView<'_>,
    perm: Option<Exl2PermView<'_>>,
) -> Result<Vec<u16>, TranscodeError> {
    let _ = validate_perm_view(invperm, k, "q_invperm")?;
    let mut seen = vec![0u64; k.div_ceil(64)];
    let mut packed_to_logical = vec![0u16; k];

    for logical_k in 0..k {
        let p = read_perm_index(invperm, logical_k, "q_invperm")?;
        if p >= k {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_invperm[{logical_k}] = {p} out of range 0..{k}"
            )));
        }
        let word = p / 64;
        let bit = 1u64 << (p % 64);
        if (seen[word] & bit) != 0 {
            return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                "EXL2 q_invperm contains duplicate packed row {p}"
            )));
        }
        seen[word] |= bit;
        packed_to_logical[p] = logical_k as u16;
    }

    if let Some(perm_view) = perm {
        let _ = validate_perm_view(perm_view, k, "q_perm")?;
        for (p, &expected_k) in packed_to_logical.iter().enumerate() {
            let got_k = read_perm_index(perm_view, p, "q_perm")?;
            if got_k != usize::from(expected_k) {
                return Err(TranscodeError::invalid_exl2_tensor_layout(format!(
                    "EXL2 q_perm[{p}] = {got_k} != inverse of q_invperm ({expected_k})"
                )));
            }
        }
    }

    Ok(packed_to_logical)
}
