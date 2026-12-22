//! Single-expert 3-way verbatim / repacked-interleaved / repacked-split-plane byte repacking
//! across all 26 `GgufFormat` variants and dense float weights (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

use super::layout::{ComponentSource, ComponentSpec};
use super::MoeStoreError;
use crate::offload::OffloadWeightFormat;
use crate::{Dtype, GgufFormat};

/// Repack one expert's raw on-disk bytes into pre-allocated dense `(qs_dst, meta_dst)` byte slices.
///
/// - Class 1 (`Dense(F32|F16|BF16)` | `Gguf(Q4K|Q6K)`): verbatim copy (`meta_dst` empty).
/// - Class 2 (`Gguf(Q5K|Q4_0)`): `reference::gguf::repack_into_slices` with empty `meta`.
/// - Class 3 (all other `GgufFormat` variants): `reference::gguf::repack_into_slices` into
///   `(qs, meta)` planes, folding `NVFP4` `.scale` via `reference::gguf::apply_nvfp4_scales`.
pub fn repack_expert_bytes(
    spec: ComponentSpec,
    raw: &[u8],
    expert_idx: usize,
    nvfp4_scales: Option<&[f32]>,
    qs_dst: &mut [u8],
    meta_dst: &mut [u8],
) -> Result<(), String> {
    if !spec.validate() {
        return Err("invalid ComponentSpec".into());
    }
    if raw.len() != spec.raw_expert_bytes {
        return Err(format!("raw len {} != expected {}", raw.len(), spec.raw_expert_bytes));
    }
    if qs_dst.len() != spec.arena_qs_expert_bytes || meta_dst.len() != spec.arena_meta_expert_bytes {
        return Err(format!(
            "plane len ({}, {}) != expected ({}, {})",
            qs_dst.len(),
            meta_dst.len(),
            spec.arena_qs_expert_bytes,
            spec.arena_meta_expert_bytes,
        ));
    }
    if spec.format.is_verbatim_single_plane() {
        qs_dst.copy_from_slice(raw);
        return Ok(());
    }
    let OffloadWeightFormat::Gguf(fmt) = spec.format else {
        return Err(format!("unsupported offload format {:?}", spec.format));
    };
    let q_words = spec.rows * fmt.qs_per_row(spec.cols);
    let m_elems = spec.rows * fmt.meta_per_row(spec.cols);
    let mut qs_u32 = vec![0_u32; q_words];
    if fmt.interleaved() {
        reference::gguf::repack_into_slices(fmt, raw, spec.rows, spec.cols, &mut qs_u32, None, None)?;
    } else if fmt.meta_dtype() == Dtype::F16 {
        let mut meta_u16 = vec![0_u16; m_elems];
        reference::gguf::repack_into_slices(
            fmt,
            raw,
            spec.rows,
            spec.cols,
            &mut qs_u32,
            None,
            Some(&mut meta_u16),
        )?;
        for (dst, &val) in meta_dst.as_chunks_mut::<2>().0.iter_mut().zip(&meta_u16) {
            *dst = val.to_le_bytes();
        }
    } else {
        let mut meta_u32 = vec![0_u32; m_elems];
        reference::gguf::repack_into_slices(
            fmt,
            raw,
            spec.rows,
            spec.cols,
            &mut qs_u32,
            Some(&mut meta_u32),
            None,
        )?;
        if fmt == GgufFormat::NVFP4
            && let Some(scales) = nvfp4_scales
        {
            let slice = select_expert_nvfp4_scales(scales, expert_idx, spec.rows)?;
            reference::gguf::apply_nvfp4_scales(&mut meta_u32, spec.rows, spec.cols, slice)?;
        }
        for (dst, &val) in meta_dst.as_chunks_mut::<4>().0.iter_mut().zip(&meta_u32) {
            *dst = val.to_le_bytes();
        }
    }
    for (dst, &val) in qs_dst.as_chunks_mut::<4>().0.iter_mut().zip(&qs_u32) {
        *dst = val.to_le_bytes();
    }
    Ok(())
}

fn select_expert_nvfp4_scales(
    scales: &[f32],
    expert_idx: usize,
    rows: usize,
) -> Result<&[f32], String> {
    if scales.len() == 1 {
        return Ok(scales);
    }
    let row_start = expert_idx.checked_mul(rows).ok_or_else(|| "NVFP4 scale index overflow".to_owned())?;
    let row_end = row_start.checked_add(rows).ok_or_else(|| "NVFP4 scale range overflow".to_owned())?;
    if scales.len() >= row_end && scales.len().is_multiple_of(rows) && scales.len() > expert_idx {
        // Distinguish per-row (`E * rows`) vs per-expert (`E`): per-row has exact multiple `E * rows`
        // and exceeds `E` whenever `rows > 1`.
        if rows > 1 || scales.len() > expert_idx + 1 {
            return Ok(&scales[row_start..row_end]);
        }
    }
    scales
        .get(expert_idx..expert_idx + 1)
        .ok_or_else(|| format!("NVFP4 scale length {} out of bounds for expert {expert_idx}", scales.len()))
}

/// Read one expert's raw bytes from `src` and unpack/repack into `(qs_dst, meta_dst)`.
pub fn load_expert_into_slices(
    layer: u16,
    expert: u16,
    comp_idx: usize,
    src: &ComponentSource,
    raw_scratch: &mut Vec<u8>,
    qs_dst: &mut [u8],
    meta_dst: &mut [u8],
) -> Result<(), MoeStoreError> {
    let offset = src
        .expert_file_offset(expert)
        .ok_or(MoeStoreError::ArithmeticOverflow)?;
    if src.spec.format.is_verbatim_single_plane() {
        src.blob
            .read_exact_at(offset, qs_dst)
            .map_err(|e| MoeStoreError::IoFailure {
                source_id: src.source_id,
                offset,
                msg: e.to_string(),
            })?;
        return Ok(());
    }
    raw_scratch.resize(src.spec.raw_expert_bytes, 0);
    src.blob
        .read_exact_at(offset, raw_scratch)
        .map_err(|e| MoeStoreError::IoFailure {
            source_id: src.source_id,
            offset,
            msg: e.to_string(),
        })?;
    repack_expert_bytes(
        src.spec,
        raw_scratch,
        usize::from(expert),
        src.nvfp4_scales.as_deref(),
        qs_dst,
        meta_dst,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx, msg })
}

/// Coalesced single `pread` of `2*I` rows for planar / odd-`Q6_K` fused `ffn_gate_up_exps`,
/// repacking `0..I -> gate` and `I..2*I -> up` in one disk read.
#[allow(clippy::too_many_arguments)]
pub fn load_split_gate_up_pair(
    layer: u16,
    expert: u16,
    gate_src: &ComponentSource,
    up_src: &ComponentSource,
    raw_scratch: &mut Vec<u8>,
    gate_qs: &mut [u8],
    gate_meta: &mut [u8],
    up_qs: &mut [u8],
    up_meta: &mut [u8],
) -> Result<(), MoeStoreError> {
    let half = gate_src.spec.raw_expert_bytes;
    let total = half.checked_add(up_src.spec.raw_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
    let offset = gate_src.expert_file_offset(expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
    raw_scratch.resize(total, 0);
    gate_src
        .blob
        .read_exact_at(offset, raw_scratch)
        .map_err(|e| MoeStoreError::IoFailure {
            source_id: gate_src.source_id,
            offset,
            msg: e.to_string(),
        })?;
    repack_expert_bytes(
        gate_src.spec,
        &raw_scratch[..half],
        usize::from(expert),
        gate_src.nvfp4_scales.as_deref(),
        gate_qs,
        gate_meta,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx: 0, msg })?;
    repack_expert_bytes(
        up_src.spec,
        &raw_scratch[half..total],
        usize::from(expert),
        up_src.nvfp4_scales.as_deref(),
        up_qs,
        up_meta,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx: 1, msg })
}
