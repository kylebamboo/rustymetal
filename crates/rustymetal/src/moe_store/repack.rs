//! Single-expert 3-way verbatim / repacked-interleaved / repacked-split-plane byte repacking
//! across all 26 `GgufFormat` variants and dense float weights (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

use super::format_ops::{Nvfp4Scales, cast_dense_expert_bytes, select_expert_nvfp4_scales};
use super::layout::{ComponentSource, ComponentSpec};
use super::MoeStoreError;
use crate::offload::OffloadWeightFormat;
use crate::{Dtype, GgufFormat};

/// Repack one expert's raw on-disk bytes into pre-allocated dense `(qs_dst, meta_dst)` byte slices.
pub fn repack_expert_bytes(
    spec: ComponentSpec, raw: &[u8], expert_idx: usize,
    nvfp4_scales: Option<&Nvfp4Scales>, qs_dst: &mut [u8], meta_dst: &mut [u8],
) -> Result<(), String> {
    repack_expert_bytes_with_cast(spec, None, raw, expert_idx, nvfp4_scales, qs_dst, meta_dst)
}

/// Repack one expert's raw on-disk bytes, optionally casting a dense float weight from `raw_dense_dt`.
pub fn repack_expert_bytes_with_cast(
    spec: ComponentSpec, raw_dense_dt: Option<Dtype>, raw: &[u8], expert_idx: usize,
    nvfp4_scales: Option<&Nvfp4Scales>, qs_dst: &mut [u8], meta_dst: &mut [u8],
) -> Result<(), String> {
    if !spec.validate() { return Err("invalid ComponentSpec".into()); }
    if raw.len() != spec.raw_expert_bytes {
        return Err(format!("raw len {} != expected {}", raw.len(), spec.raw_expert_bytes));
    }
    if qs_dst.len() != spec.arena_qs_expert_bytes || meta_dst.len() != spec.arena_meta_expert_bytes {
        return Err(format!(
            "plane len ({}, {}) != expected ({}, {})",
            qs_dst.len(), meta_dst.len(), spec.arena_qs_expert_bytes, spec.arena_meta_expert_bytes,
        ));
    }
    if let OffloadWeightFormat::Dense(target_dt) = spec.format {
        let src_dt = raw_dense_dt.unwrap_or(target_dt);
        return cast_dense_expert_bytes(src_dt, target_dt, raw, qs_dst);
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

/// Read one expert's raw bytes from `src` and unpack/repack into `(qs_dst, meta_dst)`.
pub fn load_expert_into_slices(
    layer: u16, expert: u16, comp_idx: usize, src: &ComponentSource,
    raw_scratch: &mut Vec<u8>, qs_dst: &mut [u8], meta_dst: &mut [u8],
) -> Result<(), MoeStoreError> {
    let r = src.resolve_expert(expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
    if r.spec.format.is_verbatim_single_plane() && !r.needs_dense_cast() {
        r.blob
            .read_exact_at(r.file_offset, qs_dst)
            .map_err(|e| super::map_blob_io_err(r.blob.as_ref(), r.source_id, r.file_offset, qs_dst.len(), e))?;
        return Ok(());
    }
    raw_scratch.resize(r.spec.raw_expert_bytes, 0);
    r.blob
        .read_exact_at(r.file_offset, raw_scratch)
        .map_err(|e| super::map_blob_io_err(r.blob.as_ref(), r.source_id, r.file_offset, raw_scratch.len(), e))?;
    repack_expert_bytes_with_cast(
        r.spec, r.raw_dense_dtype, raw_scratch, r.local_expert,
        r.nvfp4_scales, qs_dst, meta_dst,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx, msg })
}

/// Coalesced single `pread` of `2*I` rows for planar / odd-`Q6_K` fused `ffn_gate_up_exps`,
/// repacking `0..I -> gate` and `I..2*I -> up` in one disk read.
#[allow(clippy::too_many_arguments)]
pub fn load_split_gate_up_pair(
    layer: u16, expert: u16, gate_src: &ComponentSource, up_src: &ComponentSource,
    raw_scratch: &mut Vec<u8>, gate_qs: &mut [u8], gate_meta: &mut [u8],
    up_qs: &mut [u8], up_meta: &mut [u8],
) -> Result<(), MoeStoreError> {
    let g = gate_src.resolve_expert(expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
    let u = up_src.resolve_expert(expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
    let half = g.spec.raw_expert_bytes;
    let total = half.checked_add(u.spec.raw_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
    raw_scratch.resize(total, 0);
    g.blob
        .read_exact_at(g.file_offset, raw_scratch)
        .map_err(|e| super::map_blob_io_err(g.blob.as_ref(), g.source_id, g.file_offset, raw_scratch.len(), e))?;
    repack_expert_bytes_with_cast(
        g.spec, g.raw_dense_dtype, &raw_scratch[..half], g.local_expert,
        g.nvfp4_scales, gate_qs, gate_meta,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx: 0, msg })?;
    repack_expert_bytes_with_cast(
        u.spec, u.raw_dense_dtype, &raw_scratch[half..total], u.local_expert,
        u.nvfp4_scales, up_qs, up_meta,
    )
    .map_err(|msg| MoeStoreError::RepackFailure { layer, expert, comp_idx: 1, msg })
}
