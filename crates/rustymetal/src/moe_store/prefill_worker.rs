//! Background prefill layer-streaming worker with recycled host bounce buffer, coalesced split
//! `gate_up` chunked reads, and RAII panic guard (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::format_ops::is_coalesced_split_gate_up_resolved;
use super::layout::{ComponentSource, METAL_BUFFER_OFFSET_ALIGN, PhysicalMoeLayerDesc, ResolvedExpertSource};
use super::repack::repack_expert_bytes_with_cast;
use super::MoeStoreError;
use std::sync::{Arc, Condvar, Mutex};

pub(super) const PREFILL_RAW_CHUNK_EXPERTS: usize = 8;

pub(super) struct PrefetchJob {
    pub req_id: u64,
    pub phys_layer: u16,
    pub num_experts: usize,
    pub components: Vec<ComponentSource>,
    pub exclude_extents: bool,
}

pub(super) struct StagedLayer {
    pub bytes: Vec<u8>,
    pub used_len: usize,
    pub plane_offsets: Vec<(usize, usize)>,
}

pub(super) struct PrefetchShared {
    pub shutdown: bool,
    pub panicked: bool,
    pub pending: Option<PrefetchJob>,
    pub active_req_id: Option<u64>,
    pub completed: Option<(u64, u16, Result<StagedLayer, MoeStoreError>)>,
    pub recycle_buf: Option<Vec<u8>>,
}

struct PanicGuard(Arc<(Mutex<PrefetchShared>, Condvar, Condvar)>);

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let (lock, _, done_cv) = &*self.0;
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.active_req_id = None;
            st.panicked = true;
            done_cv.notify_all();
        }
    }
}

/// Compute 256B-aligned `(qs_byte_off, meta_byte_off)` per component and total packed byte length.
pub(super) fn compute_layer_plane_offsets(
    desc: &PhysicalMoeLayerDesc,
) -> Result<(Vec<(usize, usize)>, usize), MoeStoreError> {
    let mut offsets = Vec::with_capacity(desc.components.len());
    let mut off = 0_usize;
    for c in &desc.components {
        off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let q_off = off;
        let q_len = desc.num_experts.checked_mul(c.spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        off = off.checked_add(q_len).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let m_off = if c.spec.arena_meta_expert_bytes > 0 {
            off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let mo = off;
            let m_len = desc.num_experts.checked_mul(c.spec.arena_meta_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            off = off.checked_add(m_len).ok_or(MoeStoreError::ArithmeticOverflow)?;
            mo
        } else { 0 };
        offsets.push((q_off, m_off));
    }
    Ok((offsets, off))
}

#[allow(clippy::too_many_arguments)]
fn write_expert_into_packed(
    phys_layer: u16, comp_idx: usize, e: usize, resolved: &ResolvedExpertSource<'_>, raw_e: &[u8],
    q_off: usize, m_off: usize, dst: &mut [u8],
) -> Result<(), MoeStoreError> {
    let spec = resolved.spec;
    let q0 = q_off + e * spec.arena_qs_expert_bytes;
    let q1 = q0 + spec.arena_qs_expert_bytes;
    if spec.arena_meta_expert_bytes > 0 {
        let m0 = m_off + e * spec.arena_meta_expert_bytes;
        let m1 = m0 + spec.arena_meta_expert_bytes;
        if q1 > dst.len() || m1 > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
        let (left, right) = dst.split_at_mut(m0);
        repack_expert_bytes_with_cast(
            spec, resolved.raw_dense_dtype, raw_e, resolved.local_expert, resolved.nvfp4_scales,
            &mut left[q0..q1], &mut right[..m1 - m0],
        )
    } else {
        if q1 > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
        repack_expert_bytes_with_cast(
            spec, resolved.raw_dense_dtype, raw_e, resolved.local_expert, resolved.nvfp4_scales,
            &mut dst[q0..q1], &mut [],
        )
    }
    .map_err(|msg| MoeStoreError::RepackFailure { layer: phys_layer, expert: e as u16, comp_idx, msg })
}

fn segment_ranges(src: &ComponentSource, num_experts: usize, exclude_extents: bool) -> Vec<(usize, usize)> {
    let core_end = src.core_expert_limit().unwrap_or(num_experts).min(num_experts);
    let mut ranges = Vec::with_capacity(1 + usize::from(!exclude_extents) * src.extent_segments.len());
    if core_end > 0 {
        ranges.push((0, core_end));
    }
    if !exclude_extents {
        for seg in &src.extent_segments {
            let start = seg.expert_start.min(num_experts);
            let end = seg.expert_start.saturating_add(seg.expert_count).min(num_experts);
            if start < end {
                ranges.push((start, end));
            }
        }
    }
    ranges
}

/// Load & repack all `num_experts` of `components` into `dst` at `plane_offsets`, streaming
/// `[Core; extent_segments]` per component (or Core `0..E_core` only when `exclude_extents` is
/// set for cold-extent elision during `extent train`; `approved-spec.md` §8.1).
pub(super) fn load_layer_into_packed_buf_filtered(
    phys_layer: u16, num_experts: usize, components: &[ComponentSource],
    plane_offsets: &[(usize, usize)], dst: &mut [u8], raw_scratch: &mut Vec<u8>,
    exclude_extents: bool,
) -> Result<(), MoeStoreError> {
    let seg_is_coalesced = |start: usize, end: usize| -> bool {
        if components.len() < 2 || start >= end {
            return false;
        }
        let (Some(g0), Some(u0)) = (components[0].resolve_expert(start as u16), components[1].resolve_expert(start as u16)) else {
            return false;
        };
        let (Some(gl), Some(ul)) = (components[0].resolve_expert((end - 1) as u16), components[1].resolve_expert((end - 1) as u16)) else {
            return false;
        };
        is_coalesced_split_gate_up_resolved(&g0, &u0)
            && is_coalesced_split_gate_up_resolved(&gl, &ul)
            && g0.source_id == gl.source_id
            && g0.tensor_data_offset == gl.tensor_data_offset
    };
    for (comp_idx, (src, &(q_off, m_off))) in components.iter().zip(plane_offsets).enumerate() {
        for (seg_start, seg_end) in segment_ranges(src, num_experts, exclude_extents) {
            let coalesced = seg_is_coalesced(seg_start, seg_end);
            if coalesced && comp_idx == 1 { continue; }
            if coalesced && comp_idx == 0 {
                let (g_src, u_src) = (&components[0], &components[1]);
                let (uq_off, um_off) = plane_offsets[1];
                let seg_len = seg_end - seg_start;
                let g0 = g_src.resolve_expert(seg_start as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                let (half, stride) = (g0.spec.raw_expert_bytes, g0.expert_file_stride_bytes);
                let chunk_cap = seg_len.clamp(1, PREFILL_RAW_CHUNK_EXPERTS);
                let mut exp_base = seg_start;
                while exp_base < seg_end {
                    let count = (seg_end - exp_base).min(chunk_cap);
                    let chunk_bytes = count.checked_mul(stride).ok_or(MoeStoreError::ArithmeticOverflow)?;
                    raw_scratch.resize(chunk_bytes, 0);
                    let gb = g_src.resolve_expert(exp_base as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                    gb.blob.read_exact_at(gb.file_offset, raw_scratch).map_err(|e| {
                        super::map_blob_io_err(gb.blob.as_ref(), gb.source_id, gb.file_offset, raw_scratch.len(), e)
                    })?;
                    for i in 0..count {
                        let e = exp_base + i;
                        let base = i * stride;
                        let gr = g_src.resolve_expert(e as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                        let ur = u_src.resolve_expert(e as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                        write_expert_into_packed(phys_layer, 0, e, &gr, &raw_scratch[base..base + half], q_off, m_off, dst)?;
                        write_expert_into_packed(phys_layer, 1, e, &ur, &raw_scratch[base + half..base + stride], uq_off, um_off, dst)?;
                    }
                    exp_base += count;
                }
                continue;
            }
            let r0 = src.resolve_expert(seg_start as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let spec = r0.spec;
            let seg_len = seg_end - seg_start;
            let contiguous = r0.expert_file_stride_bytes == spec.raw_expert_bytes && r0.expert_inner_offset_bytes == 0;
            if spec.format.is_verbatim_single_plane() && !r0.needs_dense_cast() && contiguous {
                let start_off = q_off
                    .checked_add(seg_start.checked_mul(spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?)
                    .ok_or(MoeStoreError::ArithmeticOverflow)?;
                let total = seg_len.checked_mul(spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
                let end = start_off.checked_add(total).ok_or(MoeStoreError::ArithmeticOverflow)?;
                if end > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
                r0.blob.read_exact_at(r0.file_offset, &mut dst[start_off..end]).map_err(|e| {
                    super::map_blob_io_err(r0.blob.as_ref(), r0.source_id, r0.file_offset, end - start_off, e)
                })?;
                continue;
            }
            let chunk_cap = if contiguous { seg_len.clamp(1, PREFILL_RAW_CHUNK_EXPERTS) } else { 1 };
            let mut exp_base = seg_start;
            while exp_base < seg_end {
                let count = (seg_end - exp_base).min(chunk_cap);
                let chunk_bytes = count.checked_mul(spec.raw_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
                raw_scratch.resize(chunk_bytes, 0);
                let rb = src.resolve_expert(exp_base as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                rb.blob.read_exact_at(rb.file_offset, raw_scratch).map_err(|e| {
                    super::map_blob_io_err(rb.blob.as_ref(), rb.source_id, rb.file_offset, raw_scratch.len(), e)
                })?;
                for i in 0..count {
                    let e = exp_base + i;
                    let re = src.resolve_expert(e as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                    let raw_e = &raw_scratch[i * spec.raw_expert_bytes..(i + 1) * spec.raw_expert_bytes];
                    write_expert_into_packed(phys_layer, comp_idx, e, &re, raw_e, q_off, m_off, dst)?;
                }
                exp_base += count;
            }
        }
    }
    Ok(())
}

pub(super) fn prefill_worker_loop(shared: Arc<(Mutex<PrefetchShared>, Condvar, Condvar)>) {
    let _guard = PanicGuard(Arc::clone(&shared));
    let (lock, work_cv, done_cv) = &*shared;
    let mut raw_scratch = Vec::<u8>::new();
    loop {
        let (job, mut buf) = {
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            while !st.shutdown && (st.pending.is_none() || st.recycle_buf.is_none()) {
                st = work_cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if st.shutdown { return; }
            let (Some(job), Some(buf)) = (st.pending.take(), st.recycle_buf.take()) else { continue };
            st.active_req_id = Some(job.req_id);
            (job, buf)
        };
        let desc_offsets = compute_layer_plane_offsets(&PhysicalMoeLayerDesc {
            phys_layer: job.phys_layer, visit_count_per_forward: 1,
            topology: super::layout::MoeTopologyKind::SplitGateUpDown,
            num_experts: job.num_experts, top_k: 1, components: job.components.clone(),
        });
        let outcome = desc_offsets.and_then(|(plane_offsets, used_len)| {
            if buf.len() < used_len { return Err(MoeStoreError::ArenaBufferTooSmall); }
            load_layer_into_packed_buf_filtered(
                job.phys_layer, job.num_experts, &job.components, &plane_offsets, &mut buf[..used_len], &mut raw_scratch, job.exclude_extents,
            )?;
            Ok((plane_offsets, used_len))
        });
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active_req_id = None;
        match outcome {
            Ok((plane_offsets, used_len)) => {
                st.completed = Some((job.req_id, job.phys_layer, Ok(StagedLayer { bytes: buf, used_len, plane_offsets })));
            }
            Err(e) => {
                st.recycle_buf = Some(buf);
                st.completed = Some((job.req_id, job.phys_layer, Err(e)));
            }
        }
        done_cv.notify_all();
    }
}
