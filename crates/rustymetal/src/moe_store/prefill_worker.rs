//! Background prefill layer-streaming worker with recycled host bounce buffer, coalesced split
//! `gate_up` chunked reads, and RAII panic guard (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::format_ops::is_coalesced_split_gate_up;
use super::layout::{ComponentSource, METAL_BUFFER_OFFSET_ALIGN, PhysicalMoeLayerDesc};
use super::repack::repack_expert_bytes_with_cast;
use super::MoeStoreError;
use std::sync::{Arc, Condvar, Mutex};

pub(super) const PREFILL_RAW_CHUNK_EXPERTS: usize = 8;

pub(super) struct PrefetchJob {
    pub req_id: u64,
    pub phys_layer: u16,
    pub num_experts: usize,
    pub components: Vec<ComponentSource>,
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
    phys_layer: u16, comp_idx: usize, e: usize, src: &ComponentSource, raw_e: &[u8],
    q_off: usize, m_off: usize, dst: &mut [u8],
) -> Result<(), MoeStoreError> {
    let spec = src.spec;
    let q0 = q_off + e * spec.arena_qs_expert_bytes;
    let q1 = q0 + spec.arena_qs_expert_bytes;
    if spec.arena_meta_expert_bytes > 0 {
        let m0 = m_off + e * spec.arena_meta_expert_bytes;
        let m1 = m0 + spec.arena_meta_expert_bytes;
        if q1 > dst.len() || m1 > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
        let (left, right) = dst.split_at_mut(m0);
        repack_expert_bytes_with_cast(
            spec, src.raw_dense_dtype, raw_e, e, src.nvfp4_scales.as_ref(), &mut left[q0..q1], &mut right[..m1 - m0],
        )
    } else {
        if q1 > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
        repack_expert_bytes_with_cast(spec, src.raw_dense_dtype, raw_e, e, src.nvfp4_scales.as_ref(), &mut dst[q0..q1], &mut [])
    }
    .map_err(|msg| MoeStoreError::RepackFailure { layer: phys_layer, expert: e as u16, comp_idx, msg })
}

/// Load & repack all `num_experts` of `components` into `dst` at `plane_offsets`.
pub(super) fn load_layer_into_packed_buf(
    phys_layer: u16, num_experts: usize, components: &[ComponentSource],
    plane_offsets: &[(usize, usize)], dst: &mut [u8], raw_scratch: &mut Vec<u8>,
) -> Result<(), MoeStoreError> {
    let coalesced_gu = components.len() >= 2 && is_coalesced_split_gate_up(&components[0], &components[1]);
    for (comp_idx, (src, &(q_off, m_off))) in components.iter().zip(plane_offsets).enumerate() {
        if coalesced_gu && comp_idx == 1 { continue; }
        if coalesced_gu && comp_idx == 0 {
            let (g_src, u_src) = (&components[0], &components[1]);
            let (uq_off, um_off) = plane_offsets[1];
            let (half, stride) = (g_src.spec.raw_expert_bytes, g_src.expert_file_stride_bytes);
            let chunk_cap = num_experts.clamp(1, PREFILL_RAW_CHUNK_EXPERTS);
            let mut exp_base = 0_usize;
            while exp_base < num_experts {
                let count = (num_experts - exp_base).min(chunk_cap);
                let chunk_bytes = count.checked_mul(stride).ok_or(MoeStoreError::ArithmeticOverflow)?;
                raw_scratch.resize(chunk_bytes, 0);
                let file_off = g_src.expert_file_offset(exp_base as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
                g_src.blob.read_exact_at(file_off, raw_scratch).map_err(|e| MoeStoreError::IoFailure {
                    source_id: g_src.source_id, offset: file_off, msg: e.to_string(),
                })?;
                for i in 0..count {
                    let e = exp_base + i;
                    let base = i * stride;
                    write_expert_into_packed(phys_layer, 0, e, g_src, &raw_scratch[base..base + half], q_off, m_off, dst)?;
                    write_expert_into_packed(phys_layer, 1, e, u_src, &raw_scratch[base + half..base + stride], uq_off, um_off, dst)?;
                }
                exp_base += count;
            }
            continue;
        }
        let spec = src.spec;
        let contiguous = src.expert_file_stride_bytes == spec.raw_expert_bytes && src.expert_inner_offset_bytes == 0;
        if spec.format.is_verbatim_single_plane() && !src.needs_dense_cast() && contiguous {
            let total = num_experts.checked_mul(spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let end = q_off.checked_add(total).ok_or(MoeStoreError::ArithmeticOverflow)?;
            if end > dst.len() { return Err(MoeStoreError::ArenaBufferTooSmall); }
            src.blob.read_exact_at(src.tensor_data_offset, &mut dst[q_off..end]).map_err(|e| MoeStoreError::IoFailure {
                source_id: src.source_id, offset: src.tensor_data_offset, msg: e.to_string(),
            })?;
            continue;
        }
        let chunk_cap = if contiguous { num_experts.clamp(1, PREFILL_RAW_CHUNK_EXPERTS) } else { 1 };
        let mut exp_base = 0_usize;
        while exp_base < num_experts {
            let count = (num_experts - exp_base).min(chunk_cap);
            let chunk_bytes = count.checked_mul(spec.raw_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            raw_scratch.resize(chunk_bytes, 0);
            let file_off = src.expert_file_offset(exp_base as u16).ok_or(MoeStoreError::ArithmeticOverflow)?;
            src.blob.read_exact_at(file_off, raw_scratch).map_err(|e| MoeStoreError::IoFailure {
                source_id: src.source_id, offset: file_off, msg: e.to_string(),
            })?;
            for i in 0..count {
                let raw_e = &raw_scratch[i * spec.raw_expert_bytes..(i + 1) * spec.raw_expert_bytes];
                write_expert_into_packed(phys_layer, comp_idx, exp_base + i, src, raw_e, q_off, m_off, dst)?;
            }
            exp_base += count;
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
            load_layer_into_packed_buf(
                job.phys_layer, job.num_experts, &job.components, &plane_offsets, &mut buf[..used_len], &mut raw_scratch,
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
