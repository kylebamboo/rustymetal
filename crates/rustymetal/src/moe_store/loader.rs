//! LBA-sorted parallel miss loader for [`SharedComponentPlanes`] and runtime decode batches
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

use super::arena::SharedComponentPlanes;
use super::format_ops::is_coalesced_split_gate_up_resolved;
use super::layout::{ComponentPoolKey, ComponentSource, PhysicalMoeLayerDesc};
use super::repack::{load_expert_into_slices, load_split_gate_up_pair};
use super::MoeStoreError;
use crate::offload::ExpertKey;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::thread;

/// Paired `Up` component target for a coalesced 1-`pread` split `gate_up` miss.
pub(super) struct PairedUpTarget {
    pub pool_key: ComponentPoolKey,
    pub comp_idx: usize,
    pub slot: usize,
    pub src: ComponentSource,
    pub qs_buf: Vec<u8>,
    pub meta_buf: Vec<u8>,
}

/// One LBA-sortable decode miss job (single component or coalesced split `gate_up` pair).
pub(super) struct DecodeLoadJob {
    pub pool_key: ComponentPoolKey,
    pub phys_layer: u16,
    pub expert: u16,
    pub comp_idx: usize,
    pub slot: usize,
    pub src: ComponentSource,
    pub source_id: usize,
    pub file_offset: u64,
    pub qs_buf: Vec<u8>,
    pub meta_buf: Vec<u8>,
    pub paired_up: Option<PairedUpTarget>,
}

fn run_decode_job(t: &mut DecodeLoadJob, raw_scratch: &mut Vec<u8>) -> Result<(), MoeStoreError> {
    if let Some(u) = t.paired_up.as_mut() {
        load_split_gate_up_pair(
            t.phys_layer, t.expert, &t.src, &u.src, raw_scratch,
            &mut t.qs_buf, &mut t.meta_buf, &mut u.qs_buf, &mut u.meta_buf,
        )
    } else {
        load_expert_into_slices(
            t.phys_layer, t.expert, t.comp_idx, &t.src, raw_scratch, &mut t.qs_buf, &mut t.meta_buf,
        )
    }
}

/// Sort `jobs` in `(source_id, file_offset)` LBA order and run parallel `pread` + repack into
/// scratch buffers (`max_workers` threads when `jobs.len() > 1`, inline for single job).
pub(super) fn load_decode_jobs_parallel(
    jobs: &mut [DecodeLoadJob],
    max_workers: usize,
) -> Result<(), MoeStoreError> {
    if jobs.is_empty() {
        return Ok(());
    }
    jobs.sort_by(|a, b| a.source_id.cmp(&b.source_id).then_with(|| a.file_offset.cmp(&b.file_offset)));
    if jobs.len() == 1 || max_workers <= 1 {
        let mut raw_scratch = Vec::<u8>::new();
        for t in jobs {
            run_decode_job(t, &mut raw_scratch)?;
        }
        return Ok(());
    }
    let workers = max_workers.clamp(1, 8).min(jobs.len());
    let chunk_len = jobs.len().div_ceil(workers).max(1);
    let first_err: Mutex<Option<MoeStoreError>> = Mutex::new(None);
    thread::scope(|s| {
        let err_ref = &first_err;
        for chunk in jobs.chunks_mut(chunk_len) {
            s.spawn(move || {
                let mut raw_scratch = Vec::<u8>::new();
                for t in chunk {
                    if let Err(e) = run_decode_job(t, &mut raw_scratch) {
                        if let Ok(mut g) = err_ref.lock() && g.is_none() {
                            *g = Some(e);
                        }
                        return;
                    }
                }
            });
        }
    });
    if let Ok(mut g) = first_err.lock() && let Some(e) = g.take() {
        return Err(e);
    }
    Ok(())
}

/// LBA-sorted parallel `pread` + repack loader; verifies exclusivity before I/O and commits into
/// `arenas` only if every worker succeeds (zero partial corruption on `IoFailure`).
pub fn carve_and_load_misses_lba<P: SharedComponentPlanes>(
    arenas: &mut [P],
    layers: &BTreeMap<u16, PhysicalMoeLayerDesc>,
    misses_to_load: &[(ExpertKey, usize)],
    max_workers: usize,
) -> core::result::Result<(), MoeStoreError> {
    if misses_to_load.is_empty() {
        return Ok(());
    }
    let mut by_slot = misses_to_load.to_vec();
    by_slot.sort_by_key(|&(_, slot)| slot);
    for pair in by_slot.windows(2) {
        if pair[0].1 == pair[1].1 {
            return Err(MoeStoreError::DuplicateTargetSlot { slot: pair[0].1 });
        }
    }
    for a in arenas.iter_mut() {
        a.check_exclusive()?;
    }
    let mut jobs: Vec<DecodeLoadJob> = Vec::with_capacity(by_slot.len().saturating_mul(arenas.len()));
    for &(ek, slot) in &by_slot {
        let desc = layers.get(&ek.layer).ok_or(MoeStoreError::UnknownLayer { layer: ek.layer })?;
        if usize::from(ek.expert) >= desc.num_experts {
            return Err(MoeStoreError::ExpertOutOfBounds {
                layer: ek.layer, expert: ek.expert, num_experts: desc.num_experts,
            });
        }
        if desc.components.len() != arenas.len() {
            return Err(MoeStoreError::ComponentCountMismatch);
        }
        let coalesced_gu = desc.components.len() >= 2
            && desc.components[0]
                .resolve_expert(ek.expert)
                .zip(desc.components[1].resolve_expert(ek.expert))
                .is_some_and(|(g, u)| is_coalesced_split_gate_up_resolved(&g, &u));
        for (c_idx, src) in desc.components.iter().enumerate() {
            if slot >= arenas[c_idx].total_slots() {
                return Err(MoeStoreError::SlotOutOfBounds { slot, total_slots: arenas[c_idx].total_slots() });
            }
            let aspec = arenas[c_idx].spec();
            let resolved = src.resolve_expert(ek.expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
            if !resolved.spec.arena_compatible(&aspec) || !resolved.spec.validate() {
                return Err(MoeStoreError::ComponentStrideMismatch {
                    expected_qs: aspec.arena_qs_expert_bytes, expected_meta: aspec.arena_meta_expert_bytes,
                });
            }
            if coalesced_gu && c_idx == 1 { continue; }
            let paired_up = if coalesced_gu && c_idx == 0 {
                let u = &desc.components[1];
                Some(PairedUpTarget {
                    pool_key: u.spec.pool_key(), comp_idx: 1, slot, src: u.clone(),
                    qs_buf: vec![0_u8; u.spec.arena_qs_expert_bytes], meta_buf: vec![0_u8; u.spec.arena_meta_expert_bytes],
                })
            } else { None };
            jobs.push(DecodeLoadJob {
                pool_key: resolved.spec.pool_key(), phys_layer: ek.layer, expert: ek.expert,
                comp_idx: c_idx, slot, src: src.clone(), source_id: resolved.source_id,
                file_offset: resolved.file_offset,
                qs_buf: vec![0_u8; resolved.spec.arena_qs_expert_bytes],
                meta_buf: vec![0_u8; resolved.spec.arena_meta_expert_bytes],
                paired_up,
            });
        }
    }
    load_decode_jobs_parallel(&mut jobs, max_workers)?;
    for t in &jobs {
        arenas[t.comp_idx].write_slot(t.slot, &t.qs_buf, &t.meta_buf)?;
        if let Some(u) = t.paired_up.as_ref() {
            arenas[u.comp_idx].write_slot(u.slot, &u.qs_buf, &u.meta_buf)?;
        }
    }
    Ok(())
}
