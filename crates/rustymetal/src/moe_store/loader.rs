//! LBA-sorted parallel miss loader for [`SharedComponentPlanes`] (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

use super::arena::SharedComponentPlanes;
use super::layout::{ComponentSource, PhysicalMoeLayerDesc};
use super::repack::{load_expert_into_slices, load_split_gate_up_pair};
use super::MoeStoreError;
use crate::offload::ExpertKey;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::thread;

struct StagedMiss {
    ek: ExpertKey,
    slot: usize,
    comp_idx: usize,
    src: ComponentSource,
    paired_up: Option<(usize, ComponentSource)>,
    file_offset: u64,
    qs_buf: Vec<u8>,
    meta_buf: Vec<u8>,
    up_qs_buf: Vec<u8>,
    up_meta_buf: Vec<u8>,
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
    let mut tasks: Vec<StagedMiss> = Vec::with_capacity(by_slot.len().saturating_mul(arenas.len()));
    for &(ek, slot) in &by_slot {
        let desc = layers.get(&ek.layer).ok_or(MoeStoreError::UnknownLayer { layer: ek.layer })?;
        if usize::from(ek.expert) >= desc.num_experts {
            return Err(MoeStoreError::ExpertOutOfBounds {
                layer: ek.layer,
                expert: ek.expert,
                num_experts: desc.num_experts,
            });
        }
        if desc.components.len() != arenas.len() {
            return Err(MoeStoreError::ComponentCountMismatch);
        }
        let coalesced_gu = desc.components.len() >= 2
            && desc.components[0].source_id == desc.components[1].source_id
            && desc.components[0].tensor_data_offset == desc.components[1].tensor_data_offset
            && desc.components[0].expert_inner_offset_bytes == 0
            && desc.components[1].expert_inner_offset_bytes == desc.components[0].spec.raw_expert_bytes;
        for (c_idx, src) in desc.components.iter().enumerate() {
            if slot >= arenas[c_idx].total_slots() {
                return Err(MoeStoreError::SlotOutOfBounds {
                    slot,
                    total_slots: arenas[c_idx].total_slots(),
                });
            }
            let aspec = arenas[c_idx].spec();
            if src.spec != aspec || !src.spec.validate() {
                return Err(MoeStoreError::ComponentStrideMismatch {
                    expected_qs: aspec.arena_qs_expert_bytes,
                    expected_meta: aspec.arena_meta_expert_bytes,
                });
            }
            if coalesced_gu && c_idx == 1 {
                continue;
            }
            let file_offset = src.expert_file_offset(ek.expert).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let (paired_up, up_qs_buf, up_meta_buf) = if coalesced_gu && c_idx == 0 {
                let u = &desc.components[1];
                (
                    Some((1, u.clone())),
                    vec![0_u8; u.spec.arena_qs_expert_bytes],
                    vec![0_u8; u.spec.arena_meta_expert_bytes],
                )
            } else {
                (None, Vec::new(), Vec::new())
            };
            tasks.push(StagedMiss {
                ek,
                slot,
                comp_idx: c_idx,
                src: src.clone(),
                paired_up,
                file_offset,
                qs_buf: vec![0_u8; src.spec.arena_qs_expert_bytes],
                meta_buf: vec![0_u8; src.spec.arena_meta_expert_bytes],
                up_qs_buf,
                up_meta_buf,
            });
        }
    }
    tasks.sort_by(|a, b| a.src.source_id.cmp(&b.src.source_id).then_with(|| a.file_offset.cmp(&b.file_offset)));
    let workers = max_workers.clamp(1, 8).min(tasks.len().max(1));
    let chunk_len = tasks.len().div_ceil(workers).max(1);
    let first_err: Mutex<Option<MoeStoreError>> = Mutex::new(None);
    thread::scope(|s| {
        let err_ref = &first_err;
        for chunk in tasks.chunks_mut(chunk_len) {
            s.spawn(move || {
                let mut raw_scratch = Vec::<u8>::new();
                for t in chunk {
                    let res = if let Some((_, ref u_src)) = t.paired_up {
                        load_split_gate_up_pair(
                            t.ek.layer, t.ek.expert, &t.src, u_src, &mut raw_scratch,
                            &mut t.qs_buf, &mut t.meta_buf, &mut t.up_qs_buf, &mut t.up_meta_buf,
                        )
                    } else {
                        load_expert_into_slices(
                            t.ek.layer, t.ek.expert, t.comp_idx, &t.src, &mut raw_scratch,
                            &mut t.qs_buf, &mut t.meta_buf,
                        )
                    };
                    if let Err(e) = res {
                        if let Ok(mut g) = err_ref.lock()
                            && g.is_none()
                        {
                            *g = Some(e);
                        }
                        return;
                    }
                }
            });
        }
    });
    if let Ok(mut g) = first_err.lock()
        && let Some(e) = g.take()
    {
        return Err(e);
    }
    for t in &tasks {
        arenas[t.comp_idx].write_slot(t.slot, &t.qs_buf, &t.meta_buf)?;
        if let Some((u_idx, _)) = t.paired_up {
            arenas[u_idx].write_slot(t.slot, &t.up_qs_buf, &t.up_meta_buf)?;
        }
    }
    Ok(())
}
