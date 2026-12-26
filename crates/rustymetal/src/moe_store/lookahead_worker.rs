//! Dedicated background staging worker loop and RAII `PanicGuard` for
//! [`super::lookahead_staging::LookaheadStagingPool`] (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use super::format_ops::is_coalesced_split_gate_up_resolved;
use super::layout::PhysicalMoeLayerDesc;
use super::lookahead_staging::{StagedComponentBytes, StagedExpertPlanes};
use super::repack::{load_expert_into_slices, load_split_gate_up_pair};
use super::MoeStoreError;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

pub(super) struct StageJob {
    pub gen_id: u64,
    pub desc: PhysicalMoeLayerDesc,
    pub expert: u16,
}

pub(super) struct StagingShared {
    pub capacity_bytes: usize,
    pub used_bytes: usize,
    pub cancel_gen: u64,
    pub shutdown: bool,
    pub panicked: bool,
    pub pending: VecDeque<StageJob>,
    pub active: Option<(u64, u16, u16)>,
    pub completed: BTreeMap<(u16, u16), StagedExpertPlanes>,
}

struct PanicGuard(Arc<(Mutex<StagingShared>, Condvar, Condvar)>);

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let (lock, _, done_cv) = &*self.0;
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.panicked = true;
            st.active = None;
            st.pending.clear();
            st.completed.clear();
            st.used_bytes = 0;
            done_cv.notify_all();
        }
    }
}

fn load_staged_expert(
    desc: &PhysicalMoeLayerDesc,
    expert: u16,
    raw_scratch: &mut Vec<u8>,
) -> Result<StagedExpertPlanes, MoeStoreError> {
    let coalesced = desc.components.len() >= 2
        && desc.components[0]
            .resolve_expert(expert)
            .zip(desc.components[1].resolve_expert(expert))
            .is_some_and(|(g, u)| is_coalesced_split_gate_up_resolved(&g, &u));
    let mut comps: Vec<StagedComponentBytes> = desc
        .components
        .iter()
        .map(|c| StagedComponentBytes {
            qs: vec![0_u8; c.spec.arena_qs_expert_bytes],
            meta: vec![0_u8; c.spec.arena_meta_expert_bytes],
        })
        .collect();
    if coalesced {
        let (left, right) = comps.split_at_mut(1);
        load_split_gate_up_pair(
            desc.phys_layer, expert, &desc.components[0], &desc.components[1], raw_scratch,
            &mut left[0].qs, &mut left[0].meta, &mut right[0].qs, &mut right[0].meta,
        )?;
    }
    let start = if coalesced { 2 } else { 0 };
    for (c_idx, comp) in comps.iter_mut().enumerate().skip(start) {
        load_expert_into_slices(
            desc.phys_layer, expert, c_idx, &desc.components[c_idx], raw_scratch,
            &mut comp.qs, &mut comp.meta,
        )?;
    }
    let total_bytes = comps.iter().map(|c| c.qs.len() + c.meta.len()).sum();
    Ok(StagedExpertPlanes { phys_layer: desc.phys_layer, expert, components: comps, total_bytes })
}

pub(super) fn staging_worker_loop(shared: Arc<(Mutex<StagingShared>, Condvar, Condvar)>) {
    let _guard = PanicGuard(Arc::clone(&shared));
    let (lock, work_cv, done_cv) = &*shared;
    let mut raw_scratch = Vec::<u8>::new();
    loop {
        let job = {
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            while !st.shutdown && st.pending.is_empty() {
                st = work_cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if st.shutdown { return; }
            let Some(job) = st.pending.pop_front() else { continue };
            if job.gen_id != st.cancel_gen { continue; }
            st.active = Some((job.gen_id, job.desc.phys_layer, job.expert));
            job
        };
        let loaded = load_staged_expert(&job.desc, job.expert, &mut raw_scratch);
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active = None;
        if let Ok(entry) = loaded && !st.shutdown && job.gen_id == st.cancel_gen {
            let key = (entry.phys_layer, entry.expert);
            let prev_bytes = st.completed.get(&key).map_or(0, |old| old.total_bytes);
            if st.used_bytes.saturating_sub(prev_bytes).saturating_add(entry.total_bytes) <= st.capacity_bytes {
                if let Some(old) = st.completed.insert(key, entry) {
                    st.used_bytes = st.used_bytes.saturating_sub(old.total_bytes);
                }
                st.used_bytes += st.completed.get(&key).map_or(0, |e| e.total_bytes);
            }
        }
        done_cv.notify_all();
    }
}
