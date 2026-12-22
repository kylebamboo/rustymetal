//! Isolated bounded 8–16 MiB host `LookaheadStagingPool` (`#![deny(unsafe_code)]`, RAII
//! `PanicGuard` + `Drop` join with `PoisonError::into_inner`).
//!
//! Speculative reads stage already-repacked `(qs, meta)` planes strictly in host memory — NEVER
//! mutating GPU `MTLStorageModeShared` arenas or `MoeSlotDirectory`.

#![deny(unsafe_code)]

use super::layout::PhysicalMoeLayerDesc;
use super::lookahead_worker::{StageJob, StagingShared, staging_worker_loop};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const MIN_STAGING_POOL_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_STAGING_POOL_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_STAGING_POOL_BYTES: usize = 16 * 1024 * 1024;

/// Already-repacked `(qs, meta)` planes for one component of a speculatively staged expert.
#[derive(Debug, Clone)]
pub struct StagedComponentBytes {
    pub qs: Vec<u8>,
    pub meta: Vec<u8>,
}

/// Complete host-staged expert (all components repacked & ready for microsecond DRAM arena copy).
#[derive(Debug, Clone)]
pub struct StagedExpertPlanes {
    pub phys_layer: u16,
    pub expert: u16,
    pub components: Vec<StagedComponentBytes>,
    pub total_bytes: usize,
}

/// Bounded host-only speculative lookahead staging pool with a dedicated background worker.
pub struct LookaheadStagingPool {
    capacity_bytes: usize,
    shared: Arc<(Mutex<StagingShared>, Condvar, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl LookaheadStagingPool {
    pub fn new(capacity_bytes: usize) -> Self {
        let cap = capacity_bytes.clamp(1, MAX_STAGING_POOL_BYTES);
        let shared = Arc::new((
            Mutex::new(StagingShared {
                capacity_bytes: cap,
                used_bytes: 0,
                cancel_gen: 0,
                shutdown: false,
                panicked: false,
                pending: VecDeque::new(),
                active: None,
                completed: BTreeMap::new(),
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let cl = Arc::clone(&shared);
        let worker = thread::spawn(move || staging_worker_loop(cl));
        Self { capacity_bytes: cap, shared, worker: Some(worker) }
    }

    pub const fn capacity_bytes(&self) -> usize { self.capacity_bytes }

    pub fn used_bytes(&self) -> usize {
        self.shared.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).used_bytes
    }

    pub fn worker_panicked(&self) -> bool {
        self.shared.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).panicked
    }

    /// Non-blocking dispatch at Layer `l`: queues up to `capacity_bytes / expert_bytes` predicted
    /// candidates for background NVMe read + repack into host staging.
    pub fn stage_predictions(&self, desc: &PhysicalMoeLayerDesc, candidates: &[u16]) -> usize {
        let Some(exp_bytes) = desc.total_arena_expert_bytes() else { return 0; };
        if exp_bytes == 0 || exp_bytes > self.capacity_bytes || candidates.is_empty() {
            return 0;
        }
        let max_fit = self.capacity_bytes / exp_bytes;
        let (lock, work_cv, _) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.panicked || st.shutdown { return 0; }
        st.cancel_gen = st.cancel_gen.wrapping_add(1);
        let gen_id = st.cancel_gen;
        st.pending.clear();
        st.completed.retain(|&(l, _), _| l == desc.phys_layer);
        st.used_bytes = st.completed.values().map(|v| v.total_bytes).sum();
        let mut queued = 0_usize;
        let mut seen = std::collections::BTreeSet::new();
        for &exp in candidates {
            if queued >= max_fit || usize::from(exp) >= desc.num_experts || !seen.insert(exp) { continue; }
            if st.completed.contains_key(&(desc.phys_layer, exp)) { continue; }
            if st.used_bytes.saturating_add(exp_bytes.saturating_mul(queued + 1)) > st.capacity_bytes {
                break;
            }
            st.pending.push_back(StageJob { gen_id, desc: desc.clone(), expert: exp });
            queued += 1;
        }
        if queued > 0 { work_cv.notify_one(); }
        queued
    }

    /// Post-`eval` / `Arc::get_mut` consumption at Layer `l+1`: returns already-repacked host planes
    /// for confirmed `true_miss_experts`, waiting ONLY if an in-flight read is itself a true miss,
    /// and cleanly abandoning any false positives without blocking.
    pub fn fulfill_true_misses(
        &self, phys_layer: u16, true_miss_experts: &[u16],
    ) -> (BTreeMap<u16, StagedExpertPlanes>, usize) {
        let (lock, _, done_cv) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.panicked { return (BTreeMap::new(), 0); }
        let mut fulfilled = BTreeMap::new();
        for &e in true_miss_experts {
            if let Some(entry) = st.completed.remove(&(phys_layer, e)) {
                st.used_bytes = st.used_bytes.saturating_sub(entry.total_bytes);
                fulfilled.insert(e, entry);
            }
        }
        while !st.panicked {
            let Some((act_gen, act_l, act_e)) = st.active else { break };
            if act_gen == st.cancel_gen
                && act_l == phys_layer
                && true_miss_experts.contains(&act_e)
                && !fulfilled.contains_key(&act_e)
            {
                st = done_cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = st.completed.remove(&(phys_layer, act_e)) {
                    st.used_bytes = st.used_bytes.saturating_sub(entry.total_bytes);
                    fulfilled.insert(act_e, entry);
                }
                if st.active.is_some_and(|(g, _, _)| g != act_gen) { break; }
            } else { break; }
        }
        let mut abandoned = st.pending.len();
        st.pending.clear();
        st.cancel_gen = st.cancel_gen.wrapping_add(1);
        let stale: Vec<(u16, u16)> = st.completed.keys().copied().filter(|&(l, _)| l == phys_layer).collect();
        abandoned += stale.len();
        for k in stale {
            if let Some(entry) = st.completed.remove(&k) {
                st.used_bytes = st.used_bytes.saturating_sub(entry.total_bytes);
            }
        }
        (fulfilled, abandoned)
    }

    /// Non-blocking cancel of queued and completed speculative staging (e.g. Decode -> Prefill).
    pub fn abandon_pending(&self) {
        let (lock, _, _) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.cancel_gen = st.cancel_gen.wrapping_add(1);
        st.pending.clear();
        st.completed.clear();
        st.used_bytes = 0;
    }
}

impl Drop for LookaheadStagingPool {
    fn drop(&mut self) {
        let (lock, work_cv, _) = &*self.shared;
        {
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.shutdown = true;
            st.cancel_gen = st.cancel_gen.wrapping_add(1);
            st.pending.clear();
            st.completed.clear();
            st.used_bytes = 0;
            work_cv.notify_all();
        }
        if let Some(h) = self.worker.take() { let _ = h.join(); }
    }
}
