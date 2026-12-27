//! Single global recycled prefill (`S >= 32`) & Rung 3 (`SequentialLayerDoubleBuffer`) staging
//! ring supporting Opt A (2 global `Unpooled` GPU banks) and Opt B (1 global GPU bank + 1 recycled
//! host bounce) via `eval_submit()` + `EvalTicket::wait()` (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::layout::{PhysicalMoeLayerDesc, PrefillStagingMode};
pub use super::prefill_bank::{
    BankPlaneBinding, DirectoryLifecycle, GlobalPrefillBank, GpuFenceTicket, GpuStreamSync,
    NoopStreamSync,
};
use super::prefill_worker::{
    PrefetchJob, PrefetchShared, compute_layer_plane_offsets, load_layer_into_packed_buf_filtered,
    prefill_worker_loop,
};
use super::MoeStoreError;
use crate::{Device, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArenaPhase { Idle, InPrefill, InDecode }
type LoadedBankMeta = (u16, usize, Vec<(usize, usize)>);

pub struct PrefillStagingRing {
    mode: PrefillStagingMode, banks: Vec<GlobalPrefillBank>, phase: ArenaPhase,
    bank_loaded_layer: [Option<LoadedBankMeta>; 2],
    bank_gpu_reader: [Option<GpuFenceTicket>; 2], last_decode_gpu_ticket: Option<GpuFenceTicket>,
    next_req_id: u64, inflight_prefetch: Option<(u64, u16)>,
    exclude_extents: bool,
    worker_shared: Arc<(Mutex<PrefetchShared>, Condvar, Condvar)>, worker_handle: Option<JoinHandle<()>>,
}

impl PrefillStagingRing {
    pub fn new(mode: PrefillStagingMode, device: Device) -> Result<Self> {
        let bank_bytes = match mode {
            PrefillStagingMode::OptATwoGpuBanks { bank_bytes }
            | PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } => {
                usize::try_from(bank_bytes).map_err(|_| MoeStoreError::ArithmeticOverflow)?
            }
        };
        let n_banks = if matches!(mode, PrefillStagingMode::OptATwoGpuBanks { .. }) { 2 } else { 1 };
        let banks = (0..n_banks).map(|_| GlobalPrefillBank::new_zeroed(bank_bytes, device)).collect::<Result<Vec<_>>>()?;
        let shared = Arc::new((
            Mutex::new(PrefetchShared {
                shutdown: false, panicked: false, pending: None, active_req_id: None,
                completed: None, recycle_buf: Some(vec![0_u8; bank_bytes.max(256)]),
            }),
            Condvar::new(), Condvar::new(),
        ));
        let cl = Arc::clone(&shared);
        let handle = thread::spawn(move || prefill_worker_loop(cl));
        Ok(Self {
            mode, banks, phase: ArenaPhase::Idle, bank_loaded_layer: [None, None], bank_gpu_reader: [None, None],
            last_decode_gpu_ticket: None, next_req_id: 0, inflight_prefetch: None, exclude_extents: false, worker_shared: shared, worker_handle: Some(handle),
        })
    }

    pub const fn mode(&self) -> PrefillStagingMode { self.mode }
    pub fn set_exclude_extent_prefetch(&mut self, exclude: bool) {
        if self.exclude_extents != exclude {
            self.drain_worker_and_recycle();
            self.bank_loaded_layer = [None, None];
            self.exclude_extents = exclude;
        }
    }
    pub fn exclude_extent_prefetch(&self) -> bool { self.exclude_extents }
    pub fn bank(&self, bank_idx: usize) -> &GlobalPrefillBank { &self.banks[bank_idx % self.banks.len()] }

    /// Demand-load a layer's full `[Core | extent_segments]` into `bank` on an unexpected hit
    /// to a cold sealed extent during extent training (`approved-spec.md` §8.1 & §8.4).
    pub(super) fn reload_bank_with_extents(
        &mut self,
        bank: usize,
        desc: &PhysicalMoeLayerDesc,
    ) -> Result<Vec<(usize, usize)>> {
        let offs = self.load_sync_into_bank_filtered(bank, desc, false)?;
        self.bank_loaded_layer[bank] = Some((desc.phys_layer, desc.num_experts, offs.clone()));
        Ok(offs)
    }

    pub fn enter_prefill<D: DirectoryLifecycle, S: GpuStreamSync>(
        &mut self, dir: &mut D, sync: &mut S, first_layer: Option<u16>, layers: &BTreeMap<u16, PhysicalMoeLayerDesc>,
    ) -> Result<()> {
        self.drain_worker_and_recycle();
        if let Some(t) = self.last_decode_gpu_ticket.take() { sync.wait_ticket(t)?; }
        if self.phase == ArenaPhase::InDecode { self.bank_loaded_layer = [None, None]; }
        dir.clear_all();
        self.phase = ArenaPhase::InPrefill;
        if let Some(l0) = first_layer && self.find_resident_bank(l0).is_none() {
            self.prefetch_layer_async(l0, layers)?;
        }
        Ok(())
    }

    pub fn prepare_step_bank<D: DirectoryLifecycle, S: GpuStreamSync>(
        &mut self, step_idx: usize, phys_layer: u16, layers: &BTreeMap<u16, PhysicalMoeLayerDesc>, dir: &mut D, sync: &mut S,
    ) -> Result<BankPlaneBinding> {
        if self.phase != ArenaPhase::InPrefill { self.enter_prefill(dir, sync, None, layers)?; }
        if let Some(hit) = self.find_resident_bank(phys_layer) {
            let Some((_, n, ref offs)) = self.bank_loaded_layer[hit] else { return Err(MoeStoreError::ComponentCountMismatch.into()); };
            return Ok(BankPlaneBinding { bank_idx: hit, phys_layer, num_experts: n, plane_offsets: offs.clone() });
        }
        let bank = if self.banks.len() == 2 { step_idx & 1 } else { 0 };
        if let Some(prev) = self.bank_gpu_reader[bank].take() { sync.wait_ticket(prev)?; }
        self.bank_loaded_layer[bank] = None;
        let desc = layers.get(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        let res = if self.inflight_prefetch.map(|(_, l)| l) == Some(phys_layer) {
            self.consume_prefetched_into_bank(bank)
        } else {
            self.drain_worker_and_recycle();
            self.load_sync_into_bank(bank, desc)
        };
        let plane_offsets = match res {
            Ok(offs) => offs,
            Err(e) => { self.abort_prefill_on_error(dir, sync); return Err(e.into()); }
        };
        self.bank_loaded_layer[bank] = Some((phys_layer, desc.num_experts, plane_offsets.clone()));
        Ok(BankPlaneBinding { bank_idx: bank, phys_layer, num_experts: desc.num_experts, plane_offsets })
    }

    pub fn record_bank_dispatch_and_prefetch_next(
        &mut self, bound_bank: usize, ticket: GpuFenceTicket, next_phys_layer: Option<u16>,
        layers: &BTreeMap<u16, PhysicalMoeLayerDesc>,
    ) -> Result<()> {
        self.bank_gpu_reader[bound_bank % self.banks.len()] = Some(ticket);
        if let Some(next_l) = next_phys_layer
            && self.find_resident_bank(next_l).is_none()
            && self.inflight_prefetch.map(|(_, l)| l) != Some(next_l)
        {
            self.prefetch_layer_async(next_l, layers)?;
        }
        Ok(())
    }

    pub fn finish_prefill_into_decode<D: DirectoryLifecycle, S: GpuStreamSync>(&mut self, dir: &mut D, sync: &mut S) -> Result<()> {
        self.drain_worker_and_recycle();
        for slot in &mut self.bank_gpu_reader {
            if let Some(t) = slot.take() { sync.wait_ticket(t)?; }
        }
        let b0 = self.bank_loaded_layer[0].as_ref().map(|(l, n, _)| (*l, *n));
        let b1 = self.bank_loaded_layer[1].as_ref().filter(|(l1, _, _)| Some(*l1) != b0.map(|x| x.0)).map(|(l, n, _)| (*l, *n));
        let n_exp = b0.or(b1).map_or(0, |x| x.1);
        dir.seed_prefill_banks(b0.map(|(l, _)| (l, 0)), b1.map(|(l, _)| (l, n_exp)), n_exp);
        self.phase = ArenaPhase::InDecode;
        Ok(())
    }

    pub fn abort_prefill_on_error<D: DirectoryLifecycle, S: GpuStreamSync>(&mut self, dir: &mut D, sync: &mut S) {
        self.drain_worker_and_recycle();
        for slot in &mut self.bank_gpu_reader {
            if let Some(t) = slot.take() { let _ = sync.wait_ticket(t); }
        }
        self.bank_loaded_layer = [None, None];
        dir.clear_all();
        self.phase = ArenaPhase::Idle;
    }

    fn find_resident_bank(&self, phys_layer: u16) -> Option<usize> { (0..self.banks.len()).find(|&b| self.bank_loaded_layer[b].as_ref().is_some_and(|(l, _, _)| *l == phys_layer)) }

    fn prefetch_layer_async(&mut self, phys_layer: u16, layers: &BTreeMap<u16, PhysicalMoeLayerDesc>) -> Result<()> {
        self.drain_worker_and_recycle();
        let desc = layers.get(&phys_layer).ok_or(MoeStoreError::UnknownLayer { layer: phys_layer })?;
        self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
        let req_id = self.next_req_id;
        let (lock, work_cv, _) = &*self.worker_shared;
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.panicked { return Err(MoeStoreError::WorkerPanicked.into()); }
        st.pending = Some(PrefetchJob {
            req_id, phys_layer, num_experts: desc.num_experts,
            components: desc.components.clone(), exclude_extents: self.exclude_extents,
        });
        self.inflight_prefetch = Some((req_id, phys_layer));
        work_cv.notify_one();
        Ok(())
    }

    fn consume_prefetched_into_bank(&mut self, bank: usize) -> core::result::Result<Vec<(usize, usize)>, MoeStoreError> {
        let Some((want_id, _)) = self.inflight_prefetch.take() else { return Err(MoeStoreError::ComponentCountMismatch) };
        let (lock, _, done_cv) = &*self.worker_shared;
        let outcome = {
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            while !st.panicked && (st.pending.is_some() || st.active_req_id.is_some()) {
                st = done_cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if st.panicked { return Err(MoeStoreError::WorkerPanicked); }
            st.completed.take()
        };
        let Some((done_id, _, res)) = outcome else { return Err(MoeStoreError::ComponentCountMismatch) };
        let staged = res?;
        let copy_res = if done_id == want_id {
            self.banks[bank].write_packed(&staged.bytes[..staged.used_len]).map(|()| staged.plane_offsets)
        } else { Err(MoeStoreError::ComponentCountMismatch) };
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).recycle_buf = Some(staged.bytes);
        copy_res
    }

    fn load_sync_into_bank(&mut self, bank: usize, desc: &PhysicalMoeLayerDesc) -> core::result::Result<Vec<(usize, usize)>, MoeStoreError> {
        self.load_sync_into_bank_filtered(bank, desc, self.exclude_extents)
    }

    fn load_sync_into_bank_filtered(
        &mut self,
        bank: usize,
        desc: &PhysicalMoeLayerDesc,
        exclude_extents: bool,
    ) -> core::result::Result<Vec<(usize, usize)>, MoeStoreError> {
        let (plane_offsets, used_len) = compute_layer_plane_offsets(desc)?;
        let (lock, _, _) = &*self.worker_shared;
        let mut buf = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .recycle_buf.take().unwrap_or_else(|| vec![0_u8; used_len]);
        if buf.len() < used_len { buf.resize(used_len, 0); }
        let mut raw_scratch = Vec::new();
        let res = load_layer_into_packed_buf_filtered(
            desc.phys_layer, desc.num_experts, &desc.components, &plane_offsets, &mut buf[..used_len],
            &mut raw_scratch, exclude_extents,
        )
            .and_then(|()| self.banks[bank].write_packed(&buf[..used_len]));
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).recycle_buf = Some(buf);
        res.map(|()| plane_offsets)
    }

    fn drain_worker_and_recycle(&mut self) {
        self.inflight_prefetch = None;
        let (lock, _, done_cv) = &*self.worker_shared;
        let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.pending = None;
        while !st.panicked && st.active_req_id.is_some() { st = done_cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner); }
        if let Some((_, _, Ok(staged))) = st.completed.take() { st.recycle_buf = Some(staged.bytes); }
    }
}

impl Drop for PrefillStagingRing {
    fn drop(&mut self) {
        let (lock, work_cv, _) = &*self.worker_shared;
        {
            let mut st = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.shutdown = true;
            st.pending = None;
            work_cv.notify_all();
        }
        if let Some(h) = self.worker_handle.take() { let _ = h.join(); }
    }
}
