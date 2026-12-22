//! Global `Unpooled` prefill bank (`GlobalPrefillBank`), `eval_submit` + `EvalTicket::wait()`
//! synchronization (`EvalSubmitSync`), and `DirectoryLifecycle` (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::layout::ComponentSpec;
use super::MoeStoreError;
use crate::alloc::Storage;
use crate::eval::{EvalTicket, eval_submit};
use crate::moe::Experts;
use crate::offload::{MoeSlotDirectory, OffloadWeightFormat};
use crate::{Array, Device, GgufWeight, Result};
use kernels::metal::HostMem;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_TICKET_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LOCAL_TICKETS: RefCell<BTreeMap<u64, EvalTicket>> = const { RefCell::new(BTreeMap::new()) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuFenceTicket(pub u64);

/// Async GPU submission / wait fence (backed by `eval_submit` + `EvalTicket::wait`, never a 2nd queue).
pub trait GpuStreamSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket;
    fn wait_ticket(&mut self, ticket: GpuFenceTicket) -> Result<()>;
}

/// Real Metal / CPU fence wrapper over existing `eval_submit()` + `EvalTicket::wait()` (`Send + Sync`).
#[derive(Default)]
pub struct EvalSubmitSync {
    pending: Vec<u64>,
}

impl EvalSubmitSync {
    pub fn submit_roots(&mut self, roots: &[&Array]) -> Result<GpuFenceTicket> {
        let ticket = eval_submit(roots)?;
        let id = NEXT_TICKET_ID.fetch_add(1, Ordering::Relaxed).max(1);
        LOCAL_TICKETS.with(|m| { m.borrow_mut().insert(id, ticket); });
        self.pending.push(id);
        Ok(GpuFenceTicket(id))
    }

    pub fn wait_all(&mut self) -> Result<()> {
        let ids = std::mem::take(&mut self.pending);
        for id in ids {
            if let Some(t) = LOCAL_TICKETS.with(|m| m.borrow_mut().remove(&id)) {
                t.wait()?;
            }
        }
        Ok(())
    }
}

impl Drop for EvalSubmitSync {
    fn drop(&mut self) {
        let _ = self.wait_all();
    }
}

impl GpuStreamSync for EvalSubmitSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket {
        GpuFenceTicket(NEXT_TICKET_ID.fetch_add(1, Ordering::Relaxed).max(1))
    }

    fn wait_ticket(&mut self, ticket: GpuFenceTicket) -> Result<()> {
        self.pending.retain(|&id| id != ticket.0);
        if let Some(t) = LOCAL_TICKETS.with(|m| m.borrow_mut().remove(&ticket.0)) {
            t.wait()?;
        }
        Ok(())
    }
}

pub trait DirectoryLifecycle {
    fn clear_all(&mut self);
    fn seed_prefill_banks(&mut self, bank0: Option<(u16, usize)>, bank1: Option<(u16, usize)>, num_experts: usize);
}

impl DirectoryLifecycle for MoeSlotDirectory {
    fn clear_all(&mut self) { MoeSlotDirectory::clear_all(self); }
    fn seed_prefill_banks(&mut self, b0: Option<(u16, usize)>, b1: Option<(u16, usize)>, n: usize) {
        MoeSlotDirectory::seed_prefill_banks(self, b0, b1, n);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankPlaneBinding {
    pub bank_idx: usize,
    pub phys_layer: u16,
    pub num_experts: usize,
    pub plane_offsets: Vec<(usize, usize)>,
}

/// One global `Unpooled` `Arc<Storage>` bank (`16 KiB`-aligned base offset 0; 256B-aligned planes).
pub struct GlobalPrefillBank {
    storage: Arc<Storage>,
    capacity_bytes: usize,
    device: Device,
}

impl GlobalPrefillBank {
    pub fn new_zeroed(bytes: usize, device: Device) -> Result<Self> {
        let cap = bytes.max(256);
        let storage = Arc::new(Storage::from_host_mem(HostMem::zeroed(cap)?)?);
        Ok(Self { storage, capacity_bytes: cap, device })
    }

    pub fn write_packed(&mut self, src: &[u8]) -> core::result::Result<(), MoeStoreError> {
        if src.len() > self.capacity_bytes {
            return Err(MoeStoreError::ArenaBufferTooSmall);
        }
        let Some(st) = Arc::get_mut(&mut self.storage) else {
            return Err(MoeStoreError::ArenaInUse { strong_count: Arc::strong_count(&self.storage) });
        };
        st.write(0, src).map_err(|_| MoeStoreError::ArenaBufferTooSmall)
    }

    pub fn view_experts(&self, spec: ComponentSpec, num_experts: usize, qs_off: usize, meta_off: usize) -> Result<Experts> {
        match spec.format {
            OffloadWeightFormat::Dense(dt) => {
                if !qs_off.is_multiple_of(dt.size()) {
                    return Err(MoeStoreError::SlotOffsetUnaligned { name: "prefill_bank".into(), byte_offset: qs_off }.into());
                }
                Ok(Experts::Dense {
                    w: Array::from_storage(
                        Arc::clone(&self.storage), dt, &[num_experts, spec.rows, spec.cols], qs_off / dt.size(), self.device,
                    )?,
                })
            }
            OffloadWeightFormat::Gguf(fmt) => {
                let (q_dt, m_dt) = (fmt.qs_dtype(), fmt.meta_dtype());
                if !qs_off.is_multiple_of(4) || (spec.arena_meta_expert_bytes > 0 && !meta_off.is_multiple_of(4)) {
                    return Err(MoeStoreError::SlotOffsetUnaligned { name: "prefill_bank".into(), byte_offset: qs_off }.into());
                }
                let flat = num_experts.checked_mul(spec.rows).ok_or(MoeStoreError::ArithmeticOverflow)?;
                let qs = Array::from_storage(
                    Arc::clone(&self.storage), q_dt, &[flat, fmt.qs_per_row(spec.cols)], qs_off / q_dt.size(), self.device,
                )?;
                let meta = if spec.arena_meta_expert_bytes > 0 {
                    Array::from_storage(
                        Arc::clone(&self.storage), m_dt, &[flat, fmt.meta_per_row(spec.cols)], meta_off / m_dt.size(), self.device,
                    )?
                } else {
                    qs.clone()
                };
                Ok(Experts::Gguf { w: GgufWeight::from_planes(fmt, vec![num_experts, spec.rows, spec.cols], qs, meta) })
            }
            OffloadWeightFormat::F8E4M3 => Err(MoeStoreError::InvalidComponentBytes.into()),
        }
    }
}
