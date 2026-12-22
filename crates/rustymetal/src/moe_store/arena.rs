//! Safe zero-`unsafe` dense per-component slot arenas (`Unpooled` `HostMem::zeroed` + `Arc::get_mut`
//! + `Storage::write`) and power-of-2 token chunker (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1, §6.3).

#![deny(unsafe_code)]

use super::layout::ComponentSpec;
pub use super::loader::carve_and_load_misses_lba;
use super::MoeStoreError;
use crate::alloc::Storage;
use crate::moe::Experts;
use crate::offload::OffloadWeightFormat;
use crate::{Array, Device, GgufWeight, Result};
use kernels::metal::HostMem;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

/// Abstraction over dense `(qs, meta)` per-component slot planes (host test double or Metal).
pub trait SharedComponentPlanes {
    fn total_slots(&self) -> usize;
    fn spec(&self) -> ComponentSpec;
    fn check_exclusive(&mut self) -> core::result::Result<(), MoeStoreError>;
    fn write_slot(&mut self, slot: usize, qs: &[u8], meta: &[u8]) -> core::result::Result<(), MoeStoreError>;
}

/// Host-only plane arena for deterministic unit tests.
pub struct HostSharedComponentPlanes {
    total_slots: usize,
    spec: ComponentSpec,
    qs: Vec<u8>,
    meta: Vec<u8>,
}

impl HostSharedComponentPlanes {
    pub fn new_zeroed(total_slots: usize, spec: ComponentSpec) -> core::result::Result<Self, MoeStoreError> {
        if !spec.validate() {
            return Err(MoeStoreError::InvalidComponentBytes);
        }
        let qs_len = total_slots.checked_mul(spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let meta_len = total_slots.checked_mul(spec.arena_meta_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        Ok(Self { total_slots, spec, qs: vec![0_u8; qs_len], meta: vec![0_u8; meta_len] })
    }

    pub fn planes_ref(&self) -> (&[u8], &[u8]) {
        (&self.qs, &self.meta)
    }
}

impl SharedComponentPlanes for HostSharedComponentPlanes {
    fn total_slots(&self) -> usize { self.total_slots }
    fn spec(&self) -> ComponentSpec { self.spec }
    fn check_exclusive(&mut self) -> core::result::Result<(), MoeStoreError> { Ok(()) }
    fn write_slot(&mut self, slot: usize, qs: &[u8], meta: &[u8]) -> core::result::Result<(), MoeStoreError> {
        if slot >= self.total_slots {
            return Err(MoeStoreError::SlotOutOfBounds { slot, total_slots: self.total_slots });
        }
        let q0 = slot.checked_mul(self.spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let q1 = q0.checked_add(qs.len()).ok_or(MoeStoreError::ArithmeticOverflow)?;
        if q1 > self.qs.len() {
            return Err(MoeStoreError::ArenaBufferTooSmall);
        }
        self.qs[q0..q1].copy_from_slice(qs);
        if self.spec.arena_meta_expert_bytes > 0 {
            let m0 = slot.checked_mul(self.spec.arena_meta_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let m1 = m0.checked_add(meta.len()).ok_or(MoeStoreError::ArithmeticOverflow)?;
            if m1 > self.meta.len() {
                return Err(MoeStoreError::ArenaBufferTooSmall);
            }
            self.meta[m0..m1].copy_from_slice(meta);
        }
        Ok(())
    }
}

/// Safe Metal/CPU `Unpooled` plane arena (`Storage::from_host_mem(HostMem::zeroed(bytes)?)`),
/// mutated exclusively via `Arc::get_mut` + `Storage::write` (zero `unsafe`).
pub struct MetalComponentPlanes {
    total_slots: usize,
    spec: ComponentSpec,
    qs: Arc<Storage>,
    meta: Option<Arc<Storage>>,
    device: Device,
}

impl MetalComponentPlanes {
    pub fn new_zeroed(total_slots: usize, spec: ComponentSpec, device: Device) -> Result<Self> {
        if total_slots == 0 || !spec.validate() {
            return Err(MoeStoreError::InvalidComponentBytes.into());
        }
        let qs_len = total_slots.checked_mul(spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let qs = Arc::new(Storage::from_host_mem(HostMem::zeroed(qs_len)?)?);
        let meta = if spec.arena_meta_expert_bytes > 0 {
            let m_len = total_slots.checked_mul(spec.arena_meta_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            Some(Arc::new(Storage::from_host_mem(HostMem::zeroed(m_len)?)?))
        } else {
            None
        };
        Ok(Self { total_slots, spec, qs, meta, device })
    }

    /// Zero-copy [`Experts`] view over slots `0..active_slots` (offset 0, exact whole-row stride).
    pub fn as_experts_view(&self, active_slots: usize) -> Result<Experts> {
        if active_slots == 0 || active_slots > self.total_slots {
            return Err(MoeStoreError::SlotOutOfBounds { slot: active_slots, total_slots: self.total_slots }.into());
        }
        match self.spec.format {
            OffloadWeightFormat::Dense(dt) => Ok(Experts::Dense {
                w: Array::from_storage(Arc::clone(&self.qs), dt, &[active_slots, self.spec.rows, self.spec.cols], 0, self.device)?,
            }),
            OffloadWeightFormat::Gguf(fmt) => {
                let flat_rows = active_slots.checked_mul(self.spec.rows).ok_or(MoeStoreError::ArithmeticOverflow)?;
                let qs = Array::from_storage(Arc::clone(&self.qs), fmt.qs_dtype(), &[flat_rows, fmt.qs_per_row(self.spec.cols)], 0, self.device)?;
                let meta = match &self.meta {
                    Some(m) => Array::from_storage(Arc::clone(m), fmt.meta_dtype(), &[flat_rows, fmt.meta_per_row(self.spec.cols)], 0, self.device)?,
                    None => qs.clone(),
                };
                Ok(Experts::Gguf { w: GgufWeight::from_planes(fmt, vec![active_slots, self.spec.rows, self.spec.cols], qs, meta) })
            }
            OffloadWeightFormat::F8E4M3 => Err(MoeStoreError::InvalidComponentBytes.into()),
        }
    }
}

impl SharedComponentPlanes for MetalComponentPlanes {
    fn total_slots(&self) -> usize { self.total_slots }
    fn spec(&self) -> ComponentSpec { self.spec }

    fn check_exclusive(&mut self) -> core::result::Result<(), MoeStoreError> {
        if Arc::get_mut(&mut self.qs).is_none() {
            return Err(MoeStoreError::ArenaInUse { strong_count: Arc::strong_count(&self.qs) });
        }
        if let Some(m) = &mut self.meta && Arc::get_mut(m).is_none() {
            return Err(MoeStoreError::ArenaInUse { strong_count: Arc::strong_count(m) });
        }
        Ok(())
    }

    fn write_slot(&mut self, slot: usize, qs: &[u8], meta: &[u8]) -> core::result::Result<(), MoeStoreError> {
        if slot >= self.total_slots {
            return Err(MoeStoreError::SlotOutOfBounds { slot, total_slots: self.total_slots });
        }
        let q_off = slot.checked_mul(self.spec.arena_qs_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let Some(qs_mut) = Arc::get_mut(&mut self.qs) else {
            return Err(MoeStoreError::ArenaInUse { strong_count: Arc::strong_count(&self.qs) });
        };
        qs_mut.write(q_off, qs).map_err(|_| MoeStoreError::ArenaBufferTooSmall)?;
        if self.spec.arena_meta_expert_bytes > 0 {
            let m_off = slot.checked_mul(self.spec.arena_meta_expert_bytes).ok_or(MoeStoreError::ArithmeticOverflow)?;
            let m_arc = self.meta.as_mut().ok_or(MoeStoreError::ArenaBufferTooSmall)?;
            let Some(meta_mut) = Arc::get_mut(m_arc) else {
                return Err(MoeStoreError::ArenaInUse { strong_count: Arc::strong_count(m_arc) });
            };
            meta_mut.write(m_off, meta).map_err(|_| MoeStoreError::ArenaBufferTooSmall)?;
        }
        Ok(())
    }
}

/// Partition `0..token_experts.len()` into contiguous micro-batches whose unique valid experts
/// (`< num_experts`) fit in `pool_slots`. Enforces `pool_slots >= top_k` and `>= 1` token/chunk;
/// non-final chunk lengths are clamped to powers of 2 (`<= 2` `PLAN_CACHE` keys/layer).
pub fn partition_tokens_by_slot_cap(
    token_experts: &[&[u32]],
    num_experts: usize,
    top_k: usize,
    pool_slots: usize,
) -> core::result::Result<Vec<Range<usize>>, MoeStoreError> {
    if top_k == 0 || pool_slots < top_k {
        return Err(MoeStoreError::PoolExhaustedByActiveStep {
            requested_unique: top_k.max(1),
            capacity: pool_slots,
        });
    }
    let total = token_experts.len();
    let mut spans = Vec::new();
    let mut start = 0_usize;
    while start < total {
        let mut seen = BTreeSet::<u32>::new();
        let mut end = start;
        while end < total {
            let mut trial = seen.clone();
            for &e in token_experts[end] {
                if (e as usize) < num_experts {
                    trial.insert(e);
                }
            }
            if trial.len() > pool_slots {
                if end == start {
                    return Err(MoeStoreError::PoolExhaustedByActiveStep {
                        requested_unique: trial.len(),
                        capacity: pool_slots,
                    });
                }
                break;
            }
            seen = trial;
            end += 1;
        }
        let max_len = end - start;
        let chunk_len = if start + max_len < total {
            1_usize << (usize::BITS - 1 - max_len.leading_zeros())
        } else {
            max_len
        };
        spans.push(start..start + chunk_len);
        start += chunk_len;
    }
    Ok(spans)
}
