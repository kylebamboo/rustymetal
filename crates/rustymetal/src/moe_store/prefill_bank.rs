//! Global `Unpooled` prefill bank (`GlobalPrefillBank`), `GpuStreamSync`, and `DirectoryLifecycle`
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::layout::ComponentSpec;
use super::MoeStoreError;
use crate::alloc::Storage;
use crate::moe::Experts;
use crate::offload::{MoeSlotDirectory, OffloadWeightFormat};
use crate::{Array, Device, GgufWeight, Result};
use kernels::metal::HostMem;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuFenceTicket(pub u64);

/// Async GPU submission / wait fence interface (used by deterministic tests and `PrefillStagingRing`).
pub trait GpuStreamSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket;
    fn wait_ticket(&mut self, ticket: GpuFenceTicket) -> Result<()>;
}

/// No-op [`GpuStreamSync`] used when callers synchronize GPU execution synchronously via stack-owned
/// [`crate::eval::EvalTicket::wait`] (zero thread-local state; 100% `Send + Sync`).
#[derive(Default)]
pub struct NoopStreamSync;

impl GpuStreamSync for NoopStreamSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket {
        GpuFenceTicket(0)
    }

    fn wait_ticket(&mut self, _ticket: GpuFenceTicket) -> Result<()> {
        Ok(())
    }
}

pub trait DirectoryLifecycle {
    fn clear_all(&mut self);
    fn seed_prefill_banks(&mut self, bank0: Option<(u16, usize)>, bank1: Option<(u16, usize)>, num_experts: usize);
}

impl DirectoryLifecycle for MoeSlotDirectory {
    fn clear_all(&mut self) {
        MoeSlotDirectory::clear_all(self);
    }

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

    pub fn view_experts(
        &self,
        spec: ComponentSpec,
        num_experts: usize,
        qs_off: usize,
        meta_off: usize,
    ) -> Result<Experts> {
        match spec.format {
            OffloadWeightFormat::Dense(dt) => {
                if !qs_off.is_multiple_of(dt.size()) {
                    return Err(MoeStoreError::SlotOffsetUnaligned {
                        name: "prefill_bank".into(),
                        byte_offset: qs_off,
                    }
                    .into());
                }
                Ok(Experts::Dense {
                    w: Array::from_storage(
                        Arc::clone(&self.storage),
                        dt,
                        &[num_experts, spec.rows, spec.cols],
                        qs_off / dt.size(),
                        self.device,
                    )?,
                })
            }
            OffloadWeightFormat::Gguf(fmt) => {
                let (q_dt, m_dt) = (fmt.qs_dtype(), fmt.meta_dtype());
                if !qs_off.is_multiple_of(4) || (spec.arena_meta_expert_bytes > 0 && !meta_off.is_multiple_of(4)) {
                    return Err(MoeStoreError::SlotOffsetUnaligned {
                        name: "prefill_bank".into(),
                        byte_offset: qs_off,
                    }
                    .into());
                }
                let flat = num_experts.checked_mul(spec.rows).ok_or(MoeStoreError::ArithmeticOverflow)?;
                let qs = Array::from_storage(
                    Arc::clone(&self.storage),
                    q_dt,
                    &[flat, fmt.qs_per_row(spec.cols)],
                    qs_off / q_dt.size(),
                    self.device,
                )?;
                let meta = if spec.arena_meta_expert_bytes > 0 {
                    Array::from_storage(
                        Arc::clone(&self.storage),
                        m_dt,
                        &[flat, fmt.meta_per_row(spec.cols)],
                        meta_off / m_dt.size(),
                        self.device,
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

struct AllPoolDirs<'a>(&'a mut std::collections::BTreeMap<super::layout::ComponentPoolKey, super::decode_exec::PoolEntry>);

impl DirectoryLifecycle for AllPoolDirs<'_> {
    fn clear_all(&mut self) { for p in self.0.values_mut() { p.dir.clear_all(); } }
    fn seed_prefill_banks(&mut self, _b0: Option<(u16, usize)>, _b1: Option<(u16, usize)>, _n: usize) {}
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_prefill_layer_step<F>(
    ring: &mut super::prefill_ring::PrefillStagingRing,
    pools: &mut std::collections::BTreeMap<super::layout::ComponentPoolKey, super::decode_exec::PoolEntry>,
    in_prefill: &mut bool,
    prefill_step: &mut usize,
    desc: &super::layout::PhysicalMoeLayerDesc,
    next_layer: Option<u16>,
    layers: &std::collections::BTreeMap<u16, super::layout::PhysicalMoeLayerDesc>,
    orig_idx: &Array,
    t: usize,
    run_fn: &mut F,
) -> Result<Array>
where
    F: FnMut(&[Experts], &[Array], &Array, std::ops::Range<usize>) -> Result<Array>,
{
    let mut sync = NoopStreamSync;
    let step_res = (|| -> Result<Array> {
        if !*in_prefill {
            ring.enter_prefill(&mut AllPoolDirs(pools), &mut sync, Some(desc.phys_layer), layers)?;
            (*in_prefill, *prefill_step) = (true, 0);
        }
        let mut binding = ring.prepare_step_bank(*prefill_step, desc.phys_layer, layers, &mut AllPoolDirs(pools), &mut sync)?;
        let mut view_num_experts = binding.num_experts;
        if ring.exclude_extent_prefetch()
            && let Some(c0) = desc.components.first()
            && let Some(core_limit) = c0.core_expert_limit()
            && core_limit < binding.num_experts
        {
            let idx_u32 = orig_idx.to_bits()?;
            let mut any_ext_hit = false;
            for seg in &c0.extent_segments {
                let end = seg.expert_start.saturating_add(seg.expert_count);
                let hits = idx_u32
                    .iter()
                    .filter(|&&e| (e as usize) >= seg.expert_start && (e as usize) < end)
                    .count();
                if hits > 0 {
                    any_ext_hit = true;
                    eprintln!(
                        "extent: warning: cold sealed extent 'segment-{}' received {hits} routed tokens at layer {}; demand-loading segment",
                        seg.source_id, desc.phys_layer
                    );
                }
            }
            if any_ext_hit {
                binding.plane_offsets = ring.reload_bank_with_extents(binding.bank_idx, desc)?;
            } else {
                // Zero routed hits on sealed extents: clamp view to Core so unwritten recycle_buf
                // slots beyond `core_limit` are never bound to Metal.
                view_num_experts = core_limit;
            }
        }
        let bank = ring.bank(binding.bank_idx);
        let views: Vec<Experts> = desc.components.iter().zip(&binding.plane_offsets)
            .map(|(c, &(q_off, m_off))| bank.view_experts(c.spec, view_num_experts, q_off, m_off))
            .collect::<Result<_>>()?;
        let out = run_fn(&views, &vec![orig_idx.clone(); desc.components.len()], orig_idx, 0..t)?;
        drop(views);
        let ticket = crate::eval::eval_submit(&[&out])?;
        let pf_res = ring.record_bank_dispatch_and_prefetch_next(binding.bank_idx, GpuFenceTicket(0), next_layer, layers);
        let wait_res = ticket.wait();
        pf_res?;
        wait_res?;
        *prefill_step += 1;
        Ok(out)
    })();
    if let Err(e) = step_res {
        ring.abort_prefill_on_error(&mut AllPoolDirs(pools), &mut sync);
        (*in_prefill, *prefill_step) = (false, 0);
        return Err(e);
    }
    step_res
}
