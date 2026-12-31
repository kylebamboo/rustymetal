//! Fixed-address pre-allocated [`DecodeArena`] and 2-slot pinned `StepControlBlock` staging
//! for zero-allocation CUDA graph capture and replay (`H1`–`H11`).

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::cuda::ScbTwoSlotState;
use kernels::step_control::{MAX_GRAPH_SLOTS, SLOT_ACTIVE, STEP_CONTROL_MAGIC, StepControlBlock};
use std::cell::RefCell;
use std::sync::Arc;

/// Wire byte length of [`StepControlBlock`] (`1,152 B`, 64-byte aligned).
pub const SCB_WIRE_BYTES: usize = size_of::<StepControlBlock>();

/// Allowed power-of-two slot buckets for static graph capture (`1, 2, 4, 8, 16`).
pub const VALID_BUCKETS: [usize; 5] = [1, 2, 4, 8, 16];

/// Sizing descriptor for a fixed-address [`DecodeArena`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeArenaConfig {
    pub bucket: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_blocks_per_slot: usize,
    pub split_k_max: usize,
    pub dyadic_cap: usize,
    pub lora_scratch_bytes: usize,
}

impl DecodeArenaConfig {
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_GRAPH_SLOTS).contains(&self.bucket) {
            return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
        }
        if !self.bucket.is_power_of_two() {
            return Err(Error::InvalidArgument(format!(
                "decode arena: bucket {} must be a power of two in 1..=16",
                self.bucket
            )));
        }
        if self.hidden_size == 0 || self.vocab_size == 0 || self.num_layers == 0 {
            return Err(Error::InvalidArgument(
                "decode arena: hidden_size, vocab_size, and num_layers must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

/// Stable 2-slot host staging buffer for `StepControlBlock` wire uploads (`h_scb[0..2]`).
struct HostScbStaging {
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    cuda_slots: Option<([kernels::metal::cuda::PinnedHostBuf; 2], [kernels::metal::cuda::CudaEvent; 2])>,
    host_wire: [[u8; SCB_WIRE_BYTES]; 2],
    state: ScbTwoSlotState,
}

impl HostScbStaging {
    fn new() -> Result<Self> {
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let cuda_slots = {
            let dev = &crate::context()?.device;
            let p0 = dev.alloc_pinned(SCB_WIRE_BYTES)?;
            let p1 = dev.alloc_pinned(SCB_WIRE_BYTES)?;
            let e0 = dev.new_event(true)?;
            let e1 = dev.new_event(true)?;
            Some(([p0, p1], [e0, e1]))
        };
        Ok(Self {
            #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
            cuda_slots,
            host_wire: [[0u8; SCB_WIRE_BYTES]; 2],
            state: ScbTwoSlotState::new(),
        })
    }
}

/// Pre-allocated fixed-address decode arena reused across every captured `[B, 1]` replay step.
///
/// All buffers are allocated strictly outside `CAPTURE_NO_ALLOC` and marked non-recyclable once
/// enrolled in a captured graph so `Storage::drop` can never return live graph targets to `POOL`
/// or `PREFILL_SCRATCH`.
pub struct DecodeArena {
    pub config: DecodeArenaConfig,
    /// Persistent device `StepControlBlock` (`1,152 B`, 64-byte aligned) + prebuilt `Array` view.
    pub d_scb: Arc<Storage>,
    pub d_scb_array: Array,
    /// Persistent H1 token IDs (`[bucket]` `U32`).
    pub token_ids: Arc<Storage>,
    /// Fixed-stride paged `GpuBlockTable` (`[bucket, max_blocks_per_slot]` `U32`).
    pub gpu_block_table: Arc<Storage>,
    /// Fixed `GpuKvPtrTable` (`[num_layers * 2]` `U64`) + retained KV buffer owners.
    pub gpu_kv_ptr_table: Arc<Storage>,
    retained_kv_targets: Vec<Arc<Storage>>,
    /// Ping-pong activation buffers (`[bucket, hidden_size]` `F32`).
    pub act_a: Arc<Storage>,
    pub act_b: Arc<Storage>,
    /// Output logits buffer (`[bucket, vocab_size]` `F32`).
    pub logits: Arc<Storage>,
    /// Fixed-geometry Split-K attention partials buffer.
    pub split_k_partials: Arc<Storage>,
    /// Dyadic sparse attention score, LSE, and route scratch buffers.
    pub dyadic_scores: Arc<Storage>,
    pub dyadic_lse: Arc<Storage>,
    pub dyadic_route: Arc<Storage>,
    /// Pre-sized `LoraMoeBank::scratch_bytes(bucket)` scratch buffer.
    pub lora_scratch: Option<Arc<Storage>>,
    scb_staging: HostScbStaging,
    address_fingerprint: u64,
}

impl DecodeArena {
    /// Pre-allocate all arena buffers outside any capture scope.
    pub fn new(config: DecodeArenaConfig, device: Device) -> Result<Self> {
        config.validate()?;
        let b = config.bucket;
        let d_scb = Arc::new(Storage::alloc(SCB_WIRE_BYTES)?);
        let d_scb_array = Array::from_storage(
            Arc::clone(&d_scb),
            Dtype::U32,
            &[SCB_WIRE_BYTES / 4],
            0,
            device,
        )?;
        let token_ids = Arc::new(Storage::alloc(b * size_of::<u32>())?);
        let block_table_elems = b.saturating_mul(config.max_blocks_per_slot.max(1));
        let gpu_block_table = Arc::new(Storage::alloc(block_table_elems * size_of::<u32>())?);
        let kv_ptr_elems = config.num_layers.saturating_mul(2).max(1);
        let gpu_kv_ptr_table = Arc::new(Storage::alloc(kv_ptr_elems * size_of::<u64>())?);

        let act_bytes = b
            .checked_mul(config.hidden_size)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or(Error::Allocation { bytes: usize::MAX })?;
        let act_a = Arc::new(Storage::alloc(act_bytes)?);
        let act_b = Arc::new(Storage::alloc(act_bytes)?);
        let logits_bytes = b
            .checked_mul(config.vocab_size)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or(Error::Allocation { bytes: usize::MAX })?;
        let logits = Arc::new(Storage::alloc(logits_bytes)?);

        let split_k_bytes = b
            .saturating_mul(config.num_kv_heads.max(1))
            .saturating_mul(config.split_k_max.max(1))
            .saturating_mul(config.head_dim.max(1) + 2)
            .saturating_mul(size_of::<f32>());
        let split_k_partials = Arc::new(Storage::alloc(split_k_bytes)?);

        let dyadic_elems = b.saturating_mul(config.dyadic_cap.max(1));
        let dyadic_scores = Arc::new(Storage::alloc(dyadic_elems * size_of::<f32>())?);
        let dyadic_lse = Arc::new(Storage::alloc(b * config.num_kv_heads.max(1) * size_of::<f32>())?);
        let dyadic_route = Arc::new(Storage::alloc(dyadic_elems * size_of::<u32>())?);

        let lora_scratch = if config.lora_scratch_bytes > 0 {
            Some(Arc::new(Storage::alloc(config.lora_scratch_bytes)?))
        } else {
            None
        };
        let scb_staging = HostScbStaging::new()?;

        let mut arena = Self {
            config,
            d_scb,
            d_scb_array,
            token_ids,
            gpu_block_table,
            gpu_kv_ptr_table,
            retained_kv_targets: Vec::new(),
            act_a,
            act_b,
            logits,
            split_k_partials,
            dyadic_scores,
            dyadic_lse,
            dyadic_route,
            lora_scratch,
            scb_staging,
            address_fingerprint: 0,
        };
        arena.address_fingerprint = arena.compute_address_fingerprint()?;
        Ok(arena)
    }

    /// Mark every arena backing (plus retained indirect KV targets) permanently non-recyclable
    /// before capturing a graph that embeds their addresses.
    pub fn seal_non_recyclable(&self) {
        for s in [
            &self.d_scb,
            &self.token_ids,
            &self.gpu_block_table,
            &self.gpu_kv_ptr_table,
            &self.act_a,
            &self.act_b,
            &self.logits,
            &self.split_k_partials,
            &self.dyadic_scores,
            &self.dyadic_lse,
            &self.dyadic_route,
        ] {
            s.mark_non_recyclable();
        }
        if let Some(s) = &self.lora_scratch {
            s.mark_non_recyclable();
        }
        for kv in &self.retained_kv_targets {
            kv.mark_non_recyclable();
        }
    }

    /// Enroll indirect KV storages referenced through `gpu_kv_ptr_table`, verifying each backing
    /// is usable (non-poisoned), latching `non_recyclable`, and updating `address_fingerprint`.
    pub fn enroll_kv_targets(&mut self, targets: Vec<Arc<Storage>>) -> Result<u64> {
        for t in &targets {
            let _ = t.checked_gpu_address()?;
            t.mark_non_recyclable();
        }
        self.retained_kv_targets = targets;
        self.address_fingerprint = self.compute_address_fingerprint()?;
        Ok(self.address_fingerprint)
    }

    /// Stable FNV-1a fingerprint over all arena buffer addresses and retained KV target pointers.
    pub fn address_fingerprint(&self) -> u64 {
        self.address_fingerprint
    }

    pub fn compute_address_fingerprint(&self) -> Result<u64> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for s in [
            &self.d_scb,
            &self.token_ids,
            &self.gpu_block_table,
            &self.gpu_kv_ptr_table,
            &self.act_a,
            &self.act_b,
            &self.logits,
            &self.split_k_partials,
            &self.dyadic_scores,
            &self.dyadic_lse,
            &self.dyadic_route,
        ] {
            let addr = s.checked_gpu_address()?;
            // On CPU stub where gpu_address() == 0, fall back to Arc pointer identity.
            let id = if addr != 0 { addr } else { Arc::as_ptr(s) as u64 };
            mix(id);
            mix(s.byte_len() as u64);
        }
        if let Some(s) = &self.lora_scratch {
            let addr = s.checked_gpu_address()?;
            mix(if addr != 0 { addr } else { Arc::as_ptr(s) as u64 });
            mix(s.byte_len() as u64);
        }
        for kv in &self.retained_kv_targets {
            let addr = kv.checked_gpu_address()?;
            mix(if addr != 0 { addr } else { Arc::as_ptr(kv) as u64 });
            mix(kv.byte_len() as u64);
        }
        Ok(h)
    }

    /// Validate a [`StepControlBlock`] before submission: batch size in `1..=bucket`, magic set,
    /// inactive padded lanes cleared with `slot_flags == 0` and safe `scratch_sink_block`.
    pub fn validate_step_control(&self, scb: &StepControlBlock, scratch_sink_block: u32) -> Result<()> {
        let active = scb.active_slots as usize;
        if !(1..=MAX_GRAPH_SLOTS).contains(&active) {
            return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
        }
        if active > self.config.bucket || scb.bucket_slots as usize != self.config.bucket {
            return Err(Error::InvalidArgument(format!(
                "step control: active_slots={active} / bucket_slots={} incompatible with arena bucket {}",
                scb.bucket_slots, self.config.bucket
            )));
        }
        if scb.magic != STEP_CONTROL_MAGIC {
            return Err(Error::InvalidArgument("step control: invalid magic".into()));
        }
        for (i, slot) in scb.slots.iter().enumerate() {
            if i >= active {
                if (slot.slot_flags & SLOT_ACTIVE) != 0 {
                    return Err(Error::InvalidArgument(format!(
                        "step control: padded lane {i} must not have SLOT_ACTIVE set"
                    )));
                }
                if slot.paged_write_block != scratch_sink_block {
                    return Err(Error::InvalidArgument(format!(
                        "step control: padded lane {i} paged_write_block must target sink {scratch_sink_block}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Stage `scb` into the next 2-slot pinned host buffer (`h_scb[0..2]`), waiting on its
    /// `copy_done[i]` event before overwrite, returning the staged slot index and wire bytes.
    pub fn stage_step_control(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        self.validate_step_control(scb, scratch_sink_block)?;
        let wire = scb.to_bytes();
        let host_wire = &mut self.scb_staging.host_wire;
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let cuda_slots = &mut self.scb_staging.cuda_slots;
        let idx = self.scb_staging.state.submit_step(
            |slot_idx| {
                #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
                if let Some((_, events)) = cuda_slots.as_ref() {
                    events[slot_idx].synchronize()?;
                }
                let _ = slot_idx;
                Ok(())
            },
            |slot_idx| {
                host_wire[slot_idx] = wire;
                #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
                if let Some((bufs, _)) = cuda_slots.as_mut() {
                    bufs[slot_idx].write(0, &wire)?;
                }
                Ok(())
            },
            |_slot_idx| Ok(()),
        )?;
        Ok((idx, wire))
    }

    /// Inspect current 2-slot SCB staging state (for unit tests and diagnostics).
    pub fn scb_two_slot_state(&self) -> ScbTwoSlotState {
        self.scb_staging.state
    }
}

// ---------------------------------------------------------------------------------------
// Thread-local active arena LoRA scratch override (eliminates `Storage::alloc` in `lora_moe.rs`)

thread_local! {
    static ACTIVE_ARENA_LORA_SCRATCH: RefCell<Option<Arc<Storage>>> = const { RefCell::new(None) };
}

/// Look up pre-allocated arena scratch for `eval/lora_moe.rs::encode` when active and large enough.
pub(crate) fn active_lora_scratch(min_bytes: usize) -> Option<Arc<Storage>> {
    ACTIVE_ARENA_LORA_SCRATCH.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|s| s.byte_len() >= min_bytes)
            .cloned()
    })
}

/// RAII guard binding `scratch` as the active thread-local LoRA arena scratch during graph encode.
pub(crate) struct ArenaLoraScratchGuard {
    prev: Option<Arc<Storage>>,
}

impl ArenaLoraScratchGuard {
    #[allow(dead_code)]
    pub(crate) fn enter_opt(scratch: Option<Arc<Storage>>) -> Self {
        let prev = ACTIVE_ARENA_LORA_SCRATCH
            .with(|slot| core::mem::replace(&mut *slot.borrow_mut(), scratch));
        Self { prev }
    }
}

impl Drop for ArenaLoraScratchGuard {
    fn drop(&mut self) {
        ACTIVE_ARENA_LORA_SCRATCH.with(|slot| {
            *slot.borrow_mut() = self.prev.take();
        });
    }
}
