//! Fixed-address pre-allocated [`DecodeArena`] and 2-slot pinned `StepControlBlock` staging
//! for zero-allocation CUDA graph capture and replay (`H1`–`H11`).

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::cuda::ScbTwoSlotState;
use kernels::step_control::{MAX_GRAPH_SLOTS, STEP_CONTROL_MAGIC, StepControlBlock};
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
    /// Total live KV blocks in the paged pool (`0` when unpaged/contiguous KV). When non-zero,
    /// `validate_step_control` enforces `scratch_sink_block < total_kv_blocks` and active lane
    /// `paged_write_block < total_kv_blocks`.
    pub total_kv_blocks: usize,
    pub split_k_max: usize,
    pub dyadic_cap: usize,
    pub lora_scratch_bytes: usize,
}

#[derive(Copy, Clone, Debug)]
struct CheckedArenaExtents {
    token_ids_bytes: usize,
    block_table_bytes: usize,
    kv_ptr_bytes: usize,
    act_bytes: usize,
    logits_bytes: usize,
    split_k_bytes: usize,
    dyadic_scores_bytes: usize,
    dyadic_lse_bytes: usize,
    dyadic_route_bytes: usize,
}

fn checked_bytes(product: Option<usize>) -> Result<usize> {
    product
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or(Error::Allocation { bytes: usize::MAX })
}

impl DecodeArenaConfig {
    fn checked_extents(&self) -> Result<CheckedArenaExtents> {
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
        let b = self.bucket;
        let token_ids_bytes = checked_bytes(b.checked_mul(size_of::<u32>()))?;
        let block_table_bytes = checked_bytes(
            b.checked_mul(self.max_blocks_per_slot.max(1))
                .and_then(|n| n.checked_mul(size_of::<u32>())),
        )?;
        let kv_ptr_bytes = checked_bytes(
            self.num_layers
                .checked_mul(2)
                .map(|n| n.max(1))
                .and_then(|n| n.checked_mul(size_of::<u64>())),
        )?;
        let act_bytes = checked_bytes(
            b.checked_mul(self.hidden_size).and_then(|n| n.checked_mul(size_of::<f32>())),
        )?;
        let logits_bytes = checked_bytes(
            b.checked_mul(self.vocab_size).and_then(|n| n.checked_mul(size_of::<f32>())),
        )?;
        let head_plus_2 = self
            .head_dim
            .max(1)
            .checked_add(2)
            .ok_or(Error::Allocation { bytes: usize::MAX })?;
        let split_k_bytes = checked_bytes(
            b.checked_mul(self.num_kv_heads.max(1))
                .and_then(|n| n.checked_mul(self.split_k_max.max(1)))
                .and_then(|n| n.checked_mul(head_plus_2))
                .and_then(|n| n.checked_mul(size_of::<f32>())),
        )?;
        let dyadic_elems = b
            .checked_mul(self.dyadic_cap.max(1))
            .ok_or(Error::Allocation { bytes: usize::MAX })?;
        let dyadic_scores_bytes = checked_bytes(dyadic_elems.checked_mul(size_of::<f32>()))?;
        let dyadic_lse_bytes = checked_bytes(
            b.checked_mul(self.num_kv_heads.max(1))
                .and_then(|n| n.checked_mul(size_of::<f32>())),
        )?;
        let dyadic_route_bytes = checked_bytes(dyadic_elems.checked_mul(size_of::<u32>()))?;
        if self.lora_scratch_bytes > isize::MAX as usize {
            return Err(Error::Allocation { bytes: self.lora_scratch_bytes });
        }
        Ok(CheckedArenaExtents {
            token_ids_bytes,
            block_table_bytes,
            kv_ptr_bytes,
            act_bytes,
            logits_bytes,
            split_k_bytes,
            dyadic_scores_bytes,
            dyadic_lse_bytes,
            dyadic_route_bytes,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let _ = self.checked_extents()?;
        Ok(())
    }
}

/// Stable 2-slot host staging buffer for `StepControlBlock` wire uploads (`h_scb[0..2]`).
struct HostScbStaging {
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    cuda_bufs: Option<[kernels::metal::cuda::PinnedHostBuf; 2]>,
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    cuda_events: Option<[kernels::metal::cuda::CudaEvent; 2]>,
    host_wire: [[u8; SCB_WIRE_BYTES]; 2],
    state: ScbTwoSlotState,
}

impl HostScbStaging {
    fn new() -> Result<Self> {
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let (cuda_bufs, cuda_events) = {
            let dev = &crate::context()?.device;
            let p0 = dev.alloc_pinned(SCB_WIRE_BYTES)?;
            let p1 = dev.alloc_pinned(SCB_WIRE_BYTES)?;
            let e0 = dev.new_event(true)?;
            let e1 = dev.new_event(true)?;
            (Some([p0, p1]), Some([e0, e1]))
        };
        Ok(Self {
            #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
            cuda_bufs,
            #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
            cuda_events,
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
    #[cfg_attr(all(not(target_os = "macos"), feature = "cuda"), allow(dead_code))]
    device: Device,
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
    /// Pre-allocate all arena buffers outside any capture scope using checked extent arithmetic.
    pub fn new(config: DecodeArenaConfig, device: Device) -> Result<Self> {
        let ext = config.checked_extents()?;
        let d_scb = Arc::new(Storage::alloc(SCB_WIRE_BYTES)?);
        let d_scb_array = Array::from_storage(
            Arc::clone(&d_scb),
            Dtype::U32,
            &[SCB_WIRE_BYTES / 4],
            0,
            device,
        )?;
        let token_ids = Arc::new(Storage::alloc(ext.token_ids_bytes)?);
        let gpu_block_table = Arc::new(Storage::alloc(ext.block_table_bytes)?);
        let gpu_kv_ptr_table = Arc::new(Storage::alloc(ext.kv_ptr_bytes)?);
        let act_a = Arc::new(Storage::alloc(ext.act_bytes)?);
        let act_b = Arc::new(Storage::alloc(ext.act_bytes)?);
        let logits = Arc::new(Storage::alloc(ext.logits_bytes)?);
        let split_k_partials = Arc::new(Storage::alloc(ext.split_k_bytes)?);
        let dyadic_scores = Arc::new(Storage::alloc(ext.dyadic_scores_bytes)?);
        let dyadic_lse = Arc::new(Storage::alloc(ext.dyadic_lse_bytes)?);
        let dyadic_route = Arc::new(Storage::alloc(ext.dyadic_route_bytes)?);
        let lora_scratch = if config.lora_scratch_bytes > 0 {
            Some(Arc::new(Storage::alloc(config.lora_scratch_bytes)?))
        } else {
            None
        };
        let scb_staging = HostScbStaging::new()?;

        let mut arena = Self {
            config,
            device,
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

    /// Visit every arena buffer and every enrolled indirect KV backing so graph capture can enroll
    /// every direct and indirect owner into `GraphRetained` even if the arena is later mutated or
    /// dropped.
    pub fn for_each_retained_storage(&self, mut visit: impl FnMut(&Storage) -> Result<()>) -> Result<()> {
        self.seal_non_recyclable();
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
            visit(s)?;
        }
        if let Some(s) = &self.lora_scratch {
            visit(s)?;
        }
        for kv in &self.retained_kv_targets {
            visit(kv)?;
        }
        Ok(())
    }

    /// Snapshot currently enrolled indirect KV storages for co-retention with a captured exec.
    pub fn retained_kv_targets(&self) -> &[Arc<Storage>] {
        &self.retained_kv_targets
    }

    /// Enroll indirect KV storages referenced through `gpu_kv_ptr_table`, draining/retiring prior
    /// graph executables via `retire_old` strictly BEFORE replacing `retained_kv_targets`.
    pub fn enroll_kv_targets_with_retire(
        &mut self,
        targets: Vec<Arc<Storage>>,
        retire_old: impl FnOnce(),
    ) -> Result<u64> {
        for t in &targets {
            let _ = t.checked_gpu_address()?;
            t.mark_non_recyclable();
        }
        let changed = self.retained_kv_targets.len() != targets.len()
            || self
                .retained_kv_targets
                .iter()
                .zip(&targets)
                .any(|(a, b)| !Arc::ptr_eq(a, b));
        if changed && !self.retained_kv_targets.is_empty() {
            retire_old();
        }
        self.retained_kv_targets = targets;
        self.address_fingerprint = self.compute_address_fingerprint()?;
        Ok(self.address_fingerprint)
    }

    /// Enroll indirect KV storages (use [`Self::enroll_kv_targets_with_retire`] when executables
    /// are live in a cache).
    pub fn enroll_kv_targets(&mut self, targets: Vec<Arc<Storage>>) -> Result<u64> {
        self.enroll_kv_targets_with_retire(targets, || {})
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
    /// `scratch_sink_block` within live `total_kv_blocks` (when paged), and inactive padded lanes
    /// cleared with canonical `slot_flags == 0` targeting `scratch_sink_block`.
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
        let kv_cap = self.config.total_kv_blocks;
        if kv_cap > 0 && (scratch_sink_block as usize) >= kv_cap {
            return Err(Error::InvalidArgument(format!(
                "step control: scratch_sink_block {scratch_sink_block} >= total_kv_blocks {kv_cap}"
            )));
        }
        for (i, slot) in scb.slots.iter().enumerate() {
            if i >= active {
                if slot.slot_flags != 0 {
                    return Err(Error::InvalidArgument(format!(
                        "step control: padded lane {i} must have canonical slot_flags == 0 (got {:#x})",
                        slot.slot_flags
                    )));
                }
                if slot.paged_write_block != scratch_sink_block {
                    return Err(Error::InvalidArgument(format!(
                        "step control: padded lane {i} paged_write_block must target sink {scratch_sink_block}"
                    )));
                }
            } else if kv_cap > 0 && (slot.paged_write_block as usize) >= kv_cap {
                return Err(Error::InvalidArgument(format!(
                    "step control: active lane {i} paged_write_block {} >= total_kv_blocks {kv_cap}",
                    slot.paged_write_block
                )));
            }
        }
        Ok(())
    }

    /// Stage `scb` into the next 2-slot pinned host buffer (`h_scb[0..2]`), waiting on its
    /// `copy_done[i]` event, copying to persistent device `d_scb`, and recording `copy_done[i]`
    /// on the launch queue.
    pub fn stage_step_control(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        {
            let ctx = crate::context()?;
            self.stage_step_control_on_queue(scb, scratch_sink_block, &ctx.queue)
        }
        #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
        {
            self.stage_step_control_with_hooks(scb, scratch_sink_block, |_| Ok(()), |_| Ok(()))
        }
    }

    /// CUDA launch-queue staging: `wait copy_done[i] -> write h_scb[i] -> cuMemcpyHtoDAsync_v2(d_scb)
    /// -> record copy_done[i]` on `queue`, splitting `cuda_bufs` and `cuda_events` borrows cleanly.
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub fn stage_step_control_on_queue(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        queue: &kernels::metal::CommandQueue,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        self.stage_step_control_on_queue_inner(scb, scratch_sink_block, queue, false, false)
    }

    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn stage_step_control_on_queue_inner(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        queue: &kernels::metal::CommandQueue,
        inject_copy_err: bool,
        inject_record_err: bool,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        self.validate_step_control(scb, scratch_sink_block)?;
        let wire = scb.to_bytes();
        let host_wire = &mut self.scb_staging.host_wire;
        let cuda_bufs = self.scb_staging.cuda_bufs.as_mut();
        let cuda_events = self.scb_staging.cuda_events.as_ref();
        let d_scb = &self.d_scb;
        let idx = self.scb_staging.state.submit_step(
            |slot_idx| {
                if let Some(events) = cuda_events {
                    events[slot_idx].synchronize()?;
                }
                Ok(())
            },
            |slot_idx| {
                host_wire[slot_idx] = wire;
                if inject_copy_err {
                    return Err(Error::Internal("injected CUDA H2D copy failure".into()));
                }
                if let Some(bufs) = cuda_bufs {
                    bufs[slot_idx].write(0, &wire)?;
                    d_scb.buffer().copy_from_pinned_async_shared(
                        0,
                        &bufs[slot_idx],
                        0,
                        SCB_WIRE_BYTES,
                        queue,
                    )?;
                }
                Ok(())
            },
            |slot_idx| {
                if inject_record_err {
                    return Err(Error::Internal("injected CUDA event record failure".into()));
                }
                if let Some(events) = cuda_events {
                    events[slot_idx].record(queue)?;
                }
                Ok(())
            },
        )?;
        Ok((idx, wire))
    }

    /// Cross-platform staging path (used on macOS/CPU stub and for deterministic fault-injection
    /// unit tests covering slot reuse, device-byte updates, copy failure, and record failure).
    #[cfg(any(not(all(not(target_os = "macos"), feature = "cuda")), test))]
    pub(crate) fn stage_step_control_with_hooks(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        mut on_wait: impl FnMut(usize) -> Result<()>,
        mut on_record: impl FnMut(usize) -> Result<()>,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        self.stage_step_control_with_full_hooks(scb, scratch_sink_block, &mut on_wait, &mut |_| Ok(()), &mut on_record)
    }

    #[cfg(any(not(all(not(target_os = "macos"), feature = "cuda")), test))]
    pub(crate) fn stage_step_control_with_full_hooks(
        &mut self,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        on_wait: &mut dyn FnMut(usize) -> Result<()>,
        on_copy: &mut dyn FnMut(usize) -> Result<()>,
        on_record: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<(usize, [u8; SCB_WIRE_BYTES])> {
        self.validate_step_control(scb, scratch_sink_block)?;
        let wire = scb.to_bytes();
        let host_wire = &mut self.scb_staging.host_wire;
        let d_scb = &mut self.d_scb;
        let d_scb_array = &mut self.d_scb_array;
        let device = self.device;
        let idx = self.scb_staging.state.submit_step(
            on_wait,
            |slot_idx| {
                host_wire[slot_idx] = wire;
                on_copy(slot_idx)?;
                #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
                {
                    let _ = (d_scb, d_scb_array, device);
                }
                #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
                {
                    // Safe `&mut Storage` staging on both macOS and Linux CPU stub: drop the old
                    // `d_scb_array` handle strictly BEFORE calling `Arc::get_mut(d_scb)` so the
                    // `Arc<Storage>` strong count drops to 1 with zero interior-mutability UB.
                    let placeholder = Array::from_storage(
                        Arc::clone(&self.token_ids),
                        Dtype::U32,
                        &[1],
                        0,
                        device,
                    )?;
                    drop(core::mem::replace(d_scb_array, placeholder));
                    let res = if let Some(st) = Arc::get_mut(d_scb) {
                        st.write(0, &wire)
                    } else {
                        Err(Error::Internal(
                            "decode arena: d_scb unexpectedly aliased during host staging".into(),
                        ))
                    };
                    *d_scb_array = Array::from_storage(
                        Arc::clone(d_scb),
                        Dtype::U32,
                        &[SCB_WIRE_BYTES / 4],
                        0,
                        device,
                    )?;
                    res?;
                }
                Ok(())
            },
            on_record,
        )?;
        Ok((idx, wire))
    }

    /// View persistent ping-pong activation buffer `act_a` as a `[bucket, hidden_size]` `F32` `Array`.
    pub fn act_a_array(&self) -> Result<Array> {
        Array::from_storage(
            Arc::clone(&self.act_a),
            Dtype::F32,
            &[self.config.bucket, self.config.hidden_size],
            0,
            self.device,
        )
    }

    /// Stage `byte_len` bytes from a caller-owned `PinnedHostBuf` into `act_a` asynchronously on
    /// `queue` (zero `Storage` / `Array` allocations).
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    pub fn stage_act_a_from_pinned(
        &self,
        src: &kernels::metal::cuda::PinnedHostBuf,
        byte_len: usize,
        queue: &kernels::metal::CommandQueue,
    ) -> Result<()> {
        self.act_a.buffer().copy_from_pinned_async_shared(0, src, 0, byte_len, queue)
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
#[cfg_attr(not(all(not(target_os = "macos"), feature = "cuda")), allow(dead_code))]
pub(crate) struct ArenaLoraScratchGuard {
    prev: Option<Arc<Storage>>,
}

impl ArenaLoraScratchGuard {
    #[cfg_attr(not(all(not(target_os = "macos"), feature = "cuda")), allow(dead_code))]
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
