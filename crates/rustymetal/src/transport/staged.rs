//! Path 3 weight transport: bounded `64–256 MiB` triple-buffered registered-slab host ring
//! bound into `metal::sys::scatter` (`IoUring` + `PreadFallback(RegisteredSlabSet)`), scoped
//! completed-batch views, bounded `PinnedBatchGuard` compatibility adapter, and opt-in `cuFile` GDS.

use super::backends::{
    TransportCounters, repack_into_storage, validate_dst_range, validate_shard_range,
};
pub(super) use super::ring::{CompatBudgetGuard, CompletedBatchView, PinnedRing, RingSlotLease};
pub use super::ring::MAX_COMPAT_BATCH_BUDGET_BYTES;
use super::{
    BatchReadOp, DIRECT_IO_BLOCK_ALIGN, FutureTensor, OsWeightShard, PinnedBatchGuard, RING_SLOTS,
    StagingTransform, TargetDevice, TensorByteSpan, TransferTicket, TransportCapabilities,
    TransportMetricsSnapshot, TransportTier, WeightShard, WeightTransport, default_ring_bytes_for,
    outward_align_direct_window, validate_ring_budget, validate_world_topology,
};
use crate::alloc::Storage;
use crate::{Error, Result};
use kernels::metal::cuda::gds::GdsController;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Path 3 transport: bounded `64–256 MiB` triple-buffered registered-slab host ring with outward
/// `4 KiB` EOF-safe alignment, `metal::sys::scatter` binding, and opt-in `cuFile` GDS.
pub struct StagedPinnedRingTransport {
    caps: TransportCapabilities,
    tier: TransportTier,
    pub(super) ring: Arc<PinnedRing>,
    counters: Arc<TransportCounters>,
    allow_gds: bool,
    gds: GdsController,
}

impl StagedPinnedRingTransport {
    /// Construct a `StagedPinnedRingTransport`, validating `ring_bytes` in `[64 MiB, 256 MiB]`.
    pub fn new(
        caps: TransportCapabilities,
        ring_bytes: Option<usize>,
        allow_gds: bool,
    ) -> Result<Self> {
        validate_world_topology(caps.local_world_size, false)?;
        let (effective, slab_bytes) = match ring_bytes {
            Some(req) => validate_ring_budget(req, &caps)?,
            None => default_ring_bytes_for(&caps)?,
        };
        Self::from_validated_slab(caps, effective, slab_bytes, allow_gds)
    }

    /// Test-only constructor permitting a sub-64 MiB ring for fast multi-chunk & backpressure tests.
    #[cfg(test)]
    pub(super) fn new_for_test_small_ring(
        caps: TransportCapabilities,
        slab_bytes: usize,
    ) -> Result<Self> {
        validate_world_topology(caps.local_world_size, false)?;
        let slab = slab_bytes.max(super::RING_SLAB_ALIGN).next_multiple_of(super::RING_SLAB_ALIGN);
        Self::from_validated_slab(caps, slab * RING_SLOTS, slab, false)
    }

    fn from_validated_slab(
        caps: TransportCapabilities,
        ring_bytes: usize,
        slab_bytes: usize,
        allow_gds: bool,
    ) -> Result<Self> {
        let counters = Arc::new(TransportCounters::default());
        let (ring, io_uring_active) =
            PinnedRing::new(slab_bytes, Arc::clone(&counters), caps.io_uring_available)?;
        let tier = TransportTier::StagedPinnedRing {
            ring_bytes,
            slots: RING_SLOTS,
            io_uring_active,
            gds_active: allow_gds && caps.cufile_gds_available,
        };
        Ok(Self { caps, tier, ring, counters, allow_gds, gds: GdsController::new() })
    }

    /// Access the transport-scoped GPUDirect Storage warning-once / disable latch controller.
    pub fn gds_controller(&self) -> &GdsController {
        &self.gds
    }

    /// Acquire the next ring slab for a pipelined transfer without hold-and-wait deadlock:
    /// drains oldest in-flight work if `in_flight.len() >= max_depth`, then uses non-blocking
    /// [`PinnedRing::try_acquire`] while `!in_flight.is_empty()` (draining oldest on contention)
    /// and blocks in [`PinnedRing::acquire`] ONLY once `in_flight` is empty.
    #[cfg_attr(not(any(test, all(not(target_os = "macos"), feature = "cuda"))), allow(dead_code))]
    pub(super) fn acquire_pipelined_slot<T>(
        &self,
        in_flight: &mut std::collections::VecDeque<T>,
        max_depth: usize,
        mut drain_one: impl FnMut(T) -> Result<()>,
    ) -> Result<RingSlotLease> {
        while in_flight.len() >= max_depth
            && let Some(oldest) = in_flight.pop_front()
        {
            drain_one(oldest)?;
        }
        loop {
            if in_flight.is_empty() {
                return self.ring.acquire();
            }
            match self.ring.try_acquire()? {
                Some(lease) => return Ok(lease),
                None => {
                    if let Some(oldest) = in_flight.pop_front() {
                        drain_one(oldest)?;
                    }
                }
            }
        }
    }

    fn stream_verbatim_chunked(
        &self,
        dst: &mut Storage,
        dst_off: usize,
        shard: &dyn WeightShard,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<()> {
        kernels::metal::check_capture_no_alloc()?;
        let file_len = validate_shard_range(shard, file_offset, byte_len)?;
        validate_dst_range(dst, dst_off, byte_len)?;
        if byte_len == 0 {
            return Ok(());
        }
        let _ = dst.checked_gpu_address()?;

        // Opt-in Linux CUDA GPUDirect Storage fast path for 4 KiB-aligned verbatim single-plane
        // loads; any error/short read permanently disables GDS (warning once) and replays the
        // full range through `StagedPinnedRing` below.
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        if self.allow_gds
            && let Some(file_arc) = shard.file_arc()
        {
            use kernels::metal::cuda::gds::GdsAttemptOutcome;
            let buf = dst.buffer_mut()?;
            match buf.try_gds_read_verbatim(
                dst_off,
                file_arc,
                file_offset,
                byte_len,
                &self.gds,
                true,
            )? {
                GdsAttemptOutcome::Completed { bytes } => {
                    self.counters.gds_bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
                    return Ok(());
                }
                GdsAttemptOutcome::IneligibleOrDisabled | GdsAttemptOutcome::FailedFallback { .. } => {}
            }
        }
        let _ = self.allow_gds;

        let slab_cap = self.ring.slab_bytes;
        let max_aligned_window = slab_cap & !(DIRECT_IO_BLOCK_ALIGN - 1);
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let mut in_flight: std::collections::VecDeque<(
            kernels::metal::cuda::RegisteredSlabTransfer,
            RingSlotLease,
        )> = std::collections::VecDeque::with_capacity(RING_SLOTS.saturating_sub(1));

        let loop_res: Result<()> = (|| {
            let mut done = 0usize;
            while done < byte_len {
                let cur_off = file_offset + done as u64;
                let head_pad = (cur_off & (DIRECT_IO_BLOCK_ALIGN as u64 - 1)) as usize;
                let max_payload = max_aligned_window.saturating_sub(head_pad);
                if max_payload == 0 {
                    return Err(Error::InvalidArgument(
                        "weight_transport: slab too small for outward 4 KiB alignment".into(),
                    ));
                }
                let chunk = (byte_len - done).min(max_payload);
                let win = outward_align_direct_window(cur_off, chunk, file_len, DIRECT_IO_BLOCK_ALIGN)?;
                if win.direct_read_len > self.ring.slab_bytes {
                    return Err(Error::ResourceExhausted(format!(
                        "weight_transport: aligned direct read {} exceeds slab capacity {}",
                        win.direct_read_len, self.ring.slab_bytes
                    )));
                }
                // Pipeline up to `RING_SLOTS - 1` (2) async H2D transfers without hold-and-wait
                // deadlock: never block in `acquire()` while this caller holds any `in_flight` slab.
                #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
                let mut lease = self.acquire_pipelined_slot(
                    &mut in_flight,
                    RING_SLOTS.saturating_sub(1),
                    |(transfer, old_lease)| Self::drain_one_cuda_transfer(dst, transfer, old_lease),
                )?;
                #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
                let mut lease = self.ring.acquire()?;
                lease.read_exact_window_into_slab(
                    shard,
                    win.aligned_offset,
                    win.direct_read_len,
                    win.valid_bytes,
                )?;
                self.counters.nvme_bytes_read.fetch_add(win.valid_bytes as u64, Ordering::Relaxed);

                #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
                if let Some(transfer) =
                    self.try_enqueue_cuda_slab_copy(dst, dst_off + done, &mut lease, win.head_pad, chunk)?
                {
                    self.counters.h2d_bytes_copied.fetch_add(chunk as u64, Ordering::Relaxed);
                    in_flight.push_back((transfer, lease));
                    done += chunk;
                    continue;
                }

                lease.with_bytes(win.head_pad..win.head_pad + chunk, |bytes| {
                    dst.write(dst_off + done, bytes)
                })??;
                self.counters.h2d_bytes_copied.fetch_add(chunk as u64, Ordering::Relaxed);
                drop(lease);
                done += chunk;
            }
            Ok(())
        })();

        // Safety invariant: drain EVERY remaining in-flight async H2D transfer at loop exit AND on
        // any early error path so no async DMA remains live against `dst` or leaks a ring slab.
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let drain_res = Self::drain_all_cuda_transfers(dst, &mut in_flight);
        #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
        let drain_res: Result<()> = Ok(());

        loop_res?;
        drain_res
    }

    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    fn drain_one_cuda_transfer(
        dst: &mut Storage,
        transfer: kernels::metal::cuda::RegisteredSlabTransfer,
        mut lease: RingSlotLease,
    ) -> Result<()> {
        match transfer.wait() {
            Ok(()) => lease.restore_after_dma_drain(),
            Err(e) => {
                if lease.is_handle_quarantined() {
                    dst.mark_poisoned();
                    lease.quarantine();
                } else {
                    let _ = lease.restore_after_dma_drain();
                }
                Err(e)
            }
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    fn drain_all_cuda_transfers(
        dst: &mut Storage,
        in_flight: &mut std::collections::VecDeque<(
            kernels::metal::cuda::RegisteredSlabTransfer,
            RingSlotLease,
        )>,
    ) -> Result<()> {
        let mut first_err: Option<Error> = None;
        while let Some((transfer, lease)) = in_flight.pop_front() {
            if let Err(e) = Self::drain_one_cuda_transfer(dst, transfer, lease)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    fn try_enqueue_cuda_slab_copy(
        &self,
        dst: &mut Storage,
        dst_off: usize,
        lease: &mut RingSlotLease,
        src_off: usize,
        chunk: usize,
    ) -> Result<Option<kernels::metal::cuda::RegisteredSlabTransfer>> {
        let Ok(ctx) = crate::context() else {
            return Ok(None);
        };
        // Validate mutable destination BEFORE taking `SlabDmaLease` so read-only / invalid
        // destinations never leak or quarantine a pinned slab prior to DMA submission.
        let buf = dst.buffer_mut()?;
        let consumer = lease.take_consumer_lease()?;
        let dma = consumer.into_dma_lease();
        match buf.copy_from_registered_slab_async(dst_off, dma, src_off, chunk, &ctx.queue) {
            Ok(transfer) => Ok(Some(transfer)),
            Err(e) => {
                if lease.is_handle_quarantined() {
                    dst.mark_poisoned();
                    lease.quarantine();
                } else {
                    let _ = lease.restore_after_dma_drain();
                }
                Err(e)
            }
        }
    }

    /// Execute an LBA-sorted scatter batch directly into leased registered slabs and return a
    /// scoped zero-copy [`CompletedBatchView`] without materializing owned `Vec<u8>`s.
    pub(crate) fn read_batch_view(&self, ops: &[BatchReadOp<'_>]) -> Result<CompletedBatchView> {
        let (plan, slabs_needed, _total_payload) = self.plan_batch_admission(ops)?;
        let mut leases = self.ring.try_acquire_n(slabs_needed)?;
        let mut spans: Vec<Option<(usize, Range<usize>)>> = vec![None; ops.len()];
        for item in plan {
            let op = &ops[item.req_idx];
            if op.byte_len == 0 {
                continue;
            }
            let lease = &mut leases[item.lease_idx];
            let sub_lease = lease
                .lease
                .as_mut()
                .ok_or_else(|| Error::Internal("RingSlotLease missing inner lease".into()))?;
            let dst_off = item.slab_offset;
            let len = op.byte_len;
            if let Some(file) = op.shard.file() {
                let mut done = 0usize;
                while done < len {
                    let off = op.file_offset + done as u64;
                    let n = sub_lease
                        .read_from_file_at(dst_off + done, len - done, file, off)
                        .map_err(|e| Error::Io(format!("{}: {e}", op.shard.path().display())))?;
                    if n == 0 {
                        return Err(Error::Io(format!(
                            "weight_transport: short read at offset {off} (got {done} of {len} bytes)"
                        )));
                    }
                    done += n;
                }
            } else {
                sub_lease
                    .with_exclusive_bytes_mut(dst_off..dst_off + len, |dst| {
                        op.shard.read_exact_at(op.file_offset, dst)
                    })
                    .map_err(|e| Error::Io(e.to_string()))??;
            }
            self.counters.nvme_bytes_read.fetch_add(len as u64, Ordering::Relaxed);
            spans[item.req_idx] = Some((item.lease_idx, dst_off..dst_off + len));
        }
        Ok(CompletedBatchView { leases, spans })
    }

    fn plan_batch_admission(&self, ops: &[BatchReadOp<'_>]) -> Result<(Vec<PackedBatchItem>, usize, usize)> {
        let mut total_payload = 0usize;
        for op in ops {
            validate_shard_range(op.shard, op.file_offset, op.byte_len)?;
            total_payload = total_payload.checked_add(op.byte_len).ok_or_else(|| {
                Error::ResourceExhausted("weight_transport: batch total bytes overflow".into())
            })?;
        }
        if ops.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        let mut order: Vec<usize> = (0..ops.len()).collect();
        order.sort_by_key(|&i| (ops[i].shard.path(), ops[i].file_offset, i));

        let slab_cap = self.ring.slab_bytes;
        let mut cur_slab = 0usize;
        let mut cur_off = 0usize;
        let mut plan = Vec::with_capacity(ops.len());
        let mut used_any = false;

        for req_idx in order {
            let len = ops[req_idx].byte_len;
            if len == 0 {
                plan.push(PackedBatchItem { req_idx, lease_idx: 0, slab_offset: 0 });
                continue;
            }
            if len > slab_cap {
                return Err(Error::ResourceExhausted(format!(
                    "weight_transport: batch item {req_idx} ({len} bytes) exceeds slab capacity ({slab_cap} bytes)"
                )));
            }
            if cur_off.checked_add(len).is_none_or(|end| end > slab_cap) {
                cur_slab += 1;
                cur_off = 0;
                if cur_slab >= RING_SLOTS {
                    return Err(Error::ResourceExhausted(format!(
                        "weight_transport: batch exceeds ring capacity ({RING_SLOTS} × {slab_cap} bytes)"
                    )));
                }
            }
            used_any = true;
            plan.push(PackedBatchItem { req_idx, lease_idx: cur_slab, slab_offset: cur_off });
            cur_off += len;
        }
        let slabs_needed = if used_any { cur_slab + 1 } else { 0 };
        Ok((plan, slabs_needed, total_payload))
    }
}

struct PackedBatchItem {
    req_idx: usize,
    lease_idx: usize,
    slab_offset: usize,
}

impl WeightTransport for StagedPinnedRingTransport {
    fn tier(&self) -> TransportTier {
        self.tier
    }
    fn capabilities(&self) -> &TransportCapabilities {
        &self.caps
    }
    fn metrics(&self) -> TransportMetricsSnapshot {
        self.counters.snapshot()
    }
    fn open_shard(&self, path: &Path, streaming_bypass_cache: bool) -> Result<Arc<dyn WeightShard>> {
        Ok(Arc::new(OsWeightShard::open(path, streaming_bypass_cache, false)?))
    }

    fn load_tensor_async(
        &self,
        shard: &dyn WeightShard,
        span: TensorByteSpan,
        transform: StagingTransform<'_>,
        _device: TargetDevice,
    ) -> Result<FutureTensor> {
        let file_len = validate_shard_range(shard, span.file_offset, span.byte_len)?;
        match transform {
            StagingTransform::Verbatim => {
                let mut storage = Storage::alloc(span.byte_len)?;
                self.stream_verbatim_chunked(&mut storage, 0, shard, span.file_offset, span.byte_len)?;
                Ok(FutureTensor::ready(Arc::new(storage), None))
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                let win = outward_align_direct_window(
                    span.file_offset,
                    span.byte_len,
                    file_len,
                    DIRECT_IO_BLOCK_ALIGN,
                )?;
                let (qs, meta) = if win.direct_read_len <= self.ring.slab_bytes {
                    let mut lease = self.ring.acquire()?;
                    lease.read_exact_window_into_slab(
                        shard,
                        win.aligned_offset,
                        win.direct_read_len,
                        win.valid_bytes,
                    )?;
                    self.counters
                        .nvme_bytes_read
                        .fetch_add(win.valid_bytes as u64, Ordering::Relaxed);
                    let res = lease.with_bytes(
                        win.head_pad..win.head_pad + span.byte_len,
                        |raw| repack_into_storage(raw, dst_qs_bytes, dst_meta_bytes, repack_fn),
                    )??;
                    drop(lease);
                    res
                } else if kernels::CUDA_BACKEND {
                    return Err(Error::ResourceExhausted(format!(
                        "weight_transport: opaque repack working set ({} bytes) exceeds CUDA ring slab capacity ({} bytes)",
                        win.direct_read_len, self.ring.slab_bytes
                    )));
                } else {
                    let mut raw = vec![0u8; span.byte_len];
                    shard.read_exact_at(span.file_offset, &mut raw)?;
                    self.counters.nvme_bytes_read.fetch_add(span.byte_len as u64, Ordering::Relaxed);
                    repack_into_storage(&raw, dst_qs_bytes, dst_meta_bytes, repack_fn)?
                };
                self.counters
                    .h2d_bytes_copied
                    .fetch_add((dst_qs_bytes + dst_meta_bytes) as u64, Ordering::Relaxed);
                Ok(FutureTensor::ready(qs, meta))
            }
        }
    }

    fn stream_into_storage_async(
        &self,
        dst: &mut Storage,
        dst_off: usize,
        shard: &dyn WeightShard,
        file_offset: u64,
        byte_len: usize,
        transform: StagingTransform<'_>,
    ) -> Result<TransferTicket> {
        validate_shard_range(shard, file_offset, byte_len)?;
        let _ = dst.checked_gpu_address()?;
        match transform {
            StagingTransform::Verbatim => {
                self.stream_verbatim_chunked(dst, dst_off, shard, file_offset, byte_len)?;
                Ok(TransferTicket::ready())
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                if dst_meta_bytes != 0 {
                    return Err(Error::InvalidArgument(
                        "stream_into_storage_async supports single-plane repack only (dst_meta_bytes == 0)".into(),
                    ));
                }
                validate_dst_range(dst, dst_off, dst_qs_bytes)?;
                if kernels::CUDA_BACKEND && byte_len > self.ring.slab_bytes {
                    return Err(Error::ResourceExhausted(format!(
                        "weight_transport: opaque repack working set ({byte_len} bytes) exceeds CUDA ring slab capacity ({} bytes)",
                        self.ring.slab_bytes
                    )));
                }
                let mut raw = vec![0u8; byte_len];
                shard.read_exact_at(file_offset, &mut raw)?;
                let mut out = vec![0u8; dst_qs_bytes];
                repack_fn(&raw, &mut out, &mut [])?;
                dst.write(dst_off, &out)?;
                self.counters.nvme_bytes_read.fetch_add(byte_len as u64, Ordering::Relaxed);
                self.counters.h2d_bytes_copied.fetch_add(dst_qs_bytes as u64, Ordering::Relaxed);
                Ok(TransferTicket::ready())
            }
        }
    }

    fn read_batch_pinned(&self, ops: &[BatchReadOp<'_>]) -> Result<PinnedBatchGuard> {
        let (_plan, slabs_needed, total_payload) = self.plan_batch_admission(ops)?;
        let budget_guard = self.ring.try_reserve_compat_budget(total_payload)?;
        if ops.is_empty() {
            return Ok(PinnedBatchGuard::new(Vec::new(), Vec::new(), Some(budget_guard)));
        }
        let view = if slabs_needed == 0 {
            let leases = self.ring.try_acquire_n(1)?;
            CompletedBatchView { leases, spans: vec![None; ops.len()] }
        } else {
            self.read_batch_view(ops)?
        };
        let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            let len = op.byte_len;
            let mut v = Vec::new();
            v.try_reserve_exact(len).map_err(|_| Error::Allocation { bytes: len })?;
            view.with_slice(i, |s| v.extend_from_slice(s))?;
            buffers.push(v);
        }
        Ok(PinnedBatchGuard::new(buffers, view.leases, Some(budget_guard)))
    }
}
