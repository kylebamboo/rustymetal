//! Concrete [`WeightTransport`] implementations: `UmaCoherentTransport`, `TmpfsDirectDmaTransport`,
//! and `StagedPinnedRingTransport` (triple-buffered ring with `Condvar` slot backpressure).

use super::{
    BatchReadOp, DIRECT_IO_BLOCK_ALIGN, FutureTensor, OsWeightShard, PinnedBatchGuard, RING_SLOTS,
    RepackFn, StagingTransform, TargetDevice, TensorByteSpan, TransferTicket,
    TransportCapabilities, TransportMetricsSnapshot, TransportPolicy, TransportTier, WeightShard,
    WeightTransport, default_ring_bytes_for, outward_align_window, resolve_tier,
    validate_ring_budget, validate_world_topology,
};
use crate::alloc::{HostStagingGuard, Storage};
use crate::{Error, Result};
use kernels::metal::HostMem;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
pub(super) struct TransportCounters {
    pub(super) pinned_ring_capacity_bytes: AtomicUsize,
    pub(super) pinned_ring_inflight_bytes: AtomicUsize,
    pub(super) tmpfs_registered_bytes: AtomicUsize,
    pub(super) nvme_bytes_read: AtomicU64,
    pub(super) gds_bytes_read: AtomicU64,
    pub(super) h2d_bytes_copied: AtomicU64,
    pub(super) fallback_to_staged_count: AtomicU64,
}

impl TransportCounters {
    fn snapshot(&self) -> TransportMetricsSnapshot {
        TransportMetricsSnapshot {
            pinned_ring_capacity_bytes: self.pinned_ring_capacity_bytes.load(Ordering::Relaxed),
            pinned_ring_inflight_bytes: self.pinned_ring_inflight_bytes.load(Ordering::Relaxed),
            tmpfs_registered_bytes: self.tmpfs_registered_bytes.load(Ordering::Relaxed),
            nvme_bytes_read: self.nvme_bytes_read.load(Ordering::Relaxed),
            gds_bytes_read: self.gds_bytes_read.load(Ordering::Relaxed),
            h2d_bytes_copied: self.h2d_bytes_copied.load(Ordering::Relaxed),
            fallback_to_staged_count: self.fallback_to_staged_count.load(Ordering::Relaxed),
        }
    }
}

pub(super) struct PinnedRing {
    slabs: Mutex<Vec<Option<HostMem>>>,
    cvar: Condvar,
    pub(super) slab_bytes: usize,
    counters: Arc<TransportCounters>,
    _staging_guard: HostStagingGuard,
}

pub(super) struct RingSlotLease {
    ring: Arc<PinnedRing>,
    slot_idx: usize,
    slab: Option<HostMem>,
}

impl RingSlotLease {
    fn as_mut_bytes(&mut self) -> &mut [u8] {
        match &mut self.slab {
            Some(m) => m.as_mut_slice::<u8>(),
            None => unreachable!("RingSlotLease slab taken before drop"),
        }
    }
}

impl Drop for RingSlotLease {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            let mut guard = self.ring.slabs.lock().unwrap_or_else(|e| e.into_inner());
            guard[self.slot_idx] = Some(slab);
            self.ring
                .counters
                .pinned_ring_inflight_bytes
                .fetch_sub(self.ring.slab_bytes, Ordering::AcqRel);
            drop(guard);
            self.ring.cvar.notify_one();
        }
    }
}

impl PinnedRing {
    fn new(slab_bytes: usize, counters: Arc<TransportCounters>) -> Result<Arc<Self>> {
        let mut slabs = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            slabs.push(Some(HostMem::zeroed(slab_bytes)?));
        }
        let actual_slab = slabs[0].as_ref().map_or(slab_bytes, HostMem::len);
        let ring_bytes = actual_slab.saturating_mul(RING_SLOTS);
        counters.pinned_ring_capacity_bytes.store(ring_bytes, Ordering::Release);
        let staging_guard = HostStagingGuard::new(ring_bytes);
        Ok(Arc::new(Self {
            slabs: Mutex::new(slabs),
            cvar: Condvar::new(),
            slab_bytes: actual_slab,
            counters,
            _staging_guard: staging_guard,
        }))
    }

    pub(super) fn acquire(self: &Arc<Self>) -> RingSlotLease {
        let mut guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(idx) = guard.iter().position(Option::is_some)
                && let Some(slab) = guard[idx].take()
            {
                self.counters
                    .pinned_ring_inflight_bytes
                    .fetch_add(self.slab_bytes, Ordering::AcqRel);
                return RingSlotLease { ring: Arc::clone(self), slot_idx: idx, slab: Some(slab) };
            }
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn validate_shard_range(shard: &dyn WeightShard, file_offset: u64, byte_len: usize) -> Result<u64> {
    let file_len = shard.byte_len();
    let end = file_offset
        .checked_add(byte_len as u64)
        .ok_or_else(|| Error::Io("tensor byte span overflow".into()))?;
    if end > file_len {
        return Err(Error::Io(format!(
            "unexpected EOF: requested [{file_offset}, {end}) past shard length {file_len}"
        )));
    }
    Ok(file_len)
}

fn validate_dst_range(dst: &Storage, dst_off: usize, write_len: usize) -> Result<()> {
    let capacity = dst.byte_len();
    if !dst_off.checked_add(write_len).is_some_and(|end| end <= capacity) {
        return Err(Error::OutOfBounds { offset: dst_off, len: write_len, capacity });
    }
    Ok(())
}

fn read_batch_lba_sorted(ops: &[BatchReadOp<'_>], counters: &TransportCounters) -> Result<Vec<Vec<u8>>> {
    for op in ops {
        validate_shard_range(op.shard, op.file_offset, op.byte_len)?;
    }
    let mut order: Vec<usize> = (0..ops.len()).collect();
    order.sort_by_key(|&i| (ops[i].shard.path(), ops[i].file_offset));
    let mut out: Vec<Option<Vec<u8>>> = (0..ops.len()).map(|_| None).collect();
    for idx in order {
        let op = &ops[idx];
        let mut buf = vec![0u8; op.byte_len];
        if op.byte_len > 0 {
            op.shard.read_exact_at(op.file_offset, &mut buf)?;
            counters.nvme_bytes_read.fetch_add(op.byte_len as u64, Ordering::Relaxed);
        }
        out[idx] = Some(buf);
    }
    Ok(out.into_iter().map(Option::unwrap_or_default).collect())
}

fn repack_into_storage(
    raw: &[u8],
    dst_qs_bytes: usize,
    dst_meta_bytes: usize,
    repack_fn: &RepackFn,
) -> Result<(Arc<Storage>, Option<Arc<Storage>>)> {
    let mut qs_mem = HostMem::zeroed(dst_qs_bytes)?;
    let mut meta_mem = if dst_meta_bytes > 0 { Some(HostMem::zeroed(dst_meta_bytes)?) } else { None };
    {
        let qs_dst = &mut qs_mem.as_mut_slice::<u8>()[..dst_qs_bytes];
        let mut empty = [];
        let meta_dst = match meta_mem.as_mut() {
            Some(m) => &mut m.as_mut_slice::<u8>()[..dst_meta_bytes],
            None => &mut empty[..],
        };
        repack_fn(raw, qs_dst, meta_dst)?;
    }
    let qs = Arc::new(Storage::from_host_mem(qs_mem)?);
    let meta = match meta_mem {
        Some(m) => Some(Arc::new(Storage::from_host_mem(m)?)),
        None => None,
    };
    Ok((qs, meta))
}

// ---------------------------------------------------------------------------------------
// Path 1: UmaCoherentTransport

/// Path 1 transport: Apple Silicon Metal 16 KiB no-copy UMA (`0 MiB` host staging).
pub struct UmaCoherentTransport {
    caps: TransportCapabilities,
    counters: Arc<TransportCounters>,
}

impl UmaCoherentTransport {
    pub fn new(caps: TransportCapabilities) -> Result<Self> {
        validate_world_topology(caps.local_world_size, false)?;
        if !(caps.unified_memory && caps.coherent_host_map) {
            return Err(Error::Unsupported(
                "weight_transport: UmaCoherentTransport requires coherent unified memory".into(),
            ));
        }
        Ok(Self { caps, counters: Arc::new(TransportCounters::default()) })
    }
}

impl WeightTransport for UmaCoherentTransport {
    fn tier(&self) -> TransportTier {
        TransportTier::UmaCoherent
    }
    fn capabilities(&self) -> &TransportCapabilities {
        &self.caps
    }
    fn metrics(&self) -> TransportMetricsSnapshot {
        self.counters.snapshot()
    }
    fn open_shard(&self, path: &Path, streaming_bypass_cache: bool) -> Result<Arc<dyn WeightShard>> {
        Ok(Arc::new(OsWeightShard::open(path, streaming_bypass_cache, true)?))
    }

    fn load_tensor_async(
        &self,
        shard: &dyn WeightShard,
        span: TensorByteSpan,
        transform: StagingTransform<'_>,
        _device: TargetDevice,
    ) -> Result<FutureTensor> {
        validate_shard_range(shard, span.file_offset, span.byte_len)?;
        match transform {
            StagingTransform::Verbatim => {
                if span.verbatim
                    && span.byte_len > 0
                    && span.file_offset.is_multiple_of(self.caps.os_page_size as u64)
                    && let Some(file) = shard.file()
                    && let Ok(mem) = HostMem::map_file_range(file, span.file_offset, span.byte_len)
                {
                    let storage = Arc::new(Storage::from_mapped_file(mem)?);
                    return Ok(FutureTensor::ready(storage, None));
                }
                let mut storage = Storage::alloc(span.byte_len)?;
                if span.byte_len > 0 {
                    if let Some(file) = shard.file() {
                        storage.read_exact_from_file_at(0, file, span.file_offset, span.byte_len)?;
                    } else {
                        let mut tmp = vec![0u8; span.byte_len];
                        shard.read_exact_at(span.file_offset, &mut tmp)?;
                        storage.write(0, &tmp)?;
                    }
                    self.counters.nvme_bytes_read.fetch_add(span.byte_len as u64, Ordering::Relaxed);
                }
                Ok(FutureTensor::ready(Arc::new(storage), None))
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                let (qs, meta) = if let Some(ro) = shard.read_only_map()
                    && let Ok(lo) = usize::try_from(span.file_offset)
                    && let Some(hi) = lo.checked_add(span.byte_len)
                    && let Some(raw) = ro.as_bytes().get(lo..hi)
                {
                    repack_into_storage(raw, dst_qs_bytes, dst_meta_bytes, repack_fn)?
                } else {
                    let mut raw = vec![0u8; span.byte_len];
                    shard.read_exact_at(span.file_offset, &mut raw)?;
                    repack_into_storage(&raw, dst_qs_bytes, dst_meta_bytes, repack_fn)?
                };
                self.counters.nvme_bytes_read.fetch_add(span.byte_len as u64, Ordering::Relaxed);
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
        match transform {
            StagingTransform::Verbatim => {
                validate_dst_range(dst, dst_off, byte_len)?;
                if byte_len > 0 {
                    if let Some(file) = shard.file() {
                        dst.read_exact_from_file_at(dst_off, file, file_offset, byte_len)?;
                    } else {
                        let mut tmp = vec![0u8; byte_len];
                        shard.read_exact_at(file_offset, &mut tmp)?;
                        dst.write(dst_off, &tmp)?;
                    }
                    self.counters.nvme_bytes_read.fetch_add(byte_len as u64, Ordering::Relaxed);
                }
                Ok(TransferTicket::ready())
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                if dst_meta_bytes != 0 {
                    return Err(Error::InvalidArgument(
                        "stream_into_storage_async supports single-plane repack only (dst_meta_bytes == 0)".into(),
                    ));
                }
                validate_dst_range(dst, dst_off, dst_qs_bytes)?;
                let mut raw = vec![0u8; byte_len];
                shard.read_exact_at(file_offset, &mut raw)?;
                let mut out = vec![0u8; dst_qs_bytes];
                repack_fn(&raw, &mut out, &mut [])?;
                dst.write(dst_off, &out)?;
                self.counters.nvme_bytes_read.fetch_add(byte_len as u64, Ordering::Relaxed);
                Ok(TransferTicket::ready())
            }
        }
    }

    fn read_batch_pinned(&self, ops: &[BatchReadOp<'_>]) -> Result<PinnedBatchGuard> {
        let buffers = read_batch_lba_sorted(ops, &self.counters)?;
        Ok(PinnedBatchGuard::new(buffers, None))
    }
}

// ---------------------------------------------------------------------------------------
// Path 3: StagedPinnedRingTransport

/// Path 3 transport: bounded `64–256 MiB` triple-buffered host staging ring with outward 4 KiB
/// alignment slicing and slot backpressure.
pub struct StagedPinnedRingTransport {
    caps: TransportCapabilities,
    tier: TransportTier,
    pub(super) ring: Arc<PinnedRing>,
    counters: Arc<TransportCounters>,
}

impl StagedPinnedRingTransport {
    /// Construct a `StagedPinnedRingTransport`, validating `ring_bytes` in `[64 MiB, 256 MiB]`.
    pub fn new(caps: TransportCapabilities, ring_bytes: Option<usize>, allow_gds: bool) -> Result<Self> {
        validate_world_topology(caps.local_world_size, false)?;
        let (effective, slab_bytes) = match ring_bytes {
            Some(req) => validate_ring_budget(req, &caps)?,
            None => default_ring_bytes_for(&caps)?,
        };
        Self::from_validated_slab(caps, effective, slab_bytes, allow_gds)
    }

    /// Test-only constructor permitting a sub-64 MiB ring for fast multi-chunk & backpressure tests.
    #[cfg(test)]
    pub(super) fn new_for_test_small_ring(caps: TransportCapabilities, slab_bytes: usize) -> Result<Self> {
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
        let ring = PinnedRing::new(slab_bytes, Arc::clone(&counters))?;
        let tier = TransportTier::StagedPinnedRing {
            ring_bytes,
            slots: RING_SLOTS,
            io_uring_active: caps.io_uring_available,
            gds_active: allow_gds && caps.cufile_gds_available,
        };
        Ok(Self { caps, tier, ring, counters })
    }

    fn stream_verbatim_chunked(
        &self,
        dst: &mut Storage,
        dst_off: usize,
        shard: &dyn WeightShard,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<()> {
        let file_len = validate_shard_range(shard, file_offset, byte_len)?;
        validate_dst_range(dst, dst_off, byte_len)?;
        let slab_cap = self.ring.slab_bytes;
        let mut done = 0usize;
        while done < byte_len {
            let cur_off = file_offset + done as u64;
            let head_pad = (cur_off & (DIRECT_IO_BLOCK_ALIGN as u64 - 1)) as usize;
            let max_payload = slab_cap
                .saturating_sub(head_pad)
                .saturating_sub(DIRECT_IO_BLOCK_ALIGN)
                .max(DIRECT_IO_BLOCK_ALIGN)
                .min(slab_cap.saturating_sub(head_pad));
            let chunk = (byte_len - done).min(max_payload);
            let (aligned_off, read_len, pad) =
                outward_align_window(cur_off, chunk, file_len, DIRECT_IO_BLOCK_ALIGN)?;
            let mut lease = self.ring.acquire();
            let buf = &mut lease.as_mut_bytes()[..read_len];
            shard.read_exact_at(aligned_off, buf)?;
            dst.write(dst_off + done, &buf[pad..pad + chunk])?;
            self.counters.nvme_bytes_read.fetch_add(read_len as u64, Ordering::Relaxed);
            self.counters.h2d_bytes_copied.fetch_add(chunk as u64, Ordering::Relaxed);
            drop(lease);
            done += chunk;
        }
        Ok(())
    }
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
                let (aligned_off, read_len, pad) =
                    outward_align_window(span.file_offset, span.byte_len, file_len, DIRECT_IO_BLOCK_ALIGN)?;
                let (qs, meta) = if read_len <= self.ring.slab_bytes {
                    let mut lease = self.ring.acquire();
                    let buf = &mut lease.as_mut_bytes()[..read_len];
                    shard.read_exact_at(aligned_off, buf)?;
                    self.counters.nvme_bytes_read.fetch_add(read_len as u64, Ordering::Relaxed);
                    let res = repack_into_storage(
                        &buf[pad..pad + span.byte_len],
                        dst_qs_bytes,
                        dst_meta_bytes,
                        repack_fn,
                    )?;
                    drop(lease);
                    res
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
        let lease = self.ring.acquire();
        let buffers = read_batch_lba_sorted(ops, &self.counters)?;
        Ok(PinnedBatchGuard::new(buffers, Some(lease)))
    }
}

// ---------------------------------------------------------------------------------------
// Path 2: TmpfsDirectDmaTransport (with clean fallback to Path 3)

type RegisterProbeFn = Box<dyn Fn(usize) -> Result<()> + Send + Sync>;

struct TmpfsRegGuard {
    counters: Arc<TransportCounters>,
    bytes: usize,
}

impl TmpfsRegGuard {
    fn new(counters: &Arc<TransportCounters>, bytes: usize) -> Self {
        counters.tmpfs_registered_bytes.fetch_add(bytes, Ordering::AcqRel);
        Self { counters: Arc::clone(counters), bytes }
    }
}

impl Drop for TmpfsRegGuard {
    fn drop(&mut self) {
        self.counters.tmpfs_registered_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

enum TmpfsAccess {
    Registered(TmpfsRegGuard),
    Downgraded(Arc<StagedPinnedRingTransport>),
}

/// Path 2 transport: `tmpfs`/`ramfs` direct DMA (`0 MiB` host staging), with clean fallback to
/// [`StagedPinnedRingTransport`] on any registration failure unless `strict` (`TmpfsStrict`).
pub struct TmpfsDirectDmaTransport {
    caps: TransportCapabilities,
    strict: bool,
    counters: Arc<TransportCounters>,
    register_probe: Option<RegisterProbeFn>,
    downgraded: Mutex<Option<Arc<StagedPinnedRingTransport>>>,
    warned: AtomicBool,
}

impl TmpfsDirectDmaTransport {
    pub fn new(caps: TransportCapabilities, strict: bool) -> Result<Self> {
        validate_world_topology(caps.local_world_size, false)?;
        Ok(Self {
            caps,
            strict,
            counters: Arc::new(TransportCounters::default()),
            register_probe: None,
            downgraded: Mutex::new(None),
            warned: AtomicBool::new(false),
        })
    }

    /// Attach a custom registration probe (e.g., fault-injection tests simulating `cudaHostRegister` failure).
    pub fn with_register_probe(mut self, probe: impl Fn(usize) -> Result<()> + Send + Sync + 'static) -> Self {
        self.register_probe = Some(Box::new(probe));
        self
    }

    fn downgraded_transport(&self) -> Option<Arc<StagedPinnedRingTransport>> {
        self.downgraded.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn ensure_registered_or_downgrade(&self, probe_bytes: usize) -> Result<TmpfsAccess> {
        if let Some(staged) = self.downgraded_transport() {
            return Ok(TmpfsAccess::Downgraded(staged));
        }
        let reg_bytes = probe_bytes.max(self.caps.os_page_size);
        let probe_res = match &self.register_probe {
            Some(f) => f(reg_bytes),
            None => Ok(()),
        };
        if let Err(err) = probe_res {
            if self.strict {
                return Err(Error::Unsupported(format!(
                    "weight_transport: TmpfsStrict registration failed: {err}"
                )));
            }
            if !self.warned.swap(true, Ordering::AcqRel) {
                eprintln!(
                    "weight_transport: warning: tmpfs direct DMA registration failed ({err}); falling back to StagedPinnedRing"
                );
            }
            let mut slot = self.downgraded.lock().unwrap_or_else(|e| e.into_inner());
            let staged = match slot.as_ref() {
                Some(existing) => Arc::clone(existing),
                None => {
                    let staged = Arc::new(StagedPinnedRingTransport::new(
                        self.caps.clone(),
                        None,
                        self.caps.cufile_gds_available,
                    )?);
                    self.counters.fallback_to_staged_count.fetch_add(1, Ordering::Relaxed);
                    *slot = Some(Arc::clone(&staged));
                    staged
                }
            };
            drop(slot);
            return Ok(TmpfsAccess::Downgraded(staged));
        }
        Ok(TmpfsAccess::Registered(TmpfsRegGuard::new(&self.counters, reg_bytes)))
    }
}

impl WeightTransport for TmpfsDirectDmaTransport {
    fn tier(&self) -> TransportTier {
        match self.downgraded_transport() {
            Some(staged) => staged.tier(),
            None => TransportTier::TmpfsDirectDma,
        }
    }
    fn capabilities(&self) -> &TransportCapabilities {
        &self.caps
    }
    fn metrics(&self) -> TransportMetricsSnapshot {
        let mut snap = self.counters.snapshot();
        if let Some(staged) = self.downgraded_transport() {
            let s = staged.metrics();
            snap.pinned_ring_capacity_bytes = s.pinned_ring_capacity_bytes;
            snap.pinned_ring_inflight_bytes = s.pinned_ring_inflight_bytes;
            snap.nvme_bytes_read = snap.nvme_bytes_read.saturating_add(s.nvme_bytes_read);
            snap.gds_bytes_read = snap.gds_bytes_read.saturating_add(s.gds_bytes_read);
            snap.h2d_bytes_copied = snap.h2d_bytes_copied.saturating_add(s.h2d_bytes_copied);
        }
        snap
    }
    fn open_shard(&self, path: &Path, streaming_bypass_cache: bool) -> Result<Arc<dyn WeightShard>> {
        Ok(Arc::new(OsWeightShard::open(path, streaming_bypass_cache, true)?))
    }

    fn load_tensor_async(
        &self,
        shard: &dyn WeightShard,
        span: TensorByteSpan,
        transform: StagingTransform<'_>,
        device: TargetDevice,
    ) -> Result<FutureTensor> {
        let _reg_guard = match self.ensure_registered_or_downgrade(span.byte_len)? {
            TmpfsAccess::Downgraded(staged) => return staged.load_tensor_async(shard, span, transform, device),
            TmpfsAccess::Registered(guard) => guard,
        };
        validate_shard_range(shard, span.file_offset, span.byte_len)?;
        match transform {
            StagingTransform::Verbatim => {
                let mut storage = Storage::alloc(span.byte_len)?;
                if span.byte_len > 0 {
                    if let Some(ro) = shard.read_only_map()
                        && let Ok(lo) = usize::try_from(span.file_offset)
                        && let Some(hi) = lo.checked_add(span.byte_len)
                        && let Some(slice) = ro.as_bytes().get(lo..hi)
                    {
                        storage.write(0, slice)?;
                    } else {
                        let mut tmp = vec![0u8; span.byte_len];
                        shard.read_exact_at(span.file_offset, &mut tmp)?;
                        storage.write(0, &tmp)?;
                    }
                    self.counters.h2d_bytes_copied.fetch_add(span.byte_len as u64, Ordering::Relaxed);
                }
                Ok(FutureTensor::ready(Arc::new(storage), None))
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                let (qs, meta) = if let Some(ro) = shard.read_only_map()
                    && let Ok(lo) = usize::try_from(span.file_offset)
                    && let Some(hi) = lo.checked_add(span.byte_len)
                    && let Some(slice) = ro.as_bytes().get(lo..hi)
                {
                    repack_into_storage(slice, dst_qs_bytes, dst_meta_bytes, repack_fn)?
                } else {
                    let mut raw = vec![0u8; span.byte_len];
                    shard.read_exact_at(span.file_offset, &mut raw)?;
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
        let _reg_guard = match self.ensure_registered_or_downgrade(byte_len)? {
            TmpfsAccess::Downgraded(staged) => {
                return staged.stream_into_storage_async(dst, dst_off, shard, file_offset, byte_len, transform);
            }
            TmpfsAccess::Registered(guard) => guard,
        };
        validate_shard_range(shard, file_offset, byte_len)?;
        match transform {
            StagingTransform::Verbatim => {
                validate_dst_range(dst, dst_off, byte_len)?;
                if byte_len > 0 {
                    let mut tmp = vec![0u8; byte_len];
                    shard.read_exact_at(file_offset, &mut tmp)?;
                    dst.write(dst_off, &tmp)?;
                    self.counters.h2d_bytes_copied.fetch_add(byte_len as u64, Ordering::Relaxed);
                }
                Ok(TransferTicket::ready())
            }
            StagingTransform::Repack { dst_qs_bytes, dst_meta_bytes, repack_fn } => {
                if dst_meta_bytes != 0 {
                    return Err(Error::InvalidArgument(
                        "stream_into_storage_async supports single-plane repack only (dst_meta_bytes == 0)".into(),
                    ));
                }
                validate_dst_range(dst, dst_off, dst_qs_bytes)?;
                let mut raw = vec![0u8; byte_len];
                shard.read_exact_at(file_offset, &mut raw)?;
                let mut out = vec![0u8; dst_qs_bytes];
                repack_fn(&raw, &mut out, &mut [])?;
                dst.write(dst_off, &out)?;
                self.counters.h2d_bytes_copied.fetch_add(dst_qs_bytes as u64, Ordering::Relaxed);
                Ok(TransferTicket::ready())
            }
        }
    }

    fn read_batch_pinned(&self, ops: &[BatchReadOp<'_>]) -> Result<PinnedBatchGuard> {
        if let Some(staged) = self.downgraded_transport() {
            return staged.read_batch_pinned(ops);
        }
        let buffers = read_batch_lba_sorted(ops, &self.counters)?;
        Ok(PinnedBatchGuard::new(buffers, None))
    }
}

/// Construct the resolved [`WeightTransport`] for `(policy, caps, shard_is_ram_backed)`.
pub fn create_transport(
    policy: TransportPolicy,
    caps: TransportCapabilities,
    shard_is_ram_backed: bool,
) -> Result<Arc<dyn WeightTransport>> {
    let tier = resolve_tier(policy, &caps, shard_is_ram_backed)?;
    match tier {
        TransportTier::UmaCoherent => Ok(Arc::new(UmaCoherentTransport::new(caps)?)),
        TransportTier::TmpfsDirectDma => {
            let strict = matches!(policy, TransportPolicy::TmpfsStrict);
            Ok(Arc::new(TmpfsDirectDmaTransport::new(caps, strict)?))
        }
        TransportTier::StagedPinnedRing { ring_bytes, gds_active, .. } => {
            Ok(Arc::new(StagedPinnedRingTransport::new(caps, Some(ring_bytes), gds_active)?))
        }
    }
}
