//! Path 2 weight transport: `tmpfs`/`ramfs` direct DMA with clean fallback to Path 3.

use super::backends::{
    TransportCounters, read_batch_lba_sorted, repack_into_storage, validate_dst_range,
    validate_shard_range,
};
use super::staged::StagedPinnedRingTransport;
use super::{
    BatchReadOp, FutureTensor, OsWeightShard, PinnedBatchGuard, StagingTransform, TargetDevice,
    TensorByteSpan, TransferTicket, TransportCapabilities, TransportMetricsSnapshot, TransportTier,
    WeightShard, WeightTransport, validate_world_topology,
};
use crate::alloc::Storage;
use crate::{Error, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
    pub fn with_register_probe(
        mut self,
        probe: impl Fn(usize) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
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
            TmpfsAccess::Downgraded(staged) => {
                return staged.load_tensor_async(shard, span, transform, device);
            }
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
                return staged.stream_into_storage_async(
                    dst,
                    dst_off,
                    shard,
                    file_offset,
                    byte_len,
                    transform,
                );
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
        Ok(PinnedBatchGuard::new(buffers, Vec::new(), None))
    }
}
