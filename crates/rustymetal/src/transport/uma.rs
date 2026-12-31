//! Path 1 weight transport: Apple Silicon UMA (`0 MiB` host staging).

use super::backends::{
    TransportCounters, read_batch_lba_sorted, repack_into_storage, validate_dst_range,
    validate_shard_range,
};
use super::{
    BatchReadOp, FutureTensor, OsWeightShard, PinnedBatchGuard, StagingTransform, TargetDevice,
    TensorByteSpan, TransferTicket, TransportCapabilities, TransportMetricsSnapshot, TransportTier,
    WeightShard, WeightTransport, validate_world_topology,
};
use crate::alloc::Storage;
use crate::{Error, Result};
use kernels::metal::HostMem;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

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
        Ok(PinnedBatchGuard::new(buffers, Vec::new(), None))
    }
}
