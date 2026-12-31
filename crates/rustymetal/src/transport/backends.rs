//! Shared transport counters, range validation, repack helpers, and [`create_transport`].
//!
//! Concrete backend implementations live in sibling modules:
//! - [`super::uma::UmaCoherentTransport`]
//! - [`super::tmpfs::TmpfsDirectDmaTransport`]
//! - [`super::staged::StagedPinnedRingTransport`]

use super::staged::StagedPinnedRingTransport;
use super::tmpfs::TmpfsDirectDmaTransport;
use super::uma::UmaCoherentTransport;
use super::{
    BatchReadOp, RepackFn, TransportCapabilities, TransportMetricsSnapshot, TransportPolicy,
    TransportTier, WeightShard, WeightTransport, resolve_tier,
};
use crate::alloc::Storage;
use crate::{Error, Result};
use kernels::metal::HostMem;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
    pub(super) fn snapshot(&self) -> TransportMetricsSnapshot {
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

pub(super) fn validate_shard_range(
    shard: &dyn WeightShard,
    file_offset: u64,
    byte_len: usize,
) -> Result<u64> {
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

pub(super) fn validate_dst_range(dst: &Storage, dst_off: usize, write_len: usize) -> Result<()> {
    let capacity = dst.byte_len();
    if !dst_off.checked_add(write_len).is_some_and(|end| end <= capacity) {
        return Err(Error::OutOfBounds { offset: dst_off, len: write_len, capacity });
    }
    Ok(())
}

pub(super) fn read_batch_lba_sorted(
    ops: &[BatchReadOp<'_>],
    counters: &TransportCounters,
) -> Result<Vec<Vec<u8>>> {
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

pub(super) fn repack_into_storage(
    raw: &[u8],
    dst_qs_bytes: usize,
    dst_meta_bytes: usize,
    repack_fn: &RepackFn,
) -> Result<(Arc<Storage>, Option<Arc<Storage>>)> {
    let mut qs_mem = HostMem::zeroed(dst_qs_bytes)?;
    let mut meta_mem =
        if dst_meta_bytes > 0 { Some(HostMem::zeroed(dst_meta_bytes)?) } else { None };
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
