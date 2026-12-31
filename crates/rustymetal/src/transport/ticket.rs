//! Completion & staging-lease handles (`PinnedBatchGuard`, `FutureTensor`, `TransferTicket`)
//! with fail-closed quarantine on unconfirmed drain.

use super::staged::{CompatBudgetGuard, RingSlotLease};
use crate::alloc::Storage;
use crate::{Error, Result};
use std::sync::Arc;

/// Guard owning staged batch-read buffers (releases ring leases & compatibility budget on drop).
pub struct PinnedBatchGuard {
    buffers: Vec<Vec<u8>>,
    _leases: Vec<RingSlotLease>,
    _compat_budget: Option<CompatBudgetGuard>,
}

impl PinnedBatchGuard {
    pub(super) fn new(
        buffers: Vec<Vec<u8>>,
        leases: Vec<RingSlotLease>,
        compat_budget: Option<CompatBudgetGuard>,
    ) -> Self {
        Self { buffers, _leases: leases, _compat_budget: compat_budget }
    }

    /// Staged read slices in the exact caller-requested order.
    pub fn slices(&self) -> &[Vec<u8>] {
        &self.buffers
    }
}

/// Pending synchronization/drain hook held by [`FutureTensor`] or [`TransferTicket`].
///
/// On confirmed drain (`Ok(())`), slab leases release cleanly; on drain failure (`Err(_)`),
/// any held slab lease is permanently quarantined instead of recycled.
struct PendingDrain {
    drain: Option<Box<dyn FnOnce() -> Result<()> + Send>>,
    lease: Option<RingSlotLease>,
    failed: bool,
}

impl PendingDrain {
    fn complete(&mut self) -> Result<()> {
        let res = match self.drain.take() {
            Some(f) => f(),
            None => Ok(()),
        };
        if res.is_err() {
            self.failed = true;
            if let Some(mut lease) = self.lease.take() {
                lease.quarantine();
            }
        } else {
            self.lease = None;
        }
        res
    }
}

impl Drop for PendingDrain {
    fn drop(&mut self) {
        if let Some(f) = self.drain.take()
            && f().is_err()
        {
            self.failed = true;
            if let Some(mut lease) = self.lease.take() {
                lease.quarantine();
            }
            return;
        }
        if self.failed {
            if let Some(mut lease) = self.lease.take() {
                lease.quarantine();
            }
        } else {
            self.lease = None;
        }
    }
}

/// Completion handle for an asynchronously staged tensor (`FutureTensor` semantics).
///
/// Dropping a `FutureTensor` before [`FutureTensor::wait`] synchronously drains its pending
/// transfer before freeing destination [`Storage`] or releasing any pinned ring slab; if drain
/// fails, the slab is quarantined and destination storage is poisoned + excluded from pool reuse.
#[must_use = "call wait(), wait_planes(), or bind_to_compute_stream() before consuming the tensor storage"]
pub struct FutureTensor {
    pending: Option<PendingDrain>,
    qs: Option<Arc<Storage>>,
    meta: Option<Arc<Storage>>,
}

impl Drop for FutureTensor {
    fn drop(&mut self) {
        if let Some(mut p) = self.pending.take()
            && p.complete().is_err()
        {
            if let Some(qs) = self.qs.take() {
                qs.mark_poisoned();
                core::mem::forget(qs);
            }
            if let Some(meta) = self.meta.take() {
                meta.mark_poisoned();
                core::mem::forget(meta);
            }
        }
    }
}

/// Alias matching the master plan's `FutureWeight` name.
pub type FutureWeight = FutureTensor;

impl FutureTensor {
    pub(super) fn ready(qs: Arc<Storage>, meta: Option<Arc<Storage>>) -> Self {
        Self { pending: None, qs: Some(qs), meta }
    }

    /// Construct a `FutureTensor` with a deferred completion hook (exercises DMA-safe drop).
    pub fn with_pending_drain(
        qs: Arc<Storage>,
        meta: Option<Arc<Storage>>,
        drain: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Self {
        Self {
            pending: Some(PendingDrain { drain: Some(Box::new(drain)), lease: None, failed: false }),
            qs: Some(qs),
            meta,
        }
    }

    #[cfg(test)]
    pub(super) fn with_lease_and_drain(
        qs: Arc<Storage>,
        lease: RingSlotLease,
        drain: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Self {
        Self {
            pending: Some(PendingDrain {
                drain: Some(Box::new(drain)),
                lease: Some(lease),
                failed: false,
            }),
            qs: Some(qs),
            meta: None,
        }
    }

    fn drain_or_quarantine(&mut self) -> Result<()> {
        if let Some(mut p) = self.pending.take()
            && let Err(e) = p.complete()
        {
            if let Some(qs) = self.qs.take() {
                qs.mark_poisoned();
                core::mem::forget(qs);
            }
            if let Some(meta) = self.meta.take() {
                meta.mark_poisoned();
                core::mem::forget(meta);
            }
            return Err(e);
        }
        Ok(())
    }

    /// Block until disk I/O + device copy complete and return ready `Storage`.
    pub fn wait(mut self) -> Result<Arc<Storage>> {
        self.drain_or_quarantine()?;
        self.qs.take().ok_or_else(|| Error::Internal("FutureTensor already consumed".into()))
    }

    /// For split-plane repacked weights `(qs, meta)`: await both planes.
    pub fn wait_planes(mut self) -> Result<(Arc<Storage>, Option<Arc<Storage>>)> {
        self.drain_or_quarantine()?;
        let qs =
            self.qs.take().ok_or_else(|| Error::Internal("FutureTensor already consumed".into()))?;
        Ok((qs, self.meta.take()))
    }

    /// Bind completion to the compute stream (immediate drain on UMA & CPU-stub).
    pub fn bind_to_compute_stream(self) -> Result<Arc<Storage>> {
        self.wait()
    }
}

/// Completion handle for [`super::WeightTransport::stream_into_storage_async`].
/// Dropping before [`TransferTicket::wait`] synchronously drains any in-flight transfer.
#[must_use = "call wait() or bind_to_compute_stream() before reading written storage"]
pub struct TransferTicket {
    pending: Option<PendingDrain>,
}

impl TransferTicket {
    pub(super) fn ready() -> Self {
        Self { pending: None }
    }

    /// Construct a `TransferTicket` with a deferred drain hook.
    pub fn with_pending_drain(drain: impl FnOnce() -> Result<()> + Send + 'static) -> Self {
        Self {
            pending: Some(PendingDrain { drain: Some(Box::new(drain)), lease: None, failed: false }),
        }
    }

    /// Block until the transfer into destination `Storage` completes.
    pub fn wait(mut self) -> Result<()> {
        if let Some(mut p) = self.pending.take() {
            p.complete()?;
        }
        Ok(())
    }

    /// Bind completion to the compute stream (immediate drain on UMA & CPU-stub).
    pub fn bind_to_compute_stream(self) -> Result<()> {
        self.wait()
    }
}
