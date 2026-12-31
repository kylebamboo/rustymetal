//! Backend-agnostic weight & offload transport substrate (M0, zero `unsafe`).
//!
//! Decouples weight byte origin (Apple Silicon UMA, Linux `tmpfs`/`ramfs`, or NVMe SSD) from
//! device-executable [`Storage`]:
//! - Path 1 (`UmaCoherent`): Apple Silicon 16 KiB no-copy or verified coherent host memory (`0 MiB` staging).
//! - Path 2 (`TmpfsDirectDma`): fd-based `fstatfs` `tmpfs`/`ramfs` direct DMA with clean fallback (`0 MiB` staging).
//! - Path 3 (`StagedPinnedRing`): bounded `64–256 MiB` triple-buffered host staging ring with backpressure.

use crate::alloc::Storage;
use crate::{Error, Result};
use kernels::metal::{PAGE_SIZE, ReadOnlyMap, sys};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod backends;
pub use backends::{
    StagedPinnedRingTransport, TmpfsDirectDmaTransport, UmaCoherentTransport, create_transport,
};
pub use kernels::metal::sys::scatter::DirectReadWindow;

#[cfg(test)]
mod tests;

/// Minimum allowed pinned host ring budget (`64 MiB`).
pub const MIN_RING_BYTES: usize = 64 << 20;
/// Maximum allowed pinned host ring budget (`256 MiB`).
pub const MAX_RING_BYTES: usize = 256 << 20;
/// Default pinned host ring budget (`192 MiB` = `3 × 64 MiB`).
pub const DEFAULT_RING_BYTES: usize = 192 << 20;
/// Reduced default ring budget on hosts with `< 32 GiB` RAM (`96 MiB` = `3 × 32 MiB`).
pub const LOW_RAM_RING_BYTES: usize = 96 << 20;
/// Host RAM threshold below which the default ring budget steps down (`32 GiB`).
const LOW_RAM_THRESHOLD_BYTES: u64 = 32u64 << 30;
/// Fixed slot count for the triple-buffered staging ring.
pub const RING_SLOTS: usize = 3;
/// Slab alignment in bytes (`16 KiB`: multiple of both `4 KiB` `O_DIRECT` and `PAGE_SIZE`).
pub const RING_SLAB_ALIGN: usize = PAGE_SIZE;
/// Logical block alignment used for outward-aligned `O_DIRECT`-ready file reads (`4 KiB`).
pub const DIRECT_IO_BLOCK_ALIGN: usize = 4096;
/// Maximum local single-node multi-GPU world size supported by local NCCL weight broadcast.
pub const MAX_LOCAL_WORLD_SIZE: usize = 8;
/// Pinned refusal diagnostic when `world_size > 8` or multi-node RDMA/Mooncake is requested.
pub const MULTI_NODE_RDMA_DEFERRED_MSG: &str =
    "weight_transport: multi-node RDMA/Mooncake is deferred; local single-node NCCL supports 2..=8 GPUs only";

/// Active weight transport tier selected for a device + backing filesystem.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TransportTier {
    /// Path 1: Zero-copy UMA (Apple Silicon Metal 16 KiB no-copy, or verified Grace coherent link).
    UmaCoherent,
    /// Path 2: `tmpfs`/`ramfs` file mapped + direct PCIe DMA (`0 B` host staging ring).
    TmpfsDirectDma,
    /// Path 3: bounded `64–256 MiB` triple-buffered pinned ring (`pread` fallback now;
    /// `io_uring` + optional `cuFile` GDS hooks wired in subsequent CUDA slices).
    StagedPinnedRing {
        ring_bytes: usize,
        slots: usize,
        io_uring_active: bool,
        gds_active: bool,
    },
}

impl TransportTier {
    /// Conditional host-staging bytes charged to host RAM preflight & accounting:
    /// `0` on `UmaCoherent` and `TmpfsDirectDma`; `ring_bytes` (`3 × slab_bytes`) on `StagedPinnedRing`.
    pub const fn host_staging_bytes(self) -> u64 {
        match self {
            Self::UmaCoherent | Self::TmpfsDirectDma => 0,
            Self::StagedPinnedRing { ring_bytes, .. } => ring_bytes as u64,
        }
    }
}

/// User/CLI policy override (`--weight-transport auto|uma|tmpfs|tmpfs-strict|staged`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TransportPolicy {
    #[default]
    Auto,
    UmaOnly,
    TmpfsPrefer,
    TmpfsStrict,
    StagedPinned {
        ring_bytes: Option<usize>,
        allow_gds: bool,
    },
}

impl TransportPolicy {
    /// Parse a CLI transport policy token (`auto`, `uma`, `tmpfs`, `tmpfs-strict`, `staged`).
    pub fn parse_mode(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "uma" => Ok(Self::UmaOnly),
            "tmpfs" => Ok(Self::TmpfsPrefer),
            "tmpfs-strict" => Ok(Self::TmpfsStrict),
            "staged" => Ok(Self::StagedPinned { ring_bytes: None, allow_gds: false }),
            other => Err(Error::InvalidArgument(format!(
                "weight_transport: unknown policy `{other}` (expected auto|uma|tmpfs|tmpfs-strict|staged)"
            ))),
        }
    }
}

/// M0-neutral target memory domain for loaded tensors (maps 1:1 with `Device::{Gpu, Cpu}`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TargetDevice {
    #[default]
    Gpu,
    Cpu,
}

/// Hardware & OS capabilities probed once per device context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportCapabilities {
    pub unified_memory: bool,
    pub coherent_host_map: bool,
    pub os_page_size: usize,
    pub max_buffer_length: usize,
    pub device_vram_bytes: u64,
    pub host_ram_bytes: Option<u64>,
    pub rlimit_memlock_bytes: Option<u64>,
    pub io_uring_available: bool,
    pub cufile_gds_available: bool,
    pub local_world_size: usize,
}

impl TransportCapabilities {
    /// Probe the current host's OS page size, RAM, `RLIMIT_MEMLOCK`, and device limits.
    pub fn probe() -> Self {
        let probed_page = sys::vm_page_size();
        let os_page_size = probed_page.unwrap_or(PAGE_SIZE);
        let host_ram_bytes = sys::physical_memory();
        let (max_buffer_length, device_vram_bytes) = match kernels::metal::Device::system_default() {
            Ok(d) => (d.max_buffer_length(), d.recommended_max_working_set_size()),
            Err(_) => (1usize << 32, host_ram_bytes.unwrap_or(0)),
        };
        let is_macos = cfg!(target_os = "macos");
        Self {
            unified_memory: is_macos,
            coherent_host_map: is_macos && probed_page == Some(PAGE_SIZE),
            os_page_size,
            max_buffer_length,
            device_vram_bytes,
            host_ram_bytes,
            rlimit_memlock_bytes: sys::rlimit_memlock_bytes(),
            io_uring_available: sys::scatter::io_uring_available(),
            cufile_gds_available: false,
            local_world_size: 1,
        }
    }
}

/// Exact byte range inside an opened weight shard (`file_offset` is absolute in file).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TensorByteSpan {
    pub shard_id: usize,
    pub file_offset: u64,
    pub byte_len: usize,
    /// True if on-disk bytes are kernel-verbatim (eligible for UMA view, GDS, or direct H2D).
    pub verbatim: bool,
    /// Required device element/buffer alignment in bytes (e.g., 4, 16, or 256).
    pub align_bytes: usize,
}

/// CPU repack callback signature `(raw_bytes, dst_qs_bytes, dst_meta_bytes) -> Result<()>`.
pub type RepackFn = dyn Fn(&[u8], &mut [u8], &mut [u8]) -> Result<()> + Send + Sync;

/// Transform applied on the host before device copy (zero-copy pass-through for verbatim tensors).
pub enum StagingTransform<'a> {
    /// Verbatim bytes: copy/map directly into final `Storage`.
    Verbatim,
    /// CPU repack or dtype cast from raw tensor slice -> destination `(qs, meta)` planes.
    Repack {
        dst_qs_bytes: usize,
        dst_meta_bytes: usize,
        repack_fn: &'a RepackFn,
    },
}

/// Live transfer & memory-accounting telemetry snapshot for a [`WeightTransport`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportMetricsSnapshot {
    pub pinned_ring_capacity_bytes: usize,
    pub pinned_ring_inflight_bytes: usize,
    pub tmpfs_registered_bytes: usize,
    pub nvme_bytes_read: u64,
    pub gds_bytes_read: u64,
    pub h2d_bytes_copied: u64,
    pub fallback_to_staged_count: u64,
}

/// Validate local single-node world size (`1..=8`) and refuse deferred multi-node RDMA/Mooncake.
pub fn validate_world_topology(local_world_size: usize, multi_node_rdma: bool) -> Result<()> {
    if multi_node_rdma || local_world_size > MAX_LOCAL_WORLD_SIZE {
        return Err(Error::Unsupported(MULTI_NODE_RDMA_DEFERRED_MSG.into()));
    }
    if local_world_size == 0 {
        return Err(Error::InvalidArgument(
            "weight_transport: local_world_size must be in 1..=8".into(),
        ));
    }
    Ok(())
}

/// Validate a user-requested ring budget against `[64 MiB, 256 MiB]` and host/memlock caps.
/// Returns `(effective_ring_bytes, slab_bytes)` with `effective_ring_bytes == 3 * slab_bytes`.
pub fn validate_ring_budget(requested_bytes: usize, caps: &TransportCapabilities) -> Result<(usize, usize)> {
    if !(MIN_RING_BYTES..=MAX_RING_BYTES).contains(&requested_bytes) {
        return Err(Error::InvalidArgument(format!(
            "weight_transport: ring budget {requested_bytes} bytes outside allowed [64 MiB, 256 MiB]"
        )));
    }
    let mut slab = requested_bytes.div_ceil(RING_SLOTS).next_multiple_of(RING_SLAB_ALIGN);
    let mut effective = slab.saturating_mul(RING_SLOTS);
    if effective > MAX_RING_BYTES {
        slab = (MAX_RING_BYTES / RING_SLOTS) & !(RING_SLAB_ALIGN - 1);
        effective = slab.saturating_mul(RING_SLOTS);
    }
    check_ring_host_caps(effective, caps)?;
    Ok((effective, slab))
}

/// Compute the default triple-buffered ring budget `(effective_ring_bytes, slab_bytes)` for `caps`.
pub fn default_ring_bytes_for(caps: &TransportCapabilities) -> Result<(usize, usize)> {
    validate_world_topology(caps.local_world_size, false)?;
    let mut target = match caps.host_ram_bytes {
        Some(ram) if ram < LOW_RAM_THRESHOLD_BYTES => LOW_RAM_RING_BYTES,
        _ => DEFAULT_RING_BYTES,
    };
    if caps.local_world_size > 1 {
        target = (target / caps.local_world_size).clamp(MIN_RING_BYTES, MAX_RING_BYTES);
    }
    if let Some(cap) = host_ring_ceiling(caps) {
        let cap_usize = usize::try_from(cap).unwrap_or(usize::MAX);
        if cap_usize < MIN_RING_BYTES {
            return Err(Error::Unsupported(format!(
                "weight_transport: host/memlock ceiling ({cap} bytes) below minimum ring budget ({MIN_RING_BYTES} bytes)"
            )));
        }
        target = target.min(cap_usize).clamp(MIN_RING_BYTES, MAX_RING_BYTES);
    }
    let mut slab = target.div_ceil(RING_SLOTS).next_multiple_of(RING_SLAB_ALIGN);
    let mut effective = slab.saturating_mul(RING_SLOTS);
    if let Some(cap) = host_ring_ceiling(caps) {
        let cap_usize = usize::try_from(cap).unwrap_or(usize::MAX).min(MAX_RING_BYTES);
        if effective > cap_usize {
            slab = (cap_usize / RING_SLOTS) & !(RING_SLAB_ALIGN - 1);
            effective = slab.saturating_mul(RING_SLOTS);
        }
    } else if effective > MAX_RING_BYTES {
        slab = (MAX_RING_BYTES / RING_SLOTS) & !(RING_SLAB_ALIGN - 1);
        effective = slab.saturating_mul(RING_SLOTS);
    }
    if effective < MIN_RING_BYTES {
        return Err(Error::Unsupported(format!(
            "weight_transport: aligned ring budget ({effective} bytes) below minimum ({MIN_RING_BYTES} bytes)"
        )));
    }
    Ok((effective, slab))
}

fn host_ring_ceiling(caps: &TransportCapabilities) -> Option<u64> {
    let quarter_ram = caps.host_ram_bytes.filter(|&r| r > 0).map(|r| r / 4);
    match (caps.rlimit_memlock_bytes, quarter_ram) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn check_ring_host_caps(ring_bytes: usize, caps: &TransportCapabilities) -> Result<()> {
    let req = ring_bytes as u64;
    if let Some(memlock) = caps.rlimit_memlock_bytes
        && req > memlock
    {
        return Err(Error::Unsupported(format!(
            "weight_transport: ring budget {ring_bytes} bytes exceeds RLIMIT_MEMLOCK ({memlock} bytes)"
        )));
    }
    if let Some(ram) = caps.host_ram_bytes
        && ram > 0
        && req > ram / 4
    {
        return Err(Error::Unsupported(format!(
            "weight_transport: ring budget {ring_bytes} bytes exceeds 25% of host RAM ({} bytes)",
            ram / 4
        )));
    }
    Ok(())
}

/// Resolve the active [`TransportTier`] from `policy`, `caps`, and fd-probed `shard_is_ram_backed`.
pub fn resolve_tier(
    policy: TransportPolicy,
    caps: &TransportCapabilities,
    shard_is_ram_backed: bool,
) -> Result<TransportTier> {
    validate_world_topology(caps.local_world_size, false)?;
    if !caps.os_page_size.is_power_of_two() || caps.os_page_size < crate::filemap::MIN_OS_PAGE_BYTES {
        return Err(Error::Unsupported(format!(
            "weight_transport: unsupported OS page size {}",
            caps.os_page_size
        )));
    }
    let uma_ready = caps.unified_memory && caps.coherent_host_map;
    match policy {
        TransportPolicy::UmaOnly => {
            if uma_ready {
                Ok(TransportTier::UmaCoherent)
            } else {
                Err(Error::Unsupported(
                    "weight_transport: UmaOnly requested without coherent unified memory".into(),
                ))
            }
        }
        TransportPolicy::TmpfsStrict => {
            if shard_is_ram_backed {
                Ok(TransportTier::TmpfsDirectDma)
            } else {
                Err(Error::Unsupported(
                    "weight_transport: TmpfsStrict requested for a non-tmpfs/ramfs shard".into(),
                ))
            }
        }
        TransportPolicy::TmpfsPrefer => {
            if shard_is_ram_backed {
                Ok(TransportTier::TmpfsDirectDma)
            } else {
                let (ring_bytes, _) = default_ring_bytes_for(caps)?;
                Ok(TransportTier::StagedPinnedRing {
                    ring_bytes,
                    slots: RING_SLOTS,
                    io_uring_active: caps.io_uring_available,
                    gds_active: caps.cufile_gds_available,
                })
            }
        }
        TransportPolicy::StagedPinned { ring_bytes, allow_gds } => {
            let (effective, _) = match ring_bytes {
                Some(req) => validate_ring_budget(req, caps)?,
                None => default_ring_bytes_for(caps)?,
            };
            Ok(TransportTier::StagedPinnedRing {
                ring_bytes: effective,
                slots: RING_SLOTS,
                io_uring_active: caps.io_uring_available,
                gds_active: allow_gds && caps.cufile_gds_available,
            })
        }
        TransportPolicy::Auto => {
            if uma_ready {
                Ok(TransportTier::UmaCoherent)
            } else if shard_is_ram_backed {
                Ok(TransportTier::TmpfsDirectDma)
            } else {
                let (ring_bytes, _) = default_ring_bytes_for(caps)?;
                Ok(TransportTier::StagedPinnedRing {
                    ring_bytes,
                    slots: RING_SLOTS,
                    io_uring_active: caps.io_uring_available,
                    gds_active: caps.cufile_gds_available,
                })
            }
        }
    }
}

/// Round `[file_offset, file_offset + chunk_len)` outward to `block_align` (clamped to `file_len`).
/// Returns `(aligned_offset, read_len, head_pad)` so the caller reads `read_len` bytes starting at
/// `aligned_offset` into an aligned slab and slices `[head_pad..head_pad + chunk_len]`.
pub fn outward_align_window(
    file_offset: u64,
    chunk_len: usize,
    file_len: u64,
    block_align: usize,
) -> Result<(u64, usize, usize)> {
    if !block_align.is_power_of_two() || block_align == 0 {
        return Err(Error::InvalidArgument(format!("invalid block alignment {block_align}")));
    }
    let end = file_offset
        .checked_add(chunk_len as u64)
        .ok_or_else(|| Error::Io(format!("read offset overflow at {file_offset} + {chunk_len}")))?;
    if end > file_len {
        return Err(Error::Io(format!(
            "unexpected EOF: requested [{file_offset}, {end}) past shard length {file_len}"
        )));
    }
    if chunk_len == 0 {
        return Ok((file_offset, 0, 0));
    }
    let align_u64 = block_align as u64;
    let aligned_off = file_offset & !(align_u64 - 1);
    let head_pad = usize::try_from(file_offset - aligned_off)
        .map_err(|_| Error::Internal("head_pad overflow".into()))?;
    let aligned_end = end.div_ceil(align_u64).saturating_mul(align_u64).min(file_len);
    let read_len = usize::try_from(aligned_end - aligned_off)
        .map_err(|_| Error::Allocation { bytes: chunk_len })?;
    Ok((aligned_off, read_len, head_pad))
}

/// Outward-aligned `O_DIRECT`-safe window preserving an unclamped block-multiple
/// `direct_read_len` alongside the EOF-clamped `valid_bytes` count.
pub fn outward_align_direct_window(
    file_offset: u64,
    chunk_len: usize,
    file_len: u64,
    block_align: usize,
) -> Result<DirectReadWindow> {
    sys::scatter::outward_align_direct_window(file_offset, chunk_len, file_len, block_align)
}

/// Opened weight shard descriptor supporting positional reads and optional read-only mapping.
pub trait WeightShard: Send + Sync {
    fn path(&self) -> &Path;
    fn byte_len(&self) -> u64;
    fn is_ram_backed(&self) -> bool;
    fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()>;
    fn read_only_map(&self) -> Option<&Arc<ReadOnlyMap>>;
    fn file(&self) -> Option<&File>;
}

/// Standard OS file-backed [`WeightShard`] (non-blocking open, fd-based `fstatfs` probe).
pub struct OsWeightShard {
    path: PathBuf,
    file: File,
    byte_len: u64,
    ram_backed: bool,
    ro_map: Option<Arc<ReadOnlyMap>>,
}

impl OsWeightShard {
    /// Open `path` without faulting tensor pages, probing `fstatfs` on its fd.
    pub fn open(path: &Path, streaming_bypass_cache: bool, try_map_ro: bool) -> Result<Self> {
        let file = sys::fs::open_read_nonblock(path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| Error::Io(format!("{}: stat: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(Error::Io(format!("{}: not a regular file", path.display())));
        }
        let byte_len = meta.len();
        let ram_backed = sys::is_tmpfs_or_ramfs(&file).unwrap_or(false);
        if streaming_bypass_cache {
            let _ = kernels::metal::set_file_nocache(&file, true);
        }
        let ro_map = if try_map_ro && byte_len > 0 {
            ReadOnlyMap::map_file(&file).ok().map(Arc::new)
        } else {
            None
        };
        Ok(Self { path: path.to_path_buf(), file, byte_len, ram_backed, ro_map })
    }
}

impl WeightShard for OsWeightShard {
    fn path(&self) -> &Path {
        &self.path
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn is_ram_backed(&self) -> bool {
        self.ram_backed
    }
    fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        let len = dst.len();
        let end = file_offset
            .checked_add(len as u64)
            .ok_or_else(|| Error::Io(format!("read offset overflow at {file_offset} + {len}")))?;
        if end > self.byte_len {
            return Err(Error::Io(format!(
                "unexpected EOF at offset {file_offset} (requested {len} bytes, shard len {})",
                self.byte_len
            )));
        }
        sys::fs::read_exact_at(&self.file, dst, file_offset).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                Error::Io(format!("unexpected EOF at offset {file_offset} (requested {len} bytes)"))
            } else {
                Error::Io(format!("{}: {e}", self.path.display()))
            }
        })
    }
    fn read_only_map(&self) -> Option<&Arc<ReadOnlyMap>> {
        self.ro_map.as_ref()
    }
    fn file(&self) -> Option<&File> {
        Some(&self.file)
    }
}

/// One scatter-read request for [`WeightTransport::read_batch_pinned`].
pub struct BatchReadOp<'a> {
    pub shard: &'a dyn WeightShard,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Guard owning staged batch-read buffers (releases ring accounting on drop).
pub struct PinnedBatchGuard {
    buffers: Vec<Vec<u8>>,
    _lease: Option<backends::RingSlotLease>,
}

impl PinnedBatchGuard {
    fn new(buffers: Vec<Vec<u8>>, lease: Option<backends::RingSlotLease>) -> Self {
        Self { buffers, _lease: lease }
    }

    /// Staged read slices in the exact caller-requested order.
    pub fn slices(&self) -> &[Vec<u8>] {
        &self.buffers
    }
}

/// Pending synchronization/drain hook held by [`FutureTensor`] or [`TransferTicket`].
struct PendingDrain {
    drain: Option<Box<dyn FnOnce() -> Result<()> + Send>>,
    _lease: Option<backends::RingSlotLease>,
}

impl PendingDrain {
    fn complete(&mut self) -> Result<()> {
        let res = match self.drain.take() {
            Some(f) => f(),
            None => Ok(()),
        };
        self._lease = None;
        res
    }
}

impl Drop for PendingDrain {
    fn drop(&mut self) {
        if let Some(f) = self.drain.take() {
            let _ = f();
        }
        self._lease = None;
    }
}

/// Completion handle for an asynchronously staged tensor (`FutureTensor` semantics).
///
/// Dropping a `FutureTensor` before [`FutureTensor::wait`] synchronously drains its pending
/// transfer before freeing destination [`Storage`] or releasing any pinned ring slab.
#[must_use = "call wait(), wait_planes(), or bind_to_compute_stream() before consuming the tensor storage"]
pub struct FutureTensor {
    // Field drop order is significant: `pending` MUST be declared before `qs`/`meta` so Rust
    // synchronously drains any in-flight transfer before dropping destination `Storage`.
    pending: Option<PendingDrain>,
    qs: Option<Arc<Storage>>,
    meta: Option<Arc<Storage>>,
}

/// Alias matching the master plan's `FutureWeight` name.
pub type FutureWeight = FutureTensor;

impl FutureTensor {
    fn ready(qs: Arc<Storage>, meta: Option<Arc<Storage>>) -> Self {
        Self { pending: None, qs: Some(qs), meta }
    }

    /// Construct a `FutureTensor` with a deferred completion hook (exercises DMA-safe drop).
    pub fn with_pending_drain(
        qs: Arc<Storage>,
        meta: Option<Arc<Storage>>,
        drain: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Self {
        Self {
            pending: Some(PendingDrain { drain: Some(Box::new(drain)), _lease: None }),
            qs: Some(qs),
            meta,
        }
    }

    #[cfg(test)]
    fn with_lease_and_drain(
        qs: Arc<Storage>,
        lease: backends::RingSlotLease,
        drain: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Self {
        Self {
            pending: Some(PendingDrain { drain: Some(Box::new(drain)), _lease: Some(lease) }),
            qs: Some(qs),
            meta: None,
        }
    }

    /// Block until disk I/O + device copy complete and return ready `Storage`.
    pub fn wait(mut self) -> Result<Arc<Storage>> {
        if let Some(mut p) = self.pending.take() {
            p.complete()?;
        }
        self.qs.take().ok_or_else(|| Error::Internal("FutureTensor already consumed".into()))
    }

    /// For split-plane repacked weights `(qs, meta)`: await both planes.
    pub fn wait_planes(mut self) -> Result<(Arc<Storage>, Option<Arc<Storage>>)> {
        if let Some(mut p) = self.pending.take() {
            p.complete()?;
        }
        let qs = self.qs.take().ok_or_else(|| Error::Internal("FutureTensor already consumed".into()))?;
        Ok((qs, self.meta.take()))
    }

    /// Bind completion to the compute stream (immediate drain on UMA & CPU-stub).
    pub fn bind_to_compute_stream(self) -> Result<Arc<Storage>> {
        self.wait()
    }
}

/// Completion handle for [`WeightTransport::stream_into_storage_async`].
/// Dropping before [`TransferTicket::wait`] synchronously drains any in-flight transfer.
#[must_use = "call wait() or bind_to_compute_stream() before reading written storage"]
pub struct TransferTicket {
    pending: Option<PendingDrain>,
}

impl TransferTicket {
    fn ready() -> Self {
        Self { pending: None }
    }

    /// Construct a `TransferTicket` with a deferred drain hook.
    pub fn with_pending_drain(drain: impl FnOnce() -> Result<()> + Send + 'static) -> Self {
        Self { pending: Some(PendingDrain { drain: Some(Box::new(drain)), _lease: None }) }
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

/// Backend-agnostic weight & offload transport interface.
pub trait WeightTransport: Send + Sync {
    fn tier(&self) -> TransportTier;
    fn capabilities(&self) -> &TransportCapabilities;
    fn metrics(&self) -> TransportMetricsSnapshot;

    fn open_shard(&self, path: &Path, streaming_bypass_cache: bool) -> Result<Arc<dyn WeightShard>>;

    fn load_tensor_async(
        &self,
        shard: &dyn WeightShard,
        span: TensorByteSpan,
        transform: StagingTransform<'_>,
        device: TargetDevice,
    ) -> Result<FutureTensor>;

    fn stream_into_storage_async(
        &self,
        dst: &mut Storage,
        dst_off: usize,
        shard: &dyn WeightShard,
        file_offset: u64,
        byte_len: usize,
        transform: StagingTransform<'_>,
    ) -> Result<TransferTicket>;

    fn read_batch_pinned(&self, ops: &[BatchReadOp<'_>]) -> Result<PinnedBatchGuard>;
}

/// Local single-node multi-GPU collective weight loader (`world_size` in `2..=8`; RDMA deferred).
pub trait CollectiveWeightBroadcaster: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn verify_shard_consensus(&self, shard_digest: [u8; 32], byte_len: u64) -> Result<()>;
    fn load_replicated_tensor_async(
        &self,
        transport: &dyn WeightTransport,
        shard: &dyn WeightShard,
        span: TensorByteSpan,
        transform: StagingTransform<'_>,
        dst: &mut Storage,
    ) -> Result<TransferTicket>;
}
