//! Shared NVMe SSD-backed lookup subsystem (`ple_store`) for 1-gram Per-Layer Embeddings (PLE) and
//! multi-head hashed N-gram Conditional Memory (`Engram`) (`docs/FP_CONTRACT_SSD_OFFLOAD.md`).

#![deny(unsafe_code)]

pub mod addressing;
pub mod cache_2q;
pub mod dedupe;
pub mod layout;
mod ngram_plan;
pub mod overlay;
mod pread_file;
pub mod prefetch;
mod scatter_pool;
mod scatter_workers;
pub mod shard_resolver;
pub mod wtinylfu;
mod wtinylfu_shard;

pub use addressing::{
    AddressingError, AddressingScheme, BatchTokenPos, DeepSeekEngramLayerPlan, DeepSeekEngramPlan,
    EngramContextCursor, HashedNgramConfig, MAX_ENGRAM_HISTORY, NgramIndexPlan, PleAddressResolver,
    Qwen4PlePlan, StagedStepPlan, TokenStepKind,
};
pub use cache_2q::{DEFAULT_PLE_CACHE_BYTES, PleRowCache2Q, RowKey, RowWords};
pub use dedupe::{DedupeArena, RowOccurrence};
pub use layout::{
    PhysicalRowSpan, PlannedScatterBatch, RowReadFragment, ShardMap, TableExtent, TableLayout,
};
pub use overlay::{
    MAX_PLE_OVERLAY_ROWS, PleIdentity, apply_overlay_entries, hash_ple_shard_header,
    offload_format_ggml_name, offload_format_is_dense_float, restore_overlay_entries,
    validate_ple_damp,
};
#[cfg(all(test, target_os = "macos"))]
use pread_file::{map_darwin_scatter_open_result, select_darwin_cache_policy};
pub use prefetch::{
    PLE_PREFETCH_WORKERS, PlePrefetchPool, PreadFile, ScatterHookPoint, ScatterPanicHook,
    ScatterPrefetchPool, ScatterScheduleHook, StagedCacheCommit, TableBinding,
    should_enable_ple_f_nocache, try_enable_nocache,
};
pub(crate) use shard_resolver::{read_ple_override_names, validate_absent_ple_split_names};
pub use shard_resolver::{
    PleTensorDescriptor, descriptor_from_gguf, is_ple_table_tensor_name, parse_engram_metadata,
    ple_only_tensor_table_id, resolve_external_overrides, validate_absent_ple_split,
    validate_ple_scale,
};
#[cfg(test)]
pub(crate) use wtinylfu::CachePolicySnapshot;
pub use wtinylfu::{
    NARROW_SLAB_CELL_BYTES, ShardedRowCache, WTINYLFU_SHARDS, WTINYLFU_WAYS_PER_SET,
};

use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::sys::scatter::{ScatterBackendKind, ScatterReadBackend};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Single-method random-access byte source for legacy `PlePrefetchPool` (`FileExt::read_exact_at` or test slice).
pub trait RandomAccessBlob: Send + Sync {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()>;

    fn byte_len(&self) -> Option<u64> {
        None
    }
}

/// In-memory [`RandomAccessBlob`] for synthetic and fault-injection tests.
pub struct MemoryBlob {
    data: Arc<[u8]>,
    label: String,
}

impl MemoryBlob {
    pub fn new(data: impl Into<Arc<[u8]>>, label: impl Into<String>) -> Self {
        Self { data: data.into(), label: label.into() }
    }
}

impl RandomAccessBlob for MemoryBlob {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match usize::try_from(offset)
            .ok()
            .and_then(|o| o.checked_add(dst.len()))
            .and_then(|e| self.data.get(e - dst.len()..e))
        {
            Some(s) => {
                dst.copy_from_slice(s);
                Ok(())
            }
            None => Err(Error::Io(format!(
                "offload: external shard {}: truncated read at offset {offset} (expected {} bytes)",
                self.label,
                dst.len()
            ))),
        }
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
}

/// Typed errors emitted by `ple_store` operations.
#[derive(Debug)]
pub enum PleStoreError {
    BatchAlreadyInFlight { batch_id: u64 },
    DimensionOverflow {
        table_id: u16,
        row: u64,
        col_cursor: usize,
        seg_cols: usize,
        total_out_cols: usize,
    },
    UnknownTable { table_id: u16 },
    RowOutOfRange { row: u64, rows: usize },
    WorkerPanicked,
    Addressing(AddressingError),
    Backend(Error),
}

impl core::fmt::Display for PleStoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BatchAlreadyInFlight { batch_id } => {
                write!(f, "offload: prefetch batch already in flight (batch_id={batch_id})")
            }
            Self::DimensionOverflow {
                table_id,
                row,
                col_cursor,
                seg_cols,
                total_out_cols,
            } => write!(
                f,
                "offload: ple_store overflow (table={table_id}, row={row}, col_cursor={col_cursor}, seg_cols={seg_cols}, total_out_cols={total_out_cols})"
            ),
            Self::UnknownTable { table_id } => {
                write!(f, "offload: unknown engram/PLE table_id {table_id}")
            }
            Self::RowOutOfRange { row, rows } => {
                write!(f, "offload: engram row {row} out of table range {rows}")
            }
            Self::WorkerPanicked => write!(f, "offload: ple prefetch worker panicked"),
            Self::Addressing(e) => core::fmt::Display::fmt(e, f),
            Self::Backend(e) => core::fmt::Display::fmt(e, f),
        }
    }
}

impl From<PleStoreError> for Error {
    fn from(e: PleStoreError) -> Self {
        match e {
            PleStoreError::BatchAlreadyInFlight { .. } | PleStoreError::UnknownTable { .. } => {
                Error::InvalidArgument(e.to_string())
            }
            PleStoreError::DimensionOverflow { .. } | PleStoreError::RowOutOfRange { .. } => {
                Error::Format(e.to_string())
            }
            PleStoreError::WorkerPanicked => Error::Internal(e.to_string()),
            PleStoreError::Addressing(a) => a.into(),
            PleStoreError::Backend(b) => b,
        }
    }
}

pub(crate) use cache_2q::assemble_step_array;

pub(crate) fn array_from_packed_bytes(
    bytes: &[u8],
    dt: Dtype,
    shape: &[usize],
    dev: Device,
) -> Result<Array> {
    match dt {
        Dtype::F32 => {
            let vals: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Array::from_slice(&vals, shape, dev)
        }
        Dtype::F16 | Dtype::BF16 => {
            let bits: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Array::from_bits16(&bits, shape, dt, dev)
        }
        Dtype::U32 => Err(Error::InvalidArgument("PLE gather requires float dtype".into())),
    }
}

/// Staged packed output and deferred W-TinyLFU cache commit for [`StreamedPleStore`].
pub(crate) struct StagedPackedStep {
    pub dt: Dtype,
    pub shape: [usize; 3],
    pub bytes: Vec<u8>,
    pub cache_commit: Option<StagedCacheCommit>,
    pub overlay_version: u64,
}

/// High-level streamed PLE/Engram store combining `TableLayout`, `ScatterPrefetchPool`, and
/// 64-shard W-TinyLFU `ShardedRowCache`.
pub struct StreamedPleStore {
    descs: BTreeMap<u16, PleTensorDescriptor>,
    pool: ScatterPrefetchPool,
    cache: ShardedRowCache,
    overlay: BTreeMap<RowKey, f32>,
    overlay_version: u64,
    cap_bytes: usize,
    pending_shape: Option<[usize; 3]>,
    pending_overlay_version: u64,
    pending_saved_hits: BTreeMap<RowKey, RowWords>,
}

impl StreamedPleStore {
    pub fn open(
        descs: BTreeMap<u16, PleTensorDescriptor>,
        cap_bytes: usize,
        dt: Dtype,
        system_free_ram_bytes: u64,
    ) -> Result<Self> {
        Self::open_with_nocache(descs, cap_bytes, dt, system_free_ram_bytes, false)
    }

    pub(crate) fn open_with_nocache(
        descs: BTreeMap<u16, PleTensorDescriptor>,
        cap_bytes: usize,
        dt: Dtype,
        system_free_ram_bytes: u64,
        require: bool,
    ) -> Result<Self> {
        let total_table_bytes: u64 = descs
            .values()
            .fold(0u64, |a, d| a.saturating_add(d.table_bytes()));
        let shard_map = ShardMap::from_descriptors(&descs)?;
        let backend = pread_file::open_ple_scatter_backend(
            shard_map.paths(),
            total_table_bytes,
            system_free_ram_bytes,
            require,
        )?;
        Self::open_with_backend(descs, cap_bytes, dt, backend)
    }

    /// Construct a [`StreamedPleStore`] over an explicit [`ScatterReadBackend`] (used by tests and
    /// policy-aware openers).
    pub fn open_with_backend(
        descs: BTreeMap<u16, PleTensorDescriptor>,
        cap_bytes: usize,
        dt: Dtype,
        backend: Box<dyn ScatterReadBackend>,
    ) -> Result<Self> {
        let shard_count = backend.shard_count();
        let mut verified_lens = Vec::with_capacity(shard_count);
        for idx in 0..shard_count {
            let len = backend.shard_len(idx).ok_or_else(|| {
                Error::Format(format!("offload: scatter backend missing shard_len({idx})"))
            })?;
            verified_lens.push(len);
        }
        let layout = TableLayout::from_descriptors(&descs, Some(&verified_lens))?;
        let pool = ScatterPrefetchPool::new(backend, layout)?;
        let cache = ShardedRowCache::with_budget_bytes(cap_bytes, dt)?;
        Ok(Self {
            descs,
            pool,
            cache,
            overlay: BTreeMap::new(),
            overlay_version: 0,
            cap_bytes,
            pending_shape: None,
            pending_overlay_version: 0,
            pending_saved_hits: BTreeMap::new(),
        })
    }

    pub fn has_pending(&self) -> bool {
        self.pending_shape.is_some()
    }

    pub fn backend_kind(&self) -> ScatterBackendKind {
        self.pool.backend_kind()
    }

    pub fn table_descriptor(&self, table_id: u16) -> Option<&PleTensorDescriptor> {
        self.descs.get(&table_id)
    }

    pub fn overlay_len(&self) -> usize {
        self.overlay.len()
    }

    pub fn cache_contains(&self, key: &RowKey) -> bool {
        self.cache.contains_key(key)
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache.hits()
    }

    pub fn cache_misses(&self) -> u64 {
        self.cache.misses()
    }

    pub fn cache_bytes_used(&self) -> usize {
        self.cache.bytes_used()
    }

    pub fn cache_total_footprint_bytes(&self) -> usize {
        self.cache.total_footprint_bytes()
    }

    #[cfg(test)]
    pub(crate) fn cache_policy_snapshot_for_test(&self) -> CachePolicySnapshot {
        self.cache.policy_snapshot_for_test()
    }

    #[doc(hidden)]
    pub fn set_panic_hook(&self, hook: ScatterPanicHook) {
        self.pool.set_panic_hook(hook);
    }

    #[doc(hidden)]
    pub fn set_schedule_hook(&self, hook: Option<ScatterScheduleHook>) {
        self.pool.set_schedule_hook(hook);
    }

    #[doc(hidden)]
    pub fn ring_in_flight_flags(&self) -> [bool; crate::ple_ring::RING_SLOTS] {
        self.pool.ring_in_flight_flags()
    }

    pub fn apply_overlay(
        &mut self,
        table_id: u16,
        rows: &[u64],
        scale: f32,
    ) -> Result<Vec<(RowKey, Option<f32>)>> {
        let desc = self
            .descs
            .get(&table_id)
            .ok_or(PleStoreError::UnknownTable { table_id })?;
        let is_dense = offload_format_is_dense_float(desc.format);
        let name = offload_format_ggml_name(desc.format);
        let undo =
            apply_overlay_entries(&mut self.overlay, table_id, desc.rows, rows, scale, is_dense, &name)?;
        if !undo.is_empty() {
            let has_pending = self.pending_shape.is_some();
            for &(rk, _) in &undo {
                if has_pending
                    && !self.pending_saved_hits.contains_key(&rk)
                    && let Some(rw) = self.cache.peek(&rk)
                {
                    self.pending_saved_hits.insert(rk, rw);
                }
                self.cache.invalidate(rk);
            }
            self.overlay_version = self.overlay_version.wrapping_add(1);
        }
        Ok(undo)
    }

    pub fn restore_overlay(&mut self, prev: &[(RowKey, Option<f32>)]) {
        restore_overlay_entries(&mut self.overlay, prev);
        if !prev.is_empty() {
            let has_pending = self.pending_shape.is_some();
            for &(rk, _) in prev {
                if has_pending
                    && !self.pending_saved_hits.contains_key(&rk)
                    && let Some(rw) = self.cache.peek(&rk)
                {
                    self.pending_saved_hits.insert(rk, rw);
                }
                self.cache.invalidate(rk);
            }
            self.overlay_version = self.overlay_version.wrapping_add(1);
        }
    }

    pub fn submit_step(
        &mut self,
        requests: &[(u16, Option<u64>)],
        b: usize,
        t: usize,
        out_cols: usize,
        dt: Dtype,
    ) -> Result<()> {
        if let Some(batch_id) = self.pool.inflight_batch_id() {
            return Err(PleStoreError::BatchAlreadyInFlight { batch_id }.into());
        }
        if self.pending_shape.is_some() {
            return Err(PleStoreError::BatchAlreadyInFlight { batch_id: 0 }.into());
        }
        let tokens_len = b.checked_mul(t).filter(|&n| n > 0).ok_or(
            PleStoreError::DimensionOverflow {
                table_id: 0,
                row: 0,
                col_cursor: b,
                seg_cols: t,
                total_out_cols: out_cols,
            },
        )?;
        if self.cache.dtype() != dt {
            self.cache = ShardedRowCache::with_budget_bytes(self.cap_bytes, dt)?;
        }
        self.pool
            .submit_step_with_overlay(&self.cache, &self.overlay, requests, tokens_len, out_cols)?;
        self.pending_shape = Some([b, t, out_cols]);
        self.pending_overlay_version = self.overlay_version;
        self.pending_saved_hits.clear();
        Ok(())
    }

    pub fn finish_step(&mut self, dev: Device) -> Result<Array> {
        let staged = self.finish_step_staged()?;
        let arr = array_from_packed_bytes(&staged.bytes, staged.dt, &staged.shape, dev)?;
        self.commit_staged_cache(staged.cache_commit, staged.overlay_version);
        Ok(arr)
    }

    pub(crate) fn finish_step_staged(&mut self) -> Result<StagedPackedStep> {
        let shape = self.pending_shape.take().ok_or_else(|| {
            Error::InvalidArgument("offload: finish_step without pending_shape".into())
        })?;
        let saved_hits = core::mem::take(&mut self.pending_saved_hits);
        let overlay_version = self.pending_overlay_version;
        let allow_cache_commit = overlay_version == self.overlay_version;
        let (dt, bytes, cache_commit) =
            self.pool
                .finish_step_staged(&self.cache, &saved_hits, allow_cache_commit, &shape)?;
        Ok(StagedPackedStep { dt, shape, bytes, cache_commit, overlay_version })
    }

    pub(crate) fn commit_staged_cache(
        &mut self,
        staged: Option<StagedCacheCommit>,
        submitted_ver: u64,
    ) {
        if submitted_ver == self.overlay_version
            && let Some(commit) = staged
        {
            commit.commit(&mut self.cache, &self.overlay);
        }
    }

    pub fn cancel_and_drain(&mut self) {
        self.pending_shape = None;
        self.pending_saved_hits.clear();
        self.pool.cancel_and_drain();
    }
}

pub(crate) const MAX_RESIDENT_PLE_BYTES: u64 = 8 << 30;

pub(crate) fn resident_ple_error(bytes: u64) -> crate::Error {
    crate::Error::Unsupported(format!(
        "wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)"
    ))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_rework.rs"]
mod tests_rework;
