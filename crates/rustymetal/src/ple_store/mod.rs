//! Shared NVMe SSD-backed lookup subsystem (`ple_store`) for 1-gram Per-Layer Embeddings (PLE) and
//! multi-head hashed N-gram Conditional Memory (`Engram`) (`docs/FP_CONTRACT_SSD_OFFLOAD.md`).

#![deny(unsafe_code)]

pub mod addressing;
pub mod cache_2q;
pub mod overlay;
pub mod prefetch;
pub mod shard_resolver;

pub use addressing::{
    AddressingError, AddressingScheme, EngramContextCursor, HashedNgramConfig, MAX_ENGRAM_HISTORY,
    PleAddressResolver,
};
pub use cache_2q::{DEFAULT_PLE_CACHE_BYTES, PleRowCache2Q, RowKey, RowWords};
pub use overlay::{
    MAX_PLE_OVERLAY_ROWS, PleIdentity, apply_overlay_entries, hash_ple_shard_header,
    offload_format_ggml_name, offload_format_is_dense_float, restore_overlay_entries,
    validate_ple_damp,
};
pub use prefetch::{
    PLE_PREFETCH_WORKERS, PlePrefetchPool, PreadFile, TableBinding, should_enable_ple_f_nocache,
    try_enable_nocache,
};
pub(crate) use shard_resolver::{read_ple_override_names, validate_absent_ple_split_names};
pub use shard_resolver::{
    PleTensorDescriptor, descriptor_from_gguf, is_ple_table_tensor_name, parse_engram_metadata,
    ple_only_tensor_table_id, resolve_external_overrides, validate_absent_ple_split,
    validate_ple_scale,
};

use crate::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Single-method random-access byte source for `PlePrefetchPool` (`FileExt::read_exact_at` or test slice).
pub trait RandomAccessBlob: Send + Sync {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()>;

    /// Total byte length of this blob when known (used to report exact `got` bytes on short reads).
    fn byte_len(&self) -> Option<u64> {
        None
    }
}

/// In-memory [`RandomAccessBlob`] for synthetic and fault-injection tests.
pub struct MemoryBlob { data: Arc<[u8]>, label: String }
impl MemoryBlob {
    pub fn new(data: impl Into<Arc<[u8]>>, label: impl Into<String>) -> Self { Self { data: data.into(), label: label.into() } }
}
impl RandomAccessBlob for MemoryBlob {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match usize::try_from(offset).ok().and_then(|o| o.checked_add(dst.len())).and_then(|e| self.data.get(e - dst.len()..e)) {
            Some(s) => { dst.copy_from_slice(s); Ok(()) }
            None => Err(Error::Io(format!("offload: external shard {}: truncated read at offset {offset} (expected {} bytes)", self.label, dst.len()))),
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
    DimensionOverflow { table_id: u16, row: u64, col_cursor: usize, seg_cols: usize, total_out_cols: usize },
    UnknownTable { table_id: u16 },
    RowOutOfRange { row: u64, rows: usize },
    WorkerPanicked,
    Addressing(AddressingError),
    Backend(Error),
}

impl core::fmt::Display for PleStoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BatchAlreadyInFlight { batch_id } => write!(f, "offload: prefetch batch already in flight (batch_id={batch_id})"),
            Self::DimensionOverflow { table_id, row, col_cursor, seg_cols, total_out_cols } => write!(
                f,
                "offload: ple_store overflow (table={table_id}, row={row}, col_cursor={col_cursor}, seg_cols={seg_cols}, total_out_cols={total_out_cols})"
            ),
            Self::UnknownTable { table_id } => write!(f, "offload: unknown engram/PLE table_id {table_id}"),
            Self::RowOutOfRange { row, rows } => write!(f, "offload: engram row {row} out of table range {rows}"),
            Self::WorkerPanicked => write!(f, "offload: ple prefetch worker panicked"),
            Self::Addressing(e) => core::fmt::Display::fmt(e, f),
            Self::Backend(e) => core::fmt::Display::fmt(e, f),
        }
    }
}

impl From<PleStoreError> for Error {
    fn from(e: PleStoreError) -> Self {
        match e {
            PleStoreError::BatchAlreadyInFlight { .. } | PleStoreError::UnknownTable { .. } => Error::InvalidArgument(e.to_string()),
            PleStoreError::DimensionOverflow { .. } | PleStoreError::RowOutOfRange { .. } => Error::Format(e.to_string()),
            PleStoreError::WorkerPanicked => Error::Internal(e.to_string()),
            PleStoreError::Addressing(a) => a.into(),
            PleStoreError::Backend(b) => b,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_step_array(
    cache: &mut PleRowCache2Q,
    fresh: &BTreeMap<RowKey, RowWords>,
    saved_hits: &BTreeMap<RowKey, RowWords>,
    submitted_damps: &BTreeMap<RowKey, Option<f32>>,
    plan: &[(u16, Option<u64>, usize)],
    plan_elems: usize,
    shape: &[usize],
    dev: Device,
) -> Result<Array> {
    let total_elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::InvalidArgument("offload: ple_store output shape overflow".into()))?;
    if total_elems != plan_elems {
        return Err(Error::InvalidArgument(format!(
            "offload: ple_store output shape {shape:?} ({total_elems} elems) != planned {plan_elems}"
        )));
    }
    match cache.dtype() {
        Dtype::F32 => {
            let (mut out, mut off) = (vec![0.0f32; total_elems], 0usize);
            for &(tid, opt_row, seg_cols) in plan {
                let dst_seg = out.get_mut(off..off.saturating_add(seg_cols))
                    .ok_or_else(|| Error::Internal("offload: ple_store F32 segment out of bounds".into()))?;
                if let Some(r_idx) = opt_row {
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    if submitted_damps.get(&rk).copied().flatten() == Some(0.0) {
                        // Canonical `+0.0` across all dtypes without touching cached/raw words.
                        off += seg_cols;
                        continue;
                    }
                    let rw = if let Some(hit) = saved_hits.get(&rk) {
                        Some(hit)
                    } else if cache.contains_key(&rk) {
                        cache.get(rk)
                    } else {
                        fresh.get(&rk)
                    }
                    .ok_or_else(|| Error::Internal("offload: missing decoded F32 PLE row".into()))?;
                    let RowWords::B32(words) = rw else { return Err(Error::Internal("offload: mismatched cache dtype".into())); };
                    if words.len() != seg_cols {
                        return Err(Error::Internal(format!("offload: cached F32 row width {} != {seg_cols}", words.len())));
                    }
                    // Fractional overlay scaling was applied on decoded unrounded `f32` in the
                    // prefetch worker prior to the single `RowWords::from_f32_slice` store.
                    for (dst, &w) in dst_seg.iter_mut().zip(words.iter()) { *dst = f32::from_bits(w); }
                }
                off += seg_cols;
            }
            Array::from_slice(&out, shape, dev)
        }
        dt @ (Dtype::F16 | Dtype::BF16) => {
            let (mut out, mut off) = (vec![0u16; total_elems], 0usize);
            for &(tid, opt_row, seg_cols) in plan {
                let dst_seg = out.get_mut(off..off.saturating_add(seg_cols))
                    .ok_or_else(|| Error::Internal("offload: ple_store 16-bit segment out of bounds".into()))?;
                if let Some(r_idx) = opt_row {
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    if submitted_damps.get(&rk).copied().flatten() == Some(0.0) {
                        off += seg_cols;
                        continue;
                    }
                    let rw = if let Some(hit) = saved_hits.get(&rk) {
                        Some(hit)
                    } else if cache.contains_key(&rk) {
                        cache.get(rk)
                    } else {
                        fresh.get(&rk)
                    }
                    .ok_or_else(|| Error::Internal("offload: missing decoded 16-bit PLE row".into()))?;
                    let RowWords::B16(words) = rw else { return Err(Error::Internal("offload: mismatched cache dtype".into())); };
                    if words.len() != seg_cols {
                        return Err(Error::Internal(format!("offload: cached 16-bit row width {} != {seg_cols}", words.len())));
                    }
                    // Fractional overlay scaling was applied on decoded unrounded `f32` in the
                    // prefetch worker prior to the single destination-dtype `R_dt` store.
                    dst_seg.copy_from_slice(words);
                }
                off += seg_cols;
            }
            Array::from_bits16(&out, shape, dt, dev)
        }
        Dtype::U32 => Err(Error::InvalidArgument("PLE gather requires float dtype".into())),
    }
}

/// High-level streamed PLE/Engram store combining `TableBinding`s, `PlePrefetchPool`, and `PleRowCache2Q`.
pub struct StreamedPleStore {
    tables: BTreeMap<u16, TableBinding>,
    pool: PlePrefetchPool,
    cache: PleRowCache2Q,
    overlay: BTreeMap<RowKey, f32>,
    overlay_version: u64,
    cap_bytes: usize,
    pending_shape: Option<[usize; 3]>,
    pending_overlay_version: u64,
    pending_saved_hits: BTreeMap<RowKey, RowWords>,
}

impl StreamedPleStore {
    pub fn open(descs: BTreeMap<u16, PleTensorDescriptor>, cap_bytes: usize, dt: Dtype, system_free_ram_bytes: u64) -> Result<Self> {
        Self::open_with_nocache(descs, cap_bytes, dt, system_free_ram_bytes, false)
    }

    pub(crate) fn open_with_nocache(descs: BTreeMap<u16, PleTensorDescriptor>, cap_bytes: usize, dt: Dtype, system_free_ram_bytes: u64, require: bool) -> Result<Self> {
        let total_table_bytes: u64 = descs.values().fold(0u64, |a, d| a.saturating_add(d.table_bytes()));
        let mut tables = BTreeMap::new();
        for (tid, desc) in descs {
            let pread = if require {
                PreadFile::open_with_nocache(&desc.shard_path, true, true)?
            } else {
                PreadFile::open(&desc.shard_path, total_table_bytes, system_free_ram_bytes)?
            };
            tables.insert(tid, TableBinding { desc, blob: Arc::new(pread) });
        }
        Ok(Self {
            tables,
            pool: PlePrefetchPool::new()?,
            cache: PleRowCache2Q::new(cap_bytes, dt)?,
            overlay: BTreeMap::new(),
            overlay_version: 0,
            cap_bytes,
            pending_shape: None,
            pending_overlay_version: 0,
            pending_saved_hits: BTreeMap::new(),
        })
    }

    pub fn has_pending(&self) -> bool { self.pending_shape.is_some() }

    pub fn table_descriptor(&self, table_id: u16) -> Option<&PleTensorDescriptor> {
        self.tables.get(&table_id).map(|tb| &tb.desc)
    }

    pub fn overlay_len(&self) -> usize { self.overlay.len() }

    pub fn cache_contains(&self, key: &RowKey) -> bool { self.cache.contains_key(key) }

    pub fn apply_overlay(&mut self, table_id: u16, rows: &[u64], scale: f32) -> Result<Vec<(RowKey, Option<f32>)>> {
        let tb = self.tables.get(&table_id).ok_or(PleStoreError::UnknownTable { table_id })?;
        let is_dense = offload_format_is_dense_float(tb.desc.format);
        let name = offload_format_ggml_name(tb.desc.format);
        let undo = apply_overlay_entries(&mut self.overlay, table_id, tb.desc.rows, rows, scale, is_dense, &name)?;
        if !undo.is_empty() {
            let has_pending = self.pending_shape.is_some();
            for &(rk, _) in &undo {
                if has_pending
                    && !self.pending_saved_hits.contains_key(&rk)
                    && let Some(rw) = self.cache.peek(&rk)
                {
                    self.pending_saved_hits.insert(rk, rw.clone());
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
                    self.pending_saved_hits.insert(rk, rw.clone());
                }
                self.cache.invalidate(rk);
            }
            self.overlay_version = self.overlay_version.wrapping_add(1);
        }
    }

    pub fn submit_step(&mut self, requests: &[(u16, Option<u64>)], b: usize, t: usize, out_cols: usize, dt: Dtype) -> Result<()> {
        if let Some(batch_id) = self.pool.inflight_batch_id() {
            return Err(PleStoreError::BatchAlreadyInFlight { batch_id }.into());
        }
        if self.pending_shape.is_some() {
            return Err(PleStoreError::BatchAlreadyInFlight { batch_id: 0 }.into());
        }
        let tokens_len = b.checked_mul(t).filter(|&n| n > 0).ok_or(PleStoreError::DimensionOverflow {
            table_id: 0, row: 0, col_cursor: b, seg_cols: t, total_out_cols: out_cols,
        })?;
        if self.cache.dtype() != dt {
            self.cache = PleRowCache2Q::new(self.cap_bytes, dt)?;
        }
        self.pool.submit_step_with_overlay(&self.tables, &self.cache, &self.overlay, requests, tokens_len, out_cols)?;
        self.pending_shape = Some([b, t, out_cols]);
        self.pending_overlay_version = self.overlay_version;
        self.pending_saved_hits.clear();
        Ok(())
    }

    pub fn finish_step(&mut self, dev: Device) -> Result<Array> {
        let shape = self.pending_shape.take().ok_or_else(|| Error::InvalidArgument("offload: finish_step without pending_shape".into()))?;
        let saved_hits = core::mem::take(&mut self.pending_saved_hits);
        let allow_cache_insert = self.pending_overlay_version == self.overlay_version;
        Ok(self.pool.finish_step_with_overlay_snapshot(
            &mut self.cache,
            &self.overlay,
            &saved_hits,
            allow_cache_insert,
            &shape,
            dev,
        )?)
    }

    pub fn cancel_and_drain(&mut self) {
        self.pending_shape = None;
        self.pending_saved_hits.clear();
        self.pool.cancel_and_drain();
    }
}

pub(crate) const MAX_RESIDENT_PLE_BYTES: u64 = 8 << 30;

pub(crate) fn resident_ple_error(bytes: u64) -> crate::Error {
    crate::Error::Unsupported(format!("wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)"))
}
