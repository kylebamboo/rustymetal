//! Two-slot `HostVecRingChannel`-pipelined scatter prefetcher (`ScatterPrefetchPool`) driving
//! `kernels::metal::sys::scatter::ScatterReadBackend` with `DedupeArena` and `TableLayout`.

#![deny(unsafe_code)]

use super::cache_2q::{RowKey, RowWords};
use super::dedupe::DedupeArena;
use super::layout::TableLayout;
use super::scatter_workers::{
    ReadyWave, ScatterShared, SharedSync, build_planned_waves, decode_consumer_loop,
    io_producer_loop,
};
use super::wtinylfu::ShardedRowCache;
use super::PleStoreError;
use crate::ple_ring::{
    HostVecRingChannel, RING_SLOTS, TableRingChannel, write_canonical_zero_span,
    write_u16_words_le, write_u32_words_le,
};
use crate::{Dtype, Error, Result};
use kernels::metal::sys::scatter::{ScatterBackendKind, ScatterReadBackend};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// Optional deterministic fault-injection mode for worker-panic recovery tests.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScatterPanicHook {
    None,
    PanicInIo,
    PanicInDecode,
}

/// Optional deterministic schedule-interleaving hook points for concurrency regression tests.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScatterHookPoint {
    IoAfterProbeBusy,
    DecodeBeforeAcquire,
    DecodeAfterReleaseNotify,
}

#[doc(hidden)]
pub type ScatterScheduleHook = Arc<dyn Fn(ScatterHookPoint) + Send + Sync>;

/// Staged W-TinyLFU recency/sketch/admission commit deferred until output publication succeeds and
/// the store's overlay version still matches the submitted step.
pub struct StagedCacheCommit {
    dt: Dtype,
    hits: Vec<RowKey>,
    miss_count: u64,
    misses: Vec<(RowKey, RowWords)>,
    submitted_damps: BTreeMap<RowKey, Option<f32>>,
}

impl StagedCacheCommit {
    pub fn commit(self, cache: &mut ShardedRowCache, overlay: &BTreeMap<RowKey, f32>) {
        if cache.dtype() != self.dt {
            return;
        }
        for rk in self.hits {
            let _ = cache.record_hit(rk);
        }
        cache.record_misses_count(self.miss_count);
        let valid_misses = self.misses.into_iter().filter(|(rk, _)| {
            overlay.get(rk).copied().map(f32::to_bits)
                == self
                    .submitted_damps
                    .get(rk)
                    .copied()
                    .flatten()
                    .map(f32::to_bits)
        });
        cache.insert_sorted_misses(valid_misses);
    }
}

struct ScatterInflightStep {
    batch_id: u64,
    plan_elems: usize,
    dt: Dtype,
    submitted_damps: BTreeMap<RowKey, Option<f32>>,
    expected_waves: usize,
}

/// Pipelined 2-slot scatter prefetcher (`1` I/O producer + `1` decode consumer + `HostVecRingChannel`).
pub struct ScatterPrefetchPool {
    shared: Arc<SharedSync>,
    ring: Arc<Mutex<HostVecRingChannel>>,
    io_worker: Option<JoinHandle<()>>,
    decode_worker: Option<JoinHandle<()>>,
    layout: TableLayout,
    dedupe: DedupeArena,
    backend_kind: ScatterBackendKind,
    next_batch_id: u64,
    inflight: Option<ScatterInflightStep>,
}

impl ScatterPrefetchPool {
    pub fn new(backend: Box<dyn ScatterReadBackend>, layout: TableLayout) -> Result<Self> {
        let backend_kind = backend.kind();
        let shard_paths: Vec<String> = layout
            .shards()
            .paths()
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let shared: Arc<SharedSync> = Arc::new((
            Mutex::new(ScatterShared {
                shutdown: false,
                cancelled: false,
                worker_panicked: false,
                alive_workers: 0,
                io_in_progress: 0,
                decode_in_progress: 0,
                pending_io: VecDeque::new(),
                pending_decode: VecDeque::new(),
                wave_results: Vec::new(),
                first_error: None,
                ring_release_seq: 0,
                panic_hook: ScatterPanicHook::None,
                schedule_hook: None,
            }),
            Condvar::new(),
            Condvar::new(),
            Condvar::new(),
        ));
        let ring = Arc::new(Mutex::new(HostVecRingChannel::new(0)));

        let sh_io = Arc::clone(&shared);
        let ring_io = Arc::clone(&ring);
        sh_io.0.lock().unwrap_or_else(PoisonError::into_inner).alive_workers += 1;
        let io_worker = std::thread::Builder::new()
            .name("rmx-ple-scatter-io".into())
            .spawn(move || io_producer_loop(sh_io, ring_io, backend, shard_paths))
            .map_err(|e| {
                shared.0.lock().unwrap_or_else(PoisonError::into_inner).alive_workers -= 1;
                Error::Io(format!("offload: spawn scatter io worker: {e}"))
            })?;

        let sh_dec = Arc::clone(&shared);
        let ring_dec = Arc::clone(&ring);
        sh_dec.0.lock().unwrap_or_else(PoisonError::into_inner).alive_workers += 1;
        let decode_worker = match std::thread::Builder::new()
            .name("rmx-ple-scatter-dec".into())
            .spawn(move || decode_consumer_loop(sh_dec, ring_dec))
        {
            Ok(h) => h,
            Err(e) => {
                {
                    let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                    st.alive_workers -= 1;
                    st.shutdown = true;
                    shared.1.notify_all();
                }
                let _ = io_worker.join();
                return Err(Error::Io(format!("offload: spawn scatter decode worker: {e}")));
            }
        };

        Ok(Self {
            shared,
            ring,
            io_worker: Some(io_worker),
            decode_worker: Some(decode_worker),
            layout,
            dedupe: DedupeArena::new(),
            backend_kind,
            next_batch_id: 1,
            inflight: None,
        })
    }

    pub const fn backend_kind(&self) -> ScatterBackendKind { self.backend_kind }
    pub fn layout(&self) -> &TableLayout { &self.layout }
    pub fn inflight_batch_id(&self) -> Option<u64> { self.inflight.as_ref().map(|s| s.batch_id) }

    #[doc(hidden)]
    pub fn set_panic_hook(&self, hook: ScatterPanicHook) {
        self.shared.0.lock().unwrap_or_else(PoisonError::into_inner).panic_hook = hook;
    }

    #[doc(hidden)]
    pub fn set_schedule_hook(&self, hook: Option<ScatterScheduleHook>) {
        self.shared
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .schedule_hook = hook;
    }

    #[doc(hidden)]
    pub fn ring_in_flight_flags(&self) -> [bool; RING_SLOTS] {
        self.ring.lock().unwrap_or_else(PoisonError::into_inner).slot_in_flight_flags()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_step_with_overlay(
        &mut self,
        cache: &ShardedRowCache,
        overlay: &BTreeMap<RowKey, f32>,
        requests: &[(u16, Option<u64>)],
        tokens_len: usize,
        total_out_cols: usize,
    ) -> core::result::Result<u64, PleStoreError> {
        if let Some(inf) = &self.inflight {
            return Err(PleStoreError::BatchAlreadyInFlight { batch_id: inf.batch_id });
        }
        if tokens_len == 0 || requests.is_empty() || !requests.len().is_multiple_of(tokens_len) {
            return Err(PleStoreError::DimensionOverflow {
                table_id: 0,
                row: 0,
                col_cursor: requests.len(),
                seg_cols: tokens_len,
                total_out_cols,
            });
        }
        let plan_elems = tokens_len.checked_mul(total_out_cols).ok_or(
            PleStoreError::DimensionOverflow {
                table_id: 0,
                row: 0,
                col_cursor: tokens_len,
                seg_cols: total_out_cols,
                total_out_cols,
            },
        )?;

        self.dedupe.reset();
        let mut submitted_damps = BTreeMap::<RowKey, Option<f32>>::new();
        let mut miss_keys = Vec::<RowKey>::new();
        let reqs_per_tok = requests.len() / tokens_len;
        let mut tok_base_elem = 0usize;

        for tok_reqs in requests.chunks_exact(reqs_per_tok) {
            let mut col_cursor = 0usize;
            for &(tid, opt_row) in tok_reqs {
                let ext = self
                    .layout
                    .table(tid)
                    .ok_or(PleStoreError::UnknownTable { table_id: tid })?;
                let seg_cols = ext.cols;
                let next_col = col_cursor
                    .checked_add(seg_cols)
                    .filter(|&e| e <= total_out_cols)
                    .ok_or(PleStoreError::DimensionOverflow {
                        table_id: tid,
                        row: opt_row.unwrap_or(0),
                        col_cursor,
                        seg_cols,
                        total_out_cols,
                    })?;
                let dst_elem_offset = tok_base_elem + col_cursor;
                if let Some(r_idx) = opt_row {
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    let _ = self.layout.resolve_physical(rk)?;
                    let damp = overlay.get(&rk).copied();
                    submitted_damps.entry(rk).or_insert(damp);
                    if damp == Some(0.0) {
                        self.dedupe.record_zero_span(dst_elem_offset, seg_cols);
                    } else {
                        let prev_unique = self.dedupe.unique_len();
                        let _ = self.dedupe.record_live(rk, dst_elem_offset, seg_cols);
                        if self.dedupe.unique_len() > prev_unique && !cache.contains_key(&rk) {
                            miss_keys.push(rk);
                        }
                    }
                } else {
                    self.dedupe.record_zero_span(dst_elem_offset, seg_cols);
                }
                col_cursor = next_col;
            }
            if col_cursor != total_out_cols {
                return Err(PleStoreError::DimensionOverflow {
                    table_id: 0,
                    row: 0,
                    col_cursor,
                    seg_cols: 0,
                    total_out_cols,
                });
            }
            tok_base_elem += total_out_cols;
        }

        miss_keys.sort_unstable();
        let waves = build_planned_waves(&self.layout, &miss_keys, overlay, cache.dtype())?;
        let expected_waves = waves.len();
        let batch_id = self.next_batch_id;
        self.next_batch_id = self.next_batch_id.wrapping_add(1).max(1);

        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if st.worker_panicked {
            return Err(PleStoreError::WorkerPanicked);
        }
        st.cancelled = false;
        st.first_error = None;
        st.pending_io.clear();
        st.pending_decode.clear();
        st.wave_results = (0..expected_waves).map(|_| None).collect();
        for w in waves {
            st.pending_io.push_back(w);
        }
        if expected_waves > 0 {
            self.shared.1.notify_all();
        }
        drop(st);

        self.inflight = Some(ScatterInflightStep {
            batch_id,
            plan_elems,
            dt: cache.dtype(),
            submitted_damps,
            expected_waves,
        });
        Ok(batch_id)
    }

    pub fn cancel_and_drain(&mut self) {
        let had = self.inflight.take().is_some();
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if had
            || !st.pending_io.is_empty()
            || !st.pending_decode.is_empty()
            || !st.wave_results.is_empty()
            || st.first_error.is_some()
            || st.io_in_progress > 0
            || st.decode_in_progress > 0
        {
            st.cancelled = true;
            st.pending_io.clear();
            let unclaimed: Vec<ReadyWave> = st.pending_decode.drain(..).collect();
            drop(st);
            let freed_unclaimed = cancel_unclaimed_slots(&self.ring, unclaimed);
            if freed_unclaimed {
                let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                st.ring_release_seq = st.ring_release_seq.wrapping_add(1);
            }
            self.shared.1.notify_all();
            self.shared.2.notify_all();
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            while st.io_in_progress > 0 || st.decode_in_progress > 0 {
                st = self.shared.3.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            let leftover: Vec<ReadyWave> = st.pending_decode.drain(..).collect();
            st.wave_results.clear();
            st.first_error = None;
            drop(st);
            if cancel_unclaimed_slots(&self.ring, leftover) {
                let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                st.ring_release_seq = st.ring_release_seq.wrapping_add(1);
                self.shared.1.notify_all();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_step_packed_bytes(
        &mut self,
        cache: &mut ShardedRowCache,
        overlay: &BTreeMap<RowKey, f32>,
        saved_hits: &BTreeMap<RowKey, RowWords>,
        allow_cache_insert: bool,
        shape: &[usize],
    ) -> core::result::Result<(Dtype, Vec<u8>), PleStoreError> {
        let (dt, out_bytes, staged) =
            self.finish_step_staged(cache, saved_hits, allow_cache_insert, shape)?;
        if let Some(commit) = staged {
            commit.commit(cache, overlay);
        }
        Ok((dt, out_bytes))
    }

    /// Join the active scatter step and assemble packed output bytes using read-only cache peeks,
    /// returning a [`StagedCacheCommit`] to be committed ONLY after output publication succeeds.
    pub fn finish_step_staged(
        &mut self,
        cache: &ShardedRowCache,
        saved_hits: &BTreeMap<RowKey, RowWords>,
        allow_cache_commit: bool,
        shape: &[usize],
    ) -> core::result::Result<(Dtype, Vec<u8>, Option<StagedCacheCommit>), PleStoreError> {
        let step = self.inflight.take().ok_or_else(|| {
            PleStoreError::Backend(Error::InvalidArgument(
                "offload: finish_step without active batch".into(),
            ))
        })?;
        let Some(total_elems) = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) else {
            self.cancel_and_drain();
            return Err(PleStoreError::Backend(Error::InvalidArgument(
                "offload: ple_store output shape overflow".into(),
            )));
        };
        if total_elems != step.plan_elems {
            self.cancel_and_drain();
            return Err(PleStoreError::Backend(Error::InvalidArgument(format!(
                "offload: ple_store output shape {shape:?} ({total_elems} elems) != planned {}",
                step.plan_elems
            ))));
        }
        let Some(total_bytes) = total_elems.checked_mul(step.dt.size()) else {
            self.cancel_and_drain();
            return Err(PleStoreError::Backend(Error::InvalidArgument(
                "offload: ple_store output byte size overflow".into(),
            )));
        };

        let results = {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            while st.io_in_progress > 0
                || st.decode_in_progress > 0
                || (!st.worker_panicked
                    && !st.cancelled
                    && st.alive_workers >= 2
                    && (!st.pending_io.is_empty() || !st.pending_decode.is_empty()))
            {
                st = self.shared.3.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            if st.worker_panicked {
                let leftover: Vec<ReadyWave> = st.pending_decode.drain(..).collect();
                st.pending_io.clear();
                st.wave_results.clear();
                drop(st);
                if cancel_unclaimed_slots(&self.ring, leftover) {
                    let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                    st.ring_release_seq = st.ring_release_seq.wrapping_add(1);
                    self.shared.1.notify_all();
                }
                return Err(PleStoreError::WorkerPanicked);
            }
            if let Some(err) = st.first_error.take() {
                let leftover: Vec<ReadyWave> = st.pending_decode.drain(..).collect();
                st.pending_io.clear();
                st.wave_results.clear();
                drop(st);
                if cancel_unclaimed_slots(&self.ring, leftover) {
                    let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                    st.ring_release_seq = st.ring_release_seq.wrapping_add(1);
                    self.shared.1.notify_all();
                }
                return Err(PleStoreError::Backend(err));
            }
            core::mem::take(&mut st.wave_results)
        };

        if results.len() != step.expected_waves {
            return Err(PleStoreError::WorkerPanicked);
        }
        let mut fresh = BTreeMap::<RowKey, RowWords>::new();
        for item in results {
            let wave_rows = item
                .ok_or(PleStoreError::WorkerPanicked)?
                .map_err(PleStoreError::Backend)?;
            for (rk, rw) in wave_rows {
                fresh.insert(rk, rw);
            }
        }

        let mut out_bytes = vec![0_u8; total_bytes];
        let (hits, miss_count) = self
            .assemble_into_packed_bytes(cache, &fresh, saved_hits, step.dt, &mut out_bytes)
            .map_err(PleStoreError::Backend)?;

        let staged = if allow_cache_commit && cache.dtype() == step.dt {
            Some(StagedCacheCommit {
                dt: step.dt,
                hits,
                miss_count,
                misses: fresh.into_iter().collect(),
                submitted_damps: step.submitted_damps,
            })
        } else {
            None
        };
        Ok((step.dt, out_bytes, staged))
    }

    fn assemble_into_packed_bytes(
        &self,
        cache: &ShardedRowCache,
        fresh: &BTreeMap<RowKey, RowWords>,
        saved_hits: &BTreeMap<RowKey, RowWords>,
        dt: Dtype,
        out_bytes: &mut [u8],
    ) -> Result<(Vec<RowKey>, u64)> {
        let elem_bytes = dt.size();
        for &(dst_elem, seg_cols) in self.dedupe.zero_spans() {
            let b0 = dst_elem * elem_bytes;
            let b1 = (dst_elem + seg_cols) * elem_bytes;
            let dst = out_bytes.get_mut(b0..b1).ok_or_else(|| {
                Error::Internal("offload: ple_store zero span out of bounds".into())
            })?;
            write_canonical_zero_span(dst, dt).map_err(|e| Error::Internal(e.to_string()))?;
        }
        let mut row_scratch = Vec::<u8>::new();
        let mut staged_hits = Vec::<RowKey>::new();
        let mut miss_count = 0_u64;
        for (uidx, &rk) in self.dedupe.unique_keys().iter().enumerate() {
            let seg_cols = self.dedupe.unique_cols()[uidx];
            let seg_bytes = seg_cols * elem_bytes;
            row_scratch.resize(seg_bytes, 0);
            if let Some(hit) = saved_hits.get(&rk) {
                write_row_words_checked(hit, dt, seg_cols, &mut row_scratch)?;
            } else if cache.peek_into_bytes(rk, &mut row_scratch) {
                staged_hits.push(rk);
            } else if let Some(fw) = fresh.get(&rk) {
                miss_count = miss_count.saturating_add(1);
                write_row_words_checked(fw, dt, seg_cols, &mut row_scratch)?;
            } else {
                return Err(Error::Internal(format!(
                    "offload: missing decoded {dt:?} PLE row ({}, {})",
                    rk.table_id, rk.row_idx
                )));
            }
            let mut copy_err: Option<Error> = None;
            self.dedupe.for_each_destination(uidx, |dst_elem, dst_cols| {
                if copy_err.is_some() {
                    return;
                }
                if dst_cols != seg_cols {
                    copy_err = Some(Error::Internal("offload: fan-out col width mismatch".into()));
                    return;
                }
                let b0 = dst_elem * elem_bytes;
                let b1 = b0 + seg_bytes;
                match out_bytes.get_mut(b0..b1) {
                    Some(dst) => dst.copy_from_slice(&row_scratch),
                    None => {
                        copy_err = Some(Error::Internal(
                            "offload: ple_store fan-out destination out of bounds".into(),
                        ));
                    }
                }
            });
            if let Some(err) = copy_err {
                return Err(err);
            }
        }
        Ok((staged_hits, miss_count))
    }
}

impl Drop for ScatterPrefetchPool {
    fn drop(&mut self) {
        self.cancel_and_drain();
        {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.shutdown = true;
            self.shared.1.notify_all();
            self.shared.2.notify_all();
        }
        if let Some(h) = self.io_worker.take() {
            let _ = h.join();
        }
        if let Some(h) = self.decode_worker.take() {
            let _ = h.join();
        }
    }
}

fn cancel_unclaimed_slots(ring: &Arc<Mutex<HostVecRingChannel>>, waves: Vec<ReadyWave>) -> bool {
    if waves.is_empty() {
        return false;
    }
    let mut rg = ring.lock().unwrap_or_else(PoisonError::into_inner);
    for rw in waves {
        let _ = rg.cancel_published_slot(rw.slot, rw.generation);
    }
    true
}

fn write_row_words_checked(rw: &RowWords, dt: Dtype, seg_cols: usize, dst: &mut [u8]) -> Result<()> {
    match (dt, rw) {
        (Dtype::F32, RowWords::B32(words)) => {
            if words.len() != seg_cols {
                return Err(Error::Internal(format!(
                    "offload: cached F32 row width {} != {seg_cols}",
                    words.len()
                )));
            }
            write_u32_words_le(dst, words).map_err(|e| Error::Internal(e.to_string()))
        }
        (Dtype::F16 | Dtype::BF16, RowWords::B16(words)) => {
            if words.len() != seg_cols {
                return Err(Error::Internal(format!(
                    "offload: cached 16-bit row width {} != {seg_cols}",
                    words.len()
                )));
            }
            write_u16_words_le(dst, words).map_err(|e| Error::Internal(e.to_string()))
        }
        _ => Err(Error::Internal("offload: mismatched cache dtype".into())),
    }
}
