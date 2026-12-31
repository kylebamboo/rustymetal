//! Persistent LBA-sorted NVMe prefetch pool (`PlePrefetchPool`, legacy `RandomAccessBlob` path),
//! re-exported `PreadFile` compatibility backing, and `ScatterPrefetchPool`.

#![deny(unsafe_code)]

pub use super::pread_file::{PreadFile, should_enable_ple_f_nocache, try_enable_nocache};
pub use super::scatter_pool::{
    ScatterHookPoint, ScatterPanicHook, ScatterPrefetchPool, ScatterScheduleHook,
    StagedCacheCommit,
};

use super::cache_2q::{PleRowCache2Q, RowKey, RowWords};
use super::shard_resolver::PleTensorDescriptor;
use super::{PleStoreError, RandomAccessBlob};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

pub const PLE_PREFETCH_WORKERS: usize = 4;

#[derive(Clone)]
pub struct TableBinding {
    pub desc: PleTensorDescriptor,
    pub blob: Arc<dyn RandomAccessBlob>,
}

#[derive(Clone)]
struct MissJob {
    key: RowKey,
    blob: Arc<dyn RandomAccessBlob>,
    byte_offset: u64,
    row_bytes: usize,
    cols: usize,
    format: crate::offload::OffloadWeightFormat,
    scale: Option<f32>,
    overlay_damp: Option<f32>,
    dt: Dtype,
}

struct PoolShared {
    shutdown: bool,
    alive_workers: usize,
    in_progress: usize,
    worker_panicked: bool,
    jobs: Vec<MissJob>,
    next_job: usize,
    results: Vec<Option<Result<(RowKey, RowWords)>>>,
}

struct InflightStep {
    batch_id: u64,
    plan: Vec<(u16, Option<u64>, usize)>,
    plan_elems: usize,
    submitted_damps: BTreeMap<RowKey, Option<f32>>,
}

struct WorkerExitGuard<'a>(&'a (Mutex<PoolShared>, Condvar, Condvar));
impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        st.alive_workers = st.alive_workers.saturating_sub(1);
        if std::thread::panicking() {
            st.worker_panicked = true;
        }
        self.0.2.notify_all();
    }
}

struct JobPanicGuard<'a> {
    shared: &'a (Mutex<PoolShared>, Condvar, Condvar),
    armed: bool,
}
impl Drop for JobPanicGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.worker_panicked = true;
            st.next_job = st.jobs.len();
            st.in_progress = st.in_progress.saturating_sub(1);
            self.shared.2.notify_all();
        }
    }
}

pub struct PlePrefetchPool {
    shared: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    next_batch_id: u64,
    inflight: Option<InflightStep>,
}

impl PlePrefetchPool {
    pub fn new() -> Result<Self> {
        Self::with_workers(PLE_PREFETCH_WORKERS)
    }

    pub fn inflight_batch_id(&self) -> Option<u64> {
        self.inflight.as_ref().map(|s| s.batch_id)
    }

    pub fn with_workers(n_workers: usize) -> Result<Self> {
        let nw = n_workers.max(1);
        let shared = Arc::new((
            Mutex::new(PoolShared {
                shutdown: false,
                alive_workers: 0,
                in_progress: 0,
                worker_panicked: false,
                jobs: Vec::new(),
                next_job: 0,
                results: Vec::new(),
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut pool = Self { shared, workers: Vec::with_capacity(nw), next_batch_id: 1, inflight: None };
        for id in 0..nw {
            let sh = Arc::clone(&pool.shared);
            sh.0.lock().unwrap_or_else(PoisonError::into_inner).alive_workers += 1;
            let h = std::thread::Builder::new()
                .name(format!("rmx-ple-pf-{id}"))
                .spawn(move || {
                    let _exit = WorkerExitGuard(&sh);
                    let (mut raw, mut f32_buf) = (Vec::new(), Vec::new());
                    loop {
                        let (idx, job) = {
                            let mut st = sh.0.lock().unwrap_or_else(PoisonError::into_inner);
                            while !st.shutdown && st.next_job >= st.jobs.len() {
                                st = sh.1.wait(st).unwrap_or_else(PoisonError::into_inner);
                            }
                            if st.shutdown {
                                return;
                            }
                            let idx = st.next_job;
                            st.next_job += 1;
                            st.in_progress += 1;
                            (idx, st.jobs[idx].clone())
                        };
                        let mut jg = JobPanicGuard { shared: &sh, armed: true };
                        raw.resize(job.row_bytes, 0);
                        f32_buf.resize(job.cols, 0.0);
                        let res = job
                            .blob
                            .read_exact_at(job.byte_offset, &mut raw)
                            .and_then(|()| job.format.decode_row_f32(&mut f32_buf, &raw, job.scale))
                            .and_then(|()| {
                                if let Some(sc) = job.overlay_damp {
                                    if sc == 0.0 {
                                        f32_buf.fill(0.0_f32);
                                    } else {
                                        for v in &mut f32_buf {
                                            *v = reference::ops::mul(*v, sc);
                                        }
                                    }
                                }
                                RowWords::from_f32_slice(&f32_buf, job.dt)
                            })
                            .map(|rw| (job.key, rw));
                        let mut st = sh.0.lock().unwrap_or_else(PoisonError::into_inner);
                        if idx < st.results.len() {
                            st.results[idx] = Some(res);
                        }
                        st.in_progress = st.in_progress.saturating_sub(1);
                        jg.armed = false;
                        if st.in_progress == 0 && (st.next_job >= st.jobs.len() || st.worker_panicked) {
                            sh.2.notify_all();
                        }
                    }
                })
                .map_err(|e| {
                    pool.shared.0.lock().unwrap_or_else(PoisonError::into_inner).alive_workers -= 1;
                    Error::Io(format!("offload: spawn ple worker: {e}"))
                })?;
            pool.workers.push(h);
        }
        Ok(pool)
    }

    pub fn submit_step(
        &mut self,
        tables: &BTreeMap<u16, TableBinding>,
        cache: &PleRowCache2Q,
        requests: &[(u16, Option<u64>)],
        tokens_len: usize,
        total_out_cols: usize,
    ) -> core::result::Result<u64, PleStoreError> {
        self.submit_step_with_overlay(tables, cache, &BTreeMap::new(), requests, tokens_len, total_out_cols)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_step_with_overlay(
        &mut self,
        tables: &BTreeMap<u16, TableBinding>,
        cache: &PleRowCache2Q,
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
        let (mut plan, mut misses, mut submitted_damps) = (
            Vec::with_capacity(requests.len()),
            BTreeMap::<RowKey, MissJob>::new(),
            BTreeMap::<RowKey, Option<f32>>::new(),
        );
        for tok_reqs in requests.chunks_exact(requests.len() / tokens_len) {
            let mut col_cursor = 0usize;
            for &(tid, opt_row) in tok_reqs {
                let tb = tables.get(&tid).ok_or(PleStoreError::UnknownTable { table_id: tid })?;
                let seg_cols = tb.desc.cols;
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
                if let Some(r_idx) = opt_row {
                    if r_idx >= tb.desc.rows as u64 {
                        return Err(PleStoreError::RowOutOfRange { row: r_idx, rows: tb.desc.rows });
                    }
                    let byte_offset = r_idx
                        .checked_mul(tb.desc.row_bytes as u64)
                        .and_then(|o| tb.desc.data_offset.checked_add(o))
                        .ok_or(PleStoreError::DimensionOverflow {
                            table_id: tid,
                            row: r_idx,
                            col_cursor,
                            seg_cols,
                            total_out_cols,
                        })?;
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    let damp = overlay.get(&rk).copied();
                    submitted_damps.entry(rk).or_insert(damp);
                    if damp != Some(0.0) && !cache.contains_key(&rk) {
                        misses.entry(rk).or_insert_with(|| MissJob {
                            key: rk,
                            blob: Arc::clone(&tb.blob),
                            byte_offset,
                            row_bytes: tb.desc.row_bytes,
                            cols: seg_cols,
                            format: tb.desc.format,
                            scale: tb.desc.scale,
                            overlay_damp: damp,
                            dt: cache.dtype(),
                        });
                    }
                }
                plan.push((tid, opt_row, seg_cols));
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
        }
        let batch_id = self.next_batch_id;
        self.next_batch_id = self.next_batch_id.wrapping_add(1).max(1);
        let jobs: Vec<MissJob> = misses.into_values().collect();
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if st.worker_panicked {
            return Err(PleStoreError::WorkerPanicked);
        }
        let n = jobs.len();
        st.jobs = jobs;
        st.next_job = 0;
        st.results = vec![None; n];
        if n > 0 {
            self.shared.1.notify_all();
        }
        drop(st);
        self.inflight = Some(InflightStep { batch_id, plan, plan_elems, submitted_damps });
        Ok(batch_id)
    }

    pub fn cancel_and_drain(&mut self) {
        if self.inflight.take().is_some() {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.next_job = st.jobs.len();
            while st.in_progress > 0 {
                st = self.shared.2.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            st.jobs.clear();
            st.results.clear();
        }
    }

    pub fn finish_step(
        &mut self,
        cache: &mut PleRowCache2Q,
        shape: &[usize],
        dev: Device,
    ) -> core::result::Result<Array, PleStoreError> {
        self.finish_step_with_overlay(cache, &BTreeMap::new(), shape, dev)
    }

    pub fn finish_step_with_overlay(
        &mut self,
        cache: &mut PleRowCache2Q,
        overlay: &BTreeMap<RowKey, f32>,
        shape: &[usize],
        dev: Device,
    ) -> core::result::Result<Array, PleStoreError> {
        self.finish_step_with_overlay_snapshot(cache, overlay, &BTreeMap::new(), true, shape, dev)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_step_with_overlay_snapshot(
        &mut self,
        cache: &mut PleRowCache2Q,
        overlay: &BTreeMap<RowKey, f32>,
        saved_hits: &BTreeMap<RowKey, RowWords>,
        allow_cache_insert: bool,
        shape: &[usize],
        dev: Device,
    ) -> core::result::Result<Array, PleStoreError> {
        let step = self.inflight.take().ok_or_else(|| {
            PleStoreError::Backend(Error::InvalidArgument(
                "offload: finish_step without active batch".into(),
            ))
        })?;
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        while st.in_progress > 0
            || (!st.worker_panicked && st.alive_workers > 0 && st.next_job < st.jobs.len())
        {
            st = self.shared.2.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        if st.worker_panicked {
            st.jobs.clear();
            st.results.clear();
            return Err(PleStoreError::WorkerPanicked);
        }
        st.jobs.clear();
        let results = core::mem::take(&mut st.results);
        drop(st);
        let mut fresh = BTreeMap::new();
        for item in results {
            let (rk, rw) = item
                .ok_or(PleStoreError::WorkerPanicked)?
                .map_err(PleStoreError::Backend)?;
            fresh.insert(rk, rw);
        }
        let arr = super::assemble_step_array(
            cache,
            &fresh,
            saved_hits,
            &step.submitted_damps,
            &step.plan,
            step.plan_elems,
            shape,
            dev,
        )
        .map_err(PleStoreError::Backend)?;
        if allow_cache_insert {
            let valid_misses = fresh.into_iter().filter(|(rk, _)| {
                overlay.get(rk).copied().map(f32::to_bits)
                    == step
                        .submitted_damps
                        .get(rk)
                        .copied()
                        .flatten()
                        .map(f32::to_bits)
            });
            cache.insert_sorted_misses(valid_misses);
        }
        Ok(arr)
    }
}

impl Drop for PlePrefetchPool {
    fn drop(&mut self) {
        self.cancel_and_drain();
        {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.shutdown = true;
            self.shared.1.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
