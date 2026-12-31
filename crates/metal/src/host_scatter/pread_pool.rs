//! Zero-`unsafe` cross-OS persistent guarded `pread` / Darwin `preadv` worker pool.
//!
//! Uses `Arc`-owned shard descriptors, reusable pre-allocated `BOUNCE_SLOT_STRIDE` buffers
//! (zero raw erased pointers, zero `.unwrap()`/`.expect()`), RAII `WorkerExitGuard` &
//! `JobPanicGuard` (mirroring `ple_store/prefetch.rs:87-106`), caller-inline 1-span execution
//! (zero condvar wakeups), and clean worker teardown on partial startup failure or `Drop`.

#[cfg(target_os = "macos")]
use super::darwin_nocache::{
    PackedSpan, plan_packed_spans, preadv_exact_slices, set_thread_qos_user_initiated,
};
use super::{
    AlignedDiskRead, BOUNCE_SLOT_STRIDE, ScatterBackendKind, ScatterReadBackend, nofollow_refusal,
    validate_aligned_reads,
};
use crate::fs_ops::{self, is_nofollow_err};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// Shared immutable shard handle + validated regular-file byte length.
pub(crate) struct PreadShard {
    pub file: Arc<File>,
    pub len: u64,
}

struct SpanEntry {
    orig_idx: usize,
    offset: u64,
    slot_want: usize,
}

struct SpanJob {
    shard_idx: usize,
    start_offset: u64,
    entries: Vec<SpanEntry>,
    bufs: Vec<Vec<u8>>,
}

struct SpanResult {
    entries: Vec<SpanEntry>,
    bufs: Vec<Vec<u8>>,
    io_result: io::Result<()>,
    #[cfg(test)]
    thread_id: std::thread::ThreadId,
}

struct PoolState {
    shutdown: bool,
    generation: u64,
    in_progress: usize,
    completed: usize,
    total_jobs: usize,
    worker_panicked: bool,
    jobs: Vec<Option<SpanJob>>,
    next_job: usize,
    results: Vec<Option<SpanResult>>,
}

struct PoolSync {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
    alive_workers: Arc<AtomicUsize>,
    condvar_wakeups: AtomicUsize,
}

struct WorkerExitGuard<'a>(&'a PoolSync);

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.0.alive_workers.fetch_sub(1, Ordering::AcqRel);
        let mut st = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        if std::thread::panicking() {
            st.worker_panicked = true;
        }
        self.0.done_cv.notify_all();
    }
}

struct JobPanicGuard<'a> {
    sync: &'a PoolSync,
    armed: bool,
}

impl Drop for JobPanicGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.sync.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.worker_panicked = true;
            st.next_job = st.jobs.len();
            st.in_progress = st.in_progress.saturating_sub(1);
            self.sync.done_cv.notify_all();
        }
    }
}

fn read_exact_at_loop(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    let mut done = 0usize;
    while done < dst.len() {
        let cur_off = offset.checked_add(done as u64).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, "pread offset overflow")
        })?;
        match fs_ops::read_at(file, &mut dst[done..], cur_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("premature EOF in pread at offset {cur_off}"),
                ));
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn execute_span_job(shards: &[PreadShard], mut job: SpanJob, use_darwin_preadv: bool) -> SpanResult {
    let shard = &shards[job.shard_idx];
    let io_result = if job.entries.len() == 1 || !use_darwin_preadv {
        let mut res = Ok(());
        for (entry, buf) in job.entries.iter().zip(job.bufs.iter_mut()) {
            if let Err(e) = read_exact_at_loop(&shard.file, entry.offset, &mut buf[..entry.slot_want])
            {
                res = Err(e);
                break;
            }
        }
        res
    } else {
        #[cfg(target_os = "macos")]
        {
            let mut slices: Vec<&mut [u8]> = job
                .entries
                .iter()
                .zip(job.bufs.iter_mut())
                .map(|(e, b)| &mut b[..e.slot_want])
                .collect();
            preadv_exact_slices(&shard.file, job.start_offset, &mut slices)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (job.start_offset, use_darwin_preadv);
            Ok(())
        }
    };
    SpanResult {
        entries: job.entries,
        bufs: job.bufs,
        io_result,
        #[cfg(test)]
        thread_id: std::thread::current().id(),
    }
}

/// Persistent guarded worker pool backing Linux Tier-3 `LinuxPreadPool`, Darwin
/// `DarwinNocachePool`, and Darwin `DarwinBufferedPool`.
pub(crate) struct PreadWorkerPool {
    kind: ScatterBackendKind,
    shards: Arc<[PreadShard]>,
    shard_lens: Vec<u64>,
    sync: Arc<PoolSync>,
    slot_pool: Mutex<Vec<Vec<u8>>>,
    workers: Vec<JoinHandle<()>>,
    use_darwin_preadv: bool,
    #[cfg(test)]
    last_wave_stats: Mutex<(Vec<usize>, Vec<std::thread::ThreadId>)>,
}

impl PreadWorkerPool {
    /// Open `shard_paths` via `fs_ops::open_nofollow` (refusing symlinks & non-regular files) and
    /// spawn the Tier-3 `4..=12`-worker pool.
    pub(crate) fn open_fallback(
        shard_paths: &[PathBuf],
        kind: ScatterBackendKind,
    ) -> io::Result<Self> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        for path in shard_paths {
            let file = match fs_ops::open_nofollow(path) {
                Ok(f) => f,
                Err(e) if is_nofollow_err(&e) => return Err(nofollow_refusal()),
                Err(e) => return Err(e),
            };
            let meta = file.metadata()?;
            if !meta.is_file() {
                return Err(nofollow_refusal());
            }
            shards.push(PreadShard { file: Arc::new(file), len: meta.len() });
        }
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(4, 12);
        Self::build_with_spawner(shards, kind, workers, false, default_spawn_worker)
    }

    /// Construct a Darwin scatter pool (`DarwinNocachePool` or `DarwinBufferedPool`) from already
    /// verified shards with `8..=12` QoS-tagged helper threads and `preadv` span coalescing.
    #[cfg(target_os = "macos")]
    pub(crate) fn from_darwin_shards(
        shards: Vec<PreadShard>,
        kind: ScatterBackendKind,
    ) -> io::Result<Self> {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(8)
            .clamp(8, 12);
        Self::build_with_spawner(shards, kind, workers, true, default_spawn_worker)
    }

    pub(crate) fn build_with_spawner<F>(
        shards: Vec<PreadShard>,
        kind: ScatterBackendKind,
        num_workers: usize,
        use_darwin_preadv: bool,
        mut spawner: F,
    ) -> io::Result<Self>
    where
        F: FnMut(usize, Box<dyn FnOnce() + Send + 'static>) -> io::Result<JoinHandle<()>>,
    {
        let nw = num_workers.max(1);
        let shard_lens: Vec<u64> = shards.iter().map(|s| s.len).collect();
        let shards: Arc<[PreadShard]> = Arc::from(shards);
        let sync = Arc::new(PoolSync {
            state: Mutex::new(PoolState {
                shutdown: false,
                generation: 0,
                in_progress: 0,
                completed: 0,
                total_jobs: 0,
                worker_panicked: false,
                jobs: Vec::new(),
                next_job: 0,
                results: Vec::new(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            alive_workers: Arc::new(AtomicUsize::new(0)),
            condvar_wakeups: AtomicUsize::new(0),
        });

        let mut pool = Self {
            kind,
            shards: Arc::clone(&shards),
            shard_lens,
            sync: Arc::clone(&sync),
            slot_pool: Mutex::new(Vec::new()),
            workers: Vec::with_capacity(nw),
            use_darwin_preadv,
            #[cfg(test)]
            last_wave_stats: Mutex::new((Vec::new(), Vec::new())),
        };

        for id in 0..nw {
            let sync_w = Arc::clone(&sync);
            let shards_w = Arc::clone(&shards);
            let task = Box::new(move || {
                sync_w.alive_workers.fetch_add(1, Ordering::AcqRel);
                let _exit = WorkerExitGuard(&sync_w);
                #[cfg(target_os = "macos")]
                if use_darwin_preadv {
                    let _ = set_thread_qos_user_initiated();
                }
                loop {
                    let (job_idx, job) = {
                        let mut st = sync_w.state.lock().unwrap_or_else(PoisonError::into_inner);
                        while !st.shutdown && st.next_job >= st.jobs.len() {
                            st = sync_w.work_cv.wait(st).unwrap_or_else(PoisonError::into_inner);
                        }
                        if st.shutdown {
                            return;
                        }
                        let idx = st.next_job;
                        st.next_job += 1;
                        st.in_progress += 1;
                        let taken = st.jobs[idx].take();
                        (idx, taken)
                    };
                    let mut guard = JobPanicGuard { sync: &sync_w, armed: true };
                    let result = match job {
                        Some(j) => execute_span_job(&shards_w, j, use_darwin_preadv),
                        None => SpanResult {
                            entries: Vec::new(),
                            bufs: Vec::new(),
                            io_result: Err(io::Error::other("missing queued scatter job")),
                            #[cfg(test)]
                            thread_id: std::thread::current().id(),
                        },
                    };
                    {
                        let mut st = sync_w.state.lock().unwrap_or_else(PoisonError::into_inner);
                        st.results[job_idx] = Some(result);
                        st.in_progress = st.in_progress.saturating_sub(1);
                        st.completed += 1;
                        guard.armed = false;
                        if st.completed >= st.total_jobs {
                            sync_w.done_cv.notify_all();
                        }
                    }
                }
            });
            match spawner(id, task) {
                Ok(handle) => pool.workers.push(handle),
                Err(err) => {
                    // Drop joins any already-started workers cleanly before returning `err`.
                    drop(pool);
                    return Err(err);
                }
            }
        }
        Ok(pool)
    }

    #[cfg(test)]
    pub(crate) fn alive_workers_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.sync.alive_workers)
    }

    #[cfg(test)]
    pub(crate) fn condvar_wakeups(&self) -> usize {
        self.sync.condvar_wakeups.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn last_wave_stats(&self) -> (Vec<usize>, Vec<std::thread::ThreadId>) {
        self.last_wave_stats.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

fn default_spawn_worker(
    id: usize,
    task: Box<dyn FnOnce() + Send + 'static>,
) -> io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name(format!("rmx-scatter-{id}")).spawn(task)
}

impl Drop for PreadWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.sync.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.shutdown = true;
            st.jobs.clear();
            st.next_job = 0;
        }
        self.sync.work_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl ScatterReadBackend for PreadWorkerPool {
    fn kind(&self) -> ScatterBackendKind {
        self.kind
    }

    fn shard_count(&self) -> usize {
        self.shard_lens.len()
    }

    fn shard_len(&self, file_idx: usize) -> Option<u64> {
        self.shard_lens.get(file_idx).copied()
    }

    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let expected = validate_aligned_reads(reads, &self.shard_lens, BOUNCE_SLOT_STRIDE)?;
        if reads.is_empty() {
            return Ok(());
        }

        // LBA sort by `(file_idx, aligned_offset, orig_idx)` preserving original callback indices.
        let mut sorted: Vec<(usize, AlignedDiskRead, usize)> = reads
            .iter()
            .zip(expected.iter())
            .enumerate()
            .map(|(orig_idx, (&read, &slot_want))| (orig_idx, read, slot_want))
            .collect();
        sorted.sort_by_key(|&(orig_idx, read, _)| (read.file_idx, read.aligned_offset, orig_idx));

        // Build contiguous spans (Darwin coalesces <= MAX_SPAN_IOVS; Linux Tier-3 uses 1-slot jobs).
        let span_ranges: Vec<(usize, u64, usize, usize)> = {
            #[cfg(target_os = "macos")]
            if self.use_darwin_preadv {
                plan_packed_spans(&sorted)
                    .into_iter()
                    .map(|PackedSpan { shard_idx, start_offset, start_sorted, count }| {
                        (shard_idx, start_offset, start_sorted, count)
                    })
                    .collect()
            } else {
                sorted
                    .iter()
                    .enumerate()
                    .map(|(pos, &(_, r, _))| (r.file_idx as usize, r.aligned_offset, pos, 1))
                    .collect()
            }
            #[cfg(not(target_os = "macos"))]
            {
                sorted
                    .iter()
                    .enumerate()
                    .map(|(pos, &(_, r, _))| (r.file_idx as usize, r.aligned_offset, pos, 1))
                    .collect()
            }
        };

        let mut slot_pool = self.slot_pool.lock().unwrap_or_else(PoisonError::into_inner);
        while slot_pool.len() < reads.len() {
            slot_pool.push(vec![0u8; BOUNCE_SLOT_STRIDE]);
        }

        let mut jobs: Vec<SpanJob> = Vec::with_capacity(span_ranges.len());
        #[cfg(test)]
        let iov_counts: Vec<usize> = span_ranges.iter().map(|&(_, _, _, c)| c).collect();
        for (shard_idx, start_offset, start_sorted, count) in span_ranges {
            let mut entries = Vec::with_capacity(count);
            let mut bufs = Vec::with_capacity(count);
            for &(orig_idx, read, slot_want) in &sorted[start_sorted..start_sorted + count] {
                entries.push(SpanEntry { orig_idx, offset: read.aligned_offset, slot_want });
                let buf = slot_pool.pop().unwrap_or_else(|| vec![0u8; BOUNCE_SLOT_STRIDE]);
                bufs.push(buf);
            }
            jobs.push(SpanJob { shard_idx, start_offset, entries, bufs });
        }

        // Caller-assisted fast path: run 1-span waves inline with zero condvar wakeups.
        let results: Vec<SpanResult> = if jobs.len() == 1 {
            let mut single = jobs;
            match single.pop() {
                Some(job) => vec![execute_span_job(&self.shards, job, self.use_darwin_preadv)],
                None => Vec::new(),
            }
        } else {
            let total_jobs = jobs.len();
            {
                let mut st = self.sync.state.lock().unwrap_or_else(PoisonError::into_inner);
                if st.worker_panicked || st.shutdown {
                    for job in jobs {
                        slot_pool.extend(job.bufs);
                    }
                    return Err(io::Error::new(
                        ErrorKind::BrokenPipe,
                        "scatter worker pool is shut down or poisoned by worker panic",
                    ));
                }
                st.generation = st.generation.wrapping_add(1);
                st.jobs = jobs.into_iter().map(Some).collect();
                st.next_job = 0;
                st.completed = 0;
                st.total_jobs = total_jobs;
                st.results = (0..total_jobs).map(|_| None).collect();
            }
            self.sync.condvar_wakeups.fetch_add(1, Ordering::AcqRel);
            self.sync.work_cv.notify_all();

            let mut st = self.sync.state.lock().unwrap_or_else(PoisonError::into_inner);
            while !st.worker_panicked && st.completed < st.total_jobs {
                st = self.sync.done_cv.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            let panicked = st.worker_panicked;
            let raw_results = core::mem::take(&mut st.results);
            let leftover_jobs = core::mem::take(&mut st.jobs);
            st.next_job = 0;
            st.total_jobs = 0;
            drop(st);

            for job in leftover_jobs.into_iter().flatten() {
                slot_pool.extend(job.bufs);
            }
            if panicked {
                for res in raw_results.into_iter().flatten() {
                    slot_pool.extend(res.bufs);
                }
                return Err(io::Error::other("scatter worker panicked during wave execution"));
            }
            raw_results.into_iter().flatten().collect()
        };

        #[cfg(test)]
        {
            let tids: Vec<std::thread::ThreadId> = results.iter().map(|r| r.thread_id).collect();
            *self.last_wave_stats.lock().unwrap_or_else(PoisonError::into_inner) = (iov_counts, tids);
        }

        // Check I/O errors across all completed spans, invoke callbacks only when the entire wave
        // succeeded, and always return every bounce buffer back to `slot_pool`.
        let mut first_err: Option<io::Error> = None;
        for res in &results {
            if let Err(e) = &res.io_result
                && first_err.is_none()
            {
                first_err = Some(io::Error::new(e.kind(), e.to_string()));
            }
        }

        let mut callback_err: Option<io::Error> = None;
        if first_err.is_none() {
            'outer: for res in &results {
                for (entry, buf) in res.entries.iter().zip(res.bufs.iter()) {
                    if let Err(e) = on_slot(entry.orig_idx, &buf[..entry.slot_want]) {
                        callback_err = Some(e);
                        break 'outer;
                    }
                }
            }
        }
        for res in results {
            slot_pool.extend(res.bufs);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if let Some(err) = callback_err {
            return Err(err);
        }
        Ok(())
    }
}
