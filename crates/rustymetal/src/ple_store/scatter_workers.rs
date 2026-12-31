//! Worker loops and wave planning for [`super::scatter_pool::ScatterPrefetchPool`].

#![deny(unsafe_code)]

use super::cache_2q::{RowKey, RowWords};
use super::layout::{PhysicalRowSpan, RowReadFragment, TableExtent, TableLayout};
use super::scatter_pool::ScatterPanicHook;
use super::PleStoreError;
use crate::ple_ring::{HostVecRingChannel, RING_SLOTS, TableRingChannel};
use crate::{Dtype, Error, Result};
use kernels::metal::sys::scatter::{AlignedDiskRead, ScatterReadBackend};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Maximum aligned disk reads packed into one host ring wave.
const MAX_READS_PER_WAVE: usize = 64;

#[derive(Clone)]
pub(super) struct WaveRowJob {
    pub(super) key: RowKey,
    pub(super) buf_offset: usize,
    pub(super) row_bytes: usize,
    pub(super) cols: usize,
    pub(super) format: crate::offload::OffloadWeightFormat,
    pub(super) scale: Option<f32>,
    pub(super) overlay_damp: Option<f32>,
    pub(super) dt: Dtype,
}

pub(super) struct PlannedWave {
    pub(super) wave_idx: usize,
    pub(super) reads: Vec<AlignedDiskRead>,
    pub(super) expected_valid: Vec<usize>,
    pub(super) read_fragments: Vec<Vec<RowReadFragment>>,
    pub(super) row_spans: Vec<PhysicalRowSpan>,
    pub(super) row_jobs: Vec<WaveRowJob>,
    pub(super) total_raw_bytes: usize,
}

pub(super) struct ReadyWave {
    pub(super) wave_idx: usize,
    pub(super) slot: usize,
    pub(super) generation: u64,
    pub(super) row_jobs: Vec<WaveRowJob>,
}

pub(super) type WaveDecodedRows = Vec<(RowKey, RowWords)>;

pub(super) struct ScatterShared {
    pub(super) shutdown: bool,
    pub(super) cancelled: bool,
    pub(super) worker_panicked: bool,
    pub(super) alive_workers: usize,
    pub(super) io_in_progress: usize,
    pub(super) decode_in_progress: usize,
    pub(super) pending_io: VecDeque<PlannedWave>,
    pub(super) pending_decode: VecDeque<ReadyWave>,
    pub(super) wave_results: Vec<Option<Result<WaveDecodedRows>>>,
    pub(super) first_error: Option<Error>,
    pub(super) panic_hook: ScatterPanicHook,
}

pub(super) type SharedSync = (Mutex<ScatterShared>, Condvar, Condvar, Condvar);

struct WorkerExitGuard<'a>(&'a SharedSync);
impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        st.alive_workers = st.alive_workers.saturating_sub(1);
        if std::thread::panicking() {
            st.worker_panicked = true;
            st.cancelled = true;
        }
        self.0.1.notify_all();
        self.0.2.notify_all();
        self.0.3.notify_all();
    }
}

struct JobPanicGuard<'a> {
    shared: &'a SharedSync,
    is_io: bool,
    armed: bool,
}

impl Drop for JobPanicGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.worker_panicked = true;
            st.cancelled = true;
            st.pending_io.clear();
            if self.is_io {
                st.io_in_progress = st.io_in_progress.saturating_sub(1);
            } else {
                st.decode_in_progress = st.decode_in_progress.saturating_sub(1);
            }
            self.shared.1.notify_all();
            self.shared.2.notify_all();
            self.shared.3.notify_all();
        }
    }
}

pub(super) fn build_planned_waves(
    layout: &TableLayout,
    miss_keys: &[RowKey],
    overlay: &BTreeMap<RowKey, f32>,
    dt: Dtype,
) -> core::result::Result<Vec<PlannedWave>, PleStoreError> {
    if miss_keys.is_empty() {
        return Ok(Vec::new());
    }
    let mut waves = Vec::new();
    let mut start = 0usize;
    while start < miss_keys.len() {
        let end = (start + MAX_READS_PER_WAVE).min(miss_keys.len());
        let plan = layout.build_coalesced_reads(&miss_keys[start..end])?;
        let mut row_jobs = Vec::with_capacity(plan.rows.len());
        let mut buf_offset = 0usize;
        for span in &plan.rows {
            let ext: &TableExtent = layout
                .table(span.key.table_id)
                .ok_or(PleStoreError::UnknownTable { table_id: span.key.table_id })?;
            let next_off = buf_offset.checked_add(span.row_bytes).ok_or(
                PleStoreError::DimensionOverflow {
                    table_id: span.key.table_id,
                    row: span.key.row_idx,
                    col_cursor: buf_offset,
                    seg_cols: span.row_bytes,
                    total_out_cols: ext.cols,
                },
            )?;
            row_jobs.push(WaveRowJob {
                key: span.key,
                buf_offset,
                row_bytes: span.row_bytes,
                cols: ext.cols,
                format: ext.format,
                scale: ext.scale,
                overlay_damp: overlay.get(&span.key).copied(),
                dt,
            });
            buf_offset = next_off;
        }
        let padded_bytes = buf_offset.next_multiple_of(4).max(4);
        waves.push(PlannedWave {
            wave_idx: waves.len(),
            reads: plan.reads,
            expected_valid: plan.expected_valid,
            read_fragments: plan.read_fragments,
            row_spans: plan.rows,
            row_jobs,
            total_raw_bytes: padded_bytes,
        });
        start = end;
    }
    Ok(waves)
}

pub(super) fn io_producer_loop(
    shared: Arc<SharedSync>,
    ring: Arc<Mutex<HostVecRingChannel>>,
    backend: Box<dyn ScatterReadBackend>,
    shard_paths: Vec<String>,
) {
    let _exit = WorkerExitGuard(&shared);
    let mut next_slot = 0usize;
    loop {
        let (wave, panic_hook) = {
            let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            while !st.shutdown && (st.pending_io.is_empty() || st.cancelled) {
                st = shared.1.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            if st.shutdown {
                return;
            }
            let Some(w) = st.pending_io.pop_front() else {
                continue;
            };
            st.io_in_progress += 1;
            (w, st.panic_hook)
        };
        let mut jg = JobPanicGuard { shared: &shared, is_io: true, armed: true };
        if panic_hook == ScatterPanicHook::PanicInIo {
            panic!("injected scatter io worker panic");
        }

        let active_f32_elems = wave.total_raw_bytes / 4;
        let lease = loop {
            let stop = {
                let st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                st.shutdown || st.cancelled || st.worker_panicked
            };
            if stop {
                break None;
            }
            let mut acquired = None;
            for off in 0..RING_SLOTS {
                let slot = (next_slot + off) % RING_SLOTS;
                if let Ok(l) =
                    HostVecRingChannel::take_write_lease(&ring, slot, Dtype::F32, active_f32_elems)
                {
                    next_slot = (slot + 1) % RING_SLOTS;
                    acquired = Some(l);
                    break;
                }
            }
            if let Some(l) = acquired {
                break Some(l);
            }
            let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            if st.shutdown || st.cancelled || st.worker_panicked {
                break None;
            }
            st = shared.1.wait(st).unwrap_or_else(PoisonError::into_inner);
            drop(st);
        };

        let Some(mut lease) = lease else {
            let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.io_in_progress = st.io_in_progress.saturating_sub(1);
            jg.armed = false;
            shared.3.notify_all();
            continue;
        };

        let io_res = execute_wave_reads(&*backend, &shard_paths, &wave, lease.as_mut_bytes());
        match io_res {
            Ok(()) => {
                let pub_res = lease.publish();
                let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                match pub_res {
                    Ok(binding) if !st.cancelled && !st.shutdown => {
                        st.pending_decode.push_back(ReadyWave {
                            wave_idx: wave.wave_idx,
                            slot: binding.slot,
                            generation: binding.generation,
                            row_jobs: wave.row_jobs,
                        });
                        st.io_in_progress = st.io_in_progress.saturating_sub(1);
                        jg.armed = false;
                        shared.2.notify_all();
                        shared.3.notify_all();
                    }
                    Ok(binding) => {
                        drop(st);
                        let _ = ring
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .cancel_published_slot(binding.slot, binding.generation);
                        let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                        st.io_in_progress = st.io_in_progress.saturating_sub(1);
                        jg.armed = false;
                        shared.3.notify_all();
                    }
                    Err(e) => {
                        fail_io_wave(&shared, &mut st, Error::Internal(e.to_string()), &mut jg);
                    }
                }
            }
            Err(err) => {
                drop(lease);
                let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                fail_io_wave(&shared, &mut st, err, &mut jg);
            }
        }
    }
}

fn fail_io_wave(
    shared: &SharedSync,
    st: &mut ScatterShared,
    err: Error,
    jg: &mut JobPanicGuard<'_>,
) {
    st.first_error.get_or_insert(err);
    st.cancelled = true;
    st.pending_io.clear();
    st.io_in_progress = st.io_in_progress.saturating_sub(1);
    jg.armed = false;
    shared.2.notify_all();
    shared.3.notify_all();
}

fn execute_wave_reads(
    backend: &dyn ScatterReadBackend,
    shard_paths: &[String],
    wave: &PlannedWave,
    dst_raw: &mut [u8],
) -> Result<()> {
    if wave.reads.is_empty() {
        return Ok(());
    }
    let mut seen = vec![false; wave.reads.len()];
    let mut callback_err: Option<Error> = None;

    let read_res = backend.read_scatter(&wave.reads, &mut |read_idx, data| {
        if read_idx >= wave.reads.len() {
            callback_err.get_or_insert(Error::Io(format!(
                "offload: scatter callback index {read_idx} out of range ({})",
                wave.reads.len()
            )));
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "scatter callback index out of range",
            ));
        }
        if seen[read_idx] {
            callback_err.get_or_insert(Error::Io(format!(
                "offload: duplicate scatter callback for read_idx {read_idx}"
            )));
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "duplicate scatter callback",
            ));
        }
        let want_valid = wave.expected_valid[read_idx];
        if data.len() < want_valid {
            let diag = format_truncated_read_for_wave(shard_paths, wave, Some(read_idx), Some(data.len()));
            callback_err.get_or_insert(Error::Io(diag.clone()));
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, diag));
        }
        seen[read_idx] = true;
        for frag in &wave.read_fragments[read_idx] {
            let Some(src) = data.get(frag.src_offset..frag.src_offset.saturating_add(frag.len)) else {
                let diag = format_truncated_read_for_wave(shard_paths, wave, Some(read_idx), Some(data.len()));
                callback_err.get_or_insert(Error::Io(diag.clone()));
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, diag));
            };
            let dst_base = wave.row_jobs[frag.row_slot].buf_offset + frag.dst_offset;
            let Some(dst) = dst_raw.get_mut(dst_base..dst_base.saturating_add(frag.len)) else {
                callback_err.get_or_insert(Error::Internal("scatter wave buffer overflow".into()));
                return Err(std::io::Error::other("scatter wave buffer overflow"));
            };
            dst.copy_from_slice(src);
        }
        Ok(())
    });

    if let Some(err) = callback_err {
        return Err(err);
    }
    if let Err(io_err) = read_res {
        if io_err.kind() == std::io::ErrorKind::UnexpectedEof {
            let first_missing = seen.iter().position(|&b| !b);
            return Err(Error::Io(format_truncated_read_for_wave(
                shard_paths,
                wave,
                first_missing,
                None,
            )));
        }
        return Err(Error::Io(io_err.to_string()));
    }
    if let Some(missing_idx) = seen.iter().position(|&b| !b) {
        return Err(Error::Io(format!(
            "offload: missing scatter completion for read_idx {missing_idx}"
        )));
    }
    Ok(())
}

fn format_truncated_read_for_wave(
    shard_paths: &[String],
    wave: &PlannedWave,
    read_idx: Option<usize>,
    got_valid: Option<usize>,
) -> String {
    let target_idx = read_idx.unwrap_or(0).min(wave.reads.len().saturating_sub(1));
    let read = wave.reads[target_idx];
    let path = shard_paths
        .get(read.file_idx as usize)
        .map_or("<unknown>", String::as_str);
    let actual_disk_len = got_valid
        .map(|g| read.aligned_offset.saturating_add(g as u64))
        .or_else(|| std::fs::metadata(path).ok().map(|m| m.len()));
    let frags = &wave.read_fragments[target_idx];
    let chosen_span = actual_disk_len
        .and_then(|disk_len| {
            frags
                .iter()
                .map(|f| wave.row_spans[f.row_slot])
                .find(|s| s.byte_offset.saturating_add(s.row_bytes as u64) > disk_len)
        })
        .or_else(|| frags.last().map(|f| wave.row_spans[f.row_slot]))
        .unwrap_or_else(|| wave.row_spans[0]);
    format!(
        "offload: external shard {path}: truncated read at offset {} (expected {} bytes)",
        chosen_span.byte_offset, chosen_span.row_bytes
    )
}

pub(super) fn decode_consumer_loop(
    shared: Arc<SharedSync>,
    ring: Arc<Mutex<HostVecRingChannel>>,
) {
    let _exit = WorkerExitGuard(&shared);
    let mut f32_buf = Vec::<f32>::new();
    loop {
        let (ready, panic_hook) = {
            let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            while !st.shutdown && st.pending_decode.is_empty() {
                st = shared.2.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            if st.shutdown && st.pending_decode.is_empty() {
                return;
            }
            let Some(rw) = st.pending_decode.pop_front() else {
                continue;
            };
            st.decode_in_progress += 1;
            (rw, st.panic_hook)
        };
        let mut jg = JobPanicGuard { shared: &shared, is_io: false, armed: true };
        let decoded = match HostVecRingChannel::take_read_lease(&ring, ready.slot, ready.generation) {
            Ok(lease) => {
                if panic_hook == ScatterPanicHook::PanicInDecode {
                    panic!("injected scatter decode worker panic");
                }
                let raw_all = lease.as_bytes();
                let mut out = Vec::with_capacity(ready.row_jobs.len());
                let mut dec_res: Result<()> = Ok(());
                for job in &ready.row_jobs {
                    let Some(raw) = raw_all.get(job.buf_offset..job.buf_offset + job.row_bytes) else {
                        dec_res = Err(Error::Internal("scatter decode raw slice out of bounds".into()));
                        break;
                    };
                    f32_buf.resize(job.cols, 0.0);
                    if let Err(e) = job.format.decode_row_f32(&mut f32_buf, raw, job.scale) {
                        dec_res = Err(e);
                        break;
                    }
                    if let Some(sc) = job.overlay_damp {
                        if sc == 0.0 {
                            f32_buf.fill(0.0_f32);
                        } else {
                            for v in &mut f32_buf {
                                *v = reference::ops::mul(*v, sc);
                            }
                        }
                    }
                    match RowWords::from_f32_slice(&f32_buf, job.dt) {
                        Ok(rw) => out.push((job.key, rw)),
                        Err(e) => {
                            dec_res = Err(e);
                            break;
                        }
                    }
                }
                let _ = lease.release();
                dec_res.map(|()| out)
            }
            Err(e) => Err(Error::Internal(e.to_string())),
        };

        let mut st = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Err(ref e) = decoded {
            st.first_error.get_or_insert_with(|| e.clone());
            st.cancelled = true;
            st.pending_io.clear();
        }
        if ready.wave_idx < st.wave_results.len() {
            st.wave_results[ready.wave_idx] = Some(decoded);
        }
        st.decode_in_progress = st.decode_in_progress.saturating_sub(1);
        jg.armed = false;
        shared.1.notify_all();
        shared.3.notify_all();
    }
}
