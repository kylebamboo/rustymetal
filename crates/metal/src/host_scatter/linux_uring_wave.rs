//! Linux `io_uring` wave submission, CQE reaping, and runtime `O_DIRECT` buffered-fd downgrade.

use super::linux_abi::{
    IORING_ENTER_GETEVENTS, IORING_OP_READ, IORING_OP_READ_FIXED, IOSQE_FIXED_FILE, IoUringSqe,
    LINUX_EINVAL, LINUX_EOPNOTSUPP, sys_io_uring_enter,
};
use super::linux_uring::{IoUringState, drain_ready_cqes};
use super::{AlignedDiskRead, DIRECT_ALIGN};
use crate::posix_consts::ERRNO_EINTR;
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::sync::atomic::Ordering;

struct UringWaveGuard<'a> {
    st: &'a mut IoUringState,
    active: bool,
}

impl Drop for UringWaveGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && (self.st.tracker.inflight > 0
                || self.st.tracker.published_unsubmitted > 0
                || self.st.tracker.poisoned)
        {
            let drained = self.st.drain_or_leak();
            self.st.tracker.finish_submit_failure(drained);
        }
    }
}

pub(super) fn execute_uring_waves(
    st: &mut IoUringState,
    reads: &[AlignedDiskRead],
    expected: &[usize],
    base_ptr: *mut u8,
    buf_index: Option<u16>,
    dst_off_for: impl Fn(usize) -> usize,
) -> io::Result<()> {
    let mut guard = UringWaveGuard { st, active: true };
    let mut progress = vec![0usize; reads.len()];
    let mut pending: Vec<usize> = (0..reads.len()).collect();
    let mut pending_head = 0usize;

    while pending_head < pending.len() {
        let wave_cap = guard.st.wave_slots;
        let batch_end = (pending_head + wave_cap).min(pending.len());
        let batch_start = pending_head;
        pending_head = batch_end;
        let batch_len = batch_end - batch_start;

        // Publish SQEs for this batch.
        {
            let st = &mut *guard.st;
            let Some(ring) = st.ring.as_ref() else {
                return Err(io::Error::new(ErrorKind::BrokenPipe, "io_uring ring unavailable"));
            };
            let mask = ring.sq_mask();
            let mut tail = ring.sq_tail().load(Ordering::Relaxed);
            for &idx in &pending[batch_start..batch_end] {
                let r = reads[idx];
                let done = progress[idx];
                let rem_valid = expected[idx] - done;
                let shard = &st.shards[r.file_idx as usize];
                let direct = shard.direct_io;
                let req_len = if direct {
                    if !done.is_multiple_of(DIRECT_ALIGN) {
                        // Finish unaligned short-read tail via bounded buffered `read_at` below.
                        0usize
                    } else {
                        rem_valid.next_multiple_of(DIRECT_ALIGN)
                    }
                } else {
                    rem_valid
                };
                if req_len == 0 {
                    // Should not happen because unaligned short-read remainders are finished
                    // on the buffered fd right after CQE reap.
                    return Err(io::Error::other("unaligned O_DIRECT short read offset"));
                }
                let use_fixed_file =
                    ring.files_registered && (r.file_idx as usize) < ring.registered_file_count
                        && !shard.direct_fallback_logged;
                let (fd, sqe_flags) = if use_fixed_file {
                    (i32::from(r.file_idx), IOSQE_FIXED_FILE)
                } else {
                    (shard.file.as_raw_fd(), 0u8)
                };
                let addr = (base_ptr as usize + dst_off_for(idx) + done) as u64;
                let sqe = IoUringSqe {
                    opcode: if buf_index.is_some() { IORING_OP_READ_FIXED } else { IORING_OP_READ },
                    flags: sqe_flags,
                    fd,
                    off: r.aligned_offset + done as u64,
                    addr,
                    len: req_len as u32,
                    user_data: idx as u64,
                    buf_index: buf_index.unwrap_or(0),
                    ..IoUringSqe::default()
                };
                ring.write_sqe(tail & mask, sqe);
                tail = tail.wrapping_add(1);
            }
            ring.sq_tail().store(tail, Ordering::Release);
            st.tracker.record_published(batch_len)?;
        }

        // Submit all published SQEs, handling partial accepts and EINTR.
        while guard.st.tracker.published_unsubmitted > 0 {
            let ring_fd = guard.st.ring.as_ref().map_or(-1, |r| r.ring_fd);
            let to_submit = guard.st.tracker.published_unsubmitted as u32;
            match sys_io_uring_enter(ring_fd, to_submit, 0, 0) {
                Ok(n) if n > 0 => {
                    if let Err(e) = guard.st.tracker.record_submitted(n) {
                        let _ = guard.st.drain_or_leak();
                        return Err(e);
                    }
                }
                Ok(_) => {
                    let drained = guard.st.drain_or_leak();
                    guard.st.tracker.finish_submit_failure(drained);
                    return Err(io::Error::other("io_uring_enter returned 0 progress"));
                }
                Err(e) if e.raw_os_error() == Some(ERRNO_EINTR) => continue,
                Err(e) => {
                    let drained = guard.st.drain_or_leak();
                    guard.st.tracker.finish_submit_failure(drained);
                    return Err(e);
                }
            }
        }

        // Reap all inflight CQEs before inspecting errors or retrying short reads / O_DIRECT downgrade.
        let mut first_err: Option<io::Error> = None;
        let mut retry_indices: Vec<usize> = Vec::new();
        let mut direct_downgrade: Vec<(usize, i32)> = Vec::new();
        let mut buffered_tail_indices: Vec<usize> = Vec::new();
        while guard.st.tracker.inflight > 0 {
            let reap_res = {
                let st = &mut *guard.st;
                match st.ring.as_ref() {
                    Some(ring) => drain_ready_cqes(ring, &mut st.tracker, |ud, res| {
                        let idx = ud as usize;
                        if idx >= reads.len() {
                            first_err.get_or_insert_with(|| {
                                io::Error::other("invalid io_uring user_data")
                            });
                            return;
                        }
                        if res < 0 {
                            let errno = -res;
                            let fidx = reads[idx].file_idx as usize;
                            if st.shards[fidx].direct_io
                                && matches!(errno, LINUX_EINVAL | LINUX_EOPNOTSUPP)
                            {
                                direct_downgrade.push((idx, errno));
                            } else {
                                first_err.get_or_insert_with(|| io::Error::from_raw_os_error(errno));
                            }
                        } else if res == 0 {
                            let r = reads[idx];
                            let done = progress[idx];
                            let off = r.aligned_offset + done as u64;
                            let want = expected[idx] - done;
                            first_err.get_or_insert_with(|| {
                                io::Error::new(
                                    ErrorKind::UnexpectedEof,
                                    format!(
                                        "weight_transport: short read at offset {off} (got 0 of {want} bytes)"
                                    ),
                                )
                            });
                        } else {
                            let got = (res as usize).min(expected[idx] - progress[idx]);
                            progress[idx] += got;
                            if progress[idx] < expected[idx] {
                                let fidx = reads[idx].file_idx as usize;
                                if st.shards[fidx].direct_io
                                    && !progress[idx].is_multiple_of(DIRECT_ALIGN)
                                {
                                    buffered_tail_indices.push(idx);
                                } else {
                                    retry_indices.push(idx);
                                }
                            }
                        }
                    }),
                    None => Ok(0),
                }
            };
            let reaped_now = match reap_res {
                Ok(n) => n,
                Err(e) => {
                    let _ = guard.st.drain_or_leak();
                    return Err(e);
                }
            };
            if guard.st.tracker.inflight == 0 {
                break;
            }
            if reaped_now > 0 {
                continue;
            }
            let ring_fd = guard.st.ring.as_ref().map_or(-1, |r| r.ring_fd);
            match sys_io_uring_enter(ring_fd, 0, 1, IORING_ENTER_GETEVENTS) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(ERRNO_EINTR) => continue,
                Err(e) => {
                    let _ = guard.st.drain_or_leak();
                    return Err(e);
                }
            }
        }

        // Apply per-shard runtime `O_DIRECT` -> buffered-fd downgrade after all CQEs reaped.
        for (idx, errno) in direct_downgrade {
            let fidx = reads[idx].file_idx as usize;
            guard.st.shards[fidx].downgrade_direct_to_buffered(errno);
            retry_indices.push(idx);
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        // Finish any unaligned `O_DIRECT` short-read remainder synchronously via buffered `read_at`
        // (zero inflight CQEs so host writes to `[dst_off + done .. dst_off + expected]` are exclusive).
        for idx in buffered_tail_indices {
            let r = reads[idx];
            let fidx = r.file_idx as usize;
            let file = guard.st.shards[fidx].buffered_file();
            while progress[idx] < expected[idx] {
                let done = progress[idx];
                let rem = expected[idx] - done;
                let off = r.aligned_offset + done as u64;
                // SAFETY: `inflight == 0`; `[dst_off_for(idx) + done, +rem)` is within the validated
                // non-overlapping destination range of `base_ptr`.
                let dst = unsafe { core::slice::from_raw_parts_mut(base_ptr.add(dst_off_for(idx) + done), rem) };
                let n = crate::sys::fs::read_at(file, dst, off)?;
                if n == 0 {
                    return Err(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        format!(
                            "weight_transport: short read at offset {off} (got 0 of {rem} bytes)"
                        ),
                    ));
                }
                progress[idx] += n;
            }
        }

        pending.extend(retry_indices);
    }
    guard.active = false;
    Ok(())
}
