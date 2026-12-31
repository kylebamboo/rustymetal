//! Windows `x86_64-pc-windows-msvc` IOCP scatter backend (`WinIocpUnbuffered` -> `WinIocpBuffered`).
//!
//! Zero external crates, zero `c_long`/`c_ulong`, zero `std::fs::canonicalize`: enforces strict
//! `O_NOFOLLOW` parity via `FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS`, verifies
//! `FILE_TYPE_DISK` + non-reparse/non-directory attributes + `FileStorageInfo` logical sector size,
//! accounts for every packet returned by `GetQueuedCompletionStatusEx` via `IocpBatchAccountant`,
//! and bounds cleanup drains with `BoundedDrainTracker` + `drain_or_leak_resources`.

use super::{
    AlignedBounceSlab, AlignedDiskRead, BOUNCE_SLOT_STRIDE, BoundedDrainTracker, DEFAULT_WAVE_SLOTS,
    DIRECT_ALIGN, DRAIN_WAIT_MS, DrainStepDecision, IOCP_BATCH_CAPACITY, ScatterBackendKind,
    ScatterReadBackend, WaveGate, drain_or_leak_resources, drive_iocp_reap_loop, nofollow_refusal,
    validate_aligned_reads,
};
use crate::win32_abi::{
    ByHandleFileInformation, ERROR_INVALID_PARAMETER, FILE_ATTRIBUTE_DIRECTORY,
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_INFO_BY_HANDLE_CLASS_STORAGE, FILE_READ_ATTRIBUTES,
    FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS,
    FILE_TYPE_DISK, FileStorageInfo, GENERIC_READ, INFINITE, INVALID_HANDLE_VALUE, OPEN_EXISTING,
    Overlapped, OverlappedEntry, ReadFileOutcome, classify_readfile_result, ntstatus_is_error,
    plan_iocp_open_flags, should_use_unbuffered_sector_size,
};
use core::ffi::c_void;
use core::ptr;
use std::io::{self, ErrorKind};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut c_void,
    ) -> *mut c_void;
    fn GetFileType(h_file: *mut c_void) -> u32;
    fn GetFileInformationByHandle(
        h_file: *mut c_void,
        lp_file_information: *mut ByHandleFileInformation,
    ) -> i32;
    fn GetFileInformationByHandleEx(
        h_file: *mut c_void,
        file_information_class: u32,
        lp_file_information: *mut c_void,
        dw_buffer_size: u32,
    ) -> i32;
    fn CreateIoCompletionPort(
        file_handle: *mut c_void,
        existing_completion_port: *mut c_void,
        completion_key: usize,
        number_of_concurrent_threads: u32,
    ) -> *mut c_void;
    fn SetFileCompletionNotificationModes(file_handle: *mut c_void, flags: u8) -> i32;
    fn ReadFile(
        h_file: *mut c_void,
        lp_buffer: *mut c_void,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;
    fn GetQueuedCompletionStatusEx(
        completion_port: *mut c_void,
        lp_completion_port_entries: *mut OverlappedEntry,
        ul_count: u32,
        ul_num_entries_removed: *mut u32,
        dw_milliseconds: u32,
        f_alertable: i32,
    ) -> i32;
    fn GetOverlappedResult(
        h_file: *mut c_void,
        lp_overlapped: *const Overlapped,
        lp_number_of_bytes_transferred: *mut u32,
        b_wait: i32,
    ) -> i32;
    fn CancelIoEx(h_file: *mut c_void, lp_overlapped: *const Overlapped) -> i32;
    fn GetLastError() -> u32;
}

fn to_wide_path(path: &Path) -> io::Result<Vec<u16>> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(io::Error::new(ErrorKind::InvalidInput, "path contains interior NUL"));
    }
    wide.push(0);
    Ok(wide)
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct WinFileKey {
    vol: u32,
    idx_hi: u32,
    idx_lo: u32,
}

fn open_verified_overlapped(path: &Path, unbuffered: bool) -> io::Result<(OwnedHandle, u64, WinFileKey)> {
    let wide = to_wide_path(path)?;
    let access = GENERIC_READ | FILE_READ_ATTRIBUTES;
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    let flags = plan_iocp_open_flags(unbuffered);
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; flags enforce `FILE_FLAG_OPEN_REPARSE_POINT`.
    let raw = unsafe {
        CreateFileW(wide.as_ptr(), access, share, ptr::null_mut(), OPEN_EXISTING, flags, ptr::null_mut())
    };
    if raw == INVALID_HANDLE_VALUE || raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a newly created valid Win32 handle uniquely owned here.
    let handle = unsafe { OwnedHandle::from_raw_handle(raw) };

    // SAFETY: `handle` is live for this call.
    if unsafe { GetFileType(handle.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(nofollow_refusal());
    }
    let mut info = ByHandleFileInformation::default();
    // SAFETY: `info` is a valid 52-byte writable `BY_HANDLE_FILE_INFORMATION`.
    if unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &raw mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if (info.dw_file_attributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0 {
        return Err(nofollow_refusal());
    }
    let len = (u64::from(info.n_file_size_high) << 32) | u64::from(info.n_file_size_low);
    let key = WinFileKey {
        vol: info.dw_volume_serial_number,
        idx_hi: info.n_file_index_high,
        idx_lo: info.n_file_index_low,
    };
    Ok((handle, len, key))
}

struct WindowsShard {
    handle: OwnedHandle,
    len: u64,
    unbuffered: bool,
    skip_on_success: bool,
}

fn open_windows_shard(path: &Path) -> io::Result<WindowsShard> {
    match open_verified_overlapped(path, true) {
        Ok((handle, len, orig_key)) => {
            let mut storage = FileStorageInfo::default();
            // SAFETY: `storage` is a valid 28-byte writable `FILE_STORAGE_INFO`.
            let ok = unsafe {
                GetFileInformationByHandleEx(
                    handle.as_raw_handle(),
                    FILE_INFO_BY_HANDLE_CLASS_STORAGE,
                    (&raw mut storage).cast::<c_void>(),
                    size_of::<FileStorageInfo>() as u32,
                )
            };
            let sector_ok = ok != 0
                && should_use_unbuffered_sector_size(storage.logical_bytes_per_sector, DIRECT_ALIGN);
            if sector_ok {
                return Ok(WindowsShard { handle, len, unbuffered: true, skip_on_success: false });
            }
            // Keep `handle` live during buffered reopen and verify exact identity match.
            let (buffered, b_len, b_key) = open_verified_overlapped(path, false)?;
            if b_key != orig_key {
                return Err(nofollow_refusal());
            }
            drop(handle);
            Ok(WindowsShard { handle: buffered, len: b_len, unbuffered: false, skip_on_success: false })
        }
        Err(e) if e.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) => {
            let (buffered, len, _) = open_verified_overlapped(path, false)?;
            Ok(WindowsShard { handle: buffered, len, unbuffered: false, skip_on_success: false })
        }
        Err(e) => Err(e),
    }
}

struct IocpResources {
    iocp: OwnedHandle,
    overlapped_pool: Box<[Overlapped]>,
}

// SAFETY: `IocpResources` owns its IOCP handle and fixed overlapped array exclusively behind `Mutex`.
unsafe impl Send for IocpResources {}

struct IocpState {
    res: Option<IocpResources>,
    shards: Vec<WindowsShard>,
    slabs: Vec<AlignedBounceSlab>,
    pending_iocp: usize,
    poisoned: bool,
}

impl IocpState {
    fn poison_and_leak_immediately(&mut self) {
        self.poisoned = true;
        let _ = drain_or_leak_resources(
            &mut self.pending_iocp,
            &mut self.poisoned,
            &mut self.slabs,
            &mut self.res,
            &mut self.shards,
            |_| {},
            |_| false,
        );
    }

    fn cancel_and_drain_or_leak(&mut self) -> bool {
        if self.pending_iocp == 0 && !self.poisoned {
            return true;
        }
        if self.pending_iocp > 0 {
            for sh in &self.shards {
                // SAFETY: `sh.handle` is a live file handle; null overlapped cancels all thread I/O on it.
                let _ = unsafe { CancelIoEx(sh.handle.as_raw_handle(), ptr::null()) };
            }
        }
        let iocp_raw = self.res.as_ref().map_or(ptr::null_mut(), |r| r.iocp.as_raw_handle());
        let mut tracker = BoundedDrainTracker::default();
        let mut entries = [OverlappedEntry::default(); IOCP_BATCH_CAPACITY];

        drain_or_leak_resources(
            &mut self.pending_iocp,
            &mut self.poisoned,
            &mut self.slabs,
            &mut self.res,
            &mut self.shards,
            |_| {},
            |pending| {
                if iocp_raw.is_null() {
                    return *pending == 0;
                }
                while *pending > 0 {
                    let mut removed: u32 = 0;
                    // SAFETY: `iocp_raw` is valid; `entries` has `IOCP_BATCH_CAPACITY` capacity; finite `DRAIN_WAIT_MS`.
                    let ok = unsafe {
                        GetQueuedCompletionStatusEx(
                            iocp_raw,
                            entries.as_mut_ptr(),
                            entries.len() as u32,
                            &raw mut removed,
                            DRAIN_WAIT_MS,
                            0,
                        )
                    };
                    // SAFETY: reads thread-local Win32 error immediately after failed call.
                    let err_code = if ok == 0 { unsafe { GetLastError() } } else { 0 };
                    match tracker.record_poll(pending, ok != 0, removed as usize, err_code) {
                        DrainStepDecision::Done => return true,
                        DrainStepDecision::Continue => continue,
                        DrainStepDecision::AbortPoison => return false,
                    }
                }
                true
            },
        )
    }
}

impl Drop for IocpState {
    fn drop(&mut self) {
        if self.pending_iocp > 0 || self.poisoned {
            let _ = self.cancel_and_drain_or_leak();
        }
    }
}

/// Windows IOCP scatter backend (`WinIocpUnbuffered` or `WinIocpBuffered`).
pub struct WindowsIocpScatter {
    kind: ScatterBackendKind,
    shard_lens: Vec<u64>,
    wave_gate: WaveGate,
    state: Mutex<IocpState>,
}

impl WindowsIocpScatter {
    pub fn open(shard_paths: &[PathBuf]) -> io::Result<Self> {
        let mut shards: Vec<WindowsShard> =
            shard_paths.iter().map(|p| open_windows_shard(p)).collect::<io::Result<_>>()?;
        let shard_lens: Vec<u64> = shards.iter().map(|s| s.len).collect();
        let all_unbuffered = shards.iter().all(|s| s.unbuffered);
        let kind = if all_unbuffered {
            ScatterBackendKind::WinIocpUnbuffered
        } else {
            ScatterBackendKind::WinIocpBuffered
        };

        // SAFETY: creates a new IOCP not yet associated with any file handle.
        let iocp_raw = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 0) };
        if iocp_raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `iocp_raw` is a newly created owned IOCP handle.
        let iocp = unsafe { OwnedHandle::from_raw_handle(iocp_raw) };

        for (idx, sh) in shards.iter_mut().enumerate() {
            // SAFETY: associates `sh.handle` with `iocp` using `idx` as completion key.
            let assoc = unsafe {
                CreateIoCompletionPort(sh.handle.as_raw_handle(), iocp.as_raw_handle(), idx, 0)
            };
            if assoc.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: best-effort opt-in to skip IOCP packet when `ReadFile` finishes synchronously.
            let skip_ok = unsafe {
                SetFileCompletionNotificationModes(
                    sh.handle.as_raw_handle(),
                    FILE_SKIP_COMPLETION_PORT_ON_SUCCESS,
                )
            };
            sh.skip_on_success = skip_ok != 0;
        }

        let slab = AlignedBounceSlab::new(DEFAULT_WAVE_SLOTS * BOUNCE_SLOT_STRIDE)?;
        let overlapped_pool = vec![Overlapped::default(); DEFAULT_WAVE_SLOTS].into_boxed_slice();
        Ok(Self {
            kind,
            shard_lens,
            wave_gate: WaveGate::new(),
            state: Mutex::new(IocpState {
                res: Some(IocpResources { iocp, overlapped_pool }),
                shards,
                slabs: vec![slab],
                pending_iocp: 0,
                poisoned: false,
            }),
        })
    }
}

impl ScatterReadBackend for WindowsIocpScatter {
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
        let _gate = self.wave_gate.acquire()?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.poisoned || st.pending_iocp > 0 {
            return Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "IOCP scatter backend is poisoned or has unresolved pending operations",
            ));
        }
        if reads.is_empty() {
            return Ok(());
        }

        for wave_start in (0..reads.len()).step_by(DEFAULT_WAVE_SLOTS) {
            let wave_end = (wave_start + DEFAULT_WAVE_SLOTS).min(reads.len());
            let wave_reads = &reads[wave_start..wave_end];
            let wave_expected = &expected[wave_start..wave_end];
            execute_iocp_wave(&mut st, wave_reads, wave_expected)?;
            let base_ptr = st
                .slabs
                .first()
                .ok_or_else(|| io::Error::new(ErrorKind::BrokenPipe, "missing IOCP bounce slab"))?
                .as_mut_ptr();
            for (slot, &valid) in wave_expected.iter().enumerate() {
                // SAFETY: all pending IOCP ops for this wave are reaped (`pending_iocp == 0`).
                let slice = unsafe {
                    core::slice::from_raw_parts(
                        base_ptr.add(slot * BOUNCE_SLOT_STRIDE).cast_const(),
                        valid,
                    )
                };
                on_slot(wave_start + slot, slice)?;
            }
        }
        Ok(())
    }
}

struct IocpWaveGuard<'a> {
    st: &'a mut IocpState,
    active: bool,
}

impl Drop for IocpWaveGuard<'_> {
    fn drop(&mut self) {
        if self.active && (self.st.pending_iocp > 0 || self.st.poisoned) {
            let _ = self.st.cancel_and_drain_or_leak();
        }
    }
}

fn execute_iocp_wave(
    st: &mut IocpState,
    reads: &[AlignedDiskRead],
    expected: &[usize],
) -> io::Result<()> {
    let mut guard = IocpWaveGuard { st, active: true };
    let mut progress = vec![0usize; reads.len()];
    let mut active_slots: Vec<usize> = (0..reads.len()).collect();

    while !active_slots.is_empty() {
        let to_issue = core::mem::take(&mut active_slots);
        let mut first_err: Option<io::Error> = None;
        let base_ptr = guard
            .st
            .slabs
            .first()
            .ok_or_else(|| io::Error::new(ErrorKind::BrokenPipe, "missing bounce slab"))?
            .as_mut_ptr();

        for &slot in &to_issue {
            let st = &mut *guard.st;
            let r = reads[slot];
            let done = progress[slot];
            let rem_valid = expected[slot] - done;
            let sh = &st.shards[r.file_idx as usize];
            let req_len = if sh.unbuffered {
                if !done.is_multiple_of(DIRECT_ALIGN) {
                    first_err.get_or_insert_with(|| {
                        io::Error::other("unaligned unbuffered short read offset")
                    });
                    break;
                }
                rem_valid.next_multiple_of(DIRECT_ALIGN)
            } else {
                rem_valid
            };
            let off = r.aligned_offset + done as u64;
            let Some(res) = st.res.as_mut() else {
                return Err(io::Error::new(ErrorKind::BrokenPipe, "IOCP resources unavailable"));
            };
            let ov = &mut res.overlapped_pool[slot];
            *ov = Overlapped {
                offset: off as u32,
                offset_high: (off >> 32) as u32,
                ..Overlapped::default()
            };
            // SAFETY: `base_ptr + slot * BOUNCE_SLOT_STRIDE + done` is valid for `req_len`
            // writable bytes, `lpNumberOfBytesRead` is NULL per Win32 overlapped `ReadFile`
            // contract, and `ov` lives inside the fixed `Box<[Overlapped]>`.
            let ok = unsafe {
                ReadFile(
                    sh.handle.as_raw_handle(),
                    base_ptr.add(slot * BOUNCE_SLOT_STRIDE + done).cast::<c_void>(),
                    req_len as u32,
                    ptr::null_mut(),
                    &raw mut *ov,
                )
            };
            // SAFETY: reads thread-local Win32 error immediately after `ReadFile`.
            let last_err = if ok == 0 { unsafe { GetLastError() } } else { 0 };
            match classify_readfile_result(ok, last_err, sh.skip_on_success) {
                ReadFileOutcome::Pending => st.pending_iocp += 1,
                ReadFileOutcome::SyncComplete => {
                    let sync_read = ov.internal_high;
                    if sync_read == 0 {
                        first_err.get_or_insert_with(|| {
                            io::Error::new(ErrorKind::UnexpectedEof, "premature sync EOF in ReadFile")
                        });
                        break;
                    }
                    let got = sync_read.min(rem_valid);
                    progress[slot] += got;
                    if progress[slot] < expected[slot] {
                        active_slots.push(slot);
                    }
                }
                ReadFileOutcome::Eof => {
                    if progress[slot] < expected[slot] {
                        first_err.get_or_insert_with(|| {
                            io::Error::new(ErrorKind::UnexpectedEof, "unexpected ERROR_HANDLE_EOF")
                        });
                        break;
                    }
                }
                ReadFileOutcome::Failed(code) => {
                    first_err.get_or_insert_with(|| io::Error::from_raw_os_error(code as i32));
                    break;
                }
            }
        }

        if let Some(err) = first_err {
            let _ = guard.st.cancel_and_drain_or_leak();
            return Err(err);
        }

        let mut entries = [OverlappedEntry::default(); IOCP_BATCH_CAPACITY];
        let pool_base = guard
            .st
            .res
            .as_ref()
            .map_or(0usize, |r| r.overlapped_pool.as_ptr() as usize);
        let iocp_raw = guard
            .st
            .res
            .as_ref()
            .map_or(ptr::null_mut(), |r| r.iocp.as_raw_handle());
        let pending_start = guard.st.pending_iocp;
        let mut ctx = (&mut *guard.st, &mut progress, &mut active_slots);
        drive_iocp_reap_loop(
            &mut ctx,
            pending_start,
            &mut entries,
            |_ctx, buf| {
                let mut removed: u32 = 0;
                // SAFETY: `iocp_raw` is valid; `buf` holds `IOCP_BATCH_CAPACITY` records.
                let ok = unsafe {
                    GetQueuedCompletionStatusEx(
                        iocp_raw,
                        buf.as_mut_ptr(),
                        buf.len() as u32,
                        &raw mut removed,
                        INFINITE,
                        0,
                    )
                };
                if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(removed as usize) }
            },
            |ctx, entry| {
                let (st, progress, active_slots) = ctx;
                let ov_addr = entry.lp_overlapped as usize;
                let stride = size_of::<Overlapped>();
                if ov_addr < pool_base || !(ov_addr - pool_base).is_multiple_of(stride) {
                    return Err(io::Error::other("IOCP completion pointer outside overlapped pool"));
                }
                let slot = (ov_addr - pool_base) / stride;
                if slot >= reads.len() {
                    return Err(io::Error::other("IOCP completion slot index out of range"));
                }
                if ntstatus_is_error(entry.internal) {
                    let sh = &st.shards[reads[slot].file_idx as usize];
                    let mut xfer = 0u32;
                    // SAFETY: queries exact Win32 error for completed overlapped packet (`bWait = 0`).
                    let ov_ok = unsafe {
                        GetOverlappedResult(
                            sh.handle.as_raw_handle(),
                            entry.lp_overlapped.cast_const(),
                            &raw mut xfer,
                            0,
                        )
                    };
                    let err = if ov_ok == 0 {
                        io::Error::last_os_error()
                    } else {
                        io::Error::other(format!("IOCP NTSTATUS failure: 0x{:08x}", entry.internal as u32))
                    };
                    return Err(err);
                }
                let got_raw = entry.dw_number_of_bytes_transferred as usize;
                if got_raw == 0 {
                    return Err(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "premature 0-byte IOCP completion",
                    ));
                }
                let got = got_raw.min(expected[slot] - progress[slot]);
                progress[slot] += got;
                if progress[slot] < expected[slot] {
                    active_slots.push(slot);
                }
                Ok(())
            },
            |ctx, p| ctx.0.pending_iocp = p,
            |ctx| ctx.0.cancel_and_drain_or_leak(),
            |ctx| ctx.0.poison_and_leak_immediately(),
        )?;
    }
    guard.active = false;
    Ok(())
}
