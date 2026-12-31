//! Owned, overlapped parent endpoints and inheritable synchronous child endpoints.

use super::{Handle, own_handle, wait};
use crate::sys_process::wait_slice;
use crate::sys_process::windows_layout::SecurityAttributes;
use crate::win32_abi::Overlapped;
use core::ffi::c_void;
use std::io::{self, ErrorKind};
use std::os::windows::io::{AsRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

const ERROR_BROKEN_PIPE: i32 = 109;
const ERROR_NO_DATA: i32 = 232;
const ERROR_IO_PENDING: i32 = 997;
static NEXT_PIPE: AtomicU64 = AtomicU64::new(0);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateNamedPipeW(
        name: *const u16,
        access: u32,
        mode: u32,
        instances: u32,
        out_size: u32,
        in_size: u32,
        timeout: u32,
        attributes: *mut c_void,
    ) -> Handle;
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share: u32,
        attributes: *mut c_void,
        disposition: u32,
        flags: u32,
        template: Handle,
    ) -> Handle;
    fn CreateEventW(attributes: *mut c_void, manual: i32, initial: i32, name: *const u16)
    -> Handle;
    fn GetNamedPipeClientProcessId(pipe: Handle, pid: *mut u32) -> i32;
    fn PeekNamedPipe(
        pipe: Handle,
        buffer: *mut c_void,
        size: u32,
        read: *mut u32,
        available: *mut u32,
        remaining: *mut u32,
    ) -> i32;
    fn ReadFile(
        pipe: Handle,
        buffer: *mut c_void,
        size: u32,
        read: *mut u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn WriteFile(
        pipe: Handle,
        buffer: *const c_void,
        size: u32,
        written: *mut u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn CancelIoEx(pipe: Handle, overlapped: *const Overlapped) -> i32;
    fn GetOverlappedResult(
        pipe: Handle,
        overlapped: *const Overlapped,
        count: *mut u32,
        wait: i32,
    ) -> i32;
}

pub(super) struct Pipe(pub(super) OwnedHandle);

impl Pipe {
    pub(super) fn pair(parent_reads: bool) -> io::Result<(Self, OwnedHandle)> {
        let sequence = NEXT_PIPE.fetch_add(1, Ordering::Relaxed);
        let name: Vec<_> = format!(
            r"\\.\pipe\rustymetal-reward-{}-{sequence}",
            std::process::id()
        )
        .encode_utf16()
        .chain([0])
        .collect();
        let direction = if parent_reads { 0x1 } else { 0x2 };
        const OVERLAPPED_FIRST_INSTANCE: u32 = 0x4008_0000;
        const REJECT_REMOTE: u32 = 8;
        // SAFETY: name is NUL terminated. The parent endpoint is created non-inheritable.
        let raw = unsafe {
            CreateNamedPipeW(
                name.as_ptr(),
                OVERLAPPED_FIRST_INSTANCE | direction,
                REJECT_REMOTE,
                1,
                65536,
                65536,
                0,
                null_mut(),
            )
        };
        let parent = own_handle(raw)?;
        let access = if parent_reads {
            0x4000_0000
        } else {
            0x8000_0000
        };
        let mut security = SecurityAttributes {
            length: std::mem::size_of::<SecurityAttributes>() as u32,
            descriptor: null_mut(),
            inherit: 1,
        };
        // SAFETY: the name and the initialized SECURITY_ATTRIBUTES live through the call.
        let raw = unsafe {
            CreateFileW(
                name.as_ptr(),
                access,
                0,
                (&raw mut security).cast(),
                3,
                0,
                null_mut(),
            )
        };
        let child = own_handle(raw)?;
        let mut pid = 0;
        // SAFETY: parent owns the connected pipe and pid is a valid output.
        let queried = unsafe { GetNamedPipeClientProcessId(parent.as_raw_handle(), &raw mut pid) };
        if queried == 0 || pid != std::process::id() {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "unexpected named pipe client",
            ));
        }
        Ok((Self(parent), child))
    }

    pub(super) fn has_output(&self) -> io::Result<bool> {
        let mut available = 0;
        // SAFETY: the registered read endpoint is owned; only the available count is requested.
        let ok = unsafe {
            PeekNamedPipe(
                self.0.as_raw_handle(),
                null_mut(),
                0,
                null_mut(),
                &raw mut available,
                null_mut(),
            )
        };
        if ok != 0 {
            return Ok(available != 0);
        }
        let error = io::Error::last_os_error();
        if closed(&error) {
            Ok(false)
        } else {
            Err(error)
        }
    }

    pub(super) fn read(
        &self,
        bytes: &mut [u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> io::Result<usize> {
        let size = bytes.len().min(u32::MAX as usize) as u32;
        let result = self.transfer(deadline, cancel, |handle, count, overlapped| {
            // SAFETY: bytes is borrowed exclusively until overlapped completion; size fits.
            unsafe { ReadFile(handle, bytes.as_mut_ptr().cast(), size, count, overlapped) }
        });
        match result {
            Err(error) if closed(&error) => Ok(0),
            result => result,
        }
    }

    pub(super) fn write(
        &self,
        bytes: &[u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> io::Result<usize> {
        let size = bytes.len().min(u32::MAX as usize) as u32;
        self.transfer(deadline, cancel, |handle, count, overlapped| {
            // SAFETY: bytes stays borrowed until overlapped completion; size fits.
            unsafe { WriteFile(handle, bytes.as_ptr().cast(), size, count, overlapped) }
        })
    }

    fn transfer(
        &self,
        deadline: Instant,
        cancel: &AtomicBool,
        start: impl FnOnce(Handle, *mut u32, *mut Overlapped) -> i32,
    ) -> io::Result<usize> {
        wait_slice(deadline, cancel)?;
        // SAFETY: this creates an unnamed, non-inheritable, initially unset manual-reset event.
        let event = own_handle(unsafe { CreateEventW(null_mut(), 1, 0, null()) })?;
        let handle = self.0.as_raw_handle();
        let mut overlapped = Overlapped {
            h_event: event.as_raw_handle(),
            ..Overlapped::default()
        };
        let mut count = 0;
        if start(handle, &raw mut count, &raw mut overlapped) != 0 {
            return Ok(count as usize);
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_IO_PENDING) {
            return Err(error);
        }
        let result: io::Result<()> = (|| loop {
            if wait(event.as_raw_handle(), wait_slice(deadline, cancel)?)? {
                return Ok(());
            }
        })();
        if result.is_err() {
            // SAFETY: cancel this exact pending operation and keep its storage alive until settled.
            unsafe { CancelIoEx(handle, &raw const overlapped) };
        }
        // SAFETY: the event, overlapped storage and caller buffer stay alive until completion.
        let finished =
            unsafe { GetOverlappedResult(handle, &raw const overlapped, &raw mut count, 1) };
        result?;
        if finished != 0 {
            Ok(count as usize)
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn closed(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(ERROR_BROKEN_PIPE | ERROR_NO_DATA)
    )
}
