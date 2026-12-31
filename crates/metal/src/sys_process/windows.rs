//! Suspended Win32 spawn into a kill-on-close Job Object.

mod pipe;
#[cfg(test)]
mod tests;

use super::NEVER_CANCEL;
use super::windows_layout::{
    Accounting, ExtendedLimits, ProcessInformation, StartupInfo, StartupInfoEx,
};
use crate::win32_abi::WAIT_TIMEOUT;
use core::ffi::c_void;
use pipe::Pipe;
use std::io::{self, ErrorKind};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

type Handle = *mut c_void;
const JOB_ACCOUNTING: i32 = 1;
const JOB_EXTENDED_LIMITS: i32 = 9;
const JOB_KILL_ON_CLOSE: u32 = 0x2000;
const CREATE_SUSPENDED: u32 = 4;
const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x80000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const STARTF_USESTDHANDLES: u32 = 0x100;
const HANDLE_LIST: usize = 0x0002_0002;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> Handle;
    fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, size: u32) -> i32;
    fn QueryInformationJobObject(
        job: Handle,
        class: i32,
        info: *mut c_void,
        size: u32,
        written: *mut u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    fn TerminateJobObject(job: Handle, code: u32) -> i32;
    fn TerminateProcess(process: Handle, code: u32) -> i32;
    fn ResumeThread(thread: Handle) -> u32;
    fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
    fn InitializeProcThreadAttributeList(
        list: *mut c_void,
        count: u32,
        flags: u32,
        size: *mut usize,
    ) -> i32;
    fn UpdateProcThreadAttribute(
        list: *mut c_void,
        flags: u32,
        attr: usize,
        value: *mut c_void,
        size: usize,
        previous: *mut c_void,
        returned: *mut usize,
    ) -> i32;
    fn DeleteProcThreadAttributeList(list: *mut c_void);
    fn CreateProcessW(
        application: *const u16,
        command_line: *mut u16,
        process_attributes: *mut c_void,
        thread_attributes: *mut c_void,
        inherit_handles: i32,
        flags: u32,
        environment: *mut c_void,
        directory: *const u16,
        startup: *mut StartupInfo,
        information: *mut ProcessInformation,
    ) -> i32;
}

pub(super) struct PlatformChild {
    process: OwnedHandle,
    job: Option<OwnedHandle>,
    stdin: Option<Pipe>,
    stdout: Pipe,
    stderr: Option<Pipe>,
}

pub(super) struct StderrPipe(Pipe);

impl StderrPipe {
    pub(super) fn read(
        &mut self,
        bytes: &mut [u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> io::Result<usize> {
        self.0.read(bytes, deadline, cancel)
    }
}

impl PlatformChild {
    pub(super) fn spawn(program: &str, args: &[String]) -> io::Result<Self> {
        Self::spawn_with_assignment(program, args, assign)
    }

    fn spawn_with_assignment(
        program: &str,
        args: &[String],
        assign: impl FnOnce(&OwnedHandle, &OwnedHandle) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut command = command_line(program, args)?;
        let (stdin, child_stdin) = Pipe::pair(false)?;
        let (stdout, child_stdout) = Pipe::pair(true)?;
        let (stderr, child_stderr) = Pipe::pair(true)?;
        let mut handles = [
            child_stdin.as_raw_handle(),
            child_stdout.as_raw_handle(),
            child_stderr.as_raw_handle(),
        ];
        let mut attributes = AttributeList::new(&mut handles)?;
        let job = make_job()?;
        let mut startup = StartupInfoEx {
            startup: StartupInfo {
                size: std::mem::size_of::<StartupInfoEx>() as u32,
                dimensions: [0, 0, 0, 0, 0, 0, 0, STARTF_USESTDHANDLES],
                stdin: child_stdin.as_raw_handle(),
                stdout: child_stdout.as_raw_handle(),
                stderr: child_stderr.as_raw_handle(),
                ..StartupInfo::default()
            },
            attributes: attributes.as_ptr(),
        };
        let mut info = ProcessInformation::default();
        // SAFETY: the mutable command line is NUL-terminated, and startup, attributes and all
        // inherited handles live through CreateProcessW. Both returned handles transfer ownership.
        let spawned = unsafe {
            CreateProcessW(
                null(),
                command.as_mut_ptr(),
                null_mut(),
                null_mut(),
                1,
                CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                null_mut(),
                null(),
                &raw mut startup.startup,
                &raw mut info,
            )
        };
        if spawned == 0 {
            return Err(io::Error::last_os_error());
        }
        let process = own_handle(info.process)?;
        let initial_thread = own_handle(info.thread);
        let resume = initial_thread.and_then(|thread| {
            assign(&job, &process)?;
            // SAFETY: this is the primary thread handle from CREATE_SUSPENDED.
            if unsafe { ResumeThread(thread.as_raw_handle()) } == u32::MAX {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
        if let Err(error) = resume {
            // SAFETY: we own this process, including when it was never assigned to the job.
            unsafe { TerminateProcess(process.as_raw_handle(), 1) };
            let _ = wait(process.as_raw_handle(), Duration::from_millis(500));
            return Err(error);
        }
        Ok(Self {
            process,
            job: Some(job),
            stdin: Some(stdin),
            stdout,
            stderr: Some(stderr),
        })
    }

    pub(super) fn take_stderr(&mut self) -> io::Result<StderrPipe> {
        self.stderr
            .take()
            .map(StderrPipe)
            .ok_or_else(|| ErrorKind::BrokenPipe.into())
    }

    pub(super) fn write_all(&mut self, mut bytes: &[u8], deadline: Instant) -> io::Result<()> {
        let pipe = self.stdin.as_ref().ok_or(ErrorKind::BrokenPipe)?;
        while !bytes.is_empty() {
            let n = pipe.write(bytes, deadline, &NEVER_CANCEL)?;
            if n == 0 {
                return Err(ErrorKind::WriteZero.into());
            }
            bytes = &bytes[n..];
        }
        Ok(())
    }

    pub(super) fn read(&mut self, bytes: &mut [u8], deadline: Instant) -> io::Result<usize> {
        self.stdout.read(bytes, deadline, &NEVER_CANCEL)
    }

    pub(super) fn has_output(&self) -> io::Result<bool> {
        self.stdout.has_output()
    }

    pub(super) fn shutdown(&mut self) -> io::Result<()> {
        self.stdin.take();
        self.stderr.take();
        let Some(job) = self.job.take() else {
            return Ok(());
        };
        let process = self.process.as_raw_handle();
        let _ = wait(process, Duration::from_millis(100));
        // SAFETY: job is the exclusively owned job handle. Termination covers all descendants.
        let terminated = unsafe { TerminateJobObject(job.as_raw_handle(), 1) };
        let result = if terminated == 0 {
            Err(io::Error::last_os_error())
        } else {
            wait_empty(&job)
        };
        drop(job);
        let reaped = wait(process, Duration::from_millis(500))?;
        result?;
        if reaped {
            Ok(())
        } else {
            Err(ErrorKind::TimedOut.into())
        }
    }
}

impl Drop for PlatformChild {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn assign(job: &OwnedHandle, process: &OwnedHandle) -> io::Result<()> {
    // SAFETY: both handles are owned. The process was created suspended.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn make_job() -> io::Result<OwnedHandle> {
    // SAFETY: an unnamed job with default security yields a fresh handle.
    let job = own_handle(unsafe { CreateJobObjectW(null_mut(), null()) })?;
    let mut limits = ExtendedLimits::default();
    limits.basic.flags = JOB_KILL_ON_CLOSE;
    // SAFETY: ExtendedLimits matches the Win64 ABI for JobObjectExtendedLimitInformation.
    let result = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JOB_EXTENDED_LIMITS,
            (&raw const limits).cast(),
            std::mem::size_of::<ExtendedLimits>() as u32,
        )
    };
    if result != 0 {
        Ok(job)
    } else {
        Err(io::Error::last_os_error())
    }
}

fn wait_empty(job: &OwnedHandle) -> io::Result<()> {
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        let mut accounts = Accounting::default();
        // SAFETY: accounts is a correctly sized output for JobObjectBasicAccountingInformation.
        let result = unsafe {
            QueryInformationJobObject(
                job.as_raw_handle(),
                JOB_ACCOUNTING,
                (&raw mut accounts).cast(),
                std::mem::size_of::<Accounting>() as u32,
                null_mut(),
            )
        };
        if result == 0 {
            return Err(io::Error::last_os_error());
        }
        if accounts.active_processes == 0 {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(ErrorKind::TimedOut.into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn own_handle(raw: Handle) -> io::Result<OwnedHandle> {
    if raw.is_null() || raw as usize == usize::MAX {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the producer transferred a fresh non-null, non-sentinel handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
}

fn wait(handle: Handle, duration: Duration) -> io::Result<bool> {
    // SAFETY: the caller keeps this owned process or event handle alive for the wait.
    match unsafe {
        WaitForSingleObject(
            handle,
            duration.as_millis().min(u32::MAX as u128 - 1) as u32,
        )
    } {
        0 => Ok(true),
        WAIT_TIMEOUT => Ok(false),
        _ => Err(io::Error::last_os_error()),
    }
}

struct AttributeList(Vec<usize>);

impl AttributeList {
    fn new(handles: &mut [Handle; 3]) -> io::Result<Self> {
        let mut bytes = 0;
        // SAFETY: null storage on the sizing call and writable size output.
        unsafe { InitializeProcThreadAttributeList(null_mut(), 1, 0, &raw mut bytes) };
        if bytes == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut storage = vec![0_usize; bytes.div_ceil(std::mem::size_of::<usize>())];
        // SAFETY: storage is aligned and at least as large as the sizing call requested.
        if unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), 1, 0, &raw mut bytes)
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        let mut list = Self(storage);
        // SAFETY: the initialized list and handle buffer stay alive through CreateProcessW.
        let result = unsafe {
            UpdateProcThreadAttribute(
                list.as_ptr(),
                0,
                HANDLE_LIST,
                handles.as_mut_ptr().cast(),
                std::mem::size_of_val(handles),
                null_mut(),
                null_mut(),
            )
        };
        if result != 0 {
            Ok(list)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    fn as_ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }
}

impl Drop for AttributeList {
    fn drop(&mut self) {
        // SAFETY: this list was initialized successfully and has not been deleted.
        unsafe { DeleteProcThreadAttributeList(self.as_ptr()) };
    }
}

fn command_line(program: &str, args: &[String]) -> io::Result<Vec<u16>> {
    let mut command = Vec::new();
    if program.is_empty() || program.contains('"') {
        return Err(ErrorKind::InvalidInput.into());
    }
    for (index, arg) in std::iter::once(program)
        .chain(args.iter().map(String::as_str))
        .enumerate()
    {
        if arg.contains('\0') {
            return Err(ErrorKind::InvalidInput.into());
        }
        if index != 0 {
            command.push(u16::from(b' '));
        }
        command.push(u16::from(b'"'));
        let mut slashes = 0;
        for c in arg.encode_utf16() {
            if c == u16::from(b'\\') {
                slashes += 1;
                continue;
            }
            if c == u16::from(b'"') && index != 0 {
                slashes = slashes * 2 + 1;
            }
            command.extend(std::iter::repeat_n(u16::from(b'\\'), slashes));
            slashes = 0;
            command.push(c);
        }
        if index != 0 {
            slashes *= 2;
        }
        command.extend(std::iter::repeat_n(u16::from(b'\\'), slashes));
        command.push(u16::from(b'"'));
        if command.len() >= 32_767 {
            return Err(ErrorKind::InvalidInput.into());
        }
    }
    command.push(0);
    Ok(command)
}
