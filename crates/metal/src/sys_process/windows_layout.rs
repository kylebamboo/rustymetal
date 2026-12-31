//! Win64 process and job layouts, also compiled by the host unit tests.

use core::ffi::c_void;

#[repr(C)]
pub(super) struct SecurityAttributes {
    pub length: u32,
    pub descriptor: *mut c_void,
    pub inherit: i32,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct StartupInfo {
    pub size: u32,
    pub reserved: *mut u16,
    pub desktop: *mut u16,
    pub title: *mut u16,
    pub dimensions: [u32; 8],
    pub show_window: u16,
    pub reserved_bytes: u16,
    pub reserved_data: *mut u8,
    pub stdin: *mut c_void,
    pub stdout: *mut c_void,
    pub stderr: *mut c_void,
}

#[repr(C)]
pub(super) struct StartupInfoEx {
    pub startup: StartupInfo,
    pub attributes: *mut c_void,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct ProcessInformation {
    pub process: *mut c_void,
    pub thread: *mut c_void,
    pub pid: u32,
    pub tid: u32,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct BasicLimits {
    pub process_time: i64,
    pub job_time: i64,
    pub flags: u32,
    pub working_set_min: usize,
    pub working_set_max: usize,
    pub active_process_limit: u32,
    pub affinity: usize,
    pub priority: u32,
    pub scheduling: u32,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct ExtendedLimits {
    pub basic: BasicLimits,
    pub io_counters: [u64; 6],
    pub process_memory: usize,
    pub job_memory: usize,
    pub process_peak: usize,
    pub job_peak: usize,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct Accounting {
    pub times: [i64; 4],
    pub page_faults: u32,
    pub total_processes: u32,
    pub active_processes: u32,
    pub terminated_processes: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SecurityAttributes>() == 24);
    assert!(offset_of!(SecurityAttributes, inherit) == 16);
    assert!(size_of::<StartupInfo>() == 104);
    assert!(offset_of!(StartupInfo, stdin) == 80);
    assert!(size_of::<StartupInfoEx>() == 112);
    assert!(offset_of!(StartupInfoEx, attributes) == 104);
    assert!(size_of::<ProcessInformation>() == 24);
    assert!(offset_of!(ProcessInformation, pid) == 16);
    assert!(size_of::<BasicLimits>() == 64);
    assert!(offset_of!(BasicLimits, flags) == 16);
    assert!(offset_of!(BasicLimits, affinity) == 48);
    assert!(size_of::<ExtendedLimits>() == 144);
    assert!(align_of::<ExtendedLimits>() == 8);
    assert!(offset_of!(ExtendedLimits, process_memory) == 112);
    assert!(size_of::<Accounting>() == 48);
    assert!(offset_of!(Accounting, active_processes) == 40);
};
