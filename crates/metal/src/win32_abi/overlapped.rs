use core::ffi::c_void;
use core::mem::offset_of;

pub(crate) const WAIT_TIMEOUT: u32 = 258;

/// `<minwinbase.h>` `OVERLAPPED` on 64-bit Windows (32 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: *mut c_void,
}
impl Default for Overlapped {
    fn default() -> Self {
        Self {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: core::ptr::null_mut(),
        }
    }
}
const _: () = assert!(size_of::<Overlapped>() == 32);
const _: () = assert!(align_of::<Overlapped>() == 8);
const _: () = assert!(offset_of!(Overlapped, internal) == 0);
const _: () = assert!(offset_of!(Overlapped, internal_high) == 8);
const _: () = assert!(offset_of!(Overlapped, offset) == 16);
const _: () = assert!(offset_of!(Overlapped, offset_high) == 20);
const _: () = assert!(offset_of!(Overlapped, h_event) == 24);
