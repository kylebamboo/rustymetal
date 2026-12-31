//! Context-free macOS Apple GPU metadata discovery via read-only IOKit registry lookup.
//!
//! Never calls `MTLCreateSystemDefaultDevice`, creates a command queue, compiles shaders,
//! or allocates GPU memory. Releases every `io_object_t` and `CFTypeRef` via RAII guards.

use crate::cuda::caps::{DeviceProbeProps, MetalProbeProps};
use core::ffi::{c_char, c_void};

type IoObject = u32;
type IoIterator = IoObject;
type CfTypeRef = *const c_void;
type CfStringRef = *const c_void;
type CfDictionaryRef = *const c_void;
type CfAllocatorRef = *const c_void;

const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingServices(
        main_port: u32,
        matching: *mut c_void,
        existing: *mut IoIterator,
    ) -> i32;
    fn IOIteratorNext(iterator: IoIterator) -> IoObject;
    fn IOObjectRelease(object: IoObject) -> i32;
    fn IORegistryEntryGetName(entry: IoObject, name: *mut c_char) -> i32;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CfStringRef,
        allocator: CfAllocatorRef,
        options: u32,
    ) -> CfTypeRef;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: CfTypeRef);
    fn CFGetTypeID(cf: CfTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFStringCreateWithBytes(
        alloc: CfAllocatorRef,
        bytes: *const u8,
        num_bytes: isize,
        encoding: u32,
        is_external_representation: u8,
    ) -> CfStringRef;
    fn CFStringGetCString(
        the_string: CfStringRef,
        buffer: *mut c_char,
        buffer_size: isize,
        encoding: u32,
    ) -> u8;
    fn CFDataGetTypeID() -> usize;
    fn CFDataGetLength(the_data: CfTypeRef) -> isize;
    fn CFDataGetBytePtr(the_data: CfTypeRef) -> *const u8;
}

struct IoGuard(IoObject);
impl Drop for IoGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: `self.0` is an owned non-zero `io_object_t` acquired from IOKit.
            let _ = unsafe { IOObjectRelease(self.0) };
        }
    }
}

struct CfGuard(CfTypeRef);
impl Drop for CfGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is an owned non-null `CFTypeRef` created by CoreFoundation/IOKit.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn cf_string_new(s: &str) -> Option<CfGuard> {
    // SAFETY: `s.as_ptr()` is valid UTF-8 for `s.len()` bytes; returns +1 CFString or null.
    let raw = unsafe {
        CFStringCreateWithBytes(
            core::ptr::null(),
            s.as_ptr(),
            s.len() as isize,
            K_CF_STRING_ENCODING_UTF8,
            0,
        )
    };
    (!raw.is_null()).then_some(CfGuard(raw))
}

fn read_registry_string_prop(service: IoObject, key: &str) -> Option<String> {
    let cf_key = cf_string_new(key)?;
    // SAFETY: `service` is a live `io_registry_entry_t` and `cf_key.0` is a valid CFString.
    let prop = unsafe { IORegistryEntryCreateCFProperty(service, cf_key.0, core::ptr::null(), 0) };
    if prop.is_null() {
        return None;
    }
    let _guard = CfGuard(prop);
    // SAFETY: `prop` is non-null and retained by `_guard`.
    let tid = unsafe { CFGetTypeID(prop) };
    // SAFETY: CoreFoundation type ID queries have no preconditions.
    let (cf_str_tid, cf_data_tid) = unsafe { (CFStringGetTypeID(), CFDataGetTypeID()) };
    if tid == cf_str_tid {
        let mut buf = [0u8; 256];
        // SAFETY: `prop` is a `CFStringRef`; `buf` is a 256-byte writable buffer.
        let ok = unsafe {
            CFStringGetCString(
                prop,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        if ok != 0 {
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let s = String::from_utf8_lossy(&buf[..nul]).trim().to_string();
            return (!s.is_empty()).then_some(s);
        }
    } else if tid == cf_data_tid {
        // SAFETY: `prop` is a `CFDataRef`; length and byte pointer are valid for `_guard`'s lifetime.
        let len = unsafe { CFDataGetLength(prop) };
        if len > 0 {
            // SAFETY: `prop` is a live `CFDataRef` with positive length.
            let ptr = unsafe { CFDataGetBytePtr(prop) };
            if !ptr.is_null() {
                let take = (len as usize).min(256);
                // SAFETY: `ptr` points to at least `take` valid bytes inside `prop`.
                let slice = unsafe { core::slice::from_raw_parts(ptr, take) };
                let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                let s = String::from_utf8_lossy(&slice[..nul]).trim().to_string();
                return (!s.is_empty()).then_some(s);
            }
        }
    }
    None
}

fn read_registry_name(service: IoObject) -> Option<String> {
    let mut buf = [0u8; 128];
    // SAFETY: `service` is a live `io_registry_entry_t`; `io_name_t` is `char[128]`.
    let rc = unsafe { IORegistryEntryGetName(service, buf.as_mut_ptr().cast::<c_char>()) };
    if rc != 0 {
        return None;
    }
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..nul]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// Probe Apple GPU presence and host-side memory facts without initializing `MTLDevice`.
///
/// IOKit accelerator presence and product identity establish hardware presence only; Metal feature
/// bits (`apple7_simdgroup`, `apple10`, `metal4`) remain `None` unless an authoritative
/// metadata-only source certifies them (never inferred from GPU/CPU names or OS version).
pub(crate) fn probe_metal_props(ordinal: i32) -> DeviceProbeProps {
    if ordinal < 0 {
        return DeviceProbeProps::Unavailable;
    }
    // SAFETY: `c"IOAccelerator"` is a valid NUL-terminated class name; ownership of the returned
    // matching dictionary transfers to `IOServiceGetMatchingServices`.
    let matching: CfDictionaryRef = unsafe { IOServiceMatching(c"IOAccelerator".as_ptr()) };
    if matching.is_null() {
        return DeviceProbeProps::Unavailable;
    }
    let mut iter: IoIterator = 0;
    // SAFETY: `matching` is consumed by `IOServiceGetMatchingServices`; `iter` is a valid out-pointer.
    let rc = unsafe { IOServiceGetMatchingServices(0, matching as *mut c_void, &raw mut iter) };
    if rc != 0 || iter == 0 {
        return DeviceProbeProps::Unavailable;
    }
    let _iter_guard = IoGuard(iter);

    let mut chosen: Option<IoGuard> = None;
    let mut idx = 0i32;
    loop {
        // SAFETY: `iter` is a live `io_iterator_t`.
        let svc = unsafe { IOIteratorNext(iter) };
        if svc == 0 {
            break;
        }
        let guard = IoGuard(svc);
        if idx == ordinal {
            chosen = Some(guard);
            break;
        }
        idx += 1;
    }
    let Some(svc) = chosen else {
        return DeviceProbeProps::Unavailable;
    };

    let name = read_registry_string_prop(svc.0, "model")
        .or_else(|| read_registry_name(svc.0));
    let wired_limit_mb = crate::sys::sysctl_u64(c"iogpu.wired_limit_mb");
    let physical_memory_bytes = crate::sys::physical_memory();

    DeviceProbeProps::Metal(MetalProbeProps {
        name,
        apple7_simdgroup: None,
        apple9_bf16: None,
        apple10: None,
        metal4: None,
        wired_limit_mb,
        recommended_working_set_bytes: None,
        physical_memory_bytes,
    })
}
