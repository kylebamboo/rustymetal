//! Platform loaders for the separate, lazily initialized CUDA driver and NVRTC APIs.

use super::ffi::cast_fn_ptr;
use core::ffi::{CStr, c_char, c_void};
use std::path::Path;

pub(crate) struct DynLib {
    handle: *mut c_void,
}

// SAFETY: A loaded shared-library handle (`dlopen` / `HMODULE`) is process-global and immutable
// while retained inside the process-lifetime `OnceLock<Result<Arc<...>>>` singleton.
unsafe impl Send for DynLib {}
// SAFETY: Same as `Send`.
unsafe impl Sync for DynLib {}

#[cfg(target_os = "linux")]
impl DynLib {
    const RTLD_NOW: core::ffi::c_int = 0x0002;
    const RTLD_LOCAL: core::ffi::c_int = 0x0000;

    /// Open a dynamic library by soname/filename without searching global symbol tables.
    pub(crate) fn open(name: &CStr) -> Option<Self> {
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: core::ffi::c_int) -> *mut c_void;
        }
        // SAFETY: `name` is a valid NUL-terminated C string; `RTLD_NOW | RTLD_LOCAL` are valid
        // POSIX `dlopen` flags. Returns null if the shared object cannot be loaded.
        let handle = unsafe { dlopen(name.as_ptr(), Self::RTLD_NOW | Self::RTLD_LOCAL) };
        (!handle.is_null()).then_some(Self { handle })
    }

    pub(crate) fn open_cuda_driver() -> Option<Self> {
        const DRIVER_SONAME: &CStr = c"libcuda.so.1";
        Self::open(DRIVER_SONAME)
    }

    pub(super) fn open_nvrtc_candidate(path: &Path) -> Option<Self> {
        use std::os::unix::ffi::OsStrExt;
        let name = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        Self::open(&name)
    }

    /// Resolve a symbol from this library and cast it to function pointer `F`.
    ///
    /// # Safety
    /// `F` must match the exact ABI signature of `name` in the loaded shared library.
    pub(crate) unsafe fn sym<F: Copy>(&self, name: &CStr) -> Option<F> {
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        // SAFETY: `self.handle` is a live `dlopen` handle and `name` is a valid C string.
        let raw = unsafe { dlsym(self.handle, name.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is non-null and caller guarantees `F` matches its ABI signature.
        Some(unsafe { cast_fn_ptr::<F>(raw) })
    }
}

#[cfg(target_os = "linux")]
impl Drop for DynLib {
    fn drop(&mut self) {
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlclose(handle: *mut c_void) -> core::ffi::c_int;
        }
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was opened by `DynLib::open`; closed on partial-resolve or
            // init failure before any function pointers are exposed.
            let _ = unsafe { dlclose(self.handle) };
        }
    }
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: *mut c_void, dw_flags: u32) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(target_os = "windows")]
impl DynLib {
    fn load_wide(wide: &[u16], flags: u32) -> Option<Self> {
        // SAFETY: `wide` is NUL-terminated UTF-16; `h_file` must be null per Win32 spec;
        // `flags` is one of the hardened `LOAD_LIBRARY_SEARCH_*` bitmasks (never CWD).
        let handle = unsafe { LoadLibraryExW(wide.as_ptr(), core::ptr::null_mut(), flags) };
        (!handle.is_null()).then_some(Self { handle })
    }

    /// Load `nvcuda.dll` strictly from System32 (`LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x0800`) via an
    /// injectable loader seam so tests can verify the exact UTF-16 name, flags, and missing-library path.
    pub(crate) fn open_cuda_driver_with<F>(load: F) -> Option<Self>
    where
        F: FnOnce(&[u16], u32) -> Option<Self>,
    {
        use crate::win32_abi::LOAD_LIBRARY_SEARCH_SYSTEM32;
        const NVCUDA_W: &[u16] = &[
            b'n' as u16,
            b'v' as u16,
            b'c' as u16,
            b'u' as u16,
            b'd' as u16,
            b'a' as u16,
            b'.' as u16,
            b'd' as u16,
            b'l' as u16,
            b'l' as u16,
            0,
        ];
        load(NVCUDA_W, LOAD_LIBRARY_SEARCH_SYSTEM32)
    }

    /// Load `nvcuda.dll` strictly from System32 (`LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x0800`).
    /// Never searches the current working directory.
    pub(crate) fn open_cuda_driver() -> Option<Self> {
        Self::open_cuda_driver_with(Self::load_wide)
    }

    pub(super) fn open_nvrtc_candidate_with(
        path: &Path,
        load: impl FnOnce(&[u16], u32) -> Option<Self>,
    ) -> Option<Self> {
        use crate::win32_abi::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        };
        use std::os::windows::ffi::OsStrExt;
        // Explicit candidates have already been checked by the resolver, which retains
        // the verification handle during this call. Other candidates are fixed DLL names.
        let flags = if path.is_absolute() {
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
        } else {
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        };
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return None;
        }
        // Win32 DLL search needs backslashes. Preserve verbatim path semantics.
        if !wide.starts_with(&[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16]) {
            for unit in &mut wide {
                if *unit == b'/' as u16 {
                    *unit = b'\\' as u16;
                }
            }
        }
        wide.push(0);
        load(&wide, flags)
    }

    pub(super) fn open_nvrtc_candidate(path: &Path) -> Option<Self> {
        Self::open_nvrtc_candidate_with(path, Self::load_wide)
    }

    /// Resolve an ASCII symbol from this DLL via `GetProcAddress` and cast to `F`.
    ///
    /// # Safety
    /// `F` must match the exact ABI signature of `name` in the loaded DLL.
    pub(crate) unsafe fn sym<F: Copy>(&self, name: &CStr) -> Option<F> {
        // SAFETY: `self.handle` is a live `HMODULE` and `name` is a valid NUL-terminated ASCII string.
        let raw = unsafe { GetProcAddress(self.handle, name.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is non-null and caller guarantees `F` matches its ABI signature.
        Some(unsafe { cast_fn_ptr::<F>(raw) })
    }

    #[cfg(test)]
    pub(crate) fn has_symbol(&self, name: &CStr) -> bool {
        // SAFETY: `self.handle` is a live `HMODULE` and `name` is a valid NUL-terminated ASCII string.
        !unsafe { GetProcAddress(self.handle, name.as_ptr()) }.is_null()
    }
}

#[cfg(target_os = "windows")]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `LoadLibraryExW` and is freed once on
            // partial-resolve / init failure (live APIs retain `DynLib` in a process `OnceLock`).
            let _ = unsafe { FreeLibrary(self.handle) };
        }
    }
}
