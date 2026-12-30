//! OS-abstracted hardened dynamic library loader for CUDA Driver (`libcuda.so.1` / `nvcuda.dll`)
//! and NVRTC (`libnvrtc.so*` / `nvrtc64_*.dll`).
//!
//! On Windows, `nvcuda.dll` is loaded strictly with `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)`
//! (`0x0800`) to eliminate CWD DLL hijacking; `nvrtc64_130_0.dll` / `nvrtc64_120_0.dll` are probed
//! lazily from `%CUDA_PATH%\bin` or exe/wheel `nvidia\cuda_nvrtc\bin` with
//! `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32` (`0x0900`) after non-reparse
//! regular-file verification, then `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (`0x1000`, never CWD).

use super::ffi::cast_fn_ptr;
use crate::{Error, Result};
use core::ffi::{CStr, c_char, c_void};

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
        Self::open(c"libcuda.so.1")
    }

    pub(crate) fn open_nvrtc() -> Result<Self> {
        let candidates: [&CStr; 3] = [c"libnvrtc.so.12", c"libnvrtc.so.13", c"libnvrtc.so"];
        candidates
            .iter()
            .find_map(|name| Self::open(name))
            .ok_or(Error::NoDevice)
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

    fn load_verified_dll_path(path: &std::path::Path) -> Option<Self> {
        use crate::win32_abi::{LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32};
        use std::os::windows::ffi::OsStrExt;
        if !path.is_absolute() {
            return None;
        }
        // Verify non-reparse regular disk file before loading from an explicit path.
        let _verified = crate::sys::fs::open_nofollow(path).ok()?;
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return None;
        }
        wide.push(0);
        Self::load_wide(
            &wide,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    }

    /// Lazily probe `nvrtc64_130_0.dll` / `nvrtc64_120_0.dll` from `%CUDA_PATH%\bin`,
    /// exe/wheel `nvidia\cuda_nvrtc\bin`, or `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (never CWD).
    pub(crate) fn open_nvrtc() -> Result<Self> {
        use crate::win32_abi::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, WINDOWS_NVRTC_MISSING_MSG,
            windows_nvrtc_candidate_paths,
        };
        let cuda_path = std::env::var_os("CUDA_PATH").map(std::path::PathBuf::from);
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(std::path::Path::to_path_buf));
        for cand in windows_nvrtc_candidate_paths(cuda_path.as_deref(), exe_dir.as_deref()) {
            if let Some(lib) = Self::load_verified_dll_path(&cand) {
                return Ok(lib);
            }
        }
        for name in ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"] {
            let mut wide: Vec<u16> = name.encode_utf16().collect();
            wide.push(0);
            if let Some(lib) = Self::load_wide(&wide, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) {
                return Ok(lib);
            }
        }
        Err(Error::Unsupported(WINDOWS_NVRTC_MISSING_MSG.into()))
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
