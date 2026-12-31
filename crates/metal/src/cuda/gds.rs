//! Optional lazy-loaded NVIDIA GPUDirect Storage (`libcufile.so.0`) FFI & safe RAII guards.
//!
//! Zero external crates, zero `transmute` (`cast_fn_ptr` via `DynLib::sym` only).
//! Pure ABI layout assertions, eligibility gating, warning-once latch, and mockable
//! deregistration/fallback orchestration compile and run on CPU on every host.

use super::ffi::CUresult;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use crate::{Error, Result};
use core::ffi::{c_int, c_void};
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Required byte alignment for verbatim single-plane cuFile GDS transfers (`4 KiB`).
pub const GDS_ALIGN_BYTES: usize = 4096;

/// `CUfileOpError`: `CU_FILE_SUCCESS = 0`.
pub const CU_FILE_SUCCESS: c_int = 0;
/// `CUfileFileHandleType`: `CU_FILE_HANDLE_TYPE_OPAQUE_FD = 1` (POSIX fd on Linux).
pub const CU_FILE_HANDLE_TYPE_OPAQUE_FD: c_int = 1;

/// `<cufile.h>` `CUfileError_t` (`8 B`, 4-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CUfileError_t {
    pub err: c_int,
    pub cu_err: CUresult,
}

/// `<cufile.h>` `CUfileDescr_t::handle` union (pointer-sized on LP64 Linux).
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUfileHandleUnion {
    pub fd: c_int,
    pub handle: *mut c_void,
}

impl Default for CUfileHandleUnion {
    fn default() -> Self {
        Self { handle: core::ptr::null_mut() }
    }
}

/// `<cufile.h>` `CUfileDescr_t` (`24 B`, 8-byte aligned on LP64 Linux).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUfileDescr_t {
    pub type_: c_int,
    pub handle: CUfileHandleUnion,
    pub fs_ops: *const c_void,
}

impl Default for CUfileDescr_t {
    fn default() -> Self {
        Self {
            type_: CU_FILE_HANDLE_TYPE_OPAQUE_FD,
            handle: CUfileHandleUnion::default(),
            fs_ops: core::ptr::null(),
        }
    }
}

/// Opaque handle returned by `cuFileHandleRegister`.
#[allow(non_camel_case_types)]
pub type CUfileHandle_t = *mut c_void;

// Static ABI layout assertions against `<cufile.h>` (CUDA 12/13 LP64 Linux).
const _: () = {
    assert!(size_of::<CUfileError_t>() == 8);
    assert!(align_of::<CUfileError_t>() == 4);
    assert!(offset_of!(CUfileError_t, err) == 0);
    assert!(offset_of!(CUfileError_t, cu_err) == 4);

    assert!(size_of::<CUfileHandleUnion>() == size_of::<*mut c_void>());
    assert!(size_of::<CUfileDescr_t>() == 3 * size_of::<*mut c_void>());
    assert!(align_of::<CUfileDescr_t>() == align_of::<*mut c_void>());
    assert!(offset_of!(CUfileDescr_t, type_) == 0);
    assert!(offset_of!(CUfileDescr_t, handle) == size_of::<*mut c_void>());
    assert!(offset_of!(CUfileDescr_t, fs_ops) == 2 * size_of::<*mut c_void>());
};

impl CUfileError_t {
    pub const fn is_ok(self) -> bool {
        self.err == CU_FILE_SUCCESS
    }
}

/// Format the pinned stderr warning emitted once when cuFile GDS is disabled after an error.
pub fn format_gds_disabled_warning(detail: &str) -> String {
    format!("weight_transport: warning: cuFile GDS disabled ({detail}); falling back to StagedPinnedRing")
}

/// Admit only verbatim single-plane nonempty requests where file offset, byte count, and
/// destination address/offset are all `4 KiB`-aligned and in bounds.
#[allow(clippy::too_many_arguments)]
pub fn is_gds_request_eligible(
    allow_gds: bool,
    verbatim: bool,
    single_plane: bool,
    file_offset: u64,
    byte_len: usize,
    dst_addr: u64,
    dst_offset: usize,
    dst_capacity: usize,
) -> bool {
    let align_u64 = GDS_ALIGN_BYTES as u64;
    allow_gds
        && verbatim
        && single_plane
        && byte_len > 0
        && file_offset.is_multiple_of(align_u64)
        && byte_len.is_multiple_of(GDS_ALIGN_BYTES)
        && dst_addr != 0
        && dst_addr.is_multiple_of(align_u64)
        && dst_offset.is_multiple_of(GDS_ALIGN_BYTES)
        && dst_offset.checked_add(byte_len).is_some_and(|end| end <= dst_capacity)
}

/// Outcome of an attempted GDS transfer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GdsAttemptOutcome {
    /// Request was ineligible or GDS was already disabled (caller selects staging without warning).
    IneligibleOrDisabled,
    /// Full requested byte count was read directly into destination VRAM.
    Completed { bytes: usize },
    /// GDS encountered an error or short read; GDS is now permanently disabled, resources were
    /// deregistered (or quarantined on deregister failure), warning was emitted once, and caller
    /// MUST replay the full range through `StagedPinnedRing`.
    FailedFallback { warning_emitted: Option<String> },
}

/// Transport-scoped GDS disable latch + warning-once state machine (cross-platform testable).
#[derive(Default)]
pub struct GdsController {
    disabled: AtomicBool,
    warned: AtomicBool,
}

impl GdsController {
    pub const fn new() -> Self {
        Self { disabled: AtomicBool::new(false), warned: AtomicBool::new(false) }
    }

    pub fn is_disabled(&self) -> bool {
        self.disabled.load(Ordering::Acquire)
    }

    /// Disable GDS permanently and return the pinned warning string on the first failure only.
    pub fn disable_once(&self, detail: &str) -> Option<String> {
        self.disabled.store(true, Ordering::Release);
        if !self.warned.swap(true, Ordering::AcqRel) {
            let msg = format_gds_disabled_warning(detail);
            eprintln!("{msg}");
            Some(msg)
        } else {
            None
        }
    }

    /// Execute one GDS load attempt against an abstract `GdsOps` backend (real `libcufile.so.0`
    /// on Linux CUDA or deterministic mock in CPU tests).
    ///
    /// Guarantees:
    /// - Never invokes `open_driver` when ineligible or already disabled.
    /// - Registers file handle then buffer, deregisters buffer BEFORE handle and BEFORE dropping
    ///   file/buffer owners, including on partial init, short read, or error.
    /// - Quarantines (leaks) an owner if deregistration fails.
    #[allow(clippy::too_many_arguments)]
    pub fn try_read_with_ops<F, B, H, Ops>(
        &self,
        allow_gds: bool,
        verbatim: bool,
        single_plane: bool,
        file_owner: Arc<F>,
        buf_owner: Arc<B>,
        file_offset: u64,
        byte_len: usize,
        dst_addr: u64,
        dst_offset: usize,
        dst_capacity: usize,
        ops: &mut Ops,
    ) -> GdsAttemptOutcome
    where
        Ops: GdsOps<F, B, H>,
    {
        if self.is_disabled()
            || !is_gds_request_eligible(
                allow_gds,
                verbatim,
                single_plane,
                file_offset,
                byte_len,
                dst_addr,
                dst_offset,
                dst_capacity,
            )
        {
            return GdsAttemptOutcome::IneligibleOrDisabled;
        }

        if let Err(detail) = ops.ensure_driver() {
            return GdsAttemptOutcome::FailedFallback {
                warning_emitted: self.disable_once(&detail),
            };
        }

        let handle = match ops.register_handle(&file_owner) {
            Ok(h) => h,
            Err(detail) => {
                return GdsAttemptOutcome::FailedFallback {
                    warning_emitted: self.disable_once(&detail),
                };
            }
        };

        if let Err(detail) = ops.register_buf(&buf_owner, dst_addr, dst_capacity) {
            if !ops.deregister_handle(handle) {
                core::mem::forget(file_owner);
            }
            return GdsAttemptOutcome::FailedFallback {
                warning_emitted: self.disable_once(&detail),
            };
        }

        let read_res = ops.read(&handle, dst_addr, byte_len, file_offset, dst_offset);

        // Deregister buffer strictly before handle and strictly before dropping either owner.
        let mut dereg_err: Option<&'static str> = None;
        if !ops.deregister_buf(&buf_owner, dst_addr) {
            ops.on_buf_quarantine(&buf_owner);
            core::mem::forget(buf_owner);
            dereg_err = Some("cuFileBufDeregister failed; buffer quarantined");
        }
        if !ops.deregister_handle(handle) {
            core::mem::forget(file_owner);
            dereg_err.get_or_insert("cuFileHandleDeregister failed; handle quarantined");
        }
        if let Some(detail) = dereg_err {
            let _ = self.disable_once(detail);
        }

        match read_res {
            Ok(n) if n == byte_len => GdsAttemptOutcome::Completed { bytes: n },
            Ok(n) => GdsAttemptOutcome::FailedFallback {
                warning_emitted: self.disable_once(&format!(
                    "short cuFileRead: got {n} of {byte_len} bytes"
                )),
            },
            Err(detail) => GdsAttemptOutcome::FailedFallback {
                warning_emitted: self.disable_once(&detail),
            },
        }
    }
}

/// Abstract operations table for [`GdsController::try_read_with_ops`].
pub trait GdsOps<F, B, H> {
    fn ensure_driver(&mut self) -> core::result::Result<(), String>;
    fn register_handle(&mut self, file: &Arc<F>) -> core::result::Result<H, String>;
    fn deregister_handle(&mut self, handle: H) -> bool;
    fn register_buf(
        &mut self,
        buf: &Arc<B>,
        dst_addr: u64,
        dst_capacity: usize,
    ) -> core::result::Result<(), String>;
    fn deregister_buf(&mut self, buf: &Arc<B>, dst_addr: u64) -> bool;
    /// Called when `deregister_buf` fails so the backing can be permanently excluded from pool reuse.
    fn on_buf_quarantine(&mut self, _buf: &Arc<B>) {}
    fn read(
        &mut self,
        handle: &H,
        dst_addr: u64,
        byte_len: usize,
        file_offset: u64,
        dst_offset: usize,
    ) -> core::result::Result<usize, String>;
}

// ---------------------------------------------------------------------------------------
// Linux CUDA runtime `libcufile.so.0` loader + RAII guards

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod linux_runtime {
    use super::*;
    use crate::cuda::buffer::BufferBacking;
    use crate::cuda::dynlib::DynLib;
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;

    /// Dynamically resolved `libcufile.so.0` entry points retained in a leaked process-lifetime
    /// `OnceLock` (intentionally omits `cuFileDriverClose`).
    pub struct Driver {
        _lib: DynLib,
        cu_file_driver_open: unsafe extern "C" fn() -> CUfileError_t,
        cu_file_handle_register:
            unsafe extern "C" fn(*mut CUfileHandle_t, *mut CUfileDescr_t) -> CUfileError_t,
        cu_file_handle_deregister: unsafe extern "C" fn(CUfileHandle_t),
        cu_file_buf_register: unsafe extern "C" fn(*const c_void, usize, c_int) -> CUfileError_t,
        cu_file_buf_deregister: unsafe extern "C" fn(*const c_void) -> CUfileError_t,
        cu_file_read: unsafe extern "C" fn(CUfileHandle_t, *mut c_void, usize, i64, i64) -> isize,
    }

    // SAFETY: `Driver` holds only immutable function pointers and a leaked `DynLib` in a `OnceLock`.
    unsafe impl Send for Driver {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for Driver {}

    impl Driver {
        /// Lazily load `libcufile.so.0` (`RTLD_NOW | RTLD_LOCAL`, `cast_fn_ptr`) and open the
        /// cuFile driver once per process. Never calls `cuFileDriverClose`.
        pub fn get() -> Result<&'static Self> {
            static DRIVER: OnceLock<core::result::Result<&'static Driver, String>> = OnceLock::new();
            match DRIVER.get_or_init(Self::load_leaked) {
                Ok(d) => Ok(*d),
                Err(msg) => Err(Error::Unsupported(msg.clone())),
            }
        }

        fn load_leaked() -> core::result::Result<&'static Self, String> {
            let lib = DynLib::open(c"libcufile.so.0")
                .ok_or_else(|| "libcufile.so.0 unavailable".to_string())?;
            // SAFETY: `lib` is `libcufile.so.0` and every symbol signature matches `<cufile.h>`.
            let driver = unsafe {
                let cu_file_driver_open =
                    lib.sym(c"cuFileDriverOpen").ok_or("missing cuFileDriverOpen")?;
                let cu_file_handle_register =
                    lib.sym(c"cuFileHandleRegister").ok_or("missing cuFileHandleRegister")?;
                let cu_file_handle_deregister =
                    lib.sym(c"cuFileHandleDeregister").ok_or("missing cuFileHandleDeregister")?;
                let cu_file_buf_register =
                    lib.sym(c"cuFileBufRegister").ok_or("missing cuFileBufRegister")?;
                let cu_file_buf_deregister =
                    lib.sym(c"cuFileBufDeregister").ok_or("missing cuFileBufDeregister")?;
                let cu_file_read = lib.sym(c"cuFileRead").ok_or("missing cuFileRead")?;
                Self {
                    _lib: lib,
                    cu_file_driver_open,
                    cu_file_handle_register,
                    cu_file_handle_deregister,
                    cu_file_buf_register,
                    cu_file_buf_deregister,
                    cu_file_read,
                }
            };
            // SAFETY: `cuFileDriverOpen` initializes the process-wide cuFile driver singleton.
            let st = unsafe { (driver.cu_file_driver_open)() };
            if !st.is_ok() {
                return Err(format!("cuFileDriverOpen failed (err={}, cu_err={})", st.err, st.cu_err));
            }
            // Intentionally leak so `DynLib` and cuFile driver live for the process lifetime.
            Ok(Box::leak(Box::new(driver)))
        }
    }

    /// RAII cuFile file handle owning `Arc<File>` so `cuFileHandleDeregister` runs strictly
    /// before the underlying OS fd can close.
    pub struct CuFileHandle {
        driver: &'static Driver,
        handle: CUfileHandle_t,
        _file: Arc<File>,
    }

    impl CuFileHandle {
        pub fn register(driver: &'static Driver, file: Arc<File>) -> core::result::Result<Self, String> {
            let mut descr = CUfileDescr_t {
                type_: CU_FILE_HANDLE_TYPE_OPAQUE_FD,
                handle: CUfileHandleUnion { fd: file.as_raw_fd() },
                fs_ops: core::ptr::null(),
            };
            let mut handle: CUfileHandle_t = core::ptr::null_mut();
            // SAFETY: `descr` holds a live POSIX fd owned by `file`; `handle` is a valid out-pointer.
            let st = unsafe { (driver.cu_file_handle_register)(&raw mut handle, &raw mut descr) };
            if !st.is_ok() || handle.is_null() {
                return Err(format!(
                    "cuFileHandleRegister failed (err={}, cu_err={})",
                    st.err, st.cu_err
                ));
            }
            Ok(Self { driver, handle, _file: file })
        }

        pub fn read_sync(
            &self,
            dst_addr: u64,
            byte_len: usize,
            file_offset: u64,
            dst_offset: usize,
        ) -> core::result::Result<usize, String> {
            let f_off = i64::try_from(file_offset).map_err(|_| "file_offset exceeds i64".to_string())?;
            let d_off = i64::try_from(dst_offset).map_err(|_| "dst_offset exceeds i64".to_string())?;
            // SAFETY: `self.handle` is registered, `dst_addr` is a registered device base pointer,
            // and `[dst_offset, dst_offset + byte_len)` was bounds-checked by the caller.
            let rc = unsafe {
                (self.driver.cu_file_read)(
                    self.handle,
                    core::ptr::without_provenance_mut(dst_addr as usize),
                    byte_len,
                    f_off,
                    d_off,
                )
            };
            if rc < 0 {
                Err(format!("cuFileRead returned {rc}"))
            } else {
                Ok(rc as usize)
            }
        }
    }

    impl Drop for CuFileHandle {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: Deregisters `self.handle` strictly before `self._file` drops.
                unsafe { (self.driver.cu_file_handle_deregister)(self.handle) };
                self.handle = core::ptr::null_mut();
            }
        }
    }

    /// RAII cuFile device buffer guard owning `Arc<BufferBacking>` so `cuFileBufDeregister` runs
    /// strictly before `cuMemFree_v2`, leaking `Arc<BufferBacking>` if deregistration fails.
    pub struct CuFileBufGuard {
        driver: &'static Driver,
        dev_ptr: u64,
        backing: Option<Arc<BufferBacking>>,
    }

    impl CuFileBufGuard {
        #[allow(dead_code)]
        pub(crate) fn register(
            driver: &'static Driver,
            backing: Arc<BufferBacking>,
            dev_ptr: u64,
            len: usize,
        ) -> core::result::Result<Self, String> {
            // SAFETY: `dev_ptr` is a live `CUdeviceptr` of `len` bytes owned by `backing`.
            let st = unsafe {
                (driver.cu_file_buf_register)(
                    core::ptr::without_provenance(dev_ptr as usize),
                    len,
                    0,
                )
            };
            if !st.is_ok() {
                return Err(format!(
                    "cuFileBufRegister failed (err={}, cu_err={})",
                    st.err, st.cu_err
                ));
            }
            Ok(Self { driver, dev_ptr, backing: Some(backing) })
        }
    }

    impl Drop for CuFileBufGuard {
        fn drop(&mut self) {
            if let Some(backing) = self.backing.take() {
                // SAFETY: `self.dev_ptr` was registered by `cuFileBufRegister`.
                let st = unsafe {
                    (self.driver.cu_file_buf_deregister)(core::ptr::without_provenance(
                        self.dev_ptr as usize,
                    ))
                };
                if !st.is_ok() {
                    // Quarantine backing so `cuMemFree_v2` never frees a still-registered buffer
                    // and `Storage::drop` can never return it to `POOL`.
                    backing.flags().mark_non_recyclable();
                    core::mem::forget(backing);
                }
            }
        }
    }

    /// Live `GdsOps` adapter over `libcufile.so.0`.
    pub struct LinuxCuFileOps {
        driver: Option<&'static Driver>,
    }

    impl LinuxCuFileOps {
        pub const fn new() -> Self {
            Self { driver: None }
        }
    }

    impl GdsOps<File, BufferBacking, CuFileHandle> for LinuxCuFileOps {
        fn ensure_driver(&mut self) -> core::result::Result<(), String> {
            let d = Driver::get().map_err(|e| e.to_string())?;
            self.driver = Some(d);
            Ok(())
        }

        fn register_handle(&mut self, file: &Arc<File>) -> core::result::Result<CuFileHandle, String> {
            let d = self.driver.ok_or_else(|| "cuFile driver not initialized".to_string())?;
            CuFileHandle::register(d, Arc::clone(file))
        }

        fn deregister_handle(&mut self, handle: CuFileHandle) -> bool {
            drop(handle);
            true
        }

        fn register_buf(
            &mut self,
            _buf: &Arc<BufferBacking>,
            dst_addr: u64,
            dst_capacity: usize,
        ) -> core::result::Result<(), String> {
            let d = self.driver.ok_or_else(|| "cuFile driver not initialized".to_string())?;
            // SAFETY: `dst_addr` is a live `CUdeviceptr` of `dst_capacity` bytes owned by `_buf`
            // across this entire `try_read_with_ops` call; `try_read_with_ops` always calls
            // `deregister_buf` before dropping `_buf` (and leaks `_buf` if deregister fails).
            let st = unsafe {
                (d.cu_file_buf_register)(
                    core::ptr::without_provenance(dst_addr as usize),
                    dst_capacity,
                    0,
                )
            };
            if !st.is_ok() {
                return Err(format!(
                    "cuFileBufRegister failed (err={}, cu_err={})",
                    st.err, st.cu_err
                ));
            }
            Ok(())
        }

        fn deregister_buf(&mut self, _buf: &Arc<BufferBacking>, dst_addr: u64) -> bool {
            let Some(d) = self.driver else { return false };
            // SAFETY: Matches `cuFileBufRegister` above.
            let st = unsafe {
                (d.cu_file_buf_deregister)(core::ptr::without_provenance(dst_addr as usize))
            };
            st.is_ok()
        }

        fn on_buf_quarantine(&mut self, buf: &Arc<BufferBacking>) {
            buf.flags().mark_non_recyclable();
        }

        fn read(
            &mut self,
            handle: &CuFileHandle,
            dst_addr: u64,
            byte_len: usize,
            file_offset: u64,
            dst_offset: usize,
        ) -> core::result::Result<usize, String> {
            handle.read_sync(dst_addr, byte_len, file_offset, dst_offset)
        }
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use linux_runtime::{CuFileBufGuard, CuFileHandle, Driver, LinuxCuFileOps};
