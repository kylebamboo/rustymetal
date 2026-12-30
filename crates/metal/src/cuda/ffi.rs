//! Zero-dependency CUDA Driver API (`libcuda.so.1`) C-ABI definitions and runtime `dlopen` loader.
//!
//! ABI types, constants, struct layouts, and error mappings compile on both macOS and Linux with
//! zero compile-time CUDA SDK link dependency. On Linux, [`driver`] lazily loads `libcuda.so.1`
//! via `dlopen`/`dlsym` and initializes the driver (`cuInit(0)`); on macOS or whenever
//! `libcuda.so.1` / a GPU is absent, it fails closed with [`Error::NoDevice`].

use crate::{CommandBufferStatus, Error, Result};
use core::ffi::{c_int, c_uint, c_void};
use core::mem::offset_of;
#[cfg(target_os = "linux")]
use core::ffi::c_char;

// ---------------------------------------------------------------------------------------
// Opaque CUDA Driver API handles (64-bit LP64 Linux ABI)

/// CUDA device ordinal (`CUdevice`).
pub type CUdevice = c_int;
/// 64-bit CUDA device virtual address (`CUdeviceptr` on 64-bit platforms).
pub type CUdeviceptr = u64;
/// CUDA Driver API status code (`CUresult`).
pub type CUresult = c_int;

/// Opaque tag for `CUcontext`.
#[repr(C)]
pub struct CUctxSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUstream`.
#[repr(C)]
pub struct CUstreamSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUevent`.
#[repr(C)]
pub struct CUeventSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUmodule`.
#[repr(C)]
pub struct CUmodSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUfunction`.
#[repr(C)]
pub struct CUfuncSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUgraph`.
#[repr(C)]
pub struct CUgraphSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUgraphExec`.
#[repr(C)]
pub struct CUgraphExecSt {
    _opaque: [u8; 0],
}
/// Opaque tag for `CUgraphNode`.
#[repr(C)]
pub struct CUgraphNodeSt {
    _opaque: [u8; 0],
}

pub type CUcontext = *mut CUctxSt;
pub type CUstream = *mut CUstreamSt;
pub type CUevent = *mut CUeventSt;
pub type CUmodule = *mut CUmodSt;
pub type CUfunction = *mut CUfuncSt;
pub type CUgraph = *mut CUgraphSt;
pub type CUgraphExec = *mut CUgraphExecSt;
pub type CUgraphNode = *mut CUgraphNodeSt;

// ---------------------------------------------------------------------------------------
// ABI value structs with static layout assertions

/// 3D grid or threadblock dimensions (`dim3`), C-ABI compatible.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    pub const fn x(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

/// 16-byte device UUID (`CUuuid`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

/// Summary of queried CUDA device properties.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaDeviceProps {
    pub ordinal: i32,
    pub name: String,
    pub total_mem_bytes: usize,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_shared_mem_per_block: i32,
    pub max_shared_mem_per_block_optin: i32,
    pub max_block_dim: Dim3,
    pub max_grid_dim: Dim3,
    pub driver_version: i32,
}

const _: () = assert!(size_of::<CUdevice>() == 4);
const _: () = assert!(size_of::<CUdeviceptr>() == 8);
const _: () = assert!(size_of::<CUresult>() == 4);
const _: () = assert!(size_of::<CUcontext>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUstream>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUevent>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUmodule>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUfunction>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUgraph>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<CUgraphExec>() == size_of::<*mut c_void>());
const _: () = assert!(size_of::<Dim3>() == 12);
const _: () = assert!(align_of::<Dim3>() == 4);
const _: () = assert!(offset_of!(Dim3, x) == 0);
const _: () = assert!(offset_of!(Dim3, y) == 4);
const _: () = assert!(offset_of!(Dim3, z) == 8);
const _: () = assert!(size_of::<CUuuid>() == 16);
const _: () = assert!(align_of::<CUuuid>() == 1);

// ---------------------------------------------------------------------------------------
// CUDA Driver API constants (`cuda.h` v12+)

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
pub const CUDA_ERROR_DEINITIALIZED: CUresult = 4;
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = 200;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
pub const CUDA_ERROR_NO_BINARY_FOR_GPU: CUresult = 209;
pub const CUDA_ERROR_INVALID_PTX: CUresult = 218;
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CUresult = 222;
pub const CUDA_ERROR_FILE_NOT_FOUND: CUresult = 301;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: CUresult = 700;
pub const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CUresult = 701;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: CUresult = 702;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub const CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: CUresult = 900;
pub const CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: CUresult = 901;
pub const CUDA_ERROR_UNKNOWN: CUresult = 999;

// `CUdevice_attribute`
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: c_int = 2;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: c_int = 3;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: c_int = 4;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: c_int = 5;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: c_int = 6;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: c_int = 7;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

// `CUfunction_attribute`
pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_PTX_VERSION: c_int = 5;
pub const CU_FUNC_ATTRIBUTE_BINARY_VERSION: c_int = 6;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

// Stream & event creation flags
pub const CU_STREAM_DEFAULT: c_uint = 0x0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_EVENT_DEFAULT: c_uint = 0x0;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 0x1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;

// Stream graph capture modes & statuses
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
pub const CU_STREAM_CAPTURE_STATUS_INVALIDATED: c_int = 2;

// `cuMemHostRegister` flags
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 0x08;

// `CUjit_option`
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

// ---------------------------------------------------------------------------------------
// Deterministic CUresult -> crate::Error mapping

/// Human-readable symbol name for a `CUresult` code.
pub const fn cuda_error_name(code: CUresult) -> &'static str {
    match code {
        CUDA_SUCCESS => "CUDA_SUCCESS",
        CUDA_ERROR_INVALID_VALUE => "CUDA_ERROR_INVALID_VALUE",
        CUDA_ERROR_OUT_OF_MEMORY => "CUDA_ERROR_OUT_OF_MEMORY",
        CUDA_ERROR_NOT_INITIALIZED => "CUDA_ERROR_NOT_INITIALIZED",
        CUDA_ERROR_DEINITIALIZED => "CUDA_ERROR_DEINITIALIZED",
        CUDA_ERROR_NO_DEVICE => "CUDA_ERROR_NO_DEVICE",
        CUDA_ERROR_INVALID_DEVICE => "CUDA_ERROR_INVALID_DEVICE",
        CUDA_ERROR_INVALID_IMAGE => "CUDA_ERROR_INVALID_IMAGE",
        CUDA_ERROR_INVALID_CONTEXT => "CUDA_ERROR_INVALID_CONTEXT",
        CUDA_ERROR_NO_BINARY_FOR_GPU => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        CUDA_ERROR_INVALID_PTX => "CUDA_ERROR_INVALID_PTX",
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION => "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
        CUDA_ERROR_FILE_NOT_FOUND => "CUDA_ERROR_FILE_NOT_FOUND",
        CUDA_ERROR_NOT_FOUND => "CUDA_ERROR_NOT_FOUND",
        CUDA_ERROR_NOT_READY => "CUDA_ERROR_NOT_READY",
        CUDA_ERROR_ILLEGAL_ADDRESS => "CUDA_ERROR_ILLEGAL_ADDRESS",
        CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        CUDA_ERROR_LAUNCH_TIMEOUT => "CUDA_ERROR_LAUNCH_TIMEOUT",
        CUDA_ERROR_LAUNCH_FAILED => "CUDA_ERROR_LAUNCH_FAILED",
        CUDA_ERROR_NOT_SUPPORTED => "CUDA_ERROR_NOT_SUPPORTED",
        CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
        CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
        CUDA_ERROR_UNKNOWN => "CUDA_ERROR_UNKNOWN",
        _ => "CUDA_ERROR_OTHER",
    }
}

/// Convert a `CUresult` into a workspace [`Result`].
pub fn check_cuda(code: CUresult, op: &'static str) -> Result<()> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    let name = cuda_error_name(code);
    match code {
        CUDA_ERROR_NO_DEVICE
        | CUDA_ERROR_INVALID_DEVICE
        | CUDA_ERROR_NOT_INITIALIZED
        | CUDA_ERROR_DEINITIALIZED => Err(Error::NoDevice),
        CUDA_ERROR_OUT_OF_MEMORY => Err(Error::Allocation { bytes: 0 }),
        CUDA_ERROR_INVALID_VALUE => Err(Error::InvalidArgument(format!("CUDA {op}: {name} ({code})"))),
        CUDA_ERROR_NOT_FOUND => Err(Error::FunctionNotFound(format!("CUDA {op}: {name} ({code})"))),
        CUDA_ERROR_NOT_SUPPORTED | CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
            Err(Error::Unsupported(format!("CUDA {op}: {name} ({code})")))
        }
        CUDA_ERROR_INVALID_IMAGE
        | CUDA_ERROR_NO_BINARY_FOR_GPU
        | CUDA_ERROR_INVALID_PTX
        | CUDA_ERROR_UNSUPPORTED_PTX_VERSION => Err(Error::ShaderCompile {
            log: format!("CUDA {op}: {name} ({code})"),
        }),
        CUDA_ERROR_ILLEGAL_ADDRESS
        | CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        | CUDA_ERROR_LAUNCH_TIMEOUT
        | CUDA_ERROR_LAUNCH_FAILED => Err(Error::CommandBuffer {
            status: CommandBufferStatus::Error,
            message: format!("CUDA {op}: {name} ({code})"),
        }),
        _ => Err(Error::Internal(format!("CUDA {op}: {name} ({code})"))),
    }
}

/// Convert a non-null symbol address returned by `dlsym` to a C-ABI function pointer `F`.
///
/// Uses `ptr::read` over a const-checked pointer cast instead of reinterpretation intrinsics.
///
/// # Safety
/// `sym` must be a valid non-null function address whose C ABI exactly matches `F`, and `F`
/// must be a `Copy` function pointer type with the same size and alignment as `*mut c_void`.
#[cfg(any(target_os = "linux", test))]
pub(crate) unsafe fn cast_fn_ptr<F: Copy>(sym: *mut c_void) -> F {
    const {
        assert!(size_of::<F>() == size_of::<*mut c_void>());
        assert!(align_of::<F>() == align_of::<*mut c_void>());
    }
    // SAFETY: Caller guarantees `sym` is a valid C function pointer matching `F`, and the
    // compile-time assertions verify identical size and alignment to `*mut c_void`.
    unsafe { core::ptr::read((&raw const sym).cast::<F>()) }
}

// ---------------------------------------------------------------------------------------
// Runtime `dlopen("libcuda.so.1")` loader (Linux) + fail-closed stub (non-Linux)

#[cfg(target_os = "linux")]
pub(crate) mod dl {
    use super::cast_fn_ptr;
    use core::ffi::{CStr, c_char, c_int, c_void};

    pub(crate) const RTLD_NOW: c_int = 0x0002;
    pub(crate) const RTLD_LOCAL: c_int = 0x0000;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub(crate) fn open_library(name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `name` is a valid NUL-terminated C string; `RTLD_NOW | RTLD_LOCAL` are valid
        // POSIX `dlopen` flags. Returns null if the shared object cannot be loaded.
        let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        (!h.is_null()).then_some(h)
    }

    /// Close a handle previously returned by [`open_library`].
    ///
    /// # Safety
    /// `handle` must be an open DSO handle returned by `dlopen` that is no longer referenced by
    /// any live function pointer or CUDA object.
    pub(crate) unsafe fn close_library(handle: *mut c_void) {
        // SAFETY: Forwarded caller precondition.
        let _ = unsafe { dlclose(handle) };
    }

    /// Resolve a symbol from `handle` and cast it to function pointer `F`.
    ///
    /// # Safety
    /// `handle` must be a valid handle returned by [`open_library`], and `F` must match the
    /// exact C ABI signature of `name` in that shared library.
    pub(crate) unsafe fn load_sym<F: Copy>(handle: *mut c_void, name: &CStr) -> Option<F> {
        // SAFETY: `handle` is valid and `name` is a valid NUL-terminated C string.
        let sym = unsafe { dlsym(handle, name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        // SAFETY: `sym` is non-null and caller guarantees `F` matches its C ABI signature.
        Some(unsafe { cast_fn_ptr::<F>(sym) })
    }
}

/// Dynamically resolved `libcuda.so.1` entry points. Kept loaded for process lifetime.
#[cfg(target_os = "linux")]
pub(crate) struct CudaDriverApi {
    pub cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_release: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub cu_memset_d8_async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_memcpy_htod_async:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtod_async:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cu_mem_host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult,
    pub cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cu_mem_host_get_device_pointer:
        unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_query: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_wait_event: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_synchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_query: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cu_module_load_data_ex: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_func_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_stream_is_capturing: unsafe extern "C" fn(CUstream, *mut c_int) -> CUresult,
    pub cu_graph_create: unsafe extern "C" fn(*mut CUgraph, c_uint) -> CUresult,
    pub cu_graph_destroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cu_graph_instantiate_with_flags:
        Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    pub cu_graph_instantiate_v2: Option<
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut CUgraphNode, *mut c_char, usize) -> CUresult,
    >,
    pub cu_graph_launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

#[cfg(target_os = "linux")]
// SAFETY: `CudaDriverApi` contains only immutable C function pointers into a permanently loaded
// `libcuda.so.1` shared object; CUDA Driver API entry points are safe to invoke from any thread.
unsafe impl Send for CudaDriverApi {}

#[cfg(target_os = "linux")]
// SAFETY: Same as `Send` above: immutable function-pointer table with no interior mutability.
unsafe impl Sync for CudaDriverApi {}

#[cfg(target_os = "linux")]
fn load_driver_api() -> Result<CudaDriverApi> {
    let handle = dl::open_library(c"libcuda.so.1").ok_or(Error::NoDevice)?;
    let resolve = || -> Option<CudaDriverApi> {
        // SAFETY: `handle` is an open `libcuda.so.1` handle and each signature matches CUDA
        // Driver API (`cuda.h` v12+ LP64 Linux ABI).
        unsafe {
            let api = CudaDriverApi {
                cu_init: dl::load_sym(handle, c"cuInit")?,
                cu_driver_get_version: dl::load_sym(handle, c"cuDriverGetVersion")?,
                cu_device_get_count: dl::load_sym(handle, c"cuDeviceGetCount")?,
                cu_device_get: dl::load_sym(handle, c"cuDeviceGet")?,
                cu_device_get_name: dl::load_sym(handle, c"cuDeviceGetName")?,
                cu_device_total_mem: dl::load_sym(handle, c"cuDeviceTotalMem_v2")?,
                cu_device_get_attribute: dl::load_sym(handle, c"cuDeviceGetAttribute")?,
                cu_device_primary_ctx_retain: dl::load_sym(handle, c"cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: dl::load_sym(handle, c"cuDevicePrimaryCtxRelease_v2")?,
                cu_ctx_set_current: dl::load_sym(handle, c"cuCtxSetCurrent")?,
                cu_ctx_synchronize: dl::load_sym(handle, c"cuCtxSynchronize")?,
                cu_mem_alloc: dl::load_sym(handle, c"cuMemAlloc_v2")?,
                cu_mem_free: dl::load_sym(handle, c"cuMemFree_v2")?,
                cu_mem_get_info: dl::load_sym(handle, c"cuMemGetInfo_v2")?,
                cu_memset_d8_async: dl::load_sym(handle, c"cuMemsetD8Async")?,
                cu_memcpy_htod: dl::load_sym(handle, c"cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: dl::load_sym(handle, c"cuMemcpyDtoH_v2")?,
                cu_memcpy_htod_async: dl::load_sym(handle, c"cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async: dl::load_sym(handle, c"cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async: dl::load_sym(handle, c"cuMemcpyDtoDAsync_v2")?,
                cu_mem_alloc_host: dl::load_sym(handle, c"cuMemAllocHost_v2")?,
                cu_mem_free_host: dl::load_sym(handle, c"cuMemFreeHost")?,
                cu_mem_host_register: dl::load_sym(handle, c"cuMemHostRegister_v2")?,
                cu_mem_host_unregister: dl::load_sym(handle, c"cuMemHostUnregister")?,
                cu_mem_host_get_device_pointer: dl::load_sym(handle, c"cuMemHostGetDevicePointer_v2")?,
                cu_stream_create: dl::load_sym(handle, c"cuStreamCreate")?,
                cu_stream_destroy: dl::load_sym(handle, c"cuStreamDestroy_v2")?,
                cu_stream_synchronize: dl::load_sym(handle, c"cuStreamSynchronize")?,
                cu_stream_query: dl::load_sym(handle, c"cuStreamQuery")?,
                cu_stream_wait_event: dl::load_sym(handle, c"cuStreamWaitEvent")?,
                cu_event_create: dl::load_sym(handle, c"cuEventCreate")?,
                cu_event_destroy: dl::load_sym(handle, c"cuEventDestroy_v2")?,
                cu_event_record: dl::load_sym(handle, c"cuEventRecord")?,
                cu_event_synchronize: dl::load_sym(handle, c"cuEventSynchronize")?,
                cu_event_query: dl::load_sym(handle, c"cuEventQuery")?,
                cu_event_elapsed_time: dl::load_sym(handle, c"cuEventElapsedTime")?,
                cu_module_load_data_ex: dl::load_sym(handle, c"cuModuleLoadDataEx")?,
                cu_module_unload: dl::load_sym(handle, c"cuModuleUnload")?,
                cu_module_get_function: dl::load_sym(handle, c"cuModuleGetFunction")?,
                cu_func_get_attribute: dl::load_sym(handle, c"cuFuncGetAttribute")?,
                cu_launch_kernel: dl::load_sym(handle, c"cuLaunchKernel")?,
                cu_stream_begin_capture: dl::load_sym(handle, c"cuStreamBeginCapture_v2")?,
                cu_stream_end_capture: dl::load_sym(handle, c"cuStreamEndCapture")?,
                cu_stream_is_capturing: dl::load_sym(handle, c"cuStreamIsCapturing")?,
                cu_graph_create: dl::load_sym(handle, c"cuGraphCreate")?,
                cu_graph_destroy: dl::load_sym(handle, c"cuGraphDestroy")?,
                cu_graph_instantiate_with_flags: dl::load_sym(handle, c"cuGraphInstantiateWithFlags"),
                cu_graph_instantiate_v2: dl::load_sym(handle, c"cuGraphInstantiate_v2"),
                cu_graph_launch: dl::load_sym(handle, c"cuGraphLaunch")?,
                cu_graph_exec_destroy: dl::load_sym(handle, c"cuGraphExecDestroy")?,
            };
            if api.cu_graph_instantiate_with_flags.is_none() && api.cu_graph_instantiate_v2.is_none() {
                return None;
            }
            Some(api)
        }
    };
    let Some(api) = resolve() else {
        // SAFETY: Resolution failed before any function pointers were exposed.
        unsafe { dl::close_library(handle) };
        return Err(Error::NoDevice);
    };
    // SAFETY: `cuInit(0)` has no pointer arguments and initializes the CUDA Driver API.
    let status = unsafe { (api.cu_init)(0) };
    if status != CUDA_SUCCESS {
        // SAFETY: Driver init failed before exposing any CUDA handles.
        unsafe { dl::close_library(handle) };
        return Err(Error::NoDevice);
    }
    Ok(api)
}

/// Access the lazily initialized CUDA Driver API table (process-wide singleton).
///
/// Fails closed with [`Error::NoDevice`] on macOS or when `libcuda.so.1` cannot be loaded or
/// initialized on Linux.
#[cfg(target_os = "linux")]
pub(crate) fn driver() -> Result<&'static CudaDriverApi> {
    static DRIVER: std::sync::OnceLock<Result<CudaDriverApi>> = std::sync::OnceLock::new();
    match DRIVER.get_or_init(load_driver_api) {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}
