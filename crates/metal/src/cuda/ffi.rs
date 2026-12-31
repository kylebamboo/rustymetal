//! Zero-dependency CUDA Driver API (`libcuda.so.1`) C-ABI definitions and runtime `dlopen` loader.
//!
//! ABI types, constants, struct layouts, and error mappings compile on both macOS (under tests)
//! and Linux with zero compile-time CUDA SDK link dependency. On Linux with `--features cuda`,
//! [`driver`] lazily loads `libcuda.so.1` via `dlopen`/`dlsym` and calls `cuInit(0)`; whenever
//! `libcuda.so.1` or a GPU is absent, it fails closed with [`Error::NoDevice`].

use crate::{CommandBufferStatus, Error, Result};
use core::ffi::{c_int, c_uint, c_void};
use core::mem::offset_of;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
use core::ffi::c_char;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use super::dynlib::DynLib;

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
pub const CU_DEVICE_ATTRIBUTE_TCC_DRIVER: c_int = 35;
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

/// Raw CUDA module-load error classification performed before `ShaderCompile` log wrapping.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CudaModuleLoadErrorKind {
    /// Raw `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (`222`).
    UnsupportedPtxVersion,
    /// Raw `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`).
    NoBinaryForGpu,
    /// Any other non-zero `CUresult` from `cuModuleLoadDataEx`.
    Other,
}

/// Classify raw `cuModuleLoadDataEx` status codes before wrapping JIT logs as `ShaderCompile`.
pub const fn classify_module_load_result(code: CUresult) -> Option<CudaModuleLoadErrorKind> {
    if code == CUDA_SUCCESS {
        return None;
    }
    match code {
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION => Some(CudaModuleLoadErrorKind::UnsupportedPtxVersion),
        CUDA_ERROR_NO_BINARY_FOR_GPU => Some(CudaModuleLoadErrorKind::NoBinaryForGpu),
        _ => Some(CudaModuleLoadErrorKind::Other),
    }
}

/// Classified error returned at the raw `cuModuleLoadDataEx` boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaModuleLoadError {
    pub code: CUresult,
    pub kind: CudaModuleLoadErrorKind,
    pub log: String,
}

impl CudaModuleLoadError {
    /// Construct from a non-zero `CUresult` and decoded JIT error log.
    pub fn from_raw(code: CUresult, log: String) -> Self {
        let kind = classify_module_load_result(code).unwrap_or(CudaModuleLoadErrorKind::Other);
        Self { code, kind, log }
    }

    /// Convert into legacy `Device::load_module_bytes` error semantics (non-empty JIT log wins,
    /// otherwise delegates to `check_cuda`).
    pub fn into_legacy_error(self) -> Error {
        if !self.log.is_empty() {
            return Error::ShaderCompile { log: self.log };
        }
        check_cuda(self.code, "cuModuleLoadDataEx")
            .err()
            .unwrap_or_else(|| Error::Internal("cuModuleLoadDataEx failed".into()))
    }
}

/// Validate a CUDA module image before passing it to `cuModuleLoadDataEx`.
///
/// Accepts bounds-checked 64-bit little-endian ELF CUBIN images (`\x7fELF`, `ELFCLASS64`,
/// `ELFDATA2LSB`), bounds-checked NVIDIA fatbin v2 containers (`0xba55ed50` little-endian),
/// or non-empty NUL-terminated PTX text. Explicitly rejects pointer-bearing `__fatBinC_Wrapper_t`
/// headers (`0x466243b1`), truncated/overflowing ELF or fatbin headers, empty slices, and
/// non-ELF / non-fatbin images lacking a trailing NUL so `cuModuleLoadDataEx` cannot perform
/// an unbounded `strlen` or out-of-bounds header read.
pub fn validate_module_image(image: &[u8]) -> Result<()> {
    const FATBIN_MAGIC_V2: [u8; 4] = 0xba55_ed50u32.to_le_bytes();
    const FATBIN_MAGIC_WRAPPER: [u8; 4] = 0x4662_43b1u32.to_le_bytes();

    if image.is_empty() {
        return Err(Error::InvalidArgument("empty CUDA module image".into()));
    }
    if image.starts_with(&FATBIN_MAGIC_WRAPPER) {
        return Err(Error::InvalidArgument(
            "pointer-bearing CUDA fatbin wrapper (0x466243b1) is not permitted".into(),
        ));
    }
    if image.starts_with(b"\x7fELF") {
        if image.len() < 64 {
            return Err(Error::InvalidArgument("truncated CUDA ELF64 header".into()));
        }
        if image[4] != 2 || image[5] != 1 {
            return Err(Error::InvalidArgument(
                "CUDA ELF image must be 64-bit little-endian (ELFCLASS64/ELFDATA2LSB)".into(),
            ));
        }
        let u16_le = |off: usize| u16::from_le_bytes([image[off], image[off + 1]]);
        let u64_le = |off: usize| {
            u64::from_le_bytes([
                image[off],
                image[off + 1],
                image[off + 2],
                image[off + 3],
                image[off + 4],
                image[off + 5],
                image[off + 6],
                image[off + 7],
            ])
        };
        let table_fits = |off: u64, entsize: u16, num: u16| -> bool {
            if num == 0 {
                return true;
            }
            usize::try_from(off)
                .ok()
                .and_then(|o| {
                    usize::from(entsize)
                        .checked_mul(usize::from(num))
                        .and_then(|sz| o.checked_add(sz))
                })
                .is_some_and(|end| end <= image.len())
        };
        let e_phoff = u64_le(32);
        let e_shoff = u64_le(40);
        let e_phentsize = u16_le(54);
        let e_phnum = u16_le(56);
        let e_shentsize = u16_le(58);
        let e_shnum = u16_le(60);
        if !table_fits(e_phoff, e_phentsize, e_phnum) {
            return Err(Error::InvalidArgument(
                "CUDA ELF64 program header table exceeds image length".into(),
            ));
        }
        if !table_fits(e_shoff, e_shentsize, e_shnum) {
            return Err(Error::InvalidArgument(
                "CUDA ELF64 section header table exceeds image length".into(),
            ));
        }
        return Ok(());
    }
    if image.starts_with(&FATBIN_MAGIC_V2) {
        if image.len() < 16 {
            return Err(Error::InvalidArgument("truncated CUDA fatbin v2 header".into()));
        }
        let header_size = usize::from(u16::from_le_bytes([image[6], image[7]]));
        if header_size < 16 {
            return Err(Error::InvalidArgument(
                "invalid CUDA fatbin v2 headerSize (< 16)".into(),
            ));
        }
        let fat_size = u64::from_le_bytes([
            image[8], image[9], image[10], image[11], image[12], image[13], image[14], image[15],
        ]);
        let total_ok = usize::try_from(fat_size)
            .ok()
            .and_then(|s| header_size.checked_add(s))
            .is_some_and(|total| total <= image.len());
        if !total_ok {
            return Err(Error::InvalidArgument(
                "CUDA fatbin v2 payload exceeds image length".into(),
            ));
        }
        return Ok(());
    }
    if image.last() != Some(&0) {
        return Err(Error::InvalidArgument(
            "CUDA PTX module image must be NUL-terminated".into(),
        ));
    }
    if image.len() == 1 || image[0] == 0 {
        return Err(Error::InvalidArgument("empty CUDA PTX module image".into()));
    }
    Ok(())
}

/// Validate and NUL-terminate PTX source text for direct loading via `cuModuleLoadDataEx`.
pub fn prepare_ptx_bytes(ptx: &str) -> Result<Vec<u8>> {
    if ptx.is_empty() {
        return Err(Error::InvalidArgument("empty PTX source".into()));
    }
    let c_ptx = std::ffi::CString::new(ptx)
        .map_err(|_| Error::InvalidArgument("PTX source contains interior NUL".into()))?;
    Ok(c_ptx.into_bytes_with_nul())
}

/// Reinterpret a non-null `dlsym` address as a typed C-ABI function pointer `F`.
///
/// Uses `ptr::read` over a const-checked pointer cast so `crates/policy` Rule 2 stays unmodified.
///
/// # Safety
/// `sym` must be a valid non-null function address whose C ABI exactly matches `F`, and `F`
/// must be a `Copy` function pointer type with the same size and alignment as `*mut c_void`.
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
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
// Dynamically resolved CUDA Driver API table (`libcuda.so.1` / `nvcuda.dll`)

/// Dynamically resolved CUDA Driver API entry points (`extern "system"` matching `CUDAAPI`).
/// Holds `_lib: DynLib` inside the process-lifetime `OnceLock<Result<Arc<CudaDriverApi>>>`
/// so `dlclose`/`FreeLibrary` never unmaps live function pointers.
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) struct CudaDriverApi {
    _lib: DynLib,
    pub cu_init: unsafe extern "system" fn(c_uint) -> CUresult,
    pub cu_driver_get_version: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_retain: unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_release: unsafe extern "system" fn(CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "system" fn(CUcontext) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "system" fn() -> CUresult,
    pub cu_mem_alloc: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
    pub cu_memset_d8_async: unsafe extern "system" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_memcpy_htod: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_memcpy_htod_async:
        unsafe extern "system" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtoh_async:
        unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtod_async:
        unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_mem_alloc_host: unsafe extern "system" fn(*mut *mut c_void, usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "system" fn(*mut c_void) -> CUresult,
    pub cu_mem_host_register: unsafe extern "system" fn(*mut c_void, usize, c_uint) -> CUresult,
    pub cu_mem_host_unregister: unsafe extern "system" fn(*mut c_void) -> CUresult,
    pub cu_mem_host_get_device_pointer:
        unsafe extern "system" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cu_stream_create: unsafe extern "system" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_destroy: unsafe extern "system" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "system" fn(CUstream) -> CUresult,
    pub cu_stream_query: unsafe extern "system" fn(CUstream) -> CUresult,
    pub cu_stream_wait_event: unsafe extern "system" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cu_event_create: unsafe extern "system" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "system" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_synchronize: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_query: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_elapsed_time: unsafe extern "system" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cu_module_load_data_ex: unsafe extern "system" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_module_unload: unsafe extern "system" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_func_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cu_func_get_param_info:
        Option<unsafe extern "system" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult>,
    pub cu_launch_kernel: unsafe extern "system" fn(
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
    // Reserved for graph capture once graph resource retention lands (disabled in Slice C2).
    #[allow(dead_code)]
    pub cu_stream_begin_capture: unsafe extern "system" fn(CUstream, c_int) -> CUresult,
    #[allow(dead_code)]
    pub cu_stream_end_capture: unsafe extern "system" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_stream_is_capturing: unsafe extern "system" fn(CUstream, *mut c_int) -> CUresult,
    pub cu_graph_create: unsafe extern "system" fn(*mut CUgraph, c_uint) -> CUresult,
    pub cu_graph_destroy: unsafe extern "system" fn(CUgraph) -> CUresult,
    pub cu_graph_instantiate_with_flags:
        Option<unsafe extern "system" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    pub cu_graph_instantiate_v2: Option<
        unsafe extern "system" fn(*mut CUgraphExec, CUgraph, *mut CUgraphNode, *mut c_char, usize) -> CUresult,
    >,
    pub cu_graph_launch: unsafe extern "system" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "system" fn(CUgraphExec) -> CUresult,
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
// SAFETY: `CudaDriverApi` holds only immutable function pointers and its retained `DynLib`
// inside a process-lifetime `OnceLock<Result<Arc<CudaDriverApi>>>`.
unsafe impl Send for CudaDriverApi {}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
// SAFETY: Same as `Send` above: immutable function-pointer table with no interior mutability.
unsafe impl Sync for CudaDriverApi {}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
fn load_driver_api() -> Result<std::sync::Arc<CudaDriverApi>> {
    let lib = DynLib::open_cuda_driver().ok_or(Error::NoDevice)?;
    let resolve = |lib: DynLib| -> Option<CudaDriverApi> {
        // SAFETY: `lib` is an open `libcuda.so.1` / `nvcuda.dll` handle and each signature matches
        // the CUDA Driver API (`cuda.h` v12+ 64-bit ABI, `extern "system"`).
        unsafe {
            let cu_init = lib.sym(c"cuInit")?;
            let cu_driver_get_version = lib.sym(c"cuDriverGetVersion")?;
            let cu_device_get_count = lib.sym(c"cuDeviceGetCount")?;
            let cu_device_get = lib.sym(c"cuDeviceGet")?;
            let cu_device_get_name = lib.sym(c"cuDeviceGetName")?;
            let cu_device_total_mem = lib.sym(c"cuDeviceTotalMem_v2")?;
            let cu_device_get_attribute = lib.sym(c"cuDeviceGetAttribute")?;
            let cu_device_primary_ctx_retain = lib.sym(c"cuDevicePrimaryCtxRetain")?;
            let cu_device_primary_ctx_release = lib.sym(c"cuDevicePrimaryCtxRelease_v2")?;
            let cu_ctx_set_current = lib.sym(c"cuCtxSetCurrent")?;
            let cu_ctx_synchronize = lib.sym(c"cuCtxSynchronize")?;
            let cu_mem_alloc = lib.sym(c"cuMemAlloc_v2")?;
            let cu_mem_free = lib.sym(c"cuMemFree_v2")?;
            let cu_mem_get_info = lib.sym(c"cuMemGetInfo_v2")?;
            let cu_memset_d8_async = lib.sym(c"cuMemsetD8Async")?;
            let cu_memcpy_htod = lib.sym(c"cuMemcpyHtoD_v2")?;
            let cu_memcpy_dtoh = lib.sym(c"cuMemcpyDtoH_v2")?;
            let cu_memcpy_htod_async = lib.sym(c"cuMemcpyHtoDAsync_v2")?;
            let cu_memcpy_dtoh_async = lib.sym(c"cuMemcpyDtoHAsync_v2")?;
            let cu_memcpy_dtod_async = lib.sym(c"cuMemcpyDtoDAsync_v2")?;
            let cu_mem_alloc_host = lib.sym(c"cuMemAllocHost_v2")?;
            let cu_mem_free_host = lib.sym(c"cuMemFreeHost")?;
            let cu_mem_host_register = lib.sym(c"cuMemHostRegister_v2")?;
            let cu_mem_host_unregister = lib.sym(c"cuMemHostUnregister")?;
            let cu_mem_host_get_device_pointer = lib.sym(c"cuMemHostGetDevicePointer_v2")?;
            let cu_stream_create = lib.sym(c"cuStreamCreate")?;
            let cu_stream_destroy = lib.sym(c"cuStreamDestroy_v2")?;
            let cu_stream_synchronize = lib.sym(c"cuStreamSynchronize")?;
            let cu_stream_query = lib.sym(c"cuStreamQuery")?;
            let cu_stream_wait_event = lib.sym(c"cuStreamWaitEvent")?;
            let cu_event_create = lib.sym(c"cuEventCreate")?;
            let cu_event_destroy = lib.sym(c"cuEventDestroy_v2")?;
            let cu_event_record = lib.sym(c"cuEventRecord")?;
            let cu_event_synchronize = lib.sym(c"cuEventSynchronize")?;
            let cu_event_query = lib.sym(c"cuEventQuery")?;
            let cu_event_elapsed_time = lib.sym(c"cuEventElapsedTime")?;
            let cu_module_load_data_ex = lib.sym(c"cuModuleLoadDataEx")?;
            let cu_module_unload = lib.sym(c"cuModuleUnload")?;
            let cu_module_get_function = lib.sym(c"cuModuleGetFunction")?;
            let cu_func_get_attribute = lib.sym(c"cuFuncGetAttribute")?;
            let cu_func_get_param_info = lib.sym(c"cuFuncGetParamInfo");
            let cu_launch_kernel = lib.sym(c"cuLaunchKernel")?;
            let cu_stream_begin_capture = lib.sym(c"cuStreamBeginCapture_v2")?;
            let cu_stream_end_capture = lib.sym(c"cuStreamEndCapture")?;
            let cu_stream_is_capturing = lib.sym(c"cuStreamIsCapturing")?;
            let cu_graph_create = lib.sym(c"cuGraphCreate")?;
            let cu_graph_destroy = lib.sym(c"cuGraphDestroy")?;
            let cu_graph_instantiate_with_flags = lib.sym(c"cuGraphInstantiateWithFlags");
            let cu_graph_instantiate_v2 = lib.sym(c"cuGraphInstantiate_v2");
            let cu_graph_launch = lib.sym(c"cuGraphLaunch")?;
            let cu_graph_exec_destroy = lib.sym(c"cuGraphExecDestroy")?;
            if cu_graph_instantiate_with_flags.is_none() && cu_graph_instantiate_v2.is_none() {
                return None;
            }
            Some(CudaDriverApi {
                _lib: lib,
                cu_init,
                cu_driver_get_version,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_name,
                cu_device_total_mem,
                cu_device_get_attribute,
                cu_device_primary_ctx_retain,
                cu_device_primary_ctx_release,
                cu_ctx_set_current,
                cu_ctx_synchronize,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_get_info,
                cu_memset_d8_async,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_memcpy_dtod_async,
                cu_mem_alloc_host,
                cu_mem_free_host,
                cu_mem_host_register,
                cu_mem_host_unregister,
                cu_mem_host_get_device_pointer,
                cu_stream_create,
                cu_stream_destroy,
                cu_stream_synchronize,
                cu_stream_query,
                cu_stream_wait_event,
                cu_event_create,
                cu_event_destroy,
                cu_event_record,
                cu_event_synchronize,
                cu_event_query,
                cu_event_elapsed_time,
                cu_module_load_data_ex,
                cu_module_unload,
                cu_module_get_function,
                cu_func_get_attribute,
                cu_func_get_param_info,
                cu_launch_kernel,
                cu_stream_begin_capture,
                cu_stream_end_capture,
                cu_stream_is_capturing,
                cu_graph_create,
                cu_graph_destroy,
                cu_graph_instantiate_with_flags,
                cu_graph_instantiate_v2,
                cu_graph_launch,
                cu_graph_exec_destroy,
            })
        }
    };
    let Some(api) = resolve(lib) else {
        return Err(Error::NoDevice);
    };
    // SAFETY: `cuInit(0)` has no pointer arguments and initializes the CUDA Driver API.
    let status = unsafe { (api.cu_init)(0) };
    if status != CUDA_SUCCESS {
        return Err(Error::NoDevice);
    }
    Ok(std::sync::Arc::new(api))
}

/// Access the lazily initialized CUDA Driver API table (process-wide singleton).
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) fn driver() -> Result<&'static CudaDriverApi> {
    static DRIVER: std::sync::OnceLock<Result<std::sync::Arc<CudaDriverApi>>> =
        std::sync::OnceLock::new();
    match DRIVER.get_or_init(load_driver_api) {
        Ok(api) => Ok(api.as_ref()),
        Err(e) => Err(e.clone()),
    }
}
