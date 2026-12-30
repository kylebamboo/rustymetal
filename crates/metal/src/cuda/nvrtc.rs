//! Zero-dependency NVRTC (`libnvrtc.so`) C-ABI definitions, compile options, and dynamic loader.
//!
//! Compile options, artifact types, and error mapping are pure Rust and work on both macOS and
//! Linux. Runtime compilation dynamically loads `libnvrtc.so` on Linux and fails closed with
//! [`Error::NoDevice`] on macOS or when NVRTC is unavailable.

use crate::{Error, Result};
use core::ffi::c_int;
#[cfg(target_os = "linux")]
use core::ffi::{CStr, c_char};
#[cfg(target_os = "linux")]
use std::ffi::CString;

// ---------------------------------------------------------------------------------------
// NVRTC C-ABI types & constants (`nvrtc.h`)

/// NVRTC status code (`nvrtcResult`).
pub type NvrtcResult = c_int;

/// Opaque tag for `nvrtcProgram`.
#[repr(C)]
pub struct NvrtcProgramSt {
    _opaque: [u8; 0],
}

/// Opaque NVRTC program handle (`nvrtcProgram`).
pub type NvrtcProgram = *mut NvrtcProgramSt;

const _: () = assert!(size_of::<NvrtcResult>() == 4);
const _: () = assert!(size_of::<NvrtcProgram>() == size_of::<*mut core::ffi::c_void>());

pub const NVRTC_SUCCESS: NvrtcResult = 0;
pub const NVRTC_ERROR_OUT_OF_MEMORY: NvrtcResult = 1;
pub const NVRTC_ERROR_PROGRAM_CREATION_FAILURE: NvrtcResult = 2;
pub const NVRTC_ERROR_INVALID_INPUT: NvrtcResult = 3;
pub const NVRTC_ERROR_INVALID_PROGRAM: NvrtcResult = 4;
pub const NVRTC_ERROR_INVALID_OPTION: NvrtcResult = 5;
pub const NVRTC_ERROR_COMPILATION: NvrtcResult = 6;
pub const NVRTC_ERROR_BUILTIN_OPERATION_FAILURE: NvrtcResult = 7;
pub const NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION: NvrtcResult = 8;
pub const NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION: NvrtcResult = 9;
pub const NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID: NvrtcResult = 10;
pub const NVRTC_ERROR_INTERNAL_ERROR: NvrtcResult = 11;

/// Human-readable symbol name for an [`NvrtcResult`] status code.
pub const fn nvrtc_error_name(code: NvrtcResult) -> &'static str {
    match code {
        NVRTC_SUCCESS => "NVRTC_SUCCESS",
        NVRTC_ERROR_OUT_OF_MEMORY => "NVRTC_ERROR_OUT_OF_MEMORY",
        NVRTC_ERROR_PROGRAM_CREATION_FAILURE => "NVRTC_ERROR_PROGRAM_CREATION_FAILURE",
        NVRTC_ERROR_INVALID_INPUT => "NVRTC_ERROR_INVALID_INPUT",
        NVRTC_ERROR_INVALID_PROGRAM => "NVRTC_ERROR_INVALID_PROGRAM",
        NVRTC_ERROR_INVALID_OPTION => "NVRTC_ERROR_INVALID_OPTION",
        NVRTC_ERROR_COMPILATION => "NVRTC_ERROR_COMPILATION",
        NVRTC_ERROR_BUILTIN_OPERATION_FAILURE => "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
        NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION => {
            "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION"
        }
        NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION => {
            "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION"
        }
        NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID",
        NVRTC_ERROR_INTERNAL_ERROR => "NVRTC_ERROR_INTERNAL_ERROR",
        _ => "NVRTC_ERROR_OTHER",
    }
}

/// Map an [`NvrtcResult`] to a workspace [`Result`], attaching the compiler log when present.
pub fn check_nvrtc(code: NvrtcResult, op: &'static str, log: Option<String>) -> Result<()> {
    if code == NVRTC_SUCCESS {
        return Ok(());
    }
    let name = nvrtc_error_name(code);
    match code {
        NVRTC_ERROR_COMPILATION => Err(Error::ShaderCompile {
            log: match log {
                Some(l) if !l.trim().is_empty() => l,
                _ => format!("NVRTC {op}: {name} ({code})"),
            },
        }),
        NVRTC_ERROR_OUT_OF_MEMORY => Err(Error::Allocation { bytes: 0 }),
        NVRTC_ERROR_INVALID_INPUT
        | NVRTC_ERROR_INVALID_PROGRAM
        | NVRTC_ERROR_INVALID_OPTION
        | NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => {
            Err(Error::InvalidArgument(format!("NVRTC {op}: {name} ({code})")))
        }
        _ => Err(Error::Internal(format!("NVRTC {op}: {name} ({code})"))),
    }
}

// ---------------------------------------------------------------------------------------
// Compilation options & output artifact types

/// Output binary kind produced by NVRTC and stored in [`crate::cuda::cache::PtxCache`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompiledArtifactKind {
    /// Virtual PTX assembly (NUL-terminated text bytes).
    Ptx,
    /// Native SASS CUBIN ELF bytes for a specific `sm_XY`.
    Cubin,
}

impl CompiledArtifactKind {
    pub const fn tag(self) -> u8 {
        match self {
            Self::Ptx => 0,
            Self::Cubin => 1,
        }
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Ptx),
            1 => Some(Self::Cubin),
            _ => None,
        }
    }
}

/// Output of an NVRTC compilation (or a disk cache hit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledArtifact {
    pub kind: CompiledArtifactKind,
    pub bytes: Vec<u8>,
    pub log: String,
}

/// Deterministic NVRTC compilation flags mirroring Metal's T2 Exact (`bit_exact`) and T1 Fast
/// (`fast_t1`) compilation modes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvrtcCompileOptions {
    pub sm_major: u32,
    pub sm_minor: u32,
    /// T2 Exact mode: disables FMA contraction, FTZ, and approximate div/sqrt.
    pub bit_exact: bool,
    /// T1 Fast mode (ignored whenever `bit_exact` is `true`).
    pub fast_math: bool,
    /// Request native CUBIN (`sm_XY`) instead of PTX (`compute_XY`).
    pub emit_cubin: bool,
    /// Additional deterministic NVRTC CLI options (e.g. `-D...`, `--maxrregcount=...`).
    pub extra_flags: Vec<String>,
}

impl NvrtcCompileOptions {
    /// Tier T2 Exact compilation options (`--fmad=false`, `--ftz=false`, `--prec-div=true`,
    /// `--prec-sqrt=true`) for IEEE round-to-nearest-even parity with `crates/reference`.
    pub fn bit_exact(sm_major: u32, sm_minor: u32) -> Self {
        Self {
            sm_major,
            sm_minor,
            bit_exact: true,
            fast_math: false,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }

    /// Tier T1 Fast compilation options (`--fmad=true`, `--use_fast_math`).
    pub fn fast_t1(sm_major: u32, sm_minor: u32) -> Self {
        Self {
            sm_major,
            sm_minor,
            bit_exact: false,
            fast_math: true,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }

    /// Target architecture string (`sm_XY` when `emit_cubin`, else `compute_XY`).
    pub fn arch_target(&self) -> String {
        let prefix = if self.emit_cubin { "sm" } else { "compute" };
        format!("{prefix}_{}{}", self.sm_major, self.sm_minor)
    }

    /// Deterministic flag vector passed to `nvrtcCompileProgram` and hashed into cache keys.
    pub fn to_args(&self) -> Vec<String> {
        let mut args = Vec::with_capacity(6 + self.extra_flags.len());
        args.push(format!("--gpu-architecture={}", self.arch_target()));
        if self.bit_exact {
            args.push("--fmad=false".into());
            args.push("--ftz=false".into());
            args.push("--prec-div=true".into());
            args.push("--prec-sqrt=true".into());
        } else if self.fast_math {
            args.push("--fmad=true".into());
            args.push("--use_fast_math".into());
        } else {
            args.push("--fmad=false".into());
        }
        args.extend(self.extra_flags.iter().cloned());
        args
    }
}

// ---------------------------------------------------------------------------------------
// Dynamic `libnvrtc.so` loader (Linux) + fail-closed stub (non-Linux)

#[cfg(target_os = "linux")]
struct NvrtcApi {
    nvrtc_version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    nvrtc_create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    nvrtc_destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    nvrtc_compile_program:
        unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    nvrtc_get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_get_cubin_size: Option<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult>,
    nvrtc_get_cubin: Option<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult>,
}

#[cfg(target_os = "linux")]
// SAFETY: `NvrtcApi` stores immutable function pointers from a permanently loaded `libnvrtc.so`.
unsafe impl Send for NvrtcApi {}

#[cfg(target_os = "linux")]
// SAFETY: Same as `Send`: immutable function-pointer table with no interior mutability.
unsafe impl Sync for NvrtcApi {}

#[cfg(target_os = "linux")]
fn load_nvrtc_api() -> Result<NvrtcApi> {
    use crate::cuda::ffi::dl;

    let candidates: [&CStr; 3] = [c"libnvrtc.so.12", c"libnvrtc.so.13", c"libnvrtc.so"];
    let handle = candidates
        .iter()
        .find_map(|name| dl::open_library(name))
        .ok_or(Error::NoDevice)?;

    let resolve = || -> Option<NvrtcApi> {
        // SAFETY: `handle` is an open `libnvrtc.so*` DSO and each signature matches `nvrtc.h`.
        unsafe {
            Some(NvrtcApi {
                nvrtc_version: dl::load_sym(handle, c"nvrtcVersion")?,
                nvrtc_create_program: dl::load_sym(handle, c"nvrtcCreateProgram")?,
                nvrtc_destroy_program: dl::load_sym(handle, c"nvrtcDestroyProgram")?,
                nvrtc_compile_program: dl::load_sym(handle, c"nvrtcCompileProgram")?,
                nvrtc_get_program_log_size: dl::load_sym(handle, c"nvrtcGetProgramLogSize")?,
                nvrtc_get_program_log: dl::load_sym(handle, c"nvrtcGetProgramLog")?,
                nvrtc_get_ptx_size: dl::load_sym(handle, c"nvrtcGetPTXSize")?,
                nvrtc_get_ptx: dl::load_sym(handle, c"nvrtcGetPTX")?,
                nvrtc_get_cubin_size: dl::load_sym(handle, c"nvrtcGetCUBINSize"),
                nvrtc_get_cubin: dl::load_sym(handle, c"nvrtcGetCUBIN"),
            })
        }
    };
    let Some(api) = resolve() else {
        // SAFETY: Resolution failed before exposing any function pointers.
        unsafe { dl::close_library(handle) };
        return Err(Error::NoDevice);
    };
    Ok(api)
}

#[cfg(target_os = "linux")]
fn nvrtc_api() -> Result<&'static NvrtcApi> {
    static API: std::sync::OnceLock<Result<NvrtcApi>> = std::sync::OnceLock::new();
    match API.get_or_init(load_nvrtc_api) {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

/// Runtime NVRTC compiler handle (`libnvrtc.so` on Linux; fails closed with [`Error::NoDevice`]
/// on macOS or when `libnvrtc.so` is absent).
#[derive(Debug)]
pub struct NvrtcCompiler {
    #[cfg(target_os = "linux")]
    api: &'static NvrtcApi,
    #[cfg(not(target_os = "linux"))]
    _private: (),
}

#[cfg(target_os = "linux")]
impl core::fmt::Debug for NvrtcApi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("NvrtcApi(..)")
    }
}

#[cfg(target_os = "linux")]
struct ProgramGuard {
    api: &'static NvrtcApi,
    prog: NvrtcProgram,
}

#[cfg(target_os = "linux")]
impl Drop for ProgramGuard {
    fn drop(&mut self) {
        if !self.prog.is_null() {
            // SAFETY: `self.prog` was created by `nvrtcCreateProgram` and is destroyed exactly once.
            let _ = unsafe { (self.api.nvrtc_destroy_program)(&raw mut self.prog) };
        }
    }
}

impl NvrtcCompiler {
    /// Dynamically load `libnvrtc.so`. Fails closed with [`Error::NoDevice`] if unavailable.
    pub fn load() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            Ok(Self { api: nvrtc_api()? })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Query the loaded NVRTC `(major, minor)` version tuple.
    pub fn version(&self) -> Result<(i32, i32)> {
        #[cfg(target_os = "linux")]
        {
            let (mut major, mut minor) = (0 as c_int, 0 as c_int);
            // SAFETY: `major` and `minor` are valid writable out-pointers.
            let rc = unsafe { (self.api.nvrtc_version)(&raw mut major, &raw mut minor) };
            check_nvrtc(rc, "nvrtcVersion", None)?;
            Ok((major, minor))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self;
            Err(Error::NoDevice)
        }
    }

    /// Compile CUDA C++ `source` into PTX or CUBIN using `opts`.
    pub fn compile(
        &self,
        name: &str,
        source: &str,
        opts: &NvrtcCompileOptions,
    ) -> Result<CompiledArtifact> {
        #[cfg(target_os = "linux")]
        {
            let c_name = CString::new(name)
                .map_err(|_| Error::InvalidArgument("program name contains interior NUL".into()))?;
            let c_src = CString::new(source)
                .map_err(|_| Error::InvalidArgument("CUDA source contains interior NUL".into()))?;
            let mut prog: NvrtcProgram = core::ptr::null_mut();
            // SAFETY: `c_src` and `c_name` are valid NUL-terminated strings; zero headers passed.
            let rc = unsafe {
                (self.api.nvrtc_create_program)(
                    &raw mut prog,
                    c_src.as_ptr(),
                    c_name.as_ptr(),
                    0,
                    core::ptr::null(),
                    core::ptr::null(),
                )
            };
            check_nvrtc(rc, "nvrtcCreateProgram", None)?;
            let guard = ProgramGuard { api: self.api, prog };

            let arg_strings = opts.to_args();
            let mut c_args = Vec::with_capacity(arg_strings.len());
            for a in &arg_strings {
                c_args.push(CString::new(a.as_str()).map_err(|_| {
                    Error::InvalidArgument(format!("NVRTC option contains interior NUL: {a:?}"))
                })?);
            }
            let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
            let num_opts = c_int::try_from(ptrs.len())
                .map_err(|_| Error::InvalidArgument("too many NVRTC options".into()))?;
            // SAFETY: `guard.prog` is live and `ptrs` holds `num_opts` valid C strings.
            let compile_rc = unsafe {
                (self.api.nvrtc_compile_program)(guard.prog, num_opts, ptrs.as_ptr())
            };

            let log = self.read_program_log(guard.prog);
            check_nvrtc(compile_rc, "nvrtcCompileProgram", Some(log.clone()))?;

            if opts.emit_cubin {
                let Some(get_size) = self.api.nvrtc_get_cubin_size else {
                    return Err(Error::Unsupported(
                        "loaded libnvrtc does not export nvrtcGetCUBINSize".into(),
                    ));
                };
                let Some(get_cubin) = self.api.nvrtc_get_cubin else {
                    return Err(Error::Unsupported(
                        "loaded libnvrtc does not export nvrtcGetCUBIN".into(),
                    ));
                };
                let mut size: usize = 0;
                // SAFETY: `guard.prog` compiled successfully; `size` is a valid out-pointer.
                check_nvrtc(unsafe { get_size(guard.prog, &raw mut size) }, "nvrtcGetCUBINSize", None)?;
                let mut buf = vec![0u8; size];
                // SAFETY: `buf` has capacity `size` matching `nvrtcGetCUBINSize`.
                let rc = unsafe { get_cubin(guard.prog, buf.as_mut_ptr().cast::<c_char>()) };
                check_nvrtc(rc, "nvrtcGetCUBIN", None)?;
                return Ok(CompiledArtifact { kind: CompiledArtifactKind::Cubin, bytes: buf, log });
            }

            let mut ptx_size: usize = 0;
            // SAFETY: `guard.prog` compiled successfully; `ptx_size` is a valid out-pointer.
            let rc = unsafe { (self.api.nvrtc_get_ptx_size)(guard.prog, &raw mut ptx_size) };
            check_nvrtc(rc, "nvrtcGetPTXSize", None)?;
            let mut ptx = vec![0u8; ptx_size];
            // SAFETY: `ptx` has capacity `ptx_size` matching `nvrtcGetPTXSize`.
            let rc = unsafe { (self.api.nvrtc_get_ptx)(guard.prog, ptx.as_mut_ptr().cast::<c_char>()) };
            check_nvrtc(rc, "nvrtcGetPTX", None)?;
            Ok(CompiledArtifact { kind: CompiledArtifactKind::Ptx, bytes: ptx, log })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (self, name, source, opts);
            Err(Error::NoDevice)
        }
    }

    #[cfg(target_os = "linux")]
    fn read_program_log(&self, prog: NvrtcProgram) -> String {
        let mut size: usize = 0;
        // SAFETY: `prog` is a live `nvrtcProgram` and `size` is a valid out-pointer.
        if unsafe { (self.api.nvrtc_get_program_log_size)(prog, &raw mut size) } != NVRTC_SUCCESS
            || size <= 1
        {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` has length `size` matching `nvrtcGetProgramLogSize`.
        if unsafe { (self.api.nvrtc_get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>()) }
            != NVRTC_SUCCESS
        {
            return String::new();
        }
        if buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}
