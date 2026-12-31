//! Zero-dependency NVRTC (`libnvrtc.so`) C-ABI definitions, `CompileOptions`, `Library`,
//! `Function`, and `ComputePipeline`.
//!
//! NVRTC status mapping, `NvrtcCompileOptions`, and `CompileOptions` flag generation compile and
//! run under tests on macOS, Linux, and Windows. With `--features cuda`, `NvrtcCompiler`
//! loads NVRTC on demand and reports [`Error::Unsupported`] when absent.

use crate::{Error, LanguageVersion, MathMode, Result};
use core::cell::Cell;
use core::ffi::c_int;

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
    /// T2 Exact mode: `--fmad=false --ftz=true --prec-div=true --prec-sqrt=true`.
    pub bit_exact: bool,
    /// T1 Fast mode (ignored whenever `bit_exact` is `true`).
    pub fast_math: bool,
    /// Request native CUBIN (`sm_XY`) instead of PTX (`compute_XY`).
    pub emit_cubin: bool,
    /// Additional deterministic NVRTC CLI options.
    pub extra_flags: Vec<String>,
}

impl NvrtcCompileOptions {
    /// Tier T2 Exact compilation options (`--fmad=false`, `--ftz=true`, `--prec-div=true`,
    /// `--prec-sqrt=true`); runtime 0-ULP tininess-before-rounding parity against
    /// `crates/reference` is verified on NVIDIA hardware in Slice C4.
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

    pub const fn artifact_kind(&self) -> CompiledArtifactKind {
        if self.emit_cubin { CompiledArtifactKind::Cubin } else { CompiledArtifactKind::Ptx }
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
            args.push("--ftz=true".into());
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

/// Option C `metal::CompileOptions` translating Metal math presets into [`NvrtcCompileOptions`].
#[derive(Debug)]
pub struct CompileOptions {
    math_mode: Cell<MathMode>,
    precise_fp: Cell<bool>,
    lang_version: Cell<LanguageVersion>,
}

impl CompileOptions {
    pub fn bit_exact() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    pub fn fast_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Fast);
        o.set_precise_fp_functions(false);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    pub fn metal4_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V4_0);
        Ok(o)
    }

    pub fn new() -> Result<Self> {
        Ok(Self {
            math_mode: Cell::new(MathMode::Fast),
            precise_fp: Cell::new(false),
            lang_version: Cell::new(LanguageVersion::V3_2),
        })
    }

    pub fn set_math_mode(&self, m: MathMode) {
        self.math_mode.set(m);
    }

    pub fn set_precise_fp_functions(&self, precise: bool) {
        self.precise_fp.set(precise);
    }

    pub fn set_language_version(&self, v: LanguageVersion) {
        self.lang_version.set(v);
    }

    pub fn to_nvrtc_options(&self, sm_major: u32, sm_minor: u32) -> NvrtcCompileOptions {
        let exact = self.math_mode.get() == MathMode::Safe && self.precise_fp.get();
        let fast = self.math_mode.get() == MathMode::Fast && !self.precise_fp.get();
        NvrtcCompileOptions {
            sm_major,
            sm_minor,
            bit_exact: exact,
            fast_math: fast,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Linux `--features cuda`: dynamic `libnvrtc.so`, `Library`, `Function`, `ComputePipeline`

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod runtime {
    use super::*;
    use crate::SpillFlags;
    use crate::cuda::device::DeviceInner;
    use crate::cuda::ffi::{
        CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CUDA_ERROR_INVALID_VALUE,
        CUDA_ERROR_NOT_FOUND, CUDA_SUCCESS, CUfunction, CUmodule, CudaDriverApi, DynLib,
        check_cuda,
    };
    use crate::cuda::{nvrtc, slot::MAX_SLOTS};
    use core::ffi::c_char;
    use std::ffi::CString;
    use std::sync::Arc;

    struct NvrtcApi {
        _lib: DynLib,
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

    // SAFETY: `NvrtcApi` stores immutable function pointers and its retained `DynLib` inside a
    // process-lifetime `OnceLock<Result<Arc<NvrtcApi>>>`.
    unsafe impl Send for NvrtcApi {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for NvrtcApi {}

    impl core::fmt::Debug for NvrtcApi {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("NvrtcApi(..)")
        }
    }

    fn load_nvrtc_api() -> Result<Arc<NvrtcApi>> {
        let resolve = |lib: DynLib| -> Option<NvrtcApi> {
            // SAFETY: `lib` is an open NVRTC DSO/DLL and each signature matches `nvrtc.h`.
            unsafe {
                let nvrtc_version = lib.sym(c"nvrtcVersion")?;
                let nvrtc_create_program = lib.sym(c"nvrtcCreateProgram")?;
                let nvrtc_destroy_program = lib.sym(c"nvrtcDestroyProgram")?;
                let nvrtc_compile_program = lib.sym(c"nvrtcCompileProgram")?;
                let nvrtc_get_program_log_size = lib.sym(c"nvrtcGetProgramLogSize")?;
                let nvrtc_get_program_log = lib.sym(c"nvrtcGetProgramLog")?;
                let nvrtc_get_ptx_size = lib.sym(c"nvrtcGetPTXSize")?;
                let nvrtc_get_ptx = lib.sym(c"nvrtcGetPTX")?;
                let nvrtc_get_cubin_size = lib.sym(c"nvrtcGetCUBINSize");
                let nvrtc_get_cubin = lib.sym(c"nvrtcGetCUBIN");
                Some(NvrtcApi {
                    _lib: lib,
                    nvrtc_version,
                    nvrtc_create_program,
                    nvrtc_destroy_program,
                    nvrtc_compile_program,
                    nvrtc_get_program_log_size,
                    nvrtc_get_program_log,
                    nvrtc_get_ptx_size,
                    nvrtc_get_ptx,
                    nvrtc_get_cubin_size,
                    nvrtc_get_cubin,
                })
            }
        };
        let override_path = std::env::var_os("RUSTYMETAL_NVRTC_LIB");
        nvrtc::resolve(
            nvrtc::Platform::NATIVE,
            override_path.as_deref().map(std::path::Path::new),
            || std::env::var_os("CUDA_PATH").map(std::path::PathBuf::from),
            || std::env::current_exe().ok(),
            |path| DynLib::open_nvrtc_candidate(path).and_then(resolve),
        )
        .map(Arc::new)
    }

    static NVRTC_API: std::sync::OnceLock<Result<Arc<NvrtcApi>>> = std::sync::OnceLock::new();

    fn nvrtc_api() -> Result<&'static NvrtcApi> {
        nvrtc::cached_api(&NVRTC_API, load_nvrtc_api)
    }

    #[cfg(test)]
    pub(crate) fn nvrtc_api_initialized() -> bool {
        NVRTC_API.get().is_some()
    }

    struct ProgramGuard {
        api: &'static NvrtcApi,
        prog: NvrtcProgram,
    }

    impl Drop for ProgramGuard {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                // SAFETY: `self.prog` was created by `nvrtcCreateProgram` and is destroyed once.
                let _ = unsafe { (self.api.nvrtc_destroy_program)(&raw mut self.prog) };
            }
        }
    }

    /// Runtime NVRTC compiler handle (`libnvrtc.so`).
    #[derive(Debug)]
    pub struct NvrtcCompiler {
        api: &'static NvrtcApi,
    }

    impl NvrtcCompiler {
        pub fn load() -> Result<Self> {
            Ok(Self { api: nvrtc_api()? })
        }

        pub fn version(&self) -> Result<(i32, i32)> {
            let (mut major, mut minor) = (0 as c_int, 0 as c_int);
            // SAFETY: `major` and `minor` are valid writable out-pointers.
            let rc = unsafe { (self.api.nvrtc_version)(&raw mut major, &raw mut minor) };
            check_nvrtc(rc, "nvrtcVersion", None)?;
            Ok((major, minor))
        }

        pub fn compile(
            &self,
            name: &str,
            source: &str,
            opts: &NvrtcCompileOptions,
        ) -> Result<CompiledArtifact> {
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
            let compile_rc =
                unsafe { (self.api.nvrtc_compile_program)(guard.prog, num_opts, ptrs.as_ptr()) };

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
                let rc = unsafe { get_size(guard.prog, &raw mut size) };
                check_nvrtc(rc, "nvrtcGetCUBINSize", None)?;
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

    // -----------------------------------------------------------------------------------
    // Library (`CUmodule`), Function (`CUfunction`), ComputePipeline

    pub(crate) struct ModuleInner {
        module: CUmodule,
        device: Arc<DeviceInner>,
    }

    impl Drop for ModuleInner {
        fn drop(&mut self) {
            if !self.module.is_null() && self.device.make_current().is_ok() {
                // SAFETY: `self.module` was loaded via `cuModuleLoadDataEx` and is unloaded once.
                let _ = unsafe { (self.device.api.cu_module_unload)(self.module) };
            }
        }
    }

    // SAFETY: `CUmodule` is immutable after load; `ModuleInner` keeps its context alive via `Arc`.
    unsafe impl Send for ModuleInner {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for ModuleInner {}

    /// Loaded CUDA module (`CUmodule`), matching `metal::Library`.
    pub struct Library {
        inner: Arc<ModuleInner>,
    }

    impl core::fmt::Debug for Library {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("Library(CUmodule)")
        }
    }

    fn query_param_sizes(api: &CudaDriverApi, func: CUfunction) -> Result<Option<Arc<[usize]>>> {
        let Some(get_param_info) = api.cu_func_get_param_info else {
            return Ok(None);
        };
        let mut sizes = Vec::new();
        for idx in 0..=MAX_SLOTS {
            let (mut offset, mut size) = (0usize, 0usize);
            // SAFETY: Context is current, `func` is a live `CUfunction`, and `offset`/`size` are
            // valid writable out-pointers matching `cuFuncGetParamInfo` (CUDA 12.4+).
            let rc = unsafe { get_param_info(func, idx, &raw mut offset, &raw mut size) };
            match rc {
                CUDA_SUCCESS => {
                    if idx == MAX_SLOTS {
                        return Err(Error::Unsupported(format!(
                            "CUDA kernel parameter count exceeds {MAX_SLOTS}-slot limit"
                        )));
                    }
                    sizes.push(size);
                }
                CUDA_ERROR_INVALID_VALUE => break,
                other => check_cuda(other, "cuFuncGetParamInfo")?,
            }
        }
        Ok(Some(Arc::from(sizes)))
    }

    impl Library {
        pub(crate) fn from_raw(module: CUmodule, device: Arc<DeviceInner>) -> Self {
            Self { inner: Arc::new(ModuleInner { module, device }) }
        }

        pub fn function(&self, name: &str) -> Result<Function> {
            if name.is_empty() || name.as_bytes().contains(&0) {
                return Err(Error::InvalidArgument(format!("invalid CUDA kernel name: {name:?}")));
            }
            self.inner.device.make_current()?;
            let c_name = CString::new(name)
                .map_err(|_| Error::InvalidArgument("function name contains NUL".into()))?;
            let mut func: CUfunction = core::ptr::null_mut();
            // SAFETY: `self.inner.module` is live and `c_name` is a valid NUL-terminated string.
            let rc = unsafe {
                (self.inner.device.api.cu_module_get_function)(
                    &raw mut func,
                    self.inner.module,
                    c_name.as_ptr(),
                )
            };
            if rc == CUDA_ERROR_NOT_FOUND {
                return Err(Error::FunctionNotFound(name.to_string()));
            }
            check_cuda(rc, "cuModuleGetFunction")?;
            let param_sizes = query_param_sizes(self.inner.device.api, func)?;
            Ok(Function {
                func,
                name: name.to_string(),
                module: Arc::clone(&self.inner),
                param_sizes,
            })
        }
    }

    /// CUDA kernel entry point (`CUfunction`), retaining its parent [`Library`].
    pub struct Function {
        func: CUfunction,
        name: String,
        module: Arc<ModuleInner>,
        param_sizes: Option<Arc<[usize]>>,
    }

    impl core::fmt::Debug for Function {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Function").field("name", &self.name).finish()
        }
    }

    // SAFETY: `CUfunction` is immutable and kept valid by `Arc<ModuleInner>`.
    unsafe impl Send for Function {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for Function {}

    impl Function {
        pub fn name(&self) -> String {
            self.name.clone()
        }

        fn get_attr(&self, attr: c_int) -> Result<usize> {
            self.module.device.make_current()?;
            let mut val: c_int = 0;
            // SAFETY: `self.func` is live (parent module retained) and `val` is a valid out-pointer.
            let rc = unsafe {
                (self.module.device.api.cu_func_get_attribute)(&raw mut val, attr, self.func)
            };
            check_cuda(rc, "cuFuncGetAttribute")?;
            Ok(val.max(0) as usize)
        }

        pub fn max_threads_per_block(&self) -> Result<usize> {
            self.get_attr(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        }

        pub fn static_shared_mem_bytes(&self) -> Result<usize> {
            self.get_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
        }

        pub fn local_mem_bytes(&self) -> Result<usize> {
            self.get_attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        }

        pub fn num_regs(&self) -> Result<usize> {
            self.get_attr(CU_FUNC_ATTRIBUTE_NUM_REGS)
        }

        pub fn spill_flags(&self) -> Result<SpillFlags> {
            Ok(SpillFlags {
                register_spill: self.local_mem_bytes()? > 0,
                thread_invariant_register_spill: false,
            })
        }
    }

    /// Compiled CUDA compute pipeline wrapping a [`Function`] with cached launch attributes.
    pub struct ComputePipeline {
        func: CUfunction,
        max_threads: usize,
        static_smem: usize,
        warp_size: usize,
        module: Arc<ModuleInner>,
        param_sizes: Option<Arc<[usize]>>,
    }

    impl core::fmt::Debug for ComputePipeline {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("ComputePipeline")
                .field("max_threads", &self.max_threads)
                .field("static_smem", &self.static_smem)
                .field("warp_size", &self.warp_size)
                .field("param_count", &self.param_sizes.as_ref().map(|s| s.len()))
                .finish()
        }
    }

    // SAFETY: `ComputePipeline` holds an immutable `CUfunction` kept alive by `Arc<ModuleInner>`.
    unsafe impl Send for ComputePipeline {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for ComputePipeline {}

    impl ComputePipeline {
        pub(crate) fn from_function(f: &Function, warp_size: usize) -> Result<Self> {
            Ok(Self {
                func: f.func,
                max_threads: f.max_threads_per_block()?,
                static_smem: f.static_shared_mem_bytes()?,
                warp_size,
                module: Arc::clone(&f.module),
                param_sizes: f.param_sizes.clone(),
            })
        }

        pub(crate) fn raw_func(&self) -> CUfunction {
            self.func
        }

        pub(crate) fn module_arc(&self) -> Arc<ModuleInner> {
            Arc::clone(&self.module)
        }

        pub(crate) fn param_sizes_arc(&self) -> Option<Arc<[usize]>> {
            self.param_sizes.clone()
        }

        pub fn max_total_threads_per_threadgroup(&self) -> usize {
            self.max_threads
        }

        pub fn static_threadgroup_memory_length(&self) -> usize {
            self.static_smem
        }

        pub fn thread_execution_width(&self) -> usize {
            self.warp_size
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use runtime::ModuleInner;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use runtime::{ComputePipeline, Function, Library, NvrtcCompiler};

#[cfg(all(not(target_os = "macos"), feature = "cuda", test))]
pub(crate) use runtime::nvrtc_api_initialized;
