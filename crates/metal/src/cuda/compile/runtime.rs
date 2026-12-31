//! Runtime CUDA NVRTC compiler, `Library` (`CUmodule`), `Function`, and `ComputePipeline`.

use super::*;
use crate::SpillFlags;
use crate::cuda::device::DeviceInner;
use crate::cuda::ffi::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_FOUND, CUDA_SUCCESS, CUfunction, CUmodule, CudaDriverApi, DynLib, check_cuda,
};
use crate::cuda::{nvrtc, slot::MAX_SLOTS};
use core::ffi::c_char;
use std::ffi::CString;
use std::sync::Arc;

struct NvrtcApi {
    _lib: DynLib,
    resolved_identity: Option<String>,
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

fn nvrtc_binary_identity(path: &std::path::Path) -> Option<String> {
    if !path.is_absolute() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    Some(format!("{}:{}:{mtime_ns}", path.display(), meta.len()))
}

fn load_nvrtc_api() -> Result<Arc<NvrtcApi>> {
    let resolve = |lib: DynLib, resolved_identity: Option<String>| -> Option<NvrtcApi> {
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
                resolved_identity,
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
        |path| {
            let identity = nvrtc_binary_identity(path);
            DynLib::open_nvrtc_candidate(path).and_then(|lib| resolve(lib, identity))
        },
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

    pub fn identity(&self) -> Option<&str> {
        self.api.resolved_identity.as_deref()
    }

    fn run_program(
        &self,
        name: &str,
        source: &str,
        arg_strings: &[String],
    ) -> Result<(ProgramGuard, NvrtcResult, String)> {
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
        let mut c_args = Vec::with_capacity(arg_strings.len());
        for a in arg_strings {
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
        Ok((guard, compile_rc, log))
    }

    fn read_ptx(&self, prog: NvrtcProgram, log: String) -> Result<CompiledArtifact> {
        let mut ptx_size: usize = 0;
        // SAFETY: `prog` compiled successfully; `ptx_size` is a valid out-pointer.
        let rc = unsafe { (self.api.nvrtc_get_ptx_size)(prog, &raw mut ptx_size) };
        check_nvrtc(rc, "nvrtcGetPTXSize", None)?;
        let mut ptx = vec![0u8; ptx_size];
        // SAFETY: `ptx` has capacity `ptx_size` matching `nvrtcGetPTXSize`.
        let rc = unsafe { (self.api.nvrtc_get_ptx)(prog, ptx.as_mut_ptr().cast::<c_char>()) };
        check_nvrtc(rc, "nvrtcGetPTX", None)?;
        Ok(CompiledArtifact { kind: CompiledArtifactKind::Ptx, bytes: ptx, log })
    }

    pub fn compile_fast_ptx(
        &self,
        name: &str,
        source: &str,
        args: &[String],
        target: &str,
    ) -> core::result::Result<CompiledArtifact, fast::FastNvrtcFailure> {
        let (guard, rc, log) = self.run_program(name, source, args).map_err(|e| {
            fast::FastNvrtcFailure::CompileError {
                code: NVRTC_ERROR_INVALID_INPUT,
                log: e.to_string(),
            }
        })?;
        if rc != NVRTC_SUCCESS {
            return Err(fast::classify_nvrtc_failure(rc, target, &log));
        }
        self.read_ptx(guard.prog, log).map_err(|e| fast::FastNvrtcFailure::CompileError {
            code: NVRTC_ERROR_INTERNAL_ERROR,
            log: e.to_string(),
        })
    }

    pub fn compile(
        &self,
        name: &str,
        source: &str,
        opts: &NvrtcCompileOptions,
    ) -> Result<CompiledArtifact> {
        let arg_strings = opts.to_args();
        let (guard, compile_rc, log) = self.run_program(name, source, &arg_strings)?;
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
        self.read_ptx(guard.prog, log)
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

// ---------------------------------------------------------------------------------------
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

type ParamReflection = (Arc<[usize]>, Arc<[(usize, usize)]>);

fn query_param_info(api: &CudaDriverApi, func: CUfunction) -> Result<Option<ParamReflection>> {
    let Some(get_param_info) = api.cu_func_get_param_info else {
        return Ok(None);
    };
    let mut sizes = Vec::new();
    let mut layout = Vec::new();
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
                layout.push((offset, size));
            }
            CUDA_ERROR_INVALID_VALUE => break,
            other => check_cuda(other, "cuFuncGetParamInfo")?,
        }
    }
    Ok(Some((Arc::from(sizes), Arc::from(layout))))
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
        let (param_sizes, param_layout) = match query_param_info(self.inner.device.api, func)? {
            Some((sizes, layout)) => (Some(sizes), Some(layout)),
            None => (None, None),
        };
        Ok(Function {
            func,
            name: name.to_string(),
            module: Arc::clone(&self.inner),
            param_sizes,
            param_layout,
        })
    }
}

/// CUDA kernel entry point (`CUfunction`), retaining its parent [`Library`].
pub struct Function {
    func: CUfunction,
    name: String,
    module: Arc<ModuleInner>,
    param_sizes: Option<Arc<[usize]>>,
    param_layout: Option<Arc<[(usize, usize)]>>,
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
        let rc =
            unsafe { (self.module.device.api.cu_func_get_attribute)(&raw mut val, attr, self.func) };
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
    param_layout: Option<Arc<[(usize, usize)]>>,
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
            param_layout: f.param_layout.clone(),
        })
    }

    pub(crate) fn raw_func(&self) -> CUfunction {
        self.func
    }

    pub(crate) fn module_arc(&self) -> Arc<ModuleInner> {
        Arc::clone(&self.module)
    }

    pub(crate) fn device_arc(&self) -> &Arc<DeviceInner> {
        &self.module.device
    }

    pub(crate) fn param_sizes_arc(&self) -> Option<Arc<[usize]>> {
        self.param_sizes.clone()
    }

    pub(crate) fn param_layout_arc(&self) -> Option<Arc<[(usize, usize)]>> {
        self.param_layout.clone()
    }

    /// Reflected `(offset, size)` parameter layout from `cuFuncGetParamInfo` (CUDA 12.4+), if available.
    pub fn param_layout(&self) -> Option<&[(usize, usize)]> {
        self.param_layout.as_deref()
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
