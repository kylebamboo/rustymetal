//! CUDA `Device`, `BinaryArchive`, and `PipelineArchive` matching the `metal` crate surface.

use super::buffer::{Buffer, PinnedHostBuf, RegisteredHostMem};
use super::cache::{PtxCache, PtxCacheKey};
use super::capture_state::{ContextAdmission, check_capture_no_alloc};
use super::command::{CommandQueue, CudaEvent, CudaGraph};
use super::compile::{CompileOptions, ComputePipeline, Function, Library, NvrtcCompiler};
use super::ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING,
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY, CU_STREAM_NON_BLOCKING,
    CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr, CUevent, CUgraph,
    CUmodule, CUstream, CudaDeviceProps, CudaDriverApi, CudaModuleLoadError, Dim3, check_cuda,
    driver, prepare_ptx_bytes, validate_module_image,
};
use crate::{Error, GpuFamily, HostMem, MTLSize, Pod, ResourceOptions, Result, SpillFlags};
use core::ffi::{c_char, c_int, c_void};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---------------------------------------------------------------------------------------
// Shared primary-context owner (keeps CUcontext alive while any child resource lives)

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct DeviceInner {
    pub api: &'static CudaDriverApi,
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub context_id: u64,
    pub props: CudaDeviceProps,
    pub allocated_bytes: AtomicU64,
    pub admission: Arc<ContextAdmission>,
    pub fast_caps: std::sync::OnceLock<super::caps::CudaFastContextCaps>,
}

impl DeviceInner {
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.ctx` is a retained primary context valid for `DeviceInner`'s lifetime.
        let rc = unsafe { (self.api.cu_ctx_set_current)(self.ctx) };
        check_cuda(rc, "cuCtxSetCurrent")
    }

    /// Non-blocking fallback `cuCtxSynchronize` for `Drop`/drain paths gated on
    /// [`ContextAdmission::try_acquire_drop_sync`]. Returns `false` immediately when any stream
    /// capture or context sync is active so callers enter `drain_or_leak` cleanly.
    pub fn try_drop_ctx_synchronize(&self) -> bool {
        let Some(_permit) = self.admission.try_acquire_drop_sync() else {
            return false;
        };
        if self.make_current().is_err() {
            return false;
        }
        // SAFETY: Context is current and `_permit` confirms zero active captures on this context.
        unsafe { (self.api.cu_ctx_synchronize)() == CUDA_SUCCESS }
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        // SAFETY: Releases the single primary-context retain acquired in `Device::new`.
        let _ = unsafe { (self.api.cu_device_primary_ctx_release)(self.device) };
    }
}

// SAFETY: CUDA primary contexts are thread-safe once bound via `cuCtxSetCurrent`.
unsafe impl Send for DeviceInner {}
// SAFETY: Same as `Send`; mutable accounting uses atomics only.
unsafe impl Sync for DeviceInner {}

// ---------------------------------------------------------------------------------------
// Device

/// Safe RAII handle to a CUDA device and its retained primary context (Option C `metal::Device`).
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Device").field("props", &self.inner.props).finish()
    }
}

impl Device {
    /// Context-free CUDA metadata discovery (`cuInit`, `cuDeviceGet`, attribute queries only;
    /// zero primary-context retain, zero `cuMemGetInfo`, zero allocations, zero compiler).
    pub fn probe_props(ordinal: i32) -> super::caps::DeviceProbeProps {
        let Ok(api) = driver() else {
            return super::caps::DeviceProbeProps::Unavailable;
        };
        let mut src = LiveCudaMetadataSource { api };
        super::caps::probe_cuda_props_with(&mut src, ordinal)
    }

    /// Returns `true` iff `libcuda.so.1` loads, initializes, and reports at least one GPU.
    pub fn is_available() -> bool {
        matches!(Self::count(), Ok(n) if n > 0)
    }

    /// Number of visible CUDA devices. Fails closed with [`Error::NoDevice`] if unavailable.
    pub fn count() -> Result<usize> {
        let api = driver()?;
        let mut n: c_int = 0;
        // SAFETY: `n` is a valid writable `c_int` out-pointer.
        let rc = unsafe { (api.cu_device_get_count)(&raw mut n) };
        check_cuda(rc, "cuDeviceGetCount")?;
        usize::try_from(n).map_err(|_| Error::NoDevice)
    }

    /// Open CUDA device `ordinal` and retain its primary context.
    pub fn new(ordinal: i32) -> Result<Self> {
        let api = driver()?;
        if ordinal < 0 {
            return Err(Error::InvalidArgument(format!("negative CUDA device ordinal {ordinal}")));
        }
        let count = Self::count()?;
        if count == 0 {
            return Err(Error::NoDevice);
        }
        if (ordinal as usize) >= count {
            return Err(Error::InvalidArgument(format!(
                "CUDA device ordinal {ordinal} out of range (count {count})"
            )));
        }
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is a valid out-pointer; `ordinal` is in `0..count`.
        let rc = unsafe { (api.cu_device_get)(&raw mut dev, ordinal) };
        check_cuda(rc, "cuDeviceGet")?;
        let mut ctx: CUcontext = core::ptr::null_mut();
        // SAFETY: `ctx` is a valid out-pointer and `dev` is a valid `CUdevice`.
        let rc = unsafe { (api.cu_device_primary_ctx_retain)(&raw mut ctx, dev) };
        check_cuda(rc, "cuDevicePrimaryCtxRetain")?;
        if ctx.is_null() {
            // SAFETY: Release retain if driver unexpectedly returned null.
            let _ = unsafe { (api.cu_device_primary_ctx_release)(dev) };
            return Err(Error::ObjectCreation("cuDevicePrimaryCtxRetain"));
        }
        let props = query_device_props(api, dev, ordinal);
        let inner = Arc::new(DeviceInner {
            api,
            device: dev,
            ctx,
            context_id: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
            props,
            allocated_bytes: AtomicU64::new(0),
            admission: ContextAdmission::new(),
            fast_caps: std::sync::OnceLock::new(),
        });
        inner.make_current()?;
        Ok(Self { inner })
    }

    /// Open device 0 (`metal::Device::system_default` parity). Fails closed with [`Error::NoDevice`].
    pub fn system_default() -> Result<Device> {
        Self::new(0)
    }

    pub fn ordinal(&self) -> i32 {
        self.inner.props.ordinal
    }

    /// Unique retained context identifier for cross-context Fast capability verification.
    pub fn context_id(&self) -> u64 {
        self.inner.context_id
    }

    pub fn props(&self) -> &CudaDeviceProps {
        &self.inner.props
    }

    /// Lazily query checked per-context Fast capabilities and resource limits.
    ///
    /// Never called during `Device::new` or on the `ExecMode::Exact` path; each retained context
    /// memoizes its own checked `Option` attributes via `LiveCudaMetadataSource`.
    pub fn fast_context_caps(&self) -> &super::caps::CudaFastContextCaps {
        self.inner.fast_caps.get_or_init(|| {
            let mut src = LiveCudaMetadataSource { api: self.inner.api };
            super::caps::collect_fast_context_caps_with(
                &mut src,
                self.inner.device,
                self.inner.context_id,
            )
        })
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        (self.inner.props.sm_major, self.inner.props.sm_minor)
    }

    pub fn name(&self) -> String {
        self.inner.props.name.clone()
    }

    pub fn max_threads_per_threadgroup(&self) -> MTLSize {
        let d = self.inner.props.max_block_dim;
        MTLSize::new(d.x as usize, d.y as usize, d.z as usize)
    }

    pub fn max_buffer_length(&self) -> usize {
        self.inner.props.total_mem_bytes
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.inner.props.total_mem_bytes as u64
    }

    pub fn current_allocated_size(&self) -> u64 {
        self.inner.allocated_bytes.load(Ordering::Relaxed)
    }

    pub fn supports_family(&self, _family: GpuFamily) -> bool {
        false
    }

    pub fn make_current(&self) -> Result<()> {
        self.inner.make_current()
    }

    pub fn synchronize(&self) -> Result<()> {
        let _permit = self.inner.admission.try_acquire_sync()?;
        self.inner.make_current()?;
        // SAFETY: Primary context is current and `_permit` verifies no active capture on this context.
        let rc = unsafe { (self.inner.api.cu_ctx_synchronize)() };
        check_cuda(rc, "cuCtxSynchronize")
    }

    /// Query `(free_bytes, total_bytes)` on the device via `cuMemGetInfo_v2`.
    pub fn free_and_total_memory(&self) -> Result<(usize, usize)> {
        self.inner.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: Context is current; `free` and `total` are valid writable out-pointers.
        let rc = unsafe { (self.inner.api.cu_mem_get_info)(&raw mut free, &raw mut total) };
        check_cuda(rc, "cuMemGetInfo_v2")?;
        Ok((free, total))
    }

    pub fn new_command_queue(&self) -> Result<CommandQueue> {
        self.inner.make_current()?;
        let mut stream: CUstream = core::ptr::null_mut();
        // SAFETY: Context is current; `stream` is a valid out-pointer.
        let rc = unsafe { (self.inner.api.cu_stream_create)(&raw mut stream, CU_STREAM_NON_BLOCKING) };
        check_cuda(rc, "cuStreamCreate")?;
        Ok(CommandQueue::from_raw(stream, Arc::clone(&self.inner)))
    }

    pub fn new_buffer(&self, len: usize, _options: ResourceOptions) -> Result<Buffer> {
        check_capture_no_alloc()?;
        let max = self.max_buffer_length();
        if max > 0 && len > max {
            return Err(Error::InvalidArgument(format!(
                "buffer length {len} exceeds device max_buffer_length ({max})"
            )));
        }
        self.inner.make_current()?;
        let alloc_len = len.max(1);
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: Context is current; `ptr` is a valid out-pointer.
        let rc = unsafe { (self.inner.api.cu_mem_alloc)(&raw mut ptr, alloc_len) };
        if rc != CUDA_SUCCESS {
            return Err(if rc == CUDA_ERROR_OUT_OF_MEMORY {
                Error::Allocation { bytes: alloc_len }
            } else {
                check_cuda(rc, "cuMemAlloc_v2")
                    .err()
                    .unwrap_or(Error::Allocation { bytes: alloc_len })
            });
        }
        self.inner.allocated_bytes.fetch_add(alloc_len as u64, Ordering::Relaxed);
        Ok(Buffer::from_device_alloc(ptr, alloc_len, alloc_len, false, Arc::clone(&self.inner)))
    }

    pub fn new_buffer_with_data<T: Pod>(&self, data: &[T], options: ResourceOptions) -> Result<Buffer> {
        let bytes = core::mem::size_of_val(data);
        if bytes == 0 {
            return self.new_buffer(1, options);
        }
        let mut buf = self.new_buffer(bytes, options)?;
        buf.write(0, data)?;
        Ok(buf)
    }

    /// Wrap page-aligned [`HostMem`] via `cuMemHostRegister_v2` (falling back to VRAM upload if
    /// host registration or device-mapping is unsupported for the region).
    pub fn new_buffer_no_copy(&self, mem: HostMem) -> Result<Buffer> {
        check_capture_no_alloc()?;
        let len = mem.len();
        let read_only = mem.is_read_only();
        let max = self.max_buffer_length();
        if max > 0 && len > max {
            return Err(Error::InvalidArgument(format!(
                "buffer length {len} exceeds device max_buffer_length ({max})"
            )));
        }
        match self.try_register_host_mem(mem) {
            Ok(reg) => {
                if let Some(dev_ptr) = reg.device_ptr() {
                    return Ok(Buffer::from_registered(reg, dev_ptr, read_only));
                }
                let bytes = reg.as_bytes_slice().ok_or_else(|| {
                    Error::Internal("registered host memory missing backing bytes".into())
                })?;
                let mut buf = self.new_buffer_with_data(bytes, ResourceOptions::SHARED)?;
                if read_only {
                    buf.mark_read_only();
                }
                Ok(buf)
            }
            Err((mem, _)) => {
                let mut buf =
                    self.new_buffer_with_data(mem.as_slice::<u8>(), ResourceOptions::SHARED)?;
                if read_only {
                    buf.mark_read_only();
                }
                Ok(buf)
            }
        }
    }

    /// Upload a shared read-only `Arc<HostMem>` into a read-only device buffer.
    pub fn new_buffer_no_copy_shared(&self, mem: Arc<HostMem>) -> Result<Buffer> {
        check_capture_no_alloc()?;
        if !mem.is_read_only() {
            return Err(Error::InvalidArgument(
                "new_buffer_no_copy_shared requires HostMem::protect_read_only()".into(),
            ));
        }
        let mut buf = self.new_buffer_with_data(mem.as_slice::<u8>(), ResourceOptions::SHARED)?;
        buf.mark_read_only();
        Ok(buf)
    }

    /// Allocate `bytes` of page-locked host memory (`cuMemAllocHost_v2`) for async DMA.
    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedHostBuf> {
        check_capture_no_alloc()?;
        self.inner.make_current()?;
        let alloc_len = bytes.max(1);
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: Context is current; `ptr` is a valid out-pointer.
        let rc = unsafe { (self.inner.api.cu_mem_alloc_host)(&raw mut ptr, alloc_len) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return Err(if rc == CUDA_ERROR_OUT_OF_MEMORY {
                Error::Allocation { bytes: alloc_len }
            } else {
                check_cuda(rc, "cuMemAllocHost_v2")
                    .err()
                    .unwrap_or(Error::Allocation { bytes: alloc_len })
            });
        }
        // SAFETY: `ptr` is a non-null writable allocation of `alloc_len` bytes.
        unsafe { core::ptr::write_bytes(ptr.cast::<u8>(), 0, alloc_len) };
        Ok(PinnedHostBuf::from_raw(ptr.cast::<u8>(), bytes, Arc::clone(&self.inner)))
    }

    /// Pin an existing page-aligned [`HostMem`] allocation with CUDA (`cuMemHostRegister_v2`).
    pub fn register_host_mem(&self, mem: HostMem) -> Result<RegisteredHostMem> {
        check_capture_no_alloc()?;
        self.try_register_host_mem(mem).map_err(|(_, e)| e)
    }

    fn try_register_host_mem(
        &self,
        mem: HostMem,
    ) -> core::result::Result<RegisteredHostMem, (HostMem, Error)> {
        if let Err(e) = self.inner.make_current() {
            return Err((mem, e));
        }
        let mut flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
        if mem.is_read_only() {
            flags |= CU_MEMHOSTREGISTER_READ_ONLY;
        }
        // SAFETY: `mem.ptr` is a page-aligned valid host allocation of `mem.len()` bytes
        // whose ownership moves into `RegisteredHostMem` (unregistered before `mem` drops).
        let rc = unsafe {
            (self.inner.api.cu_mem_host_register)(mem.ptr.cast::<c_void>(), mem.len(), flags)
        };
        if let Err(e) = check_cuda(rc, "cuMemHostRegister_v2") {
            return Err((mem, e));
        }
        let mut dev_ptr: CUdeviceptr = 0;
        // SAFETY: `mem.ptr` was registered with `CU_MEMHOSTREGISTER_DEVICEMAP` above.
        let mapped = unsafe {
            (self.inner.api.cu_mem_host_get_device_pointer)(
                &raw mut dev_ptr,
                mem.ptr.cast::<c_void>(),
                0,
            )
        };
        let device_ptr = (mapped == CUDA_SUCCESS).then_some(dev_ptr);
        Ok(RegisteredHostMem::from_parts(mem, device_ptr, Arc::clone(&self.inner)))
    }

    pub fn new_event(&self, disable_timing: bool) -> Result<CudaEvent> {
        self.inner.make_current()?;
        let flags = if disable_timing { CU_EVENT_DISABLE_TIMING } else { CU_EVENT_DEFAULT };
        let mut event: CUevent = core::ptr::null_mut();
        // SAFETY: Context is current; `event` is a valid out-pointer.
        let rc = unsafe { (self.inner.api.cu_event_create)(&raw mut event, flags) };
        check_cuda(rc, "cuEventCreate")?;
        Ok(CudaEvent::from_raw(event, Arc::clone(&self.inner)))
    }

    pub fn new_graph(&self) -> Result<CudaGraph> {
        self.inner.make_current()?;
        let mut graph: CUgraph = core::ptr::null_mut();
        // SAFETY: Context is current; `graph` is a valid out-pointer and flags must be 0.
        let rc = unsafe { (self.inner.api.cu_graph_create)(&raw mut graph, 0) };
        check_cuda(rc, "cuGraphCreate")?;
        Ok(CudaGraph::from_raw(graph, Arc::clone(&self.inner)))
    }

    /// Compile CUDA C++ `source` via NVRTC (consulting [`PtxCache`]) and load the resulting module.
    pub fn new_library_with_source(&self, source: &str, opts: &CompileOptions) -> Result<Library> {
        let (sm_major, sm_minor) = self.compute_capability();
        let nvrtc_opts = opts.to_nvrtc_options(sm_major.max(0) as u32, sm_minor.max(0) as u32);
        self.load_nvrtc_module("kernel.cu", source, &nvrtc_opts).map(|(library, _, _)| library)
    }

    /// Compile a self-contained CUDA domain through the content-addressed NVRTC cache.
    /// Returns the loaded library, actual NVRTC version and digest of the loaded image.
    pub fn load_nvrtc_module(
        &self,
        name: &str,
        source: &str,
        options: &crate::cuda::NvrtcCompileOptions,
    ) -> Result<(Library, (i32, i32), String)> {
        let compiler = NvrtcCompiler::load()?;
        let version = compiler.version()?;
        let key = PtxCacheKey::compute(source, &options.to_args(), &options.arch_target(), version, options.artifact_kind());
        let compile = || compiler.compile(name, source, options);
        let artifact = match PtxCache::open_default() {
            Some(cache) => cache.load_or_compile(&key, compile)?,
            None => compile()?,
        };
        let digest = super::cache::hex_encode(&super::cache::sha256(&artifact.bytes));
        Ok((self.load_module_bytes(&artifact.bytes)?, version, digest))
    }

    /// Internal `cuModuleLoadDataEx` invocation assuming `image` is already validated and
    /// `self.inner.make_current()` has already succeeded.
    fn load_module_bytes_inner(
        &self,
        image: &[u8],
    ) -> core::result::Result<Library, CudaModuleLoadError> {
        const JIT_ERR_BUF_LEN: usize = 8192;
        const _: () = assert!(JIT_ERR_BUF_LEN <= u32::MAX as usize);

        let mut module: CUmodule = core::ptr::null_mut();
        let mut err_buf = vec![0u8; JIT_ERR_BUF_LEN];
        let mut jit_opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        // `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES` takes the buffer capacity BY VALUE cast to `void*`
        // (and on return receives the written byte count by value in `jit_vals[1]`).
        let mut jit_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr().cast::<c_void>(),
            core::ptr::without_provenance_mut(err_buf.len()),
        ];
        // SAFETY: Context is current; `image` was validated as ELF, fatbin, or NUL-terminated PTX;
        // `jit_opts`/`jit_vals` are 2-element JIT option arrays; and `err_buf` is writable for
        // `JIT_ERR_BUF_LEN` bytes matching the value passed in `jit_vals[1]`.
        let rc = unsafe {
            (self.inner.api.cu_module_load_data_ex)(
                &raw mut module,
                image.as_ptr().cast::<c_void>(),
                2,
                jit_opts.as_mut_ptr(),
                jit_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let written = (jit_vals[1] as usize).min(err_buf.len());
            let nul = err_buf[..written].iter().position(|&b| b == 0).unwrap_or(written);
            let log = String::from_utf8_lossy(&err_buf[..nul]).trim().to_string();
            return Err(CudaModuleLoadError::from_raw(rc, log));
        }
        Ok(Library::from_raw(module, Arc::clone(&self.inner)))
    }

    /// Load a compiled PTX (NUL-terminated) or CUBIN/fatbin image via `cuModuleLoadDataEx`,
    /// returning raw classified status codes (`222`/`209`) before JIT log wrapping.
    pub fn load_module_bytes_classified(
        &self,
        image: &[u8],
    ) -> core::result::Result<Library, CudaModuleLoadError> {
        // Leave `log` empty on pre-load setup failures so `into_legacy_error()` preserves the
        // original invalid-argument/invalid-context status instead of wrapping as `ShaderCompile`.
        if validate_module_image(image).is_err() {
            return Err(CudaModuleLoadError::from_raw(
                super::ffi::CUDA_ERROR_INVALID_VALUE,
                String::new(),
            ));
        }
        if self.inner.make_current().is_err() {
            return Err(CudaModuleLoadError::from_raw(
                super::ffi::CUDA_ERROR_INVALID_CONTEXT,
                String::new(),
            ));
        }
        self.load_module_bytes_inner(image)
    }

    /// Load a compiled PTX (NUL-terminated) or CUBIN/fatbin image via `cuModuleLoadDataEx`.
    pub fn load_module_bytes(&self, image: &[u8]) -> Result<Library> {
        validate_module_image(image)?;
        self.inner.make_current()?;
        self.load_module_bytes_inner(image)
            .map_err(CudaModuleLoadError::into_legacy_error)
    }

    /// Load precompiled PTX text directly via `cuModuleLoadDataEx` without invoking NVRTC.
    pub fn load_ptx(&self, ptx: &str) -> Result<Library> {
        let bytes = prepare_ptx_bytes(ptx)?;
        self.load_module_bytes(&bytes)
    }

    pub fn new_compute_pipeline(&self, f: &Function) -> Result<ComputePipeline> {
        ComputePipeline::from_function(f, self.inner.props.warp_size.max(1) as usize)
    }

    pub fn new_binary_archive(&self, existing_path: Option<&str>) -> Option<BinaryArchive> {
        let cache = match existing_path {
            None => PtxCache::open_default()?,
            Some(p) => {
                let path = Path::new(p);
                if path.extension().is_some_and(|e| e == "metallib") {
                    return None;
                }
                PtxCache::open(path).ok()?
            }
        };
        Some(BinaryArchive(cache))
    }

    pub fn new_compute_pipeline_with_archive(
        &self,
        f: &Function,
        archive: Option<&PipelineArchive>,
    ) -> Result<ComputePipeline> {
        if let Some(a) = archive {
            a.misses.fetch_add(1, Ordering::Relaxed);
        }
        self.new_compute_pipeline(f)
    }

    pub fn compute_pipeline_spill_flags(&self, func: &Function) -> Result<SpillFlags> {
        func.spill_flags()
    }
}

/// Persistent PTX/CUBIN cache handle mirroring `metal::BinaryArchive`.
#[derive(Debug)]
pub struct BinaryArchive(PtxCache);

impl BinaryArchive {
    pub fn serialize_to_path(&self, _path: &Path) -> bool {
        self.0.dir().is_dir()
    }
}

/// Persistent shader archive facade mirroring `metal::PipelineArchive`.
///
/// Metal's `.metallib` PSO binary archives have no 1:1 equivalent on CUDA (PTX/CUBIN caching is
/// handled transparently by [`PtxCache`] inside [`Device::new_library_with_source`]), so
/// [`PipelineArchive::open`] returns `None` cleanly without creating `.metallib/` directories.
#[derive(Debug)]
pub struct PipelineArchive {
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl PipelineArchive {
    pub fn open(_device: &Device, _base_path: PathBuf) -> Option<Self> {
        None
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    pub fn dirty_count(&self) -> usize {
        0
    }

    pub fn flush(&self) {}

    pub fn flush_nonblocking(&self) {}
}

fn query_device_props(api: &CudaDriverApi, dev: CUdevice, ordinal: i32) -> CudaDeviceProps {
    let mut name_buf = [0u8; 256];
    // SAFETY: `name_buf` is a 256-byte writable buffer; `dev` is a valid `CUdevice`.
    let name_rc = unsafe {
        (api.cu_device_get_name)(name_buf.as_mut_ptr().cast::<c_char>(), name_buf.len() as c_int, dev)
    };
    let name = if name_rc == CUDA_SUCCESS {
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        String::from_utf8_lossy(&name_buf[..nul]).into_owned()
    } else {
        format!("cuda:{ordinal}")
    };
    let mut total_mem_bytes = 0usize;
    // SAFETY: `total_mem_bytes` is a valid out-pointer; `dev` is valid.
    let _ = unsafe { (api.cu_device_total_mem)(&raw mut total_mem_bytes, dev) };
    let mut driver_version: c_int = 0;
    // SAFETY: `driver_version` is a valid out-pointer.
    let _ = unsafe { (api.cu_driver_get_version)(&raw mut driver_version) };
    let attr = |a: c_int| -> i32 {
        let mut v: c_int = 0;
        // SAFETY: `v` is a valid out-pointer; `dev` is valid.
        let _ = unsafe { (api.cu_device_get_attribute)(&raw mut v, a, dev) };
        v
    };
    CudaDeviceProps {
        ordinal,
        name,
        total_mem_bytes,
        sm_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        sm_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        multiprocessor_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE),
        max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
        max_shared_mem_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK),
        max_shared_mem_per_block_optin: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
        max_block_dim: Dim3::new(
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X).max(0) as u32,
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y).max(0) as u32,
            attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z).max(0) as u32,
        ),
        max_grid_dim: Dim3::new(
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X).max(0) as u32,
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y).max(0) as u32,
            attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z).max(0) as u32,
        ),
        driver_version,
    }
}

struct LiveCudaMetadataSource {
    api: &'static CudaDriverApi,
}

impl super::caps::CudaMetadataSource for LiveCudaMetadataSource {
    fn device_count(&mut self) -> Option<i32> {
        let mut n: c_int = 0;
        // SAFETY: `n` is a valid writable `c_int` out-pointer.
        let rc = unsafe { (self.api.cu_device_get_count)(&raw mut n) };
        (rc == CUDA_SUCCESS).then_some(n)
    }

    fn device_get(&mut self, ordinal: i32) -> Option<i32> {
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is a valid out-pointer; `ordinal` was bounds-checked by caller.
        let rc = unsafe { (self.api.cu_device_get)(&raw mut dev, ordinal) };
        (rc == CUDA_SUCCESS).then_some(dev)
    }

    fn device_name(&mut self, dev: i32) -> Option<String> {
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is a 256-byte writable buffer; `dev` is a valid `CUdevice`.
        let rc = unsafe {
            (self.api.cu_device_get_name)(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev)
        };
        if rc != CUDA_SUCCESS {
            return None;
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Some(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    fn device_total_mem(&mut self, dev: i32) -> Option<u64> {
        let mut total = 0usize;
        // SAFETY: `total` is a valid out-pointer; `dev` is valid.
        let rc = unsafe { (self.api.cu_device_total_mem)(&raw mut total, dev) };
        (rc == CUDA_SUCCESS).then_some(total as u64)
    }

    fn driver_version(&mut self) -> Option<i32> {
        let mut ver: c_int = 0;
        // SAFETY: `ver` is a valid out-pointer.
        let rc = unsafe { (self.api.cu_driver_get_version)(&raw mut ver) };
        (rc == CUDA_SUCCESS).then_some(ver)
    }

    fn device_attribute(&mut self, dev: i32, attr: i32) -> Option<i32> {
        let mut val: c_int = 0;
        // SAFETY: `val` is a valid out-pointer; `dev` is valid.
        let rc = unsafe { (self.api.cu_device_get_attribute)(&raw mut val, attr, dev) };
        (rc == CUDA_SUCCESS).then_some(val)
    }

    fn is_windows(&self) -> bool {
        cfg!(target_os = "windows")
    }
}
