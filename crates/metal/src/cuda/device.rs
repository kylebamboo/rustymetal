//! Safe RAII `CudaDevice` and factory methods over the CUDA Driver API primary context.

use super::exec::{CudaEvent, CudaGraph, CudaModule, CudaStream};
use super::ffi::CudaDeviceProps;
use super::memory::{CudaBuffer, PinnedHostBuf, RegisteredHostMem};
use super::DeviceInner;
use crate::{Error, HostMem, Pod, Result};
use std::sync::Arc;

#[cfg(target_os = "linux")]
use super::exec::ModuleInner;
#[cfg(target_os = "linux")]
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
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY, CU_STREAM_DEFAULT,
    CU_STREAM_NON_BLOCKING, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS, CUcontext, CUdevice,
    CUdeviceptr, CUevent, CUgraph, CUmodule, CUstream, CudaDriverApi, Dim3, check_cuda, driver,
};
#[cfg(target_os = "linux")]
use core::ffi::{c_char, c_int, c_void};

/// Safe RAII handle to a CUDA device and its retained primary context.
#[derive(Clone)]
pub struct CudaDevice {
    inner: Arc<DeviceInner>,
}

impl core::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaDevice").field("props", &self.inner.props).finish()
    }
}

impl CudaDevice {
    /// Returns `true` iff `libcuda.so.1` loads, initializes, and reports at least one GPU.
    pub fn is_available() -> bool {
        matches!(Self::count(), Ok(n) if n > 0)
    }

    /// Number of visible CUDA devices. Fails closed with [`Error::NoDevice`] if unavailable.
    pub fn count() -> Result<usize> {
        #[cfg(target_os = "linux")]
        {
            let api = driver()?;
            let mut n: c_int = 0;
            // SAFETY: `n` is a valid writable `c_int` out-pointer.
            check_cuda(unsafe { (api.cu_device_get_count)(&raw mut n) }, "cuDeviceGetCount")?;
            usize::try_from(n).map_err(|_| Error::NoDevice)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Open CUDA device `ordinal` and retain its primary context.
    pub fn new(ordinal: i32) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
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
            check_cuda(unsafe { (api.cu_device_get)(&raw mut dev, ordinal) }, "cuDeviceGet")?;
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
            let inner = Arc::new(DeviceInner { api, device: dev, ctx, props });
            inner.make_current()?;
            Ok(Self { inner })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = ordinal;
            Err(Error::NoDevice)
        }
    }

    /// Open device 0. Fails closed with [`Error::NoDevice`] when CUDA is unavailable.
    pub fn default_device() -> Result<Self> {
        Self::new(0)
    }

    pub fn ordinal(&self) -> i32 {
        self.inner.props.ordinal
    }

    pub fn name(&self) -> &str {
        &self.inner.props.name
    }

    pub fn props(&self) -> &CudaDeviceProps {
        &self.inner.props
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        (self.inner.props.sm_major, self.inner.props.sm_minor)
    }

    pub fn total_memory(&self) -> usize {
        self.inner.props.total_mem_bytes
    }

    pub fn make_current(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            // SAFETY: Primary context is current on this thread.
            check_cuda(unsafe { (self.inner.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Query `(free_bytes, total_bytes)` on the device via `cuMemGetInfo_v2`.
    pub fn free_and_total_memory(&self) -> Result<(usize, usize)> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: Context is current; `free` and `total` are valid writable out-pointers.
            let rc = unsafe { (self.inner.api.cu_mem_get_info)(&raw mut free, &raw mut total) };
            check_cuda(rc, "cuMemGetInfo_v2")?;
            Ok((free, total))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Allocate `bytes` of device memory (`cuMemAlloc_v2`; at least 1 byte is allocated).
    pub fn alloc_buffer(&self, bytes: usize) -> Result<CudaBuffer> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let alloc_len = bytes.max(1);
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
            Ok(CudaBuffer::from_raw(ptr, bytes, Arc::clone(&self.inner)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = bytes;
            Err(Error::NoDevice)
        }
    }

    /// Allocate a device buffer and synchronously upload `data` into it.
    pub fn alloc_buffer_from_slice<T: Pod>(&self, data: &[T]) -> Result<CudaBuffer> {
        let bytes = core::mem::size_of_val(data);
        let mut buf = self.alloc_buffer(bytes)?;
        if bytes > 0 {
            buf.copy_from_host(0, data)?;
        }
        Ok(buf)
    }

    /// Allocate `bytes` of page-locked host memory (`cuMemAllocHost_v2`) for async DMA.
    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedHostBuf> {
        #[cfg(target_os = "linux")]
        {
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
        #[cfg(not(target_os = "linux"))]
        {
            let _ = bytes;
            Err(Error::NoDevice)
        }
    }

    /// Pin an existing page-aligned [`HostMem`] allocation with CUDA (`cuMemHostRegister_v2`).
    ///
    /// Automatically unregisters via `cuMemHostUnregister` on drop before releasing `mem`.
    pub fn register_host_mem(&self, mem: HostMem) -> Result<RegisteredHostMem> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
            if mem.is_read_only() {
                flags |= CU_MEMHOSTREGISTER_READ_ONLY;
            }
            // SAFETY: `mem.ptr` is a page-aligned valid host allocation of `mem.len()` bytes
            // whose ownership moves into `RegisteredHostMem` (unregistered before `mem` drops).
            let rc = unsafe {
                (self.inner.api.cu_mem_host_register)(mem.ptr.cast::<c_void>(), mem.len(), flags)
            };
            check_cuda(rc, "cuMemHostRegister_v2")?;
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
        #[cfg(not(target_os = "linux"))]
        {
            let _ = mem;
            Err(Error::NoDevice)
        }
    }

    /// Create a CUDA stream (`CU_STREAM_NON_BLOCKING` when `non_blocking` is `true`).
    pub fn new_stream(&self, non_blocking: bool) -> Result<CudaStream> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let flags = if non_blocking { CU_STREAM_NON_BLOCKING } else { CU_STREAM_DEFAULT };
            let mut stream: CUstream = core::ptr::null_mut();
            // SAFETY: Context is current; `stream` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_stream_create)(&raw mut stream, flags) };
            check_cuda(rc, "cuStreamCreate")?;
            Ok(CudaStream::from_raw(stream, Arc::clone(&self.inner)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = non_blocking;
            Err(Error::NoDevice)
        }
    }

    /// Create a CUDA event (`CU_EVENT_DISABLE_TIMING` when `disable_timing` is `true`).
    pub fn new_event(&self, disable_timing: bool) -> Result<CudaEvent> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let flags = if disable_timing { CU_EVENT_DISABLE_TIMING } else { CU_EVENT_DEFAULT };
            let mut event: CUevent = core::ptr::null_mut();
            // SAFETY: Context is current; `event` is a valid out-pointer.
            let rc = unsafe { (self.inner.api.cu_event_create)(&raw mut event, flags) };
            check_cuda(rc, "cuEventCreate")?;
            Ok(CudaEvent::from_raw(event, Arc::clone(&self.inner)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = disable_timing;
            Err(Error::NoDevice)
        }
    }

    /// Create an empty CUDA graph (`cuGraphCreate`).
    pub fn new_graph(&self) -> Result<CudaGraph> {
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut graph: CUgraph = core::ptr::null_mut();
            // SAFETY: Context is current; `graph` is a valid out-pointer and flags must be 0.
            let rc = unsafe { (self.inner.api.cu_graph_create)(&raw mut graph, 0) };
            check_cuda(rc, "cuGraphCreate")?;
            Ok(CudaGraph::from_raw(graph, Arc::clone(&self.inner)))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Load a compiled PTX (NUL-terminated) or CUBIN module image via `cuModuleLoadDataEx`.
    pub fn load_module_bytes(&self, image: &[u8]) -> Result<CudaModule> {
        if image.is_empty() {
            return Err(Error::InvalidArgument("empty CUDA module image".into()));
        }
        #[cfg(target_os = "linux")]
        {
            self.inner.make_current()?;
            let mut module: CUmodule = core::ptr::null_mut();
            let mut err_buf = vec![0u8; 8192];
            let mut err_size = err_buf.len();
            let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
            let mut vals: [*mut c_void; 2] = [
                err_buf.as_mut_ptr().cast::<c_void>(),
                (&raw mut err_size).cast::<c_void>(),
            ];
            // SAFETY: Context is current; `image` is non-empty, `opts`/`vals` are matching 2-element
            // JIT option arrays, and `err_buf` is writable for `err_size` bytes.
            let rc = unsafe {
                (self.inner.api.cu_module_load_data_ex)(
                    &raw mut module,
                    image.as_ptr().cast::<c_void>(),
                    2,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            };
            if rc != CUDA_SUCCESS {
                let nul = err_buf.iter().position(|&b| b == 0).unwrap_or(err_size.min(err_buf.len()));
                let log = String::from_utf8_lossy(&err_buf[..nul]).trim().to_string();
                if !log.is_empty() {
                    return Err(Error::ShaderCompile { log });
                }
                check_cuda(rc, "cuModuleLoadDataEx")?;
            }
            Ok(CudaModule::from_inner(Arc::new(ModuleInner {
                module,
                device: Arc::clone(&self.inner),
            })))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::NoDevice)
        }
    }

    /// Load a PTX text string as a CUDA module (ensuring NUL termination).
    pub fn load_module_ptx(&self, ptx: &str) -> Result<CudaModule> {
        if ptx.as_bytes().contains(&0) {
            return Err(Error::InvalidArgument("PTX string contains interior NUL".into()));
        }
        let mut owned = Vec::with_capacity(ptx.len() + 1);
        owned.extend_from_slice(ptx.as_bytes());
        owned.push(0);
        self.load_module_bytes(&owned)
    }
}

#[cfg(target_os = "linux")]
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
