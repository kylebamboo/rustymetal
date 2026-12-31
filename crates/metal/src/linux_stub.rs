//! Host-backed Linux CPU/stub backend for `crates/metal`.
//!
//! Exposes the same safe API surface as the macOS Metal backend: `Device::system_default()`
//! returns a virtual `"cpu-stub"` device, `Buffer` wraps real bounds-checked host memory
//! (including `HostMem` with live allocation accounting), and GPU-execution entry points
//! fail closed with `Error::NoDevice`.

use crate::limits::assert_inline_bytes_len;
use crate::{
    CommandBufferStatus, CommandBufferTimes, Error, GpuFamily, HostMem, LanguageVersion, MTLSize,
    MathMode, Pod, ResourceOptions, Result, SpillFlags,
};
use core::marker::PhantomData;
use std::path::{Path, PathBuf};

/// Pass-through autorelease pool on Linux (no Objective-C runtime).
pub fn autorelease_pool<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Virtual Linux CPU stub device.
#[derive(Debug)]
pub struct Device;

/// Stub command queue (`command_buffer()` returns `Error::NoDevice`).
#[derive(Debug)]
pub struct CommandQueue;

#[derive(Debug)]
enum BufferBacking {
    Owned(Vec<u8>),
    Host(HostMem),
    SharedHost(std::sync::Arc<HostMem>),
}

/// Host-memory-backed buffer with bounds-checked [`Pod`] read/write access.
#[derive(Debug)]
pub struct Buffer {
    backing: BufferBacking,
    flags: std::sync::Arc<crate::BufferFlags>,
}

// SAFETY: `Buffer` uniquely owns its backing memory (`Vec<u8>` or `HostMem`), writes only
// through `&mut self`, and reads only copy `Pod` bytes out via `&self` without creating
// mutable aliases; matches the macOS `Buffer` thread-safety contract.
unsafe impl Sync for Buffer {}

/// Stub shader library (`function()` returns `Error::NoDevice`).
#[derive(Debug)]
pub struct Library;

/// Stub shader function handle.
#[derive(Debug)]
pub struct Function;

/// Stub compute pipeline handle.
#[derive(Debug)]
pub struct ComputePipeline;

/// Stub binary archive handle.
#[derive(Debug)]
pub struct BinaryArchive;

/// Stub command buffer. Not `Send`/`Sync` (matches macOS `CommandBuffer`).
#[derive(Debug)]
pub struct CommandBuffer(PhantomData<*mut ()>);

/// Stub compute command encoder. Not `Send`/`Sync` (matches macOS `ComputeEncoder`).
#[derive(Debug)]
pub struct ComputeEncoder(PhantomData<*mut ()>);

/// Stub compile options.
#[derive(Debug)]
pub struct CompileOptions;

/// Stub pipeline archive (`open()` returns `None`).
#[derive(Debug)]
pub struct PipelineArchive;

macro_rules! stub_drop {
    ($($t:ty),* $(,)?) => {
        $(impl Drop for $t { fn drop(&mut self) {} })*
    };
}
stub_drop!(
    Device,
    CommandQueue,
    Library,
    Function,
    ComputePipeline,
    BinaryArchive,
    CommandBuffer,
    ComputeEncoder,
    CompileOptions,
);

const MAX_STUB_BUFFER_LEN: usize = 1usize << 32;

impl Device {
    /// Context-free hardware metadata probe (`Unavailable` on CPU stub).
    pub fn probe_props(_ordinal: i32) -> crate::cuda::DeviceProbeProps {
        crate::cuda::DeviceProbeProps::Unavailable
    }

    pub fn system_default() -> Result<Device> {
        Ok(Device)
    }

    pub fn name(&self) -> String {
        "cpu-stub".to_string()
    }

    pub fn max_threads_per_threadgroup(&self) -> MTLSize {
        MTLSize::new(1024, 1024, 64)
    }

    pub fn max_buffer_length(&self) -> usize {
        MAX_STUB_BUFFER_LEN
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        crate::sys::physical_memory().map_or(MAX_STUB_BUFFER_LEN as u64, |m| (m / 4).saturating_mul(3))
    }

    pub fn current_allocated_size(&self) -> u64 {
        0
    }

    pub fn supports_family(&self, _family: GpuFamily) -> bool {
        false
    }

    pub fn new_command_queue(&self) -> Result<CommandQueue> {
        Ok(CommandQueue)
    }

    pub fn new_buffer(&self, len: usize, _options: ResourceOptions) -> Result<Buffer> {
        crate::check_capture_no_alloc()?;
        let max = self.max_buffer_length();
        if len > max {
            return Err(Error::InvalidArgument(format!(
                "buffer length {len} exceeds device max_buffer_length ({max})"
            )));
        }
        let alloc_len = len.max(1);
        let mut buf = Vec::new();
        buf.try_reserve_exact(alloc_len)
            .map_err(|_| Error::Allocation { bytes: alloc_len })?;
        buf.resize(alloc_len, 0u8);
        Ok(Buffer { backing: BufferBacking::Owned(buf), flags: std::sync::Arc::new(crate::BufferFlags::new()) })
    }

    pub fn new_buffer_with_data<T: Pod>(&self, data: &[T], options: ResourceOptions) -> Result<Buffer> {
        crate::check_capture_no_alloc()?;
        let bytes = core::mem::size_of_val(data);
        if bytes == 0 {
            return self.new_buffer(1, options);
        }
        let mut buf = self.new_buffer(bytes, options)?;
        buf.write(0, data)?;
        Ok(buf)
    }

    pub fn new_buffer_no_copy(&self, mem: HostMem) -> Result<Buffer> {
        crate::check_capture_no_alloc()?;
        let max = self.max_buffer_length();
        if mem.len() > max {
            return Err(Error::InvalidArgument(format!(
                "buffer length {} exceeds device max_buffer_length ({max})",
                mem.len()
            )));
        }
        Ok(Buffer { backing: BufferBacking::Host(mem), flags: std::sync::Arc::new(crate::BufferFlags::new()) })
    }

    pub fn new_buffer_no_copy_shared(&self, mem: std::sync::Arc<HostMem>) -> Result<Buffer> {
        crate::check_capture_no_alloc()?;
        if !mem.is_read_only() {
            return Err(Error::InvalidArgument(
                "new_buffer_no_copy_shared requires HostMem::protect_read_only()".into(),
            ));
        }
        let max = self.max_buffer_length();
        if mem.len() > max {
            return Err(Error::InvalidArgument(format!(
                "buffer length {} exceeds device max_buffer_length ({max})",
                mem.len()
            )));
        }
        Ok(Buffer { backing: BufferBacking::SharedHost(mem), flags: std::sync::Arc::new(crate::BufferFlags::new()) })
    }

    pub fn new_library_with_source(&self, _source: &str, _opts: &CompileOptions) -> Result<Library> {
        Ok(Library)
    }

    pub fn new_compute_pipeline(&self, _f: &Function) -> Result<ComputePipeline> {
        Err(Error::NoDevice)
    }

    pub fn new_binary_archive(&self, _existing_path: Option<&str>) -> Option<BinaryArchive> {
        None
    }

    pub fn new_compute_pipeline_with_archive(
        &self,
        _f: &Function,
        _archive: Option<&PipelineArchive>,
    ) -> Result<ComputePipeline> {
        Err(Error::NoDevice)
    }

    pub fn compute_pipeline_spill_flags(&self, _func: &Function) -> Result<SpillFlags> {
        Err(Error::NoDevice)
    }
}

impl Buffer {
    fn bytes(&self) -> &[u8] {
        match &self.backing {
            BufferBacking::Owned(v) => v.as_slice(),
            BufferBacking::Host(m) => m.as_slice::<u8>(),
            BufferBacking::SharedHost(m) => m.as_slice::<u8>(),
        }
    }

    fn is_read_only(&self) -> bool {
        match &self.backing {
            BufferBacking::Owned(_) => false,
            BufferBacking::Host(m) => m.read_only,
            BufferBacking::SharedHost(_) => true,
        }
    }

    fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        match &mut self.backing {
            BufferBacking::Owned(v) => Ok(v.as_mut_slice()),
            BufferBacking::Host(m) if m.read_only => Err(Error::Unsupported(
                "cannot write to shared read-only host buffer".into(),
            )),
            BufferBacking::Host(m) => Ok(m.as_mut_slice::<u8>()),
            BufferBacking::SharedHost(_) => Err(Error::Unsupported(
                "cannot write to shared read-only host buffer".into(),
            )),
        }
    }

    pub fn len(&self) -> usize {
        self.bytes().len()
    }

    pub fn gpu_address(&self) -> u64 {
        0
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_non_recyclable(&self) -> bool {
        self.flags.is_non_recyclable()
    }

    pub fn mark_non_recyclable(&self) {
        self.flags.mark_non_recyclable();
    }

    pub fn is_poisoned(&self) -> bool {
        self.flags.is_poisoned()
    }

    pub fn mark_poisoned(&self) {
        self.flags.mark_poisoned();
    }

    pub fn checked_gpu_address(&self) -> Result<u64> {
        self.flags.check_usable()?;
        Ok(self.gpu_address())
    }

    fn check(&self, byte_offset: usize, bytes: usize) -> Result<()> {
        let cap = self.len();
        match byte_offset.checked_add(bytes) {
            Some(end) if end <= cap => Ok(()),
            _ => Err(Error::OutOfBounds { offset: byte_offset, len: bytes, capacity: cap }),
        }
    }

    pub fn read<T: Pod>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        let bytes = core::mem::size_of_val(dst);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds {
            offset,
            len: bytes,
            capacity: self.len(),
        })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let src = &self.bytes()[off..off + bytes];
        // SAFETY: `[off, off + bytes)` is bounds-checked above; `T: Pod` permits any bit pattern;
        // `dst` is an exclusive Rust slice that cannot alias `self.backing`; byte copy needs no alignment.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), bytes);
        }
        Ok(())
    }

    pub fn to_vec<T: Pod + Default>(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); len];
        self.read(offset, &mut v)?;
        Ok(v)
    }

    pub fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        if self.is_read_only() {
            return Err(Error::Unsupported(
                "cannot write to shared read-only host buffer".into(),
            ));
        }
        let bytes = core::mem::size_of_val(src);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds {
            offset,
            len: bytes,
            capacity: self.len(),
        })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let dst = &mut self.bytes_mut()?[off..off + bytes];
        // SAFETY: `[off, off + bytes)` is bounds-checked above; `T: Pod` has no padding or
        // uninitialised bytes; `dst` is uniquely borrowed from `&mut self` and cannot alias `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.as_mut_ptr(), bytes);
        }
        Ok(())
    }

    pub fn read_exact_from_file_at(
        &mut self,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
    ) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        if self.is_read_only() {
            return Err(Error::Unsupported(
                "cannot write to shared read-only host buffer".into(),
            ));
        }
        self.check(dst_off, len)?;
        if len == 0 {
            return Ok(());
        }
        let dst = &mut self.bytes_mut()?[dst_off..dst_off + len];
        crate::sys::fs::read_exact_at(file, dst, file_off).map_err(|e| Error::Io(e.to_string()))?;
        Ok(())
    }
}

impl CommandQueue {
    pub fn command_buffer(&self) -> Result<CommandBuffer> {
        Err(Error::NoDevice)
    }
}

impl CommandBuffer {
    pub fn compute_encoder(&self) -> Result<ComputeEncoder> {
        Err(Error::NoDevice)
    }

    pub fn compute_encoder_concurrent(&self) -> Result<ComputeEncoder> {
        Err(Error::NoDevice)
    }

    pub fn commit(&self) {}

    pub fn wait_until_completed(&self) {}

    pub fn status(&self) -> CommandBufferStatus {
        CommandBufferStatus::Error
    }

    pub fn gpu_time(&self) -> f64 {
        0.0
    }

    pub fn timestamps(&self) -> CommandBufferTimes {
        CommandBufferTimes::default()
    }

    pub fn commit_and_wait(&self) -> Result<()> {
        Err(Error::NoDevice)
    }

    pub fn wait(&self) -> Result<()> {
        Err(Error::NoDevice)
    }
}

impl ComputeEncoder {
    pub fn set_pipeline(&self, _p: &ComputePipeline) {}

    pub fn set_buffer(&self, _index: usize, _buf: &Buffer, _offset: usize) {}

    pub fn use_resource(&self, _buf: &Buffer, _write: bool) {}

    pub fn set_bytes(&self, _index: usize, bytes: &[u8]) {
        assert_inline_bytes_len(bytes.len());
    }

    pub fn set_value<T: Pod>(&self, _index: usize, _value: T) {}

    pub fn set_threadgroup_memory_length(&self, _index: usize, _len: usize) {}

    pub fn dispatch_threadgroups(&self, _groups: MTLSize, _threads_per_group: MTLSize) {}

    pub fn dispatch_threadgroups_indirect(
        &self,
        indirect: &Buffer,
        indirect_offset: usize,
        _threads_per_group: MTLSize,
    ) {
        assert!(
            indirect_offset.is_multiple_of(4)
                && indirect_offset.checked_add(12).is_some_and(|end| end <= indirect.len()),
            "indirect dispatch offset {indirect_offset} out of bounds or unaligned for buffer len {}",
            indirect.len()
        );
    }

    pub fn memory_barrier_buffers(&self) {}

    pub fn dispatch_threads(&self, _threads: MTLSize, _threads_per_group: MTLSize) {}

    pub fn end_encoding(&self) {}
}

impl CompileOptions {
    pub fn bit_exact() -> Result<Self> {
        Ok(Self)
    }

    pub fn fast_t1() -> Result<Self> {
        Ok(Self)
    }

    pub fn metal4_t1() -> Result<Self> {
        Ok(Self)
    }

    pub fn new() -> Result<Self> {
        Ok(Self)
    }

    pub fn set_math_mode(&self, _m: MathMode) {}

    pub fn set_precise_fp_functions(&self, _precise: bool) {}

    pub fn set_language_version(&self, _v: LanguageVersion) {}
}

impl Library {
    pub fn function(&self, _name: &str) -> Result<Function> {
        Err(Error::NoDevice)
    }
}

impl Function {
    pub fn name(&self) -> String {
        String::new()
    }
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        0
    }

    pub fn static_threadgroup_memory_length(&self) -> usize {
        0
    }

    pub fn thread_execution_width(&self) -> usize {
        0
    }
}

impl BinaryArchive {
    pub fn serialize_to_path(&self, _path: &Path) -> bool {
        false
    }
}

impl PipelineArchive {
    pub fn open(_device: &Device, _base_path: PathBuf) -> Option<Self> {
        None
    }

    pub fn stats(&self) -> (usize, usize) {
        (0, 0)
    }

    pub fn dirty_count(&self) -> usize {
        0
    }

    pub fn flush(&self) {}

    pub fn flush_nonblocking(&self) {}
}
