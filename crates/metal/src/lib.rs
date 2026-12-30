//! Dependency-free RAII wrappers over the subset of Metal rustymetal needs.
//!
//! This crate is the only one in the workspace allowed to contain `unsafe` code. All raw
//! Objective-C interaction lives in the private [`objc`] module. The public API is safe
//! wrapper types only, with no raw object pointers.
//!
//! Ownership (Cocoa naming conventions):
//! - `new*`, `alloc`, `MTLCreate*` return +1 references, taken with `Id::from_owned`.
//! - Everything else (`commandBuffer`, `computeCommandEncoder`, ...) is autoreleased and
//!   retained with `Id::retain`, so lifetimes never depend on an enclosing pool.
//!
//! # Thread-safety audit (`Send`/`Sync` impls below)
//! Apple's Metal documentation describes `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`,
//! `MTLFunction`, `MTLComputePipelineState` and `MTLBuffer` objects as safe to use from
//! multiple threads: devices and queues are explicitly thread-safe, and libraries, functions
//! and pipeline states are immutable after creation. `MTLCommandBuffer` and
//! `MTLComputeCommandEncoder` are NOT thread-safe, so [`CommandBuffer`] and
//! [`ComputeEncoder`] are neither `Send` nor `Sync`. Buffer *contents* are plain memory:
//! [`Buffer::write`] takes `&mut self`, so two Rust threads cannot race on them.
//!
//! GPU timelines are invisible to the borrow checker. A buffer bound to a command buffer
//! that has been committed but has not completed can still be read or written by the GPU
//! while [`Buffer::read`] / [`Buffer::write`] run. That is not memory-unsafe: the accessors
//! copy bytes through raw pointers, never hold references into the buffer, and accept only
//! [`Pod`] types, for which every bit pattern is valid. But the values are unspecified (torn
//! reads, or the GPU seeing partly written input). Callers must `commit_and_wait` first;
//! the rustymetal runtime always does. Type-enforced fencing is an opt-in design note (docs/roadmap-history.md,
//! Phase 6, "Zero-copy CPU views").

// The FFI boundary: the one crate permitted to use `unsafe` (workspace lint opt-out).
// Every unsafe block carries a SAFETY comment (enforced by clippy::undocumented_unsafe_blocks).
#![allow(unsafe_code)]

#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))
)))]
compile_error!("the Linux CPU stub requires glibc on x86_64 or aarch64");

#[cfg(target_os = "macos")]
mod block;
#[cfg(target_os = "macos")]
mod clonefile;
mod dir_ops;
mod file_lock;
#[cfg(target_os = "macos")]
mod file_nocache;
#[cfg(target_os = "macos")]
pub mod host;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[path = "host_linux.rs"]
pub mod host;
mod neon;
#[cfg(target_os = "macos")]
mod objc;
mod posix_consts;
#[cfg(target_os = "macos")]
mod power_thermal;
#[cfg(target_os = "macos")]
pub mod sys;
#[cfg(feature = "test-alloc")]
#[doc(hidden)]
pub mod test_alloc;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[path = "sys_linux.rs"]
pub mod sys;

pub use file_lock::{FileLock, FileLockKind, nofile_limit};
pub use neon::xor_popcount;
#[cfg(target_os = "macos")]
pub use file_nocache::set_file_nocache;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use sys::set_file_nocache;

#[cfg(target_os = "macos")]
use objc::{Id, id};

#[cfg(target_os = "macos")]
pub use objc::autoreleasepool as autorelease_pool;

#[cfg(target_os = "macos")]
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> id;
}

/// Apple silicon GPU page size; no-copy buffers must be aligned to and sized in multiples of it.
pub const PAGE_SIZE: usize = 16 * 1024;

// ---------------------------------------------------------------------------------------
// Errors

/// MTLCommandBufferStatus.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CommandBufferStatus {
    NotEnqueued,
    Enqueued,
    Committed,
    Scheduled,
    Completed,
    Error,
    Unknown(usize),
}

/// A completed command buffer's timestamps ([`CommandBuffer::timestamps`]), in seconds on the
/// host clock of [`sys::host_time`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CommandBufferTimes {
    pub kernel_start: f64,
    pub kernel_end: f64,
    pub gpu_start: f64,
    pub gpu_end: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// No Metal device available.
    NoDevice,
    /// A Metal/Foundation constructor returned nil.
    ObjectCreation(&'static str),
    /// MSL compilation failed. `log` is the Metal compiler's diagnostic output.
    ShaderCompile { log: String },
    /// The compiled library has no function with this name.
    FunctionNotFound(String),
    /// Compute pipeline creation failed.
    PipelineCreation { function: String, message: String },
    /// A command buffer finished in a non-completed state.
    CommandBuffer { status: CommandBufferStatus, message: String },
    /// A buffer access outside `[0, len)` bytes.
    OutOfBounds { offset: usize, len: usize, capacity: usize },
    /// Host allocation failure.
    Allocation { bytes: usize },
    /// Valid request that the hardware/pipeline cannot satisfy.
    Unsupported(String),
    /// Caller error (shape mismatch, bad length, ...).
    InvalidArgument(String),
    /// A broken internal invariant (a bug in this workspace, never a caller error).
    Internal(String),
    /// Operating-system I/O failure (open, stat, mmap, read, write).
    Io(String),
    /// Malformed file contents (JSON, safetensors, tokenizer, model config).
    Format(String),
    /// Stopped on request (SIGINT / SIGTERM with `sys::install_interrupt_handler`).
    Interrupted,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NoDevice => write!(f, "no Metal device available"),
            Error::ObjectCreation(what) => write!(f, "Metal returned nil from {what}"),
            Error::ShaderCompile { log } => write!(f, "MSL compilation failed:\n{log}"),
            Error::FunctionNotFound(n) => write!(f, "kernel function `{n}` not found in library"),
            Error::PipelineCreation { function, message } => write!(f, "pipeline for `{function}` failed: {message}"),
            Error::CommandBuffer { status, message } => write!(f, "command buffer {status:?}: {message}"),
            Error::OutOfBounds { offset, len, capacity } => {
                write!(f, "buffer access [{offset}, {offset}+{len}) out of bounds (capacity {capacity} bytes)")
            }
            Error::Allocation { bytes } => write!(f, "host allocation of {bytes} bytes failed"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::Internal(m) => write!(f, "internal error: {m}"),
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Format(m) => write!(f, "malformed input: {m}"),
            Error::Interrupted => write!(f, "interrupted"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = core::result::Result<T, Error>;

/// Take a +1 reference or report which constructor returned nil.
///
/// # Safety
/// `p` must be nil or a valid object whose +1 reference is transferred to us.
#[cfg(target_os = "macos")]
unsafe fn owned(p: id, what: &'static str) -> Result<Id> {
    // SAFETY: forwarded caller contract.
    unsafe { Id::from_owned(p) }.ok_or(Error::ObjectCreation(what))
}

// ---------------------------------------------------------------------------------------
// Plain-old-data marker for safe host <-> buffer copies

mod sealed {
    pub trait Sealed {}
}

/// Types for which every bit pattern is a valid value and that have no padding, so bytes
/// can be copied in and out of GPU memory without `unsafe` at the call site.
/// Sealed: implemented only for primitive numeric types.
pub trait Pod: Copy + sealed::Sealed + 'static {}

macro_rules! pod {
    ($($t:ty),*) => { $(impl sealed::Sealed for $t {} impl Pod for $t {})* };
}
pod!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64, usize, isize);

// ---------------------------------------------------------------------------------------
// Shared platform-neutral Metal value types

/// `MTLGPUFamily` constants queried via `[MTLDevice supportsFamily:]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum GpuFamily {
    /// Apple7 (M1): 8x8 `half`/`float` `simdgroup_matrix`.
    Apple7 = 1007,
    /// Apple8 (M2): 8x8 `half`/`float` `simdgroup_matrix`.
    Apple8 = 1008,
    /// Apple9 (M3/M4): native 8x8 `bfloat` `simdgroup_matrix` + dynamic caching.
    Apple9 = 1009,
    /// Apple10 (M5+): next-generation matrix / tensor units.
    Apple10 = 1010,
    /// Metal 3 feature set.
    Metal3 = 5001,
    /// Metal 4 feature set (future tensor ops).
    Metal4 = 5002,
}

/// MTLSize.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self { width, height, depth }
    }
    pub const fn x(width: usize) -> Self {
        Self { width, height: 1, depth: 1 }
    }
}

/// MTLResourceOptions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResourceOptions(pub(crate) usize);

impl ResourceOptions {
    /// Shared storage, default CPU cache mode, default (tracked) hazard tracking.
    pub const SHARED: ResourceOptions = ResourceOptions(0);
}

/// MTLLanguageVersion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LanguageVersion(pub(crate) usize);

impl LanguageVersion {
    pub const V3_2: LanguageVersion = LanguageVersion((3 << 16) + 2);
    pub const V4_0: LanguageVersion = LanguageVersion(4 << 16);
}

/// MTLMathMode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum MathMode {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
}

/// How a compiled compute kernel uses its register file, decoded from the private
/// `MTLComputePipelineReflectionInternal` `usageFlags` bitfield.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SpillFlags {
    /// `usageFlags` bit 0 (`kernelRegisterSpill`).
    pub register_spill: bool,
    /// `usageFlags` bit 4 (`kernelThreadInvariantRegisterSpill`).
    pub thread_invariant_register_spill: bool,
}

impl SpillFlags {
    /// `kernelRegisterSpill` mask (bit 0).
    pub const REGISTER_SPILL_MASK: u64 = 1;
    /// `kernelThreadInvariantRegisterSpill` mask (bit 4).
    pub const THREAD_INVARIANT_REGISTER_SPILL_MASK: u64 = 1 << 4;

    /// Decode the raw `usageFlags` bitfield (`{?=b1b1b1b1b1b1b1b57}`, low bit first).
    pub fn from_usage_flags(usage_flags: u64) -> Self {
        Self {
            register_spill: usage_flags & Self::REGISTER_SPILL_MASK != 0,
            thread_invariant_register_spill: usage_flags & Self::THREAD_INVARIANT_REGISTER_SPILL_MASK != 0,
        }
    }
}

// ---------------------------------------------------------------------------------------
// Handles

#[cfg(target_os = "macos")]
macro_rules! handle {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Debug)]
        pub struct $name(Id);
        impl $name {
            pub(crate) fn as_ptr(&self) -> id {
                self.0.as_ptr()
            }
        }
    };
}

#[cfg(target_os = "macos")]
handle!(/// `id<MTLDevice>`
    Device);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLCommandQueue>`
    CommandQueue);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLBuffer>` (shared storage unless created otherwise).
    Buffer);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLLibrary>`
    Library);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLFunction>`
    Function);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLComputePipelineState>`
    ComputePipeline);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLBinaryArchive>`
    BinaryArchive);
#[cfg(target_os = "macos")]
handle!(/// `id<MTLCommandBuffer>`. Not `Send`/`Sync` (Metal: not thread-safe).
    CommandBuffer);
/// `id<MTLComputeCommandEncoder>`. Not `Send`/`Sync` (Metal: not thread-safe).
///
/// RAII: Metal aborts the process (`failed assertion 'Command encoder released without
/// endEncoding'`) if an encoder is released while still open, so `Drop` ends it if the
/// owner did not. `end_encoding` is idempotent.
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct ComputeEncoder {
    id: Id,
    ended: core::cell::Cell<bool>,
}

#[cfg(target_os = "macos")]
impl ComputeEncoder {
    pub(crate) fn as_ptr(&self) -> id {
        self.id.as_ptr()
    }
}

#[cfg(target_os = "macos")]
impl Drop for ComputeEncoder {
    fn drop(&mut self) {
        self.end_encoding();
    }
}
#[cfg(target_os = "macos")]
handle!(/// `MTLCompileOptions`
    CompileOptions);

// SAFETY: see the crate-level thread-safety audit. Each of these Metal object types is
// documented as usable from multiple threads; the wrappers expose no interior raw state.
#[cfg(target_os = "macos")]
unsafe impl Send for Device {}
// SAFETY: see crate-level audit (MTLDevice is thread-safe).
#[cfg(target_os = "macos")]
unsafe impl Sync for Device {}
// SAFETY: see crate-level audit (MTLCommandQueue is thread-safe).
#[cfg(target_os = "macos")]
unsafe impl Send for CommandQueue {}
// SAFETY: see crate-level audit (MTLCommandQueue is thread-safe).
#[cfg(target_os = "macos")]
unsafe impl Sync for CommandQueue {}
// SAFETY: see crate-level audit (MTLLibrary is immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Send for Library {}
// SAFETY: see crate-level audit (MTLLibrary is immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Sync for Library {}
// SAFETY: see crate-level audit (MTLFunction is immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Send for Function {}
// SAFETY: see crate-level audit (MTLFunction is immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Sync for Function {}
// SAFETY: see crate-level audit (pipeline states are immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Send for ComputePipeline {}
// SAFETY: see crate-level audit (pipeline states are immutable after creation).
#[cfg(target_os = "macos")]
unsafe impl Sync for ComputePipeline {}
// SAFETY: (Send audit) moving exclusive ownership of an MTLBinaryArchive across threads is safe;
// concurrent access is NOT `Sync` and is serialized by `PipelineArchive`'s `Mutex`.
#[cfg(target_os = "macos")]
unsafe impl Send for BinaryArchive {}
// SAFETY: see crate-level audit. The MTLBuffer object is thread-safe; its contents are only
// written through `&mut Buffer` (no Rust-vs-Rust races) and only ever copied through raw
// pointers as Pod bytes, so concurrent GPU access yields unspecified values, not UB.
#[cfg(target_os = "macos")]
unsafe impl Send for Buffer {}
// SAFETY: as above.
#[cfg(target_os = "macos")]
unsafe impl Sync for Buffer {}
// SAFETY: (Send audit) HostMem uniquely owns its allocation (no aliases exist), so moving
// it to another thread transfers exclusive ownership.
unsafe impl Send for HostMem {}
// SAFETY: (Sync audit) HostMem has no interior mutability: `&HostMem` only reads immutable Pod
// slices via `as_slice`, while mutation requires `&mut HostMem` (impossible once shared in `Arc`).
unsafe impl Sync for HostMem {}
// SAFETY: (Send/Sync audit) ReadOnlyMap owns a hardware `PROT_READ` `MAP_PRIVATE` mapping that is
// never writable by CPU or bound to GPU, so moving or sharing read-only views across threads is race-free.
unsafe impl Send for ReadOnlyMap {}
// SAFETY: as above (`PROT_READ` immutable mapping).
unsafe impl Sync for ReadOnlyMap {}

mod buffer;
#[cfg(target_os = "macos")]
mod command;
#[cfg(target_os = "macos")]
mod compile;
#[cfg(target_os = "macos")]
mod device;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod linux_stub;

pub use buffer::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE, HostMem, ReadOnlyMap};
#[cfg(target_os = "macos")]
pub use device::PipelineArchive;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use linux_stub::*;

/// The tests' temp-file guard (shared with the other crates' tests).
#[cfg(test)]
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::Ordering;

    /// Tests that create HostMem (and so move the global HOSTMEM_LIVE) take this lock.
    static HOSTMEM_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(target_os = "macos")]
    #[test]
    fn file_mapping_and_reading() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "map.bin");
        let data: Vec<u8> = (0..PAGE_SIZE + 5).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let mut f = std::fs::File::open(&p).unwrap();
        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        let (m, len) = HostMem::map_file(&f).unwrap();
        assert_eq!((len, m.len()), (data.len(), 2 * PAGE_SIZE));
        assert_eq!(&m.as_slice::<u8>()[..len], &data[..]);
        assert!(m.as_slice::<u8>()[len..].iter().all(|&b| b == 0), "padding reads as zero");
        let (r, len2) = HostMem::read_file(&mut f, 3).unwrap();
        assert_eq!(len2, data.len());
        assert_eq!(&r.as_slice::<u8>()[3..3 + len2], &data[..]);
        assert_eq!(&r.as_slice::<u8>()[..3], &[0, 0, 0]);
        // a mapping handed to Metal is unmapped by the deallocator block
        let dev = Device::system_default().unwrap();
        let buf = dev.new_buffer_no_copy(m).unwrap();
        assert_eq!(buf.to_vec::<u8>(PAGE_SIZE, 5).unwrap(), &data[PAGE_SIZE..]);
        drop((buf, r));
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);
        assert!(HostMem::map_file(&std::fs::File::create(&p).unwrap()).is_err(), "empty file");
    }

    /// A page-aligned file window is that range's own bytes, and only a page-aligned offset
    /// inside the file's last page is accepted. Metal can wrap the window (no-copy).
    #[cfg(target_os = "macos")]
    #[test]
    fn map_file_range_is_a_page_aligned_window() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "range.bin");
        let mut data = vec![0u8; 3 * PAGE_SIZE];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i / PAGE_SIZE) as u8 + 1;
        }
        std::fs::write(&p, &data).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let mid = HostMem::map_file_range(&f, PAGE_SIZE as u64, PAGE_SIZE).unwrap();
        assert_eq!(mid.len(), PAGE_SIZE);
        assert_eq!(mid.as_slice::<u8>(), &data[PAGE_SIZE..2 * PAGE_SIZE]);
        assert!(HostMem::map_file_range(&f, 0, 0).is_err(), "empty range");
        assert!(HostMem::map_file_range(&f, 1, PAGE_SIZE).is_err(), "unaligned offset");
        assert!(HostMem::map_file_range(&f, (3 * PAGE_SIZE) as u64, PAGE_SIZE).is_err(), "past the file");
        let dev = Device::system_default().unwrap();
        let buf = dev.new_buffer_no_copy(mid).unwrap();
        assert_eq!(buf.to_vec::<u8>(0, PAGE_SIZE).unwrap(), data[PAGE_SIZE..2 * PAGE_SIZE]);
        drop(buf);
    }

    /// Review item: `HostMem::zeroed` came from the global allocator, whose free cache kept
    /// freed large blocks dirty (about 0.8 GB of a GGUF load's freed weight buffers stayed in
    /// the footprint, owned by no live allocation). It must be anonymous memory that malloc
    /// does not own, so freeing it (directly or through Metal's deallocator) unmaps it.
    #[cfg(target_os = "macos")]
    #[test]
    fn zeroed_host_memory_is_not_malloc_owned() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        unsafe extern "C" {
            fn malloc_size(ptr: *const core::ffi::c_void) -> usize;
        }
        for bytes in [1, PAGE_SIZE + 1, 64 << 20] {
            let mut m = HostMem::zeroed(bytes).unwrap();
            assert!(m.as_slice::<u8>().iter().all(|&b| b == 0), "zero-filled");
            let last = m.len() - 1;
            m.as_mut_slice::<u8>()[last] = 7;
            // SAFETY: `malloc_size` accepts any pointer and returns 0 for one malloc does not own.
            let owned = unsafe { malloc_size(m.as_slice::<u8>().as_ptr().cast()) };
            assert_eq!(owned, 0, "{bytes} B: HostMem::zeroed memory is owned by malloc");
            let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
            if bytes > 1 {
                let dev = Device::system_default().unwrap();
                let buf = dev.new_buffer_no_copy(m).unwrap();
                assert_eq!(buf.to_vec::<u8>(buf.len() - 1, 1).unwrap(), [7]);
                drop(buf); // unmapped by the deallocator block
            } else {
                drop(m);
            }
            assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live - 1, "released");
        }
    }

    /// Review fix: on a VM page smaller than PAGE_SIZE (4 KiB: Intel Mac, Rosetta) the kernel's
    /// anonymous mapping is only page-aligned, and `zeroed` returned Unsupported about 3 times in
    /// 4 (breaking `read_file` and GGUF repacking there). That path over-maps and trims instead:
    /// forced here at 4x and 1x PAGE_SIZE, it must give aligned, zeroed, writable memory that
    /// Metal can wrap and that is released (by the deallocator, and by a plain drop).
    #[test]
    fn over_mapped_host_memory_is_aligned_zeroed_and_releasable() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::system_default().unwrap();
        for (bytes, align) in [(1, 4 * PAGE_SIZE), (3 * PAGE_SIZE + 5, 4 * PAGE_SIZE), (8 << 20, 4 * PAGE_SIZE), (PAGE_SIZE, PAGE_SIZE)] {
            for to_metal in [false, true] {
                let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
                let mut m = HostMem::zeroed_over_mapped(bytes, align).unwrap();
                let start = m.as_slice::<u8>().as_ptr() as usize;
                assert_eq!(start % align, 0, "{bytes} B at {align}: start {start:#x} not aligned");
                assert_eq!(m.len(), bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE);
                assert!(m.as_slice::<u8>().iter().all(|&b| b == 0), "zero-filled");
                let last = m.len() - 1;
                m.as_mut_slice::<u8>()[0] = 3;
                m.as_mut_slice::<u8>()[last] = 7;
                if to_metal {
                    let buf = dev.new_buffer_no_copy(m).unwrap();
                    assert_eq!(buf.to_vec::<u8>(last, 1).unwrap(), [7]);
                    drop(buf);
                } else {
                    drop(m);
                }
                assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live, "released");
            }
        }
    }

    /// Permanent regression guard: dropping an open encoder must not abort the process
    /// (Metal asserts in -[_MTLCommandEncoder dealloc] without endEncoding).
    #[cfg(target_os = "macos")]
    #[test]
    fn dropping_an_open_encoder_is_safe_and_end_is_idempotent() {
        let dev = Device::system_default().unwrap();
        let q = dev.new_command_queue().unwrap();
        {
            let cb = q.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            drop(enc); // never ended explicitly
        }
        let cb = q.command_buffer().unwrap();
        let enc = cb.compute_encoder().unwrap();
        enc.end_encoding();
        enc.end_encoding(); // no-op
        drop(enc);
        cb.commit_and_wait().unwrap();
    }

    #[test]
    fn hostmem_read_file_preserves_exact_bytes_and_shift_padding() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let p = crate::tmp_path::TmpPath::new("rustymetal-metal", "readfile.bin");
        let data: Vec<u8> = (0..PAGE_SIZE + 17).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let mut f = std::fs::File::open(&p).unwrap();
        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        let (r, len) = HostMem::read_file(&mut f, 5).unwrap();
        assert_eq!(len, data.len());
        assert_eq!(&r.as_slice::<u8>()[..5], &[0, 0, 0, 0, 0]);
        assert_eq!(&r.as_slice::<u8>()[5..5 + len], &data[..]);
        drop(r);
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn linux_cpu_stub_device_buffer_and_no_device_contract() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::system_default().unwrap();
        assert_eq!(dev.name(), "cpu-stub");
        assert_eq!(dev.max_buffer_length(), 1usize << 32);
        assert!(!dev.supports_family(GpuFamily::Apple7));
        assert!(dev.new_binary_archive(None).is_none());
        assert!(PipelineArchive::open(&dev, std::path::PathBuf::from("/tmp/none.metallib")).is_none());

        let mut buf = dev.new_buffer_with_data(&[1u32, 2, 3, 4], ResourceOptions::SHARED).unwrap();
        assert_eq!(buf.gpu_address(), 0);
        assert_eq!(buf.to_vec::<u32>(0, 4).unwrap(), vec![1, 2, 3, 4]);
        buf.write(1, &[99u32]).unwrap();
        assert_eq!(buf.to_vec::<u32>(0, 4).unwrap(), vec![1, 99, 3, 4]);
        assert!(matches!(buf.to_vec::<u32>(0, 5), Err(Error::OutOfBounds { .. })));

        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        let hm = HostMem::zeroed(PAGE_SIZE).unwrap();
        let ncb = dev.new_buffer_no_copy(hm).unwrap();
        assert_eq!(ncb.len(), PAGE_SIZE);
        drop(ncb);
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);

        let q = dev.new_command_queue().unwrap();
        let cb_err = q.command_buffer().unwrap_err();
        assert_eq!(cb_err, Error::NoDevice);
        assert_eq!(cb_err.to_string(), "no Metal device available");

        let lib = dev.new_library_with_source("", &CompileOptions::bit_exact().unwrap()).unwrap();
        let fn_err = lib.function("k").unwrap_err();
        assert_eq!(fn_err, Error::NoDevice);
        assert_eq!(fn_err.to_string(), "no Metal device available");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shared_hostmem_no_copy_drop_order_and_prot_read_probe() {
        let _serial = HOSTMEM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::system_default().unwrap();
        let live0 = HOSTMEM_LIVE.load(Ordering::SeqCst);

        // Order A: drop Arc holder before Metal Buffer.
        let mut m1 = HostMem::zeroed(PAGE_SIZE).unwrap();
        m1.as_mut_slice::<u8>()[0] = 0x5A;
        m1.as_mut_slice::<u8>()[PAGE_SIZE - 1] = 0xC3;
        let arc1 = std::sync::Arc::new(m1);
        let buf1 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc1)).unwrap();
        assert_eq!(std::sync::Arc::strong_count(&arc1), 2);
        drop(arc1);
        assert_eq!(buf1.to_vec::<u8>(0, 1).unwrap(), [0x5A]);
        assert_eq!(buf1.to_vec::<u8>(PAGE_SIZE - 1, 1).unwrap(), [0xC3]);
        drop(buf1);
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);

        // Order B: drop Metal Buffer before Arc holder.
        let mut m2 = HostMem::zeroed(PAGE_SIZE).unwrap();
        m2.as_mut_slice::<u8>()[17] = 0x7E;
        let arc2 = std::sync::Arc::new(m2);
        let buf2 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc2)).unwrap();
        drop(buf2);
        assert_eq!(std::sync::Arc::strong_count(&arc2), 1);
        assert_eq!(arc2.as_slice::<u8>()[17], 0x7E);
        drop(arc2);
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);

        // Hardware-enforced PROT_READ HostMem is accepted by Metal newBufferWithBytesNoCopy
        // and readable by GPU compute kernels.
        let mut m3 = HostMem::zeroed(PAGE_SIZE).unwrap();
        m3.as_mut_slice::<u32>()[0] = 0x1234_5678;
        m3.protect_read_only().unwrap();
        let arc3 = std::sync::Arc::new(m3);
        let buf3 = dev.new_buffer_no_copy_shared(std::sync::Arc::clone(&arc3)).unwrap();
        assert_eq!(buf3.len(), PAGE_SIZE);
        let lib = dev
            .new_library_with_source(
                "kernel void copy1(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]], uint tid [[thread_position_in_grid]]) { if (tid == 0) b[0] = a[0] + 1u; }",
                &CompileOptions::bit_exact().unwrap(),
            )
            .unwrap();
        let f = lib.function("copy1").unwrap();
        let ps = dev.new_compute_pipeline(&f).unwrap();
        let out = dev.new_buffer(4, ResourceOptions::SHARED).unwrap();
        let q = dev.new_command_queue().unwrap();
        let cb = q.command_buffer().unwrap();
        let enc = cb.compute_encoder().unwrap();
        enc.set_pipeline(&ps);
        enc.set_buffer(0, &buf3, 0);
        enc.set_buffer(1, &out, 0);
        enc.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
        enc.end_encoding();
        cb.commit_and_wait().unwrap();
        assert_eq!(out.to_vec::<u32>(0, 1).unwrap(), [0x1234_5679]);
        drop(buf3);
        drop(arc3);
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live0);
    }

    #[test]
    fn spill_flags_decode_bit_0_and_bit_4() {
        let none = SpillFlags::from_usage_flags(0);
        assert!(!none.register_spill && !none.thread_invariant_register_spill);
        let rs = SpillFlags::from_usage_flags(1);
        assert!(rs.register_spill && !rs.thread_invariant_register_spill);
        let tis = SpillFlags::from_usage_flags(1 << 4);
        assert!(!tis.register_spill && tis.thread_invariant_register_spill);
        let both = SpillFlags::from_usage_flags(1 | (1 << 4));
        assert!(both.register_spill && both.thread_invariant_register_spill);
    }

    #[test]
    fn spill_flags_ignore_non_spill_bits() {
        for bit in [1u32, 2, 3, 5, 6, 7, 8, 16, 32, 63] {
            let f = SpillFlags::from_usage_flags(1u64 << bit);
            assert!(!f.register_spill, "bit {bit} must not set register_spill");
            assert!(
                !f.thread_invariant_register_spill,
                "bit {bit} must not set thread_invariant_register_spill"
            );
        }
        let all = SpillFlags::from_usage_flags(u64::MAX);
        assert!(all.register_spill && all.thread_invariant_register_spill);
    }
}
