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
    all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")),
    all(target_os = "windows", target_arch = "x86_64", target_env = "msvc")
)))]
compile_error!("supported targets: macOS, glibc Linux (x86_64/aarch64), and Windows x86_64-msvc");

#[cfg(target_os = "macos")]
mod block;
mod checkpoint_dir;
#[cfg(target_os = "macos")]
mod clonefile;
pub mod cuda;
#[doc(hidden)]
pub mod diag_hook;
#[cfg(unix)]
mod dir_ops;
#[cfg(unix)]
mod file_lock;
#[cfg(target_os = "macos")]
mod file_nocache;
#[doc(hidden)]
pub mod fs_ops;
#[doc(hidden)]
pub mod host_scatter;
#[cfg(target_os = "macos")]
pub mod host;
#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[path = "host_linux.rs"]
pub mod host;
#[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
#[path = "host_windows.rs"]
pub mod host;
#[cfg(target_os = "macos")]
mod iokit_probe;
pub mod limits;
mod neon;
#[cfg(target_os = "macos")]
mod objc;
#[cfg(unix)]
mod posix_consts;
mod sys_process;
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
#[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
#[path = "sys_windows.rs"]
pub mod sys;
#[cfg(any(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"), test))]
mod win32_abi;
#[cfg(any(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"), test))]
mod win32_dir_abi;

pub use cuda::CudaArchCaps;
pub use neon::xor_popcount;
pub use sys::{FileLock, FileLockKind, nofile_limit};
#[cfg(target_os = "macos")]
pub use file_nocache::{set_file_nocache, set_file_rdahead};
#[cfg(not(target_os = "macos"))]
pub use sys::{set_file_nocache, set_file_rdahead};
#[cfg(target_os = "macos")]
pub use sys::raise_nofile_soft_limit;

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
    /// Admission refused because the required resources are unavailable.
    ResourceExhausted(String),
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
            Error::ResourceExhausted(m) => write!(f, "resource exhausted: {m}"),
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

/// Safely copy `src` (`T: Pod`) into `dst` as native-endian bytes.
pub fn copy_pod_to_bytes<T: Pod>(src: &[T], dst: &mut [u8]) -> Result<()> {
    let bytes = core::mem::size_of_val(src);
    if bytes > dst.len() {
        return Err(Error::OutOfBounds { offset: 0, len: bytes, capacity: dst.len() });
    }
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: `T: Pod` has no padding and permits reading any bit pattern as bytes;
    // `bytes <= dst.len()`, and `&[T]` and `&mut [u8]` are non-overlapping.
    unsafe {
        core::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.as_mut_ptr(), bytes);
    }
    Ok(())
}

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
/// `id<MTLBuffer>` (shared storage unless created otherwise).
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct Buffer {
    pub(crate) id: Id,
    pub(crate) read_only: bool,
    pub(crate) flags: std::sync::Arc<cuda::BufferFlags>,
}

#[cfg(target_os = "macos")]
impl Buffer {
    pub(crate) fn as_ptr(&self) -> id {
        self.id.as_ptr()
    }
}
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
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
mod linux_stub;

pub use buffer::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE, HostMem, ReadOnlyMap};
pub use cuda::{
    BufferFlags, CaptureNoAllocGuard, capture_no_alloc_active, check_capture_no_alloc,
    enter_capture_no_alloc,
};
#[cfg(target_os = "macos")]
pub use device::PipelineArchive;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
pub use linux_stub::*;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use cuda::{
    BinaryArchive, Buffer, CommandBuffer, CommandQueue, CompileOptions, ComputeEncoder,
    ComputePipeline, Device, Function, Library, PipelineArchive, autorelease_pool,
};

/// The tests' temp-file guard (shared with the other crates' tests).
#[cfg(test)]
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
