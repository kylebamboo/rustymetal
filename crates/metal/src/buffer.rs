//! `impl Buffer` (bounds-checked Pod copies) and `HostMem`, the page-aligned host memory
//! behind zero-copy buffers.

#[cfg(target_os = "macos")]
use core::ffi::c_void;
use core::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
#[cfg(target_os = "macos")]
use crate::Buffer;
use crate::{Error, Pod, Result, PAGE_SIZE, sys};
#[cfg(target_os = "macos")]
use crate::objc::{NSUInteger, msg};

#[cfg(target_os = "macos")]
impl Buffer {
    fn contents(&self) -> *mut u8 {
        // SAFETY: live MTLBuffer; `contents` returns the CPU address of shared storage
        // (valid for `len()` bytes while the buffer lives).
        unsafe { msg!(*mut c_void; self.as_ptr(), "contents") as *mut u8 }
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        // SAFETY: live MTLBuffer; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "length") }
    }

    /// 64-bit GPU virtual address of this buffer (`-[MTLBuffer gpuAddress]`, Apple Silicon Metal 3).
    /// Shaders dereferencing this address must also register the buffer via
    /// [`crate::ComputeEncoder::use_resource`] so Metal guarantees residency and hazard tracking.
    pub fn gpu_address(&self) -> u64 {
        // SAFETY: live MTLBuffer; property returns uint64_t.
        unsafe { msg!(u64; self.as_ptr(), "gpuAddress") }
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

    /// Copy `dst.len()` elements starting at element `offset` out of the buffer.
    /// Values written by GPU work that has not completed are unspecified (never UB:
    /// see the crate-level thread-safety notes).
    pub fn read<T: Pod>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        let bytes = core::mem::size_of_val(dst);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds { offset, len: bytes, capacity: self.len() })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: [off, off+bytes) is within the buffer (checked). `T: Pod` means any bytes
        // form a valid `T`. `dst` is an exclusive Rust slice that cannot overlap Metal's
        // allocation. A byte copy imposes no alignment requirement on the source.
        unsafe { core::ptr::copy_nonoverlapping(self.contents().add(off), dst.as_mut_ptr() as *mut u8, bytes) };
        Ok(())
    }

    /// Read `len` elements starting at element `offset` into a new Vec.
    pub fn to_vec<T: Pod + Default>(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); len];
        self.read(offset, &mut v)?;
        Ok(v)
    }

    /// Interior-safe byte write into a shared staging buffer (e.g. `DecodeArena::d_scb`)
    /// serialized by the caller outside active GPU reads.
    pub fn write_staged_bytes(&self, dst_byte_offset: usize, src: &[u8]) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        self.check(dst_byte_offset, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `[dst_byte_offset, dst_byte_offset + src.len())` is within `self.len()`,
        // `self.contents()` is `StorageModeShared` writable Metal memory (never exposed as a Rust
        // slice), and `src` cannot overlap Metal's allocation.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.contents().add(dst_byte_offset),
                src.len(),
            );
        }
        Ok(())
    }

    /// Copy `src` into the buffer at element `offset`. `&mut self` excludes concurrent Rust
    /// (see the crate-level thread-safety notes).
    pub fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        let bytes = core::mem::size_of_val(src);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds { offset, len: bytes, capacity: self.len() })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: range checked as in `read`; `src` cannot overlap Metal's allocation.
        unsafe { core::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, self.contents().add(off), bytes) };
        Ok(())
    }

    /// Read exactly `len` bytes from `file` starting at `file_off` directly into this buffer at
    /// byte offset `dst_off` via positional `pread` (`FileExt::read_at`), without modifying the
    /// file descriptor's seek cursor and without an intermediate host bounce buffer.
    ///
    /// `&mut self` prevents concurrent Rust access to this buffer; callers must still await any
    /// in-flight GPU command buffers referencing it before calling.
    pub fn read_exact_from_file_at(
        &mut self,
        dst_off: usize,
        file: &std::fs::File,
        file_off: u64,
        len: usize,
    ) -> Result<()> {
        crate::check_capture_no_alloc()?;
        self.flags.check_usable()?;
        if self.read_only {
            return Err(Error::Unsupported("cannot write to shared read-only host buffer".into()));
        }
        self.check(dst_off, len)?;
        if len == 0 {
            return Ok(());
        }
        let base = self.contents();
        if base.is_null() {
            return Err(Error::Internal("MTLBuffer contents pointer is null".into()));
        }
        // SAFETY: `[dst_off, dst_off + len)` is within `[0, self.len())` (verified by `check`
        // above) and `len > 0`; `base` is a non-null `StorageModeShared` Metal allocation valid
        // for `self.len()` writable bytes while `self` lives; `u8` has alignment 1 and accepts
        // any bit pattern; `&mut self` guarantees exclusive Rust access with no aliasing slices.
        // Callers must await in-flight GPU work referencing this buffer before mutating it.
        let dst = unsafe { core::slice::from_raw_parts_mut(base.add(dst_off), len) };
        sys::fs::read_exact_at(file, dst, file_off).map_err(|e| Error::Io(e.to_string()))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Host memory for zero-copy buffers

/// Number of live [`HostMem`] allocations (including ones owned by no-copy buffers).
pub static HOSTMEM_LIVE: AtomicIsize = AtomicIsize::new(0);

/// Number of live file mappings ([`HostMem::map_file`], [`HostMem::map_file_range`]), a subset of [`HOSTMEM_LIVE`]. A mapping
/// owned by a no-copy buffer is released by Metal's deallocator, which may run on another thread
/// after the last GPU use, so a test checking release must wait for this to drop.
pub static HOSTMEM_MAPPED_LIVE: AtomicIsize = AtomicIsize::new(0);

/// Page-aligned host memory that can be handed to [`crate::Device::new_buffer_no_copy`]: either
/// zero-initialised anonymous memory or a private (copy-on-write) file mapping.
/// Invariant: `ptr` is PAGE_SIZE-aligned, `len` is a non-zero multiple of PAGE_SIZE, every
/// byte is initialised, and the memory is uniquely owned (released per `kind`).
#[derive(Debug)]
pub struct HostMem {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
    pub(super) kind: MemKind,
    pub(super) read_only: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// Anonymous `mmap(MAP_PRIVATE | MAP_ANON)`; released with `munmap(ptr, len)`. Not the
    /// global allocator: the system malloc keeps freed large blocks in a cache (dirty pages
    /// of the process's footprint), which held about 0.8 GB of a GGUF load's freed weights.
    Anon,
    /// `mmap(MAP_PRIVATE)`; released with `munmap(ptr, len)`.
    Mapped,
}

/// Validate a runtime VM page size returned by [`sys::vm_page_size`].
fn validated_vm_page_size(page_size: Option<usize>) -> Result<usize> {
    match page_size {
        Some(p) if p.is_power_of_two() && p >= 4096 => Ok(p),
        other => Err(Error::Unsupported(format!("unsupported VM page size {other:?}"))),
    }
}

/// Validate and page-round `[offset, offset + bytes)` against `file_len`, `page_size`, and
/// `alloc_granularity` (`64 KiB` on Windows `MapViewOfFile`, equal to `page_size` on Unix).
///
/// Returns `(page, offset, hostmem_len, view_len)` where:
/// - `offset` is a multiple of `alloc_granularity` and `< file_len`,
/// - `hostmem_len` is `bytes` rounded up to `page` (never up to `alloc_granularity`) and
///   satisfies `offset + hostmem_len <= file_len.div_ceil(page) * page`,
/// - `view_len` is `hostmem_len.min(file_len - offset)` so `MapViewOfFile` never requests past EOF.
fn plan_file_map_range_with_granularity(
    file_len: usize,
    offset: u64,
    bytes: usize,
    page_size: Option<usize>,
    alloc_granularity: Option<usize>,
    require_metal_page: bool,
) -> Result<(usize, usize, usize, usize)> {
    if bytes == 0 {
        return Err(Error::InvalidArgument("cannot map an empty range".into()));
    }
    let page = validated_vm_page_size(page_size)?;
    let gran = validated_vm_page_size(alloc_granularity)?;
    if gran < page {
        return Err(Error::Unsupported(format!(
            "VM allocation granularity {gran} < page size {page}"
        )));
    }
    if require_metal_page && page != PAGE_SIZE {
        return Err(Error::Unsupported(format!("VM page size {:?} != {PAGE_SIZE}", Some(page))));
    }
    let offset = usize::try_from(offset)
        .map_err(|_| Error::Unsupported("map offset does not fit the address space".into()))?;
    if !offset.is_multiple_of(gran) {
        return Err(Error::InvalidArgument(format!("map offset {offset} is not a multiple of {gran}")));
    }
    let file_pages = file_len
        .div_ceil(page)
        .checked_mul(page)
        .ok_or(Error::Allocation { bytes: file_len })?;
    let len = bytes.div_ceil(page).checked_mul(page).ok_or(Error::Allocation { bytes })?;
    let end = offset.checked_add(len).ok_or(Error::Allocation { bytes: len })?;
    if offset >= file_len || end > file_pages {
        return Err(Error::InvalidArgument(format!(
            "map range [{offset}, {end}) extends past the file ({file_pages} page-rounded bytes)"
        )));
    }
    let view_len = len.min(file_len - offset);
    Ok((page, offset, len, view_len))
}

#[cfg(test)]
fn plan_file_map_range(
    file_len: usize,
    offset: u64,
    bytes: usize,
    page_size: Option<usize>,
    require_metal_page: bool,
) -> Result<(usize, usize, usize)> {
    let (page, off, len, _view_len) =
        plan_file_map_range_with_granularity(file_len, offset, bytes, page_size, page_size, require_metal_page)?;
    Ok((page, off, len))
}

impl HostMem {
    /// Allocate at least `bytes` (rounded up to [`PAGE_SIZE`]), zero-initialised.
    /// The memory is anonymous and zero-filled by the kernel, PAGE_SIZE-aligned on any VM page
    /// size (over-mapped and trimmed when the page is smaller, e.g. 4 KiB).
    pub fn zeroed(bytes: usize) -> Result<Self> {
        Self::zeroed_with(bytes, |len| sys::map_anon_aligned(len, PAGE_SIZE))
    }

    /// [`HostMem::zeroed`] through the over-map-and-trim path that small VM pages take, at
    /// alignment `align` (tests: on 16 KiB pages a 64 KiB `align` exercises the trimming).
    #[cfg(all(test, unix))]
    pub(crate) fn zeroed_over_mapped(bytes: usize, align: usize) -> Result<Self> {
        Self::zeroed_with(bytes, |len| sys::map_anon_over(len, align))
    }

    fn zeroed_with(bytes: usize, map: impl FnOnce(usize) -> Option<*mut u8>) -> Result<Self> {
        let len = bytes.max(1).div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE).ok_or(Error::Allocation { bytes })?;
        if len > isize::MAX as usize / 2 {
            return Err(Error::Allocation { bytes: len });
        }
        let ptr = map(len).ok_or(Error::Allocation { bytes: len })?;
        if !(ptr as usize).is_multiple_of(PAGE_SIZE) {
            sys::unmap_anon(ptr, len);
            return Err(Error::Internal(format!("anonymous mapping at {ptr:p} is not {PAGE_SIZE}-aligned")));
        }
        HOSTMEM_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(HostMem { ptr, len, kind: MemKind::Anon, read_only: false })
    }

    /// Map a whole file privately (copy-on-write: writes never reach the file), padded to a
    /// multiple of [`PAGE_SIZE`]; the padding reads as zero.
    ///
    /// The file must not be modified or truncated while mapped: pages not yet copied are
    /// read from the file, so another writer could change them, and truncation makes
    /// access raise SIGBUS. (The same contract as every mmap-based loader; this
    /// workspace's own writers replace files by rename, which leaves mappings intact.) Returns the mapping and the
    /// file's length in bytes. Errors if the file is empty, or if the VM page size is not
    /// PAGE_SIZE (the padding would then reach past the file's last page).
    pub fn map_file(file: &std::fs::File) -> Result<(Self, usize)> {
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        if file_len == 0 {
            return Err(Error::InvalidArgument("cannot map an empty file".into()));
        }
        Ok((Self::map_file_range(file, 0, file_len)?, file_len))
    }

    /// Map `[offset, offset + bytes)` of `file` privately (copy-on-write), as one page-aligned
    /// window. On macOS, strictly enforces the `16 KiB` [`PAGE_SIZE`] Metal no-copy contract;
    /// on Linux, aligns to runtime [`sys::vm_page_size`] (`4 KiB` / `16 KiB` / `64 KiB`).
    /// `offset` must be a multiple of that page size and `bytes` rounded up to that page size
    /// must lie inside the file's last page. The same lifetime contract as [`HostMem::map_file`].
    pub fn map_file_range(file: &std::fs::File, offset: u64, bytes: usize) -> Result<Self> {
        Self::map_file_range_with_page(
            file,
            offset,
            bytes,
            sys::vm_page_size(),
            sys::vm_alloc_granularity(),
            cfg!(target_os = "macos"),
        )
    }

    fn map_file_range_with_page(
        file: &std::fs::File,
        offset: u64,
        bytes: usize,
        page_size: Option<usize>,
        alloc_granularity: Option<usize>,
        require_metal_page: bool,
    ) -> Result<Self> {
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len)
            .map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        let (page, offset, len, view_len) = plan_file_map_range_with_granularity(
            file_len,
            offset,
            bytes,
            page_size,
            alloc_granularity,
            require_metal_page,
        )?;
        let off = i64::try_from(offset).map_err(|_| Error::Unsupported("map offset does not fit in off_t".into()))?;
        let map_req = if cfg!(windows) { view_len } else { len };
        let ptr = sys::map_private(file, map_req, off)?;
        if !(ptr as usize).is_multiple_of(page) {
            sys::unmap_file(ptr, len);
            return Err(Error::Internal(format!("file mapping at {ptr:p} is not {page}-aligned")));
        }
        HOSTMEM_LIVE.fetch_add(1, Ordering::Relaxed);
        HOSTMEM_MAPPED_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(HostMem { ptr, len, kind: MemKind::Mapped, read_only: false })
    }

    /// Read the first `min(bytes, file length)` bytes of a file into a new allocation; returns it with the number of
    /// bytes read and the file's length (a header-only read).
    pub fn read_prefix(file: &mut std::fs::File, bytes: usize) -> Result<(Self, usize, usize)> {
        use std::io::{Read, Seek};
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        let n = bytes.min(file_len);
        let mut mem = HostMem::zeroed(n)?;
        file.seek(std::io::SeekFrom::Start(0)).map_err(|e| Error::Io(format!("seek: {e}")))?;
        file.read_exact(&mut mem.as_mut_slice::<u8>()[..n]).map_err(|e| Error::Io(format!("read: {e}")))?;
        Ok((mem, n, file_len))
    }

    /// Read a whole file into a new heap allocation at byte `shift` (zero before and after).
    /// Returns the allocation and the file's length.
    pub fn read_file(file: &mut std::fs::File, shift: usize) -> Result<(Self, usize)> {
        use std::io::{Read, Seek};
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        let mut mem = HostMem::zeroed(shift.checked_add(file_len).ok_or(Error::Allocation { bytes: file_len })?)?;
        file.seek(std::io::SeekFrom::Start(0)).map_err(|e| Error::Io(format!("seek: {e}")))?;
        file.read_exact(&mut mem.as_mut_slice::<u8>()[shift..shift + file_len]).map_err(|e| Error::Io(format!("read: {e}")))?;
        Ok((mem, file_len))
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether [`Self::protect_read_only`] has write-protected this allocation.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Hardware write-protect this mapping (`mprotect(PROT_READ)`). Once called, [`Self::as_mut_slice`]
    /// is refused; wrap in `Arc<HostMem>` for shared read-only views.
    pub fn protect_read_only(&mut self) -> Result<()> {
        if !self.read_only {
            sys::protect_read_only(self.ptr, self.len)?;
            self.read_only = true;
        }
        Ok(())
    }

    pub fn as_slice<T: Pod>(&self) -> &[T] {
        // SAFETY: `ptr` is valid for `len` initialised bytes (zeroed, or file contents and
        // zero padding within the file's last page), PAGE_SIZE-aligned
        // (>= align_of::<T>() for every Pod type), any bytes are a valid `T`, and `&self`
        // prevents concurrent mutation.
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, self.len / size_of::<T>()) }
    }

    pub fn as_mut_slice<T: Pod>(&mut self) -> &mut [T] {
        assert!(!self.read_only, "HostMem::as_mut_slice called after protect_read_only");
        // SAFETY: as in `as_slice`, `!self.read_only` guarantees writable pages, and `&mut self`
        // makes this the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / size_of::<T>()) }
    }
}

impl Drop for HostMem {
    fn drop(&mut self) {
        match self.kind {
            MemKind::Anon => {
                sys::unmap_anon(self.ptr, self.len);
                HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
            MemKind::Mapped => {
                sys::unmap_file(self.ptr, self.len);
                HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
                HOSTMEM_MAPPED_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

/// Hardware write-protected (`PROT_READ, MAP_PRIVATE`) file mapping for zero-copy CPU parsing and
/// weight repacking. Unlike [`Buffer`], a `ReadOnlyMap` is never handed to Metal or writable by
/// any CPU or GPU path, so borrowing `&[u8]` slices from `&self` is unconditionally data-race free.
pub struct ReadOnlyMap {
    ptr: *const u8,
    map_len: usize,
    file_len: usize,
    page_size: usize,
    /// The mapped file, kept open to map ranges again in [`ReadOnlyMap::release`].
    file: std::fs::File,
    /// Bytes requested by [`ReadOnlyMap::release`] calls that remapped their range.
    released: AtomicUsize,
}

impl ReadOnlyMap {
    /// Map `file` read-only (`PROT_READ, MAP_PRIVATE`), aligned to runtime [`sys::vm_page_size`].
    /// Shares clean unified OS page-cache pages with [`HostMem::map_file`] at zero physical RAM overhead.
    pub fn map_file(file: &std::fs::File) -> Result<Self> {
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        if file_len == 0 {
            return Err(Error::InvalidArgument("cannot map an empty file".into()));
        }
        let page = validated_vm_page_size(sys::vm_page_size())?;
        let map_len = file_len.div_ceil(page).checked_mul(page).ok_or(Error::Allocation { bytes: file_len })?;
        let file = file.try_clone().map_err(|e| Error::Io(format!("dup: {e}")))?;
        let map_req = if cfg!(windows) { file_len } else { map_len };
        let ptr = sys::map_readonly(&file, map_req)?;
        Ok(Self { ptr, map_len, file_len, page_size: page, file, released: AtomicUsize::new(0) })
    }

    /// Runtime OS VM page size used to align this read-only mapping.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Exact `[0..file_len]` byte view of the mapped file.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is a live `PROT_READ` mapping of at least `file_len` initialised bytes for
        // the lifetime of `self`, never mutated by CPU or GPU.
        unsafe { core::slice::from_raw_parts(self.ptr, self.file_len) }
    }

    /// Issue an asynchronous `MADV_WILLNEED` kernel page-in hint on `[byte_offset, +byte_len)`.
    pub fn advise_willneed(&self, byte_offset: usize, byte_len: usize) {
        sys::advise_willneed(self.ptr, self.map_len, self.page_size, byte_offset, byte_len);
    }

    /// Drop this process's resident pages of `[byte_offset, +byte_len)` (whole pages, rounded
    /// outward) once their bytes have been copied elsewhere, e.g. a quantised tensor after its
    /// repack. The view is unchanged: the bytes stay readable (from the page cache or the file).
    /// Only the resident set shrinks; the page cache itself is the kernel's to trim. Advisory:
    /// a failure leaves the pages resident.
    pub fn release(&self, byte_offset: usize, byte_len: usize) {
        if sys::release_readonly(self.ptr, self.map_len, self.page_size, &self.file, byte_offset, byte_len) > 0 {
            self.released.fetch_add(byte_len, Ordering::Relaxed);
        }
    }

    /// Total `byte_len` of the [`ReadOnlyMap::release`] calls that took effect (diagnostics).
    pub fn released_bytes(&self) -> usize {
        self.released.load(Ordering::Relaxed)
    }
}

impl Drop for ReadOnlyMap {
    fn drop(&mut self) {
        sys::unmap_file(self.ptr as *mut u8, self.map_len);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod page_size_tests {
    use super::*;

    #[test]
    fn plan_file_map_range_parameterizes_4k_16k_64k_and_preserves_metal_16k_guard() {
        // Non-Metal (Linux): 4 KiB, 16 KiB, and 64 KiB pages are all accepted.
        assert_eq!(plan_file_map_range(5000, 0, 5000, Some(4096), false).unwrap(), (4096, 0, 8192));
        assert_eq!(plan_file_map_range(12_000, 4096, 4096, Some(4096), false).unwrap(), (4096, 4096, 4096));
        assert_eq!(plan_file_map_range(20_000, 0, 20_000, Some(16_384), false).unwrap(), (16_384, 0, 32_768));
        assert_eq!(plan_file_map_range(100_000, 65_536, 1000, Some(65_536), false).unwrap(), (65_536, 65_536, 65_536));

        // Unaligned offsets and past-EOF ranges fail closed at each page size.
        assert!(matches!(
            plan_file_map_range(16_384, 4096, 4096, Some(65_536), false),
            Err(Error::InvalidArgument(m)) if m.contains("not a multiple of 65536")
        ));
        assert!(matches!(
            plan_file_map_range(5000, 0, 9000, Some(4096), false),
            Err(Error::InvalidArgument(m)) if m.contains("extends past the file")
        ));

        // Invalid or unknown VM page sizes fail closed with Unsupported.
        for bad in [None, Some(0), Some(1024), Some(2048), Some(3000), Some(6000)] {
            assert!(matches!(
                plan_file_map_range(16_384, 0, 4096, bad, false),
                Err(Error::Unsupported(_))
            ));
        }

        // macOS Metal no-copy guard strictly requires 16 KiB (`PAGE_SIZE`).
        assert_eq!(plan_file_map_range(20_000, 0, 20_000, Some(PAGE_SIZE), true).unwrap(), (PAGE_SIZE, 0, 2 * PAGE_SIZE));
        assert!(matches!(
            plan_file_map_range(20_000, 0, 4096, Some(4096), true),
            Err(Error::Unsupported(m)) if m.contains("!= 16384")
        ));
        assert!(matches!(
            plan_file_map_range(100_000, 0, 65_536, Some(65_536), true),
            Err(Error::Unsupported(m)) if m.contains("!= 16384")
        ));
    }

    #[test]
    fn windows_non_64k_eof_tail_caps_hostmem_to_4k_and_bounds_view_len() {
        // Windows: 4 KiB page size, 64 KiB allocation granularity.
        // Non-64KiB-aligned file (5000 B): HostMem.len MUST stay 8192 (4 KiB rounded), NEVER 65536,
        // and MapViewOfFile view_len MUST be 5000 (<= file_len).
        assert_eq!(
            plan_file_map_range_with_granularity(5000, 0, 5000, Some(4096), Some(65_536), false).unwrap(),
            (4096, 0, 8192, 5000)
        );
        // Second window at 64 KiB offset on a 70_000-byte file: 4464 B tail -> 8192 HostMem, 4464 view.
        assert_eq!(
            plan_file_map_range_with_granularity(70_000, 65_536, 4464, Some(4096), Some(65_536), false).unwrap(),
            (4096, 65_536, 8192, 4464)
        );
        // Unaligned 4 KiB offset is rejected when granularity is 64 KiB.
        assert!(matches!(
            plan_file_map_range_with_granularity(70_000, 4096, 4096, Some(4096), Some(65_536), false),
            Err(Error::InvalidArgument(m)) if m.contains("not a multiple of 65536")
        ));
        // Requesting past the last 4 KiB page fails closed instead of causing a Windows AV.
        assert!(matches!(
            plan_file_map_range_with_granularity(5000, 0, 65_536, Some(4096), Some(65_536), false),
            Err(Error::InvalidArgument(m)) if m.contains("extends past the file")
        ));
    }
}

#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::{Device, ResourceOptions};
    use std::io::{Seek, SeekFrom};

    #[test]
    fn buffer_read_exact_from_file_at_reads_in_place_and_checks_bounds_and_eof() {
        let p = crate::tmp_path::TmpPath::new("rustymetal-metal-pread", "shard.bin");
        let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        std::fs::write(&p, &payload).unwrap();

        let mut f = std::fs::File::open(&p).unwrap();
        f.seek(SeekFrom::Start(77)).unwrap();

        let dev = Device::system_default().unwrap();
        let mut buf = dev.new_buffer(1024, ResourceOptions::SHARED).unwrap();
        buf.write(0, &vec![0xAAu8; 1024]).unwrap();

        // Zero-length read is a no-op and preserves bytes.
        buf.read_exact_from_file_at(64, &f, 128, 0).unwrap();
        assert_eq!(buf.to_vec::<u8>(64, 4).unwrap(), [0xAA; 4]);

        // Positional read into non-zero dst_off at non-zero file_off leaves seek cursor untouched.
        buf.read_exact_from_file_at(64, &f, 300, 512).unwrap();
        assert_eq!(buf.to_vec::<u8>(64, 512).unwrap(), &payload[300..812]);
        assert_eq!(buf.to_vec::<u8>(0, 64).unwrap(), vec![0xAAu8; 64]);
        assert_eq!(buf.to_vec::<u8>(576, 448).unwrap(), vec![0xAAu8; 448]);
        assert_eq!(f.stream_position().unwrap(), 77, "pread must not move file seek cursor");

        // Destination OOB fails closed with Error::OutOfBounds.
        let oob = buf.read_exact_from_file_at(900, &f, 0, 200).unwrap_err();
        assert!(matches!(oob, Error::OutOfBounds { offset: 900, len: 200, capacity } if capacity >= 1024));

        // Reading past EOF fails closed with Error::Io("unexpected EOF ...").
        let eof = buf.read_exact_from_file_at(0, &f, 4000, 256).unwrap_err();
        assert!(
            matches!(eof, Error::Io(ref m) if m.starts_with("unexpected EOF")),
            "expected unexpected EOF Io error, got {eof:?}"
        );
    }
}
