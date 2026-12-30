//! A weight file's bytes as GPU-visible storage, shared by the safetensors and GGUF readers.
//!
//! Files are mapped privately in page-aligned windows (`<= min(maxBufferLength, ~8 GiB)` so 1-, 2-,
//! and 4-byte buffer-local indices fit in `u32`), never cutting a tensor that fits in one window
//! and carving host-only barrier spans out of Metal windows. Host slices borrow from a separate
//! hardware write-protected [`ReadOnlyMap`] or owned host memory, never from a mutable `Storage`.

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::{HostMem, PAGE_SIZE, ReadOnlyMap};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static WEIGHT_FILE_MAPPINGS_CREATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test probe for file mappings created on the calling thread, including ones already dropped.
#[doc(hidden)]
pub fn weight_file_mappings_created() -> u64 {
    WEIGHT_FILE_MAPPINGS_CREATED.get()
}

/// Whether weight files are mapped (the default) or read into memory ([`set_map_weight_files`]).
static MAP_FILES: AtomicBool = AtomicBool::new(true);

/// Choose whether weight files are mapped privately (`true`, default: demand-paged page-cache views;
/// mutating/truncating a live file raises `SIGBUS`) or read once into anonymous memory (`false`, `--no-mmap`).
pub fn set_map_weight_files(map: bool) {
    MAP_FILES.store(map, Ordering::Relaxed);
}

/// Whether [`Gguf::open`](crate::gguf::Gguf::open) asks the kernel to read the weights into the page cache ahead of use.
static PREFETCH: AtomicBool = AtomicBool::new(false);

/// Turn the sequential readahead hint of [`Gguf::prefetch_weights`](crate::gguf::Gguf::prefetch_weights) on for every
/// GGUF opened from now on (`--prefetch`; off by default).
pub fn set_prefetch_weight_files(on: bool) {
    PREFETCH.store(on, Ordering::Relaxed);
}

pub(crate) fn prefetch_weight_files() -> bool {
    PREFETCH.load(Ordering::Relaxed)
}

/// The setting of [`set_map_weight_files`].
pub fn map_weight_files() -> bool {
    MAP_FILES.load(Ordering::Relaxed)
}

/// Open `path` read-only without blocking on writer-less FIFOs (`O_NONBLOCK` on Unix, zero `unsafe`).
pub(crate) fn open_file_nonblocking(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        #[cfg(target_os = "macos")]
        const O_NONBLOCK: i32 = 0x0004;
        #[cfg(not(target_os = "macos"))]
        const O_NONBLOCK: i32 = 0x0800;
        std::fs::OpenOptions::new().read(true).custom_flags(O_NONBLOCK).open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::File::open(path)
    }
}

/// `path`'s identity for the fingerprint: canonical path, byte size and modification time of
/// the file (or of every regular file directly inside a directory).
pub fn file_identity(path: &Path) -> String {
    let one = |p: &Path| -> String {
        let md = std::fs::metadata(p);
        let size = md.as_ref().map_or(0, std::fs::Metadata::len);
        let mtime = md
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        format!("{}:{size}:{mtime}", p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
    };
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if canon.is_dir() {
        let mut parts: Vec<String> = std::fs::read_dir(&canon)
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).map(|p| one(&p)).collect())
            .unwrap_or_default();
        parts.sort();
        format!("{}[{}]", canon.display(), parts.join(","))
    } else {
        format!("{}[{}]", canon.display(), one(&canon))
    }
}

/// Largest element index the kernels address (`uint`).
const MAX_ELEMENT: usize = u32::MAX as usize;

/// Immutable host view for [`FileImage::slice`] when `Backing::Shared` owns the Metal `Storage`.
enum ReadOnlyBytes {
    Mapped(Arc<ReadOnlyMap>),
    AlignedHost(Arc<HostMem>, usize),
}

/// Backing bytes handed to a host-only [`crate::ple::PleTable`] without Metal `MTLBuffer` mapping.
pub(crate) enum PleSource {
    Mapped(Arc<ReadOnlyMap>, usize),
    Owned(Arc<Box<[u8]>>),
}

impl ReadOnlyBytes {
    fn as_bytes(&self) -> &[u8] {
        match self {
            ReadOnlyBytes::Mapped(m) => m.as_bytes(),
            ReadOnlyBytes::AlignedHost(mem, len) => &mem.as_slice::<u8>()[..*len],
        }
    }
}

/// One Metal buffer: a page-aligned file window, or the single shifted copy of an unaligned file.
struct Window {
    storage: Arc<Storage>,
    /// Coordinate of byte 0 (a file offset for a mapping, 0 for a shifted copy).
    origin: usize,
    len: usize,
}

/// Where tensor bytes live.
enum Backing {
    /// Metal windows over the file (or one shifted copy). The data section starts at byte
    /// `data_start` in window coordinates, and at `raw_data_start` of `ro`.
    Shared {
        windows: Vec<Window>,
        data_start: usize,
        ro: ReadOnlyBytes,
        raw_data_start: usize,
    },
    /// The host image is kept and each tensor is copied into its own buffer on use
    /// (`--no-mmap`, or a read that does not fit in one buffer).
    Host {
        image: HostMem,
        file_len: usize,
        data_start: usize,
    },
}

/// Classification of data-section ranges excluded from Metal weight windows.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BarrierKind {
    /// Host-only PLE table: excluded from Metal windows; under `--no-mmap`, read into `barriers_owned`.
    HostPle,
    /// Skipped multimodal tensor: excluded from Metal windows; under `--no-mmap`, left as an unread hole.
    Skip,
}

/// One data-section byte range excluded from Metal weight windows.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct OpenBarrier {
    pub(crate) begin: usize,
    pub(crate) end: usize,
    pub(crate) kind: BarrierKind,
}

impl OpenBarrier {
    pub(crate) const fn host_ple(begin: usize, end: usize) -> Self {
        Self { begin, end, kind: BarrierKind::HostPle }
    }

    pub(crate) const fn skip(begin: usize, end: usize) -> Self {
        Self { begin, end, kind: BarrierKind::Skip }
    }
}

type BarrierSlot = (usize, usize, Arc<Box<[u8]>>);

/// An opened weight file. Byte ranges below are relative to the data section.
pub(crate) struct FileImage {
    backing: Backing,
    mapped: bool,
    mmap_fallback: bool,
    barriers_owned: Vec<BarrierSlot>,
    skip_ranges: Vec<(usize, usize)>,
}

pub(crate) fn format_err(path: &Path, m: impl std::fmt::Display) -> Error {
    Error::Format(format!("{}: {m}", path.display()))
}

impl FileImage {
    /// Map (or read) `path` and run `parse`, returning `(data_start, parsed, tensor_spans)`.
    /// Parse errors become `Error::Format`. `lazy` maps even under `--no-mmap` (header-only read).
    pub(crate) fn open<T>(
        path: &Path,
        max: usize,
        lazy: bool,
        parse: impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>), String>,
    ) -> Result<(FileImage, T)> {
        Self::open_with_barriers(path, max, lazy, |b, tot| parse(b, tot).map(|(ds, t, spans)| (ds, t, spans, Vec::new())))
    }

    /// As [`FileImage::open`], additionally accepting data-section `barriers` (host-only PLE tables
    /// or skipped multimodal spans) whose interior pages `[align_up(b), align_down(e))` never map
    /// into Metal windows.
    #[allow(clippy::type_complexity)]
    pub(crate) fn open_with_barriers<T>(
        path: &Path,
        max: usize,
        lazy: bool,
        parse: impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>, Vec<OpenBarrier>), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = std::fs::File::open(path).map_err(io)?;
        if !map_weight_files() && !lazy {
            return Self::open_unmapped(path, &mut file, max, false, &parse);
        }
        let fallback = |file: &mut std::fs::File| -> Result<(FileImage, T)> {
            if lazy {
                Self::open_prefix(path, file, &|bytes, total| parse(bytes, total).map(|(ds, t, _, _)| (ds, t)))
            } else {
                Self::open_unmapped(path, file, max, true, &parse)
            }
        };
        let ro = match ReadOnlyMap::map_file(&file) {
            Ok(ro) if !should_fallback_mapped_page(cfg!(target_os = "macos"), ro.page_size()) => ro,
            Ok(_) | Err(Error::Unsupported(_)) => return fallback(&mut file),
            Err(Error::InvalidArgument(m)) => return Err(format_err(path, m)),
            Err(e) => return Err(e),
        };
        WEIGHT_FILE_MAPPINGS_CREATED.set(weight_file_mappings_created().wrapping_add(1));
        let file_len = ro.as_bytes().len();
        let (data_start, parsed, spans, barriers) = parse(ro.as_bytes(), file_len).map_err(|m| format_err(path, m))?;
        if data_start > file_len {
            return Err(past_end(path));
        }
        match finish_mapped(&file, ro, file_len, max, data_start, &spans, &barriers) {
            Ok(img) => Ok((img, parsed)),
            Err(Error::Unsupported(_)) => fallback(&mut file),
            Err(e) => Err(e),
        }
    }

    #[allow(clippy::type_complexity)]
    fn open_unmapped<T>(
        path: &Path,
        file: &mut std::fs::File,
        max: usize,
        mmap_fallback: bool,
        parse: &impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>, Vec<OpenBarrier>), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut want = 1usize << 20;
        let (prefix, n, file_len, data_start, parsed, barriers) = loop {
            let (image, n, file_len) = HostMem::read_prefix(file, want)?;
            match parse(&image.as_slice::<u8>()[..n], file_len) {
                Ok((ds, parsed, _, barriers)) => break (image, n, file_len, ds, parsed, barriers),
                Err(m) if n >= file_len => return Err(format_err(path, m)),
                Err(_) => want = want.saturating_mul(4),
            }
        };
        if data_start > file_len {
            return Err(past_end(path));
        }
        if barriers.is_empty() {
            let image = if n == file_len {
                prefix
            } else {
                drop(prefix);
                file.seek(SeekFrom::Start(0)).map_err(io)?;
                HostMem::read_file(file, 0)?.0
            };
            let img = if mmap_fallback {
                finish_read(image, file_len, max, data_start, true)?
            } else {
                host_image(image, file_len, data_start, false, Vec::new(), Vec::new())
            };
            return Ok((img, parsed));
        }
        drop(prefix);
        let mut ple_ranges: Vec<(usize, usize)> = Vec::new();
        let mut skip_ranges: Vec<(usize, usize)> = Vec::new();
        let mut abs_holes: Vec<(usize, usize)> = Vec::with_capacity(barriers.len());
        for b in barriers {
            let (Some(lo), Some(hi)) = (data_start.checked_add(b.begin), data_start.checked_add(b.end)) else {
                return Err(past_end(path));
            };
            if lo > hi || hi > file_len {
                return Err(past_end(path));
            }
            if b.end == b.begin {
                continue;
            }
            match b.kind {
                BarrierKind::HostPle => ple_ranges.push((b.begin, b.end)),
                BarrierKind::Skip => {
                    skip_ranges.push((b.begin, b.end));
                    abs_holes.push((lo, hi));
                }
            }
        }
        ple_ranges.sort_unstable();
        let mut disjoint_ple: Vec<(usize, usize)> = Vec::with_capacity(ple_ranges.len());
        for (b, e) in ple_ranges {
            if let Some(last) = disjoint_ple.last_mut() && b < last.1 { last.1 = last.1.max(e); } else { disjoint_ple.push((b, e)); }
        }
        let mut slots = Vec::with_capacity(disjoint_ple.len());
        for (b, e) in disjoint_ple {
            let (lo, hi) = (data_start + b, data_start + e);
            let len = hi - lo;
            file.seek(SeekFrom::Start(lo as u64)).map_err(io)?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf).map_err(io)?;
            slots.push((b, len, Arc::new(buf.into_boxed_slice())));
            abs_holes.push((lo, hi));
        }
        let mut image = HostMem::zeroed(file_len)?;
        let mut cur = 0usize;
        for (lo, hi) in merge_ranges(abs_holes) {
            if lo > cur {
                file.seek(SeekFrom::Start(cur as u64)).map_err(io)?;
                file.read_exact(&mut image.as_mut_slice::<u8>()[cur..lo]).map_err(io)?;
            }
            cur = hi;
        }
        if cur < file_len {
            file.seek(SeekFrom::Start(cur as u64)).map_err(io)?;
            file.read_exact(&mut image.as_mut_slice::<u8>()[cur..file_len]).map_err(io)?;
        }
        Ok((host_image(image, file_len, data_start, mmap_fallback, slots, merge_ranges(skip_ranges)), parsed))
    }

    /// Metadata-only open when `mmap` is unavailable: read a growing prefix until `parse` succeeds.
    fn open_prefix<T>(
        path: &Path,
        file: &mut std::fs::File,
        parse: &impl Fn(&[u8], usize) -> std::result::Result<(usize, T), String>,
    ) -> Result<(FileImage, T)> {
        let mut want = 1usize << 20;
        loop {
            let (image, n, file_len) = HostMem::read_prefix(file, want)?;
            match parse(&image.as_slice::<u8>()[..n], file_len) {
                Ok((ds, parsed)) => return Ok((host_image(image, n, ds.min(n), false, Vec::new(), Vec::new()), parsed)),
                Err(m) if n >= file_len => return Err(format_err(path, m)),
                Err(_) => want = want.saturating_mul(4),
            }
        }
    }

    /// `true` if arrays are views of the file mapping itself (zero-copy).
    pub(crate) fn is_mapped(&self) -> bool {
        self.mapped
    }

    #[cfg(test)]
    pub(crate) fn barriers_owned_len(&self) -> usize {
        self.barriers_owned.len()
    }

    #[cfg(test)]
    pub(crate) fn window_ranges(&self) -> Vec<(usize, usize)> {
        match &self.backing {
            Backing::Shared { windows, .. } => windows.iter().map(|w| (w.origin, w.len)).collect(),
            Backing::Host { .. } => Vec::new(),
        }
    }

    /// Whether bytes `[begin, end)` can be viewed in place as elements of `esize` bytes.
    /// The offset is local to the window that contains the range, so it stays within
    /// [`MAX_ELEMENT`] even when the tensor sits past 8 GiB in the file.
    pub(crate) fn is_shared(&self, begin: usize, end: usize, esize: usize) -> bool {
        self.view_at(begin, end, esize).is_some()
    }

    /// The window that contains `[begin, end)` whole, and the byte offset of `begin` in that window.
    fn view_at(&self, begin: usize, end: usize, esize: usize) -> Option<(&Window, usize)> {
        let (window, local) = self.locate(begin, end)?;
        let n = end.checked_sub(begin)?;
        if esize == 0 || !local.is_multiple_of(esize) || !n.is_multiple_of(esize) {
            return None;
        }
        let endb = local.checked_add(n)?;
        (endb / esize <= MAX_ELEMENT).then_some((window, local))
    }

    fn overlaps_skipped(&self, begin: usize, end: usize) -> bool {
        self.skip_ranges.iter().any(|&(sb, se)| begin < se && end > sb)
    }

    /// Window and buffer-local byte offset of data-section range `[begin, end)`.
    fn locate(&self, begin: usize, end: usize) -> Option<(&Window, usize)> {
        if end < begin || self.overlaps_skipped(begin, end) {
            return None;
        }
        let Backing::Shared { windows, data_start, .. } = &self.backing else { return None };
        let lo = data_start.checked_add(begin)?;
        let hi = data_start.checked_add(end)?;
        let window = windows.iter().find(|w| w.origin <= lo && hi <= w.origin.saturating_add(w.len))?;
        Some((window, lo - window.origin))
    }

    /// Bytes `[begin, end)` as a row-major `dt` array of `shape`: a view of the window that
    /// contains them when [`FileImage::is_shared`], otherwise a copy.
    pub(crate) fn array(&self, dt: Dtype, shape: &[usize], begin: usize, end: usize, device: Device) -> Result<Array> {
        if let Some((window, local)) = self.view_at(begin, end, dt.size()) {
            return Array::from_storage(window.storage.clone(), dt, shape, local / dt.size(), device);
        }
        let data = self.bytes(begin, end)?;
        let mut s = Storage::alloc(data.len())?;
        s.write(0, &data)?;
        Array::from_storage(Arc::new(s), dt, shape, 0, device)
    }

    /// Bytes `[begin, end)` as a 16-byte-aligned `U32` view of a mapped window, or `None`.
    pub(crate) fn words_view(&self, shape: &[usize], begin: usize, end: usize, device: Device) -> Result<Option<Array>> {
        if !self.mapped {
            return Ok(None);
        }
        let Some((window, local)) = self.view_at(begin, end, 4) else { return Ok(None) };
        if !local.is_multiple_of(16) {
            return Ok(None);
        }
        Array::from_storage(window.storage.clone(), Dtype::U32, shape, local / 4, device).map(Some)
    }

    /// Bytes `[begin, end)` as a 4-byte-aligned `F16` raw-16-bit carrier view (for verbatim `Q6_K`), or `None`.
    pub(crate) fn u16_view(&self, shape: &[usize], begin: usize, end: usize, device: Device) -> Result<Option<Array>> {
        if !self.mapped {
            return Ok(None);
        }
        let Some((window, local)) = self.view_at(begin, end, 2) else { return Ok(None) };
        if !local.is_multiple_of(4) {
            return Ok(None);
        }
        Array::from_storage(window.storage.clone(), Dtype::F16, shape, local / 2, device).map(Some)
    }

    /// A zero-copy read-only view of bytes `[begin, end)` in the immutable file mapping / host image.
    pub(crate) fn slice(&self, begin: usize, end: usize) -> Result<&[u8]> {
        if end < begin {
            return Err(Error::Internal(format!("inverted byte range [{begin}, {end})")));
        }
        if self.overlaps_skipped(begin, end) {
            return Err(Error::Unsupported(format!("cannot read skipped byte range [{begin}, {end})")));
        }
        let (bytes, ds) = match &self.backing {
            Backing::Shared { ro, raw_data_start, .. } => (ro.as_bytes(), *raw_data_start),
            Backing::Host { image, file_len, data_start } => {
                for (b, len, buf) in &self.barriers_owned {
                    let b_end = b.saturating_add(*len);
                    if begin >= *b && end <= b_end {
                        return Ok(&buf[begin - *b..end - *b]);
                    }
                    if begin < b_end && end > *b {
                        return Err(Error::Internal(format!("byte range [{begin}, {end}) partially overlaps barrier [{b}, {b_end})")));
                    }
                }
                (&image.as_slice::<u8>()[..*file_len], *data_start)
            }
        };
        let lo = ds.checked_add(begin).ok_or_else(|| Error::Internal(format!("byte offset overflow at {begin}")))?;
        let hi = ds.checked_add(end).ok_or_else(|| Error::Internal(format!("byte offset overflow at {end}")))?;
        bytes.get(lo..hi).ok_or_else(|| Error::Internal(format!("byte range [{begin}, {end}) outside the file image")))
    }

    /// Drop resident pages of `[begin, end)` in the read-only view after repacking; float window views are untouched.
    pub(crate) fn release(&self, begin: usize, end: usize) {
        if let Some((m, off, len)) = self.release_target(begin, end) {
            m.release(off, len);
        }
    }

    /// Read-only view and byte range for [`FileImage::release`] (for worker threads).
    pub(crate) fn release_target(&self, begin: usize, end: usize) -> Option<(&ReadOnlyMap, usize, usize)> {
        match &self.backing {
            Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } if end > begin => {
                Some((m, raw_data_start + begin, end - begin))
            }
            _ => None,
        }
    }

    /// Bytes released by [`FileImage::release`] so far.
    pub(crate) fn released_bytes(&self) -> usize {
        match &self.backing {
            Backing::Shared { ro: ReadOnlyBytes::Mapped(m), .. } => m.released_bytes(),
            _ => 0,
        }
    }

    /// Sequential readahead hint (`MADV_WILLNEED`) over the mapped data section.
    pub(crate) fn prefetch(&self) {
        if let Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } = &self.backing {
            m.advise_willneed(*raw_data_start, m.as_bytes().len().saturating_sub(*raw_data_start));
        }
    }

    /// A copy of bytes `[begin, end)`.
    pub(crate) fn bytes(&self, begin: usize, end: usize) -> Result<Vec<u8>> {
        self.slice(begin, end).map(<[u8]>::to_vec)
    }

    /// Host-only backing for data-section range `[begin, end)`, plus `mmap_fallback`.
    pub(crate) fn ple_source(&self, begin: usize, end: usize) -> Result<(PleSource, bool)> {
        if end < begin {
            return Err(Error::Internal(format!("inverted PLE byte range [{begin}, {end})")));
        }
        if self.overlaps_skipped(begin, end) {
            return Err(Error::Unsupported(format!("cannot read skipped byte range [{begin}, {end})")));
        }
        if let Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } = &self.backing {
            let lo = raw_data_start.checked_add(begin).ok_or_else(|| Error::Internal(format!("PLE byte offset overflow at {begin}")))?;
            let hi = raw_data_start.checked_add(end).ok_or_else(|| Error::Internal(format!("PLE byte offset overflow at {end}")))?;
            if hi > m.as_bytes().len() {
                return Err(Error::Format(format!("PLE byte range [{lo}, {hi}) past file size {}", m.as_bytes().len())));
            }
            return Ok((PleSource::Mapped(Arc::clone(m), lo), false));
        }
        let want_len = end - begin;
        if let Some((_, _, buf)) = self.barriers_owned.iter().find(|&&(b, l, _)| b == begin && l == want_len) {
            return Ok((PleSource::Owned(Arc::clone(buf)), self.mmap_fallback));
        }
        Ok((PleSource::Owned(Arc::new(self.slice(begin, end)?.to_vec().into_boxed_slice())), self.mmap_fallback))
    }
}

fn past_end(path: &Path) -> Error {
    Error::Internal(format!("{}: data section starts past the end of the file", path.display()))
}

fn host_image(
    image: HostMem,
    file_len: usize,
    data_start: usize,
    mmap_fallback: bool,
    slots: Vec<BarrierSlot>,
    skip_ranges: Vec<(usize, usize)>,
) -> FileImage {
    FileImage { backing: Backing::Host { image, file_len, data_start }, mapped: false, mmap_fallback, barriers_owned: slots, skip_ranges }
}

fn shared(
    windows: Vec<Window>,
    data_start: usize,
    raw_data_start: usize,
    ro: ReadOnlyMap,
    mapped: bool,
    skip_ranges: Vec<(usize, usize)>,
) -> FileImage {
    FileImage {
        backing: Backing::Shared { windows, data_start, ro: ReadOnlyBytes::Mapped(Arc::new(ro)), raw_data_start },
        mapped,
        mmap_fallback: false,
        barriers_owned: Vec::new(),
        skip_ranges,
    }
}

fn should_fallback_mapped_page(is_macos: bool, page_size: usize) -> bool { is_macos && page_size != PAGE_SIZE }

/// Active OS VM page size for file-mapping windows (`PAGE_SIZE` on macOS Metal; runtime
/// `sys::vm_page_size()` on Linux so 4 KiB and 64 KiB pages align cleanly).
fn mapping_page_size() -> usize {
    #[cfg(target_os = "macos")]
    { PAGE_SIZE }
    #[cfg(not(target_os = "macos"))]
    { kernels::metal::sys::vm_page_size().filter(|&p| p.is_power_of_two() && p >= 4096).unwrap_or(PAGE_SIZE) }
}

/// Largest window for `page`: page multiple `<= min(max_buffer, 2 * u32::MAX)` (~8 GiB).
fn window_cap_for(max_buffer: usize, page: usize) -> usize {
    if !page.is_power_of_two() || page == 0 { return 0; }
    let cap = (u32::MAX as usize).saturating_mul(2);
    max_buffer.min(cap) / page * page
}

/// Largest window for the host's active mapping page size.
#[cfg(test)]
fn window_cap(max_buffer: usize) -> usize {
    window_cap_for(max_buffer, mapping_page_size())
}

fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|&(b, e)| e > b);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (b, e) in ranges {
        if let Some(last) = out.last_mut() && b <= last.1 { last.1 = last.1.max(e); } else { out.push((b, e)); }
    }
    out
}

#[cfg(test)]
fn plan_windows(file_len: usize, max_buffer: usize, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    plan_windows_with_barriers(file_len, max_buffer, spans, &[])
}

fn plan_windows_with_barriers(file_len: usize, max_buffer: usize, spans: &[(usize, usize)], barriers: &[(usize, usize)]) -> Vec<(usize, usize)> {
    plan_windows_with_barriers_for(file_len, max_buffer, spans, barriers, mapping_page_size())
}

fn plan_windows_with_barriers_for(file_len: usize, max_buffer: usize, spans: &[(usize, usize)], barriers: &[(usize, usize)], page: usize) -> Vec<(usize, usize)> {
    let cap = window_cap_for(max_buffer, page);
    if !page.is_power_of_two() || cap < page || file_len == 0 {
        return Vec::new();
    }
    let Some(file_end) = file_len.div_ceil(page).checked_mul(page) else { return Vec::new() };
    let align_down = |x: usize| x & !(page - 1);
    let align_up = |x: usize| x.div_ceil(page).saturating_mul(page);
    let spans: Vec<(usize, usize)> = spans.iter().copied().filter(|&(b, e)| align_up(e).saturating_sub(align_down(b)) <= cap).collect();
    if spans.is_empty() {
        return Vec::new();
    }
    let holes = merge_ranges(
        barriers.iter().filter_map(|&(b, e)| { let (lo, hi) = (align_up(b), align_down(e).min(file_end)); (hi > lo).then_some((lo, hi)) }).collect(),
    );
    let (mut segments, mut cur) = (Vec::with_capacity(holes.len() + 1), 0usize);
    for (lo, hi) in holes {
        if lo > cur { segments.push((cur, lo)); }
        cur = hi;
    }
    if cur < file_end { segments.push((cur, file_end)); }
    let mut windows = Vec::new();
    for (seg_start, seg_end) in segments {
        let seg_spans: Vec<(usize, usize)> = spans.iter().copied().filter(|&(b, e)| b >= seg_start && e <= seg_end).collect();
        if seg_spans.is_empty() { continue; }
        let mut start = seg_start;
        while start < seg_end {
            let limit = start.saturating_add(cap).min(seg_end);
            let (mut end, mut next) = (limit, limit);
            if let Some(&(b, e)) = seg_spans.iter().filter(|&&(b, e)| b < end && e > end).min_by_key(|&&(b, _)| b) {
                let (lo, hi) = (align_down(b), align_up(e.min(file_len)));
                if hi > lo && hi - lo <= cap && lo > start {
                    match seg_spans.iter().filter(|&&(sb, se)| sb < lo && se > lo).map(|&(_, se)| align_up(se)).max() {
                        None => { end = lo; next = lo; }
                        Some(tail) if tail > lo && tail <= limit => { end = tail; next = lo; }
                        Some(_) => {}
                    }
                }
            }
            if end <= start || next <= start { break; }
            if seg_spans.iter().any(|&(b, e)| b < end && e > start) {
                windows.push((start, end - start));
            }
            start = next;
        }
    }
    windows
}

/// Data-section spans as file offsets, dropping any that overflow or sit past the file.
fn absolute_spans(data_start: usize, file_len: usize, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(spans.len());
    for &(b, e) in spans {
        let (Some(lo), Some(hi)) = (data_start.checked_add(b), data_start.checked_add(e)) else { continue };
        if hi > lo && lo < file_len {
            out.push((lo, hi.min(file_len)));
        }
    }
    out
}

fn map_windows(file: &std::fs::File, plans: &[(usize, usize)]) -> Result<Vec<Window>> {
    let mut windows = Vec::with_capacity(plans.len());
    for &(off, len) in plans {
        let mem = HostMem::map_file_range(file, u64::try_from(off).map_err(|_| Error::Unsupported("map offset does not fit in u64".into()))?, len)?;
        let mapped_len = mem.len();
        let storage = Arc::new(Storage::from_mapped_file(mem)?);
        windows.push(Window { storage, origin: off, len: mapped_len });
    }
    Ok(windows)
}

/// One shared anonymous image when the file cannot be mapped (VM page size other than 16 KiB)
/// and it fits in `max`; otherwise the host image, copied per tensor.
fn finish_read(mut image: HostMem, file_len: usize, max: usize, data_start: usize, mmap_fallback: bool) -> Result<FileImage> {
    let shift = (8 - data_start % 8) % 8;
    let share = |windows, ds, raw, ro| FileImage {
        backing: Backing::Shared { windows, data_start: ds, ro, raw_data_start: raw },
        mapped: false,
        mmap_fallback,
        barriers_owned: Vec::new(),
        skip_ranges: Vec::new(),
    };
    if shift == 0 && image.len() <= max {
        image.protect_read_only()?;
        let len = image.len();
        let arc = Arc::new(image);
        let storage = Arc::new(Storage::from_shared_host_mem(Arc::clone(&arc))?);
        let ro = ReadOnlyBytes::AlignedHost(arc, file_len);
        return Ok(share(vec![Window { storage, origin: 0, len }], data_start, data_start, ro));
    }
    if let Some(n) = shift.checked_add(file_len) {
        let pages = n.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        if pages > 0 && pages <= max {
            let mut copy = HostMem::zeroed(n)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len].copy_from_slice(&image.as_slice::<u8>()[..file_len]);
            image.protect_read_only()?;
            copy.protect_read_only()?;
            let ro = ReadOnlyBytes::AlignedHost(Arc::new(image), file_len);
            let len = copy.len();
            let storage = Arc::new(Storage::from_shared_host_mem(Arc::new(copy))?);
            return Ok(share(vec![Window { storage, origin: 0, len }], shift + data_start, data_start, ro));
        }
    }
    Ok(host_image(image, file_len, data_start, mmap_fallback, Vec::new(), Vec::new()))
}

/// Mapped windows, or a shifted anonymous copy when unaligned (without barriers) and fitting in `max`.
fn finish_mapped(
    file: &std::fs::File,
    ro: ReadOnlyMap,
    file_len: usize,
    max: usize,
    data_start: usize,
    spans: &[(usize, usize)],
    barriers: &[OpenBarrier],
) -> Result<FileImage> {
    let skip_ranges = merge_ranges(
        barriers.iter().filter(|b| b.kind == BarrierKind::Skip).map(|b| (b.begin, b.end)).collect(),
    );
    if spans.is_empty() {
        return Ok(shared(Vec::new(), data_start, data_start, ro, true, skip_ranges));
    }
    let shift = (8 - data_start % 8) % 8;
    if shift == 0 {
        let abs_spans = absolute_spans(data_start, file_len, spans);
        let barrier_spans: Vec<(usize, usize)> = barriers.iter().map(|b| (b.begin, b.end)).collect();
        let abs_barriers = absolute_spans(data_start, file_len, &barrier_spans);
        let plans = plan_windows_with_barriers(file_len, max, &abs_spans, &abs_barriers);
        if !plans.is_empty() {
            return Ok(shared(map_windows(file, &plans)?, data_start, data_start, ro, true, skip_ranges));
        }
        if abs_spans.is_empty() && !abs_barriers.is_empty() {
            return Ok(shared(Vec::new(), data_start, data_start, ro, true, skip_ranges));
        }
    } else if barriers.is_empty()
        && let Some(n) = shift.checked_add(file_len)
    {
        let pages = n.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        if pages > 0 && pages <= max {
            let mut copy = HostMem::zeroed(n)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len].copy_from_slice(ro.as_bytes());
            let len = copy.len();
            let storage = Arc::new(Storage::from_host_mem(copy)?);
            return Ok(shared(vec![Window { storage, origin: 0, len }], shift + data_start, data_start, ro, false, skip_ranges));
        }
    }
    Ok(shared(Vec::new(), data_start, data_start, ro, false, skip_ranges))
}

#[cfg(test)]
mod tests;
