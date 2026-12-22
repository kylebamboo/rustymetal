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

/// Largest element index the kernels address (`uint`).
const MAX_ELEMENT: usize = u32::MAX as usize;

/// Immutable host view for [`FileImage::slice`] when `Backing::Shared` owns the Metal `Storage`.
enum ReadOnlyBytes {
    Mapped(Arc<ReadOnlyMap>),
    Owned(Box<[u8]>),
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
            ReadOnlyBytes::Owned(b) => b,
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

type BarrierSlot = (usize, usize, Arc<Box<[u8]>>);

/// An opened weight file. Byte ranges below are relative to the data section.
pub(crate) struct FileImage {
    backing: Backing,
    mapped: bool,
    mmap_fallback: bool,
    barriers_owned: Vec<BarrierSlot>,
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

    /// As [`FileImage::open`], additionally accepting data-section `barriers` (host-only PLE tables)
    /// whose interior pages `[align_up(b), align_down(e))` never map into Metal windows.
    #[allow(clippy::type_complexity)]
    pub(crate) fn open_with_barriers<T>(
        path: &Path,
        max: usize,
        lazy: bool,
        parse: impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>, Vec<(usize, usize)>), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = std::fs::File::open(path).map_err(io)?;
        if !map_weight_files() && !lazy {
            return Self::open_unmapped(path, &mut file, max, false, &parse);
        }
        let ro = match ReadOnlyMap::map_file(&file) {
            Ok(ro) => ro,
            Err(Error::InvalidArgument(m)) => return Err(format_err(path, m)),
            Err(Error::Unsupported(_)) if lazy => {
                return Self::open_prefix(path, &mut file, &|bytes, total| parse(bytes, total).map(|(ds, t, _, _)| (ds, t)));
            }
            Err(Error::Unsupported(_)) => return Self::open_unmapped(path, &mut file, max, true, &parse),
            Err(e) => return Err(e),
        };
        let file_len = ro.as_bytes().len();
        let (data_start, parsed, spans, barriers) = parse(ro.as_bytes(), file_len).map_err(|m| format_err(path, m))?;
        if data_start > file_len {
            return Err(past_end(path));
        }
        Ok((finish_mapped(&file, ro, file_len, max, data_start, &spans, &barriers)?, parsed))
    }

    #[allow(clippy::type_complexity)]
    fn open_unmapped<T>(
        path: &Path,
        file: &mut std::fs::File,
        max: usize,
        mmap_fallback: bool,
        parse: &impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>, Vec<(usize, usize)>), String>,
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
                host_image(image, file_len, data_start, false, Vec::new())
            };
            return Ok((img, parsed));
        }
        drop(prefix);
        for &(b, e) in &barriers {
            let (Some(lo), Some(hi)) = (data_start.checked_add(b), data_start.checked_add(e)) else { return Err(past_end(path)) };
            if lo > hi || hi > file_len {
                return Err(past_end(path));
            }
        }
        let mut sorted = barriers;
        sorted.retain(|&(b, e)| e > b);
        sorted.sort_unstable();
        let mut disjoint: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        for (b, e) in sorted {
            if let Some(last) = disjoint.last_mut() && b < last.1 { last.1 = last.1.max(e); } else { disjoint.push((b, e)); }
        }
        let (mut slots, mut abs_holes) = (Vec::with_capacity(disjoint.len()), Vec::with_capacity(disjoint.len()));
        for (b, e) in disjoint {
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
        Ok((host_image(image, file_len, data_start, mmap_fallback, slots), parsed))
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
                Ok((ds, parsed)) => return Ok((host_image(image, n, ds.min(n), false, Vec::new()), parsed)),
                Err(m) if n >= file_len => return Err(format_err(path, m)),
                Err(_) => want = want.saturating_mul(4),
            }
        }
    }

    /// `true` if arrays are views of the file mapping itself (zero-copy).
    pub(crate) fn is_mapped(&self) -> bool {
        self.mapped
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

    /// Window and buffer-local byte offset of data-section range `[begin, end)`.
    fn locate(&self, begin: usize, end: usize) -> Option<(&Window, usize)> {
        if end < begin {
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

fn host_image(image: HostMem, file_len: usize, data_start: usize, mmap_fallback: bool, slots: Vec<BarrierSlot>) -> FileImage {
    FileImage { backing: Backing::Host { image, file_len, data_start }, mapped: false, mmap_fallback, barriers_owned: slots }
}

fn shared(windows: Vec<Window>, data_start: usize, raw_data_start: usize, ro: ReadOnlyMap, mapped: bool) -> FileImage {
    FileImage { backing: Backing::Shared { windows, data_start, ro: ReadOnlyBytes::Mapped(Arc::new(ro)), raw_data_start }, mapped, mmap_fallback: false, barriers_owned: Vec::new() }
}

/// Largest window: page multiple `<= min(max_buffer, 2 * u32::MAX)` (~8 GiB) so 1-, 2-, and 4-byte element indices fit in `u32`.
fn window_cap(max_buffer: usize) -> usize {
    let cap = (u32::MAX as usize).saturating_mul(2);
    max_buffer.min(cap) / PAGE_SIZE * PAGE_SIZE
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
    let cap = window_cap(max_buffer);
    if cap < PAGE_SIZE || file_len == 0 {
        return Vec::new();
    }
    let Some(file_end) = file_len.div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE) else { return Vec::new() };
    let align_down = |x: usize| x & !(PAGE_SIZE - 1);
    let align_up = |x: usize| x.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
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
fn finish_read(image: HostMem, file_len: usize, max: usize, data_start: usize, mmap_fallback: bool) -> Result<FileImage> {
    let shift = (8 - data_start % 8) % 8;
    let owned = |img: &HostMem| ReadOnlyBytes::Owned(img.as_slice::<u8>()[..file_len].to_vec().into_boxed_slice());
    let share = |windows, ds, raw, ro| FileImage {
        backing: Backing::Shared { windows, data_start: ds, ro, raw_data_start: raw },
        mapped: false,
        mmap_fallback,
        barriers_owned: Vec::new(),
    };
    if shift == 0 && image.len() <= max {
        let (ro, len) = (owned(&image), image.len());
        return Ok(share(vec![Window { storage: Arc::new(Storage::from_host_mem(image)?), origin: 0, len }], data_start, data_start, ro));
    }
    if let Some(n) = shift.checked_add(file_len) {
        let pages = n.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        if pages > 0 && pages <= max {
            let ro = owned(&image);
            let mut copy = HostMem::zeroed(n)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len].copy_from_slice(&image.as_slice::<u8>()[..file_len]);
            drop(image);
            let len = copy.len();
            return Ok(share(vec![Window { storage: Arc::new(Storage::from_host_mem(copy)?), origin: 0, len }], shift + data_start, data_start, ro));
        }
    }
    Ok(host_image(image, file_len, data_start, mmap_fallback, Vec::new()))
}

/// Mapped windows, or a shifted anonymous copy when unaligned (without PLE barriers) and fitting in `max`.
fn finish_mapped(
    file: &std::fs::File,
    ro: ReadOnlyMap,
    file_len: usize,
    max: usize,
    data_start: usize,
    spans: &[(usize, usize)],
    barriers: &[(usize, usize)],
) -> Result<FileImage> {
    if spans.is_empty() {
        return Ok(shared(Vec::new(), data_start, data_start, ro, true));
    }
    let shift = (8 - data_start % 8) % 8;
    if shift == 0 {
        let abs_spans = absolute_spans(data_start, file_len, spans);
        let abs_barriers = absolute_spans(data_start, file_len, barriers);
        let plans = plan_windows_with_barriers(file_len, max, &abs_spans, &abs_barriers);
        if !plans.is_empty() {
            return Ok(shared(map_windows(file, &plans)?, data_start, data_start, ro, true));
        }
        if abs_spans.is_empty() && !abs_barriers.is_empty() {
            return Ok(shared(Vec::new(), data_start, data_start, ro, true));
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
            return Ok(shared(vec![Window { storage, origin: 0, len }], shift + data_start, data_start, ro, false));
        }
    }
    Ok(shared(Vec::new(), data_start, data_start, ro, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metadata-only open of a file that cannot be mapped reads a growing prefix until the header parses, not the file.
    #[test]
    fn header_prefix_open_reads_only_what_the_header_needs() {
        let path = std::env::temp_dir().join(format!("rustymetal-prefix-{}.bin", std::process::id()));
        let len = 12usize << 20;
        let mut bytes = vec![0u8; len];
        bytes[..4].copy_from_slice(b"HEAD");
        bytes[(2 << 20)..(2 << 20) + 4].copy_from_slice(b"END!"); // the header ends at 2 MiB + 4
        std::fs::write(&path, &bytes).unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        let parse = |p: &[u8], total: usize| -> std::result::Result<(usize, usize), String> {
            assert_eq!(total, len);
            if p.len() >= (2 << 20) + 4 && &p[(2 << 20)..(2 << 20) + 4] == b"END!" { Ok(((2 << 20) + 4, p.len())) } else { Err("truncated".into()) }
        };
        let (img, seen) = FileImage::open_prefix(&path, &mut file, &parse).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(seen < len, "read {seen} of {len} bytes");
        assert!(!img.is_mapped());
        // a file whose header never parses is read up to its end, then refused
        let mut file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        assert!(FileImage::open_prefix(Path::new("x"), &mut file, &|_: &[u8], _| Err::<(usize, ()), _>("bad".to_string())).is_err());
    }

    /// A BF16 tensor past 8 GiB (second ~8 GiB window) keeps a buffer-local `u32` element offset.
    #[test]
    fn view_at_keeps_bfloat16_elements_in_u32_past_8_gib() {
        let page = PAGE_SIZE;
        let storage = Arc::new(Storage::from_host_mem(HostMem::zeroed(page).unwrap()).unwrap());
        let cap = window_cap(usize::MAX);
        assert!(cap <= (u32::MAX as usize) * 2, "window cap must keep esize=2 indices in u32: {cap}");
        // Metadata only: two ~8 GiB windows so the locate logic is exercised without allocating them.
        let window = |origin: usize| Window { storage: storage.clone(), origin, len: cap };
        let img = FileImage {
            backing: Backing::Shared {
                windows: vec![window(0), window(cap)],
                data_start: 0,
                ro: ReadOnlyBytes::Owned(Vec::new().into_boxed_slice()),
                raw_data_start: 0,
            },
            mapped: true,
            mmap_fallback: false,
            barriers_owned: Vec::new(),
        };
        let begin = cap + (1usize << 30); // past 8 GiB in the file, local offset 1 GiB
        assert!(begin > 8usize << 30, "begin must sit past 8 GiB");
        assert!(img.view_at(begin, begin + 4, 2).is_some(), "a BF16 range past 8 GiB is viewed in place");
        assert!(img.view_at(begin, begin + 4, 4).is_some(), "a u32 range past 8 GiB is viewed in place");
        // At the far end of a capped window the last BF16 element index is still u32::MAX; one past it copies.
        let mut img1 = img;
        if let Backing::Shared { windows, .. } = &mut img1.backing {
            windows.truncate(1);
            windows[0].len = (u32::MAX as usize) * 2;
        }
        assert!(img1.view_at(0, (u32::MAX as usize) * 2, 2).is_some(), "last u32 BF16 element is in range");
        assert!(img1.view_at(0, (u32::MAX as usize) * 2 + 2, 2).is_none(), "past u32 BF16 elements copies");
        // A single window no longer spans a 9 GiB offset (which would put BF16 past u32 indexing).
        assert!(img1.view_at(9usize << 30, (9usize << 30) + 4, 2).is_none(), "a 9 GiB offset is not inside the capped window");
    }

    /// Windows stay page-aligned and inside the cap. A span that fits is not cut; a span longer
    /// than the cap is not contained; a leading hole is not a window.
    #[test]
    fn windows_do_not_cut_a_span_that_fits() {
        let page = PAGE_SIZE;
        let cap = window_cap(usize::MAX);
        assert!(cap.is_multiple_of(page) && cap <= (u32::MAX as usize) * 2 && cap <= 1 << 33);
        assert!(cap > (1 << 33) - 2 * page, "the cap is just under 8 GiB, got {cap}");
        assert_eq!(window_cap(page - 1), 0);
        assert_eq!(window_cap(page + 10), page);
        let max = 2 * page;
        let file_len = 4 * page;
        let span = (page + 10, 3 * page - 10); // crosses the naive cut at 2 pages, fits in 2
        let w = plan_windows(file_len, max, &[span]);
        assert!(w.iter().all(|&(off, len)| off.is_multiple_of(page) && len.is_multiple_of(page) && len <= window_cap(max) && len > 0));
        assert!(w.iter().any(|&(off, len)| off <= span.0 && span.1 <= off + len), "span cut: {w:?}");
        assert!(w.iter().all(|&(off, _)| off > 0), "the leading hole is not a window: {w:?}");
        let big = (0, 3 * page);
        let cut = plan_windows(file_len, max, &[big]);
        assert!(cut.iter().all(|&(off, len)| !(off <= big.0 && big.1 <= off + len)), "oversized span was contained: {cut:?}");
        assert!(cut.is_empty(), "a span longer than the cap must not allocate a window: {cut:?}");
        // the earlier span ends on the page where the later one starts: both still fit
        let a = (10, page + 100);
        let b = (page + 200, 3 * page - 10);
        let both = plan_windows(file_len, max, &[a, b]);
        let holds = |s: (usize, usize)| both.iter().any(|&(off, len)| off <= s.0 && s.1 <= off + len);
        assert!(holds(a) && holds(b), "a shared page cut a span: {both:?}");
    }

    /// An oversized single-tensor span plans no window (read via `slice`); fitting neighbors still get windows.
    #[test]
    fn a_span_longer_than_the_cap_plans_no_window() {
        let page = PAGE_SIZE;
        let max = 2 * page;
        let cap = window_cap(max);
        assert_eq!(cap, 2 * page);
        let file_len = 8 * page;
        // one page over the cap (3 pages aligned), the only span in the file: empty `Vec`
        assert_eq!(plan_windows(file_len, max, &[(0, 3 * page - 1)]), Vec::<(usize, usize)>::new());
        assert_eq!(plan_windows(file_len, max, &[(page, 4 * page)]), Vec::<(usize, usize)>::new());
        // exactly the cap still fits (a window of its own)
        let fits = plan_windows(file_len, max, &[(page + 1, 3 * page)]);
        assert!(fits.iter().any(|&(off, len)| off <= page + 1 && 3 * page <= off + len), "{fits:?}");
        // an oversized span does not keep a fitting one from its window, nor add one of its own
        let w = plan_windows(file_len, max, &[(0, 3 * page), (5 * page, 6 * page)]);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].0 <= 5 * page && 6 * page <= w[0].0 + w[0].1, "{w:?}");
    }

    #[test]
    fn window_barriers_exclude_ple_pages_and_keep_neighbor_views() {
        let page = PAGE_SIZE;
        let file_len = 10 * page;
        let pre = (256, page + 512);
        let ple = (page + 512, 7 * page + 128);
        let post = (7 * page + 128, 9 * page);
        let w = plan_windows_with_barriers(file_len, usize::MAX, &[pre, post], &[ple]);
        assert_eq!(w.len(), 2, "barrier must split Metal windows around PLE: {w:?}");
        assert!(w[0].0 <= pre.0 && pre.1 <= w[0].0 + w[0].1, "pre span view lost: {w:?}");
        assert!(w[1].0 <= post.0 && post.1 <= w[1].0 + w[1].1, "post span view lost: {w:?}");
        let (hole_lo, hole_hi) = (2 * page, 7 * page);
        assert!(
            w.iter().all(|&(off, len)| off + len <= hole_lo || off >= hole_hi),
            "Metal window overlapped PLE interior pages [{hole_lo}, {hole_hi}): {w:?}"
        );
        assert!(plan_windows_with_barriers(file_len, usize::MAX, &[], &[ple]).is_empty());
    }

    #[test]
    fn unmapped_barriers_preserve_slices_and_reject_partial_overlap() {
        let path = std::env::temp_dir().join(format!("rustymetal-unmapped-ple-{}.bin", std::process::id()));
        let (ds, pre_b, post_b) = (64usize, vec![0xA5u8; 128], vec![0x3Eu8; 128]);
        let ple_b: Vec<u8> = (0..256).map(|i| (i as u8 ^ 0x5C) | 1).collect();
        let mut raw = vec![0x11u8; ds];
        raw.extend_from_slice(&pre_b);
        raw.extend_from_slice(&ple_b);
        raw.extend_from_slice(&post_b);
        std::fs::write(&path, &raw).unwrap();
        for fallback in [false, true] {
            let mut f = std::fs::File::open(&path).unwrap();
            let (img, ()) = FileImage::open_unmapped(&path, &mut f, usize::MAX, fallback, &|_, _| {
                Ok((ds, (), vec![(0, 128), (384, 512)], vec![(128, 384)]))
            }).unwrap();
            assert!(!img.is_mapped());
            assert_eq!((img.slice(0, 128).unwrap(), img.slice(384, 512).unwrap()), (pre_b.as_slice(), post_b.as_slice()));
            assert_eq!((img.slice(128, 384).unwrap(), img.slice(160, 224).unwrap()), (ple_b.as_slice(), &ple_b[32..96]));
            assert_eq!(img.bytes(128, 384).unwrap(), ple_b);
            let (PleSource::Owned(a), fb1) = img.ple_source(128, 384).unwrap() else { panic!("expected Owned") };
            let (PleSource::Owned(b), fb2) = img.ple_source(128, 384).unwrap() else { panic!("expected Owned") };
            assert!(fb1 == fallback && fb2 == fallback && Arc::ptr_eq(&a, &b) && &**a == ple_b.as_slice());
            assert_eq!(img.slice(128, 384).unwrap(), ple_b.as_slice());
            for (lo, hi) in [(64, 129), (0, 384), (383, 400), (128, 512), (64, 448), (200, 160)] {
                assert!(img.slice(lo, hi).is_err(), "expected error on [{lo}, {hi})");
            }
        }
        std::fs::remove_file(&path).ok();
    }
}
