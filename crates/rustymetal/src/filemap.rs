//! A weight file's bytes as GPU-visible storage, shared by the safetensors and GGUF readers.
//!
//! The file is mapped privately (copy-on-write) in page-aligned windows ([`HostMem::map_file_range`]).
//! Each window is at most `min(maxBufferLength, 8 GiB)` and is cut so a tensor that fits in one
//! window never straddles it. A tensor is an array over the window that contains it, at a
//! buffer-local element offset, so the kernels' 32-bit indices stay in range past the first
//! 8 GiB of the file (the cap is two bytes times `u32::MAX`, so a `u32` element index holds for
//! 1-byte and 2-byte elements such as BF16/F16 as well as for 4-byte words). If the data section does not start on an 8-byte boundary, the file is
//! copied once into page-aligned memory shifted so it does, when that copy fits in one buffer.
//! A tensor whose position is still not a multiple of its element size, or whose buffer-local
//! element range exceeds 32-bit indexing, or which no window contains whole, is copied on its own.
//!
//! Host-side byte slices ([`FileImage::slice`]) never borrow from a mutable [`Storage`] /
//! `metal::Buffer`; they borrow either from a separate hardware write-protected [`ReadOnlyMap`]
//! (sharing clean unified page-cache pages with zero physical RAM overhead) or from owned host
//! memory (`Backing::Host` / fallback byte box).
//!
//! Once a block-quantised tensor's bytes are repacked into their own storage, the loaders call
//! [`FileImage::release`] so the read-only view's resident pages of that range are dropped.

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::{HostMem, PAGE_SIZE, ReadOnlyMap};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether weight files are mapped (the default) or read into memory ([`set_map_weight_files`]).
static MAP_FILES: AtomicBool = AtomicBool::new(true);

/// Choose how weight files are opened from now on: `true` (the default) maps them privately, so tensors
/// are views of the page cache (resident on demand, evictable) and a file that is truncated, deleted from
/// a volume that goes away, or rewritten in place while a model is loaded raises `SIGBUS` (or changes the
/// weights) in the process; `false` (`--no-mmap`) reads each file into page-aligned anonymous memory once,
/// so nothing reads the file again after loading: use it for a network or removable volume, at the price of
/// the file's size in memory that the OS cannot drop. The CLIs call this once at startup.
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
    Mapped(ReadOnlyMap),
    Owned(Box<[u8]>),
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

/// An opened weight file. Byte ranges below are relative to the data section.
pub(crate) struct FileImage {
    backing: Backing,
    mapped: bool,
}

pub(crate) fn format_err(path: &Path, m: impl std::fmt::Display) -> Error {
    Error::Format(format!("{}: {m}", path.display()))
}

impl FileImage {
    /// Map (or read) `path` and run `parse` on the complete file bytes. `parse` returns the data
    /// section's start, whatever the format needs, and each tensor's `[begin, end)` in that
    /// section (so a window can be cut between tensors). Parse errors become `Error::Format`
    /// naming the file. `max` is the largest Metal buffer. `lazy` (a metadata-only open) maps the file even when
    /// [`set_map_weight_files`] is off: nothing is read beyond the header.
    pub(crate) fn open<T>(
        path: &Path,
        max: usize,
        lazy: bool,
        parse: impl Fn(&[u8], usize) -> std::result::Result<(usize, T, Vec<(usize, usize)>), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = std::fs::File::open(path).map_err(io)?;
        let read_all = !map_weight_files() && !lazy;
        if read_all {
            // `--no-mmap`: the file is read once into anonymous memory and kept as the host image the loaders copy
            // tensors out of: no mapping of the file exists, so nothing can fault on it later
            let (image, file_len) = HostMem::read_file(&mut file, 0)?;
            let (data_start, parsed, _) = parse(&image.as_slice::<u8>()[..file_len], file_len).map_err(|m| format_err(path, m))?;
            if data_start > file_len {
                return Err(past_end(path));
            }
            return Ok((FileImage { backing: Backing::Host { image, file_len, data_start }, mapped: false }, parsed));
        }
        let ro = match ReadOnlyMap::map_file(&file) {
            Ok(ro) => ro,
            Err(Error::InvalidArgument(m)) => return Err(format_err(path, m)),
            // e.g. a VM page size other than 16 KiB: read the file instead
            Err(Error::Unsupported(_)) if lazy => {
                return Self::open_prefix(path, &mut file, &|bytes, total| parse(bytes, total).map(|(ds, t, _)| (ds, t)));
            }
            Err(Error::Unsupported(_)) => {
                let (image, file_len) = HostMem::read_file(&mut file, 0)?;
                let (data_start, parsed, _) = parse(&image.as_slice::<u8>()[..file_len], file_len).map_err(|m| format_err(path, m))?;
                if data_start > file_len {
                    return Err(past_end(path));
                }
                return Ok((finish_read(image, file_len, max, data_start)?, parsed));
            }
            Err(e) => return Err(e),
        };
        let file_len = ro.as_bytes().len();
        let (data_start, parsed, spans) = parse(ro.as_bytes(), file_len).map_err(|m| format_err(path, m))?;
        if data_start > file_len {
            return Err(past_end(path));
        }
        Ok((finish_mapped(&file, ro, file_len, max, data_start, &spans)?, parsed))
    }

    /// A metadata-only open of a file that cannot be mapped (a VM page size other than 16 KiB): read a prefix, growing
    /// it until the header parses (`parse` gets the prefix and the file's length), never the whole file unless the
    /// header is that long. The image holds the prefix only: it is for reading the header, not tensors.
    fn open_prefix<T>(
        path: &Path,
        file: &mut std::fs::File,
        parse: &impl Fn(&[u8], usize) -> std::result::Result<(usize, T), String>,
    ) -> Result<(FileImage, T)> {
        let mut want = 1usize << 20;
        loop {
            let (image, n, file_len) = HostMem::read_prefix(file, want)?;
            match parse(&image.as_slice::<u8>()[..n], file_len) {
                Ok((data_start, parsed)) => {
                    return Ok((FileImage { backing: Backing::Host { image, file_len: n, data_start: data_start.min(n) }, mapped: false }, parsed));
                }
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
    pub(crate) fn array(
        &self,
        dt: Dtype,
        shape: &[usize],
        begin: usize,
        end: usize,
        device: Device,
    ) -> Result<Array> {
        if let Some((window, local)) = self.view_at(begin, end, dt.size()) {
            return Array::from_storage(window.storage.clone(), dt, shape, local / dt.size(), device);
        }
        let data = self.bytes(begin, end)?;
        let mut s = Storage::alloc(data.len())?;
        s.write(0, &data)?;
        Array::from_storage(Arc::new(s), dt, shape, 0, device)
    }

    /// Bytes `[begin, end)` as a `U32` array of `shape` viewing the mapped window in place (no copy), or `None`
    /// when the file is not mapped (a copy of the file: a view would keep the whole copy alive for the sake of
    /// its tensors), the range is not inside one window, or it is not 16-byte aligned (the quantised kernels
    /// load a super-block's header words as one 16-byte vector). The element offset is buffer-local, so it
    /// fits in `u32` for any window.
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

    /// Bytes `[begin, end)` as an `F16` raw-16-bit-carrier array of `shape` viewing the mapped
    /// window in place (no copy; used for verbatim 210-byte / 105-`u16` `Q6_K`), or `None` when
    /// the file is not mapped, the range is not inside one window, `end / 2 > MAX_ELEMENT`, or
    /// `local` is not 4-byte aligned (Metal `set_buffer` alignment; GGUF tensor bases are 32-byte
    /// aligned).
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
                (&image.as_slice::<u8>()[..*file_len], *data_start)
            }
        };
        let lo = ds
            .checked_add(begin)
            .ok_or_else(|| Error::Internal(format!("byte offset overflow at {begin}")))?;
        let hi = ds
            .checked_add(end)
            .ok_or_else(|| Error::Internal(format!("byte offset overflow at {end}")))?;
        bytes
            .get(lo..hi)
            .ok_or_else(|| Error::Internal(format!("byte range [{begin}, {end}) outside the file image")))
    }

    /// Drop the process's resident pages of bytes `[begin, end)` of the read-only file view once
    /// they have been copied elsewhere (a repacked quantised tensor). [`FileImage::slice`] keeps
    /// returning the same bytes (read again from the file); the shared storage that float tensors
    /// view is a separate mapping and is not touched. A no-op for an owned host image.
    pub(crate) fn release(&self, begin: usize, end: usize) {
        if let Some((m, off, len)) = self.release_target(begin, end) {
            m.release(off, len);
        }
    }

    /// The read-only view and its byte range that [`FileImage::release`] of `[begin, end)` would
    /// release (for worker threads: a [`ReadOnlyMap`] is `Sync`, a `FileImage` is not).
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

    /// Ask the kernel to read the whole file into the page cache ahead of use (`madvise(MADV_WILLNEED)`,
    /// asynchronous, sequential): a cold first token otherwise pages the weights in on demand, in the order
    /// the model touches them. A no-op for a file that was read into memory.
    pub(crate) fn prefetch(&self) {
        if let Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } = &self.backing {
            m.advise_willneed(*raw_data_start, m.as_bytes().len().saturating_sub(*raw_data_start));
        }
    }

    /// A copy of bytes `[begin, end)`.
    pub(crate) fn bytes(&self, begin: usize, end: usize) -> Result<Vec<u8>> {
        self.slice(begin, end).map(<[u8]>::to_vec)
    }
}

fn past_end(path: &Path) -> Error {
    Error::Internal(format!("{}: data section starts past the end of the file", path.display()))
}

fn shared(windows: Vec<Window>, data_start: usize, raw_data_start: usize, ro: ReadOnlyMap, mapped: bool) -> FileImage {
    FileImage {
        backing: Backing::Shared { windows, data_start, ro: ReadOnlyBytes::Mapped(ro), raw_data_start },
        mapped,
    }
}

/// Largest window: a page multiple ≤ `max_buffer` and ≤ 2·(2^32 − 1) bytes (~8 GiB), so a
/// buffer-local element index fits in `u32` for 1-, 2- and 4-byte elements (BF16/F16 need
/// `(local + n) / 2 <= u32::MAX`, which is what sets the cap; a 4-byte
/// [`FileImage::words_view`] index fit inside it with room to spare).
fn window_cap(max_buffer: usize) -> usize {
    let cap = (u32::MAX as usize).saturating_mul(2);
    max_buffer.min(cap) / PAGE_SIZE * PAGE_SIZE
}

/// Page-aligned `(file_offset, length)` windows. Each length is ≤ [`window_cap`]. A span that
/// fits in one window is never cut: the next window starts at that span's page, overlapping the
/// previous by one page when an earlier span shares it. A span whose page-aligned length exceeds
/// the cap can never be held by a window (`locate` returns `None` and the caller copies it from
/// `ro`), so it is dropped before planning: a file whose only span is that long gets no window
/// (no Metal buffer) at all. Windows that contain no span are omitted, so a leading hole is not
/// a buffer.
fn plan_windows(file_len: usize, max_buffer: usize, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let cap = window_cap(max_buffer);
    if cap < PAGE_SIZE || file_len == 0 {
        return Vec::new();
    }
    let Some(file_end) = file_len.div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE) else { return Vec::new() };
    let align_down = |x: usize| x & !(PAGE_SIZE - 1);
    let align_up = |x: usize| x.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
    let spans: Vec<(usize, usize)> = spans
        .iter()
        .copied()
        .filter(|&(b, e)| align_up(e).saturating_sub(align_down(b)) <= cap)
        .collect();
    if spans.is_empty() {
        return Vec::new();
    }
    let mut windows = Vec::new();
    let mut start = 0usize;
    while start < file_end {
        let limit = start.saturating_add(cap).min(file_end);
        let mut end = limit;
        let mut next = limit;
        // A span that crosses `limit` but fits in a window of its own starts the next window
        // at its page. If an earlier span shares that page, this window ends at that span's
        // page (one page of overlap) instead of cutting either tensor.
        if let Some(&(b, e)) = spans.iter().filter(|&&(b, e)| b < end && e > end).min_by_key(|&&(b, _)| b) {
            let lo = align_down(b);
            let hi = align_up(e.min(file_len));
            if hi > lo && hi - lo <= cap && lo > start {
                match spans.iter().filter(|&&(sb, se)| sb < lo && se > lo).map(|&(_, se)| align_up(se)).max() {
                    None => {
                        end = lo;
                        next = lo;
                    }
                    Some(tail) if tail > lo && tail <= limit => {
                        end = tail;
                        next = lo;
                    }
                    Some(_) => {}
                }
            }
        }
        if end <= start || next <= start {
            break;
        }
        windows.push((start, end - start));
        start = next;
    }
    windows.into_iter().filter(|&(off, len)| spans.iter().any(|&(b, e)| b < off.saturating_add(len) && e > off)).collect()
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
fn finish_read(image: HostMem, file_len: usize, max: usize, data_start: usize) -> Result<FileImage> {
    let shift = (8 - data_start % 8) % 8;
    let owned = |img: &HostMem| ReadOnlyBytes::Owned(img.as_slice::<u8>()[..file_len].to_vec().into_boxed_slice());
    let share = |windows, data_start, raw, ro| FileImage { backing: Backing::Shared { windows, data_start, ro, raw_data_start: raw }, mapped: false };
    if shift == 0 && image.len() <= max {
        let ro = owned(&image);
        let len = image.len();
        let storage = Arc::new(Storage::from_host_mem(image)?);
        return Ok(share(vec![Window { storage, origin: 0, len }], data_start, data_start, ro));
    }
    if let Some(n) = shift.checked_add(file_len) {
        let pages = n.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        if pages > 0 && pages <= max {
            let ro = owned(&image);
            let mut copy = HostMem::zeroed(n)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len].copy_from_slice(&image.as_slice::<u8>()[..file_len]);
            drop(image);
            let len = copy.len();
            let storage = Arc::new(Storage::from_host_mem(copy)?);
            return Ok(share(vec![Window { storage, origin: 0, len }], shift + data_start, data_start, ro));
        }
    }
    Ok(FileImage { backing: Backing::Host { image, file_len, data_start }, mapped: false })
}

/// Windows for a mapped file, or one shifted anonymous copy when the data section is not
/// 8-byte aligned and that copy fits in `max`. No Metal buffer when nothing fits: slices
/// still come from `ro`.
fn finish_mapped(file: &std::fs::File, ro: ReadOnlyMap, file_len: usize, max: usize, data_start: usize, spans: &[(usize, usize)]) -> Result<FileImage> {
    let shift = (8 - data_start % 8) % 8;
    if shift == 0 {
        let plans = plan_windows(file_len, max, &absolute_spans(data_start, file_len, spans));
        if !plans.is_empty() {
            return Ok(shared(map_windows(file, &plans)?, data_start, data_start, ro, true));
        }
    } else if let Some(n) = shift.checked_add(file_len) {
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

    /// A BF16 tensor past 8 GiB in the file (second ~8 GiB window) still resolves to a
    /// buffer-local `u32` element offset, so `view_at` returns `Some` (a view) rather than
    /// falling back to a copy; a single window longer than `window_cap` would not fit
    /// (`9 GiB / 2 > u32::MAX`), which is why the cap is `2 · u32::MAX` bytes.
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

    /// A single span longer than the window cap (a >cap single-tensor shard) plans no window at
    /// all: `locate` could never match it, so it would only allocate an unused Metal buffer; the
    /// caller reads it through `ReadOnlyMap` (`slice`). A fitting span beside it still gets a window.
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
}
