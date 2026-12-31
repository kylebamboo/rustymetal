//! Multi-shard (`*-00001-of-0000N.gguf`) GGUF opener supporting 0-tensor metadata-only Shard 1
//! checkpoints and absent/overridden PLE-only split shards (`--ple`).

use super::parse::parse_with;
use super::{Gguf, Header, header_usize};
use crate::filemap::FileImage;
use crate::offload::OffloadOptions;
use crate::{Device, Error, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Parse `<stem>-00001-of-<count:05>.<ext>` on shard 1 of a split GGUF, returning `(dir, stem, ext)`.
pub(super) fn split_shard1_parts(path: &Path, count: usize) -> Result<(PathBuf, String, String)> {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Format(format!("non-UTF-8 GGUF filename: {}", path.display())))?;
    let (base, ext) = fname
        .rsplit_once('.')
        .filter(|(_, e)| e.eq_ignore_ascii_case("gguf"))
        .ok_or_else(|| {
            Error::Format(format!(
                "GGUF split.count is {count}, expected shard 1 filename ending with -00001-of-{count:05}.gguf: {}",
                path.display()
            ))
        })?;
    let suffix = format!("-00001-of-{count:05}");
    let stem = base.strip_suffix(&suffix).filter(|s| !s.is_empty()).ok_or_else(|| {
        Error::Format(format!(
            "GGUF split.count is {count}, expected shard 1 filename ending with {suffix}.{ext}: {}",
            path.display()
        ))
    })?;
    let dir = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
    Ok((dir, stem.to_string(), ext.to_string()))
}

fn infer_zero_tensor_split_count(path: &Path) -> Option<usize> {
    let fname = path.file_name()?.to_str()?;
    let (base, ext) = fname.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let idx = base.rfind("-00001-of-")?;
    if idx == 0 {
        return None;
    }
    let count: usize = base[idx + "-00001-of-".len()..].parse().ok()?;
    if count <= 1 {
        return None;
    }
    let stem = &base[..idx];
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let sib2 = dir.join(format!("{stem}-00002-of-{count:05}.{ext}"));
    sib2.is_file().then_some(count)
}

/// Upper bound on bytes read by header-only non-mmap GGUF inspection (`64 MiB`).
pub(crate) const MAX_GGUF_HEADER_BYTES: usize = 64 << 20;

/// Read the structural directory within the caller's header budget. Payload validation
/// is separate so the open planner can check split metadata and embedding eligibility first.
pub(super) fn read_header_directory(
    f: &mut std::fs::File,
    path: &Path,
    max_bytes: usize,
) -> Result<(Header, usize)> {
    use std::io::{Seek as _, SeekFrom};
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(crate::filemap::format_err(path, "expected a regular GGUF file"));
    }
    let total = usize::try_from(meta.len())
        .map_err(|_| crate::filemap::format_err(path, "file length overflows usize"))?;
    f.seek(SeekFrom::Start(0)).map_err(io)?;
    let header = super::parse::read_file_directory(f, total.min(max_bytes))
        .map_err(|m| crate::filemap::format_err(path, m))?;
    Ok((header, total))
}

/// Parse only the GGUF header from an already-open file within the caller's byte budget.
/// Returns the header and file length from the same open file descriptor.
pub(super) fn parse_header_from_open_file_bounded(
    f: &mut std::fs::File,
    path: &Path,
    max_bytes: usize,
) -> Result<(Header, u64)> {
    let (mut header, total) = read_header_directory(f, path, max_bytes)?;
    super::parse::validate_payload(&mut header, total)
        .map_err(|m| crate::filemap::format_err(path, m))?;
    Ok((header, total as u64))
}

/// Parse only the GGUF header of `path` using plain [`std::fs::File`] reads (zero `mmap`,
/// zero Metal device/context initialisation, bounded by `max_bytes`, non-blocking open on Unix).
pub(crate) fn parse_header_from_file_bounded(path: &Path, max_bytes: usize) -> Result<Header> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut f = crate::filemap::open_file_nonblocking(path).map_err(io)?;
    parse_header_from_open_file_bounded(&mut f, path, max_bytes).map(|(h, _)| h)
}

/// Upper bound on sibling shard count scanned by bounded header-only preflight inspection.
pub(crate) const MAX_PRECHECK_SPLIT_SHARDS: usize = 1024;

/// Result of bounded header-only split-GGUF sibling discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SplitSiblingsOutcome {
    /// Complete sibling shard list (`2..=split.count`, empty if single-file or invalid header).
    Complete(Vec<PathBuf>),
    /// `split.count` exceeded `max_shards`; `found` contains the bounded prefix so known overlaps
    /// still report the pinned overlap diagnostic while callers fail closed for unknown identities.
    Incomplete { found: Vec<PathBuf>, reason: String },
}

/// Bounded sibling shard enumeration distinguishing a complete sibling list from an over-cap
/// `split.count` so fail-closed validators never treat truncated discovery as disjoint.
pub(crate) fn split_sibling_paths_bounded(
    path: &Path,
    header: &Header,
    max_shards: usize,
) -> SplitSiblingsOutcome {
    if header_usize(header, "split.no").ok().flatten().is_some_and(|n| n > 0) {
        return SplitSiblingsOutcome::Complete(Vec::new());
    }
    let mut split_count = match header_usize(header, "split.count") {
        Ok(v) => v,
        Err(_) => return SplitSiblingsOutcome::Complete(Vec::new()),
    };
    if split_count == Some(0) {
        return SplitSiblingsOutcome::Complete(Vec::new());
    }
    if split_count.is_none() && header.tensors.is_empty() {
        split_count = infer_zero_tensor_split_count(path);
    }
    let Some(count) = split_count.filter(|&c| c > 1) else {
        return SplitSiblingsOutcome::Complete(Vec::new());
    };
    let Ok((dir, stem, ext)) = split_shard1_parts(path, count) else {
        return SplitSiblingsOutcome::Complete(Vec::new());
    };
    if count > max_shards {
        let limit = max_shards.max(1);
        let found = (1..limit)
            .map(|s| dir.join(format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1)))
            .collect();
        return SplitSiblingsOutcome::Incomplete {
            found,
            reason: format!(
                "GGUF split.count ({count}) exceeds {max_shards}-shard pre-load discovery budget"
            ),
        };
    }
    let found = (1..count)
        .map(|s| dir.join(format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1)))
        .collect();
    SplitSiblingsOutcome::Complete(found)
}

/// Enumerate sibling shard paths (`2..=split.count`) for a shard-1 GGUF header without opening or
/// mapping any files. Returns empty for single-file GGUFs, non-shard-1 headers, or invalid counts.
pub(crate) fn split_sibling_paths(path: &Path, header: &Header) -> Vec<PathBuf> {
    match split_sibling_paths_bounded(path, header, MAX_PRECHECK_SPLIT_SHARDS) {
        SplitSiblingsOutcome::Complete(paths) => paths,
        SplitSiblingsOutcome::Incomplete { .. } => Vec::new(),
    }
}

fn open_shard_image(path: &Path, max: usize, header_only: bool) -> Result<(FileImage, Header)> {
    FileImage::open_with_barriers(path, max, header_only, |file, total| {
        let h = parse_with(file, total)?;
        if max == 0 {
            return Ok((h.data_start, h, Vec::new(), Vec::new()));
        }
        let (mut spans, mut barriers) = (Vec::with_capacity(h.tensors.len()), Vec::new());
        for t in &h.tensors {
            let r = (t.offset, t.offset.saturating_add(t.nbytes));
            if crate::ple_store::is_ple_table_tensor_name(&t.name) {
                barriers.push(crate::filemap::OpenBarrier::host_table(r.0, r.1));
            } else {
                spans.push(r);
            }
        }
        Ok((h.data_start, h, spans, barriers))
    })
}

pub(super) fn open_gguf_inner(
    path: &Path,
    device: Device,
    max: usize,
    header_only: bool,
    offload: Option<&OffloadOptions>,
) -> Result<Gguf> {
    let (image0, mut header) = open_shard_image(path, max, header_only)?;
    let (split_count, mut split_total) = primary_split_meta(path, &header)?;
    let mut images = vec![image0];
    let mut shard_files = vec![(path.to_path_buf(), header.data_start)];
    let mut tensor_shard = vec![0usize; header.tensors.len()];
    let by_key = header
        .metadata
        .iter()
        .enumerate()
        .map(|(i, (k, _))| (k.clone(), i))
        .collect();
    let mut by_name: HashMap<String, usize> = header
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    let mut first_missing: Option<usize> = None;
    let mut skipped_ple_tensors = 0usize;

    if let Some(count) = split_count.filter(|&c| c > 1) {
        let ple_overrides = match offload.filter(|o| !o.ple_shards().is_empty()) {
            Some(o) => {
                let ple_only = OffloadOptions {
                    ple_shard: o.ple_shard.clone(),
                    extra_ple_shards: o.extra_ple_shards.clone(),
                    ..OffloadOptions::default()
                };
                Some(crate::ple_store::resolve_external_overrides(&ple_only, None)?)
            }
            None => None,
        };
        for (s, sib_path) in split_siblings(path, count)? {
            if !sib_path.is_file() {
                if ple_overrides.is_some() {
                    first_missing = first_missing.or(Some(s + 1));
                    continue;
                }
                return Err(missing_shard(&sib_path, s, count));
            }
            let (sib_img, sib_hdr) = if let Some(ref ov) = ple_overrides
                && !header_only
            {
                let (_, hdr_only) = open_shard_image(&sib_path, 0, true)?;
                if !hdr_only.tensors.is_empty()
                    && hdr_only.tensors.iter().all(|t| {
                        crate::ple_store::ple_only_tensor_table_id(&t.name)
                            .is_some_and(|tid| ov.contains_key(&tid))
                    })
                {
                    validate_sibling_split_meta(&sib_path, &hdr_only, s, count, &mut split_total)?;
                    skipped_ple_tensors += hdr_only.tensors.len();
                    continue;
                }
                open_shard_image(&sib_path, max, false)?
            } else {
                open_shard_image(&sib_path, max, header_only)?
            };
            validate_sibling_split_meta(&sib_path, &sib_hdr, s, count, &mut split_total)?;
            let shard_idx = images.len();
            images.push(sib_img);
            shard_files.push((sib_path, sib_hdr.data_start));
            for t in sib_hdr.tensors {
                let idx = header.tensors.len();
                if by_name.insert(t.name.clone(), idx).is_some() {
                    return Err(duplicate_tensor(&t.name));
                }
                header.tensors.push(t);
                tensor_shard.push(shard_idx);
            }
        }
        if let (Some(missing_1based), Some(ov)) = (first_missing, &ple_overrides) {
            let adj_total = split_total.map(|w| w.saturating_sub(skipped_ple_tensors));
            crate::ple_store::validate_absent_ple_split(
                missing_1based,
                count,
                adj_total,
                &header.tensors,
                ov,
            )?;
        }
    }
    if first_missing.is_none() {
        check_split_total(split_total, header.tensors.len() + skipped_ple_tensors, images.len())?;
    }
    let g = Gguf {
        header, images, shard_files, tensor_shard, by_key, by_name, device,
        mtp_skipped: false, embed_barrier_active: false,
        physical_layers: 0, block_count: 0,
    };
    if !header_only && crate::filemap::prefetch_weight_files() {
        g.prefetch_weights();
    }
    Ok(g)
}

/// Read the primary header and validate the split set without mapping any tensor files.
/// Keep only the names of sibling tensors across reads, with a fixed budget for that index.
pub(crate) fn validate_split_headers(path: &Path) -> Result<Header> {
    let mut open_legacy = |_name: &str, full: &Path| crate::filemap::open_file_nonblocking(full);
    read_split_headers_with_opener(path, false, &mut open_legacy, None)
}

/// Read and validate the tensor directory of every shard without mapping the file.
/// Preserves legacy symlink compatibility for existing callers (`vision`, `audio`, `preflight::mod`).
pub(crate) fn read_split_tensor_header(path: &Path) -> Result<Header> {
    let mut open_legacy = |_name: &str, full: &Path| crate::filemap::open_file_nonblocking(full);
    read_split_headers_with_opener(path, true, &mut open_legacy, None)
}

/// Strict pinned-parent [`read_split_tensor_header`] (`CheckpointDir` + `O_NOFOLLOW` regular-file
/// opens throughout) with an optional deterministic callback invoked immediately after reading the
/// primary shard (used by `preflight::check` and confinement replacement tests).
pub(crate) fn read_split_tensor_header_strict_hooked(
    path: &Path,
    after_primary: Option<&mut dyn FnMut()>,
) -> Result<Header> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pinned = kernels::metal::sys::fs::CheckpointDir::open(parent)
        .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    let mut open_pinned = |name: &str, _full: &Path| pinned.open_regular(name);
    read_split_headers_with_opener(path, true, &mut open_pinned, after_primary)
}

/// Unmapped single- or multi-shard GGUF handle returned by [`open_split_files_unmapped`].
pub(crate) struct UnmappedSplitGguf {
    pub(crate) header: Header,
    pub(crate) files: Vec<(PathBuf, std::fs::File)>,
    pub(crate) locations: Vec<(usize, usize)>,
}

/// Open a single-file or multi-shard GGUF without creating any `FileImage` or `mmap` mapping.
pub(crate) fn open_split_files_unmapped(path: &Path) -> Result<UnmappedSplitGguf> {
    let open = |p: &Path| {
        crate::filemap::open_file_nonblocking(p)
            .map_err(|e| Error::Io(format!("{}: {e}", p.display())))
    };
    let mut file0 = open(path)?;
    let (mut header, _) = super::parse_header_from_open_file(&mut file0, path)?;
    let (split_count, mut split_total) = primary_split_meta(path, &header)?;

    let mut files = vec![(path.to_path_buf(), file0)];
    let mut locations = Vec::with_capacity(header.tensors.len());
    let mut by_name = HashSet::with_capacity(header.tensors.len());
    for t in &header.tensors {
        let off = header.data_start.checked_add(t.offset).ok_or_else(|| {
            Error::Format(format!("{}: tensor {:?} file offset overflows", path.display(), t.name))
        })?;
        locations.push((0usize, off));
        by_name.insert(t.name.clone());
    }

    if let Some(count) = split_count.filter(|&c| c > 1) {
        for (s, sib_path) in split_siblings(path, count)? {
            if !sib_path.is_file() {
                return Err(missing_shard(&sib_path, s, count));
            }
            let mut sib_file = open(&sib_path)?;
            let (sib_hdr, _) = super::parse_header_from_open_file(&mut sib_file, &sib_path)?;
            validate_sibling_split_meta(&sib_path, &sib_hdr, s, count, &mut split_total)?;
            let shard_idx = files.len();
            files.push((sib_path.clone(), sib_file));
            for t in sib_hdr.tensors {
                if !by_name.insert(t.name.clone()) {
                    return Err(duplicate_tensor(&t.name));
                }
                let off = sib_hdr.data_start.checked_add(t.offset).ok_or_else(|| {
                    Error::Format(format!(
                        "{}: tensor {:?} file offset overflows",
                        sib_path.display(),
                        t.name
                    ))
                })?;
                locations.push((shard_idx, off));
                header.tensors.push(t);
            }
        }
    }
    check_split_total(split_total, header.tensors.len(), files.len())?;
    Ok(UnmappedSplitGguf { header, files, locations })
}

fn infer_zero_tensor_split_count_with_opener(
    path: &Path,
    open_shard: &mut dyn FnMut(&str, &Path) -> std::io::Result<std::fs::File>,
) -> Option<usize> {
    let fname = path.file_name()?.to_str()?;
    let (base, ext) = fname.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let idx = base.rfind("-00001-of-")?;
    if idx == 0 {
        return None;
    }
    let count: usize = base[idx + "-00001-of-".len()..].parse().ok()?;
    if count <= 1 {
        return None;
    }
    let stem = &base[..idx];
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let sib2_name = format!("{stem}-00002-of-{count:05}.{ext}");
    let sib2_path = dir.join(&sib2_name);
    open_shard(&sib2_name, &sib2_path).ok().map(|_| count)
}

fn read_split_headers_with_opener(
    path: &Path,
    include_sibling_tensors: bool,
    open_shard: &mut dyn FnMut(&str, &Path) -> std::io::Result<std::fs::File>,
    after_primary: Option<&mut dyn FnMut()>,
) -> Result<Header> {
    let primary_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Format(format!("non-UTF-8 GGUF filename: {}", path.display())))?;
    let mut primary_file = open_shard(primary_name, path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let (mut header, _) =
        parse_header_from_open_file_bounded(&mut primary_file, path, MAX_GGUF_HEADER_BYTES)?;
    if let Some(cb) = after_primary {
        cb();
    }
    let split_no = header_usize(&header, "split.no")?;
    let mut count_opt = header_usize(&header, "split.count")?;
    let mut total = header_usize(&header, "split.tensors.count")?;
    if count_opt == Some(0) {
        return Err(Error::Format("GGUF metadata: split.count must be positive".into()));
    }
    if let Some(no) = split_no.filter(|&n| n > 0) {
        let shard = (no as u128) + 1;
        let msg = match count_opt {
            Some(c) if no < c => format!(
                "GGUF split shard {shard} of {c}: open shard 1 (*-00001-of-{c:05}.gguf) instead"
            ),
            Some(c) => {
                return Err(Error::Format(format!(
                    "GGUF metadata: split.no {no} >= split.count {c}"
                )));
            }
            None => format!("GGUF split shard {shard}: open shard 1 instead"),
        };
        return Err(Error::InvalidArgument(msg));
    }
    if count_opt.is_none() && header.tensors.is_empty() {
        count_opt = infer_zero_tensor_split_count_with_opener(path, open_shard);
    }
    let count = count_opt.unwrap_or(1);
    if count > MAX_PRECHECK_SPLIT_SHARDS {
        return Err(Error::Format(format!(
            "GGUF metadata: split.count {count} exceeds {MAX_PRECHECK_SPLIT_SHARDS} shard limit"
        )));
    }
    if count == 1 {
        check_split_total(total, header.tensors.len(), 1)?;
        return Ok(header);
    }

    let mut names = HashSet::new();
    let mut index_bytes = 0;
    for tensor in &header.tensors {
        insert_split_name(&mut names, &mut index_bytes, tensor.name.clone())?;
    }
    let (dir, stem, ext) = split_shard1_parts(path, count)?;
    for s in 1..count {
        let sib_name = format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1);
        let sib_path = dir.join(&sib_name);
        let mut sib_file = open_shard(&sib_name, &sib_path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                missing_shard(&sib_path, s, count)
            } else {
                Error::Io(format!("{}: {e}", sib_path.display()))
            }
        })?;
        let (sibling, _) = parse_header_from_open_file_bounded(
            &mut sib_file,
            &sib_path,
            MAX_GGUF_HEADER_BYTES,
        )?;
        validate_sibling_split_meta(&sib_path, &sibling, s, count, &mut total)?;
        for tensor in sibling.tensors {
            if include_sibling_tensors {
                insert_split_name(&mut names, &mut index_bytes, tensor.name.clone())?;
                header.tensors.push(tensor);
            } else {
                insert_split_name(&mut names, &mut index_bytes, tensor.name)?;
            }
        }
    }
    check_split_total(total, names.len(), count)?;
    Ok(header)
}

const MAX_INDEX_BYTES: usize = 64 << 20;

pub(super) fn insert_split_name(names: &mut HashSet<String>, index_bytes: &mut usize, name: String) -> Result<()> {
    if names.contains(&name) {
        return Err(duplicate_tensor(&name));
    }
    let bytes = *index_bytes + name.len() + size_of::<String>();
    if bytes > MAX_INDEX_BYTES {
        return Err(Error::Format("GGUF split tensor name index exceeds 67108864 bytes".into()));
    }
    names.insert(name);
    *index_bytes = bytes;
    Ok(())
}

/// Validate header-only entry to a single-file model or the first shard of a split model.
pub(crate) fn validate_primary_header(path: &Path, h: &Header) -> Result<()> {
    let (count, _) = primary_split_meta(path, h)?;
    if let Some(count) = count.filter(|&count| count > 1) {
        split_shard1_parts(path, count)?;
    }
    Ok(())
}

/// Classify both explicit split members and the loader's inferred zero-tensor primary.
pub(crate) fn is_split_model(path: &Path, header: &Header) -> Result<bool> {
    let no = header_usize(header, "split.no")?.unwrap_or(0);
    let count = header_usize(header, "split.count")?;
    if no > 0 || count.is_some_and(|n| n > 1) {
        return Ok(true);
    }
    if count == Some(0) {
        primary_split_meta(path, header)?;
    }
    Ok(count.is_none() && header.tensors.is_empty() && infer_zero_tensor_split_count(path).is_some())
}

pub(super) fn primary_split_meta(path: &Path, header: &Header) -> Result<(Option<usize>, Option<usize>)> {
    let split_no = header_usize(header, "split.no")?;
    let mut split_count = header_usize(header, "split.count")?;
    let split_total = header_usize(header, "split.tensors.count")?;
    if split_count == Some(0) {
        return Err(Error::Format("GGUF metadata: split.count must be positive".into()));
    }
    if let Some(no) = split_no.filter(|&n| n > 0) {
        let shard = (no as u128) + 1;
        let msg = match split_count {
            Some(c) if no < c => format!(
                "GGUF split shard {shard} of {c}: open shard 1 (*-00001-of-{c:05}.gguf) instead"
            ),
            Some(c) => return Err(Error::Format(format!("GGUF metadata: split.no {no} >= split.count {c}"))),
            None => format!("GGUF split shard {shard}: open shard 1 instead"),
        };
        return Err(Error::InvalidArgument(msg));
    }
    if split_count.is_none() && header.tensors.is_empty() {
        split_count = infer_zero_tensor_split_count(path);
    }
    Ok((split_count, split_total))
}

pub(super) fn split_siblings(path: &Path, count: usize) -> Result<impl Iterator<Item = (usize, PathBuf)>> {
    let (dir, stem, ext) = split_shard1_parts(path, count)?;
    Ok((1..count).map(move |s| {
        (s, dir.join(format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1)))
    }))
}

pub(super) fn missing_shard(path: &Path, s: usize, count: usize) -> Error {
    Error::Io(format!("missing GGUF split shard {} of {count}: {}", s + 1, path.display()))
}

fn duplicate_tensor(name: &str) -> Error {
    Error::Format(format!("duplicate tensor {name:?} across GGUF split shards"))
}

pub(super) fn check_split_total(want: Option<usize>, found: usize, shards: usize) -> Result<()> {
    if let Some(want) = want && found != want {
        return Err(Error::Format(format!(
            "GGUF metadata: split.tensors.count is {want}, found {found} tensors across {shards} shard(s)"
        )));
    }
    Ok(())
}

pub(super) fn validate_sibling_split_meta(
    sib_path: &Path,
    sib_hdr: &Header,
    s: usize,
    count: usize,
    split_total: &mut Option<usize>,
) -> Result<()> {
    let sib_no = header_usize(sib_hdr, "split.no")?.ok_or_else(|| {
        Error::Format(format!("GGUF shard {} missing split.no metadata", sib_path.display()))
    })?;
    if sib_no != s {
        return Err(Error::Format(format!(
            "GGUF shard {} has split.no {sib_no} (expected {s})",
            sib_path.display()
        )));
    }
    let sib_cnt = header_usize(sib_hdr, "split.count")?.ok_or_else(|| {
        Error::Format(format!("GGUF shard {} missing split.count metadata", sib_path.display()))
    })?;
    if sib_cnt != count {
        return Err(Error::Format(format!(
            "GGUF shard {} has split.count {sib_cnt} (expected {count})",
            sib_path.display()
        )));
    }
    if let Some(got) = header_usize(sib_hdr, "split.tensors.count")? {
        match *split_total {
            Some(want) if got != want => {
                return Err(Error::Format(format!(
                    "GGUF shard {} has split.tensors.count {got} (expected {want})",
                    sib_path.display()
                )));
            }
            None => *split_total = Some(got),
            Some(_) => {}
        }
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_header_name_index_accepts_exact_limit_and_rejects_growth() -> Result<()> {
        let mut names = HashSet::new();
        let mut bytes = MAX_INDEX_BYTES - size_of::<String>() - 1;
        insert_split_name(&mut names, &mut bytes, "a".to_owned())?;
        assert_eq!(bytes, MAX_INDEX_BYTES);
        assert!(matches!(
            insert_split_name(&mut names, &mut bytes, "b".to_owned()),
            Err(Error::Format(s)) if s == "GGUF split tensor name index exceeds 67108864 bytes"
        ));
        assert_eq!(names.len(), 1);
        assert_eq!(bytes, MAX_INDEX_BYTES);
        Ok(())
    }
}
