//! Multi-shard (`*-00001-of-0000N.gguf`) GGUF opener supporting 0-tensor metadata-only Shard 1
//! checkpoints and absent/overridden PLE-only split shards (`--ple`).

use super::parse::parse_with;
use super::{Gguf, Header, header_usize, parse_header_from_file};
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

/// Parse only the GGUF header from an already-open [`std::fs::File`] using plain reads
/// (zero `mmap`, zero Metal device/context initialisation, bounded by `max_bytes`). Rewinds `f`
/// to offset 0 before reading and returns `(header, file_len)` from the same open file descriptor.
pub(crate) fn parse_header_from_open_file_bounded(
    f: &mut std::fs::File,
    path: &Path,
    max_bytes: usize,
) -> Result<(Header, u64)> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Format(format!("{}: expected a regular GGUF file", path.display())));
    }
    let file_len = meta.len();
    let total = usize::try_from(file_len)
        .map_err(|_| Error::Format(format!("{}: file length overflows usize", path.display())))?;
    f.seek(SeekFrom::Start(0)).map_err(io)?;
    let cap = total.min(max_bytes);
    let mut want = if cap == 0 { 0 } else { (1usize << 20).min(cap).max(1) };
    let mut buf = Vec::new();
    loop {
        let need = want.saturating_sub(buf.len());
        if need > 0 {
            let before = buf.len();
            f.by_ref().take(need as u64).read_to_end(&mut buf).map_err(io)?;
            if buf.len() == before && buf.len() < want {
                // File shrunk or EOF reached early; let parser report exact truncation error.
                return parse_with(&buf, total)
                    .map(|h| (h, file_len))
                    .map_err(|m| Error::Format(format!("{}: {m}", path.display())));
            }
        }
        match parse_with(&buf, total) {
            Ok(h) => return Ok((h, file_len)),
            Err(m) if buf.len() >= cap => {
                return Err(Error::Format(format!("{}: {m}", path.display())));
            }
            Err(_) => {
                want = want.saturating_mul(4).min(cap);
            }
        }
    }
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
                barriers.push(crate::filemap::OpenBarrier::host_ple(r.0, r.1));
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
    let g = Gguf { header, images, shard_files, tensor_shard, by_key, by_name, device };
    if !header_only && crate::filemap::prefetch_weight_files() {
        g.prefetch_weights();
    }
    Ok(g)
}

/// Read the primary header and validate the split set without mapping any tensor files.
/// Keep only the names of sibling tensors across reads, with a fixed budget for that index.
pub(crate) fn validate_split_headers(path: &Path) -> Result<Header> {
    read_split_headers(path, false)
}

/// Read and validate the tensor directory of every shard without mapping the file.
pub(crate) fn read_split_tensor_header(path: &Path) -> Result<Header> {
    read_split_headers(path, true)
}

fn read_split_headers(path: &Path, include_sibling_tensors: bool) -> Result<Header> {
    let mut header = parse_header_from_file(path)?;
    let (count, mut total) = primary_split_meta(path, &header)?;
    let count = count.unwrap_or(1);
    if count == 1 {
        check_split_total(total, header.tensors.len(), 1)?;
        return Ok(header);
    }

    let mut names = HashSet::new();
    let mut index_bytes = 0;
    for tensor in &header.tensors {
        insert_split_name(&mut names, &mut index_bytes, tensor.name.clone())?;
    }
    for (s, sib_path) in split_siblings(path, count)? {
        if !sib_path.is_file() {
            return Err(missing_shard(&sib_path, s, count));
        }
        let sibling = parse_header_from_file(&sib_path)?;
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

fn insert_split_name(names: &mut HashSet<String>, index_bytes: &mut usize, name: String) -> Result<()> {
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

fn primary_split_meta(path: &Path, header: &Header) -> Result<(Option<usize>, Option<usize>)> {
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

fn split_siblings(path: &Path, count: usize) -> Result<impl Iterator<Item = (usize, PathBuf)>> {
    let (dir, stem, ext) = split_shard1_parts(path, count)?;
    Ok((1..count).map(move |s| {
        (s, dir.join(format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1)))
    }))
}

fn missing_shard(path: &Path, s: usize, count: usize) -> Error {
    Error::Io(format!("missing GGUF split shard {} of {count}: {}", s + 1, path.display()))
}

fn duplicate_tensor(name: &str) -> Error {
    Error::Format(format!("duplicate tensor {name:?} across GGUF split shards"))
}

fn check_split_total(want: Option<usize>, found: usize, shards: usize) -> Result<()> {
    if let Some(want) = want && found != want {
        return Err(Error::Format(format!(
            "GGUF metadata: split.tensors.count is {want}, found {found} tensors across {shards} shard(s)"
        )));
    }
    Ok(())
}

fn validate_sibling_split_meta(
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
