//! APFS copy-on-write (`fclonefileat` + `FileExt::write_all_at`) and streaming crash-safe
//! partial-shard safetensors checkpoint writer (`save_patched_safetensors`).
//!
//! Clones touched shards via atomic APFS `fclonefileat` and range-patches only modified tensor
//! spans in `8 MiB` chunks (falling back to `<= 32 MiB` streaming rewrite on non-CoW filesystems;
//! zero `Weights::open_dir`, zero Metal file mappings, zero untouched-shard RSS spike, `--no-mmap`
//! safe; never calls `madvise(MADV_DONTNEED)` on live `MAP_PRIVATE` edited storage) and stages
//! canonical symlinks (or stream copies under `--copy-shards`) for untouched shards. All outputs in
//! `out_dir` are created via exclusive `O_NOFOLLOW` temporary names under an RAII [`StagedGuard`],
//! synced, and committed atomically via `rename(2)` without ever following existing symlinks in
//! `out_dir`.

mod header;
mod staging;

pub(crate) use header::{
    bad_weight_map_shard_name, parse_shard_header, read_patched_source_tensor_dtype,
    read_patched_source_tensor_names,
};
#[doc(hidden)]
pub use header::{MIXED_HF_SAVE_CHECKPOINT_ERR, is_inkling2_hf_config, is_quantized_or_mixed_hf_dir};
#[doc(hidden)]
pub use staging::check_patched_export_dirs;
#[cfg(test)]
pub(super) use staging::{
    CowStageOutcome, StagedGuard, open_staged_file, stage_cow_clone, stage_cow_clone_with,
    stage_symlink_with,
};

use super::METADATA_FILES;
use super::writer::{DirState, INDEX_FILE, dir_state};
use crate::json;
use crate::{Array, Error, Result};
use header::{
    ParsedShardHeader, ShardTensorInfo, SourcePlan, ValidatedPatch,
    check_out_dir_no_extra_tensors, discover_source, is_weight_file, validate_patch_inner,
};
#[cfg(not(test))]
use staging::{CowStageOutcome, StagedGuard, open_staged_file, stage_cow_clone_with, stage_symlink_with};
use staging::{O_NOFOLLOW, random_hex};
use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::fs::{File, OpenOptions, Permissions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Single reusable streaming buffer size (8 MiB).
const CHUNK_BYTES: usize = 8 * 1024 * 1024;
/// `BufWriter` capacity for shard output files (1 MiB).
const WRITER_CAP: usize = 1024 * 1024;

/// One modified tensor to patch into a checkpoint cloned from `src_dir`.
pub struct PatchTensor {
    pub name: String,
    pub source: PatchSource,
}

/// Backing elements for a [`PatchTensor`]: either an entire materialized `Array` or a contiguous
/// `[elem_offset .. elem_offset + len)` element slice of a stacked/fused `Array`.
pub enum PatchSource {
    Whole(Array),
    Slice {
        array: Array,
        elem_offset: usize,
        len: usize,
    },
}

/// Options controlling [`save_patched_safetensors`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PatchOpts {
    /// Stream-copy untouched shards and metadata files instead of symlinking them.
    pub copy_shards: bool,
}

/// Summary of work performed by [`save_patched_safetensors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchedReport {
    pub shards_rewritten: usize,
    pub shards_linked: usize,
    /// Physical payload bytes written: `sum(patched_tensor_bytes)` on APFS CoW range-patched
    /// shards, plus full shard bytes on streaming fallback or `--copy-shards` copies.
    pub bytes_written: u64,
}

fn choose_indexed_dst_names(out_dir: &Path, src_shards: &[String]) -> Result<Vec<String>> {
    let free = |names: &[String]| names.iter().all(|f| std::fs::symlink_metadata(out_dir.join(f)).is_err());
    let all_valid_indexed = src_shards.iter().all(|s| is_weight_file(s) && s.as_str() != "model.safetensors");
    if all_valid_indexed && free(src_shards) {
        return Ok(src_shards.to_vec());
    }
    let n = src_shards.len();
    let plain: Vec<String> = (1..=n).map(|i| format!("model-{i:05}-of-{n:05}.safetensors")).collect();
    if free(&plain) {
        return Ok(plain);
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    for attempt in 0u32..1000 {
        let suffix = format!("-g{pid:x}{nanos:x}{attempt:x}");
        let cand: Vec<String> = if all_valid_indexed {
            src_shards
                .iter()
                .map(|s| {
                    let stem = s.strip_suffix(".safetensors").unwrap_or(s);
                    format!("{stem}{suffix}.safetensors")
                })
                .collect()
        } else {
            (1..=n)
                .map(|i| format!("model-{i:05}-of-{n:05}{suffix}.safetensors"))
                .collect()
        };
        if free(&cand) {
            return Ok(cand);
        }
    }
    Err(Error::Io(format!("{}: no free shard file names", out_dir.display())))
}

fn build_shard_header_bytes(
    tensors: &[ShardTensorInfo],
    metadata: &[(String, String)],
) -> Result<(Vec<u8>, u64)> {
    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            json::write_string(k, &mut header);
            header.push(':');
            json::write_string(v, &mut header);
        }
        header.push('}');
    }
    let mut offset = 0u64;
    for t in tensors {
        if !first {
            header.push(',');
        }
        first = false;
        let nbytes = (t.end - t.begin) as u64;
        let end = offset.checked_add(nbytes).ok_or_else(|| {
            Error::InvalidArgument(format!("shard byte offset overflow at {:?}", t.name))
        })?;
        json::write_string(&t.name, &mut header);
        header.push_str(":{\"dtype\":\"");
        header.push_str(&t.dtype);
        header.push_str("\",\"shape\":[");
        for (si, d) in t.shape.iter().enumerate() {
            if si > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&offset.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
        offset = end;
    }
    header.push('}');
    let mut hbytes = header.into_bytes();
    json::parse_bytes(&hbytes)
        .map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    hbytes.resize(hbytes.len().div_ceil(8) * 8, b' ');
    Ok((hbytes, offset))
}

fn patched_index_text(
    weight_map: &[(String, String)],
    total_size: u64,
    total_parameters: Option<u64>,
) -> String {
    let mut t = String::from("{\n  \"metadata\": {\n");
    if let Some(tp) = total_parameters {
        t.push_str("    \"total_parameters\": ");
        t.push_str(&tp.to_string());
        t.push_str(",\n");
    }
    t.push_str("    \"total_size\": ");
    t.push_str(&total_size.to_string());
    t.push_str("\n  },\n  \"weight_map\": {\n");
    for (i, (k, v)) in weight_map.iter().enumerate() {
        t.push_str("    ");
        json::write_string(k, &mut t);
        t.push_str(": ");
        json::write_string(v, &mut t);
        t.push_str(if i + 1 < weight_map.len() { ",\n" } else { "\n" });
    }
    t.push_str("  }\n}\n");
    t
}

fn stream_copy_file(src_path: &Path, dst_file: File, buf: &mut [u8]) -> Result<u64> {
    let io_src = |e: std::io::Error| Error::Io(format!("{}: {e}", src_path.display()));
    let mut r = File::open(src_path).map_err(io_src)?;
    let mut w = BufWriter::with_capacity(WRITER_CAP, dst_file);
    let mut total = 0u64;
    loop {
        let n = r.read(buf).map_err(io_src)?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n]).map_err(|e| Error::Io(format!("write: {e}")))?;
        total = total.saturating_add(n as u64);
    }
    w.flush().map_err(|e| Error::Io(format!("flush: {e}")))?;
    w.get_ref().sync_all().map_err(|e| Error::Io(format!("sync_all: {e}")))?;
    Ok(total)
}

fn stream_touched_shard(
    src_path: &Path,
    hdr: &ParsedShardHeader,
    validated: &HashMap<String, ValidatedPatch>,
    extra_metadata: &[(&str, &str)],
    dst_file: File,
    tmp_path: &Path,
    buf: &mut [u8],
) -> Result<u64> {
    let mut merged_meta = hdr.metadata.clone();
    for &(k, v) in extra_metadata {
        if let Some((_, existing)) = merged_meta.iter_mut().find(|(ek, _)| ek == k) {
            *existing = v.to_string();
        } else {
            merged_meta.push((k.to_string(), v.to_string()));
        }
    }
    let (hbytes, data_bytes) = build_shard_header_bytes(&hdr.tensors, &merged_meta)?;
    let io_src = |e: std::io::Error| Error::Io(format!("{}: {e}", src_path.display()));
    let io_dst = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
    let mut src_file = File::open(src_path).map_err(io_src)?;
    let mut w = BufWriter::with_capacity(WRITER_CAP, dst_file);
    w.write_all(&(hbytes.len() as u64).to_le_bytes()).map_err(io_dst)?;
    w.write_all(&hbytes).map_err(io_dst)?;

    for info in &hdr.tensors {
        if let Some(vp) = validated.get(&info.name) {
            let mut rem = vp.byte_len;
            let mut off = vp.start_byte;
            while rem > 0 {
                let take = rem.min(buf.len());
                vp.storage.buffer().read::<u8>(off, &mut buf[..take])?;
                w.write_all(&buf[..take]).map_err(io_dst)?;
                off += take;
                rem -= take;
            }
        } else {
            let file_off = (hdr.data_start + info.begin) as u64;
            src_file.seek(SeekFrom::Start(file_off)).map_err(io_src)?;
            let mut rem = info.end - info.begin;
            while rem > 0 {
                let take = rem.min(buf.len());
                src_file.read_exact(&mut buf[..take]).map_err(io_src)?;
                w.write_all(&buf[..take]).map_err(io_dst)?;
                rem -= take;
            }
        }
    }
    w.flush().map_err(io_dst)?;
    w.get_ref().sync_all().map_err(io_dst)?;
    Ok(8u64 + (hbytes.len() as u64) + data_bytes)
}

#[allow(clippy::too_many_arguments)]
fn cow_patch_touched_shard<C, W>(
    out_dir: &Path, dst_fname: &str, rand: &str, canon_src_shard: &Path, hdr: &ParsedShardHeader,
    validated: &HashMap<String, ValidatedPatch>, extra_metadata: &[(&str, &str)],
    guard: &mut StagedGuard, buf: &mut [u8], clone_fn: &mut C, write_at_fn: &mut W,
) -> Result<(PathBuf, u64)>
where
    C: FnMut(&File, &File, &CStr) -> std::io::Result<()>,
    W: FnMut(&File, &[u8], u64) -> std::io::Result<()>,
{
    if !extra_metadata.is_empty() {
        let (tmp, file) = open_staged_file(out_dir, dst_fname, rand, guard)?;
        let nb = stream_touched_shard(canon_src_shard, hdr, validated, extra_metadata, file, &tmp, buf)?;
        return Ok((tmp, nb));
    }
    let src_len = std::fs::metadata(canon_src_shard).map_err(|e| Error::Io(format!("{}: {e}", canon_src_shard.display())))?.len();
    let tmp = match stage_cow_clone_with(out_dir, dst_fname, rand, canon_src_shard, guard, clone_fn)? {
        CowStageOutcome::FallbackToStream => {
            let (tmp, file) = open_staged_file(out_dir, dst_fname, rand, guard)?;
            let nb = stream_touched_shard(canon_src_shard, hdr, validated, extra_metadata, file, &tmp, buf)?;
            return Ok((tmp, nb));
        }
        CowStageOutcome::Cloned(tmp) => tmp,
    };
    let io_dst = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp.display()));
    let md = std::fs::symlink_metadata(&tmp).map_err(io_dst)?;
    if !md.file_type().is_file() || md.file_type().is_symlink() {
        return Err(Error::Io(format!("{}: cloned temporary path is not a regular file", tmp.display())));
    }
    let mode = md.permissions().mode();
    if mode & 0o200 == 0 {
        std::fs::set_permissions(&tmp, Permissions::from_mode(mode | 0o200)).map_err(io_dst)?;
    }
    let file = OpenOptions::new().write(true).custom_flags(O_NOFOLLOW).open(&tmp).map_err(io_dst)?;
    let cloned_len = file.metadata().map_err(io_dst)?.len();
    if cloned_len != src_len {
        return Err(Error::Io(format!("{}: cloned shard length {cloned_len} != source length {src_len}", tmp.display())));
    }
    let mut patched_bytes = 0u64;
    for info in &hdr.tensors {
        let Some(vp) = validated.get(&info.name) else { continue };
        let span = info.end.checked_sub(info.begin).ok_or_else(|| {
            Error::Format(format!("{}: invalid span for {:?}", canon_src_shard.display(), info.name))
        })?;
        if vp.byte_len != span {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: modified tensor {:?} byte length {} != source {span}",
                info.name, vp.byte_len
            )));
        }
        let file_off = hdr.data_start.checked_add(info.begin).and_then(|b| u64::try_from(b).ok()).ok_or_else(|| {
            Error::InvalidArgument(format!("save_patched_safetensors: modified tensor {:?} file offset overflow", info.name))
        })?;
        if !file_off.checked_add(vp.byte_len as u64).is_some_and(|end| end <= src_len) {
            return Err(Error::Format(format!(
                "{}: tensor {:?} range [{}..+{}) exceeds shard length {src_len}",
                canon_src_shard.display(), info.name, file_off, vp.byte_len
            )));
        }
        let (mut rem, mut src_off, mut cur_off) = (vp.byte_len, vp.start_byte, file_off);
        while rem > 0 {
            let take = rem.min(buf.len());
            vp.storage.buffer().read::<u8>(src_off, &mut buf[..take])?;
            write_at_fn(&file, &buf[..take], cur_off).map_err(io_dst)?;
            src_off += take;
            cur_off += take as u64;
            rem -= take;
        }
        patched_bytes = patched_bytes.saturating_add(vp.byte_len as u64);
    }
    file.sync_all().map_err(io_dst)?;
    Ok((tmp, patched_bytes))
}

pub(crate) fn format_stale_unlink_warning(path: &Path, os_err: &std::io::Error) -> String {
    format!("warning: {}: failed to remove stale shard after commit: {os_err}", path.display())
}

pub(crate) fn cleanup_stale_shards_patched<F>(
    out_dir: &Path,
    written: &[PathBuf],
    mut remove_fn: F,
) -> Vec<String>
where
    F: FnMut(&Path) -> std::io::Result<()>,
{
    let keep: HashSet<&std::ffi::OsStr> = written.iter().filter_map(|p| p.file_name()).collect();
    let mut warnings = Vec::new();
    let Ok(entries) = std::fs::read_dir(out_dir) else { return warnings };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        if !is_weight_file(s) || keep.contains(name.as_os_str()) {
            continue;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_file() || ft.is_symlink() {
            let p = entry.path();
            if let Err(os_err) = remove_fn(&p) {
                let msg = format_stale_unlink_warning(&p, &os_err);
                eprintln!("{msg}");
                warnings.push(msg);
            }
        }
    }
    warnings
}

struct PreflightedExport {
    out_state: DirState,
    plan: SourcePlan,
    per_shard_validated: HashMap<String, HashMap<String, ValidatedPatch>>,
    canon_shards: HashMap<String, PathBuf>,
    meta_sources: Vec<(&'static str, PathBuf)>,
}

fn preflight_patched_inner(
    src_dir: &Path,
    out_dir: &Path,
    patches: &[PatchTensor],
    require_ready_row_major: bool,
) -> Result<PreflightedExport> {
    let (_canon_src, canon_out) = check_patched_export_dirs(src_dir, out_dir)?;
    let out_state = dir_state(out_dir)?;
    let mut plan = discover_source(src_dir, patches)?;

    if out_state != DirState::Empty {
        if plan.all_tensor_names.is_empty() {
            for fname in &plan.shards {
                let hdr = parse_shard_header(&src_dir.join(fname))?;
                for t in &hdr.tensors {
                    plan.all_tensor_names.insert(t.name.clone());
                }
                plan.parsed_headers.entry(fname.clone()).or_insert(hdr);
            }
        }
        check_out_dir_no_extra_tensors(out_dir, &plan.all_tensor_names)?;
    }

    // Map each patch to its owning source shard and validate dtype, shape (and storage when ready).
    let tensor_to_src_shard: HashMap<&str, &str> = plan.weight_map.iter().map(|(t, s)| (t.as_str(), s.as_str())).collect();
    let mut per_shard_validated: HashMap<String, HashMap<String, ValidatedPatch>> = HashMap::new();
    for p in patches {
        let src_fname = if plan.shards.len() == 1 && !plan.indexed {
            plan.shards[0].as_str()
        } else {
            tensor_to_src_shard
                .get(p.name.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "save_patched_safetensors: modified tensor {:?} is not present in the source checkpoint index {:?}",
                        p.name,
                        src_dir.join(INDEX_FILE)
                    ))
                })?
        };
        let shard_path = src_dir.join(src_fname);
        let hdr = plan.parsed_headers.get(src_fname).ok_or_else(|| {
            Error::Internal(format!("missing parsed header for touched shard {src_fname:?}"))
        })?;
        let Some(&tidx) = hdr.by_name.get(&p.name) else {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: modified tensor {:?} is not present in source shard {:?}",
                p.name, shard_path
            )));
        };
        if let Some(vp) = validate_patch_inner(p, &hdr.tensors[tidx], require_ready_row_major)? {
            per_shard_validated
                .entry(src_fname.to_string())
                .or_default()
                .insert(p.name.clone(), vp);
        }
    }

    // Canonicalize every source shard and metadata source before creating `out_dir`, ensuring no
    // canonical target aliases or resides inside `canon_out` (preventing metadata symlink ELOOP on
    // `base -> edit1 -> base` as well as shard aliasing).
    let mut canon_shards = HashMap::with_capacity(plan.shards.len());
    for fname in &plan.shards {
        let sp = src_dir.join(fname);
        let cs = std::fs::canonicalize(&sp)
            .map_err(|e| Error::Io(format!("{}: {e}", sp.display())))?;
        if cs == canon_out || cs.starts_with(&canon_out) {
            return Err(Error::InvalidArgument(format!(
                "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
                out_dir.display(),
                src_dir.display()
            )));
        }
        canon_shards.insert(fname.clone(), cs);
    }
    let mut meta_sources: Vec<(&'static str, PathBuf)> = Vec::new();
    for name in METADATA_FILES {
        let sp = src_dir.join(name);
        if sp.is_file() {
            let cs = std::fs::canonicalize(&sp)
                .map_err(|e| Error::Io(format!("{}: {e}", sp.display())))?;
            if cs == canon_out || cs.starts_with(&canon_out) {
                return Err(Error::InvalidArgument(format!(
                    "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
                    out_dir.display(),
                    src_dir.display()
                )));
            }
            File::open(&cs).map_err(|e| Error::Io(format!("{}: {e}", sp.display())))?;
            meta_sources.push((name, cs));
        }
    }

    Ok(PreflightedExport {
        out_state,
        plan,
        per_shard_validated,
        canon_shards,
        meta_sources,
    })
}

/// Non-mutating preflight for patched safetensors export (`save_merged_checkpoint` pre-merge
/// validation): validates `src_dir` & `out_dir`, index/shard headers, metadata readability &
/// symlink-aliasing against `out_dir`, and every planned patch tensor's existence, dtype, and shape.
pub(crate) fn precheck_patched_export(
    src_dir: &Path,
    out_dir: &Path,
    patches: &[PatchTensor],
) -> Result<()> {
    preflight_patched_inner(src_dir, out_dir, patches, false).map(|_| ())
}

/// Export a standalone Hugging Face safetensors checkpoint directory to `out_dir` from `src_dir`,
/// rewriting only shards touched by `patches` via `<= 32 MiB` streaming writer scratch buffers
/// (`8 MiB` chunk buffer + `1 MiB` `BufWriter`, zero `Weights::open_dir`, zero untouched-shard RSS
/// spike; total process RSS also includes resident pages of each patched tensor read from storage,
/// and live `MAP_PRIVATE` edited storage is never discarded with `madvise(MADV_DONTNEED)`) and
/// symlinking (or copying when `opts.copy_shards == true`) untouched shards.
pub fn save_patched_safetensors(
    src_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    patches: &[PatchTensor],
    opts: &PatchOpts,
) -> Result<PatchedReport> {
    save_patched_safetensors_with_paths(src_dir.as_ref(), out_dir.as_ref(), patches, opts)
        .map(|(rep, _)| rep)
}

/// Like [`save_patched_safetensors`], stamping `extra_metadata` into modified shard `__metadata__`.
pub fn save_patched_safetensors_with_metadata(
    src_dir: impl AsRef<Path>, out_dir: impl AsRef<Path>, patches: &[PatchTensor], opts: &PatchOpts,
    extra_metadata: &[(&str, &str)],
) -> Result<PatchedReport> {
    save_patched_safetensors_inner(
        src_dir.as_ref(), out_dir.as_ref(), patches, opts, extra_metadata,
        kernels::metal::sys::clone_file_exclusive, |file, slice, off| file.write_all_at(slice, off),
    ).map(|(rep, _)| rep)
}

pub(crate) fn save_patched_safetensors_with_paths(
    src_dir: &Path, out_dir: &Path, patches: &[PatchTensor], opts: &PatchOpts,
) -> Result<(PatchedReport, Vec<PathBuf>)> {
    save_patched_safetensors_inner(
        src_dir, out_dir, patches, opts, &[],
        kernels::metal::sys::clone_file_exclusive, |file, slice, off| file.write_all_at(slice, off),
    )
}

#[doc(hidden)]
pub fn save_patched_safetensors_with_io<C, W>(
    src_dir: &Path,
    out_dir: &Path,
    patches: &[PatchTensor],
    opts: &PatchOpts,
    clone_fn: C,
    write_at_fn: W,
) -> Result<PatchedReport>
where
    C: FnMut(&File, &File, &CStr) -> std::io::Result<()>,
    W: FnMut(&File, &[u8], u64) -> std::io::Result<()>,
{
    save_patched_safetensors_inner(src_dir, out_dir, patches, opts, &[], clone_fn, write_at_fn)
        .map(|(rep, _)| rep)
}

fn save_patched_safetensors_inner<C, W>(
    src_dir: &Path,
    out_dir: &Path,
    patches: &[PatchTensor],
    opts: &PatchOpts,
    extra_metadata: &[(&str, &str)],
    mut clone_fn: C,
    mut write_at_fn: W,
) -> Result<(PatchedReport, Vec<PathBuf>)>
where
    C: FnMut(&File, &File, &CStr) -> std::io::Result<()>,
    W: FnMut(&File, &[u8], u64) -> std::io::Result<()>,
{
    let PreflightedExport {
        out_state,
        plan,
        per_shard_validated,
        canon_shards,
        meta_sources,
    } = preflight_patched_inner(src_dir, out_dir, patches, true)?;

    std::fs::create_dir_all(out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
    let rand = random_hex();
    let mut guard = StagedGuard::new();
    let mut byte_buf: Vec<u8> = Vec::new();

    let dst_shard_names = if plan.indexed {
        choose_indexed_dst_names(out_dir, &plan.shards)?
    } else {
        vec![String::from("model.safetensors")]
    };
    let mut src_to_dst_name = HashMap::with_capacity(plan.shards.len());
    let mut staged_shards: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(plan.shards.len());
    let mut written_paths: Vec<PathBuf> = Vec::with_capacity(plan.shards.len());
    let mut shards_rewritten = 0usize;
    let mut shards_linked = 0usize;
    let mut bytes_written = 0u64;

    for (src_fname, dst_fname) in plan.shards.iter().zip(&dst_shard_names) {
        src_to_dst_name.insert(src_fname.as_str(), dst_fname.clone());
        let dst_path = out_dir.join(dst_fname);
        let canon_src_shard = &canon_shards[src_fname];
        if let Some(validated) = per_shard_validated.get(src_fname) {
            if byte_buf.is_empty() {
                byte_buf.resize(CHUNK_BYTES, 0);
            }
            let hdr = &plan.parsed_headers[src_fname];
            let (tmp, nb) = cow_patch_touched_shard(
                out_dir,
                dst_fname,
                &rand,
                canon_src_shard,
                hdr,
                validated,
                extra_metadata,
                &mut guard,
                &mut byte_buf,
                &mut clone_fn,
                &mut write_at_fn,
            )?;
            shards_rewritten += 1;
            bytes_written = bytes_written.saturating_add(nb);
            staged_shards.push((tmp, dst_path.clone()));
        } else if opts.copy_shards {
            if byte_buf.is_empty() {
                byte_buf.resize(CHUNK_BYTES, 0);
            }
            let (tmp, file) = open_staged_file(out_dir, dst_fname, &rand, &mut guard)?;
            let nb = stream_copy_file(canon_src_shard, file, &mut byte_buf)?;
            bytes_written = bytes_written.saturating_add(nb);
            staged_shards.push((tmp, dst_path.clone()));
        } else {
            let tmp = stage_symlink_with(
                out_dir,
                dst_fname,
                &rand,
                canon_src_shard,
                &dst_path,
                true,
                &mut guard,
                |src, dst| std::os::unix::fs::symlink(src, dst),
            )?;
            shards_linked += 1;
            staged_shards.push((tmp, dst_path.clone()));
        }
        written_paths.push(dst_path);
    }

    let staged_index = if plan.indexed {
        let mut new_map: Vec<(String, String)> = plan
            .weight_map
            .iter()
            .map(|(tname, sf)| {
                let df = src_to_dst_name
                    .get(sf.as_str())
                    .cloned()
                    .unwrap_or_else(|| sf.clone());
                (tname.clone(), df)
            })
            .collect();
        new_map.sort_by(|a, b| a.0.cmp(&b.0));
        let idx_txt = patched_index_text(&new_map, plan.total_size, plan.total_parameters);
        let (idx_tmp, mut idx_file) = open_staged_file(out_dir, INDEX_FILE, &rand, &mut guard)?;
        let io_idx = |e: std::io::Error| Error::Io(format!("{}: {e}", idx_tmp.display()));
        idx_file.write_all(idx_txt.as_bytes()).map_err(io_idx)?;
        idx_file.flush().map_err(io_idx)?;
        idx_file.sync_all().map_err(io_idx)?;
        Some((idx_tmp, out_dir.join(INDEX_FILE)))
    } else {
        None
    };

    // Stage metadata `.tmp` symlinks/copies before committing weights so any symlink EPERM fails
    // closed with zero committed destination mutations.
    let mut staged_meta: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(meta_sources.len());
    for (name, canon_meta) in &meta_sources {
        let dst = out_dir.join(name);
        if opts.copy_shards {
            if byte_buf.is_empty() {
                byte_buf.resize(CHUNK_BYTES, 0);
            }
            let (tmp, file) = open_staged_file(out_dir, name, &rand, &mut guard)?;
            stream_copy_file(canon_meta, file, &mut byte_buf)?;
            staged_meta.push((tmp, dst));
        } else {
            let tmp = stage_symlink_with(
                out_dir,
                name,
                &rand,
                canon_meta,
                &dst,
                false,
                &mut guard,
                |src, dst_tmp| std::os::unix::fs::symlink(src, dst_tmp),
            )?;
            staged_meta.push((tmp, dst));
        }
    }
    drop(byte_buf);

    // Commit order: rename staged shards/symlinks last-to-first, then rename index.json as the
    // single atomic commit point, then rename metadata files, then unlink stale shards.
    if let Some((idx_tmp, idx_dst)) = staged_index {
        for (tmp, dst) in staged_shards.iter().rev() {
            std::fs::rename(tmp, dst)
                .map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
            guard.disarm_tmp(tmp);
            guard.record_pre_commit_dst(dst.clone());
        }
        std::fs::rename(&idx_tmp, &idx_dst)
            .map_err(|e| Error::Io(format!("{}: {e}", idx_dst.display())))?;
        guard.disarm_tmp(&idx_tmp);
        guard.mark_weights_committed();
    } else if let Some((tmp, dst)) = staged_shards.first() {
        std::fs::rename(tmp, dst)
            .map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
        guard.disarm_tmp(tmp);
        if out_state == DirState::Indexed {
            let old_idx = out_dir.join(INDEX_FILE);
            if let Err(e) = std::fs::remove_file(&old_idx) {
                let _ = std::fs::remove_file(dst);
                return Err(Error::Io(format!("{}: {e}", old_idx.display())));
            }
        }
        guard.mark_weights_committed();
    }

    for (tmp, dst) in &staged_meta {
        std::fs::rename(tmp, dst).map_err(|e| {
            Error::Io(format!(
                "weights committed to {}, but installing {} failed: {e}",
                out_dir.display(),
                dst.display()
            ))
        })?;
        guard.disarm_tmp(tmp);
    }

    cleanup_stale_shards_patched(out_dir, &written_paths, |p| std::fs::remove_file(p));

    Ok((
        PatchedReport { shards_rewritten, shards_linked, bytes_written },
        written_paths,
    ))
}
