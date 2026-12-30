//! Fail-closed path normalization, file-identity comparison, reserved-path overlap checks,
//! and checkpoint byte-size accounting for training telemetry and kernel traces.

use crate::lora::checkpoint::{CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE};
use crate::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::{Error, Result};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

/// Upper bound on `model.safetensors.index.json` size read during pre-load overlap discovery.
const MAX_PRELOAD_INDEX_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on direct directory entries inspected during fallback pre-load discovery.
const MAX_PRELOAD_DIR_ENTRIES: usize = 4096;
/// Upper bound on periodic `checkpoints/step-*` subdirectories inspected pre-load.
const MAX_PRELOAD_CKPT_DIRS: usize = 256;

const RESERVED_MODEL_FILES: [&str; 11] = [
    "model.safetensors.index.json",
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
];

const RESERVED_ADAPTER_FILES: [&str; 8] = [
    WEIGHTS_FILE,
    CONFIG_FILE,
    OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE,
    "dpo_ref_meta.json",
    "loop_depth_ref.json",
    "loop_depth_history.jsonl",
    "loop_depth_abort.json",
];

/// True when `path` uses explicit trailing directory syntax (`/` or `/.`) that
/// `normalize_lexical_path` would otherwise strip before opening a file.
pub(crate) fn has_trailing_separator(path: &Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    bytes.ends_with(b"/")
        || bytes.ends_with(b"/.")
        || (cfg!(windows) && (bytes.ends_with(b"\\") || bytes.ends_with(b"\\.")))
}

/// Strip redundant trailing `/` and non-leading `.` segments while preserving `..` and root.
pub(crate) fn normalize_lexical_path(path: &Path) -> PathBuf {
    PathBuf::from_iter(path.components())
}

/// Anchor `path` to `current_dir`, resolve existing ancestors via `fs::canonicalize` (collapsing
/// `/tmp` vs `/private/tmp` and symlinked parents), follow dangling symlinks up to 16 hops so
/// overlaps are still detected before weight load, and collapse non-existent tail lexically
/// without creating any directories.
pub fn normalize_resolved_path(path: &Path) -> Result<PathBuf> {
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| Error::Io(format!("current_dir: {e}")))?
            .join(path)
    };
    for _ in 0..16 {
        if let Ok(canon) = std::fs::canonicalize(&cur) {
            return Ok(canon);
        }
        let lex = normalize_lexical_path(&cur);
        if let Ok(md) = std::fs::symlink_metadata(&lex)
            && md.file_type().is_symlink()
            && let Ok(target) = std::fs::read_link(&lex)
        {
            cur = if target.is_absolute() {
                target
            } else {
                lex.parent().map_or_else(|| target.clone(), |p| p.join(&target))
            };
            continue;
        }
        break;
    }
    if let Ok(canon) = std::fs::canonicalize(&cur) {
        return Ok(canon);
    }
    let comps: Vec<Component<'_>> = cur.components().collect();
    for split in (1..comps.len()).rev() {
        let prefix: PathBuf = comps[..split].iter().collect();
        if let Ok(mut base) = std::fs::canonicalize(&prefix) {
            for &c in &comps[split..] {
                match c {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        base.pop();
                    }
                    Component::Normal(s) => base.push(s),
                    Component::RootDir | Component::Prefix(_) => {}
                }
            }
            return Ok(base);
        }
    }
    let mut out = PathBuf::new();
    for c in comps {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// Returns `true` if `a` and `b` resolve to the same canonical path OR refer to the same
/// underlying inode `(dev, ino)` (catching hardlinks and symlinks).
pub fn same_file_identity(a: &Path, b: &Path) -> Result<bool> {
    let ra = normalize_resolved_path(a)?;
    let rb = normalize_resolved_path(b)?;
    if ra == rb {
        return Ok(true);
    }
    if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b))
        && (ma.dev(), ma.ino()) == (mb.dev(), mb.ino())
    {
        return Ok(true);
    }
    Ok(false)
}

/// Returns `true` if `diag` and `other` share file identity OR either resolved path is a
/// component-wise ancestor/descendant of the other (catching `<out>/checkpoints/...` and nested
/// files inside an empty `--yield-on-file` directory while permitting sibling names like
/// `<out>_telemetry.jsonl`).
pub fn paths_overlap(diag: &Path, other: &Path) -> Result<bool> {
    if same_file_identity(diag, other)? {
        return Ok(true);
    }
    let rd = normalize_resolved_path(diag)?;
    let ro = normalize_resolved_path(other)?;
    Ok(rd.starts_with(&ro) || ro.starts_with(&rd))
}

/// Bounded loader-compatible discovery of actual files belonging to a reserved training directory
/// or split GGUF file (HF shards via `Weights::discover_shards`, model/tokenizer/adapter/checkpoint
/// files, periodic `checkpoints/step-*` snapshots, auto DPO ref caches, and split GGUF siblings).
/// Never maps weights and ignores malformed/partial inputs so downstream loaders surface their
/// own diagnostics while still blocking external symlink/hardlink aliases.
fn expand_reserved_inputs(other: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(md) = std::fs::metadata(other) else {
        return out;
    };
    if md.is_dir() {
        let index_path = other.join("model.safetensors.index.json");
        let index_ok = match std::fs::metadata(&index_path) {
            Ok(imd) => imd.is_file() && imd.len() <= MAX_PRELOAD_INDEX_BYTES,
            Err(_) => true,
        };
        let mut discovered_shards = false;
        if index_ok
            && let Ok((_, shards)) = crate::nn::Weights::discover_shards(other)
        {
            discovered_shards = true;
            out.extend(shards);
        }
        for name in RESERVED_MODEL_FILES.iter().chain(RESERVED_ADAPTER_FILES.iter()) {
            let p = other.join(name);
            if std::fs::symlink_metadata(&p).is_ok() {
                out.push(p);
            }
        }
        if let Ok(rd) = std::fs::read_dir(other) {
            for entry in rd.take(MAX_PRELOAD_DIR_ENTRIES).flatten() {
                let p = entry.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let is_ref_cache = name.starts_with("ref_nlls_") && name.ends_with(".safetensors");
                let is_model_shard =
                    !discovered_shards && name.starts_with("model") && name.ends_with(".safetensors");
                if is_ref_cache || is_model_shard {
                    out.push(p);
                }
            }
        }
        let ckpt_root = other.join(CHECKPOINTS_DIR);
        if std::fs::metadata(&ckpt_root).is_ok_and(|m| m.is_dir()) {
            let latest = ckpt_root.join(LATEST_CHECKPOINT_FILE);
            if std::fs::symlink_metadata(&latest).is_ok() {
                out.push(latest);
            }
            if let Ok(rd) = std::fs::read_dir(&ckpt_root) {
                for entry in rd.take(MAX_PRELOAD_CKPT_DIRS).flatten() {
                    let step_dir = entry.path();
                    let is_step = step_dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("step-"));
                    if is_step && std::fs::metadata(&step_dir).is_ok_and(|m| m.is_dir()) {
                        for name in RESERVED_ADAPTER_FILES {
                            let p = step_dir.join(name);
                            if std::fs::symlink_metadata(&p).is_ok() {
                                out.push(p);
                            }
                        }
                    }
                }
            }
        }
    } else if md.is_file() {
        let has_gguf_ext = |p: &Path| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        };
        let is_gguf = has_gguf_ext(other)
            || normalize_resolved_path(other).ok().is_some_and(|r| has_gguf_ext(&r));
        if is_gguf && let Ok(hdr) = crate::gguf::parse_header_from_file(other) {
            let mut sibs = crate::gguf::split_sibling_paths(other, &hdr);
            if sibs.is_empty()
                && let Ok(resolved) = normalize_resolved_path(other)
                && resolved != other
            {
                sibs = crate::gguf::split_sibling_paths(&resolved, &hdr);
            }
            out.extend(sibs);
        }
    }
    out
}

fn check_diag_against_other(
    diag_resolved: &Path,
    diag_dev_ino: Option<(u64, u64)>,
    other: &Path,
) -> Result<bool> {
    let ro = normalize_resolved_path(other)?;
    if diag_resolved == ro || diag_resolved.starts_with(&ro) || ro.starts_with(diag_resolved) {
        return Ok(true);
    }
    if let (Some(did), Ok(mo)) = (diag_dev_ino, std::fs::metadata(other))
        && did == (mo.dev(), mo.ino())
    {
        return Ok(true);
    }
    Ok(false)
}

fn check_diag_overlaps_any(
    cmd: &str,
    flag: &str,
    diag: &Path,
    reserved_paths: &[&Path],
    expanded: &[PathBuf],
) -> Result<()> {
    let diag_resolved = normalize_resolved_path(diag)?;
    let diag_dev_ino = std::fs::metadata(diag).ok().map(|m| (m.dev(), m.ino()));
    for &other in reserved_paths {
        if other.as_os_str().is_empty() {
            continue;
        }
        if check_diag_against_other(&diag_resolved, diag_dev_ino, other)? {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {flag} path overlaps a training input or output"
            )));
        }
    }
    for other in expanded {
        if check_diag_against_other(&diag_resolved, diag_dev_ino, other)? {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {flag} path overlaps a training input or output"
            )));
        }
    }
    Ok(())
}

/// Validate `--telemetry-jsonl` and `--trace-kernels` paths against each other, every reserved
/// training input/output/yield sentinel path (including actual input file identities inside
/// reserved directories and split GGUF siblings), pre-existing trace targets, and non-regular /
/// directory-syntax destinations. Executes read-only before model loading or file creation.
pub fn validate_diagnostic_paths(
    cmd: &str,
    telemetry_jsonl: Option<&Path>,
    trace_kernels: Option<&Path>,
    reserved_paths: &[&Path],
) -> Result<()> {
    if let (Some(telem), Some(trace)) = (telemetry_jsonl, trace_kernels)
        && same_file_identity(telem, trace)?
    {
        return Err(Error::InvalidArgument(format!(
            "{cmd}: telemetry and kernel trace paths must be distinct"
        )));
    }
    let mut expanded = Vec::new();
    for &other in reserved_paths {
        if !other.as_os_str().is_empty() {
            expanded.extend(expand_reserved_inputs(other));
        }
    }
    if let Some(telem) = telemetry_jsonl {
        check_diag_overlaps_any(cmd, "--telemetry-jsonl", telem, reserved_paths, &expanded)?;
    }
    if let Some(trace) = trace_kernels {
        check_diag_overlaps_any(cmd, "--trace-kernels", trace, reserved_paths, &expanded)?;
    }
    if let Some(trace) = trace_kernels {
        let trace_lex = normalize_lexical_path(trace);
        if std::fs::symlink_metadata(&trace_lex).is_ok() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels output already exists"
            )));
        }
        if has_trailing_separator(trace) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels must be a regular file path"
            )));
        }
    }
    if let Some(telem) = telemetry_jsonl {
        if has_trailing_separator(telem) {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl must be a regular file path"
            )));
        }
        let telem_lex = normalize_lexical_path(telem);
        if let Ok(md) = std::fs::symlink_metadata(&telem_lex)
            && (md.file_type().is_symlink() || !md.is_file())
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --telemetry-jsonl must be a regular file path"
            )));
        }
    }
    Ok(())
}

/// Exact on-disk byte sum of the regular checkpoint files written inside `dir`, plus an optional
/// `<out>/checkpoints/latest.json` file when updated in the same save.
pub fn checkpoint_written_bytes(dir: &Path, files: &[&str], latest_path: Option<&Path>) -> u64 {
    let mut total = 0u64;
    for &name in files {
        let p = dir.join(name);
        if let Ok(md) = std::fs::symlink_metadata(&p)
            && !md.file_type().is_symlink()
            && md.is_file()
        {
            total = total.saturating_add(md.len());
        }
    }
    if let Some(lp) = latest_path
        && let Ok(md) = std::fs::symlink_metadata(lp)
        && !md.file_type().is_symlink()
        && md.is_file()
    {
        total = total.saturating_add(md.len());
    }
    total
}
