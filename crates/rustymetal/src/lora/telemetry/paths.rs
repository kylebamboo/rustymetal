//! Fail-closed path normalization, file-identity comparison, reserved-path overlap checks,
//! and checkpoint byte-size accounting for training telemetry and kernel traces.

use crate::{Error, Result};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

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

/// Validate `--telemetry-jsonl` and `--trace-kernels` paths against each other, every reserved
/// training input/output/yield sentinel path, pre-existing trace targets, and non-regular
/// telemetry targets. Executes read-only before model loading or file creation.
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
    if let Some(telem) = telemetry_jsonl {
        for &other in reserved_paths {
            if other.as_os_str().is_empty() {
                continue;
            }
            if paths_overlap(telem, other)? {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --telemetry-jsonl path overlaps a training input or output"
                )));
            }
        }
    }
    if let Some(trace) = trace_kernels {
        for &other in reserved_paths {
            if other.as_os_str().is_empty() {
                continue;
            }
            if paths_overlap(trace, other)? {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: --trace-kernels path overlaps a training input or output"
                )));
            }
        }
    }
    if let Some(trace) = trace_kernels {
        let trace_lex = normalize_lexical_path(trace);
        if std::fs::symlink_metadata(&trace_lex).is_ok() {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: --trace-kernels output already exists"
            )));
        }
    }
    if let Some(telem) = telemetry_jsonl {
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
