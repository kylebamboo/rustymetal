//! Resolve reference cache paths identically before mapping and at cache load.

use rustymetal::dpo::{RefCacheKey, auto_ref_cache_path};
use rustymetal::lora::checkpoint::periodic_parent_root;
use rustymetal::{Array, Device, Error, Result};
use std::path::{Path, PathBuf};

pub(super) fn cache_paths(
    out: &Path,
    resume: Option<&Path>,
    explicit: Option<&Path>,
    rewrite: bool,
    key: &RefCacheKey,
) -> (PathBuf, PathBuf) {
    let out_cache = auto_ref_cache_path(out, key);
    if let Some(path) = explicit {
        return (path.to_path_buf(), out_cache);
    }
    if !rewrite
        && out_cache.symlink_metadata().is_err()
        && let Some(rdir) = resume.filter(|r| *r != out)
    {
        let resume_cache = auto_ref_cache_path(rdir, key);
        if resume_cache.symlink_metadata().is_ok() {
            return (resume_cache, out_cache);
        }
        if let Some(parent) = periodic_parent_root(rdir) {
            let cache = auto_ref_cache_path(parent, key);
            if cache.symlink_metadata().is_ok() {
                return (cache, out_cache);
            }
        }
    }
    (out_cache.clone(), out_cache)
}

pub(super) fn missing_init_cache(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "dpo-train: cannot recompute pi_ref = init_adapter reference logprobs during --resume (cache missing at {}); pass --cache-ref-logprobs <file> pointing to the step-0 cache",
        path.display()
    ))
}

pub(super) fn publish_attached_cache(
    out: &Path,
    cache: &Path,
    refs: &(Array, Array),
    key: &RefCacheKey,
    dev: Device,
) -> Result<()> {
    let normalized = PathBuf::from_iter(out.components());
    if let Ok(md) = std::fs::symlink_metadata(&normalized)
        && (md.file_type().is_symlink() || !md.is_dir())
    {
        return Err(Error::InvalidArgument(format!(
            "dpo-train: REFUSED: unsafe directory or symlink at '{}'",
            out.display()
        )));
    }
    std::fs::create_dir_all(&normalized)
        .map_err(|e| Error::Io(format!("{}: {e}", out.display())))?;
    rustymetal::dpo::save_ref_cache_atomic(cache, &refs.0, &refs.1, key, dev)
}
