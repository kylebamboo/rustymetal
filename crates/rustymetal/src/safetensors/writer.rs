//! Safe staging, validation, header construction, and journaled atomic publication helpers for
//! [`super::ShardedSafetensorsWriter`].

use super::hf_files::INDEX_FILE;
use super::{MAX_HEADER_BYTES, format_dtype_size, keys};
use crate::json::{self, Json};
use crate::{Error, Result};
use kernels::metal::sys::{self, fs, rename_exclusive_at, unlink_at};
use std::collections::{BTreeMap, HashSet};
use std::ffi::CString;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Minimum allowed `--max-shard-bytes` (`1 MiB`).
pub const MIN_SHARD_BYTES: u64 = 1024 * 1024;
/// Maximum allowed `--max-shard-bytes` (`64 GiB`).
pub const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Default shard ceiling (`5 GiB`).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 5 * 1024 * 1024 * 1024;
/// Maximum Hugging Face 5-digit shard count (`00001..=99999`).
pub(super) const MAX_SHARDS: usize = 99_999;
/// Streaming `BufWriter` capacity (`4 MiB`).
pub(super) const WRITE_BUF_BYTES: usize = 4 * 1024 * 1024;
/// Single-file model output filename.
pub(super) const SINGLE_SHARD_FILE: &str = "model.safetensors";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Raw safetensors tensor declaration for streaming writes (zero GPU types required).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTensorSpec {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

impl RawTensorSpec {
    /// Exact byte count of this tensor's raw payload (`prod(shape) * dtype_size`), checked for overflow.
    pub fn nbytes(&self) -> Result<u64> {
        let esize = format_dtype_size(&self.dtype).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "safetensors write: unknown dtype \"{}\" for tensor \"{}\"",
                self.dtype, self.name
            ))
        })?;
        self.shape
            .iter()
            .try_fold(esize as u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "safetensors write: tensor \"{}\" shape {:?} overflows u64",
                    self.name, self.shape
                ))
            })
    }
}

/// One staged temporary file awaiting atomic commit into its final filename.
#[derive(Debug)]
pub(super) struct StagedFile {
    pub final_name: String,
    pub tmp_name: String,
    pub tmp_path: PathBuf,
    pub file_id: fs::FileId,
    /// `true` while we still own `tmp_path` and `Drop` should unlink it on abort.
    pub active: bool,
}

/// One reversible step recorded in the commit journal so pre-barrier failures restore prior state.
#[derive(Debug)]
pub(super) enum ShardMoveState {
    BackedUpOnly {
        final_name: String,
        bak_name: String,
        orig_id: fs::FileId,
    },
    Published {
        final_name: String,
        tmp_name: String,
        committed_id: fs::FileId,
        backup: Option<(String, fs::FileId)>,
    },
}

/// Test-only deterministic failure injection points during [`publish_with_journal_rollback`].
#[cfg(test)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FailPublishAt {
    AfterBackupBeforePublish(&'static str),
}

pub(super) fn check_interrupt() -> Result<()> {
    if sys::interrupt_requested() {
        Err(Error::Interrupted)
    } else {
        Ok(())
    }
}

pub(super) fn unsafe_path_err(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "safetensors write: REFUSED: symlink or unsafe output path \"{}\"",
        path.display()
    ))
}

pub(super) fn collision_err(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "safetensors write: output \"{}\" collides with input file",
        path.display()
    ))
}

pub(super) fn already_contains_err(dir: &Path) -> Error {
    Error::InvalidArgument(format!(
        "safetensors write: output dir \"{}\" already contains model safetensors (pass overwrite)",
        dir.display()
    ))
}

pub(super) fn staged_replaced_err(path: &Path) -> Error {
    Error::Io(format!(
        "safetensors write: staged file \"{}\" was replaced before commit; output unchanged",
        path.display()
    ))
}

/// Strictly match only model safetensors filenames owned by [`super::ShardedSafetensorsWriter`]:
/// `model.safetensors`, `model.safetensors.index.json`, or `model-DDDDD-of-DDDDD.safetensors`.
pub(super) fn is_owned_model_artifact(name: &str) -> bool {
    if name == SINGLE_SHARD_FILE || name == INDEX_FILE {
        return true;
    }
    let Some(rest) = name
        .strip_prefix("model-")
        .and_then(|s| s.strip_suffix(".safetensors"))
    else {
        return false;
    };
    let b = rest.as_bytes();
    b.len() == 14
        && &b[5..9] == b"-of-"
        && b[..5].iter().all(u8::is_ascii_digit)
        && b[9..14].iter().all(u8::is_ascii_digit)
}

/// Match leftover temporary files created by prior `SIGKILL`'d runs of this writer.
pub(super) fn is_leftover_partial(name: &str) -> bool {
    name.starts_with(".model") && name.contains(".tmp.")
}

/// Validate tensor declarations, returning each tensor's checked byte count and checked total.
pub(super) fn validate_specs(specs: &[RawTensorSpec]) -> Result<(Vec<u64>, u64)> {
    if specs.is_empty() {
        return Err(Error::InvalidArgument(
            "safetensors write: tensor list must not be empty".into(),
        ));
    }
    let mut seen = HashSet::with_capacity(specs.len());
    let mut sizes = Vec::with_capacity(specs.len());
    let mut total = 0u64;
    for s in specs {
        if s.name == "__metadata__" {
            return Err(Error::InvalidArgument(
                "safetensors write: reserved tensor name \"__metadata__\"".into(),
            ));
        }
        if !seen.insert(s.name.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "safetensors write: duplicate tensor name \"{}\"",
                s.name
            )));
        }
        let n = s.nbytes()?;
        total = total.checked_add(n).ok_or_else(|| {
            Error::InvalidArgument("safetensors write: total tensor byte count overflows u64".into())
        })?;
        sizes.push(n);
    }
    Ok((sizes, total))
}

/// Build an 8-byte space-padded JSON header for one shard and verify `<= MAX_HEADER_BYTES`.
pub(super) fn build_padded_header(
    specs: &[RawTensorSpec],
    sizes: &[u64],
    indices: &[usize],
    metadata: &[(String, String)],
) -> Result<Vec<u8>> {
    let mut header = Vec::with_capacity(indices.len() + usize::from(!metadata.is_empty()));
    if !metadata.is_empty() {
        let m = metadata
            .iter()
            .map(|(k, v)| (k.clone(), Json::String(v.clone())))
            .collect();
        header.push(("__metadata__".to_string(), Json::Object(m)));
    }
    let mut offset = 0u64;
    for &idx in indices {
        let s = &specs[idx];
        let n = sizes[idx];
        let end = offset.checked_add(n).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "safetensors write: tensor \"{}\" offset overflows u64",
                s.name
            ))
        })?;
        let entry = vec![
            ("dtype".to_string(), Json::String(s.dtype.clone())),
            (
                "shape".to_string(),
                Json::Array(s.shape.iter().map(|&d| Json::from_u64(d as u64)).collect()),
            ),
            (
                keys::DATA_OFFSETS.to_string(),
                Json::Array(vec![Json::from_u64(offset), Json::from_u64(end)]),
            ),
        ];
        header.push((s.name.clone(), Json::Object(entry)));
        offset = end;
    }
    let mut h = Json::Object(header).to_json().into_bytes();
    json::parse_bytes(&h).map_err(|e| Error::InvalidArgument(format!("safetensors write: header: {e}")))?;
    h.resize(h.len().div_ceil(8) * 8, b' ');
    if h.len() > MAX_HEADER_BYTES {
        return Err(Error::InvalidArgument(format!(
            "safetensors write: header of {} bytes exceeds {MAX_HEADER_BYTES}",
            h.len()
        )));
    }
    Ok(h)
}

/// Validate `out_dir` (refusing symlinks and non-directories, creating if missing) and open a
/// `O_NOFOLLOW | O_DIRECTORY` handle to it.
pub(super) fn validate_output_dir(out_dir: &Path, create_missing: bool) -> Result<File> {
    match std::fs::symlink_metadata(out_dir) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Err(unsafe_path_err(out_dir));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound && create_missing => {
            std::fs::create_dir_all(out_dir)
                .map_err(|err| Error::Io(format!("{}: {err}", out_dir.display())))?;
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(unsafe_path_err(out_dir));
        }
        Err(e) => return Err(Error::Io(format!("{}: {e}", out_dir.display()))),
    }
    fs::open_dir_nofollow(out_dir).map_err(|e| {
        if fs::is_nofollow_err(&e) || e.kind() == ErrorKind::NotADirectory {
            unsafe_path_err(out_dir)
        } else {
            Error::Io(format!("{}: {e}", out_dir.display()))
        }
    })
}

/// Build the input file collision set (`FileId`s and canonicalized paths).
pub(super) fn collect_input_identities(
    input_files: &[PathBuf],
    input_file_ids: &[fs::FileId],
) -> (HashSet<fs::FileId>, HashSet<PathBuf>) {
    let mut ids: HashSet<fs::FileId> = input_file_ids.iter().copied().collect();
    let mut canon = HashSet::new();
    for p in input_files {
        if let Ok(id) = fs::path_file_id(p) {
            ids.insert(id);
        }
        if let Ok(c) = std::fs::canonicalize(p) {
            canon.insert(c);
        } else {
            canon.insert(p.clone());
        }
    }
    (ids, canon)
}

/// Scan `out_dir`: warn on leftover `.model*.tmp.*` files, refuse symlink/non-regular targets or
/// existing owned artifacts, refuse input collisions, and return the owned artifact snapshot.
pub(super) fn scan_output_dir(
    out_dir: &Path,
    planned_targets: &HashSet<String>,
    input_ids: &HashSet<fs::FileId>,
    input_canon: &HashSet<PathBuf>,
    overwrite: bool,
    emit_leftover_warning: bool,
) -> Result<BTreeMap<String, (PathBuf, fs::FileId)>> {
    let canon_dir = std::fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
    for name in planned_targets {
        let p = out_dir.join(name);
        if input_canon.contains(&canon_dir.join(name)) || input_canon.contains(&p) {
            return Err(collision_err(&p));
        }
    }
    let mut leftovers = Vec::new();
    let mut existing = BTreeMap::new();
    let rd = std::fs::read_dir(out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
    for entry in rd {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        if is_leftover_partial(name) {
            leftovers.push(name.to_string());
            continue;
        }
        if !planned_targets.contains(name) && !is_owned_model_artifact(name) {
            continue;
        }
        let path = out_dir.join(name);
        let md = std::fs::symlink_metadata(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        if md.file_type().is_symlink() || !md.is_file() {
            return Err(unsafe_path_err(&path));
        }
        let id = fs::path_file_id_nofollow(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let cpath = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if input_ids.contains(&id) || input_canon.contains(&cpath) {
            return Err(collision_err(&path));
        }
        existing.insert(name.to_string(), (path, id));
    }
    if emit_leftover_warning && !leftovers.is_empty() {
        leftovers.sort();
        eprintln!(
            "warn: safetensors write: found leftover partial file(s) in \"{}\": {}",
            out_dir.display(),
            leftovers.join(", ")
        );
    }
    if !existing.is_empty() && !overwrite {
        return Err(already_contains_err(out_dir));
    }
    Ok(existing)
}

/// Create a unique `.tmp` staged file in `out_dir` using `create_new` + `O_NOFOLLOW`.
pub(super) fn create_staged_file(out_dir: &Path, final_name: &str) -> Result<(StagedFile, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".{final_name}.tmp.{pid}.{seq}");
        let tmp_path = out_dir.join(&tmp_name);
        match fs::OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                let file_id = fs::file_id(&file)
                    .map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
                return Ok((
                    StagedFile {
                        final_name: final_name.to_string(),
                        tmp_name,
                        tmp_path,
                        file_id,
                        active: true,
                    },
                    file,
                ));
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp_path.display()))),
        }
    }
    Err(Error::Io(format!(
        "{}: no free temporary file name for {final_name}",
        out_dir.display()
    )))
}

fn rename_excl_names(dir_fd: &File, from: &str, to: &str) -> std::io::Result<()> {
    let f = CString::new(from.as_bytes()).map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    let t = CString::new(to.as_bytes()).map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    rename_exclusive_at(dir_fd, &f, dir_fd, &t)
}

fn unlink_name(dir_fd: &File, name: &str) -> std::io::Result<()> {
    let c = CString::new(name.as_bytes()).map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    unlink_at(dir_fd, &c)
}

/// Directory fsync tolerating filesystems where dir fsync is unsupported/EINVAL.
pub(super) fn sync_dir_best_effort(dir: &Path) -> Result<()> {
    match sys::sync_dir(dir) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::PermissionDenied | ErrorKind::InvalidInput | ErrorKind::Unsupported
            ) || fs::is_clone_fallback_err(&e) =>
        {
            Ok(())
        }
        Err(e) => Err(Error::Io(format!("{}: {e}", dir.display()))),
    }
}

fn verify_regular_and_id(path: &Path, expected_id: fs::FileId) -> std::result::Result<bool, Error> {
    match std::fs::symlink_metadata(path) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_file() {
                return Ok(false);
            }
            Ok(fs::path_file_id_nofollow(path).ok() == Some(expected_id))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(format!("{}: {e}", path.display()))),
    }
}

/// Verify that `INDEX_FILE` still matches the preflight snapshot (same `FileId` or still absent).
fn check_prior_index_state(
    out_dir: &Path,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
) -> Result<()> {
    let idx_path = out_dir.join(INDEX_FILE);
    match existing_owned.get(INDEX_FILE) {
        Some((_, orig_id)) => {
            if !verify_regular_and_id(&idx_path, *orig_id)? {
                return Err(Error::Io(format!(
                    "safetensors write: prior index \"{}\" changed before commit; output unchanged",
                    idx_path.display()
                )));
            }
        }
        None => match std::fs::symlink_metadata(&idx_path) {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Ok(md) if md.file_type().is_symlink() || !md.is_file() => {
                return Err(unsafe_path_err(&idx_path));
            }
            Ok(_) => {
                return Err(Error::Io(format!(
                    "safetensors write: unexpected index \"{}\" appeared before commit; output unchanged",
                    idx_path.display()
                )));
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", idx_path.display()))),
        },
    }
    Ok(())
}

/// Unwind every recorded journal step in reverse order without ever clobbering a foreign file.
fn rollback_journal(
    out_dir: &Path,
    dir_fd: &File,
    journal: Vec<ShardMoveState>,
    cause: Error,
) -> Error {
    let mut rollback_failure: Option<(PathBuf, String)> = None;
    let mut record_err = |path: PathBuf, msg: String| {
        if rollback_failure.is_none() {
            rollback_failure = Some((path, msg));
        }
    };
    let restore_bak = |final_name: &str, bak_name: &str, orig_id: fs::FileId| -> std::result::Result<(), String> {
        if !verify_regular_and_id(&out_dir.join(bak_name), orig_id).unwrap_or(false) {
            return Err("backup file identity changed".into());
        }
        rename_excl_names(dir_fd, bak_name, final_name).map_err(|e| e.to_string())
    };
    for entry in journal.into_iter().rev() {
        match entry {
            ShardMoveState::BackedUpOnly { final_name, bak_name, orig_id } => {
                if let Err(msg) = restore_bak(&final_name, &bak_name, orig_id) {
                    record_err(out_dir.join(&final_name), msg);
                }
            }
            ShardMoveState::Published { final_name, tmp_name, committed_id, backup } => {
                let final_path = out_dir.join(&final_name);
                if !verify_regular_and_id(&final_path, committed_id).unwrap_or(false) {
                    record_err(final_path, "published file identity changed".into());
                    continue;
                }
                let moved_out = if backup.is_some() {
                    if rename_excl_names(dir_fd, &final_name, &tmp_name).is_ok() {
                        let _ = unlink_name(dir_fd, &tmp_name);
                        Ok(())
                    } else {
                        unlink_name(dir_fd, &final_name)
                    }
                } else {
                    unlink_name(dir_fd, &final_name)
                };
                if let Err(e) = moved_out {
                    record_err(final_path, e.to_string());
                    continue;
                }
                if let Some((bak_name, orig_id)) = backup
                    && let Err(msg) = restore_bak(&final_name, &bak_name, orig_id)
                {
                    record_err(final_path, msg);
                }
            }
        }
    }
    let _ = sync_dir_best_effort(out_dir);
    if let Some((path, err)) = rollback_failure {
        return Error::Io(format!(
            "safetensors write: commit failed ({cause}) and rollback could not restore \"{}\": {err}",
            path.display()
        ));
    }
    cause
}

fn next_bak_name(final_name: &str) -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(".{final_name}.bak.{}.{seq}", std::process::id())
}

/// Atomically publish all staged shards (and staged index when `N >= 2`) with pre-commit
/// identity/collision revalidation, immediate `BackedUpOnly` journaling, non-clobbering rollback,
/// and post-barrier ownership-verified stale cleanup.
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_with_journal_rollback(
    out_dir: &Path,
    staged_shards: &mut [StagedFile],
    staged_index: &mut Option<StagedFile>,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
    input_ids: &HashSet<fs::FileId>,
    input_canon: &HashSet<PathBuf>,
    overwrite: bool,
    #[cfg(test)] fail_at: Option<FailPublishAt>,
) -> Result<()> {
    let dir_fd = validate_output_dir(out_dir, false)?;

    let mut planned_targets: HashSet<String> = staged_shards
        .iter()
        .map(|s| s.final_name.clone())
        .collect();
    if let Some(idx) = staged_index.as_ref() {
        planned_targets.insert(idx.final_name.clone());
    }

    // Re-check symlinks, collisions, and late-created files (when !overwrite) BEFORE any rename.
    let _ = scan_output_dir(
        out_dir,
        &planned_targets,
        input_ids,
        input_canon,
        overwrite,
        false,
    )?;
    check_prior_index_state(out_dir, existing_owned)?;

    // Re-verify every staged file identity (shards 1..=N AND staged index) BEFORE any rename.
    for s in staged_shards.iter_mut() {
        if !verify_regular_and_id(&s.tmp_path, s.file_id)? {
            s.active = false;
            return Err(staged_replaced_err(&s.tmp_path));
        }
    }
    if let Some(idx) = staged_index.as_mut()
        && !verify_regular_and_id(&idx.tmp_path, idx.file_id)?
    {
        idx.active = false;
        return Err(staged_replaced_err(&idx.tmp_path));
    }

    let mut journal: Vec<ShardMoveState> = Vec::with_capacity(staged_shards.len() + 1);
    let mut backups_to_unlink: Vec<(String, fs::FileId)> = Vec::new();

    // Publish shards 1..=N.
    for s in staged_shards.iter_mut() {
        let final_path = out_dir.join(&s.final_name);

        let mut backup_entry: Option<(String, fs::FileId)> = None;
        if overwrite {
            match std::fs::symlink_metadata(&final_path) {
                Ok(md) => {
                    if md.file_type().is_symlink() || !md.is_file() {
                        return Err(rollback_journal(out_dir, &dir_fd, journal, unsafe_path_err(&final_path)));
                    }
                    let Some((_, orig_id)) = existing_owned.get(&s.final_name) else {
                        let cause = Error::Io(format!("safetensors write: target \"{}\" appeared after preflight", final_path.display()));
                        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
                    };
                    if fs::path_file_id_nofollow(&final_path).ok() != Some(*orig_id) {
                        let cause = Error::Io(format!("safetensors write: target \"{}\" changed before overwrite", final_path.display()));
                        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
                    }
                    let bak_name = next_bak_name(&s.final_name);
                    if let Err(e) = rename_excl_names(&dir_fd, &s.final_name, &bak_name) {
                        return Err(rollback_journal(out_dir, &dir_fd, journal, fs::format_replace_io_err(&final_path, e)));
                    }
                    journal.push(ShardMoveState::BackedUpOnly {
                        final_name: s.final_name.clone(),
                        bak_name: bak_name.clone(),
                        orig_id: *orig_id,
                    });
                    backup_entry = Some((bak_name, *orig_id));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(rollback_journal(out_dir, &dir_fd, journal, Error::Io(format!("{}: {e}", final_path.display())))),
            }
        }

        #[cfg(test)]
        if let Some(FailPublishAt::AfterBackupBeforePublish(target)) = fail_at
            && s.final_name == target
        {
            let cause = Error::Io(format!("injected failure after backup before publish of {}", s.final_name));
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }

        if let Err(e) = rename_excl_names(&dir_fd, &s.tmp_name, &s.final_name) {
            let cause = if !overwrite && e.kind() == ErrorKind::AlreadyExists {
                already_contains_err(out_dir)
            } else {
                fs::format_replace_io_err(&final_path, e)
            };
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        s.active = false;
        if let Some((bak_name, orig_id)) = backup_entry {
            backups_to_unlink.push((bak_name.clone(), orig_id));
            journal.pop();
            journal.push(ShardMoveState::Published {
                final_name: s.final_name.clone(),
                tmp_name: s.tmp_name.clone(),
                committed_id: s.file_id,
                backup: Some((bak_name, orig_id)),
            });
        } else {
            journal.push(ShardMoveState::Published {
                final_name: s.final_name.clone(),
                tmp_name: s.tmp_name.clone(),
                committed_id: s.file_id,
                backup: None,
            });
        }
    }

    if let Err(cause) = sync_dir_best_effort(out_dir) {
        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
    }

    // Commit barrier: for N >= 2 publish index LAST; for N == 1 shard 1 + sync_dir IS the barrier.
    if let Some(idx) = staged_index.as_mut() {
        if !verify_regular_and_id(&idx.tmp_path, idx.file_id)? {
            idx.active = false;
            let cause = Error::Io(format!("safetensors write: staged index \"{}\" was replaced before commit", idx.tmp_path.display()));
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        if let Err(cause) = check_prior_index_state(out_dir, existing_owned) {
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        let idx_path = out_dir.join(&idx.final_name);
        let mut idx_backup: Option<(String, fs::FileId)> = None;
        if overwrite && let Some((_, orig_id)) = existing_owned.get(INDEX_FILE) {
            let bak_name = next_bak_name(INDEX_FILE);
            if let Err(e) = rename_excl_names(&dir_fd, &idx.final_name, &bak_name) {
                return Err(rollback_journal(out_dir, &dir_fd, journal, fs::format_replace_io_err(&idx_path, e)));
            }
            journal.push(ShardMoveState::BackedUpOnly {
                final_name: INDEX_FILE.to_string(),
                bak_name: bak_name.clone(),
                orig_id: *orig_id,
            });
            idx_backup = Some((bak_name, *orig_id));
        }
        if let Err(e) = rename_excl_names(&dir_fd, &idx.tmp_name, &idx.final_name) {
            let cause = if !overwrite && e.kind() == ErrorKind::AlreadyExists {
                already_contains_err(out_dir)
            } else {
                fs::format_replace_io_err(&idx_path, e)
            };
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        idx.active = false;
        if let Some((bak_name, orig_id)) = idx_backup {
            backups_to_unlink.push((bak_name, orig_id));
            journal.pop();
        }
        sync_dir_best_effort(out_dir)?;
    }

    // ---- Post-barrier cleanup (ONLY after commit barrier has succeeded) ----
    let mut unlinked_names: HashSet<String> = HashSet::new();

    // For N == 1 overwriting a sharded directory (e.g. 3 -> 1): unlink stale index FIRST and sync
    // BEFORE unlinking stale shards so a stale index can never point at deleted shards.
    if staged_index.is_none()
        && let Some((idx_path, orig_idx_id)) = existing_owned.get(INDEX_FILE)
        && verify_regular_and_id(idx_path, *orig_idx_id).unwrap_or(false)
    {
        let _ = unlink_name(&dir_fd, INDEX_FILE);
        unlinked_names.insert(INDEX_FILE.to_string());
        sync_dir_best_effort(out_dir)?;
    }

    // Unlink backup files whose identity still matches orig_id.
    for (bak_name, orig_id) in backups_to_unlink {
        if verify_regular_and_id(&out_dir.join(&bak_name), orig_id).unwrap_or(false) {
            let _ = unlink_name(&dir_fd, &bak_name);
        }
    }

    // Unlink stale owned artifacts not in the newly committed set, strictly verifying FileId.
    for (name, (path, orig_id)) in existing_owned {
        if planned_targets.contains(name)
            || unlinked_names.contains(name)
            || !is_owned_model_artifact(name)
        {
            continue;
        }
        if verify_regular_and_id(path, *orig_id).unwrap_or(false) {
            let _ = unlink_name(&dir_fd, name);
        }
    }

    sync_dir_best_effort(out_dir)?;
    Ok(())
}
