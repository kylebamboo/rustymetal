//! Crash-safe periodic checkpoint staging, atomic step-directory commit, `latest.json` pointer,
//! and `--keep-last-checkpoints` pruning (`docs/FP_CONTRACT_LORA_RESUME.md`).

use super::ema_export::verify_ema_export_dir_present;
use super::fs::{
    MAX_JSON_BYTES, MAX_STAGING_NAME_RETRIES, ensure_safe_existing_dir, ensure_safe_output_dir,
    io_err, normalize_lexical_path, read_capped_regular_file, sync_dir, unsafe_dir, unsafe_file,
    validate_single_filename, write_atomic_file_checked,
};
use super::schema::SaveReason;
use crate::json::{self, Json};
use crate::lora::{CONFIG_FILE, EMA_EXPORT_DIR, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::{Error, Result};
use kernels::metal::sys::fs::{
    file_id, is_nofollow_err, open_dir_nofollow, path_file_id_nofollow, sync_dir_file,
};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Subdirectory under `<out>` holding versioned periodic snapshots (`step-DDDDDD/`) and `latest.json`.
pub const CHECKPOINTS_DIR: &str = "checkpoints";
/// Atomic JSON pointer under `<out>/checkpoints/` recording the most recent committed checkpoint.
pub const LATEST_CHECKPOINT_FILE: &str = "latest.json";
/// Format identifier for `<out>/checkpoints/latest.json`.
pub const LATEST_CHECKPOINT_FORMAT: &str = "rustymetal.lora-checkpoint-latest";
/// Schema version for `<out>/checkpoints/latest.json`.
pub const LATEST_CHECKPOINT_VERSION: u64 = 1;

static PERIODIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// CLI configuration for in-process periodic checkpointing (`--save-every`, `--keep-last-checkpoints`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PeriodicCheckpointConfig {
    pub save_every: Option<u64>,
    pub keep_last_checkpoints: Option<usize>,
}

impl PeriodicCheckpointConfig {
    pub fn is_enabled(&self) -> bool {
        self.save_every.is_some()
    }

    /// Fail-closed pre-load validation for `--save-every` and `--keep-last-checkpoints`.
    pub fn validate_cli(&self) -> Result<()> {
        if self.save_every == Some(0) {
            return Err(Error::InvalidArgument("--save-every must be >= 1".into()));
        }
        if self.keep_last_checkpoints == Some(0) {
            return Err(Error::InvalidArgument("--keep-last-checkpoints must be >= 1".into()));
        }
        if self.keep_last_checkpoints.is_some() && self.save_every.is_none() {
            return Err(Error::InvalidArgument("--keep-last-checkpoints requires --save-every".into()));
        }
        Ok(())
    }

    /// Read-only pre-load destination safety check (never creates directories).
    /// If `out_dir`, `out_dir/checkpoints`, or `out_dir/checkpoints/latest.json` already exists,
    /// verifies non-symlink and expected directory/file type, failing closed with
    /// [`Error::InvalidArgument`].
    pub fn validate_destination_preload(out_dir: &Path) -> Result<()> {
        let out_dir = normalize_lexical_path(out_dir);
        match std::fs::symlink_metadata(&out_dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                return Err(Error::InvalidArgument(format!(
                    "lora checkpoint: REFUSED: unsafe directory or symlink at '{}': {e}",
                    out_dir.display()
                )));
            }
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_dir() {
                    return Err(unsafe_dir(&out_dir));
                }
            }
        }
        let checkpoints_dir = out_dir.join(CHECKPOINTS_DIR);
        match std::fs::symlink_metadata(&checkpoints_dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                return Err(Error::InvalidArgument(format!(
                    "lora checkpoint: REFUSED: unsafe directory or symlink at '{}': {e}",
                    checkpoints_dir.display()
                )));
            }
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_dir() {
                    return Err(unsafe_dir(&checkpoints_dir));
                }
            }
        }
        let latest_path = checkpoints_dir.join(LATEST_CHECKPOINT_FILE);
        match std::fs::symlink_metadata(&latest_path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::InvalidArgument(format!(
                "lora checkpoint: REFUSED: unsafe file or symlink at '{}': {e}",
                latest_path.display()
            ))),
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    Err(unsafe_file(&latest_path))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Returns `true` when a periodic snapshot should fire at `completed_steps` (`< end_step`).
    pub fn should_save(&self, completed_steps: usize, end_step: usize) -> bool {
        let Some(every) = self.save_every else {
            return false;
        };
        every >= 1
            && completed_steps > 0
            && completed_steps < end_step
            && (completed_steps as u64).is_multiple_of(every)
    }
}

/// Canonical periodic checkpoint directory name (`step-DDDDDD`).
pub fn step_dir_name(completed_steps: u64) -> String {
    format!("step-{completed_steps:06}")
}

/// Parse a canonical `step-DDDDDD` directory name, rejecting non-canonical, temporary, or
/// malformed names (e.g. `.tmp-step-...`, `.old-step-...`, `step-2`, `step-0000002`).
pub fn parse_canonical_step_dir(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("step-")?;
    if rest.len() < 6 || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let step: u64 = rest.parse().ok()?;
    (step_dir_name(step) == name).then_some(step)
}

/// If `dir` is a canonical `<root>/checkpoints/step-DDDDDD` periodic snapshot path, return
/// `<root>` (normalizing an empty relative parent to `"."`). Otherwise return `None`.
pub fn periodic_parent_root(dir: &Path) -> Option<&Path> {
    let name = dir.file_name()?.to_str()?;
    parse_canonical_step_dir(name)?;
    let parent = dir.parent()?;
    if parent.file_name().and_then(|n| n.to_str()) == Some(CHECKPOINTS_DIR) {
        let root = parent.parent()?;
        if root.as_os_str().is_empty() {
            Some(Path::new("."))
        } else {
            Some(root)
        }
    } else {
        None
    }
}

/// Metadata stored in `<out>/checkpoints/latest.json` via `crate::json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatestCheckpoint {
    pub completed_steps: u64,
    pub total_steps: u64,
    pub path: String,
    pub save_reason: SaveReason,
}

impl LatestCheckpoint {
    /// Deterministic sorted-key RFC 8259 JSON serialization.
    pub fn to_json(&self) -> String {
        let fields = [
            ("completed_steps", Json::from_u64(self.completed_steps)),
            ("format", Json::String(LATEST_CHECKPOINT_FORMAT.to_string())),
            ("path", Json::String(self.path.clone())),
            ("save_reason", Json::String(self.save_reason.as_str().to_string())),
            ("total_steps", Json::from_u64(self.total_steps)),
            ("version", Json::from_u64(LATEST_CHECKPOINT_VERSION)),
        ];
        let mut out = String::from("{\n");
        for (i, (k, v)) in fields.iter().enumerate() {
            out.push_str("  ");
            json::write_string(k, &mut out);
            out.push_str(": ");
            out.push_str(&v.to_json());
            out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
        }
        out.push_str("}\n");
        out
    }

    /// Strict RFC 8259 deserialization of `latest.json`.
    pub fn from_json(j: &Json) -> Result<Self> {
        const KEYS: &[&str] = &["completed_steps", "format", "path", "save_reason", "total_steps", "version"];
        let obj = j.as_object().ok_or_else(|| Error::Format("latest.json: expected JSON object".into()))?;
        for (k, _) in obj {
            if !KEYS.contains(&k.as_str()) {
                return Err(Error::Format(format!("latest.json: unknown field '{k}'")));
            }
        }
        for &req in KEYS {
            if j.get(req).is_none() {
                return Err(Error::Format(format!("latest.json: missing field '{req}'")));
            }
        }
        let fmt = j
            .get("format")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format("latest.json: field 'format' must be a string".into()))?;
        if fmt != LATEST_CHECKPOINT_FORMAT {
            return Err(Error::Format(format!(
                "latest.json: unsupported format {fmt:?} (expected {LATEST_CHECKPOINT_FORMAT:?})"
            )));
        }
        let ver = j
            .get("version")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("latest.json: field 'version' must be a non-negative integer".into()))?;
        if ver != LATEST_CHECKPOINT_VERSION {
            return Err(Error::Format(format!(
                "latest.json: unsupported version {ver} (expected {LATEST_CHECKPOINT_VERSION})"
            )));
        }
        let completed_steps = j
            .get("completed_steps")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("latest.json: field 'completed_steps' must be a non-negative integer".into()))?;
        let total_steps = j
            .get("total_steps")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("latest.json: field 'total_steps' must be a non-negative integer".into()))?;
        if completed_steps > total_steps {
            return Err(Error::Format(format!(
                "latest.json: completed_steps ({completed_steps}) exceeds total_steps ({total_steps})"
            )));
        }
        let path = j
            .get("path")
            .and_then(Json::as_str)
            .map(str::to_string)
            .ok_or_else(|| Error::Format("latest.json: field 'path' must be a string".into()))?;
        if path.is_empty() {
            return Err(Error::Format("latest.json: field 'path' must not be empty".into()));
        }
        let reason_str = j
            .get("save_reason")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format("latest.json: field 'save_reason' must be a string".into()))?;
        let save_reason = SaveReason::parse(reason_str)
            .map_err(|_| Error::Format(format!("latest.json: invalid save_reason {reason_str:?}")))?;
        Ok(LatestCheckpoint { completed_steps, total_steps, path, save_reason })
    }
}

/// Atomically write `<out_dir>/checkpoints/latest.json` via `crate::json` + `O_NOFOLLOW` staging.
pub fn write_latest_checkpoint(out_dir: &Path, latest: &LatestCheckpoint) -> Result<()> {
    let out_dir = normalize_lexical_path(out_dir);
    ensure_safe_output_dir(&out_dir)?;
    let checkpoints_dir = out_dir.join(CHECKPOINTS_DIR);
    let existed = std::fs::symlink_metadata(&checkpoints_dir).is_ok();
    ensure_safe_output_dir(&checkpoints_dir)?;
    if !existed {
        sync_dir(&out_dir)?;
    }
    write_atomic_file_checked(&checkpoints_dir, LATEST_CHECKPOINT_FILE, latest.to_json().as_bytes())
}

/// Safely read and validate `<out_dir>/checkpoints/latest.json`.
pub fn read_latest_checkpoint(out_dir: &Path) -> Result<LatestCheckpoint> {
    let out_dir = normalize_lexical_path(out_dir);
    ensure_safe_existing_dir(&out_dir)?;
    let checkpoints_dir = out_dir.join(CHECKPOINTS_DIR);
    ensure_safe_existing_dir(&checkpoints_dir)?;
    let path = checkpoints_dir.join(LATEST_CHECKPOINT_FILE);
    let bytes = read_capped_regular_file(&path, MAX_JSON_BYTES)?;
    let parsed = json::parse_bytes(&bytes)?;
    LatestCheckpoint::from_json(&parsed)
}

/// Result of committing a periodic checkpoint directory and applying retention pruning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeriodicSaveResult {
    pub step_dir: PathBuf,
    pub pruned_steps: Vec<u64>,
}

/// RAII guard for `<out>/checkpoints/.tmp-step-{step:06}-{pid}-{seq}/`, bound to its `(dev, ino)`
/// via an open directory descriptor (`O_NOFOLLOW`). Uncommitted drops clean up only if `still_ours()`.
struct StagedDirGuard {
    path: PathBuf,
    dir_fd: File,
    committed: bool,
}

impl StagedDirGuard {
    fn create(checkpoints_dir: &Path, completed_steps: u64) -> Result<Self> {
        let pid = std::process::id();
        for _ in 0..MAX_STAGING_NAME_RETRIES {
            let seq = PERIODIC_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = checkpoints_dir.join(format!(".tmp-step-{completed_steps:06}-{pid}-{seq}"));
            match std::fs::create_dir(&path) {
                Ok(()) => {
                    let dir_fd = open_dir_nofollow(&path).map_err(|e| {
                        if is_nofollow_err(&e) {
                            unsafe_dir(&path)
                        } else {
                            let _ = std::fs::remove_dir(&path);
                            io_err(&path, e)
                        }
                    })?;
                    let fmd = dir_fd.metadata().map_err(|e| {
                        let _ = std::fs::remove_dir(&path);
                        io_err(&path, e)
                    })?;
                    let open_id = file_id(&dir_fd).map_err(|e| {
                        let _ = std::fs::remove_dir(&path);
                        io_err(&path, e)
                    })?;
                    let lmd = std::fs::symlink_metadata(&path).map_err(|e| io_err(&path, e))?;
                    let path_id = path_file_id_nofollow(&path).map_err(|e| {
                        if is_nofollow_err(&e) { unsafe_dir(&path) } else { io_err(&path, e) }
                    })?;
                    if lmd.file_type().is_symlink() || !fmd.is_dir() || open_id != path_id {
                        return Err(unsafe_dir(&path));
                    }
                    return Ok(StagedDirGuard { path, dir_fd, committed: false });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_err(&path, e)),
            }
        }
        Err(Error::Io(format!("{}: no free staged periodic checkpoint directory name", checkpoints_dir.display())))
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn still_ours(&self) -> bool {
        match (
            file_id(&self.dir_fd),
            std::fs::symlink_metadata(&self.path),
            path_file_id_nofollow(&self.path),
        ) {
            (Ok(open), Ok(lmd), Ok(path)) => !lmd.file_type().is_symlink() && lmd.is_dir() && open == path,
            _ => false,
        }
    }
}

impl Drop for StagedDirGuard {
    fn drop(&mut self) {
        if !self.committed && self.still_ours() {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn alloc_old_backup_path(checkpoints_dir: &Path, completed_steps: u64) -> Result<PathBuf> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = PERIODIC_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = checkpoints_dir.join(format!(".old-step-{completed_steps:06}-{pid}-{seq}"));
        match std::fs::symlink_metadata(&candidate) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(candidate),
            Ok(_) => continue,
            Err(e) => return Err(io_err(&candidate, e)),
        }
    }
    Err(Error::Io(format!("{}: no free backup directory name for step-{completed_steps:06}", checkpoints_dir.display())))
}

/// Stage a periodic checkpoint inside `<out_dir>/checkpoints/.tmp-step-{completed_steps:06}-{pid}-{seq}/`,
/// verify all required files and `(dev, ino)` ownership, atomically commit into
/// `<out_dir>/checkpoints/step-{completed_steps:06}/` + parent `sync_all()`, atomically update
/// `<out_dir>/checkpoints/latest.json`, and ONLY THEN prune oldest canonical `step-DDDDDD` dirs
/// beyond `keep_last`.
pub fn save_periodic_checkpoint<W>(
    out_dir: &Path,
    completed_steps: u64,
    total_steps: u64,
    keep_last: Option<usize>,
    extra_required_files: &[&str],
    write_into_staged: W,
) -> Result<PeriodicSaveResult>
where
    W: FnOnce(&Path) -> Result<()>,
{
    save_periodic_checkpoint_inner(
        out_dir,
        completed_steps,
        total_steps,
        keep_last,
        extra_required_files,
        write_into_staged,
        None::<fn(&Path) -> Result<()>>,
    )
}

/// Test hook variant exposing the staged `.tmp-step-...` path immediately prior to atomic rename.
#[doc(hidden)]
pub fn save_periodic_checkpoint_with_hook<W, H>(
    out_dir: &Path,
    completed_steps: u64,
    total_steps: u64,
    keep_last: Option<usize>,
    extra_required_files: &[&str],
    write_into_staged: W,
    precommit_hook: H,
) -> Result<PeriodicSaveResult>
where
    W: FnOnce(&Path) -> Result<()>,
    H: FnOnce(&Path) -> Result<()>,
{
    save_periodic_checkpoint_inner(
        out_dir,
        completed_steps,
        total_steps,
        keep_last,
        extra_required_files,
        write_into_staged,
        Some(precommit_hook),
    )
}

fn save_periodic_checkpoint_inner<W, H>(
    out_dir: &Path,
    completed_steps: u64,
    total_steps: u64,
    keep_last: Option<usize>,
    extra_required_files: &[&str],
    write_into_staged: W,
    precommit_hook: Option<H>,
) -> Result<PeriodicSaveResult>
where
    W: FnOnce(&Path) -> Result<()>,
    H: FnOnce(&Path) -> Result<()>,
{
    if keep_last == Some(0) {
        return Err(Error::InvalidArgument("--keep-last-checkpoints must be >= 1".into()));
    }
    for &extra in extra_required_files {
        validate_single_filename(extra)?;
    }
    let out_dir = normalize_lexical_path(out_dir);
    ensure_safe_output_dir(&out_dir)?;
    let checkpoints_dir = out_dir.join(CHECKPOINTS_DIR);
    let checkpoints_existed = std::fs::symlink_metadata(&checkpoints_dir).is_ok();
    ensure_safe_output_dir(&checkpoints_dir)?;
    if !checkpoints_existed {
        sync_dir(&out_dir)?;
    }

    let mut staged = StagedDirGuard::create(&checkpoints_dir, completed_steps)?;
    write_into_staged(staged.path())?;

    // Verify all 4 base checkpoint files + any extra files (e.g. dpo_ref_meta.json) are real files.
    for file in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE]
        .into_iter()
        .chain(extra_required_files.iter().copied())
    {
        let p = staged.path().join(file);
        match std::fs::symlink_metadata(&p) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    return Err(unsafe_file(&p));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::Io(format!(
                    "lora checkpoint: staged periodic dir '{}' missing required file '{file}'",
                    staged.path().display()
                )));
            }
            Err(e) => return Err(io_err(&p, e)),
        }
    }
    if staged.path().join(EMA_EXPORT_DIR).symlink_metadata().is_ok() {
        verify_ema_export_dir_present(staged.path())?;
    }
    sync_dir_file(&staged.dir_fd).map_err(|e| io_err(staged.path(), e))?;

    if let Some(hook) = precommit_hook {
        hook(staged.path())?;
    }

    ensure_safe_existing_dir(&checkpoints_dir)?;
    if !staged.still_ours() {
        staged.committed = true; // do not delete a third-party replacement
        return Err(Error::Io(format!(
            "lora checkpoint: staged periodic dir '{}' replaced pre-commit; unchanged",
            staged.path().display()
        )));
    }

    let step_name = step_dir_name(completed_steps);
    let target_dir = checkpoints_dir.join(&step_name);
    match std::fs::symlink_metadata(&target_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::rename(staged.path(), &target_dir).map_err(|re| {
                Error::Io(format!("{} -> {}: {re}", staged.path().display(), target_dir.display()))
            })?;
            staged.committed = true;
            sync_dir(&checkpoints_dir)?;
        }
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Err(unsafe_dir(&target_dir));
            }
            let target_id = path_file_id_nofollow(&target_dir).map_err(|e| {
                if is_nofollow_err(&e) { unsafe_dir(&target_dir) } else { io_err(&target_dir, e) }
            })?;
            let old_dir = alloc_old_backup_path(&checkpoints_dir, completed_steps)?;
            if !staged.still_ours() {
                staged.committed = true;
                return Err(Error::Io(format!(
                    "lora checkpoint: staged periodic dir '{}' replaced pre-commit; unchanged",
                    staged.path().display()
                )));
            }
            std::fs::rename(&target_dir, &old_dir).map_err(|re| {
                Error::Io(format!("{} -> {}: {re}", target_dir.display(), old_dir.display()))
            })?;
            if let Err(re) = std::fs::rename(staged.path(), &target_dir) {
                // Restore previous step directory on failed replacement rename.
                let _ = std::fs::rename(&old_dir, &target_dir);
                return Err(Error::Io(format!(
                    "{} -> {}: {re}",
                    staged.path().display(),
                    target_dir.display()
                )));
            }
            staged.committed = true;
            sync_dir(&checkpoints_dir)?;
            let old_md = std::fs::symlink_metadata(&old_dir).map_err(|e| io_err(&old_dir, e))?;
            let old_id = path_file_id_nofollow(&old_dir).map_err(|e| {
                if is_nofollow_err(&e) { unsafe_dir(&old_dir) } else { io_err(&old_dir, e) }
            })?;
            if old_md.file_type().is_symlink() || !old_md.is_dir() || target_id != old_id {
                return Err(unsafe_dir(&old_dir));
            }
            std::fs::remove_dir_all(&old_dir).map_err(|e| io_err(&old_dir, e))?;
            sync_dir(&checkpoints_dir)?;
        }
        Err(e) => return Err(io_err(&target_dir, e)),
    }

    let latest = LatestCheckpoint {
        completed_steps,
        total_steps,
        path: format!("{CHECKPOINTS_DIR}/{step_name}"),
        save_reason: SaveReason::PeriodicStep,
    };
    write_latest_checkpoint(&out_dir, &latest)?;

    let pruned_steps = if let Some(keep) = keep_last {
        prune_old_checkpoints(&checkpoints_dir, keep, completed_steps)?
    } else {
        Vec::new()
    };

    Ok(PeriodicSaveResult { step_dir: target_dir, pruned_steps })
}

/// Prune oldest canonical `step-DDDDDD` directories in `checkpoints_dir` beyond `keep_last`,
/// refusing symlinks and non-directory entries fail-closed and never deleting `protected_step`.
pub fn prune_old_checkpoints(checkpoints_dir: &Path, keep_last: usize, protected_step: u64) -> Result<Vec<u64>> {
    if keep_last == 0 {
        return Err(Error::InvalidArgument("--keep-last-checkpoints must be >= 1".into()));
    }
    let checkpoints_dir = normalize_lexical_path(checkpoints_dir);
    ensure_safe_existing_dir(&checkpoints_dir)?;
    let mut canonical: Vec<(u64, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&checkpoints_dir).map_err(|e| io_err(&checkpoints_dir, e))? {
        let entry = entry.map_err(|e| io_err(&checkpoints_dir, e))?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        let Some(step_num) = parse_canonical_step_dir(name) else {
            continue;
        };
        let path = entry.path();
        let md = std::fs::symlink_metadata(&path).map_err(|e| io_err(&path, e))?;
        if md.file_type().is_symlink() || !md.is_dir() {
            return Err(unsafe_dir(&path));
        }
        canonical.push((step_num, path));
    }
    canonical.sort_by_key(|(step, _)| *step);
    if canonical.len() <= keep_last {
        return Ok(Vec::new());
    }
    let mut to_remove = canonical.len() - keep_last;
    let mut pruned = Vec::with_capacity(to_remove);
    for (step_num, path) in canonical {
        if to_remove == 0 {
            break;
        }
        if step_num == protected_step {
            continue;
        }
        let md = std::fs::symlink_metadata(&path).map_err(|e| io_err(&path, e))?;
        if md.file_type().is_symlink() || !md.is_dir() {
            return Err(unsafe_dir(&path));
        }
        std::fs::remove_dir_all(&path).map_err(|e| io_err(&path, e))?;
        pruned.push(step_num);
        to_remove -= 1;
    }
    if !pruned.is_empty() {
        sync_dir(&checkpoints_dir)?;
    }
    Ok(pruned)
}
