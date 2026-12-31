//! Atomic zero-`unsafe` Mode-A training profile cache (`$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json`,
//! fallback `~/.cache/rustymetal/profiles`) and live-headroom hit revalidation (`approved-spec.md` §4.4).

use super::budget::{LIVE_STOP_CAP_NUM, PCT_DEN, ProbeBudget};
use super::profile_key::TRAIN_PROFILE_SCHEMA_VERSION;
use crate::json::{self, Json};
use crate::preflight::{Level, gt_frac};
use crate::{Error, Result};
use kernels::metal::sys::fs::{
    OpenNofollowOptions, create_dir_private, file_id, is_nofollow_err,
    open_dir_nofollow as sys_open_dir_nofollow, open_nofollow, path_file_id_nofollow,
    rename_replacing, sync_dir_file,
};
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Hard read cap for cached training profile JSON files (`64 KiB`).
pub const TRAIN_PROFILE_MAX_BYTES: usize = 64 * 1024;

/// Return true iff `key` is a valid 64-character lowercase ASCII hexadecimal SHA-256 digest.
pub(crate) fn is_valid_profile_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn normalize_dir(dir: &Path) -> PathBuf {
    PathBuf::from_iter(dir.components())
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Serialized schema-v1 Mode-A training profile record.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainProfileV1 {
    pub profile_key: String,
    pub num_layers: usize,
    pub batch: usize,
    pub ckpt_mask: Vec<bool>,
    pub measured_static_bytes: u64,
    pub measured_step_peak_bytes: u64,
    pub forward_rows_per_ms: f64,
    pub calibrated_ms: u64,
}

impl TrainProfileV1 {
    /// Deterministic RFC 8259 JSON serialization with sorted keys.
    pub fn to_json(&self) -> String {
        let f_rows = Json::from_f64(self.forward_rows_per_ms).unwrap_or(Json::from_u64(0));
        let obj = Json::Object(vec![
            ("batch".into(), Json::from_u64(self.batch as u64)),
            ("calibrated_ms".into(), Json::from_u64(self.calibrated_ms)),
            (
                "ckpt_mask".into(),
                Json::Array(self.ckpt_mask.iter().map(|&b| Json::Bool(b)).collect()),
            ),
            ("forward_rows_per_ms".into(), f_rows),
            ("measured_static_bytes".into(), Json::from_u64(self.measured_static_bytes)),
            ("measured_step_peak_bytes".into(), Json::from_u64(self.measured_step_peak_bytes)),
            ("num_layers".into(), Json::from_u64(self.num_layers as u64)),
            ("profile_key".into(), Json::String(self.profile_key.clone())),
            ("schema_version".into(), Json::from_u64(TRAIN_PROFILE_SCHEMA_VERSION)),
        ]);
        format!("{}\n", obj.to_json())
    }

    /// Strict RFC 8259 deserialization (rejects extra/missing/wrong-type keys and version mismatch).
    pub fn from_json(j: &Json) -> std::result::Result<Self, String> {
        const KEYS: &[&str] = &[
            "batch",
            "calibrated_ms",
            "ckpt_mask",
            "forward_rows_per_ms",
            "measured_static_bytes",
            "measured_step_peak_bytes",
            "num_layers",
            "profile_key",
            "schema_version",
        ];
        let obj = j.as_object().ok_or_else(|| "expected JSON object".to_string())?;
        for (k, _) in obj {
            if !KEYS.contains(&k.as_str()) {
                return Err(format!("unknown field '{k}'"));
            }
        }
        for &req in KEYS {
            if j.get(req).is_none() {
                return Err(format!("missing field '{req}'"));
            }
        }
        let ver = j
            .get("schema_version")
            .and_then(Json::as_u64)
            .ok_or_else(|| "schema_version must be integer".to_string())?;
        if ver != TRAIN_PROFILE_SCHEMA_VERSION {
            return Err(format!("unsupported schema_version {ver}"));
        }
        let profile_key = j
            .get("profile_key")
            .and_then(Json::as_str)
            .filter(|s| is_valid_profile_key(s))
            .ok_or_else(|| "invalid profile_key".to_string())?
            .to_string();
        let num_layers = j
            .get("num_layers")
            .and_then(Json::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| "invalid num_layers".to_string())?;
        let batch = j
            .get("batch")
            .and_then(Json::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| "invalid batch".to_string())?;
        let mask_arr = j
            .get("ckpt_mask")
            .and_then(Json::as_array)
            .ok_or_else(|| "ckpt_mask must be boolean array".to_string())?;
        let mut ckpt_mask = Vec::with_capacity(mask_arr.len());
        for (i, v) in mask_arr.iter().enumerate() {
            let b = v.as_bool().ok_or_else(|| format!("ckpt_mask[{i}] must be boolean"))?;
            ckpt_mask.push(b);
        }
        let measured_static_bytes = j
            .get("measured_static_bytes")
            .and_then(Json::as_u64)
            .ok_or_else(|| "invalid measured_static_bytes".to_string())?;
        let measured_step_peak_bytes = j
            .get("measured_step_peak_bytes")
            .and_then(Json::as_u64)
            .ok_or_else(|| "invalid measured_step_peak_bytes".to_string())?;
        let forward_rows_per_ms = j
            .get("forward_rows_per_ms")
            .and_then(Json::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| "invalid forward_rows_per_ms".to_string())?;
        let calibrated_ms = j
            .get("calibrated_ms")
            .and_then(Json::as_u64)
            .ok_or_else(|| "invalid calibrated_ms".to_string())?;
        Ok(Self {
            profile_key,
            num_layers,
            batch,
            ckpt_mask,
            measured_static_bytes,
            measured_step_peak_bytes,
            forward_rows_per_ms,
            calibrated_ms,
        })
    }
}

/// Resolve default training profiles directory from explicit env values (`XDG_CACHE_HOME` > `HOME`).
/// Returns `None` when both are unset or empty.
pub fn resolve_profile_dir_from(xdg_cache_home: Option<&str>, home: Option<&str>) -> Option<PathBuf> {
    if let Some(xdg) = xdg_cache_home.filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("rustymetal").join("profiles"));
    }
    let home = home.filter(|s| !s.is_empty())?;
    Some(PathBuf::from(home).join(".cache").join("rustymetal").join("profiles"))
}

/// Resolve default training profiles directory from process environment (`XDG_CACHE_HOME` > `HOME`).
pub fn default_train_profile_dir() -> Option<PathBuf> {
    let xdg = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_profile_dir_from(xdg.as_deref(), home.as_deref())
}

/// Build the cache filename `train-<sha256>.json` inside `dir`.
pub fn train_profile_path(dir: &Path, key_hex: &str) -> PathBuf {
    dir.join(format!("train-{key_hex}.json"))
}

/// Verbatim warning when neither `XDG_CACHE_HOME` nor `HOME` is set.
pub fn format_cache_unavailable_warning(cmd: &str) -> String {
    format!(
        "{cmd}: autotune: cache directory unavailable (XDG_CACHE_HOME and HOME unset); running probe without cache persistence"
    )
}

/// Verbatim warning when a cached profile fails schema or live-headroom revalidation.
pub fn format_ignore_cache_warning(cmd: &str, path: &Path, reason: &str) -> String {
    format!(
        "{cmd}: autotune: ignoring cached profile {} ({reason}); recalibrating",
        path.display()
    )
}

/// Revalidate a loaded cached profile against current model topology, key identity, batch bounds,
/// Dynamic-NTK safety, live headroom (`<= 95%`), and fresh Phase B assessment (`!= Refuse`).
/// For plans with unmeasured update costs, the current projection uses the larger of the measured
/// delta and analytical transient plus the reserve, within the same 94% cap as fresh admission.
#[allow(clippy::too_many_arguments)]
pub fn revalidate_cached_profile(
    profile: &TrainProfileV1,
    expected_key: &str,
    num_layers: usize,
    pinned_batch: Option<usize>,
    budget: &ProbeBudget,
    expected_deterministic_mask: impl FnOnce(usize) -> Result<Vec<bool>>,
    ntk_allowed: impl FnOnce(usize) -> bool,
    phase_b_level: impl FnOnce(usize, &[bool]) -> Result<(Level, Option<(u64, u64)>)>,
) -> std::result::Result<(), String> {
    if profile.profile_key != expected_key {
        return Err("profile key mismatch".into());
    }
    if profile.num_layers != num_layers || profile.ckpt_mask.len() != num_layers {
        return Err(format!(
            "layer count mismatch (cached {}, model {num_layers})",
            profile.ckpt_mask.len()
        ));
    }
    let count = profile.ckpt_mask.iter().filter(|&&b| b).count();
    let expected_mask = expected_deterministic_mask(count)
        .map_err(|e| format!("failed to derive deterministic mask: {e}"))?;
    if profile.ckpt_mask != expected_mask {
        return Err("cached mask does not match deterministic layer ordering".into());
    }
    if !(1..=4).contains(&profile.batch) {
        return Err(format!("cached batch {} outside 1..=4", profile.batch));
    }
    if let Some(pin) = pinned_batch
        && profile.batch != pin
    {
        return Err(format!("cached batch {} != pinned --batch {pin}", profile.batch));
    }
    if !ntk_allowed(profile.batch) {
        return Err(format!("cached batch {} disallowed by Dynamic-NTK schedule", profile.batch));
    }
    if profile.measured_step_peak_bytes < profile.measured_static_bytes {
        return Err("measured_step_peak_bytes < measured_static_bytes".into());
    }
    if budget.effective_budget_bytes == 0
        || gt_frac(
            profile.measured_step_peak_bytes,
            budget.effective_budget_bytes,
            LIVE_STOP_CAP_NUM,
            PCT_DEN,
        )
    {
        return Err("cached step peak exceeds 95% of live budget".into());
    }
    let delta = profile
        .measured_step_peak_bytes
        .saturating_sub(profile.measured_static_bytes);
    let adjusted = budget.m_static_metal.saturating_add(delta);
    if gt_frac(adjusted, budget.effective_budget_bytes, LIVE_STOP_CAP_NUM, PCT_DEN) {
        return Err("current static Metal + cached delta exceeds 95% of live budget".into());
    }
    let (level, projected) = phase_b_level(profile.batch, &profile.ckpt_mask)
        .map_err(|e| format!("phase B assessment error: {e}"))?;
    if level == Level::Refuse {
        return Err("Phase B assessment refused cached plan".into());
    }
    if let Some((transient, update_reserve)) = projected {
        let peak = budget.m_static_live.max(budget.m_static_metal)
            .saturating_add(delta.max(transient))
            .saturating_add(update_reserve);
        if !budget.projection_admissible(peak) {
            return Err("current static + cached or analytical transient + update reserve exceeds 94% of live budget".into());
        }
    }
    Ok(())
}

fn open_dir_nofollow(dir: &Path) -> std::result::Result<File, String> {
    let norm = normalize_dir(dir);
    let dir = norm.as_path();
    let md = std::fs::symlink_metadata(dir).map_err(|e| format!("dir stat failed: {e}"))?;
    if md.file_type().is_symlink() || !md.is_dir() {
        return Err("cache directory is not a real directory".into());
    }
    let path_id = path_file_id_nofollow(dir).map_err(|e| format!("dir stat failed: {e}"))?;
    let fd = sys_open_dir_nofollow(dir).map_err(|e| {
        if is_nofollow_err(&e) {
            "cache directory is a symlink".into()
        } else {
            format!("dir open failed: {e}")
        }
    })?;
    let fmd = fd.metadata().map_err(|e| format!("dir fstat failed: {e}"))?;
    let fd_id = file_id(&fd).map_err(|e| format!("dir fstat failed: {e}"))?;
    if !fmd.is_dir() || fd_id != path_id {
        return Err("cache directory identity changed".into());
    }
    Ok(fd)
}

/// Ensure `dir` exists as a real `0o700` directory hierarchy (refusing any symlinked component
/// at `rustymetal/` or `profiles/`).
fn ensure_private_dir(dir: &Path) -> Result<File> {
    let norm = normalize_dir(dir);
    let dir = norm.as_path();
    // Check existing ancestors that we own (`dir`, and its parent `rustymetal` if present).
    for ancestor in [dir.parent(), Some(dir)].into_iter().flatten() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_dir() {
                    return Err(Error::InvalidArgument(format!(
                        "train profile cache: refused non-directory or symlink at {}",
                        ancestor.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(Error::Io(format!("{}: {e}", ancestor.display()))),
        }
    }
    create_dir_private(dir, true).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    open_dir_nofollow(dir).map_err(|msg| Error::InvalidArgument(format!("{}: {msg}", dir.display())))
}

/// Read and parse a cached `train-<sha256>.json` file with `O_NOFOLLOW | O_NONBLOCK`, regular-file
/// verification, and a hard `64 KiB` cap. Returns `Ok(None)` on `NotFound`, `Err(reason)` on any
/// unsafe path, invalid key, oversized file, or malformed JSON.
pub fn read_train_profile(dir: &Path, key_hex: &str) -> std::result::Result<Option<TrainProfileV1>, String> {
    if !is_valid_profile_key(key_hex) {
        return Err("invalid profile_key (expected 64 lowercase hex characters)".into());
    }
    let norm = normalize_dir(dir);
    let dir = norm.as_path();
    let path = train_profile_path(dir, key_hex);
    match std::fs::symlink_metadata(dir) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Err("cache directory is not a real directory".into());
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cache dir stat failed: {e}")),
    }
    let _dir_fd = open_dir_nofollow(dir)?;
    match std::fs::symlink_metadata(&path) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_file() {
                return Err("cached profile is not a regular file".into());
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("stat failed: {e}")),
    }
    let file = match open_nofollow(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) if is_nofollow_err(&e) => {
            return Err("cached profile is a symlink".into());
        }
        Err(e) => return Err(format!("open failed: {e}")),
    };
    let fmd = file.metadata().map_err(|e| format!("fstat failed: {e}"))?;
    if !fmd.is_file() {
        return Err("cached profile is not a regular file".into());
    }
    if fmd.len() > TRAIN_PROFILE_MAX_BYTES as u64 {
        return Err(format!("size {} exceeds {} byte cap", fmd.len(), TRAIN_PROFILE_MAX_BYTES));
    }
    let mut buf = Vec::with_capacity(usize::try_from(fmd.len()).unwrap_or(0));
    file.take((TRAIN_PROFILE_MAX_BYTES as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    if buf.len() > TRAIN_PROFILE_MAX_BYTES {
        return Err(format!("size {} exceeds {} byte cap", buf.len(), TRAIN_PROFILE_MAX_BYTES));
    }
    let parsed = json::parse_bytes(&buf).map_err(|e| format!("invalid JSON: {e}"))?;
    TrainProfileV1::from_json(&parsed).map(Some)
}

struct TempProfileGuard {
    path: PathBuf,
    file: File,
    committed: bool,
}

impl TempProfileGuard {
    fn still_ours(&self) -> bool {
        match (
            file_id(&self.file),
            path_file_id_nofollow(&self.path),
            std::fs::symlink_metadata(&self.path),
        ) {
            (Ok(open_id), Ok(disk_id), Ok(lmd)) => {
                !lmd.file_type().is_symlink() && lmd.is_file() && open_id == disk_id
            }
            _ => false,
        }
    }
}

impl Drop for TempProfileGuard {
    fn drop(&mut self) {
        if !self.committed && self.still_ours() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Atomically persist `profile` into `dir/train-<key>.json` (`0o700` dirs, `0o600` `create_new |
/// O_NOFOLLOW` temp, file `sync_all()`, `(dev, ino)` & destination recheck, `rename()`, parent
/// dir `sync_all()`). Preserves any existing valid target on pre-publication failure.
pub fn write_train_profile_atomic(dir: &Path, profile: &TrainProfileV1) -> Result<PathBuf> {
    write_train_profile_atomic_with_hook(dir, profile, None::<fn(&Path) -> Result<()>>)
}

/// Test-hookable variant of [`write_train_profile_atomic`] invoking `precommit_hook(temp_path)`
/// right before the final identity check & rename.
#[doc(hidden)]
pub fn write_train_profile_atomic_with_hook<F>(
    dir: &Path,
    profile: &TrainProfileV1,
    precommit_hook: Option<F>,
) -> Result<PathBuf>
where
    F: FnOnce(&Path) -> Result<()>,
{
    if !is_valid_profile_key(&profile.profile_key) {
        return Err(Error::InvalidArgument(
            "train profile cache: invalid profile_key (expected 64 lowercase hex characters)".into(),
        ));
    }
    let norm = normalize_dir(dir);
    let dir = norm.as_path();
    let dir_fd = ensure_private_dir(dir)?;
    let dir_id = file_id(&dir_fd).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let target = train_profile_path(dir, &profile.profile_key);
    if let Ok(md) = std::fs::symlink_metadata(&target)
        && (md.file_type().is_symlink() || !md.is_file())
    {
        return Err(Error::InvalidArgument(format!(
            "train profile cache: refused non-regular target {}",
            target.display()
        )));
    }

    let pid = std::process::id();
    let mut guard = None;
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".train-{}-{pid}-{seq}.tmp", &profile.profile_key[..12]));
        match OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .nonblock(true)
            .open(&tmp)
        {
            Ok(file) => {
                guard = Some(TempProfileGuard {
                    path: tmp,
                    file,
                    committed: false,
                });
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp.display()))),
        }
    }
    let mut guard = guard.ok_or_else(|| {
        Error::Io(format!("{}: failed to allocate unique profile temp file", dir.display()))
    })?;

    let payload = profile.to_json();
    guard
        .file
        .write_all(payload.as_bytes())
        .map_err(|e| Error::Io(format!("{}: {e}", guard.path.display())))?;
    guard
        .file
        .sync_all()
        .map_err(|e| Error::Io(format!("{}: {e}", guard.path.display())))?;

    if let Some(hook) = precommit_hook {
        hook(&guard.path)?;
    }

    // Re-verify parent directory identity, temp file identity, and target file safety.
    let cur_dir_fd = open_dir_nofollow(dir)
        .map_err(|msg| Error::InvalidArgument(format!("{}: {msg}", dir.display())))?;
    let cur_dir_id =
        file_id(&cur_dir_fd).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    if dir_id != cur_dir_id {
        return Err(Error::Io(format!(
            "{}: cache directory replaced pre-commit",
            dir.display()
        )));
    }
    if !guard.still_ours() {
        guard.committed = true;
        return Err(Error::Io(format!(
            "{}: staged profile temp file replaced pre-commit",
            guard.path.display()
        )));
    }
    if let Ok(md) = std::fs::symlink_metadata(&target)
        && (md.file_type().is_symlink() || !md.is_file())
    {
        return Err(Error::InvalidArgument(format!(
            "train profile cache: refused non-regular target {}",
            target.display()
        )));
    }

    rename_replacing(&guard.path, &target)?;
    guard.committed = true;
    sync_dir_file(&cur_dir_fd).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    Ok(target)
}
