//! Atomic `tune_profile.json` writer (`schema_version: 2`) and `ledger.jsonl` audit logger.
//!
//! `tune_profile.json` matches [`rustymetal::preflight::autotune::resolve_tune_profile`] verbatim:
//! - Root `{ "schema_version": 2, "entries": [ ... ] }`
//! - Strictly keyed by the V2 host, binary, topology, draft and serving profile
//! - Written atomically via `O_CREAT | O_EXCL` sibling temp file + `sync_all` + `rename`
//! - Refuses symlinks and enforces `0o700` dir / `0o600` file permissions and the `4 MiB` cap.

use kernels::metal::sys::{O_NOFOLLOW, O_NONBLOCK};
use rustymetal::T1Thresholds;
use rustymetal::json::{self, Json};
use rustymetal::preflight::autotune::{
    TUNE_PROFILE_MAX_BYTES, TUNE_PROFILE_SCHEMA_VERSION, TuneProfileKey,
};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Read as _, Write as _};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Tuned `serve` knobs persisted alongside validated [`T1Thresholds`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeKnobs {
    pub spec_k: usize,
    pub kv_quant: String,
    pub attn: String,
    pub slots: usize,
    pub prefill_chunk: usize,
    pub profile: String,
    pub pruned_draft_head: String,
}

impl Default for ServeKnobs {
    fn default() -> Self {
        Self {
            spec_k: 0,
            kv_quant: "none".into(),
            attn: "exact".into(),
            slots: 2,
            prefill_chunk: 512,
            profile: "auto".into(),
            pruned_draft_head: "off".into(),
        }
    }
}

impl ServeKnobs {
    pub fn to_json(&self) -> Json {
        Json::Object(vec![
            ("spec_k".into(), Json::from_u64(self.spec_k as u64)),
            ("kv_quant".into(), Json::String(self.kv_quant.clone())),
            ("attn".into(), Json::String(self.attn.clone())),
            ("slots".into(), Json::from_u64(self.slots as u64)),
            ("prefill_chunk".into(), Json::from_u64(self.prefill_chunk as u64)),
            ("profile".into(), Json::String(self.profile.clone())),
            ("pruned_draft_head".into(), Json::String(self.pruned_draft_head.clone())),
        ])
    }
}

/// Complete `tune_profile.json` entry written by `rustymetal tune`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TuneProfileEntry {
    pub key: TuneProfileKey,
    pub t1_thresholds: T1Thresholds,
    pub serve_knobs: ServeKnobs,
    pub updated_unix_secs: u64,
}

impl TuneProfileEntry {
    pub fn to_json(&self) -> Json {
        let mut fields = self.key.json_fields();
        fields.extend([
            (
                "t1_thresholds".into(),
                Json::Object(vec![
                    ("t1_moe_mm_min_rows".into(), Json::from_u64(self.t1_thresholds.t1_moe_mm_min_rows as u64)),
                    ("t1_gemm_min_m".into(), Json::from_u64(u64::from(self.t1_thresholds.t1_gemm_min_m))),
                    (
                        "t1_gemm_mm64_min_m".into(),
                        Json::from_u64(u64::from(self.t1_thresholds.t1_gemm_mm64_min_m)),
                    ),
                    (
                        "t1_gguf_act_mm64_min_rows".into(),
                        Json::from_u64(self.t1_thresholds.t1_gguf_act_mm64_min_rows as u64),
                    ),
                    (
                        "flash_decode_splitk_target_tgs".into(),
                        Json::from_u64(self.t1_thresholds.flash_decode_splitk_target_tgs as u64),
                    ),
                    (
                        "slc_strip_budget_mib".into(),
                        Json::from_u64(self.t1_thresholds.slc_strip_budget_mib as u64),
                    ),
                ]),
            ),
            ("serve_knobs".into(), self.serve_knobs.to_json()),
            ("updated_unix_secs".into(), Json::from_u64(self.updated_unix_secs)),
        ]);
        Json::Object(fields)
    }
}

/// One JSONL audit record appended to `ledger.jsonl` for every evaluated lever candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct LedgerEntry {
    pub ts_unix_secs: u64,
    pub key: TuneProfileKey,
    pub lever: String,
    pub candidate: String,
    pub accepted: bool,
    pub gate: Option<String>,
    pub detail: String,
    pub message: Option<String>,
    pub primary_ci_lo_a1: Option<f64>,
    pub primary_ci_lo_a2: Option<f64>,
    pub secondary_ratio_a1: Option<f64>,
    pub secondary_ratio_a2: Option<f64>,
    pub thermal_state: Option<String>,
    pub power_source: Option<String>,
    pub invalidations: usize,
    pub command: String,
}

impl LedgerEntry {
    pub fn to_json_line(&self) -> String {
        let opt_f = |v: Option<f64>| v.and_then(Json::from_f64).unwrap_or(Json::Null);
        let opt_s = |v: &Option<String>| {
            v.as_ref().map_or(Json::Null, |s| Json::String(s.clone()))
        };
        let mut fields = self.key.json_fields();
        fields.extend([
            ("ts_unix_secs".into(), Json::from_u64(self.ts_unix_secs)),
            ("lever".into(), Json::String(self.lever.clone())),
            ("candidate".into(), Json::String(self.candidate.clone())),
            ("status".into(), Json::String(if self.accepted { "accepted" } else { "rejected" }.into())),
            ("gate".into(), opt_s(&self.gate)),
            ("detail".into(), Json::String(self.detail.clone())),
            ("message".into(), opt_s(&self.message)),
            ("primary_ci_lo_a1".into(), opt_f(self.primary_ci_lo_a1)),
            ("primary_ci_lo_a2".into(), opt_f(self.primary_ci_lo_a2)),
            ("secondary_ratio_a1".into(), opt_f(self.secondary_ratio_a1)),
            ("secondary_ratio_a2".into(), opt_f(self.secondary_ratio_a2)),
            ("thermal_state".into(), opt_s(&self.thermal_state)),
            ("power_source".into(), opt_s(&self.power_source)),
            ("invalidations".into(), Json::from_u64(self.invalidations as u64)),
            ("command".into(), Json::String(self.command.clone())),
        ]);
        Json::Object(fields)
        .to_json()
    }
}

/// Default `ledger.jsonl` sibling path alongside `tune_profile.json`.
pub fn default_ledger_path(profile_path: &Path) -> PathBuf {
    profile_path.parent().unwrap_or_else(|| Path::new(".")).join("ledger.jsonl")
}

fn reject_non_regular_target(path: &Path) -> Result<(), String> {
    if let Ok(md) = fs::symlink_metadata(path)
        && (md.file_type().is_symlink() || !md.file_type().is_file())
    {
        return Err(format!(
            "tune: refusing symlink or non-regular target path {}",
            path.display()
        ));
    }
    Ok(())
}

fn check_parent_dir(path: &Path) -> Result<&Path, String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // Inspect up to the nearest existing ancestor so nonexistent nested directories under a
    // symlink or non-directory parent (e.g. `/tmp/new-dir/out.json` or `file/sub/out.json`)
    // fail closed without creating any directories on disk.
    for anc in parent.ancestors() {
        if anc.as_os_str().is_empty() {
            break;
        }
        match fs::symlink_metadata(anc) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_dir() {
                    return Err(format!(
                        "tune: unsafe non-directory or symlink parent {}",
                        anc.display()
                    ));
                }
                return Ok(parent);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!("tune: cannot inspect parent {}: {e}", anc.display()));
            }
        }
    }
    Ok(parent)
}

fn ensure_private_parent(path: &Path) -> Result<&Path, String> {
    let parent = check_parent_dir(path)?;
    if fs::symlink_metadata(parent).is_err() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .map_err(|e| format!("tune: failed creating {}: {e}", parent.display()))?;
    }
    Ok(parent)
}

/// Validate both `--out` (`tune_profile.json`) and `--ledger` (`ledger.jsonl`) paths upfront
/// without creating any files or directories.
///
/// Rejects existing symlink/non-regular targets and unsafe symlink or non-directory parents
/// (such as macOS `/tmp -> private/tmp`) so invalid output paths fail fast before model load.
pub fn validate_output_paths(out_path: &Path, ledger_path: &Path) -> Result<(), String> {
    for path in [out_path, ledger_path] {
        reject_non_regular_target(path)?;
        let _ = check_parent_dir(path)?;
    }
    Ok(())
}

fn read_existing_profile_entries(path: &Path, key: &TuneProfileKey) -> Result<Vec<Json>, String> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(format!(
                "tune: refusing unreadable/symlink profile {}: {e}",
                path.display()
            ));
        }
    };
    let meta = file
        .metadata()
        .map_err(|e| format!("tune: stat existing profile {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("tune: refusing non-regular profile path {}", path.display()));
    }
    if meta.len() > TUNE_PROFILE_MAX_BYTES as u64 {
        return Ok(Vec::new());
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(TUNE_PROFILE_MAX_BYTES));
    if file
        .take((TUNE_PROFILE_MAX_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() > TUNE_PROFILE_MAX_BYTES
    {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    if let Ok(root) = json::parse_bytes(&bytes)
        && root.get("schema_version").and_then(Json::as_u64) == Some(TUNE_PROFILE_SCHEMA_VERSION)
        && let Some(arr) = root.get("entries").and_then(Json::as_array)
    {
        for item in arr {
            if !key.matches_entry(item) {
                entries.push(item.clone());
            }
        }
    }
    Ok(entries)
}

/// Atomically upsert `entry` into `tune_profile.json` (`schema_version: 2`).
///
/// Validates `entry.t1_thresholds` before touching disk, refuses symlinks and non-regular targets
/// (including FIFOs), preserves other valid entries in an existing `schema_version: 2` file via
/// bounded `O_NOFOLLOW | O_NONBLOCK` read, and writes via exclusive `O_NOFOLLOW` temp file +
/// `sync_all` + `rename`.
pub fn write_tune_profile_atomic(path: &Path, entry: &TuneProfileEntry) -> Result<(), String> {
    entry.t1_thresholds.validate().map_err(|e| e.to_string())?;
    reject_non_regular_target(path)?;
    let parent = ensure_private_parent(path)?;

    let mut entries = read_existing_profile_entries(path, &entry.key)?;
    entries.push(entry.to_json());

    let doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(TUNE_PROFILE_SCHEMA_VERSION)),
        ("entries".into(), Json::Array(entries)),
    ]);
    let mut payload = doc.to_json();
    payload.push('\n');
    if payload.len() > TUNE_PROFILE_MAX_BYTES {
        return Err(format!(
            "tune: tune_profile.json size {} exceeds {TUNE_PROFILE_MAX_BYTES} byte limit",
            payload.len()
        ));
    }

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!("tune_profile.json.tmp.{}.{seq}", std::process::id()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW)
        .open(&tmp)
        .map_err(|e| format!("tune: create temp {}: {e}", tmp.display()))?;
    let write_res = (|| -> Result<(), String> {
        f.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("tune: chmod temp {}: {e}", tmp.display()))?;
        f.write_all(payload.as_bytes())
            .map_err(|e| format!("tune: write temp {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("tune: sync temp {}: {e}", tmp.display()))?;
        drop(f);
        reject_non_regular_target(path)?;
        fs::rename(&tmp, path)
            .map_err(|e| format!("tune: rename {} -> {}: {e}", tmp.display(), path.display()))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Append one structured JSONL record to `ledger.jsonl`, refusing symlinks and non-regular files
/// (including FIFOs) via `O_NOFOLLOW | O_NONBLOCK` + post-open `fstat` regular-file check.
pub fn append_ledger_entry(path: &Path, entry: &LedgerEntry) -> Result<(), String> {
    reject_non_regular_target(path)?;
    let _ = ensure_private_parent(path)?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)
        .map_err(|e| format!("tune: open ledger {}: {e}", path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("tune: stat ledger {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("tune: refusing non-regular ledger path {}", path.display()));
    }
    let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
    let mut line = entry.to_json_line();
    line.push('\n');
    f.write_all(line.as_bytes())
        .map_err(|e| format!("tune: write ledger {}: {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("tune: sync ledger {}: {e}", path.display()))?;
    Ok(())
}

/// Resolve the checkpoint profile before loading model weights. Only a miss or
/// an explicit refresh constructs the live GPU evaluator.
pub(super) fn calibrate_profile(
    cfg: &super::TuneArgs,
    path: &Path,
    facts: &rustymetal::preflight::Facts,
) -> Result<(), String> {
    use rustymetal::preflight::autotune::{
        CheckpointProfileIdentity, UnifiedProfileMode, UnifiedProfileStore, compute_checkpoint_fingerprint,
    };
    use rustymetal::{Device, Error, ExecMode};

    let mode = UnifiedProfileMode {
        exec_mode: if cfg.exact { ExecMode::Exact } else { ExecMode::Fast },
        device: if cfg.cpu { Device::Cpu } else { Device::Gpu },
        no_tune_profile: cfg.no_tune_profile,
        recalibrate: cfg.recalibrate,
    };
    let mut document_store = None;
    let resolved = UnifiedProfileStore::resolve(mode, || {
        let dir = UnifiedProfileStore::default_dir()
            .ok_or_else(|| Error::Io("tune: cannot determine profiles path (set XDG_CACHE_HOME or HOME)".into()))?;
        let identity = CheckpointProfileIdentity::current(facts);
        let fingerprint = compute_checkpoint_fingerprint(path, &identity)?;
        let store = UnifiedProfileStore::new(dir, fingerprint, identity);
        document_store = Some(store.clone());
        Ok(store)
    }, || {
        super::EnvSnapshot::capture().check_acceptable(cfg.allow_battery)
            .map_err(|reason| Error::InvalidArgument(format!("tune: aborted before start: {reason}")))?;
        let seed = super::compute_roofline_seed(path, facts, cfg.ctx_len, cfg.allow_battery)
            .map_err(Error::InvalidArgument)?;
        let mut initial = super::TuneConfig::default();
        let evaluator = super::LiveModelEvaluator::load(
            path, cfg.ctx_len, cfg.steps, cfg.profile, seed.watchdog_limits, &mut initial, cfg.long_ctx,
        ).map_err(Error::InvalidArgument)?;
        evaluator.calibrate_checkpoint(mode)?
            .ok_or_else(|| Error::Unsupported("tune: checkpoint calibration requires Fast GPU execution".into()))
    }).map_err(|e| e.to_string())?;
    if let Some((profile, summary)) = resolved {
        eprintln!("{}", summary.format(&profile));
        if cfg.as_json && let Some(store) = document_store {
            println!("{}", store.document(&profile).map_err(|e| e.to_string())?.to_json());
        }
    }
    Ok(())
}
