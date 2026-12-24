//! Bounded reader & validator for `$XDG_CACHE_HOME/rustymetal/tune_profile.json`.
//!
//! Strictly ignored under `--no-tune-profile`, `--exact`/`--t2`, and `--cpu` (silent skip,
//! forcing [`T1Thresholds::DEFAULT`]). Stale, corrupt, non-regular, oversized, or out-of-bounds
//! entries emit the pinned warning and fall back to [`T1Thresholds::DEFAULT`].

use crate::eval::t1_thresholds::{
    T1Thresholds, reset_active_t1_thresholds, set_active_t1_thresholds,
};
use crate::json::Json;
use crate::ExecMode;
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Supported `tune_profile.json` schema version.
pub const TUNE_PROFILE_SCHEMA_VERSION: u64 = 1;
/// Hard byte cap before reading `tune_profile.json` (`4 MiB`).
pub const TUNE_PROFILE_MAX_BYTES: usize = 4 << 20;

/// Strict cache invalidation key for a `tune_profile.json` entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TuneProfileKey {
    pub chip_name: String,
    pub macos_build: String,
    pub rustymetal_git_sha: String,
    pub model_arch: String,
}

/// Outcome of inspecting `tune_profile.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TuneProfileLoadOutcome {
    /// Skipped silently (`--no-tune-profile`, `--exact`/`--t2`, `--cpu`, file missing, or no entry
    /// for `model_arch`).
    Skipped,
    /// Validated matching entry found.
    Applied(T1Thresholds),
    /// Entry was present/unreadable/stale/invalid; caller emits `warning` and uses `DEFAULT`.
    Ignored { warning: String },
}

/// Format the verbatim pinned warning emitted when a `tune_profile.json` entry is ignored.
pub fn format_ignore_warning(reason: &str) -> String {
    format!("serve: ignoring tune_profile.json entry ({reason}); using default static T1")
}

/// Default path: `$XDG_CACHE_HOME/rustymetal/tune_profile.json`, falling back to
/// `$HOME/.cache/rustymetal/tune_profile.json`.
pub fn default_tune_profile_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("rustymetal").join("tune_profile.json"));
    }
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join(".cache").join("rustymetal").join("tune_profile.json"))
}

/// Build the current host + binary + model-architecture [`TuneProfileKey`] using OS sysctls and
/// the compile-time `RUSTYMETAL_GIT_SHA` (zero GPU probes).
pub fn current_tune_profile_key(model_arch: impl Into<String>) -> TuneProfileKey {
    let chip_name = kernels::metal::sys::sysctl_string(c"machdep.cpu.brand_string")
        .unwrap_or_else(|| "unknown".into());
    let macos_build = kernels::metal::sys::sysctl_string(c"kern.osversion")
        .unwrap_or_else(|| "unknown".into());
    TuneProfileKey {
        chip_name,
        macos_build,
        rustymetal_git_sha: env!("RUSTYMETAL_GIT_SHA").to_string(),
        model_arch: model_arch.into(),
    }
}

/// Inspect `path` for a matching validated [`T1Thresholds`] entry.
///
/// Always returns [`TuneProfileLoadOutcome::Skipped`] silently when
/// `no_tune_profile || cpu || exec_mode == ExecMode::Exact` without opening or stating any file.
pub fn resolve_tune_profile(
    path: Option<&Path>,
    key: &TuneProfileKey,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> TuneProfileLoadOutcome {
    if no_tune_profile || cpu || exec_mode == ExecMode::Exact {
        return TuneProfileLoadOutcome::Skipped;
    }
    let Some(path) = path else {
        return TuneProfileLoadOutcome::Skipped;
    };
    let file = match crate::filemap::open_file_nonblocking(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return TuneProfileLoadOutcome::Skipped,
        Err(e) => {
            return TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning(&format!("cannot open file: {e}")),
            };
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(e) => {
            return TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning(&format!("cannot stat file: {e}")),
            };
        }
    };
    if !meta.is_file() {
        return TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning("expected a regular file"),
        };
    }
    if meta.len() > TUNE_PROFILE_MAX_BYTES as u64 {
        return TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning(&format!(
                "file size {} exceeds {TUNE_PROFILE_MAX_BYTES} byte limit",
                meta.len()
            )),
        };
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(TUNE_PROFILE_MAX_BYTES));
    if let Err(e) = file
        .take((TUNE_PROFILE_MAX_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)
    {
        return TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning(&format!("read error: {e}")),
        };
    }
    if bytes.len() > TUNE_PROFILE_MAX_BYTES {
        return TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning(&format!(
                "file size {} exceeds {TUNE_PROFILE_MAX_BYTES} byte limit",
                bytes.len()
            )),
        };
    }
    let root = match crate::json::parse_bytes(&bytes) {
        Ok(j) => j,
        Err(e) => {
            return TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning(&format!("invalid JSON: {e:?}")),
            };
        }
    };
    match root.get("schema_version").and_then(Json::as_u64) {
        Some(v) if v == TUNE_PROFILE_SCHEMA_VERSION => {}
        Some(v) => {
            return TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning(&format!("unsupported schema_version {v}")),
            };
        }
        None => {
            return TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning("missing schema_version"),
            };
        }
    }
    let Some(entries) = root.get("entries").and_then(Json::as_array) else {
        return TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning("missing entries array"),
        };
    };

    let mut stale_reason: Option<String> = None;
    for entry in entries {
        let Some(arch) = entry.get("model_arch").and_then(Json::as_str) else {
            continue;
        };
        if arch != key.model_arch {
            continue;
        }
        if let Some(reason) = key_mismatch_reason(entry, key) {
            if stale_reason.is_none() {
                stale_reason = Some(reason);
            }
            continue;
        }
        return match parse_thresholds(entry) {
            Ok(t) => TuneProfileLoadOutcome::Applied(t),
            Err(reason) => TuneProfileLoadOutcome::Ignored {
                warning: format_ignore_warning(&reason),
            },
        };
    }

    match stale_reason {
        Some(reason) => TuneProfileLoadOutcome::Ignored {
            warning: format_ignore_warning(&reason),
        },
        None => TuneProfileLoadOutcome::Skipped,
    }
}

/// Resolve and apply `tune_profile.json` to the active Tier T1 threshold state, returning the
/// active [`T1Thresholds`] and any warning string to emit on stderr.
pub fn apply_serve_tune_profile(
    path: Option<&Path>,
    key: &TuneProfileKey,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> (T1Thresholds, Option<String>) {
    match resolve_tune_profile(path, key, exec_mode, cpu, no_tune_profile) {
        TuneProfileLoadOutcome::Applied(t) => match set_active_t1_thresholds(t) {
            Ok(()) => (t, None),
            Err(e) => {
                reset_active_t1_thresholds();
                (T1Thresholds::DEFAULT, Some(format_ignore_warning(&e.to_string())))
            }
        },
        TuneProfileLoadOutcome::Skipped => {
            reset_active_t1_thresholds();
            (T1Thresholds::DEFAULT, None)
        }
        TuneProfileLoadOutcome::Ignored { warning } => {
            reset_active_t1_thresholds();
            (T1Thresholds::DEFAULT, Some(warning))
        }
    }
}

fn key_mismatch_reason(entry: &Json, key: &TuneProfileKey) -> Option<String> {
    let chip = entry.get("chip_name").and_then(Json::as_str);
    if chip != Some(key.chip_name.as_str()) {
        return Some("chip_name mismatch".into());
    }
    let os = entry.get("macos_build").and_then(Json::as_str);
    if os != Some(key.macos_build.as_str()) {
        return Some("macos_build mismatch".into());
    }
    let sha = entry.get("rustymetal_git_sha").and_then(Json::as_str);
    if sha != Some(key.rustymetal_git_sha.as_str()) {
        return Some("rustymetal_git_sha mismatch".into());
    }
    None
}

fn parse_thresholds(entry: &Json) -> std::result::Result<T1Thresholds, String> {
    let obj = entry
        .get("t1_thresholds")
        .filter(|v| v.as_object().is_some())
        .ok_or_else(|| "missing t1_thresholds object".to_string())?;
    let mut t = T1Thresholds::DEFAULT;
    if let Some(v) = obj.get("t1_gemm_min_m") {
        let u = v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or("invalid t1_gemm_min_m")?;
        t.t1_gemm_min_m = u;
    }
    if let Some(v) = obj.get("t1_gemm_mm64_min_m") {
        let u = v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or("invalid t1_gemm_mm64_min_m")?;
        t.t1_gemm_mm64_min_m = u;
    }
    if let Some(v) = obj.get("t1_gguf_act_mm64_min_rows") {
        let u = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or("invalid t1_gguf_act_mm64_min_rows")?;
        t.t1_gguf_act_mm64_min_rows = u;
    }
    if let Some(v) = obj.get("flash_decode_splitk_target_tgs") {
        let u = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or("invalid flash_decode_splitk_target_tgs")?;
        t.flash_decode_splitk_target_tgs = u;
    }
    if let Some(v) = obj.get("slc_strip_budget_mib") {
        let u = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or("invalid slc_strip_budget_mib")?;
        t.slc_strip_budget_mib = u;
    }
    t.validate().map_err(|e| match e {
        crate::Error::InvalidArgument(m) => m,
        other => other.to_string(),
    })?;
    Ok(t)
}
