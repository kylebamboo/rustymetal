//! Bounded reader & validator for `$XDG_CACHE_HOME/rustymetal/tune_profile.json`.
//!
//! Strictly ignored under `--no-tune-profile`, `--exact`/`--t2`, and `--cpu` (silent skip,
//! forcing [`T1Thresholds::DEFAULT`]). Stale, corrupt, non-regular, oversized, or out-of-bounds
//! entries emit the pinned warning and fall back to [`T1Thresholds::DEFAULT`].

use super::{KvChoice, PREFILL_CHUNK_BUCKETS};
use crate::eval::t1_thresholds::{
    T1Thresholds, reset_active_t1_thresholds, set_active_t1_thresholds,
};
use crate::json::Json;
use crate::{Error, ExecMode, Result};
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Adaptive serving throughput vs. latency profile
/// (`--profile auto|interactive|code|desktop|team|batch`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ServeProfile {
    /// Switch automatically between the architecture-aware interactive floor and full batch
    /// prefill based on pending queue depth, slot saturation, and streaming mode.
    #[default]
    Auto,
    /// Pin cooperative prefill to the architecture-aware floor (`512` dense, `512..=2048` MoE)
    /// for smooth interactive SSE inter-token latency.
    Interactive,
    /// Multi-agent coding swarm profile: tile-slack `c = 2`, bounded larger `RadixPrefixCache`
    /// (`cap = 32`, `max_bytes <= 8 GiB`), grammar DFA LRU `<= 32`, and pre-warmed JSON grammar.
    Code,
    /// Always-on personal desktop profile: foreground `stream: true` priority (`c = 1` whenever
    /// any streaming slot is actively decoding) and zero host-CPU drafting contention.
    Desktop,
    /// Small-team multi-connection profile: tile-slack `c = 2` with host-CPU drafting enabled.
    Team,
    /// Pin cooperative prefill to the full chunk size (up to `2048`, capped by memory headroom)
    /// for maximum batch throughput (`filings/hr`).
    Batch,
}

impl ServeProfile {
    /// Canonical `--profile` names accepted across `serve`, `models.json`, and `tune`.
    pub const ALL_NAMES: [&'static str; 6] = [
        "auto",
        "interactive",
        "code",
        "desktop",
        "team",
        "batch",
    ];

    /// Strict canonical parser used by `serve` and `--models-config` (`models.json`).
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(ServeProfile::Auto),
            "interactive" => Ok(ServeProfile::Interactive),
            "code" => Ok(ServeProfile::Code),
            "desktop" => Ok(ServeProfile::Desktop),
            "team" => Ok(ServeProfile::Team),
            "batch" => Ok(ServeProfile::Batch),
            other => Err(Error::InvalidArgument(format!(
                "unknown --profile {other:?} (expected auto, interactive, code, desktop, team, or batch)"
            ))),
        }
    }

    /// Canonical parser plus legacy `tune` alias mapping (`latency -> interactive`,
    /// `balanced -> auto`, `throughput -> batch`), returning `Some(legacy_name)` when mapped.
    pub fn parse_with_legacy(s: &str) -> Result<(Self, Option<&'static str>)> {
        match s {
            "latency" => Ok((ServeProfile::Interactive, Some("latency"))),
            "balanced" => Ok((ServeProfile::Auto, Some("balanced"))),
            "throughput" => Ok((ServeProfile::Batch, Some("throughput"))),
            other => Self::parse(other).map(|p| (p, None)),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ServeProfile::Auto => "auto",
            ServeProfile::Interactive => "interactive",
            ServeProfile::Code => "code",
            ServeProfile::Desktop => "desktop",
            ServeProfile::Team => "team",
            ServeProfile::Batch => "batch",
        }
    }
}

/// Validated `serve_knobs` persisted inside a `tune_profile.json` entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TunedServeKnobs {
    pub spec_k: Option<usize>,
    pub kv_quant: Option<KvChoice>,
    pub slots: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub profile: Option<ServeProfile>,
    pub pruned_draft_head: Option<&'static str>,
}

/// Validated `tune_profile.json` entry payload (`t1_thresholds` + optional `serve_knobs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedTuneProfileEntry {
    pub t1_thresholds: T1Thresholds,
    pub serve_knobs: Option<TunedServeKnobs>,
}

/// Explicit escape-hatch reason for bypassing `tune_profile.json`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TuneProfileBypassReason {
    NoTuneProfile,
    Cpu,
    Exact,
}

impl TuneProfileBypassReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoTuneProfile => "--no-tune-profile",
            Self::Cpu => "--cpu",
            Self::Exact => "--exact/--t2",
        }
    }
}

/// Full outcome of inspecting `tune_profile.json` for both Tier T1 thresholds and `serve_knobs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TuneProfileEntryOutcome {
    /// Bypassed via `--no-tune-profile`, `--cpu`, or `--exact`/`--t2` without opening any file.
    Bypassed { reason: TuneProfileBypassReason },
    /// File missing or no entry for `model_arch` (silent).
    Missing,
    /// Validated matching entry found.
    Applied(LoadedTuneProfileEntry),
    /// Entry was present/unreadable/stale/invalid; caller emits `warning` and uses `DEFAULT`.
    Ignored { warning: String },
}

/// Result of applying a `tune_profile.json` entry to active Tier T1 threshold state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedServeTuneEntry {
    pub t1_thresholds: T1Thresholds,
    pub serve_knobs: Option<TunedServeKnobs>,
    pub notice: Option<String>,
    pub applied: bool,
    pub bypassed: bool,
}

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

/// Format the verbatim pinned provenance notice when `tune_profile.json` is explicitly bypassed.
pub fn format_skip_notice(reason: TuneProfileBypassReason) -> String {
    format!("serve: skipping tune_profile.json ({}); using default static T1", reason.as_str())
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

/// Inspect `path` for a matching validated [`LoadedTuneProfileEntry`] (`t1_thresholds` + optional
/// `serve_knobs`).
///
/// Always returns [`TuneProfileEntryOutcome::Bypassed`] when
/// `no_tune_profile || cpu || exec_mode == ExecMode::Exact` without opening or stating any file.
pub fn resolve_tune_profile_entry(
    path: Option<&Path>,
    key: &TuneProfileKey,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> TuneProfileEntryOutcome {
    if no_tune_profile {
        return TuneProfileEntryOutcome::Bypassed { reason: TuneProfileBypassReason::NoTuneProfile };
    }
    if cpu {
        return TuneProfileEntryOutcome::Bypassed { reason: TuneProfileBypassReason::Cpu };
    }
    if exec_mode == ExecMode::Exact {
        return TuneProfileEntryOutcome::Bypassed { reason: TuneProfileBypassReason::Exact };
    }
    let Some(path) = path else {
        return TuneProfileEntryOutcome::Missing;
    };
    let file = match crate::filemap::open_file_nonblocking(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return TuneProfileEntryOutcome::Missing,
        Err(e) => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&format!("cannot open file: {e}")),
            };
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(e) => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&format!("cannot stat file: {e}")),
            };
        }
    };
    if !meta.is_file() {
        return TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning("expected a regular file"),
        };
    }
    if meta.len() > TUNE_PROFILE_MAX_BYTES as u64 {
        return TuneProfileEntryOutcome::Ignored {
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
        return TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning(&format!("read error: {e}")),
        };
    }
    if bytes.len() > TUNE_PROFILE_MAX_BYTES {
        return TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning(&format!(
                "file size {} exceeds {TUNE_PROFILE_MAX_BYTES} byte limit",
                bytes.len()
            )),
        };
    }
    let root = match crate::json::parse_bytes(&bytes) {
        Ok(j) => j,
        Err(e) => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&format!("invalid JSON: {e:?}")),
            };
        }
    };
    match root.get("schema_version").and_then(Json::as_u64) {
        Some(v) if v == TUNE_PROFILE_SCHEMA_VERSION => {}
        Some(v) => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&format!("unsupported schema_version {v}")),
            };
        }
        None => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning("missing schema_version"),
            };
        }
    }
    let Some(entries) = root.get("entries").and_then(Json::as_array) else {
        return TuneProfileEntryOutcome::Ignored {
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
        return match (parse_thresholds(entry), parse_serve_knobs(entry)) {
            (Ok(t1_thresholds), Ok(serve_knobs)) => TuneProfileEntryOutcome::Applied(
                LoadedTuneProfileEntry { t1_thresholds, serve_knobs },
            ),
            (Err(reason), _) | (_, Err(reason)) => TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&reason),
            },
        };
    }

    match stale_reason {
        Some(reason) => TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning(&reason),
        },
        None => TuneProfileEntryOutcome::Missing,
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
    match resolve_tune_profile_entry(path, key, exec_mode, cpu, no_tune_profile) {
        TuneProfileEntryOutcome::Bypassed { .. } | TuneProfileEntryOutcome::Missing => {
            TuneProfileLoadOutcome::Skipped
        }
        TuneProfileEntryOutcome::Applied(entry) => TuneProfileLoadOutcome::Applied(entry.t1_thresholds),
        TuneProfileEntryOutcome::Ignored { warning } => TuneProfileLoadOutcome::Ignored { warning },
    }
}

/// Resolve and apply `tune_profile.json` to the active Tier T1 threshold state, returning the
/// active [`T1Thresholds`], validated [`TunedServeKnobs`], and any bypass/warning notice.
pub fn apply_serve_tune_profile_entry(
    path: Option<&Path>,
    key: &TuneProfileKey,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> AppliedServeTuneEntry {
    match resolve_tune_profile_entry(path, key, exec_mode, cpu, no_tune_profile) {
        TuneProfileEntryOutcome::Applied(entry) => match set_active_t1_thresholds(entry.t1_thresholds) {
            Ok(()) => AppliedServeTuneEntry {
                t1_thresholds: entry.t1_thresholds,
                serve_knobs: entry.serve_knobs,
                notice: None,
                applied: true,
                bypassed: false,
            },
            Err(e) => {
                reset_active_t1_thresholds();
                AppliedServeTuneEntry {
                    t1_thresholds: T1Thresholds::DEFAULT,
                    serve_knobs: None,
                    notice: Some(format_ignore_warning(&e.to_string())),
                    applied: false,
                    bypassed: false,
                }
            }
        },
        TuneProfileEntryOutcome::Bypassed { reason } => {
            reset_active_t1_thresholds();
            AppliedServeTuneEntry {
                t1_thresholds: T1Thresholds::DEFAULT,
                serve_knobs: None,
                notice: Some(format_skip_notice(reason)),
                applied: false,
                bypassed: true,
            }
        }
        TuneProfileEntryOutcome::Missing => {
            reset_active_t1_thresholds();
            AppliedServeTuneEntry {
                t1_thresholds: T1Thresholds::DEFAULT,
                serve_knobs: None,
                notice: None,
                applied: false,
                bypassed: false,
            }
        }
        TuneProfileEntryOutcome::Ignored { warning } => {
            reset_active_t1_thresholds();
            AppliedServeTuneEntry {
                t1_thresholds: T1Thresholds::DEFAULT,
                serve_knobs: None,
                notice: Some(warning),
                applied: false,
                bypassed: false,
            }
        }
    }
}

/// Resolve and apply `tune_profile.json` to the active Tier T1 threshold state, returning the
/// active [`T1Thresholds`] and any warning string to emit on stderr (escape hatches skip silently).
pub fn apply_serve_tune_profile(
    path: Option<&Path>,
    key: &TuneProfileKey,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> (T1Thresholds, Option<String>) {
    let res = apply_serve_tune_profile_entry(path, key, exec_mode, cpu, no_tune_profile);
    let warn = if res.bypassed { None } else { res.notice };
    (res.t1_thresholds, warn)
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

fn parse_serve_knobs(entry: &Json) -> std::result::Result<Option<TunedServeKnobs>, String> {
    let Some(raw) = entry.get("serve_knobs").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if raw.as_object().is_none() {
        return Err("invalid serve_knobs object".into());
    }
    let mut out = TunedServeKnobs::default();
    if let Some(v) = raw.get("spec_k").filter(|v| !v.is_null()) {
        let k = v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&k| k <= 4)
            .ok_or("invalid serve_knobs.spec_k")?;
        out.spec_k = Some(k);
    }
    if let Some(v) = raw.get("kv_quant").filter(|v| !v.is_null()) {
        out.kv_quant = Some(match v.as_str() {
            Some("none") => KvChoice::F16,
            Some("tq4") => KvChoice::Tq4,
            _ => return Err("invalid serve_knobs.kv_quant".into()),
        });
    }
    if let Some(v) = raw.get("slots").filter(|v| !v.is_null()) {
        let s = v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&s| (1..=4).contains(&s))
            .ok_or("invalid serve_knobs.slots")?;
        out.slots = Some(s);
    }
    if let Some(v) = raw.get("prefill_chunk").filter(|v| !v.is_null()) {
        let c = v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|c| PREFILL_CHUNK_BUCKETS.contains(c))
            .ok_or("invalid serve_knobs.prefill_chunk")?;
        out.prefill_chunk = Some(c);
    }
    if let Some(v) = raw.get("profile").filter(|v| !v.is_null()) {
        let s = v.as_str().ok_or("invalid serve_knobs.profile")?;
        let (prof, _) =
            ServeProfile::parse_with_legacy(s).map_err(|_| "invalid serve_knobs.profile")?;
        out.profile = Some(prof);
    }
    if let Some(v) = raw.get("pruned_draft_head").filter(|v| !v.is_null()) {
        out.pruned_draft_head = Some(match v.as_str() {
            Some("off") => "off",
            Some("256") => "256",
            Some("512") => "512",
            Some("auto") => "auto",
            _ => return Err("invalid serve_knobs.pruned_draft_head".into()),
        });
    }
    Ok(Some(out))
}
