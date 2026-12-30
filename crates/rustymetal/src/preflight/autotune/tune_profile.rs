//! Bounded reader & validator for `$XDG_CACHE_HOME/rustymetal/tune_profile.json`.
//!
//! Strictly ignored under `--no-tune-profile`, `--exact`/`--t2`, and `--cpu` (silent skip,
//! forcing [`T1Thresholds::DEFAULT`]). Stale, corrupt, non-regular, oversized, or out-of-bounds
//! entries emit the pinned warning and fall back to [`T1Thresholds::DEFAULT`].

use super::{KvChoice, ModelByteInventory, PREFILL_CHUNK_BUCKETS};
use crate::eval::t1_thresholds::{
    T1Thresholds, reset_active_t1_thresholds, set_active_t1_thresholds,
};
use crate::json::Json;
use crate::{AttnImpl, Error, ExecMode, Result};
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
    pub attn: Option<AttnImpl>,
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
    /// File missing or no entry for the requested topology, draft and profile (silent).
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
pub const TUNE_PROFILE_SCHEMA_VERSION: u64 = 2;
/// Hard byte cap before reading `tune_profile.json` (`4 MiB`).
pub const TUNE_PROFILE_MAX_BYTES: usize = 4 << 20;

/// Strict cache invalidation key for a `tune_profile.json` entry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TuneProfileKeyV2 {
    pub chip_name: String,
    pub gpu_cores: u32,
    pub wired_ram_bucket_gib: u32,
    pub macos_build: String,
    pub rustymetal_git_sha: String,
    pub topology_key: String,
    pub draft_key: String,
    pub serve_profile: String,
}

/// The current tune-profile key.
pub type TuneProfileKey = TuneProfileKeyV2;

impl TuneProfileKeyV2 {
    /// Flat identity fields shared by the profile writer, upsert and ledger.
    pub fn json_fields(&self) -> Vec<(String, Json)> {
        vec![
            ("chip_name".into(), Json::String(self.chip_name.clone())),
            ("gpu_cores".into(), Json::from_u64(self.gpu_cores.into())),
            ("wired_ram_bucket_gib".into(), Json::from_u64(self.wired_ram_bucket_gib.into())),
            ("macos_build".into(), Json::String(self.macos_build.clone())),
            ("rustymetal_git_sha".into(), Json::String(self.rustymetal_git_sha.clone())),
            ("topology_key".into(), Json::String(self.topology_key.clone())),
            ("draft_key".into(), Json::String(self.draft_key.clone())),
            ("serve_profile".into(), Json::String(self.serve_profile.clone())),
        ]
    }

    /// Exact identity match used for atomic upsert.
    pub fn matches_entry(&self, entry: &Json) -> bool {
        key_mismatch_reason(entry, self).is_none()
    }
}

/// Outcome of inspecting `tune_profile.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TuneProfileLoadOutcome {
    /// Skipped silently (`--no-tune-profile`, `--exact`/`--t2`, `--cpu`, file missing, or no entry
    /// for the requested topology, draft and profile).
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

/// Pure resolver for the default `tune_profile.json` path.
///
/// On Windows, requires an absolute path for `XDG_CACHE_HOME`, `HOME`, or `LocalAppData`
/// and returns `None` when none is available (never falling back to CWD).
pub fn default_tune_profile_path_from(
    windows: bool,
    xdg_cache_home: Option<&Path>,
    home: Option<&Path>,
    windows_local_app_data: Option<&Path>,
) -> Option<PathBuf> {
    let valid = |p: &Path| !p.as_os_str().is_empty() && (!windows || p.is_absolute());
    if let Some(xdg) = xdg_cache_home.filter(|p| valid(p)) {
        return Some(xdg.join("rustymetal").join("tune_profile.json"));
    }
    if let Some(h) = home.filter(|p| valid(p)) {
        return Some(h.join(".cache").join("rustymetal").join("tune_profile.json"));
    }
    if windows
        && let Some(local) = windows_local_app_data.filter(|p| valid(p))
    {
        return Some(local.join("rustymetal").join("cache").join("tune_profile.json"));
    }
    None
}

/// Default path: `$XDG_CACHE_HOME/rustymetal/tune_profile.json`, falling back to
/// `$HOME/.cache/rustymetal/tune_profile.json` (or `%LOCALAPPDATA%\rustymetal\cache\tune_profile.json` on Windows).
pub fn default_tune_profile_path() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let local = kernels::metal::sys::fs::windows_local_app_data_root();
    default_tune_profile_path_from(
        cfg!(windows),
        xdg.as_deref(),
        home.as_deref(),
        local.as_deref(),
    )
}

/// Bucket the effective wired memory in GiB, with 0 reserved for unknown hosts.
pub fn wired_ram_bucket_gib(bytes: u64) -> u32 {
    [24, 48, 72, 96, 192, 384].into_iter()
        .min_by_key(|&gib| bytes.abs_diff(u64::from(gib) << 30))
        .filter(|_| bytes > 0)
        .unwrap_or(0)
}

pub(super) fn gpu_core_count() -> u32 {
    static GPU_CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *GPU_CORES.get_or_init(|| {
        if !cfg!(target_os = "macos") { return 0; }
        std::process::Command::new("/usr/sbin/ioreg")
            .args(["-r", "-c", "IOAccelerator", "-d", "1"])
            .output().ok().filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout).lines().find_map(|line| {
                    line.trim().strip_prefix("\"gpu-core-count\" = ")?.trim().parse().ok()
                })
            }).unwrap_or(0)
    })
}

/// Build a V2 key from the checkpoint inventory, serving intent and current host.
pub fn current_tune_profile_key(
    inventory: &ModelByteInventory,
    profile: ServeProfile,
) -> TuneProfileKey {
    let wired_bytes = kernels::metal::sys::sysctl_u64(c"iogpu.wired_limit_mb")
        .filter(|&mb| mb > 0).and_then(|mb| mb.checked_mul(1 << 20))
        .or_else(|| kernels::metal::Device::system_default().ok()
            .map(|device| device.recommended_max_working_set_size()))
        .unwrap_or(0);
    TuneProfileKey {
        chip_name: kernels::metal::sys::sysctl_string(c"machdep.cpu.brand_string")
            .unwrap_or_else(|| "unknown".into()),
        gpu_cores: gpu_core_count(),
        wired_ram_bucket_gib: wired_ram_bucket_gib(wired_bytes),
        macos_build: kernels::metal::sys::sysctl_string(c"kern.osversion")
            .unwrap_or_else(|| "unknown".into()),
        rustymetal_git_sha: env!("RUSTYMETAL_GIT_SHA").into(),
        topology_key: inventory.arch_caps.topology_key.clone(),
        draft_key: inventory.draft_key(),
        serve_profile: profile.as_str().into(),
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
    let root = match read_profile_document(file) {
        Ok(root) => root,
        Err(reason) => return TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning(&reason),
        },
    };
    match root.get("schema_version").and_then(Json::as_u64) {
        Some(v) if v == TUNE_PROFILE_SCHEMA_VERSION => {}
        Some(v) => {
            return TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&if v == 1 {
                    format!("schema_version mismatch (expected {TUNE_PROFILE_SCHEMA_VERSION}, found {v})")
                } else {
                    format!("unsupported schema_version {v}")
                }),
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
        if entry.get("topology_key").and_then(Json::as_str) != Some(key.topology_key.as_str())
            || entry.get("draft_key").and_then(Json::as_str) != Some(key.draft_key.as_str())
            || entry.get("serve_profile").and_then(Json::as_str) != Some(key.serve_profile.as_str())
        {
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

/// Shared descriptor and size checks for both cache formats.
pub(super) fn read_profile_document(file: std::fs::File) -> std::result::Result<Json, String> {
    let meta = file.metadata().map_err(|e| format!("cannot stat file: {e}"))?;
    if !meta.is_file() {
        return Err("expected a regular file".into());
    }
    let size_error = |len| format!("file size {len} exceeds {TUNE_PROFILE_MAX_BYTES} byte limit");
    if meta.len() > TUNE_PROFILE_MAX_BYTES as u64 {
        return Err(size_error(meta.len()));
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(TUNE_PROFILE_MAX_BYTES as u64 + 1).read_to_end(&mut bytes)
        .map_err(|e| format!("read error: {e}"))?;
    if bytes.len() > TUNE_PROFILE_MAX_BYTES {
        return Err(size_error(bytes.len() as u64));
    }
    crate::json::parse_bytes(&bytes).map_err(|e| format!("invalid JSON: {e:?}"))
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

/// Resolve a cache entry for a checkpoint without modifying process-wide dispatch state.
pub fn resolve_checkpoint_tune_profile(
    profile_path: Option<&Path>,
    model_path: &Path,
    profile: ServeProfile,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
) -> AppliedServeTuneEntry {
    resolve_checkpoint_tune_profile_with_inventory(profile_path, model_path, profile, exec_mode, cpu, no_tune_profile, None)
}

/// Resolve the same profile with a model inventory already read during pre-open planning.
#[doc(hidden)]
pub fn resolve_checkpoint_tune_profile_with_inventory(
    profile_path: Option<&Path>,
    model_path: &Path,
    profile: ServeProfile,
    exec_mode: ExecMode,
    cpu: bool,
    no_tune_profile: bool,
    inventory: Option<&ModelByteInventory>,
) -> AppliedServeTuneEntry {
    let bypass = no_tune_profile || cpu || exec_mode == ExecMode::Exact;
    if bypass {
        return resolved_serve_entry(resolve_tune_profile_entry(
            profile_path, &TuneProfileKey::default(), exec_mode, cpu, no_tune_profile,
        ));
    }
    if profile_path.is_none_or(|path| {
        std::fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    }) {
        return resolved_serve_entry(TuneProfileEntryOutcome::Missing);
    }
    let key = match inventory {
        Some(inventory) => current_tune_profile_key(inventory, profile),
        None => match ModelByteInventory::from_path(model_path) {
            Ok(inventory) => current_tune_profile_key(&inventory, profile),
            Err(_) => return resolved_serve_entry(TuneProfileEntryOutcome::Missing),
        },
    };
    resolved_serve_entry(resolve_tune_profile_entry(profile_path, &key, exec_mode, cpu, no_tune_profile))
}

fn resolved_serve_entry(outcome: TuneProfileEntryOutcome) -> AppliedServeTuneEntry {
    let (t1_thresholds, serve_knobs, notice, applied, bypassed) = match outcome {
        TuneProfileEntryOutcome::Applied(entry) => (entry.t1_thresholds, entry.serve_knobs, None, true, false),
        TuneProfileEntryOutcome::Bypassed { reason } => {
            (T1Thresholds::DEFAULT, None, Some(format_skip_notice(reason)), false, true)
        }
        TuneProfileEntryOutcome::Ignored { warning } => {
            (T1Thresholds::DEFAULT, None, Some(warning), false, false)
        }
        TuneProfileEntryOutcome::Missing => (T1Thresholds::DEFAULT, None, None, false, false),
    };
    AppliedServeTuneEntry { t1_thresholds, serve_knobs, notice, applied, bypassed }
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
    let mut entry = resolved_serve_entry(resolve_tune_profile_entry(path, key, exec_mode, cpu, no_tune_profile));
    if let Err(error) = set_active_t1_thresholds(entry.t1_thresholds) {
        reset_active_t1_thresholds();
        entry = resolved_serve_entry(TuneProfileEntryOutcome::Ignored {
            warning: format_ignore_warning(&error.to_string()),
        });
    }
    entry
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
    for (name, want) in [
        ("chip_name", key.chip_name.as_str()),
        ("macos_build", key.macos_build.as_str()),
        ("rustymetal_git_sha", key.rustymetal_git_sha.as_str()),
        ("topology_key", key.topology_key.as_str()),
        ("draft_key", key.draft_key.as_str()),
        ("serve_profile", key.serve_profile.as_str()),
    ] {
        if entry.get(name).and_then(Json::as_str) != Some(want) {
            return Some(format!("{name} mismatch"));
        }
    }
    for (name, want) in [
        ("gpu_cores", key.gpu_cores),
        ("wired_ram_bucket_gib", key.wired_ram_bucket_gib),
    ] {
        if entry.get(name).and_then(Json::as_u64) != Some(want.into()) {
            return Some(format!("{name} mismatch"));
        }
    }
    None
}

pub(super) fn parse_thresholds(entry: &Json) -> std::result::Result<T1Thresholds, String> {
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
    if let Some(v) = obj.get("t1_moe_mm_min_rows") {
        t.t1_moe_mm_min_rows = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or("invalid t1_moe_mm_min_rows")?;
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

pub(super) fn parse_serve_knobs(entry: &Json) -> std::result::Result<Option<TunedServeKnobs>, String> {
    let Some(raw) = entry.get("serve_knobs").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if raw.as_object().is_none() {
        return Err("invalid serve_knobs object".into());
    }
    let mut out = TunedServeKnobs::default();
    if let Some(v) = raw.get("attn").filter(|v| !v.is_null()) {
        out.attn = Some(v.as_str().and_then(|v| v.parse().ok()).ok_or("invalid serve_knobs.attn")?);
    }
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
