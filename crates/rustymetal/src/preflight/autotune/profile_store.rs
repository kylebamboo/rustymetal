//! Per-checkpoint profile storage and explicit CLI precedence.

use super::fingerprint::{CheckpointFingerprint, CheckpointProfileIdentity};
use super::tune_profile::{parse_serve_knobs, parse_thresholds, read_profile_document};
use super::{KvChoice, TunedServeKnobs, default_tune_profile_path};
use crate::json::Json;
use crate::{AttnImpl, Device, Error, ExecMode, Result, T1Thresholds};
use kernels::metal::sys::{O_NOFOLLOW, O_NONBLOCK};
use reference::kvcache::Quant as KvQuant;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const UNIFIED_PROFILE_SCHEMA_VERSION: u64 = 1;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnifiedProfile {
    pub t1_thresholds: T1Thresholds,
    /// Measured MoE crossover in total routed rows, when a supported schedule was probed.
    pub moe_crossover: Option<usize>,
    pub serve_knobs: TunedServeKnobs,
    pub kv_sparse_top_k: Option<usize>,
    pub kv_sparse_delta: Option<&'static str>,
    pub kv_probe_mean_kl: Option<f64>,
    pub calibrated_ms: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct UnifiedProfileMode {
    pub exec_mode: ExecMode,
    pub device: Device,
    pub no_tune_profile: bool,
    pub recalibrate: bool,
}

impl UnifiedProfileMode {
    pub fn enabled(self) -> bool {
        self.exec_mode == ExecMode::Fast && self.device == Device::Gpu && !self.no_tune_profile
    }
}

/// Outer `None` leaves a knob unspecified. Inner `None` explicitly disables it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnifiedProfileKnobs {
    pub kv_quant: Option<Option<KvQuant>>,
    pub kv_sparse_top_k: Option<Option<usize>>,
    pub kv_sparse_delta: Option<&'static str>,
    pub attn: Option<AttnImpl>,
    pub slots: Option<usize>,
}

/// Merge profile defaults with explicit flags. Changing quantisation or turning
/// sparse routing off also clears any cached settings that depend on that mode.
pub fn apply_unified_profile_overrides(
    profile: &UnifiedProfile,
    explicit: UnifiedProfileKnobs,
) -> UnifiedProfileKnobs {
    let cached_quant = profile.serve_knobs.kv_quant.map(|q| match q {
        KvChoice::F16 => None,
        KvChoice::Tq4 => Some(KvQuant::SealedTq4),
    });
    let use_cached_sparse = explicit.kv_quant.is_none_or(|q| Some(q) == cached_quant)
        && explicit.kv_sparse_top_k.is_none_or(|k| k.is_some());
    let kv_sparse_top_k = explicit.kv_sparse_top_k.or_else(|| {
        use_cached_sparse
            .then_some(profile.kv_sparse_top_k)
            .flatten()
            .map(Some)
    });
    UnifiedProfileKnobs {
        kv_quant: explicit.kv_quant.or(cached_quant),
        kv_sparse_top_k,
        kv_sparse_delta: explicit.kv_sparse_delta.or_else(|| {
            (use_cached_sparse && kv_sparse_top_k.flatten().is_some())
                .then_some(profile.kv_sparse_delta)
                .flatten()
        }),
        attn: explicit.attn.or(profile.serve_knobs.attn),
        slots: explicit.slots.or(profile.serve_knobs.slots),
    }
}

#[derive(Clone)]
pub struct UnifiedProfileStore {
    dir: PathBuf,
    fingerprint: CheckpointFingerprint,
    identity: CheckpointProfileIdentity,
}

impl UnifiedProfileStore {
    pub fn new(
        dir: PathBuf,
        fingerprint: CheckpointFingerprint,
        identity: CheckpointProfileIdentity,
    ) -> Self {
        Self {
            dir,
            fingerprint,
            identity,
        }
    }

    pub fn default_dir() -> Option<PathBuf> {
        default_tune_profile_path()?
            .parent()
            .map(|dir| dir.join("profiles"))
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(format!("{}.json", self.fingerprint))
    }

    /// Validate a cache hit, then derive fresh topology from the caller's
    /// loaded model. Bypasses and misses never invoke the topology builder.
    pub fn load_with_topology<T>(
        &self,
        mode: UnifiedProfileMode,
        derive_topology: impl FnOnce() -> T,
    ) -> Result<Option<(UnifiedProfile, T)>> {
        if !mode.enabled() || mode.recalibrate {
            return Ok(None);
        }
        Ok(self.read()?.map(|profile| (profile, derive_topology())))
    }

    /// Compute the store identity lazily, after checking the zero-I/O escape hatches.
    /// The calibration callback only runs on a miss or on forced replacement.
    pub fn resolve(
        mode: UnifiedProfileMode,
        open: impl FnOnce() -> Result<Self>,
        calibrate: impl FnOnce() -> Result<UnifiedProfile>,
    ) -> Result<Option<(UnifiedProfile, ProfileSummary)>> {
        if !mode.enabled() {
            return Ok(None);
        }
        let store = open()?;
        let path = store.path();
        if !mode.recalibrate {
            match store.read() {
                Ok(Some(profile)) => return Ok(Some((profile, ProfileSummary::Hit(path)))),
                Ok(None) => {}
                Err(error) => {
                    // Bad contents are a cache miss. Special paths are rejected by write too.
                    eprintln!("profile: ignoring {} ({error})", path.display());
                }
            }
        }
        store.check_write_target()?;
        let profile = calibrate()?;
        store.write(&profile)?;
        let summary = ProfileSummary::Calibrated {
            path,
            ms: profile.calibrated_ms,
        };
        Ok(Some((profile, summary)))
    }

    fn read(&self) -> Result<Option<UnifiedProfile>> {
        self.check_directory()?;
        self.check_file()?;
        let path = self.path();
        let open = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(&path);
        let file = match open {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io(&path, e)),
        };
        let doc = read_profile_document(file).map_err(Error::Format)?;
        self.parse(&doc).map(Some).map_err(Error::Format)
    }

    fn parse(&self, doc: &Json) -> std::result::Result<UnifiedProfile, String> {
        if doc.get("schema_version").and_then(Json::as_u64) != Some(UNIFIED_PROFILE_SCHEMA_VERSION)
        {
            return Err("schema_version mismatch".into());
        }
        for (key, value) in [
            ("fingerprint", self.fingerprint.to_string().as_str()),
            (
                "gpu_device_signature",
                self.identity.gpu_device_signature.as_str(),
            ),
            (
                "rustymetal_git_sha",
                self.identity.rustymetal_git_sha.as_str(),
            ),
        ] {
            if doc.get(key).and_then(Json::as_str) != Some(value) {
                return Err(format!("{key} mismatch"));
            }
        }
        let t1_thresholds = parse_thresholds(doc)?;
        let moe_crossover = optional(doc, "moe_crossover", parse_usize)?;
        if moe_crossover.is_some_and(|rows| rows != t1_thresholds.t1_moe_mm_min_rows) {
            return Err("moe_crossover must match the validated T1 threshold".into());
        }
        let serve_knobs = parse_serve_knobs(doc)?.unwrap_or_default();
        let kv_sparse_top_k = optional(doc, "kv_sparse_top_k", |v| {
            parse_usize(v).filter(|&k| k > 0)
        })?;
        let kv_sparse_delta = optional(doc, "kv_sparse_delta", |v| match v.as_str()? {
            "off" => Some("off"),
            "diag" => Some("diag"),
            "phase-smooth" => Some("phase-smooth"),
            _ => None,
        })?;
        if (kv_sparse_delta.is_some() || kv_sparse_top_k.is_some())
            && serve_knobs.kv_quant != Some(KvChoice::Tq4)
        {
            return Err("sparse settings require sealed TQ4".into());
        }
        let kv_probe_mean_kl = optional(doc, "kv_probe_mean_kl", |v| {
            v.as_f64().filter(|k| k.is_finite() && *k >= 0.0)
        })?;
        let calibrated_ms = doc
            .get("calibrated_ms")
            .and_then(Json::as_u64)
            .ok_or("invalid calibrated_ms")?;
        Ok(UnifiedProfile {
            t1_thresholds,
            moe_crossover,
            serve_knobs,
            kv_sparse_top_k,
            kv_sparse_delta,
            kv_probe_mean_kl,
            calibrated_ms,
        })
    }

    fn check_directory(&self) -> Result<()> {
        for ancestor in self.dir.ancestors().filter(|p| !p.as_os_str().is_empty()) {
            match fs::symlink_metadata(ancestor) {
                Ok(meta) if meta.is_dir() => return Ok(()),
                Ok(_) => {
                    return Err(Error::Io(format!(
                        "{}: expected a profile directory",
                        ancestor.display()
                    )));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                Err(e) => return Err(io(ancestor, e)),
            }
        }
        Ok(())
    }

    fn check_write_target(&self) -> Result<()> {
        self.check_directory()?;
        self.check_file()
    }

    fn check_file(&self) -> Result<()> {
        let path = self.path();
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() => Ok(()),
            Ok(_) => Err(Error::Io(format!(
                "{}: expected a regular file",
                path.display()
            ))),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            Err(e) => Err(io(&path, e)),
        }
    }

    fn write(&self, profile: &UnifiedProfile) -> Result<()> {
        let doc = self.document(profile)?;
        self.parse(&doc).map_err(Error::Format)?;
        let mut payload = doc.to_json();
        payload.push('\n');
        if payload.len() > super::TUNE_PROFILE_MAX_BYTES {
            return Err(Error::Format("profile exceeds byte limit".into()));
        }
        self.check_write_target()?;
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.dir)
            .map_err(|e| io(&self.dir, e))?;
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK | kernels::metal::sys::O_DIRECTORY)
            .open(&self.dir)
            .map_err(|e| io(&self.dir, e))?;
        let (mut file, mut temp) = open_temp(&self.dir)?;
        file.write_all(payload.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| io(&temp.path, e))?;
        self.check_write_target()?;
        let open_dir = dir.metadata().map_err(|e| io(&self.dir, e))?;
        let current_dir = fs::symlink_metadata(&self.dir).map_err(|e| io(&self.dir, e))?;
        if (open_dir.dev(), open_dir.ino()) != (current_dir.dev(), current_dir.ino()) {
            return Err(Error::Io(format!(
                "{}: profile directory changed before rename",
                self.dir.display()
            )));
        }
        if !temp.still_ours() {
            return Err(Error::Io(format!(
                "{}: staged profile changed before rename",
                temp.path.display()
            )));
        }
        let path = self.path();
        fs::rename(&temp.path, &path).map_err(|e| io(&path, e))?;
        temp.renamed = true;
        dir.sync_all().map_err(|e| io(&self.dir, e))
    }

    pub fn document(&self, profile: &UnifiedProfile) -> Result<Json> {
        let t = profile.t1_thresholds;
        let t1 = Json::Object(
            [
                ("t1_gemm_min_m", u64::from(t.t1_gemm_min_m)),
                ("t1_gemm_mm64_min_m", u64::from(t.t1_gemm_mm64_min_m)),
                (
                    "t1_gguf_act_mm64_min_rows",
                    t.t1_gguf_act_mm64_min_rows as u64,
                ),
                ("t1_moe_mm_min_rows", t.t1_moe_mm_min_rows as u64),
                (
                    "flash_decode_splitk_target_tgs",
                    t.flash_decode_splitk_target_tgs as u64,
                ),
                ("slc_strip_budget_mib", t.slc_strip_budget_mib as u64),
            ]
            .into_iter()
            .map(|(name, v)| (name.into(), Json::from_u64(v)))
            .collect(),
        );
        let knobs = &profile.serve_knobs;
        let serve = Json::Object(vec![
            (
                "kv_quant".into(),
                opt_str(knobs.kv_quant.map(|q| match q {
                    KvChoice::F16 => "none",
                    KvChoice::Tq4 => "tq4",
                })),
            ),
            (
                "attn".into(),
                opt_str(knobs.attn.map(|a| match a {
                    AttnImpl::Exact => "exact",
                    AttnImpl::Flash => "flash",
                })),
            ),
            ("spec_k".into(), opt_usize(knobs.spec_k)),
            ("slots".into(), opt_usize(knobs.slots)),
            ("prefill_chunk".into(), opt_usize(knobs.prefill_chunk)),
            (
                "profile".into(),
                opt_str(knobs.profile.map(super::ServeProfile::as_str)),
            ),
            ("pruned_draft_head".into(), opt_str(knobs.pruned_draft_head)),
        ]);
        let kl = match profile.kv_probe_mean_kl {
            Some(k) => {
                Json::from_f64(k).ok_or_else(|| Error::Format("invalid kv_probe_mean_kl".into()))?
            }
            None => Json::Null,
        };
        Ok(Json::Object(vec![
            (
                "schema_version".into(),
                Json::from_u64(UNIFIED_PROFILE_SCHEMA_VERSION),
            ),
            (
                "fingerprint".into(),
                Json::String(self.fingerprint.to_string()),
            ),
            (
                "gpu_device_signature".into(),
                Json::String(self.identity.gpu_device_signature.clone()),
            ),
            (
                "rustymetal_git_sha".into(),
                Json::String(self.identity.rustymetal_git_sha.clone()),
            ),
            ("t1_thresholds".into(), t1),
            ("moe_crossover".into(), opt_usize(profile.moe_crossover)),
            ("serve_knobs".into(), serve),
            ("kv_sparse_top_k".into(), opt_usize(profile.kv_sparse_top_k)),
            ("kv_sparse_delta".into(), opt_str(profile.kv_sparse_delta)),
            ("kv_probe_mean_kl".into(), kl),
            (
                "calibrated_ms".into(),
                Json::from_u64(profile.calibrated_ms),
            ),
        ]))
    }
}

#[derive(Clone, Debug)]
pub enum ProfileSummary {
    Hit(PathBuf),
    Calibrated { path: PathBuf, ms: u64 },
}

impl ProfileSummary {
    pub fn format(&self, profile: &UnifiedProfile) -> String {
        match self {
            Self::Hit(path) => format!(
                "profile: hit {} (kv={}, calibrated in {} ms)",
                path.display(),
                if profile.serve_knobs.kv_quant == Some(KvChoice::Tq4) {
                    "tq4"
                } else {
                    "none"
                },
                profile.calibrated_ms
            ),
            Self::Calibrated { path, ms } => {
                format!("profile: calibrated in {ms} ms -> saved {}", path.display())
            }
        }
    }
}

fn parse_usize(v: &Json) -> Option<usize> {
    usize::try_from(v.as_u64()?).ok()
}

fn optional<T>(
    doc: &Json,
    key: &str,
    parse: impl FnOnce(&Json) -> Option<T>,
) -> std::result::Result<Option<T>, String> {
    doc.get(key)
        .filter(|v| !v.is_null())
        .map(|v| parse(v).ok_or_else(|| format!("invalid {key}")))
        .transpose()
}

fn opt_usize(v: Option<usize>) -> Json {
    v.map_or(Json::Null, |v| Json::from_u64(v as u64))
}

fn opt_str(v: Option<&str>) -> Json {
    v.map_or(Json::Null, |v| Json::String(v.into()))
}

fn io(path: &Path, error: std::io::Error) -> Error {
    Error::Io(format!("{}: {error}", path.display()))
}

struct StagedProfile {
    path: PathBuf,
    inode: (u64, u64),
    renamed: bool,
}

impl StagedProfile {
    fn still_ours(&self) -> bool {
        fs::symlink_metadata(&self.path)
            .is_ok_and(|m| m.is_file() && (m.dev(), m.ino()) == self.inode)
    }
}

impl Drop for StagedProfile {
    fn drop(&mut self) {
        if !self.renamed && self.still_ours() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn open_temp(dir: &Path) -> Result<(File, StagedProfile)> {
    for _ in 0..64 {
        let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".profile-{}-{seq}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(&path)
        {
            Ok(file) => {
                let m = file.metadata().map_err(|e| io(&path, e))?;
                return Ok((
                    file,
                    StagedProfile {
                        path,
                        inode: (m.dev(), m.ino()),
                        renamed: false,
                    },
                ));
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(&path, e)),
        }
    }
    Err(Error::Io(format!(
        "{}: no free profile staging path",
        dir.display()
    )))
}

#[cfg(test)]
#[path = "profile_store_tests.rs"]
mod tests;
