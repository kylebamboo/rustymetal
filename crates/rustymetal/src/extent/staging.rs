//! `.extent.open/` generation-numbered atomic staging directory, advisory `.lock`
//! (`LOCK_EX|LOCK_NB` writers, `LOCK_SH|LOCK_NB` `--mount-staging` readers), rollback snapshots,
//! and startup crash recovery (`approved-spec.md` §3.3, §4, §6).

use super::{
    is_valid_extent_id, is_valid_sha256_hex, open_nofollow_regular, sha256_open_file,
    unsafe_path_err, validate_safe_rel_name, verify_no_symlink_dir,
};
use crate::json::{self, Json, json_quote};
use crate::{Error, Result};
use kernels::metal::sys::{
    ERRNO_ELOOP, FileLock, O_CLOEXEC, O_NOFOLLOW, clone_file_exclusive,
};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{Cursor, ErrorKind, Read};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static PARTIAL_SEQ: AtomicU64 = AtomicU64::new(0);

pub const STAGING_SCHEMA: &str = "rustymetal.extent.open/1";

/// Committed manifest (`manifest.json` — sole atomic commit point for `.extent.open/`).
#[derive(Clone, Debug, PartialEq)]
pub struct StagingManifest {
    pub schema: String,
    pub extent_id: String,
    pub core_arch: String,
    pub core_fingerprint_sha256: String,
    pub core_compat_sha256: String,
    pub target_layers: Vec<u32>,
    pub experts_added_per_layer: Vec<u32>,
    pub generation: u64,
    pub step_seq: u64,
    pub weights_file: String,
    pub weights_sha256: String,
    pub optim_file: Option<String>,
    pub optim_sha256: Option<String>,
    pub doc_sha256s: Vec<String>,
    pub seal_at_docs: u32,
    pub exam_step_seq: Option<u64>,
    pub exam_passed: bool,
    pub exam_score: Option<f32>,
}

/// Pending rollback journal (`rollback/pending.json`) written before mutating a generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackPending {
    pub from_gen: u64,
    pub to_gen: u64,
    pub weights_file: String,
    pub weights_sha256: String,
    pub optim_file: Option<String>,
    pub optim_sha256: Option<String>,
}

/// Drop guard that unlinks a `.partial` file if an atomic write fails before rename.
struct PartialGuard(Option<PathBuf>);

impl Drop for PartialGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Stream `reader` atomically into `dir/rel_name` via `.partial` (`create_new` + `O_NOFOLLOW` +
/// drop-guard) -> `file.sync_all()` -> `rename` -> `dir.sync_all()`. Returns total bytes written.
fn atomic_write_reader(dir: &Path, rel_name: &str, reader: &mut impl Read) -> Result<u64> {
    let target = dir.join(rel_name);
    validate_safe_rel_name(rel_name, &target)?;
    verify_no_symlink_dir(dir)?;
    if let Ok(sm) = std::fs::symlink_metadata(&target)
        && sm.file_type().is_symlink()
    {
        return Err(unsafe_path_err(&target));
    }
    let seq = PARTIAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{rel_name}.partial.{}.{seq}.{:x}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() & 0xffff_ffff)
    );
    let tmp_path = dir.join(&tmp_name);
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW | O_CLOEXEC)
        .open(&tmp_path)
        .map_err(|e| Error::Io(format!("extent atomic write {}: {e}", tmp_path.display())))?;
    let mut guard = PartialGuard(Some(tmp_path.clone()));
    let copied = std::io::copy(reader, &mut f)
        .map_err(|e| Error::Io(format!("extent atomic write {}: {e}", tmp_path.display())))?;
    f.sync_all()
        .map_err(|e| Error::Io(format!("extent fsync {}: {e}", tmp_path.display())))?;
    drop(f);
    std::fs::rename(&tmp_path, &target).map_err(|e| {
        Error::Io(format!(
            "extent rename {} -> {}: {e}",
            tmp_path.display(),
            target.display()
        ))
    })?;
    guard.0 = None;
    let dir_fd = File::open(dir)
        .map_err(|e| Error::Io(format!("extent open dir {}: {e}", dir.display())))?;
    dir_fd
        .sync_all()
        .map_err(|e| Error::Io(format!("extent dir fsync {}: {e}", dir.display())))?;
    Ok(copied)
}

/// Atomically write `bytes` to `dir/rel_name` via `.partial` (`create_new` + `O_NOFOLLOW` +
/// drop-guard) -> `file.sync_all()` -> `rename` -> `dir.sync_all()`.
pub fn atomic_write_file(dir: &Path, rel_name: &str, bytes: &[u8]) -> Result<()> {
    let mut cur = Cursor::new(bytes);
    atomic_write_reader(dir, rel_name, &mut cur)?;
    Ok(())
}

/// Snapshot `src_path` into `dst_dir/dst_name` via APFS `clone_file_exclusive`, falling back
/// cleanly to streaming copy + `sync_all()` with the pinned warning when clonefile is unavailable.
pub fn snapshot_for_rollback(src_path: &Path, dst_dir: &Path, dst_name: &str) -> Result<Option<String>> {
    let dst_path = dst_dir.join(dst_name);
    validate_safe_rel_name(dst_name, &dst_path)?;
    verify_no_symlink_dir(dst_dir)?;
    let mut src = open_nofollow_regular(src_path)?;
    let dst_dir_fd = File::open(dst_dir)
        .map_err(|e| Error::Io(format!("extent rollback dir {}: {e}", dst_dir.display())))?;
    let cname = CString::new(dst_name).map_err(|_| unsafe_path_err(&dst_path))?;
    match clone_file_exclusive(&src, &dst_dir_fd, &cname) {
        Ok(()) => {
            dst_dir_fd
                .sync_all()
                .map_err(|e| Error::Io(format!("extent rollback dir fsync: {e}")))?;
            Ok(None)
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            Err(Error::Io(format!("extent rollback snapshot already exists: {}", dst_path.display())))
        }
        Err(e) => {
            let copied = atomic_write_reader(dst_dir, dst_name, &mut src)?;
            let warn = format!(
                "extent: warning: APFS clonefile unavailable ({e}); copied rollback snapshot ({copied} B)"
            );
            Ok(Some(warn))
        }
    }
}

/// Refuse duplicate `doc_sha256` across staging, mounted extents, and the current batch.
pub fn check_duplicate_doc_sha256(
    candidate_hex: &str,
    existing: &[(&str, &str)], // (doc_sha256, source_label)
) -> Result<()> {
    if let Some((_, src)) = existing.iter().find(|(hex, _)| *hex == candidate_hex) {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: duplicate doc_sha256 {candidate_hex} already present in {src}"
        )));
    }
    Ok(())
}

impl StagingManifest {
    pub fn to_json(&self) -> String {
        let u32_arr = |v: &[u32]| {
            format!(
                "[{}]",
                v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
            )
        };
        let str_arr = |v: &[String]| {
            format!(
                "[{}]",
                v.iter().map(|s| json_quote(s)).collect::<Vec<_>>().join(",")
            )
        };
        let opt_str = |o: &Option<String>| o.as_deref().map_or_else(|| "null".into(), json_quote);
        let opt_u64 = |o: Option<u64>| o.map_or_else(|| "null".into(), |v| v.to_string());
        let opt_f32 = |o: Option<f32>| {
            o.filter(|v| v.is_finite())
                .map_or_else(|| "null".into(), |v| format!("{v}"))
        };
        format!(
            "{{\"schema\":{},\"extent_id\":{},\"core_arch\":{},\"core_fingerprint_sha256\":{},\"core_compat_sha256\":{},\"target_layers\":{},\"experts_added_per_layer\":{},\"generation\":{},\"step_seq\":{},\"weights_file\":{},\"weights_sha256\":{},\"optim_file\":{},\"optim_sha256\":{},\"doc_sha256s\":{},\"seal_at_docs\":{},\"exam_step_seq\":{},\"exam_passed\":{},\"exam_score\":{}}}",
            json_quote(&self.schema),
            json_quote(&self.extent_id),
            json_quote(&self.core_arch),
            json_quote(&self.core_fingerprint_sha256),
            json_quote(&self.core_compat_sha256),
            u32_arr(&self.target_layers),
            u32_arr(&self.experts_added_per_layer),
            self.generation,
            self.step_seq,
            json_quote(&self.weights_file),
            json_quote(&self.weights_sha256),
            opt_str(&self.optim_file),
            opt_str(&self.optim_sha256),
            str_arr(&self.doc_sha256s),
            self.seal_at_docs,
            opt_u64(self.exam_step_seq),
            self.exam_passed,
            opt_f32(self.exam_score),
        )
    }

    pub fn from_json_str(text: &str, dir: &Path) -> Result<Self> {
        let root = json::parse(text).map_err(|e| {
            Error::Format(format!("extent: REFUSED: invalid extent '{}': {e}", dir.display()))
        })?;
        let bad = |msg: &str| {
            Error::Format(format!("extent: REFUSED: invalid extent '{}': {msg}", dir.display()))
        };
        let req_s = |k: &str| -> Result<String> {
            root.get(k)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| bad(&format!("missing string field {k:?}")))
        };
        let req_u64 = |k: &str| -> Result<u64> {
            root.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| bad(&format!("missing u64 field {k:?}")))
        };
        let req_u32_arr = |k: &str| -> Result<Vec<u32>> {
            let arr = root
                .get(k)
                .and_then(Json::as_array)
                .ok_or_else(|| bad(&format!("missing array field {k:?}")))?;
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| u32::try_from(u).ok())
                        .ok_or_else(|| bad(&format!("invalid u32 in {k:?}")))
                })
                .collect()
        };
        let req_s_arr = |k: &str| -> Result<Vec<String>> {
            let arr = root
                .get(k)
                .and_then(Json::as_array)
                .ok_or_else(|| bad(&format!("missing array field {k:?}")))?;
            arr.iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| bad(&format!("invalid string in {k:?}")))
                })
                .collect()
        };
        let schema = req_s("schema")?;
        if schema != STAGING_SCHEMA {
            return Err(bad(&format!("unsupported staging schema {schema:?}")));
        }
        let extent_id = req_s("extent_id")?;
        if !is_valid_extent_id(&extent_id) {
            return Err(bad("invalid extent_id"));
        }
        let core_arch = req_s("core_arch")?;
        let core_fingerprint_sha256 = req_s("core_fingerprint_sha256")?;
        let core_compat_sha256 = req_s("core_compat_sha256")?;
        if !is_valid_sha256_hex(&core_fingerprint_sha256) || !is_valid_sha256_hex(&core_compat_sha256)
        {
            return Err(bad("invalid core SHA-256 in staging manifest"));
        }
        let weights_file = req_s("weights_file")?;
        validate_safe_rel_name(&weights_file, &dir.join(&weights_file))?;
        let weights_sha256 = req_s("weights_sha256")?;
        if !is_valid_sha256_hex(&weights_sha256) {
            return Err(bad("invalid weights_sha256 in staging manifest"));
        }
        let optim_file = match root.get("optim_file") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| bad("invalid optim_file"))?.to_owned();
                validate_safe_rel_name(&s, &dir.join(&s))?;
                Some(s)
            }
        };
        let optim_sha256 = match root.get("optim_sha256") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| bad("invalid optim_sha256"))?.to_owned();
                if !is_valid_sha256_hex(&s) {
                    return Err(bad("invalid optim_sha256"));
                }
                Some(s)
            }
        };
        let target_layers = req_u32_arr("target_layers")?;
        let experts_added_per_layer = req_u32_arr("experts_added_per_layer")?;
        if target_layers.is_empty() || target_layers.len() != experts_added_per_layer.len() {
            return Err(bad("invalid target_layers / experts_added_per_layer"));
        }
        let doc_sha256s = req_s_arr("doc_sha256s")?;
        for d in &doc_sha256s {
            if !is_valid_sha256_hex(d) {
                return Err(bad("invalid doc_sha256s entry"));
            }
        }
        Ok(Self {
            schema,
            extent_id,
            core_arch,
            core_fingerprint_sha256,
            core_compat_sha256,
            target_layers,
            experts_added_per_layer,
            generation: req_u64("generation")?,
            step_seq: req_u64("step_seq")?,
            weights_file,
            weights_sha256,
            optim_file,
            optim_sha256,
            doc_sha256s,
            seal_at_docs: u32::try_from(req_u64("seal_at_docs")?)
                .map_err(|_| bad("seal_at_docs overflows u32"))?,
            exam_step_seq: root.get("exam_step_seq").and_then(Json::as_u64),
            exam_passed: root.get("exam_passed").and_then(Json::as_bool).unwrap_or(false),
            exam_score: root
                .get("exam_score")
                .and_then(Json::as_f64)
                .map(|v| v as f32),
        })
    }
}

impl RollbackPending {
    pub fn to_json(&self) -> String {
        let opt_s = |o: &Option<String>| o.as_deref().map_or_else(|| "null".into(), json_quote);
        format!(
            "{{\"from_gen\":{},\"to_gen\":{},\"weights_file\":{},\"weights_sha256\":{},\"optim_file\":{},\"optim_sha256\":{}}}",
            self.from_gen,
            self.to_gen,
            json_quote(&self.weights_file),
            json_quote(&self.weights_sha256),
            opt_s(&self.optim_file),
            opt_s(&self.optim_sha256),
        )
    }

    pub fn from_json_str(text: &str, dir: &Path) -> Result<Self> {
        let root = json::parse(text)
            .map_err(|e| Error::Format(format!("invalid rollback/pending.json: {e}")))?;
        let req_u64 = |k: &str| {
            root.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| Error::Format(format!("missing {k} in rollback/pending.json")))
        };
        let req_s = |k: &str| {
            root.get(k)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| Error::Format(format!("missing {k} in rollback/pending.json")))
        };
        let weights_file = req_s("weights_file")?;
        validate_safe_rel_name(&weights_file, &dir.join(&weights_file))?;
        let optim_file = match root.get("optim_file") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| Error::Format("invalid optim_file in rollback/pending.json".into()))?
                    .to_owned();
                validate_safe_rel_name(&s, &dir.join(&s))?;
                Some(s)
            }
        };
        Ok(Self {
            from_gen: req_u64("from_gen")?,
            to_gen: req_u64("to_gen")?,
            weights_file,
            weights_sha256: req_s("weights_sha256")?,
            optim_file,
            optim_sha256: root.get("optim_sha256").and_then(Json::as_str).map(str::to_owned),
        })
    }
}

fn map_lock_err(dir: &Path, lock_path: &Path, err: std::io::Error) -> Error {
    if err.kind() == ErrorKind::WouldBlock {
        Error::Io(format!(
            "extent: REFUSED: staging directory '{}' is locked by another process",
            dir.display()
        ))
    } else if err.raw_os_error() == Some(ERRNO_ELOOP) {
        unsafe_path_err(lock_path)
    } else {
        Error::Io(format!("extent lock {}: {err}", lock_path.display()))
    }
}

/// Verified read-only handle to a `.extent.open/` staging directory holding `LOCK_SH | LOCK_NB`.
pub struct OpenStagingRead {
    pub dir: PathBuf,
    pub manifest: StagingManifest,
    pub manifest_sha256: String,
    pub weights_path: PathBuf,
    _lock: FileLock,
}

impl OpenStagingRead {
    pub fn into_lock(self) -> FileLock {
        self._lock
    }
}

/// Exclusive writer handle to `.extent.open/` holding `LOCK_EX | LOCK_NB`.
pub struct StagingDir {
    pub dir: PathBuf,
    pub manifest: StagingManifest,
    _lock: FileLock,
}

fn check_rollback_pending(dir: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    let rb_dir = dir.join("rollback");
    match std::fs::symlink_metadata(&rb_dir) {
        Ok(sm) => {
            if sm.file_type().is_symlink() || !sm.file_type().is_dir() {
                return Err(unsafe_path_err(&rb_dir));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(unsafe_path_err(&rb_dir)),
    }
    let pending_path = rb_dir.join("pending.json");
    match std::fs::symlink_metadata(&pending_path) {
        Ok(sm) => {
            if sm.file_type().is_symlink() || !sm.file_type().is_file() {
                return Err(unsafe_path_err(&pending_path));
            }
            Ok(Some((rb_dir, pending_path)))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(_) => Err(unsafe_path_err(&pending_path)),
    }
}

impl StagingDir {
    /// Open `.extent.open/` read-only with `LOCK_SH | LOCK_NB` for `--mount-staging`.
    pub fn open_shared(dir: &Path) -> Result<OpenStagingRead> {
        verify_no_symlink_dir(dir)?;
        let lock_path = dir.join(".lock");
        let lock = FileLock::try_lock_shared(&lock_path)
            .map_err(|e| map_lock_err(dir, &lock_path, e))?;
        if check_rollback_pending(dir)?.is_some() {
            return Err(Error::Format(format!(
                "extent: REFUSED: invalid extent '{}': interrupted step pending rollback",
                dir.display()
            )));
        }
        let manifest_path = dir.join("manifest.json");
        let mut mf = open_nofollow_regular(&manifest_path)?;
        let (manifest_sha256, _) = sha256_open_file(&mut mf, &manifest_path)?;
        let mut text = String::new();
        std::io::Seek::seek(&mut mf, std::io::SeekFrom::Start(0))
            .map_err(|e| Error::Io(format!("extent: {}: {e}", manifest_path.display())))?;
        std::io::Read::read_to_string(&mut mf, &mut text)
            .map_err(|e| Error::Io(format!("extent: {}: {e}", manifest_path.display())))?;
        drop(mf);

        let manifest = StagingManifest::from_json_str(&text, dir)?;
        let weights_path = dir.join(&manifest.weights_file);
        let mut wf = open_nofollow_regular(&weights_path)?;
        let (got_sha, _) = sha256_open_file(&mut wf, &weights_path)?;
        drop(wf);
        if got_sha != manifest.weights_sha256 {
            return Err(Error::Format(format!(
                "extent: REFUSED: invalid extent '{}': weights sha256 mismatch ({got_sha} != {})",
                weights_path.display(),
                manifest.weights_sha256
            )));
        }
        Ok(OpenStagingRead {
            dir: dir.to_path_buf(),
            manifest,
            manifest_sha256,
            weights_path,
            _lock: lock,
        })
    }

    /// Open `.extent.open/` exclusively (`LOCK_EX | LOCK_NB`), running crash recovery if
    /// `rollback/pending.json` is present. Returns `(StagingDir, optional_recovery_message)`.
    pub fn open_exclusive(dir: &Path) -> Result<(Self, Option<String>)> {
        verify_no_symlink_dir(dir)?;
        let lock_path = dir.join(".lock");
        let lock = FileLock::try_lock_exclusive(&lock_path)
            .map_err(|e| map_lock_err(dir, &lock_path, e))?;
        let mut recovered_msg = None;
        if let Some((rb_dir, pending_path)) = check_rollback_pending(dir)? {
            let mut pf = open_nofollow_regular(&pending_path)?;
            let mut ptext = String::new();
            std::io::Read::read_to_string(&mut pf, &mut ptext)
                .map_err(|e| Error::Io(format!("extent rollback pending read: {e}")))?;
            drop(pf);
            let pending = RollbackPending::from_json_str(&ptext, &rb_dir).map_err(|e| {
                Error::Internal(format!(
                    "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
                ))
            })?;
            let rb_weights = rb_dir.join(&pending.weights_file);
            let mut rwf = open_nofollow_regular(&rb_weights).map_err(|e| {
                Error::Internal(format!(
                    "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
                ))
            })?;
            let (got_sha, _) = sha256_open_file(&mut rwf, &rb_weights).map_err(|e| {
                Error::Internal(format!(
                    "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
                ))
            })?;
            if got_sha != pending.weights_sha256 {
                return Err(Error::Internal(format!(
                    "extent: FATAL: rollback verification failed (weights sha256 {got_sha} != {}); staging left locked for manual recovery",
                    pending.weights_sha256
                )));
            }
            let restored_name = format!("weights.gen-{}.safetensors", pending.from_gen);
            std::io::Seek::seek(&mut rwf, std::io::SeekFrom::Start(0))
                .map_err(|e| Error::Io(format!("rollback seek: {e}")))?;
            atomic_write_reader(dir, &restored_name, &mut rwf)?;
            drop(rwf);

            let restored_optim = if let Some(ref opt_file) = pending.optim_file {
                let want_opt_sha = pending.optim_sha256.as_deref().ok_or_else(|| {
                    Error::Internal(
                        "extent: FATAL: rollback verification failed (missing optim_sha256); staging left locked for manual recovery"
                            .into(),
                    )
                })?;
                let rb_opt = rb_dir.join(opt_file);
                let mut rof = open_nofollow_regular(&rb_opt).map_err(|e| {
                    Error::Internal(format!(
                        "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
                    ))
                })?;
                let (got_opt_sha, _) = sha256_open_file(&mut rof, &rb_opt).map_err(|e| {
                    Error::Internal(format!(
                        "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
                    ))
                })?;
                if got_opt_sha != want_opt_sha {
                    return Err(Error::Internal(format!(
                        "extent: FATAL: rollback verification failed (optim sha256 {got_opt_sha} != {want_opt_sha}); staging left locked for manual recovery"
                    )));
                }
                std::io::Seek::seek(&mut rof, std::io::SeekFrom::Start(0))
                    .map_err(|e| Error::Io(format!("rollback optim seek: {e}")))?;
                let out_name = format!("optim.gen-{}.safetensors", pending.from_gen);
                atomic_write_reader(dir, &out_name, &mut rof)?;
                drop(rof);
                Some((out_name, want_opt_sha.to_owned()))
            } else {
                None
            };

            let manifest_path = dir.join("manifest.json");
            let mut mf = open_nofollow_regular(&manifest_path)?;
            let mut mtext = String::new();
            std::io::Read::read_to_string(&mut mf, &mut mtext)
                .map_err(|e| Error::Io(format!("manifest read: {e}")))?;
            drop(mf);
            let mut manifest = StagingManifest::from_json_str(&mtext, dir)?;
            manifest.generation = pending.from_gen;
            manifest.weights_file = restored_name;
            manifest.weights_sha256 = pending.weights_sha256;
            match restored_optim {
                Some((oname, osha)) => {
                    manifest.optim_file = Some(oname);
                    manifest.optim_sha256 = Some(osha);
                }
                None => {
                    manifest.optim_file = None;
                    manifest.optim_sha256 = None;
                }
            }
            atomic_write_file(dir, "manifest.json", manifest.to_json().as_bytes())?;
            std::fs::remove_file(&pending_path).map_err(|e| {
                Error::Io(format!(
                    "extent rollback remove {}: {e}",
                    pending_path.display()
                ))
            })?;
            let rb_fd = File::open(&rb_dir)
                .map_err(|e| Error::Io(format!("extent rollback open dir {}: {e}", rb_dir.display())))?;
            rb_fd
                .sync_all()
                .map_err(|e| Error::Io(format!("extent rollback dir fsync {}: {e}", rb_dir.display())))?;
            recovered_msg = Some(format!(
                "extent: recovered interrupted step from rollback gen-{}",
                pending.from_gen
            ));
        }
        let manifest_path = dir.join("manifest.json");
        let mut mf = open_nofollow_regular(&manifest_path)?;
        let mut mtext = String::new();
        std::io::Read::read_to_string(&mut mf, &mut mtext)
            .map_err(|e| Error::Io(format!("manifest read: {e}")))?;
        drop(mf);
        let manifest = StagingManifest::from_json_str(&mtext, dir)?;
        Ok((
            Self {
                dir: dir.to_path_buf(),
                manifest,
                _lock: lock,
            },
            recovered_msg,
        ))
    }

    /// Commit an updated manifest atomically while holding the exclusive lock.
    pub fn commit_manifest(&mut self, manifest: StagingManifest) -> Result<()> {
        atomic_write_file(&self.dir, "manifest.json", manifest.to_json().as_bytes())?;
        self.manifest = manifest;
        Ok(())
    }
}
