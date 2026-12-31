//! Atomic `<dir>/ema/` PEFT export and safe stale EMA sidecar/export retirement
//! (`docs/FP_CONTRACT_LORA_RESUME.md` §2.4).

use super::ema_provenance::{
    PriorEmaExportStatus, PriorEmaProbe, VerifiedPriorEmaExport, dir_contains_strict_peft_pair,
};
use super::fs::{
    MAX_STAGING_NAME_RETRIES, StagedGuard, commit_staged_files, ensure_safe_existing_dir,
    ensure_safe_target_file, io_err, sync_dir, unsafe_dir, unsafe_file, verify_staged_files_ready,
};
use crate::lora::{CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, LoraAdapter, WEIGHTS_FILE};
use crate::{Array, Error, Result};
use kernels::metal::sys::fs::{
    file_id, is_nofollow_err, open_dir_nofollow, path_file_id_nofollow, sync_dir_file,
};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static EMA_STAGE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII guard for a newly staged `<dir>/.rmx-ema-stage-<pid>-<seq>/` child directory used on first
/// publication of `<dir>/ema/` so readers never observe a partial PEFT pair.
pub(super) struct StagedEmaDirGuard {
    path: PathBuf,
    dir_fd: File,
    committed: bool,
}

impl StagedEmaDirGuard {
    fn create(parent: &Path) -> Result<Self> {
        let pid = std::process::id();
        for _ in 0..MAX_STAGING_NAME_RETRIES {
            let seq = EMA_STAGE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".rmx-ema-stage-{pid}-{seq}"));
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
                    return Ok(Self {
                        path,
                        dir_fd,
                        committed: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_err(&path, e)),
            }
        }
        Err(Error::Io(format!("{}: no free staged EMA export directory name", parent.display())))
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

impl Drop for StagedEmaDirGuard {
    fn drop(&mut self) {
        if !self.committed && self.still_ours() {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// Staged `<dir>/ema/` PEFT pair ready to publish ahead of the `trainer_state.json` rename barrier.
pub(super) enum StagedEmaExport {
    /// Previously absent `<dir>/ema/`: staged in an owned sibling temp dir with both child file
    /// descriptors retained so child `(dev, ino)` identities are verified before any live rename.
    NewDir {
        parent_dir: PathBuf,
        target_dir: PathBuf,
        staged_dir: StagedEmaDirGuard,
        model_path: PathBuf,
        model_file: File,
        cfg_path: PathBuf,
        cfg_file: File,
    },
    /// Existing ownership-verified `<dir>/ema/`: per-file atomic replacement via `StagedGuard`
    /// carrying pinned live `(dev, ino)` identities + prior provenance digest re-checked pre-commit.
    InPlace {
        parent_dir: PathBuf,
        ema_dir: PathBuf,
        verified_prior: Box<VerifiedPriorEmaExport>,
        staged_files: [StagedGuard; 2],
    },
}

fn verify_staged_child_file(path: &Path, open_file: &File) -> Result<()> {
    match (
        file_id(open_file),
        std::fs::symlink_metadata(path),
        path_file_id_nofollow(path),
    ) {
        (Ok(open), Ok(lmd), Ok(pid))
            if !lmd.file_type().is_symlink() && lmd.is_file() && open == pid =>
        {
            Ok(())
        }
        _ => Err(Error::Io(format!(
            "lora checkpoint: staged EMA export child '{}' replaced or removed pre-commit; unchanged",
            path.display()
        ))),
    }
}

impl StagedEmaExport {
    /// Stage `<dir>/ema/{adapter_model.safetensors, adapter_config.json}` from evaluated EMA
    /// shadow arrays without mutating `adapter`. Refuses unowned existing `<dir>/ema/` directories
    /// and symlinks/non-directories fail-closed before any live file is touched.
    pub(super) fn stage(
        parent_dir: &Path,
        prior: &PriorEmaProbe,
        adapter: &LoraAdapter,
        shadows: &[Array],
        peft_experts: bool,
    ) -> Result<Self> {
        let ema_dir = parent_dir.join(EMA_EXPORT_DIR);
        let verified_prior = match &prior.status {
            PriorEmaExportStatus::Absent => None,
            PriorEmaExportStatus::OwnedByPriorCheckpoint(v) => Some(v.clone()),
            PriorEmaExportStatus::Unowned => {
                return Err(Error::InvalidArgument(format!(
                    "lora checkpoint: REFUSED: existing unowned EMA export directory '{}'",
                    ema_dir.display()
                )));
            }
            PriorEmaExportStatus::Unsafe => return Err(unsafe_dir(&ema_dir)),
        };

        // Scoped projection: drops all projected PEFT tensors (incl. unstacked experts) before return.
        let (peft_tensors, cfg_text) = adapter.peft_tensors_and_config_from_params(shadows, peft_experts)?;
        let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();

        if let Some(verified_prior) = verified_prior {
            let mut staged_model = StagedGuard::create(&ema_dir, WEIGHTS_FILE)?;
            let _ = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
            let mut staged_cfg = StagedGuard::create(&ema_dir, CONFIG_FILE)?;
            let _ = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;
            drop(peft_refs);
            drop(peft_tensors);
            Ok(Self::InPlace {
                parent_dir: parent_dir.to_path_buf(),
                ema_dir,
                verified_prior,
                staged_files: [staged_model, staged_cfg],
            })
        } else {
            let staged_dir = StagedEmaDirGuard::create(parent_dir)?;
            let mut staged_model = StagedGuard::create(&staged_dir.path, WEIGHTS_FILE)?;
            let _ = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
            let model_file = staged_model.try_clone_file()?;
            let mut staged_cfg = StagedGuard::create(&staged_dir.path, CONFIG_FILE)?;
            let _ = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;
            let cfg_file = staged_cfg.try_clone_file()?;
            drop(peft_refs);
            drop(peft_tensors);
            commit_staged_files(&staged_dir.path, vec![staged_model, staged_cfg])?;
            sync_dir_file(&staged_dir.dir_fd).map_err(|e| io_err(&staged_dir.path, e))?;
            let model_path = staged_dir.path.join(WEIGHTS_FILE);
            let cfg_path = staged_dir.path.join(CONFIG_FILE);
            Ok(Self::NewDir {
                parent_dir: parent_dir.to_path_buf(),
                target_dir: ema_dir,
                staged_dir,
                model_path,
                model_file,
                cfg_path,
                cfg_file,
            })
        }
    }

    /// Expose staged paths for `save_trainer_checkpoint_with_precommit_hook` tests.
    pub(super) fn staged_paths(&self) -> Vec<&Path> {
        match self {
            Self::NewDir {
                staged_dir,
                model_path,
                cfg_path,
                ..
            } => vec![staged_dir.path.as_path(), model_path.as_path(), cfg_path.as_path()],
            Self::InPlace { staged_files, .. } => vec![
                staged_files[0].partial_path(),
                staged_files[1].partial_path(),
            ],
        }
    }

    /// Pre-validate staged directory, child file `(dev, ino)` identities, pinned live destination
    /// identities/provenance, and destination safety strictly BEFORE the first live checkpoint
    /// rename (and re-verified at commit time).
    pub(super) fn verify_ready(&mut self) -> Result<()> {
        match self {
            Self::NewDir {
                parent_dir,
                target_dir,
                staged_dir,
                model_path,
                model_file,
                cfg_path,
                cfg_file,
            } => {
                ensure_safe_existing_dir(parent_dir)?;
                if !staged_dir.still_ours() {
                    staged_dir.committed = true;
                    return Err(Error::Io(format!(
                        "lora checkpoint: staged EMA export dir '{}' replaced pre-commit; unchanged",
                        staged_dir.path.display()
                    )));
                }
                if !dir_contains_strict_peft_pair(&staged_dir.path)? {
                    return Err(Error::Io(format!(
                        "lora checkpoint: staged EMA export dir '{}' contents altered pre-commit; unchanged",
                        staged_dir.path.display()
                    )));
                }
                verify_staged_child_file(model_path, model_file)?;
                verify_staged_child_file(cfg_path, cfg_file)?;
                match std::fs::symlink_metadata(target_dir.as_path()) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                    Ok(_) => Err(unsafe_dir(target_dir.as_path())),
                    Err(e) => Err(io_err(target_dir.as_path(), e)),
                }
            }
            Self::InPlace {
                parent_dir,
                ema_dir,
                verified_prior,
                staged_files,
            } => {
                verify_staged_files_ready(ema_dir, staged_files)?;
                let allowed = [staged_files[0].partial_path(), staged_files[1].partial_path()];
                verified_prior.verify_unchanged(parent_dir, &allowed)
            }
        }
    }

    /// Re-verify and commit the staged `<dir>/ema/` PEFT pair ahead of `trainer_state.json`.
    pub(super) fn commit(mut self) -> Result<()> {
        self.verify_ready()?;
        match self {
            Self::NewDir {
                parent_dir,
                target_dir,
                mut staged_dir,
                ..
            } => {
                std::fs::rename(&staged_dir.path, &target_dir).map_err(|re| {
                    Error::Io(format!("{} -> {}: {re}", staged_dir.path.display(), target_dir.display()))
                })?;
                staged_dir.committed = true;
                sync_dir(&parent_dir)
            }
            Self::InPlace {
                ema_dir,
                staged_files: [m, c],
                ..
            } => commit_staged_files(&ema_dir, vec![m, c]),
        }
    }
}

/// Planned retirement of obsolete `ema_state.safetensors` and/or an ownership-verified prior
/// `<dir>/ema/` export directory, carrying pinned live `(dev, ino)` identities + prior provenance
/// digest, pre-validated before any live rename and executed strictly before `trainer_state.json`.
#[derive(Clone, Debug)]
pub(super) struct PlannedEmaRetirement {
    remove_sidecar: bool,
    retire_export: Option<Box<VerifiedPriorEmaExport>>,
    refuse_unsafe_export_dir: bool,
}

impl PlannedEmaRetirement {
    pub(super) fn plan(
        prior: &PriorEmaProbe,
        remove_sidecar: bool,
        retire_export_if_owned: bool,
    ) -> Self {
        let retire_export = if retire_export_if_owned
            && let PriorEmaExportStatus::OwnedByPriorCheckpoint(verified) = &prior.status
        {
            Some(verified.clone())
        } else {
            None
        };
        let refuse_unsafe_export_dir = retire_export_if_owned
            && prior.prior_had_seeded_ema
            && matches!(prior.status, PriorEmaExportStatus::Unsafe);
        Self {
            remove_sidecar,
            retire_export,
            refuse_unsafe_export_dir,
        }
    }

    /// Pre-validate all planned retirement targets strictly BEFORE any live rename.
    pub(super) fn verify_ready(&self, dir: &Path) -> Result<()> {
        if self.remove_sidecar {
            ensure_safe_target_file(&dir.join(EMA_STATE_FILE))?;
        }
        if self.refuse_unsafe_export_dir {
            return Err(unsafe_dir(&dir.join(EMA_EXPORT_DIR)));
        }
        if let Some(ref verified) = self.retire_export {
            verified.verify_unchanged(dir, &[])?;
        }
        Ok(())
    }

    /// Re-verify and execute planned retirement strictly BEFORE promoting `trainer_state.json`.
    pub(super) fn execute(&self, dir: &Path) -> Result<()> {
        self.verify_ready(dir)?;
        let mut changed = false;
        if self.remove_sidecar {
            let sidecar = dir.join(EMA_STATE_FILE);
            match std::fs::symlink_metadata(&sidecar) {
                Ok(md) => {
                    if md.file_type().is_symlink() || !md.is_file() {
                        return Err(unsafe_file(&sidecar));
                    }
                    std::fs::remove_file(&sidecar).map_err(|e| io_err(&sidecar, e))?;
                    changed = true;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(&sidecar, e)),
            }
        }
        if let Some(ref verified) = self.retire_export {
            verified.verify_unchanged(dir, &[])?;
            let ema_dir = dir.join(EMA_EXPORT_DIR);
            std::fs::remove_file(ema_dir.join(WEIGHTS_FILE))
                .map_err(|e| io_err(&ema_dir.join(WEIGHTS_FILE), e))?;
            std::fs::remove_file(ema_dir.join(CONFIG_FILE))
                .map_err(|e| io_err(&ema_dir.join(CONFIG_FILE), e))?;
            std::fs::remove_dir(&ema_dir).map_err(|e| io_err(&ema_dir, e))?;
            changed = true;
        }
        if changed {
            sync_dir(dir)?;
        }
        Ok(())
    }
}

/// Verify `<dir>/ema/` exists as a real non-symlink directory holding real non-symlink
/// `adapter_model.safetensors` and `adapter_config.json` files.
pub fn verify_ema_export_dir_present(dir: &Path) -> Result<()> {
    let ema_dir = dir.join(EMA_EXPORT_DIR);
    ensure_safe_existing_dir(&ema_dir)?;
    for file in [WEIGHTS_FILE, CONFIG_FILE] {
        let p = ema_dir.join(file);
        match std::fs::symlink_metadata(&p) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    return Err(unsafe_file(&p));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::Io(format!(
                    "lora checkpoint: EMA export dir '{}' missing required file '{file}'",
                    ema_dir.display()
                )));
            }
            Err(e) => return Err(io_err(&p, e)),
        }
    }
    Ok(())
}
