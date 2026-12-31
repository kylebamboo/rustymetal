use super::error;
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, PeriodicCheckpointConfig, parse_canonical_step_dir,
    periodic_parent_root,
};
use rustymetal::lora::telemetry::{normalize_resolved_path, paths_overlap, same_file_identity};
use rustymetal::lora::train_probe::rollout_header::visit_model_inputs;
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, NB_LORA_STATE_FILE, OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::{Error, Result};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const CHECKPOINT_FILES: [&str; 4] = [
    CONFIG_FILE,
    WEIGHTS_FILE,
    TRAINER_STATE_FILE,
    OPTIMIZER_STATE_FILE,
];

pub(super) struct ManagedOutputs<'a> {
    out: &'a Path,
    artifacts: Vec<PathBuf>,
    periodic_dir: Option<PathBuf>,
}

impl<'a> ManagedOutputs<'a> {
    pub(super) fn inspect(out: &'a Path, periodic: bool) -> Result<Self> {
        PeriodicCheckpointConfig::validate_destination_preload(out)?;
        let periodic_dir = periodic.then(|| out.join(CHECKPOINTS_DIR));
        let mut artifacts = CHECKPOINT_FILES
            .into_iter()
            .chain([EMA_STATE_FILE, NB_LORA_STATE_FILE, EMA_EXPORT_DIR])
            .map(|name| out.join(name))
            .collect::<Vec<_>>();
        artifacts
            .extend([CONFIG_FILE, WEIGHTS_FILE].map(|name| out.join(EMA_EXPORT_DIR).join(name)));
        if let Some(dir) = &periodic_dir {
            artifacts.push(dir.join(LATEST_CHECKPOINT_FILE));
            match std::fs::read_dir(dir) {
                Ok(entries) => {
                    for entry in entries {
                        let entry =
                            entry.map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
                        if entry
                            .file_name()
                            .to_str()
                            .and_then(parse_canonical_step_dir)
                            .is_some()
                        {
                            artifacts.extend(CHECKPOINT_FILES.map(|name| entry.path().join(name)));
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(Error::Io(format!("{}: {e}", dir.display()))),
            }
        }
        let periodic_dir = periodic_dir
            .as_deref()
            .map(normalize_resolved_path)
            .transpose()?;
        Ok(Self {
            out,
            artifacts,
            periodic_dir,
        })
    }

    pub(super) fn validate_resume(&self, dir: &Path) -> Result<()> {
        let resolved = normalize_resolved_path(dir)?;
        if same_file_identity(dir, self.out)? {
            return Ok(());
        }
        if self.periodic_dir.is_some()
            && let Some(root) = periodic_parent_root(&resolved)
            && same_file_identity(root, self.out)?
        {
            return Ok(());
        }
        self.validate_directory_inputs("--resume", dir, &CHECKPOINT_FILES)
    }

    pub(super) fn validate_model(&self, model: &Path) -> Result<()> {
        if same_file_identity(model, self.out)? {
            return Err(overlap("MODEL"));
        }
        visit_model_inputs(model, |path| self.validate_path("MODEL", path))
    }

    pub(super) fn validate_init_adapter(&self, dir: &Path) -> Result<()> {
        self.validate_directory_inputs("--init-adapter", dir, &[CONFIG_FILE, WEIGHTS_FILE])
    }

    fn validate_directory_inputs(&self, flag: &str, dir: &Path, names: &[&str]) -> Result<()> {
        for name in names {
            self.validate_path(flag, &dir.join(name))?;
        }
        Ok(())
    }

    pub(super) fn validate_path(&self, flag: &str, input: &Path) -> Result<()> {
        if same_file_identity(input, self.out)? {
            return Err(overlap(flag));
        }
        for artifact in &self.artifacts {
            if paths_overlap(input, artifact)? {
                return Err(overlap(flag));
            }
        }
        if let Some(dir) = &self.periodic_dir {
            if paths_overlap(input, dir)? {
                return Err(overlap(flag));
            }
            // A link within a pruned checkpoint can name a target outside the checkpoint tree.
            for parent in input.ancestors().skip(1) {
                if normalize_resolved_path(parent)?.starts_with(dir) {
                    return Err(overlap(flag));
                }
            }
        }
        Ok(())
    }
}

fn overlap(flag: &str) -> Error {
    error(format_args!(
        "{flag} path overlaps a managed --out artifact"
    ))
}
