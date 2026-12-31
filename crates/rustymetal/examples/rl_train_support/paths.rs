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
use std::path::{Component, Path, PathBuf};

const MAX_SYMLINK_HOPS: usize = 40;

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
        if let Some(dir) = &self.periodic_dir
            && paths_overlap(input, dir)?
        {
            return Err(overlap(flag));
        }
        self.validate_path_entries(flag, input)
    }

    fn validate_path_entries(&self, flag: &str, input: &Path) -> Result<()> {
        let mut pending = if input.is_absolute() {
            input.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| Error::Io(format!("current_dir: {e}")))?
                .join(input)
        };
        // Check the entry that would be replaced or pruned before following its target.
        'resolve: for hops in 0..=MAX_SYMLINK_HOPS {
            let mut built = PathBuf::new();
            let mut components = pending.components();
            while let Some(component) = components.next() {
                match component {
                    Component::CurDir => continue,
                    Component::ParentDir => {
                        built.pop();
                        continue;
                    }
                    Component::Prefix(_) | Component::RootDir => {
                        built.push(component.as_os_str());
                        continue;
                    }
                    Component::Normal(name) => built.push(name),
                }
                if let Some(dir) = &self.periodic_dir
                    && same_file_identity(&built, dir)?
                {
                    return Err(overlap(flag));
                }
                for artifact in &self.artifacts {
                    if same_entry(&built, artifact)? || same_file_identity(&built, artifact)? {
                        return Err(overlap(flag));
                    }
                }
                let metadata = match std::fs::symlink_metadata(&built) {
                    Ok(metadata) => metadata,
                    Err(e) if e.kind() == ErrorKind::NotFound => continue,
                    Err(e) => return Err(Error::Io(format!("{}: {e}", built.display()))),
                };
                if metadata.is_symlink() {
                    if hops == MAX_SYMLINK_HOPS {
                        break 'resolve;
                    }
                    let target = std::fs::read_link(&built)
                        .map_err(|e| Error::Io(format!("{}: {e}", built.display())))?;
                    built.pop();
                    built.push(target);
                    built.extend(components);
                    pending = built;
                    continue 'resolve;
                }
            }
            return Ok(());
        }
        Err(error(format_args!(
            "{flag} path exceeds {MAX_SYMLINK_HOPS} symlink hops"
        )))
    }
}

fn same_entry(a: &Path, b: &Path) -> Result<bool> {
    if a.file_name() == b.file_name()
        && let (Some(a), Some(b)) = (a.parent(), b.parent())
    {
        return same_file_identity(a, b);
    }
    Ok(false)
}

fn overlap(flag: &str) -> Error {
    error(format_args!(
        "{flag} path overlaps a managed --out artifact"
    ))
}
