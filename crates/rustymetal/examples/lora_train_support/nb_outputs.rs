//! Compare writer destinations to the bank identity captured at open.

use super::{Args, nb_args::cli};
use kernels::metal::sys::fs::{FileId, path_file_id};
use rustymetal::finetune::export::{check_checkpoint_export_paths, is_checkpoint_export_filename};
use rustymetal::lora::checkpoint::{CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE};
use rustymetal::lora::telemetry::paths_overlap;
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, NB_LORA_STATE_FILE, OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::{Error, Result};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const CHECKPOINT_FILES: &[&str] = &[
    CONFIG_FILE,
    WEIGHTS_FILE,
    OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE,
    EMA_STATE_FILE,
    NB_LORA_STATE_FILE,
    super::loop_guard::LOOP_DEPTH_REF_FILE,
    super::loop_guard::LOOP_DEPTH_HISTORY_FILE,
    super::loop_guard::LOOP_DEPTH_ABORT_FILE,
];

pub(super) struct BankOutputs {
    bank: PathBuf,
    id: FileId,
    out: Option<PathBuf>,
    merged: Option<PathBuf>,
    profiles: Option<PathBuf>,
    direct: Vec<PathBuf>,
}

impl BankOutputs {
    pub(super) fn new(args: &Args, bank: &Path, id: Option<FileId>) -> Result<Self> {
        let guard = Self {
            bank: bank.to_owned(),
            id: id.ok_or_else(alias)?,
            out: (!args.out.is_empty()).then(|| PathBuf::from(&args.out)),
            merged: args.save_merged.as_ref().map(PathBuf::from),
            profiles: if args.resume.is_none()
                && args.train_plan_cli.checkpoint_layers.is_none()
                && args.train_plan_cli.probe_enabled()
            {
                rustymetal::lora::train_probe::default_train_profile_dir()
            } else {
                None
            },
            direct: [
                args.telemetry_cfg.telemetry_jsonl.clone(),
                args.telemetry_cfg.trace_kernels.clone(),
                args.loop_depth_cfg.eval_jsonl.as_ref().map(PathBuf::from),
                args.yield_cfg.yield_on_file.clone(),
            ]
            .into_iter()
            .flatten()
            .collect(),
        };
        guard.check()?;
        Ok(guard)
    }

    pub(super) fn check(&self) -> Result<()> {
        if path_file_id(&self.bank).ok() != Some(self.id) {
            return Err(cli(
                "invalid --null-basis bank: file was replaced after open",
            ));
        }
        for path in self
            .out
            .iter()
            .chain(self.merged.iter())
            .chain(&self.direct)
        {
            if paths_overlap(&self.bank, path).unwrap_or(true) {
                return Err(alias());
            }
            self.check_file(path)?;
        }
        if let Some(out) = &self.out {
            self.scan(out, Directory::Training)?;
        }
        if let Some(merged) = &self.merged {
            check_checkpoint_export_paths(merged, &|path| self.check_file(path))?;
            self.scan(merged, Directory::Merged)?;
        }
        if let Some(profiles) = &self.profiles {
            self.scan(profiles, Directory::Profiles)?;
        }
        Ok(())
    }

    pub(super) fn check_file(&self, path: &Path) -> Result<()> {
        match path_file_id(path) {
            Ok(id) if id == self.id => Err(alias()),
            Ok(_) => Ok(()),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            Err(_) => Err(alias()),
        }
    }

    fn scan(&self, path: &Path, directory: Directory) -> Result<()> {
        let fixed: &[&str] = match directory {
            Directory::Training | Directory::Step => CHECKPOINT_FILES,
            Directory::Steps => &[LATEST_CHECKPOINT_FILE],
            Directory::Ema => &[CONFIG_FILE, WEIGHTS_FILE],
            Directory::Merged | Directory::Profiles => &[],
        };
        for name in fixed {
            self.check_file(&path.join(name))?;
        }
        if matches!(directory, Directory::Training | Directory::Step) {
            self.scan(&path.join(EMA_EXPORT_DIR), Directory::Ema)?;
            let name = super::loop_guard::LOOP_DEPTH_ABORT_FILE;
            self.check_file(&path.join(format!("{name}.tmp.{}", std::process::id())))?;
        }
        if matches!(directory, Directory::Training) {
            self.scan(&path.join(CHECKPOINTS_DIR), Directory::Steps)?;
        }

        let entries = match std::fs::read_dir(path) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(_) => return Err(alias()),
        };
        for entry in entries {
            let entry = entry.map_err(|_| alias())?;
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let path = entry.path();
            match directory {
                Directory::Steps if name.starts_with("step-") || name.starts_with(".tmp-step-") => {
                    self.scan(&path, Directory::Step)?;
                }
                Directory::Merged if is_checkpoint_export_filename(&name) => {
                    self.check_file(&path)?;
                }
                Directory::Profiles if name.starts_with("train-") && name.ends_with(".json") => {
                    self.check_file(&path)?;
                }
                Directory::Training | Directory::Step | Directory::Steps | Directory::Ema
                    if name.starts_with("loop_depth_abort.json.tmp.")
                        || (name.starts_with(".rmx-ckpt-") && name.ends_with(".partial")) =>
                {
                    self.check_file(&path)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Directory {
    Training,
    Steps,
    Step,
    Ema,
    Merged,
    Profiles,
}

fn alias() -> Error {
    cli("--null-basis bank aliases a training or merged output file")
}
