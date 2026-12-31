use super::error;
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, parse_canonical_step_dir, periodic_parent_root,
};
use rustymetal::lora::telemetry::{normalize_resolved_path, paths_overlap, same_file_identity};
use rustymetal::lora::{
    CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, NB_LORA_STATE_FILE, OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::{Error, Result};
use std::io::ErrorKind;
use std::path::Path;

const CHECKPOINT_FILES: [&str; 4] = [
    CONFIG_FILE,
    WEIGHTS_FILE,
    TRAINER_STATE_FILE,
    OPTIMIZER_STATE_FILE,
];

pub(super) fn validate(out: &Path, inputs: &[(&str, Option<&Path>)], periodic: bool) -> Result<()> {
    let periodic_dir = out.join(CHECKPOINTS_DIR);
    let mut artifacts = CHECKPOINT_FILES
        .into_iter()
        .chain([EMA_STATE_FILE, NB_LORA_STATE_FILE, EMA_EXPORT_DIR])
        .map(|name| out.join(name))
        .collect::<Vec<_>>();
    artifacts.extend([CONFIG_FILE, WEIGHTS_FILE].map(|name| out.join(EMA_EXPORT_DIR).join(name)));
    if periodic {
        artifacts.push(periodic_dir.join(LATEST_CHECKPOINT_FILE));
        match std::fs::read_dir(&periodic_dir) {
            Ok(entries) => {
                for entry in entries {
                    let entry =
                        entry.map_err(|e| Error::Io(format!("{}: {e}", periodic_dir.display())))?;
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
            Err(e) => return Err(Error::Io(format!("{}: {e}", periodic_dir.display()))),
        }
    }

    for (flag, input) in inputs
        .iter()
        .filter_map(|&(flag, path)| path.map(|path| (flag, path)))
    {
        if flag == "--resume" {
            let resolved = normalize_resolved_path(input)?;
            if same_file_identity(input, out)? {
                continue;
            }
            if periodic
                && let Some(root) = periodic_parent_root(&resolved)
                && same_file_identity(root, out)?
            {
                continue;
            }
        }
        let overlap = || {
            error(format_args!(
                "{flag} path overlaps a managed --out artifact"
            ))
        };
        if same_file_identity(input, out)? {
            return Err(overlap());
        }
        for artifact in &artifacts {
            if paths_overlap(input, artifact)? {
                return Err(overlap());
            }
        }
        if periodic {
            // Resolve ancestors too, so a symlink within a pruned checkpoint is protected even
            // when the target it names lives outside the periodic directory.
            if paths_overlap(input, &periodic_dir)? {
                return Err(overlap());
            }
            for parent in input.ancestors().skip(1) {
                if same_file_identity(parent, &periodic_dir)? {
                    return Err(overlap());
                }
            }
        }
    }
    Ok(())
}
