//! Adapt the loaded decoder to the bounded checkpoint calibration protocol.

use super::runner::{LiveModelEvaluator, compute_roofline_seed};
use super::stats::EnvSnapshot;
use super::{TuneArgs, TuneConfig};
use rustymetal::preflight::Facts;
use rustymetal::preflight::autotune::{
    CheckpointProfileIdentity, UnifiedProfileMode, UnifiedProfileStore,
    compute_checkpoint_fingerprint,
};
pub(super) use rustymetal::serve::profile::unified::LiveCalibrationModel;
#[cfg(test)]
pub(super) use rustymetal::serve::profile::unified::sparse_probe_eligible;
use rustymetal::{Device, Error, ExecMode};
use std::path::Path;

/// Resolve the checkpoint profile before loading model weights. Only a miss or
/// an explicit refresh constructs the live GPU evaluator.
pub(super) fn calibrate_profile(
    cfg: &TuneArgs,
    path: &Path,
    facts: &Facts,
) -> std::result::Result<(), String> {
    let mode = UnifiedProfileMode {
        exec_mode: if cfg.exact { ExecMode::Exact } else { ExecMode::Fast },
        device: if cfg.cpu { Device::Cpu } else { Device::Gpu },
        no_tune_profile: cfg.no_tune_profile,
        recalibrate: cfg.recalibrate,
    };
    let mut document_store = None;
    let resolved = UnifiedProfileStore::resolve(
        mode,
        || {
            let dir = UnifiedProfileStore::default_dir().ok_or_else(|| {
                if cfg!(windows) {
                    Error::Io(
                        "tune: cannot determine profiles path (set XDG_CACHE_HOME, HOME, or LOCALAPPDATA)"
                            .into(),
                    )
                } else {
                    Error::Io("tune: cannot determine profiles path (set XDG_CACHE_HOME or HOME)".into())
                }
            })?;
            let identity = CheckpointProfileIdentity::current(facts);
            let fingerprint = compute_checkpoint_fingerprint(path, &identity)?;
            let store = UnifiedProfileStore::new(dir, fingerprint, identity);
            document_store = Some(store.clone());
            Ok(store)
        },
        || {
            EnvSnapshot::capture()
                .check_acceptable(cfg.allow_battery)
                .map_err(|reason| Error::InvalidArgument(format!("tune: aborted before start: {reason}")))?;
            let seed = compute_roofline_seed(path, facts, cfg.ctx_len, cfg.allow_battery)
                .map_err(Error::InvalidArgument)?;
            let mut initial = TuneConfig::default();
            let evaluator = LiveModelEvaluator::load(
                path,
                cfg.ctx_len,
                cfg.steps,
                cfg.profile,
                seed.watchdog_limits,
                &mut initial,
                cfg.long_ctx,
            )
            .map_err(Error::InvalidArgument)?;
            evaluator.calibrate_checkpoint(mode)?.ok_or_else(|| {
                Error::Unsupported("tune: checkpoint calibration requires Fast GPU execution".into())
            })
        },
    )
    .map_err(calibration_error)?;
    if let Some((profile, summary)) = resolved {
        eprintln!("{}", summary.format(&profile));
        if cfg.as_json && let Some(store) = document_store {
            println!("{}", store.document(&profile).map_err(calibration_error)?.to_json());
        }
    }
    Ok(())
}

pub(super) fn calibration_error(error: Error) -> String {
    match error {
        Error::Io(message) | Error::InvalidArgument(message) | Error::Unsupported(message)
            if message.starts_with("tune: ") =>
        {
            message
        }
        error => format!("tune: {error}"),
    }
}
