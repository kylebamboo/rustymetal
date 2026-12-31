//! Shared optimizer parsing and pre-mapping admission for the two adapter training commands.

use crate::lora::checkpoint::peek_trainer_state_for_cli;
use crate::lora::riemannion_elig::inspect_riemannion_init;
use crate::lora::{EmaMemoryFootprint, RiemannionMemory};
use crate::optim::{
    OptimizerKind, RIEMANNION_DECAY, RIEMANNION_FULL_RANK, RIEMANNION_NONFINITE,
    RIEMANNION_RETRACTION,
};
use crate::{Error, Result};
use std::path::Path;

#[derive(Clone, Copy)]
pub struct Selection {
    pub kind: OptimizerKind,
    pub memory: Option<(RiemannionMemory, EmaMemoryFootprint)>,
}

pub fn parse(value: Option<String>) -> Result<OptimizerKind> {
    value.as_deref().unwrap_or("").parse()
}

#[allow(clippy::too_many_arguments)]
pub fn select(
    cmd: &str,
    explicit: Option<OptimizerKind>,
    model: &Path,
    resume: Option<&str>,
    init: Option<&str>,
    ratio: Option<f32>,
    clamp: bool,
    offload: bool,
    ia3: bool,
    dora: bool,
    saved: bool,
) -> Result<Selection> {
    let state = resume
        .map(|dir| peek_trainer_state_for_cli(cmd, Path::new(dir), true, true))
        .transpose()?;
    let saved_kind = state
        .as_ref()
        .map(|s| s.optimizer_kind.parse())
        .transpose()?;
    if let (Some(cli), Some(saved)) = (explicit, saved_kind)
        && cli != saved
    {
        return Err(Error::InvalidArgument(format!(
            "--optimizer {} does not match checkpoint optimizer_kind {}",
            cli.as_str(),
            saved.as_str(),
        )));
    }
    let kind = explicit.or(saved_kind).unwrap_or_default();
    let memory = if kind == OptimizerKind::Riemannion {
        let dir = resume.or(init).ok_or_else(|| {
            Error::InvalidArgument(
                "--optimizer riemannion requires --init-adapter or --resume".into(),
            )
        })?;
        let (footprint, ema) = inspect_riemannion_init(
            model,
            Path::new(dir),
            ratio.unwrap_or(1.0),
            clamp,
            offload,
            ia3,
            dora,
            saved,
        )?;
        Some((footprint, ema))
    } else {
        None
    };
    Ok(Selection { kind, memory })
}

pub fn exit_message(error: &Error) -> Option<&str> {
    match error {
        Error::InvalidArgument(s) if s.starts_with("--optimizer") || s == RIEMANNION_FULL_RANK => {
            Some(s)
        }
        Error::Internal(s)
            if matches!(
                s.as_str(),
                RIEMANNION_NONFINITE | RIEMANNION_DECAY | RIEMANNION_RETRACTION
            ) =>
        {
            Some(s)
        }
        // A known tag flip is an optimizer refusal; other corrupt manifests retain the
        // checkpoint reader's format error boundary.
        Error::Format(s)
            if s.starts_with("trainer_state.json: checkpoint_id mismatch")
                && s.contains("<declared optimizer_kind ") =>
        {
            Some(s)
        }
        _ => None,
    }
}
