//! Shared optimizer parsing and pre-mapping admission for the two adapter training commands.

use crate::lora::checkpoint::{ERR_LORA_PREFERENCE_RESUME, peek_trainer_state_for_cli};
use crate::lora::riemannion_elig::{PlannedGguf, inspect_riemannion_init};
use crate::lora::{EmaMemoryFootprint, RiemannionMemory};
use crate::optim::{
    OptimizerKind, RIEMANNION_DECAY, RIEMANNION_FULL_RANK, RIEMANNION_NONFINITE,
    RIEMANNION_RETRACTION,
};
use crate::{Device, Error, Result};
use std::path::Path;

pub struct Selection {
    pub kind: OptimizerKind,
    pub memory: Option<(RiemannionMemory, EmaMemoryFootprint)>,
    pub gguf: Option<PlannedGguf>,
}

impl Selection {
    pub fn planned_base_weight_bytes(&self) -> Option<u64> {
        self.gguf.as_ref().map(|(plan, placement)| {
            crate::preflight::planned_gguf_training_weight_bytes(plan, placement)
        })
    }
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
    device: Device,
    gguf_plan: impl FnOnce(&Path, Device) -> Result<Option<PlannedGguf>>,
    ia3: bool,
    dora: bool,
    saved: bool,
) -> Result<Selection> {
    let state = resume
        .map(|dir| peek_trainer_state_for_cli(cmd, Path::new(dir), true, true))
        .transpose()?;
    if cmd == "lora-train" && state.as_ref().is_some_and(|s| s.preference_objective.is_some()) {
        return Err(Error::InvalidArgument(ERR_LORA_PREFERENCE_RESUME.into()));
    }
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
    let (memory, gguf) = if kind == OptimizerKind::Riemannion {
        let dir = resume.or(init).ok_or_else(|| {
            Error::InvalidArgument(
                "--optimizer riemannion requires --init-adapter or --resume".into(),
            )
        })?;
        let (footprint, ema, gguf) = inspect_riemannion_init(
            model,
            Path::new(dir),
            resume.is_some(),
            device,
            gguf_plan,
            ratio.unwrap_or(1.0),
            clamp,
            ia3,
            dora,
            saved,
        )?;
        (Some((footprint, ema)), gguf)
    } else {
        (None, None)
    };
    Ok(Selection { kind, memory, gguf })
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
        _ => None,
    }
}
