//! Fail-closed routed-expert-only target and packed subset validation.

use super::{LoraAdapter, LoraConfig, LoraLayer, Module, Targets};
use crate::nn::{Config, LlamaModel};
use crate::{Array, Error, ExecMode, Result};

fn is_routed_target(path: &str, num_experts: usize) -> bool {
    let path = super::config::canonical_path(path.strip_prefix('^').unwrap_or(path));
    let Some((prefix, "gate_proj" | "up_proj" | "down_proj")) = path.rsplit_once('.') else {
        return false;
    };
    prefix == "switch_mlp" || prefix.ends_with(".switch_mlp") || prefix.rsplit_once('.')
        .is_some_and(|(parent, index)| {
            (parent == "mlp.experts" || parent.ends_with(".mlp.experts"))
                && super::io::parse_uint(index).is_some_and(|i| i < num_experts)
        })
}

pub(in crate::lora) fn check_training_mode(model: &LlamaModel, cfg: &LoraConfig) -> Result<()> {
    if cfg.routed_experts.is_some() && model.qwen4.is_some() && model.exec_mode != ExecMode::Exact {
        return Err(Error::InvalidArgument("lora-train: Qwen4 --targets routed-experts requires ExecMode::Exact".into()));
    }
    Ok(())
}

pub(super) fn validate_and_mask(model: &LlamaModel, cfg: &LoraConfig) -> Result<Option<Array>> {
    let Some(selected) = &cfg.routed_experts else { return Ok(None); };
    if !cfg.modules_to_save.is_empty() {
        return Err(Error::InvalidArgument(
            "lora-train: --targets routed-experts forbids --train-norms, --train-lm-head, and --modules-to-save".into(),
        ));
    }
    let c = model.adapter_config();
    let moe = c.moe.as_ref().filter(|_| model.gemma4.is_none()).ok_or_else(no_experts)?;
    if cfg.use_dora || !matches!(&cfg.target_modules, Targets::Modules(paths)
        if !paths.is_empty() && paths.iter().all(|p| is_routed_target(p, moe.num_experts)))
    {
        return Err(Error::InvalidArgument(
            "lora-train: --targets routed-experts cannot combine with other targets or trunk modules (adapter config)".into(),
        ));
    }
    if selected.is_empty() {
        return Ok(None);
    }
    let mut bits = vec![0u32; moe.num_experts];
    for &e in selected {
        let bit = bits.get_mut(e).ok_or_else(|| Error::InvalidArgument(format!("expert index {e} out of range for {} experts", moe.num_experts)))?;
        if *bit == 1 {
            return Err(Error::InvalidArgument(format!("duplicate expert index {e}")));
        }
        *bit = 1;
    }
    Ok(Some(Array::from_indices(&bits, &[bits.len(), 1, 1], model.device)?))
}

fn no_experts() -> Error {
    Error::Unsupported("lora-train: --targets routed-experts requires a MoE model with adaptable routed experts".into())
}

pub(super) fn check_slots(
    c: &Config, cfg: &LoraConfig, layers: &[[Option<LoraLayer>; Module::COUNT]], saved_empty: bool,
) -> Result<()> {
    if cfg.routed_experts.is_none() {
        return Ok(());
    }
    if !layers.iter().flatten().any(Option::is_some) {
        return Err(no_experts());
    }
    if !saved_empty || layers.iter().enumerate().any(|(i, slots)| {
        Module::ALL.into_iter().any(|m| slots[m.index()].is_some() && !m.is_moe_expert(c, i))
    }) {
        return Err(Error::InvalidArgument(
            "lora-train: --targets routed-experts cannot combine with other targets or trunk modules (adapter slots)".into(),
        ));
    }
    Ok(())
}

pub(super) fn mask_array(mask: Option<&Array>, value: &Array) -> Result<Array> {
    match mask {
        Some(mask) => Array::try_where(mask, value, &Array::scalar(0.0, value.device())?.try_astype(value.dtype())?),
        None => Ok(value.clone()),
    }
}

pub(super) fn check_unselected_zero(ad: &LoraAdapter) -> Result<()> {
    let Some(selected) = ad.config.routed_experts.as_ref().filter(|v| !v.is_empty()) else {
        return Ok(());
    };
    for param in ad.params() {
        let experts = param.shape()[0];
        let stride = param.size() / experts;
        let bits = param.to_bits()?;
        for (e, slice) in bits.chunks_exact(stride).enumerate() {
            if !selected.contains(&e) && slice.iter().any(|&b| b != 0) {
                return Err(Error::Internal(format!("lora: unselected expert {e} has non-zero adapter delta; refusing merge")));
            }
        }
    }
    Ok(())
}
