//! Online VfDPO over two bounded, explicit rollout schedules.

mod bellman;
mod rollout;
pub use bellman::test_support;

pub use crate::lora::checkpoint::{RolloutSchedule, VfdpoRolloutSpec};
pub(super) use bellman::online_update;

use crate::nn::{ArchId, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Error, Result};

pub(super) const UNSUPPORTED: &str = "unsupported vfDPO rollout configuration";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfdpoStepMetrics {
    pub kl_t1_t2_est: f32,
    pub p99_abs_logp_drift: f32,
    pub n: usize,
    pub temperature: f32,
    pub schedule: RolloutSchedule,
}

pub(super) fn invalid_rollout() -> Error {
    Error::InvalidArgument("dpo-train: non-finite or empty vfDPO rollout".into())
}

pub(crate) fn check_base_model(model: &LlamaModel, spec: &VfdpoRolloutSpec) -> Result<usize> {
    let supported = model.arch_id() == ArchId::Standard
        && !model.arch_caps().ffn.has_moe
        && model.config.sliding_window.is_none()
        && matches!(model.config.rope_scaling, reference::rope::Scaling::None)
        && model.config.layer_attn.is_none()
        && model.config.attn_temp_scale.is_none()
        && !model.f32_residual
        && !model.embed.is_host_offloaded()
        && model.media.is_none()
        && model.steer.is_none()
        && model.uses_exact_training_kernels()
        && (spec.schedule == RolloutSchedule::Exact
            || (cfg!(target_os = "macos") && model.device == Device::Gpu))
        && spec
            .stop_ids
            .iter()
            .all(|&id| (id as usize) < model.config.vocab_size);
    model
        .max_position_embeddings
        .filter(|&n| supported && n > 0)
        .ok_or_else(|| Error::InvalidArgument(format!("dpo-train: {UNSUPPORTED}")))
}

pub(super) fn check_model(model: &LlamaModel, spec: &VfdpoRolloutSpec) -> Result<usize> {
    let context = check_base_model(model, spec)?;
    if !model.adapter.as_ref().is_some_and(plain_adapter) {
        return Err(Error::InvalidArgument(format!("dpo-train: {UNSUPPORTED}")));
    }
    Ok(context)
}

pub(crate) fn plain_adapter(ad: &crate::lora::LoraAdapter) -> bool {
    !ad.is_ia3()
        && !ad.config.use_dora
        && !ad.config.dora_skip_normed
        && !ad.has_moe_experts()
        && ad.config.modules_to_save.is_empty()
        && !ad.has_trainable_lm_head()
}

pub fn resolve_vfdpo_stop_ids(
    tokenizer: &Tokenizer,
    eos_ids: impl IntoIterator<Item = u32>,
    turn_close: Option<&str>,
    vocab: usize,
) -> Vec<u32> {
    let tokenizer_eos = tokenizer
        .chat_meta()
        .eos_token
        .as_deref()
        .and_then(|t| tokenizer.token_to_id(t));
    let mut ids: Vec<_> = eos_ids
        .into_iter()
        .chain(tokenizer_eos)
        .chain(turn_close.and_then(|t| tokenizer.token_to_id(t)))
        .filter(|&id| (id as usize) < vocab)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

pub(super) fn exact_logits(model: &LlamaModel, prefix: &[u32]) -> Result<Array> {
    crate::lora::exact_head_row(model, &prefix_hidden_row(model, prefix)?)
}

pub(super) fn prefix_hidden_row(model: &LlamaModel, prefix: &[u32]) -> Result<Array> {
    let last = prefix.len().checked_sub(1).ok_or_else(invalid_rollout)?;
    let hidden = model
        .hidden_states(prefix)?
        .try_reshape(&[prefix.len(), model.config.hidden_size])?;
    hidden.try_slice(0, last, prefix.len())
}
