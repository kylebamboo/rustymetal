//! VfDPO header-only admission and online memory billing.

use super::data::{PreferenceData, widths};
use super::objective_args::cli_error;
use super::rollout_args::{UNSUPPORTED, mismatch};
use rustymetal::dpo::{RolloutSchedule, VfdpoRolloutSpec};
use rustymetal::json::{self, Json};
use rustymetal::kvcache::{KvCacheConfig, KvDims, KvUse};
use rustymetal::lora::checkpoint::TrainerState;
use rustymetal::lora::train_probe::detached_base_weight_bytes;
use rustymetal::lora::train_probe::headers::{
    gguf_train_head_vocab, inspect_hf_train_head_vocab, inspect_train_header,
};
use rustymetal::lora::train_probe::optimizer_cli::Selection;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, LoraConfig, ScheduleTrainShape, TrainingMemorySpec,
    estimate_ema_footprint_from_headers_with_plan, estimate_exact_activations_and_logits,
    estimate_vfdpo_online_bytes,
};
use rustymetal::nn::{Config, LlamaModel, TrainingCheckpointSchedule};
use rustymetal::preflight::{self, Facts, Need};
use rustymetal::{AttnImpl, Device, Dtype, Result};
use std::path::Path;

pub(super) struct RolloutHeader {
    pub context: usize,
    pub vocab: usize,
    pub eos: Vec<u32>,
    memory: TrainingMemorySpec,
}

fn unsupported() -> rustymetal::Error {
    cli_error(UNSUPPORTED)
}

pub(super) fn inspect(path: &Path) -> Result<RolloutHeader> {
    let topo = inspect_train_header(path, false)?;
    if !matches!(topo.model_arch.as_str(), "llama" | "qwen2" | "qwen3") {
        return Err(unsupported());
    }
    let mut memory = topo
        .memory_spec
        .filter(|m| {
            !m.layers.is_empty()
                && m.layers.iter().all(|l| {
                    !l.is_swa
                        && l.dense_intermediate > 0
                        && l.moe_intermediate == 0
                        && l.moe_top_k == 0
                })
        })
        .ok_or_else(unsupported)?;
    let (context, vocab, eos) = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let header = rustymetal::gguf::parse_header_from_file(path)?;
        let arch = &topo.model_arch;
        let rope = header
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(rustymetal::gguf::Value::as_str);
        let factor = header
            .get(&format!("{arch}.rope.scale_linear"))
            .and_then(rustymetal::gguf::Value::as_f64);
        if !matches!(rope, None | Some("none"))
            || factor.is_some_and(|f| f != 1.0)
            || header
                .tensors
                .iter()
                .any(|t| t.name.ends_with("rope_freqs.weight"))
        {
            return Err(unsupported());
        }
        let eos = header
            .get_usize("tokenizer.ggml.eos_token_id")?
            .and_then(|id| u32::try_from(id).ok());
        (
            header.get_usize(&format!("{arch}.context_length"))?,
            gguf_train_head_vocab(&header)?,
            eos.into_iter().collect(),
        )
    } else {
        let config_path = path.join("config.json");
        let bytes = rustymetal::wsp::read_bounded_file(&config_path, 16 << 20)?;
        let root = json::parse_bytes(&bytes)?;
        let inner = root.get("text_config").unwrap_or(&root);
        if root.get("vision_config").is_some()
            || root.get("audio_config").is_some()
            || inner.get("rope_scaling").is_some_and(|v| {
                !matches!(v, Json::Null)
                    && !matches!(
                        v.get("rope_type")
                            .or_else(|| v.get("type"))
                            .and_then(Json::as_str),
                        Some("default")
                    )
            })
        {
            return Err(unsupported());
        }
        let config = Config::from_json(inner)?;
        if !matches!(config.rope_scaling, rustymetal::rope::Scaling::None)
            || config.moe.is_some()
            || config.sliding_window.is_some()
        {
            return Err(unsupported());
        }
        let eos = inner
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"));
        let ids = eos
            .into_iter()
            .flat_map(|v| v.as_array().unwrap_or(std::slice::from_ref(v)))
            .filter_map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect();
        let context = inner
            .get("max_position_embeddings")
            .and_then(Json::as_u64)
            .and_then(|n| usize::try_from(n).ok());
        (context, inspect_hf_train_head_vocab(path)?, ids)
    };
    let context = context.filter(|&n| n > 0).ok_or_else(unsupported)?;
    memory.vocab_size = vocab;
    Ok(RolloutHeader {
        context,
        vocab,
        eos,
        memory,
    })
}

pub(super) fn resolve_fast_identity(
    spec: &mut VfdpoRolloutSpec,
    device: Device,
    resume: bool,
) -> Result<()> {
    if spec.schedule == RolloutSchedule::Exact {
        return Ok(());
    }
    let id = VfdpoRolloutSpec::current_fast_schedule_id(device)
        .ok_or_else(|| if resume { mismatch() } else { unsupported() })?;
    if resume && spec.fast_schedule_id.as_deref() != Some(&id) {
        return Err(mismatch());
    }
    spec.fast_schedule_id = Some(id);
    Ok(())
}

pub(super) fn finish_rollout_admission(
    spec: &mut VfdpoRolloutSpec,
    header: &RolloutHeader,
    data: &PreferenceData,
    resume: bool,
) -> Result<usize> {
    let stop_ids = data.stop_ids.as_ref().ok_or_else(unsupported)?;
    if resume && *stop_ids != spec.stop_ids {
        return Err(mismatch());
    }
    spec.stop_ids.clone_from(stop_ids);
    let mut max_prompt = 0;
    for (i, pair) in data.pairs.iter().enumerate() {
        if pair.prompt_len.saturating_add(spec.max_tokens as usize) > header.context {
            return Err(cli_error(format!(
                "--rollout-max-tokens exceeds model context with prompt at pair {}",
                i + 1
            )));
        }
        max_prompt = max_prompt.max(pair.prompt_len);
    }
    Ok(max_prompt)
}

pub(super) fn online_bytes(
    spec: &VfdpoRolloutSpec,
    memory: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    prompt: usize,
    trainable: u64,
) -> Result<u64> {
    let prefix = prompt.saturating_add(spec.max_tokens as usize);
    let fast_bytes = if spec.schedule == RolloutSchedule::Fast {
        let layer = memory.layers.first().ok_or_else(unsupported)?;
        let dims = KvDims {
            layers: memory.layers.len(),
            heads: layer.num_heads,
            kv_heads: layer.num_kv_heads,
            head_dim: layer.head_dim,
            dt: if memory.activation_dtype_bytes == 4 {
                Dtype::F32
            } else {
                Dtype::BF16
            },
            device: Device::Gpu,
            attn: AttnImpl::Flash,
        };
        rustymetal::kvcache::estimate(
            &dims,
            prompt,
            prefix,
            &KvCacheConfig::default(),
            KvUse::PromptThenDecode,
        )
        .peak_bytes
    } else {
        0
    };
    Ok(estimate_vfdpo_online_bytes(
        memory,
        schedule,
        prefix,
        trainable,
        fast_bytes as u64,
    ))
}

pub(super) fn add_loaded_online_budget(
    need: &mut Need,
    model: &LlamaModel,
    rollout: &VfdpoRolloutSpec,
    prompt: usize,
) -> Result<()> {
    let adapter = model.adapter.as_ref().ok_or_else(unsupported)?;
    let fp = EmaMemoryFootprint::from_adapter(adapter, false);
    let memory = TrainingMemorySpec::from_model(model)?;
    let budget = online_bytes(
        rollout,
        &memory,
        &model.training_checkpoint_schedule(),
        prompt,
        fp.total_elements,
    )?;
    need.activation_bytes = need.activation_bytes.max(budget);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn report_detached(
    path: &Path,
    header: &RolloutHeader,
    data: &PreferenceData,
    rollout: &VfdpoRolloutSpec,
    prompt: usize,
    state: Option<&TrainerState>,
    adapter: Option<&Path>,
    cfg: &LoraConfig,
    layers: Option<&str>,
    targets: Option<&str>,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    ema_enabled: bool,
    optimizer: &Selection,
    device: Device,
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    let fp = if let Some((_, fp)) = optimizer.memory {
        fp
    } else if let Some(state) = state {
        EmaMemoryFootprint::from_manifest(&state.params, false)
    } else {
        let mut cfg = cfg.clone();
        if let Some(targets) = targets {
            cfg.target_modules = LoraConfig::parse_targets(targets)?;
        }
        estimate_ema_footprint_from_headers_with_plan(
            path,
            None,
            adapter,
            &cfg,
            layers,
            false,
            None,
            targets.is_some(),
            false,
        )?
    };
    let trainable = fp.total_elements;
    let (chosen, rejected) = widths(&data.pairs);
    let (activation, logits) = estimate_exact_activations_and_logits(
        &header.memory,
        schedule,
        ScheduleTrainShape {
            seq_len: chosen.max(rejected),
            batch,
            dpo: DpoMemoryMode::Sequential {
                chosen_seq_len: chosen,
                rejected_seq_len: rejected,
                retained_grad_bytes: trainable.saturating_mul(4),
                needs_online_ref: false,
            },
        },
    );
    let online = online_bytes(rollout, &header.memory, schedule, prompt, trainable)?;
    let offline = activation.saturating_add(logits);
    eprintln!(
        "vfDPO preflight {offline} offline bytes, {online} online bytes ({})",
        rollout.schedule.as_str()
    );
    let ema_persistent = if ema_enabled {
        fp.persistent_shadow_bytes
    } else {
        0
    };
    let ema_scratch = if ema_enabled {
        fp.peak_scratch_bytes
    } else {
        0
    };
    let base_override = optimizer.planned_base_weight_bytes();
    let base_weight_bytes = if schedule.is_sac() || base_override.is_some() {
        detached_base_weight_bytes(path, device, base_override, schedule.is_sac(), Some(facts))?
    } else {
        preflight::estimate_weight_bytes(path)?.saturating_mul(preflight::weight_multiplier())
    };
    let optimizer_and_grad_bytes = optimizer.memory.map_or(trainable.saturating_mul(20), |(r, _)| {
        r.master_and_optim_bytes()
            .saturating_add(trainable.saturating_mul(8))
            .saturating_add(r.staging_and_workspace_bytes)
            .saturating_add(r.allocation_padding_bytes(ema_enabled))
    });
    let need = Need {
        base_weight_bytes,
        trainable_state_bytes: optimizer_and_grad_bytes.saturating_add(ema_persistent),
        activation_bytes: offline.max(online).max(ema_scratch),
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    preflight::run_with_facts(&need, facts, skip_preflight, true)
}
