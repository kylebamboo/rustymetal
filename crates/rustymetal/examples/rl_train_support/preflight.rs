use super::args::Args;
use super::error;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::resolve_vfdpo_stop_ids;
use rustymetal::dpo::rl::prime::{PrimeError, PrmInput};
use rustymetal::dpo::rl::{RlConfig, RlPrompt, parse_rl_prompts, rl_dataset_sha256};
use rustymetal::gguf::{Gguf, parse_header_from_file};
use rustymetal::lora::checkpoint::{
    ERR_RL_OBJECTIVE_MISMATCH, TrainerState, read_vfdpo_adapter_config,
};
use rustymetal::lora::train_probe::rollout_header;
use rustymetal::lora::{
    EmaMemoryFootprint, LoraConfig, estimate_ema_footprint_from_headers_with_plan,
    parse_layers_spec,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::preflight::{self, Need};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, Result};
use std::path::Path;

pub(super) struct Data {
    pub tokenizer: Tokenizer,
    pub delimiters: ChatDelimiters,
    pub prompts: Vec<RlPrompt>,
    pub digest: String,
    pub raw: bool,
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn unsupported() -> Error {
    error("unsupported GS-CISPO training configuration")
}

pub(super) fn inspect_header(
    args: &Args,
    model: &Path,
) -> Result<(rollout_header::RolloutHeader, Option<Vec<usize>>)> {
    let header = rollout_header::inspect(model, unsupported, rustymetal::wsp::read_bounded_file)?;
    let layers = args
        .value("--layers")
        .map(|layers| parse_layers_spec(layers, header.memory.layers.len()))
        .transpose()?;
    Ok((header, layers))
}

pub(super) fn admit(
    args: &Args,
    model: &Path,
    config: &mut RlConfig,
    lora: &mut LoraConfig,
    state: Option<&TrainerState>,
    device: Device,
    prm: Option<&PrmInput>,
) -> Result<Data> {
    let (header, layers) = inspect_header(args, model)?;
    lora.layers_to_transform = layers;
    let tokenizer = if is_gguf(model) {
        Tokenizer::from_gguf_header(&parse_header_from_file(model)?)?
    } else {
        Tokenizer::from_file(model.join("tokenizer.json"))?
    };
    let raw = args.flag("--raw") || state.is_some_and(|state| state.raw_mode);
    let delimiters = if raw {
        ChatDelimiters::raw()
    } else {
        ChatDelimiters::detect(&tokenizer)?
    };
    let turn_close = (!delimiters.turn_close.is_empty()).then_some(delimiters.turn_close);
    config.stop_ids = resolve_vfdpo_stop_ids(
        &tokenizer,
        header.eos.iter().copied(),
        turn_close,
        header.vocab,
    );
    let path = args.require_path("--data")?;
    let text =
        std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let prompts = parse_rl_prompts(&text, &tokenizer, delimiters, config, header.context)?;
    let digest = rl_dataset_sha256(&prompts, delimiters);
    if let Some(state) = state {
        if state.dataset_sha256 != digest || state.dataset_len != prompts.len() {
            return Err(error("dataset_sha256 mismatch"));
        }
        if state.raw_mode != raw
            || state
                .rl_objective
                .as_ref()
                .is_none_or(|objective| objective.config() != config)
        {
            return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
        }
    }
    let mut policy_rank = lora.max_rank();
    if let Some(state) = state {
        policy_rank = state
            .params
            .iter()
            .filter(|param| param.name.ends_with(".lora_A.weight"))
            .filter_map(|param| param.shape.first().copied())
            .max()
            .unwrap_or(policy_rank);
    }
    if let Some(adapter) = args.path("--resume").or(args.path("--init-adapter")) {
        let manifest_only = args.flag("--preflight-only")
            && state.is_some()
            && !adapter.join(rustymetal::lora::CONFIG_FILE).exists();
        if !manifest_only {
            let adapter_config = read_vfdpo_adapter_config(adapter).map_err(|_| unsupported())?;
            policy_rank = adapter_config.max_rank();
        }
    }
    preflight(
        args,
        model,
        &header,
        &prompts,
        config,
        lora,
        state,
        device,
        prm,
        policy_rank,
    )?;
    Ok(Data {
        tokenizer,
        delimiters,
        prompts,
        digest,
        raw,
    })
}

#[allow(clippy::too_many_arguments)]
fn preflight(
    args: &Args,
    path: &Path,
    header: &rollout_header::RolloutHeader,
    prompts: &[RlPrompt],
    config: &RlConfig,
    lora: &LoraConfig,
    state: Option<&TrainerState>,
    device: Device,
    prm: Option<&PrmInput>,
    policy_rank: usize,
) -> Result<()> {
    let footprint = if let Some(state) = state {
        EmaMemoryFootprint::from_manifest(&state.params, false)
    } else {
        estimate_ema_footprint_from_headers_with_plan(
            path,
            None,
            args.path("--init-adapter"),
            lora,
            args.value("--layers"),
            false,
            None,
            args.flag("--targets"),
            false,
        )?
    };
    let longest = prompts
        .iter()
        .map(|p| p.tokens.len())
        .max()
        .ok_or_else(unsupported)?;
    let trainable = footprint.total_elements;
    let online = rollout_header::online_bytes(
        config.schedule,
        config.rollout_max_tokens,
        &header.memory,
        &TrainingCheckpointSchedule::Interval(0),
        longest,
        trainable,
        unsupported,
    )?;
    let g = u64::from(config.group_size);
    let h = u64::from(config.rollout_max_tokens);
    let cohort_bytes = g.saturating_mul((longest as u64).saturating_mul(4).saturating_add(h * 48));
    let mut need = Need {
        base_weight_bytes: preflight::estimate_weight_bytes(path)?
            .saturating_mul(preflight::weight_multiplier()),
        trainable_state_bytes: trainable.saturating_mul(36),
        activation_bytes: online.saturating_add(cohort_bytes).saturating_add(32 << 20),
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    let facts = if device == Device::Cpu && prm.is_none() {
        preflight::probe_cpu()
    } else {
        preflight::probe()
    };
    if let Some(prm) = prm {
        let width = longest
            .checked_add(config.rollout_max_tokens as usize - 1)
            .ok_or(PrimeError::Memory)?;
        let budget = prm.inspect(
            header,
            width,
            config.rollout_max_tokens as usize,
            policy_rank,
        )?;
        let training_peak = need.activation_bytes;
        need.trainable_state_bytes = need
            .trainable_state_bytes
            .checked_add(budget.resident_bytes)
            .ok_or(PrimeError::Memory)?;
        if let Some(bytes) = budget.sequential_bytes {
            need.activation_bytes = training_peak.max(bytes);
        }
        let verdict = budget.check_startup(&need, &facts, args.flag("--skip-preflight"));
        if args.flag("--preflight-only") || verdict.is_err() {
            let estimate = |score_bytes: Option<u64>| {
                score_bytes.map(|bytes| {
                    Need {
                        activation_bytes: training_peak.max(bytes),
                        ..need.clone()
                    }
                    .total()
                })
            };
            let sequential = estimate(budget.sequential_bytes);
            let batch = estimate(budget.batch_bytes);
            let display = |bytes: Option<u64>| {
                bytes.map_or_else(|| "unavailable".to_owned(), |n| n.to_string())
            };
            let host = |total: Option<u64>| total.map(|n| n.saturating_add(budget.staging_bytes));
            println!(
                "PRIME sequential_bytes={} requested_batch_bytes={} sequential_host_bytes={} requested_batch_host_bytes={} prm_resident_bytes={} prm_host_staging_bytes={}",
                display(sequential),
                display(batch),
                display(host(sequential)),
                display(host(batch)),
                budget.resident_bytes,
                budget.staging_bytes,
            );
        }
        verdict?;
    }
    preflight::run_with_facts(
        &need,
        &facts,
        args.flag("--skip-preflight"),
        args.flag("--preflight-only"),
    )
}

pub(super) fn load_model(path: &Path, device: Device) -> Result<LlamaModel> {
    if is_gguf(path) {
        return Gguf::open(path, device)?.load_model();
    }
    LlamaModel::load(path, device)
}
