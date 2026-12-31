//! Dataset encoding, layer parsing, and routed-expert selection helpers for `lora-train`.

use rustymetal::dpo::chat::{ChatDelimiters, LoraRow, parse_lora_jsonl};
use rustymetal::gguf::{GgufHeaderPlan, GgufLoadOptions};
use rustymetal::lora::train_probe::headers::TrainHeaderTopology;
use rustymetal::lora::train_probe::run_detached_fresh_plan_preflight;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, LoraConfig, ScheduleTrainShape,
    estimate_ema_footprint_from_headers_with_plan, estimate_memory_for_schedule_with_ema,
    parse_layers_spec,
};
#[cfg(test)]
use rustymetal::lora::{TrainShape, estimate_memory_for, estimate_memory_for_schedule};
use rustymetal::nn::{ERR_SAC_UNSUPPORTED_MODEL, LlamaModel, TrainingCheckpointSchedule};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::preflight::Facts;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, Result};
use std::path::Path;

const CREATION_FLAGS: [&str; 20] = [
    "--rank", "--alpha", "--dora", "--dora-skip-normed", "--ia3", "--feedforward-modules",
    "--rslora", "--dropout", "--seed", "--targets", "--experts", "--expert-mask", "--mlp",
    "--linear-attn", "--layers", "--train-norms", "--train-lm-head", "--modules-to-save",
    "--rank-pattern", "--alpha-pattern",
];

const CREATION_FLAGS_LIST: &str = "(--rank, --alpha, --dora, --dora-skip-normed, --ia3, --feedforward-modules, --rslora, --dropout, --seed, --targets, --experts, --expert-mask, --mlp, --linear-attn, --layers, --train-norms, --train-lm-head, --modules-to-save, --rank-pattern, --alpha-pattern)";

pub(crate) fn check_adapter_source_flags(
    resume: bool,
    init_adapter: bool,
    seen_flags: &[String],
) -> Result<()> {
    if resume && init_adapter {
        return Err(Error::InvalidArgument("--resume and --init-adapter are mutually exclusive".into()));
    }
    let has = seen_flags.iter().any(|f| CREATION_FLAGS.contains(&f.as_str()));
    if init_adapter && has {
        return Err(Error::InvalidArgument(format!(
            "--init-adapter loads an existing adapter and cannot be combined with adapter-creation flags {CREATION_FLAGS_LIST}"
        )));
    }
    if resume && has {
        return Err(Error::InvalidArgument(format!(
            "--resume loads an existing adapter and trainer state and cannot be combined with adapter-creation flags {CREATION_FLAGS_LIST}"
        )));
    }
    Ok(())
}

/// Build the post-load Phase B preflight [`Need`](rustymetal::preflight::Need) using the resolved
/// `checkpoint_every` interval (`is_dpo: false`).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for(model, cfg, checkpoint_every, TrainShape { seq_len, batch, is_dpo: false })?;
    Ok(mem_est.to_preflight_need())
}

/// Schedule-aware Phase B preflight [`Need`](rustymetal::preflight::Need) (`is_dpo: false`).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn phase_b_need_for_schedule(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for_schedule(
        model,
        cfg,
        schedule,
        ScheduleTrainShape { seq_len, batch, dpo: DpoMemoryMode::None },
    )?;
    Ok(mem_est.to_preflight_need())
}

pub(super) fn phase_b_need_with_ema(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    seq_len: usize,
    batch: usize,
    ema_footprint: Option<EmaMemoryFootprint>,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for_schedule_with_ema(
        model,
        cfg,
        schedule,
        ScheduleTrainShape { seq_len, batch, dpo: DpoMemoryMode::None },
        ema_footprint,
    )?;
    Ok(mem_est.to_preflight_need())
}

pub(super) fn planned_detached_gguf_weight_bytes(
    plan: Option<&GgufHeaderPlan>,
    device: Device,
    offload: &OffloadOptions,
    force_resident: bool,
) -> Result<Option<u64>> {
    plan.map(|p| {
        let resident = OffloadOptions { mode: OffloadMode::None, ..OffloadOptions::default() };
        let eff = if force_resident { &resident } else { offload };
        let placement = p.placement(device, GgufLoadOptions::default(), eff, None, None)?;
        Ok(rustymetal::preflight::planned_gguf_training_weight_bytes(p, &placement))
    })
    .transpose()
}

pub(super) fn sac_offload_requested(offload: &OffloadOptions) -> bool {
    offload.mode.requires_streaming()
        || offload.offload_embed
        || offload.ple_shard.is_some()
        || offload.engram_shard.is_some()
        || !offload.extra_ple_shards.is_empty()
        || !offload.extra_engram_shards.is_empty()
        || offload.mem_budget_mib.is_some()
        || offload.moe_cache_mib > 0
        || !offload.pin_moe_layers.is_empty()
}

pub(super) fn check_loaded_sac_topology(
    cmd: &str,
    model: &LlamaModel,
    pre_topo: Option<&TrainHeaderTopology>,
    sac_active: bool,
) -> Result<()> {
    if !sac_active {
        return Ok(());
    }
    model.check_sac_supported(Some(cmd))?;
    if let Some(topo) = pre_topo
        && (topo.num_layers != model.config.num_layers
            || topo.hidden_size != model.config.hidden_size)
    {
        return Err(Error::Unsupported(format!("{cmd}: {ERR_SAC_UNSUPPORTED_MODEL}")));
    }
    Ok(())
}

pub(super) fn load_training_model(
    path: &Path,
    device: Device,
    optimizer: &rustymetal::lora::train_probe::optimizer_cli::Selection,
    offload: &OffloadOptions,
) -> Result<(Tokenizer, LlamaModel)> {
    use rustymetal::gguf::Gguf;
    if let Some((plan, placement)) = &optimizer.gguf {
        let g = Gguf::open_planned(plan, device, placement)?;
        g.check_arch()?;
        return Ok((Tokenizer::from_gguf(&g)?, g.load_planned_model(placement, offload)?));
    }
    if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
        let g = Gguf::open_with_offload(path, device, offload)?;
        g.check_arch()?;
        return Ok((Tokenizer::from_gguf(&g)?, g.load_model_with_offload(Default::default(), offload)?));
    }
    Ok((Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_fresh_ema_preflight_lora(
    model_path: &Path,
    pre_gguf_plan: Option<&GgufHeaderPlan>,
    device: Device,
    offload: &OffloadOptions,
    init_adapter: Option<&Path>,
    base_cfg: &LoraConfig,
    layers_spec: Option<&str>,
    targets_spec: Option<&str>,
    mlp: bool,
    linear_attn: bool,
    train_norms: bool,
    train_lm_head: bool,
    extra_saved: &[String],
    use_ia3: bool,
    ia3_ffn_spec: Option<&[String]>,
    peft_experts: bool,
    data: Option<&str>,
    raw_mode: bool,
    no_append_eos: bool,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    ema_enabled: bool,
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    if use_ia3 && base_cfg.use_dora {
        return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
    }
    let mut cfg = base_cfg.clone();
    let targets_explicit = targets_spec.is_some() || mlp || linear_attn;
    if let Some(spec) = targets_spec {
        cfg.target_modules = LoraConfig::parse_targets(spec)?;
    } else {
        if mlp {
            cfg = cfg.with_mlp();
        }
        if linear_attn {
            cfg = cfg.with_linear_attn();
        }
    }
    if train_norms {
        for n in ["input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "model.norm"] {
            if !cfg.modules_to_save.iter().any(|s| s == n) {
                cfg.modules_to_save.push(n.to_string());
            }
        }
    }
    if train_lm_head {
        cfg = cfg.with_lm_head();
    }
    for entry in extra_saved {
        if entry.eq_ignore_ascii_case("norms") {
            for n in ["input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "model.norm"] {
                if !cfg.modules_to_save.iter().any(|s| s == n) {
                    cfg.modules_to_save.push(n.to_string());
                }
            }
        } else if !cfg.modules_to_save.iter().any(|s| s == entry) {
            cfg.modules_to_save.push(entry.clone());
        }
    }
    let is_gguf = model_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let owned_plan = if is_gguf && pre_gguf_plan.is_none() {
        Some(GgufHeaderPlan::read(model_path, offload)?)
    } else {
        None
    };
    let gguf_plan = pre_gguf_plan.or(owned_plan.as_ref());
    let base_weight_override =
        planned_detached_gguf_weight_bytes(gguf_plan, device, offload, schedule.is_sac())?;
    let ema_fp = estimate_ema_footprint_from_headers_with_plan(
        model_path,
        gguf_plan,
        init_adapter,
        &cfg,
        layers_spec,
        use_ia3,
        ia3_ffn_spec,
        targets_explicit,
        peft_experts,
    )
    .map_err(|e| match e {
        Error::InvalidArgument(msg) if !msg.starts_with("lora-train:") => {
            Error::InvalidArgument(format!("lora-train: {msg}"))
        }
        other => other,
    })?;
    let w = super::probe_runner::estimate_detached_width_lora(
        model_path,
        data,
        raw_mode,
        no_append_eos,
    )?;
    let offload_flag = if schedule.is_sac() { sac_offload_requested(offload) } else { !offload.is_default() };
    run_detached_fresh_plan_preflight(
        model_path,
        device,
        base_weight_override,
        offload_flag,
        ema_fp.total_elements,
        ema_enabled.then_some(ema_fp),
        schedule,
        batch,
        false,
        false,
        (w, w),
        facts,
        skip_preflight,
    )
}

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

pub(super) fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    parse_layers_spec(spec, num_layers).map_err(|e| e.to_string())
}

pub(super) type EncodedDataset = (Vec<(Vec<u32>, Vec<bool>)>, ChatDelimiters);

pub(super) fn encode_dataset(
    tok: &Tokenizer,
    data: &Option<String>,
    raw_mode: bool,
    no_append_eos: bool,
) -> Result<EncodedDataset> {
    let (source, rows): (&str, Vec<LoraRow>) = match data {
        None => (
            "<builtin>",
            BUILTIN
                .iter()
                .map(|(p, r)| LoraRow {
                    prompt: (*p).to_string(),
                    response: (*r).to_string(),
                    append_eos: None,
                })
                .collect(),
        ),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            (f.as_str(), parse_lora_jsonl(&text, f)?)
        }
    };
    let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(tok)? };
    let examples = rows
        .iter()
        .enumerate()
        .map(|(idx, row)| delim.encode_lora_row(tok, row, !no_append_eos, source, idx + 1))
        .collect::<Result<Vec<_>>>()?;
    Ok((examples, delim))
}

pub(super) fn pad_token_id(tok: &Tokenizer, vocab_size: usize) -> u32 {
    ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"]
        .iter()
        .find_map(|t| tok.token_to_id(t))
        .filter(|&id| (id as usize) < vocab_size)
        .unwrap_or(0)
}

pub(crate) enum ExpertSelection {
    Indices(Vec<std::ops::RangeInclusive<usize>>),
    Mask { count: usize, selected: Vec<usize> },
}

pub(crate) fn parse_expert_selection(indices: Option<&str>, mask: Option<&str>) -> Result<Option<ExpertSelection>> {
    if let Some(spec) = indices {
        let index = |s: &str| s.trim().parse::<usize>().map_err(|_| {
            Error::InvalidArgument(format!("lora-train: --experts invalid expert index {s:?}"))
        });
        let ranges = spec.split(',').map(|item| {
            if let Some((start, end)) = item.split_once("..") {
                let (start, end) = (index(start)?, index(end)?);
                if start >= end {
                    return Err(Error::InvalidArgument(format!("lora-train: --experts empty expert range {item:?}")));
                }
                Ok(start..=end - 1)
            } else {
                let i = index(item)?;
                Ok(i..=i)
            }
        }).collect::<Result<Vec<_>>>()?;
        return Ok(Some(ExpertSelection::Indices(ranges)));
    }
    let Some(path) = mask else { return Ok(None); };
    let invalid_file = |e| Error::InvalidArgument(format!("lora-train: --expert-mask {path:?}: {e}"));
    let raw = rustymetal::wsp::read_bounded_file(Path::new(path), 1 << 20).map_err(invalid_file)?;
    let json = rustymetal::json::parse_bytes(&raw).map_err(|e| invalid_file(e.into()))?;
    let invalid = || Error::InvalidArgument(
        "lora-train: --expert-mask requires a JSON array of binary integers with at least one selected expert".into(),
    );
    let values = json.as_array().ok_or_else(invalid)?;
    let mut selected = Vec::new();
    for (i, value) in values.iter().enumerate() {
        match value.as_u64() {
            Some(0) => {}
            Some(1) => selected.push(i),
            _ => return Err(invalid()),
        }
    }
    if selected.is_empty() { return Err(invalid()); }
    Ok(Some(ExpertSelection::Mask { count: values.len(), selected }))
}

impl ExpertSelection {
    pub(super) fn resolve(self, count: usize) -> Result<Vec<usize>> {
        match self {
            Self::Indices(ranges) => {
                if let Some(range) = ranges.iter().find(|r| *r.end() >= count) {
                    return Err(Error::InvalidArgument(format!(
                        "lora-train: --experts expert index {} out of range for {count} experts", range.end(),
                    )));
                }
                let mut seen = std::collections::HashSet::new();
                Ok(ranges.into_iter().flatten().filter(|&i| seen.insert(i)).collect())
            }
            Self::Mask { count: present, selected } if present == count => Ok(selected),
            Self::Mask { count: present, .. } => Err(Error::InvalidArgument(format!(
                "lora-train: --expert-mask has {present} entries for {count} experts",
            ))),
        }
    }
}
