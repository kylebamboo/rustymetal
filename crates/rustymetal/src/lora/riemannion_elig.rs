//! Admission shared by the adapter trainers and the CLI.

use super::{LoraAdapter, LoraConfig};
use crate::nn::LlamaModel;
use crate::optim::{AdamW, RIEMANNION_FULL_RANK, Riemannion, RiemannionConfig, TrainerOptimizer};
use crate::{Array, Error, Result};

pub fn riemannion_refusal(reason: &str) -> Error {
    Error::InvalidArgument(format!(
        "--optimizer riemannion supports dense 2D LoRA adapters only (refused: {reason})"
    ))
}

pub(crate) fn validate_riemannion_adapter(
    model: &LlamaModel,
    ad: &LoraAdapter,
    ratio: f32,
    clamp: bool,
) -> Result<()> {
    let layers = || ad.layers.iter().flatten().flatten();
    let nonresident = model.moe_offload_info().1 > 0
        || model.host_only_ple_owned_bytes() > 0
        || model
            .qwen4
            .as_ref()
            .is_some_and(|q| crate::qwen4::check_ple_residency(q).is_err())
        || model.host_only_embed_owned_bytes() > 0
        || model.nanbeige.is_some_and(|n| n.loops > 1)
        || model
            .inkling2
            .as_ref()
            .is_some_and(|i| i.config.loop_cfg.as_ref().is_some_and(|l| l.num_passes > 1))
        || model
            .glm5
            .as_ref()
            .is_some_and(|g| g.config.loop_cfg.is_some());
    validate_riemannion_flags(
        ad.is_ia3(),
        ad.config.use_dora || layers().any(|l| l.dora.is_some()),
        ad.config.routed_experts.is_some() || ad.has_moe_experts(),
        !ad.config.modules_to_save.is_empty() || !ad.saved.is_empty(),
        ratio,
        clamp,
        nonresident,
    )?;
    if layers().any(|l| !l.scale.is_finite() || reference::fp::flush(l.scale) <= 0.0) {
        return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
    }
    // These are the same arrays the AdamW trainer would use to rederive multipliers.
    if ad
        .param_lr_mults_for_model(model, ratio)?
        .iter()
        .chain(&ad.param_wd_mults())
        .any(|x| x.to_bits() != 1.0f32.to_bits())
    {
        return Err(riemannion_refusal("non-resident or looped base layers"));
    }
    Ok(())
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn validate_riemannion_flags(
    ia3: bool,
    dora: bool,
    packed: bool,
    saved: bool,
    ratio: f32,
    clamp: bool,
    nonresident: bool,
) -> Result<()> {
    let refusals = [
        (ia3, "IA3"),
        (dora, "DoRA"),
        (packed, "packed expert tensors"),
        (saved, "modules_to_save"),
        (
            ratio.to_bits() != 1.0f32.to_bits(),
            "--loraplus-lr-ratio must equal 1",
        ),
        (clamp, "--max-lora-frob"),
        (nonresident, "non-resident or looped base layers"),
    ];
    match refusals.into_iter().find(|(active, _)| *active) {
        Some((_, reason)) => Err(riemannion_refusal(reason)),
        None => Ok(()),
    }
}

pub(crate) fn create_trainer_optimizer(
    model: &LlamaModel,
    params: &[Array],
    lr: f32,
    wd: f32,
    riemannion: Option<RiemannionConfig>,
) -> Result<TrainerOptimizer> {
    let ad = model
        .adapter
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
    if let Some(config) = riemannion {
        validate_riemannion_adapter(model, ad, 1.0, false)?;
        return Ok(TrainerOptimizer::Riemannion(Riemannion::new(
            params, lr, config,
        )?));
    }
    let mut opt = AdamW::new(params, lr, wd)?.with_wd_mults(ad.param_wd_mults())?;
    let lr_mults = ad.param_lr_mults_for_model(model, 1.0)?;
    if lr_mults.iter().any(|&c| c != 1.0) {
        opt.set_lr_mults(lr_mults)?;
    }
    Ok(TrainerOptimizer::AdamW(opt))
}

/// Read adapter headers and validate the optimizer's Slice 1 requirements before mapping weights.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn inspect_riemannion_init(
    model: &std::path::Path,
    adapter: &std::path::Path,
    ratio: f32,
    clamp: bool,
    offload: bool,
    cli_ia3: bool,
    cli_dora: bool,
    cli_saved: bool,
) -> Result<(super::RiemannionMemory, super::EmaMemoryFootprint)> {
    use super::checkpoint::{
        MAX_JSON_BYTES, open_bounded_checkpoint_file, read_bounded_checkpoint_file,
    };
    use crate::json::{self, Json};
    let config_path = adapter.join(super::CONFIG_FILE);
    let j = json::parse_bytes(&read_bounded_checkpoint_file(&config_path, MAX_JSON_BYTES)?)?;
    let path = adapter.join(super::WEIGHTS_FILE);
    let mut file = open_bounded_checkpoint_file(&path)?;
    let (_, tensors, _) = crate::safetensors::parse_header_from_fd(&mut file, &path)?;
    let ia3 = cli_ia3 || j.get("peft_type").and_then(Json::as_str) == Some("IA3");
    let dora = cli_dora
        || j.get("use_dora").and_then(Json::as_bool) == Some(true)
        || tensors
            .iter()
            .any(|t| t.name.contains(".lora_magnitude_vector"));
    let packed = j.get("rustymetal_routed_experts").is_some()
        || tensors.iter().any(|t| {
            t.shape.len() == 3
                || t.name.contains(".mlp.switch_mlp.")
                || t.name.contains(".mlp.experts.")
        });
    let saved = cli_saved
        || j.get("modules_to_save")
            .and_then(Json::as_array)
            .is_some_and(|v| !v.is_empty())
        || tensors.iter().any(|t| {
            t.name.contains(".modules_to_save.")
                || !t.name.contains(".lora_") && !t.name.ends_with(".ia3_l")
        });
    validate_riemannion_flags(ia3, dora, packed, saved, ratio, clamp, offload)?;
    let nonresident_or_looped = if model
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        let options = Default::default();
        let plan = crate::gguf::GgufHeaderPlan::read(model, &options)?;
        let meta = plan.metadata_view(crate::Device::Cpu).model_config()?;
        let nonresident_ple = if meta.qwen4.as_ref().is_some_and(|q| q.ple.is_some()) {
            let placement = plan.placement(
                crate::Device::Cpu,
                crate::gguf::GgufLoadOptions::default(),
                &options,
                None,
                None,
            )?;
            plan.qwen4_resident_ple_bytes(&placement) == 0
        } else {
            false
        };
        meta.nanbeige.is_some_and(|n| n.loops > 1)
            || meta
                .inkling2
                .as_ref()
                .is_some_and(|i| i.loop_cfg.as_ref().is_some_and(|l| l.num_passes > 1))
            || meta.glm5.as_ref().is_some_and(|g| g.loop_cfg.is_some())
            || nonresident_ple
    } else {
        let path = model.join(crate::safetensors::hf_files::CONFIG_FILE);
        let cfg = json::parse_bytes(&read_bounded_checkpoint_file(&path, MAX_JSON_BYTES)?)?;
        !crate::nn::looped_header_from_hf_json(&cfg).spans.is_empty()
    };
    validate_riemannion_flags(
        false,
        false,
        false,
        false,
        ratio,
        clamp,
        nonresident_or_looped,
    )?;
    let cfg = LoraConfig::from_json(&j)?;
    let by_name: std::collections::BTreeMap<&str, _> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    // A warm-start inherits ranks from the actual stored factors.
    let mut pairs = Vec::new();
    for t in &tensors {
        let Some(prefix) = t.name.strip_suffix(".lora_A.weight") else {
            continue;
        };
        let b_name = format!("{prefix}.lora_B.weight");
        let Some(b) = by_name.get(b_name.as_str()) else {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        };
        if t.dtype != "F32" || b.dtype != "F32" {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        }
        let pair = super::RiemannionMemory::pair(&t.shape, &b.shape)?;
        let (rank, alpha) = cfg.rank_alpha(prefix);
        if rank != t.shape[0] || LoraConfig::scale(rank, alpha, cfg.use_rslora).is_err() {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        }
        pairs.push(pair);
    }
    if pairs.is_empty() || pairs.len().saturating_mul(2) != tensors.len() {
        return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
    }
    let specs: Vec<_> = tensors
        .iter()
        .map(|t| {
            (
                t.shape.iter().copied().fold(1, usize::saturating_mul),
                false,
            )
        })
        .collect();
    Ok((
        super::RiemannionMemory::from_pairs(pairs, false),
        super::EmaMemoryFootprint::from_param_specs(&specs, false),
    ))
}
