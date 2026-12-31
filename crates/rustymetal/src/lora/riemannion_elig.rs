//! Admission shared by the adapter trainers and the CLI.

use super::{LoraAdapter, LoraConfig};
use crate::gguf::{GgufHeaderPlan, GgufPlacement};
use crate::nn::LlamaModel;
use crate::optim::{AdamW, RIEMANNION_FULL_RANK, Riemannion, RiemannionConfig, TrainerOptimizer};
use crate::preflight::autotune::headers::read_regular_bounded_optional;
use crate::{Array, Error, Result};
use crate::{
    Device,
    json::{self, Json},
};
use std::path::Path;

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

pub type PlannedGguf = (GgufHeaderPlan, GgufPlacement);

fn read_regular_json(path: &Path) -> Result<Json> {
    let bytes = read_regular_bounded_optional(path, super::checkpoint::MAX_JSON_BYTES)?
        .ok_or_else(|| Error::Io(format!("{}: missing file", path.display())))?;
    Ok(json::parse_bytes(&bytes)?)
}

/// Read adapter headers and validate the optimizer's Slice 1 requirements before mapping weights.
#[allow(clippy::too_many_arguments)]
pub(super) fn inspect_riemannion_init(
    model: &Path,
    adapter: &Path,
    is_resume: bool,
    device: Device,
    gguf_plan: impl FnOnce(&Path, Device) -> Result<Option<PlannedGguf>>,
    ratio: f32,
    clamp: bool,
    cli_ia3: bool,
    cli_dora: bool,
    cli_saved: bool,
) -> Result<(
    super::RiemannionMemory,
    super::EmaMemoryFootprint,
    Option<PlannedGguf>,
)> {
    use super::checkpoint::{
        MAX_JSON_BYTES, open_bounded_checkpoint_file, read_bounded_checkpoint_file,
    };
    let config_path = adapter.join(super::CONFIG_FILE);
    let path = adapter.join(super::WEIGHTS_FILE);
    let (j, (_, tensors, _)) = if is_resume {
        let config =
            json::parse_bytes(&read_bounded_checkpoint_file(&config_path, MAX_JSON_BYTES)?)?;
        let mut file = open_bounded_checkpoint_file(&path)?;
        (
            config,
            crate::safetensors::parse_header_from_fd(&mut file, &path)?,
        )
    } else {
        (
            read_regular_json(&config_path)?,
            crate::safetensors::parse_header_from_file(&path)?,
        )
    };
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
    validate_riemannion_flags(ia3, dora, packed, saved, ratio, clamp, false)?;
    let (base, planned_gguf) = if crate::gguf::is_gguf(model) {
        let refuse = || riemannion_refusal("non-resident or looped base layers");
        let (plan, placement) = gguf_plan(model, device)?.ok_or_else(refuse)?;
        let meta = plan.metadata_view(device).model_config()?;
        let looped = meta.nanbeige.is_some_and(|n| n.loops > 1)
            || meta
                .inkling2
                .as_ref()
                .is_some_and(|i| i.loop_cfg.as_ref().is_some_and(|l| l.num_passes > 1))
            || meta.glm5.as_ref().is_some_and(|g| g.loop_cfg.is_some());
        if looped {
            return Err(refuse());
        }
        (meta.config, Some((plan, placement)))
    } else {
        let path = model.join(crate::safetensors::hf_files::CONFIG_FILE);
        let root = read_regular_json(&path)?;
        if !crate::nn::looped_header_from_hf_json(&root)
            .spans
            .is_empty()
        {
            return Err(riemannion_refusal("non-resident or looped base layers"));
        }
        let config = if crate::nn::is_hf_model_type(
            &root,
            &[
                "inkling2",
                "inkling2_loop",
                "inkling2_text",
                "inkling2_loop_text",
            ],
        ) {
            crate::inkling2::safetensors::parse_inkling2_hf_config(&root)?.0
        } else {
            super::ema_cli::hf_training_config(&root)?
        };
        (config, None)
    };
    let cfg = LoraConfig::from_json(&j)?;
    let by_name: std::collections::BTreeMap<&str, _> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    // A warm-start inherits ranks from the actual stored factors.
    let mut pairs = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let full_rank = || Error::InvalidArgument(RIEMANNION_FULL_RANK.into());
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
        let (layer, module, _, expert) =
            super::io::parse_name(&t.name, base.num_layers).ok_or_else(full_rank)?;
        if expert
            || module.is_moe_expert(&base, layer)
            || !module.exists(&base, layer)
            || !cfg.targets_at(&base, layer, module)
            || !seen.insert((layer, module.index()))
        {
            return Err(full_rank());
        }
        let path = prefix
            .strip_prefix(super::PEFT_PREFIX)
            .ok_or_else(full_rank)?;
        let (rank, alpha) = cfg.rank_alpha(path);
        let [want_a, want_b] = super::io::dense_factor_shapes(rank, module.dims_at(&base, layer));
        if t.shape != want_a
            || b.shape != want_b
            || LoraConfig::scale(rank, alpha, cfg.use_rslora).is_err()
        {
            return Err(full_rank());
        }
        let pair = super::RiemannionMemory::pair(&t.shape, &b.shape)?;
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
        planned_gguf,
    ))
}
