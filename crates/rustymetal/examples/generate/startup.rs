use super::*;

pub(super) fn inline_mtp_legal(args: &cli::GenerateArgs) -> bool {
    args.adapter.is_none()
        && args.fuse_adapter.is_none()
        && args.draft_model_path.is_none()
        && args.draft_head_path.is_none()
        && args.extents.is_empty()
}

pub(super) fn apply_generate_tuned_spec(
    args: &mut cli::GenerateArgs,
    knobs: &TunedServeKnobs,
) -> (bool, Vec<String>) {
    let mut applied = Vec::new();
    if args
        .explicit_tune_overrides
        .contains(ExplicitServeOverrides::SPEC_K)
        || (knobs.spec_k != Some(0) && args.kv.quant.is_some_and(|quant| quant.is_tq4()))
    {
        return (false, applied);
    }
    if let Some(k) = knobs.spec_k {
        if inline_mtp_legal(args) {
            args.mtp_draft_k = Some(k);
            return (true, applied);
        }
        applied.push("spec_k skipped (adapter or draft model active)".into());
    }
    (false, applied)
}

pub(super) fn apply_generate_tuned_kv(
    model: &LlamaModel,
    args: &mut cli::GenerateArgs,
    knobs: &TunedServeKnobs,
    applied: &mut Vec<String>,
) {
    let mask = args.explicit_tune_overrides;
    if !args.low_mem {
        if let Some(chunk) = knobs.prefill_chunk
            && !mask.contains(ExplicitServeOverrides::PREFILL_CHUNK)
        {
            args.kv.prefill_chunk = Some(chunk);
            applied.push(format!("prefill_chunk={chunk}"));
        }
        if let Some(choice) = knobs.kv_quant
            && !mask.contains(ExplicitServeOverrides::KV_QUANT)
            && !mask.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K)
        {
            let (quant, name) = match choice {
                KvChoice::F16 => (None, "none"),
                KvChoice::Tq4 => (
                    Some(rustymetal::offload::cli::tq4_mode_for_model(
                        model, &args.kv,
                    )),
                    "tq4",
                ),
            };
            let can_quantize = args.draft_model_path.is_none()
                && args.draft_head_path.is_none()
                && args.mtp_model.is_none()
                && args.mtp_draft_k.is_none_or(|k| k == 0)
                && !model.arch_caps().kv.bypass_tq4_to_latent;
            if (quant.is_none() || can_quantize)
                && model
                    .new_cache_with(rustymetal::kvcache::KvCacheConfig { quant, ..args.kv })
                    .is_ok()
            {
                args.kv.quant = quant;
                applied.push(format!("kv_quant={name}"));
            }
        }
    }
}

pub(super) fn read_gguf_startup(
    path: &std::path::Path,
    offload: &rustymetal::offload::OffloadOptions,
) -> rustymetal::Result<Option<rustymetal::gguf::GgufHeaderPlan>> {
    let gguf = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"));
    if !gguf && !offload.offload_embed {
        return Ok(None);
    }
    match rustymetal::gguf::GgufHeaderPlan::read(path, offload) {
        Ok(plan) => Ok(Some(plan)),
        Err(rustymetal::Error::InvalidArgument(msg)) if offload.offload_embed => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(e) => Err(e),
    }
}

pub(super) fn check_offload_flags(
    offload: &rustymetal::offload::OffloadOptions,
    no_mmap: bool,
    cpu: bool,
    fuse: bool,
) -> core::result::Result<(), Option<String>> {
    use rustymetal::offload::cli::{validate_cli_combinations, validate_embed_cli};
    validate_embed_cli(offload, no_mmap, cpu, fuse).map_err(|msg| Some(msg.into()))?;
    validate_cli_combinations(offload, no_mmap, cpu).map_err(Some)
}
