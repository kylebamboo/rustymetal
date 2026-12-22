//! Deterministic `rustymetal wsp apply-edits` subcommand: replays ordered `ops[]` from a
//! `schema_version: 2` `edits.json` onto a freshly loaded dense safetensors checkpoint via
//! [`WeightEditSession`] (exact `f32::from_bits` operands) and exports a standalone patched
//! safetensors checkpoint via [`save_patched_safetensors`] (`<= 32 MiB` streaming writer scratch
//! buffers: `8 MiB` chunk buffer + `1 MiB` `BufWriter`, zero `Weights::open_dir`, zero
//! untouched-shard RSS spike; total process RSS also includes resident pages of each patched
//! tensor read from storage, without ever calling `madvise(MADV_DONTNEED)` on live `MAP_PRIVATE`
//! edited storage).

use super::ApplyEditsArgs;
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::json::{self, Json};
use rustymetal::nn::LlamaModel;
use rustymetal::wsp::check_wsp_supported;
use rustymetal::wsp::report::{
    collect_patched_tensors, parse_edits_json_v2, replay_edits_json,
};
use rustymetal::{Error, Result};
use std::path::Path;

fn check_config_not_quantized(model_dir: &Path) -> Result<()> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read(&cfg_path)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root = json::parse_bytes(&raw)?;
    let has_q = |j: &Json| {
        j.get("quantization").is_some_and(|v| !v.is_null())
            || j.get("quantization_config").is_some_and(|v| !v.is_null())
    };
    if has_q(&root) || root.get("text_config").is_some_and(has_q) {
        return Err(Error::Unsupported(
            "WSP requires dense float F32/F16/BF16 safetensors; quantized checkpoints are not supported"
                .into(),
        ));
    }
    Ok(())
}

pub fn run(args: &ApplyEditsArgs) -> Result<()> {
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    // Validate `edits.json` schema v2 and `ops[]` syntax before touching large model shards.
    let edits_text = std::fs::read_to_string(&args.edits)
        .map_err(|e| Error::Io(format!("{}: {e}", args.edits.display())))?;
    let _ = parse_edits_json_v2(&edits_text)?;

    if !args.model.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            args.model.display()
        )));
    }
    check_config_not_quantized(&args.model)?;
    let _ = check_patched_export_dirs(&args.model, &args.out)?;

    let mut model = LlamaModel::load(&args.model, args.device)?;
    check_wsp_supported(&model)?;
    if !model.is_dense_float() {
        return Err(Error::Unsupported(
            "WSP requires dense float F32/F16/BF16 weights; quantized models are not supported"
                .into(),
        ));
    }

    let session = replay_edits_json(&mut model, Some(&args.model), &edits_text)?;
    if args.low_mem {
        rustymetal::alloc::clear_cache();
    }
    let patches = collect_patched_tensors(&model, &args.model, &session)?;
    save_patched_safetensors(
        &args.model,
        &args.out,
        &patches,
        &PatchOpts { copy_shards: args.copy_shards },
    )?;
    println!("{}", args.out.display());
    Ok(())
}
