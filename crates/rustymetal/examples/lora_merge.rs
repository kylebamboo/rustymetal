//! Merge a PEFT / Unsloth / `rustymetal` LoRA adapter (`adapter_config.json` +
//! `adapter_model.safetensors`, including `modules_to_save` and packed or per-expert MoE adapters)
//! into a non-quantised dense (`bf16`/`f16`/`f32`) safetensors base model and export a standalone
//! Hugging Face safetensors checkpoint directory (docs/FP_CONTRACT_LORA_MERGE.md).
//!
//! cargo run --release -p rustymetal --example lora_merge -- [--cpu] [--dtype bf16|f16|f32]
//!     --adapter <adapter-dir> --out <merged-model-dir> <base-model-dir>

use rustymetal::finetune::PatchOpts;
use rustymetal::lora::{LoraAdapter, parse_merge_dtype, save_merged_checkpoint_with_opts};
use rustymetal::nn::LlamaModel;
use rustymetal::{Device, Dtype, Error, Result};
use std::path::Path;
use std::time::Instant;

const HELP: &str = "\
rustymetal lora-merge — merge a PEFT / Unsloth / rustymetal LoRA adapter into a dense base model

usage:
  rustymetal lora-merge [OPTIONS] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>
  rustymetal lora-merge [--ple PATH] [--offload auto|engram|none] --base <dense-qwen4.gguf> --adapter <adapter-dir>

options:
  --base PATH      Dense (bf16/f16/f32) safetensors directory or Qwen4 GGUF (also positional)
  --adapter DIR    Adapter directory (plain LoRA, rslora, modules_to_save, 3-D switch_mlp or 2-D PEFT MoE)
  --out DIR        Output standalone Hugging Face safetensors directory (crash-safe atomic commit)
  --dtype DTYPE    Optional safetensors output conversion: bf16 | f16 | f32 (default: preserve base dtype)
  --ple PATH       Override the Qwen4 GGUF PLE table for an in-memory merge
  --offload auto|engram|none
                   Qwen4 PLE streaming mode
  --copy-shards    Copy untouched safetensors shards instead of symlinking them
  --cpu            Run merge on CPU reference stream (bit-identical to GPU)
  -h, --help       Print this help and exit

Dense Qwen4 GGUF: omit --out to validate an in-memory same-dtype merge.

example:
  rustymetal lora-merge --base ./Qwen3-8B-bf16 --adapter ./my-adapter --out ./Qwen3-8B-merged";

fn usage() -> ! {
    eprintln!(
        "usage: lora_merge [--cpu] --adapter <adapter-dir> [--base] <base>\n  safetensors: --out <merged-model-dir> [--copy-shards] [--dtype bf16|f16|f32]\n  dense Qwen4 GGUF (in memory): [--ple PATH] [--offload auto|engram|none]"
    );
    std::process::exit(2)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    match run_cli_inner(raw_args) {
        Err(Error::InvalidArgument(msg) | Error::Unsupported(msg))
            if msg.starts_with("lora_merge:") || msg.starts_with("wsp: Qwen4 PLE")
                || msg.starts_with("LoRA merge_into with target_dtype conversion") =>
        {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        result => result,
    }
}

fn run_cli_inner(raw_args: Vec<String>) -> Result<()> {
    let mut cpu = false;
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut copy_shards = false;
    let mut target_dtype: Option<Dtype> = None;
    let mut adapter_dir: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut base_dir: Option<String> = None;

    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        let mut val = |what: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("{a} needs {what}");
                usage()
            })
        };
        match a.as_str() {
            "--cpu" => cpu = true,
            flag if rustymetal::offload::cli::is_ple_offload_flag(flag) => {
                rustymetal::offload::cli::parse_ple_offload_flag(flag, || args.next(), &mut offload)
                    .map_err(|e| Error::InvalidArgument(format!("lora_merge: {e}")))?;
            }
            "--copy-shards" => copy_shards = true,
            "--dtype" => target_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            "--base" => {
                if base_dir.is_some() {
                    usage();
                }
                base_dir = Some(val("a base model directory"));
            }
            "--adapter" => adapter_dir = Some(val("an adapter directory")),
            "--out" => out_dir = Some(val("an output directory")),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            s if s.starts_with("--") => usage(),
            _ if base_dir.is_none() => base_dir = Some(a),
            _ => usage(),
        }
    }
    let (Some(base_dir), Some(adapter_dir)) = (base_dir, adapter_dir) else {
        usage()
    };
    let base_path = Path::new(&base_dir);
    rustymetal::offload::cli::validate_cli_combinations(&offload, false, cpu)
        .map_err(|e| Error::InvalidArgument(format!("lora_merge: {e}")))?;
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    if base_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        if out_dir.is_some() || copy_shards {
            return Err(Error::Unsupported(format!(
                "lora_merge requires a dense safetensors model directory (got {:?})", base_path.display(),
            )));
        }
        let mut model = {
            let hdr = rustymetal::gguf::Gguf::open_header_with_offload(base_path, dev, &offload)?;
            if hdr.model_config()?.qwen4.is_none() {
                return Err(Error::Unsupported(format!(
                    "lora_merge requires a dense safetensors model directory (got {:?})", base_path.display(),
                )));
            }
            if target_dtype.is_some() {
                return Err(Error::Unsupported(
                    "LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)".into(),
                ));
            }
            drop(hdr);
            let g = rustymetal::gguf::Gguf::open_with_offload(base_path, dev, &offload)?;
            g.load_model_with_offload(Default::default(), &offload)?
        };
        LoraAdapter::load_into(&adapter_dir, &mut model)?;
        LoraAdapter::merge_attached(&mut model, None)?;
        eprintln!("merged adapter into {} Qwen4 layers in memory", model.config.num_layers);
        return Ok(());
    }
    if !offload.is_default() {
        return Err(Error::InvalidArgument("lora_merge: --ple and --offload require a GGUF model".into()));
    }
    let Some(out_dir) = out_dir else { usage() };
    if !base_path.is_dir() {
        return Err(Error::Unsupported(format!(
            "lora_merge requires a dense safetensors model directory (got {:?})",
            base_path.display()
        )));
    }
    let t0 = Instant::now();
    let mut model = LlamaModel::load(base_path, dev)?;
    if !model.is_dense_float() {
        return Err(Error::Unsupported(format!(
            "lora_merge requires a non-quantised dense (bf16/f16/f32) base model (loaded base is {})",
            model.weight_kind_summary()
        )));
    }
    LoraAdapter::load_into(&adapter_dir, &mut model)?;
    let Some(adapter) = LoraAdapter::detach_from(&mut model)? else {
        return Err(Error::Internal("loaded adapter missing on model".into()));
    };
    eprintln!(
        "loaded base ({}) + adapter in {:.2?} ({} layers, {dev:?})",
        model.weight_kind_summary(),
        t0.elapsed(),
        model.config.num_layers
    );
    let t1 = Instant::now();
    let shards = save_merged_checkpoint_with_opts(
        &mut model,
        &adapter,
        base_path,
        &out_dir,
        target_dtype,
        &PatchOpts { copy_shards },
    )?;
    eprintln!(
        "merged and exported {} shard(s) to {out_dir} in {:.2?} (output base: {})",
        shards.len(),
        t1.elapsed(),
        model.weight_kind_summary()
    );
    Ok(())
}
