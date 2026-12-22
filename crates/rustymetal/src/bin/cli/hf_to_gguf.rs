//! `rustymetal hf-to-gguf` subcommand implementation.

use rustymetal::Error;
use rustymetal::gguf::GgmlType;
use rustymetal::gguf_write::PleExportMode;
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--no-ple | --ple-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral|tekken|inkling2]";

const HELP: &str = "\
rustymetal hf-to-gguf — Hugging Face safetensors directory -> GGUF (f16, bf16 or f32)

usage:
  rustymetal hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--no-ple | --ple-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral|tekken|inkling2]

options:
  --input <hf-dir>         Hugging Face safetensors model directory (required)
  --output <out.gguf>      Output .gguf file path (required; atomic replacement)
  --outtype <TYPE>         Matrix output type: f16 | bf16 | f32 (default: f16)
  --text-only              Strip multimodal towers, unwrap language_model prefixes, and promote text_config
  --no-ple                 Omit PLE / Engram lookup tables (retain metadata, tokenizer, and layer projections)
  --ple-only               Export standalone external PLE / Engram lookup shard only (omit layer weights & tokenizer)
  --name <NAME>            general.name metadata override
  --pre <PRE>              Fallback GGUF pre-tokenizer label (llama-bpe | qwen2 | qwen35 | deepseek-r1-qwen | pixtral | tekken | inkling2)
  -h, --help               Print this help and exit";

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2)
}

fn fail_err(e: Error) -> ! {
    if e == Error::Interrupted {
        eprintln!("hf-to-gguf: {e}");
        rustymetal::gguf_write::reraise_interrupt_signal();
        std::process::exit(1);
    }
    eprintln!("hf-to-gguf: {e}");
    std::process::exit(1)
}

pub fn run_cli(raw_args: Vec<String>) {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut outtype_raw = String::from("f16");
    let mut text_only = false;
    let mut no_ple = false;
    let mut ple_only = false;
    let mut name: Option<String> = None;
    let mut pre: Option<String> = None;

    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        let mut next_val = || it.next().unwrap_or_else(|| usage());
        if let Some(v) = arg.strip_prefix("--input=") {
            if v.is_empty() {
                usage();
            }
            input = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--output=") {
            if v.is_empty() {
                usage();
            }
            output = Some(PathBuf::from(v));
        } else if let Some(v) = arg.strip_prefix("--outtype=") {
            outtype_raw = v.to_string();
        } else if let Some(v) = arg.strip_prefix("--name=") {
            name = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--pre=") {
            pre = Some(v.to_string());
        } else {
            match arg.as_str() {
                "--input" => input = Some(PathBuf::from(next_val())),
                "--output" => output = Some(PathBuf::from(next_val())),
                "--outtype" => outtype_raw = next_val(),
                "--text-only" => text_only = true,
                "--no-ple" => no_ple = true,
                "--ple-only" => ple_only = true,
                "--name" => name = Some(next_val()),
                "--pre" => pre = Some(next_val()),
                _ => usage(),
            }
        }
    }
    if no_ple && ple_only {
        eprintln!("error: --no-ple cannot be combined with --ple-only");
        usage();
    }
    let ple_export = match (no_ple, ple_only) {
        (true, false) => PleExportMode::NoPle,
        (false, true) => PleExportMode::PleOnly,
        _ => PleExportMode::All,
    };
    let (Some(input), Some(output)) = (input, output) else {
        usage()
    };
    let outtype = match outtype_raw.to_ascii_lowercase().as_str() {
        "f16" => GgmlType::F16,
        "bf16" => GgmlType::BF16,
        "f32" => GgmlType::F32,
        _ => fail_err(Error::InvalidArgument(format!(
            "hf-to-gguf: --outtype must be f16, bf16 or f32, got {outtype_raw:?}"
        ))),
    };
    if !input.is_dir() {
        fail_err(Error::InvalidArgument(format!(
            "hf-to-gguf: --input {} is not a directory",
            input.display()
        )));
    }
    rustymetal::gguf_write::check_output(&output).unwrap_or_else(|e| fail_err(e));
    rustymetal::gguf_write::install_interrupt_handler();
    let t0 = Instant::now();
    let opts = ConvertOptions {
        outtype,
        text_only,
        name,
        pre_tokenizer: pre,
        on_tensor: None,
        ple_export,
    };
    let plan = convert_hf_dir(&input, &output, &opts).unwrap_or_else(|e| fail_err(e));
    println!(
        "converted {} tensors from {} ({}) in {:.1} s",
        plan.len(),
        input.display(),
        outtype.name(),
        t0.elapsed().as_secs_f64()
    );
}
