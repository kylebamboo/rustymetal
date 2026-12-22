//! Unified `rustymetal` CLI binary with subcommands (alongside standalone `examples/*`).
//!
//! Build once with `cargo build --release` (`./target/release/rustymetal <subcommand> ...`) or install
//! onto `PATH` with `cargo install --path crates/rustymetal`.

#[path = "../../examples/abliterate/main.rs"]
mod abliterate;
#[path = "../../examples/bench_decode.rs"]
mod bench_decode;
#[path = "../../examples/bench_long.rs"]
mod bench_long;
#[path = "../../examples/bench_prefill.rs"]
mod bench_prefill;
#[path = "../../examples/device_info.rs"]
mod device_info;
#[path = "../../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../../examples/embed.rs"]
mod embed;
#[path = "../../examples/eval_ppl/main.rs"]
mod eval_ppl;
#[path = "../../examples/full_train.rs"]
mod full_train;
#[path = "../../examples/generate.rs"]
mod generate;
#[path = "../../examples/imatrix.rs"]
mod imatrix;
#[path = "../../examples/long_context.rs"]
mod long_context;
#[path = "../../examples/lora_merge.rs"]
mod lora_merge;
#[path = "../../examples/lora_train.rs"]
mod lora_train;
#[path = "../../examples/quantize.rs"]
mod quantize;
#[path = "../../examples/serve/main.rs"]
mod serve;
#[path = "../../examples/steer_poc/main.rs"]
mod steer_poc;
#[path = "../../examples/wsp/main.rs"]
mod wsp;

use rustymetal::Result;

const HELP: &str = "\
rustymetal: bit-exact Apple silicon (Metal) LLM inference, fine-tuning, quantisation & steering CLI

usage:
  rustymetal <subcommand> [options]

subcommands:
  generate      (gen, run)       Generate text from a safetensors dir or .gguf (with optional --adapter)
  embed                          Compute bidirectional encoder embeddings (BERT, RoBERTa, ModernBERT, Jina, T5, Gemma)
  serve         (server)         Multi-slot OpenAI-compatible HTTP server (/v1/chat/completions, /v1/embeddings, SSE)
  lora-train    (lora_train)     Train a LoRA, QLoRA, DoRA, QDoRA, LoRA+, or IA3 adapter
  dpo-train     (dpo_train, dpo) Preference optimization (DPO, SimPO, ORPO) over LoRA / QLoRA / DoRA
  lora-merge    (lora_merge)     Merge a LoRA / DoRA / IA3 adapter into a dense safetensors checkpoint
  full-train    (full_train)     Full-parameter dense fine-tuning with f32 master weights
  imatrix                        Collect bit-exact calibration importance matrices for GGUF quantisation
  hf-to-gguf    (hf_to_gguf)     Convert HF safetensors -> GGUF (f16, bf16, f32; optional --text-only)
  quantize                       Convert HF safetensors -> GGUF and quantise (Q4_K_M, Q5_K_M, Q3_K_M, ...)
  prune                          Structural model pruning (strip-vision)
  eval-ppl      (eval_ppl, ppl)  Chunked perplexity and KL-divergence evaluation (reference perplexity method)
  long-context  (long_context)   32k-128k+ benchmark, needle-in-a-haystack, exactness & profiler harness
  steer         (steer_poc)      Orthogonal Procrustes residual-stream steering (identity/cross-layer/cross-model)
  abliterate                     Contrastive refusal-direction probing & directional residual steering
  wsp                            Weight-space patching (auto-deloop, verify-quant)
  device-info   (device_info)    Print Metal GPU limits, working set, RAM, and buffer-pool cap
  bench-decode  (bench_decode)   Single-token decode throughput, kernel profile & reference logits hash
  bench-prefill (bench_prefill)  Prompt prefill throughput across sequence lengths
  bench-long    (bench_long)     Long-context prefill + decode benchmark

Run `rustymetal <subcommand> --help` or `rustymetal help <subcommand>` for full subcommand options.";

fn dispatch(cmd: &str, rest: Vec<String>) -> Result<()> {
    match cmd {
        "generate" | "gen" | "run" => generate::run_cli(rest),
        "embed" => embed::run_cli(rest),
        "serve" | "server" => serve::run_cli(rest),
        "lora-train" | "lora_train" | "lora" => lora_train::run_cli(rest),
        "dpo-train" | "dpo_train" | "dpo" => dpo_train::run_cli(rest),
        "lora-merge" | "lora_merge" | "merge" => lora_merge::run_cli(rest),
        "full-train" | "full_train" | "finetune" => full_train::run_cli(rest),
        "imatrix" => imatrix::run_cli(rest),
        "hf-to-gguf" | "hf_to_gguf" => {
            hf_to_gguf_cli::run_cli(rest);
            Ok(())
        }
        "quantize" => {
            quantize::run_cli(rest);
            Ok(())
        }
        "prune" => {
            prune_cli::run_cli(rest);
            Ok(())
        }
        "eval-ppl" | "eval_ppl" | "ppl" | "perplexity" => eval_ppl::run_cli(rest),
        "long-context" | "long_context" => long_context::run_cli(rest),
        "steer" | "steer-poc" | "steer_poc" => steer_poc::run_cli(rest),
        "abliterate" => abliterate::run_cli(rest),
        "wsp" => wsp::run_cli(rest),
        "device-info" | "device_info" | "info" => device_info::run_cli(rest),
        "bench-decode" | "bench_decode" => bench_decode::run_cli(rest),
        "bench-prefill" | "bench_prefill" => bench_prefill::run_cli(rest),
        "bench-long" | "bench_long" => bench_long::run_cli(rest),
        other => {
            eprintln!("rustymetal: unknown subcommand {other:?}\n\n{HELP}");
            std::process::exit(2);
        }
    }
}

mod hf_to_gguf_cli {
    use rustymetal::Error;
    use rustymetal::gguf::GgmlType;
    use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
    use std::path::PathBuf;
    use std::time::Instant;

    const USAGE: &str = "usage: hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral]";

    const HELP: &str = "\
rustymetal hf-to-gguf — Hugging Face safetensors directory -> GGUF (f16, bf16 or f32)

usage:
  rustymetal hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral]

options:
  --input <hf-dir>         Hugging Face safetensors model directory (required)
  --output <out.gguf>      Output .gguf file path (required; atomic replacement)
  --outtype <TYPE>         Matrix output type: f16 | bf16 | f32 (default: f16)
  --text-only              Strip multimodal towers, unwrap language_model prefixes, and promote text_config
  --name <NAME>            general.name metadata override
  --pre <PRE>              Fallback GGUF pre-tokenizer label (llama-bpe | qwen2 | qwen35 | deepseek-r1-qwen | pixtral)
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
                    "--name" => name = Some(next_val()),
                    "--pre" => pre = Some(next_val()),
                    _ => usage(),
                }
            }
        }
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
}

mod prune_cli {
    use rustymetal::Error;
    use rustymetal::prune::strip_vision::{StripVisionOptions, strip_vision_dir};
    use std::path::PathBuf;

    const SUB_USAGE: &str = "usage: prune strip-vision|reap-collect|reap-slice|width-ridge";
    const STRIP_USAGE: &str = "usage: prune strip-vision --input <hf-dir> --output <out-dir>";

    const HELP: &str = "\
rustymetal prune — Structural model pruning CLI

usage:
  rustymetal prune <subcommand> [options]

subcommands:
  strip-vision   Strip multimodal vision/audio towers, unwrap language_model prefixes & promote text_config

Run `rustymetal prune <subcommand> --help` for subcommand options.";

    const STRIP_HELP: &str = "\
rustymetal prune strip-vision — Strip multimodal towers into a standalone text-only HF checkpoint

usage:
  rustymetal prune strip-vision --input <hf-dir> --output <out-dir>

options:
  --input <hf-dir>         Multimodal Hugging Face safetensors directory (required)
  --output <out-dir>       New output directory path (required; refuses existing or input directory)
  -h, --help               Print this help and exit";

    fn fail_err(e: Error) -> ! {
        if e == Error::Interrupted {
            eprintln!("prune: {e}");
            rustymetal::gguf_write::reraise_interrupt_signal();
            std::process::exit(1);
        }
        eprintln!("prune: {e}");
        std::process::exit(1)
    }

    pub fn run_cli(args: Vec<String>) {
        let Some(sub) = args.first() else {
            println!("{HELP}");
            return;
        };
        match sub.as_str() {
            "-h" | "--help" => println!("{HELP}"),
            "strip-vision" => run_strip_vision(&args[1..]),
            _ => {
                eprintln!("{SUB_USAGE}");
                std::process::exit(2);
            }
        }
    }

    fn run_strip_vision(args: &[String]) {
        if args.iter().any(|a| a == "-h" || a == "--help") {
            println!("{STRIP_HELP}");
            return;
        }
        let usage = || -> ! {
            eprintln!("{STRIP_USAGE}");
            std::process::exit(2)
        };
        let mut input: Option<PathBuf> = None;
        let mut output: Option<PathBuf> = None;
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let mut next_val = || it.next().map(String::as_str).unwrap_or_else(|| usage());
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
            } else {
                match arg.as_str() {
                    "--input" => input = Some(PathBuf::from(next_val())),
                    "--output" => output = Some(PathBuf::from(next_val())),
                    _ => usage(),
                }
            }
        }
        let (Some(input), Some(output)) = (input, output) else {
            usage()
        };
        rustymetal::gguf_write::install_interrupt_handler();
        let report =
            strip_vision_dir(&input, &output, &StripVisionOptions::default()).unwrap_or_else(|e| fail_err(e));
        println!(
            "strip-vision: stripped {} tensor(s), wrote {} text tensor(s) across {} shard(s) to {}",
            report.stripped_tensors,
            report.kept_tensors,
            report.written_shards,
            output.display()
        );
    }
}

fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let Some(cmd) = it.next() else {
        eprintln!("{HELP}");
        std::process::exit(2);
    };
    let rest: Vec<String> = it.collect();
    match cmd.as_str() {
        "-h" | "--help" => {
            println!("{HELP}");
            Ok(())
        }
        "help" => match rest.first() {
            Some(sub) => dispatch(sub, vec!["--help".into()]),
            None => {
                println!("{HELP}");
                Ok(())
            }
        },
        "-V" | "--version" | "version" => {
            println!("rustymetal {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        sub => dispatch(sub, rest),
    }
}
