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
  prune                          Structural model pruning (strip-vision, reap-collect, reap-slice, width-ridge)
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
    use rustymetal::gguf_write::PleExportMode;
    use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
    use std::path::PathBuf;
    use std::time::Instant;

    const USAGE: &str = "usage: hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--no-ple | --ple-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral]";

    const HELP: &str = "\
rustymetal hf-to-gguf — Hugging Face safetensors directory -> GGUF (f16, bf16 or f32)

usage:
  rustymetal hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--no-ple | --ple-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral]

options:
  --input <hf-dir>         Hugging Face safetensors model directory (required)
  --output <out.gguf>      Output .gguf file path (required; atomic replacement)
  --outtype <TYPE>         Matrix output type: f16 | bf16 | f32 (default: f16)
  --text-only              Strip multimodal towers, unwrap language_model prefixes, and promote text_config
  --no-ple                 Omit PLE / Engram lookup tables (retain metadata, tokenizer, and layer projections)
  --ple-only               Export standalone external PLE / Engram lookup shard only (omit layer weights & tokenizer)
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
}

mod prune_cli {
    use rustymetal::preflight::PeakMemTracer;
    use rustymetal::prune::reap::{ReapCriterion, TokenWeight};
    use rustymetal::prune::reap_collect::{ReapCollectOptions, collect_reap_path};
    use rustymetal::prune::reap_slice::{
        IMATRIX_INVALIDATION_WARNING, ReapSliceOptions, reap_slice_path,
    };
    use rustymetal::prune::strip_vision::{StripVisionOptions, strip_vision_dir};
    use rustymetal::prune::width_ridge::{
        WidthRidgeOptions, WidthTarget, width_ridge_dry_run_path, width_ridge_path,
    };
    use rustymetal::{Device, Error};
    use std::path::PathBuf;

    const SUB_USAGE: &str = "usage: prune strip-vision|reap-collect|reap-slice|width-ridge";
    const STRIP_USAGE: &str = "usage: prune strip-vision --input <hf-dir> --output <out-dir>";
    const REAP_COLLECT_USAGE: &str = "usage: prune reap-collect --model <gguf|hf-dir> --calib <file.txt> --output <reap.json> [--ctx N] [--max-tokens N] [--token-weight none|post-norm]";
    const REAP_SLICE_USAGE: &str = "usage: prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K]";
    const WIDTH_RIDGE_USAGE: &str = "usage: prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> (--keep-d-ff N | --prune-ratio F) [--lambda0 F] [--token-weight none|post-norm] [--low-mem] [--threads N] [--trace-peak-mem] [--dry-run]";

    const HELP: &str = "\
rustymetal prune — Structural model pruning CLI

usage:
  rustymetal prune <subcommand> [options]

subcommands:
  strip-vision   Strip multimodal vision/audio towers, unwrap language_model prefixes & promote text_config
  reap-collect   Collect bit-exact T0 REAP MoE calibration statistics (ExecMode::Exact)
  reap-slice     Zero-dequant raw-byte MoE expert slicing for GGUF and HF Safetensors checkpoints
  width-ridge    Dense MLP intermediate-width Delta-Ridge pruning (ExecMode::Exact + T0 PackedTileCholesky)

Run `rustymetal prune <subcommand> --help` for subcommand options.";

    const STRIP_HELP: &str = "\
rustymetal prune strip-vision — Strip multimodal towers into a standalone text-only HF checkpoint

usage:
  rustymetal prune strip-vision --input <hf-dir> --output <out-dir>

options:
  --input <hf-dir>         Multimodal Hugging Face safetensors directory (required)
  --output <out-dir>       New output directory path (required; refuses existing or input directory)
  -h, --help               Print this help and exit";

    const REAP_COLLECT_HELP: &str = "\
rustymetal prune reap-collect — Collect Exact-tier T0 REAP MoE expert activation statistics

usage:
  rustymetal prune reap-collect --model <gguf|hf-dir> --calib <file.txt> --output <reap.json> [--ctx N] [--max-tokens N] [--token-weight none|post-norm]

options:
  --model <gguf|hf-dir>    Source MoE GGUF file or Hugging Face safetensors directory (required)
  --calib <file.txt>       UTF-8 calibration text file (required; BOS/PAD/template tokens filtered)
  --output <reap.json>     Output rustymetal.reap/1 JSON path (required; <= 1 MiB atomic write)
  --ctx <N>                Tokens per cacheless calibration chunk >= 1 (default: 512)
  --max-tokens <N>         Maximum compacted calibration tokens >= 1 (default: all)
  --token-weight <MODE>    Token weighting: none | post-norm (default: none)
  --cpu                    Run on pure-Rust CPU reference stream (byte-identical JSON to GPU)
  -h, --help               Print this help and exit";

    const REAP_SLICE_HELP: &str = "\
rustymetal prune reap-slice — Zero-dequant raw-byte MoE expert slicer for GGUF & HF Safetensors

usage:
  rustymetal prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K]

options:
  --input <gguf|hf-dir>    Input MoE GGUF file or Hugging Face safetensors directory (required)
  --reap <reap.json>       rustymetal.reap/1 JSON calibration file from reap-collect (required)
  --output <out.gguf|dir>  Output .gguf file or new HF directory (required; atomic commit)
  --keep-experts <N>       Routed experts kept per MoE block (required; multiple of n_group)
  --criterion <CRIT>       Scoring rule: reap-mean | reap-mass (default: reap-mean)
  --top-k <K>              Override expert_used_count / num_experts_per_tok (default: model top_k)
  -h, --help               Print this help and exit";

    const WIDTH_RIDGE_HELP: &str = "\
rustymetal prune width-ridge — Dense MLP intermediate-width Delta-Ridge pruner

usage:
  rustymetal prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> (--keep-d-ff N | --prune-ratio F) [--lambda0 F] [--token-weight none|post-norm] [--low-mem] [--threads N] [--trace-peak-mem] [--dry-run]

options:
  --input <gguf|hf-dir>    Input dense float (BF16/F16/F32) GGUF file or HF directory (required)
  --output <out>           Output .gguf file or new HF directory (required; atomic commit)
  --calib <file.txt>       UTF-8 calibration corpus (required; enforces N_eff >= 2.5 * new_d_ff)
  --keep-d-ff <N>          Target intermediate width N (multiple of 256 in 256..=d_ff)
  --prune-ratio <F>        Prune fraction 0 < F < 1 (new_d_ff = floor(d_ff * (1 - F) / 256) * 256)
  --lambda0 <F>            Scale-invariant relative ridge damping in [0.01, 0.10] (default: 0.05)
  --token-weight <MODE>    Token weighting: none | post-norm (default: none)
  --low-mem                Cap idle Metal buffer pool at 256 MiB and release completed layers
  --threads <N>            CPU worker threads >= 1 for T0 PackedTileCholesky (0-ULP invariant)
  --trace-peak-mem         Sample PeakMemTracer and emit summary line on stderr
  --dry-run                Print {\"keep\":new_d_ff,\"dropped\":d_ff-new_d_ff,\"layers\":n} and exit
  --skip-preflight         Continue past a preflight peak-memory refusal
  --cpu                    Run T2 forward/Gram on pure-Rust CPU reference stream (0-ULP identical)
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
            "reap-collect" => run_reap_collect(&args[1..]),
            "reap-slice" => run_reap_slice(&args[1..]),
            "width-ridge" => run_width_ridge(&args[1..]),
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

    fn run_reap_collect(args: &[String]) {
        if args.iter().any(|a| a == "-h" || a == "--help") {
            println!("{REAP_COLLECT_HELP}");
            return;
        }
        let usage = || -> ! {
            eprintln!("{REAP_COLLECT_USAGE}");
            std::process::exit(2)
        };
        let mut model: Option<PathBuf> = None;
        let mut calib: Option<PathBuf> = None;
        let mut output: Option<PathBuf> = None;
        let mut opts = ReapCollectOptions::default();
        let mut cpu = false;

        let mut it = args.iter();
        while let Some(arg) = it.next() {
            if arg == "--cpu" {
                cpu = true;
                continue;
            }
            let (flag, val) = match arg.split_once('=') {
                Some((f, v)) => (f, v),
                None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
            };
            if val.is_empty() {
                usage();
            }
            match flag {
                "--model" => model = Some(PathBuf::from(val)),
                "--calib" => calib = Some(PathBuf::from(val)),
                "--output" => output = Some(PathBuf::from(val)),
                "--ctx" => {
                    opts.ctx = val.parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage());
                }
                "--max-tokens" => {
                    opts.max_tokens =
                        Some(val.parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage()));
                }
                "--token-weight" => {
                    opts.token_weight = TokenWeight::parse(val).unwrap_or_else(|| usage());
                }
                _ => usage(),
            }
        }
        let (Some(model), Some(calib), Some(output)) = (model, calib, output) else {
            usage()
        };
        rustymetal::gguf_write::install_interrupt_handler();
        let dev = if cpu { Device::Cpu } else { Device::Gpu };
        let art = collect_reap_path(&model, &calib, &output, dev, &opts).unwrap_or_else(|e| fail_err(e));
        let moe_blocks = art.blocks.iter().filter(|b| b.is_some()).count();
        println!(
            "reap-collect: collected {} token(s) across {moe_blocks}/{} MoE block(s) (E={}) -> {}",
            art.total_tokens,
            art.model.block_count,
            art.model.expert_count,
            output.display()
        );
    }

    fn run_reap_slice(args: &[String]) {
        if args.iter().any(|a| a == "-h" || a == "--help") {
            println!("{REAP_SLICE_HELP}");
            return;
        }
        let usage = || -> ! {
            eprintln!("{REAP_SLICE_USAGE}");
            std::process::exit(2)
        };
        let mut input: Option<PathBuf> = None;
        let mut reap: Option<PathBuf> = None;
        let mut output: Option<PathBuf> = None;
        let mut keep_experts: Option<usize> = None;
        let mut criterion = ReapCriterion::ReapMean;
        let mut top_k: Option<usize> = None;

        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let (flag, val) = match arg.split_once('=') {
                Some((f, v)) => (f, v),
                None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
            };
            if val.is_empty() {
                usage();
            }
            match flag {
                "--input" => input = Some(PathBuf::from(val)),
                "--reap" => reap = Some(PathBuf::from(val)),
                "--output" => output = Some(PathBuf::from(val)),
                "--keep-experts" => {
                    keep_experts = Some(val.parse::<usize>().unwrap_or_else(|_| usage()));
                }
                "--criterion" => {
                    criterion = ReapCriterion::parse(val).unwrap_or_else(|| usage());
                }
                "--top-k" => {
                    top_k = Some(val.parse::<usize>().unwrap_or_else(|_| usage()));
                }
                _ => usage(),
            }
        }
        let (Some(input), Some(reap), Some(output), Some(keep_experts)) =
            (input, reap, output, keep_experts)
        else {
            usage()
        };
        rustymetal::gguf_write::install_interrupt_handler();
        let opts = ReapSliceOptions {
            keep_experts,
            criterion,
            top_k,
            on_tensor: None,
        };
        let report = reap_slice_path(&input, &reap, &output, &opts).unwrap_or_else(|e| fail_err(e));
        eprintln!("{IMATRIX_INVALIDATION_WARNING}");
        println!(
            "reap-slice: kept {}/{} experts (top_k={}) across {} MoE block(s) ({} sliced, {} copied, {} dropped) -> {}",
            report.kept_experts,
            report.old_experts,
            report.eff_top_k,
            report.moe_blocks_sliced,
            report.sliced_tensors,
            report.copied_tensors,
            report.dropped_tensors,
            output.display()
        );
    }

    fn run_width_ridge(args: &[String]) {
        if args.iter().any(|a| a == "-h" || a == "--help") {
            println!("{WIDTH_RIDGE_HELP}");
            return;
        }
        let usage = || -> ! {
            eprintln!("{WIDTH_RIDGE_USAGE}");
            std::process::exit(2)
        };
        let mut input: Option<PathBuf> = None;
        let mut output: Option<PathBuf> = None;
        let mut calib: Option<PathBuf> = None;
        let mut keep_d_ff: Option<usize> = None;
        let mut prune_ratio: Option<f64> = None;
        let mut lambda_0 = rustymetal::prune::width_ridge::DEFAULT_LAMBDA_0;
        let mut token_weight = TokenWeight::None;
        let mut low_mem = false;
        let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut trace_peak_mem = false;
        let mut dry_run = false;
        let mut skip_preflight = false;
        let mut cpu = false;

        let mut it = args.iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--low-mem" => {
                    low_mem = true;
                    continue;
                }
                "--trace-peak-mem" => {
                    trace_peak_mem = true;
                    continue;
                }
                "--dry-run" => {
                    dry_run = true;
                    continue;
                }
                "--skip-preflight" => {
                    skip_preflight = true;
                    continue;
                }
                "--cpu" => {
                    cpu = true;
                    continue;
                }
                _ => {}
            }
            let (flag, val) = match arg.split_once('=') {
                Some((f, v)) => (f, v),
                None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
            };
            if val.is_empty() {
                usage();
            }
            match flag {
                "--input" => input = Some(PathBuf::from(val)),
                "--output" => output = Some(PathBuf::from(val)),
                "--calib" => calib = Some(PathBuf::from(val)),
                "--keep-d-ff" => {
                    keep_d_ff = Some(val.parse::<usize>().unwrap_or_else(|_| usage()));
                }
                "--prune-ratio" => {
                    let r = val.parse::<f64>().unwrap_or_else(|_| usage());
                    if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                        usage();
                    }
                    prune_ratio = Some(r);
                }
                "--lambda0" => {
                    lambda_0 = val.parse::<f64>().unwrap_or_else(|_| usage());
                }
                "--token-weight" => {
                    token_weight = TokenWeight::parse(val).unwrap_or_else(|| usage());
                }
                "--threads" => {
                    threads = val.parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or_else(|| usage());
                }
                _ => usage(),
            }
        }
        let (Some(input), Some(output), Some(calib)) = (input, output, calib) else {
            usage()
        };
        let target = match (keep_d_ff, prune_ratio) {
            (Some(k), Some(r)) => WidthTarget::Combined { keep_d_ff: k, prune_ratio: r },
            (Some(k), None) => WidthTarget::KeepDff(k),
            (None, Some(r)) => WidthTarget::PruneRatio(r),
            (None, None) => usage(),
        };
        let mut opts = WidthRidgeOptions::new(target);
        opts.lambda_0 = lambda_0;
        opts.token_weight = token_weight;
        opts.low_mem = low_mem;
        opts.threads = threads;
        opts.skip_preflight = skip_preflight;

        if dry_run {
            let plan = width_ridge_dry_run_path(&input, &calib, &opts).unwrap_or_else(|e| fail_err(e));
            println!("{}", plan.to_json_line());
            return;
        }
        rustymetal::gguf_write::install_interrupt_handler();
        let tracer = trace_peak_mem.then(PeakMemTracer::start);
        let dev = if cpu { Device::Cpu } else { Device::Gpu };
        let report = width_ridge_path(&input, &output, &calib, dev, &opts).unwrap_or_else(|e| fail_err(e));
        if let Some(tr) = tracer {
            eprintln!("{}", tr.finish().summary_line());
        }
        eprintln!("{IMATRIX_INVALIDATION_WARNING}");
        println!(
            "width-ridge: kept {}/{} d_ff across {}/{} dense MLP layer(s) ({} tokens, strip={}, {} sliced, {} copied) -> {}",
            report.new_d_ff,
            report.old_d_ff,
            report.dense_layers_pruned,
            report.total_layers,
            report.usable_tokens,
            report.gram_strip_rows,
            report.sliced_tensors,
            report.copied_tensors,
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
