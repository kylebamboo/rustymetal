//! `rustymetal prune` subcommand implementation.

use rustymetal::preflight::PeakMemTracer;
use rustymetal::prune::fold_gates::{FoldOptions, fold_gates_path};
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

const SUB_USAGE: &str = "usage: prune strip-vision|reap-collect|reap-slice|width-ridge|fold-gates";
const STRIP_USAGE: &str = "usage: prune strip-vision --input <hf-dir> --output <out-dir>";
const REAP_COLLECT_USAGE: &str = "usage: prune reap-collect --model <gguf|hf-dir> --calib <file.txt> --output <reap.json> [--ctx N] [--max-tokens N] [--token-weight none|post-norm]";
const REAP_SLICE_USAGE: &str = "usage: prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K] [--allow-unnormalized-softmax]";
const WIDTH_RIDGE_USAGE: &str = "usage: prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> (--keep-d-ff N | --prune-ratio F) [--lambda0 F] [--token-weight none|post-norm] [--low-mem] [--threads N] [--trace-peak-mem] [--dry-run]";

const HELP: &str = "\
rustymetal prune — Structural model pruning CLI

usage:
  rustymetal prune <subcommand> [options]

subcommands:
  strip-vision   Strip multimodal vision/audio towers, unwrap language_model prefixes & promote text_config
  reap-collect   Collect bit-exact T0 REAP MoE calibration statistics (ExecMode::Exact)
  reap-slice     Zero-dequant raw-byte MoE expert slicing for GGUF and HF Safetensors checkpoints
  fold-gates     Fold pre-output attention gates with an Exact-mode KL canary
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
  rustymetal prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K] [--allow-unnormalized-softmax]

options:
  --input <gguf|hf-dir>         Input MoE GGUF file or Hugging Face safetensors directory (required)
  --reap <reap.json>            rustymetal.reap/1 JSON calibration file from reap-collect (required)
  --output <out.gguf|dir>       Output .gguf file or new HF directory (required; atomic commit)
  --keep-experts <N>            Routed experts kept per MoE block (required; multiple of n_group)
  --criterion <CRIT>            Scoring rule: reap-mean | reap-mass (default: reap-mean)
  --top-k <K>                   Override expert_used_count / num_experts_per_tok (default: model top_k)
  --allow-unnormalized-softmax  Allow slicing unnormalized softmax routers (norm_topk_prob == false) with warning
  -h, --help                    Print this help and exit";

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
        "fold-gates" => run_fold_gates(&args[1..]),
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
    let mut allow_unnormalized_softmax = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--allow-unnormalized-softmax" {
            allow_unnormalized_softmax = true;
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
        allow_unnormalized_softmax,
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

const FOLD_GATES_HELP: &str = "\
rustymetal prune fold-gates — Fold pre-output attention gates

Supports Muse-Glimmer and MiniCPM 5 GGUF and Qwen3.5 HF Safetensors.

usage:
  rustymetal prune fold-gates <model> --calib <file> [--out <path>] [options]

options:
  --out <path>        Output GGUF file or new Safetensors directory (required unless --dry-run)
  --calib <file>      UTF-8 calibration text
  --max-kl <F>        Maximum cumulative mean token KL in nats (default: 0.02)
  --max-layer-kl <F>  Maximum increase in mean token KL per accepted layer (default: 0.005)
  --max-layers <N>    Try at most N layers, in order of increasing gate variance
  --dry-run           Calibrate and report trials without writing a checkpoint
  --dequant-ok        Permit dequantizing a folded output projection
  -h, --help          Print this help and exit";

fn run_fold_gates(args: &[String]) {
    if args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        println!("{FOLD_GATES_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{FOLD_GATES_HELP}");
        std::process::exit(2)
    };
    let fail = |e: Error| -> ! {
        match e {
            Error::InvalidArgument(message) => {
                eprintln!("{message}");
                std::process::exit(2)
            }
            Error::Unsupported(message) => {
                eprintln!("{message}");
                std::process::exit(1)
            }
            other => fail_err(other),
        }
    };
    let Some(input) = args.first().filter(|s| !s.starts_with('-')) else { usage() };
    let mut out = None;
    let mut calib = None;
    let mut opts = FoldOptions::default();
    let mut it = args[1..].iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--dry-run" => opts.dry_run = true,
            "--dequant-ok" => opts.dequant_ok = true,
            _ => {
                let (flag, value) = arg.split_once('=').unwrap_or_else(|| (arg, it.next().unwrap_or_else(|| usage())));
                if value.is_empty() || value.starts_with("--") {
                    usage();
                }
                match flag {
                    "--out" => out = Some(PathBuf::from(value)),
                    "--calib" => calib = Some(PathBuf::from(value)),
                    "--max-kl" => opts.limits.cumulative = value.parse().unwrap_or(f64::NAN),
                    "--max-layer-kl" => opts.limits.per_layer = value.parse().unwrap_or(f64::NAN),
                    "--max-layers" => opts.max_layers = Some(value.parse().unwrap_or_else(|_| usage())),
                    _ => usage(),
                }
            }
        }
    }
    opts.limits.validate().unwrap_or_else(|e| fail(e));
    let calib = calib.unwrap_or_else(|| usage());
    rustymetal::gguf_write::install_interrupt_handler();
    let device = if cfg!(target_os = "macos") { Device::Gpu } else { Device::Cpu };
    let trials = fold_gates_path(std::path::Path::new(input), out.as_deref(), &calib, device, opts)
        .unwrap_or_else(|e| fail(e));
    for trial in &trials {
        let state = if trial.kl.accepted { "accepted" } else { "rolled back" };
        println!("layer {}: {state}, variance {:.6e}, Delta KL {:.6e}, cumulative KL {:.6e}",
            trial.layer, trial.variance, trial.kl.delta, trial.kl.cumulative);
    }
    let accepted = trials.iter().filter(|t| t.kl.accepted).count();
    println!("prune fold-gates: accepted {accepted}/{} candidate layer(s)", trials.len());
}
