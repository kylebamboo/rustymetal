//! `rustymetal extent` subcommand implementation (`init`, `cache-teacher`, `step`, `exam`, `seal`, `compact`).
//!
//! Exit code contract (`approved-spec.md` §0, §5, §6):
//! - `0 | 10 | 20 | 30`: 1-line compact JSON receipt on `stdout` (`schema: "rustymetal.extent/1"`),
//!   diagnostics/warnings on `stderr`.
//! - `1 | 2`: error message on `stderr` only (NO JSON receipt on `stdout`).

use rustymetal::extent::{
    ANCHOR_PROBE_COUNT, DEFAULT_MIN_DOC_RECALL, DEFAULT_MIN_EXAM_SCORE, EXIT_ERROR,
    EXIT_EXAM_FAILED, EXIT_USAGE_OR_FP, ExtentCliArgs, ExtentInitOptions, ExtentSealOptions,
    ExtentStepOptions, MAX_INDEX_CARD_BYTES, SealQuantPolicy, cache_teacher_doc,
    classify_error_exit_code, cli::{parse_extent_bool_flag, parse_extent_flag}, estimate_core_fds, init_extent_workspace,
    is_valid_extent_id, mount_extents_onto_model, parse_exam_probes_jsonl, run_extent_exam,
    run_extent_step, seal_extent_workspace,
};
use rustymetal::gguf::Gguf;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, ExecMode, MatmulImpl, Result};
use std::path::{Path, PathBuf};

const SUB_USAGE: &str = "usage: extent init|cache-teacher|step|exam|seal|compact [options]";

const HELP: &str = "\
rustymetal extent — Sparse MoE Auto-Extents CLI

usage:
  rustymetal extent <subcommand> [options]

subcommands:
  init           Initialize a .extent.open/ staging workspace with step-0 anchor verification
  cache-teacher  Build an Exact-tier RMTCACHE v1 sparse top-64 + tail teacher cache for one doc
  step           Run LEGO + 65-way KL + anchor training step with T0 Core-drift exit-30 rollback
  exam           Run closed-book greedy recall probes (temp=0, seed=0, Exact; exit 0 | 20)
  seal           Quantize & atomically seal .extent.open/ into a GGUF v3 .extent.gguf sidecar
  compact        REAP-guided REM compaction of sealed .extent.gguf sidecars (--no-heal | --heal)

Run `rustymetal extent <subcommand> --help` for subcommand options.";

const INIT_HELP: &str = "\
rustymetal extent init — Initialize a .extent.open/ staging workspace

usage:
  rustymetal extent init --model <path> --workspace <dir> --layers <L0..L1> [--experts-per-layer <N>] [options]

options:
  -m, --model <path>          Core MoE GGUF file or HF safetensors directory (required)
  --workspace <dir>           Target .extent.open/ staging workspace directory (required)
  --id <id>                   Extent identifier [a-z0-9_-]{1,64} (default: workspace stem)
  --layers <L0..L1|L0,L1>     Target MoE layer range (inclusive L0..L1 or comma list, required)
  --experts-per-layer <N>     Open experts added per target layer >= 1 (default: 1)
  --seal-at-docs <N>          Document count threshold for ready exit 0 vs staged exit 10 (default: 5)
  --anchors <file>            Optional 16-line anchor probes text file (default: built-in 16 probes)
  --index-card <text>         Optional extent.index_card metadata string (<= 16 KiB)
  --no-prefix-cache           Bypass Gemma 4 YOCO prefix-cache boundary check
  --allow-t2-quant-backward   Allow T2 scalar GgufMatmulT backward on additional GGUF Core formats
  --seed <u64>                Deterministic RNG seed for expert init (default: 42)
  --cpu                       Run on pure-Rust CPU reference stream (0-ULP identical to GPU)
  -h, --help                  Print this help and exit";

const CACHE_TEACHER_HELP: &str = "\
rustymetal extent cache-teacher — Cache Exact-tier sparse top-64 + tail teacher distributions

usage:
  rustymetal extent cache-teacher --model <path> --workspace <dir> --doc <file> --doc-id <id> [options]

options:
  -m, --model <path>          Core MoE model path (required)
  --workspace <dir>           .extent.open/ staging workspace directory (required)
  --doc <file>                UTF-8 source document file (required)
  --doc-id <id>               Stable document identifier (required)
  --top-k <K>                 Teacher top-K vocabulary entries (must be 64 in v1; default: 64)
  --ctx <N>                   Optional maximum context tokens per document (>= 1)
  --fast                      Refused: cache-teacher requires ExecMode::Exact (exit 2)
  --cpu                       Run on pure-Rust CPU reference stream
  -h, --help                  Print this help and exit";

const STEP_HELP: &str = "\
rustymetal extent step — Train open experts with LEGO + 65-way KL + T0 exit-30 drift guards

usage:
  rustymetal extent step --model <path> --workspace <dir> [options]

options:
  -m, --model <path>          Core MoE model path (required)
  --workspace <dir>           .extent.open/ staging workspace directory (required)
  --doc-id <id>               Cached document ID to train on (repeatable; default: all cached)
  --epochs <N>                Epochs per step >= 1 (default: 1)
  --lr <F>                    AdamW learning rate (default: 1e-4)
  --weight-decay <F>          AdamW decoupled weight decay (default: 0.0)
  --lambda-margin <F>         Pre-top-k LEGO margin weight (default: 0.0625)
  --lambda-feat <F>           Anchor feature MSE weight (default: 0.125)
  --lambda-router <F>         Anchor router JS weight (default: 0.125)
  --max-kl <F>                T0 Core-drift KL cap (default: 0.08)
  --max-ppl-rel <F>           T0 Core-drift relative PPL cap (default: 0.01)
  --max-router-tv <F>         T0 Core-drift router TV cap (default: 0.10)
  --min-router-jaccard <F>    T0 Core-drift minimum router Jaccard (default: 0.80)
  --max-router-js <F>         Optional hard cap on router JS (advisory if omitted)
  --grad-checkpoint <N>       Activation checkpoint layer interval (default: 1)
  --l-start <L>               Prefix-cache split layer (default: first target layer)
  --no-prefix-cache           Disable 0..L_start RMSTREAM v1 prefix cache
  --allow-t2-quant-backward   Allow T2 scalar GgufMatmulT backward on additional GGUF Core formats
  --fast-train                Opt-in GPU T1 simdgroup_matrix dX VJP for Q4_K/Q4_0/MXFP4 Cores
  --skip-preflight            Skip Stream #4 resident RAM preflight refusal
  --trace-peak-mem            Sample PeakMemTracer and log summary on stderr
  --offload-optimizer         Refused: Stream #4 optimizer state must remain resident
  --run-exam                  Run closed-book exam immediately after a passing step
  --probes <file.jsonl>       Probe JSONL file for --run-exam (requires --run-exam)
  --min-doc-recall <F>        Per-document recall floor for --run-exam (default: 0.80)
  --min-exam-score <F>        Overall exam score floor for --run-exam (default: 0.85)
  --fast                      Refused: step requires ExecMode::Exact (exit 2)
  --cpu                       Run on pure-Rust CPU reference stream
  -h, --help                  Print this help and exit";

const EXAM_HELP: &str = "\
rustymetal extent exam — Closed-book greedy recall exam (temp=0, seed=0, Exact)

usage:
  rustymetal extent exam --model <path> (--workspace <dir> | --extent <file> | --extent-dir <dir>) --probes <file.jsonl> [options]

options:
  -m, --model <path>          Core MoE model path (required)
  --workspace <dir>           .extent.open/ staging workspace to evaluate & record exam result
  --extent <file>             Sealed .extent.gguf sidecar to mount (repeatable)
  --extent-dir <dir>          Directory of *.extent.gguf sidecars to mount (repeatable)
  --allow-quant-transfer      Allow mounting extents on a differently-quantized Core via core_compat_sha256
  --probes <file.jsonl>       JSONL recall probes file (required)
  --min-doc-recall <F>        Per-document recall floor (default: 0.80)
  --min-exam-score <F>        Overall exam score floor (default: 0.85)
  --max-tokens <N>            Default max greedy tokens per probe >= 1 (default: 32)
  --fast                      Refused: exam requires ExecMode::Exact (exit 2)
  --cpu                       Run on pure-Rust CPU reference stream
  -h, --help                  Print this help and exit";

const SEAL_HELP: &str = "\
rustymetal extent seal — Seal .extent.open/ into an atomic GGUF v3 .extent.gguf sidecar

usage:
  rustymetal extent seal --model <path> --workspace <dir> --output <file.extent.gguf> [options]

options:
  -m, --model <path>          Core MoE model path (required)
  --workspace <dir>           .extent.open/ staging workspace directory (required)
  --output <file>             Destination .extent.gguf file path (required)
  --quant <POLICY>            Quant policy: auto|bf16|f16|f32|q8_0|q4_k|q6_k|q4_0|mxfp4 (default: auto)
  --imatrix                   Collect local staging-only ScatterAddRows imatrix under Exact
  --allow-unexamined          Allow sealing without a passing exam for the current step_seq
  --target-core <gguf>        Optional target Core GGUF for --quant auto type matching & core_fingerprint_sha256 binding
  --cpu                       Run on pure-Rust CPU reference stream
  -h, --help                  Print this help and exit";

fn fail_usage(msg: impl AsRef<str>) -> ! {
    eprintln!("{}", msg.as_ref());
    std::process::exit(EXIT_USAGE_OR_FP)
}

fn require_non_empty<'a>(flag: &str, val: &'a str) -> &'a str {
    if val.is_empty() {
        fail_usage(format!("{flag} needs a non-empty value"));
    }
    val
}

fn validate_unit_prob(cmd: &str, flag: &str, v: f64) {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        fail_usage(format!("extent {cmd}: {flag} must be finite in [0, 1]"));
    }
}

fn fail_err(e: Error) -> ! {
    if e == Error::Interrupted {
        eprintln!("{e}");
        rustymetal::gguf_write::reraise_interrupt_signal();
        std::process::exit(1);
    }
    let code = classify_error_exit_code(&e);
    eprintln!("{e}");
    std::process::exit(code)
}

fn load_model_exact(path: &Path, dev: Device) -> Result<(LlamaModel, Tokenizer)> {
    if path.is_file() {
        let g = Gguf::open(path, dev)?;
        let tok = Tokenizer::from_gguf(&g)?;
        let mut m = g.load_model()?;
        m.exec_mode = ExecMode::Exact;
        m.matmul_impl = MatmulImpl::Exact;
        Ok((m, tok))
    } else {
        let mut m = LlamaModel::load(path, dev)?;
        m.exec_mode = ExecMode::Exact;
        m.matmul_impl = MatmulImpl::Exact;
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        Ok((m, tok))
    }
}

fn parse_layers_spec(spec: &str) -> Result<Vec<u32>> {
    if let Some((a, b)) = spec.split_once("..") {
        let (lo, hi_s) = (
            a.parse::<u32>().map_err(|_| Error::InvalidArgument(format!("bad --layers {spec:?}")))?,
            b.strip_prefix('=').unwrap_or(b),
        );
        let hi = hi_s.parse::<u32>().map_err(|_| Error::InvalidArgument(format!("bad --layers {spec:?}")))?;
        if hi < lo {
            return Err(Error::InvalidArgument(format!("bad --layers range {spec:?}")));
        }
        return Ok((lo..=hi).collect());
    }
    spec.split(',')
        .map(|p| p.trim().parse::<u32>().map_err(|_| Error::InvalidArgument(format!("bad --layers {spec:?}"))))
        .collect()
}

fn default_extent_id(ws: &Path) -> String {
    let raw = ws.file_name().and_then(|n| n.to_str()).unwrap_or("extent");
    let stem = raw.trim_end_matches(".extent.open").trim_matches('.');
    let clean: String = stem
        .chars()
        .map(|c| {
            let l = c.to_ascii_lowercase();
            if l.is_ascii_lowercase() || l.is_ascii_digit() || l == '_' || l == '-' { l } else { '_' }
        })
        .take(64)
        .collect();
    if clean.is_empty() { "extent".into() } else { clean }
}

pub fn run_cli(args: Vec<String>) {
    let Some(sub) = args.first() else {
        println!("{HELP}");
        return;
    };
    match sub.as_str() {
        "-h" | "--help" => println!("{HELP}"),
        "init" => run_init(&args[1..]),
        "cache-teacher" => run_cache_teacher(&args[1..]),
        "step" => run_step(&args[1..]),
        "exam" => run_exam(&args[1..]),
        "seal" => run_seal(&args[1..]),
        "compact" => super::extent_compact::run_compact(&args[1..]),
        _ => {
            eprintln!("{SUB_USAGE}");
            std::process::exit(EXIT_USAGE_OR_FP);
        }
    }
}

fn run_init(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{INIT_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{INIT_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };
    let (mut model_path, mut workspace, mut id, mut layers_spec) = (None, None, None, None);
    let (mut experts_per_layer, mut seal_at_docs, mut seed) = (1u32, 5u32, 42u64);
    let (mut anchors_path, mut index_card) = (None::<PathBuf>, String::new());
    let (mut no_prefix_cache, mut allow_t2_quant_backward, mut cpu) = (false, false, false);

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--no-prefix-cache" => { no_prefix_cache = true; continue; }
            "--allow-t2-quant-backward" => { allow_t2_quant_backward = true; continue; }
            "--cpu" => { cpu = true; continue; }
            _ => {}
        }
        let (flag, val) = match arg.split_once('=') {
            Some(pair) => pair,
            None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
        };
        match flag {
            "-m" | "--model" => model_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--workspace" => workspace = Some(PathBuf::from(require_non_empty(flag, val))),
            "--id" => id = Some(require_non_empty(flag, val).to_owned()),
            "--layers" => layers_spec = Some(require_non_empty(flag, val).to_owned()),
            "--experts-per-layer" => experts_per_layer = val.parse().unwrap_or_else(|_| usage()),
            "--seal-at-docs" => seal_at_docs = val.parse().unwrap_or_else(|_| usage()),
            "--anchors" => anchors_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--index-card" => index_card = val.to_owned(),
            "--seed" => seed = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    let (Some(model_path), Some(workspace), Some(layers_spec)) = (model_path, workspace, layers_spec) else {
        usage()
    };
    if experts_per_layer == 0 {
        fail_usage("extent init: --experts-per-layer must be >= 1");
    }
    if index_card.len() > MAX_INDEX_CARD_BYTES {
        fail_usage(format!(
            "extent init: --index-card exceeds {MAX_INDEX_CARD_BYTES} bytes (got {})",
            index_card.len()
        ));
    }
    let extent_id = id.unwrap_or_else(|| default_extent_id(&workspace));
    if !is_valid_extent_id(&extent_id) {
        fail_usage(format!(
            "extent init: invalid extent_id {extent_id:?} (expected [a-z0-9_-]{{1,64}})"
        ));
    }
    let layers = parse_layers_spec(&layers_spec).unwrap_or_else(|e| fail_err(e));
    let anchor_probes: Vec<String> = if let Some(ap) = anchors_path {
        let text = std::fs::read_to_string(&ap).unwrap_or_else(|e| fail_err(Error::Io(format!("{}: {e}", ap.display()))));
        let lines: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
        if lines.len() != ANCHOR_PROBE_COUNT {
            fail_usage(format!(
                "extent init: expected {ANCHOR_PROBE_COUNT} anchor probes, got {}",
                lines.len()
            ));
        }
        lines
    } else {
        Vec::new()
    };
    rustymetal::gguf_write::install_interrupt_handler();
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let (mut model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
    let opts = ExtentInitOptions {
        extent_id,
        layers,
        experts_per_layer,
        seal_at_docs,
        anchor_probes,
        index_card,
        no_prefix_cache,
        allow_t2_quant_backward,
        seed,
    };
    let receipt = init_extent_workspace(&mut model, &model_path, &tok, &workspace, &opts)
        .unwrap_or_else(|e| fail_err(e));
    println!("{}", receipt.to_json_line());
}

fn run_cache_teacher(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{CACHE_TEACHER_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{CACHE_TEACHER_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };
    let (mut model_path, mut workspace, mut doc_path, mut doc_id) = (None, None, None, None);
    let (mut top_k, mut ctx, mut fast, mut cpu) = (64usize, None, false, false);

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--fast" => { fast = true; continue; }
            "--cpu" => { cpu = true; continue; }
            _ => {}
        }
        let (flag, val) = match arg.split_once('=') {
            Some(pair) => pair,
            None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
        };
        match flag {
            "-m" | "--model" => model_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--workspace" => workspace = Some(PathBuf::from(require_non_empty(flag, val))),
            "--doc" => doc_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--doc-id" => doc_id = Some(require_non_empty(flag, val).to_owned()),
            "--top-k" => top_k = val.parse().unwrap_or_else(|_| usage()),
            "--ctx" => ctx = Some(val.parse().unwrap_or_else(|_| usage())),
            _ => usage(),
        }
    }
    if fast {
        fail_usage("extent cache-teacher requires ExecMode::Exact (T2)");
    }
    if top_k != 64 {
        fail_usage("extent cache-teacher: --top-k must be 64 in RMTCACHE v1");
    }
    if ctx == Some(0) {
        fail_usage("extent cache-teacher: --ctx must be >= 1");
    }
    let (Some(model_path), Some(workspace), Some(doc_path), Some(doc_id)) = (model_path, workspace, doc_path, doc_id) else {
        usage()
    };
    let raw_utf8 = std::fs::read_to_string(&doc_path)
        .unwrap_or_else(|e| fail_err(Error::Io(format!("{}: {e}", doc_path.display()))));
    rustymetal::gguf_write::install_interrupt_handler();
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let (model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
    let receipt = cache_teacher_doc(&model, &model_path, &tok, &workspace, &doc_id, &raw_utf8, ctx, &[])
        .unwrap_or_else(|e| fail_err(e));
    println!("{}", receipt.to_json_line());
}

fn run_step(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{STEP_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{STEP_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };
    let (mut model_path, mut workspace) = (None, None);
    let mut opts = ExtentStepOptions::default();
    let (mut fast, mut cpu, mut trace_peak_mem, mut run_exam_after) = (false, false, false, false);
    let mut probes_path: Option<PathBuf> = None;
    let (mut min_doc_recall, mut min_exam_score) = (DEFAULT_MIN_DOC_RECALL, DEFAULT_MIN_EXAM_SCORE);
    let (mut saw_min_doc_recall, mut saw_min_exam_score) = (false, false);

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--no-prefix-cache" => { opts.no_prefix_cache = true; continue; }
            "--allow-t2-quant-backward" => { opts.allow_t2_quant_backward = true; continue; }
            "--fast-train" => { opts.fast_train = true; continue; }
            "--skip-preflight" => { opts.skip_preflight = true; continue; }
            "--trace-peak-mem" => { trace_peak_mem = true; continue; }
            "--offload-optimizer" => { opts.optimizer_offload_requested = true; continue; }
            "--run-exam" => { run_exam_after = true; continue; }
            "--fast" => { fast = true; continue; }
            "--cpu" => { cpu = true; continue; }
            _ => {}
        }
        let (flag, val) = match arg.split_once('=') {
            Some(pair) => pair,
            None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
        };
        match flag {
            "-m" | "--model" => model_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--workspace" => workspace = Some(PathBuf::from(require_non_empty(flag, val))),
            "--doc-id" => opts.doc_ids.push(require_non_empty(flag, val).to_owned()),
            "--epochs" => opts.epochs = val.parse().unwrap_or_else(|_| usage()),
            "--lr" => opts.lr = val.parse().unwrap_or_else(|_| usage()),
            "--weight-decay" => opts.weight_decay = val.parse().unwrap_or_else(|_| usage()),
            "--lambda-margin" => opts.lambda_margin = val.parse().unwrap_or_else(|_| usage()),
            "--lambda-feat" => opts.lambda_feat = val.parse().unwrap_or_else(|_| usage()),
            "--lambda-router" => opts.lambda_router = val.parse().unwrap_or_else(|_| usage()),
            "--max-kl" => opts.drift.max_kl = val.parse().unwrap_or_else(|_| usage()),
            "--max-ppl-rel" => opts.drift.max_ppl_rel = val.parse().unwrap_or_else(|_| usage()),
            "--max-router-tv" => opts.drift.max_router_tv = val.parse().unwrap_or_else(|_| usage()),
            "--min-router-jaccard" => opts.drift.min_router_jaccard = val.parse().unwrap_or_else(|_| usage()),
            "--max-router-js" => opts.drift.max_router_js = Some(val.parse().unwrap_or_else(|_| usage())),
            "--grad-checkpoint" => opts.grad_checkpoint = val.parse().unwrap_or_else(|_| usage()),
            "--l-start" => opts.l_start_override = Some(val.parse().unwrap_or_else(|_| usage())),
            "--probes" => probes_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--min-doc-recall" => {
                min_doc_recall = val.parse().unwrap_or_else(|_| usage());
                saw_min_doc_recall = true;
            }
            "--min-exam-score" => {
                min_exam_score = val.parse().unwrap_or_else(|_| usage());
                saw_min_exam_score = true;
            }
            _ => usage(),
        }
    }
    if fast {
        fail_usage("extent step requires ExecMode::Exact (T2)");
    }
    if opts.fast_train && cpu {
        fail_usage("extent step: --fast-train requires Device::Gpu (cannot be combined with --cpu)");
    }
    if opts.optimizer_offload_requested {
        eprintln!("extent: REFUSED: optimizer state offload/swapping is unsupported (Stream #4 must remain resident)");
        std::process::exit(EXIT_ERROR);
    }
    let (Some(model_path), Some(workspace)) = (model_path, workspace) else { usage() };
    if opts.epochs == 0 {
        fail_usage("extent step: --epochs must be >= 1");
    }
    for (name, val) in [
        ("--lr", opts.lr),
        ("--weight-decay", opts.weight_decay),
        ("--lambda-margin", opts.lambda_margin),
        ("--lambda-feat", opts.lambda_feat),
        ("--lambda-router", opts.lambda_router),
    ] {
        if !val.is_finite() || val < 0.0 {
            fail_usage(format!("extent step: {name} must be finite >= 0"));
        }
    }
    if let Err(e) = opts.drift.validate() {
        fail_err(e);
    }
    if opts.no_prefix_cache && opts.l_start_override.is_some() {
        fail_usage("extent step: --l-start cannot be combined with --no-prefix-cache");
    }
    let pre_parsed_probes = if run_exam_after {
        let Some(ref pp) = probes_path else {
            fail_usage("extent step: --run-exam requires --probes <file.jsonl>");
        };
        validate_unit_prob("step", "--min-doc-recall", min_doc_recall);
        validate_unit_prob("step", "--min-exam-score", min_exam_score);
        Some(parse_exam_probes_jsonl(pp, 32).unwrap_or_else(|e| fail_err(e)))
    } else {
        if probes_path.is_some() || saw_min_doc_recall || saw_min_exam_score {
            fail_usage("extent step: --probes, --min-doc-recall, and --min-exam-score require --run-exam");
        }
        None
    };
    rustymetal::gguf_write::install_interrupt_handler();
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let mut tracer = trace_peak_mem.then(PeakMemTracer::start);
    let (mut model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
    let mut outcome = run_extent_step(&mut model, &model_path, &tok, &workspace, &opts)
        .unwrap_or_else(|e| fail_err(e));
    for w in &outcome.warnings {
        eprintln!("{w}");
    }
    if let Some(ref rb) = outcome.rollback_stderr {
        eprintln!("{rb}");
    }
    if !outcome.receipt.rolled_back
        && let Some(ref probes) = pre_parsed_probes
    {
        let (exam_rec, exam_err) = run_extent_exam(
            &model, &tok, Some(&workspace), None, probes, min_doc_recall, min_exam_score,
        )
        .unwrap_or_else(|e| fail_err(e));
        if let Some(msg) = exam_err {
            eprintln!("{msg}");
            outcome.receipt.status = "exam_failed".into();
            outcome.receipt.exit_code = EXIT_EXAM_FAILED;
            outcome.receipt.failing_doc_ids = exam_rec.failing_doc_ids;
        }
    }
    if let Some(t) = tracer.take() {
        let sum = t.finish();
        eprintln!(
            "extent step peak-mem: peak_wired={} B peak_metal={} B",
            sum.peak_wired_bytes, sum.peak_metal_alloc_bytes
        );
    }
    println!("{}", outcome.receipt.to_json_line());
    std::process::exit(outcome.receipt.exit_code);
}

fn run_exam(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{EXAM_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{EXAM_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };
    let (mut model_path, mut workspace, mut probes_path) = (None, None, None);
    let mut ext_args = ExtentCliArgs::default();
    let (mut min_doc_recall, mut min_exam_score, mut max_tokens) =
        (DEFAULT_MIN_DOC_RECALL, DEFAULT_MIN_EXAM_SCORE, 32usize);
    let (mut fast, mut cpu) = (false, false);

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--fast" => { fast = true; continue; }
            "--cpu" => { cpu = true; continue; }
            _ if parse_extent_bool_flag(arg.as_str(), &mut ext_args) => continue,
            _ => {}
        }
        let (flag, val) = match arg.split_once('=') {
            Some(pair) => pair,
            None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
        };
        match flag {
            "-m" | "--model" => model_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--workspace" => workspace = Some(PathBuf::from(require_non_empty(flag, val))),
            "--extent" | "--extent-dir" => {
                if let Err(msg) = parse_extent_flag(flag, val.to_owned(), &mut ext_args) {
                    fail_usage(msg);
                }
            }
            "--probes" => probes_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--min-doc-recall" => min_doc_recall = val.parse().unwrap_or_else(|_| usage()),
            "--min-exam-score" => min_exam_score = val.parse().unwrap_or_else(|_| usage()),
            "--max-tokens" => max_tokens = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    if fast {
        fail_usage("extent exam requires ExecMode::Exact (T2)");
    }
    let (Some(model_path), Some(probes_path)) = (model_path, probes_path) else { usage() };
    if workspace.is_none() && ext_args.is_empty() {
        fail_usage("extent exam: requires one of --workspace, --extent, or --extent-dir");
    }
    if workspace.is_some() && !ext_args.is_empty() {
        fail_usage("extent exam: --workspace cannot be combined with --extent or --extent-dir");
    }
    if ext_args.allow_quant_transfer && ext_args.is_empty() {
        fail_usage("extent exam: --allow-quant-transfer requires --extent or --extent-dir");
    }
    if max_tokens == 0 {
        fail_usage("extent exam: --max-tokens must be >= 1");
    }
    validate_unit_prob("exam", "--min-doc-recall", min_doc_recall);
    validate_unit_prob("exam", "--min-exam-score", min_exam_score);
    let probes = parse_exam_probes_jsonl(&probes_path, max_tokens).unwrap_or_else(|e| fail_err(e));
    rustymetal::gguf_write::install_interrupt_handler();
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let (mut model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
    let mut _mounted_guard = None;
    let mut ext_id_override = None;
    if !ext_args.is_empty() {
        let core_fds = estimate_core_fds(&model_path, 0);
        let mounted = mount_extents_onto_model(&mut model, &model_path, &ext_args, core_fds, None)
            .unwrap_or_else(|e| fail_err(e));
        for w in &mounted.warnings { eprintln!("{w}"); }
        for info in &mounted.infos { eprintln!("{info}"); }
        ext_id_override = mounted.summary.extents.first().map(|e| e.id.clone());
        _mounted_guard = Some(mounted);
    }
    let (receipt, stderr_msg) = run_extent_exam(
        &model,
        &tok,
        workspace.as_deref(),
        ext_id_override.as_deref(),
        &probes,
        min_doc_recall,
        min_exam_score,
    )
    .unwrap_or_else(|e| fail_err(e));
    if let Some(msg) = stderr_msg {
        eprintln!("{msg}");
    }
    println!("{}", receipt.to_json_line());
    std::process::exit(receipt.exit_code);
}

fn run_seal(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{SEAL_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{SEAL_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };
    let (mut model_path, mut workspace, mut output) = (None, None, None);
    let mut opts = ExtentSealOptions::default();
    let mut cpu = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--imatrix" => { opts.use_imatrix = true; continue; }
            "--allow-unexamined" => { opts.allow_unexamined = true; continue; }
            "--cpu" => { cpu = true; continue; }
            _ => {}
        }
        let (flag, val) = match arg.split_once('=') {
            Some(pair) => pair,
            None => (arg.as_str(), it.next().map(String::as_str).unwrap_or_else(|| usage())),
        };
        match flag {
            "-m" | "--model" => model_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--workspace" => workspace = Some(PathBuf::from(require_non_empty(flag, val))),
            "--output" => output = Some(PathBuf::from(require_non_empty(flag, val))),
            "--quant" => opts.quant = SealQuantPolicy::parse(val).unwrap_or_else(|e| fail_err(e)),
            "--target-core" => opts.target_core_path = Some(PathBuf::from(require_non_empty(flag, val))),
            _ => usage(),
        }
    }
    let (Some(model_path), Some(workspace), Some(output)) = (model_path, workspace, output) else {
        usage()
    };
    rustymetal::gguf_write::install_interrupt_handler();
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let (model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
    let (receipt, warnings) = seal_extent_workspace(&model, &model_path, &tok, &workspace, &output, &opts)
        .unwrap_or_else(|e| fail_err(e));
    for w in &warnings {
        eprintln!("{w}");
    }
    println!("{}", receipt.to_json_line());
}
