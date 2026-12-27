//! `rustymetal extent compact` CLI parser and runner (`approved-spec.md` §§3.4, 5–6).
//!
//! Exit code contract:
//! - `0 | 30`: 1-line compact JSON receipt on `stdout` (`schema: "rustymetal.extent/1"`),
//!   warnings/rollback diagnostics on `stderr`.
//! - `1 | 2`: error message on `stderr` only (NO JSON receipt on `stdout`).

use rustymetal::extent::{
    ANCHOR_PROBE_COUNT, CompactCriterion, EXIT_USAGE_OR_FP, ExtentCliArgs, ExtentCompactOptions,
    MAX_INDEX_CARD_BYTES, SealQuantPolicy, classify_error_exit_code, cli::parse_extent_flag,
    compact_extents, compact_extents_no_heal_raw, is_valid_extent_id, open_nofollow_regular,
    parse_compact_scores_json, precheck_compact_headers, scan_extent_dir,
};
use rustymetal::gguf::Gguf;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, ExecMode, MatmulImpl, Result};
use std::io::Read as _;
use std::path::{Path, PathBuf};

const COMPACT_HELP: &str = "\
rustymetal extent compact — REAP-guided REM compaction of sealed .extent.gguf sidecars

usage:
  rustymetal extent compact --model <path> (--extent <file> | --extent-dir <dir>)... --keep-experts <M> --output <file.extent.gguf> [options]

options:
  -m, --model <path>          Core MoE GGUF file or HF safetensors directory (required)
  --extent <file>             Input sealed .extent.gguf sidecar (repeatable)
  --extent-dir <dir>          Directory of *.extent.gguf sidecars (repeatable)
  --keep-experts <M>          Target compacted experts per layer (1 <= M < E_old; required)
  --output <file>             Destination compacted .extent.gguf path (required)
  --id <id>                   Compacted extent.id [a-z0-9_-]{1,64} (default: output stem)
  --no-heal                   Raw-byte homogeneous slice without dequant/heal (default)
  --heal                      Dequantize M_L to BF16, anchor-distill heal vs frozen inputs, re-imatrix & seal
  --scores <file.json>        Precomputed T0 REAP scores JSON (enables zero-Metal-alloc --no-heal)
  --criterion <MODE>          REAP score criterion: reap-mean|reap-mass (default: reap-mean)
  --calib <file>              Optional UTF-8 calibration/replay text file (lines used with anchor probes)
  --anchors <file>            Optional 16-line anchor probes text file (default: first input's anchors)
  --index-card <text>         Optional extent.index_card metadata string (<= 16 KiB)
  --quant <POLICY>            --heal seal quant policy: auto|bf16|f16|f32|q8_0|q4_k|q6_k|q4_0|mxfp4 (default: auto)
  --imatrix                   Collect local ScatterAddRows imatrix during --heal seal (default with --heal)
  --no-imatrix                Disable local imatrix during --heal seal
  --epochs <N>                --heal anchor-distillation epochs >= 1 (default: 1)
  --lr <F>                    --heal AdamW learning rate (default: 1e-4)
  --weight-decay <F>          --heal AdamW decoupled weight decay (default: 0.0)
  --lambda-feat <F>           --heal anchor feature MSE weight (default: 0.125)
  --lambda-router <F>         --heal anchor router JS weight (default: 0.125)
  --max-kl <F>                --heal T0 Core-drift KL cap (default: 0.08)
  --max-ppl-rel <F>           --heal T0 Core-drift relative PPL cap (default: 0.01)
  --max-router-tv <F>         --heal T0 Core-drift router TV cap (default: 0.10)
  --min-router-jaccard <F>    --heal T0 Core-drift minimum router Jaccard (default: 0.80)
  --max-router-js <F>         Optional hard cap on router JS during --heal (advisory if omitted)
  --trace-peak-mem            Sample PeakMemTracer and log summary on stderr
  --fast                      Refused: compact requires ExecMode::Exact (exit 2)
  --cpu                       Run on pure-Rust CPU reference stream (0-ULP identical to GPU)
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

fn default_compact_id(output: &Path) -> String {
    let raw = output.file_name().and_then(|n| n.to_str()).unwrap_or("compacted");
    let stem = raw
        .trim_end_matches(".extent.gguf")
        .trim_end_matches(".gguf")
        .trim_matches('.');
    let clean: String = stem
        .chars()
        .map(|c| {
            let l = c.to_ascii_lowercase();
            if l.is_ascii_lowercase() || l.is_ascii_digit() || l == '_' || l == '-' { l } else { '_' }
        })
        .take(64)
        .collect();
    if clean.is_empty() { "compacted".into() } else { clean }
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

fn read_text_nofollow(path: &Path) -> Result<String> {
    let mut f = open_nofollow_regular(path)?;
    let mut text = String::new();
    f.read_to_string(&mut text)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(text)
}

pub fn run_compact(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{COMPACT_HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!("{COMPACT_HELP}");
        std::process::exit(EXIT_USAGE_OR_FP)
    };

    let (mut model_path, mut output_path, mut keep_experts, mut id) = (None, None, None, None);
    let mut ext_args = ExtentCliArgs::default();
    let mut opts = ExtentCompactOptions::default();
    let (mut saw_heal, mut saw_no_heal) = (false, false);
    let (mut saw_imatrix, mut saw_no_imatrix) = (false, false);
    let mut heal_only_flag: Option<String> = None;
    let (mut scores_path, mut calib_path, mut anchors_path) =
        (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut fast, mut cpu, mut trace_peak_mem) = (false, false, false);

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--heal" => { saw_heal = true; opts.heal = true; continue; }
            "--no-heal" => { saw_no_heal = true; opts.heal = false; continue; }
            "--imatrix" => { saw_imatrix = true; opts.use_imatrix = true; heal_only_flag.get_or_insert_with(|| "--imatrix".into()); continue; }
            "--no-imatrix" => { saw_no_imatrix = true; opts.use_imatrix = false; heal_only_flag.get_or_insert_with(|| "--no-imatrix".into()); continue; }
            "--trace-peak-mem" => { trace_peak_mem = true; continue; }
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
            "--extent" | "--extent-dir" => {
                if let Err(msg) = parse_extent_flag(flag, val.to_owned(), &mut ext_args) {
                    fail_usage(msg);
                }
            }
            "--keep-experts" => keep_experts = Some(val.parse::<usize>().unwrap_or_else(|_| usage())),
            "--output" => output_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--id" => id = Some(require_non_empty(flag, val).to_owned()),
            "--scores" => scores_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--criterion" => opts.criterion = CompactCriterion::parse(val).unwrap_or_else(|e| fail_err(e)),
            "--calib" => calib_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--anchors" => anchors_path = Some(PathBuf::from(require_non_empty(flag, val))),
            "--index-card" => opts.index_card = Some(val.to_owned()),
            "--quant" => {
                opts.quant = SealQuantPolicy::parse(val).unwrap_or_else(|e| fail_err(e));
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--epochs" => {
                opts.epochs = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--lr" => {
                opts.lr = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--weight-decay" => {
                opts.weight_decay = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--lambda-feat" => {
                opts.lambda_feat = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--lambda-router" => {
                opts.lambda_router = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--max-kl" => {
                opts.drift.max_kl = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--max-ppl-rel" => {
                opts.drift.max_ppl_rel = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--max-router-tv" => {
                opts.drift.max_router_tv = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--min-router-jaccard" => {
                opts.drift.min_router_jaccard = val.parse().unwrap_or_else(|_| usage());
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            "--max-router-js" => {
                opts.drift.max_router_js = Some(val.parse().unwrap_or_else(|_| usage()));
                heal_only_flag.get_or_insert_with(|| flag.to_owned());
            }
            _ => usage(),
        }
    }

    if fast {
        fail_usage("extent compact requires ExecMode::Exact (T2)");
    }
    if saw_heal && saw_no_heal {
        fail_usage("extent compact: --heal and --no-heal cannot be combined");
    }
    if saw_imatrix && saw_no_imatrix {
        fail_usage("extent compact: --imatrix and --no-imatrix cannot be combined");
    }
    if !opts.heal
        && let Some(ref f) = heal_only_flag
    {
        fail_usage(format!("extent compact: {f} requires --heal"));
    }
    if !opts.heal && scores_path.is_some() && calib_path.is_some() {
        fail_usage("extent compact: --calib cannot be combined with --no-heal and --scores (scores are precomputed)");
    }
    let (Some(model_path), Some(output_path), Some(keep_m)) = (model_path, output_path, keep_experts) else {
        usage()
    };
    if ext_args.is_empty() {
        fail_usage("extent compact: requires at least one --extent or --extent-dir");
    }
    if keep_m == 0 {
        fail_usage("extent compact: --keep-experts must be >= 1");
    }
    opts.keep_experts = keep_m;
    opts.extent_id = id.unwrap_or_else(|| default_compact_id(&output_path));
    if !is_valid_extent_id(&opts.extent_id) {
        fail_usage(format!(
            "extent compact: invalid extent_id {:?} (expected [a-z0-9_-]{{1,64}})",
            opts.extent_id
        ));
    }
    if let Some(ref ic) = opts.index_card
        && ic.len() > MAX_INDEX_CARD_BYTES
    {
        fail_usage(format!(
            "extent compact: --index-card exceeds {MAX_INDEX_CARD_BYTES} bytes (got {})",
            ic.len()
        ));
    }
    if opts.heal {
        if opts.epochs == 0 {
            fail_usage("extent compact: --epochs must be >= 1");
        }
        for (name, val) in [
            ("--lr", opts.lr),
            ("--weight-decay", opts.weight_decay),
            ("--lambda-feat", opts.lambda_feat),
            ("--lambda-router", opts.lambda_router),
        ] {
            if !val.is_finite() || val < 0.0 {
                fail_usage(format!("extent compact: {name} must be finite >= 0"));
            }
        }
        if let Err(e) = opts.drift.validate_for("compact") {
            fail_err(e);
        }
    }

    if let Some(ref ap) = anchors_path {
        let text = read_text_nofollow(ap).unwrap_or_else(|e| fail_err(e));
        let lines: Vec<String> =
            text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
        if lines.len() != ANCHOR_PROBE_COUNT {
            fail_usage(format!(
                "extent compact: expected {ANCHOR_PROBE_COUNT} anchor probes, got {}",
                lines.len()
            ));
        }
        opts.anchor_probes = lines;
    }
    if let Some(ref cp) = calib_path {
        let text = read_text_nofollow(cp).unwrap_or_else(|e| fail_err(e));
        opts.calib_texts =
            text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
    }
    if let Some(ref sp) = scores_path {
        opts.precomputed_scores = Some(parse_compact_scores_json(sp).unwrap_or_else(|e| fail_err(e)));
    }

    let mut input_paths = ext_args.extents.clone();
    let mut dir_warnings = Vec::new();
    for dir in &ext_args.extent_dirs {
        let (found, warn) = scan_extent_dir(dir).unwrap_or_else(|e| fail_err(e));
        if let Some(w) = warn {
            dir_warnings.push(w);
        }
        input_paths.extend(found);
    }
    if input_paths.is_empty() {
        for w in &dir_warnings {
            eprintln!("{w}");
        }
        fail_usage("extent compact: requires at least one --extent or --extent-dir");
    }

    rustymetal::gguf_write::install_interrupt_handler();
    let (metal_base, mut tracer) = if trace_peak_mem {
        let base = PeakMemTracer::start().finish().peak_metal_alloc_bytes;
        (base, Some(PeakMemTracer::start()))
    } else {
        (0, None)
    };

    let outcome = if !opts.heal && opts.precomputed_scores.is_some() {
        compact_extents_no_heal_raw(&model_path, &input_paths, &output_path, &opts)
            .unwrap_or_else(|e| fail_err(e))
    } else {
        precheck_compact_headers(&model_path, &input_paths, &output_path, &opts)
            .unwrap_or_else(|e| fail_err(e));
        let dev = if cpu { Device::Cpu } else { Device::Gpu };
        let (mut model, tok) = load_model_exact(&model_path, dev).unwrap_or_else(|e| fail_err(e));
        compact_extents(&mut model, &model_path, &tok, &input_paths, &output_path, &opts)
            .unwrap_or_else(|e| fail_err(e))
    };

    for w in &dir_warnings {
        eprintln!("{w}");
    }
    for w in &outcome.warnings {
        eprintln!("{w}");
    }
    if let Some(ref rb) = outcome.rollback_stderr {
        eprintln!("{rb}");
    }
    if let Some(t) = tracer.take() {
        let sum = t.finish();
        eprintln!(
            "extent compact peak-mem: peak_wired={} B peak_metal={} B peak_metal_delta={} B alloc_peak={} B",
            sum.peak_wired_bytes,
            sum.peak_metal_alloc_bytes,
            sum.peak_metal_alloc_bytes.saturating_sub(metal_base),
            rustymetal::alloc::peak_bytes(),
        );
    }
    println!("{}", outcome.receipt.to_json_line());
    std::process::exit(outcome.receipt.exit_code);
}
