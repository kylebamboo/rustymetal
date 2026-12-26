//! Deterministic Weight-Space Patching (`rustymetal wsp`) CLI:
//! - `rustymetal wsp auto-deloop` — forward-only loop localization, transactional editing & `edits.json`
//! - `rustymetal wsp edit` — general non-loop contrastive-span WSP editing (`--contrastive-spans` / `--protect-spans`)
//! - `rustymetal wsp apply-edits` — bit-exact `edits.json` (`schema_version: 2`) replay & streaming checkpoint export
//! - `rustymetal wsp verify-quant` — streaming T0 `f64` Edit-Delta SNR & delta-cosine GGUF verifier

mod apply_edits;
mod auto_deloop;
mod build_cov;
mod common;
mod edit;
mod edit_nullspace;
mod export;
mod help;
mod implant;
mod inkling2_driver;
mod probe_depth;
mod unlearn;
mod verify_quant;
mod w0_guards;

use common::is_gguf_path;
use rustymetal::finetune::export::{MIXED_HF_SAVE_CHECKPOINT_ERR, is_quantized_or_mixed_hf_dir};
use rustymetal::wsp::miner::{
    ContrastiveTextPair, LabeledContrastiveSpan, parse_contrastive_spans_jsonl,
    parse_contrastive_text_pairs_jsonl,
};
use rustymetal::wsp::{
    DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA, DEFAULT_RIDGE_LAMBDA, KvAxiomRecord,
    MAX_WSP_JSON_BYTES, NullSpaceHyperparams, WSP_PATCH_SESSION_MUTEX_ERR,
    check_wsp_patch_model_path, parse_kv_axioms_jsonl, read_bounded_utf8, validate_domain_buckets,
};
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub use help::HELP;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditKind {
    Project,
    Scale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Dense,
    Attention,
    Moe,
    Auto,
}

pub struct AutoDeloopArgs {
    pub model: PathBuf,
    pub prompts: PathBuf,
    pub budget: usize,
    pub top_cols: Option<usize>,
    pub max_kl: f64,
    pub edit_kind: EditKind,
    pub target: TargetKind,
    pub layer_chunk: usize,
    pub corpus: Option<PathBuf>,
    pub max_new_tokens: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub save_checkpoint: Option<PathBuf>,
    pub save_gguf: Option<PathBuf>,
    pub copy_shards: bool,
    pub low_mem: bool,
    pub device: Device,
}

pub struct EditArgs {
    pub model: PathBuf,
    pub contrastive_spans: Option<PathBuf>,
    pub contrastive_pairs: Option<PathBuf>,
    pub contrastive_text_pairs: Vec<ContrastiveTextPair>,
    pub contrastive_records: Vec<LabeledContrastiveSpan>,
    pub kv_axioms: Option<PathBuf>,
    pub kv_axiom_records: Vec<KvAxiomRecord>,
    pub load_cov: Option<PathBuf>,
    pub nullspace_hp: NullSpaceHyperparams,
    pub dense_nullspace: bool,
    pub protect_spans: Option<PathBuf>,
    pub no_default_protect_spans: bool,
    pub protect_records: Option<Vec<LabeledContrastiveSpan>>,
    pub layer: Option<usize>,
    pub has_domain_buckets: bool,
    pub min_domain_consistency: Option<f64>,
    pub budget: usize,
    pub top_cols: Option<usize>,
    pub max_kl: f64,
    pub max_cum_kl: f64,
    pub edit_kind: EditKind,
    pub target: TargetKind,
    pub layer_chunk: usize,
    pub corpus: Option<PathBuf>,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub save_checkpoint: Option<PathBuf>,
    pub session_state: Option<PathBuf>,
    pub wsp_patch: Option<PathBuf>,
    pub allow_routed_experts: bool,
    pub routed_experts_only: bool,
    pub save_gguf: Option<PathBuf>,
    pub copy_shards: bool,
    pub low_mem: bool,
    pub device: Device,
}

#[derive(Clone, Debug)]
pub enum VerifyQuantRef {
    SafetensorsDir(PathBuf),
    FloatGguf(PathBuf),
}

pub struct VerifyQuantArgs {
    pub base_ref: VerifyQuantRef,
    pub edited_ref: VerifyQuantRef,
    pub edits: PathBuf,
    pub base_gguf: PathBuf,
    pub edited_gguf: PathBuf,
    pub imatrix: Option<PathBuf>,
    pub min_act_snr_db: Option<f64>,
}

pub(crate) fn die_usage(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{HELP}");
    std::process::exit(2);
}

pub(crate) fn next_val<'a>(it: &mut std::slice::Iter<'a, String>, flag: &str) -> &'a str {
    it.next().map(String::as_str).unwrap_or_else(|| die_usage(&format!("{flag} requires a value")))
}

fn parse_auto_deloop(args: &[String]) -> AutoDeloopArgs {
    let mut model: Option<PathBuf> = None;
    let mut prompts: Option<PathBuf> = None;
    let mut budget: Option<usize> = None;
    let mut top_cols: Option<usize> = None;
    let mut max_kl: f64 = 0.08;
    let mut edit_kind = EditKind::Project;
    let mut target = TargetKind::Auto;
    let mut layer_chunk: usize = 2;
    let mut corpus: Option<PathBuf> = None;
    let mut max_new_tokens: usize = 128;
    let mut seed: u64 = 0;
    let mut out_dir = PathBuf::from(".");
    let mut save_checkpoint: Option<PathBuf> = None;
    let mut save_gguf: Option<PathBuf> = None;
    let mut copy_shards = false;
    let mut low_mem = false;
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--prompts" => prompts = Some(PathBuf::from(next_val(&mut it, "--prompts"))),
            "--budget" => {
                let raw = next_val(&mut it, "--budget");
                let b: usize = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--budget must be 10, 25, or 50, got {raw:?}")));
                if !matches!(b, 10 | 25 | 50) {
                    die_usage(&format!("--budget must be 10, 25, or 50, got {b}"));
                }
                budget = Some(b);
            }
            "--top-cols" => {
                let raw = next_val(&mut it, "--top-cols");
                let n: usize = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--top-cols must be >= 1, got {raw:?}")));
                if n == 0 {
                    die_usage("--top-cols must be >= 1, got 0");
                }
                top_cols = Some(n);
            }
            "--max-kl" => {
                let raw = next_val(&mut it, "--max-kl");
                let f: f64 = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--max-kl must be finite >= 0, got {raw:?}")));
                if !f.is_finite() || f < 0.0 {
                    die_usage(&format!("--max-kl must be finite >= 0, got {raw:?}"));
                }
                max_kl = f;
            }
            "--edit-kind" => {
                let raw = next_val(&mut it, "--edit-kind");
                edit_kind = match raw {
                    "project" => EditKind::Project,
                    "scale" => EditKind::Scale,
                    other => die_usage(&format!("--edit-kind must be project or scale, got {other:?}")),
                };
            }
            "--target" => {
                let raw = next_val(&mut it, "--target");
                target = match raw {
                    "dense" => TargetKind::Dense,
                    "attention" => TargetKind::Attention,
                    "moe" => TargetKind::Moe,
                    "auto" => TargetKind::Auto,
                    other => die_usage(&format!("--target must be dense|attention|moe|auto, got {other:?}")),
                };
            }
            "--layer-chunk" => {
                let raw = next_val(&mut it, "--layer-chunk");
                let n: usize = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--layer-chunk must be >= 1, got {raw:?}")));
                if n == 0 {
                    die_usage("--layer-chunk must be >= 1, got 0");
                }
                layer_chunk = n;
            }
            "--corpus" => corpus = Some(PathBuf::from(next_val(&mut it, "--corpus"))),
            "--max-new-tokens" => {
                let raw = next_val(&mut it, "--max-new-tokens");
                let n: usize = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--max-new-tokens must be >= 1, got {raw:?}")));
                if n == 0 {
                    die_usage("--max-new-tokens must be >= 1, got 0");
                }
                max_new_tokens = n;
            }
            "--seed" => {
                let raw = next_val(&mut it, "--seed");
                seed = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--seed must be a u64, got {raw:?}")));
            }
            "--out" => out_dir = PathBuf::from(next_val(&mut it, "--out")),
            "--save-checkpoint" => {
                save_checkpoint = Some(PathBuf::from(next_val(&mut it, "--save-checkpoint")));
            }
            "--save-gguf" => {
                save_gguf = Some(PathBuf::from(next_val(&mut it, "--save-gguf")));
            }
            "--copy-shards" => copy_shards = true,
            "--low-mem" => low_mem = true,
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }

    let model = model.unwrap_or_else(|| die_usage("--model is required"));
    let prompts = prompts.unwrap_or_else(|| die_usage("--prompts is required"));
    let budget = budget.unwrap_or_else(|| die_usage("--budget <10|25|50> is required"));

    if save_gguf.is_some() && (save_checkpoint.is_some() || copy_shards) {
        die_usage("--save-gguf cannot be combined with --save-checkpoint or --copy-shards");
    }
    if save_gguf.is_some() && !is_gguf_path(&model) {
        die_usage("--save-gguf requires a .gguf --model input");
    }
    if save_checkpoint.is_some() && !is_gguf_path(&model) && is_quantized_or_mixed_hf_dir(&model) {
        die_usage(MIXED_HF_SAVE_CHECKPOINT_ERR);
    }
    let prompt_text = std::fs::read_to_string(&prompts)
        .unwrap_or_else(|e| die_usage(&format!("failed to read --prompts {}: {e}", prompts.display())));
    if prompt_text.lines().all(|l| l.trim().is_empty()) {
        die_usage(&format!("--prompts {} contains no non-empty lines", prompts.display()));
    }

    AutoDeloopArgs {
        model,
        prompts,
        budget,
        top_cols,
        max_kl,
        edit_kind,
        target,
        layer_chunk,
        corpus,
        max_new_tokens,
        seed,
        out_dir,
        save_checkpoint,
        save_gguf,
        copy_shards,
        low_mem,
        device,
    }
}

pub(crate) fn load_spans_or_die(flag: &str, path: &std::path::Path) -> Vec<LabeledContrastiveSpan> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| die_usage(&format!("failed to read {flag} {}: {e}", path.display())));
    match parse_contrastive_spans_jsonl(&raw, flag, path) {
        Ok(v) => v,
        Err(Error::InvalidArgument(msg)) => die_usage(&msg),
        Err(e) => die_usage(&e.to_string()),
    }
}

fn load_text_pairs_or_die(flag: &str, path: &std::path::Path) -> Vec<ContrastiveTextPair> {
    if let Ok(md) = std::fs::metadata(path)
        && !md.is_file()
    {
        die_usage(&format!("failed to read {flag} {}: expected a regular file", path.display()));
    }
    let raw = read_bounded_utf8(path, MAX_WSP_JSON_BYTES)
        .unwrap_or_else(|e| die_usage(&format!("failed to read {flag} {}: {e}", path.display())));
    match parse_contrastive_text_pairs_jsonl(&raw, flag, path) {
        Ok(v) => v,
        Err(Error::InvalidArgument(msg)) => die_usage(&msg),
        Err(e) => die_usage(&e.to_string()),
    }
}

fn parse_edit(args: &[String]) -> EditArgs {
    let mut model: Option<PathBuf> = None;
    let mut contrastive_spans: Option<PathBuf> = None;
    let mut contrastive_pairs: Option<PathBuf> = None;
    let mut kv_axioms: Option<PathBuf> = None;
    let mut load_cov: Option<PathBuf> = None;
    let mut nullspace_hp = NullSpaceHyperparams {
        lambda_null: DEFAULT_NULL_LAMBDA,
        lambda2: DEFAULT_RIDGE_LAMBDA,
        lambda_prev: DEFAULT_PREV_LAMBDA,
    };
    let mut dense_nullspace = false;
    let mut protect_spans: Option<PathBuf> = None;
    let mut no_default_protect_spans = false;
    let mut layer: Option<usize> = None;
    let mut min_domain_consistency: Option<f64> = None;
    let mut budget: usize = 25;
    let mut top_cols: Option<usize> = None;
    let mut max_kl: f64 = 0.08;
    let mut max_cum_kl: Option<f64> = None;
    let mut edit_kind = EditKind::Project;
    let mut target = TargetKind::Auto;
    let mut layer_chunk: usize = 2;
    let mut corpus: Option<PathBuf> = None;
    let mut seed: u64 = 0;
    let mut out_dir = PathBuf::from(".");
    let mut save_checkpoint: Option<PathBuf> = None;
    let mut session_state: Option<PathBuf> = None;
    let mut wsp_patch: Option<PathBuf> = None;
    let mut allow_routed_experts = false;
    let mut routed_experts_only = false;
    let mut seen_target = false;
    let mut save_gguf: Option<PathBuf> = None;
    let mut copy_shards = false;
    let mut low_mem = false;
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--contrastive-spans" => {
                contrastive_spans = Some(PathBuf::from(next_val(&mut it, "--contrastive-spans")));
            }
            "--contrastive-pairs" => {
                contrastive_pairs = Some(PathBuf::from(next_val(&mut it, "--contrastive-pairs")));
            }
            "--kv-axioms" => {
                kv_axioms = Some(PathBuf::from(next_val(&mut it, "--kv-axioms")));
            }
            "--load-cov" => {
                load_cov = Some(PathBuf::from(next_val(&mut it, "--load-cov")));
            }
            "--null-lambda" => {
                nullspace_hp.lambda_null = next_val(&mut it, "--null-lambda").parse().unwrap_or(f64::NAN);
            }
            "--ridge-lambda" => {
                nullspace_hp.lambda2 = next_val(&mut it, "--ridge-lambda").parse().unwrap_or(f64::NAN);
            }
            "--prev-lambda" => {
                nullspace_hp.lambda_prev = next_val(&mut it, "--prev-lambda").parse().unwrap_or(f64::NAN);
            }
            "--dense-nullspace" => dense_nullspace = true,
            "--protect-spans" => {
                protect_spans = Some(PathBuf::from(next_val(&mut it, "--protect-spans")));
            }
            "--no-default-protect-spans" => no_default_protect_spans = true,
            "--layer" => {
                let raw = next_val(&mut it, "--layer");
                let l: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--layer must be a non-negative integer, got {raw:?}"))
                });
                layer = Some(l);
            }
            "--min-domain-consistency" => {
                let raw = next_val(&mut it, "--min-domain-consistency");
                let f: f64 = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!(
                        "--min-domain-consistency must be finite in [0.0, 1.0], got {raw:?}"
                    ))
                });
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    die_usage(&format!(
                        "--min-domain-consistency must be finite in [0.0, 1.0], got {raw:?}"
                    ));
                }
                min_domain_consistency = Some(f);
            }
            "--budget" => {
                let raw = next_val(&mut it, "--budget");
                let b: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--budget must be in 10..=2000, got {raw:?}"))
                });
                if !(10..=2000).contains(&b) {
                    die_usage(&format!("--budget must be in 10..=2000, got {raw:?}"));
                }
                budget = b;
            }
            "--top-cols" => {
                let raw = next_val(&mut it, "--top-cols");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--top-cols must be >= 1, got {raw:?}"))
                });
                if n == 0 {
                    die_usage("--top-cols must be >= 1, got 0");
                }
                top_cols = Some(n);
            }
            "--max-kl" => {
                let raw = next_val(&mut it, "--max-kl");
                let f: f64 = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--max-kl must be finite >= 0, got {raw:?}"))
                });
                if !f.is_finite() || f < 0.0 {
                    die_usage(&format!("--max-kl must be finite >= 0, got {raw:?}"));
                }
                max_kl = f;
            }
            "--max-cum-kl" => {
                let raw = next_val(&mut it, "--max-cum-kl");
                let f: f64 = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--max-cum-kl must be finite >= 0, got {raw:?}"))
                });
                if !f.is_finite() || f < 0.0 {
                    die_usage(&format!("--max-cum-kl must be finite >= 0, got {raw:?}"));
                }
                max_cum_kl = Some(f);
            }
            "--edit-kind" => {
                let raw = next_val(&mut it, "--edit-kind");
                edit_kind = match raw {
                    "project" => EditKind::Project,
                    "scale" => EditKind::Scale,
                    other => {
                        die_usage(&format!("--edit-kind must be project or scale, got {other:?}"))
                    }
                };
            }
            "--targets" | "--target" => {
                if seen_target { die_usage("wsp: specify --targets only once"); }
                seen_target = true;
                let raw = next_val(&mut it, arg);
                target = match raw {
                    "routed-experts" => {
                        routed_experts_only = true;
                        TargetKind::Moe
                    }
                    "dense" => TargetKind::Dense,
                    "attention" => TargetKind::Attention,
                    "moe" => TargetKind::Moe,
                    "auto" => TargetKind::Auto,
                    other => die_usage(&format!(
                        "--target must be routed-experts|dense|attention|moe|auto, got {other:?}"
                    )),
                };
            }
            "--layer-chunk" => {
                let raw = next_val(&mut it, "--layer-chunk");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--layer-chunk must be >= 1, got {raw:?}"))
                });
                if n == 0 {
                    die_usage("--layer-chunk must be >= 1, got 0");
                }
                layer_chunk = n;
            }
            "--corpus" => corpus = Some(PathBuf::from(next_val(&mut it, "--corpus"))),
            "--seed" => {
                let raw = next_val(&mut it, "--seed");
                seed = raw
                    .parse()
                    .unwrap_or_else(|_| die_usage(&format!("--seed must be a u64, got {raw:?}")));
            }
            "--out" => out_dir = PathBuf::from(next_val(&mut it, "--out")),
            "--save-checkpoint" => {
                save_checkpoint = Some(PathBuf::from(next_val(&mut it, "--save-checkpoint")));
            }
            "--session-state" => {
                session_state = Some(PathBuf::from(next_val(&mut it, "--session-state")));
            }
            "--wsp-patch" => {
                wsp_patch = Some(PathBuf::from(next_val(&mut it, "--wsp-patch")));
            }
            "--allow-routed-experts" => allow_routed_experts = true,
            "--save-gguf" => {
                save_gguf = Some(PathBuf::from(next_val(&mut it, "--save-gguf")));
            }
            "--copy-shards" => copy_shards = true,
            "--low-mem" => low_mem = true,
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }

    let Some(model) = model else {
        die_usage("edit requires --model and --contrastive-spans");
    };
    if let Err(e) = nullspace_hp.validate() {
        die_usage(&e.to_string());
    }
    if contrastive_spans.is_some() && contrastive_pairs.is_some() {
        die_usage("--contrastive-spans and --contrastive-pairs are mutually exclusive");
    }
    if contrastive_pairs.is_some() && kv_axioms.is_some() {
        die_usage("--contrastive-pairs and --kv-axioms are mutually exclusive");
    }
    if contrastive_spans.is_some() && kv_axioms.is_some() {
        die_usage("--contrastive-spans and --kv-axioms are mutually exclusive");
    }
    if contrastive_spans.is_none() && contrastive_pairs.is_none() && kv_axioms.is_none() {
        die_usage("edit requires --model and --contrastive-spans");
    }
    if kv_axioms.is_some() && load_cov.is_none() {
        die_usage("--kv-axioms requires --load-cov <path.cov>");
    }
    if session_state.is_some() && wsp_patch.is_some() {
        die_usage(WSP_PATCH_SESSION_MUTEX_ERR);
    }
    if wsp_patch.is_some() && (save_checkpoint.is_some() || save_gguf.is_some()) {
        die_usage(
            "--wsp-patch cannot be combined with --save-checkpoint or --save-gguf; use --session-state for cumulative export",
        );
    }
    if let Some(sp) = session_state.as_deref() {
        let out_edits = out_dir.join("edits.json");
        let mut alias_guards: Vec<&std::path::Path> = vec![out_edits.as_path()];
        if let Some(p) = contrastive_spans.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = contrastive_pairs.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = kv_axioms.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = load_cov.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = protect_spans.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = corpus.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = save_checkpoint.as_deref() {
            alias_guards.push(p);
        }
        if let Some(p) = save_gguf.as_deref() {
            alias_guards.push(p);
        }
        if let Err(e) = rustymetal::wsp::check_write_destination(sp, &alias_guards) {
            match e {
                Error::InvalidArgument(msg) => die_usage(&msg),
                other => die_usage(&other.to_string()),
            }
        }
        if std::fs::symlink_metadata(&out_edits).is_ok_and(|md| md.file_type().is_symlink()) {
            die_usage(&format!(
                "refusing to write WSP state/cov to symlink or non-regular path: {}",
                out_edits.display()
            ));
        }
    }
    if wsp_patch.is_some()
        && !is_gguf_path(&model)
        && let Err(e) = check_wsp_patch_model_path(&model)
    {
        match e {
            Error::Unsupported(msg) => die_usage(&msg),
            other => die_usage(&other.to_string()),
        }
    }
    if save_gguf.is_some() && (save_checkpoint.is_some() || copy_shards) {
        die_usage("--save-gguf cannot be combined with --save-checkpoint or --copy-shards");
    }
    if save_gguf.is_some() && !is_gguf_path(&model) {
        die_usage("--save-gguf requires a .gguf --model input");
    }
    if save_checkpoint.is_some() && !is_gguf_path(&model) && is_quantized_or_mixed_hf_dir(&model) {
        die_usage(MIXED_HF_SAVE_CHECKPOINT_ERR);
    }
    let contrastive_records = contrastive_spans
        .as_deref()
        .map(|p| load_spans_or_die("--contrastive-spans", p))
        .unwrap_or_default();
    let contrastive_text_pairs = contrastive_pairs
        .as_deref()
        .map(|p| load_text_pairs_or_die("--contrastive-pairs", p))
        .unwrap_or_default();
    let kv_axiom_records = kv_axioms
        .as_deref()
        .map(|p| {
            let raw = std::fs::read_to_string(p)
                .unwrap_or_else(|e| die_usage(&format!("failed to read --kv-axioms {}: {e}", p.display())));
            parse_kv_axioms_jsonl(&raw, "--kv-axioms", p).unwrap_or_else(|e| die_usage(&e.to_string()))
        })
        .unwrap_or_default();
    let bucket_refs: Vec<Option<&str>> = if !contrastive_text_pairs.is_empty() {
        contrastive_text_pairs.iter().map(|r| r.domain_bucket.as_deref()).collect()
    } else {
        contrastive_records.iter().map(|r| r.domain_bucket.as_deref()).collect()
    };
    let has_domain_buckets = if bucket_refs.is_empty() {
        false
    } else {
        match validate_domain_buckets(&bucket_refs) {
            Ok(b) => b,
            Err(Error::InvalidArgument(msg)) => die_usage(&msg),
            Err(e) => die_usage(&e.to_string()),
        }
    };
    if !has_domain_buckets && min_domain_consistency.is_some() {
        die_usage("--min-domain-consistency requires domain_bucket on contrastive records");
    }
    let protect_records = protect_spans
        .as_ref()
        .map(|p| load_spans_or_die("--protect-spans", p));
    let max_cum_kl = w0_guards::resolve_max_cum_kl(max_kl, max_cum_kl);

    EditArgs {
        model,
        contrastive_spans,
        contrastive_pairs,
        contrastive_text_pairs,
        contrastive_records,
        kv_axioms,
        kv_axiom_records,
        load_cov,
        nullspace_hp,
        dense_nullspace,
        protect_spans,
        no_default_protect_spans,
        protect_records,
        layer,
        has_domain_buckets,
        min_domain_consistency,
        budget,
        top_cols,
        max_kl,
        max_cum_kl,
        edit_kind,
        target,
        layer_chunk,
        corpus,
        seed,
        out_dir,
        save_checkpoint,
        session_state,
        wsp_patch,
        allow_routed_experts,
        routed_experts_only,
        save_gguf,
        copy_shards,
        low_mem,
        device,
    }
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let Some(sub) = args.first() else {
        die_usage("missing wsp subcommand (expected auto-deloop, edit, build-cov, unlearn, probe-depth, implant, discover, cache-prelude, tune-loop, apply-edits, export, or verify-quant)");
    };
    let ple_command = matches!(sub.as_str(), "edit" | "auto-deloop" | "build-cov" | "unlearn" | "probe-depth" | "implant" | "apply-edits");
    if ple_command && args[1..].iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut filtered = Vec::new();
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        if ple_command && rustymetal::offload::cli::is_ple_offload_flag(arg) {
            rustymetal::offload::cli::parse_ple_offload_flag(arg, || rest.next().cloned(), &mut offload)
                .unwrap_or_else(|e| die_usage(&e.to_string()));
        } else {
            filtered.push(arg.clone());
        }
    }
    rustymetal::offload::cli::validate_cli_combinations(
        &offload, false, filtered.iter().any(|arg| arg == "--cpu"),
    ).unwrap_or_else(|e| die_usage(&e));
    match sub.as_str() {
        "-h" | "--help" => {
            println!("{HELP}");
            Ok(())
        }
        "auto-deloop" => {
            let parsed = parse_auto_deloop(&filtered);
            edit_nullspace::map_path1_cli_err(auto_deloop::run(&parsed, &offload))
        }
        "edit" => {
            let mut parsed = parse_edit(&filtered);
            edit_nullspace::map_path1_cli_err(edit::run(&mut parsed, &offload))
        }
        "build-cov" => {
            let parsed = build_cov::parse(&filtered);
            edit_nullspace::map_path1_cli_err(build_cov::run(&parsed, &offload))
        }
        "unlearn" => {
            let parsed = unlearn::parse(&filtered);
            edit_nullspace::map_path1_cli_err(unlearn::run(&parsed, &offload))
        }
        "probe-depth" => {
            let parsed = probe_depth::parse(&filtered);
            edit_nullspace::map_path1_cli_err(probe_depth::run(&parsed, &offload))
        }
        "implant" => {
            let parsed = implant::parse(&filtered);
            edit_nullspace::map_path1_cli_err(implant::run(&parsed, &offload))
        }
        "apply-edits" => {
            let parsed = apply_edits::parse(&filtered);
            edit_nullspace::map_path1_cli_err(apply_edits::run(&parsed, &offload))
        }
        "export" => {
            let parsed = export::parse(&filtered);
            export::run(&parsed)
        }
        "verify-quant" => {
            let parsed = verify_quant::parse(&filtered);
            verify_quant::run(&parsed)
        }
        other => die_usage(&format!("unknown wsp subcommand {other:?}")),
    }
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}
