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
mod implant;
mod inkling2_driver;
mod probe_depth;
mod unlearn;
mod verify_quant;

use common::is_gguf_path;
use rustymetal::finetune::export::{MIXED_HF_SAVE_CHECKPOINT_ERR, is_quantized_or_mixed_hf_dir};
use rustymetal::wsp::miner::{LabeledContrastiveSpan, parse_contrastive_spans_jsonl};
use rustymetal::wsp::{
    DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA, DEFAULT_RIDGE_LAMBDA, KvAxiomRecord,
    NullSpaceHyperparams, WSP_PATCH_SESSION_MUTEX_ERR, check_wsp_patch_model_path,
    parse_kv_axioms_jsonl, validate_domain_buckets,
};
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub use edit_nullspace::HELP;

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
    pub contrastive_records: Vec<LabeledContrastiveSpan>,
    pub kv_axioms: Option<PathBuf>,
    pub kv_axiom_records: Vec<KvAxiomRecord>,
    pub load_cov: Option<PathBuf>,
    pub nullspace_hp: NullSpaceHyperparams,
    pub dense_nullspace: bool,
    pub protect_spans: Option<PathBuf>,
    pub protect_records: Option<Vec<LabeledContrastiveSpan>>,
    pub layer: Option<usize>,
    pub has_domain_buckets: bool,
    pub min_domain_consistency: Option<f64>,
    pub budget: usize,
    pub top_cols: Option<usize>,
    pub max_kl: f64,
    pub edit_kind: EditKind,
    pub target: TargetKind,
    pub layer_chunk: usize,
    pub corpus: Option<PathBuf>,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub save_checkpoint: Option<PathBuf>,
    pub session_state: Option<PathBuf>,
    pub wsp_patch: Option<PathBuf>,
    pub save_gguf: Option<PathBuf>,
    pub copy_shards: bool,
    pub low_mem: bool,
    pub device: Device,
}

pub struct ApplyEditsArgs {
    pub model: PathBuf,
    pub edits: PathBuf,
    pub out: PathBuf,
    pub copy_shards: bool,
    pub low_mem: bool,
    pub device: Device,
}

pub struct VerifyQuantArgs {
    pub base_bf16: PathBuf,
    pub edited_bf16: PathBuf,
    pub edits: PathBuf,
    pub base_gguf: PathBuf,
    pub edited_gguf: PathBuf,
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

fn parse_edit(args: &[String]) -> EditArgs {
    let mut model: Option<PathBuf> = None;
    let mut contrastive_spans: Option<PathBuf> = None;
    let mut kv_axioms: Option<PathBuf> = None;
    let mut load_cov: Option<PathBuf> = None;
    let mut nullspace_hp = NullSpaceHyperparams {
        lambda_null: DEFAULT_NULL_LAMBDA,
        lambda2: DEFAULT_RIDGE_LAMBDA,
        lambda_prev: DEFAULT_PREV_LAMBDA,
    };
    let mut dense_nullspace = false;
    let mut protect_spans: Option<PathBuf> = None;
    let mut layer: Option<usize> = None;
    let mut min_domain_consistency: Option<f64> = None;
    let mut budget: usize = 25;
    let mut top_cols: Option<usize> = None;
    let mut max_kl: f64 = 0.08;
    let mut edit_kind = EditKind::Project;
    let mut target = TargetKind::Auto;
    let mut layer_chunk: usize = 2;
    let mut corpus: Option<PathBuf> = None;
    let mut seed: u64 = 0;
    let mut out_dir = PathBuf::from(".");
    let mut save_checkpoint: Option<PathBuf> = None;
    let mut session_state: Option<PathBuf> = None;
    let mut wsp_patch: Option<PathBuf> = None;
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
            "--target" => {
                let raw = next_val(&mut it, "--target");
                target = match raw {
                    "dense" => TargetKind::Dense,
                    "attention" => TargetKind::Attention,
                    "moe" => TargetKind::Moe,
                    "auto" => TargetKind::Auto,
                    other => die_usage(&format!(
                        "--target must be dense|attention|moe|auto, got {other:?}"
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
    if contrastive_spans.is_some() && kv_axioms.is_some() {
        die_usage("--contrastive-spans and --kv-axioms are mutually exclusive");
    }
    if contrastive_spans.is_none() && kv_axioms.is_none() {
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
    let kv_axiom_records = kv_axioms
        .as_deref()
        .map(|p| {
            let raw = std::fs::read_to_string(p)
                .unwrap_or_else(|e| die_usage(&format!("failed to read --kv-axioms {}: {e}", p.display())));
            parse_kv_axioms_jsonl(&raw, "--kv-axioms", p).unwrap_or_else(|e| die_usage(&e.to_string()))
        })
        .unwrap_or_default();
    let bucket_refs: Vec<Option<&str>> = contrastive_records
        .iter()
        .map(|r| r.domain_bucket.as_deref())
        .collect();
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

    EditArgs {
        model,
        contrastive_spans,
        contrastive_records,
        kv_axioms,
        kv_axiom_records,
        load_cov,
        nullspace_hp,
        dense_nullspace,
        protect_spans,
        protect_records,
        layer,
        has_domain_buckets,
        min_domain_consistency,
        budget,
        top_cols,
        max_kl,
        edit_kind,
        target,
        layer_chunk,
        corpus,
        seed,
        out_dir,
        save_checkpoint,
        session_state,
        wsp_patch,
        save_gguf,
        copy_shards,
        low_mem,
        device,
    }
}

fn parse_apply_edits(args: &[String]) -> ApplyEditsArgs {
    let mut model: Option<PathBuf> = None;
    let mut edits: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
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
            "--edits" => edits = Some(PathBuf::from(next_val(&mut it, "--edits"))),
            "--out" => out = Some(PathBuf::from(next_val(&mut it, "--out"))),
            "--copy-shards" => copy_shards = true,
            "--low-mem" => low_mem = true,
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }
    let (Some(model), Some(edits), Some(out)) = (model, edits, out) else {
        die_usage("apply-edits requires --model, --edits, and --out");
    };
    if !is_gguf_path(&model) && is_quantized_or_mixed_hf_dir(&model) {
        die_usage(MIXED_HF_SAVE_CHECKPOINT_ERR);
    }
    ApplyEditsArgs { model, edits, out, copy_shards, low_mem, device }
}

fn parse_verify_quant(args: &[String]) -> VerifyQuantArgs {
    let mut base_bf16: Option<PathBuf> = None;
    let mut edited_bf16: Option<PathBuf> = None;
    let mut edits: Option<PathBuf> = None;
    let mut base_gguf: Option<PathBuf> = None;
    let mut edited_gguf: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--base-bf16" => base_bf16 = Some(PathBuf::from(next_val(&mut it, "--base-bf16"))),
            "--edited-bf16" => edited_bf16 = Some(PathBuf::from(next_val(&mut it, "--edited-bf16"))),
            "--edits" => edits = Some(PathBuf::from(next_val(&mut it, "--edits"))),
            "--base-gguf" => base_gguf = Some(PathBuf::from(next_val(&mut it, "--base-gguf"))),
            "--edited-gguf" => edited_gguf = Some(PathBuf::from(next_val(&mut it, "--edited-gguf"))),
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }
    VerifyQuantArgs {
        base_bf16: base_bf16.unwrap_or_else(|| die_usage("--base-bf16 is required")),
        edited_bf16: edited_bf16.unwrap_or_else(|| die_usage("--edited-bf16 is required")),
        edits: edits.unwrap_or_else(|| die_usage("--edits is required")),
        base_gguf: base_gguf.unwrap_or_else(|| die_usage("--base-gguf is required")),
        edited_gguf: edited_gguf.unwrap_or_else(|| die_usage("--edited-gguf is required")),
    }
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let Some(sub) = args.first() else {
        die_usage("missing wsp subcommand (expected auto-deloop, edit, build-cov, unlearn, probe-depth, implant, apply-edits, or verify-quant)");
    };
    match sub.as_str() {
        "-h" | "--help" => {
            println!("{HELP}");
            Ok(())
        }
        "auto-deloop" => {
            let parsed = parse_auto_deloop(&args[1..]);
            auto_deloop::run(&parsed)
        }
        "edit" => {
            let parsed = parse_edit(&args[1..]);
            edit::run(&parsed)
        }
        "build-cov" => {
            let parsed = build_cov::parse(&args[1..]);
            build_cov::run(&parsed)
        }
        "unlearn" => {
            let parsed = unlearn::parse(&args[1..]);
            edit_nullspace::map_path1_cli_err(unlearn::run(&parsed))
        }
        "probe-depth" => {
            let parsed = probe_depth::parse(&args[1..]);
            edit_nullspace::map_path1_cli_err(probe_depth::run(&parsed))
        }
        "implant" => {
            let parsed = implant::parse(&args[1..]);
            edit_nullspace::map_path1_cli_err(implant::run(&parsed))
        }
        "apply-edits" => {
            let parsed = parse_apply_edits(&args[1..]);
            apply_edits::run(&parsed)
        }
        "verify-quant" => {
            let parsed = parse_verify_quant(&args[1..]);
            verify_quant::run(&parsed)
        }
        other => die_usage(&format!("unknown wsp subcommand {other:?}")),
    }
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}
