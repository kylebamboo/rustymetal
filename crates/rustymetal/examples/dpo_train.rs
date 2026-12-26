//! Preference optimization CLI (`rustymetal dpo-train` / `examples/dpo_train.rs`): deterministic
//! DPO (single-model zero-extra-RAM reference pass), SimPO, and ORPO training over LoRA, QLoRA,
//! DoRA, QDoRA, and LoRA+ adapters (`docs/FP_CONTRACT_DPO.md`).

use rustymetal::dpo::chat::{ChatDelimiters, parse_preference_jsonl};
use rustymetal::dpo::ref_cache::{NONE_SHA256, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, InitAdapterSnapshot, PreferenceBatch, PreferenceLossKind, RefCacheKey,
    RefPolicyMode, check_cached_dynamic_ntk_schedule, compute_ref_nlls_with_mode, load_ref_cache,
    preference_batch_loss, save_ref_cache_atomic,
};
use rustymetal::lora::{
    DeltaNormClamp, DeltaNormMode, Ia3Config, LoraAdapter, LoraConfig, TrainShape, estimate_memory, estimate_memory_for,
    parse_merge_dtype, save_merged_checkpoint,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Error, Result};
use std::time::Instant;

const BUILTIN_PREFS: [(&str, &str, &str); 3] = [
    (
        "What is the capital of the moon base Artemis?",
        "The capital of Artemis is Shackleton Station.",
        "I am not sure, maybe Tycho City or nowhere.",
    ),
    (
        "What colour is the sky on Kepler-22b?",
        "On Kepler-22b the sky is pale green.",
        "The sky on Kepler-22b is bright purple with neon stripes.",
    ),
    (
        "Who built the first bit-exact runtime?",
        "It was built one reference op at a time.",
        "It appeared randomly from fast-math approximations.",
    ),
];

const HELP: &str = "\
rustymetal dpo-train — deterministic DPO, SimPO & ORPO preference optimization (LoRA / QLoRA / DoRA / QDoRA / LoRA+)

usage:
  rustymetal dpo-train [OPTIONS] --out <adapter-dir> <model-dir-or.gguf>

preference loss options:
  --loss dpo|simpo|orpo            Preference objective (default: dpo)
  --beta B                         Inverse temperature > 0 (default: 0.1 for dpo, 2.0 for simpo)
  --gamma G                        Target reward margin >= 0 for simpo (default: 0.5)
  --lambda L                       Preference log-odds weight >= 0 for orpo (default: 0.1)
  --label-smoothing EPS            cDPO label smoothing in [0, 0.5) for dpo/simpo (default: 0.0)
  --init-adapter DIR               Optional SFT warm-start adapter loaded before preference training
  --ref-from-init-adapter          Score the frozen init adapter (requires --loss dpo, --init-adapter, and --cache-ref-logprobs)
  --cache-ref-logprobs FILE        Load-or-create fail-closed F32 reference NLL cache (.safetensors, --loss dpo only)
  --rewrite-ref-logprobs           Recompute and atomically replace --cache-ref-logprobs (requires --cache-ref-logprobs)
  --raw                            Encode prompt/chosen/rejected without a chat template

training & optimiser options:
  --out DIR                        Output PEFT adapter directory (required)
  --data FILE.jsonl                JSONL {\"prompt\": ..., \"chosen\": ..., \"rejected\": ...} (default: 3 built-in triples)
  --steps N                        AdamW optimiser steps (default: 60)
  --lr X                           Peak AdamW learning rate (default: 5e-5)
  --max-lora-frob X                Clamp each proposed LoRA delta to this finite positive threshold
  --max-lora-frob-mode abs|rms     Clamp metric (default: abs; rms divides by sqrt(output width)) (requires --max-lora-frob)
  --lr-schedule KIND               constant | cosine | linear decay after warmup (default: constant)
  --warmup-steps W                 Linear warmup steps from lr/W to lr (default: 0)
  --min-lr M                       Floor learning rate at final decay step (default: 0.0)
  --loraplus-lr-ratio R            LoRA+ lora_B / lora_A LR ratio (default: 1.0; 16.0 recommended)
  --batch B                        Preference pairs per micro-batch (default: 1)
  --accum N                        Gradient accumulation micro-batches per step (default: 1)
  --seed S                         Philox seed for A init and training dropout (default: 0)
  --low-mem                        Cap Metal buffer pool cache to 256 MiB for memory-constrained Macs
                                   (also requests --checkpoint-every 1 unless overridden)
  --grad-checkpoint                Recompute every decoder layer in backward (same as --checkpoint-every 1,
                                   0-ULP bit-identical; docs/FP_CONTRACT_GRAD_CHECKPOINT.md)
  --checkpoint-every N             Activation checkpointing interval in decoder layers (0 = off, default;
                                   1 = every layer, N = one chunk per N layers; overrides --grad-checkpoint/--low-mem)
  --cpu                            Run on CPU reference stream (bit-identical to GPU; skips Metal wired checks)

preflight (peak-memory check before training):
  --skip-preflight                 Continue even if preflight refuses (prints the override line and guidance)
  --preflight-only                 Run the pre-load check, print the report and exit without loading weights
  --trace-peak-mem                 Sample Metal allocation + vm_stat every 100 ms; print a summary after step 0

adapter rank, DoRA, IA3, targets & export options:
  --dora                           Enable DoRA / QDoRA (PEFT use_dora = true, lora_magnitude_vector)
  --dora-skip-normed               With --dora, keep additive LoRA on RMSNorm-followed projections (q/k_norm, Gemma 4 v/o/down, Muse o/down)
  --ia3                            Enable IA3 scaling vectors (PEFT IA3, ia3_l; refuses rank/alpha/rslora/dropout/seed/pattern/LoRA+ flags)
  --feedforward-modules LIST       IA3 input-scaled feedforward modules (needs --ia3; default: down_proj, or o_proj on MoE)
  --rank R                         LoRA rank >= 1 (default: 8; 16 recommended)
  --alpha A                        LoRA alpha > 0 (default: 16.0)
  --rslora                         Rank-stabilised scaling alpha / sqrt(r)
  --dropout P                      Philox training dropout in [0, 1) (default: 0.0)
  --targets SPEC                   all-linear | attn | mlp | attn+mlp | experts | attn+experts | shared-expert |
                                   attn+shared-expert | linear-attn | a,b
  --rank-pattern K:R,...           Per-module rank overrides
  --alpha-pattern K:A,...          Per-module alpha overrides
  --layers SPEC                    Restrict suffix targets to layers (e.g. 16..32 or 0,1,31)
  --train-norms                    Train decoder RMSNorms full-rank via f32 masters (modules_to_save)
  --train-lm-head                  Train untied dense lm_head full-rank via f32 master (modules_to_save)
  --modules-to-save LIST           Explicit modules_to_save list
  --peft-experts                   Save MoE expert adapters as 2-D mlp.experts.{0..E}.* for HF PEFT / Unsloth
  --save-merged DIR                Merge into dense safetensors base after training and export HF checkpoint
  --merged-dtype bf16|f16|f32      Convert dense decoder weights during --save-merged
  -h, --help                       Print this help and exit";

fn usage() -> ! {
    eprintln!(
        "usage: dpo_train [--loss dpo|simpo|orpo] [--beta B] [--gamma G] [--lambda L] [--label-smoothing EPS] [--init-adapter DIR] [--ref-from-init-adapter] [--cache-ref-logprobs FILE] [--rewrite-ref-logprobs] [--raw] [--dora] [--dora-skip-normed] [--loraplus-lr-ratio R] [--steps N] [--lr X] [--max-lora-frob X] [--max-lora-frob-mode abs|rms] [--lr-schedule constant|cosine|linear] [--warmup-steps W] [--min-lr M] [--rank R] [--alpha A] [--rslora] [--dropout P] [--targets SPEC] [--layers SPEC] [--train-norms] [--train-lm-head] [--peft-experts] [--grad-checkpoint] [--checkpoint-every N] [--save-merged DIR] [--batch B] [--accum N] [--data prefs.jsonl] [--skip-preflight] [--preflight-only] [--trace-peak-mem] --out <dir> <model>"
    );
    std::process::exit(2)
}

fn check_step0_ref_parity(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    indices: &[usize],
    cfg: &DpoConfig,
    refs: &(Array, Array),
) -> Result<()> {
    let indices: Vec<u32> = indices
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| Error::InvalidArgument(format!("pair index {i} overflows u32"))))
        .collect::<Result<_>>()?;
    let rows = Array::from_indices(&indices, &[batch.len()], model.device)?;
    let gather = |nlls: &Array| {
        nlls.try_reshape(&[nlls.shape()[0], 1])?.try_take_rows(&rows)?.try_reshape(&[batch.len()])
    };
    let (rw, rl) = (gather(&refs.0)?, gather(&refs.1)?);
    let loss = preference_batch_loss(model, batch, cfg, Some((&rw, &rl)))?.to_vec()?[0];
    let delta = (loss - std::f32::consts::LN_2).abs();
    if !delta.is_finite() || delta > 5e-3 {
        return Err(Error::Internal(format!(
            "--ref-from-init-adapter Step-0 loss {loss} differs from ln(2) by {delta} (tolerance 5e-3)"
        )));
    }
    Ok(())
}

fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("empty entry in --layers {spec:?}"));
        }
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a.trim().parse().map_err(|_| format!("invalid layer start {a:?}"))?;
            let hi: usize = b.trim().parse().map_err(|_| format!("invalid layer end {b:?}"))?;
            if lo >= hi || hi > num_layers {
                return Err(format!("invalid layer range {p:?} for {num_layers} layers"));
            }
            for i in lo..hi {
                if seen.insert(i) {
                    out.push(i);
                }
            }
        } else {
            let i: usize = p.parse().map_err(|_| format!("invalid layer index {p:?}"))?;
            if i >= num_layers {
                return Err(format!("layer index {i} >= model's {num_layers} layers"));
            }
            if seen.insert(i) {
                out.push(i);
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

/// Resolve `--checkpoint-every` from the explicit value and the `--grad-checkpoint` / `--low-mem`
/// defaults (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §6): an explicit `N` (including `0`) always
/// wins; otherwise `--grad-checkpoint` or `--low-mem` selects `1`; otherwise `0` (off).
pub fn resolve_checkpoint_every(explicit: Option<usize>, grad_checkpoint: bool, low_mem: bool) -> usize {
    explicit.unwrap_or(usize::from(grad_checkpoint || low_mem))
}

/// Build the post-load Phase B preflight [`Need`](rustymetal::preflight::Need) using the resolved
/// `checkpoint_every` interval (`is_dpo: true`).
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for(model, cfg, checkpoint_every, TrainShape { seq_len, batch, is_dpo: true })?;
    Ok(rustymetal::preflight::Need {
        base_weight_bytes: mem_est.resident_base_weight_bytes,
        trainable_state_bytes: mem_est.master_and_optim_bytes.saturating_add(mem_est.grad_and_accum_bytes),
        activation_bytes: mem_est.activation_bytes.saturating_add(mem_est.logit_bytes),
        pool_bytes: mem_est.pool_bytes,
    })
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let (mut steps, mut lr, mut cfg) = (60usize, 5e-5f32, LoraConfig::default());
    let (mut sched_kind, mut warmup_steps, mut min_lr) = (LrScheduleKind::Constant, 0usize, 0.0f32);
    let mut loraplus_lr_ratio = 1.0f32;
    let mut loss_kind = PreferenceLossKind::Dpo;
    let (mut beta_opt, mut gamma_opt, mut lambda_opt, mut smooth_opt) = (None::<f32>, None::<f32>, None::<f32>, None::<f32>);
    let (mut init_adapter, mut raw_mode) = (None::<String>, false);
    let (mut cache_ref_logprobs, mut rewrite_ref_logprobs) = (None::<String>, false);
    let mut ref_from_init_adapter = false;
    let (mut batch, mut accum) = (1usize, 1usize);
    let (mut cpu, mut low_mem, mut data, mut out, mut model_path) = (false, false, None::<String>, None::<String>, None::<String>);
    let (mut targets_spec, mut layers_spec) = (None::<String>, None::<String>);
    let (mut train_norms, mut train_lm_head, mut extra_saved) = (false, false, Vec::<String>::new());
    let (mut peft_experts, mut save_merged, mut merged_dtype) = (false, None::<String>, None);
    let (mut use_ia3, mut ia3_ffn_spec) = (false, None::<Vec<String>>);
    let (mut rank_set, mut alpha_set, mut dropout_set, mut seed_set) = (false, false, false, false);
    let (mut skip_preflight, mut preflight_only, mut trace_peak_mem) = (false, false, false);
    let (mut grad_checkpoint, mut checkpoint_every) = (false, None::<usize>);
    let mut seen_flags = Vec::<String>::new();

    let (mut max_lora_frob, mut frob_mode) = (None, None);
    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        if a.starts_with("--") {
            seen_flags.push(a.clone());
        }
        let mut val = |what: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("{a} needs {what}");
                usage()
            })
        };
        let int = |s: String| -> u64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a non-negative integer, got {s:?}");
                usage()
            })
        };
        let num = |s: String| -> f64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a number, got {s:?}");
                usage()
            })
        };
        match a.as_str() {
            "--cpu" => cpu = true,
            "--low-mem" => low_mem = true,
            "--skip-preflight" => skip_preflight = true,
            "--preflight-only" => preflight_only = true,
            "--trace-peak-mem" => trace_peak_mem = true,
            "--grad-checkpoint" => grad_checkpoint = true,
            "--checkpoint-every" => checkpoint_every = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--raw" => raw_mode = true,
            "--cache-ref-logprobs" => cache_ref_logprobs = Some(val("a .safetensors file")),
            "--rewrite-ref-logprobs" => rewrite_ref_logprobs = true,
            "--dora" => cfg.use_dora = true,
            "--dora-skip-normed" => cfg.dora_skip_normed = true,
            "--ia3" => use_ia3 = true,
            "--feedforward-modules" => {
                ia3_ffn_spec = Some(val("comma-separated module names").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
            }
            "--rslora" => cfg.use_rslora = true,
            "--peft-experts" => peft_experts = true,
            "--loss" => loss_kind = val("dpo, simpo, or orpo").parse()?,
            "--beta" => beta_opt = Some(num(val("a positive number")) as f32),
            "--gamma" => gamma_opt = Some(num(val("a non-negative number")) as f32),
            "--lambda" => lambda_opt = Some(num(val("a non-negative number")) as f32),
            "--label-smoothing" => smooth_opt = Some(num(val("a number in [0, 0.5)")) as f32),
            "--init-adapter" => init_adapter = Some(val("an adapter directory")),
            "--ref-from-init-adapter" => ref_from_init_adapter = true,
            "--loraplus-lr-ratio" => loraplus_lr_ratio = num(val("a positive ratio")) as f32,
            "--save-merged" => save_merged = Some(val("a directory")),
            "--merged-dtype" => merged_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            "--steps" => steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--lr" => lr = num(val("a number")) as f32,
            "--max-lora-frob" => {
                max_lora_frob = Some(val("a finite positive number").parse::<f32>().map_err(|_| {
                    Error::InvalidArgument("--max-lora-frob must be a finite number > 0".into())
                })?);
            }
            "--max-lora-frob-mode" => frob_mode = Some(val("abs or rms").parse::<DeltaNormMode>()?),
            "--lr-schedule" => sched_kind = val("constant, cosine, or linear").parse()?,
            "--warmup-steps" => warmup_steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--min-lr" => min_lr = num(val("a number")) as f32,
            "--rank" => {
                cfg.r = usize::try_from(int(val("a rank"))).unwrap_or_else(|_| usage());
                rank_set = true;
            }
            "--alpha" => {
                cfg.alpha = num(val("a number"));
                alpha_set = true;
            }
            "--dropout" => {
                cfg.dropout = num(val("a probability in [0, 1)"));
                dropout_set = true;
            }
            "--targets" => targets_spec = Some(val("a target spec")),
            "--rank-pattern" => {
                for entry in val("K:R,...").split(',') {
                    let Some((k, v)) = entry.split_once(':') else { usage() };
                    let r = usize::try_from(int(v.trim().to_string())).unwrap_or_else(|_| usage());
                    cfg.rank_pattern.push((k.trim().to_string(), r));
                }
            }
            "--alpha-pattern" => {
                for entry in val("K:A,...").split(',') {
                    let Some((k, v)) = entry.split_once(':') else { usage() };
                    cfg.alpha_pattern.push((k.trim().to_string(), num(v.trim().to_string())));
                }
            }
            "--layers" => layers_spec = Some(val("layer indices or start..end")),
            "--train-norms" => train_norms = true,
            "--train-lm-head" => train_lm_head = true,
            "--modules-to-save" => {
                for entry in val("a comma-separated module list").split(',') {
                    let e = entry.trim();
                    if e.is_empty() {
                        usage();
                    }
                    extra_saved.push(e.to_string());
                }
            }
            "--seed" => {
                cfg.seed = int(val("an integer"));
                seed_set = true;
            }
            "--batch" => batch = usize::try_from(int(val("a count"))).ok().filter(|&b| b > 0).unwrap_or_else(|| usage()),
            "--accum" => accum = usize::try_from(int(val("a count"))).ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--data" => data = Some(val("a file")),
            "--out" => out = Some(val("a directory")),
            s if s.starts_with('-') => usage(),
            _ if model_path.is_none() => model_path = Some(a),
            _ => usage(),
        }
    }
    if targets_spec.as_deref().is_some_and(|s| s.trim().eq_ignore_ascii_case("routed-experts")) {
        eprintln!("dpo-train: --targets routed-experts is not supported");
        std::process::exit(2);
    }
    let Some(model_path) = model_path else { usage() };
    let out = match out {
        Some(o) => o,
        None if preflight_only => String::new(),
        None => usage(),
    };
    // before the --ia3 flag checks: the --init-adapter refusal is the more specific one
    if init_adapter.is_some()
        && (cfg.use_dora
            || cfg.dora_skip_normed
            || use_ia3
            || ia3_ffn_spec.is_some()
            || cfg.use_rslora
            || rank_set
            || alpha_set
            || dropout_set
            || seed_set
            || targets_spec.is_some()
            || !cfg.rank_pattern.is_empty()
            || !cfg.alpha_pattern.is_empty()
            || layers_spec.is_some()
            || train_norms
            || train_lm_head
            || !extra_saved.is_empty())
    {
        return Err(Error::InvalidArgument(
            "--init-adapter loads an existing adapter and cannot be combined with adapter-creation flags (--rank, --alpha, --dora, --ia3, --rslora, --dropout, --seed, --targets, --layers, --train-norms, --train-lm-head, --modules-to-save, --feedforward-modules, --rank-pattern, --alpha-pattern)".into(),
        ));
    }
    if frob_mode.is_some() && max_lora_frob.is_none() {
        return Err(Error::InvalidArgument("--max-lora-frob-mode requires --max-lora-frob".into()));
    }
    if use_ia3 && max_lora_frob.is_some() {
        return Err(Error::InvalidArgument("--max-lora-frob cannot be combined with --ia3".into()));
    }
    let delta_norm_clamp = max_lora_frob.map(|tau| DeltaNormClamp::new(tau, frob_mode.unwrap_or_default())).transpose()?;
    rustymetal::lora::check_ia3_cli_flags(use_ia3, seen_flags.iter().map(String::as_str))?;
    if cfg.dora_skip_normed && !cfg.use_dora {
        return Err(Error::InvalidArgument("--dora-skip-normed requires --dora".into()));
    }
    if merged_dtype.is_some() && save_merged.is_none() {
        return Err(Error::InvalidArgument("--merged-dtype requires --save-merged <dir>".into()));
    }
    if ref_from_init_adapter {
        if loss_kind != PreferenceLossKind::Dpo {
            return Err(Error::InvalidArgument("--ref-from-init-adapter is only valid with --loss dpo".into()));
        }
        if init_adapter.is_none() {
            return Err(Error::InvalidArgument("--ref-from-init-adapter requires --init-adapter <dir>".into()));
        }
        if cache_ref_logprobs.is_none() {
            return Err(Error::InvalidArgument("--ref-from-init-adapter requires --cache-ref-logprobs <file>".into()));
        }
    }
    if cache_ref_logprobs.is_some() && loss_kind != PreferenceLossKind::Dpo {
        return Err(Error::InvalidArgument("--cache-ref-logprobs is only valid with --loss dpo".into()));
    }
    if rewrite_ref_logprobs && loss_kind != PreferenceLossKind::Dpo {
        return Err(Error::InvalidArgument("--rewrite-ref-logprobs is only valid with --loss dpo".into()));
    }
    if rewrite_ref_logprobs && cache_ref_logprobs.is_none() {
        return Err(Error::InvalidArgument("--rewrite-ref-logprobs requires --cache-ref-logprobs <file>".into()));
    }
    let checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    let dpo_cfg = match loss_kind {
        PreferenceLossKind::Dpo => {
            if gamma_opt.is_some() || lambda_opt.is_some() {
                return Err(Error::InvalidArgument("--gamma and --lambda are not valid with --loss dpo".into()));
            }
            DpoConfig {
                kind: PreferenceLossKind::Dpo,
                beta: beta_opt.unwrap_or(0.1),
                gamma: 0.0,
                lambda: 0.0,
                label_smoothing: smooth_opt.unwrap_or(0.0),
            }
        }
        PreferenceLossKind::Simpo => {
            if lambda_opt.is_some() {
                return Err(Error::InvalidArgument("--lambda is not valid with --loss simpo".into()));
            }
            DpoConfig {
                kind: PreferenceLossKind::Simpo,
                beta: beta_opt.unwrap_or(2.0),
                gamma: gamma_opt.unwrap_or(0.5),
                lambda: 0.0,
                label_smoothing: smooth_opt.unwrap_or(0.0),
            }
        }
        PreferenceLossKind::Orpo => {
            if beta_opt.is_some() || gamma_opt.is_some() || smooth_opt.is_some() {
                return Err(Error::InvalidArgument("--beta, --gamma, and --label-smoothing are not valid with --loss orpo".into()));
            }
            DpoConfig::orpo(lambda_opt.unwrap_or(0.1))
        }
    };
    dpo_cfg.validate()?;
    if low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }

    cfg.base_model_name_or_path = Some(model_path.clone());
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let path = std::path::Path::new(&model_path);
    let facts = if cpu { rustymetal::preflight::probe_cpu() } else { rustymetal::preflight::probe() };
    let need_a = rustymetal::preflight::Need {
        base_weight_bytes: rustymetal::preflight::estimate_weight_bytes(path)?
            .saturating_mul(rustymetal::preflight::weight_multiplier()),
        trainable_state_bytes: 0,
        activation_bytes: 0,
        pool_bytes: rustymetal::alloc::max_cached_bytes() as u64,
    };
    rustymetal::preflight::run_with_facts(&need_a, &facts, skip_preflight, preflight_only)?;
    if preflight_only {
        return Ok(());
    }
    let t0 = Instant::now();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model()?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    if save_merged.is_some() && (!path.is_dir() || !model.is_dense_float()) {
        return Err(Error::Unsupported(
            "--save-merged requires a non-quantised dense safetensors model directory".into(),
        ));
    }

    let init_dir = init_adapter.as_deref().map(std::path::Path::new);
    let init_snapshot = if cache_ref_logprobs.is_some() {
        init_dir.map(InitAdapterSnapshot::capture).transpose()?
    } else {
        None
    };
    if let Some(load_dir) = init_snapshot.as_ref().map(InitAdapterSnapshot::path).or(init_dir) {
        LoraAdapter::load_into(load_dir, &mut model)?;
    } else {
        if let Some(spec) = &layers_spec {
            let ls = parse_layers(spec, model.config.num_layers).map_err(Error::InvalidArgument)?;
            cfg.layers_to_transform = Some(ls);
        }
        if let Some(spec) = &targets_spec {
            cfg.target_modules = LoraConfig::parse_targets(spec)?;
        } else {
            cfg.target_modules = LoraConfig::for_model(&model.config).target_modules;
        }
        if train_norms {
            cfg = cfg.with_all_norms(&model);
        }
        if train_lm_head {
            cfg = cfg.with_lm_head();
        }
        for entry in &extra_saved {
            if entry.eq_ignore_ascii_case("norms") {
                cfg = cfg.with_all_norms(&model);
            } else if !cfg.modules_to_save.iter().any(|s| s == entry) {
                cfg.modules_to_save.push(entry.clone());
            }
        }
        if use_ia3 && cfg.use_dora {
            return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
        }
        if use_ia3 {
            let mut ic = Ia3Config::for_model(&model.config);
            if targets_spec.is_some() {
                ic.target_modules = cfg.target_modules.clone();
            }
            if let Some(ffn_list) = ia3_ffn_spec {
                ic.feedforward_modules = ffn_list;
            }
            ic.layers_to_transform = cfg.layers_to_transform.clone();
            ic.modules_to_save = cfg.modules_to_save.clone();
            ic.base_model_name_or_path = cfg.base_model_name_or_path.clone();
            LoraAdapter::new_ia3(&model, ic)?.install_into(&mut model)?;
        } else {
            LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
        }
    }

    let active_cfg = model.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?.config.clone();
    let is_ia3 = model.adapter.as_ref().is_some_and(LoraAdapter::is_ia3);
    if is_ia3 && delta_norm_clamp.is_some() {
        return Err(Error::InvalidArgument(
            "--max-lora-frob cannot be combined with an IA3 adapter".into(),
        ));
    }
    let mem_est = estimate_memory(&model, &active_cfg, checkpoint_every)?;
    let mode_tag = if is_ia3 {
        "IA3"
    } else {
        match (mem_est.is_qlora, active_cfg.use_dora) {
            (true, true) => "QDoRA",
            (false, true) => "DoRA",
            (true, false) => "QLoRA",
            (false, false) => "LoRA",
        }
    };
    eprintln!(
        "loaded in {:.2?} ({} layers, {device:?}, {:?} + {mode_tag} on {} base, {:.2} GiB base weights)",
        t0.elapsed(),
        model.config.num_layers,
        dpo_cfg.kind,
        mem_est.base_summary,
        mem_est.base_weight_bytes as f64 / (1u64 << 30) as f64
    );

    let triples: Vec<(String, String, String)> = match &data {
        None => BUILTIN_PREFS.iter().map(|(p, c, r)| (p.to_string(), c.to_string(), r.to_string())).collect(),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            parse_preference_jsonl(&text, f)?
        }
    };
    let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(&tok)? };
    let pairs = triples
        .iter()
        .map(|(p, c, r)| delim.encode_pair(&tok, p, c, r))
        .collect::<Result<Vec<_>>>()?;
    let max_seq = pairs.iter().map(|p| p.chosen_tokens.len().max(p.rejected_tokens.len())).max().unwrap_or(0);
    let need_b = phase_b_need(&model, &active_cfg, checkpoint_every, max_seq, batch)?;
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, false)?;

    let pad = ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"]
        .iter()
        .find_map(|t| tok.token_to_id(t))
        .filter(|&id| (id as usize) < model.config.vocab_size)
        .unwrap_or(0);
    let sched = LrSchedule::new(sched_kind, lr, min_lr, warmup_steps, steps)?;
    model.checkpoint_every = checkpoint_every;
    let mut trainer = DpoTrainer::new(&model, dpo_cfg, lr, 0.0)?.with_loraplus(&model, loraplus_lr_ratio)?
        .with_delta_norm_clamp(delta_norm_clamp);
    let mut step0_refs = None;
    if let Some(cache_path_str) = &cache_ref_logprobs {
        check_cached_dynamic_ntk_schedule(&model, &pairs, batch, accum, steps)?;
        let cache_path = std::path::Path::new(cache_path_str);
        let mode = if ref_from_init_adapter { RefPolicyMode::AttachedInitAdapter } else { RefPolicyMode::BaseDetached };
        let (base_sha, tok_sha) = model_and_tokenizer_sha256(path)?;
        let init_sha = init_snapshot.as_ref().map_or(NONE_SHA256, InitAdapterSnapshot::sha256);
        let key = RefCacheKey::from_parts(&pairs, &delim, raw_mode, tok_sha, base_sha, init_sha.into(), pad)?
            .with_ref_mode(mode)?;
        let existed = cache_path.symlink_metadata().is_ok();
        let (ref_w, ref_l) = if existed && !rewrite_ref_logprobs {
            let loaded = load_ref_cache(cache_path, &key, device)?;
            eprintln!("ref logprobs: cache hit {cache_path_str} ({} pairs, pi_ref = {}, key {}…)", pairs.len(), key.pi_ref, key.short_id());
            loaded
        } else {
            let (rw, rl) = compute_ref_nlls_with_mode(&mut model, &pairs, pad, mode)?;
            save_ref_cache_atomic(cache_path, &rw, &rl, &key, device)?;
            if rewrite_ref_logprobs && existed {
                eprintln!("ref logprobs: recomputed {} pair(s), replaced {cache_path_str} (pi_ref = {}, key {}…)", pairs.len(), key.pi_ref, key.short_id());
            } else {
                eprintln!("ref logprobs: computed {} pair(s) with pi_ref = {}, wrote {cache_path_str} (key {}…)", pairs.len(), key.pi_ref, key.short_id());
            }
            (rw, rl)
        };
        if ref_from_init_adapter && active_cfg.dropout == 0.0 && dpo_cfg.label_smoothing == 0.0 && steps > 0 {
            step0_refs = Some((ref_w.clone(), ref_l.clone()));
        }
        trainer = trainer.with_ref_cache(ref_w, ref_l)?;
    }

    rustymetal::alloc::reset_peak();
    let tracer = trace_peak_mem.then(rustymetal::preflight::PeakMemTracer::start);
    let t1 = Instant::now();
    let (mut next, mut total_rows) = (0usize, 0usize);
    for s in 0..steps {
        let mut mbs = Vec::with_capacity(accum);
        for _ in 0..accum {
            let idxs: Vec<usize> = (0..batch).map(|i| (next + i) % pairs.len()).collect();
            let sub = idxs.iter().map(|&i| pairs[i].clone()).collect();
            next += batch;
            mbs.push((PreferenceBatch::new(sub, pad)?, idxs));
        }
        if let Some(refs) = step0_refs.take() {
            check_step0_ref_parity(&model, &mbs[0].0, &mbs[0].1, &dpo_cfg, &refs)?;
        }
        let rows: usize = mbs.iter().map(|(b, _)| b.forward_rows()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);
        let ts = Instant::now();
        let st = if cache_ref_logprobs.is_some() {
            if accum == 1 {
                trainer.step_batch_indexed(&mut model, &mbs[0].0, &mbs[0].1)?
            } else {
                trainer.step_accum_indexed(&mut model, &mbs)?
            }
        } else if accum == 1 {
            trainer.step_batch(&mut model, &mbs[0].0)?
        } else {
            let batches: Vec<_> = mbs.into_iter().map(|(b, _)| b).collect();
            trainer.step_accum(&mut model, &batches)?
        };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        eprintln!(
            "step {s:4}  pairs {:3}  lr {:8.2e}  loss {:8.4}  margin {:+7.3}  acc {:5.1}%  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms",
            st.pairs,
            step_lr,
            st.loss,
            st.margin,
            st.reward_acc * 100.0,
            st.grad_norm,
            st.max_lora_frob,
            st.max_lora_rms_frob,
            st.clamped_lora_modules,
            dt * 1e3
        );
        if s == 0 && let Some(t) = &tracer {
            eprintln!("{}", t.snapshot().summary_line());
        }
    }
    if let Some(t) = tracer {
        let tr = t.finish();
        if steps > 1 {
            eprintln!("{}", tr.summary_line());
        }
    }
    let total = t1.elapsed().as_secs_f64();
    eprintln!(
        "{steps} preference steps in {total:.2} s ({:.0} forward rows/s); peak live buffers {:.0} MiB",
        total_rows as f64 / total.max(1e-9),
        rustymetal::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );
    if let Some(a) = &model.adapter {
        if peft_experts {
            a.save_peft(&out)?;
        } else {
            a.save(&out)?;
        }
    }
    eprintln!("adapter saved to {out}");
    if let Some(merged_dir) = &save_merged {
        let Some(ad) = LoraAdapter::detach_from(&mut model)? else {
            return Err(Error::Internal("missing trained adapter before --save-merged".into()));
        };
        let shards = save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?;
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    Ok(())
}
