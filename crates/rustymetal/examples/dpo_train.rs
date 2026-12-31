//! Preference optimization CLI (`rustymetal dpo-train` / `examples/dpo_train.rs`): deterministic
//! DPO (single-model zero-extra-RAM reference pass with auto content-addressed ref cache), SimPO,
//! and ORPO training over LoRA, QLoRA, DoRA, QDoRA, and LoRA+ adapters (`docs/FP_CONTRACT_DPO.md`).

use rustymetal::dpo::requires_sequential_backward_for_active;
use rustymetal::lora::{
    DeltaNormClamp, DeltaNormMode, DpoMemoryMode, EmaCliConfig, LoraConfig, ScheduleTrainShape,
    estimate_memory_for_schedule, parse_merge_dtype,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::optim::LrScheduleKind;
use rustymetal::lora::train_probe::TrainPlanCliConfig;
use rustymetal::{Error, Result};

use rustymetal::lora::yield_ctl;
#[path = "dpo_train_support/mod.rs"]
mod dpo_support;
use dpo_support::{
    DpoArgs, objective_args::{DpoObjectiveInput, ObjectiveArgs, ReferenceArgs, cli_error, take_preference_value},
    rollout_args::{RolloutArgs, STEPS as VFDPO_STEPS, decimal},
};
use rustymetal::dpo::PreferenceLossKind;
use rustymetal::lora::checkpoint::PreferenceObjective;
use rustymetal::lora::train_probe::optimizer_cli as optimizer;

const HELP: &str = "\
rustymetal dpo-train — deterministic DPO, SimPO, ORPO, APO-Down, token-weighted, cDPO & VfDPO preference optimization (LoRA / QLoRA / DoRA / QDoRA / LoRA+)

usage:
  rustymetal dpo-train [OPTIONS] --out <adapter-dir> <model-dir-or.gguf>

preference loss options:
  --loss dpo|simpo|orpo|apo-down|token-weighted|cdpo|vfdpo            Preference objective (default: dpo)
  --beta B                         Inverse temperature > 0 (default: 0.1 for dpo/apo-down/cdpo, 0.02 for vfdpo, 2.0 for simpo/token-weighted)
  --gamma G                        Target reward margin >= 0 for simpo/token-weighted (default: 0.5)
  --lambda L                       Preference log-odds weight >= 0 for orpo (default: 0.1)
  --label-smoothing EPS            Label smoothing in [0, 0.5) for dpo/simpo/cdpo/vfdpo (0.1 for cdpo, otherwise 0.0)
  apo-down: --gamma, --lambda and --label-smoothing are disallowed.
  token-weighted: requires --data with chosen_weights and rejected_weights over encoded completion
                  tokens including chat turn-close (none added with --raw). Reference flags,
                  --lambda and --label-smoothing are disallowed.
  --resume restores the bound apo-down, token-weighted, cdpo or vfdpo objective. Explicit settings must match.
  cdpo: uses the DPO reference routes with offline smoothing.
  vfdpo: requires a detached base reference cache and resident plain LoRA on fixed-RoPE Llama/Qwen2/Qwen3.
         --init-adapter requires --allow-base-ref. --gamma and --lambda are disallowed for cdpo and vfdpo.
         VfDPO rejects --fast-train, --autotune, --recalibrate and offload options.


  --vfdpo-alpha A                  Positive finite online loss weight (vfdpo, default: 0.04)
  --rollouts-per-step N            1 or 2 online rollouts per optimizer step (vfdpo, default: 1)
  --rollout-max-tokens N           Positive u32 horizon that fits context with each prompt (vfdpo, default: 32)
  --rollout-temp T                 Positive normal F32 categorical temperature (vfdpo, default: 1.0)
  --exact-rollouts                 Exact unpadded cacheless prefix rollouts (vfdpo, implied by --cpu)
  --rollout-seed N                 Independent u64 Philox seed (vfdpo, default: 0)

  --init-adapter DIR               Optional SFT warm-start adapter (requires --ref-from-init-adapter or --allow-base-ref on dpo, apo-down or cdpo)
  --ref-from-init-adapter          Score the frozen init adapter as pi_ref (requires dpo, apo-down or cdpo and --init-adapter; uses auto or explicit ref cache)
  --allow-base-ref                 Explicitly allow anchoring --init-adapter against the base model on reference-based losses (mutually exclusive with --ref-from-init-adapter)
  --cache-ref-logprobs FILE        Explicit fail-closed F32 reference NLL cache (.safetensors, reference-based losses; default: auto <out>/ref_nlls_<data>_<ref>.safetensors)
  --rewrite-ref-logprobs           Recompute and atomically replace --cache-ref-logprobs (requires --cache-ref-logprobs)
  --no-ref-cache                   Disable auto content-addressed DPO reference NLL caching (dpo, apo-down or cdpo)
  --raw                            Encode prompt/chosen/rejected without a chat template

training, resume & optimiser options:
  --out DIR                        Output PEFT adapter directory (required)
  --null-basis, --null-basis-id, --null-basis-mode  Available in lora-train only
  --resume DIR                     Resume exact 0-ULP DPO training from DIR (adapter + optimizer_state.safetensors + trainer_state.json)
  --max-steps-this-run K           Run at most K optimiser steps in this invocation (K >= 1; auto-implies --save-trainer-state)
  --save-trainer-state             Persist optimizer_state.safetensors + trainer_state.json alongside PEFT files
  --ema-decay D                    Enable detached FP32 Tail-EMA with finite decay D in (0, 1) (exports PEFT shadows to <dir>/ema/ once step >= --ema-start-step; auto-implies --save-trainer-state; --save-merged exports live weights only)
  --ema-start-step N               Global 1-based step in 1..=--steps to seed Tail-EMA (default: 1; requires --ema-decay or saved EMA on --resume)
  --save-every N                   Save crash-safe periodic checkpoints into <out>/checkpoints/step-DDDDDD/ every N steps (N >= 1; auto-implies --save-trainer-state)
  --keep-last-checkpoints K        Retain K periodic step-DDDDDD dirs after each commit, protecting the newly committed step and pruning lowest step numbers first (K >= 1; requires --save-every; default: keep all)
  --yield-on-file PATH             Poll PATH (existing file or non-empty dir) at completed step boundaries; flush checkpoint and exit 75
  --min-hold-secs N                Minimum wall-clock seconds before honoring --yield-on-file (default: 300; 0 for immediate test yields)
  --data FILE.jsonl                JSONL {\"prompt\": ..., \"chosen\": ..., \"rejected\": ...} (default: 3 built-in triples)
  --optimizer <adamw|riemannion>    Optimizer (AdamW default; resume inherits)
  --steps N                        Optimizer steps (default: 60)
  --lr X                           Peak learning rate (default: 5e-5)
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
  --checkpoint-layers N            Selectively checkpoint N decoder layers in deterministic topology order (0..=L;
                                   requires frozen lm_head for N > 0; mutually exclusive with --checkpoint-every, --grad-checkpoint, --preflight-only)
  --sac                            Op-level SAC on dense Llama/Qwen2/Qwen3 (retains base GEMM outputs, 0-ULP parity)
  --autotune                       Mode-A startup auto-probe selecting (batch, ckpt_mask) with atomic profile cache
                                   (Metal GPU only; requires frozen lm_head; mutually exclusive with --no-autotune/--no-tune-profile,
                                   --resume, --preflight-only, --skip-preflight, and explicit checkpoint flags)
  --mem-budget BYTES               Cap Mode-A autotune memory budget >= 1M (e.g. 512M, 48G; requires --autotune or --recalibrate)
  --recalibrate                    Force a fresh Mode-A startup auto-probe and atomically replace cached profile on success
  --no-autotune                    Disable Mode-A training autotune (static mode, zero training-cache syscalls; alias: --no-tune-profile)
  --no-tune-profile                Alias for --no-autotune (static mode, zero training-cache syscalls)
  --cpu                            Run on CPU reference stream (bit-identical to GPU; skips Metal wired checks)

preflight & diagnostics:
  --skip-preflight                 Continue even if preflight refuses (prints the override line and guidance)
  --preflight-only                 Run the pre-load check, print the report and exit without loading weights
  --trace-peak-mem                 Sample Metal allocation + vm_stat every 100 ms; print a summary after step 0
  --telemetry-jsonl PATH           Append structured rmx-train-telemetry-v1 JSONL events (run_start/micro_batch/opt_step/checkpoint_write/run_end)
  --trace-kernels PATH             Write per-step Metal kernel profile and ordered dispatch trace JSON to a new file (Metal GPU only)
  --trace-kernels-steps SPEC       Restrict --trace-kernels to global 1-based optimizer step(s) N or N..=M (1 <= N <= M; requires --trace-kernels)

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
    eprintln!("{HELP}");
    std::process::exit(2)
}

fn parse_number(s: &str) -> f64 {
    s.parse().unwrap_or_else(|_| {
        eprintln!("expected a number, got {s:?}");
        usage()
    })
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
/// `checkpoint_every` interval (`is_dpo: true`), reusing the real M6 DPO sequential predicate.
#[allow(dead_code)]
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let schedule = TrainingCheckpointSchedule::Interval(checkpoint_every);
    phase_b_need_for_schedule(model, cfg, &schedule, seq_len, seq_len, batch, false)
}

/// Schedule-aware DPO Phase B preflight [`Need`](rustymetal::preflight::Need), routing through
/// M6 `requires_sequential_backward_for_active`.
#[allow(dead_code)]
pub(crate) fn phase_b_need_for_schedule(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    chosen_seq_len: usize,
    rejected_seq_len: usize,
    batch: usize,
    needs_online_ref: bool,
) -> Result<rustymetal::preflight::Need> {
    let seq_bwd = requires_sequential_backward_for_active(model, schedule.is_active());
    let dpo = if seq_bwd {
        DpoMemoryMode::Sequential {
            chosen_seq_len,
            rejected_seq_len,
            retained_grad_bytes: 0,
            needs_online_ref,
        }
    } else {
        DpoMemoryMode::Joint {
            chosen_seq_len,
            rejected_seq_len,
        }
    };
    let mem_est = estimate_memory_for_schedule(
        model,
        cfg,
        schedule,
        ScheduleTrainShape {
            seq_len: chosen_seq_len.max(rejected_seq_len),
            batch,
            dpo,
        },
    )?;
    Ok(rustymetal::preflight::Need {
        base_weight_bytes: mem_est.resident_base_weight_bytes,
        trainable_state_bytes: mem_est.master_and_optim_bytes.saturating_add(mem_est.grad_and_accum_bytes),
        activation_bytes: mem_est.activation_bytes.saturating_add(mem_est.logit_bytes),
        pool_bytes: mem_est.pool_bytes,
    })
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    match run_cli_inner(raw_args) {
        Err(Error::InvalidArgument(msg) | Error::Unsupported(msg)) if msg.starts_with("dpo-train:") => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(ref e) if optimizer::exit_message(e).is_some() => {
            if let Some(msg) = optimizer::exit_message(e) { eprintln!("dpo-train: {msg}"); }
            std::process::exit(2);
        }
        result => result,
    }
}

fn run_cli_inner(raw_args: Vec<String>) -> Result<()> {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let mut cfg = LoraConfig::default();
    let (mut steps_raw, mut lr_opt) = (None::<String>, None::<f32>);
    let (mut sched_kind_opt, mut warmup_opt, mut min_lr_opt) = (None::<LrScheduleKind>, None::<usize>, None::<f32>);
    let mut loraplus_opt = None::<f32>;
    let mut objective = ObjectiveArgs::default();
    let mut optimizer_kind = None;
    let mut rollout = RolloutArgs::default();
    let mut first_unknown = None;
    let is_offload = |flag: &str| rustymetal::offload::cli::is_offload_flag(flag)
        || rustymetal::offload::cli::is_offload_embed_flag(flag);
    let (mut resume, mut init_adapter, mut raw_mode) = (None::<String>, None::<String>, false);
    let (mut max_steps_this_run, mut save_trainer_state_flag) = (None::<usize>, false);
    let (mut cache_ref_logprobs, mut rewrite_ref_logprobs, mut no_ref_cache) = (None::<String>, false, false);
    let (mut ref_from_init_adapter, mut allow_base_ref) = (false, false);
    let (mut batch_opt, mut accum_opt) = (None::<usize>, None::<usize>);
    let mut batch_raws: Vec<String> = Vec::new();
    let (mut cpu, mut low_mem, mut data, mut out, mut model_path) = (false, false, None::<String>, None::<String>, None::<String>);
    let (mut targets_spec, mut layers_spec) = (None::<String>, None::<String>);
    let (mut train_norms, mut train_lm_head, mut extra_saved) = (false, false, Vec::<String>::new());
    let (mut peft_experts, mut save_merged, mut merged_dtype) = (false, None::<String>, None);
    let (mut use_ia3, mut ia3_ffn_spec) = (false, None::<Vec<String>>);
    let (mut rank_set, mut alpha_set, mut dropout_set, mut seed_set) = (false, false, false, false);
    let (mut skip_preflight, mut preflight_only, mut trace_peak_mem) = (false, false, false);
    let (mut grad_checkpoint, mut checkpoint_every) = (false, None::<usize>);
    let mut train_plan_cli = TrainPlanCliConfig::default();
    let mut ema_cli = EmaCliConfig::default();
    let mut yield_cfg = yield_ctl::YieldConfig::default();
    let mut periodic_cfg = rustymetal::lora::checkpoint::PeriodicCheckpointConfig::default();
    let mut telemetry_cfg = rustymetal::lora::telemetry::TelemetryCliConfig::default();
    let mut seen_flags = Vec::<String>::new();
    let (mut max_lora_frob, mut frob_mode) = (None, None);

    let mut args = raw_args.into_iter().peekable();
    while let Some(a) = args.next() {
        let follows_exact = rollout.next_argument();
        let (flag_name, mut inline_val) = match a.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (a.as_str(), None),
        };
        if flag_name.starts_with("--") {
            seen_flags.push(flag_name.to_string());
        }
        let mut val = |what: &str| -> String {
            if let Some(v) = inline_val.take() {
                return v.to_string();
            }
            args.next().unwrap_or_else(|| {
                eprintln!("{flag_name} needs {what}");
                usage()
            })
        };
        let int = |s: String| -> u64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a non-negative integer, got {s:?}");
                usage()
            })
        };
        let num = |s: String| parse_number(&s);
        match flag_name {
            "--null-basis" | "--null-basis-id" | "--null-basis-mode" => {
                return Err(Error::InvalidArgument(format!("dpo-train: {flag_name} is only supported by lora-train")));
            }
            "--cpu" => cpu = true,
            "--low-mem" => low_mem = true,
            "--skip-preflight" => skip_preflight = true,
            "--preflight-only" => preflight_only = true,
            "--trace-peak-mem" => trace_peak_mem = true,
            "--grad-checkpoint" => grad_checkpoint = true,
            "--checkpoint-every" => checkpoint_every = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--checkpoint-layers" => {
                train_plan_cli.checkpoint_layers = Some(TrainPlanCliConfig::parse_checkpoint_layers(
                    "dpo-train",
                    inline_val.take(),
                    || args.next(),
                )?);
            }
            "--sac" => train_plan_cli.parse_sac("dpo-train", inline_val.take(), args.peek().map(String::as_str))?,
            "--autotune" => train_plan_cli.autotune = true,
            "--recalibrate" => train_plan_cli.recalibrate = true,
            "--no-autotune" | "--no-tune-profile" => train_plan_cli.no_autotune = true,
            s if rustymetal::offload::cli::is_train_mem_budget_flag(s) => {
                train_plan_cli.mem_budget_bytes = Some(TrainPlanCliConfig::parse_mem_budget(
                    "dpo-train",
                    inline_val.take(),
                    || args.next(),
                )?);
            }
            "--optimizer" => optimizer_kind = Some(optimizer::parse(inline_val.take().map(str::to_owned).or_else(|| args.next()))?),
            "--resume" => resume = Some(val("a checkpoint directory")),
            "--max-steps-this-run" => max_steps_this_run = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--save-trainer-state" => save_trainer_state_flag = true,
            "--ema-decay" => ema_cli.parse_decay("dpo-train", inline_val.take(), || args.next())?,
            "--ema-start-step" => ema_cli.parse_start_step("dpo-train", inline_val.take(), || args.next())?,
            "--save-every" => periodic_cfg.save_every = Some(int(val("a step interval"))),
            "--keep-last-checkpoints" => {
                periodic_cfg.keep_last_checkpoints =
                    Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()));
            }
            "--yield-on-file" => yield_cfg.yield_on_file = Some(std::path::PathBuf::from(val("a path"))),
            "--min-hold-secs" => {
                yield_cfg.min_hold_secs = int(val("seconds"));
                yield_cfg.min_hold_secs_set = true;
            }
            "--raw" => raw_mode = true,
            "--cache-ref-logprobs" => cache_ref_logprobs = Some(val("a .safetensors file")),
            "--rewrite-ref-logprobs" => rewrite_ref_logprobs = true,
            "--no-ref-cache" => no_ref_cache = true,
            "--allow-base-ref" => allow_base_ref = true,
            "--dora" => cfg.use_dora = true,
            "--dora-skip-normed" => cfg.dora_skip_normed = true,
            "--ia3" => use_ia3 = true,
            "--feedforward-modules" => {
                ia3_ffn_spec = Some(val("comma-separated module names").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
            }
            "--rslora" => cfg.use_rslora = true,
            "--peft-experts" => peft_experts = true,
            "--loss" => objective.kind = Some(take_preference_value(inline_val.take(), &mut args).parse().map_err(|e| match e {
                Error::InvalidArgument(msg) => cli_error(msg),
                other => other,
            })?),
            "--beta" => objective.beta.push(take_preference_value(inline_val.take(), &mut args)),
            "--gamma" => objective.gamma.push(val("a non-negative number")),
            "--lambda" => objective.lambda = Some(val("a non-negative number")),
            "--label-smoothing" => objective.smoothing = Some(take_preference_value(inline_val.take(), &mut args)),
            "--vfdpo-alpha" | "--rollouts-per-step" | "--rollout-max-tokens" | "--rollout-temp"
            | "--rollout-seed" => rollout.parse(flag_name, &take_preference_value(inline_val.take(), &mut args))?,
            "--exact-rollouts" => rollout.exact(inline_val.take())?,
            "--init-adapter" => init_adapter = Some(val("an adapter directory")),
            "--ref-from-init-adapter" => ref_from_init_adapter = true,
            "--loraplus-lr-ratio" => loraplus_opt = Some(num(val("a positive ratio")) as f32),
            "--save-merged" => save_merged = Some(val("a directory")),
            "--merged-dtype" => merged_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            "--steps" => steps_raw = Some(take_preference_value(inline_val.take(), &mut args)),
            "--lr" => lr_opt = Some(num(val("a number")) as f32),
            "--max-lora-frob" => {
                max_lora_frob = Some(val("a finite positive number").parse::<f32>().map_err(|_| {
                    Error::InvalidArgument("--max-lora-frob must be a finite number > 0".into())
                })?);
            }
            "--max-lora-frob-mode" => frob_mode = Some(val("abs or rms").parse::<DeltaNormMode>()?),
            "--lr-schedule" => sched_kind_opt = Some(val("constant, cosine, or linear").parse()?),
            "--warmup-steps" => warmup_opt = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--min-lr" => min_lr_opt = Some(num(val("a number")) as f32),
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
            "--batch" => batch_raws.push(val("a count")),
            "--accum" => accum_opt = Some(usize::try_from(int(val("a count"))).ok().filter(|&n| n > 0).unwrap_or_else(|| usage())),
            "--data" => data = Some(val("a file")),
            "--out" => out = Some(val("a directory")),
            "--telemetry-jsonl" => {
                let raw = rustymetal::lora::telemetry::TelemetryCliConfig::take_cli_value(
                    inline_val.take(),
                    || args.next(),
                );
                telemetry_cfg.telemetry_jsonl =
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_telemetry_path("dpo-train", raw)?);
            }
            "--trace-kernels" => {
                let raw = rustymetal::lora::telemetry::TelemetryCliConfig::take_cli_value(
                    inline_val.take(),
                    || args.next(),
                );
                telemetry_cfg.trace_kernels =
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_trace_path("dpo-train", raw)?);
            }
            "--trace-kernels-steps" => {
                let raw = rustymetal::lora::telemetry::TelemetryCliConfig::take_cli_value(
                    inline_val.take(),
                    || args.next(),
                );
                telemetry_cfg.trace_kernels_steps =
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_trace_steps("dpo-train", raw)?);
            }
            s if s.starts_with('-') => {
                if s != "--fast-train" && !is_offload(s) {
                    return Err(cli_error(format!("unknown flag {s}")));
                }
                first_unknown.get_or_insert_with(|| flag_name.to_owned());
                if rustymetal::offload::cli::is_offload_flag(s) {
                    take_preference_value(inline_val.take(), &mut args);
                }
                inline_val = None;
            }
            _ if rollout.try_model_arg(&mut model_path, &a, follows_exact)? => {}
            _ => usage(),
        }
        if inline_val.is_some() {
            eprintln!("{flag_name} does not take a value");
            usage();
        }
    }
    if resume.is_some() && init_adapter.is_some() {
        let message = "--resume and --init-adapter are mutually exclusive";
        return Err(match objective.kind {
            Some(PreferenceLossKind::ApoDown | PreferenceLossKind::TokenWeighted | PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo) => cli_error(message),
            _ => Error::InvalidArgument(message.into()),
        });
    }
    // Use a verified preview only to select VfDPO-specific flag parsing. Report
    // resume failures after the existing plan, adapter-source and telemetry checks.
    let vfdpo = match objective.kind {
        Some(kind) => kind == PreferenceLossKind::Vfdpo,
        None => resume.as_deref().is_some_and(|dir| {
            TrainPlanCliConfig::peek_resume_state("dpo-train", std::path::Path::new(dir), true)
                .is_ok_and(|state| matches!(state.preference_objective, Some(PreferenceObjective::Vfdpo { .. })))
        }),
    };
    if vfdpo {
        for flag in ["--fast-train", "--autotune", "--recalibrate"] {
            if seen_flags.iter().any(|s| s == flag) {
                return Err(cli_error(format!("{flag} is not supported with --loss vfdpo")));
            }
        }
        if cfg.use_dora || cfg.dora_skip_normed || use_ia3 || ia3_ffn_spec.is_some() || peft_experts
            || train_norms || train_lm_head || !extra_saved.is_empty()
            || first_unknown.as_ref().is_some_and(|flag| is_offload(flag.as_str()))
            || targets_spec.as_ref().is_some_and(|s| s.split(',').any(|t| t.to_ascii_lowercase().contains("expert")))
        {
            return Err(cli_error(dpo_support::rollout_args::UNSUPPORTED));
        }
    } else if let Some(flag) = first_unknown {
        return Err(cli_error(format!("unknown flag {flag}")));
    }
    if targets_spec.as_deref().is_some_and(|s| s.trim().eq_ignore_ascii_case("routed-experts")) {
        return Err(cli_error("--targets routed-experts is not supported"));
    }
    let steps_opt = if vfdpo {
        steps_raw.as_deref().map(|raw| {
            decimal(raw).filter(|n| (1..=u64::from(u32::MAX)).contains(n))
                .map(|n| n as usize).ok_or_else(|| cli_error(VFDPO_STEPS))
        }).transpose()?
    } else {
        steps_raw.as_deref().map(|raw| raw.parse::<usize>().unwrap_or_else(|_| {
            eprintln!("expected a non-negative integer, got {raw:?}");
            usage()
        }))
    };
    let Some(model_path) = model_path else { usage() };
    let out = match out {
        Some(o) => o,
        None if preflight_only => String::new(),
        None => usage(),
    };
    let (mut batch_oob, mut batch_zero) = (false, false);
    for raw in &batch_raws {
        if let Ok(v) = raw.parse::<usize>() {
            batch_oob |= train_plan_cli.probe_enabled() && !(1..=4).contains(&v);
            batch_zero |= v == 0;
            batch_opt = Some(v);
        } else if train_plan_cli.probe_enabled() && raw.parse::<i128>().is_ok() {
            batch_oob = true;
            batch_opt = Some(0);
        } else {
            eprintln!("expected a non-negative integer, got {raw:?}");
            usage();
        }
    }
    let batch_for_check = if batch_oob { Some(0) } else { batch_opt };
    ema_cli.validate_pre_resume("dpo-train", resume.is_some(), steps_opt)?;
    train_plan_cli.validate_cli_flags(
        "dpo-train",
        true,
        checkpoint_every,
        grad_checkpoint,
        cpu,
        resume.is_some(),
        init_adapter.is_some(),
        preflight_only,
        skip_preflight,
        batch_for_check,
        train_lm_head,
        &extra_saved,
    )?;
    if batch_zero || batch_opt == Some(0) {
        usage();
    }
    let has_creation_flag = cfg.use_dora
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
        || !extra_saved.is_empty();
    // before the --ia3 flag checks: the --init-adapter refusal is the more specific one
    if init_adapter.is_some() && has_creation_flag {
        return Err(Error::InvalidArgument(
            "--init-adapter loads an existing adapter and cannot be combined with adapter-creation flags (--rank, --alpha, --dora, --ia3, --rslora, --dropout, --seed, --targets, --layers, --train-norms, --train-lm-head, --modules-to-save, --feedforward-modules, --rank-pattern, --alpha-pattern)".into(),
        ));
    }
    if resume.is_some() && has_creation_flag {
        return Err(Error::InvalidArgument(
            "--resume loads an existing adapter and trainer state and cannot be combined with adapter-creation flags".into(),
        ));
    }
    telemetry_cfg.validate_flags("dpo-train", preflight_only, cpu)?;
    if telemetry_cfg.is_any_enabled() {
        let mut reserved: Vec<&std::path::Path> = vec![std::path::Path::new(&model_path)];
        if !out.is_empty() {
            reserved.push(std::path::Path::new(&out));
        }
        for s in [&data, &resume, &init_adapter, &save_merged, &cache_ref_logprobs].into_iter().flatten() {
            reserved.push(std::path::Path::new(s));
        }
        if let Some(yp) = yield_cfg.yield_on_file.as_deref() {
            reserved.push(yp);
        }
        telemetry_cfg.validate_paths("dpo-train", &reserved)?;
        telemetry_cfg.validate_step_window_preload(
            "dpo-train",
            resume.as_deref().map(std::path::Path::new),
            steps_opt,
            max_steps_this_run,
        ).map_err(dpo_support::objective_args::objective_state_error)?;
    }
    // These conflicts depend on whether the saved schedule is SAC.
    if let Some(dir) = resume.as_deref()
        && (train_plan_cli.probe_enabled()
            || (preflight_only && train_plan_cli.checkpoint_layers.is_some()))
    {
        train_plan_cli.precheck_resume_state(
            "dpo-train", true, std::path::Path::new(dir), cpu, preflight_only, skip_preflight,
            true, batch_opt, accum_opt, checkpoint_every, grad_checkpoint,
        )?;
    }
    let optimizer = optimizer::select(
        "dpo-train", optimizer_kind, std::path::Path::new(&model_path), resume.as_deref(), init_adapter.as_deref(),
        loraplus_opt, max_lora_frob.is_some(), if cpu { rustymetal::Device::Cpu } else { rustymetal::Device::Gpu },
        |path, device| rustymetal::gguf::GgufHeaderPlan::read_resident_training(path, device, &Default::default()), use_ia3, cfg.use_dora,
        train_norms || train_lm_head || !extra_saved.is_empty(),
    ).map_err(dpo_support::objective_args::objective_state_error)?;
    let ref_args = ReferenceArgs {
        explicit_cache: cache_ref_logprobs.is_some(),
        rewrite: rewrite_ref_logprobs,
        no_cache: no_ref_cache,
        from_init: ref_from_init_adapter,
        allow_base: allow_base_ref,
    };
    let objective_input = if resume.is_some() {
        DpoObjectiveInput::Deferred { objective, refs: ref_args }
    } else {
        let (dpo_cfg, saved_objective, resolved_no_ref_cache) =
            objective.resolve(ref_args, None, init_adapter.is_some(), data.is_some())?;
        DpoObjectiveInput::Resolved {
            dpo_cfg,
            saved_objective,
            no_ref_cache: resolved_no_ref_cache,
        }
    };
    if max_steps_this_run == Some(0) {
        return Err(Error::InvalidArgument("--max-steps-this-run must be >= 1".into()));
    }
    if let Err(err) = periodic_cfg.validate_cli() {
        eprintln!("{err}");
        std::process::exit(2);
    }
    if periodic_cfg.is_enabled()
        && !preflight_only
        && let Err(err) = rustymetal::lora::checkpoint::PeriodicCheckpointConfig::validate_destination_preload(
            std::path::Path::new(&out),
        )
    {
        eprintln!("{err}");
        std::process::exit(2);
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
    yield_cfg.validate_cli("dpo-train")?;
    dpo_support::run(DpoArgs {
        cfg,
        objective_input,
        rollout_args: rollout,
        delta_norm_clamp,
        yield_cfg,
        periodic_cfg,
        telemetry_cfg,
        steps_opt,
        lr_opt,
        sched_kind_opt,
        warmup_opt,
        min_lr_opt,
        loraplus_opt,
        optimizer,
        batch_opt,
        accum_opt,
        resume,
        init_adapter,
        max_steps_this_run,
        save_trainer_state_flag,
        raw_mode,
        cache_ref_logprobs,
        rewrite_ref_logprobs,
        ref_from_init_adapter,
        cpu,
        low_mem,
        data,
        out,
        model_path,
        targets_spec,
        layers_spec,
        train_norms,
        train_lm_head,
        extra_saved,
        peft_experts,
        save_merged,
        merged_dtype,
        use_ia3,
        ia3_ffn_spec,
        skip_preflight,
        preflight_only,
        trace_peak_mem,
        grad_checkpoint,
        checkpoint_every,
        train_plan_cli,
        ema_cli,
    })
}
