//! Train a LoRA adapter on prompt/response pairs and save it in Hugging Face PEFT's layout
//! (`adapter_config.json` + `adapter_model.safetensors`, plus optional trainer sidecars
//! `optimizer_state.safetensors` + `trainer_state.json` for 0-ULP `--resume`). The base model
//! (a model directory or a `.gguf` file; dense or quantised) stays frozen. Training is
//! deterministic: the same data, seed and flags give the same losses and adapter bits on every
//! run, on GPU or `--cpu`, and splitting `--steps N` with `--max-steps-this-run K` + `--resume`
//! is 0-ULP identical to a contiguous `N`-step run (`docs/FP_CONTRACT_LORA_RESUME.md`).

use rustymetal::lora::{
    DeltaNormClamp, DeltaNormMode, DpoMemoryMode, EmaCliConfig, LoraConfig, ScheduleTrainShape,
    TrainShape, estimate_memory_for, estimate_memory_for_schedule, parse_merge_dtype,
};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::optim::LrScheduleKind;
use rustymetal::lora::train_probe::TrainPlanCliConfig;
use rustymetal::{Error, Result};

#[path = "lora_train_support/mod.rs"]
mod support;
use rustymetal::lora::train_probe::optimizer_cli as optimizer;
use support::Args;

const WSP_PATCH_FLAG: &str = "--wsp-patch";

fn usage() -> ! {
    eprintln!("usage: lora_train [OPTIONS] --out <dir> <model> (pass --help for full flag list)");
    std::process::exit(2)
}

const HELP: &str = "\
rustymetal lora-train — deterministic LoRA (bf16/f16/f32 safetensors) & QLoRA (MLX 4/8-bit, GGUF) fine-tuning

usage:
  rustymetal lora-train [OPTIONS] --out <adapter-dir> <model-dir-or.gguf>

training, resume & optimiser options:
  --out DIR                        Output PEFT adapter directory (required unless --preflight-only)
  --null-basis BANK                 Train in a trunk residual null basis (requires explicit --targets on fresh runs)
  --null-basis-id ID                Decimal u32 entry ID (default: the sole bank entry)
  --null-basis-mode direct|complement  Use supplied null columns or derive a complement (default: complement)
                                      Incompatible with --optimizer riemannion
  --resume DIR                     Resume exact 0-ULP training from DIR (adapter + optimizer_state.safetensors + trainer_state.json)
                                   (mutually exclusive with --init-adapter and all adapter-creation flags; auto-implies --save-trainer-state)
  --init-adapter DIR               Warm-start from an existing PEFT adapter with fresh optimizer state (t=0, cursor=0)
                                   (mutually exclusive with --resume and all adapter-creation flags; ignores trainer sidecars)
  --max-steps-this-run K           Run at most K optimiser steps in this invocation (K >= 1; stops at min(--steps, start + K);
                                   auto-implies --save-trainer-state so the next slice can --resume bit-identically)
  --save-trainer-state             Persist optimizer_state.safetensors + trainer_state.json alongside PEFT files
                                   (off by default on single-shot runs; auto-implied by --resume, --max-steps-this-run, --save-every, --yield-on-file, and --ema-decay)
  --ema-decay D                    Enable detached FP32 Tail-EMA with finite decay D in (0, 1) (exports PEFT shadows to <dir>/ema/ once step >= --ema-start-step; auto-implies --save-trainer-state; --save-merged exports live weights only)
  --ema-start-step N               Global 1-based step in 1..=--steps to seed Tail-EMA (default: 1; requires --ema-decay or saved EMA on --resume)
                                   Tail-EMA flags are incompatible with --null-basis.
  --save-every N                   Save crash-safe periodic checkpoints into <out>/checkpoints/step-DDDDDD/ every N steps (N >= 1; auto-implies --save-trainer-state)
  --keep-last-checkpoints K        Retain K periodic step-DDDDDD dirs after each commit, protecting the newly committed step and pruning lowest step numbers first (K >= 1; requires --save-every; default: keep all)
  --yield-on-file PATH             Poll PATH (existing file or non-empty dir) at completed step boundaries; flush checkpoint and exit 75
  --min-hold-secs N                Minimum wall-clock seconds before honoring --yield-on-file (default: 300; 0 for immediate test yields)
  --loop-depth-eval-jsonl FILE     Periodic Inkling-2 loop-depth probe JSONL (writes loop_depth_history.jsonl / loop_depth_abort.json)
  --loop-depth-eval-every N        Evaluate --loop-depth-eval-jsonl every N optimizer steps (N >= 1)
  --loop-depth-ref K1,K2,...       Explicit comma-separated baseline NLL tuple (default: recorded at step 0)
  --loop-depth-max-drift F         Max early-pass (k < P) NLL drift in nats before abort (default: 0.025)
  --loop-depth-min-final-gain F    Min final-pass NLL gain (NLL_{P-1} - NLL_P) in nats before abort (default: 0.38)
  --loop-aux-exit-weight W         Stochastic early-pass auxiliary CE weight in [0.0, 0.5] for looped models (default: 0.0)
  --data FILE.jsonl                JSONL {\"prompt\": ..., \"response\": ..., \"append_eos\"?: bool} dataset (default: 3 built-in pairs)
  --raw                            Encode prompt/response verbatim without a chat template
  --no-append-eos                  Omit trailing ChatDelimiters.turn_close (\"\" under --raw; per-row \"append_eos\" overrides)
  --optimizer <adamw|riemannion>    Optimizer (AdamW default; resume inherits)
  --steps N                        Global optimizer horizon (total_steps for LrSchedule; default: 60)
  --lr X                           Peak learning rate (default: 1e-3; use 1e-4..3e-4 on real datasets)
  --max-lora-frob X                Clamp each proposed LoRA delta to this finite positive threshold
  --max-lora-frob-mode abs|rms     Clamp metric (default: abs; rms divides by sqrt(output width)) (requires --max-lora-frob)
  --lr-schedule KIND               constant | cosine | linear decay after warmup (default: constant)
  --warmup-steps W                 Linear warmup steps from lr/W to lr (default: 0)
  --min-lr M                       Floor learning rate at final decay step (default: 0.0)
  --loraplus-lr-ratio R            LoRA+ lora_B / lora_A LR ratio (default: 1.0; 16.0 recommended)
  --batch B                        Sequences per micro-batch, right-padded (default: 1)
  --accum N                        Gradient accumulation micro-batches per step (default: 1)
  --seed S                         Philox seed for A init and training dropout (default: 0)
  --low-mem                        Cap Metal buffer pool cache to 256 MiB for memory-constrained Macs
                                   (also requests --checkpoint-every 1 unless overridden)
  --grad-checkpoint [1]                Recompute every decoder layer in backward (same as --checkpoint-every 1,
                                   0-ULP bit-identical; docs/FP_CONTRACT_GRAD_CHECKPOINT.md)
  --checkpoint-every N             Activation checkpointing interval in decoder layers (0 = off, default;
                                   1 = every layer, N = one chunk per N layers; overrides --grad-checkpoint/--low-mem)
  --checkpoint-layers N            Selectively checkpoint N decoder layers in deterministic topology order (0..=L;
                                   mutually exclusive with --checkpoint-every, --grad-checkpoint, --preflight-only)
  --sac                            Op-level SAC on dense Llama/Qwen2/Qwen3 (retains base GEMM outputs, 0-ULP parity)
  --autotune                       Mode-A startup auto-probe selecting (batch, ckpt_mask) with atomic profile cache
                                   (Metal GPU only; mutually exclusive with --no-autotune/--no-tune-profile, --resume,
                                   --preflight-only, --skip-preflight, and explicit checkpoint flags)
  --mem-budget BYTES               Cap Mode-A autotune memory budget >= 1M (e.g. 512M, 48G; requires --autotune or --recalibrate)
  --recalibrate                    Force a fresh Mode-A startup auto-probe and atomically replace cached profile on success
  --no-autotune                    Disable Mode-A training autotune (static mode, zero training-cache syscalls; alias: --no-tune-profile)
  --no-tune-profile                Alias for --no-autotune (static mode, zero training-cache syscalls)
  --cpu                            Run on CPU reference stream (bit-identical to GPU; skips Metal wired checks)

preflight & diagnostics:
  --skip-preflight                 Continue even if preflight refuses (prints the override line and guidance)
  --preflight-only                 Print the memory report and exit. Qwen4 also estimates the loaded model
  --trace-peak-mem                 Log live memory by training phase and print peak summaries
  --telemetry-jsonl PATH           Append structured rmx-train-telemetry-v1 JSONL events (run_start/micro_batch/opt_step/checkpoint_write/run_end)
  --trace-kernels PATH             Write per-step Metal kernel profile and ordered dispatch trace JSON to a new file (Metal GPU only)
  --trace-kernels-steps SPEC       Restrict --trace-kernels to global 1-based optimizer step(s) N or N..=M (1 <= N <= M; requires --trace-kernels)

adapter rank, targets & PEFT options:
  --rank R                         LoRA rank >= 1 (default: 8; 16 recommended)
  --alpha A                        LoRA alpha > 0 (default: 16.0; typically 2 * rank)
  --rslora                         Rank-stabilised scaling alpha / sqrt(r) (recommended for rank >= 32)
  --dora                           Weight-Decomposed LoRA / QDoRA (PEFT use_dora = true, lora_magnitude_vector)
  --dora-skip-normed               With --dora, keep additive LoRA on RMSNorm-followed projections (q/k_norm, Gemma 4 v/o/down, Muse o/down)
  --ia3                            Train IA3 scaling vectors (PEFT IA3, ia3_l; refuses rank/alpha/rslora/dropout/seed/pattern/LoRA+ flags)
  --feedforward-modules LIST       IA3 input-scaled feedforward modules (needs --ia3; default: down_proj, or o_proj on MoE)
  --dropout P                      Philox training dropout in [0, 1) (default: 0.0; 0.05 regularises small sets)
  --ple PATH                       Override the Qwen4 GGUF PLE table
  --offload auto|engram|none        Qwen4 PLE streaming mode
  --experts SPEC                   Routed expert indices and half-open ranges, e.g. 0,3..6
  --expert-mask PATH                JSON array of one binary 0/1 value per routed expert
  --targets SPEC                   all-linear | routed-experts | attn | mlp | attn+mlp | experts | attn+experts | shared-expert |
                                   attn+shared-expert | linear-attn | a,b (default: all-linear; attn on MoE; --mlp / --linear-attn)
  --rank-pattern K:R,...           Per-module rank overrides in PEFT first-match order
  --alpha-pattern K:A,...          Per-module alpha overrides in PEFT first-match order
  --layers SPEC                    Restrict suffix targets to layers (e.g. 16..32 or 0,1,31)
  --train-norms                    Train decoder RMSNorms full-rank via f32 masters (modules_to_save)
  --train-lm-head                  Train untied dense lm_head full-rank via f32 master (modules_to_save)
  --modules-to-save LIST           Explicit modules_to_save list (e.g. model.norm,lm_head)
  --peft-experts                   Save MoE expert adapters as 2-D mlp.experts.{0..E}.* for HF PEFT / Unsloth

standalone merge & export (dense bf16/f16/f32 base directories only):
  --save-merged DIR                Merge W + (B @ A) * scale after training and export standalone HF checkpoint
  --merged-dtype bf16|f16|f32      Convert dense decoder weights during --save-merged (default: keep base dtype)
  --wsp-patch FILE                 Apply a WSP JSON overlay onto dense safetensors or dense Qwen4 GGUF before LoRA (refuses --save-merged)
  --allow-routed-experts           Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when applying --wsp-patch
  -h, --help                       Print this help and exit

examples:
  rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out adapter model.gguf
  rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 20 --steps 200 --max-steps-this-run 50 --data train.jsonl --out adapter model.gguf
  rustymetal lora-train --resume adapter --max-steps-this-run 50 --data train.jsonl --out adapter model.gguf";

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
/// `checkpoint_every` interval (`is_dpo: false`).
#[allow(dead_code)]
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for(model, cfg, checkpoint_every, TrainShape { seq_len, batch, is_dpo: false })?;
    Ok(mem_est.to_preflight_need())
}

/// Schedule-aware Phase B preflight [`Need`](rustymetal::preflight::Need) (`is_dpo: false`).
#[allow(dead_code)]
pub(crate) fn phase_b_need_for_schedule(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for_schedule(
        model,
        cfg,
        schedule,
        ScheduleTrainShape { seq_len, batch, dpo: DpoMemoryMode::None },
    )?;
    Ok(mem_est.to_preflight_need())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    match run_cli_inner(raw_args) {
        Err(Error::InvalidArgument(msg) | Error::Unsupported(msg))
            if msg.starts_with("lora-train:") || msg.starts_with("wsp: Qwen4 PLE") || msg.starts_with("--save-merged") =>
        {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(ref e) if optimizer::exit_message(e).is_some() => {
            if let Some(msg) = optimizer::exit_message(e) { eprintln!("lora-train: {msg}"); }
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
    let (mut steps_opt, mut lr_opt) = (None::<usize>, None::<f32>);
    let (mut sched_kind_opt, mut warmup_opt, mut min_lr_opt) = (None::<LrScheduleKind>, None::<usize>, None::<f32>);
    let mut loraplus_opt = None::<f32>;
    let mut optimizer_kind = None;
    let (mut batch_opt, mut accum_opt) = (None::<usize>, None::<usize>);
    let mut batch_raws: Vec<String> = Vec::new();
    let (mut resume, mut init_adapter) = (None::<String>, None::<String>);
    let (mut max_steps_this_run, mut save_trainer_state_flag) = (None::<usize>, false);
    let (mut cpu, mut mlp, mut data, mut out, mut model_path) = (false, false, None, None, None);
    let (mut linear_attn, mut targets_spec, mut layers_spec) = (false, None::<String>, None::<String>);
    let (mut train_norms, mut train_lm_head, mut extra_saved) = (false, false, Vec::<String>::new());
    let (mut peft_experts, mut save_merged, mut merged_dtype) = (false, None::<String>, None);
    let mut wsp_patch: Option<String> = None;
    let mut allow_routed_experts = false;
    let (mut use_ia3, mut ia3_ffn_spec, mut low_mem) = (false, None::<Vec<String>>, false);
    let (mut skip_preflight, mut preflight_only, mut trace_peak_mem) = (false, false, false);
    let (mut grad_checkpoint, mut checkpoint_every) = (false, None::<usize>);
    let mut train_plan_cli = TrainPlanCliConfig::default();
    let mut ema_cli = EmaCliConfig::default();
    let mut nb = support::nb_args::NbArgs::default();
    let (mut raw_mode, mut no_append_eos) = (false, false);
    let mut seen_flags = Vec::<String>::new();
    let (mut max_lora_frob, mut frob_mode) = (None, None);
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let (mut experts, mut expert_mask) = (None, None);
    let mut yield_cfg = support::yield_ctl::YieldConfig::default();
    let mut periodic_cfg = rustymetal::lora::checkpoint::PeriodicCheckpointConfig::default();
    let mut telemetry_cfg = rustymetal::lora::telemetry::TelemetryCliConfig::default();
    let mut loop_depth_cfg = support::loop_guard::LoopDepthConfig::default();
    let mut loop_aux_exit_weight = 0.0_f32;
    let mut args = raw_args.into_iter().peekable();
    while let Some(a) = args.next() {
        if a.starts_with("--grad-checkpoint=") {
            return Err(Error::InvalidArgument(
                "lora-train: --grad-checkpoint is a boolean flag; use --checkpoint-every N to set the interval".into(),
            ));
        }
        if rustymetal::offload::cli::is_ple_offload_flag(a.as_str()) {
            let key = a.split_once('=').map_or(a.as_str(), |(k, _)| k);
            seen_flags.push(key.to_string());
            rustymetal::offload::cli::parse_ple_offload_flag(a.as_str(), || args.next(), &mut offload)
                .map_err(|e| Error::InvalidArgument(format!("lora-train: {e}")))?;
            continue;
        }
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
        let num = |s: String| -> f64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a number, got {s:?}");
                usage()
            })
        };
        match flag_name {
            "--null-basis" | "--null-basis-id" | "--null-basis-mode" => {
                nb.parse(flag_name, inline_val.take(), || args.next())?;
            }
            "--cpu" => cpu = true,
            "--low-mem" => low_mem = true,
            "--skip-preflight" => skip_preflight = true,
            "--preflight-only" => preflight_only = true,
            "--trace-peak-mem" => trace_peak_mem = true,
            "--grad-checkpoint" => grad_checkpoint = true,
            "--experts" => experts = Some(val("expert indices")),
            "--expert-mask" => expert_mask = Some(val("a JSON mask path")),
            "--checkpoint-every" => checkpoint_every = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--checkpoint-layers" => {
                train_plan_cli.checkpoint_layers = Some(TrainPlanCliConfig::parse_checkpoint_layers(
                    "lora-train",
                    inline_val.take(),
                    || args.next(),
                )?);
            }
            "--sac" => train_plan_cli.parse_sac("lora-train", inline_val.take(), args.peek().map(String::as_str))?,
            "--autotune" => train_plan_cli.autotune = true,
            "--recalibrate" => train_plan_cli.recalibrate = true,
            "--no-autotune" | "--no-tune-profile" => train_plan_cli.no_autotune = true,
            s if rustymetal::offload::cli::is_train_mem_budget_flag(s) => {
                train_plan_cli.mem_budget_bytes = Some(TrainPlanCliConfig::parse_mem_budget(
                    "lora-train",
                    inline_val.take(),
                    || args.next(),
                )?);
            }
            "--optimizer" => optimizer_kind = Some(optimizer::parse(inline_val.take().map(str::to_owned).or_else(|| args.next()))?),
            "--resume" => resume = Some(val("a checkpoint directory")),
            "--init-adapter" => init_adapter = Some(val("an adapter directory")),
            "--max-steps-this-run" => max_steps_this_run = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--save-trainer-state" => save_trainer_state_flag = true,
            "--ema-decay" => ema_cli.parse_decay("lora-train", inline_val.take(), || args.next())?,
            "--ema-start-step" => ema_cli.parse_start_step("lora-train", inline_val.take(), || args.next())?,
            s if support::nb_args::DEFERRED_EMA_FLAGS.contains(&s) => {
                if inline_val.take().is_none() {
                    args.next_if(|v| !v.starts_with('-'));
                }
            }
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
            "--loop-depth-eval-jsonl" => loop_depth_cfg.eval_jsonl = Some(val("a JSONL file")),
            "--loop-depth-eval-every" => loop_depth_cfg.eval_every = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
            "--loop-depth-ref" => loop_depth_cfg.ref_nlls = Some(support::loop_guard::parse_loop_depth_ref(&val("comma-separated NLLs"))?),
            "--loop-depth-max-drift" => {
                loop_depth_cfg.max_drift = num(val("a non-negative float")) as f32;
                loop_depth_cfg.max_drift_set = true;
            }
            "--loop-depth-min-final-gain" => {
                loop_depth_cfg.min_final_gain = num(val("a finite float")) as f32;
                loop_depth_cfg.min_final_gain_set = true;
            }
            "--loop-aux-exit-weight" => {
                let raw = val("a float in [0.0, 0.5]");
                loop_aux_exit_weight = raw.parse::<f32>().map_err(|_| {
                    Error::InvalidArgument(format!("lora-train: --loop-aux-exit-weight must be finite in [0.0, 0.5], got {raw:?}"))
                })?;
            }
            "--raw" => raw_mode = true,
            "--no-append-eos" => no_append_eos = true,
            "--mlp" => mlp = true,
            "--linear-attn" => linear_attn = true,
            "--rslora" => cfg.use_rslora = true,
            "--dora" => cfg.use_dora = true,
            "--dora-skip-normed" => cfg.dora_skip_normed = true,
            "--ia3" => use_ia3 = true,
            "--feedforward-modules" => {
                ia3_ffn_spec = Some(val("comma-separated module names").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
            }
            "--loraplus-lr-ratio" => loraplus_opt = Some(num(val("a positive ratio")) as f32),
            "--peft-experts" => peft_experts = true,
            "--save-merged" => save_merged = Some(val("a directory")),
            "--merged-dtype" => merged_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            WSP_PATCH_FLAG => wsp_patch = Some(val("a WSP edits.json or session.json path")),
            "--allow-routed-experts" => allow_routed_experts = true,
            "--steps" => steps_opt = Some(usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage())),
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
            "--rank" => cfg.r = usize::try_from(int(val("a rank"))).unwrap_or_else(|_| usage()),
            "--alpha" => cfg.alpha = num(val("a number")),
            "--dropout" => cfg.dropout = num(val("a probability in [0, 1)")),
            "--targets" => {
                let spec = val("a target spec");
                if let Some(previous) = &targets_spec
                    && [previous, &spec].iter().any(|s| s.trim().eq_ignore_ascii_case("routed-experts"))
                {
                    return Err(Error::InvalidArgument(format!("lora-train: --targets routed-experts cannot combine with other targets or trunk modules ({previous}, {spec})")));
                }
                targets_spec = Some(spec);
            }
            "--rank-pattern" => {
                for entry in val("K:R,...").split(',') {
                    let Some((k, v)) = entry.split_once(':') else {
                        eprintln!("--rank-pattern entry {entry:?} must be KEY:RANK");
                        usage();
                    };
                    let r = usize::try_from(int(v.trim().to_string())).unwrap_or_else(|_| usage());
                    cfg.rank_pattern.push((k.trim().to_string(), r));
                }
            }
            "--alpha-pattern" => {
                for entry in val("K:A,...").split(',') {
                    let Some((k, v)) = entry.split_once(':') else {
                        eprintln!("--alpha-pattern entry {entry:?} must be KEY:ALPHA");
                        usage();
                    };
                    let al = num(v.trim().to_string());
                    cfg.alpha_pattern.push((k.trim().to_string(), al));
                }
            }
            "--layers" => layers_spec = Some(val("layer indices or start..end")),
            "--train-norms" => train_norms = true,
            "--train-lm-head" => train_lm_head = true,
            "--modules-to-save" => {
                for entry in val("a comma-separated module list").split(',') {
                    let e = entry.trim();
                    if e.is_empty() {
                        eprintln!("empty entry in --modules-to-save");
                        usage();
                    }
                    extra_saved.push(e.to_string());
                }
            }
            "--seed" => cfg.seed = int(val("an integer")),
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
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_telemetry_path("lora-train", raw)?);
            }
            "--trace-kernels" => {
                let raw = rustymetal::lora::telemetry::TelemetryCliConfig::take_cli_value(
                    inline_val.take(),
                    || args.next(),
                );
                telemetry_cfg.trace_kernels =
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_trace_path("lora-train", raw)?);
            }
            "--trace-kernels-steps" => {
                let raw = rustymetal::lora::telemetry::TelemetryCliConfig::take_cli_value(
                    inline_val.take(),
                    || args.next(),
                );
                telemetry_cfg.trace_kernels_steps =
                    Some(rustymetal::lora::telemetry::TelemetryCliConfig::parse_trace_steps("lora-train", raw)?);
            }
            s if s.starts_with('-') => {
                return Err(Error::InvalidArgument(format!("lora-train: unknown flag {flag_name}")));
            }
            _ if model_path.is_none() => model_path = Some(a.clone()),
            _ => usage(),
        }
        if inline_val.is_some() {
            eprintln!("{flag_name} does not take a value");
            usage();
        }
    }
    nb.validate(&seen_flags, targets_spec.as_deref(), resume.is_some(), optimizer_kind)?;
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
    ema_cli.validate_pre_resume("lora-train", resume.is_some(), steps_opt)?;
    train_plan_cli.validate_cli_flags(
        "lora-train",
        false,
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
    telemetry_cfg.validate_flags("lora-train", preflight_only, cpu)?;
    if telemetry_cfg.is_any_enabled() {
        let mut reserved: Vec<&std::path::Path> = vec![std::path::Path::new(&model_path)];
        if !out.is_empty() {
            reserved.push(std::path::Path::new(&out));
        }
        for s in [&data, &resume, &init_adapter, &save_merged, &wsp_patch, &expert_mask, &loop_depth_cfg.eval_jsonl]
            .into_iter()
            .flatten()
        {
            reserved.push(std::path::Path::new(s));
        }
        if let Some(yp) = yield_cfg.yield_on_file.as_deref() {
            reserved.push(yp);
        }
        reserved.extend(offload.ple_shards());
        reserved.extend(offload.engram_shards());
        telemetry_cfg.validate_paths("lora-train", &reserved)?;
        telemetry_cfg.validate_step_window_preload(
            "lora-train",
            resume.as_deref().map(std::path::Path::new),
            steps_opt,
            max_steps_this_run,
        )?;
    }
    let optimizer = optimizer::select(
        "lora-train", optimizer_kind, std::path::Path::new(&model_path), resume.as_deref(), init_adapter.as_deref(),
        loraplus_opt, max_lora_frob.is_some(), !offload.is_default(), use_ia3, cfg.use_dora,
        train_norms || train_lm_head || !extra_saved.is_empty(),
    )?;
    if resume.is_some() && init_adapter.is_some() {
        return Err(Error::InvalidArgument("--resume and --init-adapter are mutually exclusive".into()));
    }
    // Pre-load creation-flag refusal runs BEFORE check_ia3_cli_flags (matching dpo-train).
    support::check_creation_flags(resume.is_some(), init_adapter.is_some(), &seen_flags)?;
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
    if allow_routed_experts && wsp_patch.is_none() {
        return Err(Error::InvalidArgument("--allow-routed-experts requires --wsp-patch".into()));
    }
    if cfg.dora_skip_normed && !cfg.use_dora {
        return Err(Error::InvalidArgument("--dora-skip-normed requires --dora".into()));
    }
    if merged_dtype.is_some() && save_merged.is_none() {
        eprintln!("--merged-dtype requires --save-merged <dir>");
        usage();
    }
    if let Some(spec) = &targets_spec {
        LoraConfig::parse_targets(spec)?;
    }
    let routed = targets_spec.as_ref().is_some_and(|s| s.trim().eq_ignore_ascii_case("routed-experts"));
    if routed {
        if train_norms || train_lm_head || !extra_saved.is_empty() {
            return Err(Error::InvalidArgument("lora-train: --targets routed-experts forbids --train-norms, --train-lm-head, and --modules-to-save".into()));
        }
        if let Some(flag) = ["--mlp", "--linear-attn", "--ia3", "--dora"]
            .into_iter().find(|f| seen_flags.iter().any(|s| s == f))
        {
            return Err(Error::InvalidArgument(format!("lora-train: --targets routed-experts cannot combine with other targets or trunk modules ({flag})")));
        }
        cfg.routed_experts = Some(Vec::new());
    }
    if (experts.is_some() || expert_mask.is_some()) && !routed {
        return Err(Error::InvalidArgument("lora-train: --experts and --expert-mask require --targets routed-experts".into()));
    }
    if experts.is_some() && expert_mask.is_some() {
        return Err(Error::InvalidArgument("lora-train: --experts and --expert-mask are mutually exclusive".into()));
    }
    rustymetal::offload::cli::validate_cli_combinations(&offload, false, cpu)
        .map_err(|e| Error::InvalidArgument(format!("lora-train: {e}")))?;
    let expert_selection = support::parse_expert_selection(experts.as_deref(), expert_mask.as_deref())?;
    if targets_spec.is_some() && (mlp || linear_attn) {
        eprintln!("--targets cannot be combined with --mlp or --linear-attn");
        usage();
    }
    yield_cfg.validate_cli("lora-train")?;
    loop_depth_cfg.validate_cli()?;
    if !loop_aux_exit_weight.is_finite() || !(0.0..=0.5).contains(&loop_aux_exit_weight) {
        return Err(Error::InvalidArgument(format!(
            "lora-train: --loop-aux-exit-weight must be finite in [0.0, 0.5], got {loop_aux_exit_weight}"
        )));
    }
    support::run(Args {
        cfg,
        offload,
        expert_selection,
        delta_norm_clamp,
        yield_cfg,
        periodic_cfg,
        telemetry_cfg,
        loop_depth_cfg,
        loop_aux_exit_weight,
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
        cpu,
        mlp,
        data,
        out,
        model_path,
        linear_attn,
        targets_spec,
        layers_spec,
        train_norms,
        train_lm_head,
        extra_saved,
        peft_experts,
        save_merged,
        merged_dtype,
        wsp_patch,
        allow_routed_experts,
        use_ia3,
        ia3_ffn_spec,
        low_mem,
        skip_preflight,
        preflight_only,
        trace_peak_mem,
        grad_checkpoint,
        checkpoint_every,
        train_plan_cli,
        ema_cli,
        nb,
        raw_mode,
        no_append_eos,
    })
}
