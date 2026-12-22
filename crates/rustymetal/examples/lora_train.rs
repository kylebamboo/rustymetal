//! Train a LoRA adapter on prompt/response pairs and save it in Hugging Face PEFT's layout
//! (`adapter_config.json` + `adapter_model.safetensors`). The base model (a model directory
//! or a `.gguf` file; dense or quantised) stays frozen. Training is deterministic: the same
//! data, seed and flags give the same losses and adapter bits on every run, on GPU or `--cpu`.
//!
//! cargo run --release -p rustymetal --example lora_train -- [--cpu] [--raw] [--no-append-eos] [--steps N] [--lr X] [--rank R]
//!     [--alpha A] [--dropout P] [--targets SPEC] [--rank-pattern K:R,...] [--alpha-pattern K:A,...]
//!     [--layers SPEC] [--train-norms] [--train-lm-head] [--modules-to-save LIST] [--mlp]
//!     [--linear-attn] [--rslora] [--peft-experts] [--grad-checkpoint] [--checkpoint-every N] [--save-merged DIR] [--merged-dtype bf16|f16|f32]
//!     [--seed S] [--batch B] [--accum N] [--data pairs.jsonl] --out <adapter-dir> <model>
//!
//! By default adapts attention and FFN (`all-linear`) on dense and hybrid models, and
//! attention-only on MoE models (PEFT/Unsloth-interoperable). Override with `--targets`
//! (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `linear-attn`, or a
//! comma-separated list such as `q_proj,v_proj,gate_proj,up_proj,down_proj`). On MoE models with
//! expert adapters, `--peft-experts` saves 2-D per-expert `mlp.experts.{0..E}.*` tensors for direct
//! PEFT/Unsloth loading (without it, packed 3-D `switch_mlp.*` tensors are written). On dense
//! (`bf16`/`f16`/`f32`) safetensors base models, `--save-merged DIR` also merges the trained
//! adapter (`W + (B @ A) * scale`) and exports a standalone Hugging Face safetensors checkpoint
//! (refused upfront on quantised/GGUF QLoRA bases; see also `examples/lora_merge.rs`).
//! Legacy `--mlp` / `--linear-attn` flags select `q/k/v/o` plus those projections (mutually
//! exclusive with `--targets`). `--dropout P` enables bit-exact Philox-4x32-10 LoRA dropout
//! during training (never applied at inference). `--train-norms`, `--train-lm-head`, and
//! `--modules-to-save LIST` train decoder RMSNorms and/or an untied dense `lm_head` full-rank
//! alongside LoRA adapters with f32 master weights (saved under PEFT's `modules_to_save` layout).
//!
//! `--data`: one JSON object per line, `{"prompt": "...", "response": "...", "append_eos"?: bool}`;
//! without it a small built-in set is used. Unless `--raw` is passed, each pair is wrapped in the
//! model's chat format and only the response tokens (plus `turn_close` unless `--no-append-eos` or
//! `"append_eos": false`) are trained on.
//! Each step trains on `--accum N` micro-batches (default 1) of `--batch B` sequences
//! (default 1), right-padded to the longest sequence of the micro-batch, taken from the pairs
//! in file order, cycling (no sorting or bucketing). The loss is the mean over all response
//! tokens of the step. `--cpu` is the bit-exact reference and is far slower: use it for small
//! models and checks; train real models on the GPU. Then try the adapter with
//! `generate --adapter <adapter-dir> <model> "<prompt>"`.

use rustymetal::dpo::chat::{ChatDelimiters, LoraRow, parse_lora_jsonl};
use rustymetal::lora::{
    Batch, Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, TrainShape, estimate_memory,
    estimate_memory_for, parse_merge_dtype, save_merged_checkpoint,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Result};
use std::time::Instant;

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

fn usage() -> ! {
    eprintln!(
        "usage: lora_train [--cpu] [--raw] [--no-append-eos] [--steps N] [--lr X] [--lr-schedule constant|cosine|linear] [--warmup-steps W] [--min-lr M] [--loraplus-lr-ratio R] [--dora] [--dora-skip-normed] [--rank R] [--alpha A] [--dropout P] [--targets SPEC] [--rank-pattern K:R,...] [--alpha-pattern K:A,...] [--layers SPEC] [--train-norms] [--train-lm-head] [--modules-to-save LIST] [--mlp] [--linear-attn] [--rslora] [--peft-experts] [--grad-checkpoint] [--checkpoint-every N] [--save-merged DIR] [--merged-dtype bf16|f16|f32] [--seed S] [--batch B] [--accum N] [--data pairs.jsonl] [--skip-preflight] [--preflight-only] [--trace-peak-mem] --out <dir> <model>"
    );
    std::process::exit(2)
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
            if lo >= hi {
                return Err(format!("empty layer range {p:?}"));
            }
            if hi > num_layers {
                return Err(format!("layer range {p:?} exceeds model's {num_layers} layers"));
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

const HELP: &str = "\
rustymetal lora-train — deterministic LoRA (bf16/f16/f32 safetensors) & QLoRA (MLX 4/8-bit, GGUF) fine-tuning

usage:
  rustymetal lora-train [OPTIONS] --out <adapter-dir> <model-dir-or.gguf>

training & optimiser options:
  --out DIR                        Output PEFT adapter directory (required)
  --data FILE.jsonl                JSONL {\"prompt\": ..., \"response\": ..., \"append_eos\"?: bool} dataset (default: 3 built-in pairs)
  --raw                            Encode prompt/response verbatim without a chat template
  --no-append-eos                  Omit trailing ChatDelimiters.turn_close (\"\" under --raw; per-row \"append_eos\" overrides)
  --steps N                        AdamW optimiser steps (default: 60)
  --lr X                           Peak AdamW learning rate (default: 1e-3; use 1e-4..3e-4 on real datasets)
  --lr-schedule KIND               constant | cosine | linear decay after warmup (default: constant)
  --warmup-steps W                 Linear warmup steps from lr/W to lr (default: 0)
  --min-lr M                       Floor learning rate at final decay step (default: 0.0)
  --loraplus-lr-ratio R            LoRA+ lora_B / lora_A LR ratio (default: 1.0; 16.0 recommended)
  --batch B                        Sequences per micro-batch, right-padded (default: 1)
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

adapter rank, targets & PEFT options:
  --rank R                         LoRA rank >= 1 (default: 8; 16 recommended)
  --alpha A                        LoRA alpha > 0 (default: 16.0; typically 2 * rank)
  --rslora                         Rank-stabilised scaling alpha / sqrt(r) (recommended for rank >= 32)
  --dora                           Weight-Decomposed LoRA / QDoRA (PEFT use_dora = true, lora_magnitude_vector)
  --dora-skip-normed               With --dora, keep additive LoRA on RMSNorm-followed projections (q/k_norm, Gemma 4 v/o/down, Muse o/down)
  --ia3                            Train IA3 scaling vectors (PEFT IA3, ia3_l; refuses rank/alpha/rslora/dropout/seed/pattern/LoRA+ flags)
  --feedforward-modules LIST       IA3 input-scaled feedforward modules (needs --ia3; default: down_proj, or o_proj on MoE)
  --dropout P                      Philox training dropout in [0, 1) (default: 0.0; 0.05 regularises small sets)
  --targets SPEC                   all-linear | attn | mlp | attn+mlp | experts | attn+experts | shared-expert |
                                   attn+shared-expert | linear-attn | a,b
                                   (default: all-linear on dense/hybrid; attn on MoE)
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
  -h, --help                       Print this help and exit

examples:
  rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out adapter model.gguf
  rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out adapter --save-merged merged bf16-dir";

/// Resolve `--checkpoint-every` from the explicit value and the `--grad-checkpoint` / `--low-mem`
/// defaults (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §6): an explicit `N` (including `0`) always
/// wins; otherwise `--grad-checkpoint` or `--low-mem` selects `1`; otherwise `0` (off).
pub fn resolve_checkpoint_every(explicit: Option<usize>, grad_checkpoint: bool, low_mem: bool) -> usize {
    explicit.unwrap_or(usize::from(grad_checkpoint || low_mem))
}

/// Build the post-load Phase B preflight [`Need`](rustymetal::preflight::Need) using the resolved
/// `checkpoint_every` interval (`is_dpo: false`).
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let mem_est = estimate_memory_for(model, cfg, checkpoint_every, TrainShape { seq_len, batch, is_dpo: false })?;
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
    let (mut steps, mut lr, mut cfg) = (60usize, 1e-3f32, LoraConfig::default());
    let (mut sched_kind, mut warmup_steps, mut min_lr) = (LrScheduleKind::Constant, 0usize, 0.0f32);
    let mut loraplus_lr_ratio = 1.0f32;
    let (mut batch, mut accum) = (1usize, 1usize);
    let (mut cpu, mut mlp, mut data, mut out, mut model_path) = (false, false, None, None, None);
    let (mut linear_attn, mut targets_spec, mut layers_spec) = (false, None::<String>, None::<String>);
    let (mut train_norms, mut train_lm_head, mut extra_saved) = (false, false, Vec::<String>::new());
    let (mut peft_experts, mut save_merged, mut merged_dtype) = (false, None::<String>, None);
    let (mut use_ia3, mut ia3_ffn_spec, mut low_mem) = (false, None::<Vec<String>>, false);
    let (mut skip_preflight, mut preflight_only, mut trace_peak_mem) = (false, false, false);
    let (mut grad_checkpoint, mut checkpoint_every) = (false, None::<usize>);
    let (mut raw_mode, mut no_append_eos) = (false, false);
    let mut seen_flags = Vec::<String>::new();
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
            "--loraplus-lr-ratio" => loraplus_lr_ratio = num(val("a positive ratio")) as f32,
            "--peft-experts" => peft_experts = true,
            "--save-merged" => save_merged = Some(val("a directory")),
            "--merged-dtype" => merged_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            "--steps" => steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--lr" => lr = num(val("a number")) as f32,
            "--lr-schedule" => sched_kind = val("constant, cosine, or linear").parse()?,
            "--warmup-steps" => warmup_steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--min-lr" => min_lr = num(val("a number")) as f32,
            "--rank" => cfg.r = usize::try_from(int(val("a rank"))).unwrap_or_else(|_| usage()),
            "--alpha" => cfg.alpha = num(val("a number")),
            "--dropout" => cfg.dropout = num(val("a probability in [0, 1)")),
            "--targets" => targets_spec = Some(val("a target spec")),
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
            "--batch" => batch = usize::try_from(int(val("a count"))).ok().filter(|&b| b > 0).unwrap_or_else(|| usage()),
            "--accum" => accum = usize::try_from(int(val("a count"))).ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--data" => data = Some(val("a file")),
            "--out" => out = Some(val("a directory")),
            s if s.starts_with("--") => usage(),
            _ if model_path.is_none() => model_path = Some(a),
            _ => usage(),
        }
    }
    let Some(model_path) = model_path else { usage() };
    let out = match out {
        Some(o) => o,
        None if preflight_only => String::new(),
        None => usage(),
    };
    rustymetal::lora::check_ia3_cli_flags(use_ia3, seen_flags.iter().map(String::as_str))?;
    if cfg.dora_skip_normed && !cfg.use_dora {
        return Err(rustymetal::Error::InvalidArgument("--dora-skip-normed requires --dora".into()));
    }
    if merged_dtype.is_some() && save_merged.is_none() {
        eprintln!("--merged-dtype requires --save-merged <dir>");
        usage();
    }
    if targets_spec.is_some() && (mlp || linear_attn) {
        eprintln!("--targets cannot be combined with --mlp or --linear-attn");
        usage();
    }
    let checkpoint_every = resolve_checkpoint_every(checkpoint_every, grad_checkpoint, low_mem);
    // PEFT tools resolve the base model from the adapter config: record what was trained on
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
    if let Some(spec) = &layers_spec {
        let ls = parse_layers(spec, model.config.num_layers).unwrap_or_else(|e| {
            eprintln!("{e}");
            usage()
        });
        cfg.layers_to_transform = Some(ls);
    }
    if let Some(spec) = &targets_spec {
        cfg.target_modules = LoraConfig::parse_targets(spec)?;
    } else if !mlp && !linear_attn {
        // Default: all-linear on dense/hybrid models; attention-only on MoE models.
        cfg.target_modules = LoraConfig::for_model(&model.config).target_modules;
    } else {
        if mlp {
            cfg = cfg.with_mlp();
        }
        if linear_attn {
            cfg = cfg.with_linear_attn();
        }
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
    if save_merged.is_some() {
        if !path.is_dir() {
            return Err(rustymetal::Error::Unsupported("--save-merged requires a dense safetensors model directory (not a .gguf file)".into()));
        }
        if !model.is_dense_float() {
            return Err(rustymetal::Error::Unsupported(format!(
                "--save-merged requires a non-quantised dense (bf16/f16/f32) base model (loaded base is {})",
                model.weight_kind_summary()
            )));
        }
    }
    if use_ia3 && cfg.use_dora {
        return Err(rustymetal::Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
    }
    let mem_est = estimate_memory(&model, &cfg, checkpoint_every)?;
    let mode_tag = if use_ia3 {
        "IA3"
    } else {
        match (mem_est.is_qlora, cfg.use_dora) {
            (true, true) => "QDoRA",
            (false, true) => "DoRA",
            (true, false) => "QLoRA",
            (false, false) => "LoRA",
        }
    };
    eprintln!(
        "loaded in {:.2?} ({} layers, {device:?}, {mode_tag} on {} base, {:.2} GiB base weights)",
        t0.elapsed(),
        model.config.num_layers,
        mem_est.base_summary,
        mem_est.base_weight_bytes as f64 / (1u64 << 30) as f64
    );

    let (source, rows): (&str, Vec<LoraRow>) = match &data {
        None => (
            "<builtin>",
            BUILTIN
                .iter()
                .map(|(p, r)| LoraRow {
                    prompt: (*p).to_string(),
                    response: (*r).to_string(),
                    append_eos: None,
                })
                .collect(),
        ),
        Some(f) => {
            let text =
                std::fs::read_to_string(f).map_err(|e| rustymetal::Error::Io(format!("{f}: {e}")))?;
            (f.as_str(), parse_lora_jsonl(&text, f)?)
        }
    };
    let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(&tok)? };
    let examples: Vec<(Vec<u32>, Vec<bool>)> = rows
        .iter()
        .enumerate()
        .map(|(idx, row)| delim.encode_lora_row(&tok, row, !no_append_eos, source, idx + 1))
        .collect::<Result<_>>()?;
    let max_seq = examples.iter().map(|(t, _)| t.len()).max().unwrap_or(0);
    let need_b = phase_b_need(&model, &cfg, checkpoint_every, max_seq, batch)?;
    rustymetal::preflight::run_with_facts(&need_b, &facts, skip_preflight, false)?;

    let adapter = if use_ia3 {
        let mut ic = Ia3Config::for_model(&model.config);
        if targets_spec.is_some() || mlp || linear_attn {
            ic.target_modules = cfg.target_modules.clone();
        }
        if let Some(ffn_list) = ia3_ffn_spec {
            ic.feedforward_modules = ffn_list;
        }
        ic.layers_to_transform = cfg.layers_to_transform.clone();
        ic.modules_to_save = cfg.modules_to_save.clone();
        ic.base_model_name_or_path = cfg.base_model_name_or_path.clone();
        LoraAdapter::new_ia3(&model, ic)?
    } else {
        LoraAdapter::new(&model, cfg)?
    };
    let n_params: usize = adapter.params().iter().map(|p| p.size()).sum();
    let est_mb = (n_params as f64 * 12.0) / (1u64 << 20) as f64; // f32 params + AdamW m/v
    eprintln!("trainable: {:.2}M params (~{est_mb:.1} MiB f32 params + AdamW state)", n_params as f64 / 1e6);
    if adapter.has_moe_experts() && !peft_experts {
        eprintln!("note: saving packed 3-D switch_mlp MoE expert adapters (pass --peft-experts for 2-D PEFT/Unsloth per-expert keys, or --targets attn)");
    }
    let sched = LrSchedule::new(sched_kind, lr, min_lr, warmup_steps, steps)?;
    model.checkpoint_every = checkpoint_every;
    model.adapter = Some(adapter);
    let mut trainer = LoraTrainer::new(&model, lr, 0.0)?.with_loraplus(&model, loraplus_lr_ratio)?;
    // pad with the tokenizer's end-of-text token if it has one (any valid id works: pads are
    // never attended by real tokens and never targets)
    // (only if it is a row of the model's embedding: some tokenizers list added tokens beyond it)
    let pad = ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"].iter().find_map(|t| tok.token_to_id(t)).filter(|&id| (id as usize) < model.config.vocab_size).unwrap_or(0);
    rustymetal::alloc::reset_peak();
    let tracer = trace_peak_mem.then(rustymetal::preflight::PeakMemTracer::start);
    let t1 = Instant::now();
    // throughput counts computed positions (forward rows: B x W per micro-batch, pads included);
    // "targets" are the trained tokens
    let (mut next, mut total_rows) = (0usize, 0usize);
    for s in 0..steps {
        let mut mbs = vec![];
        for _ in 0..accum {
            let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..batch).map(|i| examples[(next + i) % examples.len()].clone()).collect();
            next += batch;
            mbs.push(Batch::new(seqs, pad)?);
        }
        let rows: usize = mbs.iter().map(|b| b.len() * b.width()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);
        let ts = Instant::now();
        let st = if accum == 1 { trainer.step_batch(&mut model, &mbs[0])? } else { trainer.step_accum(&mut model, &mbs)? };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        eprintln!(
            "step {s:4}  rows {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  grad_norm {:8.4}  {:6.0} ms  {:6.0} rows/s",
            st.targets,
            step_lr,
            st.loss,
            st.grad_norm,
            dt * 1e3,
            rows as f64 / dt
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
        "{steps} steps ({batch} x {accum} sequences each) in {total:.2} s, {:.0} computed rows/s (forward positions incl. pads); peak live buffers {:.0} MiB",
        total_rows as f64 / total,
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
            return Err(rustymetal::Error::Internal("missing trained adapter before --save-merged".into()));
        };
        let shards = save_merged_checkpoint(&mut model, &ad, path, merged_dir, merged_dtype)?;
        eprintln!("merged checkpoint saved to {merged_dir} ({} shard(s))", shards.len());
    }
    Ok(())
}
