//! Unified `rustymetal` CLI binary with subcommands (alongside standalone `examples/*`).
//!
//! Build once with `cargo build --release` (`./target/release/rustymetal <subcommand> ...`) or install
//! onto `PATH` with `cargo install --path crates/rustymetal`.

mod cli;

#[cfg(test)]
#[path = "../../tests/support/tmp_path.rs"]
mod tmp_path;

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
#[path = "../../examples/draft_train.rs"]
mod draft_train;
#[path = "../../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../../examples/embed.rs"]
mod embed;
#[path = "../../examples/eval_ppl/main.rs"]
mod eval_ppl;
#[path = "../../examples/full_train.rs"]
mod full_train;
#[path = "../../examples/generate/main.rs"]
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
#[path = "../../examples/wsp_cache_prelude.rs"]
mod wsp_cache_prelude;
#[path = "../../examples/wsp_discover.rs"]
mod wsp_discover;
#[path = "../../examples/wsp_tune_loop.rs"]
mod wsp_tune_loop;

use rustymetal::Result;

const HELP: &str = "\
rustymetal: bit-exact Apple silicon (Metal) LLM inference, fine-tuning, quantisation & steering CLI

usage:
  rustymetal <subcommand> [options]

Run & Serve:
  generate      (gen, run)       Generate text from a safetensors dir or .gguf (with optional --adapter)
  serve         (server)         Multi-slot OpenAI-compatible HTTP server (/v1/chat/completions, /v1/embeddings, SSE)
  embed                          Compute bidirectional encoder embeddings (BERT, RoBERTa, ModernBERT, Jina, T5, Gemma)
  daemon        (up, down)       Manage a background rustymetal serve daemon (start, stop, status, restart, logs)
  status                         Live loopback dashboard for a running rustymetal serve instance (--watch, --json)

Models & Setup:
  setup                          Interactive Apple Silicon RAM-tier setup wizard & catalog recommender
  models        (model)          List, pull (hardened HTTPS), inspect, select, and remove local models
  config                         Inspect and update persistent CLI settings (~/.config/rustymetal/config.json)
  launch                         Launch or configure coding agents (claude, aider, opencode, cline, open-webui, editor)
  disconnect                     Restore config files backed up by rustymetal launch (SHA-256 verified)

Fine-Tune & Steering:
  lora-train    (lora_train)     Train a LoRA, QLoRA, DoRA, QDoRA, LoRA+, or IA3 adapter
  dpo-train     (dpo_train, dpo) Preference optimization (DPO, SimPO, ORPO) over LoRA / QLoRA / DoRA
  lora-merge    (lora_merge)     Merge a LoRA / DoRA / IA3 adapter into a dense safetensors checkpoint
  draft-train   (draft_train)    Distill a speculative sidecar from a frozen target
  full-train    (full_train)     Full-parameter dense fine-tuning with f32 master weights
  steer         (steer_poc)      Orthogonal Procrustes residual-stream steering (identity/cross-layer/cross-model)
  abliterate                     Contrastive refusal-direction probing & directional residual steering
  wsp                            Weight-space patching (auto-deloop, edit, discover, cache-prelude, tune-loop, apply-edits, export, verify-quant)
  extent                         Sparse MoE Auto-Extents (init, cache-teacher, step, exam, seal)

Quantize & Prune:
  imatrix                        Collect bit-exact calibration importance matrices for GGUF quantisation
  hf-to-gguf    (hf_to_gguf)     Convert HF safetensors -> GGUF (f16, bf16, f32; optional --text-only)
  quantize                       Convert HF safetensors -> GGUF and quantise (Q4_K_M, Q5_K_M, Q3_K_M, ...)
  prune                          Structural model pruning (strip-vision, reap-collect, reap-slice, width-ridge)

Bench & Diagnostics:
  doctor                         Host hardware, Metal wired limit, swap & header-only local model check
  device-info   (device_info)    Print Metal GPU limits, working set, RAM, and buffer-pool cap
  bench                          Consumer ScoreCard, throughput benchmark, Exact eval-v1 gates & optional --share
  tune                           Opt-in bounded T1 & serve knob hill-climber with A-B-A bootstrap & safety gates
  eval-ppl      (eval_ppl, ppl)  Chunked perplexity and KL-divergence evaluation (reference perplexity method)
  long-context  (long_context)   32k-128k+ benchmark, needle-in-a-haystack, exactness & profiler harness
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
        "draft-train" | "draft_train" => draft_train::run_cli(rest),
        "full-train" | "full_train" | "finetune" => full_train::run_cli(rest),
        "imatrix" => imatrix::run_cli(rest),
        "hf-to-gguf" | "hf_to_gguf" => {
            cli::hf_to_gguf::run_cli(rest);
            Ok(())
        }
        "quantize" => {
            quantize::run_cli(rest);
            Ok(())
        }
        "prune" => {
            cli::prune::run_cli(rest);
            Ok(())
        }
        "extent" => {
            cli::extent::run_cli(rest);
            Ok(())
        }
        "eval-ppl" | "eval_ppl" | "ppl" | "perplexity" => eval_ppl::run_cli(rest),
        "long-context" | "long_context" => long_context::run_cli(rest),
        "steer" | "steer-poc" | "steer_poc" => steer_poc::run_cli(rest),
        "abliterate" => abliterate::run_cli(rest),
        "wsp" => match rest.first().map(String::as_str) {
            Some("cache-prelude" | "cache_prelude") => {
                wsp_cache_prelude::run_cli(rest[1..].to_vec());
                Ok(())
            }
            Some("discover") => {
                wsp_discover::run_cli(rest[1..].to_vec());
                Ok(())
            }
            Some("tune-loop") => {
                wsp_tune_loop::run_cli(rest[1..].to_vec());
                Ok(())
            }
            _ => wsp::run_cli(rest),
        },
        "device-info" | "device_info" | "info" => device_info::run_cli(rest),
        "doctor" => {
            cli::doctor::run_cli(rest);
            Ok(())
        }
        "models" | "model" => {
            cli::models::run_cli(rest);
            Ok(())
        }
        "config" => {
            cli::config::run_cli(rest);
            Ok(())
        }
        "status" => {
            cli::status::run_cli(rest);
            Ok(())
        }
        "daemon" => {
            cli::daemon::run_cli(rest);
            Ok(())
        }
        "up" => {
            cli::daemon::run_up(rest);
            Ok(())
        }
        "down" => {
            cli::daemon::run_down(rest);
            Ok(())
        }
        "launch" => {
            cli::launch::run_cli(rest);
            Ok(())
        }
        "disconnect" => {
            cli::launch::run_disconnect_cli(rest);
            Ok(())
        }
        "setup" => {
            cli::setup::run_cli(rest);
            Ok(())
        }
        "bench" => {
            cli::bench::run_cli(rest);
            Ok(())
        }
        "tune" => {
            cli::tune::run_cli(rest);
            Ok(())
        }
        "bench-decode" | "bench_decode" => bench_decode::run_cli(rest),
        "bench-prefill" | "bench_prefill" => bench_prefill::run_cli(rest),
        "bench-long" | "bench_long" => bench_long::run_cli(rest),
        other => {
            eprintln!("rustymetal: unknown subcommand {other:?}\n\n{HELP}");
            std::process::exit(2);
        }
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
