#[path = "rl_train_support/mod.rs"]
pub(crate) mod support;

use rustymetal::{Error, Result};

pub const HELP: &str = "\
Usage: rl-train MODEL --data FILE --reward-cmd COMMAND --out DIR [options]
Aliases: rustymetal rl-train, rl_train, rl

Objective:
  --loss gs-cispo             Cohort GS-CISPO (default)
  --gspo-eps-low N            Sequence ratio lower epsilon (default 0.005)
  --gspo-eps-high N           Sequence ratio upper epsilon (default 0.01)
  --kl-coef N                 Same-temperature detached-base k3 weight (default 0)
  --allow-base-ref            Required with --init-adapter and positive --kl-coef
  --group-size N              Rollouts per group (default 4, minimum 2)
  --updates-per-cohort N      Updates per accepted group (default 2)
  --max-group-attempts N      DAPO attempts per cohort (default 4)
  --rollout-max-tokens N      Sampled-token horizon (default 32)
  --rollout-temp N            Positive normal F32 temperature (default 1)
  --rollout-seed N            Independent Philox seed (default 0)
  --exact-rollouts            Use matched cacheless Exact prefix rollouts
  --overlong-buffer N         Length ramp width, 0 through horizon (default 0)
  --overlong-penalty N        Ramp magnitude (default 1 with positive buffer)
  --cispo-eps-high            Refused with GS-CISPO
  --component-weight KEY=W    GDPO component weight, repeatable
  --prm-adapter DIR           Frozen PEFT PRM with native trainer_state.json provenance
  --prm-beta B                Positive normal F32 token reward scale, requires --prm-adapter
                              Default 0.1, inherited on resume

Data and local judge:
  --data FILE                 Prompt JSONL with optional prompt_id
  --raw                       Encode prompts without chat delimiters
  --reward-cmd COMMAND        Direct argv from a quoted command string
  --reward-arg ARG            Append one literal arg, repeatable
  --reward-timeout-ms N       Per-attempt deadline, 100–600000 ms (default 30000)

Run and checkpoint:
  --out DIR                   Adapter or trainer checkpoint output
  --resume DIR                Resume a whole cohort checkpoint
  --init-adapter DIR          Warm-start a plain LoRA adapter
  --steps N                   Total optimizer steps (default 60)
  --save-every N              Periodic full checkpoint interval in optimizer steps
  --max-steps-this-run N      Stop at a whole cohort within this invocation
  --keep-last-checkpoints N   Retain N periodic checkpoints
  --save-trainer-state        Write optimizer and trainer state with adapter output
  --yield-on-file FILE        Check for cooperative yield at cohort boundaries
  --min-hold-secs N           Minimum hold before yielding (default 300)
  --telemetry-jsonl FILE      Append one optimizer record per committed cohort
  --preflight-only            Estimate memory before mapping weights or spawning judge
                              PRIME reports sequential, candidate batch, and host staging estimates
  --skip-preflight            Override the memory admission result
  --cpu                       CPU Exact
  -h, --help                  Show this help

LoRA and learning rate:
  --rank N                    Adapter rank (default 8)
  --alpha N                   LoRA alpha (default 16)
  --seed N                    Adapter initialization seed (default 0)
  --targets SPEC              Comma-separated LoRA targets or all-linear
  --layers SPEC               Selected layers and half-open ranges (0..2 selects 0 and 1)
  --rslora                    Scale LoRA with rank stabilization
  --lr N                      Maximum learning rate (default 5e-5)
  --lr-schedule KIND          constant, linear, or cosine (default constant)
  --warmup-steps N            Linear warm-up steps (default 0)
  --min-lr N                  Minimum learning rate for linear or cosine (default 0)
  --loraplus-lr-ratio N       LoRA B-to-A learning rate ratio (default 1)";

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw: Vec<String>) -> Result<()> {
    match support::run(raw) {
        Ok(0) => Ok(()),
        Ok(code) => std::process::exit(code),
        Err(
            Error::InvalidArgument(message) | Error::Unsupported(message) | Error::Format(message),
        ) => {
            if message.starts_with("rl-train:") {
                eprintln!("{message}");
            } else {
                eprintln!("rl-train: {message}");
            }
            std::process::exit(2);
        }
        Err(e) => {
            eprintln!("rl-train: {e}");
            std::process::exit(1);
        }
    }
}
