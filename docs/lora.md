# Post-training: LoRA, QLoRA, LoRA+, DoRA / QDoRA, IA³, DPO / SimPO / ORPO / APO-Down / Token-Weighted / cDPO / VfDPO / GS-CISPO & full fine-tuning

`rustymetal::lora` and `rustymetal::dpo` train deterministic `f32` adapters on a frozen `LlamaModel`
(Llama, Llama 4, Mistral, Mixtral, Phi-4, DeepSeek-R1-Distill-Qwen, Qwen2/2.5/3, Qwen3.5/3.6/3.8 hybrids,
Qwen2/3/3.5-MoE, Qwen4-35B-A3B, Muse-Glimmer-30B, Gemma 4, Inkling 2, MiniCPM5,
looped Nanbeige, and gpt-oss). Depending on the model, the frozen base can use dense
(`f32`/`f16`/`bf16`), MLX 4/8-bit, or GGUF weights. Both trainers check `adapter_unsupported_arch`
at construction and refuse DeepSeek2 / Kimi K2 / GLM-4.7, DeepSeek-V4.1, GLM-5, Nemotron-H, LFM2, and NemoChonk.
Training is Tier T2 bit-exact (`Device::Gpu == Device::Cpu` 0-ULP;
[FP_CONTRACT.md](FP_CONTRACT.md) "LoRA", [FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md),
[FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md), [FP_CONTRACT_RIEMANNION.md](FP_CONTRACT_RIEMANNION.md), [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md)).

## Post-training offerings & execution commands

| Method | Base Weights | How to execute in `rustymetal` |
|---|---|---|
| **Ordinary LoRA** | Dense `bf16`/`f16`/`f32` dir | `rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out adapter --save-merged merged <bf16-dir>` |
| **QLoRA** | GGUF or MLX 4/8-bit | `rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter <model.gguf>` |
| **LoRA+** ($\eta_B = R\,\eta_A$) | Dense, MLX 4/8-bit, or GGUF | `rustymetal lora-train --loraplus-lr-ratio 16 --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --rank 16 --alpha 32 --steps 100 --data train.jsonl --out adapter <model>` |
| **DoRA / QDoRA** (`use_dora`) | Dense (`DoRA`) or quantised (`QDoRA`) | `rustymetal lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out dora-adapter <model>` |
| **IA³** (`peft_type = "IA3"`) | Dense, MLX 4/8-bit, or GGUF | `rustymetal lora-train --ia3 --lr 1e-3 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ia3-adapter <model>` |
| **NB-LoRA** (null-basis) | Dense, MLX 4/8-bit, or GGUF (`rmx-subspace-bank-v1`, residual-input trunk projections) | `rustymetal lora-train --null-basis bank.safetensors --targets q_proj,k_proj,v_proj,gate_proj,up_proj --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out nb-adapter <model>` |
| **DPO** (`--loss dpo`, 1-model $\pi_{\text{ref}}$) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss dpo --beta 0.1 [--dora] [--loraplus-lr-ratio 8] --lr 5e-5 --steps 100 --data prefs.jsonl --out dpo-adapter [--init-adapter sft-adapter --ref-from-init-adapter] <model>` |
| **cDPO** (`--loss cdpo`, smoothed $\pi_{\text{ref}}$) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss cdpo --beta 0.1 --label-smoothing 0.1 --lr 5e-5 --steps 100 --data prefs.jsonl --out cdpo-adapter <model>` |
| **VfDPO** (`--loss vfdpo`, offline + online Bellman) | Resident plain LoRA on fixed-RoPE Llama, Qwen2, Qwen3 (frozen head) | `rustymetal dpo-train --loss vfdpo --beta 0.02 --vfdpo-alpha 0.04 --rollouts-per-step 1 --rollout-max-tokens 32 --lr 5e-5 --steps 100 --data prefs.jsonl --out vfdpo-adapter <model>` |
| **APO-Down** (`--loss apo-down`, anchored $\pi_{\text{ref}}$) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss apo-down --beta 0.1 --init-adapter sft-adapter --ref-from-init-adapter --lr 5e-5 --steps 100 --data prefs.jsonl --out apo-adapter <model>` |
| **SimPO** (`--loss simpo`, ref-free) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss simpo --beta 2.0 --gamma 0.5 --lr 5e-5 --steps 100 --data prefs.jsonl --out simpo-adapter <model>` |
| **Token-weighted** (`--loss token-weighted`, ref-free) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss token-weighted --beta 2.0 --gamma 0.5 --lr 5e-5 --steps 100 --data weighted.jsonl --out tw-adapter <model>` |
| **ORPO** (`--loss orpo`, joint SFT+odds) | Dense, MLX 4/8-bit, or GGUF | `rustymetal dpo-train --loss orpo --lambda 0.1 [--dora] --lr 8e-5 --steps 100 --data prefs.jsonl --out orpo-adapter <model>` |
| **GS-CISPO + PRIME** (`rl-train`, cohort RL + local judge + optional frozen PRM) | Resident plain LoRA on fixed-RoPE Llama, Qwen2, Qwen3 (frozen head; single-file GGUF or HF for PRIME) | `rustymetal rl-train MODEL --data prompts.jsonl --reward-cmd 'python3 judge.py' [--prm-adapter frozen-prm --prm-beta 0.1] --out rl-adapter` |
| **Full-parameter SFT** | Dense `bf16`/`f16`/`f32` dir | `rustymetal full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-dir <bf16-dir>` |
| **Adapter merge** (`LoRA`/`DoRA`/`IA³`) | Any adapter -> dense `bf16`/`f16`/`f32` dir (or in-memory dense float Qwen4 GGUF) | `rustymetal lora-merge --base <bf16-dir> --adapter <adapter-dir> --out <merged-dir> [--dtype bf16]` |
| **`imatrix` + GGUF export** | Dense dir or float `.gguf` | `rustymetal imatrix -f calib.txt -o imatrix.gguf <merged-dir> && rustymetal quantize --type q4_k_m --imatrix imatrix.gguf --input <merged-dir> --output model-q4_k_m.gguf` |
| **Procrustes steering** | Dense, MLX 4/8-bit, or GGUF | `rustymetal steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` |

*(Note: `"peft_type": "PREFIX_TUNING"` is refused fail-closed with `Error::Unsupported` because virtual past-KV prefixes are incompatible with recurrent `GatedDeltaNet` states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots.)*

For DPO, APO-Down, cDPO, and VfDPO (`--loss dpo|apo-down|cdpo|vfdpo`), reference NLL caching is **enabled by default** via an auto content-addressed
file `<out>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors` (override with `--cache-ref-logprobs FILE`,
or opt out with `--no-ref-cache` on `dpo`/`apo-down`/`cdpo`; `vfdpo` requires the detached-base cache). Combining `--init-adapter DIR` with `--loss dpo`, `--loss apo-down`, or `--loss cdpo` fails closed
(`exit 2`) unless you pass `--ref-from-init-adapter` (recommended for SFT->DPO; scores the frozen
init adapter and persists `dpo_ref_meta.json` — plus `trainer_state.json["preference_objective"]` on
`apo-down`/`cdpo` — on resumable runs) or explicit `--allow-base-ref`; `--loss vfdpo` with `--init-adapter` requires `--allow-base-ref`. Token-weighted (`--loss token-weighted`)
is reference-free and requires `--data` with per-token `chosen_weights` and `rejected_weights`.
[DPO reference cache contract](FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs) · [cDPO, VfDPO, GS-CISPO & PRIME contract](FP_CONTRACT_RL.md)

## Quick start

```
rustymetal lora-train --steps 60 --out my-adapter <model-dir or .gguf>
rustymetal generate --adapter my-adapter <model-dir or .gguf> "<prompt>"
# On a dense float base, merge the adapter into the weights at load (no checkpoint written):
rustymetal generate --fuse-adapter my-adapter <dense-bf16-f16-f32-dir> "<prompt>"
rustymetal serve --fuse-adapter my-adapter <dense-bf16-f16-f32-dir>
# On a dense bf16/f16/f32 safetensors model, optionally merge into a standalone HF checkpoint:
rustymetal lora-merge --base <model-dir> --adapter my-adapter --out my-merged-model
```

`lora_train --data pairs.jsonl` reads one `{"prompt": ..., "response": ..., "append_eos"?: bool}` object per line (`dpo::chat::parse_lora_jsonl` → `LoraRow`). Each
pair is wrapped in one of 7 chat formats detected from the tokenizer's special tokens
(`dpo::chat::ChatDelimiters`: ChatML, DeepSeek-R1-Distill
`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜><think>\n...<｜end▁of▁sentence｜>`, Llama 3, Llama 4,
Muse, Gemma 4, Inkling 2; other vocabularies are refused with `... pass --raw`), and only the response tokens (plus the
end-of-turn token) are trained on. `--raw` skips the chat template (`ChatDelimiters::raw()`, verbatim
`prompt`/`response`), `--no-append-eos` omits the trailing `turn_close`, and a per-row `"append_eos"`
boolean overrides that default (`ChatDelimiters::encode_lora_row`; a row that selects zero target
tokens, or whose prompt tokens are not a clean BPE prefix of the full sequence, fails closed). By default `lora_train` adapts **attention and FFN** (`all-linear`) on dense and
hybrid models, and **attention only** on MoE models (opt in to MoE experts via `--targets attn+experts`,
`--targets experts`, or `--targets all-linear`; pass `--peft-experts` to save 2-D `mlp.experts.{0..E}.*`
PEFT/Unsloth keys instead of packed 3-D `switch_mlp.*`).
Flags (full table: [CLI_REFERENCE.md](CLI_REFERENCE.md) §2.2, or `rustymetal lora-train --help`):
`--targets SPEC` (`all-linear`, `routed-experts`, `attn`, `mlp`, `attn+mlp`, `experts`,
`attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or comma-separated names like
`q_proj,v_proj,gate_proj,up_proj,down_proj`),
`--experts SPEC` / `--expert-mask PATH` (optional routed-expert subset with `--targets routed-experts`;
exclusive with other targets, trunk modules, DoRA, IA³, and DPO; persists as `rustymetal_routed_experts`
in `adapter_config.json`),
`--ple PATH` / `--offload auto|engram|none` (GGUF PLE table override and streaming mode for Qwen4
in `lora-train` and `lora-merge`; PLE > `8 GiB` requires streaming; `--cpu` conflicts with `--offload engram`),
`--dora` (DoRA / QDoRA), `--dora-skip-normed` (with `--dora`, keep additive LoRA on RMSNorm-followed
`Q`/`K`, Gemma 4 `V`/`O`/`Down`, and Muse `O`/`Down`; omitted from `adapter_config.json` when false),
`--ia3` (IA³ vectors; with `--feedforward-modules LIST`; the rank, alpha,
rsLoRA, dropout, seed, pattern and LoRA+ flags are refused with it, and `--feedforward-modules`
without it),
`--lr X`, `--optimizer adamw|riemannion` (AdamW default; resume inherits saved optimizer; Exact
Riemannion trains dense 2D F32 LoRA adapters via `--init-adapter` or Riemannion `--resume` on
resident non-looped bases with a single transported tangent state, refusing IA³, DoRA, packed
experts, `modules_to_save`, `--null-basis`, non-unit LoRA+, and `--max-lora-frob`;
[FP_CONTRACT_RIEMANNION.md](FP_CONTRACT_RIEMANNION.md)),
`--lr-schedule constant|cosine|linear`, `--warmup-steps W`, `--min-lr M`,
`--loraplus-lr-ratio R` (LoRA+: `lora_B` learns `R` times faster; on Inkling 2 Loop with
`num_passes > 1`, core-layer rates are also scaled by `1/num_passes`,
[FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md) §1),
`--max-lora-frob X`, `--max-lora-frob-mode abs|rms` (optional symmetric low-rank delta norm
clamp; `abs` default, `rms` divides by `sqrt(d_out)`; mode requires threshold; refused with
IA³; [FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md#4-low-rank-delta-norm-and-symmetric-clamp)),
`--rank R`, `--alpha A`, `--dropout P` (bit-exact Philox-4x32-10 training dropout,
[FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md)), `--rank-pattern K:R,...`,
`--alpha-pattern K:A,...`, `--layers SPEC` (e.g. `0,1` or `12..28`), `--train-norms`,
`--train-lm-head`, `--modules-to-save LIST` (train decoder RMSNorms and/or untied dense `lm_head`
full-rank with f32 master weights, [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md)),
`--peft-experts` (write 2-D `mlp.experts.{0..E}.*` keys on MoE expert adapters),
`--wsp-patch FILE` (apply a WSP `edits.json` v2/v3, `session.json` v1 or `edit.safetensors` overlay before LoRA on a
supported safetensors base, or a JSON overlay on a dense float Qwen4 GGUF. With `--wsp-patch`, pass `--allow-routed-experts` to replay [routed-expert operations](CLI_WSP.md#routed-expert-edits-and-replay) from JSON. Resume requires the checkpoint’s matching WSP patch digest and rejects unverified edit provenance. Refused with `--save-merged`.
See [WSP CLI](CLI_WSP.md) and the [resume contract](FP_CONTRACT_LORA_RESUME.md)),
`--save-merged DIR` and `--merged-dtype bf16|f16|f32` (merge and export a standalone Hugging Face
safetensors checkpoint after training on a dense base, [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)),
`--raw` (no chat template; verbatim prompt/response), `--no-append-eos` (omit the trailing
`turn_close`; a per-row `"append_eos"` boolean overrides it), `--batch B`, `--accum N`,
`--rslora`, `--seed S`, `--resume DIR` (0-ULP exact resume restoring optimizer state — AdamW `m`/`v`/`t` or
Riemannion tangent `m`/`t` — `dropout_step`, `seed`, dataset cursor, and global `LrSchedule` from
`optimizer_state.safetensors` + `trainer_state.json`; [FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md)),
`--init-adapter DIR` (warm-start from PEFT weights with a fresh optimizer, ignoring sidecars),
`--max-steps-this-run K` (cap one slice at `K >= 1` steps while keeping `--steps N` as the global
schedule horizon; auto-implies `--save-trainer-state`), `--save-trainer-state` (persist trainer
sidecars on single-shot runs), `--ema-decay D` / `--ema-start-step N` (enable detached In-RAM FP32
Tail-EMA with finite normal decay `D in (0, 1)` and global 1-based seed step `N in 1..=--steps`,
default `1`; auto-implies `--save-trainer-state`, persists `ema_state.safetensors` + `"ema"` JSON,
exports EMA PEFT shadows strictly to `<dir>/ema/` once `completed_steps >= start_step` without
touching live weights, and keeps `--save-merged` live-only), `--save-every N` / `--keep-last-checkpoints K` (save crash-safe
periodic checkpoints into `<out>/checkpoints/step-DDDDDD/` every `N >= 1` steps without reloading
the base model, update `<out>/checkpoints/latest.json`, auto-imply `--save-trainer-state`, and
optionally retain the last `K >= 1` snapshots), `--yield-on-file PATH` / `--min-hold-secs N` (cooperative
step-boundary GPU yield flushing the checkpoint and exiting `75`; auto-implies
`--save-trainer-state`), `--loop-depth-eval-jsonl FILE` / `--loop-depth-eval-every N` /
`--loop-depth-ref K1,K2,...` / `--loop-depth-max-drift F` / `--loop-depth-min-final-gain F`
(periodic Inkling-2 loop-depth trajectory guard writing `loop_depth_ref.json`,
`loop_depth_history.jsonl`, and `loop_depth_abort.json`), `--loop-aux-exit-weight W` (`0.0..=0.5`, stochastic early-pass auxiliary
CE loss on single-span `P >= 2` Inkling-2 / Nanbeige models), `--low-mem` (caps the idle Metal buffer pool at 256 MiB and requests `--checkpoint-every 1` unless overridden),
`--grad-checkpoint`, `--checkpoint-every N`, `--checkpoint-layers N` (selective per-layer activation checkpointing on admitted Slice-1 stacks: HF/GGUF `llama`/`qwen2`/`qwen3` dense and resident Gemma 4 text without PLE/shared KV; deterministic `(is_swa, Reverse(head_dim), physical_idx)` ordering; `0-ULP` Exact parity),
`--sac` (op-level selective activation checkpointing on resident `ExecMode::Exact` dense Llama/Qwen2/Qwen3 models: retains base linear projection outputs for `1x` base forward GEMMs per traced side with `0-ULP` parity, persisted as `SavedTrainPlan::Sac`),
`--null-basis BANK` / `--null-basis-id ID` / `--null-basis-mode complement|direct` (NB-LoRA residual-input null-basis reparameterization from an `rmx-subspace-bank-v1` `trunk_layers` bank; exports standard folded PEFT weights plus `nb_lora_state.safetensors`, supports `--sac`, and refuses `--dora`/`--ia3`/`--init-adapter`/`--wsp-patch`/`--ema-*` and DPO; [CLI reference](CLI_REFERENCE.md#nb-lora-residual-input-constraints)),
`--autotune` / `--recalibrate` / `--mem-budget BYTES` / `--no-autotune` / `--no-tune-profile` (swap-safe Mode-A Metal GPU startup calibration with atomic `$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json` cache),
`--skip-preflight`, `--preflight-only`, `--trace-peak-mem` (training memory preflight, [below](#training-memory-preflight)),
`--telemetry-jsonl PATH` / `--trace-kernels PATH` / `--trace-kernels-steps SPEC` (zero-extra-`eval`
`rmx-train-telemetry-v1` JSONL metrics and scoped Metal `rmx-train-kernel-trace-v1` per-step kernel
tracing on `lora-train` and `dpo-train`, [below](#training-telemetry-and-kernel-tracing)),
`--cpu` (legacy `--mlp` / `--linear-attn` flags select `q/k/v/o`
plus those projections and are mutually exclusive with `--targets`). Pairs
are taken in file order, cycling; nothing is sorted or bucketed, so a run is reproducible from the
file alone. Each step prints its token count, target count, learning rate, loss, gradient norm,
`max_frob`, `rms_frob`, `clamped` count, time and tok/s.

**GPU is required for real-model training.** The CPU stream (`--cpu`, `Device::Cpu`) is the exact
reference: it gives the same bits as the GPU and is what the tests compare against, on small models.
On a 0.6B model a CPU step takes minutes (a GPU step about a quarter of a second).

```rust
use rustymetal::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
// for_model: r 8, alpha 16, all-linear on dense/hybrid, attention-only on MoE (lora-train's
// default targets); LoraConfig::default() targets q/k/v/o only
let cfg = LoraConfig { r: 16, alpha: 32.0, ..LoraConfig::for_model(&model.config) };
model.adapter = Some(LoraAdapter::new(&model, cfg)?);
let mut trainer = LoraTrainer::new(&model, 1e-3, 0.0)?;                  // AdamW, lr, weight decay
let stats = trainer.step(&mut model, &tokens, &completion_mask(prompt_len, tokens.len()))?;
println!("loss {} grad norm {}", stats.loss, stats.grad_norm);
model.adapter.as_ref().unwrap().save("my-adapter")?;                    // PEFT layout
LoraAdapter::load_into("my-adapter", &mut model)?;                      // loads LoRA + modules_to_save
```

### Training norms and `lm_head` (`modules_to_save`)

Add `with_norms()`, `with_all_norms(&model)` (includes `q_norm`/`k_norm` when present), or
`with_lm_head()` to `LoraConfig` (or pass `--train-norms` / `--train-lm-head` /
`--modules-to-save norms,lm_head` to `lora_train`) to train decoder RMSNorms and/or an untied dense
`lm_head` full-rank with f32 master weights alongside LoRA adapters
([FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md)).
`LoraAdapter::load_into(dir, &mut model)` (used automatically by `generate --adapter`) restores any
previously attached `modules_to_save` base weights and installs the new saved weights; use
`LoraAdapter::detach_from(&mut model)` to detach and restore the base model cleanly. Plain
`LoraAdapter::load(dir, &model)` refuses adapters with `modules_to_save`. `embed_tokens`, tied or
quantised `lm_head`, and norms on Qwen3.5 / Qwen3.5-MoE hybrids, Qwen4, Muse-Glimmer and Gemma 4
are refused (`Unsupported`), so `--train-norms` fails on those models. On a Gemma 4 PLE model
(`hidden_size_per_layer_input > 0`), PLE projections (`per_layer_model_projection`,
`per_layer_input_gate`, `per_layer_projection`, …) are refused as LoRA `target_modules`
(**R14**), and `merge_into(..., Some(target_dtype))` is refused (same-dtype
`merge_into(..., None)` is supported on dense float PLE models); the shared-KV layers' `k_proj` /
`v_proj` do not exist (`q_proj` / `o_proj` and the dense MLP still take adapters)
([FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §5).
Gemma 4 variants with PLE or KV sharing refuse activation checkpointing. Pass
`--checkpoint-every 0` to override the interval requested by `--low-mem` or
`--grad-checkpoint`. [Checkpoint contract](FP_CONTRACT_GRAD_CHECKPOINT.md#1-activation-checkpointing)

Llama 4, MiniCPM5, looped Nanbeige, and gpt-oss support adapter activation checkpointing.
Nanbeige writes adapter tensor paths using physical block indices and reuses them on each pass.
MiniCPM5 sizes `q_proj` adapters from each block's live output gate. For these GGUF families,
deploy the saved adapter with `generate --adapter` or `serve --lora`. See
[architecture-specific adapter behavior](fp-contract/lora.md#architecture-specific-adapter-behavior).

## Resume a training run

Set the full schedule with `--steps` on the first invocation. Use `--max-steps-this-run`
(or `--yield-on-file PATH` with `--min-hold-secs N`, default `300 s`, exiting `75` at completed
optimizer step boundaries) to stop cleanly and save the adapter and trainer state on both
`lora-train` and `dpo-train` (`full-train` also supports `--yield-on-file`, flushing its HF
safetensors checkpoint and exiting `75`). To resume a run created with `--data`, pass the training
data again and keep the same base model. Modern CLI checkpoints persist the active activation
checkpoint schedule (`train_plan`, bound into `checkpoint_id`) in `trainer_state.json`, validate
it pre-mapping on `--resume`, restore it automatically with zero training-cache syscalls, and
refuse mismatched explicit CLI training flags (`exit 2`); legacy checkpoints without `train_plan`
retain interval flag resolution and refuse `--checkpoint-layers` (`exit 2`).

```bash
rustymetal lora-train --steps 100 --max-steps-this-run 40 --lr-schedule cosine \
  --data train.jsonl --out adapter model.gguf
rustymetal lora-train --resume adapter --data train.jsonl --out adapter model.gguf
```

The second invocation continues at step 40 of the original 100-step schedule (`0-ULP` bit-identical
to an uninterrupted run, including `--loop-aux-exit-weight > 0`, detached Tail-EMA shadows in
`ema_state.safetensors` + `<dir>/ema/` PEFT exports when `--ema-decay` was enabled, and DPO auto
ref-cache with zero recomputed reference forwards). On `--resume`, omitted EMA flags inherit the
saved checkpoint's settings while explicit `--ema-decay` / `--ema-start-step` must match the saved
bits/step (`exit 2`; resuming a non-EMA checkpoint with `--ema-decay` is refused). For long runs
without process restarts, pass `--save-every N`
(optionally with `--keep-last-checkpoints K`) on `lora-train` or `dpo-train` to save crash-safe
periodic snapshots under `<out>/checkpoints/step-DDDDDD/` and update `<out>/checkpoints/latest.json`
in-process (`0-ULP` resumable with `--resume <out>/checkpoints/step-DDDDDD`; `lora-train` also
stages snapshot-local `loop_depth_ref.json` when `--loop-depth-eval-jsonl` is active, and
`dpo-train` persists `dpo_ref_meta.json` plus any validated `AttachedInitAdapter` reference cache into `<out>` when absent there).
To train from an existing adapter with a fresh optimizer and
schedule, use `--init-adapter DIR` (on `dpo-train --loss dpo|apo-down|cdpo`, also pass `--ref-from-init-adapter`
or `--allow-base-ref`; on `--loss vfdpo`, pass `--allow-base-ref`). See the [LoRA resume contract](FP_CONTRACT_LORA_RESUME.md) for the files
and checks used during resume.

## Batches and gradient accumulation

```rust
use rustymetal::lora::{Batch, LoraTrainer};
// several (tokens, mask) pairs, right-padded with a valid token id (0 or the tokenizer's pad)
let batch = Batch::new(vec![(tokens_a, mask_a), (tokens_b, mask_b)], pad_id)?;
let stats = trainer.step_batch(&mut model, &batch)?;      // stats.loss, .grad_norm, .targets

// gradient accumulation: one AdamW update over several micro-batches
let stats = trainer.step_accum(&mut model, &[batch1, batch2, batch3])?;
// or incrementally (each micro-batch is evaluated before the next is built):
trainer.accumulate(&model, &batch1)?;
trainer.accumulate(&model, &batch2)?;
let stats = trainer.apply(&mut model)?;                    // or trainer.discard()
```

- **Padding is on the right** and needs no attention mask: with the causal mask no real token ever sees
  a pad, and every op is per row, so each sequence's logits in a batch are bit-identical to running it
  alone (FP_CONTRACT "LoRA", padded batch; the one exception is the sign of an exactly-zero value in FTZ
  corner cases). Pads are never targets. Group sequences of similar length to waste less compute on pads.
- **Loss:** the mean over every target token of the batch (or of all micro-batches of an accumulated
  step), not the mean of per-sequence means. A batch of one sequence is exactly `step`.
- **Accumulation** adds each micro-batch's gradient of its summed NLL in order, then scales once by
  `1 / total targets`; the gradient norm (`StepStats::grad_norm`) is that of the accumulated gradient,
  and AdamW steps once. It equals one big batch in real arithmetic but not bit for bit (different
  rounding); it is still identical on GPU and CPU and across runs. Use it when a big batch does not fit
  in memory: only one micro-batch's activations are live at a time.
- A failed step preserves adapter and optimizer state. The trainer refuses a
  non-finite loss or gradient norm before committing, and `step_accum` drops its
  partial accumulation. While an accumulation is pending, `step` and
  `step_batch` refuse to run.

A freshly created adapter has B = 0 and leaves the model's logits unchanged bit for bit. Every forward
(`forward`, `generate_*`) applies `model.adapter` when it is set.

## Files (Hugging Face PEFT layout)

- `adapter_model.safetensors`: f32 tensors `base_model.model.model.layers.{i}.self_attn.{q,k,v,o}_proj.lora_A.weight`
  `[r, in]` and `...lora_B.weight` `[out, r]` (and `mlp.{gate,up,down}_proj`), plus PEFT 0.22.0
  `modules_to_save` weights (`base_model.model.model.layers.{i}.input_layernorm.weight`,
  `...post_attention_layernorm.weight`, `...self_attn.{q,k}_norm.weight`,
  `base_model.model.model.norm.weight`, `base_model.model.lm_head.weight`), metadata `{"format": "pt"}`.
- `adapter_config.json`: `peft_type: "LORA"`, `r`, `lora_alpha`, `lora_dropout`, `target_modules`, `use_rslora`,
  `rank_pattern`, `alpha_pattern`, `layers_to_transform`, `modules_to_save`, `bias: "none"`, `task_type: "CAUSAL_LM"`, and
  PEFT's other fields at their defaults.

Loading accepts adapters written by PEFT or Unsloth: f32, f16 or bf16 tensors; `"peft_type": "LORA"`
(including `"use_dora": true` DoRA `.lora_magnitude_vector` / `.lora_magnitude_vector.weight`) and
`"peft_type": "IA3"` (`.ia3_l` / `.ia3_l.weight`); `target_modules` as leaf names, full module paths
or `"all-linear"`; `rank_pattern`/`alpha_pattern` keys that are module names (other regex syntax is
refused); `layers_to_transform`; and supported `modules_to_save` via `LoraAdapter::load_into`. These
are refused fail-closed with `Unsupported`: `"PREFIX_TUNING"`, `fan_in_fan_out`, PiSSA/OLoRA/CorDA/LoftQ
`init_lora_weights`, unsupported `modules_to_save` (`embed_tokens`, tied/quantised `lm_head`,
zero-centred norms), adapters on the embedding or `lm_head`, and bias modes other than `"none"`.

Loading returns `Error::Format` for NaN or infinity in LoRA matrices, DoRA magnitudes,
IA³ vectors or saved module weights. For MoE IA³, a complete set of per-expert vectors
takes precedence for its projection after the loader checks any packed vector for finiteness.
The GGUF LoRA loader also requires finite weights. Missing, non-float or zero GGUF alpha
gives unit scale. A nonzero float alpha must be finite and positive and yield a positive
normal F32 scale after division by rank. [LoRA loading contract](fp-contract/lora.md)

Moving adapters between rustymetal and Unsloth or PEFT is covered in [unsloth.md](unsloth.md). The
underlying PEFT and Unsloth facts, with sources, are in [LORA_INTEROP.md](LORA_INTEROP.md). On MoE
models adapters attach to attention and packed experts (`mlp.switch_mlp.{gate,up,down}_proj`,
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)): see [moe.md](moe.md).

## Hybrid models (Qwen3.5)

On Qwen3.5 (Gated DeltaNet linear-attention layers mixed with gated full-attention layers) every
projection of the text decoder can carry an adapter. Training is bit-exact in the same way (the
recurrence's gradient is pinned in
[FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md)).

| Layer | Modules (PEFT names) |
|---|---|
| linear attention | `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`; `mlp.gate_proj`, `up_proj`, `down_proj` |
| full attention | `self_attn.q_proj` (query and output gate rows together), `k_proj`, `v_proj`, `o_proj`; the MLP |

- `LoraConfig::with_linear_attn()` (`lora_train --linear-attn`) adds the five linear-attention names.
  `"all-linear"` adapts every module above. A leaf name applies to the layers that have it: `q_proj`
  adapts only the full-attention layers.
- **Names.** Published Qwen3.5 checkpoints (`Qwen3_5ForConditionalGeneration`) keep the decoder under
  `model.language_model.`. Adapters are saved with PEFT's names for that model, also when the weights came
  from an MLX conversion or a GGUF file
  (`base_model.model.model.language_model.layers.{i}.linear_attn.in_proj_qkv.lora_A.weight`). A text-only
  `Qwen3_5ForCausalLM` config (root `model_type` `qwen3_5_text`) saves `model.layers.{i}...`. Both forms load.
  The same holds for every `*ForConditionalGeneration` model (e.g. Qwen3-VL, whose `config.json` nests a
  `text_config`): its adapters use `model.language_model.layers.`.
- **Refused** (`Unsupported`): `conv1d`, the vision tower and the MTP head (not loaded by rustymetal), a
  full path naming a module its layer does not have, and regex `target_modules` strings. Unsloth's
  vision-model path (`FastVisionModel.get_peft_model`) saves a regex, so convert it to a list of names
  first.
- **Memory.** The backward pass does not store the recurrent states. It keeps one checkpoint state per
  chunk of tokens and recomputes the chunk (32 tokens on Qwen3.5-0.8B; a static rule that never
  changes bits).
- **LoRA with residual steering** is allowed on hybrids, as on dense models: nothing refuses the
  combination. Both the forward (`LlamaModel` in `nn/model.rs`) and the tapped forward
  (`steer/tap.rs`) apply the steering hook to each block's output after its LoRA-adapted
  linear-attention or attention projections and MLP, so steering sees the post-LoRA residual
  ([FP_CONTRACT_STEER.md](FP_CONTRACT_STEER.md)). The test `lora_and_steering_coexist_post_lora`
  checks this on a dense model only; the hybrid steering tests run without an adapter. From the CLI,
  `rustymetal serve --lora DIR --control-vector FILE` (single model) combines them; `rustymetal generate`
  has no steering flag and `rustymetal steer` no adapter flag. Steering itself is refused on Qwen4,
  Inkling 2, GLM-5, DeepSeek-V4.1, Nemotron-H, LFM2, NemoChonk and looped Nanbeige.
  Training refuses a model with steering attached: `LoraTrainer` and `DpoTrainer` (`lora-train`,
  `dpo-train`; at construction and at every step), `full-train` and `rustymetal imatrix`.

## Dense Qwen2.5 & DeepSeek-R1-Distill-Qwen models

`DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Qwen-14B`, and base Qwen2.5 dense checkpoints
(`Qwen2ForCausalLM`, `model_type: "qwen2"`, q/k/v biases, no q/k norms, untied `lm_head`) load
directly onto `LlamaModel` with no safetensors key renames and use the existing `rustymetal::lora`
path: frozen bf16 dense base weights (or existing MLX 4-bit affine / GGUF Q8_0, Q4_K, Q6_K QLoRA
weights) with f32 adapters (`base_model.model.model.layers.{i}...`). Both `generate` and
`lora_train` wrap prompts identically with `<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜><think>\n`
(and terminate/stop on `<｜end▁of▁sentence｜>`), so adapters train on the exact prefix `generate`
feeds. Note that official DeepSeek-R1-Distill `tokenizer.json` has a `ByteLevel` post-processor
(no `TemplateProcessing`), whereas `tokenizer_config.json` sets `add_bos_token: true`: chat-wrapped
prompts write `<｜begin▁of▁sentence｜>` explicitly, while `--raw --add-special` adds BOS on a GGUF
file (`tokenizer.ggml.add_bos_token = true`) but not on `tokenizer.json`.

## Choosing r and alpha

- Start with r = 8 or 16 on all linear layers (the `lora_train` default: attention + FFN). If
  memory is short or the model overfits, narrow targets (e.g. `--targets attn` or `--targets q_proj,v_proj`)
  or add `--dropout 0.05`.
- If the loss plateaus and memory allows, double r.
- If the model overfits (training loss falls but outputs degrade), or memory is short, halve r or adapt
  only q and v.
- alpha is usually 2r (the default 16 for r = 8): the update is scaled by alpha / r, so keeping alpha / r
  fixed keeps the effective learning rate roughly fixed when you change r.
- For higher ranks (32 and up), use rsLoRA (`use_rslora`, scale alpha / sqrt(r)), which keeps the
  update's scale stable as r grows.
- Per-module ranks: `rank_pattern` (e.g. `{"mlp.down_proj": 4}`) and `alpha_pattern`, as in PEFT.

## Ordinary LoRA (`bf16`/`f16`/`f32` safetensors) vs QLoRA, and merging adapters

`rustymetal::lora` uses the same deterministic `f32` low-rank training engine across both modes
(`lora_train` logs which mode is active at startup via `LlamaModel::is_dense_float()` and
`lora::estimate_memory`):

- **Ordinary LoRA** (non-quantised `bf16`/`f16`/`f32` safetensors directory, including dense MoE in
  either standard Hugging Face `mlp.experts.{0..E}.*` or `mlx-lm` `mlp.switch_mlp.*` layout, and
  Gemma 4 from the multi-shard BF16 HF safetensors loader with `model_type = "gemma4"` /
  `"gemma4_text"`; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §2.4):
  trains directly against the exact published floating-point weights with zero quantisation noise,
  simplifies parity checks against Hugging Face `transformers` + `peft` / Unsloth `bf16` LoRA, and
  supports **deterministic adapter merging (`merge_and_unload`)** into a standalone Hugging Face
  safetensors checkpoint (or subsequent `quantize` to GGUF).
- **QLoRA** (MLX affine 4/8-bit safetensors or GGUF `Q8_0`/`Q4_K`/`Q6_K`/`IQ4_XS`/...): keeps base
  weights compressed (roughly `3x–4x` smaller resident base footprint) and computes backward passes
  directly over packed blocks ([FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md)). QLoRA adapters
  run via `--adapter` (merging into a quantised base is refused fail-closed, because re-quantising
  would alter frozen blocks; to merge a QLoRA adapter, load the matching `bf16` Hugging Face base
  checkpoint and run `lora_merge`).

To merge an adapter into a dense base model ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)):

```sh
# Standalone merge + export (preserves base dtype by default, or convert with --dtype bf16|f16|f32):
cargo run --release -p rustymetal --example lora_merge -- \
  --base path/to/bf16-model --adapter my-adapter --out merged-model --dtype bf16

# Or merge directly at the end of lora_train:
cargo run --release -p rustymetal --example lora_train -- \
  --steps 50 --out my-adapter --save-merged merged-model path/to/bf16-model
```

```rust
use rustymetal::{Dtype, lora::{LoraAdapter, save_merged_checkpoint}};
// In-memory merge_and_unload (clears model.adapter = None):
LoraAdapter::merge_attached(&mut model, None)?;
// Or merge an adapter and atomically export a standalone HF safetensors directory:
save_merged_checkpoint(&mut model, &adapter, base_dir, "merged-model", Some(Dtype::BF16))?;
```

## Training memory preflight

`lora-train` and `dpo-train` estimate the run's peak memory before the first step
(`rustymetal::preflight`) and refuse a run that cannot fit, before it swaps or is OOM-killed:

- **Phase A** (before weights load): `preflight::estimate_weight_bytes(path)` ×
  `preflight::weight_multiplier()` (`1` when weights are file-mapped on a supported VM page size of
  `4 KiB`, `16 KiB`, or `64 KiB`; else `2`)
  + `alloc::max_cached_bytes()`. With `--preflight-only` on a fresh non-EMA run, the report prints
  and the run exits without loading the model (`--out` may be omitted); with `--preflight-only` and
  `--ema-decay`, `--sac`, `--null-basis`, `--optimizer riemannion`, or `--resume DIR`, the trainers
  compute detached mask-aware Phase B memory need strictly from bounded headers (and
  `trainer_state.json` plus verified sidecars on `--resume`, `MAX_TRAIN_HEADER_LAYERS = 4096`;
  NB-LoRA checks host, steady-state, and install peaks without deriving a complement) without
  mapping weights or opening `optimizer_state.safetensors` / `dpo_ref_meta.json`.
- **Phase B** (after the model loads, `lora::estimate_memory_for_schedule_with_optimizer` /
  `lora::estimate_memory_for_schedule_with_ema` /
  `lora::estimate_memory_for_schedule` / `lora::estimate_memory_for`):
  resident base weights × multiplier, trainable state (`master_and_optim_bytes` 12 B/elem +
  `grad_and_accum_bytes` 8 B/elem, i.e. `20 × trainable_params` for AdamW, or `8 B/elem` logical
  persistent + `8 B/elem` grad/accum + staged QR/NS workspace and allocator page tails for
  `--optimizer riemannion`, plus `+4 B/elem` persistent
  detached shadows and disjoint update/save scratch `EmaMemoryFootprint` when `--ema-decay` is
  enabled), backward-aware activations,
  chunked logits (`LOSS_CHUNK_ROWS 128 × vocab × 20` bytes), and the pool cap.
  On proven-Exact stacks (`llama`/`qwen2`/`qwen3` dense and resident Gemma 4 text without PLE/shared
  KV), `TrainingMemorySpec` replaces the legacy `O(L * B * T^2)` square mask term with O(1)
  `ATTN_BWD_CHUNK_ROWS = 256` attention VJP tile scratch (`attn_vjp_scratch_bytes`), per-layer
  mixed selective tape (`unselected live tape + selected boundaries + max selected replay`), and
  DPO joint vs sequential billing ([FP_CONTRACT_GRAD_CHECKPOINT.md §1.5](FP_CONTRACT_GRAD_CHECKPOINT.md#15-mask-aware-phase-b-preflight--256-row-vjp-scratch-billing)).
  For other generic decoders, the legacy interval estimate uses `checkpoint_every.min(num_layers)`
  live layers (or all layers when `checkpoint_every = 0`).
  Inkling 2 and Inkling 2 Loop use logical slots and account for live activations, relative tables,
  slot boundaries, depth blocks, loop messages, and rel-sink backward scratch. All positive intervals
  use the same sub-layer estimate. [Inkling 2 activation estimate](FP_CONTRACT_GRAD_CHECKPOINT.md#12-inkling-2-phase-b-activation-estimate)
  `lora::estimate_memory(&model, &cfg, checkpoint_every)` is the same estimate with
  `TrainShape::default()` (`seq_len 4096`, `batch 1`, `is_dpo false`).
- **Mode-A startup auto-probe (`--autotune`, `--recalibrate`, `--mem-budget BYTES`, `--no-autotune` / `--no-tune-profile`):**
  on admitted Metal GPU stacks, calibrates `(batch, ckpt_mask)` after materializing active optimizer
  state (AdamW `m`/`v` or Riemannion tangent `m`)
  via Phase B monotone floor anchors (`B = 1`, width `min(1024, max_data_width)`, pre-checked
  against Phase B `!= Refuse` and `<= 94%` projected peak) followed by up to 3 full-width Phase C
  finalists (`1` warmup + `2` timed read-only synthetic fwd+bwd steps under `94%` projected / `95%`
  live / `256 MiB` swap-growth ceilings; zero optimizer updates or ref-cache writes; Riemannion adds
  its non-resident gradient, accumulation, staged workspace, enabled EMA update scratch, and
  allocator page-tail reserve on both fresh calibration and cache hits), caches
  validated plans atomically in `$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json` (keyed
  with `ema_footprint` and `riemannion` when active), and
  revalidates cached hits against live headroom ([CLI_REFERENCE.md §2.2](CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)).
- **Verdicts** (`preflight::assess`): **Refuse** (exit 1, `Error::Unsupported`) when the peak
  exceeds the effective Metal wired limit (`iogpu.wired_limit_mb << 20` when set > 0, else
  `recommendedMaxWorkingSetSize`) or physical RAM; **Warn** above 90% of
  `recommendedMaxWorkingSetSize`, 80% of the effective wired limit, 90% of reclaimable memory, the
  wired limit together with peer GPU process RSS, or 85% of RAM; **Pass** is silent.
- **Flags:** `--skip-preflight` turns a refusal into the override line and continues;
  `--preflight-only` prints the report always (including PASS); `--trace-peak-mem` samples Metal
  `currentAllocatedSize` and `vm_statistics` every 100 ms and prints `preflight: peak-mem trace: ...`
  after step 0; `--cpu` checks host RAM only (Metal wired checks skipped); `--help` never probes.
- **Probes** are zero-subprocess FFI (`crates/metal`: `sysctl_u64`, `vm_statistics`,
  `proc_pidinfo`, `Device::current_allocated_size`) and fail open. When the peer-process scan is
  refused with `EPERM` a pinned note (`preflight::EPERM_NOTE`) says to check other GPU processes
  manually. Non-Pass reports name a wired-limit fix of `floor(physical_gib × 7/8)` GiB
  (`sudo sysctl iogpu.wired_limit_mb=86016` on a 96 GiB Mac).

## Training telemetry and kernel tracing

`lora-train` and `dpo-train` support structured JSONL telemetry (`--telemetry-jsonl PATH`) and
scoped Metal kernel tracing (`--trace-kernels PATH`, `--trace-kernels-steps N|N..=M`) via
`rustymetal::lora::telemetry` with **zero extra trainer `eval` calls** (`0-ULP` training-math
invariance; `--telemetry-jsonl` leaves dispatch and command-buffer counts unchanged, while scoped
`--trace-kernels` splits and waits on per-node/region Metal command buffers within those existing
`eval` calls):

- **`--telemetry-jsonl PATH`** appends strict RFC 8259 `rmx-train-telemetry-v1` (`schema: 1`)
  lines (`auto_probe` outside `pure_train_ms` when `--autotune`/`--recalibrate` runs, `run_start`
  with winning `batch`, per-micro-batch `micro_batch` with `metal_step_peak_bytes` via
  `alloc::step_peak_bytes()`, `null` per-micro-batch timings on fused `accum == 1`, and DPO reward
  fields on `dpo-train`, `opt_step`, `checkpoint_write`, and `run_end`), flushing on `auto_probe`,
  `run_start`, `opt_step`, `checkpoint_write`, and `run_end` (including before cooperative yield
  `exit 75`).
- **`--trace-kernels PATH`** (Metal GPU on macOS only; `create_new(true)` + `O_NOFOLLOW`) streams
  `rmx-train-kernel-trace-v1` (`schema: 1`) per-step `kernel_profile` and ordered `kernel_trace`
  entries in `O(1 step)` RAM strictly around selected real optimizer updates (`--trace-kernels-steps`
  `N` or `N..=M`, `1 <= N <= M`, inside the invocation's 1-based global optimizer step window;
  excluding step-0 DPO parity checks, loop-depth probes, disk I/O, telemetry writes, and post-step
  logging), restoring global profiler flags via RAII `KernelTraceGuard` (draining on normal
  `finish()`, discarding partial traces on error/unwind `Drop`) and unlinking unfinalized partial
  files iff `(dev, ino)` still matches.
  Selected `lora-train` Metal GPU steps also include `stage0_attribution` (`dpo-train` omits it).
  It records each submitted buffer's producer members, dispatch count, and GPU nanoseconds. The
  report reconciles the ledger against the full optimizer step, including forward, backward, and
  AdamW. It reports an `incomplete` decision when another eval overlaps the window, timing is
  missing, or ambiguity could change which candidate clears the inclusive 20% threshold or ranks
  first, and prints a stderr diagnostic when `decision` is `incomplete` or `no_winner`.
- **Pre-load fail-closed validation (`exit 2`):** rejects missing/empty values (including
  space-form tokens starting with `-`), `--preflight-only` combinations, `--trace-kernels` on
  `--cpu` or non-macOS hosts, out-of-window `--trace-kernels-steps`, identical/aliased telemetry
  and trace paths, trailing directory separators, symlink/non-regular targets, and any overlap with
  training inputs/outputs/yield sentinels (bounded pre-load discovery of HF shards, periodic
  `checkpoints/step-*` dirs, canonical-step resume parent fallbacks, and split GGUF siblings,
  failing closed if a budget or read error prevents proving an existing destination disjoint).
  Full flag contract: [CLI_REFERENCE.md §2.2](CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags).

## Full dense fine-tuning (`rustymetal::finetune`)

For dense checkpoints (`F32`, `BF16`, or `F16`; Llama, Qwen2/Qwen2.5, DeepSeek-R1-Distill-Qwen,
Qwen3, and dense hybrid Qwen3.5; Mistral (sliding window included) and Phi-4 pass the same checks but
are untested; MoE, quantised, Qwen4, Llama 4, Inkling 2, Muse-Glimmer, Gemma 4, Nemotron-H, LFM2, looped Nanbeige and MiniCPM5 (gated attention) models are
refused), `rustymetal::finetune::FullTrainer` and `rustymetal full-train` train
every parameter full-rank with f32 master weights and export a Hugging Face safetensors checkpoint
(single-file or 4 GiB sharded) that loads directly into `generate`
([FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md)):

```
rustymetal full-train --steps 20 --lr 1e-5 --out my-model <model-dir>
rustymetal generate my-model "<prompt>"
```

## Limits (v1)

- Training computes in f32 (adapters, master weights, gradients, optimizer); QLoRA backward reads packed MLX affine and GGUF weights directly ([FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md)) without materialising dequantised weights.
- Dropout (`lora_dropout`) is bit-exact during training ([FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md)) and never applied at inference.
- **Supported post-training surface:** LoRA, QLoRA, NB-LoRA (`--null-basis`), LoRA+ (`--loraplus-lr-ratio`), DoRA & QDoRA
  (`--dora`, row-chunked `||W + s BA||_2` with zero persistent dequant cache), IA³ (`--ia3`),
  op-level SAC (`--sac`) and selective per-layer activation checkpointing (`--checkpoint-layers`),
  preference optimization (`rustymetal dpo-train`: `DPO`, `APO-Down`, and `cDPO` with zero-extra-RAM
  `DetachedRefGuard` / v1 ref cache, online `VfDPO` with Bellman residual and `fast-native-kv-v1` /
  `exact-cacheless-prefix-v1` rollouts, `SimPO`, `ORPO`, and `token-weighted`), MoE `attn` / `shared-expert` / `experts` (`3-D switch_mlp` & `2-D PEFT`),
  Philox dropout, `modules_to_save` (`RMSNorm` + untied dense `lm_head`), deterministic dense
  `lora-merge` (`LoRA`, `DoRA`, and `IA³`), and `rustymetal full-train`. Merging into quantised
  (MLX affine or GGUF) base weights is refused fail-closed; merge against the dense
  `bf16`/`f16`/`f32` safetensors base instead.
