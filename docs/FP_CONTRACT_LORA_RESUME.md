# Floating-Point & Persistence Contract: LoRA Exact Resume (`--resume` & `--init-adapter`)

See the [cDPO, VfDPO and GS-CISPO contract](FP_CONTRACT_RL.md) for their objective,
head scoring and resume rules.

This document specifies the bit-exact continuation (`1 x N == K x (N / K)` at **0 ULP**, and on
whole-cohort boundaries `steps % U == 0` for `rl-train` / `RlTrainer`) and four-file (plus optional
fifth Tail-EMA sidecar on `lora-train` / `dpo-train` only) checkpoint persistence and
interrupted-write detection for `rustymetal::lora::checkpoint`,
`DpoTrainer::{save_checkpoint, from_checkpoint}`, `RlTrainer::{save_checkpoint, from_checkpoint}`,
`rustymetal::lora::yield_ctl`, and `rustymetal lora-train` / `dpo-train` / `rl-train` `--resume` /
`--init-adapter` / `--max-steps-this-run` / `--save-trainer-state` / `--save-every` /
`--keep-last-checkpoints` / `--yield-on-file`, plus LoRA/DPO-only `--ema-decay` /
`--ema-start-step` (`rl-train` rejects both EMA flags and `rl_objective` excludes EMA state)
(`crates/rustymetal/src/lora/checkpoint/`, `src/lora/{ema,ema_cli}.rs`, `src/dpo/checkpoint.rs`,
`src/dpo/rl/checkpoint.rs`, `src/lora/yield_ctl.rs`, `src/lora/telemetry/`, `src/optim/`,
`examples/lora_train.rs`, `examples/dpo_train.rs`, `examples/rl_train.rs`).

## 1. Exact Continuation Invariant (0 ULP, No Tolerance Band)

Splitting a global `N`-step `lora-train` run into `K` slices via `--steps N --max-steps-this-run M`
and resuming each subsequent slice with `--resume <dir> --out <dir>` executes the **exact same
Tier T2 operation graph in the exact same order** as a single contiguous `N`-step run.
Accordingly, for both `Device::Gpu` and `Device::Cpu`, with `checkpoint_every in {0, 1}`, and
across LoRA, DoRA/QDoRA (with `--loraplus-lr-ratio`), IA³, `modules_to_save`, `--rslora`,
`--peft-experts`, `--dropout > 0 --seed != 0`, `batch > 1`, `accum > 1`, dataset wrap, and
Inkling 2 Loop (`num_passes > 1` core-layer `1 / num_passes` scaling):

- Every step's scalar `loss.to_bits()` and `grad_norm.to_bits()` are **0-ULP identical**.
- Every final trainable parameter tensor (`LoraAdapter::params()`) is **0-ULP identical** (`to_bits()`).
- Every AdamW moment tensor (`m`, `v`, preserving `-0.0`) and step counter `t` are **0-ULP identical**.
- When Tail-EMA (`--ema-decay`) is active, every detached shadow tensor (`EmaState::shadows()`,
  preserving `-0.0`), `updates`, and exported `<dir>/ema/` PEFT weights are **0-ULP identical**, and
  live losses, gradients, parameters, and AdamW moments remain **0-ULP identical** to an EMA-off run.
- `save -> load -> save` produces **byte-for-byte identical** `optimizer_state.safetensors`,
  `trainer_state.json`, and (when EMA is active) `ema_state.safetensors` (while EMA-off checkpoints
  remain byte-for-byte identical to legacy v1 checkpoints).
- No bounded tolerance band is permitted: any ULP difference between split and contiguous runs is a bug.

When a run uses `lora-train --wsp-patch FILE` (or an in-memory clean-base `WeightEditSession`),
the checkpoint persists `wsp_patch_digest` (the canonical 64-lowercase-hex SHA-256 of the ordered
`ops[]` and effective `collinearity_floor`, bound into `checkpoint_id`) and enforces exact overlay
identity on `--resume`: omitting, adding, or changing the effective overlay fails closed with
`Error::InvalidArgument`. A model in unverified `(wsp_mutated = true, wsp_patch_digest = None)`
state (failed rollback, stacked edits/sessions onto an already-mutated model, or untracked
in-memory WSP mutation) fails closed on both save and resume. Legacy `version: 1` checkpoints that
omit the `wsp_patch_digest` key resume onto a pristine unpatched base with a one-time stderr
warning and refuse resume onto a WSP-patched model. Use `--init-adapter` to warm-start weights
across different WSP overlays. Routed-expert column and low-rank edits in JSON overlays require `--allow-routed-experts` with
`--wsp-patch`. See [WSP replay](CLI_WSP.md#routed-expert-edits-and-replay).

Modern (`T3+`) CLI checkpoints persist the consumed activation checkpointing schedule in
`trainer_state.json` (`train_plan`, bound into `checkpoint_id`) across final, cooperative-yield,
depth-guard, signal, and T1 periodic (`checkpoints/step-DDDDDD/`) saves. On `--resume`, the CLI
validates `trainer_state.json` pre-mapping (before `Gguf::open*` / `LlamaModel::load`), restores
the saved schedule alongside `adapter.install_into(model)` with zero training-cache or probe I/O,
and refuses mismatched explicit CLI training settings (`exit 2`). Legacy `version: 1` checkpoints
that omit `train_plan` (`None`) continue to resolve `--checkpoint-every` / `--grad-checkpoint` /
`--low-mem` on each run, refuse `--checkpoint-layers` on `--resume` (`exit 2`), and produce
byte-for-byte identical `save -> load -> save` output (zero extra `checkpoint_id` bytes). A
checkpoint created with external training data requires `--data` on resume. The CLI rejects resume
when `completed_steps == lr_schedule.total_steps`.

## 2. State Crossing a Slice Boundary

The checkpoint persists the adapter, optimizer, and training-loop state bit-exactly.

1. **PEFT adapter files (unchanged standard HF PEFT / Unsloth layout):**
   - `adapter_model.safetensors` (`F32` weights, metadata `format = "pt"`, 3-D `switch_mlp.*` or
     2-D `mlp.experts.{0..E}.*` under `--peft-experts`, plus `modules_to_save` `F32` masters).
   - `adapter_config.json` (standard PEFT `LoraConfig` / `Ia3Config`, plus optional
     `"rustymetal_routed_experts"` array when routed-experts-only mode is active; PEFT ignores
     unknown keys).
   - Restored via `LoraAdapter::load_inner` + `install_into` (`LoraAdapter::load_into` semantics),
     so `modules_to_save` installs `R_dt(master)` cleanly while keeping `s.original` pristine for
     `--save-merged` and `detach_from`. DoRA `norm = ||W + s B A||_2` is recomputed deterministically
     from bit-equal `a`, `b`.
2. **`optimizer_state.safetensors` (sidecar, ignored by PEFT / C11 `rx_model_lora_load`):**
   - `F32` tensors `m.<canon_name>` and `v.<canon_name>` (AdamW) or `m.<canon_name>` only
     (Riemannion; see [Riemannion optimizer state](#riemannion-optimizer-state)) in exact
     `LoraAdapter::params()` / `LoraAdapter::param_names()` order, always using canonical 3-D
     `mlp.switch_mlp.*` keys even when `--peft-experts` unstacked `adapter_model.safetensors`.
   - Strict `__metadata__` (exact 5 keys for AdamW; 6 keys including
     `optimizer_kind = "riemannion"` for Riemannion; extras refused): `format = "rustymetal.lora-optim"`,
     `version = "1"`, `checkpoint_id` (deterministic SHA-256), `completed_steps`, `param_count`.
   - Loaded as owned `F32` `Array`s via `Array::from_slice` directly from an `O_NOFOLLOW`-opened
     descriptor (preserving `-0.0`, zero mmap views, zero 2x GPU allocation), refusing any
     non-finite `m` or non-finite / `< 0.0` `v`.
3. **`trainer_state.json` (sidecar, strict RFC 8259 JSON, unknown/missing required keys refused):**
   - `format = "rustymetal.lora-trainer-state"`, `version = 1`, `checkpoint_id`, and the three
     sibling SHA-256 digests (`adapter_model_sha256`, `adapter_config_sha256`,
     `optimizer_state_sha256`).
   - `base_model_sha256` & `tokenizer_sha256` (streaming `dpo::ref_cache::model_and_tokenizer_sha256`;
     in-memory `in_memory_model_sha256` refuses host-offloaded token embeddings with
     `Error::Unsupported("LoRA base-model identity does not support host-offloaded token embeddings")`)
     plus `model_arch_fingerprint` (capturing geometry, weight kind, MoE/hybrid/family, and
     `inkling2_loop` pass schedule).
   - `wsp_patch_digest`: always serialized (`null` for an unpatched base `W0`, or a 64-lowercase-hex
     canonical WSP patch digest for a clean-base replay/session), sorted alphabetically after
     `version`. Optional on deserialization only for legacy `version: 1` manifests; any other type
     or non-64-lowercase-hex string fails with `Error::Format`. When `None`, `checkpoint_id` hashes
     the exact legacy v1 preimage (zero extra bytes); when `Some(hex)`, `checkpoint_id` appends
     domain-separated `update_len_prefixed(b"wsp_patch_digest")` + `update_len_prefixed(hex.as_bytes())`
     so deleting, null-downgrading, injecting, or substituting `wsp_patch_digest` fails
     `checkpoint_id` verification.
   - `peft_type`, `peft_experts`, `seed` (explicitly restoring `adapter.config.seed`, which PEFT
     `adapter_config.json` omits), and `dropout_bits` (`f64::to_bits()`).
   - Save checks `completed_steps == dropout_step == opt.steps()` for the selected optimizer
     (`AdamW` or `Riemannion`, `checkpoint/mod.rs:417-420`). Save and load both require
     `completed_steps <= lr_schedule.total_steps`. Full-training CLI `--resume` rejects equality
     (`completed_steps == lr_schedule.total_steps`, `checkpoint/mod.rs:266-279`), whereas
     metadata-only `--preflight-only --resume` permits a completed schedule
     (`train_probe/cli.rs:236-238`).
   - Dataset cursor & digest: `dataset_sha256` (over `(tokens, mask)`, `raw_mode`, `no_append_eos`,
     `pad_id`, and `ChatDelimiters`, or `rustymetal.rl-trainer.dataset.v1` over `ChatDelimiters`
     plus ordered `(prompt_id, tokens)` for `rl_objective`), `uses_external_data`, `dataset_len`,
     `batch`, `accum`, `next_example_idx == completed_steps * batch * accum` (or validated by
     `RlObjective::check_cursor` when `rl_objective` is present: `completed_steps % U == 0`,
     `total_steps % U == 0`, `total_steps <= u32::MAX`, and
     `completed_cohorts <= next_example_idx <= completed_cohorts * max_group_attempts`),
     `epoch == next_example_idx / dataset_len`,
     and `shuffle_state: null` (non-null refused fail-closed).
   - `lr_schedule`: `kind`, `max_lr_bits`, `min_lr_bits`, `warmup_steps`, `total_steps`. Resumed
     slices always evaluate `sched.lr_at(start_step + local)` against the fixed global `total_steps`.
   - `optimizer_kind`: emitted as `"adamw"` for AdamW checkpoints or `"riemannion"` for Riemannion
     checkpoints (with `adamw: null` and a `"riemannion"` object; see
     [Riemannion optimizer state](#riemannion-optimizer-state)). Legacy `version: 1` manifests that
     omit `optimizer_kind` default to `"adamw"`; any unknown or non-string value fails closed with
     `Error::Format`. Does not alter the legacy v1 `checkpoint_id` preimage for `"adamw"`.
   - `save_reason` (optional): `"periodic_step" | "cooperative_yield" | "completed" | "signal_exit"`.
     Validated fail-closed (`Error::Format`) when present as non-null, and explicitly excluded from
     `checkpoint_id` so identical mathematical states share the exact same `checkpoint_id` regardless
     of save trigger.
   - `train_plan` (optional, in `OPT_TOP_KEYS`, sorts before `uses_external_data`): consumed-only
     checkpoint schedule with exact keys `["checkpoint_every", "ckpt_mask", "ckpt_mode"]`
     (extra/missing/invalid types or null combinations fail closed with `Error::Format`):
     - `Interval`: `{"checkpoint_every": N, "ckpt_mask": null, "ckpt_mode": "interval"}` (`N >= 0`).
     - `Mask`: `{"checkpoint_every": null, "ckpt_mask": [bool; L], "ckpt_mode": "mask"}`
       (`L == num_layers >= 1`).
     - `Sac`: `{"checkpoint_every": null, "ckpt_mask": null, "ckpt_mode": "sac"}` (op-level SAC on
       dense Llama/Qwen2/Qwen3; no separate persisted `sac_enabled` scalar field).
     `batch` and `accum` remain top-level only (never duplicated inside `train_plan`).
     Absent in legacy `version: 1` manifests (`None`, omitted on library `save -> load -> save`
     with `0` bytes appended to `checkpoint_id`). Always emitted (`Some(active_plan)`) by T3+ CLI
     saves (including T1 periodic, depth-guard, yield `exit 75`, and final saves). When `Some`,
     `checkpoint_id` appends domain-separated `update_len_prefixed(b"train_plan")` followed by
     `0u8, u64_le(N)` (Interval), `1u8, u64_le(L), [u8; L]` (Mask in physical layer order), or
     `2u8` (Sac, 0 payload bytes), so
     stripping, injecting, or bit-flipping `train_plan` fails `checkpoint_id` verification before
     `optimizer_state.safetensors` is opened. On `--resume`, omitted `--sac` inherits saved `Sac`
     (and refuses `--autotune` / `--recalibrate` with the SAC conflict diagnostic), explicit
     `--checkpoint-every` / `--checkpoint-layers` / `--grad-checkpoint` (even `0`) against saved
     `Sac` fails with `CLI training settings do not match the saved training plan`, and explicit
     `--sac` against a legacy checkpoint without `train_plan` fails with
     `<command>: --sac requires a saved SAC training plan on --resume` (`exit 2`).
   - `adamw`: `b1_bits`, `b2_bits`, `eps_bits`, `weight_decay_bits`, `loraplus_lr_ratio_bits`,
     `lr_mults_bits`, `wd_mults_bits` (re-derived from `param_lr_mults_for_model` / `param_wd_mults`
     and bit-asserted on resume).
   - `ema` (optional, in `OPT_TOP_KEYS`, sorts before `epoch`): persisted only when In-RAM FP32
     Tail-EMA (`--ema-decay`, `--ema-start-step`) is enabled. Exact 4 sorted keys:
     `{"decay_bits": u32, "ema_payload_sha256": "<64-hex>", "start_step": u64, "updates": u64}`
     where `decay = f32::from_bits(decay_bits)` is a normal finite `F32` in `(0, 1)` (rejecting
     subnormals under Exact DAZ), `1 <= start_step <= lr_schedule.total_steps`, and
     `updates == 0` when `completed_steps < start_step` or
     `completed_steps - start_step + 1` when `completed_steps >= start_step` (checked arithmetic).
     When `None` (legacy or EMA-off), `0` extra bytes are appended to `checkpoint_id`, preserving
     byte-identical legacy v1 checkpoints. When `Some`, `checkpoint_id` appends domain-separated
     `update_len_prefixed(b"ema")`, `update_u32_le(decay_bits)`, `update_u64_le(start_step)`,
     `update_u64_le(updates)`, `update_len_prefixed(ema_payload_sha256.as_bytes())`.
   - `preference_objective` (optional, in `OPT_TOP_KEYS`, sorts after `peft_type`;
     `src/lora/checkpoint/preference_objective.rs`, `preference_objective/rollout.rs`): persisted
     only by `dpo-train` / `DpoTrainer::save_checkpoint_with_objective` for `--loss apo-down`,
     `--loss token-weighted`, `--loss cdpo`, and `--loss vfdpo` (`None` for `lora-train` and
     `dpo` / `simpo` / `orpo`, appending `0` bytes to `checkpoint_id` so legacy and EMA-only
     checkpoints stay byte-identical). Exact keys are enforced fail-closed
     (`Error::Format("trainer_state.json: invalid preference_objective")`):
     - `apo-down`: `{"beta_bits": u32, "kind": "apo-down", "ref": {"init_adapter_sha256": "<64-hex>|none", "kind": "base-live"|"base-cache"|"init-cache"}}`,
       requiring normal positive `f32::from_bits(beta_bits)`, `"none"` for `base-live`, `"none"`
       or 64-lowercase-hex for `base-cache`, and 64-lowercase-hex for `init-cache`.
     - `cdpo`: `{"beta_bits": u32, "kind": "cdpo", "label_smoothing_bits": u32, "ref": {"init_adapter_sha256": "<64-hex>|none", "kind": "base-live"|"base-cache"|"init-cache"}}`,
       requiring normal positive `beta`, `label_smoothing_bits == 0` (`+0.0`) or normal `0 < eps < 0.5`,
       and valid `ref` provenance.
     - `vfdpo`: sorted keys `["alpha_bits", "beta_bits", "kind", "label_smoothing_bits", "max_tokens", "per_step", "ref", "rng_version", "schedule", "seed", "stop_ids", "temp_bits"]`,
       where `schedule` is one of `"exact-cacheless-prefix-v1"` or `"fast-native-kv-v1"`, plus a
       nonempty `"fast_schedule_id"` string iff `schedule == "fast-native-kv-v1"` (omitted on
       Exact); `"ref"` is an object with exact keys `{"init_adapter_sha256": "<64-hex>|none", "kind": "base-cache"}`
       (`"init-cache"` fails with `Error::Format("trainer_state.json: VfDPO requires a detached base reference")`,
       and other kinds fail with `invalid preference_objective`). The parser requires `u64` for
       `seed`, strictly ascending `u32` elements for `stop_ids`, and `u32` for the remaining
       numeric fields (`alpha_bits`, `beta_bits`, `label_smoothing_bits`, `max_tokens`, `per_step`,
       `rng_version`, `temp_bits`), with normal positive `beta`/`alpha`/`temp`, valid smoothing,
       `per_step in 1..=2`, `max_tokens > 0`, and `rng_version == 1`.
     - `token-weighted`: `{"beta_bits": u32, "gamma_bits": u32, "kind": "token-weighted", "weights_sha256": "<64-hex>"}`,
       requiring normal positive `beta`, `gamma_bits == 0` (`+0.0`) or normal positive `gamma`,
       and 64-lowercase-hex `weights_sha256`.
     - `checkpoint_id` framing (`src/lora/checkpoint/identity.rs`,
       `preference_objective.rs:228-259,306-315`, `rollout.rs:197-216`): hashed **after**
       `train_plan` and optional `ema` via `update_len_prefixed(b"preference_objective")` followed by:
       `apo-down` (`len_prefixed("apo-down")`, `u32_le(beta_bits)`, `len_prefixed(ref.kind)`,
       `len_prefixed(init_adapter_sha256)`), `token-weighted` (`len_prefixed("token-weighted")`,
       `u32_le(beta_bits)`, `u32_le(gamma_bits)`, `len_prefixed(weights_sha256)`), `cdpo` (byte tag
       `2u8`, `u32_le(beta_bits)`, `u32_le(label_smoothing_bits)`, `len_prefixed(ref.kind)`,
       `len_prefixed(init_adapter_sha256)`), or `vfdpo` (byte tag `3u8`, `u32_le(beta_bits)`,
       `u32_le(label_smoothing_bits)`, `len_prefixed("base-cache")`,
       `len_prefixed(init_adapter_sha256)`, `u32_le(alpha_bits, per_step, max_tokens, temp_bits)`,
       `len_prefixed(schedule)`, `u64_le(stop_ids.len())`, `u32_le(stop_id)` each, `u32_le(1)`,
       `u64_le(seed)`, and optional `len_prefixed(fast_schedule_id)`). See
       [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md#shifted-head-scores-and-selective-objectives) and
       [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md).
   - `rl_objective` (optional, in `OPT_TOP_KEYS`, `src/lora/checkpoint/rl_objective.rs` +
     `rl_objective/prime.rs`):
     persisted only by `rl-train` / `RlTrainer::save_checkpoint` (`None` on `lora-train` and
     `dpo-train`, contributing `0` bytes to `checkpoint_id`). Exact `18` keys for
     `exact-cacheless-prefix-v1` (`+1` with nonempty `"fast_schedule_id"` for `fast-native-kv-v1`,
     `+1` with optional nested `"prm"` when PRIME is enabled — `18`, `19`, or `20` keys):
     `kind` (`"gs-cispo"`), `gspo_eps_low_bits`, `gspo_eps_high_bits`, `beta_kl_bits`,
     `group_size`, `updates_per_cohort`, `max_group_attempts`, `rollout_max_tokens`,
     `rollout_temp_bits`, `schedule`, optional `fast_schedule_id`, `stop_ids`, `rng_version` (`1`),
     `rollout_seed`, `overlong_buffer`, `overlong_penalty_bits`, `reward_mode`
     (`"scalar"|"components"`), `component_weights` (strictly ascending UTF-8 keys to canonical
     F32 bits), `reward_argv_sha256` (64 lowercase hex), and optional nested `prm` (`PrmIdentity`,
     strictly 4 keys: 64-lowercase-hex `adapter_config_sha256`, 64-lowercase-hex
     `adapter_model_sha256`, `beta_bits` for a positive normal finite F32, and
     `score_contract = "prime-token-v1"`). `rl_objective::check_state`
     (`rl_objective.rs:262-286`) enforces exclusivity with `preference_objective`, `ema`,
     `nb_lora`, `train_plan`, `riemannion`, and `peft_experts`, and requires `peft_type == "LORA"`,
     `adamw`, `batch == 1`, `accum == 1`, `completed_steps == dropout_step`,
     `epoch == next_example_idx / dataset_len`, and `check_cursor`. In `compute_checkpoint_id`
     (`identity.rs:111-113`, `rl_objective.rs:208-244`, `rl_objective/prime.rs:81-87`), it is
     hashed **after** `preference_objective` and **before** `nb_lora_basis_sha256` via
     `update_len_prefixed(b"rl_objective")`, `b"gs-cispo"`, float/u32 parameters, `schedule`,
     `fast_schedule_id` (`""` when absent), `stop_ids`, `1u32`, `rollout_seed`,
     `overlong_buffer`, `overlong_penalty_bits`, `reward_mode`, `component_weights`,
     `reward_argv_sha256`, and—only when `prm` is present—`update_len_prefixed(b"prm")`,
     `adapter_config_sha256`, `adapter_model_sha256`, `u32_le(beta_bits)`, and
     `b"prime-token-v1"`. See [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md#gs-cispo-drift-and-replay) and
     [PRIME implicit PRM](FP_CONTRACT_RL.md#prime-implicit-prm).
   - `params`: 1:1 manifest (`name`, `shape`, `dtype`, `saved_storage_dtype`) matching `LoraAdapter`.
4. **`ema_state.safetensors` (optional 5th streaming sidecar, present iff `trainer_state.json["ema"]` is present) and `<dir>/ema/` PEFT export:**
   - Tensors `e.<canon_name>` (`F32`) in exact canonical `LoraAdapter::params()` /
     `LoraAdapter::param_names()` order with contiguous byte offsets, exact file length
     `data_start + 4 * sum_k(numel(param_k))`, every element finite (`!NaN && !Inf`), `-0.0` bits
     preserved, zero mmap views, `O_NOFOLLOW | O_NONBLOCK`.
   - Strict 6-key `__metadata__` (extras/duplicates/missing refused): `format = "rustymetal.lora-ema"`,
     `version = "1"`, `checkpoint_id`, `completed_steps`, `ema_updates`, `param_count`.
   - Non-circular `ema_payload_sha256` framing (excludes `__metadata__` so it is computed before
     `checkpoint_id`): `update_len_prefixed(b"rustymetal.lora-ema-payload.v1")`,
     `update_u64_le(param_count)`, then for each parameter in manifest order:
     `update_len_prefixed(canon_name.as_bytes())` (without `e.`), `update_u64_le(rank)`,
     `update_u64_le(dim_j)` for each dim, `update_u64_le(numel * 4)`, followed by stored `F32`
     little-endian payload bytes.
   - **Detached shadow allocation & Exact Tail-EMA recurrence:**
     - Eagerly pre-allocate and evaluate detached owned row-major `+0.0_f32` shadow arrays
       (`EmaState::shadows`, `4 * n` logical payload bytes; physical allocator `live_bytes` delta
       equals the sum of per-tensor page-rounded buckets, literal `4 * n` on page-multiple shapes,
       with zero mmap bytes) at trainer setup covering all post-clamp trainable masters
       (`LoraAdapter::params()`: LoRA A/B, DoRA `m`, IA³ `ia3_l`, `modules_to_save` F32 masters).
       Shadows never enter `model.adapter` or `Trainable::{masters, leaves}`; live losses,
       gradients, weights, and AdamW moments remain `0-ULP` identical to an EMA-off run.
     - At each optimizer commit (global 1-based `completed_steps`, on post-clamp `masters`, after
       `DeltaNormSummary::resolve` and before `apply_updated_params`):
       - `completed_steps < start_step`: retain `+0.0` shadows, `updates = 0`, write no `<dir>/ema/` export.
       - `completed_steps == start_step`: candidate `next_shadows` is an exact detached `F32`
         bit-copy of post-clamp `masters` (preserving `-0.0` bits), `updates = 1`.
       - `completed_steps > start_step`: candidate `next_shadows` is computed elementwise in Exact
         `F32` separately rounded RNE via `reference::ops` (zero implicit FMA, Exact DAZ/FTZ):
         `one_minus = reference::ops::sub(1.0, decay)`, `lhs = reference::ops::mul(decay, shadow)`,
         `rhs = reference::ops::mul(one_minus, master)`, `next = reference::ops::add(lhs, rhs)`,
         `updates += 1`.
     - Evaluate all candidate shadows and verify every element `is_finite()` BEFORE committing live
       weights, AdamW moments, dropout step, or shadow swap; any preparation or live-install error
       leaves live parameters, optimizer moments, dropout step, EMA shadows, EMA updates, and
       pending gradient accumulation bit-identical and retryable.
   - **`<dir>/ema/` PEFT export & `--save-merged` live-only rule:**
     - Never overwrites live `<dir>/adapter_model.safetensors`.
     - When `updates > 0`, exports EMA shadows strictly to `<dir>/ema/` (`adapter_model.safetensors`
       + `adapter_config.json`, staged before the parent `trainer_state.json` rename barrier; first
       publication stages in an owned sibling temp directory retaining child `(dev, ino)`
       descriptors before atomic rename so readers never observe a partial pair; T1 periodic saves
       stage both `ema_state.safetensors` and `ema/` inside `.tmp-step-NNNNNN-{pid}-{seq}/` before
       outer rename).
     - In-place replacement or stale retirement of an existing `<dir>/ema/` requires verified prior
       seeded export provenance tied to this checkpoint (valid prior `trainer_state.json` with
       `ema.updates > 0` and valid `checkpoint_id`, exact 2-file regular pair matching
       `adapter_config_sha256` and streaming `ema_payload_sha256`). Unowned `<dir>/ema/`
       directories are preserved verbatim on unseeded/non-EMA saves and PEFT-only reuse; a seeded
       save colliding with an unowned `<dir>/ema/` refuses fail-closed before touching live files.
       All staged export child identities and stale retirement targets are pre-validated strictly
       before the first live rename, and managed retirement executes strictly before promoting the
       `trainer_state.json` commit barrier.
     - When `updates == 0`, persists `ema_state.safetensors` + `"ema"` JSON and omits `<dir>/ema/`.
     - `--save-merged` always exports live weights only and refuses any bidirectional component-ancestry
       overlap with `<out>/ema`, `<out>/step-NNNNNN/ema`, or `<out>/checkpoints/step-NNNNNN/ema`
       independently of `--save-every`, retained step counts, and `should_save`.

## 3. Streaming Writes, Per-File Atomic Replacement & Fail-Closed Guards

- **Zero `unsafe`:** All filesystem checks use safe std/Unix APIs (`symlink_metadata`,
  `OpenOptionsExt::custom_flags(O_NOFOLLOW)`, `create_new`, `MetadataExt::{dev, ino}`, `sync_all`).
- **Pre-write & read guards:** Output and resume directories must satisfy `!is_symlink() && is_dir()`;
  files must satisfy `!is_symlink() && is_file()` before and after `O_NOFOLLOW` open (FIFOs and
  symlinks fail immediately without blocking). JSON reads are hard-capped at `16,777,216` bytes
  (16 MiB); `optimizer_state.safetensors` headers are capped at `100 MiB` with exact file-length
  verification `file_len == data_start + 2 * sum_k(numel(param_k) * 4)` for AdamW or
  `file_len == data_start + sum_k(numel(param_k) * 4)` for Riemannion (`optim_io.rs:92-113`).
- **Streaming staging:** Both safetensors files stream one tensor at a time through a `<= 8 MiB`
  `BufWriter` + incremental `Sha256` into `.rmx-ckpt-<tag8>-<rand16>-<pid>-<seq>.partial`
  (`create_new | O_NOFOLLOW`), guarded by RAII `StagedGuard` (`(dev, ino)` `still_ours()`).
- **Commit order (`--resume DIR == --out DIR` mmap-safe):** `sync_all()` all 4 staged files,
  verify `still_ours()` on all 4, then atomically rename in order
  `adapter_model.safetensors -> adapter_config.json -> optimizer_state.safetensors -> trainer_state.json`
  followed by `dir.sync_all()`. Replacing each file preserves existing mmap views of its previous
  inode. An interruption or error between renames can leave files from different saves in the
  directory. Resume verifies the three sibling digests against `trainer_state.json` and rejects
  missing files or mismatched digests. Earlier renames remain in effect if a later rename fails.
- **Pending accumulation:** Checkpointing refuses any pending `LoraTrainer::accumulate` micro-batches
  via `no_pending()?`.
- **Save-time schedule and optimizer validation:** Before creating the output directory or staging
  files, save revalidates the schedule with `LrSchedule::new` and returns `Error::InvalidArgument` for
  `completed_steps > lr_schedule.total_steps`. AdamW requires finite
  `lr` and `weight_decay` at least zero, finite `b1` and `b2` in `[0, 1)`, and finite `eps > 0`.
  Both moment lists must have one F32 tensor per parameter, with each tensor matching its
  parameter's shape and device.
- **WSP provenance guard (`(wsp_mutated, wsp_patch_digest)`):**
  - Save checks `(wsp_mutated, wsp_patch_digest)` immediately after `ad.check_model(model)?` and
    strictly before touching the output directory: `(true, None)` fails closed with
    `Error::InvalidArgument`, leaving `--out` untouched with zero `.partial` files.
  - Resume checks `(wsp_mutated, wsp_patch_digest)` immediately after `base_model_sha256` and
    strictly before loading adapter/optimizer tensors or mutating `model`: `(true, None)` takes
    precedence and fails closed; legacy v1 missing-key resumes onto pristine `None` with one stderr
    warning and refuses patched `Some(cur)`; modern `null` vs `Some(cur)`, `Some(ckpt)` vs `None`,
    and `Some(ckpt)` vs `Some(cur)` (`ckpt != cur`) all fail closed with `Error::InvalidArgument`.
  - Stacked or overlapping edits (`WeightEditSession` or `apply_wsp_patch_str` mutating a model
    with `wsp_mutated == true` or an intervening `wsp_edit_epoch` change) and possibly-mutating
    `apply`/`rollback` write failures clear `model.wsp_patch_digest = None` rather than stamping a
    partial digest that omits prior or dirty mutations; rolling back all ops in a session restores
    the prior `(model_was_mutated_at_start, initial_wsp_patch_digest)` only when the session has
    retained uninterrupted edit lineage (`wsp_edit_epoch` unchanged by other sessions/replays) and
    every dirty-write or partially-unwound frame has been cleanly recovered. Bookkeeping-only
    no-op rollbacks (zero weight/overlay restorations and zero truncated `applied_ops`) leave
    `wsp_edit_epoch` and model provenance untouched. The epoch advances using wrapping addition.
    If an apply can have written weights and fails outside a snapshot, the session loses edit
    lineage. With a snapshot, the session records the earliest failed frame depth to recover
    when a weight or op rollback crosses that depth.
- **Pre-load creation flags, `train_plan`, `preference_objective` & resume preflight (`lora_train.rs`, `dpo_train.rs`, `checkpoint/mod.rs`, `checkpoint/riemannion_schema.rs`, `checkpoint/identity.rs`, `checkpoint/fs.rs`, `train_probe/optimizer_cli.rs`):**
  `CREATION_FLAGS` (20 flags, including `--experts` and `--expert-mask`) are refused pre-load
  with `--resume` or `--init-adapter`. Adapter-source and telemetry path/step-window checks run
  before optimizer selection so telemetry refusals precede checkpoint binding errors. Pre-mapping
  CLI `--resume` uses two distinct bounded manifest peeks **before** `Gguf::open*` /
  `LlamaModel::load` (zero training-cache syscalls):
  - *Optimizer-selection peek* (`optimizer_cli::select`, `train_probe/optimizer_cli.rs:46-51`):
    always calls `peek_trainer_state_for_cli(cmd, dir, allow_completed = true, metadata_only = true)`
    (`checkpoint/riemannion_schema.rs:218-253`, re-exported at `checkpoint/mod.rs:251`),
    including on full resume. When the selected optimizer is `Riemannion` (`optimizer_cli.rs:66-83`),
    it then calls `inspect_riemannion_init` (`lora/riemannion_elig.rs:154-168`), which reads
    bounded `adapter_config.json` and the `adapter_model.safetensors` header (`open_bounded_checkpoint_file`
    + `parse_header_from_fd` on resume) before any weight mapping.
  - *Train-plan peek* (`TrainPlanCliConfig::precheck_resume_state` -> `peek_resume_state`,
    `train_probe/cli.rs:236-238,259`): calls
    `peek_trainer_state_for_cli(cmd, dir, allow_completed = preflight_only, metadata_only = preflight_only)`:
    full resume (`metadata_only = false`) enforces `completed_steps < total_steps` and all 4
    required checkpoint files, whereas `--preflight-only` (`metadata_only = true`) allows
    completed schedules and skips `check_required_files`. After the peek succeeds,
    `precheck_resume_state` also runs `verify_ema_state_file` whenever `state.ema.is_some()`
    (`train_probe/cli.rs:282-286`), then validates CLI-vs-saved `train_plan` / `batch` / `accum`
    consistency.
  - *Peek order:* Usually, the CLI runs the optimizer-selection peek first
    (`examples/lora_train.rs:505-510`, `examples/dpo_train.rs:545-550`) and trainer support runs
    the Stage-2 train-plan peek second (`examples/lora_train_support/mod.rs:132-146`,
    `examples/dpo_train_support/mod.rs:157-174`). However, whenever a `--resume` run requests
    auto-probing (`train_plan_cli.probe_enabled()`) or combines `--preflight-only` with explicit
    `--checkpoint-layers`, both CLIs run an early `precheck_resume_state` **before** optimizer
    selection (`examples/lora_train.rs:495-504`, `examples/dpo_train.rs:535-544`), which can
    reject a checkpoint or classify a schedule conflict before `optimizer_cli::select` inspects
    the adapter or compares an explicit `--optimizer`; if that early precheck succeeds, trainer
    support runs the Stage-2 train-plan peek again afterward.
  Both peeks validate bound optimizer-tag mismatches and call `verify_cli_checkpoint_id`
  (`checkpoint/identity.rs:136-155`): on a general `checkpoint_id` mismatch, even a
  `metadata_only = true` peek may inspect the EMA sidecar (checking for an orphaned
  `ema_state.safetensors` when `state.ema.is_none()`, or running `verify_ema_state_file` when
  `state.ema.is_some()`) to report `<cmd>: --resume: invalid EMA state in <dir>` first, and on
  `dpo-train` may read the bounded `optimizer_state.safetensors` header via
  `optim_io::header_matches_generation(dir, state)` (`checkpoint/optim_io.rs:25-34`), returning
  `ERR_PREFERENCE_OBJECTIVE_MISMATCH` if it corroborates the saved `checkpoint_id` and
  `optimizer_kind`, or surfacing the bare `checkpoint_id mismatch` error otherwise.
  `lora-train --resume` and `dpo-train --resume` also refuse any checkpoint containing
  `rl_objective` (`ERR_RL_OBJECTIVE_MISMATCH`, `checkpoint/riemannion_schema.rs:238-240` and
  `checkpoint/load.rs:118-132`), and `rl-train --resume` refuses any checkpoint omitting
  `rl_objective` (`dpo/rl/checkpoint.rs:32-34`, `load.rs:118-132`, surfacing canonical
  `PrimeError::{ResumeAdapter, ResumeEnable, ResumeIdentity}` when `config` and `argv_sha256`
  match but `prm` presence or identity differs, and verifying `tokenizer_sha256`
  before `base_model_sha256` pre-mapping via `ResumeExpectations::check_model_digests` at
  `load.rs:41-44`).
  `lora-train --resume` and `load_trainer_checkpoint` refuse any checkpoint containing
  `preference_objective` (`ERR_LORA_PREFERENCE_RESUME`, `train_probe/optimizer_cli.rs:49-51`
  before SFT model inspection, `train_probe/cli.rs:308-310`, and `checkpoint/load.rs:219-221`).
  On `dpo-train --resume` (`DpoTrainer::from_checkpoint_with_objective`,
  `src/dpo/checkpoint.rs:94-127` -> `load_with_objective` -> `load_trainer_checkpoint_inner`,
  `checkpoint/load.rs:80-221`), restore follows a 4-stage precedence: (1) `check_objective(config, objective)`
  (`src/dpo/checkpoint.rs:102,131-144`) returns `ERR_PREFERENCE_OBJECTIVE_MISMATCH` if the caller's
  `DpoConfig` disagrees with the expected `PreferenceObjective`; (2) manifest read, schema, and
  bound optimizer-tag validation (`checkpoint/load.rs:109-116` -> `read_trainer_state_for_load` ->
  `read_trainer_state`, `checkpoint/mod.rs:259-264,283-287`) runs **before** the pinned generation
  checks — EMA schema errors map to `<cmd>: --resume: invalid EMA state in <dir>` (`load.rs:111-112`),
  and `dpo-train` remaps `invalid preference_objective` / `checkpoint_id mismatch` `Error::Format`
  errors via `objective_state_error` (`examples/dpo_train_support/mod.rs:384-386`,
  `objective_args.rs:63-74`) to `ERR_PREFERENCE_OBJECTIVE_MISMATCH`; (3) `rl_objective` isolation
  (`load.rs:118-132`), NB-LoRA checks
  (`load.rs:133-141`), and pinned pre-mapping generation checks (`checkpoint/load.rs:146-173`, pinned
  by `dpo-train` via `expected_checkpoint_id` and `expected_ema` at
  `examples/dpo_train_support/mod.rs:382-383`) run before `preference_objective` / `rl_objective`
  `checkpoint_id` verification (`load.rs:174-176`), completion (`load.rs:177`), explicit EMA flag
  checks (`load.rs:180-213`), and manifest objective equality (`load.rs:215-221`), so a valid
  replacement manifest with a changed objective and a **recomputed** `checkpoint_id` hits stage (3)
  first — reporting `<cmd>: --resume: invalid EMA state in <dir>` when EMA is involved or
  `Error::Format` `checkpoint_id changed between precheck and restore` otherwise (outside
  `objective_state_error`); (4) `preference_objective` `checkpoint_id` verification
  (`load.rs:174-176`) and manifest objective equality (`load.rs:215-221`) when reached fail closed
  (`objective_state_error` / `ERR_PREFERENCE_OBJECTIVE_MISMATCH`).
  Save validates that `meta.train_plan` (when `Some`) matches
  `model.(checkpoint_every, checkpoint_mask)` and `L == num_layers` before touching `--out`.
  Resume validates `L == num_layers`, architecture eligibility, deterministic mask ordering for
  explicit `--checkpoint-layers N`, DPO frozen `lm_head`, and `routed::check_training_mode`
  before mutating `model`, then installs `(checkpoint_every, checkpoint_mask)` atomically
  alongside `adapter.install_into(model)`. For `--preflight-only --resume` in both trainers, the
  metadata-only manifest peek (`peek_trainer_state_for_cli(..., allow_completed = true, metadata_only = true)`)
  reads bounded `trainer_state.json` (allowing completed schedules) without mapping weights,
  opening `dpo_ref_meta.json`, or requiring `optimizer_state.safetensors` on a valid manifest
  (while still allowing the conditional EMA/optimizer-header classification reads in
  `verify_cli_checkpoint_id` on a `checkpoint_id` mismatch); end-to-end preflight admission additionally verifies
  `ema_state.safetensors` when `state.ema.is_some()` (`train_probe/cli.rs:282-286`) and, for
  Riemannion, requires bounded `adapter_config.json` and the `adapter_model.safetensors` header
  (`train_probe/optimizer_cli.rs:66-83`, `lora/riemannion_elig.rs:154-168`), before feeding the
  saved schedule plus bounded model headers (`MAX_TRAIN_HEADER_LAYERS = 4096`) into mask-aware
  Phase B memory accounting (failing closed with `Error::Unsupported` if activation geometry is
  unavailable rather than billing zero bytes). `save_dpo_ref_meta_atomic` uses checked atomic
  staging (`create_new | O_NOFOLLOW`, `(dev, ino)` verification, file + parent-dir `sync_all()`),
  and `load_dpo_ref_meta` reads `dpo_ref_meta.json` under the `MAX_JSON_BYTES` (`16 MiB`) cap.
- **`--init-adapter DIR` & PEFT-only output reuse:** `--init-adapter DIR` loads adapter weights
  only via `LoraAdapter::load_into`, initializes the selected optimizer fresh
  (`examples/lora_train_support/mod.rs:478-482`, `examples/dpo_train_support/mod.rs:429-432` —
  fresh `AdamW` with `t = 0`, `m = v = 0` for `--optimizer adamw`, or fresh `Riemannion` with
  `steps = 0` and zero tangent momentum `m = 0` at `optim/riemannion.rs:107-116` for
  `--optimizer riemannion`, plus `dropout_step = 0`, `next = 0`), and ignores trainer sidecars.
  When trainer-state saving is disabled on either
  `lora-train` or `dpo-train` (fresh or `--init-adapter`), PEFT-only output reuse unlinks stale
  trainer/EMA sidecars and ownership-verified `<out>/ema/` exports from `--out`, refusing symlinks
  and non-regular files while preserving unowned `<out>/ema/` directories verbatim.
- **Cooperative step-boundary yield (`--yield-on-file PATH`, `--min-hold-secs N`, `exit 75`):**
  - `YieldConfig::validate_cli` fails closed pre-load (`exit 2`) if `--min-hold-secs` is passed
    without `--yield-on-file`.
  - `YieldController::poll_step_boundary` polls `PATH` (existing regular file or non-empty
    directory) strictly at completed optimizer step boundaries (`completed_steps < end_step`,
    `elapsed >= min_hold_secs`, default `300 s`, `0` for tests) via `&mut dyn FnMut(usize) -> bool`.
  - On trigger, `lora-train` and `dpo-train` flush the full 4-file atomic checkpoint (plus
    `dpo_ref_meta.json` on DPO; auto-implies `--save-trainer-state`), log
    `[yield] step={s}/{total} yielded cleanly on {path}`, and exit with status `75` (`EX_TEMPFAIL`).
    Resuming across arbitrary yields (`0->4->8->12`, including `--loop-aux-exit-weight > 0` and
    DPO auto ref-cache with `0` recomputed ref forwards) is `0-ULP` bit-identical to an
    uninterrupted run. `full-train` flushes its HF safetensors checkpoint and exits `75`.
  - For `dpo-train --resume` with `pi_ref = "init_adapter"` (`dpo_ref_meta.json`), `--no-ref-cache`,
    `--rewrite-ref-logprobs`, corrupt/unknown `dpo_ref_meta.json`, and cache misses all fail closed
    (`exit 2`, never recomputing `AttachedInitAdapter` from mid-training step-`k` weights).
  - For `lora-train --resume` with `--loop-depth-eval-jsonl`, `LoopDepthGuard` persists exact
    `f32::to_bits()` baseline NLLs (`"ref_nlls_bits"` alongside `"ref_nlls"`) atomically in
    `<out>/loop_depth_ref.json` (only after step-0 passes, never overwriting on a rejected step-0
    rerun) and stages a snapshot-local `loop_depth_ref.json` inside each guarded periodic snapshot
    (as well as additively in `loop_depth_history.jsonl`). On `--resume` without `--loop-depth-ref`,
    it prefers snapshot-local `<resume>/loop_depth_ref.json` FIRST before legacy fallbacks across
    `--out`, `<resume>/loop_depth_history.jsonl`, and `<root>` when `--resume` is
    `<root>/checkpoints/step-DDDDDD` (preferring `"ref_nlls_bits"` with legacy `"ref_nlls"` fallback).
    If `start_step > 0` and no baseline is found, it fails closed (`exit 2`, instructing the caller
    to pass `--loop-depth-ref <k1,k2,...>`) rather than silently rebasing at the first post-resume probe.
- **In-process periodic checkpointing (`--save-every N`, `--keep-last-checkpoints K`):**
  - Pre-load fail-closed `exit 2` validation in both `lora-train` and `dpo-train`:
    `--save-every 0` (`invalid argument: --save-every must be >= 1`), `--keep-last-checkpoints 0`
    (`invalid argument: --keep-last-checkpoints must be >= 1`), `--keep-last-checkpoints K`
    without `--save-every` (`invalid argument: --keep-last-checkpoints requires --save-every`),
    and read-only `PeriodicCheckpointConfig::validate_destination_preload(&out)` (when periodic
    is enabled and not `--preflight-only`, lexically normalizing trailing `/` and `/.` before
    verifying non-symlink & expected dir/file type for any already-existing `<out>`,
    `<out>/checkpoints`, and `<out>/checkpoints/latest.json` before loading weights; save-time
    directory checks apply the same lexical normalization). Auto-implies `--save-trainer-state`
    (`save_trainer_state |= save_every.is_some()`).
  - Periodic snapshots fire strictly at completed optimizer step boundaries when
    `completed_steps % N == 0 && completed_steps < end_step` and neither `LoopDepthGuard` nor
    `YieldController` already saved/yielded at `completed_steps` (zero double-saves, zero base
    model reloads).
  - Crash-safe directory staging (`lora/checkpoint/periodic.rs`): stages all 4 files (plus
    `dpo_ref_meta.json` on DPO when ref caching is active, or `loop_depth_ref.json` on `lora-train`
    when `LoopDepthGuard` is active) inside
    `<out>/checkpoints/.tmp-step-{completed_steps:06}-{pid}-{seq}/`, `sync_all()`s every file and
    the staged directory, verifies `(dev, ino)` & no-symlink safety, atomically renames into
    `<out>/checkpoints/step-{completed_steps:06}/` (moving any pre-existing same-step dir to
    `.old-step-...` first, syncing `<out>/checkpoints/`, verifying `(dev, ino)` before removing
    `.old-...`, and syncing `<out>` once when `checkpoints/` is newly created), atomically updates
    `<out>/checkpoints/latest.json` via `crate::json` (`format = "rustymetal.lora-checkpoint-latest"`,
    `version = 1`, exact 6 sorted keys `completed_steps`, `format`, `path`, `save_reason`,
    `total_steps`, `version`; strict RFC 8259 validation with `completed_steps <= total_steps`,
    non-empty `path`, and valid `SaveReason`; `path = "checkpoints/step-{completed_steps:06}"` and
    `save_reason = "periodic_step"`), and ONLY THEN prunes canonical `step-DDDDDD`
    directories beyond `--keep-last-checkpoints K` (refusing symlinks fail-closed).
  - **Retention / non-monotonic rerun rule:** `prune_old_checkpoints` always protects the newly
    committed `protected_step` so `latest.json` remains valid and prunes lowest canonical step
    numbers first (e.g. if `<out>/checkpoints/` already holds `{step-000004, step-000006}` and a
    rerun commits `step-000002` with `K = 2`, step `2` is protected, step `4` is pruned, and
    `{step-000002, step-000006}` remain). Exit/yield/completion saves — and `LoopDepthGuard`
    `<out>/` saves on `lora-train` — write cleanly to `<out>/` and atomically update
    `<out>/checkpoints/latest.json` (`path = "."`) when `--save-every` is active.
  - **Multi-hop anchored DPO forks:** Whenever `save_trainer_state` is true, `dpo-train` loads a
    validated `RefPolicyMode::AttachedInitAdapter` reference cache from a path different from
    `<out>`'s canonical auto-cache (`cache_path != out_auto_cache`, via inherited auto-cache or
    explicit `--cache-ref-logprobs`), AND no entry already exists at `<out>`'s canonical auto-cache
    path (`out_auto_cache.symlink_metadata().is_err()`), it validates lexically normalized `<out>`
    (refusing symlinks/non-directories with `exit 2`) and atomically copies that validated cache
    once to `<out>/ref_nlls_<data>_<ref>.safetensors` (zero recompute) before publishing any
    periodic or root checkpoint. Second-generation forks (`A -> B -> C`) therefore remain
    self-contained whenever `<out>`'s auto-cache was absent or already valid; an existing entry at
    `<out>`'s auto-cache path is never overwritten when loading an explicit `--cache-ref-logprobs`.
  - Resuming independently from any periodic snapshot `step-DDDDDD` to `total_steps` is `0-ULP`
    bit-identical (`to_bits()`) to an uninterrupted run on final loss, `adapter_model.safetensors`,
    `optimizer_state.safetensors`, `lr`, and `next_example_idx`.
- **Zero-extra-`eval` telemetry & scoped streaming kernel tracing (`--telemetry-jsonl`,
  `--trace-kernels`, `--trace-kernels-steps`, `src/lora/telemetry/`):**
  - Enabling `--telemetry-jsonl PATH` (`rmx-train-telemetry-v1`, `schema: 1`, `O_NOFOLLOW` +
    `fstat().is_file()` append) and/or `--trace-kernels PATH` (`rmx-train-kernel-trace-v1`,
    `schema: 1`, Metal GPU on macOS only, `create_new(true)` + `O_NOFOLLOW` + `sync_all()` on
    `finish()` + immediate `(dev, ino)` `still_ours()` cleanup on unfinalized `Drop`) adds
    **zero extra trainer `eval` calls** and preserves **0-ULP** training-math invariance (`loss`,
    `grad_norm`, adapter parameters, and AdamW moments) across fused `accum == 1` (`null`
    per-micro-batch timings) and accumulated `accum > 1` steps. `--telemetry-jsonl` alone preserves
    exact dispatch and command-buffer counts; scoped Metal profiling (`--trace-kernels`) arms
    `alloc::set_kernel_trace(true)` and `alloc::set_kernel_profile(true)`
    (`src/lora/telemetry/trace.rs:118-124`), which flushes after each GPU node and fused region
    (`src/eval.rs:384-391,609-614`), submitting and waiting on separate Metal command buffers within
    those existing `eval` calls (`src/eval/profile.rs:27-28`, `src/eval.rs:695-714`).
  - `KernelTraceGuard` saves the prior `(kernel_profile_active(), kernel_trace_active())` flags and
    arms both strictly around selected real 1-based global optimizer updates (`N` or `N..=M` in
    `(start_step + 1)..=end_step`, excluding DPO step-0 parity checks, loop-depth probes, disk
    I/O, telemetry writes, and post-step logging; optional LoRA `--trace-peak-mem` phase logging
    may still run while the guard is armed). On normal completion, `KernelTraceGuard::finish()`
    drains `kernel_profile()` + `kernel_trace()` **before** restoring the saved flags via
    `restore(flags)` (because `set_kernel_trace` clears `PROFILE_TRACE`,
    `src/lora/telemetry/trace.rs:126-165`, `src/alloc/diag.rs:53-56`). On error, early exit, or
    panic unwind before `finish()`, `Drop` cancels any active attribution window, drains
    `kernel_profile()`, and restores the saved flags (`src/lora/telemetry/trace.rs:168-182`).
  - On `lora-train` Metal GPU steps (`examples/lora_train_support/train_loop.rs:103-110,152-157`),
    `KernelTraceGuard::enter_attributed(opt_step)` acquires an exclusive `TrainAttributionWindow`
    (`src/eval/profile/train_attribution/window.rs:56-66`) before arming flags. Window entry fails
    with `"eval work already open or in flight"` if another window is active or eval work is
    outstanding, or with `"trace window identity exhausted"` if the monotonic step counter would
    overflow (`src/eval/profile/train_attribution/window.rs:208-216`); either refusal leaves
    evaluator flags untouched (`is_armed() == false`) and lets the selected step continue with
    tracing unarmed, recording the actual refusal reason in `stage0_attribution` and printing the
    `incomplete` diagnostic to stderr (`src/eval/profile/train_attribution/window.rs:56-66,102-104`,
    `src/lora/telemetry/trace.rs:103-115,135-151`). When armed, it attaches diagnostic-only
    thread-local producer provenance (`src/array/train_trace.rs`, zero graph-handle, fusion, or
    scheduling impact) and emits the `stage0_attribution` field
    (`src/lora/telemetry/trace.rs:76-83`; serialized report at
    `src/lora/telemetry/attribution.rs:69-181`), reconciling each submitted command buffer's producer
    members, dispatch count, and integer GPU nanoseconds against full-step
    `COMMAND_BUFFERS`/`DISPATCHES`/`GPU_NANOS` deltas
    (`|measured_ns - ledger_ns| <= measured_buffers`,
    `src/eval/profile/train_attribution.rs:198-269`) across `forward`, `replay`, `backward`,
    `optimizer`, `mixed`, and `unknown` phase categories
    (`src/eval/profile/train_attribution.rs:236-257,312-318`). Candidate scoring for `3A Exact`,
    `3A Fast`, and `3B Fast` evaluates the inclusive 20% cutoff (`ns * 5 >= measured_ns`) on
    conservative lower/upper bounds (`low = credited.saturating_sub(uncertainty)`,
    `high = credited.saturating_add(possible_extra).saturating_add(uncertainty)`), where unresolved
    eligible time (mixed-signature buffers, `Role::Unknown` members, or `AmbiguousHeadTailJoin`)
    widens `possible_extra` on upper bounds and any nonzero ledger remainder adds `1 ns` per
    measured buffer of uncertainty (`uncertainty = if remainder == 0 { 0 } else { measured_buffers }`):
    a winner must qualify at its lower bound and outrank every other candidate's upper bound (using
    candidate-order tie-breaking only when fully resolved, i.e.,
    `mixed_ns == 0 && unknown_ns == 0 && possible_extra == [0; 3] && remainder == 0`), ambiguity
    that can change eligibility or rank yields `incomplete`, and no qualifying upper bound yields
    `no_winner` (`src/eval/profile/train_attribution.rs:219-234,264-308`). Foreign overlap,
    missing/failed timing, or counter mismatch also yields `incomplete`, and `lora-train` prints
    `TrainAttributionReport::diagnostic()` to stderr on `incomplete` or `no_winner`. (`dpo-train`
    uses `KernelTraceGuard::enter` and omits `stage0_attribution`.)
  - On cooperative yield (`--yield-on-file`, `exit 75`), both `lora-train` and `dpo-train` run
    `TrainingTelemetrySession::finish` (closing+`sync_all()`ing any kernel trace and emitting+flushing
    `run_end`) strictly after the yield checkpoint save and strictly before `exit 75`.
  - Pre-load `exit 2` validation rejects `--preflight-only` combinations, non-macOS/`--cpu`
    `--trace-kernels`, space-form values starting with `-`, trailing directory separators (`/` or
    `/.`), out-of-window `--trace-kernels-steps` (via bounded `peek_trainer_step_window`
    `<= 16 MiB` on `--resume`, `checkpoint/mod.rs:253-257`, validated before optimizer selection so
    telemetry refusals precede checkpoint binding errors), identical/aliased diagnostic paths, and overlaps with reserved
    training inputs/outputs/yield sentinels using bounded loader-compatible discovery (`64 MiB` HF
    index / GGUF header, `4096` dir entries, `256` periodic checkpoint dirs, `1024` split GGUF
    shards, plus canonical-step `periodic_parent_root` fallbacks), failing closed whenever any
    budget or GGUF header/`read_dir` read fails and an existing destination cannot be proven
    disjoint.

## 4. Test Obligations

- `crates/rustymetal/tests/lora_resume/` (T1–T14):
  - T1: `1x6 == 3x2` (`DIR == --out`, GPU & CPU, `checkpoint_every in {0, 1}`) across LoRA, DoRA
    (`loraplus = 8`), IA³, `modules_to_save`, `rslora`, `--peft-experts`, and non-restarting cursor
    wrap (`len = 7, 3x3 = 9` across epoch boundary).
  - T2: `inkling2_loop` (`num_passes = 3`) exact `1/3` `lr_mults` bit assertion + split == contiguous
    with `dropout > 0`.
  - T3: `save -> load -> save` byte-identical `optimizer_state.safetensors` + zero-leak
    (`live_bytes == owned_bytes == mapped_view_bytes == 0`) + peak owned `<= 1.05x`.
  - T4: quantised MLX 4-bit and GGUF `Q8_0` base split == contiguous (including DoRA).
  - T5: 7 non-equivalent mutants (`seed = 0`, `t = 0`, local schedule, `next = 0`, zero `m`/`v`,
    dropped `lr_mults`/`wd_mults`, reordered `accum`) + full tamper/security/fail-closed matrix.
  - T6 (`wsp_patch.rs`): patched `1x4 == 2x2` 0-ULP parity (`edits.json` and `session.json`,
    reformatted JSON at another path, byte-identical `save -> load -> save`), full `wsp_patch_digest`
    refusal & provenance matrix (patched->unpatched, unpatched->patched, patch-A->patch-B incl.
    `collinearity_floor` difference, legacy v1 missing-key pristine vs patched, `(true, None)`
    failed rollback & stacked session/replay on save and resume), tamper tests (delete key, set
    `null`, inject hex, substitute hex -> `checkpoint_id mismatch`), and malformed JSON values.
  - T7 (`yield_and_loop_guards.rs`): cooperative step-boundary yield (`--yield-on-file`,
    `--min-hold-secs`, `exit 75`) 0-ULP resume parity across `lora-train` (including
    `--loop-aux-exit-weight > 0`) and `dpo-train` (with auto ref-cache, `dpo_ref_meta.json`, and
    fail-closed `pi_ref = "init_adapter"` resume guards), clean HF-checkpoint yield (`exit 75` +
    `config.json`) on `full-train`, plus `LoopDepthGuard` step-0 baseline reload from
    `loop_depth_history.jsonl`.
  - T8 (`periodic.rs` & `periodic_forks.rs`): `0-ULP` (`to_bits()`) fork-equivalence (`0 -> 6`
    with `--save-every 2` producing `step-000002`, `step-000004`, and final `<out>`; independent
    resumes from `step-000002 -> 6` and `step-000004 -> 6` for both in-process and CLI
    `lora-train` and `dpo-train` incl. direct DPO loss/LR `to_bits()`, `next_example_idx`,
    `dpo_ref_meta.json`, and 2-hop anchored DPO `A -> B -> C` zero-recompute cache persistence),
    non-coincident `LoopDepthGuard` cadence + 2-hop `loop_depth_ref.json` exact `ref_nlls_bits`
    preservation + abort parity + missing-baseline fail-closed `exit 2`, crash-safety
    (pre-existing `step-000002` preserved intact when sibling `.tmp-*` fails), `--keep-last-checkpoints`
    pruning (incl. non-monotonic `{4, 6}` + commit `2`, `K=2` -> `{2, 6}`) + symlink refusal,
    no-double-save with `yield_ctl` / `depth_guard`, live `checkpoint_id` invariance across
    `SaveReason`s + legacy full resume-validator load, `latest.json`/filename hardening, and CLI
    pre-load `exit 2` validation (`cli_suite::lora_resume::cli_matrix_periodic_checkpoint_preload_refusals`).
  - T9 (`telemetry_trace.rs`, plus `tests/alloc_counters/train_telemetry_trace.rs`,
    `tests/alloc_counters/train_s4_attribution.rs`, and `tests/cli_suite/cli_matrix/train_s2.rs`):
    JSONL-only zero-extra-`eval` dispatch and command-buffer count parity alongside `0-ULP`
    bit-parity (`tests/alloc_counters/train_telemetry_trace.rs:143-153,270-276`), separate traced
    `KernelTraceGuard` `0-ULP` bit-parity and flag-restoration checks
    (`tests/alloc_counters/train_telemetry_trace.rs:155-170,278-291`), Stage 0 exclusive-window
    lifecycle, producer provenance, and reconciled `stage0_attribution` ledger checks
    (`tests/alloc_counters/train_s4_attribution.rs`), RAII `KernelTraceGuard` normal-`finish` vs
    `Drop`-discard and `(dev, ino)` `KernelTraceFile` cleanup, pre-yield `run_end` + trace
    finalization before `exit 75`, and pre-load fail-closed CLI / bounded discovery overlap matrix.
  - T10 (`train_plan.rs`): `SavedTrainPlan` v1 identity (`train_plan` strip/inject/flip ->
    `checkpoint_id mismatch` before opening `optimizer_state.safetensors`), byte-identical legacy
    `None` `save -> load -> save`, `0-ULP` `--autotune` vs static plan parity, and T1 periodic /
    yield `exit 75` fork-resume with persisted selective masks across both trainers.
  - T11 (`ema.rs`, `ema_security.rs`, `ema_yield_cli.rs`): In-RAM FP32 Tail-EMA `0-ULP` live
    invariance (EMA-ON vs EMA-OFF), production `EmaState::prepare_update` bit-exact edge oracle on
    CPU + GPU (FMA-distinguishing values, `-0.0` and finite subnormal seed/DAZ/FTZ preservation +
    `ema_state.safetensors` round-trip, pre-start `updates == 0` / no `<dir>/ema/`), `0-ULP`
    fork-resume of `<dir>/ema/` across T1 periodic, real CLI `exit 75` cooperative yield, and final
    saves for both `lora-train` and `dpo-train`, `--init-adapter <ckpt>/ema` loading, live-only
    `--save-merged`, logical `4 * n` payload and page-rounded physical allocator `live_bytes` delta
    (literal `4 * n` on page-multiple shapes, zero mmap shadow bytes), unowned `<out>/ema/`
    preservation & collision refusal, pre-commit child/retirement pre-validation, two-generation
    resume pinning, PEFT-only output reuse cleanup, tamper/security refusal matrix, byte-identical
    EMA-off legacy round-trip, and atomic failed-step rollback.
  - T12 (`sac.rs`, `sac_profile.rs`, `sac_split_gguf.rs`, `cli_matrix::train_p2_4c_sac_contract`): `0-ULP` Exact parity
    with `dropout > 0` across dense BF16/F32, biased, MLX-quantized, GGUF, LoRA/DoRA/IA³, `1×` base
    forward GEMM per traced side via `alloc::kernel_profile()` + trace reconciliation, post-step
    `live_bytes == m_static`, `SavedTrainPlan::Sac` fork-resume & tamper refusal before optimizer
    load, split-GGUF detached-vs-loaded `TrainingMemorySpec` parity and wired-budget boundary checks,
    DPO sequential & `AttachedRefGuard`/`DetachedRefGuard` ref isolation, and pre-mapping
    `exit 2` CLI contract.
  - T13 (`nb_lora/{mod,admission,oracle,parity,persistence}.rs`, `cli_matrix/nb_lora.rs`,
    `cli_matrix/nb_lora/projection_headers.rs`): NB-LoRA `0-ULP` parity pairs — live adapter vs
    folded-PEFT logits and direct merge vs folded-PEFT merge weights and logits
    (`nb_lora/mod.rs:134-167`), CPU `Interval(1)`/`Mask`/`Sac` replay and CPU/GPU `Interval(1)`
    split-resume vs uninterrupted `Interval(0)` baseline (`nb_lora/parity.rs:78-108,130-158`), and
    weight-fold forward + basis pullback (`dA_nb = dA_eff @ N_s`) at `0-ULP` plus nontrivial
    finite-difference directional-derivative slope (`nb_lora/oracle.rs:93-130`); Pin-6 `f64`
    Householder complement oracle & leakage bound, `nb_lora_state.safetensors` tamper/refusal
    matrix, pre-mapping header & in-place `--save-merged` / bank-output alias checks, and DPO
    NB-LoRA resume refusal.
  - T14 (`riemannion.rs`, `riemannion_probe.rs`, `tests/train_suite/riemannion_exact_killer.rs`,
    `cli_matrix/train_p2_4b_optimizer.rs`): under a fixed schedule, CPU and Metal optimizer
    primitives (tangent projections, clipped gradients, momentum, Newton–Schulz cores, orthogonal
    direction, factor updates, and transported momentum) against the same scalar oracle at `0 ULP`
    (`tests/train_suite/riemannion_exact_killer.rs:217-297`), and same-device
    uninterrupted-vs-resumed SFT/DPO at `0 ULP` on each backend
    (`tests/lora_resume/riemannion.rs:116-118,158-190,231-248`), plus v1 `riemannion` manifest &
    `optimizer_kind` tag-binding/codec checks, pre-mapping eligibility (incl. MiniCPM5 folded
    query gates, telemetry and preference-resume precedence), Phase B / Mode-A auto-probe reserve
    & cache-hit revalidation, and failed-step rollback.
- `crates/rustymetal/tests/train_suite/checkpoint_and_optim_boundaries/preference_objective.rs` &
  `crates/rustymetal/tests/cli_suite/cli_matrix/train_p2.rs`: `preference_objective` v1 schema,
  `checkpoint_id` binding (including combined Tail-EMA + `preference_objective` single-record
  removal and orphaned/invalid EMA sidecar precedence in every CLI preflight mode), `lora-train`
  `ERR_LORA_PREFERENCE_RESUME` refusal, and `dpo-train` APO-Down / token-weighted CLI preflight &
  resume matrix.
- `crates/rustymetal/tests/cli_suite/` (`lora_resume.rs`, `cli_matrix/train_p2_4a_ema.rs`): pre-load
  CLI flag refusals (including all 7 pinned `exit 2` EMA diagnostics, bidirectional `--save-merged`
  overlap over retained periodic EMA layouts, Phase B `+4*n` + disjoint scratch billing, and T3
  EMA profile-key separation) + end-to-end `lora-train` `2x2` vs `1x4` CLI parity, `--wsp-patch`
  split/resume/refusal/warm-start lifecycle, and sidecar lifecycle.
- `crates/rustymetal/tests/train_suite/gspo.rs`, `crates/rustymetal/src/dpo/rl/trainer/prime_tests.rs`,
  `crates/rustymetal/tests/prime_prefill/main.rs`, &
  `crates/rustymetal/tests/cli_suite/cli_matrix/rl_train.rs` (`rl_train/{flags,reward_limits,prime}.rs`): `rl_objective`
  and `rl_objective.prm` v1 codec and `checkpoint_id` binding, whole-cohort resume parity (including
  relocated PRIME adapter matching and canonical refusal paths) and cross-trainer isolation,
  reward-argv / prompt-ID digest checks, frozen post-span PRIME cohort rewards and non-finite rollback,
  `0-ULP` sequential/triplet Exact parity, reward daemon boundary limits (`1024` spans, `64` keys / `128 B` key caps), and concrete input + symlink-hop output-alias guards.
- `crates/capi/tests/abi/sampling_lora.rs` (T8): C11 `rx_model_lora_load == RX_OK` on an
  adapter directory containing `optimizer_state.safetensors` and `trainer_state.json`.

## NB-LoRA null-basis reparameterization

For each selected residual-input trunk projection, the frozen F32 basis is
`N_s[D,k]` and the trainable parameters are `A_nb[r,k]` and `B[fout,r]`.
The initial A bound is `(1.0 / (k as f64).sqrt()) as f32` and B starts at +0.
Exact forward first computes `a_eff = a.try_matmul(&ns.try_t()?)?`, then
`h = x_in.try_matmul(&a_eff.try_t()?)?` and `u = h.try_matmul(&nb.try_t()?)?`.
`x_in` retains the existing input dropout and `nb` is the existing negated B.
The basis is an inactive operand in the fold VJP. The gradient is
`dA_nb = dA_eff @ N_s`, with no basis gradient or optimizer state.
Replay shares the same basis storage. PEFT export and weight merge use the
same fold, so live and folded PEFT agree at 0 ULP. CPU/GPU, checkpoint
interval 0/1, uninterrupted/split resume, and direct/PEFT merged weights
also agree bit for bit in Exact mode.

On SAC-supported models, op-level SAC replays the same fold and VJP at
0 ULP. Admission bills the largest per-layer fold tape, as for interval 1,
plus the largest single fold cotangent. Resume inherits `SavedTrainPlan::Sac`
from the same v1 training plan field.

Complement mode derives `D-p` columns from an orthonormal protected input
`U[D,p]` with `1 <= p < D`. Pin-6 F64 Householder QR factors U with
separate operations and the reference `sqrt_f64`. Reject nonfinite values and
`abs(R[j,j]) <= 1e-12`. Apply reflectors in reverse order to the
packed coordinate columns `e_p, ..., e_(D-1)`, starting at packed column
zero, and round once to F32, nearest even. Require finite results,
`||U^T N_s||_F <= ortho_tol(max(k,p))`, and
column norms within `max(1e-5, 4*sqrt(D)*f32::EPSILON)`. The full host
orthonormality check also runs for `k <= 512`. Direct mode validates all
supplied columns with the host check and accepts `1 <= k <= D`.
Here `ortho_tol(k) = max(1e-5, 4*k*f32::EPSILON)`. With dropout off and a
finite Exact fold, leakage is bounded by
`||A_nb||_F * (ortho_tol(max(k,p)) + 4*D*f32::EPSILON) + 4*k*sqrt(r*D)*f32::MIN_POSITIVE`.
The additive term accounts for underflow in the Exact flush-to-zero fold.

The basis SHA-256 hashes the bytes `rustymetal.nb-lora-basis.v1\0`, the
little-endian u64 slot count, and each slot in ascending physical layer and
module index order. Each slot contributes four little-endian u64 values
(layer, module index, input width, basis width), then the row-major basis
bits as little-endian u32 values.

An NB checkpoint adds `nb_lora_state.safetensors` and an optional v1
`nb_lora` manifest member containing `basis_sha256` and `state_sha256`.
Only the length-prefixed tag `nb_lora_basis_sha256` and basis digest bytes
are appended to the checkpoint identity after the optional `ema`,
`preference_objective`, and `rl_objective` bindings (`src/lora/checkpoint/identity.rs:107-122`). Omission
preserves the legacy manifest and identity bytes. The state digest verifies
the entire sidecar, whose five metadata keys are `format`
(`rustymetal.nb-lora-state`), `version` (`1`), `checkpoint_id`,
`basis_sha256` and `tensor_count`. It contains exact F32 A masters, including
signed zero, under `nb.<canonical A parameter name>`. The sidecar is
published before the manifest. Resume verifies its hash and compares every
refolded A bit against the detached PEFT tensor before installation.
Metadata-only preflight verifies the saved binding and sidecar without
deriving a complement. Training resume checks the effective basis identity
before weight mapping, including with `--skip-preflight`.

An NB-LoRA manifest cannot contain `ema`, `preference_objective`, `rl_objective`, or `riemannion` in Slice 1.

## Riemannion optimizer state

Both adapter trainers can save the single tangent state described in the
[Riemannion contract](FP_CONTRACT_RIEMANNION.md). Its v1 manifest sets
`optimizer_kind` to `riemannion`, carries a null `adamw`, and adds a
`riemannion` object. The object binds `math_version`, `beta_bits`,
`weight_decay_bits`, `ns_steps`, nullable `grad_clip_bits`, and the
ordered `lr_mults_bits` and `wd_mults_bits` arrays. The sidecar has the sixth metadata entry
`optimizer_kind="riemannion"` and contains one F32 `m.<canon_name>`
tensor per canonical factor. Its length is `data_start + 4 * sum(numel)`.
The reader preserves finite signed zeros on the owned, bounded path.

The binding order is the fixed v1 prefix (including AdamW when present),
then EMA, `preference_objective`, `rl_objective`, `nb_lora_basis_sha256`, and Riemannion.
Absent optional records contribute zero bytes.

Legacy manifests with no optimizer tag still resolve to AdamW. Both
AdamW encodings retain their existing checkpoint ID framing. Direct
`TrainerState::from_json` (`checkpoint/schema/codec.rs:158-162`) rejects any
`optimizer_kind` / payload mismatch as a schema error, whereas checkpoint
readers (`peek_trainer_state_for_cli` and `read_trainer_state`) classify a
known tag that disagrees with a payload bound by the saved ID as a
`checkpoint_id` mismatch before opening sidecars. Unknown tags, a dual payload,
a missing payload, and malformed optimizer objects report schema errors.
Checkpoint binding precedes CLI optimizer mismatch, optimizer sidecar loading,
and adapter installation.
