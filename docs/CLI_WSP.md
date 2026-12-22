# Weight-Space Patching (`rustymetal wsp` & `crates/capi` `WeightEditSession`)

Forward-only weight-space localization and transactional surgical column/scalar editing (`docs/FP_CONTRACT_WSP.md`) with zero gradients, zero full-tensor copies, and bit-identical LIFO rollback.

## 1. CLI `rustymetal wsp auto-deloop`

```bash
rustymetal wsp auto-deloop \
  --model <dense-safetensors-dir> \
  --prompts <prompts.txt> \
  --budget <10|25|50> \
  [--top-cols 64] [--max-kl 0.08] [--edit-kind project|scale] \
  [--target dense|attention|moe|auto] [--layer-chunk 2] \
  [--corpus <corpus.txt>] [--max-new-tokens 128] [--seed 0] [--out <dir>] \
  [--save-checkpoint <dir>] [--copy-shards] [--cpu]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <dir>` | required | Dense `F32`/`F16`/`BF16` safetensors directory (supports Dense, `FeedForward::Moe`, Gemma 4 Dense + Parallel MoE); refuses `.gguf`, quantised weights, attached LoRA, and unsupported archs. Gemma 4 PLE / shared-KV models (`E4B` / `E2B`) are refused by `wsp` in this build (`Error::Unsupported`, deferred to Slice 2; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §5 R15). |
| `--prompts <file>` | required | One prompt per non-empty line; empty file refused pre-load. |
| `--budget <10\|25\|50>` | required | Hard forward-pass budget (`10`, `25`, or `50` only); any other value refused pre-load (`exit(2)`). |
| `--top-cols <n>` | `64` | Top strictly-positive (`score > 0.0`) differential columns per candidate (`>= 1`). |
| `--max-kl <f>` | `0.08` | T0 `f64` KL guard ceiling `KL(base \|\| edited) <= max_kl` (finite `>= 0.0`). |
| `--edit-kind <k>` | `project` | `project` (alpha sweep `[0.7, 1.0, 1.3, 1.6, 2.0]` on Gemma 4, `[1.0, 2.0, 4.0, 6.0]` on pre-norm) or `scale`. |
| `--target <t>` | `auto` | `dense`, `attention`, `moe` (refused on dense-only models), or `auto`. |
| `--layer-chunk <n>` | `2` | Layers tapped per probe pass (`1..=num_layers`) for 96 GB residency discipline. |
| `--corpus <file>` | none | Optional text corpus for T0 PPL guard (`rel_change <= 0.01`); reported `"skipped"` when absent. |
| `--max-new-tokens <n>` | `128` | Greedy rollout length per prompt (`>= 1`). |
| `--cpu` | off | Run on the CPU reference stream instead of the Metal GPU. |
| `--seed <u64>` / `--out <dir>` | `0` / `.` | Deterministic seed echo; writes `<out>/edits.json` (`schema_version: 2`; no weight tensors). |
| `--save-checkpoint <dir>` | none | After the run, export a patched safetensors checkpoint directory from the accepted edits (`save_patched_safetensors`, `<= 32 MiB` streaming writer scratch buffers plus resident pages of the patched tensors). Preflight refuses in-place/aliasing `out_dir` before the run. |
| `--copy-shards` | off | Stream-copy untouched shards into `--save-checkpoint` instead of symlinking them. |

`edits.json` is `schema_version: 2`: an ordered `ops[]` log (each entry carries `op_kind`,
`target_kind`, the target coordinates and exact IEEE-754 `u32` bit fields — `dir_f32_bits`,
`u_f32_bits`, `v_f32_bits`, `alpha_bits`, `scale_bits`) so a checkpoint can be reproduced bit-exactly
by `rustymetal wsp apply-edits`. `schema_version: 1` has no ordered ops log and is refused on replay
(`"edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"`).

## 2. CLI `rustymetal wsp edit`

General non-loop contrastive-span editing: mine labeled token-ID spans → optional protected FFN
direction seed → chunked probes → MGS basis projection → T0 `f64` differential locate →
transactional `WeightEditSession` sweep under T0 guards → `edits.json` (`schema_version: 2`) and
optional streaming `--save-checkpoint`:

```bash
rustymetal wsp edit --model <dense-safetensors-dir> --contrastive-spans <spans.jsonl> \
  [--protect-spans <spans.jsonl>] [--budget <10|25|50>] [--top-cols 64] [--max-kl 0.08] \
  [--edit-kind project|scale] [--target dense|attention|moe|auto] [--layer-chunk 2] \
  [--corpus <corpus.txt>] [--seed 0] [--out <dir>] \
  [--save-checkpoint <dir>] [--copy-shards] [--cpu]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <dir>` | required | Dense `F32`/`F16`/`BF16` safetensors directory; `.gguf` refused pre-load (`exit(2)`), quantised configs refused. |
| `--contrastive-spans <jsonl>` | required | Labeled token-ID spans JSONL (see below); parsed and validated before any model load (`exit(2)` on malformed JSON, bad token type, bad span bounds, or empty file). |
| `--protect-spans <jsonl>` | none | Optional token-ID spans JSONL whose mined residual direction is seeded as a layer-level protected FFN basis via `WeightEditSession::seed_protected_ffn_direction` before locating; candidate directions are orthogonalized against it. |
| `--budget <10\|25\|50>` | `25` | Hard forward-pass budget (`10`, `25`, or `50` only). |
| `--top-cols <n>` | `64` | Top columns per layer/target to edit (`>= 1`). |
| `--max-kl <f>` | `0.08` | T0 `f64` KL guard ceiling `KL(base \|\| edited) <= max_kl` (finite `>= 0.0`). |
| `--edit-kind <k>` | `project` | `project` or `scale` column ops. |
| `--target <t>` | `auto` | `dense`, `attention`, `moe` (refused on models with no MoE layers), or `auto`. |
| `--layer-chunk <n>` | `2` | Layers tapped per probe pass (`1..=num_layers`; out-of-range refused after load). |
| `--corpus <file>` | none | Optional text corpus for T0 PPL guard (`rel_change <= 0.01`); reported `"skipped"` when absent. |
| `--seed <u64>` / `--out <dir>` | `0` / `.` | Deterministic seed recorded in `edits.json`; writes `<out>/edits.json` (`schema_version: 2`). |
| `--save-checkpoint <dir>` | none | Export a patched safetensors checkpoint directory from the accepted edits (`save_patched_safetensors`, streaming); prints `<edits.json path>` then `checkpoint: <dir>`. |
| `--copy-shards` | off | Stream-copy untouched shards into `--save-checkpoint` instead of symlinking them. |
| `--cpu` | off | Run on the CPU reference stream instead of the Metal GPU. |

The spans JSONL has one JSON object per non-empty line:
`{"prompt_tokens":[<u32>,...],"neg_span":[<start>,<end>],"pos_span":[<start>,<end>]}` — `prompt_tokens`
must be a non-empty array of `u32`, and each span `[start, end)` satisfies
`0 <= start < end <= prompt_tokens.len()`. The parser (`wsp::miner::parse_contrastive_spans_jsonl`)
names the flag, path, and 1-based line in every refusal. `wsp::miner::mine_labeled_contrastive_spans`
turns records into bounded `ContrastiveSpans` with the same 256K-safe query sampler as the loop miner
(`MineConfig` defaults apply; empty input is refused with `EMPTY_CONTRAST_CLASS_ERR`).

`edits.json` for `wsp edit` is `schema_version: 2` and adds `contrastive_spans`, `protect_spans`
(or `null`), `protected_directions_seeded`, `budget`, `forwards_used`, `top_cols`, `max_kl`,
`max_nll_drift`, `guards` (`kl`, `max_kl`, `ppl_rel`, `router_passed`, `base_nll_drift`,
`accepted`), `targets`, `applied`, the ordered `ops[]` log and the nested `session` report — so
`rustymetal wsp apply-edits` replays it bit-exactly.

## 3. CLI `rustymetal wsp apply-edits`

Replay a `schema_version: 2` `edits.json` onto a dense checkpoint and export a patched standalone
safetensors directory (bit-exact `f32::from_bits` operands, streaming writer):

```bash
rustymetal wsp apply-edits --model <src-dir> --edits <edits.json> --out <dir> [--copy-shards] [--low-mem] [--cpu]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <src-dir>` | required | Dense `F32`/`F16`/`BF16` safetensors checkpoint directory (quantised configs / non-dense-float weights refused). |
| `--edits <edits.json>` | required | Replayable `schema_version: 2` edits file; parsed and validated before any model load. |
| `--out <dir>` | required | Patched safetensors checkpoint directory (`check_patched_export_dirs` preflight; in-place / source-aliasing `out_dir` refused). |
| `--copy-shards` | off | Copy untouched shards instead of symlinking them (same as `--save-checkpoint --copy-shards`). |
| `--low-mem` | off | Cap the Metal buffer pool at 256 MiB and flush before streaming export. |
| `--cpu` | off | Run on the CPU reference stream instead of Metal GPU. |

The ordered `ops[]` are replayed through a fresh `WeightEditSession` with snapshot/rollback on any
failing op; the patched tensors are then collected (`collect_patched_tensors`) and streamed out by
`save_patched_safetensors` (APFS CoW: each touched shard is `fclonefileat(..., CLONE_NOFOLLOW_ANY)`
cloned and only the modified tensor spans are written in 8 MiB `write_all_at` chunks + `sync_all()`;
on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS` it silently falls back to the `<= 32 MiB`
streaming rewrite — 8 MiB chunk buffer + 1 MiB `BufWriter` — so either path carries resident pages of
the patched tensors, zero untouched-shard RSS spike; untouched shards symlinked unless
`--copy-shards`, metadata symlink-aliasing guarded, atomic staged commit). `PatchedReport::bytes_written`
is the physical payload written (`sum(patched_tensor_bytes)` on CoW range-patched shards, full shard
bytes on streaming fallback / `--copy-shards`).

`collect_patched_tensors` narrows a runtime `F32` Gemma 4 `router.per_expert_scale` back to the
checkpoint's on-disk dtype: `BF16`/`F16` shards get the runtime values re-encoded via
`reference::fp::{f32_to_bf16, f32_to_f16}` (`Array::from_bits16`) so the patched tensor matches the
source shard's dtype, `F32` stays zero-copy, and any other source dtype is left fail-closed in
`save_patched_safetensors`. The source dtype is read header-only
(`finetune::export::patched::header::read_patched_source_tensor_dtype`: index `weight_map` + the
owning shard's JSON header, zero `Weights::open_dir`, zero mmap).

## 4. CLI `rustymetal wsp verify-quant`

Streaming Edit-Delta SNR (`SNR_delta`) & delta-cosine verifier for post-edit GGUF exports (zero full-tensor or 1 GB 3D expert copy):

```bash
rustymetal wsp verify-quant \
  --base-bf16 <base-safetensors-dir> \
  --edited-bf16 <edited-safetensors-dir> \
  --edits <edits.json> \
  --base-gguf <base.gguf> \
  --edited-gguf <edited.gguf>
```

Reads only `unique_edited` columns from safetensors and single quantised blocks from GGUF via unified 3D byte-stride offset `expert * nb[2] + row * nb[1] + blk_idx * nb[0]` using `reference::gguf::{repack, dequant_f32}` and T0 `f64` `10 * ln_f64(ratio) / LN_10`. Prints JSON with `column_count`, `min_snr_delta_db`, `median_snr_delta_db` (target `>= 15 dB`), `p05_snr_delta_db` (`outlier_flagged` if `< 10 dB`), `min_delta_cosine`, `median_delta_cosine` (target `>= 0.97`), and `passed`.

## 5. C11 ABI & Python `WeightEditSession` (`crates/capi`)

- **Header (`crates/capi/include/rustymetal.h`):** `rx_wsp_session_handle`, `RX_ERR_BUDGET_EXCEEDED = 7` (`rx_last_error()` = `"forward budget exhausted"`), versioned `rx_wsp_edit_opts_t` (`struct_size` + `reserved == 0`), `rx_wsp_column_score_t`, `rx_wsp_head_score_t`.
- **Symbols:** `rx_wsp_session_{new,free}`, `rx_wsp_forwards_remaining`, `rx_wsp_{snapshot,rollback,commit}`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_seed_protected_direction`, `rx_wsp_scale_expert_scalar`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`. Zero gradient / backward / VJP / optimizer symbols are exported.
- **`rx_wsp_seed_protected_direction(handle, layer, target_kind, dir_f64, dir_len)`:** seeds a layer-level protected FFN control direction (`dir_f64` of length `hidden_size`, finite non-zero `double`s; `target_kind` must be `RX_WSP_TARGET_DENSE_MLP` = 1, anything else refused `RX_ERR_INVALID_ARGUMENT`) via two-pass Modified Gram-Schmidt. Consumes 0 forward budget and does not bump the KV-cache epoch; inside an open `rx_wsp_snapshot` frame `rx_wsp_rollback` and `rx_wsp_session_free` unwind seeded directions in strict LIFO order (`rx_wsp_commit` merges into the parent frame or retains at session level).
- **`rx_wsp_scale_expert_scalar(handle, layer, expert, scale)`:** multiplies one Gemma 4 `router.per_expert_scale[expert]` entry in-place (`scale == 1.0f` is a raw-bit no-op; uniform scaling across all experts is refused), recording pre-op raw `u32` bits in any open snapshot frame for bit-exact LIFO rollback and bumping the model KV-cache epoch (0 forward budget consumed).
- **Safety invariants:** 1 active session per model (`RX_ERR_UNSUPPORTED` on second session or concurrent LoRA load/detach), strict lock hierarchy (`wsp_sessions -> WspSessionSlot -> ModelSlot::lock`), pre-dispatch forward budget enforcement (`rx_wsp_generate_greedy` costs 1 forward; `rx_wsp_locate_moe_expert_columns` costs 2 forwards), KV-cache epoch invalidation on every apply/rollback/free, and poison-safe auto-rollback of open `rx_wsp_snapshot` frames on `rx_wsp_session_free` (edits applied without an active `rx_wsp_snapshot` frame are retained).
- **Python (`crates/capi/python/rustymetal`):** `with rx.WeightEditSession(model, max_forwards=25) as s:` exposes `forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, `edits_json() -> dict`, `seed_protected_direction(layer, target, dir_f64)`, and `scale_expert_scalar(layer, expert, scale)`; `WspSession` is an alias for `WeightEditSession`.
