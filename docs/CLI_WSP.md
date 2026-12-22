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
| `--model <dir>` | required | Dense `F32`/`F16`/`BF16` safetensors directory (supports Dense, `FeedForward::Moe`, Gemma 4 Dense + Parallel MoE); refuses `.gguf`, quantised weights, attached LoRA, and unsupported archs. |
| `--prompts <file>` | required | One prompt per non-empty line; empty file refused pre-load. |
| `--budget <10\|25\|50>` | required | Hard forward-pass budget (`10`, `25`, or `50` only); any other value refused pre-load (`exit(2)`). |
| `--top-cols <n>` | `64` | Top strictly-positive (`score > 0.0`) differential columns per candidate (`>= 1`). |
| `--max-kl <f>` | `0.08` | T0 `f64` KL guard ceiling `KL(base \|\| edited) <= max_kl` (finite `>= 0.0`). |
| `--edit-kind <k>` | `project` | `project` (alpha sweep `[0.7, 1.0, 1.3, 1.6, 2.0]` on Gemma 4, `[1.0, 2.0, 4.0, 6.0]` on pre-norm) or `scale`. |
| `--target <t>` | `auto` | `dense`, `attention`, `moe` (refused on dense-only models), or `auto`. |
| `--layer-chunk <n>` | `2` | Layers tapped per probe pass (`1..=num_layers`) for 96 GB residency discipline. |
| `--corpus <file>` | none | Optional text corpus for T0 PPL guard (`rel_change <= 0.01`); reported `"skipped"` when absent. |
| `--seed <u64>` / `--out <dir>` | `0` / `.` | Deterministic seed echo; writes `<out>/edits.json` (`schema_version: 2`; no weight tensors). |
| `--save-checkpoint <dir>` | none | After the run, export a patched safetensors checkpoint directory from the accepted edits (`save_patched_safetensors`, `<= 32 MiB` writer RAM, streaming). Preflight refuses in-place/aliasing `out_dir` before the run. |
| `--copy-shards` | off | Stream-copy untouched shards into `--save-checkpoint` instead of symlinking them. |

`edits.json` is `schema_version: 2`: an ordered `ops[]` log (each entry carries `op_kind`,
`target_kind`, the target coordinates and exact IEEE-754 `u32` bit fields — `dir_f32_bits`,
`u_f32_bits`, `v_f32_bits`, `alpha_bits`, `scale_bits`) so a checkpoint can be reproduced bit-exactly
by `rustymetal wsp apply-edits`. `schema_version: 1` has no ordered ops log and is refused on replay
(`"edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"`).

## 2. CLI `rustymetal wsp apply-edits`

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
`save_patched_safetensors` (8 MiB chunk buffer, untouched shards symlinked unless `--copy-shards`,
metadata symlink-aliasing guarded, atomic staged commit).

## 3. CLI `rustymetal wsp verify-quant`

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

## 4. C11 ABI & Python `WeightEditSession` (`crates/capi`)

- **Header (`crates/capi/include/rustymetal.h`):** `rx_wsp_session_handle`, `RX_ERR_BUDGET_EXCEEDED = 7` (`rx_last_error()` = `"forward budget exhausted"`), versioned `rx_wsp_edit_opts_t` (`struct_size` + `reserved == 0`), `rx_wsp_column_score_t`, `rx_wsp_head_score_t`.
- **Symbols:** `rx_wsp_session_{new,free}`, `rx_wsp_forwards_remaining`, `rx_wsp_{snapshot,rollback,commit}`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`. Zero gradient / backward / VJP / optimizer symbols are exported.
- **Safety invariants:** 1 active session per model (`RX_ERR_UNSUPPORTED` on second session or concurrent LoRA load/detach), strict lock hierarchy (`wsp_sessions -> WspSessionSlot -> ModelSlot::lock`), pre-dispatch forward budget enforcement (`rx_wsp_generate_greedy` costs 1 forward; `rx_wsp_locate_moe_expert_columns` costs 2 forwards), KV-cache epoch invalidation on every apply/rollback/free, and poison-safe auto-rollback of open `rx_wsp_snapshot` frames on `rx_wsp_session_free` (edits applied without an active `rx_wsp_snapshot` frame are retained).
- **Python (`crates/capi/python/rustymetal`):** `with rx.WeightEditSession(model, max_forwards=25) as s:` exposes `forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, and `edits_json() -> dict`.
