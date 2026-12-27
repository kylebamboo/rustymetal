# Weight-Space Patching (`rustymetal wsp` & `crates/capi` `WeightEditSession`)

Forward-only weight-space localization and transactional surgical column/scalar editing with LIFO rollback that restores raw bits on success. Covariance-backed edits default to sparse low-rank updates. [Floating-point contract](FP_CONTRACT_WSP.md)

### MLA and KDA readout edits

Rust `WeightEditSession` supports eligible float readout projections on
DeepSeek2, non-looped GLM-5, and KimiLinear. The targets are MLA/DSA attention
output, post-gate KDA output, and dense or shared-expert FFN down projections.
The Exact probes, transactional edits, replay, and safetensors and single-file
GGUF checkpoint writeback use the [MLA/KDA session contract](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators).
GLM-5 mHC supports scaling and low-rank updates on eligible targets and refuses
residual-direction locators, projection, rank-one direction edits, and MGS.
Restoring a GLM-5 mHC session with a parsed, nonempty protected FFN or committed
MGS basis returns `Error::Unsupported` before detaching weights or replaying edits.
The prompt-mining CLI paths still use their own layer and target selection
rules. To write back an eligible JSON edit or bundle, see
[apply-edits](#3-cli-rustymetal-wsp-apply-edits--rustymetal-wsp-export).

### Nemotron-H and LFM2 readout edits

Rust sessions can edit eligible float attention outputs, Mamba2 or ShortConv
outputs, and dense or shared FFN downs. Read-only Exact probes expose attention,
pre-projection, pre-down, and post-block residual tensors. LFM2 WSP layer IDs are
expanded block IDs, with mixer `2 * layer` and FFN `2 * layer + 1` for each GGUF
layer. Rust session edits can be replayed from JSON and exported as a single-file
CoW GGUF. LFM2 routed-expert downs require resident float weights and opt-in.
Nemotron-H refuses routed-expert down edits. `wsp build-cov` handles dense FFNs
and eligible LFM2 MoE layers.
[WSP contract](FP_CONTRACT_WSP.md#51-nemotron-h-and-lfm2-exact-probes-and-residual-taps)

### Routed-expert edits and replay

Sessions refuse routed-expert column projection, scaling, and low-rank updates on
`MoeDown` and `Gemma4MoeDown` by default. Gemma 4 expert-scalar operations have their
own validation. Portable `edit.safetensors` bundles accept only their spine allowlist.

- `wsp apply-edits --allow-routed-experts` opts in for JSON report and session replay.
- `generate`, single-model `serve`, `lora-train`, and `wsp probe-depth` accept
  `--allow-routed-experts` with `--wsp-patch`. Router serving uses
  [`wsp_allow_routed_experts`](SERVE_ROUTER.md) in `--models-config`.
- `wsp edit --allow-routed-experts` opts in for live edits, JSON patches and session
  restoration. `edit` also opts in when the resolved target is MoE or a `--kv-axioms`
  record names an expert. `auto-deloop` opts in when the resolved target is MoE.
  `unlearn` opts in for routed-experts-only or a resolved MoE target. `implant` opts
  in for routed-experts-only, an explicit MoE target, an expert-naming axiom, or an
  axiom targeting a standard MoE layer.
- For live sessions, use Rust `WeightEditSession::set_allow_routed_experts(true)`,
  C11 `rx_wsp_set_allow_routed_experts(session, 1)`, or Python
  `session.set_allow_routed_experts(True)`. Rust also offers
  `*_with_routed_experts` APIs for JSON replay and session restoration. C11 and
  Python session restoration always uses the default guard.

### Qwen3.5 linear-attention readout

The Rust `ColumnTarget::LinearAttnOut` edits the untiled float Gated DeltaNet
`linear_attn.out_proj.weight`. `LlamaModel::attention_o_inputs_at` captures the input to that
projection in Hugging Face value-head order. The existing `--target attention` candidate selection
in `edit` and `auto-deloop` uses full-attention output projections, as do the C11/Python attention
head edit calls. Use the Rust column API to author a linear readout edit. The CLI can replay its
ordered JSON ops with `apply-edits`. [WSP contract](FP_CONTRACT_WSP.md#23-llamamodelattention_o_inputs_at)

### Gemma 4 E2B/E4B

Text-only Exact attention and MLP probes support Per-Layer Embeddings (PLE) and shared KV.
The `auto-deloop` and contrastive `edit` candidate searches for dense and attention
targets require a direction from the session's MGS basis. On Gemma 4 PLE this step refuses
the direction, so these searches produce no candidates even with `--edit-kind scale`.
Direct Rust session edits and ordered JSON replay can apply `DampPleRows` and eligible
`ScaleColumns`, `ScaleAttentionHead`, and `AddLowRank` ops. Weight edits require eligible
float targets. Safetensors checkpoint export refuses an applied host-only PLE overlay.
CoW GGUF export refuses it.
See the [Gemma 4 WSP contract](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators).

### EmbeddingGemma and T5 encoder edits in Rust

Use `rustymetal::wsp::EncoderEditSession` for in-place edits to eligible float
attention output and FFN down projections. The encoder session is available
through the Rust API. For mapped weights, call
`detach_mapped_float_encoder_targets` before creating the session. Use
`probe_encoder_layer_exact` to capture the projection inputs and residuals,
and open a snapshot before applying edits you may need to roll back.
Committing a nested snapshot keeps its edits within the parent snapshot.
Rolling back the parent also undoes those edits.

EmbeddingGemma supports column scaling, head scaling, and low-rank updates.
T5 also supports column projection and rank-one updates. The encoder session
refuses BERT-family models. For a supported single-file GGUF, call
`save_patched_encoder_gguf_cow` with the source checkpoint and a separate output
file. Export checks the source header against the loaded checkpoint and refuses
output symlinks and hard links to the source.
See the [encoder WSP contract](FP_CONTRACT_ENCODERS.md#8-encoder-weight-space-patching-wspencodereditsession).

## 1. CLI `rustymetal wsp auto-deloop`

```bash
rustymetal wsp auto-deloop \
  --model <dir|file.gguf> \
  --prompts <prompts.txt> \
  --budget <10|25|50> \
  [--top-cols 64] [--max-kl 0.08] [--edit-kind project|scale] \
  [--target dense|attention|moe|auto] [--layer-chunk 2] \
  [--corpus <corpus.txt>] [--max-new-tokens 128] [--seed 0] [--out <dir>] \
  [--save-checkpoint <dir>] [--save-gguf <file.gguf>] [--copy-shards] [--cpu]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <dir\|file.gguf>` | required | Dense `F32`/`F16`/`BF16` safetensors directory (Dense, `FeedForward::Moe`, Gemma 4 Dense + Parallel MoE), mixed-precision Inkling 2 HF safetensors directory (`inkling2{,_loop,_text,_loop_text}` / `Inkling2{,Loop}For*`, exempted on load; `--save-checkpoint` fails closed on mixed/quantized HF), or a single-file mixed-float `.gguf` (`is_gguf_path`: extension `gguf`, ASCII case-insensitive). Non-Inkling-2 safetensors with `quantization` or `quantization_config` (including under `text_config`) are refused: `WSP requires dense float F32/F16/BF16 safetensors; quantized checkpoints are not supported`. Attached LoRA / IA³, a residual-steer hook, `--f32-residual`, and `check_wsp_supported` architectures (looped GLM-5, Nanbeige, Muse, gpt-oss, Llama 4, NemoChonk, DeepSeek-V4.1) are refused (`WSP weight editing is not supported on {arch} models`, or the matching adapter / steer / f32-residual string). Gemma 4 E2B/E4B PLE and shared-KV checkpoints pass the architecture gate. A GGUF with no float `F32`/`F16`/`BF16` target, offloaded MoE, or Gemma 4 PLE table is refused: `WSP requires at least one float F32/F16/BF16 target tensor; all-quantized GGUF models are not supported`. `SparseMoe` with `sigmoid_pre_input` is refused (`WSP weight editing is not supported on SparseMoe models with sigmoid_pre_input`). A resolved column whose `Linear::Dense` bias has any non-zero element is refused (`WSP edit on layer {layer} {target:?} refused: non-zero Linear::Dense.bias is not yet supported`); an all-zero bias is kept. Before editing, the CLI detaches mapped float targets in the selected layer and family for every supported model. The shared WSP loader lowers the idle Metal buffer pool cap to `512 MiB` on GPU when known wired headroom is below `20 GiB` and the existing cap exceeds `512 MiB`. |
| `--prompts <file>` | required | One prompt per non-empty line; empty file refused pre-load. |
| `--budget <10\|25\|50>` | required | Hard forward-pass budget (`10`, `25`, or `50` only); any other value refused pre-load (`exit(2)`). |
| `--top-cols <n>` | `64` (`24` on Inkling 2 attention) | Top strictly-positive (`score > 0.0`) differential columns per candidate (`>= 1`). Omitted on Inkling 2 `--target attention`, and on `--target auto` that falls through to float `o_proj`, uses `24` (`INKLING2_ATTN_DEFAULT_TOP_COLS`). An explicit `n` always wins. |
| `--max-kl <f>` | `0.08` | T0 `f64` KL guard ceiling `KL(base \|\| edited) <= max_kl` (finite `>= 0.0`). The help text notes that 3–5+ chained edits on looped Inkling 2 `o_proj` should use `--max-kl <= 0.012`. That note is not a second validator. |
| `--edit-kind <k>` | `project` | `project` (alpha sweep `[0.7, 1.0, 1.3, 1.6, 2.0]` on Gemma 4, `[1.0, 2.0, 4.0, 6.0]` on pre-norm) or `scale`. |
| `--target <t>` | `auto` | `dense`, `attention`, `moe`, or `auto`. On Inkling 2, `dense` is `Error::InvalidArgument("--target dense refused: Inkling 2 has no FeedForward::Dense layers")`. `moe` with no float `down_proj` is `Error::Unsupported("--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)")`. On Inkling 2, `auto` with a float MoE down projection stays `moe` at 64 columns; `auto` with only quantised MoE prints `warning: wsp: --target auto skipping quantized MoE layers; targeting float attention o_proj` and uses attention at 24 columns. Other models use the same `moe` / quantised-MoE strings, but the attention fallback keeps 64 columns. `moe` with no MoE layers is `Error::InvalidArgument("--target moe refused: model has no MoE layers")`. `auto` with no MoE uses `dense` at 64 columns. |
| `--layer-chunk <n>` | `2` | Layers tapped per probe pass (`1..=num_layers`) for 96 GB residency discipline. |
| `--corpus <file>` | none | Optional text corpus for T0 PPL guard (`rel_change <= 0.01`); reported `"skipped"` when absent. |
| `--max-new-tokens <n>` | `128` | Greedy rollout length per prompt (`>= 1`). |
| `--cpu` | off | Run on the CPU reference stream instead of the Metal GPU. |
| `--seed <u64>` / `--out <dir>` | `0` / `.` | Deterministic seed echo; writes `<out>/edits.json` (`schema_version: 2`; no weight tensors). |
| `--save-checkpoint <dir>` | none | After the run, export a patched safetensors checkpoint directory from the accepted edits (`save_patched_safetensors`, `<= 32 MiB` streaming writer scratch buffers plus resident pages of the patched tensors). Preflight refuses in-place/aliasing `out_dir` before the run, and fails closed (`exit(2)`) on quantized/mixed HF checkpoints with a diagnostic beginning `--save-checkpoint is not supported on quantized/mixed HF checkpoints`. For a patched GGUF, first convert the source with `hf-to-gguf --outtype bf16 --text-only`, then rerun the edit on the GGUF with `--save-gguf`. Pure-BF16 HF checkpoints retain `--save-checkpoint`. Export refuses sessions with applied host-only PLE edits. |
| `--save-gguf <file>` | none | After an accepted edit of a `.gguf` `--model`, export an APFS CoW float-patched single-file GGUF (`save_patched_gguf_cow`; [FP_CONTRACT_WSP.md](FP_CONTRACT_WSP.md) §9.5). `exit(2)` if combined with `--save-checkpoint` or `--copy-shards` (`--save-gguf cannot be combined with --save-checkpoint or --copy-shards`) or if `--model` is not `.gguf` (`--save-gguf requires a .gguf --model input`). Multi-shard inputs fail at export: `save_patched_gguf_cow: multi-shard split GGUF ({n} shards) is not supported (deferred)`. |
| `--copy-shards` | off | Stream-copy untouched shards into `--save-checkpoint` instead of symlinking them. |
| `--low-mem` | off | Cap the idle Metal buffer pool at `256 MiB` before model load. |

`edits.json` is `schema_version: 2`: an ordered `ops[]` log (each entry carries `op_kind`,
`target_kind`, the target coordinates and exact IEEE-754 `u32` bit fields — `dir_f32_bits`,
`u_f32_bits`, `v_f32_bits`, `alpha_bits`, `scale_bits`) so a checkpoint can be reproduced bit-exactly
by `rustymetal wsp apply-edits`. `schema_version: 1` has no ordered ops log and is refused on replay
(`"edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"`).

## 2. CLI `rustymetal wsp edit`

General non-loop contrastive editing starts with labeled token-ID spans or plain-text pairs.
It mines spans, optionally seeds a protected FFN direction, and uses chunked probes, MGS
basis projection, and a T0 `f64` differential locator. A transactional
`WeightEditSession` sweep applies the T0 guards and writes `edits.json`, with optional
streaming export via `--save-checkpoint`.

```bash
rustymetal wsp edit --model <dir|file.gguf> \
  (--contrastive-spans <spans.jsonl> | --contrastive-pairs <pairs.jsonl>) \
  [--protect-spans <spans.jsonl>] [--no-default-protect-spans] \
  [--layer <n>] [--allow-looped-layer] [--min-domain-consistency <f>] \
  [--session-state <session.json> | --wsp-patch <edits.json|session.json|edit.safetensors>] [--allow-routed-experts] \
  [--budget <10..=2000>] [--strict-budget] [--top-cols 64] [--max-kl 0.08] \
  [--edit-kind project|scale] [--target dense|attention|moe|auto] [--layer-chunk 2] \
  [--corpus <corpus.txt>] [--seed 0] [--out <dir>] \
  [--save-checkpoint <dir>] [--save-gguf <file.gguf>] [--copy-shards] [--low-mem] [--cpu]
```

See [covariance-backed edits](#6-covariance-backed-edits-and-probes) for `--load-cov` and the
alternative `--kv-axioms` input. Supply exactly one of `--contrastive-spans`,
`--contrastive-pairs`, or `--kv-axioms`.

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <dir\|file.gguf>` | required | Same inputs and refusals as `auto-deloop` (dense float or mixed HF Inkling 2 safetensors directory, or single-file mixed-float `.gguf`). |
| `--contrastive-spans <jsonl>` | none | Labeled token-ID spans JSONL (legacy or paired schema, see below); parsed and validated before any model load (`exit(2)` on malformed JSON, mixed schemas, bad token type, bad span bounds, bad `kl_anchor_pos`, bad `domain_bucket`, or empty file). |
| `--contrastive-pairs <jsonl>` | none | Plain-text pairs in a UTF-8 JSONL file of at most 256 MiB. The CLI validates the records before model load and converts them to paired spans using the model tokenizer. |
| `--protect-spans <jsonl>` | five bundled text anchors with `--contrastive-pairs`, otherwise none | An explicit token-ID spans file replaces the bundled anchors. The protect stage uses the mined residual direction (T0 input-order mean, no bucket vote) to seed a layer-level protected FFN basis via `WeightEditSession::seed_protected_ffn_direction` before locating. Candidate directions are orthogonalized against it. |
| `--no-default-protect-spans` | off | Disables the bundled anchors for `--contrastive-pairs`. An explicit `--protect-spans` file still applies. |
| `--layer <n>` | auto (`select_target_layer`) | Optional physical target layer (`--layer must be a non-negative integer, got {raw:?}` at `exit(2)`; `--layer {layer} out of range (model has {num_layers} physical layers)` at `exit(1)`). On looped Inkling 2, automatic selection uses the first eligible unlooped coda layer, then the first eligible pre-loop layer, then the physical midpoint. When targeting MoE, eligible layers require float `Experts::Dense` down projections (`--layer {layer} has quantized or offloaded MoE down_proj (not float Experts::Dense)`, `exit(1)`). Recurrent selections require `--allow-looped-layer`. |
| `--allow-looped-layer` | off | Allows targeting a recurrent looped core (`nn::LoopedSpan` across Inkling 2 Loop, looped Nanbeige, and looped GLM 5.4 / `glm_loop`; note `check_wsp_supported` still refuses looped Nanbeige and looped GLM-5 after preflight) and emits a warning about recurrent amplification (`warning: wsp edit: --layer {layer} is inside ...; recurrent amplification may occur`). Without the flag, a recurrent target exits with status 1 before probing (checked header-only before loading weights when `--layer` is explicit or on a full-stack looped model like Nanbeige). When an unlooped coda follows the core (e.g., Inkling 2 `L6..L17` or GLM 5.4 `L26..L53`), the refusal names the core and suggests the unlooped coda span. |
| `--min-domain-consistency <f>` | `0.80` when `domain_bucket` set | Finite fraction in `[0.0, 1.0]` (`--min-domain-consistency must be finite in [0.0, 1.0], got {raw:?}`, `exit(2)`). Refused if contrastive records lack `domain_bucket` (`--min-domain-consistency requires domain_bucket on contrastive records`, `exit(2)`). Requires `(yes_buckets as f64) >= min_c * 5.0` across the 5 canonical buckets (`0.80` => 4-of-5 passes, 3-of-5 fails; `0.0` disables only the fraction while still validating all 5 buckets). Currently supported only on Inkling 2 models; non-Inkling-2 models fail closed before running forwards (`wsp edit: domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models`). |
| `--budget <10..=2000>` | `25` | Hard forward-pass budget in `10..=2000` (`--budget must be in 10..=2000, got {raw:?}`, `exit(2)`). Preflight checks coverage after accounting for guard and verification costs. |
| `--strict-budget` | off | Requires enough forward passes to cover all edit and protect records. If the budget falls short, the command warns and exits with status 1 before probing. |
| `--top-cols <n>` | `64` (`24` on Inkling 2 attention) | Same default rule as `auto-deloop`. |
| `--max-kl <f>` | `0.08` | T0 `f64` ceiling for KL from the post-replay baseline to the candidate (finite `>= 0.0`). The Inkling 2 `o_proj` guidance from `auto-deloop` also applies. |
| `--max-cum-kl <f>` | `max(0.06, max_kl)` | T0 `f64` ceiling for KL from the stock model to the candidate (finite `>= 0.0`, invalid values exit with status 2). |
| `--edit-kind <k>` | `project` | `project` or `scale` column ops. |
| `--target <t>` | `auto` | Same resolution and refusal strings as `auto-deloop`. |
| `--layer-chunk <n>` | `2` | Layers tapped per probe pass (`1..=num_layers`; out-of-range refused after load). |
| `--corpus <file>` | none | Optional text corpus for T0 PPL guard (`rel_change <= 0.01`); reported `"skipped"` when absent. |
| `--seed <u64>` / `--out <dir>` | `0` / `.` | Deterministic seed recorded in `edits.json`; writes `<out>/edits.json` (v3 when the ordered log contains a low-rank or PLE overlay op, v2 otherwise). |
| `--save-checkpoint <dir>` | none | Export a patched safetensors checkpoint directory from the accepted edits (`save_patched_safetensors`, streaming, stamping `__metadata__["rustymetal.wsp_patch_sha256"]` on modified shards for nonempty edit logs); prints `<edits.json path>` then `checkpoint: <dir>`. Refused fail-closed (`exit(2)`) on quantized/mixed HF checkpoints. |
| `--allow-routed-experts` | off | Opts in to routed-expert edits and JSON replay from `--wsp-patch` or `--session-state`. See [routed-expert edits and replay](#routed-expert-edits-and-replay). |
| `--session-state <path>` | none | Persistent `session.json` (`schema_version: 1`) carrying header-only `W0Identity`, 16-char hex `f64` MGS bases and `collinearity_floor`, and ordered `ops[]`. Resumes if present (verifying `W0Identity`, replaying `ops[]`, restoring bases 0-ULP without re-MGS); writes state atomically after guard acceptance and successful report and checkpoint/GGUF output, with zero open snapshots. Guard rejection or export failure leaves the prior state file intact. Mutually exclusive with `--wsp-patch` (`--wsp-patch cannot combine with --session-state`, `exit(2)`). Supports dense float or Inkling 2 HF safetensors and dense float Qwen4 GGUF. Qwen4 replay checks the bound PLE identity separately from W0. |
| `--wsp-patch <path>` | none | Read-only in-memory WSP overlay (`edits.json` v2/v3, `session.json` v1, or `edit.safetensors` low-rank spine bundle) replayed onto `W0` after `LlamaModel::load` (zero shard clones; installs no MGS basis; replays `session.json` with its saved `collinearity_floor`). Mutually exclusive with `--session-state` (`exit(2)`) and cannot be combined with `--save-checkpoint` or `--save-gguf` (`--wsp-patch cannot be combined with --save-checkpoint or --save-gguf; use --session-state for cumulative export`, `exit(2)`). Requires dense float `F32`/`F16`/`BF16` safetensors or Inkling 2 HF safetensors (`--wsp-patch requires dense float F32/F16/BF16 safetensors (GGUF/quantized unsupported)`, `exit(2)`). JSON overlays also support dense float Qwen4 GGUF for `wsp edit`, `wsp probe-depth`, and `lora-train`. Also supported on `rustymetal generate`, [`rustymetal serve`](SERVE_REFERENCE.md#weight-space-patches), and `rustymetal lora-train` (refusing `--save-merged` with `--wsp-patch cannot be combined with --save-merged yet; export patched base via rustymetal wsp apply-edits first`, `exit(2)`). |
| `--save-gguf <file>` | none | Same mutual exclusion and `.gguf` `--model` requirement as `auto-deloop`. |
| `--copy-shards` | off | Stream-copy untouched shards into `--save-checkpoint` instead of symlinking them. |
| `--low-mem` | off | Cap the idle Metal buffer pool at `256 MiB` before model load. |
| `--cpu` | off | Run on the CPU reference stream instead of the Metal GPU. |

With `--session-state`, the state destination must be a regular file or a new path. It must
differ from the text pairs file, contrastive and protected span files, axiom file, covariance
cache, corpus, `<out>/edits.json`, and requested checkpoint or GGUF export paths.
Hard links and symlinks resolving to the state path count as
aliases, including when the symlink target is missing. A symlink at `<out>/edits.json` is refused.
The CLI reports these refusals before loading the model. See [§11.2 of the WSP contract](FP_CONTRACT_WSP.md)
for directory-sync errors after the atomic rename.

An overlay seeds the model weights for a new `wsp edit` session. Its output report records edits
from the new session. To replay with a saved nondefault collinearity floor, pass the
`session.json` file as the overlay. An `edits.json` overlay uses the default floor.

### Step and cumulative acceptance guards

`wsp edit` checks each candidate against a step baseline and against the stock model
(`W0`). This applies to dense and MoE contrastive edits, Inkling 2, and [`--kv-axioms`](#edit-with-a-covariance-cache).
The KL ceilings are inclusive. Both comparisons also use the same NLL drift, corpus PPL, and
router drift thresholds when those metrics are available. See the [WSP guard contract](FP_CONTRACT_WSP.md#61-step-and-stock-w0-guards-in-wsp-edit).

With an existing `--session-state` or `--wsp-patch`, the command spends part of the forward budget
capturing stock baselines before replay. Each candidate evaluation supplies the edited values for both
comparisons. A fresh contrastive run or a fresh single-group `--kv-axioms` run shares the
baselines and applies both KL ceilings. A fresh multi-group `--kv-axioms` run captures stock
baselines before its first group, including router taps for MoE groups. After each accepted group,
if another group remains, it refreshes the step KL, NLL, and active corpus PPL baselines.
Each group's pre-edit taps provide its step router baseline. If the budget runs out during stock
capture, the command still loads any prior session or patch, skips new candidates, and reports
`guards.accepted: false`. If a step refresh exceeds the remaining budget, the sweep ends with
accepted edits still committed.

Before probing, `wsp edit` computes the minimum forward budget for full record coverage,
including baseline, guard, and verification overhead. `contrastive_coverage` reserves that
overhead, then allocates forwards to protect records while making room for the first edit
record. It applies the remaining budget to the contrastive records. With `--kv-axioms`,
coverage includes the cost of whole axiom groups and any baseline refreshes between groups.
If coverage is incomplete, the command emits
`warning: wsp edit: --budget {budget} covers {kept}/{total} pairs (needs --budget >= {min_required} for full coverage)`.
With `--strict-budget`, it exits with status 1 after the warning, before probing or writing
`edits.json` (and fails closed from model headers before loading weights when `--corpus` is
omitted on supported dense `Llama`/`Qwen2`/`Qwen3` or non-dense Inkling 2 inputs where header
metadata determines exact coverage). By default it continues with the available budget; if zero
contrastive edit records fit without domain buckets, it skips probing and writes `edits.json`
with `guards.accepted: false`. On Inkling 2, truncated contrastive probing emits a second
warning (`warning: wsp edit: --budget {budget} capped contrastive probing to {kept}/{total} records (pass --budget >= {min_required} for full sweep)`).
With domain buckets, selection cycles through the five canonical buckets in UTF-8 order, then
scores the selected records in file order. The command refuses a selection that leaves any
bucket empty (including when zero edit records fit).

The spans JSONL takes one JSON object per non-empty line and uses one schema per file.

- **Legacy:** `{"prompt_tokens":[<u32>,...],"neg_span":[<start>,<end>],"pos_span":[<start>,<end>],"domain_bucket"?:<str>}` — `prompt_tokens` must be a non-empty array of `u32`, and each span `[start, end)` satisfies `0 <= start < end <= prompt_tokens.len()`.
- **Paired:** `{"pos_tokens":[<u32>,...],"pos_span":[<start>,<end>],"neg_tokens":[<u32>,...],"neg_span":[<start>,<end>],"kl_anchor_pos"?:<usize>,"domain_bucket"?:<str>}` — `pos_tokens` and `neg_tokens` must be non-empty arrays of `u32` (mixing `prompt_tokens` with `pos_tokens`/`neg_tokens` is refused), each span satisfies `0 <= start < end <= sequence len`, optional `kl_anchor_pos` is `< min(neg_tokens.len(), pos_tokens.len())`, and optional `domain_bucket` is a non-empty string. On paired `ref_rec`, KL + NLL guards evaluate on `pos_tokens` at `kl_anchor_pos` (default `min(pos_span.0, neg_span.0)`) and 48-slot router drift evaluates on `neg_tokens`.
- **Canonical domain buckets (UTF-8 order):** `cli_devops`, `code_refactoring`, `multi_agent_coordination`, `osworld_gui`, `sql_api_data`. Either every contrastive record sets a valid canonical `domain_bucket` (with all 5 buckets non-empty) or none sets it. Multi-record 5-bucket filtering (`domain_bucket` / `--min-domain-consistency`) is currently supported only on Inkling 2 models and fails closed on non-Inkling-2 models (`wsp edit: domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models`).

The parser (`wsp::miner::parse_contrastive_spans_jsonl`) reports the flag and path, plus
the 1-based line for record-level errors. `wsp::miner::mine_labeled_contrastive_spans`
validates both `neg_tokens` and `pos_tokens` bounds and turns records into bounded
`ContrastiveSpans` with the same 256K-safe query sampler as the loop miner
(`MineConfig` defaults apply; empty input is refused with `EMPTY_CONTRAST_CLASS_ERR`).

### Plain-text pair input

Each nonblank line contains one JSON object. For example, save this line to `pairs.jsonl`.

```json
{"shared_prefix":"The opposite of open is ","positive":"closed.","negative":"wide."}
```

```sh
rustymetal wsp edit --model ./model --contrastive-pairs pairs.jsonl --out ./edits
```

`shared_prefix` can be empty. `positive` and `negative` must be distinct, nonempty
strings. An optional `domain_bucket` follows the same rules as for token-ID spans.
Blank lines are skipped and a file with no pairs is refused.
The CLI preserves whitespace within the strings and adds no separator between the prefix
and either completion. It tokenizes each full string, so the common token prefix can end
inside the supplied text prefix. If either sequence has no tokens left after the common
prefix, the command refuses the pair. See the [text-pair contract](FP_CONTRACT_WSP.md#62-plain-text-contrastive-pairs).

### Edit report

`edits.json` for `wsp edit` includes `contrastive_spans` and `protect_spans`
for the explicitly supplied token-ID files (otherwise `null`). For text-pair runs,
`contrastive_records_total` counts the converted pairs and `protect_records_total` counts
the bundled anchors when active. The text-pair input path has no field in this report.
The report also includes
`target_layer`, `contrastive_records_used`, `protect_records_used`, `domain_buckets_evaluated`,
`min_domain_consistency`, `protected_directions_seeded`, `budget`, `forwards_used`, `top_cols`,
`max_kl`, `max_cum_kl`, `max_nll_drift`, `guards`, `targets`, `applied`, the ordered
`ops[]` log (emitting `{lp}.attn.wo_ud.weight` /
`{lp}.mlp.experts.w2_weight` for Inkling 2 via `TargetKey::hf_tensor_name_for`) and the nested
`session` report — so `rustymetal wsp apply-edits` replays it bit-exactly.

The `guards` object includes `kl`, `max_kl`, `ppl_rel`, `router_passed`,
`base_nll_drift`, `accepted`, and the added fields `cum_w0_kl`, `max_cum_kl`,
`cum_w0_ppl_rel`, `cum_w0_router_passed`, and `cum_w0_nll_drift`. Unevaluated PPL and
NLL metrics are `"skipped"`, and an unevaluated router result is `null`.

## 3. CLI `rustymetal wsp apply-edits` & `rustymetal wsp export`

### `rustymetal wsp apply-edits`

Unified checkpoint patcher auto-detecting `--model` (HF safetensors directory vs `.gguf`) and
`--edits` (`edits.json` v2/v3, `session_state.json` v1, or `edit.safetensors` low-rank bundle):

- **`edit.safetensors` onto an HF safetensors directory (zero GPU init):** Streams one modified
  target weight tensor and its companion scale at a time across `MXFP8` (`F8_E4M3` + `F8_E8M0`/`U8`), `FP8 + F32/BF16` block
  scales (requiring explicit `weight_block_size` unless the grid is per row, per column, per tensor, or per element), and
  native `BF16`/`F16`/`F32` spines via APFS CoW `clone_file_exclusive` (or `--copy-shards`),
  writing `wsp_patch_report.json` (`wsp_patch_digest` + per-tensor `Mxfp8FeedbackAudit`) and
  `patch_manifest.json` when `--dirty-shards-only` is set. Choose an absent or empty real output
  directory distinct from the source. The patcher syncs staged files and sidecars, then publishes
  them together in one directory rename. A hard parent-directory sync error triggers a rollback
  attempt after publication. [HF bundle publish contract](FP_CONTRACT_WSP.md#hf-bundle-directory-publication)
- **`edit.safetensors` onto a mixed-float GGUF:** Applies the bundle in memory to supported float targets, then writes a single-file CoW checkpoint. This path accepts the feedback flags but uses the normal low-rank weight update.
- **`edits.json` (v2/v3) or `session_state.json` (v1):** Replays ordered `ops[]` deterministically
  onto dense/mixed-float checkpoints (`save_patched_safetensors_with_metadata` or
  `save_patched_gguf_cow`). `session_state.json` onto `.gguf` fails closed before model load, and
  bundle-only flags (`--dirty-shards-only`, `--scale`, `--loop-scale`, `--coda-scale`,
  `--mtp-scale`, `--loop-layers`, `--no-mtp`, `--feedback-rounds`, `--max-scale-bump`) exit `2`
  on JSON `--edits`. Use [`--allow-routed-experts`](#routed-expert-edits-and-replay) to replay routed-expert column and low-rank ops.

For `linear_attn_out` JSON ops, a single-file Qwen3.5/Qwen3.5-MoE mixed-float GGUF base is eligible when
the selected `ssm_out` loads as an untiled float matrix. The CoW checkpoint writer validates the
GGUF head metadata and writes the edited matrix back in disk head order. Replay refuses a target
that still uses a tiled projection. [GGUF writeback contract](FP_CONTRACT_WSP.md#95-apfs-cow-float-patch-gguf-export-wspgguf_export)

```bash
rustymetal wsp apply-edits --model <src-dir|file.gguf> --edits <edits.json|session_state.json|edit.safetensors> \
  --out <dir|file.gguf> [--scale <f>] [--loop-scale <f>] [--coda-scale <f>] [--mtp-scale <f>] \
  [--loop-layers <START..END>] [--feedback-rounds <1..=16>] [--max-scale-bump <u8>] \
  [--no-mtp] [--dirty-shards-only] [--copy-shards] [--low-mem] [--allow-routed-experts] [--cpu]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--model <src-dir\|file.gguf>` | required | For `edit.safetensors`: HF safetensors with supported target dtypes and shapes (including `MXFP8` and `FP8` spines in mixed checkpoints, zero GPU init) or single-file mixed-float `.gguf` with supported in-memory targets. For JSON `--edits`: dense `F32`/`F16`/`BF16` safetensors directory or single-file mixed-float `.gguf` (quantized/mixed HF dirs fail closed `exit(2)` with the `--save-checkpoint` refusal). |
| `--edits <path>` | required | `edits.json` (`schema_version: 2` or `3`), `session_state.json` (`schema_version: 1`, safetensors `--model` only), or `edit.safetensors` (`layer<N>.<module>.{P,Q}`, safe-target allowlisted). Validated before model load. |
| `--allow-routed-experts` | off | Allows routed-expert column and low-rank ops in JSON replay. Bundle targets must satisfy the spine allowlist. |
| `--out <dir\|file.gguf>` | required | Safetensors `--model`: patched directory (in-place / source-aliasing `out_dir` refused). `.gguf` `--model`: CoW output path (`save_patched_gguf_cow`). |
| `--scale` / `--loop-scale` / `--coda-scale` / `--mtp-scale` / `--loop-layers` | `1.0` / auto | Bundle-only region gains. Each omitted region gain inherits `--scale`. `--loop-layers START..END` is half-open and can be inferred from HF config. MTP takes precedence, followed by loop, coda (layers at or above `END`), and the default gain. Zero gain skips in-memory GGUF edits. HF bundle application still processes the target at zero gain. |
| `--feedback-rounds` / `--max-scale-bump` | `4` / `1` | T0 feedback rounds (`1..=16`) and max scale bump (`u8`) for an FP8 target on the safetensors bundle path. Native float targets use one update. JSON input rejects both flags. |
| `--no-mtp` | off | Skip MTP layers (`layer >= num_hidden_layers`). Bundle application includes MTP by default where the checkpoint exposes those targets. The loaded GGUF path refuses an out-of-range layer unless `--no-mtp` skips it. JSON input rejects the flag. |
| `--dirty-shards-only` | off | Bundle-only on safetensors `--model`: write only modified shards + `wsp_patch_report.json` + `patch_manifest.json` (`exit(2)` on `.gguf` or JSON `--edits`). |
| `--copy-shards` | off | On the HF bundle path, force a streaming copy of each staged shard and auxiliary file. On the HF JSON path, stream-copy untouched shards instead of symlinking them. |
| `--low-mem` | off | Cap the Metal buffer pool at 256 MiB and flush before streaming export (ignored on zero-GPU bundle path). |
| `--cpu` | off | Run on the CPU reference stream instead of Metal GPU (ignored on zero-GPU bundle path). |

For JSON input, the ordered `ops[]` are replayed through a fresh `WeightEditSession` with snapshot/rollback on any
failing op. `add_rank1` is `Error::Unsupported` on Gemma 4
(`EditOp::AddRank1 is not supported on post-normed Gemma 4 models`) and on Inkling 2
(`EditOp::AddRank1 is not supported on post-shortconv Inkling 2 models`). A `.gguf` `--model` then calls `save_patched_gguf_cow` and prints the output path.
A safetensors `--model` collects the patched tensors (`collect_patched_tensors`) and streams them
with `save_patched_safetensors_with_metadata` (APFS CoW: each touched shard is `fclonefileat(..., CLONE_NOFOLLOW_ANY)`
cloned and only the modified tensor spans are written in 8 MiB `write_all_at` chunks + `sync_all()`;
on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS` it silently falls back to the `<= 32 MiB`
streaming rewrite — 8 MiB chunk buffer + 1 MiB `BufWriter` — so either path carries resident pages of
the patched tensors, zero untouched-shard RSS spike; untouched shards symlinked unless
`--copy-shards`, metadata symlink-aliasing guarded, atomic staged commit). `PatchedReport::bytes_written`
is the physical payload written (`sum(patched_tensor_bytes)` on CoW range-patched shards, full shard
bytes on streaming fallback / `--copy-shards`). A replayed `DampPleRows` op updates
the in-memory overlay. When any applied edit targets a host-only `PleTable(id)`,
Safetensors export refuses the session before reading source tensor headers.
Retain the JSON and replay it against the original base to restore the overlay.

`collect_patched_tensors` narrows a runtime `F32` Gemma 4 `router.per_expert_scale` back to the
checkpoint's on-disk dtype: `BF16`/`F16` shards get the runtime values re-encoded via
`reference::fp::{f32_to_bf16, f32_to_f16}` (`Array::from_bits16`) so the patched tensor matches the
source shard's dtype, `F32` stays zero-copy, and any other source dtype is left fail-closed in
`save_patched_safetensors`. The source dtype is read header-only
(`finetune::export::patched::header::read_patched_source_tensor_dtype`: index `weight_map` + the
owning shard's JSON header, zero `Weights::open_dir`, zero mmap).

### `rustymetal wsp export`

Portable adapter export without GPU initialization converts `edits.json` (v2/v3),
`session_state.json` (v1), or `edit.safetensors` against a base HF safetensors directory or `.gguf`
file into `peft` (`adapter_model.safetensors` + `adapter_config.json`), `gguf-lora`
(`llama.cpp`-compatible LoRA `.gguf`), or `edit-safetensors` (`layer<N>.<module>.{P,Q}`):

```bash
rustymetal wsp export --edits <edits.json|session_state.json|edit.safetensors> \
  --model <src-dir|file.gguf> --format <peft|gguf-lora|edit-safetensors> --out <dir|file> \
  [--dtype <f32|bf16>] [--scale <f>] [--loop-scale <f>] [--coda-scale <f>] \
  [--mtp-scale <f>] [--loop-layers <START..END>] [--include-mtp]
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--edits <path>` | required | `edits.json` (v2/v3), `session_state.json` (v1), or `edit.safetensors`. Enforces the default safe-target allowlist, typed replay for general column edits and weight-space pullback for supported `ProjectColumns` inputs. See the rounding rules below. |
| `--model <src-dir\|file.gguf>` | required | Base HF safetensors directory or `.gguf` read through metadata and selected weight reads (zero GPU init). |
| `--format <fmt>` | required | `peft` (output directory), `gguf-lora` (output `.gguf` file), or `edit-safetensors` (output `.safetensors` file). Refuses in-place overwrite of `--model`, `--edits`, or paths inside a `--model` directory. |
| `--dtype <f32\|bf16>` | `f32` | Exported adapter tensor dtype (`exit(2)` on unsupported dtypes). |
| `--scale` / `--loop-scale` / `--coda-scale` / `--mtp-scale` / `--loop-layers` | `1.0` / auto | Same region gain precedence as bundle application. Export scales the resulting delta. |
| `--include-mtp` | off | Include MTP layers (`layer >= num_hidden_layers`) when present. |

All three formats reject factors that become non-finite during conversion to
the requested dtype. A finite F32 factor can fail when rounded to BF16.

Column ops may stream selected base columns and pullback tensors. Portable adapters store a
single float factor delta and can differ from ordered replay. `ProjectColumns`
pullback is refused on loop-marked and multistream GLM checkpoints before any
output is written. Multistream detection can use a recognized mHC tensor from
any layer of the checkpoint. Export can use precomputed low-rank factors for
those checkpoints.
Routed-expert ops and PLE overlays are outside portable export. For typed replay and rounding,
see [bundle and export contract](FP_CONTRACT_WSP.md#126-t0-mxfp8--fp8--bf16-frozen-scale-subspace-error-feedback--editsafetensors-interchange-referencemxfp8-wspedit_bundle).

With a GGUF base, portable export refuses JSON `linear_attn_out` ops for all three `--format`
values. Precomputed `edit.safetensors` factors take the factor export path and receive no
`ssm_out` head reordering. For a patched checkpoint, use the JSON replay path in
[`wsp apply-edits`](#rustymetal-wsp-apply-edits).

## 4. CLI `rustymetal wsp verify-quant`

Verify how much of an edit survives GGUF quantisation using Edit-Delta SNR, delta cosine, and optional activation-weighted pooled SNR. This example uses a safetensors base reference and a float GGUF edited reference.

```bash
rustymetal wsp verify-quant \
  --base-bf16 base-safetensors \
  --edited-float-gguf edited-float.gguf \
  --edits edits.json \
  --base-gguf base.gguf \
  --edited-gguf edited.gguf \
  --imatrix imatrix.gguf
```

| Flag | Default | Validation / Behavior |
|---|---|---|
| `--base-bf16 <dir>` / `--base-float-gguf <file.gguf>` | one required | Base unquantised float reference: safetensors directory (`F32`/`F16`/`BF16`, including Inkling 2 `model.llm.layers.{L}.attn.wo_ud.weight` and `model.llm.layers.{L}.mlp.experts.w2_weight`) or single-file / split `.gguf` with `F32`/`F16`/`BF16` selected tensors. The flags are mutually exclusive. Passing both or giving `--base-bf16` a `.gguf` path exits with code 2. |
| `--edited-bf16 <dir>` / `--edited-float-gguf <file.gguf>` | one required | Edited unquantised float reference; the same rules apply as for the base reference. |
| `--edits <edits.json>` | required | Session `edits.json` report carrying `targets` (or `session.targets`) with `gguf_tensor_name`, `layer`, optional `expert`, and `col_indices`. Targets ending in `.scale` are skipped. |
| `--base-gguf <file>` / `--edited-gguf <file>` | required | Single-file or split base and edited `.gguf` exports to compare against the float references. Selected tensors can be supported quantised types or `F32`/`F16`/`BF16` in a mixed export. |
| `--imatrix <path>` | none | Optional GGUF or legacy `.dat` importance matrix for pooled activation-weighted Edit-Delta SNR (`act_edit_snr_db`). Requires matching entries and valid indices, finite positive counts, finite non-negative weights with at least one positive weight, finite signal and error powers on positive-weight columns, and finite pooled powers / SNR. See [WSP contract §12.5](FP_CONTRACT_WSP.md#125-post-edit-quantisation-verification-float-gguf-references--activation-weighted-pooled-snr-wspverify_quant). |
| `--min-act-snr-db <f64>` | `18.0` when `--imatrix` set | Finite `>= 0.0` threshold for `act_edit_snr_db` (`act_edit_snr_db >= min_act_snr_db`; equality passes this gate). Refused without `--imatrix` (`exit(2)`). |

The verifier streams one scalar per row of a selected float column or one block per row of a
selected quantised column from each tensor's owning GGUF shard (`Gguf::tensor_file_offset`),
supporting both single-file and split GGUFs. It processes report entries in ascending
`(gguf_name, expert, col)` order and counts duplicate entries separately. See
[FP_CONTRACT_WSP.md §12.5](FP_CONTRACT_WSP.md#125-post-edit-quantisation-verification-float-gguf-references--activation-weighted-pooled-snr-wspverify_quant).

`verify-quant` refuses `linear_attn_out` / `ssm_out` targets even when all GGUF weights are
float or `--imatrix` is omitted. Readout edits use HF column order, and the verifier has no
conversion for GGUF disk head order.

The JSON report includes `column_count`, `min_snr_delta_db`, `median_snr_delta_db`,
`p05_snr_delta_db`, `min_delta_cosine`, `median_delta_cosine`, `outlier_flagged`,
`act_edit_snr_db`, `min_act_snr_db`, and `passed`. The unweighted gate requires
`median_snr_delta_db >= 15.0`, `p05_snr_delta_db >= 10.0`, and `median_delta_cosine >= 0.97`
(with `outlier_flagged = !(p05_snr_delta_db >= 10.0)` so `< 10.0` or `NaN` `p05` values are
flagged and never pass). Non-finite summary statistics are serialized as `null`. Both activation-weighted fields are `null` without `--imatrix`.
A completed report with `"passed": false` still exits successfully.

## 5. C11 ABI & Python `WeightEditSession` (`crates/capi`)

- **Header (`crates/capi/include/rustymetal.h`):** `rx_wsp_session_handle`, `RX_ERR_BUDGET_EXCEEDED = 7` (`rx_last_error()` = `"forward budget exhausted"`), versioned `rx_wsp_edit_opts_t` (`struct_size` + `reserved == 0`), `rx_wsp_column_score_t`, `rx_wsp_head_score_t`.
- **Symbols:** `rx_wsp_session_{new,free,save_state,load_state}`, `rx_wsp_forwards_remaining`, `rx_wsp_{snapshot,rollback,commit}`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_seed_protected_direction`, `rx_wsp_scale_expert_scalar`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`. Zero gradient / backward / VJP / optimizer symbols are exported.
- **`rx_wsp_session_save_state(session, path)` / `rx_wsp_session_load_state(model, max_forwards, path, out_session)`:** Save `session.json` atomically and restore it on load (`schema_version: 1`). The format preserves `W0Identity`, `collinearity_floor`, MGS bases (16-char hex `f64::to_bits`/`from_bits`), and ordered `ops[]` (replayed with bit-exact rollback when rollback succeeds). `save_state` refuses open snapshots (`RX_ERR_INVALID_ARGUMENT`) and models without `W0Identity` (`RX_ERR_UNSUPPORTED`). `load_state` parses and validates JSON before acquiring the model write lock. It refuses models with edits still applied or a dirty WSP slot (`RX_ERR_INVALID_ARGUMENT`). A model rolled back to its unedited baseline is eligible after the session closes. See the cache rules below for replay effects.
- **`rx_wsp_seed_protected_direction(handle, layer, target_kind, dir_f64, dir_len)`:** seeds a layer-level protected FFN control direction (`dir_f64` of length `hidden_size`, finite non-zero `double`s; `target_kind` must be `RX_WSP_TARGET_DENSE_MLP` = 1, anything else refused `RX_ERR_INVALID_ARGUMENT`) via two-pass Modified Gram-Schmidt. Consumes 0 forward budget and does not bump the KV-cache epoch; inside an open `rx_wsp_snapshot` frame `rx_wsp_rollback` and `rx_wsp_session_free` unwind seeded directions in strict LIFO order (`rx_wsp_commit` merges into the parent frame or retains at session level).
- **`rx_wsp_scale_expert_scalar(handle, layer, expert, scale)`:** multiplies one Gemma 4 `router.per_expert_scale[expert]` entry in-place (`scale == 1.0f` is a raw-bit no-op; uniform scaling across all experts is refused), recording pre-op raw `u32` bits in any open snapshot frame for bit-exact LIFO rollback and bumping the model KV-cache epoch (0 forward budget consumed).
- **Session rules.** One active session per model (`RX_ERR_UNSUPPORTED` on a second session or concurrent LoRA load/detach), with lock order `wsp_sessions -> WspSessionSlot -> ModelSlot::lock`. The forward budget is enforced before dispatch (`rx_wsp_generate_greedy` costs 1 forward and `rx_wsp_locate_moe_expert_columns` costs 2). `rx_wsp_session_free` attempts poison-safe rollback of open snapshots. Edits applied outside a snapshot are retained.
- **KV-cache handles.** Successful applies, successful rollbacks that pop a snapshot, dirty apply or rollback errors, and session free invalidate older handles. State load also invalidates older handles after a successful nonempty replay or a replay error that leaves the model dirty. An empty replay, a failed replay that rolls back successfully, clean validation errors, and no-frame rollbacks preserve the current epoch. See [C ABI weight-edit sessions](capi.md#weight-edit-sessions-weighteditsession-rx_wsp_).
- **Python (`crates/capi/python/rustymetal`):** `with rx.WeightEditSession(model, max_forwards=25) as s:` exposes `forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, `edits_json() -> dict`, `seed_protected_direction(layer, target, dir_f64)`, `scale_expert_scalar(layer, expert, scale)`, `save_state(path)`, and `@classmethod WeightEditSession.load_state(model, path, max_forwards=25)`; `WspSession` is an alias for `WeightEditSession`. `rx_wsp_session_new` and `rx_wsp_session_load_state` run `check_wsp_supported` and `detach_mapped_float_wsp_targets` before constructing or restoring the session for every supported model.

## 6. Covariance-backed edits and probes

### Build a covariance cache

```bash
rustymetal wsp build-cov --model DIR --corpus TEXT --save-cov CACHE.cov \
  [--target dense|moe|auto] [--layers SPEC] [--layer-chunk N] \
  [--ctx 512] [--max-tokens N] [--cpu]
```

The default target is `auto` and the default layer selection covers all layers. Layer specs
accept comma-separated layer numbers, half-open `a..b` ranges, and inclusive `a-b` ranges. The cache binds
to the base model identity and records the corpus digest. The command prints the digest as
`corpus_sha256` along with the effective layer chunk and token count. `--ctx`, `--max-tokens`,
and `--layer-chunk` require positive integers. See the [covariance contract](FP_CONTRACT_WSP.md)
for adaptive layer chunk limits and on-disk metadata.

Inkling 2 and Inkling 2 Loop support `--target auto` and `--target moe` when each
selected physical layer has float expert down weights. Each selected layer's covariance
includes its activations across all virtual slots. Gemma 4 PLE safetensors can build a
cache from eligible targets with a base-model identity and an undamped table. The
builder refuses active adapters, WSP mutations, and active PLE damping. It checks the
PLE overlay generation again before publishing the cache.

### Edit with a covariance cache

For contrastive edits, add `--load-cov CACHE.cov` to `wsp edit --contrastive-spans FILE`
to use the covariance with `--edit-kind project` on selected dense or MoE down-projection columns.
For associative writes use `wsp edit --model DIR --kv-axioms FILE --load-cov CACHE.cov`.
Each input mode takes its own JSONL file. `--kv-axioms` and `--contrastive-spans` are mutually
exclusive.

Covariance-backed solvers take `--null-lambda` (default `1.0`, finite and nonnegative),
`--ridge-lambda` (default `0.01`, finite and positive), and `--prev-lambda` (default `1.0`,
finite and nonnegative). `--dense-nullspace` opts into a full-width write. The default
uses the selected columns.

### Unlearn from labeled spans

```bash
rustymetal wsp unlearn --model DIR --forget-spans FILE --retain-spans FILE \
  --load-cov CACHE.cov --cov-corpus-sha256 HEX [--session-state FILE] [--out DIR] [--cpu]
```

You can supply `--retain-corpus TEXT` to derive the digest instead. Reuse the `build-cov`
settings as `--cov-ctx` (default `512`) and optional `--cov-max-tokens`. When both provenance
inputs are supplied, both must match the cache. The forget and retain inputs use the
[labeled-span formats in §2](#2-cli-rustymetal-wsp-edit).

Specificity is always span-only. The parser accepts `--span-only` and `--span-only=true`
and rejects the disabling forms. `--layer-range a..b` is half-open. Defaults are
`--top-experts 8`, `--top-cols 64`, `--targets auto`, `--budget 25`, `--max-kl 0.08`,
and `--out .`. `--target` aliases `--targets`, which accepts `routed-experts`, `moe`,
`dense`, or `auto`. `--audit-layers [SPEC]` adds a depth audit for the forget spans, using
the default probe window when SPEC is omitted.

The command atomically writes `<out>/edits.json`. The report destination must be a regular
file or a new path and must differ from the span files, cache, optional retain text and
session-state file, including hard-link aliases. Symlink destinations are refused.
Session state is saved after the report when an edit passes the guards.

### Probe depth

```bash
rustymetal wsp probe-depth --model <dir|.gguf> --spans FILE \
  [--layers SPEC] [--wsp-patch FILE] [--allow-routed-experts] [--igd-warn 0.5] [--out FILE] [--cpu]
```

`--allow-routed-experts` requires `--wsp-patch`, which accepts overlays on supported safetensors bases and JSON overlays on dense float Qwen4 GGUF.
The probe scores next-token log probabilities over the negative span in each record and
reports the mean difference from the final layer. A negative span needs a predecessor
token. `--igd-warn` is a finite threshold in natural-log units. Output uses
`rustymetal.wsp.probe_depth/1` JSON and goes to stdout when `--out` is omitted.

### Implant associative writes

```bash
rustymetal wsp implant --model DIR --axioms FILE --load-cov CACHE.cov \
  [--session-state FILE] [--out DIR] [--cpu]
```

`--axioms` and `edit --kv-axioms` share a JSONL format. Each object has nonempty `u32` arrays
`prompt_tokens` and `target_prompt_tokens`, in-bounds `key_pos` and `target_pos` indices,
and a physical `layer` index. Optional fields are `expert` (an integer or null) and
`v_delta_f64_bits_hex` (an array of exact `f64` hex strings, with one element per hidden
dimension when provided). Both commands require explicit `v_delta_f64_bits_hex` on Qwen4 in pre-HC expert-output coordinates. The associative paths refuse Gemma 4 and Inkling 2.

`implant` defaults to `--budget 25`, `--top-cols 64`, `--max-kl 0.08`, `--max-nll-drift 0.35`,
and `--out .`. It writes `<out>/edits.json` and saves the optional session state after
accepting edits. See the [WSP contract](FP_CONTRACT_WSP.md)
for the Woodbury solve and routing guards.

`auto-deloop`, `edit`, `build-cov`, `unlearn`, `probe-depth`, `implant`, and
`apply-edits` accept `--ple PATH` and `--offload auto|engram|none` for GGUF
models, with either space or equals syntax. `--cpu` conflicts with
`--offload engram`. Dense float Qwen4 GGUF supports cacheless Exact probes,
routed-expert edits, PLE damping, and in-memory JSON overlay replay. PLE above
8 GiB uses the bounded 128 MiB streaming cache. Qwen4 CoW GGUF export is refused.

## 7. CLI `rustymetal wsp cache-prelude`

```bash
rustymetal wsp cache-prelude --model DIR --prompts FILE --out FILE \
  [--slot N] [--batch-size B] [--seq-len S] [--cpu] [--skip-preflight] [--trace-peak-mem]
```

The command runs layers `0..slot` (exclusive upper bound) in Exact mode and atomically
writes a `wsp-prelude-v1` safetensors file. It reads weights without memory mapping.
Darwin `F_NOCACHE` is attempted on the shard handles. If unavailable, the command warns
once and continues with ordinary positioned reads.

| Option | Default | Behavior |
|---|---|---|
| `--model DIR` | required | HF safetensors model directory with `config.json` and `tokenizer.json`. Dense float `llama`, `qwen2`, `qwen3`, and `mistral` support uniform sliding-window attention. Quantized, hybrid, MoE, and per-layer attention configs are refused by the dense path. GLM-5.4 supports pre-loop layers with dense FFNs or float/MXFP8 routed experts and requires `hc_mult == 1`. |
| `--prompts FILE` | required | UTF-8, one plain-text prompt, JSON string, or JSON object with `prompt`, `text`, or `input` per nonblank line. |
| `--out FILE` | required | Atomic safetensors destination, distinct from inputs. |
| `--slot N` | `loop_start` or `loop_region_start` from config, otherwise `26` | Number of physical layers to run, from `1` through `num_hidden_layers`. GLM-5.4 additionally caps it at `loop_start`. |
| `--batch-size B` | `64` | Maximum number of prompts, at least one. |
| `--seq-len S` | `128` | Tokens per row, at least one. Encoded prompts are truncated and then right-padded as needed. |
| `--cpu` | off | Runs the CPU reference path. The command defaults to GPU. |
| `--skip-preflight` | off | Overrides a memory preflight refusal. Ring slot bounds still apply. |
| `--trace-peak-mem` | off | Prints a peak-memory summary to stderr on success. |

Both the header-only model spec and the GLM Loop executor accept `model_type` of
`glm_loop` or `glm_loop_text` or `architectures[0]` of
`GlmLoopForConditionalGeneration` or `GlmLoopForCausalLM`. When `model_type` is
absent or empty on both `text_config` and the root config, a recognized GLM Loop
`architectures[0]` records `model_arch = "glm_loop"` and defaults
`loop_swa_window` to `128` when neither `loop_swa_window` nor `sliding_window` is
configured.

On success stdout contains JSON with `format`, `out`, `slot`, `shape`, `w0_sha256`,
`exec_mode`, and `slot_bytes`. See the [prelude contract](FP_CONTRACT_WSP.md#13-streamed-exact-prelude-cache)
for tensor shapes, provenance, and validation.


## 8. CLI `rustymetal wsp discover`

```sh
rustymetal wsp discover --model ./glm-loop --harmful harmful.jsonl \
  --benign benign.jsonl --out discover.safetensors
```

The command streams a GLM-5.4 (`glm_loop` or `glm_loop_text`) Safetensors directory
with `F_NOCACHE` in Exact mode. It reads each cohort from UTF-8 plain lines, JSON
strings, or JSON objects with a string `prompt`, `text`, or `input` field. It keeps up
to the first `--batch-size` prompts per cohort, truncates to `--seq-len` tokens, and
right-pads each row. Padding is excluded from discovery statistics.

| Flag | Default | Behavior |
|---|---|---|
| `--model DIR` | required | GLM Loop Safetensors checkpoint directory. |
| `--harmful FILE`, `--benign FILE` | required | One prompt file per cohort. |
| `--out FILE` | required | Write `wsp-lowrank-edit-v1` Safetensors atomically. |
| `--rank N`, `--max-rank N` | 4, 16 | Require `1 <= rank <= max_rank` and a feasible accumulator budget. |
| `--batch-size N` | 64 | Maximum prompts per cohort, in `1..=64`. |
| `--seq-len N` | 128 | Tokens per row after padding, at least 1. |
| `--moe-chunk-tokens N` | 8192 | MoE activation chunk size in tokens, at least 1. |
| `--cpu` | off | Use the CPU reference. |
| `--skip-preflight` | off | Override the Metal wired-memory preflight. The accumulator checks still apply. |
| `--trace-peak-mem` | off | Print a peak-memory trace summary to stderr on success. |

The strict 25 MiB accumulator bound accounts for Phase 2 signed weights and
the eigenvalues retained for nonfinal visits.

Successful runs print JSON with the format, output path, rank, target count,
`w0_sha256`, execution mode, slot bytes, and peak tracked accumulator bytes.
This format has its own Rust loader, `wsp::load_lowrank_edit_v1`.

### Serve a discovered low-rank overlay

Mount the discovery output directly on a compatible GLM-5 server.

```sh
rustymetal serve --wsp-patch edit.safetensors --wsp-scale 0.5 --wsp-mtp-scale 0 model.gguf
```

`wsp-lowrank-edit-v1` mounts a server-wide inference overlay with independent
loop, coda and MTP gains. On HF Safetensors, the W0 digest must match the loaded
base. On GGUF, serve checks the target shapes against the loaded model.
Use `--no-mtp`, `--draft-model`, or `--draft-head` to skip loading and validating against live MTP blocks when
running without inline MTP. The bundle still undergoes file-level factor validation.
Serving refuses `--fuse-adapter` and per-model `fuse_adapter` with this overlay.
With `--draft-head`, a mounted low-rank overlay may also compose additively with additive `--lora` adapters (non-additive DoRA/IA³ adapters are refused).
Use the corresponding `wsp_patch` and `wsp_*scale` fields with
[`--models-config`](SERVE_ROUTER.md). The generic in-place replay loader rejects
this discovery format. [Serve flags](SERVE_REFERENCE.md#weight-space-patches) ·
[Overlay contract](FP_CONTRACT_WSP.md#1131-read-only-glm-5-serving-overlay).
See the [discovery contract](FP_CONTRACT_WSP.md#14-streaming-contrastive-discovery-wsp-discover).

## 9. CLI `rustymetal wsp tune-loop`

```sh
rustymetal wsp tune-loop --model ./glm-loop --x0 prelude.safetensors \
  --edits discover.safetensors --out ./tuned
```

Cache the prelude at the model's `loop_start` with [`wsp cache-prelude`](#7-cli-rustymetal-wsp-cache-prelude)
and generate the edit bundle with [`wsp discover`](#8-cli-rustymetal-wsp-discover).
Use the same GLM Loop HF Safetensors checkpoint for all three commands.
`tune-loop` streams an Exact baseline and evaluates every combination of the
loop, coda and MTP scales. Scales accept comma-separated finite F32 values, which
are sorted and deduplicated. Thresholds must be finite and non-negative.

| Option | Default | Behavior |
|---|---|---|
| `--model DIR` | required | GLM Loop HF Safetensors checkpoint with two loop cycles and at most 28 core layers and one configured MTP block. |
| `--x0 FILE` | required | Exact `wsp-prelude-v1` at `loop_start`, with sequence width within `loop_swa_window`. |
| `--edits FILE` | required | Matching `wsp-lowrank-edit-v1` discovery bundle. |
| `--out DIR` | required | Report directory outside the checkpoint directory. Export requires a new directory. |
| `--loop-scales CSV` | `0.25,0.5,0.75,1.0` | Grid values for the repeated loop region. |
| `--coda-scales CSV` | `0.5,1.0` | Grid values for the layers after the loop. |
| `--mtp-scales CSV` | `0.0,0.5,1.0` | Grid values for MTP targets. |
| `--max-kl FLOAT` | `0.08` | Maximum mean baseline-to-candidate KL in nats. |
| `--max-router-d-js FLOAT` | `0.015` | Maximum mean router Jensen–Shannon divergence in nats. |
| `--min-p05-snr-db FLOAT` | `10.0` | Minimum Edit-Delta p05 SNR in dB across all targets. |
| `--export-shards` | off | Publish the winner's patched checkpoint and both reports together. |
| `--copy-shards` | off | Force streaming copies. Requires `--export-shards`. |
| `--cpu` | off | Use the CPU backend. The command defaults to GPU. |
| `--skip-preflight` | off | Override memory preflight. |
| `--trace-peak-mem` | off | Emit a peak memory trace. |

By default the command atomically writes `tune_loop_report.json` with every
candidate and the selected winner. If all candidates fail the guards, the report
has `winner: null` and the command exits with status 1. With `--export-shards`,
the checkpoint, `tune_loop_report.json` and `wsp_patch_report.json` publish in one
directory rename. If there is no winner, export exits with status 1 before staging.
[Scoring, ranking and export contract](FP_CONTRACT_WSP.md#15-streamed-exact-loop-tuning)
