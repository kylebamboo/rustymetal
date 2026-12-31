# Serving modes, long-context benchmarks and tuning

Moved out of the README. How to pick `rustymetal serve` flags, with the measurements behind them ([flags](SERVE_REFERENCE.md), [README](../README.md)).

Measured on Apple M3 Ultra (`rustymetal serve --slots 2 --ctx-size 32768`, ~13.5k–14.1k prompt tokens, `temperature = 0.3`, `0-ULP` bit-exact GPU == CPU contract):

| Model & Checkpoint | Recommended `serve` Flags | Cold ~14k Prefill | Warm ~14k TTFT (Radix KV Hit) | ~14k `json_schema` Decode | ~14k Free-Form Prose Decode | Best Human Use Case |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--mtp=3` *(default; keep `--attn exact`)* | **430–454 tok/s** (`30.1–31.8 s`) | **0.37–0.44 s** (`13,665` cached) | **58.6–64.6 tok/s** | **56.3 tok/s** | Highest quality 35B MoE coding, tool-calling agents, and structured 10-K / RAG extraction on 48 GB+ Macs (`+39%–67%` faster than `--no-mtp`). |
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--no-mtp` *(keep `--attn exact`)* | **454 tok/s** (`30.1 s`) | **0.37–0.38 s** (`13,665` cached) | **38.7–39.4 tok/s** *(0-ULP identical tokens to `--mtp=3`)* | **40.6 tok/s** | Very high-temperature (`temp >= 1.2`) creative prose where greedy draft acceptance drops, or `--adapter` LoRA serving. |
| **Gemma 4 26B-A4B** (`Q4_0`, 13.6 GiB) | `--attn flash` | **508–552 tok/s** (`25.6–27.8 s`) | **0.38–0.41 s** (`14,096` cached) | **46.7–86.7 tok/s** | **51.8 tok/s** | Interactive RAG, arbitrary prefix edits (stateless KV slices at any token), and high-throughput JSON/chat on 24–36 GB+ Macs. |
| **Inkling 2 Mini** (`Q8_0`, 24L → 48-slot looped MoE) | `--attn flash` | **150 tok/s** (`90.1 s`) | **0.68–0.83 s** (`13,468` cached) | **17.0–19.4 tok/s** | **16.3 tok/s** | Deep multi-pass looped reasoning per parameter and repeated queries over a cached document (`132×` faster warm TTFT; `3.8×` faster cold 10-K wall time than `llama.cpp`). |

**Practical rules of thumb when running `rustymetal serve`:**

1. **Always prefer `response_format: {"type": "json_schema", ...}` (or `strict: true` tools) over prompt-only `"please output JSON"`:**
   Structured decoding runs **up to 1.5× faster** than unconstrained prose. It constrains tokens to the [compiled JSON Schema subset](FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset). The output token limit can leave the JSON incomplete. `rustymetal` applies grammar bitmasks directly in unified memory with **0 extra GPU dispatches**, caches compiled schemas across turns and slots via a SHA-256 `GrammarCache`, prunes non-competitive Gumbel draws in `0-ULP`, and batches deterministic schema-forced token chains (`": "`, required keys, closing braces) in a single forward pass without evaluating `lm_head` at intermediate forced tokens.
2. **Keep `--mtp=3` (default) on Qwen4 for JSON, tools, code, and normal chat (`temp <= 0.8`); pass `--no-mtp` only for ultra-high-temp prose or LoRA:**
   Qwen4's `blk.40` NextN/MTP head populates its 1-layer KV cache with zero prefill penalty (`430–454 tok/s`), coalesces verification state updates, and delivers **+39% to +67%** faster `0-ULP` lossless decoding (`56.3–64.6 tok/s` vs `38.7–40.6 tok/s`). Current serving treats `3` as a configured ceiling and adapts per request to acceptance, context length, and live concurrency. Requests with an active LoRA adapter skip MTP. [MTP serving policy](SERVE_REFERENCE.md#speculative-decoding)
3. **Leave `--attn auto` (the default) on `serve` (or pass `--attn flash` on `generate`):**
   `serve` (and `bench`, `bench-{decode,prefill,long}`, `bench_matrix`, and `long-context`) now default to `--attn auto`: in `ExecMode::Fast`, `auto` automatically selects `flash` whenever the model and resolved KV config support it (`supports_flash_attention`, e.g. Gemma 4, Qwen2.5/3/3.5, Mixtral, Phi-4, standard GQA with `head_dim <= 512`) to eliminate `O(T^2)` attention score buffers, and automatically falls back to `exact` under `--exact`/`--t2`/`--cpu` or on architectures whose attention path does not use Flash (Qwen4 QSA, DeepSeek2 / V4.1, GLM-5, NemoChonk, Inkling 2, gpt-oss, chunked-iRoPE Llama 4). Explicit `--attn exact` or `--attn flash` stays fail-closed. (In the historical `--exact`/T2 table above, `--attn flash` was passed explicitly.)
4. **How to get sub-second (`0.38–0.69 s`) warm TTFT on Stateless vs Hybrid/Recurrent models:**
   - **Stateless KV models (`Gemma 4`, `Qwen2.5/3`, `Llama 3/4`, `Mistral`, `Mixtral`, `Phi-4`):** Zero prompt engineering needed — `RadixPrefixCache` rewinds or imports the exact longest common token prefix across slots at any arbitrary token boundary.
   - **Hybrid / recurrent / looped models (`Qwen4`, `Qwen3.5`, `Inkling 2`, `GLM-5`):** Because recurrent `GatedDeltaNet`, N-gram PLE conv, and looped states cannot be sliced arbitrarily mid-chunk without a checkpoint, place shared RAG documents, filings, or codebase context in the **`system` message** (or mark the boundary with Anthropic `cache_control: {"type": "ephemeral"}` / OpenAI `cache_prefix_tokens`). `rustymetal serve` automatically snapshots the exact recurrent + MTP state at that boundary (plus multi-turn/retry body anchors and learned common prefixes) so every follow-up query across any slot skips prefill in **`19–50 ms`**.
5. **Tune cooperative prefill with `--profile`.**
   - Use `auto` for the geometry-based floor and the queue-dependent ramp. Use `interactive` to pin the floor or `batch` to pin the headroom-capped ceiling.
   - Use `desktop` for the smaller prefill chunk alongside streaming decode or `team` for the two-tile policy. `code` uses the same two-tile policy as `team` and adjusts the prefix and grammar caches.
   - Use `--coop-prefill-chunk N` to pin the chunk cap during decode. With `--metrics`, track piggybacked prompt tokens and verified-token stalls. [Profile sizing and counter definitions](SERVE_REFERENCE.md#serving-profiles)

## Tier T1 tune profile

Fast GPU decoders in `serve` (single-model `apply_serve_profile` and router
`apply_serve_unified_or_legacy`), `generate`, and `bench` (`resolve_bench_profile`)
check the **unified per-checkpoint profile** (`$XDG_CACHE_HOME/rustymetal/profiles/<fingerprint>.json`,
fallback `$HOME/.cache/rustymetal/profiles/<fingerprint>.json`, or
`%LOCALAPPDATA%\rustymetal\cache\profiles\<fingerprint>.json` on Windows, `schema_version: 1`) first via
`serve::profile::unified::resolve_unified_profile_in`, falling back to legacy schema-v2
`tune_profile.json` only when no unified profile applies.

Unified profile resolution follows three trigger policies (`CalibrationTrigger`):

- **Default (`CacheOnly`):** reads a valid cached unified profile without blocking on calibration
  on a cache miss. Corrupt or mismatched files log `profile: ignoring <path> (<error>)` and fall
  back to legacy `tune_profile.json` (or static defaults).
- **`--kv-quant auto` (`BestEffortOnMiss`):** on Fast GPU (and non-`--embeddings`, non-`--paged-kv`
  on `serve`), calibrates on a cache miss and ignores calibration/write failures with
  `profile: ignoring calibration (<error>)`. If the profile's empirical KL probe rejected sealed
  TQ4 (`kv_probe_mean_kl` present with `kv_quant: "none"`), `--kv-quant auto` stays dense (`none`).
- **`--autotune` / `--recalibrate` (`Strict`):** `--autotune` calibrates and caches on a cache
  miss; `--recalibrate` forces fresh bounded calibration and atomic overwrite (both fail closed on
  I/O or target errors). Bidirectional encoders refuse `--autotune` and `--recalibrate`
  (`--autotune / --recalibrate does not apply to a bidirectional encoder model`).

In `serve`, single-model `--fuse-adapter DIR` and router `models[].fuse_adapter` use
`CacheOnly` even with `kv_quant = auto`. Fusion refuses explicit `--autotune` or
`--recalibrate` (router `autotune` or `recalibrate` on that model) and suppresses cached
inline MTP and pruned draft-head settings.

In `serve`, `generate`, and `bench`, under `--exact`, `--t2`, `--cpu`, `--no-tune-profile`, or
`--no-autotune` (even when combined with `--autotune` or `--recalibrate`), unified profile
resolution is silently bypassed with **zero disk I/O** (`UnifiedProfileMode::enabled() == false`)
and static Tier T1 defaults stay active. (`rustymetal tune` instead refuses `--recalibrate`
combined with `--no-tune-profile` or `--no-autotune` with exit `2`.)

When a unified profile applies, stderr prints `profile: hit <path> (...)` or
`profile: calibrated in <ms> ms -> saved <path>`. `serve` applies `t1_thresholds` and merges
`kv_quant`, `kv_sparse_top_k`, `kv_sparse_delta`, `attn`, and `slots` via
`apply_unified_profile_overrides` (plus `spec_k`, `prefill_chunk`, `profile`, and
`pruned_draft_head` from `serve_knobs`), except under `--embeddings` or `--paged-kv` where only
`t1_thresholds` apply. `generate` and `bench` apply `t1_thresholds`, KV quant/sparse/delta, and
`attn` (plus `prefill_chunk` on `generate`). Explicit CLI flags and `--models-config` fields always
win; `--low-mem` blocks cached KV/sparse/attn/slots/prefill settings, active draft/MTP or
`--context-shift` blocks auto TQ4 and auto sparse, and explicit `--[no-]kv-tq4-protect-boundaries`
(or `bench --share`) blocks auto sparse.

### Legacy `tune_profile.json` fallback

When no unified checkpoint profile applies, Fast decoder `serve`, `generate`, and `bench` look for
a matching legacy `tune_profile.json`.
The cache path is `$XDG_CACHE_HOME/rustymetal/tune_profile.json`, falling back to
`$HOME/.cache/rustymetal/tune_profile.json` (or `%LOCALAPPDATA%\rustymetal\cache\tune_profile.json`
on Windows; Windows requires an absolute per-user root and never falls back to CWD). The regular JSON file has a 4 MiB
limit. The root must contain `"schema_version": 2` and an `entries` array.
Schema v1 triggers the fallback warning.

The first entry matching all eight flat key fields supplies a `t1_thresholds` object.

| Fields | Match rule |
|---|---|
| `chip_name`, `gpu_cores`, `wired_ram_bucket_gib` | Current host. Wired memory rounds to the nearest bucket in `{24, 48, 72, 96, 192, 384}` GiB, with `0` for unknown. |
| `macos_build`, `rustymetal_git_sha` | Current OS build and binary Git SHA. |
| `topology_key` | Header-derived architecture and subkind, logical layer count, hidden width, minimum KV heads, maximum head dimension, and dominant weight class by bytes. |
| `draft_key` | Inventory identity: `none`, `inline_mtp`, or `sidecar:<shortlist>` when a draft-head sidecar is attached to the inventory. |
| `serve_profile` | Requested serving profile before cached settings apply. `generate` and Fast `bench` timing look up `auto`. |

Omitted threshold fields take their defaults. Known fields take unsigned integers within the
[dispatch bounds](FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact).
The entry may also contain a `serve_knobs` object. Each field is optional. Omitted or
null fields leave that setting to the CLI or server defaults. An invalid known field
invalidates the matching entry, including its T1 thresholds.

| Field | Accepted values | Startup rules |
|---|---|---|
| `spec_k` | `0..=4` | Sets configured MTP depth on an auto-MTP-capable base without an attached adapter. Explicit `--mtp` / `--no-mtp` and an external draft take precedence. Positive depth is skipped if TQ4-family KV is already selected; cached `0` also fences bundled GGUF MTP tensor ranges out of device weight windows and prefetch before open when depth is otherwise unspecified. |
| `kv_quant` | `none`, `tq4` | Explicit `--kv-quant`, `--kv-dtype`, or `--low-mem` take precedence. TQ4 resolves via `tq4_mode_for_model` (sealed `SealedTq4` on eligible architectures, else legacy `Tq4`), requires a compatible cache, and is skipped with MLA (DeepSeek2 / GLM-5), context shift, a KV window, active MTP, or an external draft. |
| `slots` | `1..=4` | Explicit `--slots` (including `auto`) and `--low-mem` take precedence. Gemma 4 with PLE or KV sharing accepts a cached value of `1` only. |
| `prefill_chunk` | `64`, `128`, `256`, `512`, `1024`, `2048` | Explicit `--prefill-chunk` and `--low-mem` take precedence. |
| `attn` | `exact`, `flash` | Explicit `--attn exact\|flash` (or JSON `"attn": "exact"\|"flash"`) and `--low-mem` take precedence (`--attn auto` / `"attn": "auto"` clears the explicit override so cached `attn` may still apply); `--paged-kv` (router `paged_kv: true`) skips cached `attn`. Flash requires model and resolved KV support. Draft models inherit the target attention implementation where supported. |
| `profile` | `auto`, `interactive`, `code`, `desktop`, `team`, `batch` | Explicit `--profile` takes precedence. Cached entries also accept the legacy tune aliases described below. |
| `pruned_draft_head` | `off`, `256`, `512`, `auto` | Explicit `--pruned-draft-head` takes precedence. Cached values require auto-MTP capability and are skipped with an external draft or TQ4-family KV. Enabled modes also require an RMVF table and MTP depth other than explicit or cached zero. |

Causal `--embeddings` uses the loaded thresholds and skips all serving knobs. On a
match, stderr reports `serve: applied tune_profile.json (arch=…; t1=…; serve_knobs: …)`.
The notice lists the applied settings, or `none` if no serving knob applied.

A missing file, unavailable checkpoint inventory, or no entry for the topology,
draft, and requested profile silently selects static thresholds. A host or
build mismatch for that combination, an invalid matching entry, or a read or
format error selects static thresholds with `serve: ignoring tune_profile.json entry (…); using default static T1`
on stderr. `--no-tune-profile` / `--no-autotune`, `--exact` / `--t2`, and `--cpu` bypass lookup.
Bidirectional encoder CLI paths use static thresholds.

Router admission resolves the profile for the individual model before reserving
memory and passes that same result into the load. Explicit settings from
`--models-config` take precedence over cached knobs. Each loaded decoder uses its
own thresholds during setup and coordinator work. See [router admission](SERVE_ROUTER.md).

Fast `generate` uses the matched thresholds and can apply cached
`prefill_chunk`, `kv_quant`, `attn`, and `spec_k` (including pre-open `spec_k = 0`
fencing for bundled GGUF MTP). Explicit chunk, KV,
attention, and MTP settings take precedence. `--low-mem` skips cached chunk, KV,
and attention settings. Cached Flash requires a supported model and the resolved
KV configuration after applying tuned KV settings.
Tuned MTP requires a loaded inline head and is skipped with an adapter, fused
adapter, external draft, or (for positive `spec_k`) selected TQ4-family KV. Tuned TQ4 requires a valid
model cache and is skipped with positive MTP, an external draft, or latent KV bypass.

### Generating a tune profile

Run `rustymetal tune --model PATH` to calibrate or inspect a Fast GPU profile. Start with
`--dry-run` to see the header-derived candidate count and destination before loading
weights. See the [tune flags](CLI_REFERENCE.md#99-rustymetal-tune).

`tune` measures Fast-tier schedules and exits with status `2` for `--exact`, `--t2`, or
`--cpu` because the T2 schedule is fixed.

#### Default mode: bounded per-checkpoint calibration (`profiles/<fingerprint>.json`)

Running `rustymetal tune --model PATH` without legacy hill-climber flags runs bounded
Fast GPU checkpoint calibration (`preflight::autotune::calibrate`, `UnifiedProfileStore`)
and caches one `schema_version: 1` JSON profile (4 MiB limit) per checkpoint fingerprint at
`$XDG_CACHE_HOME/rustymetal/profiles/<fingerprint>.json` (fallback
`$HOME/.cache/rustymetal/profiles/<fingerprint>.json`, or
`%LOCALAPPDATA%\rustymetal\cache\profiles\<fingerprint>.json` on Windows).

- **Zero-I/O escape hatches:** `--no-tune-profile` or `--no-autotune` (without `--dry-run`,
  `--recalibrate`, or legacy flags) resets active T1 thresholds and returns silently with zero
  config resolution, filesystem access, or model load. Combining `--recalibrate` with
  `--no-tune-profile` or `--no-autotune` exits `2` (`tune: --recalibrate cannot be combined with
  --no-tune-profile/--no-autotune`), checked after `--exact`/`--t2`/`--cpu` and `--recalibrate`
  + legacy hill-climber refusals.
- **Checkpoint fingerprint (`compute_checkpoint_fingerprint`):** hashes the schema version
  (`1`), `gpu_device_signature` (`{gpu};{gpu_cores};{wired_ram_bucket_gib};{kern.osversion}`),
  `rustymetal_git_sha`, format (`GGUF` or `SafeTensors`), `config.json` (`<= 16 MiB` for
  SafeTensors), shard count and logical shard order, each shard's file length and raw header
  bytes (capped at `64 MiB` per GGUF shard so large alignment padding is bounded), and two
  `4 KiB` `pread` samples from the first and last nonempty weight tensors (`.weight` or rank
  `>= 2`, falling back to the first/last nonempty tensor). The weight payload between the
  two sampled windows is never scanned.
- **Cache hit before load:** Without `--recalibrate`, a valid matching file prints
  `profile: hit <path> (kv=<tq4|none>, calibrated in <ms> ms)` on stderr (and the JSON
  document on stdout with `--json`) without loading model weights. Corrupt or mismatched
  files emit `profile: ignoring <path> (<reason>)` and fall through to calibration.
  Before loading weights on a miss or `--recalibrate`, the store verifies that every
  existing ancestor of the cache directory is a real directory and that any existing target
  is a regular file (refusing symlinks and special files).
- **Bounded GPU probes (`calibrate_checkpoint`):**
  1. **Schedule timing (`probe_schedules`, `60 ms` total wall-clock budget):** tests up to
     4 unique `(format, n, k)` weight shapes per lever (`m * k <= 2^20`, skipping MLX
     `Linear::Quantized`) after one warmup per alternative, promoting a threshold from
     `T1Thresholds::DEFAULT` only when one side is strictly faster by `> 10%`:
     `t1_moe_mm_min_rows` (`4` vs `32` at `max(ceil(E / 4), 12)` rows for `1..=124` experts,
     recording `moe_crossover`), `t1_gemm_min_m` (`5` vs `16` at `M = 6` for GGUF / `M = 8`
     for dense), `t1_gemm_mm64_min_m` (`24` vs `64` at `M = 32`), and
     `t1_gguf_act_mm64_min_rows` (`24` vs `64` at `M = 32` on fused equal-split GGUF
     `gate_up`).
  2. **KV codec calibration:** under a scoped `T1ThresholdsGuard`, primes 16 unquantised
     sinks, prefills three 64-token blocks (`REQUIRED_CONTEXT = 224`), and runs 16
     single-token decode steps along the unquantised arm's greedy trajectory, gating
     `SealedTq4` and then `PhaseSmooth` sparse routing (at local `SPARSE_TOP_K = 1`, not
     persisted as `kv_sparse_top_k`) at host T0 `f64` `KL(P_unquantised || Q_candidate)`
     mean `<= 0.025` nats and max single-step `<= 0.05` nats. See the
     [checkpoint profile KV calibration contract](fp-contract/kvcache.md#checkpoint-profile-kv-calibration).
- **Atomic persistence & precedence helper:** writes to a `0600` `O_NOFOLLOW` `create_new`
  temp file inside a `0700` directory, `sync_all()`s file and directory, checks `(dev, ino)`
  stability on both directory and staged file before `rename`, and prints
  `profile: calibrated in <ms> ms -> saved <path>` on stderr. The library helper
  `apply_unified_profile_overrides` merges a `UnifiedProfile` with explicit CLI flags so
  explicit flags always win and changing `kv_quant` or disabling `kv_sparse_top_k` clears
  cached dependent sparse settings. `serve` (single-model and router), `generate`, and
  `bench` all resolve unified profiles first via `serve::profile::unified` and fall back to
  legacy schema-v2 `tune_profile.json` only when no unified profile applies.

#### Legacy mode: A–B–A hill-climber (`tune_profile.json`)

Passing any of `--out`, `--ledger`, `--steps`, `--long-ctx`, `--triplets`, `--seed`,
`--ctx`, `--ctx-size`, or `--profile` selects the legacy coordinate hill-climber writing
schema-v2 `tune_profile.json` and `ledger.jsonl` (incompatible with `--recalibrate`, exit
`2`). With `--no-tune-profile` or `--no-autotune`, it prints a note on stderr, resets the
active thresholds to the static T1 defaults, and continues with the dry run or live tuning.
The live run still writes its results and preserves other valid entries when updating the
output profile.

The live evaluator tries one knob change at a time against the current configuration.
It starts with slots, then tries speculative depth, pruned draft head, attention,
KV quantisation, and prefill chunk. It then tries the Flash decode
split-K target, GEMM entry threshold, GEMM mm64 threshold, GGUF fused activation
mm64 threshold, and MoE bucket crossover. Each lever starts from the configuration
selected by the preceding levers.
`--profile` uses the serving profile names, defaults to `auto`, and seeds the stored
`profile` field. For `interactive` and `desktop`, prefill throughput is primary and
decode throughput is secondary. For `auto`, `code`, `team`, and `batch`, decode is
primary and prefill is secondary. The legacy tune names `latency`, `balanced`, and
`throughput` map to `interactive`, `auto`, and `batch` respectively and print a
deprecation note.
The timed panel uses matched prefixes of 6, 12, and 40 tokens and a long prefix
of up to 2560 tokens. An additional decode probe of up to 8192 tokens runs with
`--long-ctx` or at `--ctx >= 16384` when it can exceed the long prefix. Probes
are capped at `ctx_len - decode_steps - 8`. An explicit `--long-ctx` requires
room for more than 2560 prompt tokens after that reservation. With two decode
probes, decode throughput divides total emitted tokens by their combined decode
time. The extra probe's prefill is outside both throughput timers.
The six-token prompt targets the eligible GGUF QMV/GEMM boundary. GGUF candidates
for `t1_gemm_min_m` are `5` and `8`. The non-GGUF candidates are `5`, `8`, `12`,
and `16`. Decode-primary profiles try this lever only when effective decode
`M >= 5`. The search estimates `M` as the native batch size (one on per-slot
paths) times one plus the configured draft depth capped by the head's maximum.
The GEMM mm64 threshold uses `24`, `32`, `48`, and `64`. For GGUF
the fused activation mm64 threshold uses the same candidates. The MoE bucket
crossover `t1_moe_mm_min_rows` uses `4`, `8`, `16`, and `32` for eligible MoE
shapes; when tuned away from the default `32`, it also sets the per-expert
dual-bucket `QMV <-> QMM` crossover `m_cross` directly (otherwise `m_cross`
defaults to `4` on Apple10/M5 with M5 tensor ops active and `8` on Apple7..Apple9). The flash decode split-K target uses `128`, `256`, and `512`. The SLC
strip budget stays at zero.

The harness tries eligible KV choices `none` and `tq4`, slots `1`, `2`, and `4`
within the slot cap on models with native batched decode, and prefill chunks
`64`, `128`, `256`, `512`, `1024`, and `2048`. It prefills each slot's own KV
cache and uses native batched decode where
available, with per-slot decode on other paths. Gemma 4 with PLE or KV sharing uses
one slot. The Flash attention candidate requires a compatible architecture and KV
configuration. TQ4 requires an admitting KV capability and zero active speculative
depth.
Eligible inline MTP arms propose drafts, verify them against the target, and track
each slot's accepted prefix and rollback. Qwen 4 batches both draft proposal and
accepted-state sync as in serve. Available draft depths respect the loaded head's
maximum. The pruned-head lever requires a matching RMVF sidecar and positive MTP
depth. The output entry records the final `t1_thresholds` and `serve_knobs` for startup.

Each candidate must pass the following checks before promotion.

- **Paired throughput.** Run at least six complete A–B–A triplets. Discard triplets with
  invalid arm metrics, a thermal or power state change within the triplet or across the
  block, or control drift above 3% on either metric. Drift is
  `abs(A2 - A1) / max(A1, A2)`. Bootstrap complete valid triplets together using 1,024
  resamples and the configured seed. The 2.5th-percentile geometric mean ratios for
  primary throughput must both exceed 1.0. The secondary geometric mean ratios must
  both be at least 0.97.
- **Held-out recheck.** Run two fresh triplets. Both geometric mean primary ratios must
  exceed 1.0 and both secondary ratios must be at least 0.97. Any invalid held-out
  triplet fails the recheck.
- **Quality and watchdog.** On the greedy rollout, reject a detected shingle loop or a
  first-divergence baseline log-probability gap above 0.025 nats. The candidate must
  recall the passkey at 10%, 50%, and 90% placement. The one-second watchdog checks
  Metal allocation, process physical footprint, and system wired memory when the
  relevant counters and limits are available. Reported serious or critical thermal
  state is refused, as is reported battery power unless `--allow-battery` is set.
  An unavailable thermal or power reading alone does not cause refusal.

Before live model load, the CLI checks both output paths. Existing symlink or
non-regular targets are refused. For each path, the nearest existing ancestor of its
parent must be a real directory. The check creates no directories. Candidate decisions
are appended to the ledger as JSONL. On success the command replaces the matching
schema-v2 entry using a synced sibling temporary file and rename. Other keys from
a readable, in-limit schema-v2 profile are preserved. The new profile must fit
within 4 MiB.

## Header-only memory sizing API

`rustymetal::preflight::autotune::ModelByteInventory::from_path` reads GGUF and
safetensors metadata without mapping weight payloads or running GPU probes. It estimates
resident weights, separating host-only PLE bytes, and tracks logical loop visits, routed expert
pools, MTP/NextN weights, and attention KV and recurrent-state geometry. Attention
accounting covers Gemma 4 donor layers with distinct global and sliding-window
dimensions, GLM-5 KDA layer visits including loop repeats, and the GGUF NemoChonk
indexer cache (`4 * indexer_key_length` bytes per cached layer and token).

The inventory estimates allocated KV and per-step traffic separately. Flat KV backing
starts at a minimum of 256 rows for a nonempty context, doubles through 4,096 rows,
then grows in 4,096-row steps. Gemma 4, Muse Glimmer, and Inkling 2 model-defined SWA
rings cap those rows at `align_up(window + max(prefill_chunk, 1024), 64)`. GLM Loop
uses flat MLA backing even for its windowed bank. For DSA indexer keys, `kpool == 1`
rounds a nonempty context to the next power of two with a 64-row minimum, and
`kpool > 1` adds `floor(context / kpool)` compressed rows to the context rows.
Decode traffic caps DSA global reads at top-k and local reads at the window. It also
bills a full prefix read for the first bank of GLM Loop and context-length indexer traffic.

`solve_knobs` uses caller-supplied host facts. It takes the smaller known value of
the effective wired limit and physical RAM after reserving `max(2 GiB, RAM / 20)`.
It deducts resident weights, active sidecar weights, and caller-provided fixed bytes,
then accounts for KV backing, prefill scratch, and hybrid state and speculative
overhead. It reduces slots before shortening context, with a one-slot minimum.
It returns settings and byte estimates, including draft depth capped at four, a
split-K threadgroup target based on GPU name and minimum KV head count, a host rewind
budget for four turns, and speculative slot and context limits.

F16 is selected immediately if it fits, F16 KV plus runtime overhead takes at most
75% of the remaining pool, and F16 KV traffic is below 15% of model weight traffic.
Otherwise the solver may select eligible TQ4 if it fits and either F16 does not fit
or the KV traffic savings exceed the requested codec overhead. TQ4 requires a raw
byte estimate, caller support, and an admitting capability when the inventory has
a topology key (`model_kv_quant_cap` assigns `KvQuantCap::SealedTq4 { supports_spec_verify: true }`
to `Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`, `MuseGlimmer`, and `Inkling2` when they have
global attention layers and a supported global head dimension). MLA is ineligible. MTP or external drafting requires the explicit
`SealedTq4 { supports_spec_verify: true }` capability and at most 16 verify rows.

For `--kv-quant auto`, load-time resolution (`offload::cli::resolve_kv_at_load`) derives a
structural [`KvModelTopology`](../crates/rustymetal/src/kvcache/topology.rs) from the loaded model
(zero model-family string matching) and applies the same 75% pool-budget and 15% decode KV-traffic
thresholds once at load: ineligible models, MLA caches, and zero-global-layer models stay lossless
(`none`); on sealed-capable models, dense KV stays `none` when its total residency is strictly below
75% of the pool budget and F16 decode KV traffic is strictly below 15% of model weight-read traffic;
otherwise narrow-bottleneck (`global_kv_heads <= 12` or `global_kv_dims <= 4,096`), shared-`K=V`,
or trained-indexer topologies use `solve_auto_kv_conservative` (selecting 4-bit `SealedTq4` if it
fits, else dense `none` if dense fits, never auto-downgrading to 2-bit V), while wide independent-K/V
topologies without trained indexers use `solve_auto_kv` (`tq-k4v2`, else `tq-k3v2`, else failing
closed with `preflight: sealed KV does not fit ...`). Router pre-load admission estimates `auto`
residency from headers via `ModelByteInventory::auto_kv_candidates` and `solve_auto_kv`.

Prefill sizing tries `2048`, `1024`, `512`, `256`, `128`, and `64` in descending
order, accounting for chunk scratch and the chunk-dependent SWA backing. An optional
latency ceiling uses estimated weight and KV traffic, a sparse-expert penalty, and
caller-supplied or device-tier bandwidth. If no bucket qualifies under the latency
ceiling, the solver returns the memory-fitting minimum of 64.

`rustymetal tune` uses the solver to seed slots, KV format, prefill chunk, and draft
settings before model load in `--dry-run` and legacy hill-climber mode (and to size
watchdog limits in checkpoint calibration). The legacy live evaluator uses the requested
CLI context length. Serving startup resolves matching unified checkpoint profiles first
(`profiles/<fingerprint>.json`), falling back to legacy schema-v2 `tune_profile.json`
entries through the profile reader.

## Multi-connection profile benchmarks (`scripts/bench_serve_profiles.py`)

`scripts/bench_serve_profiles.py` measures multi-connection serving profiles and writes JSON with schema `rustymetal-serve-profiles-v1`. Each scenario repeat starts a fresh server for the selected engine. The harness tears down the server process group after each repeat.

| Scenario | Concurrency & Shape | Primary Signals |
|---|---|---|
| `coding_swarm` | Two initial streams share a calibrated prefix. Decode progress on the first stream triggers two more requests. | SSE-delta TTFT/ITL p95, overlap, shared prompt-token reuse, `piggyback_*`, `radix_trunk_mma_*` |
| `best_of_n` | `--best-of-n` streams (default 8, capped by `--slots`) share the entire prompt and use fixed distinct seeds and a positive `--best-of-n-temp`. | Aggregate output tok/s, shared prompt-token reuse, `radix_trunk_mma_*` |
| `desktop_coexist` | One foreground stream starts on a fresh slot pool. Its decode progress triggers a single wave of up to three concurrent background requests. | Foreground SSE-delta ITL p50/p95/p99/max and stalls `> 30 ms` / `> 50 ms`, `piggyback_tile_capped_total` |
| `batch_etl` | `--etl-workers` concurrent streams (default 8, capped by `--slots`) share a rubric prefix and use distinct record labels. | Aggregate output tok/s, TTFT p95, sampled process RSS |

- Keep `harness_sha` and the profile fixed when comparing server revisions. Use `--server-bin PATH --server-sha SHA` with a matching `PATH.commit` or `<target>/rustymetal-commit` stamp. An explicit binary defaults to the harness SHA when `--server-sha` is omitted. Omit `--server-bin` to use the harness checkout's commit-specific build directory. Compare profiles on the same server revision.
- Setup refusals such as dirty Git trees, busy machines, invalid options, a missing model or llama-server binary, and unverified server stamps exit `2`. `--allow-dirty` and `--skip-idle-check` override the corresponding environment guards. Dirty local builds are rebuilt and stamped with a `-dirty` suffix.
- The two wave scenarios default to `--wave-trigger-deltas 4`. They require overlap between a leading stream's first-to-last visible decode interval (at least two deltas) and the later requests' active intervals. `best_of_n` and `batch_etl` require simultaneous activity by at least two streams.
- For `desktop_coexist`, rustymetal must return a nonempty `/slots` list with every slot explicitly idle before the foreground request and at least one slot explicitly processing after the trigger, before background requests start. For llama-server, unavailable `/slots` evidence is accepted and a negative check invalidates the run. `coding_swarm` and `best_of_n` require positive prompt-token reuse unless `--no-warmup` is set. Use `--require-radix-trunk-mma` with a server build that exports `radix_trunk_mma_dispatches_total`. It requires a positive delta on those two rustymetal scenarios and invalidates them if the counter is missing.
- Client TTFT and ITL use `time.monotonic()` on visible, nonempty SSE deltas. Aggregate output tok/s uses measured wall time and requires a positive `usage.completion_tokens` count from every stream. OpenAI `cached_tokens` appears as `prompt_token_reuse_tokens`. `/metrics` yields before/after counter deltas and post-run gauges. Unavailable series are `null`, including rustymetal series in the llama-server results. Process RSS is sampled independently of server KV metrics.
- Scenario validity failures write JSON with reasons and exit `1`. A/B ratios are populated only when both engines pass scenario validation and both metrics are finite and positive.

```sh
# Measure the desktop profile on Qwen3-8B
python3 scripts/bench_serve_profiles.py --model qwen3-8b --profile desktop \
  --scenarios desktop_coexist,coding_swarm --out desktop.json

# Optional llama-server A/B using the identical SSE client contract
python3 scripts/bench_serve_profiles.py --model qwen3-8b --profile code \
  --scenarios coding_swarm,best_of_n --compare-llama-server --out code-vs-llama.json

# Offline stdlib test suite (0 GPU)
python3 -m unittest scripts/test_bench_serve_profiles.py
```
