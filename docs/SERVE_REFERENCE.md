# `rustymetal serve` HTTP server reference

Moved out of [CLI_REFERENCE.md](CLI_REFERENCE.md) §1.3 to keep each doc under the size cap. Several
models in one process: [SERVE_ROUTER.md](SERVE_ROUTER.md). KV persistence and context shift:
[SERVE_PERSISTENCE.md](SERVE_PERSISTENCE.md).

## Overview & flags

**`rustymetal serve`** (alias `server`; `examples/serve/main.rs`, `rustymetal::serve`) runs a zero-crate multi-slot OpenAI-, Anthropic-, Ollama-, & `llama-server`-compatible HTTP/SSE/NDJSON daemon sharing one `mmap`ed model in unified memory across `--slots N|auto` (`-np N` / `--parallel N`, standalone default `1`, router default `2`; `auto` = min of RAM, split-K `32 / mtp_k.saturating_add(1)` and batch caps clamped to `1..=MAX_AUTO_SLOTS` (`16`, aligned with `MAX_DECODE_BATCH` to keep per-slot non-KV scratch bounded on high-RAM machines), with the caps logged at startup; contiguous startup resolves load-time KV policy before `--slots auto` sizing — using a silent pass-1 resolution at `slots = 1` then re-resolving for final `slots > 1` when combined with `--kv-quant auto` so startup logs once — up to `16` slots per batched decode pass with continuous piggyback prefill+decode) cooperative KV caches. A Gemma 4 PLE / KV-sharing model (`E4B` / `E2B`) requires `--slots 1` in this build (batched shared-KV decode is not supported yet; `--slots auto` resolves to 1, and an explicit `--slots > 1` is refused with `Error::Unsupported`).

Multiple HTTP clients can submit requests while the active slot is busy. Additional requests queue subject to the server's ingress limits. Explicit slot settings and matching tuning profiles can select a different slot count.

Features:

- [cooperative prefill profiles](#serving-profiles) via `--profile auto|interactive|code|desktop|team|batch` (default `auto`) and `--coop-prefill-chunk N` ([tuning & multi-connection benchmarks](SERVE_TUNING.md#multi-connection-profile-benchmarks-scriptsbench_serve_profilespy))
- [unified checkpoint & T1 tune profiles](SERVE_TUNING.md#tier-t1-tune-profile) for Fast decoders in single-model and router serving (`$XDG_CACHE_HOME/rustymetal/profiles/<fp>.json`, with legacy `tune_profile.json` fallback). A matching profile can supply KV quantisation, sparse KV, attention (`exact`/`flash`), prefill chunk, and T1 thresholds; explicit CLI flags or `--models-config` fields always take precedence. Pass `--autotune` (router key `"autotune": true`) to calibrate and cache on a cache miss, `--recalibrate` (router key `"recalibrate": true`) to force a fresh bounded calibration and atomic overwrite, or `--no-tune-profile` / `--no-autotune` (router key `"no_tune_profile": true`) for static T1 defaults with zero disk I/O (also bypassed silently under `--exact`/`--t2`/`--cpu`). Bidirectional encoders refuse `--autotune` and `--recalibrate`.
- default-on pure-Rust Jinja2 subset for `tokenizer.chat_template` rendering (`--jinja` / `--no-jinja`, `--chat-template`, `--chat-template-file`, `--chat-template-kwargs`). See [Chat template limits](#chat-template-limits).
- cross-slot Copy-on-Write Radix KV prefix caching (`system` messages, `"cache_control": {"type": "ephemeral"}`, `"cache_prefix_tokens": N`, `"cache_prompt": true|false`, and automatic LCP + hybrid retry anchors), multi-turn reasoning cache policy (`--reasoning-cache-policy off|rehydrate|excise|auto`, default `auto`), `--sort-tools` schema/tool canonicalization, isolated auxiliary lane (`x-rustymetal-lane: aux`), and prefix-break diagnostics ([below](#prompt-cache-isolation-reasoning-policy--diagnostics))
- per-slot turn-boundary rewind ring for full-mode recurrent/hybrid caches (`--rewind-slots N`, `--rewind-budget-mib MIB`; [below](#kv-persistence--context-management), contract [fp-contract/kvcache.md](fp-contract/kvcache.md))
- lossless Prompt-Lookup (`M <= 4`), target-conditioned sidecar (`--draft-head PATH`, auto-detected by `--draft-model`, with `--spec-max-ctx N`), standalone draft-model (`--draft-model PATH`), and NextN/MTP (Qwen4 `blk.40`, DeepSeek2 / GLM-4.7 / GLM-5 `nextn` modules, NemoChonk inline `blk.{layers}` or external `--mtp-model PATH` sidecar; `K = 3`, `--mtp[=K]` / `--no-mtp`) speculative verification
- lazy-activated JSON Schema (`response_format: {"type": "json_object" | "json_schema"}`) & GBNF (`"grammar"`) PDA masking with forced-token batched fast-forward ([FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md))
- native tool calling (`tools` + `tool_choice` + `parallel_tool_calls`, [below](#tool-calling)), `<think>` / Mistral `[THINK]` / Muse / Gemma / Inkling `reasoning_content` splitting, the full Philox sampler chain with model-aware defaults ([below](#sampling-defaults));
- [`--wsp-patch PATH`](#weight-space-patches) replays JSON or a generic edit bundle on supported HF Safetensors bases, or mounts a read-only `wsp-lowrank-edit-v1` on GLM-5 GGUF and Safetensors. Router equivalents live in [`--models-config`](SERVE_ROUTER.md).
- `--fuse-adapter DIR` merges one PEFT / Unsloth / rustymetal LoRA/DoRA adapter into supported dense float (`bf16`/`f16`/`f32`) base weights at load. Each weight keeps its dtype, `model.adapter` is cleared, and `GET /lora-adapters` returns `[]`. Use the flag once in single-model mode, including via `rustymetal daemon start MODEL -- --fuse-adapter DIR`. For router mode, use [`models[].fuse_adapter`](SERVE_ROUTER.md#--models-config-json).
  - Preflight checks the adapter directory and regular files with no-follow opens. It accepts a JSON object in `adapter_config.json` up to `16 MiB` and validates the `adapter_model.safetensors` header. It refuses bidirectional encoders and detects quantised bases using HF quantisation metadata or the GGUF core tensor header. The merge then checks that the loaded model supports dense merge.
  - Fusion refuses `--adapter`, `--lora`, `--lora-scaled`, `--lora-init-without-apply`, `--offload-embed`, `--mtp K > 0`, `--mtp-model`, `--draft-head` (including sidecars resolved through `--draft-model`), `--autotune`, `--recalibrate`, virtual extents, `--f32-residual`, `--offload moe|layer`, and `wsp-lowrank-edit-v1`. A standalone draft model can be used. Fusion disables automatic and cached inline MTP, and profile resolution uses [`CacheOnly`](SERVE_TUNING.md#tier-t1-tune-profile).
  - [KV persistence](SERVE_PERSISTENCE.md#file-format-and-fingerprint) includes the fused adapter content tag. The [dense merge contract](FP_CONTRACT_LORA_MERGE.md#serving-load-time-fusion) describes the load and merge sequence.
- NVMe SSD offload for a single-model GGUF: `--offload auto|none|engram|moe|layer` (default `auto`; `auto` picks the highest fitting rung among `AllResident` / `HostEmbedTable`, `StreamEngramOnly`, `HybridMoePool`, `SequentialLayerDoubleBuffer`), `--offload-embed` (force host-memory gathering for an untied GGUF `token_embd.weight`), `--mem-budget BYTES` / `--mem-budget-mib N` (working-set override, either form conflicts with the router's `--memory-budget` and exits `2`), `--moe-cache-mib N`, `--pin-moe-layers L0,L1,...`, `--ple`/`--shard PATH` and `--engram PATH` (repeatable). With `-m ALIAS=PATH` / several `-m`, `--offload-embed` and `--mem-budget` / `--mem-budget-mib` exit `2`, while the remaining offload flags fail with `Error::InvalidArgument` (`offload needs a single model`). With `--models-config`, `--offload-embed` maps to `"offload_embed"` and `--mem-budget` / `--mem-budget-mib` map to `"mem_budget"`, while the other offload flags have no file equivalent (exit `2`). `--no-mmap` / `--cpu` with `engram`/`moe`/`layer` exit `2`. Offloaded MoE layers (`HybridMoePool` / `SequentialLayerDoubleBuffer`) or an `Auto` budget retry default auto-MTP to `0` drafts before opening weight windows (`GgufHeaderPlan::placement_with_mtp`), excluding bundled MTP ranges from Metal windows and prefetch unless `--mtp K` is given explicitly. Contract: [FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md);
- Sparse MoE virtual extents (single-model sparse MoE decoder only): `--extent PATH` (repeatable `.extent.gguf`), `--extent-dir DIR` (repeatable, lex-sorted `*.extent.gguf`, skips dotfiles, refuses symlinks), `--mount-staging DIR` (at most once, acquires `LOCK_SH | LOCK_NB` on `.extent.open/.lock`, requires `--slots 1`, refused on offloaded MoE layers), and `--allow-quant-transfer` (opt-in `core_compat_sha256` matching across differently-quantized Cores; requires `--extent`, `--extent-dir`, or `--mount-staging` or exits `2`). Exits `2` with `--models-config`, `-m ALIAS=PATH`, `--lora`/`--lora-scaled`/`--lora-init-without-apply`, `--fuse-adapter`, `--mtp K > 0`, `--mtp-model`, or `--mount-staging` without `--slots 1`; disables default and `tune_profile.json` inline MTP; and refuses bidirectional encoders pre-load (`extent: REFUSED: --extent applies only to sparse MoE decoder models (arch=encoder)`). Mounted extent identity folds `;extents=<sha256_16>` into `PersistConfig.model_id` for automatic `DiskPromptCache` / slot save isolation;
- `--prefetch` (read each GGUF's tensor data into the page cache in the background at load; sequential readahead for a cold first request) and `--no-mmap` (read weight files into memory instead of mapping them: no `SIGBUS` if a network or removable volume goes away, at the cost of the weights in anonymous memory and about twice the file at load); both apply to every model of a router and to `--models-config`; see [MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md);
- Positive `--kv-sinks` requires `--kv-window`. A value of `0` needs no window.
  `--kv-sparse-top-k N` opts into Fast GPU sparse decode for sealed KV or eligible Classic absorbed MLA. Sealed KV requires `--kv-quant tq4|tq-k4v2|tq-k3v2` and a non-`f32` `--kv-dtype` (defaulting to `sub16` routing and `delta=off`). Classic MLA uses its unquantised latent cache, including after the `tq4` / `tq-k8v4` bypass. `--kv-sparse-delta off|diag|phase-smooth` (default `off`; router key `kv_sparse_delta`) selects the summary logit correction mode and requires `--kv-sparse-top-k` (orphan or invalid values exit `2` pre-load). The option is refused with `--embeddings`, `--kv-window`, or explicit `--[no-]kv-tq4-protect-boundaries`. The router key is `kv_sparse_top_k`. See the [generate CLI reference](CLI_REFERENCE.md#11-rustymetal-generate-cli-reference).
  `--paged-kv` (router key `paged_kv`, default `false`) enables a shared KV pool with CoW radix reuse and two-tier LRU reclamation. It supports `--attn exact` and `--attn flash` (`--attn auto` resolves to `flash` on Fast GPU when `head_dim <= 512`, and `exact` on `--exact`/`--t2`/`--cpu`; explicit `--attn flash` requires `head_dim <= 512`) on uniform full-causal `Standard`, `MiniCpm5`, `Qwen35Hybrid`, and `Lfm2` / `Lfm2Moe` models (compacting the pool to `num_attn_layers` with per-slot recurrent `LinearState` and exact-anchor radix reuse for hybrids), plus non-PLE, non-KV-sharing `Gemma4` (`26B-A4B`, `31B`) and text-only `MuseGlimmer` (`muse-glimmer`) in dense unquantised global KV mode (pooling global layers only while keeping SWA layers in per-slot bounded dense rings sized to `paged_swa_ring_rows(W, prefill_chunk)` = `W + prefill_chunk`, 64-row aligned, defaulting chunk to `1024` when unset, with retained-ring rewind checks and exact-anchor radix reuse; `--kv-quant auto` resolves to dense on both; incompatible Gemma 4 PLE/KV-sharing, shared-K=V V2b, Muse-Glimmer dynamic RoPE or all-SWA configs with zero global NoPE layers, explicit quantised/sealed/sparse configs, header-decidable `--attn flash` `head_dim > 512` / `--kv-dtype` mismatches, and malformed Muse-Glimmer geometry are refused header-only pre-load with exit `2`), and `Llama4` GGUF models (`Scout`/`Maverick`) in dense unquantised global KV mode (`--kv-quant auto` resolves to `none`; global NoPE layers live in the paged pool while 3:1 chunked iRoPE layers hold per-slot open chunks capped at `min(C, ctx)` and dropped to `0 B` at exact `len % C == 0` chunk seams with chunk-seam radix reuse; `--attn auto` selects `exact` for chunked `C > 0` iRoPE and `flash` in Fast when `C == 0`, while explicit `--attn flash` is refused when `C > 0`; non-dense `--kv-quant`, `--kv-sparse-top-k`, dynamic RoPE, zero-global-NoPE schedules, malformed headers, and budget overflows are refused header-only pre-load with exit `2` for GGUF). On Muse-Glimmer, standalone pre-load (`precheck_muse_paged`, also honoring `--mem-budget`) and router pre-bind preload (`precheck_router_muse_paged_preload`) admission check resident weights plus checked global pool, SWA rings/gather scratch, and (strictly under `ExecMode::Exact && AttnImpl::Exact`) Exact global prefill workspace before mapping weights or binding. On Llama 4, standalone (`precheck_llama4_paged`, sharing KV reserve + effective cap with the GGUF offload planner) and router preload/dynamic load (`estimate_model_bytes_for_router_budget`) enforce the same effective working-set cap and shared MoE partition plan before mapping weights. Fast GPU `tq4`, `tq-k4v2`, and `tq-k3v2` use a raw 16-token sink and 64-token sealed pages, with optional `--kv-sparse-top-k` (enforcing `KvModelTopology::allows_v2b` on `tq-k4v2`/`tq-k3v2`). Dense and `tq-k8v4` use 256-token blocks. Exact and CPU paging also support legacy `tq4`. Cached attention tuning is skipped. The scheduler supports `aux_lane` and `POST /slots/{id}?action=erase`, and reports `"paged_kv"` in `GET /props`. It refuses `--embeddings`, unsupported `--kv-quant` (including quantised/sealed paged KV on Gemma 4, Muse-Glimmer, Llama 4, and Nemotron-H), `--kv-window`/`--kv-sinks`, `--low-mem`, `--context-shift`, `--slot-save-path`/`--cache-disk`, draft and MTP flags, `--mmproj`, residual steering, encoders, Gemma 4 PLE / KV-sharing models (`E2B`/`E4B`), and non-eligible recurrent models (such as pure-Mamba Nemotron-H or Qwen4). `/v1/rerank` answers HTTP 400.
  Text-only Nemotron-H and Nemotron-H-MoE with full-causal NoPE attention also support paged KV in
  Exact (`--exact` or `--cpu`) and Fast (Metal GPU) execution with dense storage and `--attn exact`,
  `--attn flash` (fails closed above `D = 512`), or `--attn auto` (resolving to `flash` on Fast GPU
  when `D <= 512` and `exact` above `D = 512`, with automatic T2 fallback at the selected attention
  implementation for head dimensions lacking a Fast paged kernel).
  Mamba2 state is stored separately at each exact prefix anchor. The memory check includes
  slot and radix state, staged replacements, and scan workspace sized to the serving prefill chunk.
  Quantised, sealed, or sparse KV (`"--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV"`),
  spilling, and pure-Mamba (zero-attention) models are refused before pool allocation.
  Tiered sealed-page KV spilling (`--kv-spill-dir DIR`, `--kv-gpu-pages N` default `64` when `--kv-spill-dir` is set without `--kv-gpu-pages`, `--kv-spill-kappa K` default `2`, `--[no-]spill-deterministic` default on, `--[no-]kv-spill-transcode-v2b` default on; router keys `kv_spill_dir`, `kv_gpu_pages`, `kv_spill_kappa`, `spill_deterministic`, `kv_spill_transcode_v2b`) requires `--paged-kv` with Fast GPU sealed KV (`tq4`, `tq-k4v2`, or `tq-k3v2`) and at least one of `--kv-spill-dir` or `--kv-gpu-pages` (orphan modifiers and `0`/empty values exit `2`). Evicted `(layer, page_id)` payloads spill to host RAM or `1 MiB`-aligned `F_NOCACHE` NVMe slabs (bounded open slab descriptors, drained on graceful CLI interrupt shutdown; optionally transcoding `SealedTq4` V `4b -> 2b` with zero re-rotation), fault back in batched transfers at the per-slot step barrier under a scale-free Lagrangian dual LRU controller (retiring in-flight prefetch per slot across request completion, cancellation, continuation, and prefill), emit `X-RustyMetal-Kv-Spill: <reason>;mass=<f32>;churn=<u32>;top_k=<k>;total_blocks=<b_t>` (`reason` in `kv_spill`, `ctx_shift`, `escalated_exact`; exposed via `Access-Control-Expose-Headers`, with SSE streams delaying response headers until the first post-admission event when spilling or `--context-shift` is active) on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses` (plus Prometheus `rustymetal:kv_spill_*` series below), and support `kv_spill_escalate_exact: true` on `/v1/responses` with `previous_response_id` (`escalated_exact`, bypassing prefix cache and sparse/spilled KV; `true` without `previous_response_id` returns HTTP 400).
  gpt-oss rejects a KV window or quantisation override at cache construction.
- `--low-mem` (caps the idle Metal buffer pool at `256 MiB`; uses a `512` prefill chunk unless `--prefill-chunk` is given; picks `--attn flash` when `--attn` is not given and the model is not Qwen4, Inkling 2, Llama 4 or Gemma 4 and `head_dim <= 512` (`LlamaModel::low_mem_flash`); picks `--kv-quant q8` when neither `--kv-quant` nor `--kv-dtype` is given, the cache is not flash + `--kv-window`, and the model accepts a Q8 cache; sets `--rewind-slots` to `1` and `--rewind-budget-mib` to `128` unless those flags are set; single-model mode only: refused with `-m ALIAS=PATH` / several `-m`, like `--slots auto`);
- `--loop-passes N`: clamps a single-span looped decoder (`Inkling-2`, `Nanbeige`, `GLM 5.4`) to `1..=P` passes for reduced-FLOP serving (`LlamaModel::set_loop_passes`). Validated header-only pre-load (`exit 2` on non-looped, bidirectional encoder, or out-of-range values), folded into persisted KV `model_id` as `;loop_passes=N`, and configurable per model in `--models-config` (`"loop_passes": N`);
- `--api-key` auth. When the flag is omitted, a non-empty `RUSTYMETAL_API_KEY` is used (an empty value is ignored, and a CLI key wins). `serve` does not read `config.json`. With `--models-config`, precedence is CLI `--api-key` > non-empty file `api_key` (an empty `""` or `null` is ignored) > non-empty `RUSTYMETAL_API_KEY`. `daemon` is what reads `config.json` and forwards the key only through that environment variable ([CLI_REFERENCE.md](CLI_REFERENCE.md#96-rustymetal-daemon-up-down)).

Other flags: `--host` (default `127.0.0.1`), `-p, --port` (`8080`; `0` = ephemeral), `-c, --ctx-size` (`32768`), `--prefill-chunk` (`2048`), `--max-tokens` / `-n` (`512`), `--alias`, `--attn exact|flash|auto` (default `auto`: selects `flash` in `ExecMode::Fast` when supported by the model and resolved KV config, and `exact` in `--exact`/`--t2`/`--cpu` or on unsupported models; explicit `exact`/`flash` stays fail-closed and overrides cached tune-profile `attn`, while `--attn auto` clears the override), `--fast` (Tier T1 GPU execution, default), `--exact` / `--t2` (Tier T2 bit-exact mode), `--cpu` (pure-Rust CPU reference, implies `--exact`), `--reasoning-format deepseek|auto|none` (`deepseek`), `--metrics`, `--embeddings` / `--embedding` (embeddings-only: slots forced to `0`, warmup skipped, chat / completions / messages / rerank answer HTTP 400 `"server started with --embeddings (use POST /v1/embeddings)"`; refused with `--draft-model`, `--draft-head`, `--mtp-model`, or `--loop-guard`), `--pooling auto|mean|cls|last|none` (default `auto`; causal servers accept only `last` and `mean`), and the sampling defaults `--no-arch-sampling-defaults`, `--temp` / `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty` / `--pres-penalty` ([below](#sampling-defaults)). A bidirectional encoder server refuses `--no-arch-sampling-defaults`, `--mtp-model`, `--loop-passes`, `--loop-guard`, and any of those sampling flags (`does not apply to a bidirectional encoder model`). The listener binds at startup and answers `503 Loading model` until the weights are loaded and warmed up:

```sh
rustymetal serve --host 127.0.0.1 --port 8090 --slots 4 --ctx-size 32768 --prefill-chunk 2048 --profile auto --alias my-model model.gguf
```

### Host token embeddings and bundled MTP

Standalone `serve --offload-embed` keeps an untied GGUF token table in host memory (conflicts with `--cpu`, `--no-mmap`, `--offload none`, and `--fuse-adapter`; non-GGUF, tied, or unsupported embedding types also exit `2` pre-load). In a router file,
`offload_embed: true` forces the same placement. A model's `offload_embed: false` restores automatic
placement when defaults force it. Use `mem_budget` per model or in defaults with a byte count `>= 1 MiB` or a
string such as `"48G"` (rounded down to whole MiB). The effective cap is the smallest of the per-model cap, the router's available
budget, and the usable host limit. Both settings belong in the router file when using `--models-config`.

`--no-mtp`, `--mtp 0`, `--mtp=0`, and `mtp_draft_k: 0` exclude the bundled head from weight
mapping and prefetch (and refuse `--mtp-p-min` / `mtp_draft_p_min` with `"--mtp-p-min requires --mtp K > 0"`). A matching profile that selects zero depth also excludes it when a higher
priority setting leaves the depth unspecified.

## Serving profiles

The scheduler uses `ceil = min(prefill_chunk, mem_ceiling)`. On GPU, startup headroom
below 4 GiB caps the chunk at 512 tokens, below 8 GiB at 1024, and otherwise at 2048.
CPU uses a ceiling of 2048. With active decode, the profile selects the following chunk size.

| Profile | Cooperative prefill while decoding |
|---|---|
| `auto` (default) | Uses the interactive floor unless requests are queued, an active request is non-streaming, or all slots are occupied and at least one active prompt exceeds 2048 tokens. Those cases use `ceil`. |
| `interactive` | Uses the model's floor capped at `ceil`. For MoE geometry `(E, k)`, the floor is `((32 * E) / max(k, 1)).next_power_of_two().clamp(512, 2048)`. A dense model uses 512. |
| `batch` | Uses `ceil`. |
| `code`, `team` | Use tile-slack sizing with `c = 2`. |
| `desktop` | Uses tile-slack sizing with `c = 1` when any decoding request in the eligible batch is streaming, regardless of slot index. Otherwise uses `c = 2`. |

Tile-slack sizing is `max(16, (64 * c).saturating_sub(decode_rows)).min(ceil)`.
A piggyback batch takes at most one prefilling slot and counts the sampled token and any
grammar-forced tokens for each included decode slot. The scheduler clamps the prefilling
chunk to its KV cache chunk and stops at the next prompt boundary or anchor. It suppresses
MTP, draft-model, and n-gram drafting for the piggyback batch. For standalone prefill during active decode,
the policy counts one decode row per active slot that has finished prefill.
Standalone cooperative prefill with Classic MLA sparse decode evaluates any newly
sealed page metadata alongside the contiguous latent store at each chunk boundary.
[Classic MLA sparse KV contract](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)

With no active decode the policy uses `ceil`. Setting `--coop-prefill-chunk N` overrides
the sizing policy with `min(prefill_chunk, max(1, N))` during decode and `prefill_chunk`
otherwise, before any slot limit. Bidirectional encoders reject a non-`auto` profile or
any cooperative chunk override. Decoder `GET /props` reports the configured `profile`.

When a decoder engine starts with `code`, its RAM Radix cache can hold 32 entries with
a byte budget of one quarter of estimated headroom, capped at 8 GiB and floored at 128 MiB.
Below 8 GiB of headroom the ordinary Radix budget also caps the value before the floor
is applied. Startup sets the process-wide grammar LRU capacity to 128 (initially 64) and
attempts to prewarm the built-in `json_object` grammar. The drafting paths use their usual
configuration for every profile.

### Shared radix KV trunks

For eligible uniform GQA models with a full, unquantised native-F16 KV cache, a reusable
radix prefix of at least 128 tokens can occupy one shared allocation per K/V plane, with
new K/V rows in each slot's private tail. On the Fast GPU path, a group of 2 to 16 slots with
the same trunk view can use split-K MMA at head dimensions 64, 128, and 256 and at least 16
query rows per KV head across the group, including GQA expansion. For an F32 activation
model whose cache otherwise defaults to BF16, `--kv-dtype f16` selects the eligible store
dtype. [Cache layout](fp-contract/kvcache.md#shared-radix-kv-trunk) · [Attention contract](fp-contract/attention.md#fast-split-k-radix-trunk-mma-radix_trunk_t1metal-t1-only)

### Prefill and decode metrics

With `--metrics`, `GET /metrics` exposes these `rustymetal:` series.

| Series | Type | Meaning |
|---|---|---|
| `piggyback_steps_total` | Counter | Batched forward attempts that include a prefill chunk. |
| `piggyback_prefill_tokens_total` | Counter | Prompt tokens submitted in those chunks. |
| `piggyback_tile_capped_total` | Counter | Chunks shortened by tile-slack sizing after slot and prompt-boundary limits. |
| `decode_stalls_gt30ms_total`, `decode_stalls_gt50ms_total` | Counter | Verified token intervals strictly above 30 ms or 50 ms, respectively. The first token initializes the timer and stop tokens do not contribute. An interval over 50 ms increments both counters. |
| `radix_trunk_mma_dispatches_total` | Counter | One increment per encoded Radix-Trunk MMA attention operation. |
| `radix_trunk_queries_batched_total` | Counter | Sum of query rows per KV head after GQA expansion, `sum_s query_rows_s × gqa_ratio` per MMA operation. |
| `radix_trunk_kv_bytes_saved_total` | Counter | Estimated avoided K/V reads in bytes, `(slots - 1) × 2 × kv_heads × trunk_tokens × head_dim × 2`. The factors of two account for K and V and for F16 bytes per element. |
| `radix_trunk_resident_bytes` | Gauge | Deduplicated backing-buffer bytes for live shared trunks. |
| `rustymetal_prefix_breaks_total{reason="..."}` | Counter | Prefix-divergence diagnoses at chat admission across `none`, `system`, `tools`, `reasoning_stripped`, and `history_edit` (note underscore prefix; exported in both single-model and router `/metrics`). |
| `rustymetal_loop_guard_triggers_total{reason="..."}` | Counter | Loop-guard interventions across `thought_cycle`, `effort_budget`, `max_tokens_reserve`, and `dup_tool_call` (note underscore prefix; exported in both single-model and router `/metrics`). |
| `kv_spill_events_total` | Counter | Requests or steps emitting `X-RustyMetal-Kv-Spill` (`kv_spill` or `ctx_shift`). |
| `kv_spill_page_ins_total`, `kv_spill_page_outs_total` | Counter | Cold sealed KV pages faulted in from / evicted to the host/NVMe spill arena. |
| `kv_spill_transcoded_v2b_total` | Counter | Evicted `SealedTq4` pages transcoded `V4 -> V2` on spill. |
| `kv_spill_escalated_exact_total` | Counter | Turn-boundary lossless `ResponseStore` exact recalls (`kv_spill_escalate_exact: true`). |
| `kv_spill_bytes` | Gauge | Live bytes held in the host/NVMe KV spill arena. |
| `vision_loaded` | Gauge | Whether the vision projector is currently resident (`0` or `1`; also exported by standalone bidirectional encoders). |
| `vision_resident_bytes` | Gauge | Logical bytes of resident vision projector weights (excluding cached image rows; also exported by standalone bidirectional encoders). |
| `vision_loads_total` | Counter | Successful vision projector loads (also exported by standalone bidirectional encoders). |
| `vision_evictions_total` | Counter | Idle vision projector evictions (also exported by standalone bidirectional encoders). |

The unlabelled radix-trunk series are process-wide. The router also exports the
corresponding series for each loaded model's scheduler. [Router metrics](SERVE_ROUTER.md#telemetry)

## Chat template limits

The parser limits template block and expression nesting to 64. Each render starts with a fresh
evaluation budget and stack. Rendering allows up to 32 MiB of UTF-8 output and 5,000,000
evaluation steps, with a macro recursion limit of 64 and an expression evaluation depth limit
of 256. The engine caps `range()` at 262,144 items and checks the same size bound for
list concatenation, tuple concatenation and list repetition. The `indent` filter caps the width
or prefix at 1,024 spaces or bytes respectively, and `tojson` caps indentation at 1,024 spaces.
[Evaluator](../crates/rustymetal/src/tokenizer/jinja/eval.rs),
[value limits](../crates/rustymetal/src/tokenizer/jinja/value.rs),
[filters](../crates/rustymetal/src/tokenizer/jinja/builtins.rs)

For finite numeric operands, Jinja floating-point `%` returns a remainder with
the divisor's sign, including signed zero. A zero divisor raises `modulo by zero`.

## Image and audio input (`--mmproj`)

`-mm` / `--mmproj PATH` is repeatable. Each file is classified (`mmproj::classify_and_validate_with_image_limits`). Supported vision projectors are `qwen3vl_merger` (Qwen4 / `qwen4exp`, compatible standard causal stacks, and compatible BERT-family encoder embeddings), `gemma4v` (Gemma 4), `muse-glimmer-1.5` (Muse Glimmer 1.5), `pixtral` (Mistral Small 4 / `mistral4` and NemoChonk / `nemochonk`), and `llama4` (Llama 4 Scout / Maverick). The only supported audio projector type is `qwen2.5o` (on compatible standard causal stacks and compatible BERT-family encoders). Any other projector type, or a projection width that is not the model `hidden_size`, is refused at startup. On compatible hosts, startup attaches the configured vision and audio towers by validating metadata and single/split-shard tensor bounds from unmapped GGUF headers (`gguf::read_split_tensor_header` + `vision::weights::HeaderWeights`), keeping request planning and token-count checks weight-free, and materializing projector weights lazily on the first vision or audio encode via retryable single-flight loading (failing closed if, after eager reload and reapplying any vision token limits, the compared `VisionConfig` or `AudioConfig` plus positional row count differs from attach). For standalone causal startup admission, `MediaStore::projector_reservation` counts each attached modality's materialized logical tensor bytes from `HeaderWeights` (including dense `F32` widening, quantized tensor byte sizes, and generated `F32` tensors such as Whisper sinusoids, even when vision and audio share one GGUF file) plus `256 MiB` (`DEFAULT_MEDIA_BUDGET`) per reserved modality. `--allow-mmproj-mismatch` overrides only a non-structural task / name-tag mismatch; a structural mismatch stays an error. `--image-min-tokens N` / `--image-max-tokens N` override the per-image token budget (defaults as the reference: Qwen 8..2116 merged tokens, Gemma 4 70..280; Llama 4 refuses `--image-min-tokens` and uses `--image-max-tokens >= tokens_per_tile + 1` to cap tiles; hard cap `MAX_MEDIA_TOKENS = 8192`, `"--image-max-tokens ({max}) exceeds hard cap (8192)"`) and require a vision `--mmproj` (refused with audio-only `--mmproj` as `"--image-min-tokens / --image-max-tokens need a vision --mmproj"`). In the multi-model router the projectors are per model: `-m ALIAS=PATH,mmproj=PATH,mmproj=PATH`, or JSON `"mmproj"` as a string or an array of strings, plus `"allow_mmproj_mismatch"`, `"image_min_tokens"` / `"image_max_tokens"` ([SERVE_ROUTER.md](SERVE_ROUTER.md)); the global `--mmproj`, `--image-min-tokens`, `--image-max-tokens`, `--vision-residency`, and `--vision-idle-ttl` flags are refused there. `"mmproj"` is refused under `defaults`. Each routed model has its own media store, projector and image limits; a model without the requested projector still answers image or audio parts with HTTP 400 below. The router estimates idle memory using the projector file bytes plus 256 MiB per modality (`mmproj_bytes_budget`). At runtime the towers share one 256 MiB projector-output LRU per model.

- **Vision projector residency and idle eviction (standalone `serve`, causal and bidirectional encoder):**
  - `--vision-residency lazy|lazy-unreserved|eager` (default `lazy`) and `--vision-idle-ttl SECONDS` (non-negative integer seconds; default `0`, disabled) apply to standalone servers with a vision `--mmproj`. Explicit flags are validated before host model startup (`exit 2` on invalid/missing values, with `--vision-idle-ttl > 0` combined with `--vision-residency eager`, in router mode `-m ALIAS=PATH` / multiple `-m` / `--models-config` as `"--vision-residency and --vision-idle-ttl require a standalone model"`, or without a vision `--mmproj` — including audio-only `--mmproj` — as `"<flag> requires a vision --mmproj"`).
  - `lazy` reserves materialized vision projector bytes plus `256 MiB` at startup and loads weights on first encode. `eager` reserves the same budget and materializes the vision projector at startup (`loaded vision projector ...` vs `attached lazy vision projector ...`). `lazy-unreserved` omits the vision projector and vision cache budget from standalone startup admission (preserving any attached audio projector's reservation) and instead checks live memory headroom immediately before opening projector weights (`vision_projector_bytes() + budget_bytes()` against `usable_memory - device.current_allocated_size()` capped by `reclaimable_bytes` on GPU, or `reclaimable_bytes` on CPU). If live headroom is insufficient or unknown, the server refuses before opening the file (`Error::ResourceExhausted`, HTTP `503`, error type `"vision_projector_oom"`, message `"mmproj: insufficient vision projector headroom (need <N> bytes, available <M|unknown>)"`) across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/embeddings`, Ollama `/api/chat` and `/api/generate` (`{"error":"...","type":"vision_projector_oom"}`), and standalone bidirectional encoder `/v1/embeddings` and `/api/embed`.
  - Streaming image requests on `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` delay SSE response headers until the first post-admission event so pre-encode failures (`503 vision_projector_oom` or `500` lazy I/O errors) return a JSON HTTP error rather than `200 text/event-stream`.
  - With `--vision-idle-ttl SECONDS > 0`, queued and in-flight image requests hold a `VisionRequestLease` until feature encoding finishes (and the standalone scheduler prunes cancelled queued image jobs even when all slots are busy so their leases cannot pin an idle projector). Both the standalone causal scheduler and bidirectional encoder worker wake at `min(ttl, 1s)` to run `MediaStore::evict_idle_encoders`: once idle for at least `ttl` with zero active leases, the projector unloads, unheld cached media rows are dropped (the handle table stays intact so a re-encoded image can still reuse its KV prefix), and `alloc::clear_cache()` runs when bytes were freed. Residency state (`is_vision_loaded`, `vision_resident_bytes`, `vision_loads`, `vision_evictions`) is reported in `GET /props` and as Prometheus series (`rustymetal:vision_*`, router `rustymetal:model_vision_*`) in `GET /metrics`.

- **OpenAI** `/v1/chat/completions` (`stream: false | true`, single-model and multi-model router):
  - Images: content parts `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`
    (also bare base64 and `"input_image"`). The server trims surrounding whitespace and rejects remote
    `http(s)://` and `file://` URLs. A `data:` URI needs a comma separator and a header that starts with
    `image/` and ends with `base64`. The payload must decode to at least one byte.
  - Audio: content parts `{"type":"input_audio","input_audio":{"data":"<base64|data-uri>","format":"wav"}}`
    (case-insensitive `"wav"`, also flat `data`/`format`) and `{"type":"audio_url","audio_url":"data:audio/wav;base64,..."}`
    or `{"type":"audio_url","audio_url":{"url":"..."}}` (also top-level `"url"`; `audio/wav`, `audio/x-wav`, `audio/wave`).
    Mixed `text` + image + audio turns are supported when both projectors are attached. Remote
    `http(s)://` and `file://` URLs and non-WAV codecs are refused with HTTP 400.
  - For template rendering, adjacent text parts are joined by `\n` and images/audio become their
    placeholders with no added newline next to them (`--jinja` and `--no-jinja` match).
- **Anthropic** `/v1/messages` (and `count_tokens`): `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}`
  blocks, also inside `tool_result` content. The template input keeps the `tool_result` block and replaces
  its embedded images with text placeholders. **Ollama** `/api/chat`: `"images": [base64, ...]` on a message,
  `/api/generate`: top-level `"images"` (not with `"raw": true`); the images go before the text.
  **Responses** `/v1/responses`: `input_image` parts. The same image gives the same media ids on every API, so
  its KV is reused across them.
- **Responses and Messages audio** accepts both WAV wire forms in message content and in
  Responses `function_call_output.output[]` and Messages `tool_result.content[]`, with JSON or SSE
  output. Messages renders tool results before the surrounding text and media, and honors nested
  and enclosing tool-result `cache_control` breakpoints. For `is_error: true`, the built-in
  formatter and non-DeepSeek tool polyfill add a failure notice inside the result. Jinja prompt
  tokens and prefix boundaries come from the ordinary render. A second render checks that each
  image and audio marker appears once in binding order and that removing the tags gives the
  same prompt.
- Responses audio requires an explicit boolean `store` on any turn with fresh or inherited clips.
  `store: true` saves sanitized history and validated WAV bytes in the model-local LRU.
  `store: false` can read a parent without saving a new turn. Audio continuations render the full
  transcript, including on text-only follow-ups, and refuse `kv_spill_escalate_exact`.
  Both token-count routes refuse audio, including inherited audio in Responses.
- Responses and Messages check the whole transcript before WAV decoding. Each request can use up to
  four clips, 16 MiB per clip, and 24 MiB combined. Repeated and inherited clips count separately.
  Audio preparation uses a process-wide 64 MiB active WAV budget (HTTP 429 when full).
  Responses charges the WAV bytes and transcript metadata to the model's existing 256-entry,
  16 MiB history limit. An oversized audio history returns HTTP 400, or a terminal
  `response.failed` event if the SSE stream has started.
- Formats: JPEG (baseline / progressive), PNG, GIF (first frame), BMP, decoded to the reference's exact pixels;
  WebP (lossless matches the reference pixels, lossy follows libwebp, and animated WebP uses its first composited frame);
  TGA / PSD / HDR / PIC / PNM refused by name.
- Limits: the store remembers the handle of at most 4096 distinct media contents (about 100 bytes each; the
  oldest are forgotten first, never one with a held projector entry; a request that already prepared media keeps its handle): an item seen again after being
  forgotten gets new media ids, so only its KV prefix reuse is lost. A chat request can carry up to 16
  images and up to 4 WAV audio clips (`16 kHz` mono/stereo PCM16/IEEE F32, `<= 30 s`, `<= 16 MiB` raw WAV, `<= 1500` tokens/clip).
  Before reserving a base64 decode buffer, the server rejects a decoded WAV length above 16 MiB.
  Placeholder counts and header-only token budgets (`plan` / `plan_audio`, per-modality and combined against `ctx_size`)
  are verified strictly before pixel or PCM decoding starts. The [image decoder limits](VISION.md#image-admission-and-decode-errors) apply
  when the server decodes pixels. Each reusable prefix boundary (`system_prefix_len`, `cache_control`) grows by the extra tokens
  from media whose placeholders occur strictly before it.
- Without a vision `--mmproj`, an image part gets HTTP 400 `"image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"`. Without an audio `--mmproj` (text-only or vision-only, or on `/api/chat`), an audio part gets HTTP 400 `"unsupported: audio input is not supported - hint: if this is unexpected, you may need to provide an audio --mmproj"` before base64 decode.
- Images and audio clips are encoded on the model thread when the request is admitted; each becomes media token
  ids (`AUDIO_BIT = 1 << 29` for audio) derived from the SHA-256 of its bytes, so the prefix cache reuses KV only for the same content in the
  same place, and two different items never share a prefix. Media ids are valid for one server run, so KV
  holding images or audio is never saved to disk (`--slot-save-path` refuses, `--cache-disk` skips it) and skips turn-boundary reasoning rewind. `--context-shift` fails closed on media caches: over-long prompts holding images or audio are refused before prompt truncation (`400 context_length_exceeded` before pixel/PCM decode, with no truncation stderr log), admitted media requests cap completion at `ctx_size - prompt_len` (HTTP 200 with `finish_reason: "length"` / Anthropic `"max_tokens"` / Ollama `"length"`), decode-time `shift_full_slots` skips media slots silently, and `KvCache::shift_context` / `KvCache::write_state` refuse both M-RoPE and 1-D RoPE media caches (`has_media_rows`). Rewinding a slot past its first media row restores text-only context shifting on subsequent turns. A prefill chunk never splits an image or audio span. With `--draft-model`, the draft sees the
  placeholder token at media rows.
- Qwen4 places image tokens with interleaved M-RoPE; MTP drafting still runs (draft positions are approximate
  after an image, verification keeps output exact). Gemma 4 decodes each image block non-causally and keeps
  it in one prefill chunk. Llama 4 tiles images onto a padded square canvas with a square thumbnail and cached
  host separator embeddings (`<|tile_x_separator|>`, `<|tile_y_separator|>`, `<|image|>`), disarms literal
  vision markers/separators in prompt text, advances regular 1-D positions, and refuses batched (`b > 1`)
  multimodal forwards.

## Endpoints

Exposes **OpenAI** `POST /v1/chat/completions`, `POST /v1/completions` (`/completion`), `POST /v1/embeddings` (causal `pooling_type` / `pooling`: `"last"` (also `"eos"`) or `"mean"`; omitted uses the server default from `--pooling` / GGUF `pooling_type`, not a hardcoded last token; over-long input is HTTP 400 `context_length_exceeded`; Matryoshka `dimensions`, `float`|`base64`; [FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md)), `POST /v1/rerank` (`Qwen3-Reranker` `yes`/`no` log-softmax with shared-prefix KV reuse), `GET /v1/models`; **Anthropic** `POST /v1/messages` (JSON + SSE + `thinking` + `tool_use`/`tool_result`) & `POST /v1/messages/count_tokens`; **Ollama** `GET /api/version` (a fixed Ollama-compatible `version` plus `rustymetal_version`, the crate version), `GET /api/tags`, `GET /api/ps`, `POST /api/chat` & `POST /api/generate` (NDJSON default streaming + `stream: false` + `"format"`), `POST /api/embed` & `POST /api/embeddings`; and `GET /health`, `GET /props`, `GET /slots`. Also `POST /v1/responses` (+ `/v1/responses/input_tokens`), `POST /tokenize`, `POST /detokenize`, `POST /apply-template`, `GET /metrics`, `GET`/`POST /lora-adapters`, and `POST /slots/{id}?action=save|restore|erase`. With the router (`-m ALIAS=PATH`), also `POST /models/load` and `POST /models/unload`.

Embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) and `/v1/rerank` run on the loaded causal decoder (`LlamaModel`, e.g. `Qwen3-Embedding` / `Qwen3-Reranker`). Pointing `-m` at a bidirectional encoder (`bert`, `nomic-bert` and the other encoder families) starts the separate encoder server instead, which serves embeddings and cross-encoder rerank (see [Encoder models](#encoder-models) below); encoders are also available through the Rust API ([inference.md](inference.md#bidirectional-embeddings-bert--nomic-bert-rustymetalbert)) and the C / Python bindings ([capi.md](capi.md)).

### HTTP request limits

The HTTP reader caps the request line, each header line, and each chunk-size or trailer line at
16 KiB per line, including line endings. A request can carry up to 128 header lines. A chunked body
can carry up to 128 trailer lines. Duplicate `Content-Length` or `Transfer-Encoding` headers are
rejected case-insensitively, as is a request that supplies both. Framing errors return HTTP 400
`invalid_request_error`.

The body limit is 32 MiB, measured by `Content-Length` or the accumulated chunk payload size.
An oversized body returns HTTP 413 `invalid_request_error` before the reader consumes the body or
chunk that exceeds the limit. The limit includes the JSON and base64 text in image and audio requests. The
read deadline spans headers and body. Expiry returns HTTP 408 `request_timeout`.

### Ollama request validation

For `/api/chat` and `/api/generate`, a supplied `options` value must be an object
or `null`. `options.num_predict` accepts a nonnegative integer, `-1` or `-2`. Both
negative values set the generation limit to the server context size. `think`
accepts booleans or the case-insensitive levels `low`, `medium`, `high` and
`max` (and with `--effort-elasticity` enabled, also `none`, `off`, and
`minimal`). `format` accepts `"json"`, an inline JSON Schema object, an empty string,
or `null`. `/api/embed` accepts a string or a nonempty array of strings in
`input` (`prompt` is a fallback field). These endpoints return HTTP 400 for
invalid UTF-8, malformed JSON, or invalid values for these request fields.
[Ollama request parsers](../crates/rustymetal/src/serve/ollama.rs)

### Anthropic token counting

`POST /v1/messages/count_tokens` renders and tokenizes the prompt using the same message and tool
parsers as `POST /v1/messages`. It returns `{"input_tokens":N}`, including expanded media tokens
when images are present. Invalid UTF-8 or JSON (including duplicate keys), empty message content
arrays, unsupported system or message block types, images without a vision projector, invalid
`"strict": true` tool schemas, and named tool choices absent from `tools` return HTTP 400 with
top-level `type: "error"` and `error.type: "invalid_request_error"`. Audio is accepted on the
generation route only. Token counting returns HTTP 400 `"audio input is not supported on
token-count endpoints"` before audio preparation.

## Sampling defaults

Chat endpoints fill each omitted sampler field from five layers (`crates/rustymetal/src/serve/sampling.rs`). The first layer that sets a field wins. `-0.0` is stored as `+0.0` and printed as `0`.

1. **L1, the request.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`.
2. **L2, the server.** `--temp` / `--temperature` (`>= 0.0`), `--top-p` (`[0.0, 1.0]`), `--top-k` (non-negative integer, `0` disables), `--min-p` (`[0.0, 1.0]`), `--presence-penalty` / `--pres-penalty` (`[-2.0, 2.0]`). In `--models-config`, the object `"sampling_defaults"` sets those five plus `frequency_penalty`, `repeat_penalty`, and `repeat_last_n`. An unknown key fails closed before bind (`unknown sampling_defaults field "…"`).
3. **L3, `generation_config.json`.** Read only from a Hugging Face safetensors directory (`LlamaModel::load`). A `.gguf` does not probe a sibling file.
4. **L4, the architecture preset.** `gguf::SamplingArch` resolves the structural tag from GGUF `general.architecture` or the first recognized HF tag in `text_config.model_type`, then `model_type`. If no tag resolves, `LlamaModel::effective_sampling_arch` uses the loaded Qwen4, Gemma 4, or NemoChonk variant when present. Otherwise `arch` is `null`. The model alias has no role in selection.
5. **L5, the engine default** (`SamplerChainParams::default()`): `temperature` `0.0`, `top_k` `0`, `top_p` `1.0`, `min_p` `0.0`, `presence_penalty` `0.0`, `frequency_penalty` `0.0`, `repeat_penalty` `1.0`, `repeat_last_n` `64`.

L2–L4 apply on `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/responses`, and Ollama `POST /api/chat`. `POST /v1/completions` and Ollama `POST /api/generate` use L1 over L5 only. A chat request that sets `temperature` to `0` (including `-0`) does the same for every omitted field, so an explicit greedy request does not inherit a preset `top_p` or penalty. `min_keep`, `top_n_sigma`, `typical_p`, `xtc_*`, `dry_*`, and `mirostat*` stay request-only over L5.

Thinking selects the L4 row and stays on unless turned off. On OpenAI chat, request `chat_template_kwargs` wins, then top-level `enable_thinking`, then top-level `reasoning_effort`, then `--chat-template-kwargs`. A false `enable_thinking`, or `reasoning_effort` / `reasoning_strength` of `off` or `none`, selects the non-thinking row. Anthropic `thinking.type` of `disabled` or `enabled` overrides that. Ollama `/api/chat` uses `think: false` for the non-thinking row and `think: true` or any [supported thinking level](#ollama-request-validation) for the thinking row. `--no-arch-sampling-defaults` (`arch_sampling_defaults: false`) drops L3 and L4. L2 still applies.

| `sampling_defaults.arch` | Tag match | Thinking | Non-thinking |
|---|---|---|---|
| `qwen4exp` | prefix `qwen4` | `temperature` 1.0, `top_p` 0.95, `top_k` 20, `presence_penalty` 0.0 | `temperature` 0.7, `top_p` 0.8, `top_k` 20, `presence_penalty` 1.5 |
| `qwen35` | prefix `qwen35` or `qwen3_5` | `temperature` 0.6, `top_p` 0.95, `top_k` 20 | `temperature` 0.7, `top_p` 0.8, `top_k` 20 |
| `qwen3` | prefix `qwen3` (after the `qwen35` check) | same as `qwen35` | same as `qwen35` |
| `gemma4` | prefix `gemma4` | `temperature` 1.0, `top_p` 0.95, `top_k` 64 | same |
| `lfm2` | prefix `lfm2` | `temperature` 0.3, `min_p` 0.15 | same |
| `nemochonk` | exact `nemochonk` | `temperature` 1.0, `top_p` 1.0, `min_p` 0.005 | same |

`generation_config.json` is used only while L3 is enabled. It must be a regular UTF-8 file of at most 1,048,576 bytes whose root is an object. A missing, oversized, or unreadable file, or a bad field, is skipped with `sampling defaults: ignoring <path>: …` on stderr and does not fail startup. `do_sample: false` drops `temperature`, `top_p`, `min_p`, and `top_k` (penalties are still read) and warns `sampling defaults: ignoring stochastic fields in <path>: do_sample is false`. `repetition_penalty` is read only when `repeat_penalty` is absent. Server and file ranges: `temperature` is `0.0` or a normal value `> 0.0` (a subnormal that flushes to zero is rejected), `top_p` and `min_p` are in `[0.0, 1.0]`, `presence_penalty` and `frequency_penalty` are in `[-2.0, 2.0]`, `repeat_penalty` is finite and above the subnormal flush threshold, `top_k` is a non-negative integer, and `repeat_last_n` is a 32-bit integer. An HTTP request uses the same ranges except `temperature` may be any finite value `>= 0.0` (`400`, `temperature must be finite and in [0.0, inf), got <val>`).

`GET /props` returns the same fields on the single-model server and the router (`?model=` selects the model). The decoder reports attached projector capabilities in `modalities.vision` and `modalities.audio` (booleans) and vision residency telemetry in `is_vision_loaded` (`bool`), `vision_resident_bytes`, `vision_loads`, and `vision_evictions` (`u64`). Its `kv_quant` field reports the concrete label `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, or `tq-k3v2`. Both the CLI and `models.json` also accept `auto` and resolve it once at load from structural layer KV topology (`none`/`tq-k4v2`/`tq-k3v2` on wide independent-K/V models, or conservatively `none`/`tq4` on narrow-bottleneck or shared-`K=V` topologies). Eligible Gemma 4, Muse Glimmer, and Inkling 2 models seal global attention KV and keep SWA lossless. The response includes `n_ctx`, `total_slots`, `model_alias`, `exec_mode` (`fast` or `exact`), `paged_kv` (`bool`), `default_generation_settings.n_predict` (the server `--max-tokens`, default `512`), `default_generation_settings.params`, and `sampling_defaults`. When virtual MoE extents or staging are mounted (`--extent`, `--extent-dir`, `--mount-staging`), `GET /props` also includes `"extents": [{"id", "sha256", "layers", "experts_per_layer", "doc_count"}, ...]` and `"staging_mounted": bool` (omitted when none are mounted).

A decoder with a fused adapter also reports `"fused_adapter"`. Its fields are `path` (the
configured directory), `peft_type` (from the adapter config, default `"LORA"`), `sha256`
(the full adapter content digest), and `has_modules_to_save` (true for a nonempty
`modules_to_save` array in the adapter config). The field is omitted without fusion.

- `params`, `thinking`, and `non_thinking` each carry the eight L1 fields after L2–L5. Floats use Rust's default shortest round-trip (`0.0` prints as `0`). `params` follows the startup thinking mode from `--chat-template-kwargs`.
- `arch` is one of the table names, or `null`.
- `arch_defaults_enabled` is `false` after `--no-arch-sampling-defaults`.
- `source` is `engine_default`, `cli`, `generation_config`, `arch_preset`, or `mixed` when more than one of L2–L4 supplies a field in the startup thinking mode. Fields left at L5 do not count.

## Sampling extras & utilities

`logit_bias` (`{"<id>": bias}` or `[[id, bias]]`, bias in `[-100, 100]`) is added to the raw logits before grammar masking and the sampler chain in every path (batched, single-slot, prompt-lookup & MTP verify). `logprobs: true` + `top_logprobs: 0..20` (chat: `choices[].logprobs.content[]`), `logprobs: N` (`/v1/completions`: `tokens`/`token_logprobs`/`top_logprobs`/`text_offset`, offsets in characters of generated text) and `n_probs: N` (`/completion`: `completion_probabilities[]`) work streamed or not. Logprobs are **pre-sampler-chain**: `log_softmax(logits + logit_bias)` renormalized over grammar-allowed tokens (grammar-forced tokens report `0.0`); temperature, penalties and `top_k`/`top_p`/`min_p` truncation are not applied (`post_sampling_probs: true` is rejected with `400`). All generated tokens (reasoning included, final EOS excluded) are reported. `POST /tokenize` (`content`, `add_special`=false, `parse_special`=true, `with_pieces`) / `POST /detokenize` (`tokens`) / `POST /apply-template` (`messages` -> `prompt`, decoded from the exact chat-template tokens). `--metrics` enables Prometheus `GET /metrics` (`rustymetal:` and `llamacpp:` names: `prompt_tokens_total`, `prompt_seconds_total`, `tokens_predicted_total`, `tokens_predicted_seconds_total`, `n_decode_total`, `requests_processing`, `requests_deferred`, `kv_cache_usage_ratio`, `kv_cache_tokens`, `n_draft_total`, `n_draft_accepted_total`, plus `rustymetal:mtp_avg_accept_len` and per-model router gauge `rustymetal:model_mtp_avg_accept_len{model="..."}`, `rustymetal:rewind_ring_hits_total`, `rustymetal:rewind_ring_misses_total`, `rustymetal:rewind_ring_evictions_total`, `rustymetal:rewind_ring_bytes` (including live host reservations for in-flight reasoning-excision rewind anchors), `rustymetal_prefix_breaks_total{reason="..."}`, and in router mode `rustymetal:model_rewind_ring_{hits_total,misses_total,evictions_total,bytes}{model="..."}`, ...; `501` when disabled). `GET /slots` rows include `rewind_ring_entries`, `rewind_ring_cap`, `rewind_ring_bytes`, `rewind_ring_hits`, and `rewind_anchor_tokens` (router rows also include `model`).

## OpenAI Responses API

`POST /v1/responses` (+ `POST /v1/responses/input_tokens`): the request is translated onto the chat path (same rendering, tools, grammar, sampler extras). `input` is a string or `message` / `function_call` / `function_call_output` / `reasoning` items. Also supported: `instructions`, function `tools` (`strict` defaults to false), `tool_choice`, `max_output_tokens`, `text.format` (`text`/`json_object`/`json_schema`), `reasoning.effort` (`none` disables thinking), and `kv_spill_escalate_exact` (optional boolean; non-boolean or `true` without `previous_response_id` returns HTTP 400 `invalid_request_error`; when `true` alongside `previous_response_id`, bypasses prefix cache and sparse/spilled KV for turn-boundary lossless recall, emits `X-RustyMetal-Kv-Spill: escalated_exact;...`, and increments `rustymetal:kv_spill_escalated_exact_total`). Output items are `reasoning` (`reasoning_text`), `message` and `function_call`. Hitting `max_output_tokens` gives `status: "incomplete"`. Streaming sends typed `response.*` SSE events with `sequence_number`, ending in `response.completed`, `response.incomplete` or `response.failed`. Use `previous_response_id` to continue a response from the same loaded model. The server retains
response history in a bounded model-local in-memory LRU cache (`256` entries / `16 MiB`, keyed by 128-bit random `resp_<32-hex>` capability IDs; text entries own transcript data plus full lossless prompt+output `Vec<u32>` turn transcripts for `escalated_exact` recall and hold only weak Radix/rewind KV anchors without retaining GPU KV arrays) by default (`store` defaults to `true`). `store: false` disables storage for that
response. Eligible ChatML continuations with a live KV anchor reuse cached prefix tokens via delta encoding; if the KV cache has evicted its prefix or template/policy rules require it, serving renders the saved transcript again.
Instructions apply to the current request. Unknown or expired response IDs return 404.
`conversation` and `background: true` return 400.

Both Responses endpoints share text and image request preparation. Audio is accepted on
the generation route only. Token counting returns HTTP 400
`"audio input is not supported on token-count endpoints"` before audio preparation. The token count
endpoint returns `{"object":"response.input_tokens","input_tokens":N}` with the
rendered prompt length before generation's context-fit checks. A history
`function_call` takes string `call_id` and `name` fields and string or object
`arguments`. A `function_call_output` takes a string `call_id` and string or
array `output`. Invalid history item shapes and a `json_schema` format with no `schema`
return HTTP 400 `invalid_request_error` on either endpoint.
[Responses request preparation](../crates/rustymetal/src/serve/responses.rs)

## Speculative decoding

Each draft token is kept only if it equals the target's sample under the request's full sampler chain
(penalties, DRY, Mirostat, grammar) with the same per-step Philox key. Seeded parity with single-token
decoding follows in Exact mode. Fast multi-row verification can produce different logits from
single-token decoding. An external draft disables automatic MTP. Combining it with
explicit positive `--mtp K` exits `2` at CLI parse time. Eligible steps without model
drafts can use n-gram lookup.
[Execution policy](FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
- Use `--draft-head PATH` for a target-conditioned sidecar (`rustymetal.draft_head` directory or GGUF from [`rustymetal draft-train`](CLI_REFERENCE.md#24-rustymetal-draft-train); also auto-detected when passed to `--draft-model`, while `--draft-head` refuses non-sidecar checkpoints pre-load). Sidecars conflict with `--draft-model`, positive `--mtp K`, and `--embeddings`, skip loading inline MTP blocks, and refuse incompatible targets (Qwen4, NemoChonk, multi-stream-`hnorm` GLM-5 MTP, targets without rewindable speculative verification, `--kv-window`, Dynamic NTK RoPE, or Hadamard-folded sidecar GGUFs). Each request maintains a 1,024-position BF16 draft KV ring (`< 4 MiB`/slot) and steps on the single-slot verification path while within resolved headroom (`--spec-max-ctx N` and startup headroom bounds `max_ctx` / `max_slots`), returning to ordinary batched decoding when headroom rules out every active sidecar. `--draft-max` / `--draft-k` (default `4`, capped at `8` by the per-depth EWMA controller), `--draft-min`, `--draft-p-min` (default `0.75`), `--mtp-min-accept` (default `0.12`), and `--pruned-draft-head` (auto-loading `mtp_vocab_freq.bin` beside the sidecar in `256`-block mode unless overridden) all apply. Sidecar target verification works with Inkling 2 shortconv rollback, LoRA adapters (refusing saved `lm_head` digest mismatches), and mounted WSP overlays (allowing additive `--lora` alongside `wsp-lowrank-edit-v1`). [Sidecar contract](FP_CONTRACT_SAMPLING_EXT.md#6-sidecar-draft-heads)
- Use `-md PATH`, `--draft-model PATH`, or `--model-draft PATH` for a same-vocab attention-only draft (identical token texts on shared ids; head rows may differ only by padding) — or to auto-detect a sidecar artifact as above. Hybrid/recurrent targets and `--kv-window` are refused for standalone draft models. A standalone draft inherits the target's attention implementation, falling back to `Exact` when the target uses `Flash` and the draft model or its `for_draft()` KV configuration does not support Flash. Each slot keeps its own draft KV, re-synced to its target history by LCP. Drafts are greedy, grammar-masked, or coupled-stochastic at temp >= 0.5. Batched decode drafts all slots in one ragged forward. Draft failures cost speculation only (output stays exact): a failed draft step returns no drafts, is never re-run, and a lane it left half-fed re-prefills its draft KV on its next draft (if that cache cannot be rebuilt, the stale one is dropped unevaluated and the request stops drafting). A request whose own draft (catch-up, token pick, or a step drafted alone) fails twice in a row continues without drafts (logged once, `spec_counters().draft_failures`); a lane that drafts in between clears its strike. A failed batched forward makes every lane draft alone for 8 batched steps (`draft_batch_failures`, logged once per process), ended early when a lane's own failure is found; repeated batch-only failures double that window up to 1024 steps, reset by a successful batched step. Known trade-offs: two failures in a row of one lane disable its request even if both were transient; a persistent batch-only failure costs one empty-draft step per window (logarithmic in the steps decoded) plus a re-prefill of each lane's draft KV. LoRA targets stay exact. `--draft-max N` (`--draft-k` or `--spec-draft-n-max`, 1..=16, default 4), `--draft-min N` (default 0), `--draft-p-min P` (stop when the draft's top prob < P, default 0.75), `--spec-max-ctx N` (max context eligible for speculative verification; also bounded by startup headroom resolution).
- Speculative child flags (`--draft-max` / `--draft-k`, `--draft-p-min`, `--mtp-min-accept`, `--spec-max-ctx`, and enabled `--pruned-draft-head`) require a speculative parent (`--draft-head`, `--draft-model`, or `--mtp K > 0`) on the CLI (exit `2` otherwise); explicit `--pruned-draft-head off` is always accepted.
- N-gram lookup (single-slot path by default): `--spec-ngram` also enables it when batched, `--no-spec-ngram` turns it off. Tune with `--spec-ngram-n-min/-n-max N` (2/4) and `--spec-ngram-draft-max N` (3).
- `done` log lines end with `draft=acc/drafted (rate, steps)` or `ngram=…`. Totals: `SharedScheduler::spec_counters()` and `/metrics` `n_draft_total`/`n_draft_accepted_total`.
- The draft model runs without the slot's LoRA adapter set. In the multi-model router a draft model or sidecar is set per model (`draft_model` or `draft_head` in `--models-config`, plus `spec_max_ctx` and `spec_max_slots`).
- MTP is on by default for eligible models with a head. `--mtp K` sets the depth ceiling
  (router key `mtp_draft_k`). `--mtp 0`, `--no-mtp`, `--draft-model`, and `--draft-head` skip loading the MTP blocks.
  Single-slot and batched serving both choose depth per request using per-depth acceptance EWMAs,
  with live-concurrency, context-length, and resolved headroom caps (`--spec-max-ctx`, `spec_max_slots`). `--mtp-min-accept P` (default `0.12`, range `[0, 1]`,
  router key `mtp_min_accept`) sets the backoff threshold for both rolling and first-token acceptance.
  The [MTP serving contract](FP_CONTRACT_SAMPLING_EXT.md#4-mtp-depth-and-draft-head-in-serve)
  gives the caps, warmup, hysteresis, and probe rules.
- Qwen4 batches MTP proposals. DeepSeek2, GLM-5, and NemoChonk propose per slot (DeepSeek2 and
  GLM-5 can verify in the ragged batch; NemoChonk verifies per slot). On steps without an MTP draft, eligible stateless caches can use n-gram lookup and advance
  MTP state over the committed tokens. For base-model requests on stateless MLA caches, a prefix hit
  ending before the cached MTP state can recover its hidden state by re-running the last
  `nextn_predict_layers` tokens.
- `--mtp-p-min P` (default `0.0`, off, router key `mtp_draft_p_min`) stops a logit-backed draft before
  appending a token whose top-1 probability is strictly below `P` (refused at startup when combined with `--no-mtp`, `--mtp 0`, or router `mtp_draft_k: 0` as `"--mtp-p-min requires --mtp K > 0"`). This uses the raw draft row before
  masking, or the subset row when pruning is active. Equality and NaN do not stop drafting. Forced
  tokens skip the probability check. The cutoff applies to single-slot drafts and to batched
  DeepSeek2/GLM-5 per-slot drafts (and NemoChonk per-slot drafts). Batched Qwen4 proposals skip it.
- On sealed KV caches (`--kv-quant tq4|tq-k4v2|tq-k3v2`), speculative drafts (MTP, draft-model, and n-gram) are capped at `<= 15` draft tokens (`1 + draft_len <= 16` verify rows) and verified inside RAII sealed-verify guards (`KvCache::try_with_sealed_verify_batch` / `with_sealed_verify`) so draft rows are never sealed and non-speculative `last_only` sibling slots (including `B == 1` and per-adapter groups without speculative slots) bypass sealed-verify mode ([Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv)).
- The `done` log includes `mtp=acc/drafted (rate, steps, forced) avg_len`. The
  `rustymetal:mtp_avg_accept_len` and router `rustymetal:model_mtp_avg_accept_len{model="..."}` gauges
  report `1 + accepted / draft_steps` (zero before any MTP verify steps).

### Pruned MTP draft head

| Flag | Default | Behavior |
|---|---|---|
| `--pruned-draft-head MODE` | `off` | `256` or `512` selects up to 16,384 or 32,768 token IDs, respectively. `auto` uses the 512-block limit if it finds a valid table and warns and uses the full draft head if the file is missing. Explicit sizes require the file. Invalid tables fail loading in all enabled modes. |
| `--pruned-draft-head-table PATH` | `mtp_vocab_freq.bin` in the model directory or next to the GGUF | Overrides the path to the RMVF v1 token-ID table. |

Pruning applies to eligible greedy inline MTP and sidecar draft rows. Sampled requests and active grammar steps with
multiple choices use the full draft head. Grammar-forced tokens need no logits. Target verification
uses the full vocabulary. Encoder serving refuses an enabled mode or a table override. A standalone external
draft model or explicitly disabled MTP skips loading the inline table. When `--draft-head` is set, an
adjacent `mtp_vocab_freq.bin` auto-loads in `256`-block mode unless `--pruned-draft-head` overrides it
(including `off`). See the
[RMVF format and projection rules](FP_CONTRACT_SAMPLING_EXT.md#rmvf-v1-and-draft-projection) and
[per-model configuration](SERVE_ROUTER.md#--models-config-json).

## KV persistence & context management

See [SERVE_PERSISTENCE.md](SERVE_PERSISTENCE.md): `--slot-save-path DIR` (llama.cpp `POST /slots/{id}?action=save|restore|erase`), `--cache-disk DIR` (+ `--cache-disk-max-size BYTES`, `--cache-disk-min-tokens N`, default 1024; prompt prefix KV reused across restarts), `--context-shift` + `--keep N` (off by default; stateless standard-RoPE models only). `--context-shift` applies to every generation endpoint (`/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`, `/v1/messages`, `/api/chat`, `/api/generate`). Persisted KV is keyed by the model file (and its startup adapters) and by the loaded control vectors, so it is never restored under other weights or other steering. Separate `-ctk`/`-ctv` K/V types are not supported (see there).

**Turn-boundary rewind ring** (`--rewind-slots N`, `0..=16`, default `4`; `--rewind-budget-mib MIB`, default `512`; either `0` turns the ring off). `--low-mem` uses `1` slot and `128` MiB unless those flags are set. With several `-m`, the flags are copied onto every model; under `--models-config` set `rewind_slots` and `rewind_budget_mib` per model or under `defaults` (the CLI flags are refused, naming those keys). The ring runs only when prefix reuse is on (no `--kv-window`, and not dynamic NTK). If a non-zero ring is requested while prefix reuse is off, startup logs `rewind ring disabled: prefix reuse is disabled for this model / KV mode` and stores nothing. Snapshots are taken only for caches with recurrent state (`LinearState` — including NemoChonk GDP-3 state — Qwen4 PLE conv, Qwen4 previous tokens, or Inkling 2 shortconv), when the request has `cache_prompt`, the boundary is not inside an image, and the slot is not context-shifted: one pinned anchor at a system anchor, a shared anchor, or the end of the prompt, and one turn-end snapshot after a request that was not cancelled. Inactive entries are pageable host `Box<[u8]>` (`0 B` wired Metal). Reuse picks the longest eligible checkpoint whose tokens match both the cached prefix and the new prompt. Checkpoints longer than the prompt are skipped. A snapshot that fails or does not fit the budget is dropped on stderr and the request continues; a rejected restore falls back to a fresh prefill (HTTP 200). For caches with model-defined SWA rings, each snapshot includes the retained local K/V suffix and counts its bytes against the same budget. [Rewind contract](fp-contract/kvcache.md). Encoder models refuse `--rewind-*` at startup.

## Reasoning and tool loop guard

| Flag | Default | Effect |
|---|---|---|
| `--loop-guard` | Off | Closes a looping or over-budget thought and suppresses duplicate tool calls. Decoder models only. |
| `--loop-guard-close-ratio RATIO` | `0.85` | Reserves answer tokens by closing an active thought at `floor(max_tokens * RATIO)`. Requires the guard. Range `[0.50, 0.95]`. |
| `--effort-elasticity` | Off | Scales the thought budget from request effort. Requires the guard. |
| `--effort-default LEVEL` | Unset | Fallback effort when the request omits effort. Requires elasticity. Accepted levels are `none`, `off`, `minimal`, `low`, `medium`, `high`, and `max`, case-insensitively. |

Enabled Anthropic `thinking.budget_tokens` takes precedence over an effort
ceiling even when elasticity is off (`budget_tokens: 0` or a non-integer when
`thinking.type` is `"enabled"` returns HTTP 400). Explicit off switches
(`thinking.type: "disabled"`, `chat_template_kwargs.reasoning_strength` of
`off`/`none`, or `false` in `chat_template_kwargs.enable_thinking`,
`enable_thinking`, or Ollama `think`) override any effort string to `none`.
With elasticity on, the first non-null effort wins in this order:
`chat_template_kwargs.reasoning_effort`, Responses `reasoning.effort`,
top-level `reasoning_effort`, top-level `effort`, Ollama string `think`, and
the server default. An unrecognized selected effort or invalid budget returns
HTTP 400 before generation starts (including on `/v1/responses/input_tokens`).

Low and minimal effort use 20% of the effective output budget, medium 50%, and
high 75%. At an output budget of at least 128 tokens, their thought ceilings
are at least 64 tokens for low/minimal and 128 tokens for medium/high,
subject to the answer reserve. Max or unset effort uses the reserve cutoff.
Forced close is disabled for output budgets below 32 tokens. Paged KV and
answer-start grammar are supported, with grammar consuming answer tokens
after the protocol close ([loop-guard contract](FP_CONTRACT_GRAMMAR_MASK.md#serving-loop-guard)).

Cross-turn tool deduplication compares the tool name, canonical arguments,
and prior output. A polling call with changing results may run again.
Duplicate calls are dropped before streaming. Earlier retained calls keep the
usual tool-call finish reason.

The response header `X-RustyMetal-LoopGuard` (exposed via
`Access-Control-Expose-Headers` on OpenAI, Anthropic, Responses, and Ollama
generation responses when `--loop-guard` is enabled) reports the outcome known
when headers are sent. Values are `none`, `thought_cycle`, `effort_budget`,
`max_tokens_reserve`, and `dup_tool_call`. For triggers after streaming headers
were sent, see the `rustymetal_loop_guard_triggers_total{reason="…"}` counters
on `/metrics`.

## Prompt cache isolation, reasoning policy & diagnostics

Multi-turn chat serving includes four prompt-cache controls and diagnostics (`serve/chat/reasoning_cache.rs`, `serve/chat/reasoning_replay.rs`, `serve/aux_lane.rs`, `serve/radix/prefix_diag.rs`):

- **Reasoning cache policy (`--reasoning-cache-policy off|rehydrate|excise|auto`, default `auto`):**
  - `auto` probes the active chat template (separately for default and tool templates under Jinja, or once for the built-in formatter) to check whether historical assistant reasoning is rendered into subsequent turns. Templates that retain historical reasoning select `rehydrate`; templates that drop it select `excise` (falling back to `rehydrate` if the probe fails).
  - `rehydrate` caches up to 64 reasoning traces (`1 MiB` LRU budget, keyed by `(scope_hash, prefix_hash, visible_hash)`, where `scope_hash` is the domain-separated SHA-256 `rustymetal-adapter-scope-v1\0` digest of the request's canonical `AdapterSetKey` — active runtime `--lora` scales, non-`all` head modality scopes and `turn_modality`, static `wsp-lowrank-edit-v1` overlay, and request-local `loop_depth`) and re-injects matching `reasoning_content` / `thinking` into prior assistant history turns that omit it so the rendered prompt stays prefix-compatible with cached KV while isolating traces across adapter sets, modality scopes, low-rank overlays, and `loop_depth` scopes.
  - `excise` captures a pre-turn rewind anchor (`ReplayAnchor`, charged against `--rewind-budget-mib` alongside persistent rewind rings and snapshotting sealed KV planes when sealed quantisation is active; skipped on `--paged-kv` slots and when request-local `loop_depth` is set). On completion (when `cache_prompt` and prefix reuse are enabled, not cancelled, not context-shifted, without `--kv-window`, without media, and without request-local `loop_depth`), the engine rewinds the slot to the anchor and replays only the clean visible assistant turn (content + parsed tool calls) into the slot and RAM Radix cache. If rendering the historical turn rewrites earlier turns (for example Qwen's `last_query_index` inside an active tool loop) or tool-continuation probes alter the prefix, rewind is skipped and the turn falls back to `rehydrate` instead of rewinding past the current turn.
    When `excise` replays a turn into a contiguous Classic MLA cache with sparse decode
    enabled, each replay chunk evaluates any newly sealed page metadata alongside the
    latent store. [Classic MLA sparse KV contract](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)
  - `off` disables reasoning trace caching and turn rewind/replay.
  - On audio-bearing Responses and Messages prompts, the configured policy can rehydrate assistant turns before the first media-bearing message. Turns at or after that message skip rehydration. The server does not save reasoning traces or rewind plans keyed by media placeholders.
- **Request-local Nanbeige `loop_depth` isolation:** Requests specifying `loop_depth` (`serve/loop_depth.rs`, `serve/lora_set.rs`, `serve/engine/admit.rs`, `serve/batch_prefill.rs`, `serve/radix.rs`, `serve/radix/reuse.rs`, `serve/radix/prefix_diag.rs`) salt `AdapterSetKey` with `loop_depth` (saturating to `u16::MAX` so `is_static_model_key()` is false, while `LoraBank::resolve` normalizes `loop_depth` to `None` to avoid duplicating cached adapters) and bypass slot/radix prefix reuse, prefix/anchor publication, reasoning rewind/replay, response anchors, and prefix-break diagnostic recording so reduced-depth KV never leaks into or matches full-depth slots.
- **Tool schema & argument canonicalization (`--sort-tools`):** Tool parameter schemas are canonicalized on parse (`Json::canonicalized`), sorting JSON object keys while preserving `properties` key order by default. Passing `--sort-tools` (router field `"sort_tools": true`) also sorts declared tools by name and sorts schema `properties` keys. History `tool_calls` arguments are canonically serialized with sorted keys.
- **Isolated auxiliary request lane (`x-rustymetal-lane: aux`):** Requests carrying HTTP header `x-rustymetal-lane: aux`, or matching the non-streaming preamble heuristic (`stream != true`, no `tools`, `max_tokens <= 256`, at most 2 messages containing a `user` or `system` message whose trimmed content starts with `### Task:` and contains `<chat_history>`), are queued in a separate background lane (`pending_bg`) and served on a single temporary scratch slot capped at `min(ctx_size, 4096)` tokens with prefix reuse and speculative drafting (MTP / sidecar / draft model / n-gram) disabled so background tasks never evict foreground KV. Under `--paged-kv`, auxiliary jobs run on idle foreground paged slots instead of a separate contiguous scratch slot and reset the slot on completion. Prompts of `min(ctx_size, 4096)` tokens or more return HTTP 400 (`auxiliary prompt must be shorter than {limit} tokens`). Foreground slots take priority; auxiliary jobs age after `18 s` (`AGING`), retry on a bounded deadline, and return HTTP 503 (`auxiliary cache unavailable`) if still unable to allocate after aging. On single-slot-only architectures (`NativeBatchKind::SingleSlotOnly`), the scratch slot runs only while all foreground slots are idle.
- **Prefix-break diagnostics & Anthropic cache usage:** Chat endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`) compare each request against the best cached slot or radix prefix (`PrefixBreakReason`: `none`, `system`, `tools`, `reasoning_stripped`, `history_edit`) and emit HTTP response header `x-rustymetal-prefix-break` (exposed via `Access-Control-Expose-Headers`) on both JSON and SSE replies (`none`, `<reason>;token=<offset>`, or `pending` when SSE headers flush after the `200 ms` admission wait before slot admission). Streamed usage payloads also carry `"prefix_break"` (OpenAI final `stream_options.include_usage` chunk, Anthropic `message_delta.usage`, Responses `usage`). Anthropic `/v1/messages` (`message_start`, `message_delta`, and non-streaming `usage`) also reports `cache_creation_input_tokens` (`prompt_tokens - reused_tokens` when `cache_prompt` is enabled, else `0`) alongside `cache_read_input_tokens`.

## Weight-space patches

```sh
rustymetal serve --wsp-patch discovery.safetensors --wsp-loop-scale 0.5 model.gguf
```

- `edits.json` v2/v3, `session.json` v1 and generic `edit.safetensors` bundles
  replay on supported dense float or Inkling 2 HF Safetensors. Bidirectional
  encoders are refused. For JSON, `--allow-routed-experts` opts into supported
  routed-expert column and low-rank operations.
- A `wsp-lowrank-edit-v1` bundle from `wsp discover` mounts a static GLM-5
  inference overlay on the trunk and any loaded MTP targets. Safetensors
  bases require a matching W0 identity. GGUF validates factors against
  the loaded projection shapes and emits a note about the unavailable
  Safetensors W0 identity. An MTP target without a loaded MTP block fails
  startup even at zero gain. Explicit `--no-mtp`, `--draft-model`, or `--draft-head`
  skips those targets after bundle validation.
- For Safetensors patch files, `--wsp-scale F` defaults to `1.0`.
  `--wsp-loop-scale`, `--wsp-coda-scale` and `--wsp-mtp-scale` override it per
  region. Scale flags require a Safetensors patch file and finite values.
  Low-rank overlay gains must remain finite
  after conversion to F32. A resolved zero gain omits that overlay target.
- Without `--draft-head`, low-rank mounts refuse an active LoRA adapter, `--lora` and its variants,
  `--allow-routed-experts`, `--f32-residual` models and previously WSP-mutated
  bases, and the mounted overlay refuses a non-null request `lora` field and
  `POST /lora-adapters` (`GET /lora-adapters` lists an empty bank). With `--draft-head`,
  a mounted `wsp-lowrank-edit-v1` overlay may compose additively with additive `--lora`
  adapters and per-request `lora` / `POST /lora-adapters` (non-additive DoRA/IA³ adapters
  are refused).

[WSP CLI](CLI_WSP.md#serve-a-discovered-low-rank-overlay) ·
[KV persistence](SERVE_PERSISTENCE.md#file-format-and-fingerprint).

## LoRA adapters & control vectors

`--lora PATH[,PATH]` (repeatable; `--adapter` alias; PEFT dir or llama.cpp GGUF LoRA: attention,
dense MLP and MoE shared-expert `ffn_*_shexp` tensors; packed routed experts refused),
`--lora-scaled PATH:S`, `--lora-init-without-apply` load up to `16` adapters with ids `0..15`.
Requests choose up to `4` active (non-zero scale) heads with
`"lora": [{"id":0,"scale":0.5,"modality":"all"}]` (chat/completions/Anthropic/Ollama `options`;
unlisted ids = `0`; omitted = global scales; optional `"modality"` in
`"all"|"text"|"vision"|"audio"` scopes a head to matching turn modalities and defaults to that
head's global modality); `GET /lora-adapters` lists `{id,path,scale}`,
`POST /lora-adapters [{id,scale,modality?}]` sets global scales and optional head modalities.
Prefix/radix KV and `ReasoningCache` are keyed by the canonical set (including non-`all` head
modalities and turn modality at admission). In `ExecMode::Fast` on Metal GPU, eligible
mixed-adapter single-token decode batches (`2..=16` slots, non-media, no piggyback prefill,
generic GQA `Standard` or non-PLE/non-KV-sharing `Gemma4`, contiguous or `--paged-kv`, dense
additive heads, preserving dense GGUF activation schedules — re-checked after paged overcommit
isolation removes an active slot with HTTP 503) run one shared base forward through a packed `LoraMoeBank` (`Prim::LoraMoeBankAdd`;
native `BF16` only when every eligible head has native `BF16` `A` and `B` weights, otherwise
`F32`; tolerances and raw-bit bypass rules in
[Fast mixed-adapter decode bank](fp-contract/lora.md#fast-mixed-adapter-decode-bank)).
Single-group batches, `--exact`/`--t2`/`--cpu`, prefill/multi-token/speculative steps,
DoRA/IA³, non-dense/expert adapters, and other architectures or GGUF schedules partition by
distinct adapter set (one batched forward per set; bit-identical to single-slot in Exact mode).
DoRA/IA³ adapters are not additive: only alone at scale 1; `modules_to_save` adapters attach
globally (single `--lora`). GLM-5 can draft with an additive overlay. `--lora` supports GLM-5
inference, gpt-oss, MiniCPM5 and looped Nanbeige, subject to the
[adapter geometry and expert limits](fp-contract/lora.md#architecture-specific-adapter-behavior).
It is refused at startup on DeepSeek2 / GLM-4.7, DeepSeek-V4.1, Nemotron-H, LFM2, and NemoChonk.
A single adapter with `modules_to_save` (scale 1, without `--lora-init-without-apply`) is
attached globally, so per-request `"lora"` is unavailable. `--control-vector F`,
`--control-vector-scaled F:S`, `--control-vector-layer-range A B` add llama.cpp GGUF
`direction.N` vectors to block `N`'s output (global; disables native batched decode). `N` must
name a decoder block the forward runs (`1..L`; never a trailing MTP block), checked at load;
Qwen4, Inkling 2 and GLM-5 refuse control vectors at load. Several files are summed with their
scales; `--control-vector-layer-range` is inclusive and is refused without a control vector.
Refused with `-m ALIAS=PATH` or several `-m` models.

`GET` and `POST` also accept `/v1/lora-adapters`. A `POST` replaces the entire global scale set.
Send an array of objects with loaded non-negative integer `id` values (at most `4` active heads
with non-zero scale). An absent or `null` `scale` for a listed adapter means `1`. An optional
`"modality"` field accepts `"all"`, `"text"`, `"vision"`, or `"audio"`. An unlisted adapter gets
scale `0`, so `[]` disables all adapters in the bank. Numeric scales must be finite after
conversion to `f32`. Additive adapters accept negative scales. The server validates the full set
before applying it and returns `{"success":true}` on success. Invalid UTF-8, JSON, modality values,
or scale sets return HTTP 400 `invalid_request_error` and preserve the previous global scales.

## Tool calling

Full matrix against llama-server, the Goose / Open WebUI setup and known gaps: [SERVE_TOOLS.md](SERVE_TOOLS.md).

`tools` + `tool_choice` (`auto`, `none`, `required` / `any`, or a named function) on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (Anthropic `tool_use` / `tool_result`) and `/api/chat`; `parallel_tool_calls` (Anthropic: `disable_parallel_tool_use`) defaults to on except for the Llama `<|python_tag|>` format and gpt-oss's Harmony format, which carry one call per turn (gpt-oss: a call message ends with `<|call|>`, a stop token). gpt-oss splits its `analysis` channel into `reasoning_content`, answers with `final` (and a `commentary` preamble) as `content`, and maps `reasoning_effort` onto `low` / `medium` (default) / `high` (`none`, `off`, `minimal` -> `low`; `xhigh`, `max` -> `high`).

Muse Glimmer and Inkling 2 write each call as its own assistant message: without a grammar on the request (no forced `tool_choice`, no `strict` tool) generation continues past a tool message's `<|eom|>` / `<|end_message|>`, so several calls come back in one response; any role other than a new assistant / model message after a tool message (a fabricated user or tool turn) ends generation; with a grammar the first call ends the turn. A Muse message to `commentary` (Muse Glimmer 1.5: a user-visible update before or between calls, ended by `<|eom|>`) is content, in order with the answer, as in llama-server, and generation continues after it with or without tools. Muse Glimmer 1.5 takes `reasoning_effort` `low` / `medium` / `high` / `xhigh` (also in `chat_template_kwargs`; default `xhigh`; `minimal` is `low`, `max` is `xhigh`): the template has no off level, so `none` / `off` / `enable_thinking: false` select `low` and open the answer message (` to=user`) directly, where llama-server keeps thinking; any other word is a 400 naming the accepted ones. A Muse message is a thought only when its recipient is exactly `self` (tools such as `get_self_info` are calls). A `</think>` written right after a Qwen XML call that ended an unclosed thought (after `</tool_call>`, before other text) is dropped from the content; elsewhere it is kept as text. After an Inkling tool block, a thought message may follow. Anthropic `stop_reason` is `max_tokens` when the token budget cut the turn, also when it carried calls.

Nemotron-3 (Nemotron-H) reasoning: its chat template reads booleans, not an effort word. `enable_thinking` (default `true`; `false` ends the prompt with `<think></think>` and the model answers directly), `low_effort` (`{reasoning effort: low}` appended to the last user turn, read by the Super template), `medium_effort` (for templates that read it) and `truncate_history_thinking` (default `true`: reasoning of earlier turns is dropped) go in `chat_template_kwargs` on every API, or `--chat-template-kwargs` as a server default. `reasoning_effort` (OpenAI; Responses `reasoning.effort`) is mapped onto them (`none` / `off` -> `enable_thinking=false`, `minimal` / `low` -> `low_effort`, `medium` -> `medium_effort`, `high` / `xhigh` / `max` -> the defaults), and so are the other off switches (Anthropic `thinking: {"type":"disabled"}`, Ollama `think: false`, top-level `enable_thinking: false`); a flag the request sets itself wins over the mapped word, and a flag the template does not read is ignored (the Nano 30B-A3B template reads only `enable_thinking` and `truncate_history_thinking`, so `low` / `medium` leave it unchanged). With thinking on the prompt ends with the open `<think>\n` and the text up to `</think>` is `reasoning_content`; off, the whole text is the answer. The server applies no sampling defaults (greedy unless the request sets them); NVIDIA recommends temperature 1.0 and top_p 1.0 (or 0.95) with reasoning on, temperature 0.6 and top_p 0.95 for tool calling, and greedy decoding with reasoning off, so send those in the request. Ollama's `think` is a boolean or a level (`"low"` / `"medium"` / `"high"`, taken as `reasoning_effort`); the off switch and an effort word may come together (`think: false` with `reasoning_effort: "low"` keeps thinking off and sets `low_effort`).

Where calls open follows llama-server 1.2.0 format by format (`serve/tools/opener.rs`), checked token by token against its own code on each model's vocabulary (`tests/tools_and_templates/tool_parity.rs`, [SERVE_TOOLS.md § Call opening](SERVE_TOOLS.md#call-opening)). Two separate decisions:

- **Grammar arming.** The lazy `auto` grammar sees every generated token, thoughts included, and arms on the format's trigger: Qwen / Hermes JSON on the text `<tool_call>` + newline in any spelling, matched across tokens; Llama 3.x on `{"name":` (bare, or after `<|python_tag|>`); every other format on the marker's special token when the vocabulary has one (`<tool_call>`, `<|tool_call>`, `[TOOL_CALLS]`), else on the marker text (e.g. `<｜tool▁calls▁begin｜>` on R1-Distill, whose vocabulary lacks it). When the trigger ends inside a token, the rest of that token is the first text the grammar checks. A trigger inside a thought arms the grammar too: that thought is then held to a call.
- **Parsing.** Every marker in the answer opens a call region, except in Qwen XML, Gemma 4 and Inkling, where only the marker's special token does (the same text spelled through other tokens is content). Under a forced `tool_choice` every spelling opens one. A Qwen XML, Gemma 4 or Mistral (`[THINK]`) special marker inside an unclosed thought ends the thought (the text before it is reasoning); GLM keeps control-token calls inside thoughts in reasoning and uses the textual `<tool_call>` early-close fallback only when the vocabulary lacks that control token. A region that does not parse is returned as content (llama-server fails the request with HTTP 500). Llama and GLM calls to undeclared functions are content. With reasoning not split (`reasoning_format: none`) a thought is answer text, so a call written in it is parsed, as llama-server does. With reasoning split, a thought's text stays in `reasoning_content`. For interleaved-XML tool families (Qwen XML, GLM, DeepSeek), `<think>` can re-enter reasoning at a completed tool-call boundary (and Gemma 4 can re-enter thought on its special `<|channel>` token); a literal `<think>` inside answer prose remains content.

Grammars: `required` / named `tool_choice` constrains the answer from its first token, so the reply is always a call. llama-server lets free text precede the call, and the model may never call; this difference is deliberate. `auto` and `strict` tools arm the grammar lazily as above, constraining each call to a declared tool name and its parameters. Muse / Inkling `auto` grammars hold one call message at a time and start over for the next (llama-server constrains their whole output). `parallel_tool_calls: false` admits one call in every format, which llama-server's Hermes JSON grammar does not enforce. Grammars admit every layout the parser reads (DeepSeek R1 / V3 and V3.1 calls, Mistral `[CALL_ID]`) and the whitespace llama-server's allow between and after calls. A parameter schema the grammar compiler does not support fails the request only for `strict` tools or a forced `tool_choice`; otherwise that request's `auto` calls are left unconstrained.

Streamed calls are emitted when a call closes: OpenAI `/v1/chat/completions` coalesces per-index start and argument deltas into one `tool_calls` delta (`id` + `name` + full `arguments`) per chunk, while Anthropic `/v1/messages` and Responses `/v1/responses` emit separate start and argument deltas. During quiet periods on streaming tool requests (including while buffering a tool call), SSE endpoints send `: keep-alive\n\n` every `15 s`. `finish_reason` is `tool_calls` when calls were parsed and the turn ended on its own, `length` when the token budget cut it (unclosed buffered calls are dropped at `length` rather than leniently flushed). With `stream_options.include_usage` the usage arrives in a final chunk with empty `choices`. The format is picked from the tokenizer's special tokens (`ToolFamily::detect`, `serve/tools.rs`):

| Family | Call syntax | Detected by |
|---|---|---|
| Qwen2.5 / Qwen3 / Hermes | `<tool_call>{"name":..,"arguments":{..}}</tool_call>` | `<|im_start|>`, `<tool_call>`, or a template that mentions tools |
| Qwen3.5 / Qwen3-Coder / Qwen4 | `<tool_call>\n<function=fn>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` (schema-guided type coercion; string values keep their whitespace minus the framing newlines; a call opened before `</think>` ends the thought) | Qwen4 model, or a template that writes `<function=` + `<parameter=` calls |
| Llama 3 / Llama 4 | `<|python_tag|>{"name":..,"parameters":{..}}` or bare JSON | `<|python_tag|>`, `<|start_header_id|>`, `<|header_start|>` (Qwen JSON when the template uses `<tool_call>`, e.g. Hermes 3) |
| Gemma 4 | `<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>` | `<|tool_call>` + `<tool_call|>` |
| DeepSeek R1 / V3 | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>fn` + fenced JSON | DeepSeek tool or `<｜Assistant｜>` tokens |
| GLM 4.5 / 4.7 | `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` (string values verbatim) | `<arg_key>` + `<arg_value>` |
| Mistral | `[TOOL_CALLS]fn[ARGS]{..}` (v11+, with `[ARGS]`) or `[TOOL_CALLS][{"name":..,"arguments":{..}}]` | `[TOOL_CALLS]` |
| Muse Glimmer | `<|start|>assistant to=fn<|message|><atem:function_calls>\n<atem:invoke name="fn">\n<atem:parameter name="k">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`, one call per message (string values verbatim) | a template that writes `<atem:function_calls>` |
| Inkling 2 | `<|message_model|>fn<|content_invoke_tool_json|>{"name":"fn","args":{..}}<|end_message|>`, one call per block | `<|content_invoke_tool_json|>` + `<|message_model|>` tokens |
| Kimi K2 / Kimi-Linear | `<|tool_calls_section_begin|><|tool_call_begin|>functions.fn:0<|tool_call_argument_begin|>{..}<|tool_call_end|><|tool_calls_section_end|>` | `<|tool_calls_section_begin|>` and `<|tool_call_begin|>` |
| gpt-oss Harmony | `<|channel|>commentary to=functions.fn <|constrain|>json<|message|>{..}<|call|>` | `<|constrain|>`, `<|channel|>`, `<|call|>` and `<|start|>` |
| MiniCPM5 | `<function name="fn"><param name="k">v</param></function>` | a template that writes `<function name=` and `<param name=` |
| LFM2 / LFM2-MoE | `<|tool_call_start|>[fn(a="x", b=1)]<|tool_call_end|>` | `<|tool_call_start|>` with `<|tool_call_end|>`, or `<|tool_list_start|>`, or a template that contains either marker |
| Generic | Qwen JSON `<tool_call>`, declared in a polyfilled system prompt | anything else (templates without tools) |

## Multi-model router

`-m ALIAS=PATH` (repeatable) or `--models-config FILE`, with `--memory-budget BYTES`: per-model slots and settings, `POST /models/load` / `POST /models/unload`, LRU eviction of unpinned models, per-model `429` backpressure, `?model=` selection on `/props`, `/slots`, `/lora-adapters` and `/slots/{id}`, and per-model `/v1/models` and `/metrics` telemetry. Full reference: [SERVE_ROUTER.md](SERVE_ROUTER.md).

## Multimodal embeddings

`POST /v1/embeddings` (also `/embeddings`, plus `POST /api/embed` on the standalone
bidirectional encoder server) accepts text, token IDs, images, ordered video frame
images, bounded single-stream Motion JPEG AVI 1.0 clips, GIF and APNG animations, and WAV audio.
Attach the projector for each modality with `--mmproj`.
Compatible standard causal stacks and BERT-family encoders such as
EuroBERT can use the `qwen3vl_merger` vision and `qwen2.5o` Whisper audio projectors.
Attachment checks projector width and tokenizer markers. Audio HTTP input is supported on
`/v1/embeddings`, `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`
([generation audio input](#image-and-audio-input---mmproj)).

```json
{
  "input": [
    {"text": "An image", "image_url": "data:image/png;base64,..."},
    {"content": [
      {"type": "text", "text": "An ordered sequence"},
      {"type": "video_frames", "video_frames": [
        "data:image/png;base64,...",
        {"url": "data:image/png;base64,..."}
      ]}
    ]},
    {"content": [
      {"type": "input_text", "text": "An audio clip"},
      {"type": "input_audio", "input_audio": {"format": "wav", "data": "BASE64_WAV"}}
    ]}
  ]
}
```

Each item yields one embedding. An item may be a single typed part, an object
with `content` (a string or ordered typed parts), or a shorthand object with
`text`, `image_url`, `input_image`, `video_frames`, `input_audio`, or `audio_url`.
An item can mix media modalities. A top-level array
consisting entirely of typed parts describes one input. Wrap each part sequence
in its own `content` object or nested array for a batch. Typed text parts accept
`text` or `input_text` as the type. Typed `video_frames` parts also accept the
`frames` field.

Each image or still frame requires an image base64 data URI. Each video needs at least
one frame. An animated WebP entry in `video_frames` expands to its composited frames
in file order. A `video_frames` entry may also be a URI string or `{"url": "..."}`
object containing a `data:video/x-msvideo;base64,...` URI for a single-stream AVI 1.0
clip with baseline Motion JPEG, `data:image/gif;base64,...` for GIF animation, or
`data:image/png;base64,...` or `data:image/apng;base64,...` for APNG animation.
Two reachable GIF image descriptors select strict GIF decoding. A PNG with a pre-IDAT
animation control declaring at least two frames selects strict APNG decoding.
Both emit composited canvases in file order and must be the sole entry in their
`video_frames` part. The explicit `image/apng` type requires an APNG with 1 to 32 frames.
AVI can appear alongside still frames in its part.
The request can contain one encoded clip, up to 16 standalone images, and up to
32 images plus expanded video frames in total. Standalone animated WebP and GIF
images use their first frame. Single-frame GIFs and static or one-frame PNGs
sent as `image/png` use the still-image path in `video_frames`. PNGs in still
image slots decode their default IDAT image.

Encoded clips enforce a 16 MiB decoded size limit (checked from the base64 length
before decoding), 4 MiB per sample, 2048 pixels per edge, 2,097,152 pixels per frame,
and 64 MiB of live preparation memory per clip. AVI allows up to 1024 RIFF chunks.
GIF allows up to 1024 blocks and 131,072 sub-blocks. APNG allows up to 8192 chunks.
The preparation limit accounts for the live animation canvas and any disposal snapshot. When a request carries an encoded
clip, the combined visual total across all standalone images, image/WebP frames, and
clip frames is capped at 32 frames and 8,388,608 total pixels before pixel decode.
Active HTTP video preparation shares a process-wide 256 MiB pool (`64 MiB` per clip,
up to 4 concurrent clips). The server acquires a lease before allocating the decoded
file buffer and releases it when the prepared frames are dropped. When the pool is
full, the response is HTTP 429 `rate_limit_error` (`"server video preparation budget is full"`)
with `Retry-After: 1`. The server checks expanded context bounds and encoder batch
limits before decoding pixels and decodes the full clip before reserving
`MediaStore` handles or preparing sibling parts so corrupt trailing frames do not leak
handles.

Unrecognized encoded video containers in `video_frames` return HTTP 400
(`"video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation"`). Unsupported
AVI streams retain `"video: expected AVI with one baseline MJPEG stream"`. Animated GIF
under another image MIME or the AVI MIME returns HTTP 400
(`"video: animated GIF must use data:image/gif;base64,... URI"`). APNG under a
different image MIME returns HTTP 400
(`"video: animated PNG must use data:image/png;base64,... or data:image/apng;base64,... URI"`).
`data:video/gif`, `data:video/png`, and `data:video/apng` are refused. A GIF or APNG
clip sharing its part with another entry returns HTTP 400
(`"video: encoded video must be the only entry in its video_frames part"`). Multiple
encoded clips in a request return HTTP 400
(`"at most one encoded video clip is supported per request"`).
`input_video` / `video_url` fields or encoded video (including `image/apng`) in
image slots on embedding endpoints return HTTP 400
(`"encoded video input is supported only in video_frames on embedding endpoints"`).
Non-embedding handlers that reach the structured-video check — causal single-model and
router chat, completions, responses, messages, token-count, rerank, and Ollama routes
(including causal/router `/api/embed` and `/api/embeddings`), plus standalone encoder
`/v1/rerank` (`/rerank`) — return that video-specific HTTP 400 in their native error
format while preserving mode and endpoint precedence: causal `--embeddings` and routed
embeddings-only models still return the generation-only HTTP 400 on generation/rerank
routes (e.g. `/v1/chat/completions`), and the standalone bidirectional encoder returns
its bidirectional-encoder HTTP 400 on `/v1/chat/completions` (`/v1/completions`,
`/completion`, `/v1/messages`) and HTTP 404 on unsupported routes such as
`/v1/responses`.

A separate limit allows four audio clips across
the request. `input_audio` takes `{"format":"wav","data":"BASE64_WAV"}` (the format
is case-insensitive). `audio_url` takes a `data:audio/wav;base64,...` URI string or
a `{"url":"..."}` object. The URI also accepts `audio/x-wav` and `audio/wave`.

Each WAV must be 16 kHz, mono or stereo, with PCM16 or IEEE float32 samples, up
to 30 seconds and 16 MiB. An odd-sized RIFF chunk needs its pad byte inside the
declared RIFF extent, including the final chunk. Each audio clip's projector output is capped
at 1500 tokens. Invalid media, missing projectors, remote URLs, and `file://`
URLs receive HTTP 400. For causal media requests, an unsupported host or absent
`max_position_embeddings` returns HTTP 400 `invalid_request_error` before media
header planning. The server checks expanded token counts against the server context
and model limit before pixel or PCM decoding. A sequence over the effective
limit, including an explicit zero, returns HTTP 400 `context_length_exceeded`.
On an encoder server, a request over the batch work limit receives HTTP 413 before
pixel or PCM decoding. Usage counts include expanded media positions.

See [multimodal splicing and pooling](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2).

## Encoder models

Pointing `-m` at a bidirectional encoder (BERT / RoBERTa / XLM-R, `nomic-bert`, ModernBERT, Jina-BERT v2, NeoBERT, EuroBERT, EmbeddingGemma, T5 encoder; SafeTensors directory or GGUF) starts the encoder server: `POST /v1/embeddings` (`/embeddings`), `POST /api/embed`, `POST /v1/rerank` (`/rerank`), `GET /health`, `GET /v1/models`, `GET /props` (`model_alias`, `is_vision_loaded`, `vision_resident_bytes`, `vision_loads`, `vision_evictions`), and `GET /metrics` (Prometheus `rustymetal:vision_*` series when started with `--metrics`, else `501 not_supported_error`); chat and completion endpoints answer `400`. When a vision `--mmproj` is attached, standalone encoders also support `--vision-residency` and `--vision-idle-ttl` (returning HTTP `503` `vision_projector_oom` on `/v1/embeddings` and `/api/embed` when `lazy-unreserved` live headroom is exhausted, and evicting idle projectors on the worker thread). `--pooling` is accepted there except `"none"` (`"pooling_type \"none\" is not supported on /v1/embeddings"`); an omitted request pooling uses that server default, and an over-long input is HTTP 400 `context_length_exceeded`. `--embeddings` is a separate causal-server mode (0 KV) and is not how this encoder path is selected. A fixed pool of HTTP workers (`4 x --slots`, clamped to `8..=512`, `ingress::MAX_GENERATION_WORKERS`) serves at most `4 x workers` queued connections (`503 server_busy` beyond). Each request takes at most 2048 inputs and 300,000 tokens, and each forward at most 8 GiB of attention scores: larger batches run as micro-batches, and a single input over the budget gets `413 request_too_large`. Decoder-only flags (`--loop-guard`, `--lora`, `--fuse-adapter`, `--draft-model`, `--mtp`, `--mtp-model`, `--control-vector`, `--f32-residual`, `--loop-passes`, `--autotune`, `--recalibrate`, `--attn flash`, `--slot-save-path`, `--cache-disk`, `--context-shift`, `--reasoning-cache-policy`, `--sort-tools`, `--paged-kv`, `--kv-*`, `--[no-]spill-deterministic`, `--rewind-*`, `--offload` and the other offload flags (`--mem-budget` / `--mem-budget-mib`, `--moe-cache-mib`, `--pin-moe-layers`, `--ple` / `--shard`, `--engram`), `--no-arch-sampling-defaults`) are refused at startup. Details: [FP_CONTRACT_ENCODERS.md](FP_CONTRACT_ENCODERS.md), section 7.

`POST /v1/rerank` and `POST /rerank` are the generation lane. The request and response match the decoder rerank: `id` is `rerank-rx-{n}`, `model` is the alias, results are rank-ordered `index` plus `relevance_score`, `document.text` is present only when `return_documents` is true, and `usage.prompt_tokens` equals `usage.total_tokens`. Each document is one pair forward (`forward_with_types` of `(query, document)`); those two usage fields are the sum of the pair lengths. A non-empty `instruction` is `400`. An absent or empty `instruction` scores the pair as written and does not insert the Qwen3 default. `relevance_score` is the sigmoid of the one classification logit, so it stays in `[0, 1]`. BERT applies `pooler.dense`, tanh, then `classifier` to `h[0]`. RoBERTa / XLM-R applies `classifier.dense`, tanh, then `classifier.out_proj`. A checkpoint with no one-label head, and Gemma or T5, answers `400`. The decoder `/v1/rerank` path is unchanged.
