# `rustymetal serve`: multi-model router

One process serves several models on one port. A single GPU coordinator thread steps every loaded
model; each model keeps its own slots, KV caches, queue and chat template. Code:
`crates/rustymetal/src/serve/{router,router_serve,coordinator,loader,config}.rs`,
`serve/router/handle.rs`. Tests: `crates/rustymetal/tests/serve_router/`,
`crates/rustymetal/tests/serve_router/router_config.rs`. The single-model server is described in
[SERVE_REFERENCE.md](SERVE_REFERENCE.md).

## Starting the router

```sh
# Several models from the command line (shared flags apply to every model)
rustymetal serve -m chat=./Qwen3-8B-Q4_K_M.gguf -m small=./Qwen3-0.6B-Q8_0.gguf --memory-budget 48G --metrics

# Per-model settings from a JSON file
rustymetal serve --models-config models.json --port 8090
```

The router runs when `-m` / `--model` is given as `ALIAS=PATH`, or more than once (a positional
model path counts as one more). Without `ALIAS=`, the alias is the file stem with any
`-00001-of-0000N` suffix removed. Duplicate aliases are refused. A single `-m ALIAS=PATH` runs the
router in single-model compatibility mode (`-m ALIAS=PATH,mmproj=PATH` or a repeated `,mmproj=PATH` gives that model its projectors): requests without `"model"`, or naming an unknown model,
go to that model.

**With several `-m`:** every model gets a copy of the shared flags (`--slots N`, `--ctx-size`,
`--prefill-chunk`, `--profile`, `--coop-prefill-chunk`, `--max-tokens`, chat-template flags,
`--reasoning-format`, `--reasoning-cache-policy`, `--sort-tools`, `--loop-guard`, `--loop-guard-close-ratio`, `--effort-elasticity`, `--effort-default`, `--no-arch-sampling-defaults`, `--temp`/`--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`/`--pres-penalty`, `--kv-*`, `--mtp`, `--mtp-p-min`, `--mtp-min-accept`, `--pruned-draft-head`, `--pruned-draft-head-table`, `--rewind-slots`, `--rewind-budget-mib`, `--spec-ngram*`, `--spec-max-ctx`, `--draft-max/-min/-p-min`, `--lora*`,
`--slot-save-path`, `--cache-disk*`, `--context-shift`, `--keep`, `--paged-kv`, `--[no-]spill-deterministic`, `--attn`, `--matmul`,
`--f32-residual`, `--loop-passes`, `--fast`, `--exact`, `--t2`, `--cpu`, `--no-tune-profile`, `--no-autotune`, `--autotune`, `--recalibrate`). `--slot-save-path DIR`, `--cache-disk DIR`, and `--kv-spill-dir DIR` become
`DIR/<alias>` per model. `--mtp-model`, `--fuse-adapter`, `--draft-head`, `--draft-model`, `--wsp-patch`, the WSP scale flags, and `--allow-routed-experts` are refused at startup (also with a single
`-m ALIAS=PATH`). Set `mtp_model`, `fuse_adapter`, `draft_head`, `draft_model`, `wsp_patch`, and `wsp_allow_routed_experts` in `--models-config`. Other refused flags include `--mmproj` (use `-m ALIAS=PATH,mmproj=PATH,mmproj=PATH`),
`--image-min-tokens` / `--image-max-tokens` (use the
`--models-config` fields), `--vision-residency` / `--vision-idle-ttl` (standalone-only, refused with exit `2` as `"--vision-residency and --vision-idle-ttl require a standalone model"` and having no `--models-config` equivalent), `--alias`,
`--control-vector*` (including `--control-vector-layer-range`), the single-model sizing
presets `--low-mem` and `--slots auto` (give `--slots N`, or per-model fields in a config file),
the offload flags `--offload-embed` and `--mem-budget` / `--mem-budget-mib` (exit `2` with `-m ALIAS=PATH` / several `-m`; set `"offload_embed"` and `"mem_budget"` in `--models-config`),
and the single-model SSD offload flags `--offload`, `--moe-cache-mib`,
`--pin-moe-layers`, `--ple`/`--shard` and `--engram` (no `--models-config` equivalent).
Either form of the single-model budget conflicts with `--memory-budget` (exit `2`).

**With `--models-config FILE`:** the file defines everything; on the command line only `--host`,
`--port`, `--api-key`, `--metrics`, `--memory-budget`, `--prefill-time-budget-ms` and the process-wide loading flags `--prefetch` and `--no-mmap` override it. For `api_key`, precedence is CLI `--api-key` > non-empty file `api_key` (an empty `""` or `null` is ignored) > non-empty `RUSTYMETAL_API_KEY`. Any other flag, and a model
path, is refused at startup (exit `2`) with an error naming the flag and the file field to set instead
(e.g. `--ctx-size` -> `"ctx_size"`), or saying it has no file equivalent.

Every model with `preload: true` (the default) is loaded before the port accepts requests; startup
fails if their estimates together exceed the memory budget. Before binding the listener, router startup also validates every `offload_embed: true` entry (including `preload: false`) against `--no-mmap`, `cpu: true`, `fuse_adapter`, and GGUF untied-embedding eligibility (`precheck_router_embed`, exit `2` on invalid config). Models default to `ExecMode::Fast`
(`"exact": true` or `--exact` for T2). Fast decoders resolve a [tune profile](SERVE_TUNING.md#tier-t1-tune-profile)
for each admission attempt, including preloads and on-demand loads. Admission
reserves for a cached slot increase or unquantized KV where eligible, resolves header-only GGUF placement (`offload_embed`, MoE partitioning, Auto KV dense-vs-sealed selection honoring unified profile KL rejection, and pre-open bundled MTP fencing when `mtp_draft_k: 0`, cached `spec_k: 0`, or Rung 2/3 auto-offload applies), and keeps
the configured estimate when a cached reduction depends on load-time checks.
The load uses the same resolved profile and GGUF placement plan. Explicit file settings take precedence.
Omitted `"attn"` or `"attn": "auto"` resolves once the model is loaded (`resolve_router_attn`) to
`Flash` in `ExecMode::Fast` when supported by the model and resolved KV config (including `paged_kv: true` with `head_dim <= 512`, and `C == 0` Llama 4), and `Exact` under
`exact: true`/`cpu: true`, chunked `C > 0` Llama 4 iRoPE, or non-Flash models; explicit `"exact"` or `"flash"`
stays fail-closed (refusing `"attn": "flash"` on chunked `C > 0` Llama 4 GGUF pre-bind with exit `2`) and overrides cached tune-profile `attn`.
A configured external draft inherits the loaded target's attention implementation.
If the target uses Flash and the draft model or its draft KV
configuration does not support Flash, the draft uses Exact attention.
Set per-model `"no_tune_profile": true` to bypass cached profiles with zero disk I/O (default `false`), `"autotune": true` to calibrate on cache miss (default `false`), or `"recalibrate": true` to force fresh calibration and atomic overwrite (default `false`; bidirectional encoders refuse `autotune`/`recalibrate`).

## `--models-config` JSON

```json
{
  "host": "127.0.0.1", "port": 8080, "api_key": null, "metrics": true,
  "memory_budget": "48G", "default_model": "chat", "auto_load": false,
  "defaults": { "ctx_size": 8192, "prefill_chunk": 512, "max_queue_depth": 32 },
  "models": [
    { "alias": "chat", "path": "/models/a.gguf", "slots": 4, "weight": 3, "pinned": true },
    { "alias": "embed", "path": "/models/b.gguf", "slots": 1, "preload": false,
      "lora": ["/adapters/x", { "path": "/adapters/y", "scale": 0.5 }] }
  ]
}
```

Top level: `host`, `port`, `api_key`, `metrics` (default false), `default_model` (used when a
request names no model), `auto_load` (default false), `memory_budget` (bytes, or a string with a
`K`/`M`/`G`/`T` binary suffix), `prefill_time_budget_ms` (positive integer, default none = off; CLI
`--prefill-time-budget-ms`, refused in single-model mode), `defaults` (model fields applied to
every entry first) and `models` (required, non-empty).

| Model field | Default | Meaning |
|---|---|---|
| `path` | *(required)* | `.gguf` (first shard of a split file) or safetensors directory |
| `alias` | file stem | Name used in `"model"` and `?model=` |
| `slots`, `ctx_size`, `prefill_chunk`, `coop_prefill_chunk`, `max_tokens`, `profile` | `2`, `32768`, `2048`, none, `512`, `auto` | Same settings as the CLI flags. Router `slots` requires an integer. See [serving profiles](SERVE_REFERENCE.md#serving-profiles) for accepted `profile` values and the process-wide grammar cache effect of `code`. |
| `max_queue_depth` | `64` | Queued requests (generation + embed + rerank) before `429`; `0` = unbounded |
| `weight` | `1` | Deficit weighted round-robin share (values below 1 become 1) |
| `pinned` | `false` | Never evicted |
| `preload` | `true` | Load at startup |
| `auto_load` | router's `auto_load` | Load on the first request instead of answering `503` |
| `jinja`, `chat_template`, `chat_template_kwargs`, `reasoning_format`, `reasoning_cache_policy`, `sort_tools` | as `serve` (`auto`, `false` for the last two) | Chat rendering (`reasoning_format`: `deepseek`, `auto` or `none`; `reasoning_cache_policy`: `off`, `rehydrate`, `excise` or `auto`; `sort_tools`: sort tools by name and sort schema property keys; [SERVE_REFERENCE.md](SERVE_REFERENCE.md#prompt-cache-isolation-reasoning-policy--diagnostics)) |
| `loop_guard`, `loop_guard_close_ratio`, `effort_elasticity`, `effort_default` | `false`, `0.85`, `false`, `null` | [Reasoning and tool loop guard](SERVE_REFERENCE.md#reasoning-and-tool-loop-guard). Explicit `loop_guard: false` clears inherited modifiers. `effort_elasticity: false` clears the inherited default effort, and `effort_default: null` clears only the default effort. Use these keys under `defaults` or in `models[]` (top-level keys, `embeddings: true`, and bidirectional encoders are refused). With repeated `-m` instead of a file, the four corresponding CLI flags apply to every entry. |
| `kv_dtype`, `kv_quant`, `kv_sparse_top_k`, `kv_sparse_delta`, `kv_tq4_protect_boundaries`, `kv_window`, `kv_sinks`, `paged_kv`, `kv_spill_dir`, `kv_gpu_pages`, `kv_spill_kappa`, `spill_deterministic`, `kv_spill_transcode_v2b`, `attn`, `matmul`, `f32_residual`, `loop_passes` | as `serve` | KV cache, tiered spilling, kernels, and looped-pass clamping (`kv_quant`: `auto`, `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, `tq-k3v2`; `kv_sparse_top_k`: integer `>= 1` for Fast sparse decode on sealed KV or eligible Classic absorbed MLA, or `null` to clear an inherited default; `kv_sparse_delta`: `off` (default), `diag`, or `phase-smooth` (requires `kv_sparse_top_k`); sealed KV requires `kv_quant` in `tq4`/`tq-k4v2`/`tq-k3v2` and non-`f32` `kv_dtype`; Classic MLA uses the unquantised latent cache, including after the `tq4` / `tq-k8v4` bypass; both require Fast GPU (`exact: false`, `cpu: false`), no `kv_window`, no explicit `kv_tq4_protect_boundaries`, and `embeddings: false`; `kv_tq4_protect_boundaries` applies only to legacy `tq4`/`tq-k8v4` and is refused with sealed `tq4`; positive `kv_sinks` requires `kv_window` after per-model defaults are applied; `paged_kv`: boolean opting into the block-paged KV scheduler (Fast GPU or `exact: true`/`cpu: true`; accepts `attn: "auto" | "exact" | "flash"` with `head_dim <= 512` for Flash; Llama 4 GGUF is dense-only on global NoPE layers with `kv_quant: "auto"` resolving to `none`, per-slot open iRoPE chunks capped at `min(C, ctx)`, and explicit non-dense `kv_quant`, `kv_sparse_top_k`, chunked `C > 0` `attn: "flash"`, dynamic RoPE, malformed headers, and budget overflows refused pre-bind with exit `2`), requiring no `embeddings`/`kv_window`/`kv_sinks`/`context_shift`/`slot_save_path`/`cache_disk`/speculative/`mmproj`. Fast GPU `tq4`, `tq-k4v2`, and `tq-k3v2` use a raw 16-token sink and 64-token sealed pages with optional `kv_sparse_top_k` and tiered spilling (`kv_spill_dir`, `kv_gpu_pages >= 1` [default `64` when `kv_spill_dir` is set], `kv_spill_kappa >= 1`, `spill_deterministic`, `kv_spill_transcode_v2b`; requires `paged_kv: true`, Fast GPU sealed KV, and at least one of `kv_spill_dir` or `kv_gpu_pages`; `defaults.kv_spill_dir` is scoped per model alias and duplicate `kv_spill_dir` paths across `models[]` are refused pre-load; responses emit `X-RustyMetal-Kv-Spill` and `rustymetal:model_kv_spill_*` metrics). Dense, legacy `tq4` (Exact or CPU), and `tq-k8v4` use 256-token blocks. The router estimate includes bucketed pool storage and reserves space for sealed sinks, raw tails, sparse forests, per-slot and radix recurrent state on supported hybrids, per-slot/radix SWA rings plus gather/Exact-global workspace on Gemma 4 and Muse-Glimmer (honoring `f32_residual`, `exact`/`cpu`, and explicit `attn`; preloaded Muse-Glimmer `paged_kv` entries also run a cumulative pre-bind budget check via `precheck_router_muse_paged_preload` before opening sockets or mapping weights, exiting `2` on invalid/oversized configs), and per-slot/radix iRoPE chunks plus Exact workspace and shared effective-cap offload planning on Llama 4; `attn`: `auto` (default: `flash` in Fast when supported, `exact` under `exact`/`cpu`/non-Flash models; clears an inherited explicit override), `exact`, or `flash` (explicit `exact`/`flash` stays fail-closed and overrides cached tune-profile `attn`); `matmul`: `exact`/`split-k`; `loop_passes`: integer `1..=P` clamping single-span looped decoders `Inkling-2`, `Nanbeige`, or `GLM 5.4`, validated header-only at startup (`exit 2` on non-looped, encoder, or out-of-range) and folded into persisted KV `model_id` as `;loop_passes=N`) |
| `exact`, `cpu`, `no_tune_profile`, `autotune`, `recalibrate` | `false` each | `exact: true` selects `ExecMode::Exact`; `cpu: true` runs on the CPU reference (implies exact). `cpu` and `exact` merge per-model values over `defaults` before normalizing: combining effective `cpu: true` with `exact: false` is refused (`cpu execution requires exact mode (cannot combine cpu: true with exact: false)`), while a model entry with `cpu: false` overrides `defaults.cpu: true` to run on GPU (Fast unless `exact: true`). `no_tune_profile: true` bypasses cached unified/legacy profiles with zero disk I/O (`--no-tune-profile` / `--no-autotune`); `autotune: true` calibrates on cache miss (`--autotune`); `recalibrate: true` forces fresh calibration and atomic overwrite (`--recalibrate`; bidirectional encoders refuse `autotune`/`recalibrate`) |
| `mtp_draft_k`, `mtp_model`, `mtp_draft_p_min`, `mtp_min_accept`, `draft_model`, `draft_head` | `3`, none, `0.0`, `0.12`, none, none | MTP depth (`0` excludes bundled MTP tensor ranges from device weight windows and prefetch, and refuses any non-null `mtp_draft_p_min` including one inherited from `defaults`); per-model external NemoChonk MTP sidecar GGUF path (refused under `defaults`; defaults `K = 3` and protects against cached `spec_k = 0`; refuses `mtp_draft_k: 0`, `lora`, `draft_model`, `draft_head`, `embeddings: true`, inline MTP, encoders, and non-NemoChonk trunks; router estimate charges sidecar weights + `1.5 KiB/tok * ctx * slots` and folds `+mtp:<id>` into `persist.model_id`); MTP draft top-1 probability cutoff in `[0, 1]` (`0.0` = off, `--mtp-p-min`; not read by the batched `B >= 2` Qwen4 path); per-request MTP/sidecar backoff acceptance threshold in `[0, 1]` (`0.12`, `--mtp-min-accept`); same-vocab draft model path (auto-detects a `rustymetal.draft_head` sidecar); explicit sidecar artifact path (refuses non-sidecar checkpoints, `draft_model`, positive `mtp_draft_k`, and `embeddings: true`) |
| `offload_embed`, `mem_budget` | `false`, none | `offload_embed: true` forces host-memory gathering for an untied GGUF `token_embd.weight` (checked pre-bind; requires a GGUF decoder with separate `output.weight`; refused with `cpu: true`, `--no-mmap`, or `fuse_adapter`). Setting `offload_embed: false` on a model restores automatic GPU placement when `defaults` sets `true`. `mem_budget` sets a per-model working-set cap as a byte integer `>= 1 MiB` or a binary-suffix string such as `"48G"` (rounded down to whole MiB); the effective cap is `min(mem_budget, min(router_budget, host_usable) - used)`. |
| `spec_max_ctx`, `spec_max_slots` | unlimited, `8` | Upper bounds on per-slot context length and live active slots eligible for speculative verification (further bounded by startup headroom resolution) |
| `pruned_draft_head`, `pruned_draft_head_table` | `"off"`, `mtp_vocab_freq.bin` in the model directory or next to the GGUF | `"off"`, `"auto"`, `"256"`, or `"512"` (numeric `256` and `512` are also accepted). The optional string path overrides the sidecar location. [Pruned MTP draft head](SERVE_REFERENCE.md#pruned-mtp-draft-head) |
| `rewind_slots`, `rewind_budget_mib` | `4`, `512` | Per-slot turn-end rewind ring depth (`0..=16`; `0` disables) and pageable host-RAM budget in MiB (`0` disables). Single-model `--low-mem` uses `1` and `128` instead; the router refuses `--low-mem`. Snapshots are only for full-mode recurrent/hybrid caches ([SERVE_REFERENCE.md](SERVE_REFERENCE.md#kv-persistence--context-management)) |
| `mmproj`, `allow_mmproj_mismatch`, `image_min_tokens`, `image_max_tokens`, `embeddings`, `pooling` | none | `mmproj` is a string or an array of strings (vision and/or audio projector GGUFs; [VISION.md](VISION.md), [SERVE_REFERENCE.md](SERVE_REFERENCE.md#image-and-audio-input---mmproj)). The configured vision and audio towers attach and validate headers without mapping projector weights on compatible models, materialize weights lazily on first encode via retryable single-flight loading, and share one 256 MiB projector-output cache at runtime. `allow_mmproj_mismatch` overrides a non-structural task/name-tag mismatch. Image-token limits need a vision `mmproj` on that model (refused at config parse without `mmproj` and at load with audio-only `mmproj` as `"--image-min-tokens / --image-max-tokens need a vision --mmproj"`; limits under `defaults` are ignored by models without `mmproj`); `mmproj` is refused under `defaults` (`"mmproj" is a per-model field`). A missing projector file is an error. The estimate charges every projector file's bytes plus `vision::DEFAULT_MEDIA_BUDGET` (256 MiB) times the modality count (`clip.has_vision_encoder` + `clip.has_audio_encoder` per file, at least 1 when any file is set). `embeddings: true` is embeddings-only (0 KV bytes in the estimate, slots 0) and cannot be combined with `draft_model` or `draft_head` (`models[{idx}]: "embeddings" cannot be combined with "draft_model"` / `"draft_head"`). `pooling` is `auto` (omit / null), `mean`, `cls`, `last`, or `none`; causal models accept only `last` and `mean`. |
| `arch_sampling_defaults` | `true` | When `false`, skip HF `generation_config.json` and the architecture preset (`L3` and `L4`). CLI `--no-arch-sampling-defaults` |
| `sampling_defaults` | none | Server sampling object (`L2`): `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, and also `frequency_penalty`, `repeat_penalty`, `repeat_last_n` (no CLI flag for those three). Unknown keys fail closed. Precedence, presets, and `GET /props`: [SERVE_REFERENCE.md](SERVE_REFERENCE.md#sampling-defaults) |
| `wsp_patch` | none | Path to a WSP JSON patch or generic edit bundle to replay at load, or a `wsp-lowrank-edit-v1` bundle to mount on GLM-5 GGUF or HF Safetensors. [Patch admission and interaction rules](SERVE_REFERENCE.md#weight-space-patches). |
| `wsp_scale`, `wsp_loop_scale`, `wsp_coda_scale`, `wsp_mtp_scale` | `1.0` for `wsp_scale`, inherited from `wsp_scale` for each region | Finite numeric gains for Safetensors patch files. Explicit model gains require an effective `wsp_patch`. Models without a patch clear any inherited gains. Low-rank gains must remain finite as F32. |
| `wsp_allow_routed_experts` | `false` | Allows supported [routed-expert operations](CLI_WSP.md#routed-expert-edits-and-replay) in JSON replay. A model entry with explicit `true` requires an effective `wsp_patch`. A value inherited from `defaults` applies only to entries with an effective patch; a model can override it with `false`. |
| `lora` | none | Up to `16` adapter paths, or `{"path", "scale"}` objects, loaded with ids `0..15` (at most `4` active per slot/request; per-request `"lora"` and `POST /lora-adapters` also accept optional `"modality"` in `"all"\|"text"\|"vision"\|"audio"`) |
| `fuse_adapter` | none | Nonempty PEFT-style adapter directory path for one model. Omit or use `null` to disable. A non-null value under `defaults` is refused. On the same model, conflicts with `lora`, `offload_embed: true`, positive `mtp_draft_k`, `mtp_model`, `draft_head`, `autotune`, `recalibrate`, `f32_residual`, and `wsp-lowrank-edit-v1`. Another model can use `lora`. |

Router startup checks the adapter directory and base metadata for every configured fusion entry,
including `preload: false`. For a lazy load, the router repeats those checks during memory
estimation before it can evict siblings. The loader checks again after any required eviction
and before loading weights. A `draft_model` path recognized as a target-conditioned sidecar is
refused by the loader. Fusion disables automatic and cached inline MTP, uses cached tune profiles
only, and leaves `GET /lora-adapters` empty for that model. Decoder `GET /props` reports the
[fused adapter summary](SERVE_REFERENCE.md#sampling-defaults). The content tag is part of the
[KV cache identity](SERVE_PERSISTENCE.md#file-format-and-fingerprint).

Routed Chat Completions, Responses, Messages, and embedding requests use the selected model's
attached projectors and context limit. Routed `/v1/embeddings` (`/embeddings`) supports
bounded single-stream MJPEG AVI, animated GIF, and APNG in `video_frames` under the process-wide 256 MiB video
preparation pool; routed non-embedding routes (including `/api/embed` and `/api/embeddings`)
resolve the target model and apply embeddings-only generation refusals first, then refuse
structured encoded video inputs with the video-specific HTTP 400 in the route's native error
format. Decoder `GET /props` reports the selected model's
`modalities.vision`, `modalities.audio`, `is_vision_loaded`, `vision_resident_bytes`,
`vision_loads`, and `vision_evictions`. Routed Responses audio requires an explicit boolean
`store`. A continuation can replay audio from the selected loaded model's response history.
Both token-count routes reject audio. See [chat image and audio input](SERVE_REFERENCE.md#image-and-audio-input---mmproj) and [multimodal embeddings](SERVE_REFERENCE.md#multimodal-embeddings).

Not settable in the file: KV persistence (`--slot-save-path`, `--cache-disk*`, `--context-shift`,
`--keep`), control vectors, n-gram / draft-length tuning, `--lora-init-without-apply` and
`--low-mem`.

## Memory budget, loading and eviction

`--memory-budget BYTES` (or `memory_budget`) bounds resident plus loading models. The default is the
usable memory (the smaller of the recommended working set and physical RAM minus
`max(16 GiB, RAM / 5)`) less a 4 GiB activation reserve. Before a load, the router estimates the
model from file headers without mapping weights: the weight files (all shards, plus the draft
model or sidecar artifact) plus `slots` × the KV of `ctx_size` tokens (GGUF: layer and KV-head geometry from the header,
MLA latent size, and `auto` / sealed KV residency via `ModelByteInventory` included). Once loaded, a model reserves `weights + slots × KV(ctx_size)` (including
sidecar weights and per-slot sidecar draft ring bytes, which also feed `resolve_spec_headroom`).

| Request | Reply |
|---|---|
| `POST /models/load` (`/v1/models/load`) `{"model": "alias"}` | `200 {"status":"loaded","model","memory_bytes"}`. A missing, empty or non-string `model`, or a failed model memory estimate, returns `400 invalid_request_error`. An unknown alias returns `404 model_not_found`. A model that cannot fit the budget returns `507 insufficient_memory`. A failure during model load or attach returns `500 server_error` and marks the model `unhealthy`. |
| `POST /models/unload` (`/v1/models/unload`) `{"model": "alias"}` | Drains the model (no new jobs; queued ones are answered), then drops its weights and KV: `200 {"status":"unloaded","model"}`; `409 conflict_error` while it is loading |

When a load does not fit, ready unpinned models loaded from a path are evicted, idle ones first, then
least recently used, until it fits. A request for a model that is not loaded gets
`503 model_not_loaded` unless `auto_load` is on (then it loads, evicting as above); a request for a
loading model waits up to 300 s; draining and unhealthy models answer `503`. Model states:
`unloaded`, `loading`, `ready`, `draining`, `unhealthy`. A panic or fatal error while stepping one
model marks it `unhealthy`, fails its active and queued requests with `503` and drops its weights;
the other models keep serving. `POST /models/load` on an unhealthy model reloads it.

## Scheduling and backpressure

Each coordinator cycle runs a decode pass and then a prefill pass, each choosing among models by
deficit weighted round-robin on `weight`. In the prefill pass the chosen model runs at most one
embedding job, one rerank job and one prefill chunk. The decode pass can also piggyback
one prefill chunk when exactly one model has decode work. Each model's queue holds at most
`max_queue_depth` jobs (CLI `-m` models: 64); a full queue answers `429` (`rate_limit_error`, "model
request queue is full") for that model only, with `Retry-After: 1` (OpenAI-, Anthropic- and
Ollama-format errors alike). Too many open connections get
`503 server_busy`.

Prefill scratch and time-budgeted prefill chunks: the resident exact-attention prefill scratch buffer
(`alloc::PREFILL_SCRATCH`, 1–4 GiB) is pinned across the decode pass while any model still has a
prefill pending, so a sibling model's decode does not release it between chunks (`PrefillScratchPin`;
it is cleared on `!any_work` and in the shutdown epilogue, and `clear_cache()` /
`set_max_cached_bytes(0)` force-clear it). `--prefill-time-budget-ms MS` (JSON
`prefill_time_budget_ms`, default off; `MS` must be `>= 1`, exit 2 otherwise) caps a prefill chunk
only while a sibling model has decode work: the chunk is the policy chunk (`--profile` /
`--coop-prefill-chunk` / `chunk_for_slots`) capped by `floor(MS / ewma_ms_per_tok)` quantized **down**
to the power-of-2 ladder `[64, 128, 256, 512, 1024, 2048]` (floor 64, cold-start cap 512 before any
sample). The per-model pace EWMA (`alpha = 0.25`, reset on attach / unload / unhealthy) is timed
around `step_one_prefill` and counts only forward-evaluated prompt tokens (cancelled prefills and
radix prefix reuse do not feed it).

## Selecting a model

| Endpoint | Selection |
|---|---|
| POST endpoints (`/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, `/apply-template`, `/api/chat`, `/api/generate`, `/api/embed`, ...) | `"model"` in the JSON body |
| `GET /props`, `GET`/`POST /lora-adapters`, `POST /slots/{id}?action=...` | `?model=ALIAS` (form-decoded: `%XX`, `+`) |
| `GET /slots` | All models' slots, each with `"model"`; `?model=ALIAS` filters |

Resolution: the exact alias; with no model given, `default_model`, else the only model; otherwise
`400` (missing `"model"`) or `404 model_not_found`.

## Telemetry

- `GET /v1/models` (`/models`): one entry per configured model, loaded or not, with a `rustymetal`
  object: `state`, `healthy`, `pinned`, `weight`, `queue_depth`, `active_slots`, `total_slots`,
  `memory_bytes`, `ttft_avg_ms`, `ttft_last_ms`, `prompt_tok_s`, `decode_tok_s`, and `error` when
  unhealthy. `GET /api/tags` lists every model; `GET /api/ps` the ready and draining ones.
- `GET /health`: `200 {"status":"ok"}` when a model is ready or none is unhealthy, else `503`; adds
  `models_ready`, `models_unhealthy`, `models_total`.
- `GET /metrics` (`--metrics`, else `501`): `rustymetal:router_memory_used_bytes`,
  `rustymetal:router_memory_budget_bytes`, `rustymetal_prefix_breaks_total{reason="..."}` and `rustymetal_loop_guard_triggers_total{reason="..."}` (each summed across loaded models), and per model `rustymetal:model_<name>{model="alias"}` for
  `queue_depth`, `active_slots`, `ttft_seconds_sum`, `ttft_seconds_count`, `ttft_last_ms`,
  `prompt_tokens_seconds`, `predicted_tokens_seconds`, `prompt_tokens_total`,
  `tokens_predicted_total`, `memory_bytes`, `healthy` (also labelled `state`),
  `requests_rejected_429_total`, `failures_total`, `mtp_avg_accept_len`,
  `rewind_ring_hits_total`, `rewind_ring_misses_total`, `rewind_ring_evictions_total`,
  `rewind_ring_bytes`, `piggyback_steps_total`, `piggyback_prefill_tokens_total`,
  `piggyback_tile_capped_total`, `decode_stalls_gt30ms_total`, `decode_stalls_gt50ms_total`,
  `radix_trunk_mma_dispatches_total`, `radix_trunk_queries_batched_total`,
  `radix_trunk_kv_bytes_saved_total`, `radix_trunk_resident_bytes`,
  `kv_spill_events_total`, `kv_spill_page_ins_total`, `kv_spill_page_outs_total`,
  `kv_spill_transcoded_v2b_total`, `kv_spill_escalated_exact_total`, `kv_spill_bytes`,
  `vision_loaded`, `vision_resident_bytes`, `vision_loads_total`, and `vision_evictions_total`. The radix-trunk series are
  scoped to the loaded model's scheduler, including trunks from disk prompt-cache promotion.
  See [metric definitions](SERVE_REFERENCE.md#prefill-and-decode-metrics). With exactly one configured model, loaded,
  the single-model unlabelled `rustymetal:` / `llamacpp:` series come first.

## Persisted KV per model

Slot files and the `--cache-disk` prompt cache are keyed per model: the router sets the
persistence identity from the model file and its startup adapters (in-memory Rust API models: their
alias), so two models of the same shape sharing a directory never reuse each other's KV. See
[SERVE_PERSISTENCE.md](SERVE_PERSISTENCE.md).

For a model with prefix reuse enabled, failure to open its configured
`cache_disk` directory during attachment returns HTTP 500 `server_error`.
Correct the directory and retry the load.
[Load and eviction](#memory-budget-loading-and-eviction) · [Disk cache validation](SERVE_PERSISTENCE.md#persistent-prompt-cache---cache-disk-dir)
