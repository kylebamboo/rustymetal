# CLI & Rust API Reference

Complete flag tables, examples, and Rust API snippets for every `rustymetal` subcommand (extracted from [../README.md](../README.md)).

`rustymetal --help` groups commands under Run & Serve, Models & Setup, Fine-Tune &
Steering, Quantize & Prune, and Bench & Diagnostics (`rustymetal help <cmd> [subcmd]`
forwards subcommand arguments before `--help`, e.g. `rustymetal help wsp discover`). `generate --help` and `serve --help`
group everyday options, chat/sampling/multimodal options, and advanced options.

---

## 1. Inference & long-context parameters

### 1.1 `rustymetal generate` CLI reference

```sh
rustymetal generate [FLAGS] [--] <model-dir-or.gguf> <prompt> [max-tokens]
rustymetal generate --model PATH [FLAGS] [--] <prompt> [max-tokens]
```

Supply the model once, either as the first positional argument or with `-m PATH`,
`--model PATH`, `-m=PATH`, or `--model=PATH`. With a model flag, the positional
arguments are the prompt and an optional non-negative integer token limit.
Repeating the model flag, leaving its path empty, or passing extra positional
arguments exits with status `2`.

Unknown short and long flags before `--` also exit with status `2`. Put `--`
before a positional model path or prompt that starts with `-` to pass it literally.
A bare `-` is positional even before `--`. Valued long flags accept
`--flag VALUE` and `--flag=VALUE`.

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` or `-m` / `--model PATH` | *(required)* | Safetensors dir or `.gguf` (`*-00001-of-0000N.gguf`) | `LlamaModel::load` / `Gguf::open` | `.gguf` (`Q4_K_M`/`Q5_K_M`/`Q6_K`) or MLX 4-bit for lowest RAM & highest `tok/s`; `bf16` dir for HF parity or `lora-merge`. |
| `<prompt>` | *(required)* | UTF-8 string | `Tokenizer::encode` | Wrapped in the model's chat template unless `--raw`: the embedded GGUF / HF Jinja `chat_template`, else a preset detected from special tokens (see `--chat-template`), else a built-in ChatML, DeepSeek-R1, Llama 3, Llama 4, Muse, Inkling 2 or Gemma 4 wrapper. |
| `[max-tokens]` | `64` | `usize >= 0` | `max_new` in `generate_*` | Max new tokens; validates weights + peak KV for `prompt_len + max_tokens` against 90% of the Metal recommended working set (or of physical RAM, if smaller) upfront. |
| `--temperature`, `--temp` | `0.0` | Finite `f32 >= 0.0` | `SamplerChainParams.temperature` | `0.0` = greedy argmax; `0.6` for thinking models (R1/Qwen3), `0.7` for chat, `0.8–1.0` for creative writing. |
| `--top-k` | `0` (off) | `usize >= 0` | `SamplerChainParams.top_k` | Active when `1 <= K < vocab_size` and `--temp > 0`; `20–50` trims low-prob tails. |
| `--top-p` | `1.0` (off) | `f32` in `[0.0, 1.0]` | `SamplerChainParams.top_p` | Nucleus sampling (`< 1.0` with `--temp > 0`); `--temp 0.7 --top-p 0.9` works well across code and prose. |
| `--min-p`, `--top-n-sigma`, `--typical-p` (`--typical`) | `0.0`, `-1.0`, `1.0` | `[0,1]`, `f32`, `(0,1]` | `SamplerChainParams.{min_p, top_n_sigma, typical_p}` | Dynamic distribution filters ([contract](FP_CONTRACT_SAMPLING_EXT.md)): `--min-p 0.05` scales cutoff to top prob; `--top-n-sigma 1.0..2.0` drops `> N σ` outliers. |
| `--xtc-probability`, `--xtc-threshold` | `0.0` (off), `0.1` | `[0,1]`, `[0,1]` (`> 0.5` turns XTC off) | `SamplerChainParams.xtc_*` | Exclude-Top-Choices anti-cliché filter (isolated Philox `0x5854_4300` coin draw; keeps lowest choice `>= threshold`). |
| `--repeat-penalty`, `--repeat-last-n`, `--frequency-penalty` (`--freq-penalty`), `--presence-penalty` (`--pres-penalty`) | `1.0`, `64`, `0.0`, `0.0` | `> 0`, `i32`, `f32`, `f32` | `SamplerChainParams.{repeat_*, *_penalty}` | Stage 1 token-history penalties (`repeat-last-n = -1` scans full history, `0` disables). |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` | `0.0`, `1.75`, `2`, `-1`, `\n : " *` | `>= 0`, `>= 1`, `usize`, `i32`, string | `SamplerChainParams.dry_*` | Stage 2 DRY N-gram anti-looping (`--dry-multiplier 0.8` penalizes repeated phrases past `allowed-length`; `--no-dry-breakers` clears defaults). |
| `--mirostat`, `--mirostat-tau` (`--mirostat-ent`), `--mirostat-eta` (`--mirostat-lr`) | `0` (off), `5.0`, `0.1` | `0\|2`, `> 0`, `>= 0` | `SamplerChainParams.mirostat*` | Mirostat v2 target-surprise controller (`--mirostat 2`; Mirostat v1 `= 1` is rejected by `SamplerChainParams::validate`). |
| `--seed` | `0` | `u64` | `random::Key::new(seed)` | Philox PRNG seed (folded per token) for 0-ULP repeatable sampled answers across GPU and CPU. |
| `--jinja` / `--no-jinja` | `--jinja` (on) | Flag | `ChatRenderConfig` (`tokenizer::jinja`) | Renders embedded GGUF `tokenizer.chat_template` / HF `chat_template.jinja` (`--no-jinja` opts out). |
| `--chat-template`, `--chat-template-file`, `--chat-template-kwargs` | `None` | Preset/Jinja, path, JSON object | `ChatRenderConfig::build` | Override the template with inline Jinja or one of 15 presets (`resolve_preset`): `chatml`, `qwen3` (`qwen`, `qwen2`, `qwen2.5`, `qwen3.5`), `qwen4`, `llama3`, `llama4`, `gemma` (Gemma 2/3), `gemma4`, `deepseek-r1` (`deepseek`, `deepseek-v3`), `inkling2`, `muse` (`atem`), `mistral-v3` (`mistral`), `mistral-v7-tekken` (`mistral3`, `ministral3`), `phi3`, `phi4`, `zephyr`; all but `zephyr` are also auto-detected from special tokens when no template is embedded. Kwargs are a JSON object (`{"enable_thinking":false}`). |
| `--system` | `None` | UTF-8 string | `encode_cli_chat_prompt` | Prepends a `"system"` message in chat mode before `<prompt>`. |
| `-mm` / `--mmproj`, `--allow-mmproj-mismatch`, `--image` | none | mmproj `.gguf` (repeatable); flag; image file (repeatable) | `mmproj::classify_and_validate_with_image_limits`, then `vision::attach` or `audio::attach` for the matching modality | Image input ([VISION.md](VISION.md)): Qwen4 + `qwen3vl_merger`, Gemma 4 + `gemma4v`, Mistral Small 4 (`mistral4`) and NemoChonk (`nemochonk`) + `pixtral`, Muse Glimmer 1.5 + `muse-glimmer-1.5`, Llama 4 (`llama4`) + `llama4`. `--image` without a vision projector is `"--image needs a vision --mmproj"` or `"--image needs --mmproj"`. Accepts JPEG, PNG, GIF, BMP, and WebP. Animated WebP uses its first composited frame. TGA, PSD, HDR, PIC, and PNM are refused. Each image goes before the prompt text. `--allow-mmproj-mismatch` overrides only a non-structural task/name-tag mismatch. |
| `--audio FILE` | none | 16 kHz WAV file (repeatable, up to four clips) | `audio::attach`, then WAV preparation and media-token expansion | Requires a compatible `qwen2.5o` audio `--mmproj`. Images precede audio clips, then prompt text. Passing `--image-min-tokens` / `--image-max-tokens` with an audio-only `--mmproj` is refused with `"--image-min-tokens / --image-max-tokens need a vision --mmproj"`. See [audio formats and limits](SERVE_REFERENCE.md#image-and-audio-input---mmproj). |
| `--raw` | Off | Flag | Skip chat template | Raw completion, pre-formatted transcripts, FIM code completion, or non-instruct base models. |
| `--add-special` | Off | Flag *(requires `--raw`)* | `tok.encode(prompt, true)` | Prepends configured BOS in `--raw` mode. Without `--raw`, argument parsing exits with status `2` before model loading. |
| `--wsp-patch PATH` | None | WSP `edits.json` v2/v3, `session.json` v1 or `edit.safetensors` | `wsp::apply_wsp_patch_file_with_routed_experts` (or `wsp::apply_draft_target_patch` with `--draft-head`) | Applies an in-memory overlay to a supported safetensors model at load, before adapter attachment or merge. With `--draft-head`, also accepts a `wsp-lowrank-edit-v1` overlay on compatible targets (composing additively with an additive `--adapter`). |
| `--allow-routed-experts` | Off | switch | WSP replay policy | Allows supported routed-expert operations in JSON replay. Requires `--wsp-patch`. See [WSP replay](CLI_WSP.md#routed-expert-edits-and-replay). |
| `--adapter`, `--lora` | `None` | Path to adapter dir | `LoraAdapter::load_into` | Hot-attaches a `rustymetal`, PEFT, or Unsloth LoRA/DoRA/IA³ adapter for training checks or temporary use. |
| `--fuse-adapter` | `None` | Path to adapter dir | `LoraAdapter::load_into`, then `LoraAdapter::merge_attached(model, None)` via `generate::fuse_adapter_into` | Merges one PEFT/Unsloth/rustymetal LoRA/DoRA adapter into a supported dense float base at load, preserving each weight's dtype and clearing `model.adapter`. Refuses quantised bases, `--adapter` / `--lora`, `--offload-embed`, `--mtp K > 0`, `--mtp-model`, and virtual extents. See the [serve-specific flags and refusals](SERVE_REFERENCE.md#overview--flags) for serving. |
| `--attn` | `exact` on `generate`; `auto` on `serve`, `bench`, `bench-{decode,prefill,long}`, `long-context` (or [matched Fast profile](SERVE_TUNING.md#tier-t1-tune-profile)) | `exact`, `flash` (plus `auto` on `serve` / bench / `long-context`) | `model.attn_impl` (`AttnImpl`) | `auto` selects `flash` in Fast mode when supported (including `serve --paged-kv` with `head_dim <= 512` and `C == 0` Llama 4; chunked `C > 0` Llama 4 selects `exact`; non-PLE Gemma 4 and text-only Muse-Glimmer use dense global paging plus per-slot SWA rings sized by `paged_swa_ring_rows(W, prefill_chunk)` = `W + prefill_chunk`, 64-row aligned, 1024 default when unset) and `exact` in `--exact`/`--t2`/`--cpu`. Explicit `flash` stays fail-closed (refuses `--kv-quant q4`, `--kv-window` together with `--kv-quant`, `paged_kv` with `head_dim > 512`, Qwen4 QSA and chunked-iRoPE `C > 0` Llama 4, refused pre-load on GGUF). |
| `--matmul` | `exact` | `exact`, `split-k` | `model.matmul_impl` (`MatmulImpl`) | Dense matmul schedule ([contract](FP_CONTRACT_DENSE_SPLIT_K.md)); try `split-k` (`GPU == CPU` 0-ULP) when `M <= 64` and `K >= 1024`. |
| `--f32-residual` | Off | Flag *(GGUF only)* | `GgufLoadOptions { f32_residual: true }` | Keeps residual stream & norms in `f32` on `F16`/`BF16` `.gguf` files while weights stay 16-bit ([contract](FP_CONTRACT_GGUF_F32_RESIDUAL.md)). |
| `--loop-passes N` | Model default (`P`) | `1..=P` | `LlamaModel::set_loop_passes` / `nn::precheck_loop_passes_path` | Clamps a single-span looped decoder (`Inkling-2`, `Nanbeige`, `GLM 5.4`) to `N` passes (`1..=P`) for reduced-FLOP inference. Validated header-only pre-load (`< 5 ms`, exit `2` on non-looped, bidirectional encoder, or out-of-range values). Also on `serve` (folded into persisted KV `model_id` as `;loop_passes=N` in both single-model and router mode), `--models-config` (`"loop_passes": N`), and `daemon -- --loop-passes N`. |
| `--prefetch` | Off | Flag *(GGUF)* | `rustymetal::set_prefetch_weight_files(true)` | Reads each GGUF's tensor data into the page cache in the background at open (`madvise(MADV_WILLNEED)`, sequential; advisory, evicts other cached files if the weights do not fit). A cold first token otherwise pages mapped weights in on demand ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)). Also on `serve`, `eval-ppl`. |
| `--no-mmap` | Off (mapped) | Flag *(GGUF)* | `rustymetal::set_map_weight_files(false)` | Reads weight files into memory and copies or repacks tensors, including eligible Q4_K, Q5_K, Q6_K, and Q1_0 tensors that normally map in place. After loading, the owned tensors stay usable if a network or removable volume disappears. Costs the weights in anonymous memory and about twice the file at load. The Qwen4 `per_layer_token_embd.weight` table is slice-read too, only its own `table_bytes`, never the whole shard ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)). Also on `serve`, `eval-ppl`. |
| `--kv-dtype` | `default` | `default`, `bf16`, `f16`, `f32` | `KvCacheConfig.store_dtype` | For unquantised KV, `default` uses `bf16` with `f32` activations and otherwise uses the activation dtype. Use `f32` for full-precision KV with `f32` activations. |
| `--kv-quant` | `none` | `auto`, `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, `tq-k3v2` | `KvCacheConfig.quant` (`KvQuant`) | Group-64 affine (`q8` and experimental `q4`), legacy TurboQuant (`tq-k8v4` and legacy `tq4`), or [sealed Block-H64](fp-contract/kvcache.md#sealed-block-h64-global-kv). On eligible contiguous models, including Gemma 4, Muse Glimmer, and Inkling 2, `tq4` selects sealed K4V4 and the two smaller sealed profiles use K4V2 and K3V2. SWA layers retain lossless BF16/F16. Under `serve --paged-kv`, non-PLE Gemma 4, text-only Muse-Glimmer (requiring `>= 1` global NoPE layer and non-dynamic RoPE), and Llama 4 GGUF support dense unquantised global KV only (Gemma 4 and Muse-Glimmer per-slot SWA rings use `paged_swa_ring_rows(W, prefill_chunk)` = `W + prefill_chunk`, 64-row aligned, 1024 default when unset; Llama 4 per-slot open iRoPE chunks cap at `min(C, ctx)` and drop to `0 B` at `len % C == 0` seams; explicit quantised/sealed/sparse global KV and Gemma 4 shared-K=V `tq-k4v2`/`tq-k3v2` are refused pre-load, while `auto` resolves to `none`). `auto` resolves once at model load from layer KV topology to `none`, `tq-k4v2`, or `tq-k3v2` on wide independent-K/V models, or conservatively to `none` / sealed `tq4` on narrow-bottleneck or shared-K=V topologies. Qwen4 QSA resolves `auto` to `none` and refuses explicit quantisation. DeepSeek2 and GLM-5 bypass legacy TurboQuant for compressed MLA. Draft/MTP caches stay unquantised. |
| `--kv-sparse-top-k N` | Off | `usize >= 1` | `KvCacheConfig.dyadic_sparse` | Fast decode on sealed KV or Classic absorbed MLA. Reads up to `N` blocks exactly per route group (default `sub16` router with `delta=off` on sealed KV) or MLA head tile, with summaries for the remaining blocks. Sealed KV requires `--kv-quant tq4\|tq-k4v2\|tq-k3v2` and `--kv-dtype bf16\|f16\|default`. Exact/T2, CPU, external KV windows, and explicit boundary-protection flags are refused. Draft and MTP caches clear the sparse budget. |
| `--kv-sparse-delta` | `off` | `off`, `diag`, `phase-smooth` | `KvCacheConfig.dyadic_sparse` | Summary logit correction mode for `--kv-sparse-top-k` (`DyadicSparseConfig::new` defaults to `off`; a matched unified tune profile may still apply a cached `kv_sparse_delta` such as `phase-smooth` when omitted). Requires `--kv-sparse-top-k` (orphan use exits `2` pre-load with `--kv-sparse-delta requires --kv-sparse-top-k`; invalid values exit `2` with `--kv-sparse-delta: expected off, diag, or phase-smooth`). Also on `serve` (`--models-config` key `kv_sparse_delta`) and `bench`. |
| `--[no-]kv-tq4-protect-boundaries` | on (`tq4`/`tq-k8v4`) | Flag | `KvCacheConfig.tq4_protect_boundaries` | Under legacy `tq4`/`tq-k8v4`, keep the first and last attention slots in `Q8`. Other attention slots use the configured TQ4 mode. [Boundary rules](FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-mla-auto-bypass--draftmtp-isolation) Explicitly passed without `--kv-quant tq4` or `tq-k8v4`: `--kv-tq4-protect-boundaries requires --kv-quant tq4 or tq-k8v4` (exit 2). Explicit use with sealed `tq4` is refused because the sealed layout already keeps the first 16 sink rows and up to 80 live rows lossless. Also on `serve` (models-config key `kv_tq4_protect_boundaries`), `bench`, `bench-decode`, `bench-prefill`, `bench-long`, `bench_matrix`, `long-context`, and `kv_quality`. |
| `--kv-window` | `None` (full) | `usize >= 1` | `KvCacheConfig.window` | Sliding-window ring KV (`O(window)` RAM); pair `2048–8192` with `--kv-sinks 4`. Models with fixed per-layer SWA layouts, Qwen4 QSA, chunked-iRoPE Llama 4, and compressed MLA refuse an external KV window. On a model with its own uniform `sliding_window` W (Mistral / Mixtral v0.1, Phi-3, `llama` / `phi3` GGUF `attention.sliding_window`; Qwen GGUFs ignore that key; [inference.md](inference.md#troubleshooting)) only `N <= W` without sinks is accepted, and `--kv-quant` needs such a window. |
| `--kv-sinks` | `0` | `usize >= 0` | `KvCacheConfig.sinks` | Anchors the first `S` prompt tokens before the ring. Positive `S` without `--kv-window` exits with status `2`. A value of `0` needs no window. |
| `--prefill-chunk` | `None` (`512` windowed) | `usize >= 1` | `KvCacheConfig.prefill_chunk` | Splits long prompts into `N`-token chunks (atomic rollback on error); use `1024–2048` on `8k–128k` (`512` under tight RAM). |
| `--mtp[=K]`, `--mtp K` / `--no-mtp` | Off | `K` in `0..=3` (bare `--mtp` = `3`) | `MtpHeadRef::generate_with_sampler_min_accept_in` | NextN/MTP lossless speculative decoding with the checkpoint's own head: Qwen4 `blk.40`, DeepSeek-V3 / R1 / Kimi K2 (`deepseek2`), GLM-4.7 (`glm4_moe_lite`), GLM-5 (`glm_moe_dsa`, `glm5next` / `glm5-next`, `glm_loop`), and NemoChonk (`nemochonk` `blk.{layers}`). `K > 0` is refused with `--adapter`, `--fuse-adapter`, `--draft-model`, or `--draft-head`; the inline MTP blocks are loaded only when MTP can run. Adaptive depth and fallbacks: [inference.md](inference.md#multi-token-prediction-mtp-speculative-decoding). |
| `--mtp-model PATH` | None | External NemoChonk MTP sidecar `.gguf` | `nemochonk::mtp_sidecar::attach_mtp_sidecar` | Attaches a standalone NemoChonk `blk.{L}` MTP sidecar GGUF (REAP-safe expert count from sidecar tensor dims; defaults to `K = 3` unless `--mtp 1..=3` overrides, protecting against cached `tune_profile.json` `spec_k = 0`). Mutually exclusive with inline `blk.{n}` MTP, `--no-mtp`/`--mtp 0`, `--adapter`/`--lora*`/`--fuse-adapter`, `--draft-model`, `--draft-head`, and bidirectional encoders (exit `2` pre-load). Refuses `rustymetal.draft_head` sidecars and non-NemoChonk checkpoints. |
| `-md`, `--draft-model`, `--model-draft`; `--draft-k`, `--draft-max` | `None`, `4` | Path, `1..=7` | `spec::generate_speculative_chain` | Explicit depth requires a sidecar or standalone draft model. Auto-detects a sidecar from `draft-train`. Otherwise loads a same-vocab attention-only draft model (`.gguf` or dir; hybrid/recurrent targets and `--kv-window` are refused). Combining it with positive `--mtp K` exits `2`. Applies the full sampler chain: each target row is sampled with the same per-step Philox key and sampler state as plain decoding and a draft token is kept only if it equals that sample, so the output equals `generate` without `--draft-model` for the same flags and `--seed`. Drafts are greedy for plain greedy decoding, else coupled through the same chain. |
| `--draft-head PATH` | None | Sidecar directory or GGUF | `mtp::sidecar::SidecarDraftHead` | Requires a `rustymetal.draft_head` artifact. A standalone checkpoint is refused before loading the target. Conflicts with `--draft-model` and `--mtp K > 0`. |
| `--spec-max-ctx N`, `--draft-p-min P`, `--pruned-draft-head MODE` | Unlimited, `0.75`, artifact default | Nonnegative context cap, probability in `[0, 1]`, `off\|256\|512\|auto` | Sidecar verification budget, proposal probability floor, draft vocabulary shortlist | In `generate`, these options require a sidecar, including one identified through `--draft-model`. Explicit `--pruned-draft-head off` is accepted with any parent or on its own. |
| `--mtp-min-accept P` | `0.12` | Probability in `[0, 1]` | Adaptive acceptance floor | In `generate`, requires a sidecar, `--mtp K > 0`, or `--mtp-model`. Explicit `--draft-k` / `--draft-max` instead requires a sidecar or standalone `--draft-model`. Unsupported combinations exit `2` before loading the target. |
| `--offload auto\|none\|engram\|moe\|layer` | `auto` | `auto`, `none`, `engram`, `moe`, `layer` | `OffloadOptions.mode` (`OffloadMode`) | NVMe SSD offload mode for a GGUF model (`src/offload/`, `src/moe_store/`). `auto` picks the highest rung that fits the usable budget (`preflight::offload_memory`, `0.9 × min(working_set, physical)` or the explicit budget below), in order: Rung 0 `AllResident`, Rung 1 `StreamEngramOnly`, Rung 0 `HostEmbedTable` (untied GGUF `token_embd.weight` moved to host memory before streaming MoE experts), Rung 2 `HybridMoePool`, Rung 3 `SequentialLayerDoubleBuffer` (`offload::plan::plan_auto_offload`); `none` forces `AllResident`; `engram` forces `StreamEngramOnly`; `moe` forces `HybridMoePool` (pinned layers plus at least one unpinned layer, else `offload: --offload moe requires at least one unpinned MoE layer`); `layer` forces `SequentialLayerDoubleBuffer`. Rung 2 keeps `resident_moe_layers` in RAM and streams the rest through a `MoeSlotDirectory` slot pool sized by `--moe-cache-mib`; Rung 3 streams every layer through a double buffer. Values other than these exit `2` (`--offload: expected auto, none, engram, moe or layer, got "…"`). Rung 1+ needs mapped weights: `--no-mmap` / `--cpu` with `engram`/`moe`/`layer` exit `2` (`--no-mmap cannot be combined with --offload engram`); `--offload auto` under `--no-mmap` exits `1` if it planned a streaming rung; `--offload moe`/`layer` need packed 3-D MoE expert tensors (`offload: --offload moe requires a MoE model; this model has no MoE layers`, or `offload: planned {rung} requires packed 3-D MoE expert tensors (ffn_*_exps.weight); this model has none`). Also on `eval-ppl`, `serve` (single-model GGUF only), `bench-decode`. On Rung 2 (`HybridMoePool`) decode with `T ∈ 1..=4`, load attaches speculative cross-layer router lookahead (`moe_store::attach_model_lookahead`) unless `RX_MOE_LOOKAHEAD=0`; Rung 3 and prefill (`T >= 32`) do not run it. Contract: [FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) §§6–7. |
| `--offload-embed` | Auto | Flag | `OffloadOptions.offload_embed` | Force host token gathering in `generate` or standalone `serve` for a GGUF decoder with a separate `output.weight`. The token table uses host memory and Exact gathers retain their resident bits. Explicit force conflicts with `--cpu`, `--no-mmap`, `--offload none`, and `--fuse-adapter`. Auto placement considers moving the token table before streaming MoE experts. |
| `--mem-budget BYTES`, `--mem-budget-mib N` | system budget | bytes ≥ 1 MiB, or positive integer MiB | `OffloadOptions.mem_budget_mib` | Overrides the working-set memory budget used by `--offload auto`. The byte form accepts binary `K`, `M`, `G`, or `T` suffixes (case-insensitive, e.g. `512M`, `48G`) and rounds down to whole MiB. Invalid values exit `2`. On `serve` either form conflicts with the router's `--memory-budget` (exit `2`). |
| `--moe-cache-mib N` | `0` (auto) | `0..=65536` | `OffloadOptions.moe_cache_mib` | MoE hot-expert slot cache size in MiB; refused at load when the model has no MoE layers (`offload: --moe-cache-mib requires MoE layers`). `0` sizes the pool from the remaining budget (`budget − fixed_backbone − KV − engram`); a non-zero value pins the Rung 2 slot pool to exactly that many MiB. |
| `--pin-moe-layers L0,L1,...` | none | comma-separated layer IDs `0..=65535`, repeatable | `OffloadOptions.pin_moe_layers` | Physical MoE layer IDs pinned resident (`moe_store::partition`): pinned layers are loaded once into RAM instead of being streamed, and are the only MoE layers WSP in-place weight edits may touch (`offload: unknown pinned MoE layer {layer} (valid: {valid:?})`, `offload: insufficient memory budget for HybridMoePool (pinned_bytes=…, budget_bytes=…)`). Also on `eval-ppl`, `bench-decode`. |
| `--ple`, `--shard PATH` | none | GGUF path, repeatable | `OffloadOptions.push_ple_shard` | External GGUF shard overriding `per_layer_token_embd.weight`; the shard must contain that tensor (`offload: --ple shard has no per_layer_token_embd.weight`) and the model must have PLE layers (`offload: --ple requires a PLE model; this model has no PLE layers`). |
| `--engram PATH` | none | GGUF path, repeatable | `OffloadOptions.push_engram_shard` | External GGUF shard supplying Engram lookup tables (`engram.token_embd.weight`); refused when the model has no Engram layers or the shard has no Engram table. |
| `--extent PATH`, `--extent-dir DIR`, `--mount-staging DIR`, `--allow-quant-transfer` | none | `.extent.gguf` (repeatable), dir of `*.extent.gguf` (repeatable), `.extent.open/` staging dir (at most once), optional bool | `extent::mount_extents_onto_model` | Mounts virtual sparse MoE extents onto sparse MoE decoders (`gemma4`, `lfm2moe`, `qwen4exp`, `deepseek2`, `glm5next`, `nemotron_h_moe`). Order: `--extent` in CLI order, `--extent-dir` lex-sorted (skipping dotfiles, refusing symlinks), then `--mount-staging` (`LOCK_SH \| LOCK_NB`, refused on Rung 2/3 offloaded MoE). Default verifies strict `core_fingerprint_sha256`; opt-in `--allow-quant-transfer` matches quant-invariant `core_compat_sha256` instead (failing closed on mismatch) and preserves symmetric `s_l R_l` base/extent router logit scaling. Homogeneous formats collapse into 1-launch MoE; mismatched formats use deterministic OOB-`NaN`-safe 2-bucket `SplitExperts`. Preflight warns above 80% and refuses above 100% of soft `RLIMIT_NOFILE`. Slice 1/2a refuses `--adapter`, `--fuse-adapter`, `--mtp K > 0`, and `--mtp-model` (exit `2`), disables auto-MTP, and refuses non-MoE / encoder models. Also on `serve` (requires `--slots 1` for `--mount-staging`). |
| `--low-mem` | Off | Flag | `alloc::set_max_cached_bytes(256 << 20)` + `KvCacheConfig` | Caps the idle Metal buffer pool at `256 MiB`; sets `prefill_chunk = 512` unless `--prefill-chunk` is given; picks `--attn flash` when `--attn` is not given and the model is not Qwen4, Inkling 2, Llama 4 or Gemma 4 and `head_dim <= 512` (`LlamaModel::low_mem_flash`); picks `--kv-quant q8` when neither `--kv-quant` nor `--kv-dtype` is given, the cache is not flash + `--kv-window`, and the model accepts a Q8 cache. |
| `--exact`, `--t2` | Off (`Fast`) | Flag *(identical)* | `model.exec_mode = ExecMode::Exact` | Forces `0-ULP` GPU == CPU bit-exact T2 kernels (~1.4–2.5× slower on prefill; also on `serve`, `bench-*`, `eval-ppl`, `long-context`). On `bench`, `bench-decode`, `bench-prefill`, `bench-long`, and `long-context`, prompt lengths `> 4096` (`EXACT_LONG_PROMPT_LIMIT`) under `--exact`/`--t2`/`--cpu` exit `2` unless `--allow-slow-exact` is passed. |
| `--no-tune-profile`, `--no-autotune` | Off | Flag *(aliases)* | `UnifiedProfileMode` / `T1ThresholdsGuard` | Ignore cached unified checkpoint profiles and legacy `tune_profile.json` with zero disk I/O; force default static Tier T1 thresholds while preserving the selected execution mode. Also on `serve` (`--models-config` key `no_tune_profile`), `bench`, and `tune`. See [tune profiles](SERVE_TUNING.md#tier-t1-tune-profile). |
| `--autotune` | Off | Flag | `CalibrationTrigger::Strict` | Calibrate and cache a Fast GPU checkpoint profile in `$XDG_CACHE_HOME/rustymetal/profiles/<fp>.json` on cache miss (explicit CLI flags always override cached knobs; silently bypassed with zero disk I/O under `--exact`, `--t2`, `--cpu`, `--no-tune-profile`, or `--no-autotune`). Also on `serve` (`--models-config` key `autotune`; refused on bidirectional encoders) and `bench`. |
| `--recalibrate` | Off | Flag | `UnifiedProfileMode.recalibrate` | Force a fresh bounded Fast GPU checkpoint calibration and atomically overwrite the cached profile (silently bypassed with zero disk I/O under `--exact`, `--t2`, `--cpu`, `--no-tune-profile`, or `--no-autotune` on `generate`, `serve`, and `bench`). Also on `serve` (`--models-config` key `recalibrate`; refused on bidirectional encoders), `bench`, and `tune` (where combining `--recalibrate` with `--exact`/`--t2`/`--cpu`, legacy flags, or `--no-tune-profile`/`--no-autotune` exits `2`). |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Pure-Rust CPU reference (`GPU == CPU` bit-for-bit, implies `--exact`) for small-model verification and debugging. |
| `RX_STATS=1` *(env)* | Unset | Any value | `model.kv_estimate` + `fusion_cache_stats()` | Prints KV & scratch memory estimates (`bytes/tok`, `peak_bytes`), Metal fusion cache hit rates, and the allocator's owned (and peak), mapped-weight-file and idle pooled bytes. On a GGUF model it also prints the offload plan line `offload: plan {Rung} budget_mib {b} resident_moe_layers {r}/{m} moe_cache_mib {c} engram_cache_mib {e}` (`offload::OffloadReport::format_stats_line`). If Rung 2 lookahead dispatched any prediction, runtime drop also prints `offload: lookahead dispatched {d} hits {h} misses {m} hidden_cold_misses {c} abandoned {a}`. |
| `RX_MOE_LOOKAHEAD=0` *(env)* | Unset (lookahead on) | `0` disables | `moe_store::attach_model_lookahead` | Skips attaching speculative cross-layer MoE router lookahead. Any other value, including unset, leaves the default: Rung 2 `HybridMoePool` decode (`T ∈ 1..=4`) with at least one offloaded layer. No effect on Rung 0/1/3. Contract: [FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) §7. |

`--kv-sparse-top-k N` and `--kv-sparse-top-k=N` are accepted by `generate`, `serve`,
`bench`, `bench-decode`, `bench-prefill`, `bench-long`, `bench_matrix`, `long-context`, `eval-ppl`, and the `kv_quality` example.
Classic MLA uses `--kv-quant none`. The MLA load-time bypass for `tq4` and `tq-k8v4`
keeps the sparse budget and storage dtype. The supported latent geometry is
512 content channels plus 64 positional channels. See the
[absorbed MLA sparse KV contract](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode).
Serve refuses sparse KV with `--embeddings`. In `--models-config`, set the integer
`"kv_sparse_top_k"` (and optional `"kv_sparse_delta": "off"|"diag"|"phase-smooth"`) under
`"defaults"` or per model. A model entry with
`"kv_sparse_top_k": null` clears an inherited budget. Pass `--kv-sparse-top-k` / `--kv-sparse-delta`
after `--` in `rustymetal daemon start MODEL -- ...`.

`bench` includes `+sparse(k=N)` in the local KV label and refuses `--share` with sparse KV.
Its `--eval` phase still runs in Exact mode. `long-context exact` refuses sparse KV.
`kv_quality` requires `--fast` for sparse decode. `eval-ppl` requires `--prefill-chunk 1`
and a model path when using sparse KV.

Model chat templates use the same [Jinja2 subset and limits](SERVE_REFERENCE.md#chat-template-limits)
as the server.

#### Inference CLI examples

```sh
# 1. Sampled chat generation with a LoRA adapter
rustymetal generate --adapter ./my-adapter --temp 0.7 --top-p 0.9 --top-k 40 --seed 7 \
  ./Qwen3-8B-Q4_K_M.gguf "Explain Rust ownership with a 10-line example." 256

# 2. Long-context (64k-128k) document QA with Flash attention, 8-bit KV cache, and chunked prefill
RX_STATS=1 rustymetal generate --attn flash --kv-quant q8 --prefill-chunk 2048 \
  ./Qwen3-8B-Q4_K_M.gguf "$(cat long_doc.txt)" 256

# 3. High-precision F32 residual stream on a BF16 Qwen3.5 GGUF with bounded sliding-window memory
rustymetal generate --f32-residual --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 \
  ./Qwen3.5-9B-BF16.gguf "Summarise the action items:" 512
```

#### Inference & KV cache in Rust (`SamplingParams`, `KvCacheConfig`, `AttnImpl`, `MatmulImpl`)

```rust
use rustymetal::kvcache::{check_memory, KvCacheConfig, KvQuant, KvUse};
use rustymetal::random::{Key, SamplingParams};
use rustymetal::{nn::LlamaModel, AttnImpl, Device, MatmulImpl};

let mut model = LlamaModel::load("path/to/model", Device::Gpu)?;
model.attn_impl = AttnImpl::Flash;
model.matmul_impl = MatmulImpl::Exact; // or MatmulImpl::SplitK for small-M tall-K dense layers

let kv_cfg = KvCacheConfig {
    window: None,                   // or Some(4096) with sinks: 4
    sinks: 0,
    quant: Some(KvQuant::Q8),       // 8-bit group-64 KV cache
    store_dtype: None,              // None => BF16 on F32 models, else activation dtype
    prefill_chunk: Some(2048),      // chunked prefill runs automatically inside forward/generate
};
let est = model.kv_estimate(prompt_ids.len(), prompt_ids.len() + 256, &kv_cfg, KvUse::PromptThenDecode);
check_memory(0, &est)?;             // refuses upfront if peak exceeds 90% of Metal working set

let mut cache = model.new_cache_with(kv_cfg)?;
let sampling = SamplingParams { temperature: 0.7, top_k: 40, top_p: 0.9 };
let out = model.generate_sampled_in(&mut cache, &prompt_ids, 256, &eos_ids, &sampling, Key::new(42), |_| {})?;
```

gpt-oss rejects `--kv-window` and any `--kv-quant` other than `none` at cache
construction. Its attention uses the checkpoint's sink and window layout.

### 1.2 `rustymetal long-context` harness & 1.3 `rustymetal serve` HTTP daemon

- **`rustymetal long-context`** (`examples/long_context.rs`) stress-tests and profiles `32k–128k+` contexts (`bench`, `needle`, `exact`, `profile`; `--window N`, `--sinks S`, `--chunk N` [default `2048`], `--quant|--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2`, `--kv-sparse-top-k N` [refused by `exact`], `--[no-]kv-tq4-protect-boundaries`, `--attn exact|flash|auto` [default `auto`: `flash` in Fast, `exact` in `--exact`/`exact`], `--exact|--t2`, `--allow-slow-exact` [required for prompt lengths `> 4096` under `--exact`/`--t2` or `exact`, except `needle --prompt-only`], `--yarn F`, `--yarn-orig N`, `--depth F`, `--no-cpu`; strict unknown-flag exit `2` and `--flag=value` inline syntax):
  ```sh
  rustymetal long-context bench ./Qwen3-8B-Q4_K_M.gguf 131072 32 --yarn 4 --attn flash --quant q8 --chunk 2048
  ```
- **`rustymetal serve`** (alias `server`): multi-slot OpenAI / Anthropic / Ollama / `llama-server`-compatible HTTP daemon (`--attn exact|flash|auto`, default `auto`: `flash` in Fast, `exact` in `--exact`/`--t2`/`--cpu`; `--kv-sparse-delta off|diag|phase-smooth`; `--fuse-adapter DIR` / router `"models[].fuse_adapter"` for zero-overhead load-time dense LoRA/DoRA fusion; `--no-tune-profile`/`--no-autotune`, `--autotune`, `--recalibrate`; `--models-config` accepts `"attn": "auto"`, `"kv_sparse_delta"`, `"no_tune_profile"`, `"autotune"`, `"recalibrate"`, `"models[].fuse_adapter"`) — full flag, endpoint and request-field reference in [SERVE_REFERENCE.md](SERVE_REFERENCE.md); several models in one process (`-m ALIAS=PATH`, `--models-config`) in [SERVE_ROUTER.md](SERVE_ROUTER.md).

For decoder serving, `--loop-guard` enables thought-loop detection and tool-call
deduplication. `--loop-guard-close-ratio RATIO` sets the thought cutoff
(default 0.85, inclusive range 0.50–0.95). `--effort-elasticity` enables
request effort scaling, and `--effort-default LEVEL` supplies its fallback
(`none`, `off`, `minimal`, `low`, `medium`, `high`, or `max`).

```sh
rustymetal daemon start MODEL -- --loop-guard --effort-elasticity --effort-default=low
```

For serving, `--draft-head PATH` requires a sidecar and `--draft-model PATH` can
auto-detect one. `--mtp-model PATH` attaches an external NemoChonk MTP GGUF
(default `K = 3`, mutually exclusive with inline MTP, `--no-mtp`/`--mtp 0`,
`--lora`/`--adapter`, `--draft-model`, `--draft-head`, and `--embeddings`).
`--spec-max-ctx N` caps the per-slot context eligible for verification. In
`models.json`, set `draft_head`, `draft_model`, or per-model `mtp_model` on the
model entry, and use `spec_max_ctx` and `spec_max_slots` to bound verification
by context and live slot count. `mtp_min_accept` and `pruned_draft_head` set
the acceptance floor and shortlist mode.

---

## 2. Fine-tuning, PEFT adapters & preference optimization

`rustymetal::lora` and `rustymetal::dpo` run every post-training method on one Tier T2 (`GPU == CPU` 0-ULP) `f32` engine across dense (`bf16`/`f16`/`f32`), MLX 4/8-bit, and GGUF models — supporting **both ordinary and looped (`inkling2_loop`) architectures** under the same contract, with 128-row checkpointed cross-entropy and zero persistent dequant caches ([FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md), [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md), [guide](lora.md)).

### Working fine-tuning -> merge workflow & guarantees

1. **Train QLoRA / DoRA / LoRA+ on GGUF** (or ordinary LoRA on `bf16` safetensors, or IA³) via `rustymetal lora-train` (`--dora`, `--loraplus-lr-ratio 8..16`).
2. **Preference-align with DPO, SimPO, ORPO, APO-Down, token-weighted, cDPO, or VfDPO** via `rustymetal dpo-train` (`--loss dpo|simpo|orpo|apo-down|token-weighted|cdpo|vfdpo`, optional `--init-adapter` warm-start, zero duplicate base RAM).
3. **Preview with `--adapter` during training:** `rustymetal generate --adapter ./ad model.gguf "Prompt"`; or merge on the fly with `rustymetal generate --fuse-adapter ./ad <dense-float-model> "Prompt"` or `rustymetal serve --fuse-adapter ./ad <dense-float-model>` (dense bases only; leaves `model.adapter` `None`, refused with `--adapter`/`--lora*` or `--mtp K > 0`).
4. **Merge into `bf16` (or the native dense `f16`/`f32` dtype)** for production serving or `imatrix` + `quantize` GGUF export: `rustymetal lora-merge --base <bf16-dir> --adapter ./ad --out ./merged`.
   - **Performance note:** after merge, decode speed matches a normal unadapted model (`0` extra dispatches); the `--adapter` path adds per-layer adapter dispatches and is intended only for training checks or temporary hot-swapping.
   - **What the contract pins:** the merge itself is bit-exact and identical on GPU and CPU, but a merged model is not bit-identical to the unmerged `--adapter` forward: merging rounds `W + (B @ A) * s` once to the weight dtype, while `--adapter` adds the `f32` LoRA branch in activation space ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3; `f32` bases agree within `1e-5` row-normalised). Greedy outputs usually agree; check a prompt with `rustymetal generate --adapter ./ad <base> "<prompt>" 24` vs `rustymetal generate ./merged "<prompt>" 24`.

### 2.1 Post-training catalog & how to execute each in `rustymetal`

| Offering | Base Weights & PEFT Interop | Exact `rustymetal` Execution Command |
|---|---|---|
| **Ordinary LoRA** | Dense `bf16`/`f16`/`f32` safetensors (`peft_type = "LORA"`) | `rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` |
| **QLoRA** | GGUF (`Q4_K_M`/`Q6_K`/`Q8_0`/`IQ4_XS`) or MLX 4/8-bit (`3x–4x` lower RAM) | `rustymetal lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --batch 1 --accum 8 --steps 100 --data train.jsonl --out ad <model.gguf>` |
| **LoRA+** ($\eta_B = R\,\eta_A$) | Any base; faster convergence by scaling `lora_B` LR (`R = 8..16`) | `rustymetal lora-train --loraplus-lr-ratio 16 --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --rank 16 --alpha 32 --steps 100 --data train.jsonl --out ad <model>` |
| **DoRA & QDoRA** | Dense (`DoRA`) or quantised (`QDoRA`); `use_dora: true` + `lora_magnitude_vector` | `rustymetal lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out dora-ad <model>` |
| **rsLoRA + Norms / Head** | High-rank `alpha / sqrt(r)` + full-rank `f32` `modules_to_save` | `rustymetal lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head --lr 1e-4 --steps 100 --data train.jsonl --out ad <bf16-dir>` |
| **MoE Expert LoRA / DoRA** | `attn` (default), `attn+shared-expert`, or `attn+experts` (`--peft-experts` for 2-D HF keys) | `rustymetal lora-train --targets attn+experts --peft-experts [--dora] --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out moe-ad <moe-model>` |
| **IA³** (`ia3_l` vectors) | Any base; ultra-light multiplicative vectors (`peft_type = "IA3"`) | `rustymetal lora-train --ia3 --lr 1e-3 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ia3-ad <model>` |
| **NB-LoRA** (null-basis) | Residual-input trunk LoRA in a frozen subspace (`rmx-subspace-bank-v1`, `complement` or `direct`); exports standard folded PEFT + `nb_lora_state.safetensors` | `rustymetal lora-train --null-basis bank.safetensors --targets q_proj,k_proj,v_proj,gate_proj,up_proj --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out nb-ad <model>` |
| **DPO** (1-model $\pi_{\text{ref}}$) | Any base; zero duplicate base RAM (`DetachedRefGuard`), auto content-addressed ref-cache (`--no-ref-cache` opts out), optional `--init-adapter` (`--ref-from-init-adapter` or `--allow-base-ref`), 4-file `--resume` | `rustymetal dpo-train --loss dpo --beta 0.1 [--dora] [--loraplus-lr-ratio 8] --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --steps 100 --data prefs.jsonl --out dpo-ad <model>` |
| **cDPO** (smoothed 1-model $\pi_{\text{ref}}$) | Any base; DPO pair objective with label smoothing (default `0.1`), same ref routes as DPO, bound into `trainer_state.json["preference_objective"]` | `rustymetal dpo-train --loss cdpo --beta 0.1 --label-smoothing 0.1 --lr 5e-5 --steps 100 --data prefs.jsonl --out cdpo-ad <model>` |
| **VfDPO** (offline + online Bellman) | Resident plain LoRA on fixed-RoPE Llama/Qwen2/Qwen3 with frozen head; detached-base ref cache + online rollouts (`fast-native-kv-v1` on GPU or `--exact-rollouts` / `--cpu`), bound into `trainer_state.json["preference_objective"]` | `rustymetal dpo-train --loss vfdpo --beta 0.02 --vfdpo-alpha 0.04 --rollouts-per-step 1 --rollout-max-tokens 32 --lr 5e-5 --steps 100 --data prefs.jsonl --out vfdpo-ad <model>` |
| **APO-Down** (anchored 1-model $\pi_{\text{ref}}$) | Any base; Exact zero-offset anchored objective over v1 ref-cache or `--no-ref-cache` live base, optional `--init-adapter` (`--ref-from-init-adapter` or `--allow-base-ref`), bound into `trainer_state.json["preference_objective"]` | `rustymetal dpo-train --loss apo-down --beta 0.1 --init-adapter sft-ad --ref-from-init-adapter --lr 5e-5 --steps 100 --data prefs.jsonl --out apo-ad <model>` |
| **SimPO** (reference-free) | Any base; length-normalised margin objective (`1` forward+backward/step) | `rustymetal dpo-train --loss simpo --beta 2.0 --gamma 0.5 --lr 5e-5 --steps 100 --data prefs.jsonl --out simpo-ad <model>` |
| **Token-weighted** (reference-free) | Any base; external per-token completion weights (`chosen_weights` / `rejected_weights`) normalized by each side's weight mass, bound into `trainer_state.json["preference_objective"]` | `rustymetal dpo-train --loss token-weighted --beta 2.0 --gamma 0.5 --data weighted.jsonl --out tw-ad <model>` |
| **ORPO** (joint SFT + odds) | Any base; monolithic SFT + log-odds ratio without a prior SFT stage | `rustymetal dpo-train --loss orpo --lambda 0.1 [--dora] --lr 8e-5 --steps 100 --data prefs.jsonl --out orpo-ad <model>` |
| **GS-CISPO** (cohort RL + local reward judge) | Resident plain LoRA on fixed-RoPE Llama/Qwen2/Qwen3 with frozen head; DAPO filtering, GDPO components, GSSPO spans, detached-base k3 KL, v1 `rl_objective` cohort resume | `rustymetal rl-train MODEL --data prompts.jsonl --reward-cmd 'python3 judge.py' --out rl-adapter` |
| **Full-Parameter SFT** | Dense `bf16`/`f16`/`f32` dir (`0.5B–8B`, `f32` master weights) | `rustymetal full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-dir <bf16-dir>` |
| **Adapter Merge** | Merges `LoRA`, `QLoRA`, `DoRA`/`QDoRA`, or `IA³` into dense `bf16`/`f16`/`f32` dir | `rustymetal lora-merge --base <bf16-dir> --adapter <ad-dir> --out <merged-dir> [--dtype bf16]` |
| **Sidecar Draft Distillation** | Distills a `rustymetal.draft_head` sidecar (`q8_0`/`q4_k` GGUF or `bf16` safetensors + optional RMVF table) against a frozen teacher | `rustymetal draft-train --model <teacher> --data train.jsonl --out ./draft --quant-out q4_k` |
| **`imatrix` + GGUF Export** | Calibrates `Σx²` (incl. 3-D MoE) and writes `llama-quantize`-exact GGUF | `rustymetal imatrix -f calib.txt -o im.gguf <merged> && rustymetal quantize --type q4_k_m --imatrix im.gguf --input <merged> --output out.gguf` |
| **Procrustes Steering** | Zero-step orthogonal donor->recipient residual alignment (`+0.02`–`0.38 ms` GPU per 5-token prefill, [STEER_RESULTS.md](STEER_RESULTS.md)) | `rustymetal steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` |

*(GGUF-only families — `qwen4exp`, `gemma4`, `inkling2` / `inkling2_loop`, `llama4`, `muse-glimmer`, `minicpm5_moe`, `nanbeige`, `gpt-oss` — train QLoRA / DoRA / IA³ adapters, but `lora-merge` / `--save-merged` / safetensors export refuse their GGUF (quantised) models (`LoRA merge_into does not support ...`). Dense float Qwen4 GGUF supports an in-memory, same-dtype merge. Gemma 4 from the multi-shard BF16 HF safetensors loader (`model_type = "gemma4"` / `"gemma4_text"`) is a dense float model that can be merged and exported (BF16 tolerance in [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3). Norm `modules_to_save` (`--train-norms`) is refused on `qwen4exp`, `gemma4` and `muse-glimmer` (as on every hybrid). Deploy a GGUF-family adapter unmerged: `rustymetal generate --adapter ./ad model.gguf` or `rustymetal serve --lora ./ad model.gguf`. The `deepseek2` family refuses active adapters. GLM-5 supports selected inference projections and refuses adapter training and merge. [Adapter geometry and replay](fp-contract/lora.md#architecture-specific-adapter-behavior).)*

*(Refused fail-closed: `"PREFIX_TUNING"` — virtual past-KV prefixes conflict with recurrent `GatedDeltaNet` states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots; use LoRA, DoRA, or IA³.)*

### 2.2 `rustymetal lora-train` & `rustymetal dpo-train` CLI flags

Both trainers exit with status `2` for an unknown option beginning with `-`.

```sh
rustymetal lora-train [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
rustymetal dpo-train  [--loss dpo|simpo|orpo|apo-down|token-weighted|cdpo|vfdpo] [--optimizer adamw|riemannion] [--beta B] [--gamma G] [--lambda L] [--label-smoothing EPS] [--vfdpo-alpha A] [--rollouts-per-step N] [--rollout-max-tokens N] [--rollout-temp T] [--rollout-seed N] [--exact-rollouts] [--resume DIR | --init-adapter DIR] [--ref-from-init-adapter | --allow-base-ref] [--cache-ref-logprobs FILE | --no-ref-cache] [--rewrite-ref-logprobs] [--max-steps-this-run K] [--save-trainer-state] [--ema-decay D] [--ema-start-step N] [--save-every N] [--keep-last-checkpoints K] [--yield-on-file PATH] [--min-hold-secs N] [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
```

*(With `--preflight-only`, `--out <adapter-dir>` may be omitted: the run exits after reporting its memory estimate. `--sac`, `--ema-decay`, `--optimizer riemannion`, and `--resume` `--preflight-only` run detached Phase B estimation from bounded headers without mapping weights, including Qwen4; non-EMA AdamW fresh Qwen4 reports the estimate for the loaded model.)*

With `lora-train --trace-peak-mem`, stderr includes `lora memory:` records at phase boundaries and about every two seconds during longer phases. They cover model loading through checkpoint saving, including the index and padded forward width of each accumulated micro-batch. Memory fields are in bytes and unavailable readings are `-`. The Metal peak includes model loading and the existing peak summary still prints after the first optimizer step.

| Flag Group | Flags & Defaults | Guidance |
|---|---|---|
| **Data & steps** | `--data FILE.jsonl` (`{"prompt","response"}` SFT, optional per-row `"append_eos": true\|false`; `{"prompt","chosen","rejected"}` DPO), `--steps 60`, `--max-steps-this-run K`, `--batch 1`, `--accum 1`, `--seed 0`, `--raw` (both CLIs: no chat template), `--no-append-eos` (`lora-train`), `--low-mem`, `--grad-checkpoint`, `--checkpoint-every N`, `--checkpoint-layers N`, `--sac`, `--cpu` | Each pair is wrapped by `dpo::chat::ChatDelimiters` in one of 7 chat formats detected from special tokens (ChatML, DeepSeek-R1, Llama 3, Llama 4, Muse, Gemma 4, Inkling 2; other vocabularies are refused with `unknown chat format (...; pass --raw)` — `--raw` uses `ChatDelimiters::raw()` and trains on raw `prompt`/`response` text). `lora-train` trains the response tokens plus `turn_close` unless `--no-append-eos`, and a per-row `"append_eos"` boolean overrides that default (`parse_lora_jsonl` fails closed on non-boolean / missing fields, BPE prefix merges and zero target tokens). `--steps N` is the global `LrSchedule.total_steps` horizon; `--max-steps-this-run K` (`K >= 1`) caps one invocation at `min(steps, start_step + K)` and auto-implies `--save-trainer-state`. `--low-mem` here caps the idle Metal buffer pool at `256 MiB` (`alloc::set_max_cached_bytes`) and, like `--grad-checkpoint`, requests `--checkpoint-every 1` unless `--checkpoint-every N`, `--checkpoint-layers N`, `--sac`, `--autotune`/`--recalibrate`, or a modern `--resume` plan overrides only that interval. `--checkpoint-every N` defaults to `0` (off). For eligible forwards with a positive interval, Gemma 4, Muse-Glimmer, Qwen4, and the generic decoder replay groups of up to `N` layers in backward; Inkling 2 and Inkling 2 Loop use sub-layer replay for any positive interval. `--checkpoint-layers N` (`0..=L`; `0` = all-false; mutually exclusive with `--checkpoint-every`, `--grad-checkpoint`, and `--preflight-only`) selects the first `N` physical layers in deterministic topology order `(is_swa /* Global first */, Reverse(head_dim), physical_idx)` on admitted Slice-1 stacks (HF/GGUF `llama`/`qwen2`/`qwen3` standard attention + dense FFN, and resident HF/GGUF Gemma 4 text with zero PLE and zero shared KV; other stacks exit `2`). On `dpo-train`, any positive mask or `--autotune` requires a frozen `lm_head` (`exit 2`). `--sac` (bare boolean; rejects values, mutually exclusive with `--checkpoint-every`, `--checkpoint-layers`, `--grad-checkpoint`, `--autotune`, and `--recalibrate`, even at `0`) enables op-level selective activation checkpointing on resident `ExecMode::Exact` dense Llama/Qwen2/Qwen3 models (retaining base linear projection outputs for `1x` base forward GEMMs per traced side and `0-ULP` gradient parity; persisted as `SavedTrainPlan::Sac` in `trainer_state.json`; `--preflight-only` bills SAC Phase B from headers without mapping weights). [Gradient checkpointing contract](FP_CONTRACT_GRAD_CHECKPOINT.md). Prefer `--batch 1 --accum 8` on variable-length chats. |
| **Auto-probe & plan cache (`lora-train` & `dpo-train`)** | `--autotune`, `--recalibrate`, `--mem-budget BYTES` (`>= 1M`), `--no-autotune` / `--no-tune-profile` | Swap-safe Mode-A startup calibration on Metal GPU (mutually exclusive with `--checkpoint-every`, `--checkpoint-layers`, `--grad-checkpoint`, `--sac`, `--resume`, `--preflight-only`, `--skip-preflight`, `--cpu`, and `--no-autotune` / `--no-tune-profile`; every explicit `--batch` occurrence must lie in `1..=4`, absent `--batch` searches `1..=4`; `--accum` stays explicit or `1`). `--mem-budget BYTES` (binary `K`/`M`/`G`/`T`, `>= 1M`, requires `--autotune` or `--recalibrate`) caps the live safe memory budget (`min(0.90*wired, 0.85*ram) - gpu_rss` capped by `self_phys_footprint + 0.90*reclaimable`). After materializing active optimizer state (AdamW `m`/`v` or Riemannion tangent `m`), Phase B (`B=1`, width `min(1024, max_data_width)`, `N=L` and `N=L-(L/2).clamp(1,4)`, each pre-checked against Phase B `!= Refuse` and `<= 94%` projected peak) raises only the analytical estimate floor, then Phase C runs up to 3 full-width finalists (`N=0`, largest admissible `0 < N <= L/2`, `N=L`) with 1 warmup + 2 timed read-only synthetic fwd+bwd steps (rechecking `<= 94%` projected admission before warmup, retaining completed trials to pick the highest-ranked still-safe winner under refreshed headroom, `94%` projected / `95%` live / `256 MiB` swap-growth ceilings; zero optimizer updates or ref-cache writes), picking max `forward_rows / ms`. For Riemannion, fresh and cached admission add the non-resident gradient, accumulation, staged workspace, enabled EMA update scratch, and allocator page-tail reserve outside forward/backward calibration under the same `94%` cap. Validated plans are cached atomically (`0o700` dirs, `0o600` temp, `O_NOFOLLOW`, `64 KiB` read cap; profile keys include `(chosen_width, rejected_width)` on DPO, `ema_footprint`, and `riemannion`) in `$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json` (fallback `~/.cache`) and revalidated against live headroom on hit (`--recalibrate` bypasses read and replaces on success; static / `--no-autotune` / `--resume` perform zero cache syscalls). Emits an `auto_probe` JSONL record into `--telemetry-jsonl` outside `pure_train_ms` and sets `run_start.batch` to the winning batch. Deferred flags (`--seq-width`, `--max-seq-width`, `--tokens-per-step`, `--auto-tune-train`, `--memory-budget-gib`, `--verify-recompute-norms`) exit `2` as unknown flags. |
| **Adapter optimizer (`lora-train` & `dpo-train`)** | `--optimizer <adamw\|riemannion>` | AdamW is the fresh-run default. Resume inherits the saved optimizer and an explicit selection must match. Riemannion requires a full-rank dense 2D F32 LoRA `--init-adapter` or Riemannion `--resume` on a resident, non-looped base. The option supports frozen quantized bases and plain 2D targets on MoE bases. Riemannion rejects IA³, DoRA, packed experts, saved modules, `--null-basis`, non-unit LoRA+, and the LoRA Frobenius clamp. Phase B, detached `--preflight-only`, and training autotune account for its single F32 tangent buffer, staged QR/NS workspace, and allocator page tails ([FP_CONTRACT_RIEMANNION.md](FP_CONTRACT_RIEMANNION.md)). |
| **Resume & warm-start (`lora-train` & `dpo-train`)** | `--resume DIR`, `--init-adapter DIR`, `--max-steps-this-run K`, `--save-trainer-state` | `--resume DIR` validates `trainer_state.json` pre-mapping (before opening weights, with zero training-cache syscalls) and restores adapter weights, F32 optimizer state (AdamW `m`/`v` or Riemannion tangent `m`) (`optimizer_state.safetensors`), optional detached Tail-EMA shadows (`ema_state.safetensors`), step counter `t == dropout_step`, `seed`, dataset cursor, `LrSchedule`, and consumed `train_plan` (`trainer_state.json`; plus `dpo_ref_meta.json` on `dpo-train --loss dpo` and `preference_objective` on `--loss apo-down\|token-weighted\|cdpo\|vfdpo`, which `lora-train --resume` refuses) for **0-ULP** split-vs-contiguous continuation (saving back to the resume directory uses atomic replacement per file to preserve mmap views; [FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md)). Saved batch, accumulation, LR schedule, `train_plan`, and EMA settings are restored atomically alongside the adapter; explicit CLI overrides must match or exit `2`. Legacy checkpoints without `train_plan` retain interval flag resolution and refuse `--checkpoint-layers` (`exit 2`). `--preflight-only --resume` peeks bounded `trainer_state.json` metadata (and verifies `ema_state.safetensors` when `"ema"` is present) without mapping weights and computes mask-aware Phase B memory need from the saved plan. Pass `--data` again for a checkpoint created with external data. Completed schedules are refused. `--init-adapter DIR` warm-starts from PEFT weights with a fresh optimizer (`t = 0`, `cursor = 0`) and fresh EMA settings, ignores sidecars, and (on both `lora-train` and `dpo-train`, for fresh or `--init-adapter` PEFT-only output reuse) unlinks stale sidecars and ownership-verified `<out>/ema/` pairs from `--out` while preserving unowned files when trainer-state saving is disabled. `--resume` and `--init-adapter` are mutually exclusive and refuse all adapter-creation flags pre-load (before `--ia3` checks). `--save-trainer-state` is off by default on single-shot runs and auto-implied by `--resume`, `--max-steps-this-run`, `--save-every`, `--yield-on-file`, or `--ema-decay`. PEFT/Unsloth and C11 `rx_model_lora_load` ignore the sidecars. |
| **In-RAM FP32 Tail-EMA (`lora-train` & `dpo-train`)** | `--ema-decay D` (off), `--ema-start-step N` (`1` when EMA enabled) | Both trainers accept space and `=` forms (`exit 2` pre-mapping on invalid values/conflicts). `--ema-decay D` must be finite and strictly in `(0, 1)` after F32 rounding/DAZ; `--ema-start-step N` must be an integer in `1..=--steps` (global horizon, never relative to `--max-steps-this-run`) and requires active EMA (`--ema-decay` on fresh/warm runs or saved `"ema"` on `--resume`). Enabling EMA eagerly allocates detached owned `F32` shadows (`+4 * n` logical persistent bytes billed in Phase B and keyed into the Mode-A training profile cache, zero mmap bytes), runs detached Phase B estimation on `--preflight-only` without mapping weights (including GGUF/Qwen4, `--layers`, and HF Hub symlinked configs), preserves `0-ULP` live training math invariance, auto-implies `--save-trainer-state` (does **not** imply `--save-every`), persists `ema_state.safetensors` + `"ema"` JSON (bound via non-circular `ema_payload_sha256` into `checkpoint_id`), and exports EMA PEFT weights strictly to `<dir>/ema/` once `completed_steps >= start_step` (never overwriting live `<dir>/adapter_model.safetensors` or unowned `<dir>/ema/` directories; omitted when `updates == 0`). On `--resume`, omitted EMA flags inherit saved settings independently while explicit flags assert exact `decay_bits` / `start_step` match and pin the pre-checked generation identity through restore (resuming a non-EMA checkpoint with `--ema-decay` exits `2`; `--init-adapter` uses fresh settings). `--save-merged` always exports **live** weights only and refuses any path overlap with `<out>/ema`, `<out>/step-NNNNNN/ema`, or `<out>/checkpoints/step-NNNNNN/ema` independently of `--save-every` and retained step counts (`exit 2`). |
| **Periodic checkpoints (`lora-train` & `dpo-train`)** | `--save-every N`, `--keep-last-checkpoints K` (default: keep all) | Saves crash-safe periodic snapshots into `<out>/checkpoints/step-DDDDDD/` every `N >= 1` completed steps without reloading the base model, updates `<out>/checkpoints/latest.json` atomically, and auto-implies `--save-trainer-state`. Pre-load `exit 2` checks reject `--save-every 0`, `--keep-last-checkpoints 0`, `--keep-last-checkpoints` without `--save-every`, and (after lexically normalizing trailing `/` and `/.`) symlink/wrong-type existing `<out>`, `<out>/checkpoints`, or `latest.json`. Completion, cooperative yield (`exit 75`), and coinciding `--loop-depth-eval-every` saves (`lora-train`) write to `<out>/`, update `latest.json` (`path: "."`), and skip a duplicate periodic snapshot at that step. `--keep-last-checkpoints K` (`K >= 1`) prunes only after `latest.json` commits, protecting the newly committed step (`protected_step`) and removing lowest canonical `step-DDDDDD` numbers first (e.g. non-monotonic rerun `{4, 6}` + commit `2` with `K = 2` retains `{2, 6}`; symlinks fail closed, non-canonical names untouched). Guarded `lora-train` snapshots stage snapshot-local `loop_depth_ref.json`; `dpo-train` snapshots include `dpo_ref_meta.json` when ref caching is active, and anchored `--ref-from-init-adapter` forks persist the validated ref cache into `<out>` when absent there before publishing checkpoints. |
| **LR & LoRA+** | `--lr` (`1e-3` smoke / `1e-4..3e-4` SFT / `5e-5` DPO), `--lr-schedule constant\|cosine\|linear`, `--warmup-steps 0`, `--min-lr 0.0`, `--loraplus-lr-ratio 1.0` | Use `--lr-schedule cosine --warmup-steps 10`; add `--loraplus-lr-ratio 8..16` (lowering base `--lr` `2x–4x`) to accelerate `lora_B`. On Inkling 2 Loop (`num_passes > 1`), core-layer `lr_mults` are also multiplied by `1/num_passes` ([FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md) §1). |
| **Method & rank** | `--rank 8`, `--alpha 16.0`, `--rslora`, `--dora`, `--dora-skip-normed`, `--ia3`, `--feedforward-modules LIST`, `--dropout 0.0` | `--dora` splits magnitude + direction (`use_dora: true`). `--dora-skip-normed` (both CLIs; requires `--dora`; refused with `--ia3`) keeps additive LoRA on RMSNorm-followed projections (`Q`/`K` with `q_norm`/`k_norm` or Llama 4 `use_qk_norm`, Gemma 4 `V`/`O`/`Down`, Muse `O`/`Down`) and writes `dora_skip_normed: true` only when set. Without it, `LoraAdapter::new` warns on stderr when those projections are targeted. `--ia3` trains `ia3_l` vectors (it has no rank: `--rank`, `--alpha`, `--rslora`, `--dropout`, `--rank-pattern`, `--alpha-pattern`, `--loraplus-lr-ratio` and `--seed` are refused with it, and `--feedforward-modules` is refused without it); `--rslora` stabilises `rank >= 32`. Decoupled AdamW decay is `0` on DoRA `m`, IA³ `ia3_l`, and 1-D `modules_to_save` norms ([FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md) §1). |
| **Targets & layers** | `--targets SPEC` (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or list), `--peft-experts`, `--rank-pattern`, `--alpha-pattern`, `--layers 16..32` | Default: `all-linear` on dense/hybrid, `attn` on MoE. `--peft-experts` writes 2-D `mlp.experts.{0..E}.*` keys (`rustymetal` loads 3-D & 2-D). |
| **Routed experts and Qwen4 PLE (`lora-train`)** | `--targets routed-experts`, `--experts LIST` or `--expert-mask JSON`, `--ple PATH`, `--offload auto\|engram\|none` | The routed target trains only packed expert gate/up/down projections. It is exclusive with other targets, trunk modules, DoRA and IA³. Select zero-based expert indices or half-open ranges, or supply a JSON mask with one binary integer per expert and at least one selected expert. The subset persists in `adapter_config.json` and survives `--peft-experts` export. DPO refuses this target and adapters with its configuration. Qwen4 requires Exact execution and a positive checkpoint interval. `--grad-checkpoint` is boolean. Set a different interval with `--checkpoint-every N`. GGUF accepts both space and equals forms of `--ple` and `--offload`. PLE over 8 GiB requires streaming, and `--cpu` conflicts with `--offload engram`. |
| **WSP overlay (`lora-train`)** | `--wsp-patch FILE`, `--allow-routed-experts` | Applies a WSP `edits.json` v2/v3, `session.json` v1 or `edit.safetensors` overlay before LoRA on supported safetensors bases. JSON overlays also work on all-dense-float Qwen4 GGUF, with the bound PLE identity checked for session overlays. The routed-expert opt-in requires `--wsp-patch`. Combining the overlay with `--save-merged` exits with status 2. Resume requires the same patch digest as the trainer checkpoint and rejects unverified edit provenance. [LoRA resume contract](FP_CONTRACT_LORA_RESUME.md) |
| **Full-rank & merge** | `--train-norms`, `--train-lm-head`, `--modules-to-save LIST`, `--save-merged DIR`, `--merged-dtype bf16\|f16\|f32` | `modules_to_save` trains norms / untied dense `lm_head` in `f32`; `--save-merged` exports a standalone HF dir (dense bases only). Norms are refused on Qwen3.5 / Qwen3.5-MoE hybrids, Qwen4, Muse-Glimmer and Gemma 4 (`lora::saved::resolve`); `lm_head` must be untied, dense and bias-free; `embed_tokens` is refused. |
| **Preflight** | `--skip-preflight`, `--preflight-only`, `--trace-peak-mem` | Peak-memory preflight runs twice: Phase A before weights load (model file/header bytes × page/mmap multiplier + Metal pool cap) and Phase B after `estimate_memory_for_schedule_with_optimizer()` / `estimate_memory()` with the loaded config and shape (resident weights + trainable/optimizer state — `20 × trainable_params` for AdamW, or `8*n` logical persistent + `8*n` grad/accum + staged workspace and allocator page tails for Riemannion — + mask-aware activation-checkpoint bounds using 256-row `ATTN_BWD_CHUNK_ROWS` VJP tile scratch on proven-Exact stacks + chunked-logit `LOSS_CHUNK_ROWS × vocab × 20` bytes). Refuses (exit 1, `Error::Unsupported`) when the peak exceeds the effective Metal wired limit (`iogpu.wired_limit_mb`, falling back to `recommendedMaxWorkingSetSize` when unset/0) or physical RAM; warns above 90% of `recommendedMaxWorkingSetSize`, 80% of the effective wired limit, 90% of reclaimable memory, the wired limit plus peer GPU RSS, or 85% of RAM; silent on Pass. All probes are zero-subprocess FFI in `crates/metal` (`sysctl_u64`, `vm_statistics`, `proc_pidinfo`, `Device::current_allocated_size`) and fail open; `--cpu` skips the Metal wired checks and checks host RAM only. A restricted peer scan (EPERM) prints `preflight: note: peer-process memory scan unavailable (EPERM); check other GPU processes manually (e.g. llama-server, ollama)` on Warn/Refuse/`--preflight-only` (not Pass). `--skip-preflight` turns a refusal into the override line and continues; `--preflight-only` prints the report and exits after Phase A for fresh non-SAC/non-EMA/AdamW runs on most models (0 on Pass/Warn or with `--skip-preflight`, 1 on Refuse), while `--preflight-only` with `--sac`, `--ema-decay`, `--optimizer riemannion`, or `--resume DIR` computes detached mask-aware Phase B memory need strictly from bounded headers (and `trainer_state.json` on `--resume`, `MAX_TRAIN_HEADER_LAYERS = 4096`, zero weight mapping, zero optimizer/ref-sidecar I/O; split GGUF SAC uses the merged split tensor directory and uniform embedding activation dtype matching default loading). Fresh Qwen4 non-EMA AdamW `--preflight-only` runs Phase B before training; Qwen4 estimates include the multi-stream residual boundary and PLE residency, with a hard 84.00 GiB cap. `--trace-peak-mem` samples Metal `currentAllocatedSize` and `vm_statistics` every 100 ms and prints `preflight: peak-mem trace: ...` after step 0. Fix guidance recommends a wired limit of `floor(physical_gib × 7/8)` GiB, e.g. `sudo sysctl iogpu.wired_limit_mb=86016` on a 96 GiB Mac (84 GiB, leaving 12 GiB for macOS). `--help` never probes. |
| **Telemetry & kernel tracing (`lora-train` & `dpo-train`)** | `--telemetry-jsonl PATH`, `--trace-kernels PATH`, `--trace-kernels-steps SPEC` | Both trainers accept space (`--flag val`) and equals (`--flag=val`) forms (space form rejects values starting with `-` so missing values never consume a following flag; use `./--...` or `--flag=...`) and fail closed (`exit 2`, `<command>: <suffix>`) pre-load on empty paths, `--preflight-only` combinations, `--trace-kernels` on `--cpu` or non-macOS hosts, `--trace-kernels-steps` without `--trace-kernels` / bad syntax / outside the invocation's 1-based global optimizer step window `(start_step + 1)..=end_step` (reading only bounded `trainer_state.json <= 16 MiB` on `--resume`), identical/aliased telemetry & trace paths (canonical path with up to 16 dangling-symlink hops or `(dev, ino)`), direct/ancestor/file-identity overlaps with training inputs/outputs/yield sentinels — including canonical-step periodic resume parent fallbacks (`loop_depth_ref.json` / `loop_depth_history.jsonl` on `lora-train`, `ref_nlls_*.safetensors` on `dpo-train`), HF shards (`64 MiB` index / `4096`-entry cap), periodic `checkpoints/step-*` dirs (`256`-entry cap), and split GGUF siblings (`64 MiB` header / `1024`-shard cap), failing closed when any budget or header/`read_dir` read fails and an existing destination cannot be proven disjoint — existing `--trace-kernels` targets, trailing directory separators (`/` or `/.`) on either path, or symlink/non-regular `--telemetry-jsonl` targets. `--telemetry-jsonl PATH` opens with `O_NOFOLLOW` + `fstat().is_file()` and appends strict RFC 8259 `rmx-train-telemetry-v1` (`schema: 1`) records (`auto_probe` when `--autotune`/`--recalibrate` runs outside `pure_train_ms`, `run_start` with winning `batch`, `micro_batch` with `null` per-micro-batch timings on fused `accum == 1`, per-step peak `metal_step_peak_bytes`, and DPO reward fields on `dpo-train`, `opt_step`, `checkpoint_write`, `run_end`) with zero extra trainer `eval` calls (unchanged dispatch and command-buffer counts, `0-ULP` math invariance), flushing on `auto_probe`, `run_start`, `opt_step`, `checkpoint_write`, and `run_end` (including before cooperative yield `exit 75`). `--trace-kernels PATH` creates a new file (`create_new(true)`, `O_NOFOLLOW`) and streams `rmx-train-kernel-trace-v1` (`schema: 1`) per-step Metal `kernel_profile` + ordered `kernel_trace` JSON (`O(1 step)` RAM) strictly around selected real optimizer updates (`N` or `N..=M`, `1 <= N <= M`; default: all invocation updates; outside step-0 DPO parity checks, probes, disk I/O, telemetry writes, and post-step logging; splitting and waiting on per-node/region Metal command buffers within existing `eval` calls while preserving `0-ULP` training math), draining both tables before restoring prior profiler flags on normal exit (`finish()`), discarding partial traces and restoring prior flags on error, yield, or unwind (`Drop`), calling `sync_all()` on `finish()`, and unlinking any unfinalized partial file iff `(dev, ino)` still matches. On `lora-train` Metal GPU steps, selected steps also emit `stage0_attribution` (per-command-buffer producer ledger reconciled against the full optimizer step with integer `3A Exact` / `3A Fast` / `3B Fast` >= 20% attribution, printing a stderr diagnostic when `decision` is `incomplete` or `no_winner`; `dpo-train` omits `stage0_attribution`). `--verify-recompute-norms` is deferred (`unknown flag --verify-recompute-norms`, `exit 2`). |
| **Low-rank delta norm (both trainers)** | `--max-lora-frob X`, `--max-lora-frob-mode abs\|rms` | Each step reports the largest proposed absolute and row-normalized norms as `max_frob` and `rms_frob`, plus the number of clamped matrices or expert slices as `clamped`. Supply a finite positive threshold to scale A and B symmetrically when the metric exceeds the cap. `abs` is the default. `rms` divides by the square root of the output width. An explicit mode requires a threshold. The clamp conflicts with `--ia3` and with an IA³ adapter loaded for initialization or resume. Checkpoints omit the clamp settings, so repeat the flags on resume to keep the same clamp. [Numerical contract](FP_CONTRACT_DORA.md#4-low-rank-delta-norm-and-symmetric-clamp) |
| **Cooperative yield (all trainers)** | `--yield-on-file PATH`, `--min-hold-secs N` (`300`) | Polls `PATH` (existing regular file or non-empty directory) strictly at completed optimizer step boundaries once elapsed wall time `>= N` seconds (`0` for immediate test yields) and before the final step. When triggered, flushes the exact `0-ULP` checkpoint (auto-implies `--save-trainer-state` on `lora-train`/`dpo-train`), logs `[yield] step={s}/{total} yielded cleanly on {path}`, and exits with status `75` (`EX_TEMPFAIL`) for `--resume` re-queuing. `--min-hold-secs` without `--yield-on-file` exits `2` pre-load. Valued flags accept both `--flag value` and `--flag=value`. |
| **Loop guards & aux exit (`lora-train`)** | `--loop-depth-eval-jsonl FILE`, `--loop-depth-eval-every N`, `--loop-depth-ref K1,K2,...`, `--loop-depth-max-drift F` (`0.025`), `--loop-depth-min-final-gain F` (`0.38`), `--loop-aux-exit-weight W` (`0.0`) | Periodic Inkling-2 loop-depth probe (`inkling2_loop_depth_nlls`) every `N >= 1` steps: records step-0 baseline (or uses `--loop-depth-ref`), persists exact `f32::to_bits()` reference bits atomically in `<out>/loop_depth_ref.json` (and inside each guarded periodic snapshot, plus additively as `"ref_nlls_bits"` in `loop_depth_history.jsonl`), appends `loop_depth_history.jsonl`, and on drift/final-gain/monotonicity violation writes `loop_depth_abort.json`, preserves the last passing checkpoint, and exits non-zero. On `--resume` at `step > 0` without `--loop-depth-ref`, reloads the baseline fail-closed preferring snapshot-local `<resume>/loop_depth_ref.json` first, then legacy fallbacks (`loop_depth_ref.json` then `loop_depth_history.jsonl`, preferring `ref_nlls_bits`) across `--out`, `<resume>`, and parent `<root>` when `--resume` is `<root>/checkpoints/step-DDDDDD`, failing with `exit 2` (never rebasing) if none is found. `--loop-aux-exit-weight W` in `[0.0, 0.5]` adds deterministic early-pass CE (`L_total = L_P + w * L_k`, logging `loss_main` and `loss_aux` separately; `0.0` = `0-ULP` baseline) for single-span `P >= 2` Inkling-2 / Nanbeige models. Header-only pre-load validation (`< 5 ms`, exit `2`) rejects non-looped/GLM-5 models, missing probe files, and mismatched `--loop-depth-ref` counts before weight mapping. |
| **Preference (`dpo-train`)** | `--loss dpo\|simpo\|orpo\|apo-down\|token-weighted\|cdpo\|vfdpo` (`dpo`), `--beta` (`0.1` for DPO, APO-Down and cDPO, `0.02` for VfDPO, `2.0` for SimPO and token-weighted), `--gamma 0.5` (SimPO and token-weighted), `--lambda 0.1` (ORPO), `--label-smoothing EPS` (`0.1` for cDPO, `0.0` otherwise), `--init-adapter DIR`, `--ref-from-init-adapter`, `--allow-base-ref`, `--cache-ref-logprobs FILE`, `--rewrite-ref-logprobs`, `--no-ref-cache` | `--init-adapter` warm-starts from an SFT adapter and is mutually exclusive with adapter-creation flags such as `--rank`, `--ia3`, and `--feedforward-modules`. For DPO, APO-Down and cDPO, `--init-adapter` requires either `--ref-from-init-adapter` (recommended for SFT->DPO) or explicit `--allow-base-ref` (exit `2` otherwise). |

cDPO uses the DPO pair objective with label smoothing (default `0.1`). VfDPO
combines smoothed offline DPO (default `+0.0` smoothing) with an online Bellman
penalty. Both reject explicit `--gamma` and `--lambda`. VfDPO requires a
detached base reference cache and `--allow-base-ref` with `--init-adapter`.
It supports resident plain LoRA on fixed-RoPE Llama, Qwen2 and Qwen3 models with
a frozen head, and rejects `--fast-train`, `--autotune` and `--recalibrate`.

| VfDPO option | Effect |
|---|---|
| `--vfdpo-alpha A` | Positive finite online loss weight. The default is `0.04`. |
| `--rollouts-per-step N` | One or two rollouts per optimizer update. The default is `1`. |
| `--rollout-max-tokens N` | Positive u32 horizon. The untruncated prompt and horizon must fit model context. The default is `32`. |
| `--rollout-temp T` | Positive normal F32 temperature for categorical draws. The default is `1.0`. |
| `--exact-rollouts` | Selects Exact cacheless prefix execution on GPU. `--cpu` implies Exact. A fresh GPU run defaults to Fast native KV. |
| `--rollout-seed N` | Independent u64 Philox seed. The default is `0`. |

VfDPO requires a positive u32 `--steps` horizon. `--preflight-only`
estimates offline, online prefix replay, and, for Fast, KV memory using
model and adapter headers. Exact parity is checked before each optimizer
commit. With `--telemetry-jsonl`, committed VfDPO `opt_step` records include
`kl_t1_t2_est`, `p99_abs_logp_drift`, `N`, `T`, and `schedule`.
Continuation restores the bound loss, reference route and rollout settings.
Explicit settings must match the saved state.
[FP contract](FP_CONTRACT_RL.md)

`--loss apo-down` uses the zero-offset anchored objective with the v1 reference
NLL cache. The default caches the detached base reference. Use
`--no-ref-cache` for a live detached reference or `--ref-from-init-adapter`
with `--init-adapter` to cache the frozen init policy. APO-Down rejects
`--gamma`, `--lambda`, and `--label-smoothing`. An attached-init start
checks both rewards within `5e-3` of zero for every dataset index scheduled
in the first optimizer update.

`--loss token-weighted` uses externally supplied completion weights and
normalizes each side by its own weight mass. It requires `--data` and rejects
the five reference flags, `--lambda`, and `--label-smoothing`. Each JSONL
row contains `prompt`, `chosen`, `rejected`, `chosen_weights`, and
`rejected_weights` (non-`token-weighted` losses refuse rows containing either weight field). The weights follow the encoded completion token order,
including chat turn-close tokens. `--raw` adds no turn-close tokens. Each
side must have positive finite mass after F32 conversion and denormal
flushing. Zero weights skip scoring at that position. Before mapping
weights, the CLI checks each remaining label against the model head's
effective vocabulary, including the selected HF projection's row count
and any unpadded head slice. A raw row whose
chosen and rejected completions each encode to one token can be written
as follows.

```json
{"prompt":"Answer:","chosen":" yes","rejected":" no","chosen_weights":[1],"rejected_weights":[0.25]}
```

Both objectives accept `--loss=name` and `--loss name`. Each supplied
`--beta` or supported `--gamma` value must be valid. For repeated flags,
the last value takes precedence. On `--resume`,
the saved `preference_objective` fixes the kind, consumed parameters,
and reference route or token-weight digest. Supply external `--data`
again. You can omit the saved flags or pass matching values. For an
attached-init cache stored outside the checkpoint tree, supply the
original cache with `--cache-ref-logprobs`. Warm-start from a legacy
adapter with `--init-adapter` to switch objectives.

```sh
rustymetal dpo-train --loss apo-down --init-adapter sft --ref-from-init-adapter --data prefs.jsonl --out apo --save-trainer-state model
rustymetal dpo-train --loss token-weighted --raw --data weighted.jsonl --out weighted --max-steps-this-run 10 model
rustymetal dpo-train --resume weighted --data weighted.jsonl --out weighted model
```


On `--loss dpo`, `--loss apo-down`, `--loss cdpo`, and `--loss vfdpo`, reference NLL caching is
**enabled by default** via an auto content-addressed path
`<out>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors` unless `--no-ref-cache` is passed
(`--no-ref-cache` is valid on `dpo`, `apo-down`, and `cdpo` only; it conflicts with `--loss vfdpo`,
`--cache-ref-logprobs`, `--ref-from-init-adapter`, and `--resume` of a
`pi_ref = "init_adapter"` / `init-cache` checkpoint). `--cache-ref-logprobs FILE` overrides the cache path,
validates destination disjointness against training inputs, `<out>`, and reserved checkpoint
artifact paths (including ASCII case variants), loads a matching cache or computes and atomically
saves F32 reference NLL sums in Safetensors, and fails closed on any mismatch. Use
`--rewrite-ref-logprobs` to regenerate an explicit cache (refused during `--resume` when anchored to
`init_adapter`). `--ref-from-init-adapter` requires `--loss dpo`, `--loss apo-down`, or `--loss cdpo`
and `--init-adapter DIR` (refused with `--loss vfdpo`), scores the frozen warm-start adapter before
training (`pi_ref = "init_adapter"`), persists `dpo_ref_meta.json` alongside trainer checkpoints (and
`trainer_state.json["preference_objective"]` on `--loss apo-down` and `--loss cdpo`), and
fails closed on `--resume` if the cache is missing (or `dpo_ref_meta.json` is malformed).
On `--loss dpo` with zero dropout and label smoothing, the first micro-batch loss must be finite and within `5e-3`
of `ln(2)` before any optimizer update (while `--loss apo-down` and `--loss cdpo` check each scheduled step-0 reward within `5e-3` of zero, independent of label smoothing).

With Dynamic NTK RoPE, either cached reference mode rejects a scheduled
micro-batch with unequal input widths on the chosen or rejected side when its
largest width exceeds `max_position_embeddings`. Use `--batch 1` for that
schedule. Cached training gathers rows by pair index and skips reference
forwards during training.
[Reference cache contract](FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs)

#### NB-LoRA residual-input constraints

`lora-train --null-basis BANK --targets q_proj,k_proj,v_proj,gate_proj,up_proj`
trains LoRA with input weights constrained by a frozen subspace. BANK is a regular
`rmx-subspace-bank-v1` safetensors file of at most 256 MiB with the `trunk_layers`
hook and F32 or BF16 basis columns.

- `--null-basis-id ID` selects an unsigned decimal u32 entry. A one-entry bank
  needs no ID.
- `--null-basis-mode complement` (default) derives the orthogonal complement
  of the supplied protected directions. `--null-basis-mode direct` uses the
  supplied orthonormal columns as the null basis.
- A fresh run requires explicit `--targets`. Every resolved slot needs a basis
  for its physical layer and must be a 2-D residual-input projection. Attention
  output, FFN down, and packed expert slots are refused. Exact module paths keep
  PEFT's existing precedence over `--layers`.
- NB-LoRA refuses `--dora`, `--ia3`, `--init-adapter`, `--wsp-patch`,
  `--max-lora-frob`, `--train-norms`, `--train-lm-head`, `--modules-to-save`,
  `--targets routed-experts`, and `--optimizer riemannion`.
- Tail-EMA is deferred for NB-LoRA. `--ema-decay`, `--ema-start-step`,
  `--ema-warmup-steps`, and `--ema-update-every` are refused with `--null-basis`.

`--preflight-only` checks headers, target coverage, and the projected host and
training peaks without an output directory or complement derivation. On resume
it verifies the saved binding and sidecar. Training resume also verifies the
effective basis against the saved digest before weight mapping. `--skip-preflight`
overrides RAM admission only.

On SAC-supported models, `--sac` works with NB-LoRA and is inherited from the
checkpoint on resume.

Each checkpoint saves conventional folded PEFT weights and exact masters in
`nb_lora_state.safetensors`. Supply the matching bank and selector to resume
the constrained trainer. The folded PEFT files also work with `--init-adapter`
for ordinary LoRA and DPO. Preference training refuses NB flags and NB resume
checkpoints. `--save-merged` accepts a dense safetensors model directory and
refuses in-place export into the base model directory (including symlink
aliases) before model mapping; `--null-basis` also refuses a bank file aliasing
any training, merged, profile, or telemetry output path.
[NB-LoRA floating-point and resume contract](FP_CONTRACT_LORA_RESUME.md#nb-lora-null-basis-reparameterization)


#### GS-CISPO with a local reward daemon

```bash
rustymetal rl-train MODEL --data prompts.jsonl --reward-cmd 'python3 judge.py' --out rl-adapter
```

The aliases are `rl_train` and `rl`. The standalone `rl_train` example accepts
the same flags. The model must be a resident standard dense HF or GGUF Llama,
Qwen2 or Qwen3 with fixed RoPE and a frozen output head. GS-CISPO uses a plain
LoRA adapter. The dataset contains one JSON object per line with a nonempty
`prompt` and optional string `prompt_id`. A missing ID becomes
`row_<1-based>`. The CLI encodes the chat prompt with the model's delimiters.
Use `--raw` for unwrapped prompts.

| Options | Behavior |
| --- | --- |
| `--loss gs-cispo`, `--gspo-eps-low 0.005`, `--gspo-eps-high 0.01` | Detached sequence ratio clipped to the asymmetric interval. The low epsilon is in `[0,1)` and the high epsilon is finite and nonnegative. `--cispo-eps-high` is refused with GS-CISPO. |
| `--kl-coef 0`, `--allow-base-ref` | A positive coefficient enables same-temperature detached-base k3. With `--init-adapter`, a positive coefficient requires explicit `--allow-base-ref` (and `--allow-base-ref` requires both `--init-adapter` and `--kl-coef > 0`). |
| `--group-size 4`, `--updates-per-cohort 2`, `--max-group-attempts 4` | DAPO resamples groups with no reward variance before updating. Each admitted group supplies all updates in a cohort. Group size is at least 2 and the two other counts are positive. |
| `--rollout-max-tokens 32`, `--rollout-temp 1`, `--rollout-seed 0`, `--exact-rollouts`, `--cpu` | Use a positive horizon, positive normal F32 temperature and u64 rollout seed. Group size times horizon is below 16,777,216, and each prompt plus the horizon fits the model context. CPU and `--exact-rollouts` select matched Exact rollout and replay. Eligible fresh GPU runs default to Fast behavior with Exact learner replay. |
| `--overlong-buffer 0`, `--overlong-penalty 1` | The buffer lies between zero and the horizon. Zero disables shaping. A positive buffer enables a linear penalty on the last buffer-width tokens. An explicit penalty requires a positive buffer. |
| `--component-weight KEY=W` | Enables GDPO with up to 64 unique component keys (1–128 bytes, no control characters or `=`) and finite nonnegative weights. At least one weight is positive. Repeat to set additional weights. The judge can also return up to 1,024 ordered token-span deltas per rollout. |
| `--reward-cmd COMMAND`, `--reward-arg ARG`, `--reward-timeout-ms 30000` | Direct local argv (rejecting NUL/CR/LF and unquoted shell metacharacters), with optional repeatable literal arguments. `--reward-arg` and `--reward-timeout-ms` require `--reward-cmd`. The shared read/write deadline per attempt is 100 to 600,000 ms. |
| `--prm-adapter DIR`, `--prm-beta B` | Enable PRIME with frozen PEFT factors and a positive normal F32 reward scale. `--prm-beta` requires `--prm-adapter`, and a fresh run defaults to 0.1. Resume inherits the saved bits and requires the matching PRM directory. |
| `--steps 60`, `--save-every N`, `--max-steps-this-run N`, `--keep-last-checkpoints N` | Steps, save cadence and invocation cap must align with the updates per cohort. Retention requires a periodic save interval. |
| `--resume DIR`, `--init-adapter DIR`, `--save-trainer-state`, `--yield-on-file PATH`, `--min-hold-secs 300` | Restore a whole cohort checkpoint or start a fresh optimizer from a plain PEFT adapter. Resume, capped runs, periodic saves and cooperative yield enable trainer state. The yield exit code is 75. |
| `--out DIR`, `--preflight-only`, `--skip-preflight`, `--telemetry-jsonl FILE` | Preflight estimates memory before weights map or the judge starts. Output is optional for preflight-only; `--telemetry-jsonl` cannot be combined with `--preflight-only`. Managed output files and periodic checkpoint trees must be disjoint from concrete HF/split-GGUF model files, PEFT/resume inputs, `--data`, and `--yield-on-file` across traversed symlink hops (up to 40 hops), except during in-place resume (disjoint outputs nested below a model directory are allowed). Skip overrides memory admission while still validating model headers and LoRA targets. Telemetry flushes one `opt_step` record per committed cohort, including `N`, `T`, schedule, drift and attempt counts. |
| `--rank 8`, `--alpha 16`, `--seed 0`, `--targets SPEC`, `--layers SPEC`, `--rslora` | Fresh adapter options (`--targets` defaults to `q_proj,k_proj,v_proj,o_proj`; all six are refused with `--resume` or `--init-adapter`). Layer ranges are half-open (`0..2` selects 0 and 1). |
| `--lr 5e-5`, `--lr-schedule constant`, `--warmup-steps 0`, `--min-lr 0`, `--loraplus-lr-ratio 1` | Learning rate, shared schedule and LoRA+ validation. A nonzero minimum LR requires the linear or cosine schedule. |

Each request has `req_id`, `prompt_id`, and `group`. Group entries contain
`idx`, `text`, emitted `token_ids`, `finish` and `thought_tokens`. A thought
cycle ends the rollout at the sampled action with `finish="loop_guard"`.
The response echoes the request ID and includes exactly one result for each
index. Results contain either a finite `scalar` or the exact configured
`components`, optional `token_spans` of `{start,end,delta}` and optional object
`meta`. Spans use half-open indices into the emitted IDs. Each JSONL body is
limited to 4 MiB before LF and UTF-8 decoding. Transport failures may retry twice
with 250 ms and 1000 ms backoffs and new request IDs. Missing and inaccessible
executables fail immediately. Invalid payloads and exhausted attempts abort the
cohort before the optimizer commits.

Resume requires the original model, prompt dataset and effective judge argv.
Omitted bound objective settings inherit the saved values. A change to a
judge-visible prompt ID changes dataset identity even when the encoded tokens
are identical. Timeout is an invocation setting. See the
[GS-CISPO floating-point contract](FP_CONTRACT_RL.md#gs-cispo-rollout-cohorts)
for reduction order and Exact tolerances.

PRIME keeps the outcome judge for group admission and shaping. It adds a
detached unit-temperature Exact token reward after span deltas and before
sequence weighting. Supply `adapter_config.json`, `adapter_model.safetensors`
and the PRM's native `trainer_state.json` for a plain LoRA adapter (no DoRA,
`modules_to_save`, experts, NB-LoRA, or WSP patch). The PRM needs no optimizer
file. Provenance must match the base and tokenizer. Split GGUF, WSP-mutated
bases, and PRM paths overlapping training outputs or `--telemetry-jsonl` are
refused. A resumed run may relocate the directory if both PEFT hashes still
match. Preflight reports sequential and candidate batched peaks, host peaks
including staging, and the frozen PRM's resident and host staging bytes. It
reports `unavailable` when a scoring shape exceeds an allocation limit (hard
per-buffer limits are still refused under `--skip-preflight`). CPU runs check
Metal limits for model and adapter storage.
[PRIME floating-point contract](FP_CONTRACT_RL.md#prime-implicit-prm)

```bash
rustymetal rl-train MODEL --data prompts.jsonl --reward-cmd 'python3 judge.py' \
  --prm-adapter frozen-prm --prm-beta 0.1 --preflight-only
rustymetal rl-train MODEL --data prompts.jsonl --reward-cmd 'python3 judge.py' \
  --resume saved-cohort --prm-adapter relocated-prm --out resumed
```

### 2.3 `rustymetal lora-merge` & Rust API

Merge any saved `rustymetal`, HF PEFT, or Unsloth **LoRA, QLoRA, DoRA/QDoRA, or IA³** adapter into a dense (`bf16`/`f16`/`f32`) safetensors checkpoint (merge semantics above):

```sh
rustymetal lora-merge [--cpu] [--dtype bf16|f16|f32] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>
```

For dense float Qwen4 GGUF, `rustymetal lora-merge --base model.gguf --adapter adapter`
merges in memory at the base dtype. This form accepts `--ple PATH` and
`--offload auto|engram|none`, and refuses `--out`, `--copy-shards`, and
`--dtype`. Export to a merged Qwen4 GGUF is deferred.

`--dtype` trims whitespace and ignores ASCII case. It accepts `bfloat16` for `bf16`,
`fp16` or `float16` for `f16`, and `fp32` or `float32` for `f32`.

```rust
use rustymetal::lora::{completion_mask, estimate_memory, save_merged_checkpoint, Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{nn::LlamaModel, Device, Dtype};

let mut model = LlamaModel::load("path/to/bf16-model", Device::Gpu)?;
let cfg = LoraConfig { r: 16, alpha: 32.0, use_dora: true, dropout: 0.05, seed: 42, ..LoraConfig::for_model(&model.config) };
let mem = estimate_memory(&model, &cfg, 0)?; // checkpoint_every = 0 (no activation checkpointing)
println!("mode: {}, trainable: {}", if mem.is_qlora { "QDoRA" } else { "DoRA" }, mem.total_trainable_elements);

LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
let mut trainer = LoraTrainer::new(&model, 1e-4, 0.0)?.with_loraplus(&model, 8.0)?;
let sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-4, 1e-5, 10, 100)?;

for step in 0..100 {
    trainer.set_lr(sched.lr_at(step));
    let batch = Batch::new(vec![(tokens.clone(), completion_mask(prompt_len, tokens.len()))], pad_id)?;
    let _stats = trainer.step_batch(&mut model, &batch)?;
}
model.adapter.as_ref().unwrap().save("my-adapter")?;
let ad = LoraAdapter::detach_from(&mut model)?.unwrap();
save_merged_checkpoint(&mut model, &ad, "path/to/bf16-model", "merged-model", Some(Dtype::BF16))?;
```

### 2.4 `rustymetal draft-train`

```sh
rustymetal draft-train --model ./teacher.gguf --data examples.jsonl --out ./draft --quant-out q4_k
rustymetal generate --draft-head ./draft ./teacher.gguf "Complete this prompt" 64
```

| Option | Meaning |
|---|---|
| `-m`, `--model PATH` | Frozen teacher in GGUF or a safetensors directory. |
| `--data JSONL` | Training rows with a `text` field or both `prompt` and `response` fields. Each example needs at least three tokens. |
| `--out DIR` | New output directory for the sidecar and optional vocabulary frequency table. |
| `--wsp-patch FILE`, `--allow-routed-experts` | Apply a compatible teacher patch before capture. Routed expert edits require explicit opt-in and a patch. |
| `--adapter DIR`, `--lora DIR` | Attach an adapter to the frozen teacher. |
| `--shortlist-k N` | Frequency shortlist size, default `16384`. Use `0` to omit the frequency table. |
| `--top-k N`, `--steps N`, `--lr RATE` | Positive teacher KL support size, training step count, and finite positive AdamW learning rate. Defaults are `64`, `100`, and `3e-4`. |
| `--quant-out FORMAT` | `q8_0` (default) or `q4_k` writes GGUF. Norms and projections whose row widths do not align with the selected block size use BF16 per tensor. `bf16` writes safetensors. |
| `--cpu` | Train on the CPU. |

The alias is `draft_train`. Use `--help` or `-h` to display options. Switches
take no value.

---

## 3. Full-parameter dense fine-tuning (`rustymetal full-train`)

`rustymetal::finetune::FullTrainer` and `rustymetal full-train` update every dense decoder parameter via `f32` master weights (`peak = 32*N + model_bytes + trainable_bytes`, checked upfront against 90% of Metal's recommended working set, or of physical RAM if smaller; activations not included) with checkpointed cross-entropy and crash-safe HF safetensors export. Accepts dense float (`bf16`/`f16`/`f32`) decoders with separate or fused projections: Llama, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Qwen3, and dense Qwen3.5 hybrids ([contract](FP_CONTRACT_FULL_FINETUNE.md)); Mistral (with or without its v0.1 sliding window, applied as in inference) and Phi-4 (`Phi3ForCausalLM`, fused `qkv_proj`/`gate_up_proj`) pass the same checks but have no full-train test. Refused: any MoE layer (Mixtral, Qwen MoE), Qwen4, Llama 4, Inkling 2, Muse-Glimmer, Gemma 4, quantised (MLX or GGUF) weights, `--f32-residual`, attached adapters or steering.

```sh
rustymetal full-train --steps 50 --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --min-lr 1e-6 \
  --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --data train.jsonl --out ./ft-checkpoint ./Qwen3.5-0.8B
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir>` / `--out` | *(required)* | Dense dir -> output dir | `LlamaModel::load` / `save_checkpoint` | Use on `0.5B–8B` dense models (`~29 GiB` RAM for 0.8B) for unconstrained full-rank updates across every matrix and norm. |
| `--data` / `--steps` | 3 pairs / `20` | JSONL / `usize >= 0` | `Batch` / loop count | Full fine-tuning moves weights fast per step; `20–200` steps typically suffice. |
| `--lr` | `1e-5` | Finite `f32 >= 0.0` | `FullTrainConfig.lr` | **10x–30x lower than LoRA:** keep in `5e-6..2e-5` to preserve pretrained knowledge. |
| `--lr-schedule`, `--warmup-steps`, `--min-lr` | `constant`, `0`, `0.0` | `constant\|cosine\|linear`, `usize`, `f32` | `optim::LrSchedule` -> `trainer.set_lr` | Pair **`--lr-schedule cosine --warmup-steps 5..20`** on multi-epoch runs to avoid early gradient shock. |
| `--weight-decay` | `0.0` | Finite `f32 >= 0.0` | `FullTrainConfig.weight_decay` | Decoupled AdamW decay; set **`0.01`** on multi-epoch runs. |
| `--freeze-embed` | Off | Flag | `FullTrainConfig.freeze_embed` | Freezes `embed_tokens` (+ tied `lm_head`); saves `10–25+ GiB` RAM on 152k–248k vocabs and prevents rare-token drift. |
| `--batch` / `--accum` | `1` / `1` | `usize >= 1` | `step_batch` / `step_accum` | Prefer `--batch 1 --accum 4..8` to keep activation RAM small next to `f32` masters. |
| `--yield-on-file PATH`, `--min-hold-secs N` | Off / `300` | Path / `u64` | `lora::yield_ctl::YieldController` | Cooperative step-boundary GPU yield: flushes checkpoint, logs `[yield] step={s}/{total} yielded cleanly on {path}`, and exits `75`. `--min-hold-secs` requires `--yield-on-file` (exit `2`). |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Bit-exact CPU reference (`FullTrainConfig.loss_chunk` and `memory_budget_bytes` configurable in Rust). |

---

## 4. Importance matrices & GGUF quantisation (`rustymetal imatrix` & `rustymetal quantize`)

Moved to [CLI_QUANTIZE.md](CLI_QUANTIZE.md) to keep this file under the size cap: `rustymetal imatrix` (native calibration collector; flags, formats) and `rustymetal quantize` (HF -> GGUF conversion and GGUF quantisation, including two-level `--type nvfp4` with F32 companion scales and ternary `--type tq1_0|tq2_0`; flags, type table, Rust API).

---

## 5. Perplexity, KL-divergence evaluation & benchmarks

### 5.1 `rustymetal eval-ppl` CLI reference

`rustymetal eval-ppl` (`examples/eval_ppl`) runs `llama-perplexity`'s chunked scoring method plus full-vocab `f64` and `llama-perplexity`-compatible `u16` KL divergence ([EVAL.md](EVAL.md)):

```sh
# 1. Save exact reference logits on WikiText-2 (8k context)
rustymetal eval-ppl -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn exact --kv-dtype bf16 --save-logits exact.rxlogit

# 2. Compare PPL, mean/p99/max KLD, and top-1 agreement of a candidate mode or quantised GGUF
rustymetal eval-ppl -m candidate.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn flash --kv-quant q8 \
  --kl-divergence-base exact.rxlogit --kl-divergence
```

| Parameter | Default | Accepted Values | Guidance & Interactions |
|---|---|---|---|
| `-m`, `--model` / `--logits` | `None` | `.gguf` / `_logits_` or `RXLOGIT1` | `-m` runs a model; `--logits` scores saved logits offline (mutually exclusive). |
| `-f`, `--file` / `--tokens-from` | `None` | Corpus / saved logits | `-f` tokenises text; `--tokens-from` reuses exact token IDs and `n_ctx` from saved logits. |
| `-c`, `--ctx-size` / `--chunks` | `512` / All | `>= 4` / `>= 1` | Scores second half (`c/2..c-1`); pass `--chunks 10` for quick 2-minute A/B checks. |
| `--save-logits` | `None` | `.rxlogit` path | Writes lossless raw-`f32` `RXLOGIT1` logits + tokens for exact internal KLD comparisons. |
| `--kl-divergence-base` & `--kl-divergence` | `None` / Off | Path & flag | Without `--kl-divergence`: writes `_logits_` base. With `--kl-divergence`: reports PPL, mean/p90/p99/max KLD, RMS `Δp`, top-1 agreement. |
| `--per-token` | `None` | `.tsv` path | Writes per-token `kld\tdp` in `--kl-divergence` mode. |
| `--attn`, `--kv-dtype`, `--kv-quant`, `--kv-window`, `--kv-sinks`, `--prefill-chunk` | Cacheless `f32` if *none* passed | Same as `generate` | With *none* of these, runs cacheless `hidden_states` (`f32` K/V). Passing *any* of them switches to a cached forward (`--attn` defaults to `exact` there) to measure that mode's KLD. |
| `--matmul`, `--f32-residual`, `--exact` / `--t2` | `exact`, Off, Off (`Fast`) | Same as `generate` | Apply in either mode and do not switch to the cached forward. `--matmul`, `--f32-residual` and the cache flags above are refused with `--logits` (no model). |
| `--cpu` | Off (`Gpu`) | Flag | Evaluates on the pure-Rust CPU reference stream. |
| `--prefetch`, `--no-mmap` | Off | Flag | Prefetch the mapped file, or load it without `mmap`. |
| `--offload`, `--mem-budget` / `--mem-budget-mib`, `--moe-cache-mib`, `--pin-moe-layers`, `--ple` / `--shard`, `--engram` | `auto` / unset | `auto\|none\|engram\|moe\|layer`; bytes or MiB for budget; MiB for cache; `L0,L1`; path | Same offload flags as `generate` (`offload::cli`). |

### 5.2 Benchmark & diagnostic tools (`rustymetal <subcommand>` / `examples/`)

| Subcommand / Example | Command Arguments & Flags | Purpose & Environment Knobs |
|---|---|---|
| `device-info` | *(no flags)* | Prints GPU name, `max_buffer_length`, `recommended_working_set`, `physical_memory`, pool cap, and FP contract probe. |
| `bench-decode` | `[--model PATH \| <model>] [--steps N \| steps=50] [--context N \| context=20] [--chunk N] [--tq=N] [--profile] [--trace] [--timeline] [--mem-trace] [--exact\|--t2] [--allow-slow-exact] [--cpu] [--prefetch] [--no-mmap] [--attn exact\|flash\|auto] [--matmul exact\|split-k] [--kv-dtype=bf16\|f16\|f32\|default] [--kv-quant=auto\|none\|q8\|q4\|tq4\|tq-k8v4\|tq-k4v2\|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--f32-residual] [--offload auto\|none\|engram\|moe\|layer] [--mem-budget BYTES\|--mem-budget-mib N] [--moe-cache-mib N] [--pin-moe-layers L0,L1] [--ple\|--shard PATH] [--engram PATH]` | Single-token decode `tok/s`, GPU vs wall ms, dispatches, and `logits hash` (`--attn` defaults to `auto`: `flash` in Fast, `exact` in `--exact`/`--t2`/`--cpu`; `--chunk N` sets prefill chunk size, taking precedence over `BD_CHUNK`; refuses `--context > 4096` under `--exact`/`--t2`/`--cpu` unless `--allow-slow-exact` is passed; runs upfront `kv_estimate` + `check_memory`; `--profile` kernel breakdown; `--trace` dispatch order; `--timeline` cmdbuf floor). |
| `bench-prefill` | `[OPTIONS] <model> [lengths=512,2048,8192] [reps=3] [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16\|bf16\|f32\|default] [--quant\|--kv-quant auto\|none\|q8\|q4\|tq4\|tq-k8v4\|tq-k4v2\|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--pool-gib N] [--exact\|--t2] [--allow-slow-exact] [--attn exact\|flash\|auto] [--matmul exact\|split-k] [--f32-residual]` | Prompt prefill `tok/s` across lengths, with the peak owned memory (`--attn` defaults to `auto`: `flash` in Fast, `exact` in `--exact`/`--t2`; refuses `max(lengths) > 4096` under `--exact`/`--t2` unless `--allow-slow-exact` is passed; runs `resolve_kv_at_load` and upfront `kv_estimate` + `check_memory`; `--timeline`: one forward's wall time split into GPU time and the idle gaps between command buffers; `--chunk N`: feed the prompt through a KV cache N tokens at a time, as `serve` does with 2048; `--profile`: GPU time per kernel class of one extra pass; `--trace`: also the 40 costliest dispatches grouped by class, primitive, shape and dtype, e.g. `80x 49 ms t1_gguf_mm FastGgufMatmul [1, 512, 260]`; `--pool-gib N` pool cap; `BENCH_VERBOSE=1` build vs eval ms). |
| `bench-long` | `<model> <context> [steps=32] [--exact\|--t2] [--allow-slow-exact] [--window N] [--sinks S] [--quant\|--kv-quant auto\|none\|q8\|q4\|tq4\|tq-k8v4\|tq-k4v2\|tq-k3v2] [--kv-sparse-top-k N] [--[no-]kv-tq4-protect-boundaries] [--kv-dtype f32\|bf16\|f16\|default] [--chunk N=2048] [--attn exact\|flash\|auto] [--matmul exact\|split-k] [--yarn F] [--f32-residual]` | End-to-end 32k–128k+ prefill + decode benchmark (`--attn` defaults to `auto`: `flash` in Fast, `exact` in `--exact`/`--t2`; refuses `context > 4096` under `--exact`/`--t2` unless `--allow-slow-exact` is passed; strict unknown-flag exit `2`; `BENCH_PROFILE=1` kernel breakdown, `BENCH_PER_CHUNK=1` per-chunk timing). |
| `peft_logits` / quality checks | `peft_logits [--cpu] <dir> <tok,...> [out.json]` · `flash_quality <model> [n=100]` · `qmm_quality <mlx-dir> [layers=0,17,35]` · `decode_logits dump <model.gguf> <text> <out.bin> [steps=300] [prefill=16] [kv-dtype]` / `decode_logits cmp <a.bin> <b.bin> (<vocab_size> \| --vocab N)` · `scripts/eval_kv_code_canary.py [--dry-run \| --model PATH \| --base-url URL]` | Raw logits dump for `scripts/peft_reference.py`, Flash/QMM quality checks, explicit-vocab logit dump comparison (`decode_logits`), plus 16K–64K symbol-dense KV canary (`flip_2x2`, `code_qa`, RULER VT/CWE, 3-hop trace quads). |
| `kv_quality` | `kv_quality <dir> <txt> [tokens=4096] [--quant\|--kv-quant auto\|none\|q8\|q4\|tq4\|tq-k8v4\|tq-k4v2\|tq-k3v2] [--[no-]kv-tq4-protect-boundaries] [--fast\|--exact\|--t2] [--attn exact\|flash\|auto] [--kv-sparse-top-k N] [--decode-after POS] [--tail-start POS] [--loop-passes N] [--kv-sparse-delta off\|diag\|phase-smooth] [--kv-sparse-router sub16\|sub16-g4\|simhash] [--kv-sparse-tau-mass F32] [--compare-exact] [--arm <quant>[:sparse=<k>[:off\|diag\|phase-smooth]]] [--save-snapshot DIR \| --load-snapshot DIR] [--reuse-summaries\|--rebuild-summaries] [--ablation SPEC] [--diagnose-pos P,..] [--diagnose-out PATH] [--dump-kl PATH] [--window N --sinks S] [--group N] [--new N] [--decision-tokens] [--json]` | Teacher-forced KLD & greedy checks (`examples/kv_quality/`): `pos >= tail-start` (default `1024`) chunked/decode tail & decision-token splits (`decision_p95_kl`), repeatable Fast `--arm` sweeps against one unquantized baseline, sparse router (`--kv-sparse-router`, default `sub16`, requires `--kv-sparse-top-k` and is mutually exclusive with `--arm`) & delta modes (default `off`) + T2 comparison, and snapshot replay (`--save-snapshot` requires `--decode-after` with `0 < pos < tokens`, mutually exclusive with `--load-snapshot`/`--arm`/`--compare-exact`; `--load-snapshot` replays the decode tail with 4-phase timing, `--reuse-summaries` [default] or `--rebuild-summaries`, offline router `--ablation` `simhash\|simhash-nolru[:kv\|g4\|q1]\|<blk64\|sub16>:<kv\|g4\|q1>:<lse\|lse-log\|mean\|max\|cmax>[:noforest]`, exact CPU TQ4 oracle block-mass/rank JSONL via `--diagnose-pos`/`--diagnose-out`, and per-position KL JSONL via `--dump-kl`). |
| `bench` | see [§9.5](#95-rustymetal-bench) | Consumer ScoreCard, throughput, optional `eval-v1` gates, and leaderboard `--share`. Distinct from `bench-decode`, `bench-prefill`, and `bench-long`. |
| `tune` | see [§9.9](#99-rustymetal-tune) | Opt-in GPU measurements for a bounded T1 tune profile and a JSONL candidate ledger. |
| Kernel micro-benches | `bench_flash` (`--d=N`, `--tq=N`, `--fast`, `--flash-only`, `--q8` [requires `--fast --flash-only`, matching Q/KV input dtypes, `D in {64, 128, 256, 512}`, `Tq <= 15`; prints `fast_flash_q8` min/median/p95], `BENCH_HASH=1`) · `bench_attn_stages` · `bench_kv_attention [N,...>=517] [reps=30]` · `bench_matvec` · `bench_qmatvec` · `bench_matmul` · `bench_gguf` · `bench_mla` (`--tq=N`, one MLA attention call, Exact vs Fast) · `bench_muse_decode` · `bench_extent_stream` (`--format q4_k\|q4_0\|mxfp4\|all`, `--dtype bf16\|f16\|f32`, `--epochs`, `--chunks`, `--tokens`, `--hidden`, `--inter`, `--experts`, `--top-k`, `--half-buf-mib`, `--reps`, `--cpu`: `RMSTREAM` v1 streaming, cold-fd `pread == 0`, Stream #4 residency, and T1 `--fast-train` vs T2 `Exact` quantized `dX` throughput) · `bench_matrix` (one model, pp/tg matrix with `--kv-quant` / `--kv-sparse-top-k` / `--[no-]kv-tq4-protect-boundaries`; driven by `scripts/bench_matrix.py`) · `phase1` | Isolated Metal kernel throughput, dispatch-rule verification, and `GPU == CPU` smoke tests (all standalone examples support `-h`/`--help`). |

`bench-long` reports throughput and median wall time from the unprofiled decode steps.
Its `profiled decode` wall time and `attention` GPU time come from the same final step.
MLA page sealing is profiled separately as `t1_mla_dyadic_seal` and excluded from
`attention`.

---

## 6. Residual-stream steering (`rustymetal steer` & `rustymetal::steer`)

Moved to [CLI_STEER.md](CLI_STEER.md) to keep this file under the size cap: `rustymetal steer` (orthogonal Procrustes residual-stream steering; flag table, `ProcrustesConfig` defaults, Rust API, when to steer) and `rustymetal abliterate` (refusal-direction probing, steering, LoRA export, weight excision and verification; flag table and Rust API).
See the [WSP CLI reference](CLI_WSP.md) for `rustymetal wsp auto-deloop`, `edit`, `build-cov`, `unlearn`, `probe-depth`, `implant`, `apply-edits`, `export`, `verify-quant`, [`cache-prelude`](CLI_WSP.md#7-cli-rustymetal-wsp-cache-prelude), [`discover`](CLI_WSP.md#8-cli-rustymetal-wsp-discover), [`tune-loop`](CLI_WSP.md#9-cli-rustymetal-wsp-tune-loop), and the C11/Python `WeightEditSession` API.
See [covariance cache inputs](CLI_WSP.md#build-a-covariance-cache) for the Inkling 2
MoE target rules and base-model checks.
For the `wsp edit --max-cum-kl` flag and cumulative metrics in `edits.json`, see
[step and cumulative acceptance guards](CLI_WSP.md#step-and-cumulative-acceptance-guards).

---

## 7. Bidirectional Embeddings (`rustymetal::bert`) & C11 / Python API (`crates/capi`)

- **Bidirectional BERT & `nomic-bert` encoders (`rustymetal::bert::BertModel`, [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md)):** Loads standard BERT (`learned` position + token-type embeddings; owned `erf_f32` GELU for HF `hidden_act: "gelu"`, `tanh` GELU for `gelu_new` / `gelu_pytorch_tanh` / `gelu_fast` and for every GGUF `bert` file) and `nomic-bert` (`NeoX` RoPE + `SwiGLU` + post-LayerNorm) from SafeTensors (including `sentence-transformers` `1_Pooling` / `2_Dense`) or GGUF (any supported quant type incl. `IQ3_XXS`/`IQ3_S`), paired with HF `WordPiece` (`tokenizer.json`) or GGUF `bert`/`wpm` (`▁` phantom-space) tokenizers:
  ```rust
  use rustymetal::{bert::{BertModel, Pooling}, gguf::Gguf, tokenizer::Tokenizer, Device};

  let g = Gguf::open("nomic-embed-text-v1.5.Q8_0.gguf", Device::Gpu)?;
  let (tok, bert) = (Tokenizer::from_gguf(&g)?, BertModel::from_gguf(&g)?);
  let ids = tok.encode("search_document: zero-dependency Metal ML runtime", true)?;
  let emb = bert.embed_truncated(&ids, Pooling::Mean, Some(256), true)?; // Matryoshka 256-D + L2 norm
  let (batch_h, lens) = bert.forward_batch(&[ids.as_slice(), &[101, 2054, 102]], 0)?; // right-padded == single 0-ULP
  // pooled + normalised batch: bert.embed_batch(...) (see FP_CONTRACT_BERT.md)
  ```
- **Zero-dependency C11 ABI & Python `ctypes` bindings (`crates/capi`, [capi.md](capi.md)):** Build `librustymetal_capi` via `cargo build --release -p rustymetal-capi`, include `crates/capi/include/rustymetal.h` from C11/C++17, or run with `PYTHONPATH=crates/capi/python` in Python 3 (`rx.Array`, `rx.Tokenizer`, `rx.LlamaModel`, `rx.KvCache`, `rx.BertModel`).

### `rustymetal embed`

```sh
rustymetal embed model.gguf --text "A short example" --json
rustymetal embed model.gguf --mmproj projector.gguf --text "Describe the scene" \
  --video-frames frame-01.png,frame-02.png --json
rustymetal embed model.gguf --mmproj audio-projector.gguf --audio clip.wav --json
```

The CLI accepts a model directory or GGUF. It runs on GPU in Fast mode by default.
Use `--exact` or `--t2` for Exact mode, or `--cpu` for the CPU reference in Exact mode.
Use `--text` (repeatable) or `--batch-file` (one input per non-empty line) for text.

With media, `--image PATH` can be repeated up to 16 times and produces one embedding
per image. Animated WebP used with `--image` contributes its first composited frame.
`--video-frames PATH[,PATH...]` and `--video-frames=PATH[,PATH...]` produce one
embedding for the ordered sequence. Repeat the flag to add paths for still images
or animated WebP files. A single baseline Motion JPEG AVI 1.0 clip, GIF animation,
or APNG animation must be the sole entry. A GIF with two reachable image
descriptors or a PNG with a pre-IDAT animation control declaring at least two
frames selects the corresponding animation decoder. Single-frame GIFs, static
PNGs, and one-frame APNGs can be listed with other still images. Animated WebP, GIF,
and APNG supply composited canvases in file order. AVI samples follow physical chunk order.
Encoded clips are limited to 32 frames, 16 MiB
encoded, 4 MiB of encoded payload per frame, 2048 pixels per edge, 2,097,152 pixels
per canvas, 8,388,608 pixels per clip, and 64 MiB of live host preparation buffers.
AVI allows up to 1024 RIFF chunks. GIF allows up to 1024 blocks and 131,072 data
sub-blocks. APNG allows up to 8192 chunks. Clip and projector metadata and the expanded prompt length are checked
before weight mapping. The preparation budget covers the live raw and expanded
prompt IDs, retained frames, compositor buffers, and temporary media-handle reservations.
`--audio PATH` can be repeated up to four times and yields one embedding per WAV clip. Choose one
media flag per invocation. Supply no text prefix, one shared prefix, or one prefix per
media item. Images and frames require a compatible vision projector. WAV requires a
compatible `qwen2.5o` projector. The `--image-min-tokens` and
`--image-max-tokens` overrides apply per frame or image. They require a vision
`--mmproj` (`"--image-min-tokens / --image-max-tokens need a vision --mmproj"`
when only an audio `--mmproj` is passed) and the maximum has a hard cap of 8192. For causal models, the CLI checks host
support, projector presence, and positive `max_position_embeddings` metadata
before decoding image, frame, or WAV data.

`--pooling auto` uses the model default. Causal overrides are `last` and `mean`.
`--dimensions N` truncates the vector before optional `--normalize` or
`--no-normalize`. `--no-special` skips tokenizer special tokens. `--json` prints
the embedding array. See [supported hosts and projector requirements](SERVE_REFERENCE.md#multimodal-embeddings).

---

## 8. Structural model pruning & text-only HF -> GGUF export (`rustymetal prune` & `rustymetal hf-to-gguf`)

### 8.1 `rustymetal hf-to-gguf` CLI reference

Hugging Face Safetensors -> GGUF converter (`f16`, `bf16`, or `f32`) with optional `--text-only` multimodal tower stripping and `language_model` wrapper unwrapping. Inkling 2 mixed-precision directories (`NVFP4` / `MXFP8` experts) take the streaming planner in [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8; every other architecture stays an unquantised float copy.

```sh
rustymetal hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--no-ple | --ple-only] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral|tekken|inkling2]
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--input <hf-dir>` | *(required)* | HF Safetensors directory | `dir` in `hf_to_gguf::convert_hf_dir` | Directory holding `config.json`, `tokenizer.json`, and weights. See [shared converter shard selection](QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output). Refuses non-directory paths (`E1.8`). |
| `--output <out.gguf>` | *(required)* | GGUF destination file path | `output` in `hf_to_gguf::convert_hf_dir` | `ReplacingFile` resolves symlinks, refuses directories and other non-regular targets, and atomically replaces the destination after conversion. The converter refuses destinations that resolve to a protected input, including the shard index, tokenizer files, and chat-template sidecars. [Protected paths](QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output) |
| `--outtype <TYPE>` | `f16` | `f16`, `bf16`, `f32` | `ConvertOptions.outtype` | Matrix output dtype (`1-D` tensors and `*_norm.weight` stay `F32` per reference converter rules). Invalid types exit `1` (`E1.7`). |
| `--text-only` | Off (`false`) | Flag | `ConvertOptions.text_only` | Drops multimodal towers (`strip_vision::normalize`), promotes `config.json` `text_config` (preserving `tie_word_embeddings`), and unwraps `language_model` prefixes in one streaming pass. Required when an Inkling 2 directory contains `model.visual.*` (`hf-to-gguf: Inkling 2 checkpoint contains model.visual.* vision tower; pass --text-only`). |
| `--no-ple` | Off | Flag | `ConvertOptions.ple_export = PleExportMode::NoPle` | Omit PLE / Engram lookup tables (`per_layer_token_embd.{weight,scale}`, `engram.*.{weight,scale}`); metadata, tokenizer and layer projections stay. Cannot be combined with `--ple-only` (exit `2`). |
| `--ple-only` | Off | Flag | `ConvertOptions.ple_export = PleExportMode::PleOnly` | Export a standalone external PLE / Engram lookup shard only: keeps those table tensors, drops layer weights and `tokenizer.*` metadata (and any `split.*` keys); refused when the input has no PLE table tensors. Inkling 2 is refused before conversion (`hf-to-gguf: Inkling 2 has no PLE tables; --ple-only is not supported`). |
| `--name <NAME>` | Derived | UTF-8 string | `ConvertOptions.name` | Overrides `general.name` in GGUF metadata. |
| `--pre <PRE>` | Fingerprinted | `llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen`, `pixtral`, `tekken`, `inkling2` | `ConvertOptions.pre_tokenizer` | Fallback `tokenizer.ggml.pre` label for an unknown BPE regex fingerprint. NemoChonk defaults the fallback to `tekken` and Inkling 2 to `inkling2`. |

Architectures converted besides the decoder Llama / Qwen2 / Qwen3 (+MoE) / Qwen3.5, Mistral Small 4, and NemoChonk (`model_type` `nemochonk` / `nemotron_shortcut` on the root or `text_config`, streamed by `hf_to_gguf/nemochonk.rs` before the shared planner; `consolidated-*.safetensors` refused; contract [FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md)) families: the bidirectional encoders `bert`, `roberta` (also `xlm-roberta` / `camembert`), `nomic-bert`, `eurobert`, `jina-bert-v2`, `t5encoder` and `gemma-embedding`, from Hugging Face or SentenceTransformers directories (`modules.json`, `1_Pooling/config.json`, `2_Dense`..`4_Dense`, `Normalize`; extra ST JSON/safetensors files join the input-file SIGBUS guard and `lossless_outtype`). Encoder exports add `{arch}.pooling_type` / `{arch}.normalize_by_default`, `dense_2..4.{weight,bias}` and `tokenizer.ggml.token_type_count` (omitted for `eurobert`, and for `jina-bert-v2` without `token_types.weight`), store `gemma-embedding` RMSNorm weights pre-shifted (`w + 1`, `F32`), and pair with the WordPiece/Unigram tokenizers. The shared planner refuses `modernbert` / `neobert`, rerankers (`*ForSequenceClassification`, `sbert_ce_default_activation_function`), causal `gemma3_text`, `quantization_config` / `text_config` / `vision_config` / `audio_config` checkpoints, `modules.json` on decoder checkpoints, `embedding_config.json`, non-`Identity` Dense activations, more than three Dense layers, and EuroBERT RoPE scaling. Details: [QUANTIZE_SAFETENSORS.md](QUANTIZE_SAFETENSORS.md), "Safetensors input".

Inkling 2 / Inkling 2 Loop (`model_type` or `text_config.model_type` `inkling2`, `inkling2_loop`, `inkling2_text`, `inkling2_loop_text`, or `architectures[0]` `Inkling2ForCausalLM` / `Inkling2ForConditionalGeneration` / `Inkling2LoopForCausalLM` / `Inkling2LoopForConditionalGeneration`) is planned by `hf_to_gguf/inkling2.rs` before the shared converter. `--outtype` must be `f16`, `bf16`, or `f32`. Experts follow `hf_quant_config.json` (`NVFP4` / `MXFP8` dequantised once to that outtype; no `0-ULP` claim against the quantised forward). `model.visual.*` requires `--text-only`. `mtp.safetensors` is skipped. The SIGBUS guard is the usual input list plus `hf_quant_config.json`. `quantize --type f16|bf16|f32` calls this converter with `text_only: false`; a quantised `quantize --type` does not. Contract: [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8.

GLM-5.4 `glm_loop` / `glm_loop_text` takes the dedicated streaming float converter.
It writes a text `glm_loop` GGUF, skips supported vision tensor prefixes automatically,
dequantises MXFP8 routed experts, and refuses `--ple-only`. Float `quantize --type f16|bf16|f32`
uses the same converter. [GLM-5 conversion contract](FP_CONTRACT_GLM5.md#streaming-hugging-face-conversion)

### 8.2 `rustymetal prune` & `rustymetal prune strip-vision` CLI reference

`rustymetal prune` groups deterministic structural pruning operations (`rustymetal prune` prints subcommand help and exits `0`; an unknown subcommand prints `usage: prune strip-vision|reap-collect|reap-slice|width-ridge|fold-gates` and exits `2`).

```sh
rustymetal prune strip-vision --input <hf-dir> --output <out-dir>
```

- **Pure raw-byte zero-copy streaming (`rustymetal::prune::safetensors_stream`):** Streams kept tensor payloads directly from read-only `FileImage::slice` views into `ReplacingFile` `.partial` shards (`1 MiB` `BufWriter`, zero FP arithmetic, zero `safetensors::save` full-shard buffering, zero Metal allocations) and releases mapped pages after each tensor (`FileImage::release`). Commits all shards first, copies non-safetensors sidecar files verbatim, and commits pruned `model.safetensors.index.json` and promoted `config.json` last.
- **Exact skip rules & wrapper unwrapping (`rustymetal::prune::strip_vision`):**
  - **Protected-first (`E1.4`):** Never strips PLE weights (`per_layer_token_embd.weight|.scale`, `blk.*.ple_*`, `embed_tokens_per_layer.weight`, `per_layer_model_projection.weight`, `per_layer_projection.*`, `per_layer_input.*`). `embed_tokens.weight` and `lm_head.weight` are copied byte-identically, preserving `vocab_size` and `<image>` / `<audio>` token IDs.
  - **Exact multimodal skip list:** Strips prefixes `vision_tower.`, `vision_model.`, `visual.`, `audio_tower.`, `multi_modal_projector.`, `embed_vision.`, `embed_audio.` (plus `model.`-prefixed variants) and non-persistent suffix `.rotary_emb.inv_freq`. Refuses checkpoints where zero tensors match the multimodal skip prefixes (`E1.3`).
  - **Unwrap & collision / residual checks:** Unwraps `model.language_model.X -> model.X`, `language_model.model.X -> model.X`, `language_model.lm_head.X -> lm_head.X`, and `language_model.X -> X`, failing closed on duplicate normalized names (`E1.9`) or leftover `vision_` / `visual.` / `audio_` / `multi_modal_` / `mm_projector` prefixes (`E1.10`). Refuses in-place (`E1.1`) or pre-existing (`E1.2`) `--output` directories, missing `text_config` (`E1.5`), and directories without `model.safetensors` or `model.safetensors.index.json` (`E1.6`).

```rust
use rustymetal::gguf::GgmlType;
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::prune::strip_vision::{StripVisionOptions, strip_vision_dir};
use std::path::Path;

// 1. Standalone multimodal -> text-only HF Safetensors directory
let report = strip_vision_dir(
    Path::new("./Gemma-4-26B-A4B-it"),
    Path::new("./Gemma-4-26B-A4B-it-text"),
    &StripVisionOptions::default(),
)?;

// 2. Direct one-step multimodal HF directory -> text-only BF16 GGUF
let mut opts = ConvertOptions::new(GgmlType::BF16);
opts.text_only = true;
convert_hf_dir(Path::new("./Mistral-Small-4"), Path::new("./mistral4-bf16.gguf"), &opts)?;
```

### 8.3 `rustymetal prune reap-collect` & `rustymetal prune reap-slice` CLI reference

Router-Weighted Expert Activation Pruning (`REAP`, [FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md)) collects exact **T0** host `f64` per-expert firing counts and router-weighted output norms under **`ExecMode::Exact`** (`GPU == CPU` byte-identical `rustymetal.reap/1` JSON, `<= 1 MiB`) and slices GGUF or Hugging Face Safetensors MoE checkpoints via zero-dequant raw-byte streaming (`peak_metal_alloc_bytes == 0`).

```sh
# 1. Collect exact REAP calibration statistics (ExecMode::Exact; refuses ExecMode::Fast)
rustymetal prune reap-collect --model <gguf|hf-dir> --calib <file.txt> --output <reap.json> \
  [--ctx N] [--max-tokens N] [--token-weight none|post-norm] [--cpu]

# 2. Slice GGUF or HF Safetensors MoE checkpoint to N experts per block (zero dequantisation)
rustymetal prune reap-slice --input <gguf|hf-dir> --reap <reap.json> --output <out.gguf|dir> \
  --keep-experts N [--criterion reap-mean|reap-mass] [--top-k K]
```

| Subcommand & Flag | Default | Accepted Values | Guidance |
|---|---|---|---|
| `reap-collect --model <PATH>` | *(required)* | `.gguf` or HF dir | MoE model checkpoint; evaluated strictly in `ExecMode::Exact` (`E2.17` refuses `Fast`). |
| `reap-collect --calib <FILE>` | *(required)* | UTF-8 `.txt` | Calibration text; BOS/EOS/PAD/template tokens are pre-filtered before chunking and the final partial chunk runs unpadded. |
| `reap-collect --output <FILE>` | *(required)* | `.json` path | Atomically writes `rustymetal.reap/1` JSON (`<= 1,048,576 B`, `E2.13`; aborts without writing on non-finite values, `E2.15`). |
| `reap-collect --ctx <N>` | `512` | `>= 1` | Maximum tokens per cacheless calibration forward pass. |
| `reap-collect --max-tokens <N>` | All valid | `>= 1` | Optional cap on compacted valid calibration tokens. |
| `reap-collect --token-weight <MODE>` | `none` | `none`, `post-norm` | Optional RMS normalization of expert norms by layer MoE output (`none` required on `inkling2_loop`, which uses pre-`ffn_norm` pass-norm). |
| `reap-collect --cpu` | Off (`Gpu`) | Flag | Runs the pure-Rust CPU reference stream (byte-identical `rustymetal.reap/1` JSON to `Gpu`). |
| `reap-slice --input <PATH>` | *(required)* | `.gguf` or HF dir | Source MoE GGUF file or HF Safetensors directory (`E2.4–E2.6` verify header & `criterion_meta` match). |
| `reap-slice --reap <FILE>` | *(required)* | `rustymetal.reap/1` | Calibration artifact from `reap-collect` (`<= 1 MiB`, `E2.1–E2.3`, `E2.14`). |
| `reap-slice --output <PATH>` | *(required)* | `.gguf` or new dir | Atomic output GGUF (`GgufWriter::write_tensor_slices`, preserving `general.alignment`) or new HF directory (`safetensors_stream`). Emits `W2.1` imatrix invalidation warning on `stderr`. |
| `reap-slice --keep-experts <N>` | *(required)* | `1..=E` | Routed experts kept per MoE block (`E2.7`). Group-routed models (`n_group > 1`) require `N % n_group == 0` (`E2.9`), keeping top `N / n_group` per contiguous group. |
| `reap-slice --criterion <CRIT>` | `reap-mean` | `reap-mean`, `reap-mass` | `reap-mean = wsum[e] / max(fire[e], 1)`; `reap-mass = wsum[e] / max(token_passes, 1)` (`E2.16` refuses non-finite scores; ties broken by ascending expert ID). |
| `reap-slice --top-k <K>` | Model `top_k` | `1..=max_k` | Optional override for `{arch}.expert_used_count` / `num_experts_per_tok` (`max_k = min(keep_experts, (keep_experts / n_group) * topk_group)` when `n_group > 1`, `E2.8`). |
| `reap-slice --allow-unnormalized-softmax` | Off | Flag | Slicing an unnormalized-softmax router (`norm_topk_prob == false` / `{arch}.expert_weights_norm == false`) inflates surviving expert weights after pruning, so `reap-slice` fails closed with `reap-slice: unnormalized softmax router ... would inflate surviving expert weights after pruning; pass --allow-unnormalized-softmax to override`. Passing this flag proceeds with a `stderr` `WARNING` (detection rules, incl. a mistral4 GGUF without `expert_weights_norm` failing closed: [FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §4.3). |

On NemoChonk (`nemochonk` / `nemotron_shortcut` GGUF and HF Safetensors), `reap-collect` calibrates the `L = block_count - nextn_predict_layers` trunk blocks (tapping latent expert down outputs) and skips inline MTP blocks; `reap-slice` slices only the trunk blocks, copies inline MTP blocks (`blk.{>= L}.*`, trailing `layers.*`, `mtp_layers.*`) verbatim, validates preserved MTP router/expert counts against `nemochonk.mtp.expert_count`, and records `nemochonk.mtp.expert_count` in the output metadata / `config.json` ([FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §§2–4).

### 8.4 `rustymetal prune width-ridge` CLI & `rustymetal::prune_ridge` API reference

Dense MLP intermediate-width pruning ([FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §5) ranks intermediate channels via **T0** host `f64` diagonal output-energy saliency, accumulates strip-triangular **T2** (`ExecMode::Exact`, `Prim::Matmul`) `f32 -> f64` Gram and pruned-residual RHS matrices across `B = 512` unpadded microbatches, solves scale-invariant Delta Ridge $(G_{SS} + \lambda_{\text{eff}} I)\,\Delta W_S^T = Z_S^T (Z_P W_{\text{old},P}^T)$ in-place via zero-`unsafe` **T0** `PackedTileCholesky` (`NB = 64`, `R_BLK = 32`), updates a rolling `BF16` hidden-state buffer `H_l` layer-by-layer through each newly pruned MLP, and streams atomic GGUF or HF Safetensors checkpoints (`BF16`/`F16`/`F32`, emitting `W2.1` on completion).

```sh
# 1. Inspect resolved 256-aligned target width without loading weights or writing files
rustymetal prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> \
  --prune-ratio 0.20 --dry-run

# 2. Prune dense MLP intermediate width by 20% with bounded Metal pool & peak-memory tracing
rustymetal prune width-ridge --input <gguf|hf-dir> --output <out> --calib <file.txt> \
  (--keep-d-ff N | --prune-ratio F) [--lambda0 0.05] [--token-weight none|post-norm] \
  [--low-mem] [--threads N] [--trace-peak-mem] [--dry-run] [--skip-preflight] [--cpu]
```

| Parameter | Default | Accepted Values | Guidance |
|---|---|---|---|
| `--input <PATH>` | *(required)* | `.gguf` or HF dir | Dense float (`BF16`/`F16`/`F32`) checkpoint with uniform dense MLP widths (`E3.2`, `E3.8`; refuses array `{arch}.feed_forward_length` outside `nemotron_h`, `E3.1`). Refuses Gemma 4 PLE / shared-KV (`width-ridge: Gemma 4 PLE / shared-KV models are not supported`), `deepseek41` (`width-ridge: DeepSeek-V4.1 models are not supported`), and `nemochonk` (`width-ridge: NemoChonk models are not supported`). Re-fits a `[d_model]` down-projection bias (`ffn_down.bias` / `down_proj.bias`) when pruned columns exist ([FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §5.3); saliency folds in the layer post-FFN norm gain (`post_ffn_norm.weight` on Gemma 4 / Muse). |
| `--output <PATH>` | *(required)* | `.gguf` or new dir | Atomic output GGUF (`ReplacingFile`, preserving `general.alignment`) or new HF directory (`safetensors_stream`); refuses input-as-output (SIGBUS guard). |
| `--calib <FILE>` | *(required)* | UTF-8 `.txt` | Calibration corpus; pre-filtered valid tokens must satisfy `2 * N_eff >= 5 * new_d_ff` (`N_eff >= 2.5 * |S|`, `E3.7`). |
| `--keep-d-ff <N>` | *(mutually excl.)* | Multiple of `256` in `256..=d_ff` | Explicit kept intermediate width (`E3.3` enforces `% 256 == 0`; `E3.4` enforces `256..=d_ff`; `E3.9` refuses combining with `--prune-ratio`). |
| `--prune-ratio <F>` | *(mutually excl.)* | `0 < F < 1` | Computes `new_d_ff = floor(d_ff * (1 - F) / 256) * 256` (`E3.5` refuses results `< 256`). |
| `--lambda0 <F>` | `0.05` | Finite `[0.01, 0.10]` | Scale-invariant relative ridge damping $\lambda_{\text{eff}} = \lambda_0 \cdot (\text{tr}(G_{SS}) / |S|)$ (`E3.6`, `E3.10`, `E3.12`). |
| `--token-weight <MODE>` | `none` | `none`, `post-norm` | `post-norm` scales each token by $1 / (\text{rms}(y_t) + 10^{-6})$ using `f32` MLP output $y_t$ before post-FFN norm. |
| `--low-mem` | Off | Flag | Caps idle Metal buffer pool at `256 MiB` and releases completed decoder layers progressively. |
| `--threads <N>` | Available CPUs | `usize >= 1` | Worker threads for T0 `PackedTileCholesky` factorization and multi-RHS solve (`0-ULP` identical across all `N >= 1`). |
| `--trace-peak-mem` | Off | Flag | Samples `MTLDevice::currentAllocatedSize` and `vm_statistics` via `PeakMemTracer` and prints summary on `stderr`. |
| `--dry-run` | Off | Flag | Validates headers and target width, prints `{"keep":new_d_ff,"dropped":d_ff-new_d_ff,"layers":n}`, and writes nothing. |
| `--skip-preflight` | Off | Flag | Continue past a preflight peak-memory refusal (`E3.14` strip-buffer allocation ceiling remains enforced). |
| `--cpu` | Off (`Gpu`) | Flag | Runs T2 forward/Gram on the pure-Rust CPU reference stream (`0-ULP` identical output to `Gpu`). |

```rust
use reference::ops::sqrt_f64;
use rustymetal::prune_ridge::{
    CholeskyError, NB, PackedTileCholesky, accumulate_delta_ridge_microbatch_f32_to_f64,
};

let mut gram = PackedTileCholesky::new_zeroed(n_s);
let mut rhs = vec![0.0_f64; d_model * n_s];
accumulate_delta_ridge_microbatch_f32_to_f64(
    &mut gram, &mut rhs, &z_s, &z_p, &w_old_p, b_tokens, d_model, n_p,
)?;
let _lambda_eff = gram.apply_relative_damping_t0(0.05)?;
gram.factorize_t0(8, sqrt_f64)?;
gram.solve_rhs_rows_in_place_t0(&mut rhs, d_model, 8)?; // rhs now holds Delta_W_S [d_model, n_s]
```

---

### 8.5 `rustymetal prune fold-gates`

Fits constant pre-output attention gates on Muse-Glimmer and MiniCPM5 GGUFs and
Qwen3.5 dense or MoE HF Safetensors. Each proposed fold is checked against
the original checkpoint using Exact calibration forwards. Gemma 4's
context-modulated PLE input gate is refused.

```sh
rustymetal prune fold-gates <model> --calib <file.txt> [--out <path>] \
  [--max-kl 0.02] [--max-layer-kl 0.005] [--max-layers N] [--dry-run] [--dequant-ok]
```

| Flag | Default | Behavior |
|---|---|---|
| `--calib FILE` | required | UTF-8 text. Each line is tokenized without adding special tokens, filtered and split into sequences of at most 128 tokens. A corpus with no usable tokens is refused. |
| `--out PATH` | required unless `--dry-run` | GGUF output file or new HF Safetensors directory, matching the input format. |
| `--max-kl F` | `0.02` | Maximum cumulative mean per-token KL in nats, with the original model as the reference. Must be finite and strictly positive. |
| `--max-layer-kl F` | `0.005` | Maximum increase in that mean over the last accepted trial. Must be finite and strictly positive. |
| `--max-layers N` | all candidates | Attempt at most N layers in order of increasing gate variance, with ties resolved by layer index. Zero skips trials. |
| `--dry-run` | off | Run the same trial selection and report without writing a checkpoint. |
| `--dequant-ok` | off | Allow a quantized output projection to become a float tensor when folded. |

Each attempted layer reports its variance, KL increase, cumulative KL and
acceptance or rollback. The CLI uses GPU on macOS and CPU elsewhere.
[Gate folding and KL contract](FP_CONTRACT_PRUNE.md#6-attention-gate-folding-and-exact-kl-ratchet).

## 9. Host diagnostics, model management & persistent configuration (`check`, `doctor`, `models`, `config`)

`rustymetal status` and `rustymetal bench` are [§9.4](#94-rustymetal-status) and [§9.5](#95-rustymetal-bench). `rustymetal daemon` (`up`, `down`), `launch` / `disconnect`, and `setup` are [§9.6](#96-rustymetal-daemon-up-down), [§9.7](#97-rustymetal-launch--rustymetal-disconnect), and [§9.8](#98-rustymetal-setup).

### 9.0 `rustymetal check`

Header-only, zero-`mmap`, context-free (`0 MTLDevice` / `0 CUcontext`) preflight diagnostic for local `.gguf` (single or split), HF Safetensors, and Sushi multi-shard packs. Reads zero Layers 2–6 config, environment, `models-config`, daemon, or `tune_profile.json` files.

```sh
rustymetal check <path> [--device auto|metal|sm_90|sm_100|sm_120] [-c|--ctx-size|--ctx N] [--kv-quant MODE] [--json] [-h|--help]
rustymetal check -m|--model <PATH> [options]
rustymetal help check
```

| Flag | Default | Guidance |
|---|---|---|
| `-m, --model <PATH>` (or positional `<path>`) | Required (unless `-h`/`--help`) | Local `.gguf`, `.safetensors`, or safetensors/Sushi directory (`--` permits a dash-leading positional path). |
| `--device <TARGET>` | `auto` | `auto` performs context-free metadata discovery (`Device::probe_props`). Explicit `metal`, `sm_90`, `sm_100`, or `sm_120` skips GPU probing, sets unavailable host/VRAM fields to `null`, `fit: "unknown"`, and emits `W_TARGET_UNVERIFIED` (`SUBOPTIMAL_FALLBACK`, exit `0`). |
| `-c, --ctx-size <N>` (alias `--ctx <N>`) | `32768` | Context tokens for single-slot KV sizing (integer `usize >= 2`; never silently clamped). |
| `--kv-quant <MODE>` | `none` | Shared canonical KV vocabulary: `auto`, `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, `tq-k3v2`. Refuses `q8_0` with exit `2` (`use q8 for KV cache quantisation`). |
| `--json` | Off | Emit one RFC 8259 schema-v1 JSON object + LF on `stdout` with empty `stderr` (for both exit `0` and exit `1`). |
| `-h, --help` | Off | Print help text on `stdout` and exit `0` with zero filesystem or device I/O. |

- **Exit codes:** `0` (`AUTO_TUNED` or `SUBOPTIMAL_FALLBACK`), `1` (`BLOCKED`), `2` (usage error: 1 LF-terminated line on `stderr`, empty `stdout` even with `--json`).
- **Stable diagnostic codes:**
  - `AUTO_TUNED`: `AUTO_SM90_WGMMA`, `AUTO_SM100_TCGEN05`, `AUTO_SM120_MMA_SYNC`, `AUTO_METAL_M5_TENSOR`, `AUTO_METAL_SIMDGROUP`, `AUTO_CUDA_PORTABLE`.
  - `SUBOPTIMAL_FALLBACK`: `E_FP4_EMULATED_ON_SM90`, `E_FP8_EMULATED_ON_METAL`, `E_UNQUANT_HEADROOM_AVAILABLE`, `W_TARGET_UNVERIFIED`, `W_KV_ESTIMATE_UNAVAILABLE`, `E_DRAFTER_VRAM_SQUEEZE` (WDDM companion alongside `E_VRAM_WDDM_SPILL`).
  - `BLOCKED`: `E_MODEL_HEADER`, `E_DEVICE_UNAVAILABLE`, `E_KV_UNSUPPORTED`, `E_VRAM_WDDM_SPILL`, `E_CUDA_PTX_FLOOR`, `E_UNSUPPORTED_ARCH`, `E_MISSING_SCALE_TENSOR`, `E_DRAFTER_VRAM_SQUEEZE` (CUDA Linux / Metal UMA when inline MTP causes VRAM overflow).
- **JSON v1 schema (`--json`):** Fixed key order `schema_version` (`1`), `status`, `path`, `format` (`"gguf"|"safetensors"|null`), `arch` (`string|null`), `device` (`requested`, `resolved`, `source`, `driver_version`, `ptx_version`), `ctx_tokens`, `kv_quant` (`requested`, `resolved`), `memory` (`weight_bytes`, `kv_bytes`, `scratch_bytes`, `total_bytes`, `usable_bytes`, `fit`, `mtp_weight_bytes`), `diagnostics` (`[{severity, code, message, recommendation}]`, sorted `BLOCKED > SUBOPTIMAL_FALLBACK > AUTO_TUNED`, then `code`, `message`). Host-only PLE/Engram shards (`ngram-*`, `engram*`) are excluded from GPU `weight_bytes`; `mtp_weight_bytes` reports the inline MTP subset of `weight_bytes` (`0` when absent).
- **VRAM reserves & fail-open load hook:** `scratch_bytes` is fixed at `512 MiB`; detected Windows WDDM usable VRAM subtracts `(total * 14 / 100).clamp(1536 MiB, 4096 MiB)`, Linux CUDA subtracts `(total * 5 / 100).clamp(512 MiB, 2048 MiB)`, and macOS Metal uses the effective wired limit (`iogpu.wired_limit_mb` when positive, else `recommendedMaxWorkingSetSize`). `generate`, standalone `serve`, and router `load_model` also invoke a re-entry-guarded, fail-open single-line `stderr` hook (`check[<severity>]: <code>: <message> | fix: <recommendation>`) on typed load refusals and confirmed MLA TQ4/TqK8V4 runtime downgrades (`W_KV_MLA_BYPASS`) without altering the underlying error or HTTP response.
- **Scope limits:** Does not accept `--draft-head`, `--draft-model`, or `--no-mtp`; does not run NVRTC/PTX compilation or runtime autotuning.

### 9.1 `rustymetal doctor`

Zero-network host and local-model health check. Reads Apple Silicon hardware & Metal limits via `preflight::probe()`, Darwin swap usage & process physical footprint via `metal::host::{swap_usage, self_vm_footprint}`, and scans local GGUF / HF Safetensors checkpoints header-only (`Gguf::open_header_only`, zero weight page faults).

```sh
rustymetal doctor [--json] [--models-dir <DIR>]
```

| Flag | Default | Guidance |
|---|---|---|
| `--json` | Off | Emit structured JSON (`version`, `git_sha`, `host`, `models_dir`, `models`, `recommended_catalog_ids`). |
| `--models-dir <DIR>` | Config / `RUSTYMETAL_MODELS_DIR` / `$HOME/models` | Override the directory scanned for local `.gguf` and Safetensors checkpoints. |

- **Fit tiers:** Each discovered model is classified against the host's effective Metal wired ceiling (`iogpu.wired_limit_mb` when `> 0`, else `recommendedMaxWorkingSetSize`): `Fits` (`<= 80%`), `Tight` (`<= 100%`), `SSD Offload` (GGUF `> 100%` and `<= 2× RAM`), or `Too Large`.
- **Wired-limit guidance:** When the effective wired ceiling is below `floor(RAM × 7/8)`, prints the exact `sudo sysctl iogpu.wired_limit_mb=<N>` command.
- **Fallback behavior:** If the host swap or footprint probe returns `None`, emits `doctor: note: host swap/footprint probe unavailable; continuing` on `stderr` and exits `0`.

### 9.2 `rustymetal models`

Local model inventory, curated catalog presets, and zero-crate hardened HTTPS downloads.

```sh
rustymetal models list [--catalog] [--models-dir <DIR>] [--json]
rustymetal models pull <id-or-url> [--dest <DIR>] [--sha256 <HEX>] [--dry-run] [--yes] [--json]
rustymetal models use <model> [--models-dir <DIR>] [--json]
rustymetal models info <model> [--models-dir <DIR>] [--json]
rustymetal models rm <model> [--models-dir <DIR>] [--yes] [--json]
```

| Subcommand & Flags | Behavior & Safety Guarantees |
|---|---|
| `list [--catalog] [--models-dir <DIR>] [--json]` | Without `--catalog`: lists local `.gguf` (primary shard only, skipping `.part`) and HF Safetensors models header-only, marking `default_model` with `*`. With `--catalog`: lists curated Apple Silicon presets (`8-18` through `96-128+ GB`) and installation status. |
| `pull <id-or-url> [--dest <DIR>] [--sha256 <HEX>] [--dry-run] [--yes] [--json]` | Downloads via absolute `/usr/bin/curl` on Unix (or `<System32>\curl.exe` resolved via `GetSystemDirectoryW` on Windows) with `-q` as arg 1, `--proto =https --proto-redir =https --tlsv1.2 --no-netrc --fail --silent --show-error --connect-timeout 15 --max-redirs 0` (never `--location` or `--location-trusted`). Resolves `<= 5` redirects manually in Rust, checking every hop host (no `@`, `\`, or IP literals) against `{huggingface.co, hf.co, cdn-lfs.huggingface.co, cdn-lfs-us-1.huggingface.co, cdn-lfs-eu-1.huggingface.co, cas-bridge.xethub.hf.co}`. `HF_TOKEN` is validated against control/quote chars, stripped from child env, and sent via `--config -` stdin **only** to `huggingface.co` / `hf.co`. Writes to `<file>.part` guarded by `symlink_metadata` + `O_NOFOLLOW`, then hashes that already-open descriptor with `Sha256::update_reader` (1 MiB chunks; the path is not reopened), unlinks `.part` on SHA-256 mismatch (exit `1`), and commits via `sync_all()` + atomic `rename`. `--dry-run` validates allowlist, token, and paths with zero network I/O (`--dry-run --json` surfaces `curl_bin`, `curl_available`, and `curl_error` when system curl is unavailable). Safety refusals exit `2`. |
| `use <model> [--models-dir <DIR>] [--json]` | Resolves a local model by path, filename, stem, or catalog ID and atomically saves `default_model` in `config.json`. |
| `info <model> [--models-dir <DIR>] [--json]` | Prints header-only metadata (`format`, `arch`, `quant`, `size`, `shards`, `context`, `fit`) for a local model, or catalog preset metadata if not installed. |
| `rm <model> [--models-dir <DIR>] [--yes] [--json]` | Refuses symlinks and any directory that is not an HF Safetensors checkpoint (`config.json` plus `model.safetensors` or `model.safetensors.index.json`) with `models rm: REFUSED: unsafe path or symlink at '<path>'` (exit `2`). Requires `--yes` on non-TTY (exit `2`) or `[y/N]` on a TTY. Removes a `.gguf`, plus split siblings of a `-00001-of-NNNNN` primary only when the shard count is in `2..=1024` (a larger or unparsable count removes only the named file), or that Safetensors directory. `use` / `info` resolve a directory only when it is such a checkpoint. |

### 9.3 `rustymetal config`

Manages persistent CLI settings at `$XDG_CONFIG_HOME/rustymetal/config.json` (fallback `$HOME/.config/rustymetal/config.json`, or `%LOCALAPPDATA%\rustymetal\config\config.json` on Windows; Windows fails closed on writes if no absolute per-user root is set and treats config as absent on read-only loads) using strict `schema_version: 1`.

```sh
rustymetal config [show [--json] | path | get <key> | set <key> <value> | unset <key>]
```

- **Precedence:** `CLI flags > RUSTYMETAL_* env > config.json > defaults` (`host = 127.0.0.1`, `port = 8080`, `models_dir = $HOME/models`). An explicit CLI `--port` skips parsing `RUSTYMETAL_PORT`.
- **Allowed keys:** `schema_version` (`1`), `host`, `port` (`1..=65535`), `models_dir`, `default_model`, `api_key`. Unknown keys are rejected fail-closed (`config: unknown key "<k>" in <path>`, exit `1`).
- **Security:** Directories are created `0700`, writes go through `.config.json.tmp.<pid>` with `0600` + `create_new` + `sync_all()` + atomic `rename`, and `api_key` is always masked (`***`) in text and `--json` output.

### 9.4 `rustymetal status`

Zero-crate loopback status & `--watch` dashboard for a running `rustymetal serve` instance. Polls `GET /health`, `/props`, `/slots`, and `/metrics` over `std::net::TcpStream` (sending `Authorization: Bearer <api_key>` whenever `api_key` is configured via CLI, `RUSTYMETAL_API_KEY`, or `config.json`).

```sh
rustymetal status [--host <HOST>] [--port <PORT>] [--api-key <KEY>] [--pid <PID>] [--watch] [--interval-ms <MS>] [--json]
```

| Flag | Default | Guidance |
|---|---|---|
| `--host <HOST>`, `--port <PORT>` | Config / env / `127.0.0.1:8080` | Target server endpoint. |
| `--api-key <KEY>` | Config / `RUSTYMETAL_API_KEY` | Optional Bearer token sent to authenticated servers. |
| `--pid <PID>` | Managed `serve.pid` (if present) | Optional PID for Darwin `phys_footprint` inspection (`proc_pid_rusage`). |
| `--watch`, `--interval-ms <MS>` | Off, `1000` (min `50`) | Continuously poll until `SIGINT`/`SIGTERM` (`install_interrupt_handler()`). |
| `--json` | Off | Emit structured JSON snapshot(s) on stdout. |

- **`/metrics` `501` handling:** If `serve` was started without `--metrics`, exits `0` cleanly with `"metrics_enabled":false` (`--json`) or `metrics: disabled (start serve with --metrics)` (terminal).
- **`EPERM` footprint fallback:** If Darwin refuses `proc_pid_rusage` for `--pid`, emits `status: note: process footprint unavailable for pid <PID> (EPERM)` on `stderr` and continues.
- **Terminal hygiene:** Honors `NO_COLOR` and non-TTY (zero ANSI escape codes).

### 9.5 `rustymetal bench`

Consumer ScoreCard (`PublicScoreCard` + `FeelTier`), Apple Silicon throughput telemetry, deterministic `ExecMode::Exact` `eval-v1` correctness gates, and opt-in zero-PII `rustymetal-lb-v1` leaderboard sharing ([FP_CONTRACT_EVAL.md](FP_CONTRACT_EVAL.md)).

```sh
rustymetal bench <model> [--ctx <N>] [--pp <N>] [--steps <N>] [--exact|--t2] [--allow-slow-exact] [--cpu] \
  [--no-tune-profile|--no-autotune] [--autotune] [--recalibrate] \
  [--attn exact|flash|auto] [--kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2] \
  [--kv-sparse-top-k N] [--kv-sparse-delta off|diag|phase-smooth] [--[no-]kv-tq4-protect-boundaries] [--kv-dtype default|bf16|f16|f32] \
  [--offload auto|none|engram|moe|layer] [--models-dir <DIR>] \
  [--eval] [--share [--dry-run] [--yes]] [--json | --markdown]
```

| Flag | Default | Guidance |
|---|---|---|
| `<model>` / `-m`, `--model` | Config `default_model` | Local path, filename, stem, or catalog slug. |
| `--models-dir <DIR>` | Config / `RUSTYMETAL_MODELS_DIR` / `$HOME/models` | Override the local models directory searched when resolving `<model>` by name or slug. |
| `--ctx`, `--ctx-size <N>` | `8192` | Context length; pass `32768` to run 32K long-context decode (`Full` ScoreCard stamina mode; otherwise `Quick` mode with `Long-Project Stamina: N/A (quick mode — run with --ctx 32768)`). |
| `--pp <N>`, `--steps <N>` | `512`, `64` | Prefill prompt token count and sequential decode steps. |
| `--exact`, `--t2`, `--cpu` | Off (`Fast` timing) | Run timing phase in `ExecMode::Exact` (`--cpu` implies `--exact`). Recorded in `engine.exec_mode`. Prompt lengths `> 4096` (including the 32K decode prefill when `--ctx >= 32768`) exit `2` unless `--allow-slow-exact` is also passed. |
| `--allow-slow-exact` | Off | Override the `> 4096` prompt-length fail-fast guard under `--exact`/`--t2`/`--cpu`. |
| `--no-tune-profile`, `--no-autotune` | Off | Ignore cached unified checkpoint profiles and legacy `tune_profile.json` with zero disk I/O and use static T1 dispatch thresholds for timing (otherwise applied in Fast mode via `T1ThresholdsGuard`; bypassed on `--exact`/`--t2`/`--cpu` and always reset before `--eval`). |
| `--autotune`, `--recalibrate` | Off | `--autotune` calibrates and caches a Fast GPU checkpoint profile on cache miss; `--recalibrate` forces a fresh calibration and atomic overwrite (both silently bypassed with zero disk I/O under `--exact`/`--t2`/`--cpu`/`--no-tune-profile`/`--no-autotune`; explicit CLI flags always win). |
| `--attn exact\|flash\|auto`, `--kv-quant auto\|none\|q8\|q4\|tq4\|tq-k8v4\|tq-k4v2\|tq-k3v2`, `--kv-sparse-top-k N`, `--kv-sparse-delta off\|diag\|phase-smooth`, `--[no-]kv-tq4-protect-boundaries`, `--kv-dtype default\|bf16\|f16\|f32` | `auto`, `none`, off, `off`, on, `default` | Timing-phase attention kernel (`auto` resolves to `flash` in Fast when supported, `exact` in `--exact`/`--t2`/`--cpu`), KV quantisation, opt-in Fast sparse KV budget + summary logit correction mode (requires `--kv-sparse-top-k`, appends `+sparse(k=N)` to the local KV label, and refuses `--share`), and KV store dtype (eval phase always resets to `ExecMode::Exact` + `AttnImpl::Exact` + `MatmulImpl::Exact` + fresh unquantized cache). |
| `--offload auto\|none\|engram\|moe\|layer` | `auto` | Local NVMe SSD offload mode (also accepts `--mem-budget` / `--mem-budget-mib`, `--moe-cache-mib`, `--pin-moe-layers`, `--ple`, `--engram`; validated upfront against `--cpu` via `offload::cli::validate_cli_combinations`, local-only and never sent to `rustymetal-lb-v1`). |
| `--eval` | Off | Run all 4 `eval-v1` gates (`code`, `math`, `niah`, `tool_call`) strictly in `ExecMode::Exact` + `AttnImpl::Exact` + `MatmulImpl::Exact`, sequential (`batch=1, tq=1, mtp=0`), neutral greedy sampling (`temperature=0, seed=0, enable_thinking=false`, `strftime_now` pinned to `2026-01-01T00:00:00Z`). Fails closed if `niah` exceeds `--ctx`. |
| `--share` | Off (zero network I/O) | Requires `--eval`. Runs client zero-PII self-check (`bench: refused to share: PII rule "<r>" matched field "<f>"`, exit `1`), prompts TTY `[y/N]` (non-TTY without `--yes` exits `2`: `bench: --share requires interactive confirmation or explicit --yes`), and submits canonical `rustymetal-lb-v1` JSON to `https://rustymetal.org/api/v1/leaderboard` via hardened system curl (`/usr/bin/curl` on Unix, `<System32>\curl.exe` on Windows). |
| `--dry-run`, `--yes` | Off | `--dry-run` prints canonical `rustymetal-lb-v1` wire JSON with zero network I/O; `--yes` confirms `--share` non-interactively. |
| `--json`, `--markdown` | Terminal ScoreCard-first | `--json` emits a sibling `"scorecard"` (`"scorecard_version":"scorecard-v1"`) alongside local telemetry (never included in `rustymetal-lb-v1` or `payload_sha256`). `--markdown` prints the ScoreCard table first, then raw telemetry. |

The share transport allows up to 30 seconds total and a 64 KiB response. It emits
diagnostics for DNS, connection, proxy, TLS, timeout, and HTTP failures. A failed
transfer or non-2xx response exits with status 1 after local results have been
printed. Use `--share --dry-run` to inspect the payload locally.

**ScoreCard (`scorecard-v1`, `crates/rustymetal/src/bin/cli/scorecard.rs`).** Local presentation only. The weight class is `file_bytes / 1e9` (decimal gigabytes, not `active_bytes`): `Everyday` at `<= 6.2`, `Pro` at `<= 25.0`, `Ultra` above that. Reference anchors `(prefill tok/s, decode tok/s)` are Everyday `(450, 45)`, Pro `(250, 22)`, and Ultra `(140, 12)`. With `r = max(pp / ref_pp, 1e-6)` and `w = max(tg / ref_tg, 1e-6)`, quick mode (context under `32768`, or no positive finite 32K decode) scores `round(1000 * exp(0.375 * ln(r) + 0.625 * ln(w)))`. Full mode (`--ctx >= 32768` and `decode_long_tps` finite and `> 0`) uses `s = max(decode_long_tps / (ref_tg * 0.85), 1e-6)` and `round(1000 * exp(0.30 * ln(r) + 0.50 * ln(w) + 0.20 * ln(s)))`, and reports stamina `100 * decode_long_tps / tg`. Feel uses `turn_sec = 2000/pp + 250/tg` and `write_words_per_s = tg * 0.75`: Instant when `turn_sec < 2.5` and write `>= 90`, Snappy when `turn_sec <= 6` and write `>= 35`, Conversational when `turn_sec <= 15` and write `>= 15`, otherwise Heavy. Non-finite or non-positive prefill or decode fails with `bench: cannot compute scorecard: non-positive or non-finite throughput`. Contract: [FP_CONTRACT_EVAL.md](FP_CONTRACT_EVAL.md).

### 9.6 `rustymetal daemon` (`up`, `down`)

Managed background `rustymetal serve` lifecycle with `0700` state directory (`$XDG_STATE_HOME/rustymetal`, fallback `$HOME/.local/state/rustymetal`, or `%LOCALAPPDATA%\rustymetal\state` on Windows; fails closed on Windows if no absolute per-user root is available), `0600` state/log files (`serve.pid`, `serve.json`, `serve.log`), env-only `RUSTYMETAL_API_KEY` delivery, loopback-by-default bind policy, and PID-reuse verification (`start_abstime` + `proc_name == "rustymetal"` on Unix or case-insensitive `"rustymetal.exe"` on Windows).

```sh
rustymetal daemon start [<model>] [--host <HOST>] [-p|--port <PORT>] [--alias <NAME>] [--ctx-size <N>] [--slots <N|auto>] [--api-key <KEY>] [--allow-unauthenticated-bind] [--models-dir <DIR>] [--dry-run] [--json] [-- <serve-args...>]
rustymetal daemon stop [--timeout-ms <MS>] [--json]
rustymetal daemon status [--json]
rustymetal daemon restart [<model>] [start-options...]
rustymetal daemon logs [-n|--lines <N>]
rustymetal up [<model>] [start-options...]    # alias for `daemon start`
rustymetal down [--timeout-ms <MS>] [--json]  # alias for `daemon stop`
```

- **Secret hygiene (`RUSTYMETAL_API_KEY`):** `daemon` resolves the key as CLI `--api-key`, then `RUSTYMETAL_API_KEY`, then `config.json` (empty env is ignored). The child `serve` receives it only as `RUSTYMETAL_API_KEY`; when no key is set, that variable is removed from the child. It is never placed on argv, never written to `serve.json` (which records only `api_key_set: bool`), and never written to `serve.log`. `rustymetal serve` itself uses `--api-key` when present, otherwise a non-empty `RUSTYMETAL_API_KEY`, and does not read `config.json`. With `--models-config`, precedence is CLI `--api-key` > non-empty file `api_key` (empty `""` or `null` is ignored) > non-empty `RUSTYMETAL_API_KEY`.
- **Passthrough refusals.** For `daemon start`, `up`, and `daemon restart`, put the model and managed options before `--`. Use one positional model or `-m PATH` / `--model PATH`, and use `--host HOST`, `-p PORT` / `--port PORT`, `--alias NAME`, `-c N` / `--ctx-size N`, and `-np N` / `--slots N` / `--parallel N`. Options that take values before `--` accept both `FLAG VALUE` and `FLAG=VALUE`. Pass additional serving options after `--`, for example `-- --attn flash --kv-quant=q8`. The following flags after `--` cause exit status `2` before the daemon spawns or signals a process. The check applies to both `FLAG VALUE` and `FLAG=VALUE`.
  - `--host`, `-p`, `--port`, `--alias`, `--ctx-size`, `-c`, `--slots`, `-np`, `--parallel`, `-m`, and `--model` print `daemon: REFUSED: pass '<arg>' before '--' so bind policy and state stay enforced`. For parallelism, use `--slots`, `--parallel`, or `-np` before `--`.
  - `--api-key` prints `daemon: REFUSED: do not pass --api-key after '--' (kept off argv)`.
  - `--models-config` prints `daemon: REFUSED: --models-config is not supported in single-model daemon mode`. Run `rustymetal serve --models-config FILE` directly for multi-model serving.
  - `--video-frames` prints `unknown flag --video-frames` before config loading or state-directory creation (for local video-frame embeddings, use `rustymetal embed --video-frames PATH`).
  - `--loop-guard`, `--loop-guard-close-ratio`, `--effort-elasticity`, and `--effort-default` are validated before spawning or stopping a running daemon against dependency rules, close-ratio bounds (`[0.50, 0.95]`), `--embeddings` / `--embedding`, and bidirectional encoder model headers (exit `2`).
  - Offload and MTP passthrough flags (`--offload`, `--offload-embed`, `--mem-budget` / `--mem-budget-mib`, `--moe-cache-mib`, `--pin-moe-layers`, `--ple` / `--shard`, `--engram`, `--mtp` / `--no-mtp`, `--mtp-p-min`) are validated before spawning or stopping a running daemon against flag syntax and mutual exclusions (`--offload-embed` vs `--cpu`/`--no-mmap`/`--offload none`/`--fuse-adapter`, streaming `--offload` vs `--cpu`/`--no-mmap`, `--mem-budget*` vs `--memory-budget`, and `--mtp-p-min` vs `--no-mtp`/`--mtp 0`, exit `2`).
- **Loopback bind guard:** Managed `serve` always starts with `--metrics`. Defaults are `127.0.0.1` and port `8080` (`-p` / `--port` must be `> 0`; `-c` / `--ctx-size` must be `>= 2`). A non-loopback host without an API key is refused with exit `2` (`daemon: REFUSED: non-loopback bind '<HOST>' without api_key (pass --allow-unauthenticated-bind to override)`). Loopback is `localhost` (any case), `::1`, or any address `IpAddr::is_loopback` accepts, including `127.0.0.0/8`.
- **Restart validates before stop:** `daemon restart` resolves the model, bind policy, and `--` passthrough before it signals the running process. `--dry-run` prints that plan (`daemon start (dry-run): http://<host>:<port> model=<path> api_key_set=<bool> args=<argv>`, or JSON `dry_run`, `host`, `port`, `model`, `api_key_set`, `state_dir`, `args`) and does not stop or spawn. A usage error or bind/passthrough refusal exits `2`. Without `--dry-run`, a missing model exits `1` with `no model specified (pass <model> or run rustymetal models use)` or `model '<id>' not found in <dir>`. Those exits leave the live process and `serve.pid` / `serve.json` untouched. `--dry-run` keeps an unresolved name as the model string and also does not stop. A path that exists on disk is accepted even when it is not in the models directory. A real restart can resolve a GGUF by its metadata name and validates forced host-embedding eligibility before stop. Dry-run validates passthrough syntax without reading model headers or weights. A plan that passes stops with the default timeout of `5000` ms (`restart` has no `--timeout-ms`) and then starts. `start` while a verified daemon is already running exits `1` (`already running (pid <PID> on <HOST>:<PORT>)`). If the new pid cannot be recorded (`pid_rusage` failure, or the `serve.json` / `serve.pid` write), the child is killed and the command exits `1`.
- **PID-reuse safety:** `start`, `status`, `stop`, and `restart` require `pid > 1`, a non-zero saved `start_abstime`, `metal::host::pid_rusage(pid).start_abstime == saved`, and `host::proc_name_matches(proc_name, "rustymetal")` (`"rustymetal"` on Unix or case-insensitive `"rustymetal.exe"` on Windows). A mismatch clears `serve.pid` and `serve.json` and prints `daemon: note: stale serve.pid (<PID>) start_abstime mismatch; cleared state` on stderr. No signal is sent unless `metal::host::signal_term_verified` confirms that identity. `EPERM` from `pid_rusage` does not clear state and does not signal (`daemon: cannot verify pid <PID> (EPERM); not signaling`, exit `1`). `stop` `--timeout-ms` defaults to `5000` and must be `>= 50`; a timeout exits `1` with `daemon: timed out waiting for pid <PID> to exit`. `logs` prints the last `-n` / `--lines` lines of `serve.log` (default `50`, must be `> 0`). `up` is `daemon start` and `down` is `daemon stop`, both as top-level commands and as `daemon` subcommands. Short flags on start: `-m` / `--model`, `-p` / `--port`, `-c` / `--ctx-size`, `-np` / `--slots`.

### 9.7 `rustymetal launch` & `rustymetal disconnect`

Connect coding agents to a local `rustymetal serve` instance with reversible, hash-verified config patching and proxy-loopback hygiene.

```sh
rustymetal launch list [--json]
rustymetal launch <claude|aider|opencode|cline|open-webui|editor> [--host <HOST>] [-p|--port <PORT>] [--model <ALIAS>] [--api-key <KEY>] [--config-dir <DIR>] [--dry-run] [--json] [-- <tool-args...>]
rustymetal disconnect [<tool> | --all] [--force] [--json]
```

Defaults are host `127.0.0.1` and port `8080` (`-p` must be `> 0`; an explicit `-p` / `--port` skips parsing `RUSTYMETAL_PORT`). Value-taking flags (`--host`, `-p`/`--port`, `-m`/`--model`, `--api-key`, `--config-dir`) accept both `FLAG VALUE` and `FLAG=VALUE`, while `=VALUE` is rejected on boolean/special flags (`-h`/`--help`, `--`, `--dry-run`, `--json`). The model alias is `-m` / `--model`, else config `default_model`, else `rustymetal`. The API key is CLI `--api-key`, then `RUSTYMETAL_API_KEY`, then `config.json`. When none is set, env and config patches use the placeholder token `rustymetal`. `--dry-run` masks a real key as `***`.

| Tool | Mode | Behavior |
|---|---|---|
| `list` | Read-only | Lists all supported adapters, default config directories, and active backup state with zero writes. |
| `claude` | Env | Runs `claude`. Sets `ANTHROPIC_BASE_URL=http://<host>:<port>` (no `/v1`; a bare IPv6 host is bracketed), `ANTHROPIC_AUTH_TOKEN` (resolved key or `rustymetal`), `ANTHROPIC_API_KEY=""`, `ANTHROPIC_MODEL`, plus case-insensitive unioned `NO_PROXY` and `no_proxy` that always include `127.0.0.1`, `localhost`, and `::1`. Extra args after `--` are the process args. |
| `aider` | Env | Runs `aider` with `--model openai/<alias>` before any extra args. Sets `OPENAI_API_BASE=http://<host>:<port>/v1`, `OPENAI_API_KEY` (resolved key or `rustymetal`), and the same `NO_PROXY` / `no_proxy` union. |
| `opencode` | Config | `$XDG_CONFIG_HOME/opencode` or `$HOME/.config/opencode`, file `opencode.json`. Sets `provider.rustymetal` (`name` `RustyMetal`, `options.baseURL` with `/v1`, `options.apiKey`) plus a model entry, and `model` to `rustymetal/<alias>`. |
| `cline` | Config | `$XDG_CONFIG_HOME/cline` or `$HOME/.cline`, file `settings.json`. Sets `apiProvider` `openai`, `openAiBaseUrl` (with `/v1`), `openAiApiKey`, and `openAiModelId`. |
| `open-webui` | Config | `$XDG_CONFIG_HOME/open-webui` or `$HOME/.open-webui`, file `config.json`. Sets `openai_api_base_urls`, `openai_api_keys`, and `default_models`. |
| `editor` | Config | `$XDG_CONFIG_HOME/continue` or `$HOME/.continue`, file `config.json`. Upserts the `models[]` entry whose `title` is `RustyMetal` (`provider` `openai`, `apiBase` with `/v1`, `apiKey`, `model`). |

- **Windows config roots:** On Windows, implicit config directories require a non-empty absolute root (`XDG_CONFIG_HOME`, else `HOME`, else `USERPROFILE`) and never fall back to the current working directory. When no absolute root is set, `launch list --json` emits `"config_dir": null` (`"config_dir_exists": false`) and `launch <tool>` (both live and `--dry-run`) exits `1` (`launch <tool>: cannot determine config directory (set XDG_CONFIG_HOME, HOME, or USERPROFILE to an absolute path, or pass --config-dir <DIR>)`). Explicit `--config-dir <DIR>` overrides remain accepted and are anchored to an absolute `target_path` in `manifest.json` on Windows so `disconnect` restores from any working directory.
- **Config patch:** A missing config directory fails closed (`launch <tool>: config dir <dir> not found; pass --dry-run to preview`, exit `1`). `--dry-run` prints the patched JSON and writes nothing. A symlink target is refused. Backups live in `0700` `<state>/backups/` as `0600` `<tool>.orig.json` and `manifest.json` (`schema_version` `1`; fields `tool`, `target_path`, `backup_file`, `orig_sha256`, `patched_sha256`, `existed`, `mode`). An existing `.orig.json` is not overwritten while that tool is still in the manifest. A second launch whose path differs exits `1` (`launch <tool>: active backup exists for '<path>' (run rustymetal disconnect <tool> first)`). `manifest.json` is saved before the live config file is replaced, so a failed replace still has the backup. `disconnect` then sees a hash mismatch and refuses until `--force`.
- **Hash-verified atomic `disconnect`:** Verifies `sha256(current) == patched_sha256` before restoring. External edits, or a file that was never replaced, are refused with exit `1` (`disconnect: REFUSED: '<PATH>' modified since launch (pass --force to overwrite)`). A backup whose bytes do not match `orig_sha256` is refused (`disconnect: backup '<path>' integrity mismatch`). Symlink targets and symlink backups are refused. Restore writes `.restore.tmp.<pid>` with the original mode, `sync_all()`, and `rename`, or deletes the file when `existed == false`. `--all` together with a tool name is a usage error (exit `2`). No matching manifest entry prints `disconnect: no active backup for '<tool>'`.

### 9.8 `rustymetal setup`

Interactive Apple Silicon RAM-tier wizard mapping `preflight::probe()` unified memory to curated `catalog.rs` presets (zero network I/O).

```sh
rustymetal setup [--models-dir <DIR>] [-m|--model <ID>] [--host <HOST>] [-p|--port <PORT>] [--dry-run] [-y|--yes] [--json]
```

RAM tier is `preflight::probe().physical_memory >> 30` (missing memory is `0`): `0..=18` is `8-18 GB`, `19..=28` is `24 GB`, `29..=40` is `32-36 GB`, `41..=56` is `48 GB`, `57..=80` is `64 GB`, and anything larger is `96-128+ GB`. Recommendations are the catalog entries with `ram_tier_gb <= ram_gb`, largest tier then largest file first, at most four. If none fit, the first two catalog entries are used. The default selection is the first recommendation. `--model` must be a catalog id or filename (`setup: unknown catalog preset '<id>' (run rustymetal models list --catalog)`). Wired-limit text is the same guidance `doctor` prints. Next steps are `models pull` when the selection is not already in `models_dir`, then `daemon start`, `launch claude --model <id>`, and `status`.

- `--dry-run` prints the detected RAM tier, wired-memory guidance, recommended presets, and next steps with zero writes and zero stdin blocking.
- Non-TTY invocations without `--yes` or `--dry-run` exit `2` cleanly without hanging (`setup: non-interactive stdin requires --yes or --dry-run`).
- On a TTY, the first prompt is `Choose preset [1-N] (Enter for <id>)`. Enter keeps the default. A number in range picks that recommendation. Any other catalog id or filename is accepted. Anything else exits `1` (`setup: invalid selection "<text>"`). The second prompt is `Write defaults ...? [Y/n]`. `y`, `yes`, or an empty line applies. Any other answer prints `setup: cancelled (no changes written)`.
- `--yes` (`-y`) skips both prompts. It creates `models_dir` when it is absent and atomically saves `host`, `port`, `models_dir`, and `default_model` in `config.json` (`0700` / `0600`). A symlink or non-directory is refused (`setup: refusing non-directory or symlink models_dir <path>`).

### 9.9 `rustymetal tune`

```sh
rustymetal tune --model ./model.gguf --dry-run
rustymetal tune --model ./model.gguf
rustymetal tune --model ./model.gguf --recalibrate
rustymetal tune --model ./model.gguf --out ~/.cache/rustymetal/tune_profile.json
```

By default, `rustymetal tune` calibrates or inspects a per-checkpoint Fast GPU profile cached under `$XDG_CACHE_HOME/rustymetal/profiles/<fingerprint>.json` (fallback `$HOME/.cache/rustymetal/profiles/<fingerprint>.json`, or `%LOCALAPPDATA%\rustymetal\cache\profiles\<fingerprint>.json` on Windows, `schema_version: 1`), checking the cache before loading weights. Passing any legacy hill-climber option (`--out`, `--ledger`, `--steps`, `--long-ctx`, `--triplets`, `--seed`, `--ctx`, `--ctx-size`, or `--profile`) selects the legacy A–B–A coordinate hill-climber writing schema-v2 `tune_profile.json` and `ledger.jsonl`. See [checkpoint calibration and legacy tuning rules](SERVE_TUNING.md#generating-a-tune-profile).

| Option | Default | Behavior |
|---|---|---|
| `-m`, `--model PATH_OR_NAME` | configured `default_model` | Resolve a local model path, name, or catalog slug. A positional model argument is also accepted. |
| `--models-dir DIR` | resolved config | Override the local models directory. |
| `--recalibrate` | off | Refresh the per-checkpoint profile even when the cache has a valid entry. Refused with exit `2` if combined with `--exact`/`--t2`/`--cpu`, any legacy hill-climber option (`tune: --recalibrate cannot be combined with legacy hill-climber options`), or `--no-tune-profile` / `--no-autotune` (`tune: --recalibrate cannot be combined with --no-tune-profile/--no-autotune`), checked in that precedence order (including alongside `--dry-run`). |
| `--allow-battery` | off | Permit reported battery power. Thermal and power changes still invalidate legacy A–B–A measurements. |
| `--no-tune-profile`, `--no-autotune` | off | In default checkpoint calibration mode (without `--dry-run`, `--recalibrate`, or legacy options), reset active T1 thresholds and return immediately with zero config resolution, filesystem I/O, or stderr output. Incompatible with `--recalibrate` (exit `2`). With `--dry-run` or legacy hill-climber options, reset active T1 thresholds, print `tune: ignoring existing tune_profile.json; seeding from static T1 defaults` on stderr, and continue (a successful legacy live run still writes the profile and ledger). |
| `--exact`, `--t2`, `--cpu` | off | Exit with status `2` before resolving the model, including with `--dry-run`, `--recalibrate`, or `--no-tune-profile` / `--no-autotune`. Stderr reports `tune: cannot tune under --exact, --t2, or --cpu (Tier T2 schedule is fixed)`. |
| `--dry-run` | off | Seed the candidate search from model headers and host facts, then print architecture, chip, OS, build SHA prefix, candidate count, and destination path (`profiles` directory by default, or the `tune_profile.json` path when legacy flags are given). Skips live evaluation, output validation, and writes. |
| `--json` | off | Print the unified checkpoint profile JSON (on cache hit or calibration) or the saved schema-v2 entry JSON (on a legacy hill-climber run) to stdout. Dry runs print the text summary. |
| `--out PATH` | [default cache path](SERVE_TUNING.md#tier-t1-tune-profile) | Selects the legacy A–B–A hill-climber and writes schema-v2 `tune_profile.json` to `PATH`. |
| `--ledger PATH` | sibling `ledger.jsonl` | Selects the legacy A–B–A hill-climber and logs candidate decisions to `PATH`. |
| `--ctx N`, `--ctx-size N` | `4096` | Selects the legacy A–B–A hill-climber. Context length for the panel and passkey checks. Minimum `512`. Requires `--ctx > --steps + 8`. |
| `--steps N` | `32` | Selects the legacy A–B–A hill-climber. Decode steps per slot in each timed arm. Minimum `8`. |
| `--long-ctx` | automatic at `--ctx >= 16384` | Selects the legacy A–B–A hill-climber. Add a second decode probe up to 8192 tokens. An explicit request requires `--ctx - --steps - 8 > 2560` and exits with status 2 if the probe cannot fit. |
| `--triplets N` | `6` | Selects the legacy A–B–A hill-climber. Number of primary A–B–A triplets to run and the number that must be valid. Minimum `6`. |
| `--seed U64` | `0x524D5854554E4501` | Selects the legacy A–B–A hill-climber. Bootstrap PRNG seed. Pass an unsigned decimal integer on the command line. |
| `--profile NAME` | `auto` | Selects the legacy A–B–A hill-climber. Initial serving profile: `interactive` and `desktop` use prefill tok/s as primary and decode tok/s as secondary; `auto`, `code`, `team`, and `batch` use decode tok/s as primary. Deprecated aliases `latency`, `balanced`, and `throughput` map to `interactive`, `auto`, and `batch`. |
| `-h`, `--help` | off | Print command help and exit. |

### 9.10 `rustymetal extent`

Sparse MoE Auto-Extents workflow for BF16 and quantized (`Q4_K`/`Q4_0`/`MXFP4`) MoE Cores (`LFM2-8B-A1B`, `Gemma 4 26B-A4B` + YOCO, `Qwen4` HC=4): initialize a `.extent.open/` staging workspace, cache `ExecMode::Exact` sparse top-64 + tail teacher distributions (`RMTCACHE` v1), run LEGO + 65-way KL + anchor training with `RMSTREAM` v1 prefix caching (including Gemma 4 YOCO donor KV + `ple_all` and `Qwen4` HC=4), optional `--fast-train` T1 `simdgroup_matrix` `dX` VJP, and T0 Core-drift exit-30 rollback, run closed-book greedy recall exams, seal into an atomic `.extent.gguf` v1 sidecar, and run REAP-guided REM compaction (`compact`) across sealed `.extent.gguf` sidecars. Contract: [FP_CONTRACT_EXTENT.md](FP_CONTRACT_EXTENT.md).

```sh
rustymetal extent init          -m <core> --workspace <dir.extent.open> --layers <L0..L1|L0,L1> [--experts-per-layer <N>] [options]
rustymetal extent cache-teacher -m <core> --workspace <dir.extent.open> --doc <file> --doc-id <id> [options]
rustymetal extent step          -m <core> --workspace <dir.extent.open> [options]
rustymetal extent exam          -m <core> (--workspace <dir> | --extent <file> | --extent-dir <dir>) --probes <file.jsonl> [options]
rustymetal extent seal          -m <core> --workspace <dir.extent.open> --output <file.extent.gguf> [options]
rustymetal extent compact       -m <core> (--extent <file> | --extent-dir <dir>)... --keep-experts <M> --output <file.extent.gguf> [options]
```

**Exit codes & JSON receipts (`schema: "rustymetal.extent/1"`):**

- Exits **`0`** (ok / ready / pass / sealed / compacted), **`10`** (`step` staged: `doc_count < seal_at_docs`), **`20`** (`exam` or `step --run-exam` failed with `failing_doc_ids`), and **`30`** (`step` or `compact --heal` rolled back on T0 Core-drift breach, leaving `--output` untouched) emit exactly **one compact JSON line on `stdout`** and all diagnostics/warnings on `stderr`.
- Exits **`2`** (CLI / flag / pre-load validation / FP-contract faults, including `--fast`, `--no-heal` `GgmlType` mismatch, and `MAX_EXPERTS`) and **`1`** (safety / mount / IO / format / preflight / rollback-fatal refusals, including `--offload-optimizer`, `--quant nvfp4`, `n_group` divisibility, and symlinks) emit the error on `stderr` only with **empty `stdout`**.

| Subcommand | Options |
|---|---|
| `init` | `-m`/`--model PATH` (required; BF16 or `Q4_K`/`Q4_0`/`MXFP4`, or other T2-supported GGUF with `--allow-t2-quant-backward`), `--workspace DIR` (required), `--layers L0..L1\|L0,L1` (required), `--id ID` (`[a-z0-9_-]{1,64}`), `--experts-per-layer N` (`>= 1`, default `1`), `--seal-at-docs N` (default `5`), `--anchors FILE` (16 non-empty lines), `--index-card TEXT` (`<= 16 KiB`), `--no-prefix-cache`, `--allow-t2-quant-backward`, `--seed U64` (default `42`), `--cpu`, `-h`/`--help`. |
| `cache-teacher` | `-m`/`--model PATH` (required), `--workspace DIR` (required), `--doc FILE` (required), `--doc-id ID` (required), `--top-k 64` (must be `64`), `--ctx N` (`>= 1`), `--fast` (refused, exit `2`), `--cpu`, `-h`/`--help`. |
| `step` | `-m`/`--model PATH` (required), `--workspace DIR` (required), `--doc-id ID` (repeatable), `--epochs N` (`>= 1`, default `1`), `--lr F` (`1e-4`), `--weight-decay F` (`0.0`), `--lambda-margin F` (`0.0625`), `--lambda-feat F` (`0.125`), `--lambda-router F` (`0.125`), `--max-kl F` (`0.08`), `--max-ppl-rel F` (`0.01`), `--max-router-tv F` (`0.10`), `--min-router-jaccard F` (`0.80`), `--max-router-js F` (optional), `--grad-checkpoint N` (`0` disables, default `1`), `--l-start L` (conflicts with `--no-prefix-cache`), `--no-prefix-cache`, `--allow-t2-quant-backward` (unlocks T2 scalar backward on additional GGUF formats with warning), `--fast-train` (opt-in GPU T1 `simdgroup_matrix` `dX` VJP for `Q4_K`/`Q4_0`/`MXFP4`; receipt `"exec_mode":"fast_train"`, while prefix cache/anchors/guards/exam stay `Exact`/`T0`), `--skip-preflight`, `--trace-peak-mem`, `--offload-optimizer` (refused, exit `1`), `--run-exam` (requires `--probes FILE`; default `32` max tokens/probe; `--probes`/`--min-doc-recall`/`--min-exam-score` require `--run-exam`), `--fast` (refused, exit `2`), `--cpu`, `-h`/`--help`. |
| `exam` | `-m`/`--model PATH` (required), mutually exclusive `--workspace DIR` or `--extent FILE` / `--extent-dir DIR` (repeatable), `--allow-quant-transfer` (match `core_compat_sha256` on mounted sealed extents), `--probes FILE` (required), `--min-doc-recall F` (`0.80`), `--min-exam-score F` (`0.85`), `--max-tokens N` (`>= 1`, default `32`), `--fast` (refused, exit `2`), `--cpu`, `-h`/`--help`. |
| `seal` | `-m`/`--model PATH` (required), `--workspace DIR` (required), `--output FILE` (required), `--quant POLICY` (case-insensitive `auto\|f32\|f16\|bf16\|q8_0\|q4_0\|q4_1\|q5_0\|q5_1\|q2_k\|q3_k\|q4_k\|q4_k_m\|q5_k\|q6_k\|iq4_nl\|iq4_xs\|mxfp4\|q1_0\|q2_0\|ptq1_0`; `nvfp4` refused with exit `1`; default `auto`), `--imatrix`, `--allow-unexamined`, `--target-core GGUF` (type matching & `core_fingerprint_sha256` binding), `--cpu`, `-h`/`--help`. |
| `compact` | `-m`/`--model PATH` (required), `--extent FILE` / `--extent-dir DIR` (repeatable; at least one required), `--keep-experts M` (`1 <= M < E_old`, required), `--output FILE` (required), `--id ID` (`[a-z0-9_-]{1,64}`), `--no-heal` (default raw-byte homogeneous slice, `0` Metal allocs with `--scores`; conflicts with `--heal`), `--heal` (BF16 dequant, anchor-distill heal vs frozen inputs, local imatrix, GGUF seal, T0 Core-drift exit-30 rollback), `--scores FILE` (precomputed T0 REAP JSON; conflicts with `--calib` under `--no-heal`), `--criterion MODE` (`reap-mean\|reap-mass`, default `reap-mean`), `--calib FILE`, `--anchors FILE` (16 lines), `--index-card TEXT` (`<= 16 KiB`), heal-only flags (`--quant POLICY` with `nvfp4` refused exit `1`, `--imatrix` [default with `--heal`] / `--no-imatrix` mutually exclusive, `--epochs N`, `--lr F`, `--weight-decay F`, `--lambda-feat F`, `--lambda-router F`, `--max-kl F`, `--max-ppl-rel F`, `--max-router-tv F`, `--min-router-jaccard F`, `--max-router-js F`; refused exit `2` without `--heal`), `--trace-peak-mem`, `--fast` (refused, exit `2`), `--cpu`, `-h`/`--help`. |

---
