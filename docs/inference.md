# Inference

## Loading a model

- **Model directory** (Hugging Face / MLX layout): `config.json`, `tokenizer.json`, `*.safetensors`.
  Weights may be dense (f32/f16/bf16) or MLX affine-quantised (4/8-bit).
  `LlamaModel::load(dir, Device::Gpu)`; `Tokenizer::from_file(dir.join("tokenizer.json"))`
  (WordPiece, Unigram and byte-level BPE `tokenizer.json` files, plus Hugging Face Gemma 4 SPM-style BPE:
  `Replace(" ", "▁")` normalizer + `Sequence([Replace("▁", " "), ByteFallback, Fuse])` decoder +
  byte-fallback BPE with `<0xXX>` tokens and `▁` space escaping; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §4).
- **GGUF file (single or multi-shard `*-00001-of-0000N.gguf`):** `let g = rustymetal::gguf::Gguf::open(path, Device::Gpu)?`, then `g.load_model()` and
  `Tokenizer::from_gguf(&g)` (when `split.count > 1`, pass shard 1 and sibling shards open automatically; supports `"gpt2"` byte-level BPE, `"llama"` score-based SentencePiece BPE, `"gemma4"` SPM-BPE, `"bert"`/`"wpm"` WordPiece, and `"t5"` Unigram). Supported tensor types: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K,
  Q2_K, Q5_0, Q5_1, Q4_0, Q4_1, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, PTQ1_0, so standard `_K_M`, `_K_S`, `IQ2_*`/`IQ3_*`/`IQ4_*` and legacy files load. The [GGUF contract](fp-contract/quant.md)
  specifies the dequantization formulas and reference checks. NVFP4 folds its `.scale` tensor into its
  f32 scale plane. [Quant layouts](QUANT_LAYOUT.md) `F8_E4M3` (GGML type id 43) is a PLE / Engram lookup dtype. A file with any other type (Q8_1, Q8_K, integer types) is
  refused at load with an error naming the tensor and its type. GGUF header validation rejects
  tensor dimension products that overflow `usize`, counting zero dimensions as one for this check.
  The loader also checks the row count in the mapped-weight and NVFP4 scale paths.
  See the [Unigram contract](FP_CONTRACT_ENCODERS.md#6-tokenizer-extensions) for GGUF score validation.
- **Architectures:** Llama, Llama 4 (`llama4` Scout / Maverick GGUF; see [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md)), Mistral, Mixtral (`MixtralForCausalLM` safetensors & `llama` MoE GGUF; [FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md)), Phi-4 (`Phi3ForCausalLM` safetensors & `phi3` GGUF; [FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md)), Gemma 4 (`gemma4` GGUF & multi-shard BF16 HF `model_type = "gemma4"` / `"gemma4_text"` safetensors, incl. KV-sharing PLE `E4B` / `E2B` — Per-Layer Embeddings, donor-only KV sharing, `B = 1` / `--slots 1` in this build; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md)), Muse-Glimmer (`muse-glimmer` GGUF; [FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md)), Inkling 2 (`inkling2` / `inkling2_loop` GGUF, and HF safetensors `model_type` `inkling2` / `inkling2_loop` / `inkling2_text` / `inkling2_loop_text` including mixed `NVFP4`/`MXFP8` experts; [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8), Qwen2/2.5, DeepSeek-R1-Distill-Qwen (7B/14B), Qwen3, plus Qwen3-MoE and Qwen2-MoE (see [moe.md](moe.md)), the
  Qwen3.5 hybrid decoders (`Qwen3_5ForConditionalGeneration` safetensors, plus `qwen35` and `qwen35moe` GGUF; see below), Qwen4-35B-A3B (`qwen4exp` GGUF; see [FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)), `gpt-oss`, DeepSeek2 (`deepseek2`, and the same loader for `kimi_k2`, `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`), DeepSeek V4.1 (`deepseek41` GGUF text decoder, T2 Exact and eligible T1 Fast paths; [FP_CONTRACT_DEEPSEEK41.md](FP_CONTRACT_DEEPSEEK41.md)), `glm5next` / `glm5-next`, `kimi-linear`, `nemotron_h` / `nemotron_h_moe`, `nemochonk` (Mistral 5 Nano & Flash; [FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md)), `nanbeige`, `minicpm5_moe`, `lfm2` / `lfm2moe`, and bidirectional encoders via `rustymetal::bert::BertModel` (`bert`, `roberta` / `xlm-roberta`, `nomic-bert`, `jina-bert-v2`, `eurobert` GGUF and HF→GGUF export; [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md), [FP_CONTRACT_ENCODERS.md](FP_CONTRACT_ENCODERS.md); see below).
- `Device::Gpu` and `Device::Cpu` give identical logits bit for bit. The CPU stream is the exact
  reference and is much slower; use the GPU for real work.

### Tokenizer loading and decoding

- `Tokenizer::from_file` requires valid UTF-8 JSON in `tokenizer.json`. It reads adjacent
  `tokenizer_config.json` for optional chat metadata. Unreadable or malformed sidecar JSON is
  ignored, and individual fields with unsupported shapes are skipped. Lexical encoding is still
  available when chat metadata is missing.
- HF BPE, WordPiece, and Unigram return `Error::Format` if the parsed post-processor emits
  a prefix, suffix, or pair-template ID with no vocabulary entry. Added tokens count as
  vocabulary entries, including those with sparse IDs.
- HF byte-level BPE requires unsigned vocabulary and added-token IDs below `2^24`, with no ID
  shared by distinct token strings. Added tokens need nonempty string content. Each merge must
  name two vocabulary pieces whose concatenation is also in the vocabulary. Duplicate pairs are
  rejected. GGUF `gpt2` also rejects malformed or duplicate merge entries and empty special tokens.
  If present, `tokenizer.ggml.token_type` must contain one `i32` per vocabulary entry.
- `decode_bytes` and `token_piece_bytes` preserve raw bytes, including incomplete UTF-8 sequences.
  `decode` assembles the sequence and replaces invalid UTF-8 with `U+FFFD`. All three APIs return
  `Error::InvalidArgument` for unknown token IDs, including when `skip_special_tokens` is set.

## Generating text

The `generate` example is the quickest way in:

```sh
cargo run --release -p rustymetal --example generate -- <model-dir-or.gguf> "<prompt>" [max-tokens]
cargo run --release -p rustymetal --example generate -- --model ./model.gguf "Explain Rust ownership" 128
```

With `-m` or `--model`, pass only the prompt and optional token limit as
positional arguments. To pass a prompt that begins with a dash, add `--` before
it in the generate arguments. See the [generate CLI reference](CLI_REFERENCE.md#11-rustymetal-generate-cli-reference).

| Flag | Effect |
|---|---|
| (default) | greedy decoding; the prompt is wrapped in the model's chat template (the embedded Jinja template, else a preset detected from special tokens; see [CLI_REFERENCE.md](CLI_REFERENCE.md) §1.1) |
| `--raw` | feed the prompt as is, without the chat wrapper |
| `--add-special` | with `--raw`: apply the tokenizer's BOS/EOS rules, as llama.cpp's `llama-simple` does (needed to compare with it on files that set `add_eos_token`) |
| `--temperature T --top-k K --top-p P --seed N` | seeded sampling; the same seed gives the same text on every run and on `--cpu` |
| `--wsp-patch PATH` | apply a WSP `edits.json` v2/v3, `session.json` v1 or `edit.safetensors` overlay in memory at load, before LoRA, on a supported safetensors base. |
| `--allow-routed-experts` | opt in to routed-expert operations in JSON replay. Requires `--wsp-patch`. See [WSP replay](CLI_WSP.md#routed-expert-edits-and-replay). |
| `--adapter DIR`, `--lora DIR` | apply a LoRA adapter saved in PEFT's layout (see [lora.md](lora.md)) |
| `--fuse-adapter DIR` | load a LoRA adapter and merge it into the dense float weights at load (`load_into` then `merge_attached`, each weight keeps its dtype; refuses quantised bases; not with `--adapter`, `--offload-embed`, or `--mtp K > 0`) |
| `--offload-embed` | gather untied GGUF `token_embd.weight` rows on the host (requires a GGUF decoder with separate `output.weight`; refuses `--cpu`, `--no-mmap`, `--offload none`, and `--fuse-adapter`) |
| `--mtp-model PATH` | attach an external NemoChonk MTP sidecar GGUF (REAP-safe; defaults `K = 3`; mutually exclusive with inline MTP, `--no-mtp`/`--mtp 0`, `--adapter`/`--fuse-adapter`, `--draft-model`, `--draft-head`, and encoders) |
| `--mtp-min-accept P` | acceptance threshold in `[0, 1]` (default `0.12`) for sidecar (`--draft-head`), inline MTP (`--mtp K > 0`), or external `--mtp-model` generation |
| `--attn flash` | select flash attention explicitly. Fast generation can also select it from a [matching checkpoint or tune profile](SERVE_TUNING.md#tier-t1-tune-profile). |
| `-md PATH`, `--draft-model PATH`, `--model-draft PATH` | use a same-vocabulary attention-only draft model (or auto-detect a `rustymetal.draft_head` sidecar). Positive `--mtp K` conflicts with an external draft. |
| `--draft-head PATH` | use a target-conditioned sidecar (`rustymetal.draft_head` from `draft-train`); refuses standalone checkpoints, `--draft-model`, and `--mtp K > 0` |
| `--draft-k N`, `--draft-max N` | set external draft or sidecar depth to `1..=7` (default `4`; requires `--draft-head` or `--draft-model`) |
| `--draft-p-min P`, `--spec-max-ctx N`, `--pruned-draft-head MODE` | sidecar draft probability floor (default `0.75`), max verified context, and RMVF shortlist (`off\|256\|512\|auto`); require a sidecar (except explicit `--pruned-draft-head off`) |
| `--mem-budget BYTES`, `--mem-budget-mib N` | override the GGUF offload working-set budget. The byte form takes at least 1 MiB and rounds down to MiB. |
| `--no-tune-profile`, `--no-autotune` | ignore cached unified checkpoint profiles and legacy `tune_profile.json` with zero disk I/O and use static T1 dispatch thresholds while preserving the selected execution mode. See [tune profiles](SERVE_TUNING.md#tier-t1-tune-profile). |
| `--autotune`, `--recalibrate` | `--autotune` calibrates and caches a Fast GPU checkpoint profile on cache miss; `--recalibrate` forces fresh calibration and atomic overwrite (both silently bypassed with zero disk I/O under `--exact`, `--t2`, `--cpu`, `--no-tune-profile`, or `--no-autotune`). |
| `--cpu` | run on the CPU reference stream |

In code, `LlamaModel::generate_greedy(prompt, max_new, stop, on_token)` and
`generate_sampled(prompt, max_new, stop, &SamplingParams { temperature, top_k, top_p }, Key::new(seed), on_token)`
(`rustymetal::random`).

## Multi-token prediction (MTP) speculative decoding

`generate --mtp[=K]` (off by default, `K` in `1..=3`, bare `--mtp` = 3) and `serve` (on by
default for eligible models) draft with the checkpoint's own NextN/MTP head and verify the draft
with one forward of the main model. `--no-mtp` or `--mtp 0` disables MTP. A draft is kept only
when it matches the target sample at that position under the full sampler chain and the same
per-step Philox key. Exact mode preserves greedy and seeded token parity with single-token
decoding. Fast verification can use a different numerical schedule for multiple rows.
[Execution policy](FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)

Heads:
- Qwen4 (`qwen4exp`): the single `blk.40` head ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md) §5).
- DeepSeek-V3 / R1 / Kimi K2 (`deepseek2`), GLM-4.7 (`glm4_moe_lite`), GLM-5 (`glm_moe_dsa`): the
  `nextn_predict_layers` MLA + dense/MoE modules `blk.{L+m}.nextn.*`. The hybrid GLM-5 family
  (`glm5next`, `glm5-next`, `glm_loop`) uses DSA
  modules with the KPool indexer, including GLM-5.4 query-LoRA, partial RoPE and `index_kpool = 1`
  support. On `glm_loop`, `L` is the physical layer count. Files whose `nextn` tensors were
  stripped load without a head. [GLM-5 contract](FP_CONTRACT_GLM5.md)
- NemoChonk (`nemochonk`): optional inline `blk.{layers}` (`nextn_predict_layers in {0, 1}`) or
  external `--mtp-model PATH` sidecar GGUF (`mtp_model` in `--models-config`; plain single-stream
  Sparse-MQA + 2-matrix MoE with REAP-safe MTP expert count, `NEMO_MTP_DEFAULT_K = 3`, `0-ULP` Exact
  parity with `gdp_with_steps` rollback, and `"mtp_nemochonk"` slot persistence;
  [FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md) §5.1).

DeepSeek-family heads:
- Module 0 reads `eh_proj([enorm(embed(t_{i+1})); hnorm(h_i)])` with `h_i` the main model's hidden
  after the final `output_norm`, as the GGUF reference implementation feeds its `h_nextn` (for
  `glm5next`, the mean of the residual streams, then `output_norm`; a per-stream `[H_c, D]` `hnorm`
  instead reads the raw streams). Deeper modules and chained draft steps read the previous
  module's output after its `shared_head_norm` (or `output_norm`), which also feeds the LM head.
- Several modules run as a cascade (DeepSeek-V3's sequential MTP): module `m` keeps exactly
  `len - m` verified positions of its own latent KV, carrying module `m - 1`'s last output across
  calls. Draft depth `d` below the module count runs module `d` over its pending positions; deeper
  steps chain the last module. With one module (every released checkpoint) each step chains it.
- `index_share_for_mtp_iteration` (GLM-5, default false) lets a later draft iteration reuse the
  suffix of that module's first top-k rows when it has at least as many rows as the new query
  span. A shorter saved result triggers fresh selection. Verified state population runs the
  module's own indexer.
- `generate` loads inline MTP blocks only with `--mtp K > 0` (or a cached profile `spec_k > 0` when unspecified), which conflicts with
  `--adapter`, `--fuse-adapter`, `--draft-model`, and `--draft-head`. Serving skips inline
  heads with `--no-mtp`, `--mtp 0`, `--draft-model`, `--draft-head`,
  [`--fuse-adapter`](SERVE_REFERENCE.md#overview--flags), cached `spec_k: 0`, or Rung 2–3 auto-offload. When bundled MTP is disabled before open (`GgufLoadOptions::skip_mtp`), `GgufHeaderPlan::open` fences its tensor ranges (`mtp.*`, `nextn.*`, `blk.{physical_layers..block_count}.*`) out of Metal weight windows (`OpenBarrier::skip`) and `--prefetch`. Loaded blocks count towards `LlamaModel::weight_bytes`.
- `generate` decodes without MTP when the cache already holds context, with `--kv-window`, or with
  dynamic-NTK RoPE (the MTP state could not follow the cache).

For Qwen4, DeepSeek2, GLM-5, and NemoChonk `generate`, adaptive depth starts with a 16-verify-step
warmup at the configured cap, subject to cache and output limits. It then compares the
rolling acceptance EMA (`alpha = 0.1`) to `--mtp-min-accept P` (default `0.12`, range
`[0, 1]`). Below `P`, a backed-off request probes once every 32 undrafted tokens. At or
above `P`, acceptance `>= 0.45` uses the cap, acceptance `>= 0.25` uses the smaller
of the cap and 2, and lower acceptance uses 1. [Generate MTP depth contract](FP_CONTRACT_SAMPLING_EXT.md#5-mtp-depth-in-generate)

Single-slot and batched `serve` use a per-request, per-depth EWMA with context and concurrency
caps. Serving also accepts `--pruned-draft-head` to narrow eligible greedy draft projections.
See the [serving reference](SERVE_REFERENCE.md#speculative-decoding) for the flags and the
[MTP serving contract](FP_CONTRACT_SAMPLING_EXT.md#4-mtp-depth-and-draft-head-in-serve) for the policy.

`serve --mtp-p-min P` (default `0.0`, off; per-model `mtp_draft_p_min`; refused with `--no-mtp` / `--mtp 0` / `mtp_draft_k: 0`) stops an MTP draft
before appending a logit-backed draft token whose top-1 probability is below `P`. The probability
is read from the raw pre-mask draft logit row (the subset row if pruning is active),
`exp(max(x) - logsumexp(x))` (`mtp::draft_top_prob`, the
same graph as `--draft-model`'s `--draft-p-min`); the comparison is strict, so a token equal to
`P` stays, and a NaN row (all `-inf`, a `+inf`, or NaN) does not stop the draft. Grammar-forced
tokens have no logits and stay. `P` is in `[0, 1]` (anything else is refused at startup). `0.0`
skips the probability path, so drafts are identical to not passing it. It applies to the
single-slot MTP path (Qwen4, DeepSeek2, GLM-5, and NemoChonk heads, through `mtp::pick_draft_token_with_arrays`)
and the per-slot DeepSeek2 / Glm5Next / NemoChonk drafts of a batched `B >= 2` chunk; the batched Qwen4 `B >= 2`
path (`Qwen4MtpHead::propose_draft_batch_with_head`) does not read it.

### Target-conditioned sidecar draft heads (`draft-train`, `--draft-head`)

`rustymetal draft-train` distills a compact `rustymetal.draft_head` sidecar (`q8_0`/`q4_k` GGUF
or `bf16` safetensors, with an optional RMVF `mtp_vocab_freq.bin` shortlist) against a frozen
teacher model (including with `--adapter` / `--wsp-patch`) under `ExecMode::Exact`. Pass it to
`generate --draft-head DIR` or `serve --draft-head DIR` (or `--draft-model DIR`, which auto-detects
sidecar artifacts; router config key `draft_head`). Sidecars condition on the target's final
normalized hidden row and current token embedding, maintain a 1,024-position BF16 draft KV ring,
support Inkling 2 shortconv rollback and LoRA/WSP targets, and verify against the target's exact
sampler and grammar. See [CLI_REFERENCE.md](CLI_REFERENCE.md#24-rustymetal-draft-train),
[SERVE_REFERENCE.md](SERVE_REFERENCE.md#speculative-decoding), and
[FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md#6-sidecar-draft-heads).

## Flash attention (opt-in)

`--attn flash` (in code: `model.attn_impl = AttnImpl::Flash`, or `Array::try_flash_attention`
per call) switches attention to an online softmax over fixed blocks of 32 keys and segments of
128 keys, merged in key order. It reads K and V once per GQA group and splits long contexts
over segments, so long-context decode is faster (see the speed table).

What it means:
- It is a **different numerical definition** of attention, pinned in
  [FP_CONTRACT.md](FP_CONTRACT.md), "Flash attention (opt-in)". Results differ from the
  default attention by rounding, so logits differ in the last bits and greedy text can
  diverge after some tokens. In the contract's sense it is a different model.
- It is still exact in its own right: GPU and `--cpu` give identical bits, every run gives
  the same bits, and a cached decode step equals the matching prefill row.
- Explicit `--attn exact` selects the three-stage computation. Without an explicit
  selection, a compatible cached Fast profile or the `--low-mem` preset can
  select Flash. Otherwise the attention implementation defaults to Exact.
- Training and autodiff use the default attention: a gradient through flash attention
  returns `Error::Unsupported`.
- It implements no attention mask but the causal one (optionally windowed) on the T2 path:
  `AttnMask::BidirectionalWindow` (the encoders' local attention) returns
  `Error::Unsupported` from T2 `--attn flash` on every device. T1 `ExecMode::Fast` prefill implements it (`mask_mode = 2` in `eval/fast_attn.rs`); split-K decode and asymmetric head-dim 192 do not. T2 Exact attention is unchanged.

## Qwen3.5 (hybrid linear attention)

Point `generate` (or `LlamaModel::load`) at the Hugging Face directory as downloaded: the text decoder
under `model.language_model.*` is loaded, the vision tower and the multi-token-prediction head are
ignored. Three of every four layers are Gated DeltaNet (linear attention with a recurrent state), the
fourth a gated softmax attention with partial RoPE. The cache keeps, per linear layer, a fixed-size
state (the conv window and a [heads, 128, 128] f32 matrix), so memory does not grow with context there.

- GPU and `--cpu` give identical bits; a prompt fed in one call, in pieces or token by token gives
  identical logits and states (docs/FP_CONTRACT.md, "Linear attention").
- KV cache modes (`--kv-window`, sinks, `--kv-quant`, chunked prefill) apply to the full-attention layers;
  the linear layers' states are constant-size and exact in every mode, and a chunked call that fails is
  rolled back, states included. `kv_estimate` counts the states.
- Prefill runs the exact recurrence token by token (no chunked approximation of the sum order); it is
  parallel over heads and state columns.
- Supported on GGUF too (`qwen35` dense, `qwen35moe` MoE, and `qwen4exp` Qwen4-35B-A3B with 4-stream hyper-connections, QSA lightning-indexer sparse attention, and sliced memory-mapped N-gram `per_layer_token_embd`, single-file or multi-shard `*-00001-of-0000N.gguf`, including the `"qwen35"` and `"qwen4"` GGUF pre-tokenizers) and with LoRA / QLoRA ([lora.md](lora.md#hybrid-models-qwen35)). `qwen3_5_moe` fused v5 `experts.gate_up_proj` loads (`Experts::load_hf_fused_v5`). Not supported: `qwen4` HF safetensors (`qwen4exp` GGUF is the supported path) and `Qwen3-Next` (`qwen3_next` / `qwen3next`, refused in `linear/config.rs`).
- Speed and agreement with Hugging Face transformers: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and results". Dense bf16
  decode was slow (9B: 5.3 tok/s) before the dense matrix-vector schedule (`matvec.metal`), which took it
  to 26.6 tok/s (historical figures from LINEAR_ATTENTION.md "Open issues").

## Speed (M3 Ultra, Qwen3-VL-4B 4-bit unless noted)

| | |
|---|---|
| Decode | about 95 tok/s at short context (65 before the split-K quantised matmuls, 50 before the qmatvec and scheduling work of December 2026), about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 186 / 177 tok/s decode at short context, 136 / 131 at 2k, 69 / 68 at 8k; about 5300 / 5200 tok/s prefill at 512 tokens (on a quiet GPU; the previous build ran 160 / 153 decode and 5650 / 5530 prefill in the same session). That is 0.58-0.66x llama.cpp's exact-attention (fa 0) decode and 0.47x its prefill on the same files: see [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline) (split-K round) |
| Qwen3-VL-30B-A3B MoE 4-bit | about 71 tok/s decode (56 before the split-K quantised matmuls), about 650 tok/s prefill at 512 tokens |
| Qwen3.5-0.8B / 9B bf16 (hybrid) | 25.8 / 5.3 tok/s decode, 3750 / 496 tok/s prefill at 512 tokens |
| `--attn flash` (opt-in) | decode 1.1x the default at 2k context and 1.4-1.55x at 8k (4B: 24.8 -> 38.5 tok/s at 8k on a busy GPU); same speed at short context; prefill: same speed up to 8k; at 128k (Qwen3-8B Q4_K_M, chunk 2048) flash measured 73 tok/s on an interim f32 tile, while the default exact path now runs about 100 tok/s since its prefill fix, so exact is the faster prefill there. With a window or `--kv-quant q8` (8B, 32k): decode 53 vs 40 tok/s (window) and 27 vs 10 (q8), prefill same (window) or 27% slower (q8): [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md), "Status". Details: [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline), "Flash attention (opt-in)" |

`examples/bench_decode.rs` and `bench_prefill.rs` measure these on your machine
(`bench_decode ... --attn flash` for the opt-in flash attention; `bench_flash` times one
attention call in each mode, and `flash_quality` compares the two modes' outputs on a model).

## Output quality vs llama.cpp

The `eval_ppl` example computes perplexity and KL divergence exactly as llama.cpp's
`llama-perplexity` does: same chunks and scored tokens, same statistics, and the same
`--kl-divergence-base` file format, so each tool can score the other engine's logits.

```
cargo run --release -p rustymetal --example eval_ppl -- -m model.gguf -f wiki.test.raw --chunks 20
```

Measured on Qwen3-Embedding-0.6B (WikiText-2, `-c 512`, 20 chunks; details and caveats in
[EVAL.md](EVAL.md)):

- On the same weights the two engines' PPL agree to 4 significant digits (995.26 against 995.16
  with F32 weights).
- On the same quantised file, rustymetal is measurably closer to the full-precision output for Q8_0,
  Q4_K_M and Q3_K_M (e.g. Q4_K_M: KLD 0.4082 against 0.4102). The differences are not significant
  for Q6_K, and llama.cpp is slightly closer for Q2_K. llama.cpp's Metal backend rounds activations,
  the KV cache and dequantised weights to half precision; rustymetal keeps them in f32.
- An F16 GGUF runs in f16 activations in rustymetal (MLX semantics), which makes it slightly less
  exact than llama.cpp's F16 run. Use the F32 file, or a quantised one, as the reference.
- The differences between the engines are under 1 % of the error that quantisation itself adds.

## Memory

- Weights are memory-mapped where alignment allows. MLX files with unpadded headers get one aligned
  copy at load.
- GGUF Q4_K tensors, and verbatim Q6_K and Q1_0 tensors that lie in one mapped window and are aligned for the `u16` view, are used in place from the mapped file (no repack; a Q6_K or Q1_0 tensor that is not is repacked). [MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md): flags
  `--prefetch` and `--no-mmap`, accounting, `SIGBUS` on a vanishing volume. The other GGUF block-quantised tensors
  are repacked into their own storage at load; once a tensor is
  repacked, its pages of the read-only file view are released (`ReadOnlyMap::release`: the range is
  mapped again, so the bytes stay readable), so the resident set holds the repacked copy, not both.
  Float tensors stay zero-copy views of the file. `Gguf::released_bytes()` reports the bytes
  released. Measured with `/usr/bin/time -l`, load plus one token, 2026-12-18: Qwen3-8B Q4_K_M
  (5.0 GB) maximum resident set 10.13 -> 5.12 GB, Gemma 4 26B-A4B Q4_0 (14.6 GB) 29.3 -> 15.0 GB;
  peak footprint unchanged (7.87 / 15.76 GB), load time unchanged within noise. The footprint
  still counts the repacked copy: see [moe.md](moe.md#memory-what-the-repack-costs).
- Freed GPU buffers are kept for reuse up to a cap: `min(4 GiB, RAM / 16)` by default (3 GiB on a
  48 GB machine, 4 GiB from 64 GB up). `rustymetal::device_info()` reports physical memory and the cap
  in effect, and `rustymetal::alloc::set_max_cached_bytes(bytes)` overrides it (lowering it frees memory
  at once). The `device_info` example prints all of this.
- **KV cache shrinking (`KvCache::shrink_to_fit` / `KvCache::shrink_to`):** explicit call to reclaim
  unused reserved KV rows (full-mode 4096-row growth slack, pre-wrap window slack, or capacity grown
  by a rolled-back chunked call; [COMPACTION.md](COMPACTION.md)). Copies live rows `0 .. keep`
  layer-by-layer via bit-carrier `take_rows` into standalone donatable stores (so later decode steps
  still write in place) and releases the replaced pre-shrink buffers **past `POOL`** directly back to
  Metal so freed bytes leave the process instead of sitting idle in `alloc::cached_bytes()`. The
  return value counts net bytes released; `kvcache::shrink_estimate` / `kvcache::shrink_peak_bytes`
  predict the transient peak (`bytes_before` + one layer's shrunk K/V + gather index buffer). Scope:
  shrinks only standard per-attention-layer K/V stores (`KvCache::layers`); MLA latent caches
  (`mla_kv`) fail closed with `Error::Unsupported`, while linear-attention states, Qwen4 QSA/MTP
  stores, and Inkling2 conv stores are constant- or self-sized and untouched. Intended
  for parked caches or after rollback rather than between decode steps (shrinking to `len` triggers
  regrowth on the next appended token).
- **Paged KV pool (`kvcache::PagedKvPool`):** block-table paged attention primitive and opt-in
  `serve --paged-kv` (router key `paged_kv`) backend. By default, serving uses per-slot contiguous
  `KvCache` instances and the radix prefix cache, which can share a native-F16 trunk across eligible
  slots with private tails ([Serving reference](SERVE_REFERENCE.md#shared-radix-kv-trunks)); passing
  `--paged-kv` on Fast GPU (default) or under `--exact` / `--t2` / `--cpu` (with `--attn auto`, `--attn exact`, or `--attn flash` when `head_dim <= 512`) runs
  `PagedKvPool`, CoW `PagedRadixCache`, and 2-tier LRU reclamation on eligible full-causal
  `Standard`, `MiniCpm5`, Qwen3.5 hybrid, LFM2, and LFM2-MoE models (dense, `tq4`, or `tq-k8v4` in 256-token blocks; Fast GPU also resolves
  `tq4` to `SealedTq4` and supports `tq-k4v2`, `tq-k3v2`, and sealed `--kv-sparse-top-k` using a 16-token
  lossless sink and 64-token sealed pages; [Serving reference](SERVE_REFERENCE.md#overview--flags)).
  Legacy dense and TQ4 pools allocate fixed-size physical blocks `[num_blocks, Hkv, block_size, D]` per layer
  (`KV_BLOCK_SIZE = 256`), while Fast GPU sealed pools allocate 64-token packed pages (`PAGE_TOKENS = 64`,
  `D ∈ {64, 80, 128, 256, 512}`, padding `D = 80` to 128-channel codec storage) plus refcounted raw sinks
  and active tails, with refcounted Copy-on-Write sharing across sequences. Each sequence is a
  `PagedSeq` (alias `SeqBlocks`) owning its blocks by RAII: `fork()` / `fork_prefix(n)` share blocks,
  `truncate(new_len)` trims (for sealed pools, direct forks and truncations inside previously sealed pages fail
  with `ERR_REPLAY`, while stateless radix reuse clamps to the sealed page boundary).
  Hybrid sequences with recurrent state reuse only the complete committed anchor and refuse
  intermediate forks and truncation. `Drop` returns every block to the free list. Appending is a two-phase
  transaction, `pool.begin_append(&mut seq, t)` → `tx.write_layer(layer, &k_new, &v_new)` for every layer →
  `tx.commit()` (for stateless dense and legacy TQ4 pools; sealed and recurrent pools use `PagedBatchWriteTx`): CoW and tail blocks are allocated up front and written in place (`Prim::PagedKvCopyBlock` /
  `Prim::PagedKvWrite`, no full-pool copy); dropping the transaction (or an allocation fault) frees only the
  newly allocated blocks and leaves `seq` and its siblings bit-identical; a commit refuses while external
  references to `k_pool` / `v_pool` are live. For multi-sequence steps, `pool.begin_batch_append(&mut seqs, counts)`
  returns a `PagedBatchWriteTx` (`PagedSeqView`, `SlotQkv`) that reserves CoW/tail blocks for all `B` sequences
  atomically, chains per-layer writes linearly and attends strictly off post-write planes in
  `write_and_attend_layer` / `write_and_attend_pre_rope`, and commits in one `eval` via `commit_with_roots`; `LlamaModel::forward_batch_tokens_paged`
  wraps this as a single-graph paged forward bridge for the supported architectures under both Fast GPU and Exact/CPU.
  Hybrid forwards stage every changed recurrent layer's state alongside the attention writes.
  Dense Exact matches contiguous with the same per-slot forward segmentation (0-ULP). Exact
  `Tq4`/`TqK8V4` is 0-ULP GPU == CPU. `pool.bucketed_bytes()` /
  `PagedKvPool::estimate_bucketed_bytes(_for_model)` report 16 KiB-bucketed pool + scratch bytes (including the
  128 MiB TQ4 prefill scratch allowance on legacy `Tq4`/`TqK8V4` pools, and packed/sparse pool plus live owned raw
  bytes on sealed pools). Attention reads through the block table with
  `pool.try_attention_layer(layer, &seq, &q, scale, offset, AttnImpl::Exact)` (or `try_attention_layer_batch` and
  the explicit-`ExecMode` `*_with_mode` variants over ragged sequences for dense and legacy TQ4 pools): under `ExecMode::Exact` or CPU, dense
  pools support both `AttnImpl::Exact` (`Prim::KvAttentionPaged`, 0-ULP `GPU == CPU == contiguous try_kv_attention`) and
  `AttnImpl::Flash` (`Prim::FlashAttentionPaged`, `Array::try_flash_attention_paged`, `head_dim <= 512`, 0-ULP
  `GPU == CPU == contiguous try_flash_attention`) with no silent fallback to `gather_layer`, across dtypes, permuted block IDs,
  CoW forks and ragged batched decode (`B >= 1`), while legacy `Tq4` / `TqK8V4` under `AttnImpl::Flash` routes `Tq > 4`
  within `128 MiB` to `T2FlashPrefillDecoded` (`0-ULP` GPU == CPU, else `KvTq4AttentionPaged`) and boundary-Q8 forwards `attn`;
  under `ExecMode::Fast` on GPU, dense pools dispatch to `Array::try_fast_kv_attention_paged_with`
  (`Prim::FastKvAttentionPaged { ..., flash_fallback }`, split-K decode and half-staged `simdgroup_matrix` prefill for
  `D ∈ {64, 128, 256, 512}`, falling back to `Prim::FlashAttentionPaged` when `AttnImpl::Flash` or `Prim::KvAttentionPaged` when `AttnImpl::Exact` on unsupported shapes/devices), full-mode
  legacy `Tq4` / `TqK8V4` / boundary-Q8 pools use Fast paged split-K decode and 128 MiB-capped decoded T1 flash prefill,
  and sealed pools (`SealedTq4`, `TqK4V2`, `TqK3V2`) dispatch through `Prim::PagedSealedAttention` (accepting both `Exact` and `Flash` with `head_dim <= 512`, with optional
  dyadic sparse routing via `Prim::PagedDyadicHeader` / `PagedDyadicSign` / `PagedDyadicFold`).
  Both the pool API and `serve --paged-kv` accept `AttnImpl::Exact` and `AttnImpl::Flash` (`--attn auto` resolves to `flash`
  on Fast GPU when `head_dim <= 512` and `exact` under `--exact` / `--t2` / `--cpu`; explicit `--attn flash` refuses `head_dim > 512`);
  `offload::cli::resolve_kv_at_load_for_paged(..., true)` accepts `{none, tq4, tq-k8v4, tq-k4v2, tq-k3v2}`,
  resolving Fast GPU `tq4` to `SealedTq4` and admitting sealed presets plus `--kv-sparse-top-k` on Fast GPU while keeping
  legacy `Tq4` / `TqK8V4` (and refusing sealed presets and `--kv-sparse-top-k`) under Exact and CPU. Fast paged attention,
  sealed paged attention, and paged TQ4 attention are not claimed 0-ULP against Exact/contiguous attention.
  `gather_layer` dequantises a Q8 `U32` plane and inverse-rotates a legacy TQ4 plane (refused on sealed pools), 0-ULP against that
  decode-then-unrotate definition, not against the pre-quant activation. Windowed TQ4 and sealed KV return
  `kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1`.
  Llama 4 GGUF (`general.architecture = "llama4"`, `Scout`/`Maverick`) supports dense unquantised global
  KV paging (`N_glo = L / no_rope_layer_step` NoPE layers when `C > 0`, or all `L` layers with RoPE and
  configured post-RoPE Q/K RMSNorm intact when `C == 0`) with per-slot open disjoint chunked iRoPE buffers (`PagedSeq::irope`, `<= C` rows, `0 B` at `len % C == 0` seams) across
  Exact (`--exact`/`--cpu`, `0-ULP` GPU == CPU == contiguous under matched call segmentation, using
  `write_and_attend_layer_exact_gather` + per-layer `commit_with_block_roots` for multi-token Exact global
  slots) and Fast (Metal GPU) execution (`--kv-quant auto` resolves to dense; `--attn auto` selects `exact`
  for chunked `C > 0` iRoPE and `flash` in Fast when `C == 0`; explicit `--attn flash` on chunked `C > 0`
  returns `"Llama 4 chunked iRoPE does not support AttnImpl::Flash"`; explicit non-dense `--kv-quant` or
  `--kv-sparse-top-k` returns `"--paged-kv: Llama 4 paged KV supports dense unquantised global KV only"`;
  dynamic RoPE returns `"--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"`;
  chunked schedules with zero global NoPE layers return `"--paged-kv: Llama 4 requires at least one global NoPE layer"`;
  chunk-seam radix forks at `n % C == 0` and open-chunk rewinds are allowed while earlier rewinds return
  `"prefix rewind target precedes retained Llama 4 iRoPE chunk"` and non-seam intermediate forks return
  `"paged_kv: cannot fork Llama 4 chunked iRoPE PagedSeq to non-chunk-boundary intermediate prefix"`).
  Non-PLE, non-KV-sharing Gemma 4 (`26B-A4B`, `31B`) supports dense unquantised global KV paging with per-slot
  bounded dense SWA rings; Gemma 4 PLE / KV-sharing models return
  `"--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet"`, quantised/sealed Gemma 4
  paged KV returns `"--paged-kv: Gemma 4 paged KV supports dense unquantised global KV only"`, and `tq-k4v2`/`tq-k3v2`
  on shared `K=V` global planes enforces `KvModelTopology::allows_v2b`.
  Text-only Muse-Glimmer (`general.architecture = "muse-glimmer"`) supports dense unquantised global NoPE KV
  paging with per-slot bounded dense SWA rings in both Exact (`--exact`/`--cpu`, `0-ULP` GPU == CPU == contiguous
  across `Exact` and `Flash`, including multi-row Exact global prefill via `attend_dense_exact_causal_slot`) and
  Fast (Metal GPU) execution (`--kv-quant auto` resolves to dense; dynamic RoPE returns
  `"--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"`, all-SWA configs with zero global NoPE
  layers return `"--paged-kv: Muse-Glimmer requires at least one global NoPE layer"`, and quantised/sealed/sparse
  configs return `"--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only"`).
  Text-only Nemotron-H and Nemotron-H-MoE with full-causal NoPE attention support dense unquantised
  paged KV in Exact (`--exact`/`--cpu`) and Fast (Metal GPU) execution with per-slot and radix-anchor
  Mamba2 state (quantised, sealed, or sparse KV returns
  `"--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV"`, and spilling is refused before pool allocation).
  Affine quantisation, unresolved `Auto`, a window, sinks, non-eligible recurrent architectures (pure-Mamba Nemotron-H with zero attention layers, Qwen4, Inkling 2, GLM-5, NemoChonk, DeepSeek-V4.1), dynamic RoPE with paged sparse KV
  (`"paged sparse KV does not support dynamic RoPE scaling"`), non-Fast or CPU sealed KV
  (`"paged sealed KV requires Fast GPU execution"`), and the remaining non-full models (uniform sliding window,
  other per-layer attention, gpt-oss, DeepSeek2, Nanbeige, populated `mla_kv`)
  stay refused (`"paged_kv: only full-mode non-quantised KV is supported"` or the mode/recurrent-state strings).
  Contract: [fp-contract/kvcache.md](fp-contract/kvcache.md).

```rust
use rustymetal::kvcache::{AttnImpl, PagedKvPool, KvCacheConfig};
let mut pool = PagedKvPool::for_model(&model, 1024, 256, &KvCacheConfig::default())?; // 1024 blocks x 256 tokens
let mut seq = pool.new_seq();
let mut tx = pool.begin_append(&mut seq, t)?;         // t new tokens at seq.len()
for l in 0..pool.layers() {
    tx.write_layer(l, &k_new[l], &v_new[l])?;          // [1, Hkv, t, D] each
}
tx.commit()?;                                          // in-place eval; old CoW blocks released after
let out = pool.try_attention_layer(layer, &seq, &q, scale, offset, AttnImpl::Exact)?;
```

## Long context

The KV cache has a default mode and opt-in modes. **Every opt-in mode is a different model**: its
logits are not the full model's, and its distance from it is measured (below), never assumed. Each
mode is exact on its own terms: GPU and CPU give identical bits, and so do chunked and one-shot
prefill. The definitions are in [FP_CONTRACT.md](FP_CONTRACT.md) "KV cache modes".

| Flag (`generate`) | API (`KvCacheConfig`) | Effect |
|---|---|---|
| (default) | `KvCacheConfig::default()` | full-history KV for global attention; buffers double from 256 rows up to 4096, then grow by 4096. Gemma 4, Muse Glimmer, and Inkling 2 use [bounded local KV](fp-contract/kvcache.md#model-defined-swa-rings) in their SWA slots. |
| `--kv-window N` | `window: Some(N)` | sliding window: position p sees keys with `p - j < N`; keys keep their original RoPE positions; memory bounded by `S + N + chunk` rows per layer, evicted rows reused as a ring |
| `--kv-sinks S` | `sinks: S` | the first S positions stay visible as attention sinks. Positive S requires `--kv-window`. |
| `--kv-quant q8` | `quant: Some(KvQuant::Q8)` | keys and values stored 8-bit (MLX affine, groups of 64 per (token, head) row): 53% of the bf16 bytes; attention is defined over the dequantised cache. `q4` exists as an experiment only; `none` (the default) is unquantised (dtype names such as `bf16` are refused here: a 16-bit store is `--kv-dtype`) |
| `--kv-quant tq4` / `tq-k8v4` | `quant: Some(KvQuant::Tq4)` / `KvQuant::TqK8V4` | Block-H64 Stage-1 TurboQuant split-plane SoA cache (`34 B / 64 dims`, `4.25 bpw`; `tq-k8v4` = Q8 K + TQ4 V). On sealed-eligible models (`Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`, `MuseGlimmer`, `Inkling2`), `tq4` upgrades at load to sealed `SealedTq4` (`K4V4`); otherwise legacy `tq4`/`tq-k8v4` pairs with `--attn flash` (`T2FlashPrefillDecoded`) and `--[no-]kv-tq4-protect-boundaries` (default on) keeps the first and last attention slots in Q8, counting logical passes for Nanbeige. Refused with `--kv-window`/`--context-shift` (`ERR_SWA_WINDOW_SHIFT`), auto-bypassed on `DeepSeek2`/`GLM-5` MLA caches, and stripped from draft/MTP caches (`for_draft()`). [FP_CONTRACT_TQ4.md](FP_CONTRACT_TQ4.md) §7 |
| `--kv-quant auto` / `tq-k4v2` / `tq-k3v2` | `quant: Some(KvQuant::{Auto, TqK4V2, TqK3V2})` | [Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv): 16 lossless 16-bit sink rows, irrevocable 64-token centered/rotated sealed blocks (`K4V4` via `tq4`, `K4V2` via `tq-k4v2`, `K3V2` via `tq-k3v2`), and an 80-row 16-bit live tail (up to 16 speculative verify rows); model-defined SWA rings stay lossless 16-bit. Explicit `tq-k4v2`/`tq-k3v2` requires global layers with independent K/V planes (`KvModelTopology::allows_v2b`; shared `K=V` and MLA caches refuse fail-closed). `auto` resolves once at load from structural layer KV topology against pool budget and KV traffic thresholds: wide independent-K/V models use `solve_auto_kv` (`none`, `tq-k4v2`, or `tq-k3v2`), while narrow-bottleneck (`<= 12` global KV heads or `<= 4,096` global KV dims), shared-`K=V`, or trained-indexer topologies use `solve_auto_kv_conservative` (`none` or sealed `tq4`, never 2-bit V). Requires a 16-bit KV store (`bf16` default under `f32` activations; `--kv-dtype f32` refused). |
| `--kv-dtype f32` | `store_dtype: Some(Dtype::F32)` | f32-activation models (GGUF): **the default store is bf16** (`None`) for unquantised and sealed KV caches: keys and values rounded to bf16 when cached and widened exactly when read; attention math stays f32; half the f32 cache's bytes (llama.cpp keeps an f16 cache). `f32` restores the f32 cache (the pre-2026-12-12 default bits; refused with sealed KV); `f16` is also available, but bf16 is the one to use for speed (measured below). An explicit 16-bit store is accepted with sealed KV (for sinks, tail, and SWA rings), refused with affine/legacy `--kv-quant` (both define the stored row; those caches are unaffected by the default), and refused under bf16/f16 activations other than their own dtype. [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md) |
| `--prefill-chunk N` | `prefill_chunk: Some(N)` | feed long prompts N tokens per step (bounded activation memory); window mode defaults to 512 |

```rust
use rustymetal::kvcache::{KvCacheConfig, KvQuant, KvUse};
let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
let mut cache = model.new_cache_with(cfg)?;
let out = model.generate_sampled_in(&mut cache, &ids, 256, &stop, &params, key, |_| {})?;
let est = model.kv_estimate(ids.len(), ids.len() + 256, &cfg, KvUse::PromptThenDecode); // bytes/token, rows, peak
```

`--attn flash` combines with the full cache (chunked or not), with a window (and sinks), and with
`--kv-quant q8` on the full cache: each combination is its own pinned definition
([FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md); flash reads the packed 8-bit rows directly, with no
dense copy). Full-cache `--kv-quant tq4` / `tq-k8v4` with flash runs `T2FlashPrefillDecoded`
([FP_CONTRACT_TQ4.md](FP_CONTRACT_TQ4.md) §5), while sealed Block-H64 modes (`tq4` on eligible models, `tq-k4v2`, `tq-k3v2`) dispatch directly to sealed attention (`kv_tq4_sealed_attention` in Exact, `t1_tq4_sealed_{decode,prefill}` in Fast). `--attn flash` with `--kv-quant q4`, or with a window and `--kv-quant` together, is refused
with an error. Every `--kv-dtype` store combines with flash wherever an f32 cache does.

**The KV store dtype, measured** (Qwen3-8B Q4_K_M GGUF, M3 Ultra, `bench_long --chunk 2048`, 16 decode
steps after the prompt; 128k with `--yarn 4`; KV = stored bytes, measured, equal to the estimate):

| Context, attention | store | KV (GB) | prefill (s) | decode (ms/token) | attention in decode (ms/token) |
|---|---|---|---|---|---|
| 32k exact | f32 | 9.66 | 118.5 | 74.1 | 58.4 |
| 32k exact | f16 | 4.83 | 116.5 | 71.6 | 55.1 |
| 32k exact | bf16 | 4.83 | 118.5 | 71.7 | 55.9 |
| 32k flash | f32 | 9.66 | 152.4 | 32.0 | 15.9 |
| 32k flash | f16 | 4.83 | 127.2 | 35.0 | 18.6 |
| 32k flash | bf16 | 4.83 | 134.0 | 27.2 | 11.0 |
| 128k flash | f32 | 38.65 | 1789.6 | 77.8 | 59.5 |
| 128k flash | bf16 | 19.33 | 1497.2 | 55.3 | 37.6 |

(128k exact with the f32 store, measured earlier on main: 1315 s prefill; exact with bf16 and f16 at
128k were not run.) The store halves KV memory in every mode (peak live 49.3 → 29.9 GB at 128k flash).
With flash, bf16 makes decode attention 31–37% faster and prefill 12–16% faster; in this table f16
speeds up flash prefill but its decode attention is 17% slower than f32. That was a register-occupancy
cliff in the flash decode body (`rx_fl_body`), since fixed with identical bits: 32k f16 flash decode
attention went from 502.9 to 241.8 µs (`bench_flash`; bf16 253.3 µs, f32 404.6 µs; PLAN_NEXT.md,
"Next"). The table rows were not re-measured after the fix. **bf16 stays the default store**. Exact attention changes little (its decode schedule is not bound by
K/V reads).

Quality of the bf16 default against the f32 store, same model, wikitext-2 test, 8k context, 3 chunks
(12 285 scored tokens): PPL 7.9056 (bf16) vs 7.9071 (f32); mean KL divergence 0.000025 (exact, f64
over the full vocabulary), 99th percentile 0.00025, maximum 0.0097; same top-1 token 99.845%. The
cacheless forward equals the f32 store exactly (KLD 0, top-1 100%):

```
eval_ppl -m Qwen3-8B-Q4_K_M.gguf -f wiki.test.raw -c 8192 --chunks 3 --kv-dtype f32 --save-logits base_f32.rxl
eval_ppl -m Qwen3-8B-Q4_K_M.gguf --kl-divergence-base base_f32.rxl --kl-divergence --kv-dtype bf16
```

Before generating, `generate` estimates the peak KV memory for the prompt plus max-tokens
(`kvcache::estimate`) and refuses a context whose peak KV plus weights exceed 90% of Metal's recommended
working set (or of physical memory, if smaller; `kvcache::check_memory`). The peak is the stored rows plus:
- the growth overlap, only if the cache grows after its first allocation (a prompt in one call allocates its
  rows at once; a chunked prompt grows from its first chunk; decode grows step by step): an old store is
  released at eval's next batch flush. The flush starts at 256 MiB of outputs but waits for the oldest command
  buffer only once a newer one is queued behind it (the waited-for, the queued and the open buffer are all alive: up to
  about twice the limit with node-sized outputs), so 512 MiB is counted: at most `ceil(512 MiB / new store)` old
  stores are alive together (four of 128 MiB for the 4B growing past 65536 rows), never more than every layer's.
  `generate` reserves `prompt + max-tokens` before its first forward and estimates with
  `LlamaModel::kv_estimate_reserved`: the stores are allocated whole at their final size, nothing grows, the overlap is
  0 for caches that honor the hint (Qwen4 does not). `serve` reserves per request only `prompt + min(max_tokens, 512)`
  rows (never above `--ctx-size`), within its per-slot estimate;
- window mode with `KvUse::MultiTurn`: the rollback copies of a later chunked call (below), at most `W - 1`
  rows per layer, one page-rounded buffer per layer and chunk (on the CPU stream: the call's starting stores,
  held whole, exactly as allocated; a growth's old buffers are these). `generate` and `bench_long` pass
  `KvUse::PromptThenDecode` (one prompt call, then single-token steps): no later chunked call, no copies;
- model-defined SWA estimates cap the local backing and account for multi-turn rollback on
  Gemma 4, Muse Glimmer, and Inkling 2. The GLM-5 estimate includes latent backing, DSA
  indexer keys and pools, KDA state, and GLM Loop's temporary two-bank staging.
  [SWA estimate](fp-contract/kvcache.md#model-defined-swa-memory-estimates) ·
  [GLM-5 estimate](FP_CONTRACT_GLM5.md#runtime-kv-memory-estimate)
- prefill temporaries (exact attention; `--attn flash` reads the stores, packed rows included, and has
  none): in full q8 mode a multi-token call dequantises every cached row of a layer (dense K and V at the
  context); in window mode the call's key range (at most `S + W + chunk - 1` rows) is gathered dense, and its
  scores and probabilities run in blocks of at most 128 MiB each (one query row when a row is larger). A layer's temporaries live until eval's next flush after its attention, so
  `ceil(512 MiB / per layer) + 1` layers' are counted (three for the 4B in q8 at 100k), at most every layer;
- the attention scratch (full and q8-full modes): exact multi-row attention on the GPU runs its query rows
  in passes of at least 256 rows (fewer when the call has fewer, or when one buffer of the device's
  `maxBufferLength` holds fewer), with a [query heads, rows, keys] score block per pass:
  `max(512 MiB, 256 x heads x keys x dtype bytes)`, from the shapes and that fixed limit only. (`--attn
  flash`, in every cache mode it runs with, allocates only its split decode's segment partials, about 17 MB
  per layer at 128k for the 8B, and with a window only over the sink and window segments; the CPU stream one
  node's copies of q, k, v and its output, K and V over the stores' capacity.) With 32 query heads the score block
  is 32 KiB per cached key in f32 (GGUF models run in f32) or 16 KiB in bf16: for a 2048-token chunk at
  32k / 64k / 128k keys, 1.1 / 2.1 / 4.3 GB in f32 (0.5 / 1.1 / 2.1 GB in bf16), about 11% of the 8B's or
  the 4B's KV cache. Blocks count towards eval's flush (256 MiB, counted as 512), so one past 512 MiB is alone; smaller ones
  are counted as alive together until the flush (per prompt chunk, at most one per layer). A
  refused context names them ("attention buffers") in the error. Example: Qwen3-8B Q4_K_M (f32 KV),
  130k-token prompt in chunks of 2048: KV peak 43.3 GB (38.7 stored, 0.4 growth, 4.3 scratch; the weights,
  10.1 GB, come on top), measured 43.1 GB above the weights.

A chunked call is atomic: if a chunk fails (an out-of-range token id, or an out-of-memory during a chunk's
evaluation), the cache keeps its state from before the call, and a retry gives the same logits as a fresh
run. In window mode each chunk first saves the still-visible ring rows it will overwrite, so a chunked call
onto a cache that already holds context keeps up to `W - 1` extra rows per layer until it returns; on the
CPU stream (which never writes in place) it keeps the whole stores it started from instead. A call
that runs as one chunk (every decode step, and every call in full mode without `--prefill-chunk`) is not
atomic: `forward` extends the cache while building the lazy graph and the caller's evaluation computes the
new rows. If that evaluation fails, evaluate again (the pending rows are recomputed) or discard the cache.
This holds for hybrid decode steps too: the linear layers never update their state in place, so a re-run
sees the old state. A hybrid's multi-token call that runs as one chunk is different: `forward` evaluates it
(with the new linear states, which the logits do not depend on), so it is atomic like a chunked call: on
an error nothing changed, and calling `forward` again is a clean retry.

**KV bytes per token** (K + V, all layers; one stored row per token and KV head):

| Model | layers x KV heads x head_dim | bf16 | q8 | 32k context, bf16 / q8 | 128k context, bf16 / q8 |
|---|---|---|---|---|---|
| Qwen3-VL-4B | 36 x 8 x 128 | 147,456 B (144 KiB) | 78,336 B (76.5 KiB) | 4.8 / 2.6 GB | 19.3 / 10.3 GB |
| Qwen3-VL-30B-A3B (MoE) | 48 x 4 x 128 | 98,304 B (96 KiB) | 52,224 B (51 KiB) | 3.2 / 1.7 GB | 12.9 / 6.8 GB |

A window of W tokens with S sinks caps this at `S + W + chunk` rows per layer whatever the context:
for the 4B model with W = 32768, S = 4, chunk 512, 4.9 GB (bf16) or 2.6 GB (q8).

Against llama.cpp on the same GGUF file (Qwen3-8B Q4_K_M, 8k to 128k with YaRN): memory and
`kv_estimate` accuracy, prefill, decode at depth, needle retrieval, perplexity and bit-exactness are in
[LONG_CONTEXT_BENCH.md](LONG_CONTEXT_BENCH.md) (`examples/long_context.rs`).

**Measured** (M3 Ultra, 4B model; full table, MoE numbers and method in
[roadmap-history-capabilities.md](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log); `examples/bench_long.rs`, `examples/kv_quality/`):

| Context | full | q8 | window 32k + 4 sinks |
|---|---|---|---|
| 8k | 29.7 tok/s decode, 2.4 GB KV | 25.0 tok/s, 1.3 GB | 29.3 tok/s, 2.4 GB |
| 32k | 13.3 tok/s, 9.7 GB | 10.5 tok/s, 5.1 GB | 13.1 tok/s, 4.9 GB |
| 128k | 4.0 tok/s, 24.2 GB | 3.1 tok/s, 12.8 GB | 13.2 tok/s, 4.9 GB |

- **q8** halves KV memory but decodes 15-25% slower: decode attention here is bound by its
  sequential P·V chains, not by memory bandwidth, and dequantising lengthens each step. Quality
  against the bf16 cache: mean KL 4e-3 to 1.7e-2 nats per token, top-1 agreement about 97.8%,
  perplexity unchanged, but about 0.5% of positions change by more than 1 nat. Use it when memory is
  the limit. (`q4` is an experiment: perplexity 6.5 → 48.7.)
- **A window** keeps decode speed and memory constant however long the context; keys outside it are
  forgotten (window 1024 + 4 sinks: mean KL 0.15 nats, perplexity 6.48 → 7.14 on a 4k-token text).
- **Chunked prefill** bounds activation memory; it never changes the result. Full-mode prefill slows
  with the context, since each chunk attends to every cached key (Qwen3-8B Q4_K_M, chunks of 2048:
  280 tok/s to 32k, 100 tok/s to 128k; the 4B table above predates this and measured 40 tok/s at
  128k); window mode prefills the 4B at 128k at about 250 tok/s.

## Troubleshooting

- **"GGUF tensor ... is Q8_1: supported quantised types are ..."** (the same shape for `Q8_K` or an integer type): the file uses a quantisation
  type rustymetal does not read. Re-quantise with a supported type, e.g. with `examples/quantize.rs`
  or `llama-quantize ... Q4_K_M`, or see [ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities) for the remaining gaps.
- **The first run is slow, later runs are fast:** the first use of each fused-kernel pattern compiles
  it, and Metal caches compiled shaders on disk. The first run after an upgrade pays this again.
- **Output differs from llama.cpp:** compare with the same input ids. Use `--raw --add-special`
  against `llama-simple`, because some GGUF files ask for an EOS token to be appended. Remaining
  differences at near-tied logits come from llama.cpp's own arithmetic (half-precision matmul operands on Metal, int8 activations on its CPU backend; see [EVAL.md](EVAL.md)); our
  results are defined by [the contract](contract.md).
- **An unsupported RoPE scaling or architecture** is refused at load with a clear error, never run
  approximately. Model directories (`config.json`) support the `rope_type`s `default`, `linear`,
  `dynamic`, `llama3` (Llama 3.1-3.3) and `yarn` ([FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md)); GGUF files load `rope.scaling.type` `yarn` only for `llama`, `deepseek2`, `glm5next`, `gpt-oss` and `qwen3` (combined `scale_linear` / `rope_freqs.weight` refused); Phi-3/4 LongRoPE checkpoints (`rope_factors_{long,short}.weight`) are refused fail-closed. Positions stop at 1.6 million (the range of the RoPE tables).
- **Gemma 4, Muse Glimmer, and Inkling 2:** local attention layers use
  [model-defined SWA rings](fp-contract/kvcache.md#model-defined-swa-rings) by default.
  Global attention layers keep full K/V. A configured prefill chunk can increase ring capacity.
- **Mistral / Mixtral v0.1 and Phi-3 sliding window:** a Mistral, Mixtral or Phi-3 `config.json`
  whose `sliding_window` is non-null and smaller than `max_position_embeddings` (Mistral-7B v0.1:
  4096; Phi-3-mini-4k: 2047), or a `llama` (also `mistral3` / `ministral3`) or `phi3` GGUF file
  whose `{arch}.attention.sliding_window` is smaller than its `context_length` (the reference
  converter writes it for `phi3`, not for Mistral), loads
  and runs every layer windowed: position `p` sees keys `j` with `p - j < sliding_window`, in
  one-shot, chunked and cached decode, exact, flash and fast modes
  ([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md) §1.1). The GGUF reference ignores
  this key (it runs `llama` and `phi3` with full attention), so its output differs past the window.
  The default cache keeps every row. `--kv-window N` with `N <= sliding_window` and no
  `--kv-sinks` bounds it. Refused, because
  they would show keys the window hides: a wider `--kv-window`, `--kv-sinks`, `--kv-quant` without a
  `--kv-window`, and `serve --context-shift`. Qwen GGUF files (`qwen2`, `qwen3`, `qwen2moe`,
  `qwen3moe`, `qwen35`, `qwen35moe`) ignore `attention.sliding_window` and run full attention: HF
  treats their `sliding_window` as inactive unless `use_sliding_window` is set, which GGUF does not
  record (the reference runs them with full attention too). An active window elsewhere (Qwen2/3
  `use_sliding_window: true`, `layer_types` with
  `sliding_attention`, a GGUF `sliding_window_pattern`, a GGUF window on `qwen4exp` or the MLA
  architectures) is still refused at load. `--kv-window` alone is a cache-side window you opt into
  on any model.

## Bidirectional embeddings: BERT & `nomic-bert` (`rustymetal::bert`)

Bidirectional encoder models (`bert` and `nomic-bert` / `nomic_bert`) load from Hugging Face / `sentence-transformers` directories (`config.json`, `tokenizer.json`, `model.safetensors`, optional `1_Pooling/config.json` and `2_Dense/` projection) or single/quantised GGUF files (`BertModel::from_gguf`), paired with `Tokenizer` (`WordPiece` in `tokenizer.json` or GGUF `tokenizer.ggml.model = "bert"` / `"wpm"` phantom-space `▁` metadata; [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md)):

```rust
use rustymetal::{bert::{BertModel, Pooling}, gguf::Gguf, tokenizer::Tokenizer, Device};

let g = Gguf::open("nomic-embed-text-v1.5.Q8_0.gguf", Device::Gpu)?;
let tok = Tokenizer::from_gguf(&g)?;
let bert = BertModel::from_gguf(&g)?; // or BertModel::load("path/to/bert-dir", Device::Gpu)?
let ids = tok.encode("search_query: bit-exact Metal runtime", true)?;
let emb = bert.embed_truncated(&ids, Pooling::Mean, Some(256), true)?; // 256-D Matryoshka + L2 norm
```

The GELU follows the checkpoint: HF `bert` directories with `hidden_act: "gelu"` (or none) use the owned
`erf` GELU, `gelu_new` / `gelu_pytorch_tanh` / `gelu_fast` the `tanh` GELU, and **every GGUF `bert` file
uses the `tanh` GELU** (as llama.cpp does), so a GGUF conversion of an erf-GELU model differs slightly from
its safetensors original. `rustymetal serve -m <bert or nomic-bert model>` starts the separate encoder server
(`/v1/embeddings`, `/api/embed`, and cross-encoder `/v1/rerank`; [SERVE_REFERENCE.md](SERVE_REFERENCE.md#encoder-models)).

Compatible BERT-family checkpoints can also use a vision projector to embed
images, ordered video frame images, or WAV audio from the compatible projector. See [`rustymetal embed`](CLI_REFERENCE.md#rustymetal-embed)
and [the server input formats](SERVE_REFERENCE.md#multimodal-embeddings).

A BERT or RoBERTa / XLM-R checkpoint with a one-label classification head also reranks: `tok.encode_pair(query, document)`
returns the token ids plus type ids for one joint sequence (`BertProcessing` `[cls] query [sep] document [sep]`, types 0
then 1; `RobertaProcessing` and GGUF `roberta` / `xlm-roberta` `[cls] query [sep] [sep] document [sep]`, types all 0;
`TemplateProcessing` pair keeps each item's `type_id`), and `bert.relevance_score(&ids, &types)` returns the sigmoid of
the one logit (`pooler.dense → tanh → classifier` for BERT; `classifier.dense → tanh → classifier.out_proj` for
RoBERTa / XLM-R) via one `forward_with_types` per pair. `encoder.relevance_score(&ids, &types)` is the same through
`EncoderModel`; Gemma and T5 have no head.

For C11 (`include/rustymetal.h`) and zero-dependency Python `ctypes` (`import rustymetal`) embedding and causal-decoder APIs, see [capi.md](capi.md).
