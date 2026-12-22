# Changelog

All notable changes to rustymetal. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The
project is pre-1.0: a minor version may change flags and the Rust API (the C ABI only grows).

## [Unreleased]

### Added (models)

- Liquid AI LFM2-8B-A1B (`lfm2moe`; the dense `lfm2` layout too): gated short-convolution and q/k-normed RoPE attention
  layers with dense and sigmoid-routed MoE feed-forwards, the `lfm2` pre-tokenizer, GGUF only
  ([contract](docs/FP_CONTRACT_LFM2.md)). It runs on the Nemotron-H block machinery (two blocks per layer), so it
  shares its cache, prefix reuse and refusals (no LoRA, steering, speculative decoding or context shift). The chat
  template in the repository is a clean-room stand-in (the real one is under the LFM Open License). LFM2's Pythonic
  tool calls are not parsed yet: they come back as content.

### Added

- Fast-tier Gemma 4 decode (Slice 1, `ExecMode::Fast` only; `ExecMode::Exact` and zero weight mutation untouched): a pair-interleaved Q4_0 MoE decode kernel (`t1_moe_gguf_q40_{qmv,act}_nr2_sg{2,4}_<dt>`, `msl/fast/moe_q40_t1.metal`, `moe/fast_dispatch.rs`, chosen for Q4_0 unbucketed `rows < 32`, `K % 32 == 0`, `aux <= 1` and 16-byte-aligned contiguous activation rows; one lane per 32-element block with the non-cancelling `(q - 8)` order), fused MoE down-scale + combine + post-FFN RMSNorm (`Prim::FastMoeCombineRmsNorm`, `t1_moe_combine_rms_norm_<dt>_<wt>`, 1024-thread group per row, `e >= E` canonical quiet-NaN propagation), and fused Gemma 4 post-attention residual + shared-`u` pre-norms (`Prim::FastGemma4PostAttnNorms`, `t1_gemma4_post_attn_norms_<dt>_<wt>`, one 1024-thread group per row emitting packed `[r_in (F32) | u | h_mlp | h2]` with `inv_sqrt_d * router_scale` on the fly) — the last two in `msl/fast/norm_t1.metal` + `eval/fast_norm.rs`. Both fused norms are built only on GPU, for `D <= 4096` and at most `FAST_NORM_PAIR_MAX_ROWS` (16) rows (the post-attention pair also needs equal eps across its three norms); they run in single-slot and batched (`gemma4/batch_decode.rs`) Gemma 4 decode; profile labels are `t1_moe_gguf_q40_{qmv,act}`, `t1_moe_combine_rms_norm`, `t1_gemma4_post_attn_norms`. `spillcheck` lists the new pipelines (566 decode kernels, 564 without simdgroup bf16); tests in `crates/rustymetal/tests/gemma4_fast_decode.rs` (dispatch lock, `<= 3` ULP parity, massive-activation non-cancellation, `e >= E` NaN, silent fallbacks).
- Paged KV pool library primitive (`kvcache::PagedKvPool`, `KV_BLOCK_SIZE = 256`; `kvcache::PagedSeq` / alias `SeqBlocks`, `kvcache::BlockAllocator`, `kvcache::PagedWriteTx`; `Prim::KvAttentionPaged` and the `kv_paged_*` kernels in `kvcache.metal`; contract [fp-contract/kvcache.md](docs/fp-contract/kvcache.md)). Fixed-size physical blocks `[num_blocks, Hkv, block_size, D]` per layer with refcounted Copy-on-Write `fork` / `fork_prefix` / `truncate` and RAII `Drop` that returns every block to the free list; `begin_append` → `write_layer` → `commit` is a two-phase in-place transaction (`Prim::PagedKvCopyBlock` / `Prim::PagedKvWrite`, no full-pool copy) that refuses while external references to `k_pool` / `v_pool` are live and rolls back on drop or allocation fault. `try_attention_layer` / `try_attention_layer_batch` (`AttnImpl::Exact` only, no silent fallback to `gather_layer`) read through the block table and are 0-ULP `GPU == CPU == contiguous try_kv_attention` across dtypes, permuted block IDs, CoW forks, and ragged batched decode (`B >= 1`). `check_eligible` / `check_cache_eligible` / `for_model` fail closed with pinned `Error::Unsupported` strings for models or caches outside full-mode non-quantised KV (sliding window, per-layer attention, gpt-oss, Gemma 4, Muse, DeepSeek2, Nanbeige, chunked Llama 4, populated `mla_kv`, recurrent state, quantised or windowed caches: `"paged_kv: only full-mode non-quantised KV is supported"`). Tests: `crates/rustymetal/tests/paged_batch_decode/` (`paged_kv_core.rs`, `main.rs`), `kvcache::pool` unit tests. `serve` does not use it yet ([ROADMAP.md](docs/ROADMAP.md) Plan E).
- Weight-space patching CLI & harness (wsp-harness): new `rustymetal wsp` subcommand with two modes, documented in [CLI_WSP.md](docs/CLI_WSP.md).
  `rustymetal wsp auto-deloop --model <dir> --prompts <file> --budget <10|25|50>` runs greedy rollouts → n-gram loop detection → forward-only differential localization → an alpha-swept `WeightEditSession` candidate edit → T0 guards, all within the hard forward-pass budget, and writes `<out>/edits.json` (no weight tensors). Dense `F32`/`F16`/`BF16` safetensors only (Dense, `FeedForward::Moe`, Gemma 4 Dense + Parallel MoE); `.gguf`, quantised weights, attached LoRA and unsupported architectures are refused pre-load. Options: `--top-cols` (64), `--max-kl` (0.08), `--edit-kind project|scale`, `--target dense|attention|moe|auto`, `--layer-chunk` (2), `--corpus`, `--max-new-tokens` (128), `--seed` (0), `--out` (`.`), `--cpu`. Invalid flag values (`--budget` other than 10/25/50, `--top-cols 0`, non-finite or negative `--max-kl`, unknown `--edit-kind` / `--target`, `--layer-chunk 0`, empty prompts file) are refused before any model load (`exit(2)`).
  `rustymetal wsp verify-quant --base-bf16 <dir> --edited-bf16 <dir> --edits <edits.json> --base-gguf <file> --edited-gguf <file>` is a streaming T0 `f64` Edit-Delta SNR and delta-cosine verifier for post-edit GGUF exports: it reads only the `unique_edited` columns from safetensors and single quantised blocks from the GGUF via the unified 3D byte-stride offset, and prints JSON with `column_count`, `min_snr_delta_db`, `median_snr_delta_db`, `p05_snr_delta_db`, `min_delta_cosine`, `median_delta_cosine`, `outlier_flagged` and `passed` (`median_snr_delta_db >= 15`, no outlier, `median_delta_cosine >= 0.97`).
  C11/Python: `crates/capi` exports the `rx_wsp_*` `WeightEditSession` ABI (`rx_wsp_session_handle`, versioned `rx_wsp_edit_opts_t`, `RX_ERR_BUDGET_EXCEEDED = 7`, `rx_wsp_session_{new,free}`, `rx_wsp_{snapshot,rollback,commit,forwards_remaining}`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`; zero gradient/backward/VJP/optimizer symbols), one active session per model, strict lock hierarchy, pre-dispatch forward-budget enforcement, KV-cache epoch invalidation on apply/rollback/free, and poison-safe auto-rollback of open `rx_wsp_snapshot` frames on `rx_wsp_session_free`. Python: `rx.WeightEditSession(model, max_forwards=...)` with `forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, `edits_json()`. A closed-slot race guard adds `RX_ERR_INVALID_HANDLE` on a session slot closed concurrently. Tests: `crates/rustymetal/tests/wsp_harness.rs`, `wsp_real.rs`, `cli_refusals.rs`, `crates/capi/src/tests_wsp.rs`, `crates/capi/tests/c_and_python_wsp.rs`, `crates/capi/tests/c/wsp_session.c`, `crates/capi/tests/py/wsp_session.py`; contract [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md).
- Activation checkpointing for LoRA/DPO training: `LlamaModel::checkpoint_every` (`0` = off, default; `1`/`N` = recompute every `N` decoder layers in backward) is read by the Gemma 4, Muse-Glimmer and generic decoder loops, active only while reverse-mode tracing with an installed model-owned adapter and no KV cache. New CLI flags on `lora-train` and `dpo-train`: `--checkpoint-every N` (non-negative integer, default `0`), `--grad-checkpoint` (requests `1`), and `--low-mem` (now also implies `checkpoint_every = 1`); an explicit `--checkpoint-every N` (including `0`) always wins. The training preflight Phase B uses the resolved interval in `estimate_memory_for`. Loss and gradients are 0-ULP bit-identical to `checkpoint_every = 0` (reversed eval-root order frees each layer's replay before the next), and both CLIs' informational `estimate_memory` calls take the resolved interval. Also new: the query-row chunked exact `Prim::Attention` VJP (`ATTN_BWD_CHUNK_ROWS = 256`), the explicit `geglu` custom VJP (`gemma4::geglu`), the sequential DPO pair backward (`dpo::loss::pair_nll_sums`; with `checkpoint_every > 0`, `DpoTrainer::eval_batch_grad` runs forward-only NLLs then sequential chosen/rejected VJPs so the two sequences' checkpoint graphs are never live together; 0-ULP vs the joint trace, including SimPO and ORPO), and the `4x1` vs `1x4` gradient-accumulation band. Details: [FP_CONTRACT_GRAD_CHECKPOINT.md](docs/FP_CONTRACT_GRAD_CHECKPOINT.md).
- Transactional weight-edit sessions: `rustymetal::wsp::WeightEditSession` (`snapshot` / `apply` / `commit` / `rollback`, `applied_edits`, `edits_json`), `wsp::ops::EditOp` rounding, T0 `f64` differential locators (`wsp::locate`), and the zero-`unsafe` `copy_into` slice edits (`wsp::mutate`). `apply` pre-validates every target before mutating and `rollback` restores the model atomically, unwinding committed basis vectors in strict LIFO order. Details: [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md) §8.
- KV-cache shrinking: `KvCache::shrink_to_fit()` / `KvCache::shrink_to(rows)` copy the live rows `0 .. keep` layer-by-layer via the bit-carrier `take_rows` into standalone stores and release the replaced pre-shrink buffers past the `POOL` directly back to Metal (so freed bytes leave the process, not `alloc::cached_bytes()`), returning the net bytes released; `kvcache::shrink_estimate` / `kvcache::shrink_peak_bytes` predict the transient peak. MLA latent caches (`mla_kv`) fail closed with `Error::Unsupported`; linear-attention, Qwen4 QSA/MTP and Inkling 2 conv stores are untouched. Documented in [inference.md](docs/inference.md) and [fp-contract/kvcache.md](docs/fp-contract/kvcache.md).
- `spillcheck` (`cargo run --release -p kernels --bin spillcheck`): compiles every T1 decode kernel with `CompileOptions::fast_t1()`, creates its pipeline with non-null reflection, reads `usageFlags` bits 0/4 (`kernelRegisterSpill` / `kernelThreadInvariantRegisterSpill`) via the new `SpillFlags` and `Device::compute_pipeline_spill_flags`, prints one line per kernel, and exits 0 iff no kernel reports a spill bit (1 if any does, 2 on a tool error).
- Gemma 4 from Hugging Face BF16 safetensors (`model_type = "gemma4"` / `"gemma4_text"`, multi-shard `model.safetensors.index.json`): a new loader (`gemma4/safetensors.rs`) reads every tensor through the mapped windows as a zero-copy view, with per-layer SWA / global `k_eq_v` geometry and RoPE, the parallel Dense + MoE branch (strided zero-copy `experts.gate_up_proj` views), and fail-closed refusals for unsupported configs/tensors (PLE/mobile, KV sharing, `attention_bias`, non-`gelu_pytorch_tanh` activation, quantised tensors, ...). Mapped dense `Projections` stay `Separate` instead of being fused into an anonymous copy, and dense BF16 Gemma 4 models are accepted by `lora-merge` / `merge_attached` / safetensors export (BF16 tolerance, not 0-ULP; [FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md) §2.4, [FP_CONTRACT_LORA_MERGE.md](docs/FP_CONTRACT_LORA_MERGE.md) §3). `SafeTensors::open` prints a `warning: ... not mapped ... copied into anonymous memory` line to stderr when a file cannot be mapped.
- `rustymetal serve --mtp-p-min P` (default `0.0`, off; per-model `mtp_draft_p_min` in `--models-config`, `[0, 1]` validated at startup): stops an MTP draft before appending a logit-backed draft token whose raw pre-mask top-1 probability (`exp(max(x) - logsumexp(x))`, `mtp::draft_top_prob`) is below `P` — strict `<`, so a token equal to `P` stays; grammar-forced tokens have no logits and stay; `0.0` skips the probability path so drafts are unchanged. Single-slot MTP path for the Qwen4, DeepSeek2 and GLM-5 heads (`mtp::pick_draft_token_with_arrays` → `below_mtp_p_min`); the batched Qwen4 `B >= 2` path (`propose_draft_batch`) does not read it. Documented in [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#speculative-decoding), [SERVE_ROUTER.md](docs/SERVE_ROUTER.md), [inference.md](docs/inference.md#multi-token-prediction-mtp-speculative-decoding).
- Training peak-memory preflight (`rustymetal::preflight`, zero-subprocess FFI probes in `crates/metal` (`sys::{sysctl_u64, vm_statistics, peer_memory_hogs}` + `Device::current_allocated_size`)): `lora-train` and `dpo-train` check Phase A (header/metadata weight bytes × page/mmap multiplier + Metal pool cap) before loading weights and Phase B (`estimate_memory()`, now backward-aware with `checkpoint_every: usize` and `estimate_memory_for(..., TrainShape)` — activation-checkpoint bounds, AdamW `20 × trainable_params`, chunked-logit `128 × vocab × 20` bytes, `alloc::max_cached_bytes()`, and a 2× weight multiplier for `--no-mmap`/non-16 KiB pages) after loading. Verdicts are Refuse/Warn/Pass against the effective Metal wired limit (`iogpu.wired_limit_mb` or `recommendedMaxWorkingSetSize`) and host RAM/reclaimable memory, with deterministic stderr diagnostics, a fix suggestion (`sudo sysctl iogpu.wired_limit_mb=86016` on a 96 GiB Mac), and the pinned peer-scan EPERM note. New flags: `--skip-preflight` (override a refusal and continue), `--preflight-only` (print the report and exit, `--out` optional), `--trace-peak-mem` (100 ms Metal allocation + `vm_statistics` sampler printing `preflight: peak-mem trace: ...` after step 0); `--cpu` checks host limits only and `--help` never probes. API: `preflight::{assess, render, render_preflight_only, override_line, probe, probe_cpu, Need, Facts, Report, Level, PeakMemTracer, estimate_weight_bytes}`.
- Weight-space patching (WSP) primitives as a library module, `rustymetal::wsp` (`crates/rustymetal/src/wsp/`): a pure-Rust CPU path using the owned `reference::rope::{exp_f64, ln_f64}` and `reference::ops::sqrt_f64` and fixed ascending index accumulation (zero platform libm; tests in `tests/wsp_loop_detect.rs`). `loop_detect::detect_loop` finds the earliest consecutive n-gram repetition loop (`LoopConfig { min_period: 1, max_period: 64, min_repeats: 3 }`; a fixed `(4, 4, 3)` config is bool-equivalent to `abliterate::verify::has_repetition_loop`, and `hit_token_limit` is a separate soft signal). `miner::mine_contrastive_spans` mines loop-onset vs. clean spans with bounded, deterministic per-rollout query positions (`MineConfig` defaults: `min_span_tokens` 4, `max_clean_spans` 64, `max_queries_per_span` 8, `max_query_positions` 64, `include_clean_prefixes` false; an empty contrast class is refused with `miner::EMPTY_CONTRAST_CLASS_ERR`). `guards` holds the T0 acceptance checks and their defaults (`DEFAULT_MAX_KL` 0.08, `DEFAULT_MAX_PPL_REL_CHANGE` 0.01, `DEFAULT_MAX_NLL_DRIFT` 0.35, `DEFAULT_MIN_ROUTER_JACCARD` 0.80, `DEFAULT_MAX_ROUTER_TV` 0.10, `DEFAULT_MAX_ROUTER_D_JS_NATS` 0.015): `kl_divergence_logits_t0`, `check_kl_guard_t0`, `ppl_from_mean_nll_t0`, `check_ppl_guard_t0`, `check_loop_rate_guard`, `base_nll_drift_t0` / `base_nll_drift_from_slices_t0`, `moe_router_drift_t0` (top-k Jaccard, TV, Jensen-Shannon divergence in nats), `ppl_chunk_forward_count`, `GuardForwardCost` and `evaluate_guards` (accepts iff every provided guard passed). Its `f64` guards are T0 host code (owned transcendentals, fixed accumulation order); there is no `reference` twin. The WSP probe contract is [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md). The `rustymetal wsp` CLI and the C11/Python `WeightEditSession` harness landed later, above.
- WSP Exact-tier probes (`rustymetal::steer`, `crates/rustymetal/src/steer/probes.rs`, `docs/FP_CONTRACT_WSP.md`): `LlamaModel::attention_weights_at` (post-softmax `[H, Q, T_k]` weights with 256-aligned SWA key slicing, `AttentionWeightsTap { layer, head_dim, num_kv_heads, key_offset, weights }`, `None` at `Mixer::Linear` layers, per-layer `ATTN_PROBE_MAX_BYTES` 512 MiB cap) and `LlamaModel::mlp_activations_at` (pre-`down` / pre-`down_exps` activations as `MlpActivationKind::{Dense, Moe, Gemma4Parallel}`, optional `token_positions` gather). Both force `MatmulImpl::Exact` / `AttnImpl::Exact` independent of `exec_mode`, stream in `O(L)` compute via `max_layers_per_pass` (0-ULP identical for any `>= 1`), early-exit right after the last tapped layer, and refuse fail-closed (`Error::Unsupported` on `check_tappable()` architectures, `llama4`, `gpt_oss`, `muse`, and Gemma 4 image inputs; `Error::InvalidArgument` on empty tokens, `max_layers_per_pass == 0`, out-of-range layers, empty/unsorted/duplicate/out-of-range positions, or the attention cap). Gemma 4 attention/MLP probing uses `gemma4::probes`. `LlamaModel::pre_mlp_states_at` is now `pub` and supported on Gemma 4 (previously refused with `Error::Unsupported`; `muse` and `gpt_oss` stay refused): it returns `h_mlp = post_attn_norm(u)` and forces the non-fused Exact path. `Gemma4MoeBranch::route_tokens` computes top-k routing from the post-attention residual `u` (not `h_mlp`). Tests: `tests/wsp_probes/`.
- Cross-encoder reranking on the encoder server: `POST /v1/rerank` (`/rerank`) for BERT and RoBERTa / XLM-R checkpoints,
  with `Tokenizer::encode_pair` (`BertProcessing`, `RobertaProcessing`, `TemplateProcessing` pairs with type ids; GGUF
  `bert` / `roberta` architectures) and a one-label `ClassHead` on `BertModel` (`pooler.dense → tanh → classifier`, or
  `classifier.dense → tanh → classifier.out_proj`), scored as sigmoid of the one logit with one `forward_with_types` per
  `(query, document)` pair. `relevance_score` stays in `[0, 1]`; a non-empty `instruction`, a checkpoint with no
  one-label head, and Gemma or T5 answer `400`. The decoder `/v1/rerank` path is unchanged. GGUF `cls` / `cls.output`
  load as the head (`{arch}.classifier.output_labels` gives `num_labels`). Details: [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#encoder-models).
- HF → GGUF tokenizer metadata for WordPiece and Unigram `tokenizer.json` (`hf_to_gguf::tokenizer_gguf_metadata`, also used by `convert_hf_dir` for its supported architectures): `hf_to_gguf` dispatches on `model.type`; BPE keeps the gpt2 path and pre-tokenizer fingerprint, WordPiece writes GGUF `"bert"`/`"wpm"` (`▁` phantom-space pieces, `##` continuations rewritten) and Unigram writes GGUF `"t5"` (scores, precompiled charsmap, space flags), round-tripping through `Tokenizer::from_gguf`. Settings the GGUF loaders cannot match are refused: WordPiece null/NFC normalizers, `clean_text=false`/`handle_chinese_chars=false`, non-punctuation pre-tokenizers; Unigram `byte_fallback`, NFC/NFD/NFKC/NFKD/Strip/Prepend normalizers, non-space-collapse `Replace`, other pre-tokenizers; tokenizer models outside BPE/WordPiece/Unigram. Tokenizer conversion stays metadata-only (no encoder tensors yet); a sentencepiece `tokenizer.model` beside a BPE `tokenizer.json` is still refused.
- DPO reference NLL cache (`rustymetal dpo-train --cache-ref-logprobs FILE`, `--rewrite-ref-logprobs`): loads a fail-closed `*.safetensors` cache of the frozen base model's per-pair `ref_nll_w` / `ref_nll_l` (`F32 [N]`, `pi_ref = "base"`) so `dpo-train` skips the per-step `DetachedRefGuard` reference forward, or computes and atomically saves it once (`format = "rustymetal.dpo-ref-nll"`, `version = "1"`). The key covers `num_pairs`, `dataset_sha256`, `pairs_sha256`, `delimiters_sha256`, `tokenizer_sha256`, `base_model_sha256`, `init_adapter_sha256`, `pad_id` and `pi_ref` (all streamed in 1 MiB chunks, content-only — no mtime or path), plus a per-pair `pair_sha256` tensor; any schema, version, dtype, shape, finiteness or digest mismatch fails closed with `Error::InvalidArgument` or `Error::Format` — no silent recompute, live fallback or overwrite. Both flags are refused before load with `--loss simpo\|orpo`; `--rewrite-ref-logprobs` requires `--cache-ref-logprobs`. Trainer API: `DpoTrainer::with_ref_cache(ref_w, ref_l)` validated to `Dpo`-only, `F32 [N]`, same device as the model and finite, selected per pair by `step_batch_indexed` / `accumulate_indexed` / `step_accum_indexed` (the unindexed `step_batch` / `accumulate` / `step_accum` / `step_pair` fail closed once a cache is installed). Details: [FP_CONTRACT_DPO.md](docs/FP_CONTRACT_DPO.md#4-reference-nll-cache-cache-ref-logprobs) and [CLI_REFERENCE.md](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags).
- Dual-lane blocking HTTP ingress across single-model, multi-model router, and bidirectional encoder servers (`serve/ingress.rs`): a dedicated control lane keeps `/health`, `/metrics`, `/v1/models`, `/slots`, and router lifecycle endpoints responsive behind saturated SSE streams; generation workers size to `total_slots + max_queue_depth` (lifting the 32-worker cap) with endpoint-native `429 Too Many Requests` + `Retry-After: 1` backpressure; blocking `listener.accept()` with loopback-safe shutdown wakeup replaces the 5 ms poll; whole-request `408 Request Timeout` read deadlines guard headers and body.
- T1 Fast-tier flash prefill support for symmetric `AttnMask::BidirectionalWindow` (`|i - j| <= half_window`, tile-skipping on both sides) across `D ∈ {64, 128, 256, 512}` (`flash_attn_t1.metal`, `flash_attn_wide_t1.metal`), with `ExecMode::Fast` encoder attention routed to it for ModernBERT and EmbeddingGemma (`ExecMode::Exact` stays on the T2 0-ULP path).
- GGUF quant types `NVFP4` (ggml type 40: UE4M3 scale per 16 weights, E2M1 nibbles; the file's F32 `<name>.scale` tensor
  is folded into the planes at load, `.input_scale` is not needed without activation quantisation), `Q1_0` (41),
  `Q2_0` (42) and `PTQ1_0` (143, ternary, group 128): CPU reference, exact GPU kernels (0 ULP against it and against
  ggml 1.3.0's `dequantize_row_*` hashes), `ExecMode::Fast` fused GEMM, decode matvec and MoE kernels, and encoders
  that match ggml's `quantize_*` byte for byte (`rustymetal quantize --tensor-type` takes `Q1_0`, `Q2_0` and `PTQ1_0`;
  `NVFP4` is refused there because a written file would lack the `.scale` tensors). `Q1_0` is stored as 2-bit codes in
  memory. See [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md).

### Changed

- Fast-tier GGUF `BK = 64` tiles dequantise through a new `T1DeqTile<F, BK>` policy (`gguf_policies_t1.metal`, wired into all four `BK = 64` callers: `t1_gguf_mm`, `t1_gguf_mm16_act`, `t1_gguf_mm16_sk`, `t1_moe_gguf_mm`). The `<T1GgufQ6K, 64u>` specialisation caches the 210-byte super-block across `(k0 & 127u) == 0u` and `64u` (`530 -> 210` bytes per super-block, no global loads on the second half, 0-ULP bit-identical `Bs`); every other format and `BK` keeps the per-16-element path. Q6_K decode (`gguf_q6k_t1.metal`) reads `packed_ushort4` through `as_type<uint2>` and pairs `(t = 0, t = 2)` before loading `ql1` for `(t = 1, t = 3)` with `-32.0f` still applied before each `dot`, and `t1_q6k_act` takes a uniform `row_stride_u` (`spillcheck` reports `kernelRegisterSpill = 0` for all `t1_gguf_q6k_*` pipelines). Tests in `tests/q6k_mapped.rs`: `q6k_t1_bk64_tiles_splitk_and_odd_boundaries_match_t2_and_are_deterministic`, `q6k_t1_moe_mm64_and_split_views_match_t2_and_are_deterministic`, `q6k_t1_decode_qmv_act_zero_weight_and_eof_bounds`.
- Q6_K weights are stored verbatim as the file's 210-byte blocks (105 LE `u16`s per 256-element super-block — `ql[128]`, `qh[64]`, `scales[16]`, `d` f16 — in a `Dtype::F16` raw bit-carrier, 6.5625 bpw) instead of a 212-byte repacked row; `GgufFormat::verbatim()` is now true for Q6_K and `GgufFormat::qs_dtype()` returns `Dtype::F16` for it. Mapped Q6_K tensors are used in place from the file via `FileImage::u16_view` (4-byte start alignment; `try_split_expert_rows` / odd-row views fall back to an owned `Prim::Copy` when `(offset * 2) % 4 != 0`), eliminating the Q6_K repack copy (Mistral Small 4 `down_exps` 31 GB; ~87% of owned expert bytes on Qwen4 UD-Q6_K_XL). T2 `RxQRead<RxGgufQ6K>` and T1 `T1QRead<T1GgufQ6K>` read 2-byte-aligned `packed_ushort2/4` (`PER = 4`); the T1 decode kernel (`gguf_q6k_t1.metal`) uses a quarter-per-lane, zero-shuffle `packed_ushort4` schedule. Every T2 hash in `tests/quant_layout.rs` is bit-identical (0-ULP); mapped tests in `tests/q6k_mapped.rs`. Layout: [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md), [MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md), [fp-contract/quant.md](docs/fp-contract/quant.md).
- Fast-tier dense `M in 2..=8` matmuls with K-contiguous weights run a new multi-row K-parallel GEMV (`dense_mv_t1.metal`: `t1_dense_mv_kc_m4_*` for `M in 2..=4`, `t1_dense_mv_kc_m8_*` for `M in 5..=8`; BN = 8 columns, 128 threads / 4 simdgroups, one weight `vec4` load reused across up to `MR` activation rows, `simd_sum` over lanes) before the GEMM paths, on f16 / bf16 / f32 operands (5 dtype tags) with 4-aligned strides/offsets and `K % 8 == 0`. Ultra-narrow `N` with `M >= 4`, `ceil(N / 8) * batch < 32` and `K >= 2048` still yields to split-K `t1_dense_mm16_sk` (`MV_MR_SPLITK_MAX_TGS`, `MV_MR_SPLITK_MIN_K`). Exact tier unchanged (`docs/FP_CONTRACT.md`); tests `t1_dense_mv_kc_mr_matches_t2_exact_and_is_deterministic`, `t1_dense_mv_kc_mr_dispatch_boundaries_locked`.
- MTP drafting schedules its draft step as one command buffer (`eval::eval_single_cb`, `submit_dispatches = BATCH_MAX_DISPATCHES`, so no mid-graph `SUBMIT_DISPATCHES` splits while the `BATCH_MAX_BYTES` / `BATCH_MAX_DISPATCHES` flush caps stay); all 6 `crate::eval` calls in `mtp::pick_draft_token_with_arrays` use it. Qwen4 `propose_draft_batch` collapses the per-row `row.try_argmax(-1)` into one multi-row `lg.try_argmax(-1)` + one bounds-checked readback (`read_batched_argmax`, `full_logit_rows` kept only for `DraftMaskPlan::Multiple` fallback), and greedy `DraftMaskPlan::Multiple` takes a GPU `try_argmax(-1)` fast-path that skips the CPU logit readback when `p_min <= 0` and the top-1 token is grammar-allowed. Bit-identical (`to_bits()` tests: `eval_single_cb_packs_over_64_dispatches_into_one_cb_bit_exact`, `eval_single_cb_keeps_byte_flush_cap`, `multi_row_argmax_single_cb_matches_per_row_bit_exact`, `pick_draft_token_multiple_fast_path_matches_masked_argmax_bit_exact`).
- `rustymetal generate --fuse-adapter DIR` loads a PEFT / Unsloth / rustymetal LoRA adapter and merges it into the dense float weights at load (`LoraAdapter::load_into` then `merge_attached(model, None)`): each weight keeps its dtype, `model.adapter` stays `None`, and quantised bases are refused fail-closed by the dense-float merge check. Refused beside `--adapter` or `--mtp K > 0`. Tests (`tests/lora_fuse.rs`) pin bit-identical output versus `--adapter` / a merged checkpoint, an `f32` row gap `<= 1e-5`, the CLI refusals, and the quantised-base refusal.
- Qwen3 GGUF files with YaRN `rope.scaling` metadata load and run: `qwen3.rope.scaling.type = "yarn"` resolves to `Scaling::Yarn` (defaults beta 32/1, `truncate`, attention factor `yarn_mscale(factor, 1)`), so Ternary-Bonsai-1.7B (factor 4 from an 8192 context) loads instead of being refused like before. Qwen3 joins the existing YaRN allowlist (`llama`, `deepseek2`, `glm5next`, `gpt-oss`); combined `rope.scale_linear` / `rope_freqs.weight` still refuse, as do Qwen3Moe, Qwen2 and Qwen3.5. See [FP_CONTRACT_ROPE.md](docs/FP_CONTRACT_ROPE.md).
- Mapped GGUF and safetensors weights are page-aligned mmap windows (`HostMem::map_file_range`), each at most `min(maxBufferLength, 8 GiB)` and cut so a tensor that fits never straddles a window. Views use buffer-local offsets, so a tensor past the first 8 GiB of a file stays in place instead of being copied. The cap is 2·(2^32 − 1) bytes (was 2^32 − 1 words = 16 GiB): it is the largest page multiple that keeps a buffer-local element index in `u32` for 1-, 2- and 4-byte elements, so a BF16/F16 tensor past 8 GiB is now viewed in place rather than silently copied ([MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md)).
- Qwen4 `per_layer_token_embd.weight` (the ~20 GiB `Q8_0` PLE table) is slice-read under `--no-mmap` and on hosts without a read-only map: only the table's own bytes are read into an owned buffer (`offset` 0), never the whole shard, with rows bit-identical to the mapped table (`crates/rustymetal/src/qwen4/ple.rs` tests). The table's byte range is validated against the file before anything is mapped or allocated (a range past EOF is `Error::Format`), `--prefetch` skips the tensor itself — `PleTable`'s `RAM >= 3x` warmup gate decides its residency — and advises only the shard's prefix and suffix around it. See [MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md).
- Fast-tier gpt-oss MoE decode fuses `gate`/`up` expert biases + clamped `swiglu_oai` (`aux == 2`) and `down` expert bias (`aux == 1`) into `t1_moe_gguf_[bucket_]qmv[_act]` (Exact tier untouched); Inkling 2 decode (`t <= 4`) now routes onto split-K `t1_attn_rel_sink_decode` under `ExecMode::Fast`. The split-K rel-sink decode kernel (`rel_sink_attn_t1.metal`, `Tq <= 4`) is head-grouped and register-blocked: `G_BLK` query heads share a tile (`8` / `4` / `2` for `D = 64` / `128` / `256`) with two keys per lane in flight, and the split count follows the group count (`g_tiles = (H / Hkv).div_ceil(G_BLK)`, `splits = (vis / 64).clamp(1, (512 / groups).clamp(2, 64))`, dispatch `(splits, groups, 1)` then the reduce kernel). For `D = 64` each head's online-softmax scalars are kept in lane `g < G_BLK` and broadcast by `simd_shuffle`, so `spillcheck` reports `kernelRegisterSpill = 0` for all 18 `t1_attn_rel_sink_decode*` pipelines. Tests: `t1_rel_sink_decode_head_groups_tails_and_tq_match_t2_exact`, `t1_rel_sink_decode_8k_context_odd_vis_and_determinism` (`tests/fast_t1_moe_attn/rel_sink.rs`).
- A GGUF file with `prism.hadamard.*` metadata (PrismML's Hadamard-folded weights, whose matmul inputs are rotated) is refused
  at load with `Error::Unsupported`; it used to load as a different, broken model.
- Benchmark harness (`examples/bench_matrix`, `scripts/bench_matrix.py`): `--kv-dtype auto` resolves after load to the
  model's activation dtype when that is `f16` / `bf16`, else `f16`, and the load `RESULT` line prints the resolved store
  as `kv_dtype=<name>` (`scripts/bench_matrix.py rx` now defaults to `auto`; a BF16-embedding GGUF refused a hardcoded `f16`
  store). The script records `kv_dtype_resolved` in the result JSON, keys `f16` and `auto` alike as `rx`, drops the
  hardcoded `--kv-dtype f16` from the `spec` serve command, and strips the `/usr/bin/time -l` footer before truncating a
  failed run's stderr (the truncation used to keep only the footer, hiding the child's error).

### Fixed

- Benchmark harness `--attn auto` (`examples/bench_matrix`, `scripts/bench_matrix.py`): the example resolves `auto`
  after load to `flash` when `LlamaModel::low_mem_flash` holds (standard GQA, `head_dim <= 512`) and `exact`
  otherwise (Qwen4 QSA, Llama 4, Gemma 4, Inkling 2), prints the resolved implementation on the `RESULT kind=load`
  line as `attn=<exact|flash>`, and drops the `Gguf` handle right after `load_model_with`. The script's `rx` defaults
  `--attn` to `auto` and records `attn_resolved` in the result JSON; an explicit `--attn flash` on Qwen4 still fails
  closed with the QSA `Unsupported` error. Tests: `tests/bench_matrix_auto.rs` (`attn_auto_mapping`,
  `attn_auto_resolves_to_flash_on_standard_gqa`), `tests/qwen4/split_gguf.rs`
  (`qwen4_skip_mtp_and_bench_matrix_attn_auto_is_exact`), `scripts/test_bench_matrix.py` (`AttnAuto`).
- Qwen4's `blk.<n>.nextn.*` MTP head now honours `GgufLoadOptions::skip_mtp` (the whole Qwen4 `mtp_layers` count is
  dropped, so `--mtp 0` / `--no-mtp` and `--draft-model` no longer map the head's weights or count them in
  `LlamaModel::weight_bytes`), matching the DeepSeek2 / GLM branches (`gguf/model.rs`).
- `filemap::plan_windows` drops spans whose page-aligned length exceeds the window cap: no window can hold them
  (`locate` returns `None` and the caller copies them), so they no longer allocate an unused Metal buffer. The cap
  stays `window_cap(max_buffer)`, so the rule is cap-generic and >cap single-tensor shards plan no window at all.
  Test: `filemap::tests::a_span_longer_than_the_cap_plans_no_window`.
- Fixed catastrophic cancellation on massive activations over zero weights in the T1 interleaved `Q4_K`, `Q5_K`, and `Q6_K` decode kernels (`gguf_q4k_t1.metal`, `gguf_q5k_t1.metal`, `gguf_q6k_t1.metal`), reducing max relative error from `1.6e-5..3.2e-5` to `~2.1e-8..2.6e-8` (T2 untouched).
- Fixed `fast_rel_sink.rs` decode vector-load alignment gate to check `EPT = D / 32` (`2/4/8`-element alignment for `D = 64/128/256`) and row-major `q`/`rt`, and dropped its unnecessary `simdgroup_f16_f32` gate on the `simd_sum`-only decode path.
- Single-model `serve` shutdown now fails the requests active on a slot with `503 server is shutting down` instead of dropping their reply channel and mapping to `500` (`scheduler channel closed unexpectedly`); it matches the router coordinator's shutdown path. Tests: `tests/serve_shutdown.rs` (`shutdown_answers_active_slot_with_503_never_500`, and the queued-jobs test now covers the active request).

## [0.4.0] - 2026-12-20

The first release since v0.3.1: new model families, vision input, tool-call parity with llama-server, quant
layouts and a benchmark matrix against llama.cpp.

### Added (models)

- Kimi-Linear (`kimi_linear`): MLA plus KDA linear-attention decoder with a sigmoid-gated MoE, the `kimi-k2`
  pre-tokenizer and the Kimi tool family; GGUF only. The chat template text is Moonshot's MIT-licensed one, kept with
  its notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- NVIDIA Nemotron-H (`nemotron_h` / `nemotron_h_moe`: Nemotron-3 Nano 30B-A3B): Mamba2 scan kernel, hybrid
  Mamba2 / NoPE-attention / squared-ReLU MoE decoder, GGUF only ([contract](docs/FP_CONTRACT_NEMOTRON_H.md)).
- Nanbeige4.3-3B (`nanbeige`): a Llama decoder whose 22 blocks run twice with shared weights (44 KV slots, the
  final norm between loops), GGUF only ([contract](docs/FP_CONTRACT_NANBEIGE.md)). The SentencePiece tokenizer now
  honours `tokenizer.ggml.metaspace.prepend_scheme = first` (no dummy `▁` after a special token).
- MiniCPM5-15B-A2.5B (`minicpm5_moe`): gated-attention MoE decoder (sigmoid routing, shared expert, dense first block),
  the `minicpm5` pre-tokenizer and the `<function name=..><param name=..>` tool family ([contract](docs/FP_CONTRACT_MINICPM5.md)).

### Changed

- Decode and prefill speed (Fast tier, Exact unchanged): Qwen4 prefill about 1,440 to 1,500 tok/s (split-K narrow GEMMs,
  4-column GatedDeltaNet scan), Muse norm-pair and attention-gate fusions, Gemma 4 norm-pair fusion, GLM-4.7-Flash
  decode +15 to 29% from one-row dense matvec kernels. Measured against llama.cpp in
  [PERFORMANCE_MATRIX.md](docs/PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](docs/QUANT_MATRIX.md); prefill is still 0.68 to 0.80 of llama.cpp.
- Mapped weights: Q4_K tensors stay zero-copy mapped from the GGUF file ([MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md)).
- KV cache grows in 4096-row steps with a per-request reserve hint (`serve` bounds it by the context size), which
  removes the first-long-prompt growth stall.
- MLA decode attention (GLM-4.7-Flash, DeepSeek, Mistral Small 4) runs a `simdgroup_matrix` kernel in Fast mode
  (`tq == 1`, f16 latent, or bf16 on Apple9+, `dk` and `dv` multiples of 64): GLM-4.7-Flash about 52 -> 56 tok/s at 8k and 27 -> 36 at 32k
  of context (from 4096 visible keys; shorter contexts keep the scalar kernel). Its bits differ from the previous Fast kernel; Exact is unchanged. `RUSTYMETAL_MLA_SCALAR=1` restores the old kernel.
- A reasoning thought (`<think>` / `[THINK]`) no longer ends with the whitespace before its close tag or the
  call that ended it, and an answer that begins with a Qwen-XML tool call has no blank `content`.

### Breaking changes

- Rust API: `hf_to_gguf::ConvertOptions` gained the field `on_tensor: Option<TensorHook>`. Code that builds the
  struct literally must add `on_tensor: None` (or use `ConvertOptions::new`).
- `rustymetal quantize` now writes the output beside its destination and renames it into place; it refuses a
  directory, an input file, a missing directory or an unwritable target before reading any model. A run that
  used to overwrite a file in place now fails fast.
- Flag combinations that were silently ignored are now refused (`generate`, `serve`; router modes refuse
  single-model flags). Scripts that passed ineffective flags see an error instead of a quiet no-op.
- `serve` refuses `--lora` where it is not applied, and
  trainers refuse architectures that have no adapters at construction rather than later.
- Quantised output is re-pinned to the 1.2.0 reference (GGUF encoders compute in plain IEEE `f32`; 4-dim tensor
  infos are written like the reference): files re-quantised with 0.4.0 can differ byte for byte from ones written by 0.3.1.
- No CLI flag was removed or renamed since v0.3.1 (checked by diffing every subcommand's `--help`); the C ABI
  header only gained symbols (sampler chain, LoRA adapters, `ExecMode`).

### Added

- **Vision input (`--mmproj`)** for Qwen4, Gemma 4, Mistral Small 4 (`pixtral`) and Muse Glimmer 1.5, in `serve`
  (OpenAI `image_url`, Anthropic `image`, Ollama `images`, Responses `input_image`; up to 16 images, 256 MiB media
  budget, never persisted) and `generate --image`; per-model `mmproj` in the router (`-m ALIAS=PATH,mmproj=PATH`
  or the `mmproj` key of `--models-config`); `--image-min-tokens` / `--image-max-tokens`. Zero-crate JPEG
  (baseline + progressive), PNG, GIF, BMP and WebP (lossy + lossless) decoders ([VISION.md](docs/VISION.md)).
- **Models:** Mistral Small 4 119B-A6B (`mistral4`, with HF to GGUF conversion), Muse Glimmer 1.5 (1M context,
  `reasoning_effort` levels), gpt-oss (`gpt-oss` GGUF, MXFP4, Harmony template; 20B and 120B files checked against llama.cpp, [EVAL.md](docs/EVAL.md)), Llama 3.1
  `rope_freqs` GGUFs, Mistral / Mixtral / Phi-3 sliding windows, GLM-5 Next and Mistral 3 (YaRN + Tekken), the
  encoder family (RoBERTa, ModernBERT, Jina v2, NeoBERT, EuroBERT, EmbeddingGemma, T5; `rustymetal embed`,
  `/v1/embeddings`), MTP drafting for DeepSeek2 / GLM / GLM-5.
- **Tool calling parity with llama-server:** Gemma 4, DeepSeek, GLM, Mistral (Nemo / v0.3 lists with call ids,
  Ministral 3 / Devstral / Small 3.2 / 4), Muse Glimmer ATEM and Inkling 2 formats, `parallel_tool_calls`,
  `tool_choice` `auto` armed on the same triggers as llama-server (token-checked), `[THINK]` reasoning channel,
  llama-server-compatible `finish_reason` and usage chunk ([SERVE_TOOLS_PARITY.md](docs/SERVE_TOOLS_PARITY.md)).
- **Serving:** multi-model router (`-m ALIAS=PATH`, `--models-config`, `--memory-budget`, lifecycle, weighted
  scheduling, telemetry; [SERVE_ROUTER.md](docs/SERVE_ROUTER.md)); OpenAI Responses API; logprobs, `logit_bias`,
  `/tokenize`, `/detokenize`, `/apply-template`, `--metrics`; draft-model and batched n-gram speculative decoding;
  slot save / restore, `--cache-disk`, `--context-shift`; runtime multi-adapter LoRA (`--lora`, `--lora-scaled`,
  `/lora-adapters`) and control vectors; `--slots auto`, `--profile`, `--coop-prefill-chunk`, continuous piggyback
  prefill + decode; the router reports ready only after its preloaded models attach.
- **Quantisation:** streaming HF safetensors to GGUF to quantised output in one pass (no intermediate file),
  `q4_1`, `q4_k_s`, `q3_k_l`, `mxfp4_moe`, `--tensor-type[-file]`, `--leave-output-tensor`, `--output-tensor-type`,
  `--token-embedding-type`; loading `MXFP4`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`; Gemma 4 `imatrix`.
- **Steering and abliteration:** the `rustymetal abliterate` subcommand (probe, steer, lora, excise, verify; five
  direction estimators, MoE expert-granular surgery, KL-constrained auto-select) and steering on gpt-oss and
  DeepSeek2 ([CLI_STEER.md](docs/CLI_STEER.md)).
- **LoRA:** GGUF LoRA adapters name their modules in `target_modules`, shared-expert tensors load from GGUF
  adapters, mixed ranks survive `save_peft`; native batched decode with an active adapter.
- **C ABI / Python:** sampled generation, LoRA adapters and `ExecMode` in `librustymetal_capi` and the `ctypes`
  package; stale-KV and poisoned-model recovery checks.
- **Speed (Fast tier):** split-K and vectorised T1 kernels for GGUF / MoE GEMM, flash attention up to head dim 512,
  T1 split-K decode attention at any key count, batched MTP and GatedDeltaNet rollback, 2.8x faster load of a 109B
  model (inline repack on a parallel pool), non-absorbed MLA prefill.
- **Q4_K, Q5_K and Q6_K interleaved row layout** (in memory only, GGUF files unchanged): one array per row and new
  decode matvec kernels; Muse Glimmer 1.5 decode at 64 tokens of context 26.4 to 28.6 tok/s from Q4_K alone; the decode
  matvec reads 47 to 75% more bytes per second for Q5_K and 12 to 32% for Q6_K ([QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)).
- **Q4_0 pair-interleaved row layout** (in memory only): 9 words per two 32-element blocks, no extra bytes, and new
  decode matvec kernels (+13 to +27% GB/s on the Muse 1.5 shapes, [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)); **gpt-oss
  decode attention** runs a split-K Fast kernel instead of the three-stage exact one (8k-context decode 63 to 100 tok/s on the 20B).
- **Tooling:** `make lint` prunes the macOS GPU shader archive cache (`RUSTYMETAL_GPU_CACHE_*`, [developing.md](docs/developing.md)).

### Changed

- rustymetal tracks the latest stable Rust (tested on 1.100.1; run `rustup update` first). The manifest keeps a feature-driven floor,
  `rust-version = "1.88"` (let-chains; the workspace builds, tests and examples included, on 1.88.0), inherited by every crate. Three atomic `try_update` calls became one
  compare-exchange helper, so the code does not depend on Rust 1.95; new Clippy range-loop lints from 1.100 were fixed
  and the redundant `homepage` manifest key was dropped.
- The GitHub Actions workflow was removed (it kept failing; hosted macOS runners have no Metal access); `make check` is the gate.
- `--low-mem` also picks flash attention up to head dim 512.
- Memory accounting separates mapped weight files from owned buffers (`alloc::owned_bytes`, `mapped_bytes`);
  quantised tensors release their file pages after the repack.
- The C ABI `rx_version` reports the crate version; `GET /api/version` keeps its fixed Ollama-compatible `version` and
  gains `rustymetal_version` with the crate version.
- Docs reconciled with the code: the serve reference moved to SERVE_REFERENCE.md, the quantize reference to
  CLI_QUANTIZE.md, the AMD 8-K comparison to EVAL.md and the serving benchmarks to SERVE_TUNING.md.

### Fixed

- Quantize partial-file handling (unique partial per run, no locks, Ctrl-C cleanup, inode checks before rename).
- Many `serve` issues found in review: draft-model failures cost a step instead of the request, router
  scheduling and lifecycle (13 findings), a dormant lazy grammar no longer changes the decode path, Anthropic
  non-streaming `stop_reason`, Qwen XML parallel calls, context shift on every endpoint.
- GGUF: real tensor dims kept (padding stripped only in 4-dim 1.2.0 files), Qwen ignores `attention.sliding_window`,
  `HostMem::zeroed` page alignment, MLA `weight_bytes` count.
- Grammar masks no longer fail on run-chain look-ahead errors; top-k sampling no longer sorts the vocabulary.
- Mistral Small 4: MoE down projection on the f32 schedule, Llama-4 query temperature, YaRN log multiplier.
- WebP: group-count DoS, shared header check, lenient RIFF size.

### Known issues

- `encoder_server_bounds_connections` is timing-sensitive under heavy machine load; rerun once if it alone fails.
- `moe_expert_lora_training_dropout_peft_and_gguf_bit_exact` failed once (GPU != CPU) under heavy load and passed
  on rerun; under investigation.
- Speed: decode still trails llama.cpp on Q4_K models; numbers and the remaining gap are in
  [PERFORMANCE.md](docs/PERFORMANCE.md).
- Mistral Small 4 (72.6 GB Q4_K_M) loads and passes its checks, but only 25.7 GB of it stays mapped (16 GiB per view),
  so a clean decode benchmark on a 96 GB machine is not recorded.
- The Nemotron template is a clean-room synthetic one
  (NVIDIA's license is not permissive), so its real-template check is not part of this release.
- Not on this release: video or audio input, animated WebP, `NVFP4`, `Q1_0`/`Q2_0`, EAGLE / DFlash drafters, MoE expert
  streaming from disk, paged KV in `serve` ([ROADMAP.md](docs/ROADMAP.md)).

### Verification

Real-model checks recorded in the repository (M3 Ultra, macOS 27): Muse Glimmer 1.5 against llama.cpp on the same
GGUF, 3,060 scored tokens: PPL 6.1883 vs 6.1885, mean KLD 1e-6, top-1 equal on 100 % of positions, chat template
byte-equal to jinja2 ([FP_CONTRACT_MUSE_GLIMMER.md](docs/FP_CONTRACT_MUSE_GLIMMER.md)). Vision: first-token KL
against the reference 0.0000 to 0.0002 on Gemma 4 26B and 0.017 on Qwen4-35B for a photo, projector row parity per
image in [VISION.md](docs/VISION.md). Mistral Small 4: embedded chat template pinned to jinja2 goldens, `pixtral`
tower checked against transformers on a random tower, tokenizer checked on the real vocabulary. Smoke run for this
release on Qwen3-8B Q4_K_M and Qwen3.5-0.8B: `generate`, `serve` (chat, streaming, tools, embeddings, OpenAI Python
client), `imatrix`, `quantize`, `lora-train` and `generate --adapter` all pass from a fresh clone. `make check`
passed three times in a row. Platform: tested on macOS 27 / M3 Ultra only (macOS 15+ expected, Metal Shading Language 3.2 required); `make check` also passes on Rust 1.100.1; the workspace builds with 1.88.0 and 1.99.1.

[0.4.0]: https://github.com/kylebamboo/rustymetal/compare/v0.3.1...v0.4.0
