# Roadmap

Target: a small Llama-style model running end to end on the GPU, bit-identical to the CPU
reference (T2), with zero external crates. M3 first.

Rules for every phase:
- No new primitive without a `reference` twin and a test that fails if the bits differ.
- Library APIs, training, and the test suite default to T2 (`ExecMode::Exact`); production inference CLIs default to T1 (`ExecMode::Fast`) with `--exact` / `--t2` routing to T2.
- Re-run `fpcheck --full` after every macOS/Xcode update before trusting results.
- Scope discipline: if a small Llama forward + decode doesn't need it, it waits.
- Engineering rules: see [developing.md](developing.md#engineering-rules) (enforced by workspace lints).

## Status at a glance

The four capabilities that make rustymetal a practical alternative to llama.cpp are shipped. Details,
tests and measurements live in the history ([index](roadmap-history.md)):

| Area | Status | History |
|------|--------|---------|
| Phases 0–6 (FP contract, array runtime, primitives, attention, I/O, fusion + autodiff, pool) | done | [Phases 0–6](roadmap-history.md#done) |
| The four capabilities (quant compatibility, training, long context & serving, speed) | done for the original three flagship models (within 1.27x of llama.cpp at ~14k context); the 0.4.0 matrix shows where it still trails, see [0.4.0](#shipped-in-040) and [What remains](#what-remains-prioritised) | [table and order](roadmap-history.md#from-exact-runtime-to-practical-alternative) |
| 1. GGUF: 29 types, multi-shard, tokenizers, native quantiser + `imatrix` | done; gaps [below](#open-items-within-the-shipped-capabilities) | [GGUF](roadmap-history-capabilities.md#gguf-item-1-file-config-tokenizer-quantised-types-quantiser) |
| 2. LoRA / QLoRA / DoRA / IA³ / DPO / full fine-tune | done | [LoRA / QLoRA](roadmap-history-capabilities.md#lora--qlora-item-2) |
| 3. Long context: KV modes, window + sinks, chunked prefill | done; open issues [below](#open-items-within-the-shipped-capabilities) | [Long context](roadmap-history-capabilities.md#long-context-item-3), [q8 log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log) |
| Mixture of experts v1 (+ expert LoRA) | done | [MoE v1](roadmap-history-capabilities.md#mixture-of-experts-v1-frozen-experts-done), [moe.md](moe.md) |
| Waves 2–6: IQ3, Mixtral/Phi-4, BERT, C/Python ABI; Qwen4, Gemma 4, Inkling 2, Llama 4; serve; MLA; speculative decoding; router | done | [Wave 2](roadmap-history.md#wave-2-iq3-quants-mixtral--phi-4-bert--wordpiece-and-c11--python-bindings-done), [3–4](roadmap-history.md#wave-34-new-architectures-steering-multi-slot-http-serving--14x-kernel-sprint-done), [5](roadmap-history.md#wave-5-t1-qmv-split-native-mla-deepseek2--glm-47-flash--glm-53-speculative-decoding--shader-lint-done), [6](roadmap-history.md#wave-6-serving-parity-niche-gguf-quants--multi-model-router-done), [MLA](roadmap-history.md#native-mla-multi-head-latent-attention--done) |
| Dual-mode execution (T1 `ExecMode::Fast` / T2 `--exact`) | shipped | [Dual-mode](roadmap-history.md#dual-mode-execution-t1-fast-vs-t2-exact) |
| Hybrid linear attention (Qwen3.5) v1 | done; open issues in [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md) | [Hybrid](roadmap-history.md#hybrid-linear-attention-qwen35-v1-done) |
| Benchmark logs, T2-safe kernel rounds | — | [PERFORMANCE.md](PERFORMANCE.md) |

## Shipped in 0.4.0

Details in [CHANGELOG.md](../CHANGELOG.md); numbers in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](QUANT_MATRIX.md).

- **Models:** Mistral Small 4 (119B-A6B, with HF conversion), Muse Glimmer 1.5, gpt-oss (MXFP4, Harmony template, `gpt-4o` pre-tokenizer), Nemotron-H (Nemotron-3 Nano), Kimi-Linear, Nanbeige4.3 (looped), MiniCPM5-15B-A2.5B.
- **Vision:** `--mmproj` for Qwen4, Gemma 4, Mistral Small 4, Muse Glimmer 1.5; zero-crate JPEG, PNG, GIF, BMP and WebP (lossy and lossless) decoders ([VISION.md](VISION.md)).
- **Tool calling:** parity with llama-server across the Gemma 4, DeepSeek, GLM, Mistral, Muse, Inkling 2, Kimi, MiniCPM and Harmony families ([SERVE_TOOLS_PARITY.md](SERVE_TOOLS_PARITY.md)).
- **Quant layouts and loading:** interleaved in-memory rows for Q4_K, Q5_K, Q6_K and Q4_0 with new decode kernels ([QUANT_LAYOUT.md](QUANT_LAYOUT.md)); Q4_K zero-copy from the mapped file ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)); inline GGUF repack on a parallel pool; streaming HF to GGUF to quantised output in one pass ([CLI_QUANTIZE.md](CLI_QUANTIZE.md)).
- **Speed:** MLA matrix decode kernel (GLM-4.7-Flash +30% at 32k), Qwen4 prefill (about 1.44 to 1.5k tok/s), gpt-oss split-K rel-sink decode attention, Muse and Gemma 4 fusions ([PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md)).
- **Memory and tooling:** KV reserve hint with 4096-row growth steps; repeatable benchmark matrix (`scripts/bench_matrix.py`); GPU shader-archive cache lint in `make lint` ([developing.md](developing.md)).

## Shipped since 0.4.0 (on `main`)

- **Models & formats:** Liquid AI LFM2-8B-A1B (`lfm2moe` and dense `lfm2`, [FP_CONTRACT_LFM2.md](FP_CONTRACT_LFM2.md)); Gemma 4 KV-sharing PLE `E4B` / `E2B` (Slice 1: Per-Layer Embeddings Stage A/B, donor-only KV sharing with `KvCache::attend_readonly`, double-wide shared-layer MLP, host-only `PleTable` window barriers; Slice 1 refuses `B > 1`, `serve --slots > 1`, `wsp` / probes / `imatrix`; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §2.1, §3.5); GGUF `NVFP4`, `Q1_0`, `Q2_0`, and `PTQ1_0` (Exact, Fast, and encoders; [QUANT_LAYOUT.md](QUANT_LAYOUT.md)); fail-closed refusal for `prism.hadamard.*` rotated GGUFs; Qwen3 GGUF YaRN `rope.scaling` metadata loads (Ternary-Bonsai-1.7B; [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md)).
- **Serving ingress:** dual-lane blocking HTTP ingress (`serve/ingress.rs`) across single-model, router, and encoder servers — dedicated control lane (`/health`, `/metrics`, `/v1/models`, `/slots`, lifecycle), `total_slots + max_queue_depth` generation worker sizing with endpoint-native `429` + `Retry-After: 1`, blocking `accept()` with loopback-safe wakeup, and whole-request `408` read deadlines.
- **Turn-rewind ring (serve Slice 1):** `--rewind-slots` / `--rewind-budget-mib` pageable host snapshots for full-mode recurrent/hybrid caches ([SERVE_REFERENCE.md](SERVE_REFERENCE.md), [fp-contract/kvcache.md](fp-contract/kvcache.md)).
- **Host CLI:** `rustymetal doctor`, `rustymetal models`, and `rustymetal config` ([CLI_REFERENCE.md](CLI_REFERENCE.md) §9).
- **Also on main:** `setup`, `daemon` (`up` / `down`), `launch` / `disconnect`, `bench --eval` / `--share` (the ScoreCard stays local; `--share` posts `rustymetal-lb-v1` after a zero-PII check) and `site/leaderboard`; `serve` sampling presets (`--no-arch-sampling-defaults`, `--temp` / `--top-p` / `--top-k` / `--min-p` / `--presence-penalty`); the Hugging Face Gemma 4 SPM-BPE tokenizer (`tokenizer/load.rs`); Q4_K dense and MoE QMV at 8 lanes per super-block, zero shuffles, `uint4` loads (commit `0db5743a`, bound `|Δ_row| <= 8 * 2^-23 * ΣM_g`); T1 `mm64` / `mm32` / `mm16` flat bank-conflict-free threadgroup layout (`STRIDE = BK + 8`, `crates/kernels/tests/t1_mm64_6kib.rs`).
- **Fast-tier kernels & encoders:** register-resident Fast flash prefill for `D ∈ {64, 128, 256, 512}` (`flash_attn_t1.metal`, `flash_attn_wide_t1.metal`), including symmetric `AttnMask::BidirectionalWindow` tile-skipping on both sides routed for ModernBERT and EmbeddingGemma under `ExecMode::Fast`; gpt-oss Fast MoE decode bias + clamped `swiglu_oai` fusion; Inkling 2 / gpt-oss Fast rel-sink decode (`t <= 4`) is dual-path (head-grouped `t1_attn_rel_sink_decode_*` when `groups * grouped_splits >= 256`, otherwise row-granular `t1_attn_rel_sink_decode_row_*`). Gemma 4 Fast decode Slice 1: pair-interleaved Q4_0 MoE `t1_moe_gguf_q40_{qmv,act}` (`moe_q40_t1.metal`), fused MoE combine + post-FFN norm (`Prim::FastMoeCombineRmsNorm`) and fused post-attention/pre-norms (`Prim::FastGemma4PostAttnNorms`), single-slot and batched; T1 GGUF tiles dequantise through `T1DeqTile<F, BK>` in `gguf_deq_tile_t1.metal` (`T1GgufQ6K` at `BK = 64` caches the 210-byte super-block across its two 64-element halves; `BK = 32` `mm32` skips global loads when `(k0 & 127)` is 64 or 96; Q8_0 stays on the generic 16-element path). LFM2 / Nemotron-H Fast decode Slice 1: `Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_decode`), `Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid` (`t1_moe_route_v3_topk_<lt>` / `t1_moe_combine_sigmoid_<lt>_<dt>`) and `Prim::FastAddRmsNorm` (`t1_attn_add_rms_norm_<dt>_<wt>`) ([FP_CONTRACT_LFM2.md](FP_CONTRACT_LFM2.md) §5).
- **Cross-encoder rerank:** `POST /v1/rerank` (`/rerank`) on the encoder server for BERT and RoBERTa / XLM-R checkpoints — `Tokenizer::encode_pair`, a one-label `ClassHead` on `BertModel` (`pooler.dense → tanh → classifier`; `classifier.dense → tanh → classifier.out_proj`) scored as sigmoid of the one logit, GGUF `cls` / `cls.output` mapped to the head ([SERVE_REFERENCE.md](SERVE_REFERENCE.md#encoder-models)).
- **NVMe SSD PLE / Engram offload (Slice 1):** `rustymetal::ple_store` — header-only multi-table `PleTensorDescriptor` store with `--ple`/`--shard`/`--engram` shard resolution (incl. absent PLE-only split verification and Engram `engram.vocab_map` metadata), `EngramContextCursor` + `AddressingScheme` (`Direct1Gram`, `Qwen4Native`, `HashedNgram`), active-dtype `PleRowCache2Q`, and the 4-worker LBA-sorted `PlePrefetchPool`; `OffloadOptions`/`OffloadMode`/`OffloadWeightFormat`, `Gguf::open_with_offload` + `load_model_with_offload`, `preflight::offload_memory`, shared `offload::cli` flags on `generate`, `eval-ppl`, `serve` (single-model) and `bench-decode`, `GgmlType::F8_E4M3` (id 43), `--no-ple`/`--ple-only` export (`PleExportMode`, `export_gguf_ple_split`, `plan_ple_only`), and the `F_NOCACHE` (`fcntl`) trigger ([FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md)).
- **NVMe SSD MoE hot-expert slot pool & layer double-buffer (Slice 2):** `rustymetal::moe_store` — Rung 2 `HybridMoePool` (per-component `ComponentPoolKey` slot arenas, 3-way verbatim / repacked-interleaved / repacked-split expert load, deterministic 2Q-LRU `MoeSlotDirectory` with two-pass hit pinning and two-phase `reserve`/`commit`/`rollback_misses`) and Rung 3 `SequentialLayerDoubleBuffer` (global recycled prefill staging, Opt A two GPU banks / Opt B single bank + host bounce); `offload::plan::plan_auto_offload` + `PreflightMemoryLimits`/`ModelMemoryFootprint` rung planner, `OffloadReport` `RX_STATS=1` plan line, `effective_mtp_draft_k` auto-MTP gating, `--pin-moe-layers`, and `MoeStoreError` fail-closed guards (training, WSP on unpinned offloaded layers, slot arena in use). Tests: `tests/moe_store_slice2.rs`, `tests/offload_moe_parity.rs`, `tests/offload_moe_fp_rework.rs`, `tests/offload_moe_safety_rework.rs`, `tests/offload_cli_refusals.rs`, `tests/leaks.rs` ([FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) §6).
- **NVMe SSD speculative MoE router lookahead (Slice 3):** `moe_store/lookahead*` on Rung 2 `HybridMoePool` decode (`T ∈ 1..=4`) — host-only `LookaheadStagingPool` (`8–16 MiB`, zero Metal), T0 `f64` `predict_candidates_t0` up to `max_hop_distance = 2`, attached from the loaded model unless `RX_MOE_LOOKAHEAD=0` (Gemma 4, Inkling 2 including `inkling2_loop`, DeepSeek2, GLM-5, Nemotron-H, LFM2-MoE (logical layer `k`, router on block `2k+1`), and standard sparse MoE). `0-ULP` and identical `MoeSlotDirectory` state versus lookahead off under `ExecMode::Exact` ([FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) §7). Tests: `tests/offload_addressing_and_lookahead.rs`, `tests/offload_lookahead_attach.rs`.
- **Weight-space patching (`rustymetal wsp` + C11/Python `WeightEditSession`):** `rustymetal::wsp` — n-gram loop detector (`detect_loop`), deterministic contrastive rollout miner (`mine_contrastive_spans`, bounded query positions), and T0 host-`f64` acceptance guards (`kl_divergence_logits_t0`, `check_ppl_guard_t0`, `check_loop_rate_guard`, `base_nll_drift_t0`, `moe_router_drift_t0`, `evaluate_guards`); Exact-tier attention/MLP probes (`attention_weights_at`, `mlp_activations_at`, Gemma 4 `pre_mlp_states_at` / `Gemma4MoeBranch::route_tokens`); transactional `WeightEditSession` (atomic `apply` pre-validation, `rollback`, `snapshot` / `commit`), `EditOp` rounding and T0 `f64` differential locators ([FP_CONTRACT_WSP.md](FP_CONTRACT_WSP.md) §8); CLI `rustymetal wsp auto-deloop` (forward-budgeted loop localization → edit → `edits.json` `schema_version: 2` ordered `ops[]` with exact `u32` bit fields, optional `--save-checkpoint` streaming patched export), `rustymetal wsp edit` (general non-loop `--contrastive-spans` / `--protect-spans` labeled-span editing, `parse_contrastive_spans_jsonl` → `mine_labeled_contrastive_spans` → transactional sweep → `edits.json` v2), `rustymetal wsp apply-edits` (bit-exact `edits.json` v2 replay → streaming patched safetensors checkpoint) and `rustymetal wsp verify-quant` (streaming GGUF Edit-Delta SNR / delta-cosine), the C11 `rx_wsp_*` ABI (`RX_ERR_BUDGET_EXCEEDED = 7`, one active session per model, poison-safe snapshot rollback, `rx_wsp_seed_protected_direction` / `rx_wsp_scale_expert_scalar` with LIFO protected-direction unwind) and Python `rx.WeightEditSession` ([CLI_WSP.md](CLI_WSP.md)).
- **Structural pruning & text-only export:** `rustymetal::prune` — zero-copy streaming safetensors reader/writer (`prune::safetensors_stream`, `FileImage` slices → `ReplacingFile`, zero Metal allocations) and multimodal tower stripping (`prune::strip_vision::normalize` / `strip_vision_dir`, protected-first PLE, exact 14-prefix skip list, `language_model` unwrapping, `text_config` promotion, pruned index); `ConvertOptions.text_only` wired through `hf_to_gguf`; CLI `rustymetal prune strip-vision` and `rustymetal hf-to-gguf --text-only` ([CLI_REFERENCE.md](CLI_REFERENCE.md) §8); REAP Slice 2 — `rustymetal prune reap-collect` (Exact-tier read-only MoE taps, T0 host `f64` `rustymetal.reap/1` JSON accumulation) and `rustymetal prune reap-slice` (zero-dequant raw-byte GGUF / HF Safetensors expert slicer); width-ridge Slice 3 — `rustymetal prune width-ridge` (Exact-tier dense MLP intermediate-width Delta-Ridge pruning, T0 `PackedTileCholesky` solve, rolling `BF16` `H_l`, atomic GGUF / HF Safetensors writer) with the zero-`unsafe` `reference::cholesky` / `rustymetal::prune_ridge` API ([FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §5, [CLI_REFERENCE.md](CLI_REFERENCE.md) §8.4).
- **Streaming CoW safetensors export:** `finetune::save_patched_safetensors` (`PatchTensor` / `PatchSource::{Whole, Slice}` / `PatchOpts { copy_shards }` / `PatchedReport`) — APFS `fclonefileat(..., CLONE_NOFOLLOW_ANY)` CoW clone of each touched shard + 8 MiB `write_all_at` range patch of only the modified tensor spans (silent streaming fallback to `<= 32 MiB` scratch buffers — 8 MiB chunk buffer + 1 MiB `BufWriter` — only on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS`), plus resident pages of the patched tensors, zero `Weights::open_dir`, untouched shards symlinked (or stream-copied), `O_NOFOLLOW` + `StagedGuard` atomic commit, metadata symlink-aliasing and empty-`out_dir` preflight, fused/MoE `Whole` patch layouts, Gemma 4 `router.per_expert_scale` narrowed to on-disk `BF16`/`F16` ([lora.md](lora.md), [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)).
- **Training memory:** per-`N`-layer activation checkpointing (`LlamaModel::checkpoint_every`, `--checkpoint-every N` / `--grad-checkpoint` on `lora-train` / `dpo-train`), the query-row chunked attention VJP, the explicit `geglu` VJP, and sequential DPO pair backward ([FP_CONTRACT_GRAD_CHECKPOINT.md](FP_CONTRACT_GRAD_CHECKPOINT.md)).
- **KV-cache shrinking:** `KvCache::shrink_to_fit` / `shrink_to` with pool bypass and `kvcache::shrink_estimate` / `shrink_peak_bytes` ([COMPACTION.md](COMPACTION.md), [inference.md](inference.md)).
- **Kernel audit tooling:** `cargo run --release -p rustymetal-kernels --bin spillcheck` reads Metal reflection `usageFlags` (`SpillFlags`, `Device::compute_pipeline_spill_flags`) for T1 decode kernels.
- **MTP draft scheduling:** one command buffer per draft step (`eval::eval_single_cb`, `BATCH_MAX_BYTES` / `BATCH_MAX_DISPATCHES` caps kept), one multi-row `try_argmax(-1)` readback in Qwen4 `propose_draft_batch`, and a greedy `DraftMaskPlan::Multiple` GPU argmax fast-path that skips the CPU logit readback when `p_min <= 0` and top-1 is grammar-allowed; bit-identical (`to_bits()` tests).
- **Correctness & hygiene:** Fast Q8_0 prefill dequant stays on generic `T1DeqTile<F, BK>` (the `T1GgufQ8_0` scale-cache specializations were removed); fixed massive-activation catastrophic cancellation in T1 `Q5_K` and `Q6_K` decode kernels (`~1.6e-5..3.2e-5` → `~2.1e-8..2.6e-8`, earlier shipped-wave measurement); T1 `Q4_K` decode is the later 8-lanes/SB bound in [fp-contract/fast_q4k.md](fp-contract/fast_q4k.md); `EPT = D / 32` alignment gate and `simdgroup_f16_f32` cleanup in `fast_rel_sink.rs`; Q4_0 doc cleanup; `tests/tool_formats/` split and Nemotron string-arguments retry coverage.

## Open items within the shipped capabilities

Left (GGUF):
- T1 fused kernels for `IQ1_S`/`IQ1_M`/`TQ1_0`/`TQ2_0` (these run the exact T2 kernels under `ExecMode::Fast`); `IQ1`/`IQ2`/`IQ3`/`TQ` encoders; a `quantize` target for `NVFP4` (the blocks encode, the file would lack the `.scale` tensors); a 1-bit plane for `Q1_0` (stored as 2-bit codes, 2.125 bits per weight). Pre-tokenizers (`qwen2`/`qwen35`/`qwen4`, `llama3`/`llama4`, `inkling2`, `deepseek-r1-qwen`, `deepseek-v3`, `"llama"` & `"gemma4"` SPM-BPE, `"bert"`/`"wpm"` WordPiece) and `llama.cpp` PPL/KLD bounds ([EVAL.md](EVAL.md)) are done.
- Quantiser: the per-row encoder is still the scalar reference, 4–20x slower than `llama-quantize` (rows are already split over `--threads N`, byte-identical for any count); speeding it up is optional polish ([quantize-guide.md](quantize-guide.md)).

Long context (item 3) caveats and open issues:
- Window mode keeps the keys' original RoPE positions (StreamingLLM re-positioning not done); 4-bit KV runs but is an experiment, not a supported mode.
- Decode attention speed ([measurements](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log)). Q8 does not pay for itself in speed here.
- Window-mode multi-row memory grows with W x chunk; a smaller chunk bounds it.
- Compaction (defrag): not needed. Capacity shrink ships: `KvCache::shrink_to_fit` / `shrink_to` ([COMPACTION.md](COMPACTION.md)).
- Full-mode prefill attention at very long contexts is quadratic (existing prefill schedule).
- **Paged attention (plan E):** `rustymetal serve` runs batched multi-slot decode with CoW radix prefix
  reuse over contiguous per-slot caches; `kvcache::PagedKvPool` (RAII `PagedSeq`, in-place `PagedWriteTx`,
  0-ULP `Prim::KvAttentionPaged`) exists as a library primitive but serve does not use it yet.

Mixture of experts: router auxiliary load-balancing loss training is still out of scope.

Hybrid linear attention (Qwen3.5): open issues in [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and results". Rule: the
recurrence is the only schedule; a faster prefill needs a proof of identical bits (FP_CONTRACT_LINEAR_ATTENTION.md).

## What remains (prioritised)

### Next parallel wave (disjoint, ready to pick up)

- **HF → GGUF export for encoders** — landed: `bert`, `roberta` (incl. `xlm-roberta`), `nomic-bert`, `t5encoder` and `gemma-embedding` export from Hugging Face or SentenceTransformers directories (`modules.json`, `1_Pooling`, `2_Dense`..`4_Dense`, `Normalize`; `hf_to_gguf/{encoder,encoder_st,encoder_tensors}.rs`, 0-ULP `to_bits()` parity tests in `tests/hf_to_gguf_encoder.rs`), item 4 below.
- **MTP polish & batched DeepSeek2 / Glm5Next verify** — landed: `--mtp-min-accept` / `mtp_min_accept`, the `rustymetal:mtp_avg_accept_len` / `rustymetal:model_mtp_avg_accept_len` gauges, and ragged `B >= 2` verify. Item 5 below.
- **Memory & mapped weights:** Q6_K verbatim 210-byte mapped layout (tensors used in place from the file; the 16 GiB view cap is lifted by per-buffer mmap windows); `KvCache::shrink_to_fit` / `shrink_to` now ship ([COMPACTION.md](COMPACTION.md)) — Open items & item 8 below.

1. **Serving internals:** ragged `B > 1` batched decode (up to 16 slots per weight read) and dual-lane blocking HTTP ingress (`serve/ingress.rs`: dedicated control lane, `total_slots + max_queue_depth` sizing with `429` + `Retry-After`, blocking `accept()`, and whole-request `408` read deadline) already ship; what is left:
   - **Paged KV in serve (Plan E):** the library primitive is in place: `kvcache::PagedKvPool` (refcounted 256-token blocks, CoW, RAII `PagedSeq`, in-place `PagedWriteTx`), `Prim::KvAttentionPaged` / `try_attention_layer(_batch)` reading through the block table (0-ULP `GPU == CPU == contiguous try_kv_attention`, `AttnImpl::Exact` only), and fail-closed `check_eligible` / `check_cache_eligible` / `for_model` refusals for anything outside full-mode non-quantised KV ([fp-contract/kvcache.md](fp-contract/kvcache.md)). **Still open:** serve slots use one contiguous `KvCache` each plus the radix prefix cache and never call the pool; continuous batching / scheduler integration and eviction are not written.
   - **Multi-model router contention baseline:** the script and its guards landed (`scripts/bench_router_contention.py`, tests `scripts/test_bench_router_contention.py`; JSON schema `rustymetal-router-contention-v1`) — see [developing.md](developing.md#multi-model-router-contention-benchmark). **Still open:** run it on main (encoders and DeepSeek2/GLM MTP are now on main) and record the baseline; it gates the next two items.
   - **Time-budgeted prefill chunks** in the router — landed (`--prefill-time-budget-ms` / `prefill_time_budget_ms`, coordinator EWMA pace + power-of-2 chunk ladder, [SERVE_ROUTER.md](SERVE_ROUTER.md)). **Still open:** the contention baseline against it.
   - **The ~100 ms fixed cost per prefill chunk** under contention — landed: the resident `PREFILL_SCRATCH` is pinned (`PrefillScratchPin`) across sibling decode while a prefill is pending; **still open:** measure it on the contention benchmark.
2. **Incremental single-sequence kernel polish (demand-driven):**
   - Long-context (`10k+`) MLA decode & prefill tuning (software-pipelined K double-buffering, `W_uk`/`W_uv` + FP16 `attn_q_b` dense-mm slice, `half4` SRAM staging in prefill attention if profiles justify it).
   - End-to-end `glm_moe_dsa` GGUF loader wiring once a real `GLM-5.3` / `GLM-5.3-Flash` GGUF checkpoint with `blk.N.indexer_*` / KDA / mHC tensors is published.
3. **Hardware FP baselines on M1, M2, and M5 (`Portability` below):**
   - `Apple M3 Ultra` and `Apple M4 Pro` baselines are committed (`0` mismatches). Collect and commit `scripts/fp-baseline.sh --tests` records on M1 (Apple7), M2 (Apple8), and M5 (Apple10); `GpuCaps::metal4_tensor` is plumbed for future M5 Metal-4 tensor ops.
4. **Encoder follow-ups.** The RoBERTa / ModernBERT / Jina-v2 / NeoBERT / EuroBERT / EmbeddingGemma / T5 encoders, the Unigram tokenizer, the `embed` CLI, the encoder `/v1/embeddings` and cross-encoder `/v1/rerank` server, and T1 Fast-tier `BidirectionalWindow` flash prefill (`D ∈ {64, 128, 256, 512}`, routed for ModernBERT and EmbeddingGemma under `ExecMode::Fast`) are on main; what is left:
   - **HF → GGUF export for encoders** — landed (`hf_to_gguf/{encoder,encoder_st,encoder_tensors}.rs`, `tests/hf_to_gguf_encoder.rs`): `hf_to_gguf` converts `bert`, `roberta` (incl. `xlm-roberta` / `camembert`), `nomic-bert`, `t5encoder` and `gemma-embedding` from Hugging Face or SentenceTransformers directories - `modules.json` (`Transformer` / `Pooling` / `Normalize` / `Dense`), `1_Pooling/config.json` (`pooling_mode` → `{arch}.pooling_type`), up to three Dense layers (`dense_2..4.{weight,bias}`), `{arch}.normalize_by_default` - with the inverse encoder tensor maps, `gemma-embedding` norm weights stored as `w + 1` in `F32`, the WordPiece/Unigram tokenizers carried in those exports, and `input_files`/`lossless_outtype` covering the ST files. Refusals: `modernbert` / `neobert` / `eurobert` / `jina-bert-v2`, rerankers, causal `gemma3_text`, multimodal/quantised checkpoints, `modules.json` on decoders, `embedding_config.json`, non-`Identity` Dense activations. The other encoder families (`ModernBERT`, `NeoBERT`, `EuroBERT`, `Jina-v2`) still have no GGUF target, so they stay load-from-SafeTensors/GGUF only.
5. **MTP follow-ups (Qwen4 and DeepSeek2/GLM MTP are on main):**
   - **Real-checkpoint validation:** so far only synthetic GGUF tests (`0-ULP` `GPU == CPU`, MTP lossless vs no-MTP). On real DeepSeek-V3/R1 and `glm4_moe_lite` / `glm_moe_dsa` / `glm5next` GGUFs with `nextn_predict_layers > 0`: first-step MTP logits against the reference implementations, real acceptance rate, the best default draft depth, and tok/s against `--spec-ngram`.
   - **Batched (`B > 1`) MTP verify for DeepSeek2 / Glm5Next** — landed: ragged `B >= 2` verify for both (`deepseek2/batch_decode.rs`, `glm5/batch_decode.rs`, `serve/batch_step/mtp_heads.rs`); drafts stay per slot, Qwen4 keeps `propose_draft_batch`.
   - **Polish** — landed: `--mtp-min-accept P` / per-model `mtp_min_accept` (default `0.12`, `[0, 1]`; `mtp::adaptive_single_mtp_k_with_min_accept`) and the `/metrics` gauges `rustymetal:mtp_avg_accept_len` and `rustymetal:model_mtp_avg_accept_len{model="..."}` (`1 + accepted / draft_steps`, `0` before any MTP steps). **Still open:** tune the default on a real-checkpoint acceptance-rate measurement.
   - **Gemma 4 MTP: gated, not planned now:** official Gemma 4 checkpoints ship no NextN weights; `--draft-model` and `--spec-ngram` already work on Gemma 4.
6. **Demand-driven extensions (parked):**
   - **More vision and other media:** image input ships for Qwen4, Gemma 4, Mistral Small 4 and Muse Glimmer 1.5 (`--mmproj`, [VISION.md](VISION.md)); parked: Qwen3/3.5-VL and Llama 4 projectors, animated WebP, video and audio input.
   - **Niche GGUF quants** (see also [Open items](#open-items-within-the-shipped-capabilities)): T1 kernels for `IQ1_*`/`TQ*`, `IQ1`/`IQ2`/`IQ3`/`TQ` encoders, an `NVFP4` quantize target, and a 1-bit `Q1_0` plane.
7. **Speed gaps found by the 0.4.0 matrix** (measured in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](QUANT_MATRIX.md); priority order):
   - **High: prefill is 0.68 to 0.80 of llama.cpp on every quant type** (gpt-oss 0.77), the largest and most uniform gap. Register-resident Fast flash prefill kernels for `D ∈ {64, 128, 256, 512}` are now on main, leaving `t1_gguf_mm` GEMM (~15 TFLOP/s, ~80% of prefill time; five tiling/pipelining experiments did not close it, see [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md)). Why first: it affects every model.
   - **Medium: Q5_0 decode 0.86 / 0.72 (64 / 8k tokens):** generic planar kernel, no interleaved layout; no supported model file uses Q5_0, so only if one appears.
   - **Medium: rel-sink decode attention at depth:** Fast decode (`Tq <= 4`) is dual-path on main. Head-grouped BK=2 (`G_BLK` 8 / 4 / 2 for `D` 64 / 128 / 256) runs when `g_ratio > 1` and `groups * grouped_splits >= 256`; otherwise row-granular `t1_attn_rel_sink_decode_row_*` (`G_BLK = 1`) runs, including `g_ratio == 1` and short visible windows. Both share `_reduce`. The `spillcheck` decode set is 601 kernels (599 without simdgroup bf16) and 33 `t1_attn_rel_sink_decode*` names. gpt-oss MoE decode bias + `swiglu_oai` fusion and Inkling 2 decode wiring are also on main. **Still open:** a fresh profile of the rel-sink share at 8k after these kernels (the 2.2 ms of 8.06 ms figure predates them; no new depth timing is recorded in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md)).
   - **Medium: Gemma 4 prefill (0.72 to 0.75) and the head-group attention kernel:** dense Q4_0 and MoE bucket matmuls plus D=512 / SWA flash prefill; depends on the prefill GEMM work above. Gemma 4 Fast decode Slice 1 (Q4_0 MoE `t1_moe_gguf_q40_{qmv,act}`, `Prim::FastMoeCombineRmsNorm`, `Prim::FastGemma4PostAttnNorms`) is on main; no decode measurement of it is recorded in [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md) yet.
   - **Low, conditional: Exact-tier MLA split-K,** only if the matrix shows an occupancy-bound long-context MLA model (Mistral Small 4 is not yet measured): define the split tree in `reference` and regenerate the golden hashes.
   - **Low, only after the matrix: indirect command buffers and a quantised latent cache** (`--kv-quant` is refused for MLA; the MLA kernel is not bandwidth-limited yet).
8. **Models not done:**
   - **Mistral Small 4 clean run on a 96 GB machine** (high, blocks its benchmark row): the 16 GiB single-buffer view cap is lifted and Q6_K is now mapped in place (210-byte verbatim layout); the remaining copied bytes are the Q5_K and Q8_0 tensors. The 25.7 of 72.6 GB figure is the old single-buffer measurement.
   - **Laguna-S-2.1 (117.6B)** (medium): needs an exclusive machine to validate.
   - **NemoChonk / Mistral NemoChonk** (low): re-check stability before claiming support.
   - **LFM2 follow-ups** (low): the Pythonic tool-call family (`ToolFamily::Lfm2`, `serve/tools/lfm2.rs`) has landed; still open: a real dense `lfm2` run, LFM3 and the sliding-window and decision-head variants (refused).
9. **Formats and media not done:** audio and video input and animated WebP (low, parked with the vision work in item 6).
10. **Speculative decoding and memory:** EAGLE / DFlash drafters and locally trained drafters (low); MoE expert streaming from NVMe (Slice 1 `--offload engram`/`--ple` PLE/Engram streaming, Slice 2 `--offload moe`/`layer` MoE hot-expert slot pool + layer double-buffer, and Slice 3 Rung 2 decode router lookahead are landed, [FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) §§6–7); paged KV in `serve` stays under item 1.
11. **Test and hygiene backlog (small, do alongside related work):**
   - Done: removed/narrowed remaining unnecessary `simdgroup_f16_f32` gates on `simd_sum`-only decode kernels (`moe/fast_dispatch.rs`, `moe/dispatch.rs`, `moe.rs::bucket_spec`, `eval/fast_quant.rs`, `eval/fast_attn.rs`, `eval/fast_norm.rs`, alongside `fast_rel_sink.rs`; genuine `simdgroup_matrix` gates kept; K-quant huge-activation cancellation fixes/tests, Q4_0 doc cleanup, `tests/tool_formats/` split, and Nemotron string-arguments retry tests are also done).
   - Nemotron real-template local check never run (24.6 GB GGUF; the shipped template is clean-room).
   - Qwen3-style idioms in the Nanbeige and MiniCPM5 synthetic templates (a possible Apache notice); Gemma 4 KV-reserve before / after not measured; radix prefix export is not trimmed.

Not planned (by decision): standalone GQA `glm4moe` MTP; GLM MTP targets `glm4_moe_lite`, `glm_moe_dsa` and `glm5next` only.

## Portability: M1 to M5
Every measured FP fact (flush-to-zero with tininess before rounding, correctly rounded
`sqrt`/`rsqrt`, the conversion behaviour) is a property of the hardware, established and verified
with zero mismatches on **Apple M3 Ultra** (`macOS 27.2.1`) and **Apple M4 Pro** (`macOS 27.0.1`,
`docs/fp-baselines/Apple-M4-Pro__macos-27.0.1-26A434.txt`). Claim support only for chips that have
a committed baseline.
- Run `fpcheck --full` (or `scripts/fp-baseline.sh [--tests]`) on one machine per remaining family:
  M1/M2 (Apple7/8) and M5 (Apple10). Commit the `docs/fp-baselines/*.txt` it writes.
- If a chip diverges, `reference::ops` stays the single source of truth and that chip's
  kernels emulate it, as the before-rounding flush already is. The contract is never forked
  per chip.
- **Dual-mode execution (shipped):** T1 kernels live in isolated `crates/kernels/src/msl/fast/` domains
  (enforced by `t1_t2_msl_isolation`); coverage and speedups in [roadmap-history.md](roadmap-history.md#dual-mode-execution-t1-fast-vs-t2-exact).
- **Kernels (T2 exact path):** plain MSL, safe math, `contract(off)`, register-resident schedules,
  no `simdgroup_matrix`, Metal 4 or TensorOps. Pipelines verify SIMD width 32 and at least 256 threads
  (128 for isolated T1 fast domains) at creation, and refuse otherwise.
- Family detection (`supportsFamily`) only if a measurably faster variant appears for a
  family. It may change scheduling constants, never arithmetic order. Metal 4 / TensorOps,
  if ever, is a separately contracted path.
- GitHub's macOS arm64 runners are VMs without Metal access, so CI cannot collect baselines.

## Later / optional: parallelism

None of this needs async runtimes (no Tokio) or external crates.

- **CPU reference speed for large models:** parallelise across the output rows of matmul
  and attention, keeping each row's operation order fixed. A tiny hand-rolled thread pool,
  or `std::thread::scope`, is enough. This does not affect the T2 contract.
- **Host-side overlap (very late):** double-buffering or multiple command queues, so the
  CPU prepares the next batch while the GPU runs.
- **Python/C bindings (done in `crates/capi`; [capi.md](capi.md)):** synchronous C11 ABI and
  zero-dep Python `ctypes` bindings are shipped; async wrappers, if wanted, sit outside the core library.

## Much later: multi-machine tensor parallelism

Start only once there is a concrete multi-machine target (an M3 Ultra's two dies appear as one `MTLDevice`, so multi-device means several Macs over Thunderbolt or Ethernet via `std::net`, zero dependencies):

- **Sharded weights:** column- and row-parallel linear layers and per-head attention shards, loaded zero-copy per rank.
- **Local compute stays T2:** each rank's matmul and attention are the existing single-device kernels, unchanged.
- **Deterministic all-reduce:** a primitive whose reduction order (fixed binary tree in rank order) is specified in `reference`, independent of packet arrival order.
- **Same model:** lazy graph plus explicit `eval`; communication is a graph node, not hidden global state.

## Transposed concepts (research opened 2026-12-21)

Read-only research is open on main `0ce7bbcd`. These are not code slices. Per-buffer mmap windows have landed (`filemap`, [MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)).

1. **Lossless MTP draft early-stop.** External speculative decoding already has `draft_p_min` (`serve/spec/draft.rs`). MTP depth in `mtp/policy.rs` backs off on acceptance after verify. Research: stop a multi-step MTP draft when the top-1 draft probability falls below `p_min`, before verify, with Leviathan rejection unchanged (`research-mtp-early-stop`). Separate research: one Metal submission for the Qwen4 MTP head, norm + `eh_proj` + MoE + LM head (`research-mtp-fused-head`).
2. **Small-B decode GEMM (`M` in 2..8).** T2 already uses `seg_matvec` at `M <= 4` ([FP_CONTRACT_DENSE_SPLIT_K.md](FP_CONTRACT_DENSE_SPLIT_K.md)). T1 MoE decode already fuses gate + up + SwiGLU for `rows < 32` with no threadgroup memory (`moe_qmv_t1.metal`). Research asks which Fast GEMMs at `M` in 2..8 still take the tiled `simdgroup_matrix` path (`research-small-b-gemm`).
3. **Register-spill audit in the gate.** `maxTotalThreadsPerThreadgroup` stays 1024 for kernels that spill ([MATMUL_TUNING.md](MATMUL_TUNING.md)), so spills are inferred from cliffs. `cargo run --release -p rustymetal-kernels --bin spillcheck` now reads Metal reflection `usageFlags` (`SpillFlags`, `Device::compute_pipeline_spill_flags`) and reports `kernelRegisterSpill` / `kernelThreadInvariantRegisterSpill` per T1 decode kernel; what is left is wiring it into the gate (`make check`) and acting on the result.
4. **Sparse PLE residency.** Qwen4 `per_layer_token_embd` is already a mapped `FileImage`: each call slices rows, dequants on the host, and uploads `ple_emb` ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)). Research what RAM remains after per-buffer mmap windows, and whether a same-bits zero-copy lookup exists (`research-ple-mmap`).
5. **T1 LM-head top-k.** Greedy argmax is already a GPU reduction (`reduce.metal`). Sampling still reads a full logit row. Research a Fast-only coarse quant GEMV plus a small exact rerank for ~248k vocab (`research-t1-lmhead`). `ExecMode::Exact` stays on the full logit path.
6. **Load-time LoRA / DoRA fuse.** `lora_merge` and runtime `--lora` already ship. `rustymetal generate --fuse-adapter DIR` now merges one PEFT/Unsloth/rustymetal adapter into a dense float base at load (`load_into` + `merge_attached(model, None)`, quantised bases refused; [CLI_REFERENCE.md](CLI_REFERENCE.md)). Still open: the same opt-in fuse for `serve`, beside multi-adapter `--lora` (`research-lora-fuse`).
7. **Parked: DiT text-KV prefix cache.** If an image or audio diffusion model is added later, cache the text-conditioning K/V across denoising steps. No diffusion model is in tree. No research is open.
