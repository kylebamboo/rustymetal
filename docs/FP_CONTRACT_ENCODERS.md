# FP Contract: Multi-Family Bidirectional Encoders & Unigram Tokenizer

Part of [FP_CONTRACT.md](FP_CONTRACT.md) and extends [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md).

## 1. Bidirectional Sliding-Window Attention (`AttnMask::BidirectionalWindow`)

- **Visibility predicate (`reference::attention::Mask::BidirectionalWindow { half_window }`):**
  Key `j` is visible to query `i` iff `|i - j| <= half_window`.
  - Masked scores receive `+0.0` if visible else `-inf` with the exact same rounding sequence as `Mask::Causal`: `s_j = R(R(R(dot(q, k)) * R(scale)) + mask_j)`.
  - Encoded in `RxAttnParams::masked = 2u`, `RxAttnParams::window = half_window`. Causal-skip (`flag[0]`) is strictly restricted to `masked == 1u` so bidirectional windows never skip keys `j > i`.
  - The default attention (`Array::try_attention`, decode and prefill schedules) implements it. `Array::try_fast_flash_attention` (`ExecMode::Fast`, `flash_attn_t1.metal` and `flash_attn_wide_t1.metal`, `mask_mode = 2` meaning `|i - j| <= window`) also implements symmetric `AttnMask::BidirectionalWindow` for `D` in {64, 72, 128, 256, 512}. With zero key rows the bidirectional-window path uses Exact attention and returns positive zero. T2 `try_flash_attention`, asymmetric fast flash (`dv != d`), and `try_fast_flash_attention_q8` refuse it with `Error::Unsupported` on every device. [Fast prefill dispatch](fp-contract/attention.md#fast-flash-prefill-at-d--72)
- **Biased bidirectional attention (`rustymetal::bert::bidirectional_attention`):**
  - When no additive bias or ragged key-padding mask is present, dispatches directly to `Array::try_attention` (`Prim::Attention`).
  - When an additive `F32` bias (ALiBi `[1, H, T, T]`, T5 relative position bias `[1, H, T, T]`) and/or ragged key-padding mask (`[B, 1, 1, T]`) is present, evaluates `softmax(f32(Q) @ f32(K)^T * scale + window_mask + bias + key_mask) @ f32(V)` in `F32` and casts once back to the activation dtype (`0`-ULP `GPU == CPU`). This path materialises `[B, H, T, T]` `F32` scores per layer, which the encoder server budgets (section 7).

## 2. RoBERTa / XLM-RoBERTa (`BertArch::Roberta`)

- Absolute position embeddings start at `pos_id_offset = pad_token_id + 1` (default `pad_token_id = 1`, so positions `2 .. 2 + T`).
- Sequences with `T + pos_id_offset > max_position_embeddings` fail closed with `Error::InvalidArgument`.

## 3. ModernBERT, Jina-BERT v2, NeoBERT, EuroBERT

- **ModernBERT (`BertArch::ModernBert`):** Pre-LayerNorm with zero bias (`norm_bias = false`), layer 0 skips `attn_norm` (identity after `embeddings.norm`), `final_norm` after the last layer. Layer `i` uses global attention (`AttnMask::None`, `global_rope_theta`) iff `i % global_attn_every_n_layers == 0`, otherwise local bidirectional SWA (`half_window = local_attention / 2`, `local_rope_theta`). FFN is `GeGlu` (`Wi` `[2*I, D]`, `gate_first = true`: `gelu_erf(first_half) * second_half`).
- **Jina-BERT v2 (`BertArch::JinaBertV2`):** Post-LayerNorm, symmetric bidirectional ALiBi bias `bias[0, h, i, j] = (-m_h) * |i - j|` (built on the device from the `H` slopes and a `[T, T]` distance table) with standard Press et al. slopes `m_h` (`2^(-8/n * i)` for largest power-of-two `n <= H`, interleaved extra slopes `2^(-4/n * (2k+1))`), and `GeGlu` (`gated_layers` `[2*I, D]`, `gate_first = true`: `gelu(first_half) * second_half`, as `JinaBertGLUMLP`). GGUF (`jina-bert-v2`): `ffn_up` holds the fused `gated_layers`; files that split it carry `ffn_gate` (first half) + `ffn_up` (second half), fused back in that order. GGUF activations use the `tanh` GELU, as every GGUF encoder here.
- **NeoBERT (`BertArch::NeoBert`):** Pre-RMSNorm (`Prim::RmsNorm`), `final_norm` (`layer_norm`), bidirectional `AttnMask::None`. The fused `qkv` `[3 * D, D]` is split per head as the model code does (`qkv(x).view(B, T, H, 3 * hd).chunk(3, -1)`: rows `[H, 3, hd]`), RoPE rotates adjacent pairs (`view_as_complex` on `reshape(.., -1, 2)`, `rope_interleaved = true`), and the FFN is xformers SwiGLU: `w12` = `[w1; w2]` (or `w1`, `w2` apart), `silu(w1 x) * (w2 x)`, `w3` out. Checkpoints saved from `NeoBERTLMHead` (`model.` prefix, `decoder.*` head) load too. SafeTensors only.
- **EuroBERT (`BertArch::EuroBert`):** Pre-RMSNorm, NeoX (`rotate_half`) RoPE with GQA, SwiGLU FFN (`gate_proj` / `up_proj` / `down_proj`), `final_norm`, bidirectional `AttnMask::None`. GGUF load (`general.architecture = "eurobert"`, `BertModel::from_gguf`) maps `token_embd` to `embed_tokens` and `output_norm` to `norm`, and layer stems `attn_q` / `attn_k` / `attn_v` / `attn_output` / `ffn_gate` / `ffn_up` / `ffn_down` to `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`. RMS epsilon is `{arch}.attention.layer_norm_rms_epsilon`, else `layer_norm_epsilon`. RoPE is the NomicBert path with default theta `250_000.0`; `rope.scaling.type` other than `"none"` is refused. `pooling_type` is `0=None`, `1=Mean`, `2=Cls`, `3=Last`; a missing value defaults to `Mean` (Bert / RoBERTa default `Cls`).
- **`nomic-bert`:** a gated SiLU MLP (`fc12` gate, `fc11` up); `activation_function` / `hidden_act` other than `swiglu`, `silu`, `gated-silu` is refused (`Error::Unsupported`).

### Hugging Face to GGUF export

- EuroBERT writes the RMS epsilon (default `1e-6`), full-head NeoX RoPE (default theta
  `250_000.0`, no scaling), and no token-type table. Jina-BERT v2 writes the LayerNorm epsilon
  (default `1e-12`), no RoPE metadata, and the fused GeGLU matrix in `ffn_up`. The Jina
  classification pooler is unused for embeddings and is omitted.
- Both store norms and biases in `F32` with their original values, with no zero-centred shift.
  Matrices, including Identity SentenceTransformers projections, use the requested float dtype.
  Matching dtypes preserve bits and conversions use round-to-nearest, ties-to-even.
- For homogeneous `F32`, `BF16`, or `F16` checkpoints exported at the matching dtype,
  `ExecMode::Exact` forward, pooled embeddings, and ragged batch embeddings (including
  SentenceTransformers Dense projections) agree bit-for-bit (0 ULP) on CPU and Metal.
  EuroBERT parity assumes a theta exactly representable in `F32`. For Jina-BERT v2,
  `gelu_new`, `gelu_pytorch_tanh`, and `gelu_fast` use the same tanh GELU on both paths.
  The HF default and `gelu` select erf GELU, so parity with GGUF requires
  `BertModel::with_gelu(GeluKind::Tanh)` on the HF model.
- Export refuses quantized and multimodal checkpoints, reranker or untied MLM heads,
  non-Identity SentenceTransformers Dense layers, and EuroBERT RoPE scaling. ModernBERT
  and NeoBERT have no export target.

## 4. EmbeddingGemma (`rustymetal::gemma_embed::GemmaEncoderModel`)

- Scaled input embeddings: `x = word_emb[tokens] * sqrt(hidden_size)`.
- Per-layer 4-norm sandwich (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`) + per-head `q_norm`/`k_norm` before RoPE. HF SafeTensors adds `+1.0` to RMSNorm weights at load time; GGUF (`gemma-embedding`) already stores pre-shifted weights.
- 5:1 alternating attention: layer `i` is global (`AttnMask::None`, `rope_theta_global = 1_000_000`) iff `(i + 1) % 6 == 0`, else local bidirectional SWA with `half_window = sliding_window / 2` (`rope_theta_swa = 10_000`): HF's bidirectional Gemma 3 rewrites the window to `sliding_window // 2 + 1` and masks `|i - j| < 257` for `sliding_window = 512`, i.e. `|i - j| <= 256`; the GGUF reference's symmetric window is the same.
- GeGLU FFN (`gemma4::geglu` using `gelu_tanh_f32`), `output_norm`, `Mean` pooling, ordered SentenceTransformers `2_Dense` + `3_Dense` projection chain, optional Matryoshka truncation, and `F32` L2 normalisation (the shared `embed::l2_normalize_f32`, [FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md) §3). Defaults to `BF16` or `F32` activations.

## 5. T5 Encoder (`rustymetal::t5::T5EncoderModel`)

- Pre-norm T5 RMSNorm (`eps = 1e-6`), **no** absolute position embeddings, **unscaled** attention (`scale = 1.0`).
- Bidirectional relative position bucket mapping (`t5_relative_position_bucket`, `num_buckets = 32`, `max_distance = 128`, 16 negative + 16 positive buckets) gathered once from layer 0's `relative_attention_bias.weight` (`[num_buckets, H]`) into `[1, H, T, T]` `F32` and reused across all layers. GGUF `attn_rel_b` is `ne = {n_head, n_buckets}`, which reads as exactly that `[num_buckets, H]` layout; any other shape is refused (no transpose by shape, which is ambiguous when `H == num_buckets`, e.g. 32 / 32).
- FFN: `T5Ffn::Relu` (`max(wi(x), 0)`) or `T5Ffn::GeGlu` (`gelu_tanh(wi_0(x)) * wi_1(x)`).

## 6. Tokenizer Extensions

The HF BPE, WordPiece, and Unigram loaders check every token ID emitted by the parsed
post-processor's single-sequence prefix and suffix and by its pair template. Each ID must
resolve to a populated vocabulary entry after added tokens are loaded. An ID outside the
table or in a sparse hole returns `Error::Format`.

- **`RobertaProcessing`:** Wraps single sequences with `[cls_id, ..., sep_id]`.
- **Pair layouts (`tokenizer::pair`, `Tokenizer::encode_pair`):** `BertProcessing` / a GGUF `bert` architecture is `[cls] query [sep] document [sep]` with token types 0 then 1; `RobertaProcessing` / a GGUF `roberta` or `xlm-roberta` architecture is `[cls] query [sep] [sep] document [sep]` with all types 0; a `TemplateProcessing` `pair` walks its items and keeps each item's `type_id`. The layout comes from the post-processor or `general.architecture`, never from the vocabulary strings; no pair form is `Error::Unsupported`.
- **`AddedToken` `lstrip` / `rstrip`:** Trims trailing whitespace before `lstrip` tokens and leading whitespace after `rstrip` tokens (required by RoBERTa `<mask>` and ModernBERT `[MASK]`).
- **SentencePiece Unigram (`tokenizer::unigram`):** Decodes HF `Precompiled` double-array trie `precompiled_charsmap`, applies `WhitespaceSplit` + `Metaspace` (spaces become `▁` first, then one `▁` is prepended only if the piece does not already start with one), and runs exact `f64` Viterbi DP (`UNK_PENALTY = 10.0`; the unknown candidate covers a character whenever no single-character piece does, even if longer pieces start there; consecutive `unk_id` fusion, optional `<0xXX>` byte fallback).
- **GGUF `"t5"` vocabularies (`tokenizer::unigram_gguf`, T5 / XLM-R GGUFs):** the GGUF reference's UGM tokenizer: control / unknown / user-defined tokens split out first; each fragment normalised by the `tokenizer.ggml.precompiled_charsmap` with `add_space_prefix` (default off) and `remove_extra_whitespaces`; Viterbi over normal, user-defined (score `0`) and unused tokens with the unknown score `min(normal scores) - 10`. No BOS by default, EOS (`1`) appended unless `add_eos_token = false`.

Both Unigram normalizers accept precompiled character-map matches only at UTF-8 character
boundaries. A match must consume at least one byte. With no valid replacement, scanning advances
by one UTF-8 scalar. The GGUF path tries nonempty user-defined tokens before the character map.
GGUF `tokenizer.ggml.scores` defaults to zero when absent. When present, it must supply one finite
`f32` per vocabulary entry, including entries ineligible for Viterbi. A non-finite score is a format
error naming the index.

## 7. Encoder HTTP server bounds (`serve::encoder`)

- HTTP workers are `4 * --slots`, clamped to `8..=ingress::MAX_GENERATION_WORKERS` (`512`). The dual-lane ingress queues at most `4 * workers` accepted TCP connections; overflow is `503` `server_busy` (`too many concurrent HTTP connections`). When the encoder work lane is full the request gets `429` (`encoder request queue is full`). One model thread runs every forward.
- Per request: at most 2048 inputs and 300,000 tokens (`413 request_too_large`). Each forward may materialise at most 8 GiB of attention scores (`2B + 1` `F32` `[H, T, T]` tensors on the unfused path: Jina-v2 and T5 always, the others for ragged batches); a request over it runs as contiguous micro-batches, and an input that cannot fit alone is refused with `413`. `serve_encoder_with_limits` takes other bounds (`EncoderLimits`).
- `--pooling auto|mean|cls|last|none` (default `auto`) is accepted. Startup `Pooling::None` and a request `pooling_type` / `pooling` of `"none"` are `"pooling_type \"none\" is not supported on /v1/embeddings"`. An omitted request uses `ctx.default_pooling`. Pointing `-m` at an encoder serves `/v1/embeddings` directly. The `--embeddings` flag selects the causal-server mode (0 KV slots).
- The shared `/v1/embeddings` parser refuses inputs longer than the effective limit
  with HTTP 400 `context_length_exceeded`. The error message includes
  `multimodal sequence length {len} exceeds max_position_embeddings {limit}`
  for text and token IDs as well as expanded media. The bound is
  `min(model.max_seq_len(), cfg.ctx_size)` and may be zero. For BERT,
  `max_seq_len()` deducts `pos_id_offset` with saturating subtraction.
- Decoder-only options are refused at startup rather than ignored (`serve::encoder::refuse_decoder_options`): `--lora`, `--wsp-patch` / WSP scale flags, `--mtp`, `--mtp-model`, `--pruned-draft-head`, `--loop-passes`, `--autotune` / `--recalibrate`, `--paged-kv`, `--kv-spill-*`, `--slot-save-path`, `--cache-disk`, `--context-shift`, `--reasoning-cache-policy`, `--sort-tools`, `--rewind-*`, `--profile` / `--coop-prefill-chunk`, `--no-arch-sampling-defaults`, sampling defaults (`--temp` / `--top-p` / `--top-k` / `--min-p` / `--presence-penalty`), KV-cache options (`--kv-*`), and in the CLI `--draft-model`, `--control-vector`, `--f32-residual` and `--attn flash`.
- Compatible `qwen3vl_merger` vision and `qwen2.5o` audio projectors can attach to
  `EncoderModel::Bert`. Before preparing frame pixels or WAV samples, the HTTP
  worker checks post-expansion sequence lengths against the encoder and server
  context, then checks request and
  attention budgets. A micro-batch containing media materializes projector
  rows on the model thread and uses the splice-aware embedding entry point.
  [Encoder server](../crates/rustymetal/src/serve/encoder.rs) ·
  [Splicing contract](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)

## 8. Encoder Weight-Space Patching (`wsp::EncoderEditSession`)

`check_encoder_wsp_supported` refuses every `EncoderModel::Bert` variant and requires
at least one dense `F32`, `F16`, or `BF16` attention output or FFN down target. Session
creation, detachment, Exact probes, and export all use this gate. Individual edits
require a two-dimensional dense float target with an absent or all-zero bias.

| Encoder | `ColumnTarget::AttnOut` | `ColumnTarget::DenseMlp` | Accepted edits |
| --- | --- | --- | --- |
| EmbeddingGemma | `o_proj` | `down_proj` | `ScaleColumns`, `ScaleAttentionHead`, `AddLowRank` |
| T5, ReLU or GeGLU | `o` | `wo` | `ProjectColumns`, `ScaleColumns`, `ScaleAttentionHead`, `AddRank1`, `AddLowRank` |

- Gemma applies RMSNorm to each projected branch before residual addition.
  Its input-dependent Jacobian rules out the identity pullback used by T5.
  Gemma refuses `ProjectColumns` and `AddRank1` before any weight write. Both
  scale operations refuse a positive non-unit scale when the selected columns
  cover the entire matrix. `ScaleAttentionHead` selects the contiguous input
  columns `[head * head_dim, (head + 1) * head_dim)` of the attention output weight.
- T5 adds each projected branch directly to the residual. `ProjectColumns`
  checks that the supplied direction has the hidden width, normalizes it in
  `f64`, and casts it to `f32` before applying the shared column projection.
  With `norm_preserving = true`, the projected column is rescaled only if both
  norms are finite, the new norm is positive, and
  `new_norm >= collinearity_floor * old_norm`. The default floor is `0.15`
  (valid range `(0, 1]`), and the applied ratio is capped at `2.0`. When the
  rescale condition fails, the edit stores the unrescaled projected column.
- Apply and rollback check ownership of each weight they write. The target
  must be row-major, materialized, and mutable (`!Storage::is_immutable_backing()`,
  refusing both `Mapped` and `SharedHostReadOnly` weight backing), with `ref_count() == 1`.
  The target storage's `Arc::strong_count` must equal `internal_refs + 1`.
  The count includes each distinct ready model node that shares that storage,
  reached by walking the model arrays and their pending inputs.
  `detach_mapped_float_encoder_targets` copies and evaluates immutable (`is_immutable_weight()`),
  pending, or non-row-major float targets. Call it before creating the session.
  Apply, rollback, and export verify the session fingerprint, which records the
  architecture, layer count, hidden width, dense target `NodeId`s, and Gemma
  post-norm `NodeId`s.
- Column projection, scaling, and rank-one updates use reference DAZ/FTZ
  `f32` arithmetic and one `Dtype::store` per changed element. `AddLowRank`
  accepts ranks `1..=32`. It sums factor products in rank order in `f64`,
  adds the widened old weight in `f64`, casts the result to `f32`, then calls
  `Dtype::store` once. It refuses non-finite results at the sum, cast, or
  stored-value reload. `snapshot()` opens a frame, and `commit()` keeps the
  edits and merges undo data into any parent frame. When the child contributes
  a full-slice backup, the merge overlays any earlier parent column backups
  onto that slice. If the parent already has a full-slice backup, it keeps it.
  A successful `rollback()` restores the frame's raw bits, truncates both edit
  logs, and removes the unique-column entries first recorded in the frame.
- `probe_encoder_layer_exact` evaluates layers through the selected layer in
  Exact mode (T2, `0`-ULP GPU == CPU). It returns the inputs to the attention
  output and FFN down projections, plus the residuals after each branch's
  addition. An empty token sequence or an out-of-range layer is refused.

### Single-file GGUF export

- `save_patched_encoder_gguf_cow` accepts GGUF-loaded EmbeddingGemma
  (`gemma-embedding`) and T5 (`t5encoder` or `t5`). `split.count` may be
  absent or `1`. `split.no` may be absent or `0`. Present values must parse
  as nonnegative integers fitting `usize`. The exporter returns `Error::Format`
  for invalid values, a zero count, or `split.no >= split.count` when both
  fields are present. A count greater than `1` or a positive index that passes
  those checks returns `Error::Unsupported`. These checks run before staging.
- The exporter matches the load-time header-only SHA-256 digest over metadata,
  the sorted tensor table, and `data_start`. It checks each touched tensor's
  original GGUF type, shape, and byte span. A header mismatch is refused before
  staging even when the tensor layout matches. Patch targets come from the
  edit log after any rollbacks. Preflight refuses an output symlink or an
  output alias of the source, including a hard link. The device and inode
  check, header parse, APFS CoW clone, and `8 MiB` streaming-copy fallback use
  the same open source descriptor. The exporter patches the touched tensor
  spans in the staged file and publishes it by rename.
- T5 records the source dtype and GGUF type of each editable projection.
  When an on-disk `F16` target is held as `F32`, export narrows with
  `reference::fp::f32_to_f16` (round-to-nearest, ties-to-even) and refuses
  non-finite input or output before staging. For example, `65519` rounds to
  max finite `0x7bff`, while `65520` rounds to infinity and is refused.

## 9. Evidence

- `crates/rustymetal/tests/hf_convert/hf_to_gguf_encoder_ext.rs` (EuroBERT and Jina-BERT v2
  SafeTensors → GGUF export, bit-exact CPU and Metal round trips, and refusal cases that
  preserve the existing output).

- `crates/rustymetal/tests/encoders_suite/encoders.rs` (`0`-ULP `GPU == CPU` across all families, ragged-batch equivalence, mutation checks, and HTTP `/v1/embeddings` server tests).
- `crates/rustymetal/tests/encoders_suite/` (host `f64` references written from the model code: Jina-v2 GLU order + ALiBi, NeoBERT per-head `qkv` + interleaved RoPE + `w12` / `w1`, `w2`, `w3` SwiGLU; the EmbeddingGemma window edge; the `nomic_bert` activation gate; GGUF vs SafeTensors for T5 with `H == num_buckets` and Jina-v2 fused / split FFN; T2 flash, asymmetric fast flash, and Q8 decode refusing `BidirectionalWindow`, and T1 `try_fast_flash_attention` accepting it).
- `crates/rustymetal/tests/encoders_suite/encoder_tokenizers.rs` (Metaspace prefixing, the Viterbi unknown candidate, GGUF `"t5"`) and `crates/rustymetal/tests/serve_tools_and_spec/encoder_serve.rs` (option refusals, connection bound, input and attention budgets).
- `crates/rustymetal/tests/encoders_suite/cross_encoder_rerank.rs` (the one-label `ClassHead` and its `sigmoid_f32` score, GGUF `cls` head, the `num_labels != 1` refusals, and the encoder `POST /v1/rerank` routes) and `crates/rustymetal/tests/encoders_suite/encode_pair.rs` (`BertProcessing` / `RobertaProcessing` / `TemplateProcessing` / GGUF pair layouts).
- `crates/rustymetal/tests/encoders_suite/wsp_encoders.rs` (`EncoderEditSession` fail-closed `BERT` refusal, mapped-weight refusal & detach, external clone exclusivity & fingerprint mismatch, Gemma `ProjectColumns`/`AddRank1` refusal & uniform-scale guard, single-fd post-validation rename TOCTOU resistance (default CoW clone attempt + forced `8 MiB` streaming fallback) + `split.no = u64::MAX` pre-staging refusal, T5 `F16` RNE narrow-back CoW GGUF export + exact `65519`/`65520` overflow boundary, `AddLowRank`, `0-ULP` LIFO rollback, GPU == CPU `Exact` parity, and post-`Drop` zero-leak verification).
- `crates/rustymetal/tests/encoders_suite/wsp_encoder_boundaries.rs` (nested rollback and export of surviving edits for EmbeddingGemma and T5, split metadata and provenance refusals before staging, hard-link refusal, and BERT refusal on apply, rollback, and export).
- `crates/rustymetal/tests/encoders_suite/gguf.rs` (one-based non-first-shard diagnostics during encoder loading, including an absent count and `split.no = usize::MAX`).
