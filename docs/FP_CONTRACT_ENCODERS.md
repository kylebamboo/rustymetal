# FP Contract: Multi-Family Bidirectional Encoders & Unigram Tokenizer

Part of [FP_CONTRACT.md](FP_CONTRACT.md) and extends [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md).

## 1. Bidirectional Sliding-Window Attention (`AttnMask::BidirectionalWindow`)

- **Visibility predicate (`reference::attention::Mask::BidirectionalWindow { half_window }`):**
  Key `j` is visible to query `i` iff `|i - j| <= half_window`.
  - Masked scores receive `+0.0` if visible else `-inf` with the exact same rounding sequence as `Mask::Causal`: `s_j = R(R(R(dot(q, k)) * R(scale)) + mask_j)`.
  - Encoded in `RxAttnParams::masked = 2u`, `RxAttnParams::window = half_window`. Causal-skip (`flag[0]`) is strictly restricted to `masked == 1u` so bidirectional windows never skip keys `j > i`.
  - The default attention (`Array::try_attention`, decode and prefill schedules) implements it. `Array::try_fast_flash_attention` (`ExecMode::Fast`, `flash_attn_t1.metal` and `flash_attn_wide_t1.metal`, `mask_mode = 2` meaning `|i - j| <= window`) also implements symmetric `AttnMask::BidirectionalWindow` for `D` in {64, 128, 256, 512}. T2 `try_flash_attention`, asymmetric fast flash (`dv != d`), and `try_fast_flash_attention_q8` refuse it with `Error::Unsupported` on every device.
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
- **EuroBERT (`BertArch::EuroBert`):** Pre-RMSNorm, NeoX (`rotate_half`) RoPE with GQA, SwiGLU FFN (`gate_proj` / `up_proj` / `down_proj`), `final_norm`, bidirectional `AttnMask::None`. GGUF load (`general.architecture = "eurobert"`, `BertModel::from_gguf`) maps `token_embd` to `embed_tokens` and `output_norm` to `norm`, and layer stems `attn_q` / `attn_k` / `attn_v` / `attn_output` / `ffn_gate` / `ffn_up` / `ffn_down` to `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`. RMS epsilon is `{arch}.attention.layer_norm_rms_epsilon`, else `layer_norm_epsilon`. RoPE is the NomicBert path with default theta `250_000.0`; `rope.scaling.type` other than `"none"` is refused. `pooling_type` is `0=None`, `1=Mean`, `2=Cls`, `3=Last`; a missing value defaults to `Mean` (Bert / RoBERTa default `Cls`). `hf-to-gguf` still refuses `eurobert`.
- **`nomic-bert`:** a gated SiLU MLP (`fc12` gate, `fc11` up); `activation_function` / `hidden_act` other than `swiglu`, `silu`, `gated-silu` is refused (`Error::Unsupported`).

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
  for text and token IDs as well as expanded media.
- Decoder-only options are refused at startup rather than ignored: `--lora`, `--mtp`, `--slot-save-path`, `--cache-disk`, `--context-shift`, `--rewind-*`, `--no-arch-sampling-defaults`, sampling defaults (`--temp` / `--top-p` / `--top-k` / `--min-p` / `--presence-penalty`), KV-cache options (`--kv-*`), and in the CLI `--draft-model`, `--control-vector`, `--f32-residual` and `--attn flash`.
- Compatible `qwen3vl_merger` vision and `qwen2.5o` audio projectors can attach to
  `EncoderModel::Bert`. Before preparing frame pixels or WAV samples, the HTTP
  worker checks post-expansion sequence lengths against the encoder and server
  context, then checks request and
  attention budgets. A micro-batch containing media materializes projector
  rows on the model thread and uses the splice-aware embedding entry point.
  [Encoder server](../crates/rustymetal/src/serve/encoder.rs) ·
  [Splicing contract](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)

## 8. Encoder Weight-Space Patching (`wsp::EncoderEditSession`)

- **Fail-closed `BERT` refusal:** `EncoderEditSession::new`, `check_encoder_wsp_supported`, `detach_mapped_float_encoder_targets`, `probe_encoder_layer_exact`, and `save_patched_encoder_gguf_cow` refuse every `EncoderModel::Bert` variant upfront before any mutation (`"wsp-encoder: post-LayerNorm encoder ({arch}) is refused (residual stream is not linear)"`), because post-LayerNorm and biased BERT residual streams are not linear.
- **Detach, exclusivity, fingerprint, and GGUF provenance:** In-place mutation refuses file-mapped or pending weight storage (`"WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_encoder_targets before EncoderEditSession::new)"`) and enforces `ref_count() == 1` plus `Arc::strong_count == internal_refs + 1` across every array held by the model. `EncoderFingerprint` pins all editable float target `NodeId`s and Gemma post-norm `NodeId`s and is verified on `apply`, `rollback`, and GGUF export. `save_patched_encoder_gguf_cow` opens `base_gguf` once into a single file descriptor, validates `split.count <= 1`, header-only SHA-256 provenance (metadata + sorted tensor table + `data_start`), each touched target's original on-disk `GgmlType`, and in-place `dev`/`ino` against that open descriptor, and stages both APFS CoW clones and `8 MiB` fallback copies strictly from that same descriptor before publishing.
- **`GemmaEncoderModel` (`o_proj`, `down_proj`):** Because the 4-norm sandwich `RMSNorm` post-norm has an input-dependent denominator derivative, residual-direction `ProjectColumns` and `AddRank1` fail closed upfront before any weight write (`use ScaleColumns, ScaleAttentionHead, or AddLowRank`). Positive non-unit `ScaleColumns` / `ScaleAttentionHead` across all columns is refused conservatively because post-norm `RMSNorm` is approximately scale-invariant away from the `eps` floor.
- **`T5EncoderModel` (`o`, `wo`):** Pre-norm linear residual stream has exact identity local residual addition and supports `ProjectColumns` (reusing the shared relative survival floor and `NORM_PRESERVE_MAX_RATIO` cap when `norm_preserving = true`), `ScaleColumns`, `ScaleAttentionHead`, `AddRank1`, and `AddLowRank` across both `T5Ffn::Relu` and `T5Ffn::GeGlu`. Weights promoted from on-disk `F16` to `F32` in memory (`t5.rs:300-315`) record their source dtype and GGUF `GgmlType`, and are narrowed back via IEEE-754 RNE `reference::fp::f32_to_f16` on `save_patched_encoder_gguf_cow` (e.g., `65519` rounds to max finite `0x7bff`; `65520` overflows to `+inf` and fails closed before staging).
- **Precision & LIFO rollback:** Arithmetic edits use reference DAZ/FTZ `f32` ops followed by a single `Dtype::store` conversion (`f64` sum + single `Dtype::store` for `AddLowRank`, `1 <= r <= 32`). `probe_encoder_layer_exact` runs strictly under `ExecMode::Exact` (`0-ULP` GPU == CPU). `snapshot()` / `commit()` / `rollback()` unwind raw bit words (`RawColumnBits` / `RawSliceBits`) in strict LIFO order (`0-ULP`).

## 9. Evidence

- `crates/rustymetal/tests/encoders_suite/encoders.rs` (`0`-ULP `GPU == CPU` across all families, ragged-batch equivalence, mutation checks, and HTTP `/v1/embeddings` server tests).
- `crates/rustymetal/tests/encoders_suite/` (host `f64` references written from the model code: Jina-v2 GLU order + ALiBi, NeoBERT per-head `qkv` + interleaved RoPE + `w12` / `w1`, `w2`, `w3` SwiGLU; the EmbeddingGemma window edge; the `nomic_bert` activation gate; GGUF vs SafeTensors for T5 with `H == num_buckets` and Jina-v2 fused / split FFN; T2 flash, asymmetric fast flash, and Q8 decode refusing `BidirectionalWindow`, and T1 `try_fast_flash_attention` accepting it).
- `crates/rustymetal/tests/encoders_suite/encoder_tokenizers.rs` (Metaspace prefixing, the Viterbi unknown candidate, GGUF `"t5"`) and `crates/rustymetal/tests/serve_tools_and_spec/encoder_serve.rs` (option refusals, connection bound, input and attention budgets).
- `crates/rustymetal/tests/encoders_suite/cross_encoder_rerank.rs` (the one-label `ClassHead` and its `sigmoid_f32` score, GGUF `cls` head, the `num_labels != 1` refusals, and the encoder `POST /v1/rerank` routes) and `crates/rustymetal/tests/encoders_suite/encode_pair.rs` (`BertProcessing` / `RobertaProcessing` / `TemplateProcessing` / GGUF pair layouts).
- `crates/rustymetal/tests/encoders_suite/wsp_encoders.rs` (`EncoderEditSession` fail-closed `BERT` refusal, mapped-weight refusal & detach, external clone exclusivity & fingerprint mismatch, Gemma `ProjectColumns`/`AddRank1` refusal & uniform-scale guard, single-fd post-validation rename TOCTOU resistance (default CoW clone attempt + forced `8 MiB` streaming fallback) + `split.no = u64::MAX` pre-staging refusal, T5 `F16` RNE narrow-back CoW GGUF export + exact `65519`/`65520` overflow boundary, `AddLowRank`, `0-ULP` LIFO rollback, GPU == CPU `Exact` parity, and post-`Drop` zero-leak verification).
