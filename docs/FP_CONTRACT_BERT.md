# FP Contract: Bidirectional BERT / `nomic-bert` Encoder & WordPiece

Part of [FP_CONTRACT.md](FP_CONTRACT.md).

The multimodal `encode_inputs_embeds` and `embed_batch_inputs_embeds`
entry points require a positive `max_position_embeddings` and use checked addition
for `T + pos_id_offset` before splicing. See the
[multimodal context bounds](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2).

## 1. Post-LayerNorm Bidirectional Encoder (`rustymetal::bert`)

- **Architectures (`BertArch`):**
  1. **`BertArch::Bert`** (`model_type = "bert"`, GGUF `general.architecture = "bert"`, e.g. `BAAI/bge-*-en-v1.5`, `all-MiniLM-L6-v2`):
     - Input embedding: `x = LayerNorm(word_emb[tokens] + pos_emb[0..T] + token_type_emb[types], eps)`. Sequences longer than `max_position_embeddings` fail closed with `Error::InvalidArgument`.
     - Per layer `i`: bidirectional scaled dot-product self-attention (`AttnMask::None`, `scale = 1 / sqrt(head_dim)`), `u = LayerNorm(x + o_proj(attn), eps)`, `x = LayerNorm(u + down(gelu(up(u))), eps)`.
  2. **`BertArch::NomicBert`** (`model_type = "nomic_bert"`, GGUF `general.architecture = "nomic-bert"`, e.g. `nomic-embed-text-v1`, `nomic-embed-text-v1.5`):
     - Input embedding: `x = LayerNorm(word_emb[tokens] + token_type_emb[types], eps)` (no learned `position_embeddings`).
     - Per layer `i`: NeoX split-half RoPE (`traditional = rotary_emb_interleaved`, default `false`, `rotary_emb_base` e.g. `1000.0`) applied to `Q` and `K`, bidirectional attention, `u = LayerNorm(x + out_proj(attn), eps)`, SwiGLU FFN `x = LayerNorm(u + fc2(swiglu(fc12_gate(u), fc11_up(u))), eps)` (`fc12` is the `silu`-gated branch; `fc11` is `up`).

- **GELU Specifications (`GeluKind`, evaluated in `F32`):**
  - **`GeluKind::Erf`** (HF SafeTensors `bert` with `"hidden_act": "gelu"` or no `hidden_act`):
    `gelu_erf_f32(x) = (0.5 * x) * (1.0 + erf_f32(x * FRAC_1_SQRT_2))`, where `erf_f32(z)` evaluates a degree-5 Chebyshev odd polynomial `z * P(z^2)` on `|z| <= 1.0`, Abramowitz & Stegun 7.1.26 (`t = 1 / (1 + 0.3275911 * |z|)`, 5-term Horner polynomial times `exp(-min(|z|, 4)^2)`) on `1.0 < |z| < 4.0`, and returns `±1.0` for `|z| >= 4.0` (three regions, two of them polynomial; built from T2 elementwise ops in `bert::erf_f32`) (`|err| <= 1.8e-7`, `<= 3` ULP everywhere, `gelu(-inf) = 0`, `gelu(+inf) = +inf`, `NaN` canonical).
  - **`GeluKind::Tanh`** (HF `"gelu_new"` / `"gelu_pytorch_tanh"` / `"gelu_fast"`, and **every** GGUF `bert` file, matching `llama.cpp` `LLM_FFN_GELU`): `gemma4::gelu_tanh_f32`. A GGUF conversion of an erf-GELU checkpoint therefore runs tanh GELU and is not bit-identical to the safetensors original. Other `hidden_act` values are refused.

- **Cross-Encoder Classification Head (`bert::head`, `ClassHead`):**
  - Loaded only when both weight tensors are present for the architecture (`ClassHead::Bert`: `pooler.dense` then
    top-level `classifier`; `ClassHead::Roberta`: `classifier.dense` then `classifier.out_proj`), so an embedding
    checkpoint with none of them still loads (`has_class_head() == false`). GGUF maps `cls` → `pooler.dense`
    (RoBERTa: `classifier.dense`) and `cls.output` → `classifier` (RoBERTa: `classifier.out_proj`); unmapped `cls.*`
    (MLM `cls.predictions`, `cls.norm`) stay skipped. `num_labels` (HF `config.json` `num_labels`, GGUF
    `{arch}.classifier.output_labels`) other than 1, or a second linear whose output is not 1, is
    `Error::Unsupported`; shapes other than `D x D` then `1 x D` are `Error::Format`.
  - `relevance_score(tokens, token_type_ids)` runs one `forward_with_types(tokens, Some(token_type_ids))`, takes
    `h[0]`, and evaluates `sigmoid_f32(classifier(tanh_f32(pooler_dense(f32(h[0])))))` (BERT) — both linears and `h[0]`
    widened to `F32`, `inkling2::tanh_f32` and `linear::sigmoid_f32` — `Error::Unsupported` when no head is loaded.
  - `Tokenizer::encode_pair(query, document)` → `(ids, type_ids)`: text on each side tokenized with
    `add_special_tokens = false`; `BertProcessing` / GGUF `bert` pairs are `[cls] query [sep] document [sep]` with
    types 0 then 1; `RobertaProcessing` / GGUF `roberta` / `xlm-roberta` are `[cls] query [sep] [sep] document [sep]`
    with all types 0; a `TemplateProcessing` `pair` keeps each item's `type_id`. A tokenizer with no pair template
    (and every other architecture) is `Error::Unsupported`.

- **Pooling, Matryoshka Slicing & L2 Normalisation:**
  - `Pooling::Cls` (`h[0]`), `Pooling::Last` (`h[T_valid - 1]`), `Pooling::Mean` (`sum_{t < T_valid} h[t] / T_valid` in `F32`), `Pooling::None` (`[T, D]`).
  - Optional SentenceTransformers `2_Dense` projection (`dense_2.weight`) runs after pooling, followed by optional Matryoshka truncation `out[.., 0..dim]` (`1 <= dim <= D_out`) and `F32` L2 normalisation `x / max(sqrt(sum(x^2)), 1e-12)` (`torch.nn.functional.normalize`; the shared `embed::l2_normalize_f32`, re-exported as `bert::l2_normalize_f32`, that the causal `Qwen3-Embedding` path also uses, so the same vector gives the same bits on both, [FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md) §3).
  - API: `BertModel::forward` / `forward_with_types` (unpooled `[T, D]`), `forward_batch(sequences, pad_id)` (unpooled `[B, T_max, D]` + lengths), `embed(tokens, pooling, normalize)`, `embed_truncated(.., dim, ..)`, and `embed_batch` (pooled `[B, D_out]`).
  - Ragged `forward_batch` / `embed_batch` apply an exact `F32` additive key-padding mask (`0.0` on valid keys, `-inf` on padded keys) and mask-aware pooling.

- **Bit-exactness:** `0` ULP `GPU == CPU` across all layers, activations, pooling modes, dense/MLX-quantised SafeTensors, and GGUF weights of every type the loader accepts (`F32`, `F16`, `BF16` and the 26 block-quantised types of `gguf::SUPPORTED_QUANT`, `Q8_0` .. `PTQ1_0`; 2-D tensors only), which all run the shared GGUF matmul kernels (`tests/encoders_suite/bert.rs` exercises `F32` and `IQ3_XXS` / `IQ3_S`); and `0` ULP between `F32` SafeTensors (with `GeluKind::Tanh`) and `F32` GGUF (separate Q/K/V and fused QKV alike).

## 2. WordPiece Tokenizer (`tokenizer::wordpiece`, loaders in `wordpiece_load.rs`)

- **Hugging Face `tokenizer.json` (`"model": {"type": "WordPiece"}`):**
  - `BertNormalizer` (`clean_text`: removes `\0`, `U+FFFD`, and `Cc`/`Cf`/`Co` excluding `\t`/`\n`/`\r`, maps `\t`/`\n`/`\r` and `Zs` to `' '`; `handle_chinese_chars`: pads CJK ideographs with spaces; `lowercase`: Unicode lowercase; `strip_accents`: canonical NFD via `nfc_tables` + `Mn` filtering).
  - `BertPreTokenizer`: splits on whitespace and isolates ASCII punctuation/symbols and Unicode `P*` characters.
  - Greedy longest-match-first subword scan (`continuing_subword_prefix`, default `"##"`), rolling back the whole word to `unk_token` on any unmatched suffix or when `chars().count() > max_input_chars_per_word` (default `100`).
  - Vocabulary and added-token IDs must be unsigned integers below `2^24`. Distinct token
    strings cannot share an ID. `unk_token` defaults to `"[UNK]"` and must resolve to a
    vocabulary entry or an added token.
- **GGUF `LLAMA_VOCAB_TYPE_WPM` (`"tokenizer.ggml.model" = "bert"` / `"wpm"`):**
  - Matches `llama.cpp`'s `▁` (`U+2581`) phantom-space vocabulary convention (`▁`-prefixed
    word starters, bare `##`-stripped continuations, verbatim `CONTROL` specials).
  - `tokenizer.ggml.token_type`, when present, must be an `i32` array with one entry per token.
    `tokenizer.ggml.add_sep_token` defaults to `true`. The loader uses the first in-range ID
    from `tokenizer.ggml.seperator_token_id`, `tokenizer.ggml.separator_token_id`, and
    `tokenizer.ggml.eos_token_id`, in that order, or falls back to `102`. The primary
    `seperator_token_id` key must fit in `u32` if present. Loading fails when
    SEP insertion is enabled and the resolved ID is outside the vocabulary. CLS defaults to `101`.
- **Evidence:** `crates/rustymetal/tests/encoders_suite/bert.rs`; cross-encoder head and encoder `/v1/rerank`: `crates/rustymetal/tests/encoders_suite/cross_encoder_rerank.rs` (BERT and RoBERTa head scores against a manual `f32` reference, GGUF `cls` head matching SafeTensors bit for bit, the `num_labels` refusals, ModernBERT / Gemma / T5 having no head, encoder `/v1/rerank` JSON, `413`, `context_length_exceeded` and no-head `400`); pair layouts: `crates/rustymetal/tests/encoders_suite/encode_pair.rs`.
- **Serving:** `rustymetal serve -m <bert or nomic-bert model>` starts the encoder server, which serves `/v1/embeddings`, `/api/embed`, and (with a one-label head) cross-encoder `/v1/rerank` / `/rerank` from `BertModel` checkpoints ([SERVE_REFERENCE.md](SERVE_REFERENCE.md#encoder-models), [FP_CONTRACT_ENCODERS.md](FP_CONTRACT_ENCODERS.md)); the Rust API and the C / Python bindings ([capi.md](capi.md)) also embed them.
