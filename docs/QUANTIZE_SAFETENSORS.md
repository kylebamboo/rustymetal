# GGUF quantiser: safetensors input

Hugging Face safetensors directories to GGUF, as `convert_hf_to_gguf.py` writes them: the
derivation and the measurements. Part of the quantiser notes in [QUANTIZE.md](QUANTIZE.md); the
commands that reproduce the measurements are in [QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md),
"Reproducing".

## Safetensors input (`convert_hf_to_gguf.py`)

`rustymetal::hf_to_gguf` converts `LlamaForCausalLM`, `Qwen2ForCausalLM` and `Qwen3ForCausalLM`
directories (dense, F16/BF16/F32 safetensors, `tokenizer.json`) to F32/F16/BF16 GGUF:
byte-level BPE is the gpt2 path below, and WordPiece and Unigram `tokenizer.json` files are written
as GGUF `"bert"`/`"wpm"` and `"t5"` tokenizer metadata (below).
It also converts Mistral Small 4 (`Mistral4ForCausalLM`, or `Mistral3ForConditionalGeneration` with a
`mistral4` `text_config`, vision tower dropped) to GGUF `mistral4`: `kv_b_proj` is split into the
absorbed `attn_k_b` / `attn_v_b`, the stacked experts stay fused (`ffn_gate_up_exps`, `ffn_down_exps`),
and `attention.temperature_scale` / `temperature_length` carry the Llama-4 query temperature (the
reference converter omits them). FP8 checkpoints (`quantization_config`) are refused: convert from
a bfloat16 export. The tiny random `tests/fixtures/mistral4_tiny` checks the result against
transformers 5.x (logits agree to f32 round-off). `--pre pixtral` names the tokenizer's pre-tokenizer.
It also converts NemoChonk (`hf_to_gguf/nemochonk.rs`, before the shared planner): `model_type`
`nemochonk` or `nemotron_shortcut` on the root or `text_config`, or `architectures[0]` `NemoChonkForCausalLM` /
`NemotronShortcutForCausalLM` and the `ForConditionalGeneration` twins, to GGUF `nemochonk`.
The default pre-tokenizer is `tekken`. `consolidated-*.safetensors` is refused. See
[FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md).
It also converts `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM` and Qwen3.5
(`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, and their `ForConditionalGeneration` text configs)
through `hf_to_gguf/hybrid_moe.rs` (2-D, v5 3-D and packed 3-D experts, zero-centred norms,
`A_log`, value-head tiling); this page derives and measures the dense path. Those MoE and
Qwen3.5 directories (including v5 fused float experts) also load directly in `LlamaModel::load`,
and the `tests/quantize_ext` round-trip checks that the converted GGUF gives logits bit-identical
to the directory on CPU and GPU (synthetic checkpoints).
It also converts the bidirectional encoders (`hf_to_gguf/{encoder,encoder_st,encoder_tensors}.rs`,
picked in `Conversion::plan` before the decoder path) - `bert`, `roberta` (also `xlm-roberta` /
`camembert`), `nomic-bert`, `eurobert`, `jina-bert-v2`, `t5encoder` and `gemma-embedding` - so a Hugging Face or
SentenceTransformers encoder directory exports to a GGUF that `BertModel::from_gguf`,
`T5EncoderModel::from_gguf`, `GemmaEncoderModel::from_gguf` and `EncoderModel::load` read back:

- **Detection** (`encoder::detect_encoder_arch`, tried before `hf_arch`): `config.json`
  `architectures[0]` first (`BertModel`, `RobertaModel` / `XLMRobertaModel` / `CamembertModel`,
  `NomicBertModel`, `EuroBertModel` / `EuroBertForMaskedLM`, `JinaBertModel` / `JinaBertForMaskedLM`,
  `T5EncoderModel`, `Gemma3TextModel` / `Gemma3BidirectionalModel`; `BertModel` with `model_type`
  `jina_bert` / `jina-bert-v2` or `position_embedding_type = "alibi"` / `feed_forward_type = "geglu"`
  maps to `jina-bert-v2`), else
  `model_type` (`bert`, `roberta` / `xlm-roberta` / `camembert`, `nomic_bert` / `nomic-bert`,
  `eurobert`, `jina_bert` / `jina-bert-v2`, `t5`,
  `gemma3_text` only with `use_bidirectional_attention = true` or `is_causal = false`). Refused
  fail-closed: `modernbert`, `neobert` (no GGUF target), rerankers
  (`*ForSequenceClassification` or `sbert_ce_default_activation_function`), causal `gemma3_text`,
  non-absolute `position_embedding_type` (outside `jina-bert-v2` ALiBi), unsupported
  `feed_forward_type` (outside `jina-bert-v2` GeGLU), EuroBERT RoPE scaling, untied MLM heads,
  and `quantization_config` / `quantization` / `text_config` / `vision_config` / `audio_config`
  (multimodal or quantised checkpoints). Decoder
  architectures are unaffected; `modules.json` on a decoder checkpoint, and `embedding_config.json`
  anywhere, stay refused.
- **Tensors** (`encoder_tensors.rs`): the inverse of the `bert`/`t5`/`gemma-embed` GGUF maps.
  BERT / RoBERTa / `nomic-bert` / `jina-bert-v2`: `token_embd.weight`, `token_embd_norm.{weight,bias}`,
  `position_embd.weight` (BERT/RoBERTa), `token_types.weight`, and per layer
  `blk.N.attn_qkv` (fused `qkv`/`Wqkv`, non-Jina) or `blk.N.{attn_q,attn_k,attn_v}`, plus
  `blk.N.{attn_output,attn_output_norm.weight,attn_output_norm.bias,ffn_up,ffn_down,
  layer_output_norm.weight,layer_output_norm.bias}` (`nomic-bert` also `ffn_gate`; `jina-bert-v2`
  writes fused `mlp.gated_layers` to `ffn_up`, `mlp.wo` to `ffn_down`, and `mlp.layernorm` to
  `layer_output_norm`; biases only where the checkpoint has them).
  `eurobert` maps `embed_tokens` to `token_embd.weight`, `norm` to `output_norm.weight`, and per
  layer `blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down}`
  (full-head NeoX RoPE, default theta `250_000.0`, no scaling, no token-type table).
  `gemma-embedding` adds `output_norm.weight`, and per layer
  `blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_q_norm,attn_k_norm,attn_output,post_attention_norm,
  ffn_norm,ffn_gate,ffn_up,ffn_down,post_ffw_norm}` (the norm sandwich). T5 uses the
  `enc.blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_o,attn_rel_b,ffn_norm,ffn_gate,ffn_up,ffn_down}`
  and `enc.output_norm.weight` names.
  Buffer tensors are skipped (`embeddings.position_ids`, `.rotary_emb.inv_freq`, BERT/RoBERTa/Jina-BERT v2
  `pooler.dense.*`); shapes are checked against the config (`token_embd` = `[vocab, hidden]`,
  `token_types` = `[type_vocab_size, hidden]`, `attn_rel_b` = `[rel_buckets, heads]`,
  `attn_q_norm` / `attn_k_norm` = `[head_dim]`, other norms `[hidden]`, plus exact projection shapes
  for `eurobert` and `jina-bert-v2`), and duplicate or missing
  required tensors are refused. Only `gemma-embedding`'s RMSNorms (`output_norm`, the per-layer
  `attn_norm` / `post_attention_norm` / `ffn_norm` / `post_ffw_norm` sandwich, `attn_q_norm` /
  `attn_k_norm`) go through `TensorSource::ZeroCentredNorm` (stored `f32(w) + 1.0` as `F32`) - the
  same `w + 1` the SafeTensors loader adds, so a GGUF holds pre-shifted weights; a non-finite
  shifted value is refused.
- **SentenceTransformers layout** (`encoder_st.rs`, `modules.json` + `1_Pooling/config.json` +
  `2_Dense`..`4_Dense` + `Normalize`): `modules.json` entries must be `Transformer` (root only),
  `Pooling`, `Normalize` or `Dense` (paths are relative to the directory, no `..` / absolute
  paths); at most three Dense layers, whose `linear.weight` / `linear.bias` become
  `dense_2..4.{weight,bias}` with a non-`Identity` `activation_function` refused.
  `pooling_mode` (`none` / `mean` / `cls` / `lasttoken`) or the `pooling_mode_*` booleans become
  `{arch}.pooling_type` (0 none, 1 mean, 2 cls, 3 last), and `Normalize` / `nomic-bert` / `eurobert` /
  `jina-bert-v2` / `gemma-embedding` set `{arch}.normalize_by_default`; T5 supports Mean only. `input_files`
  includes the extra ST JSON/safetensors so the SIGBUS input-as-output guard covers them, and
  `lossless_outtype` scans the Dense shards too (and skips `embeddings.position_ids`).
- **Tokenizers**: the existing WordPiece/Unigram writers (below) carry the encoder tokenizers,
  plus Unigram's `padding_token_id` / `seperator_token_id` / `mask_token_id` from
  `tokenizer_config.json` / `config.json` (ids outside the vocabulary refused), control type
  for those ids, and the BPE path allows `cls_token`/`sep_token` and `BertProcessing` /
  `RobertaProcessing` post-processors only for encoders (decoder BPE refusals stay).
- **Tests** (`tests/hf_convert/hf_to_gguf_encoder.rs`, `tests/hf_convert/hf_to_gguf_encoder_ext.rs`): 0-ULP `to_bits()` F32/BF16/F16 parity of `BertModel`,
  `T5EncoderModel`, `GemmaEncoderModel` and `EncoderModel` for directory vs GGUF (CPU and GPU),
  the SentenceTransformers layout and poolings, and the refusal list above.

llama.cpp 1579b02 splits the converter into `convert_hf_to_gguf.py` plus `conversion/` (`base.py`,
`llama.py`, `qwen.py`) and `gguf-py/gguf/` (`gguf_writer.py`, `vocab.py`, `metadata.py`,
`utility.py`, `quants.py`, `tensor_mapping.py`). What it does for these architectures, and what we
reproduce:

- **hparams** come from `AutoConfig.from_pretrained(dir).to_dict()` (`base.py` 1857), so
  transformers 4.57's defaults matter: LlamaConfig fills `head_dim` (hidden/heads) and
  `num_key_value_heads` (heads); Qwen2/Qwen3Config default `num_key_value_heads` to 32 and Qwen3's
  `head_dim` to 128. We fill llama's as transformers does and **refuse** a qwen config without
  `num_key_value_heads`, or a Qwen3 config without `head_dim`, rather than guess. Other defaults
  used: `max_position_embeddings` 2048 (llama) / 32768, `rms_norm_eps` 1e-6, `rope_theta` 10000.
- **Metadata order** (`ModelBase.prepare_metadata` `base.py` 1754, `TextModel.set_gguf_parameters`
  2012, `LlamaModel.set_gguf_parameters` `llama.py` 165): `general.architecture`, `general.type =
  "model"`, `general.sampling.*` from `generation_config.json` (top_k and penalty_last_n i32, the
  rest f32), `general.name`, [`general.basename`, `general.finetune`, ...], `general.size_label`,
  `{arch}.block_count`, `.context_length`, `.embedding_length`, `.feed_forward_length`,
  `.attention.head_count`, `.attention.head_count_kv`, `.rope.freq_base` (f32),
  `.attention.layer_norm_rms_epsilon` (f32), `.attention.key_length` / `value_length` (if `head_dim`),
  `general.file_type` (0 F32, 1 F16, 32 BF16), llama only `llama.vocab_size` and
  `llama.rope.dimension_count`, `general.quantization_version`, (llama, if tokenizer_config has
  `add_prefix_space`) `tokenizer.ggml.add_space_prefix`, then the tokenizer.
- **Names and tensors** (`tensor_mapping.py`): `model.embed_tokens` → `token_embd`, `lm_head` →
  `output`, `model.norm` → `output_norm`, `model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj,
  self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}` → `blk.N.{attn_norm,
  attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_up,
  ffn_down}`. `rotary_emb.inv_freq` is dropped. `output.weight` exists exactly when `lm_head.weight`
  does (`tie_word_embeddings` is not consulted).
- **Order**: shards in sorted file-name order (`base.py` 268), each shard's
  tensors sorted by name (`utility.py` 331), so `layers.10` precedes `layers.2`.
- **Types** (`base.py` 1660-1701): 1-D tensors, `*_norm.weight` and names not ending in `.weight`
  (biases) are F32; matrices take `--outtype`. BF16 sources go through f32 (exact); F16 output is
  rounded to nearest even. The shared converter refuses a value whose F16 encoding overflows
  to infinity with `Error::Unsupported`. BF16 output is
  `(n + 0x7fff + ((n >> 16) & 1)) >> 16` (round to nearest even). Non-finite input values also
  return `Error::Unsupported`.
- **Llama 3.1 `rope_type: "llama3"`** (`LlamaModel.generate_extra_tensors`, `llama.py` 311;
  `hf_to_gguf::rope_freqs`): the converter writes no RoPE scaling key but generates
  `rope_freqs.weight`, F32 `[head_dim / 2]`, as the **first** tensor (it is counted in
  `general.size_label`). It computes in `torch.float32`: `freqs = 1 / base ** (arange(0, dim, 2) /
  dim)`, `wavelen = 2π / freq`, then 1 below `orig / high_freq_factor`, `factor` above
  `orig / low_freq_factor`, else `1 / ((1 - s) / factor + s)` with `s = (orig / wavelen - low) /
  (high - low)`. Bit-exactness needs torch's own operations: a Python number divided by a tensor is
  `t.reciprocal() * number`, `1 - t` is `rsub`, and the scalar-base `pow` is SLEEF 3.6
  `Sleef_powf4_u10` (AdvSIMD, fused multiply-add) on arm64. libm `powf` and correctly rounded
  powers each differ on about 2% of inputs, so we port SLEEF's `powf`. The port matched torch 2.16
  on 6.5M inputs, and the factors match on 11 parameter sets, including Llama 3.1 and 3.2 1B/3B
  (`tests/fixtures/llama3_rope_freqs.json`, `scripts/gen_llama3_rope_freqs_fixture.py`).
  `factor`, `low_freq_factor`, `high_freq_factor` and `original_max_position_embeddings` are
  required, as transformers 4.57 requires them. Each must be positive, with `high > low`.
  `rope_type` or the older `type` must say `llama3`. We refuse other keys, a `rope_theta` that
  differs from the top-level one, `rope_parameters` and `rope_scaling` that differ, and llama3 on
  non-Llama architectures. A synthetic Llama 3.1 directory converts to a whole file
  byte-identical to the reference converter's (llama.cpp tree of 2026-12-09, `--outtype f16`,
  fingerprint patched). rustymetal loads such a GGUF: a plain `llama` file's `rope_freqs.weight` becomes
  `Scaling::FreqDivisors` (llama.cpp's `freq_factors`; [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md)).
- **llama Q/K permutation** (`LlamaModel.permute`, `llama.py` 176; applied in `modify_tensors` 267):
  `w.reshape(n_head, 2, rows/n_head/2, ...).swapaxes(1, 2)` for q (and its bias) with the head count
  and for k with the KV head count. Qwen2/Qwen3 are not permuted.
- **Tokenizer** (`_set_vocab_gpt2` `base.py` 2586, `get_vocab_base` 2169, `SpecialVocab`
  `vocab.py` 50-414): `tokenizer.ggml.model = "gpt2"`; `.pre` from the fingerprint (below);
  `.tokens` for ids 0..vocab_size (`[PAD{i}]`, type 5, for missing ids); `.token_type` (i32: 1 normal,
  3 control for added tokens that are special or look special (`<|...|>`, ...), 4 user-defined for
  the other added tokens, with `▁` replaced by a space); `.merges` (strings, or pairs joined by a
  space with spaces inside a part written as U+0120); special ids (u32) from tokenizer_config's
  `{bos,eos,unk,sep,pad,mask}_token` resolved through `added_tokens`, then config.json's
  `*_token_id` (lists ignored), in that insertion order; `add_bos/eos/sep_token` from the
  post-processor (ByteLevel sets bos/eos false; TemplateProcessing sets bos true when its first
  token is the bos, and sep from the pair template) then tokenizer_config; `tokenizer.chat_template`
  (`chat_template.jinja` > `chat_template.json` > tokenizer_config); `.normalizer.nfc`;
  `.clean_spaces`. Llama checkpoints must declare `tokenizer_class: PreTrainedTokenizerFast` (as
  Llama 3 repos do): otherwise `AutoTokenizer` picks `LlamaTokenizerFast`, which adds a default
  `<unk>` token to the vocabulary.
- **WordPiece and Unigram tokenizers** (`hf_to_gguf/encoder_tok.rs`, `hf_to_gguf::tokenizer_gguf_metadata`):
  `tokenizer_metadata` dispatches on `model.type`; BPE keeps the gpt2 path above and the
  pre-tokenizer fingerprint stays BPE-only. WordPiece writes GGUF `"bert"`/`"wpm"` keys for
  `wordpiece_load` (phantom-space `▁` pieces: a `continuing_subword_prefix` such as `##` is
  stripped and `"bert"` written, an already-`▁` vocabulary is `"wpm"`; token types, special ids,
  `add_bos_token`/`add_sep_token`, normalizer lowercase/strip-accents flags, `clean_spaces`).
  Unigram writes GGUF `"t5"` keys for `unigram_gguf` (pieces, f32 scores, token types, special id
  keys, `add_space_prefix`, `remove_extra_whitespaces`, optional `precompiled_charsmap` decoded from
  base64; holes filled with `[PAD{id}]` type 5, score -10000). The WordPiece and Unigram
  round-trip tests compare `Tokenizer::from_gguf` with `Tokenizer::from_file` (metadata, no tensors).
  Tensor conversion also covers the encoder architectures (`encoder_tensors.rs`: `bert`, `roberta`,
  `nomic-bert`, `eurobert`, `jina-bert-v2`, `t5encoder`, `gemma-embedding`), not only the decoder architectures above. `add_*_token` flags come from `tokenizer.json`'s
  post-processor, not tokenizer_config.json. Refused because the GGUF loaders cannot match them:
  WordPiece null/missing or `NFC` normalizers, `BertNormalizer` with `clean_text=false` or
  `handle_chinese_chars=false`, non-punctuation pre-tokenizers (`WhitespaceSplit`, anything but
  `BertPreTokenizer`/`Whitespace`), post-processors other than
  `BertProcessing`/`RobertaProcessing`/`TemplateProcessing`/`ByteLevel` or with more than one
  prefix or suffix token; Unigram `byte_fallback`, `NFC`/`NFD`/`NFKC`/`NFKD`/`Strip`/`Prepend`
  normalizers, a `Replace` other than the space-collapse ` {2,}`/`\s+`, a second Precompiled
  charsmap, Metaspace with a replacement other than `▁`, other pre-tokenizers.
- **Pre-tokenizer fingerprint** (`get_vocab_base_pre` 2215): SHA-256 of Python's `str()` of
  `tokenizer.encode(chktxt)` (special tokens included). Supported: `0ef9807a...` llama-bpe (Llama 3),
  `e636dc30...`, `d4540891...`, `6e040dfe...` qwen2, `d30d75d9...` qwen35, `0e9433cb...` pixtral. We compute it with rustymetal's tokenizer.json
  implementation and a zero-dependency SHA-256. The converter's `tokenizer` is transformers'
  `AutoTokenizer`, which (4.57.6, `PreTrainedTokenizerFast.__init__`) rebuilds a **top-level**
  pre-tokenizer that has an `add_prefix_space` key with `tokenizer_config.json`'s
  `add_prefix_space` (default false; a non-boolean value makes the rebuild fail, which it ignores);
  a `Sequence` keeps its nested ByteLevel's flag. We apply the same override before hashing
  (`dir_pre_tokenizer_hash`). `--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral|tekken` (ours only) names the
  pre-tokenizer for a tokenizer whose fingerprint is not in the table (the converter refuses those).
  When `tokenizer_config.json` names `tokenizer_class: LlamaTokenizerFast` (DeepSeek-R1-Distill-Qwen
  does), transformers replaces tokenizer.json's post-processor with one that adds the bos
  (`add_bos_token`, default true) and eos (`add_eos_token`, default false), so the fingerprint text
  starts with the bos token; we apply the same template before hashing. That gives the reference
  table's `deepseek-r1-qwen` hash (`b3f499bb4255…`), so DeepSeek-R1-Distill-Qwen is recognised
  without `--pre`. Without that template it would hash as plain `qwen2`. Such a config whose
  `unk_token` is missing, or not null and not in the vocabulary, is refused: transformers would add
  a default `"<unk>"` token, which changes the vocabulary.
- **`general.name` and friends** (`hf_to_gguf::metadata`, a port of gguf-py `metadata.py`
  `Metadata.load` / `apply_metadata_heuristic` / `get_model_id_components` / `id_to_title` /
  `set_gguf_meta_model`, and `base.py` `prepare_metadata`). First set wins:
  1. The `README.md` model card's YAML front matter: `name`/`model_name`, `author`/`model_author`/
     `model_creator`, `version`, `organization`, `description`, `finetune`, `basename`/`model_type`,
     `size_label`, `url`/`doi`/`uuid`/`repo_url` (written as `general.source.*`), `license` (a list
     joined by `,`), `license_name`, `license_link`; `tags` + `pipeline_tag` and `languages` +
     `language` are appended; `base_model` and `datasets` (strings, Hugging Face ids or URLs) become
     `general.base_model.N.*` / `general.dataset.N.*` with a count.
  2. `_name_or_path` in `config.json`, if it has at most one `/`: the name (title-cased), the
     organization, and the basename, finetune, version and size label from its dashed parts.
  3. The directory's last path component as given (Python's `Path.name`: `.` gives an empty name,
     which is not written), parsed the same way. So `--input .` (or `dir/.`) takes nothing from
     the directory's real name, exactly as `convert_hf_to_gguf.py .` does; without a card or
     `_name_or_path` it writes no `general.name`. Pass `--name NAME`, or the directory's real
     path (`--input ../my-model`, `--input "$PWD"`), to get one.

  `--name` then replaces `general.name` only, and `general.size_label` falls back to the parameter
  count (`utility.py` 21). The dashed-name parser follows the Python rules exactly: version parts
  (`v1.2`, `iter3`, `2507`), quant types (`Q4_K_M`, `BF16`), size labels after the first part
  (`7B`, `8x7B`, `A3B`, `small`, ...; `7b1` → `7.1B`; a size more than 7/8 away from the parameter
  count is a context length and joins the finetune, lower-cased), `chat`/`instruct`/`vision`/
  `lora` finetunes, and the basename from the leading parts. Empty strings are not written.

  **YAML.** We read a subset of YAML: top-level `key: value` lines with plain, quoted or one-line
  `[flow]` values, and block sequences of scalars, typed as PyYAML's `safe_load` types them
  (`yes`, `1.0`, `0x1f` are not strings), with the converter's two text fixes (`- no` quoted, tabs
  to two spaces). A plain value may also start on, or continue onto, indented lines
  (`base_model:` then `  Qwen/Qwen3-0.6B`); it is folded as PyYAML's `scan_plain` folds it (lines
  trimmed, one line break → a space, `n` blank lines → `n` newlines, a comment ends it). An
  indented block whose first line is `key:` is a nested mapping. Keys the converter does not read
  are skipped without being parsed (nested `model-index`, `widget`, `extra_gated_*` block
  scalars). A key it does read whose value is outside the subset (block scalar `|`/`>`, nested
  mapping, multi-line quoted or flow scalar, a mapping as a `base_model` entry, a date-like
  scalar) or that PyYAML rejects (a value starting with `,`, `]` or `}`, a quoted key followed by
  `:` and no space, a flow item containing `?`, `[`, `{` or `}`, text after a comment inside a
  multi-line scalar, `key: value` on a continuation line) is **refused** with an error, as is a
  non-string where the converter would write a string (it crashes on those). Character classes are ASCII where
  Python's are Unicode (`\d`, `isdecimal`), which only matters for non-ASCII digits in a name.

  **Evidence.** `scripts/gen_hf_metadata_fixtures.py` runs gguf-py's code on 317 cases (59 dashed
  directory names × 3 parameter counts, 12 `_name_or_path` values, 52 model cards including
  Qwen3- and Llama-3.1-style ones, CRLF, BOM, duplicates, values on the next line, folded
  multi-line scalars, 21 cards PyYAML rejects, `--name`) and 89 YAML scalars; the unit test
  `hf_to_gguf::metadata::agrees_with_gguf_py` gets the same keys, values and order on all 263
  the converter writes outside the cards marked as beyond our subset, and refuses the other 54
  (50 it crashes on, 4 we do not parse). Eight synthetic
  checkpoints with such names, cards and `_name_or_path` values convert to whole files
  byte-identical to `convert_hf_to_gguf.py --outtype f16` (with its fingerprint check patched for
  the synthetic tokenizers). 14 mutants of the port (title-case exception, bloom notation, the 7/8
  rule, word-size removal, trailing-version basename, the `/` count, key order, the Norway fix,
  card key priority, base-model repo URL, non-string entries, empty strings, the size-label
  fallback, canonicalised directory names) are all caught by that test.
- **GLM-5.4 `glm_loop`:** `hf-to-gguf` and float `quantize --type f16|bf16|f32` stream a
  text GGUF using the dedicated converter. It dequantises unstacked MXFP8 routed experts and
  keeps loop gate dtypes. `model.visual.*` and `visual.*` tensors are skipped automatically.
  `--ple-only` and direct quantised conversion from the HF directory are refused.
  [GLM-5 conversion contract](FP_CONTRACT_GLM5.md#streaming-hugging-face-conversion)
- **Refused**: other architectures (e.g. Mistral, Mixtral, Phi-4, Gemma). Inkling 2 conversion uses a dedicated planner: float `hf-to-gguf` / `quantize --type f16|bf16|f32` uses `hf_to_gguf/inkling2.rs` ([FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8). RoPE scaling: a
  non-null `rope_scaling` or `rope_parameters` with any key other than `rope_theta` and
  `rope_type`/`type: "default"` (plus `partial_rotary_factor` and `mrope_*` on Qwen3.5;
  `hybrid_moe::check_rope_config`), except Llama `rope_type: "llama3"` (above); a sentencepiece
  `tokenizer.model` with no `tokenizer.json`, or beside a BPE `tokenizer.json` (WordPiece/Unigram
  directories that ship both are converted to metadata); Unigram `byte_fallback`; `tokenizer.json`
  model types other than BPE, WordPiece and Unigram; normalizer/pre-tokenizer/post-processor shapes
  the GGUF loaders cannot match (above); rerankers and
  sentence-transformers directories (decoder checkpoints and `embedding_config.json`; the encoder
  arches above accept `modules.json` layout described there), multimodal checkpoints unless
  `hf-to-gguf --text-only` (strips multimodal towers, unwraps `language_model` prefixes, and promotes
  `text_config`; quantised checkpoints stay refused), unknown tensors; encoder families without a GGUF target (`modernbert`, `neobert`), causal `gemma3_text`, and SentenceTransformers entry types other than
  `Transformer`/`Pooling`/`Normalize`/`Dense` or more than three Dense layers.

### Shared converter shard selection and output

The shared converter uses the sorted, deduplicated filenames in the index's `weight_map` when
all listed paths exist. An absent index or a valid index with a missing shard falls back to
`model.safetensors` if present, then to sorted `model*.safetensors` entries. Malformed JSON, a
missing or non-object `weight_map`, non-string values, and filenames starting with `.` or
containing `..`, `/`, or `\` return `Error::Format`. An empty selection returns
`Error::InvalidArgument`. The planners reject duplicate tensor names that map to the same GGUF name.

`hf-to-gguf` refuses a destination whose canonical path matches a selected shard,
`model.safetensors.index.json`, `config.json`, `tokenizer.json`, `tokenizer.model`,
`tokenizer_config.json`, `chat_template.jinja`, `chat_template.json`,
`generation_config.json`, `README.md`, or a protected SentenceTransformers file.
This also catches symlinks that resolve to those paths. NemoChonk checks its
discovered shard paths as well as the shared input list. Inkling 2 adds
`hf_quant_config.json` to the list. The streamed quantiser's `HfSource` uses the
shared list. `ReplacingFile` renames the completed GGUF over the destination and
removes its partial file on a returned conversion error.

`quantize --input <dir> --type q4_k_m` quantises the lossless conversion (F16 if every matrix is
F16, BF16 if every one is BF16, else F32) directly from `gguf_quantize::HfSource` with no
intermediate file: standard architectures (`hf_to_gguf/stream.rs`) and `glm_loop` open shards via
zero-GPU, zero-`mmap` `DiskSafeTensors` (`read_range_into`) and stream both 2-D and 3-D layouts
(`Direct`, head-aligned Llama Q/K permutation, `SsmOut`, `ExpertStack2D`, `ExpertSlice3D`, `KvB`)
under the unified `SLAB_BUDGET_BYTES = 64 MiB` cap (`gguf_write::slab_rows_for_budget`), while
NemoChonk directories route through `NemoChonkSource` (`read_exact_at`, zero `mmap`, zero GPU
init, same `64 MiB` cap across `Direct`, `GdpReorderRows`, `GdpConvCat`, and `ExpertSlabs`;
`ple_export != PleOnly`). Single- and multi-shard disk GGUF inputs likewise stream through
unmapped header-only positioned reads (`DiskGguf` via `gguf::open_split_files_unmapped`, zero
`mmap`, zero Metal buffers) under the same `64 MiB` slab cap, and `gguf_quantize::quantize`
eagerly warms static IQ lookup tables (`reference::gguf_quant::warm_tables`) before encoding
rows in place via zero-allocation `reference::gguf_quant::quantize_row_into`. Any tensor whose
minimum streaming unit exceeds `64 MiB` is refused with `Error::Unsupported`.
In all cases whole-row `sigma2` statistics and 3-D per-expert imatrix weights (indexed by global
expert slice) are preserved, so the output is byte-identical to converting to a GGUF file and
quantising whole tensors (tests `quantize_hf_stream`,
`expert_slabs_match_whole_tensor_bytes_across_formats_and_imatrix`, and
`tests/quantize_suite/{slab_cap,slab_cap_parity}.rs`: synthetic llama with permuted Q/K, Llama 3.1
`rope_freqs`, qwen2, qwen3 with mixed dtypes, Qwen3-MoE with v5 3-D experts, Qwen3.5 and
Qwen3.5-MoE, and NemoChonk; K-quant mixes, pure, legacy, imatrix types, `--tensor-type` /
`--output-tensor-type`; 1 and 3 threads); the result equals `convert_hf_to_gguf.py --outtype f16|bf16` + `llama-quantize` for F16/BF16 checkpoints. The
measurements below were taken with `llama-quantize` 1.1.1 (historical). The pinned reference is now
1.2.0, whose quantised files differ only in their 4-dimension tensor headers, and we now write those
too ([QUANTIZE.md](QUANTIZE.md), Reference pin). `hf-to-gguf` and `quantize` also take `--no-ple` (omit PLE / Engram lookup tables; metadata, the tokenizer and the layer projections stay) and `--ple-only` (export only that lookup shard; layer weights and `tokenizer.*` metadata are dropped). The two flags cannot be combined (exit 2). `quantize` has no `--text-only`.

## Measurements

| Directory | Compared with | Result |
|---|---|---|
| Qwen3-Embedding-0.6B weights as an f16 HF directory (Qwen3 tokenizer) | `convert_hf_to_gguf.py --outtype f16` | whole file identical (1,197,624,960 bytes) |
| the same weights as bf16 | `--outtype f16`, `bf16`, `f32` | whole files identical |
| synthetic llama (F16, untied, permuted Q/K, sampling config, chat template), qwen2 (BF16, tied, biases), qwen3 (F32 tied; BF16 untied) | `--outtype f16/bf16/f32` (fingerprint patched: synthetic tokenizers) | 12 / 12 whole files identical |
| synthetic llama/qwen2/qwen3 with dashed names (`Qwen3-0.6B-Instruct-v2`, `Meta-Llama-3.1-8B-Instruct`, `tiny-7b-32k`, `Mixtral-8x7B-v0.1`, ...), Qwen3- and Llama-3.1-style model cards, base models, datasets and `_name_or_path` values | `--outtype f16` (fingerprint patched) | 8 / 8 whole files identical |
| the f16 directory, `--type q4_k_m --imatrix` | `convert_hf_to_gguf.py` + `llama-quantize --imatrix` | whole file identical |
| Qwen3.5-9B (BF16, 4 shards, 18.0 GB), `--type q4_k_m` | the earlier two-step path (temporary BF16 GGUF, then quantise) | whole file identical (5,681,018,240 bytes); peak extra disk 23.6 GB -> 5.6 GB (the 18.0 GB temporary file is gone); max RSS 18.9-25.0 GB -> 14.0 GB, peak footprint 12.3-12.7 GB both; 34.9 s -> 26.8 s wall, warm page cache, all cores |

The real-weight directories were built from the F16 GGUF (no bf16 HF checkpoint of a supported
architecture was on disk; the MLX one is 4-bit), so the f16 one is exactly those weights.

- **Logits.** The converted GGUF loads in rustymetal with logits bit-identical to loading the directory
  directly (F16 from the f16 directory, BF16 from the bf16 one; GPU, all 151,669 logits of a 6-token
  prompt), and the synthetic llama/qwen2/qwen3 conversions too, on CPU and GPU.
- **llama.cpp.** 20 greedy tokens from `llama-simple` on our converted F16 file, from rustymetal on the
  same file and from rustymetal on the directory agree for 3 / 3 prompts ("The capital of France is",
  "def fibonacci(n):", "Once upon a time, in a small village,").
- **Fingerprints.** The directory fingerprint equals transformers 4.57.6's on the Qwen3 tokenizer
  (`e636dc30...`, qwen2), the Llama 3 and Qwen fixtures, and the GPT-2-style fixture (top-level
  ByteLevel with `add_prefix_space: true`) with `tokenizer_config.json` absent, `false`, `true`,
  `null` or naming `GPT2TokenizerFast` (test `converter_fingerprint_follows_transformers_add_prefix_space`).
  An earlier note here said our tokenizer inserted the prefix space before a leading newline
  differently from Hugging Face's. That was wrong: our tokenizer.json encoding equals `tokenizers`
  0.23.3's (0 mismatches on 946 leading/trailing-whitespace strings, covering `\n`, `\t`, `\r\n`,
  U+0085, U+00A0, U+2028, U+3000 and others, on each of the five fixture tokenizers, with
  `add_prefix_space` true at the top level, true inside a `Sequence`, and false). The difference
  was transformers' override above, which the fingerprint now follows. Four mutants of the override
  (none, default true, `null` read as false, reaching into a `Sequence`) are caught.
