# FP contract: Nanbeige (looped Llama)

Tier T2 (`GPU == CPU`, 0-ULP) contract of the `nanbeige` GGUF architecture (Nanbeige4.3-3B: 22 distinct
decoder blocks run twice with the same weights, so 44 logical layers). Code: `crates/rustymetal/src/nanbeige.rs`
(the loop schedule), `gguf/config.rs` (metadata), `gguf/model.rs` (loader), the generic decoder in
`nn/model.rs` (`hidden`). General rules: [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Architecture

A block is the Llama block: `x = x + o_proj(attn(RMSNorm(x)))`, then `x = x + down(silu(gate(h)) * up(h))`
with `h = RMSNorm(x)`; GQA (48 heads, 8 KV heads, head size 128: the query width 6144 is not the hidden size
3072), RoPE on every head dimension (theta 120 000 000), no biases, no q/k norm, scale `1/sqrt(128)`. Nothing
else differs from `llama`: the converter permutes the Q/K rows as it does for Llama, and the loader un-permutes
them the same way (exact, also for quantised rows).

The loop (`modeling_nanbeige.py`, `NanbeigeModel.forward`; the reference's `build_arch_graph`):

- `{arch}.block_count` (22) is the number of **physical** blocks; `{arch}.num_loops` (2, default 1, at least
  1) passes run over them with the same weights. Logical layer `il` runs block `il % 22` and owns KV slot
  `il`: the cache holds 44 slots, each loop attends over its own keys and values.
- After every loop but the last the residual passes through the final RMSNorm (`output_norm`) again, unless
  `{arch}.skip_loop_final_norm` is true. After the last loop the final norm runs once, as for any model, before
  the LM head (the Hugging Face code applies it after each loop, including the last; same result).
  Uncached forward applies the same inter-pass norm for attention blocks.
  [Uncached loop](../crates/rustymetal/src/checkpoint.rs)
- With TQ4 boundary protection, Q8 covers the first and last logical KV slots, including
  the final pass. [TurboQuant persistence and boundary rules](FP_CONTRACT_TQ4.md#legacy-v2-boundary-layouts)
- Both keys are read as the reference reads them (a non-bool `skip_loop_final_norm` or `num_loops` 0 is
  refused); a looped file that omits them is a single pass.

`LlamaModel::layers` holds the 22 blocks once: the weights are shared, `config.num_layers` is the logical 44
(KV budget, `--ctx-size` estimates (the header estimator multiplies `block_count` by `num_loops`), the persisted-KV fingerprint, which names `nanbeige`).

## 2. What the loader refuses

The file must carry no MoE (`expert_count`), no sliding window below the context length, no partial RoPE
(`rope.dimension_count` other than the head size) and no RoPE scaling or `rope_freqs.weight`; each is refused
when the file is opened. Dense adapter merging, full fine-tuning, residual taps, steering and
control vectors, `imatrix` collection, rank-k abliteration export, and `excise_model` refuse looped
Nanbeige. `forward_batch_decode` falls back to per-slot forwards.

LoRA, DoRA and IA³ use physical adapter slots. Forward lookup wraps the logical layer index
modulo the physical block count. The same saved adapter can be used in training, generation, or
serving. AdamW scales reused layer parameters and their saved norms by `1 / loops`. Saved final
norm uses the same scaling when `skip_loop_final_norm` is false. See
[loop learning rates](FP_CONTRACT_DORA.md),
[Nanbeige replay](FP_CONTRACT_GRAD_CHECKPOINT.md#13-nanbeige-pass-bounded-checkpointing), and
[preference training](FP_CONTRACT_DPO.md).

Looped Nanbeige (`loops >= 2`) also supports:

- **Runtime pass clamping (`LlamaModel::set_loop_passes`, `--loop-passes N`):** clamps `nb.loops`
  to `N in 1..=loops` and updates `config.num_layers = nb.logical_layers()` (`nn/loop_spans.rs`),
  validated header-only pre-load (`exit 2` out-of-range) and folded into `serve` persisted KV
  `model_id` as `;loop_passes=N`.
- **Stochastic early-pass auxiliary exit loss (`--loop-aux-exit-weight W` in `[0.0, 0.5]`):**
  `checkpoint::hidden_nanbeige_with_aux` captures `x` at the end of sampled pass `k in 1..=loops - 1`
  (`pass + 1 == k`) before the inter-pass norm and shares fork-add backward under both `ck = 0` and
  `ck = 1` (`0-ULP` `GPU == CPU` and `ck = 0 == ck = 1`;
  [auxiliary exit contract](FP_CONTRACT_INKLING2.md#10-stochastic-early-pass-auxiliary-exit-loss---loop-aux-exit-weight----loop-passes-clamping)).

## 3. Tests

`tests/models_misc/nanbeige.rs`: a tiny random model (32 hidden, 4 heads, 2 KV heads, head size 16, 3 blocks, 2 loops;
`scripts/gen_nanbeige_fixture.py` writes the weights in the Hugging Face layout, a float64 PyTorch reference of
the modeling code and the GGUF the converter writes) agrees with the reference to 3e-6 in the logits with and
without `skip_loop_final_norm`, and a single-loop file with tied embeddings; GPU == CPU bit for bit; a cached
prefill equals token-by-token decode; removing the inter-loop norm fails the first test. The refusals above are
tested by name.

## 4. Tokenizer

`tokenizer.ggml.model = llama` (SentencePiece with scores and byte fallback) and
`tokenizer.ggml.metaspace.prepend_scheme = first`: the dummy `▁` goes only before a leading raw-text fragment,
never after a special token, and not before text that already starts with a space (llama.cpp's rule; before
this model the encoder added `▁` after every special token). The ids equal llama.cpp's on 40 corpus strings
(Chinese, mixed scripts, chat markers, tool XML, whitespace runs) in the three parse modes
(`tests/models_misc/nanbeige.rs`, ignored test with `RUSTYMETAL_NANBEIGE_VOCAB`; the unit test in `tests/gguf/gguf_tokenizer.rs`
needs no model).

## 5. Chat template, thinking and tool calls

The ChatML template with `<think>` blocks (the generation prompt opens `<think>\n`, `enable_thinking=false`
closes it empty), tools in a `<tools>` system turn and XML calls
`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` is rendered by
the Jinja engine byte for byte as Python jinja2: the committed fixture is a synthetic stand-in with the same
constructs (`tests/fixtures/nanbeige_chat_template.jinja`, 20 cases), and `tests/real_template_local.rs`
checks the real template read from the GGUF against local goldens (`scripts/gen_template_fixtures.py local`;
20 cases identical). The server's `Qwen4Xml` tool family is chosen from the template (the XML call layout),
reasoning is split into `reasoning_content`.

Measurements against llama.cpp: [EVAL.md](EVAL.md), "Nanbeige4.3-3B".
