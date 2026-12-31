# Quantising models

rustymetal writes GGUF files that llama.cpp (and rustymetal) load: the K-quant mixes (Q2_K..Q5_K_M/S/L),
IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S/IQ2_M, IQ3_S/IQ3_XXS, IQ4_NL/IQ4_XS, Q8_0, Q6_K, the legacy Q4_0/Q4_1/Q5_0/Q5_1, MXFP4_MOE, two-level NVFP4 (with F32
companion `.scale` tensors), ternary TQ1_0/TQ2_0, pure single-type variants, and
plain F16/BF16/F32 conversions of Hugging Face checkpoints. The full `--type` list and the per-tensor
override flags are in [CLI_QUANTIZE.md](CLI_QUANTIZE.md) §1.2; this guide walks through the common ones. On the models measured, the output is
byte-identical to `convert_hf_to_gguf.py` and `llama-quantize` (pinned: Homebrew llama.cpp 1.2.0, ggml
1.3.0, whose 4-dimension tensor headers we write too; docs/QUANTIZE_MEASUREMENTS.md has the evidence,
docs/QUANTIZE.md the exact rules).

```
rustymetal quantize --type TYPE --input IN --output OUT.gguf [options]
```

(`rustymetal` is the unified binary from `cargo install --path crates/rustymetal`; without installing it,
`cargo run --release -p rustymetal -- quantize ...` runs the same code. `rustymetal quantize --help` lists
every option.)

## From a GGUF file

The input's matrices must be F32, F16 or BF16 (an already-quantised tensor is refused):

```
rustymetal quantize --type q4_k_m --input model-f16.gguf --output model-Q4_K_M.gguf
```

| `--type` | Result | llama-quantize equivalent |
|---|---|---|
| `q4_k_m` (or `q4_k`) | Q4_K, with Q6_K for the output embedding and some attn_v/ffn_down layers (Q5_K attn_v on 70B models) | `Q4_K_M` |
| `q4_k_pure` | every matrix Q4_K | `--pure Q4_K_M` |
| `q6_k` | every matrix Q6_K | `Q6_K` |
| `q8_0` | every matrix Q8_0 | `Q8_0` |
| `q5_k_m` / `q5_k_s`, `q4_k_s`, `q3_k_l` / `q3_k_m` / `q3_k_s`, `q2_k`, `q2_k_s` | the K-quant mixes of the same name (`q2_k_s` needs `--imatrix`, as in `llama-quantize`) | same name |
| `iq4_xs`, `iq4_nl` (and `*_pure`) | IQ4 non-linear 4-bit mixes | `IQ4_XS`, `IQ4_NL` |
| `iq3_s`, `iq3_xxs` (and `*_pure`) | IQ3 D4-lattice 3-bit mixes (`iq3_xxs` and `iq3_xxs_pure` require `--imatrix`) | `IQ3_S`, `IQ3_XXS` |
| `iq2_m`, `iq2_s`, `iq2_xs`, `iq2_xxs` (and `*_pure`) | IQ2 E8-lattice 2-bit mixes (all require `--imatrix`; tensors encoded as `IQ2_XXS`/`IQ2_XS` fail closed before writing if per-tensor importance weights are absent) | `IQ2_M`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` |
| `iq1_m`, `iq1_s` (and `*_pure`) | IQ1 E8-lattice 1.56–1.75-bit mixes (all require `--imatrix`; tensors encoded as `IQ1_S` fail closed before writing if per-tensor importance weights are absent, while `IQ1_M` accepts missing per-tensor weights) | `IQ1_M`, `IQ1_S` |
| `q5_1`, `q5_0`, `q4_1`, `q4_0` | legacy 32-value block types | same name |
| `mxfp4_moe` | 3-D MoE expert tensors MXFP4, the rest Q8_0 | `MXFP4_MOE` |
| `nvfp4` | two-level NVFP4 weights with companion F32 `<base>.scale` tensors (unaligned `K % 64 != 0` falls back to F16 by default) | — |
| `tq1_0`, `tq2_0` | ternary TQ1_0 (`54 B / 256`) / TQ2_0 (`66 B / 256`) blocks with inline `f16` scales for BitNet / ternary-trained models (untied `output.weight` / tied `token_embd.weight` promotes to `Q6_K` or `Q8_0`; unaligned `K % 256 != 0` falls back to `F16` by default) | `TQ1_0`, `TQ2_0` |

The rows above are the common choices; the full list with the bits-per-weight guidance is in
CLI_QUANTIZE §1.2.

Norms and other 1-D tensors are copied. A matrix whose rows are not a multiple of 256 falls back
as llama.cpp does (Q4_K to Q5_0, Q6_K to Q8_0, IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS/IQ1_S/IQ1_M to IQ4_NL, else F16). The mixes (`q4_k_m` and the other
K-quant mixes) know 21 architectures (`K_MIX_ARCHS` in `gguf_quantize/plan.rs`, including `nemochonk`, `inkling2`, `inkling2_loop`; CLI_QUANTIZE §1.2); the uniform types work for any architecture.

## From a Hugging Face directory

`LlamaForCausalLM`, `Qwen2ForCausalLM` (including DeepSeek-R1-Distill-Qwen),
`Qwen3ForCausalLM`, `Qwen2MoeForCausalLM` and `Qwen3MoeForCausalLM` (2-D `experts.{0..E}` or
transformers v5 fused 3-D `experts.gate_up_proj`), Qwen3.5 (`Qwen3_5[Moe]ForCausalLM` /
`ForConditionalGeneration`), Mistral Small 4 (`Mistral4ForCausalLM`, or
`Mistral3ForConditionalGeneration` whose `text_config.model_type` is `mistral4`; FP8
`quantization_config` is refused), and NemoChonk (`model_type` `nemochonk` or `nemotron_shortcut` on the root or `text_config`,
or `NemoChonkForCausalLM` / `NemotronShortcutForCausalLM` and the `ForConditionalGeneration` twins;
streamed by `hf_to_gguf/nemochonk.rs`, default pre-tokenizer `tekken`, `consolidated-*.safetensors` refused)
checkpoints with F16/BF16/F32 safetensors and a `tokenizer.json`
(byte-level BPE for the gpt2 path, or WordPiece/Unigram for GGUF `"bert"`/`"wpm"`/`"t5"` tokenizer
metadata matching the GGUF loaders). Bidirectional encoders (`bert`, `roberta` incl. `xlm-roberta`,
`nomic-bert`, `eurobert`, `jina-bert-v2`, `t5encoder`, `gemma-embedding`) convert too, including SentenceTransformers
directories (`modules.json`, `1_Pooling`, `2_Dense`..`4_Dense`, `Normalize`); see
[QUANTIZE_SAFETENSORS.md](QUANTIZE_SAFETENSORS.md). Inkling 2 mixed-precision directories convert only as float `f16` / `bf16` / `f32` (`hf-to-gguf`, or `quantize --type` of those three; [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8). An Inkling 2 vision tower needs `hf-to-gguf --text-only`. GLM-5.4 `glm_loop` checkpoints also
take a dedicated float path with either command, including when routed experts use MXFP8.
The GLM-5.4 converter automatically omits vision tensors with the supported prefixes.
[GLM-5 conversion contract](FP_CONTRACT_GLM5.md#streaming-hugging-face-conversion)

Example Qwen3 commands:

```
rustymetal quantize --type f16 --input ./Qwen3-0.6B --output qwen3-0.6b-f16.gguf      # convert only
rustymetal quantize --type q4_k_m --input ./Qwen3-0.6B --output qwen3-0.6b-Q4_K_M.gguf  # convert and quantise
```

`f16`, `bf16` and `f32` only convert (like `convert_hf_to_gguf.py --outtype`). A quantised type
quantises the lossless conversion as it reads it, one tensor at a time, without writing an
intermediate file; the output is the same bytes as converting first and quantising that. The name keys
(`general.name`, `basename`, `finetune`, `version`, `size_label`, and the license, tags, languages
and base models of a `README.md` model card) are derived as `convert_hf_to_gguf.py` derives them,
from the model card, `_name_or_path` in `config.json` and the directory name; `--name NAME`
overrides `general.name`. A model card whose relevant keys use YAML we do not read (block scalars,
nested mappings) is refused; remove those keys or the card. Everything else is refused with a
message: other architectures (e.g. classic Mistral, Mixtral, Phi-4 or Gemma, even where rustymetal loads them
for inference; Mistral Small 4 is converted, above), any `rope_scaling` / `rope_parameters` other than `rope_type: "default"` or, on Llama, `"llama3"`
(Llama 3.1+; we write the reference's generated `rope_freqs` tensor, byte-identical), a sentencepiece `tokenizer.model` with no `tokenizer.json` or beside a BPE `tokenizer.json`, tokenizer model types other than BPE/WordPiece/Unigram, tokenizer normalizer/pre-tokenizer settings the GGUF loaders cannot match (`Unigram` `byte_fallback` included), MLX-quantised checkpoints, and unknown tensors.

The tokenizer's pre-tokenizer is recognised by llama.cpp's fingerprint (Llama 3 `llama-bpe`, the
Qwen2/Qwen3 `qwen2` family, Qwen3.5 `qwen35`, DeepSeek-R1-Distill-Qwen `deepseek-r1-qwen`, and `pixtral`). For a
tokenizer that is not recognised, `--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral|tekken|inkling2`
sets the label explicitly. `hf-to-gguf --help` lists all these labels. `quantize` accepts `tekken`
and `inkling2` for HF input through the shared converter.

## With an importance matrix

An imatrix weights each column of a matrix by how large its inputs are on calibration text,
which usually improves low-bit quality. Collect one with `rustymetal imatrix` on the model you are
about to quantise (an HF directory or a float GGUF), then pass it:

```
rustymetal imatrix -f calibration.txt -o imatrix.gguf --chunks 100 ./Qwen3-0.6B
rustymetal quantize --type q4_k_m --input ./Qwen3-0.6B --output qwen3-0.6b-Q4_K_M.gguf --imatrix imatrix.gguf
```

`rustymetal imatrix` records `Σx²` per input column of every `blk.*` matrix (MoE experts get 3-D
per-expert entries), GPU and CPU bit-identical ([FP_CONTRACT_IMATRIX.md](FP_CONTRACT_IMATRIX.md),
flags in CLI_QUANTIZE §1.1). It collects dense and MoE Gemma 4. It refuses Qwen4, looped Nanbeige, Inkling 2, Muse-Glimmer, Gemma 4 with PLE or shared KV, and a run with residual steering still on. Its
statistic is `llama-imatrix`'s, but the activations come from rustymetal's forward pass, so the values
differ slightly from llama.cpp's. An imatrix from `llama-imatrix` works too.

Both the GGUF imatrix and the legacy `.dat` format are read (write `.gguf` for MoE models). The output records the imatrix's file
name, dataset and counts in `quantize.imatrix.*`, as `llama-quantize` does. `quantize` rejects
non-finite or strictly negative derived importance weights before encoding. Valid importance
weights have no effect on Q8_0, MXFP4, TQ1_0 or TQ2_0 row encoding, and `--type nvfp4|tq1_0|tq2_0 --imatrix` requires a
weighted per-tensor override.

## Loading the result

```
rustymetal generate model-Q4_K_M.gguf "The capital of France is"
```

See [inference.md](inference.md). The same file runs in llama.cpp (`llama-cli`, `llama-simple`).

## Notes

- The output depends only on the input, the type, the imatrix and the per-tensor overrides. The
  thread count (`--threads N`) does not change it.
- A Hugging Face or GGUF input is streamed in ascending row slabs bounded by the unified
  `64 MiB` slab cap (`SLAB_BUDGET_BYTES`) without `mmap`, GPU initialization, or a temporary
  intermediate file (earlier versions wrote a full-precision temporary copy first: 18 GB more
  for Qwen3.5-9B, and materialized whole 2-D tensors in memory). Peak conversion and quantisation
  memory now stays bounded by the `64 MiB` slab budget across 2-D and 3-D tensors rather than
  scaling with the largest tensor or model size; only a tensor whose minimum streaming unit
  exceeds `64 MiB` is refused.
- The per-row encoder is a scalar implementation, about 1.2-1.4x slower than `llama-quantize` on all
  cores (seconds for a 0.6B model; docs/QUANTIZE_MEASUREMENTS.md, Speed). Rows are already split across threads
  (`--threads N`, default all cores; the output is byte-identical for any thread count); making
  the per-row encoder itself faster is optional polish, as quantising is a one-off offline step.
- `--tensor-type NAME=TYPE` (repeatable, or `--tensor-type-file`), `--leave-output-tensor`,
  `--output-tensor-type` and `--token-embedding-type` work as in `llama-quantize`
  (CLI_QUANTIZE §1.2). `--no-ple` omits PLE / Engram lookup tables and keeps metadata, the tokenizer, and the layer projections; `--ple-only` writes only that lookup shard and drops layer weights and the tokenizer. The two flags cannot be combined. Split GGUF outputs (`--keep-split`) are not supported.
