# `rustymetal imatrix` & `rustymetal quantize` reference

Moved out of [CLI_REFERENCE.md](CLI_REFERENCE.md) §4 to keep each doc under the size cap.

Structural attention gate folding is a separate [`prune fold-gates` workflow](CLI_REFERENCE.md#85-rustymetal-prune-fold-gates), with an explicit opt-in when a folded output projection needs dequantization.

## 1. Importance matrices & GGUF quantisation (`rustymetal imatrix` & `rustymetal quantize`)

### 1.1 `rustymetal imatrix` — native calibration collector

Before quantising to 3–4 bits (`q3_k_m`, `q4_k_m`, `q4_0`), run `rustymetal imatrix` on 50–200 chunks of representative domain text. Records per-channel activation energy (`Σx²`, incl. **3-D per-expert stats** on MoE and tiled value-head channels on Qwen3.5) so `rustymetal quantize --imatrix` protects outlier weights (`GPU == CPU` 0-ULP, [contract](FP_CONTRACT_IMATRIX.md)).

```sh
rustymetal imatrix -f calib.txt -o imatrix.gguf --chunks 100 ./merged-model
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Supported dir or `.gguf` | `LlamaModel` in `collect_imatrix` | Calibrate on the dense `bf16`/`f16` model (or float `.gguf`) you are about to quantise. |
| `-f`, `--file`, `--data` | *(required)* | UTF-8 text file | Tokenised `tokens: &[u32]` | Match target domain (e.g. prose + code); requires at least `--chunk` tokens. |
| `-o`, `--out`, `--output` | *(required)* | `.gguf` *(default)* or `.dat` | `to_gguf_bytes` / `to_legacy_bytes` | **Always use `.gguf`** (required for 3-D MoE imatrix; read by `rustymetal quantize` and `llama-quantize`). |
| `-c`, `--chunk`, `--ctx-size` | `512` | `usize >= 1` | `CollectOptions.chunk_size` | Tokens per independent forward chunk (`512` matches `llama-imatrix`). |
| `--chunks` | All full chunks | `usize >= 1` | `CollectOptions.max_chunks` | **`64–200` chunks** (`32k–100k` tokens) saturate channel importance rankings. |
| `--process-output` | Off | Flag | `CollectOptions.process_output` | Also records `output.weight` / tied `token_embd.weight` activations (helpful for `q3_k_*`). |
| `--no-add-special` | Off (prepends BOS) | Flag | `tok.encode(&text, false)` | Skip leading BOS if your corpus already embeds document delimiters. |
| `--f32-residual` / `--adapter` / `--cpu` | Off / `None` / `Gpu` | Same as `generate` | `GgufLoadOptions` / `LoraAdapter` / `Device::Cpu` | Optional `f32` GGUF residual, unmerged LoRA calibration, or byte-identical CPU check. |

Gemma 4 PLE / shared-KV models (`E4B` / `E2B`) are refused by `imatrix` in this build (`Error::Unsupported`, deferred to Slice 2; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §5 R15).

### 1.2 `rustymetal quantize` — HF -> GGUF conversion & `llama-quantize`-identical quantiser

The reference is Homebrew `llama-quantize` 1.2.0 (build 13368, `7b923e60a`, ggml 1.3.0). As it does, the quantiser writes every tensor info with 4 dimensions padded with 1s ([QUANTIZE.md](QUANTIZE.md)).

`rustymetal quantize` converts HF safetensors directories — dense (`LlamaForCausalLM`, `Qwen2`, `DeepSeek-R1-Distill-Qwen`, `Qwen3`), sparse MoE (`Qwen2Moe`, `Qwen3Moe`, 2-D `experts.{0..E}` & v5 3-D `experts.gate_up_proj`), and Qwen3.5 hybrids (`Qwen3_5` & `Qwen3_5Moe`), `Mistral4ForCausalLM`, and NemoChonk (`NemoChonkForCausalLM` / `NemotronShortcutForCausalLM` and the `ForConditionalGeneration` twins, or `model_type` `nemochonk` / `nemotron_shortcut` on the root or `text_config`; streamed by `hf_to_gguf/nemochonk.rs` before the shared planner; `consolidated-*.safetensors` refused) — to GGUF. Inkling 2 (`model_type` `inkling2` / `inkling2_loop` / `inkling2_text` / `inkling2_loop_text`, or the four `Inkling2*ForCausalLM` / `ForConditionalGeneration` names) is converted only when `--type` is `f16`, `bf16`, or `f32` (`convert_hf_dir` with `text_only: false`; mixed `NVFP4`/`MXFP8` experts dequantise to that outtype, [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §8). A `model.visual.*` tower is refused on that path because `quantize` has no `--text-only` (use `hf-to-gguf --text-only`). A quantised `--type` does not use the Inkling 2 planner. GLM-5.4 `glm_loop` / `glm_loop_text` also takes the float-only streaming path for `--type f16|bf16|f32`, with automatic vision tensor omission and `--ple-only` refused ([GLM-5 conversion contract](FP_CONTRACT_GLM5.md#streaming-hugging-face-conversion)). The shared planner refuses other `architectures[0]` values, including `MistralForCausalLM`, `MixtralForCausalLM`, `Phi3ForCausalLM` and Gemma. Convert those models to float GGUF first. The shared planner also refuses `rope_scaling` / `rope_parameters` other than `rope_type: "default"` (or `llama3` on Llama 3.1+, written with the reference's `rope_freqs` tensor), a sentencepiece `tokenizer.model` without `tokenizer.json` (or beside a BPE `tokenizer.json`), tokenizer model types other than BPE/WordPiece/Unigram, tokenizer normalizer/pre-tokenizer shapes the GGUF loaders cannot match (Unigram `byte_fallback` included) and quantised checkpoints. WordPiece and Unigram `tokenizer.json` write GGUF `"bert"`/`"wpm"` and `"t5"` tokenizer metadata (encoder arches `bert`/`roberta`/`nomic-bert`/`eurobert`/`jina-bert-v2`/`t5encoder`/`gemma-embedding` convert with their tensors, including the SentenceTransformers layout). [Safetensors input rules](QUANTIZE_SAFETENSORS.md)

The GGUF quantiser encodes block-quantised files **whole-file byte-identical** to `llama-quantize` on the pinned cases. [Quantisation contract](FP_CONTRACT_GGUF_QUANT_EXT.md)

```sh
rustymetal quantize --type q4_k_m --imatrix imatrix.gguf --input ./merged-model --output ./merged-q4_k_m.gguf
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--type` | *(required)* | **Mixes:** `q4_k_m` (`q4_k`), `q5_k_m` (`q5_k`), `q3_k_m` (`q3_k`), `q2_k` (`q2_k_m`), `q2_k_s` *(needs `--imatrix`)*, `q6_k`, `q8_0`<br>**Non-linear IQ:** `iq4_xs`, `iq4_nl`, `iq3_s`, `iq3_xxs` *(needs `--imatrix`)*, `iq2_m`, `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_m`, `iq1_s` *(all `iq2_*`/`iq1_*` need `--imatrix`)*<br>**Lighter/pure:** `q4_k_s`, `q3_k_l`, `q5_k_s`, `q3_k_s`, `q5_k_pure`, `q4_k_pure`, `q3_k_pure`, `q2_k_pure`, `iq4_xs_pure`, `iq4_nl_pure`, `iq3_s_pure`, `iq3_xxs_pure` *(needs `--imatrix`)*, `iq2_m_pure`, `iq2_s_pure`, `iq2_xs_pure`, `iq2_xxs_pure`, `iq1_m_pure`, `iq1_s_pure` *(all `iq2_*`/`iq1_*` need `--imatrix`)*<br>**Legacy:** `q5_1`, `q5_0`, `q4_1`, `q4_0`<br>**MoE:** `mxfp4_moe` (3-D experts MXFP4, rest Q8_0)<br>**Two-level FP4:** `nvfp4`<br>**Ternary:** `tq1_0` (`1.6875 bpw`), `tq2_0` (`2.0625 bpw`)<br>**Float:** `bf16`, `f16`, `f32` | `QuantType` / `ConvertOptions.outtype` | **`q4_k_m`** (`~4.8 bpw`) / **`iq4_xs`** (`~4.25 bpw`): everyday sweet spot.<br>**`q5_k_m`** (`~5.7 bpw`): coding, math & reasoning.<br>**`q6_k`** / **`q8_0`**: near-lossless / QLoRA base.<br>**`q3_k_m`** (`~3.9 bpw`) / **`iq3_s`** (`3.4375 bpw`) / **`iq3_xxs`** (`3.0625 bpw`, **requires `--imatrix`**) / **`q2_k`** (`~3.3 bpw`) / **`q2_k_s`** (`~2.6 bpw`, **requires `--imatrix`**) / **`iq2_m`** (`2.5625 bpw` default `IQ2_S`) / **`iq2_s`** (`2.3125 bpw` default `IQ2_XS`) / **`iq2_xs`** (`2.3125 bpw`) / **`iq2_xxs`** (`2.0625 bpw`) / **`iq1_m`** (`1.75 bpw`) / **`iq1_s`** (`1.5625 bpw`, all `iq2_*`/`iq1_*` **require `--imatrix`**): tight RAM.<br>**`tq1_0`** / **`tq2_0`**: BitNet / ternary-trained models.<br>**`bf16`/`f16`/`f32`**: lossless HF -> float GGUF. |
| `--input` | *(required)* | Float `.gguf` or HF dir | `quantize_gguf` / `quantize(&HfSource)` / `convert_hf_dir` | Float (`F32`/`F16`/`BF16`) `.gguf` or HF safetensors dir. Both single/multi-shard disk `.gguf` inputs (`DiskGguf` via `open_split_files_unmapped`) and HF safetensors directories (`DiskSafeTensors` / `NemoChonkSource`) stream via zero-`mmap`, zero-GPU positioned reads under a unified `64 MiB` slab cap across 2-D and 3-D tensors (`quantize_row_into` after `warm_tables`, preserving whole-row `sigma2` and per-expert imatrix weights; bytes identical to converting first and encoding whole tensors). |
| `--output` | *(required)* | Output `.gguf` path | Output file | The initial destination check rejects a directory, a trailing `/`, a missing directory, or an unwritable file before model reads. The writer also refuses a destination resolving to an input path. [Protected HF paths](QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output) Each run writes its own hidden `.rxq-*.partial` beside the file (or a symlink's target), with the output's permissions from creation, and renames it over the output when complete: on error or Ctrl-C / SIGTERM (stops between tensors, then exits by that signal; an inherited ignore is kept) the existing output is kept and the partial removed; concurrent runs never mix (the last to finish wins). Library callers cancel with `gguf_write::request_interrupt()`: a request made before `quantize` / `convert_hf_dir` is called stops that run at its first tensor (`Error::Interrupted`), and the last overlapping run to end (success, error or stop) clears a programmatic request, so it stops every run in progress and never a later one; a signal is never cleared (`ConvertOptions.on_tensor` is called before each tensor read). Only a hard kill (SIGKILL, a second Ctrl-C, a crash) leaves a partial: delete it by hand (the next run lists any it finds). The check that the partial was not swapped is best-effort: do not write into a directory untrusted users can write without the sticky bit. |
| `--imatrix` | `None` | `.gguf` or `.dat` imatrix | `QuantizeOptions.imatrix` | Supports 3-D MoE per-expert importance weights. GGUF imatrices with non-finite raw counts are rejected on load. Quantisation rejects non-finite or strictly negative derived weights for both file formats. [Count and weight handling](FP_CONTRACT_IMATRIX.md#4-gguf-tensor-naming--qwen35-value-head-tiling) |
| `--name` | Auto-derived | String | `ConvertOptions.name` | Overrides `general.name` on HF dir inputs (pass explicitly for `--input .`). |
| `--pre` | Auto-fingerprinted | `llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen`, `pixtral`, `tekken` | `ConvertOptions.pre_tokenizer` | Needed only when the tokenizer's fingerprint is not recognised, for example after a fine-tune modified `tokenizer.json`'s pre-tokenizer. DeepSeek-R1-Distill-Qwen is recognised as `deepseek-r1-qwen` (its `LlamaTokenizerFast` bos is included in the fingerprint, as in transformers). The `quantize` help string still omits `tekken`; the converter accepts it (`hf_to_gguf/tokenizer.rs`). |
| `--threads` | All CPU cores | `usize >= 1` | `QuantizeOptions.threads` | Parallel host encoder threads; output bytes are 100% invariant to `--threads`. |
| `--tensor-type` / `--tensor-type-file` | None | `REGEX=TYPE` (repeatable) / whitespace-separated file of them | `PlanOverrides::push_tensor_type` | As `llama-quantize`: the first pattern (regex search, pattern lower-cased) whose type differs from the base type replaces the mix rule for that tensor, e.g. `--tensor-type attn_v=q8_0`; an override does not advance the mixes' `attn_v` / `ffn_down` counters. `TYPE` must have an encoder: `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q2_k`..`q6_k`, `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq4_nl`, `iq4_xs`, `mxfp4`, `q1_0`, `q2_0`, `ptq1_0`, `nvfp4`, `tq1_0`, `tq2_0`, `f16`, `bf16`, `f32`. |
| `--leave-output-tensor`, `--output-tensor-type`, `--token-embedding-type` | Off | flag / ggml type | `PlanOverrides` | Keep `output.weight` unchanged, or force the output / token-embedding type. On a tied-embedding model (no `output.weight`), `--output-tensor-type` sets `token_embd.weight` as the reference does: after `--token-embedding-type` and a matching `--tensor-type`, not for pure types. |
| `--no-ple` / `--ple-only` | Off | flag | `QuantizeOptions.ple_export` (`PleExportMode`) | PLE / Engram partition export (`gguf_write::is_ple_table_tensor`: `per_layer_token_embd.*`, `engram.*.{weight,scale}`). `--no-ple` drops those tensors; `--ple-only` keeps only them (drops `tokenizer.*` metadata, plans via `gguf_quantize::plan_ple_only`: `--token-embedding-type` / `--tensor-type` still apply, a 2-D `MXFP4MoE` table maps to `Q8_0`, and already-quantised source tensors are refused), and refuses an input with no PLE table tensors. Cannot be combined with each other (exit `2`); `--imatrix` still needs a quantised `--type`. |

*(The K-quant mixes `q2_k`, `q2_k_s`, `q3_k_s`/`m`/`l`, `q4_k_s`/`m`, `q5_k_s`/`m`, `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq2_m`, `iq3_xxs`, `iq3_s`, `iq4_nl` and `iq4_xs` apply the reference's per-tensor rules for `general.architecture` `llama`, `llama4`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `phi3`, `deepseek2`, `kimi_k2`, `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt-oss`, `mistral3`, `nemochonk`, `inkling2`, `inkling2_loop` and refuse other architectures; `*_pure`, `q6_k`, `q8_0`, the legacy types, `mxfp4_moe`, `nvfp4`, `tq1_0` and `tq2_0` work on any. GGUF quantization inputs must be `F32`/`F16`/`BF16`. `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq2_m`, `iq3_xxs`, `iq3_s`, and their `*_pure` variants are whole-file byte-identical to `llama-quantize`; tensors encoded as `IQ1_S`/`IQ2_XXS`/`IQ2_XS` (including default tensors under `iq2_s`/`iq2_s_pure`) fail closed before writing if per-tensor importance weights are absent, while `IQ1_M` and `IQ2_S` accept missing per-tensor weights; see [FP_CONTRACT_GGUF_QUANT_IQ1.md](FP_CONTRACT_GGUF_QUANT_IQ1.md), [FP_CONTRACT_GGUF_QUANT_IQ2.md](FP_CONTRACT_GGUF_QUANT_IQ2.md), and [FP_CONTRACT_GGUF_QUANT_IQ3.md](FP_CONTRACT_GGUF_QUANT_IQ3.md).)*

### Flag compatibility by input and output type

| Mode | Flags refused |
|---|---|
| Float HF conversion (HF directory with `--type f16`, `bf16`, or `f32`) | `--threads`, `--tensor-type`, `--tensor-type-file`, `--leave-output-tensor`, `--output-tensor-type`, `--token-embedding-type`. With `--ple-only`, also `--pre`. |
| GGUF PLE split (GGUF input with a float `--type` and `--no-ple` or `--ple-only`) | The six encoder and override flags above, plus `--name` and `--pre`. The split copies the selected source tensors with their original dtypes and bytes. |
| GGUF quantization (GGUF input with a quantised `--type`) | `--name`, `--pre`. With `--ple-only`, also `--leave-output-tensor` and `--output-tensor-type`. |
| HF streaming quantization (HF directory with a quantised `--type`) | With `--ple-only`, `--pre`, `--leave-output-tensor`, and `--output-tensor-type`. |

For the refused flags in the table, `quantize` reports the first one encountered
on the command line and exits with status 2. The check runs before it opens the
importance matrix or a tensor override file, checks the output path, or loads
the model. Use either `--flag value` or `--flag=value` for nonempty values.
Omitting `--threads` is valid in every mode.

The PLE-only exporter omits tokenizer metadata and the language model output
head. HF PLE-only exports still accept `--name` for the shard metadata.
`--imatrix` requires a quantised `--type`.
A float `--type` on GGUF input requires `--no-ple` or `--ple-only`.

With `--type nvfp4`, each eligible matrix gets a companion F32 `<base>.scale` tensor.
Dense weights use one scale and packed 3-D expert weights use one scale per expert.
The input width must be a positive multiple of 64 for an explicit NVFP4 override.
The default NVFP4 plan falls back to F16 on unaligned widths. Quantization rejects
companion-name collisions and loader sites that cannot apply companion scales.
`--type nvfp4 --imatrix` requires a weighted per-tensor override. In a mixed
plan the importance matrix applies to the weighted formats. Use `quantize --type nvfp4`
with an HF directory to write NVFP4 from safetensors.

With `--type tq1_0` (`file_type = 36`, `54 B / 256`) or `--type tq2_0` (`file_type = 37`,
`66 B / 256`), weights are encoded to ternary `{-d, 0, +d}` blocks with inline `f16` scales
(intended for ternary-trained / BitNet models; quantising continuous non-ternary checkpoints
will degrade accuracy). Untied `output.weight` and tied `token_embd.weight` promote to
`Q6_K` (`Q8_0` if `K % 256 != 0`); default unaligned rows (`K % 256 != 0`) fall back to
`F16`, while explicit `tq1_0`/`tq2_0` overrides refuse `K == 0 || K % 256 != 0` before
writing. `--type tq1_0|tq2_0 --imatrix` requires a weighted per-tensor override.

*(In Rust, `rustymetal::quantize(&weight_2d, group_size, bits)` also encodes in-memory MLX affine 4/8-bit `(wq, scales, biases)` tensors for `group_size` in `{32, 64, 128}`.)*
