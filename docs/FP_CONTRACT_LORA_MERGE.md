# FP Contract: Ordinary (Non-Quantised) LoRA Merging, Export & MoE Interop

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("LoRA"), [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md),
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md), and [FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md).

Pins the exact arithmetic, fail-closed preconditions, and file layouts for:
1. Folding a [`rustymetal::lora::LoraAdapter`] into a dense float (`F32`, `BF16`, or `F16`) [`LlamaModel`]
   (`LoraAdapter::merge_into`, `LoraAdapter::merge_attached`) — the `rustymetal` twin of Hugging Face PEFT's
   `PeftModel.merge_and_unload()` and Unsloth's `save_method = "merged_16bit"`.
2. Exporting a merged dense checkpoint (`lora::save_merged_checkpoint` / `finetune::save_checkpoint`).
   Same-dtype export (`save_merged_checkpoint_with_opts` when `same_dtype`) writes through
   `finetune::save_patched_safetensors` / `save_patched_safetensors_with_paths`: APFS copy-on-write
   (`fclonefileat` plus a range patch), with a streaming rewrite when the clone is unavailable.
3. Loading official Hugging Face dense per-expert MoE safetensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`)
   and exchanging PEFT 2-D per-expert LoRA adapters (`mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight`).

Every merge operation is an ordinary `Array` graph evaluated on `model.device`, so **`Device::Gpu` and
`Device::Cpu` produce identical merged weight bits and identical post-merge logits on every run**.

---

## 1. Fail-Closed Preconditions & Atomicity

GLM-5 refuses LoRA merge. Its supported projection adapters run on the
[inference path](fp-contract/lora.md#architecture-specific-adapter-behavior).

1. **Dense float weights required:**
   - Every weight in `model` must be a dense floating-point tensor (`Linear::Dense` or `Experts::Dense` with
     `Dtype::F32`, `Dtype::BF16`, or `Dtype::F16`).
   - If any weight in `model` is MLX affine-quantised (`Linear::Quantized` / `Experts::Quantized`) or GGUF
     block-quantised (`Linear::Gguf` / `Experts::Gguf`), or if `model` is a Llama 4, Inkling 2,
     Muse-Glimmer, MiniCPM5, gpt-oss, or looped Nanbeige GGUF model (`check_all_dense_for_merge`),
     merging fails with `Error::Unsupported` identifying the offending module or architecture.
     A non-float `target_dtype` returns `Error::Unsupported` identifying the requested dtype.
     These checks run before any weights are replaced. `Experts::Offloaded` takes the same
     `quantised or GGUF` arm, not a distinct string. `precheck_merge_checked` first refuses
     host-offloaded token embeddings (`model.embed.resident_linear().is_none()`,
     `LoRA merge_into does not support host-offloaded embed_tokens (disable --offload-embed)`),
     and also refuses `check_adapters_supported` (Nemotron-H, LFM2, DeepSeek-V4.1, and NemoChonk),
     `--f32-residual` (`LoRA merge is not supported on --f32-residual models (inference-only)`),
     Qwen4 with `target_dtype.is_some()` (`LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)`),
     and Gemma 4 PLE with a `target_dtype` (`LoRA merge_into with target_dtype conversion is not supported on Gemma 4 PLE models`).
     A Gemma 4 checkpoint whose `target_dtype` is not the base dtype is refused separately
     (`lora_merge on a multimodal/Gemma 4 checkpoint preserves the base dtype`).
     Dense float Qwen4 GGUF checkpoints (where `check_all_dense_for_merge` verifies every trunk,
     auxiliary, and MTP projection is dense float) support same-dtype (`target_dtype == None`)
     in-memory merge ([below](#dense-qwen4-in-memory-merge)); quantised or offloaded Qwen4 GGUFs
     fail the dense-weight check.
     Dense BF16 Gemma 4 Hugging Face safetensors models
     ([FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §2.4) are dense float (`is_dense_float() == true`,
     `weight_kind_summary() == "bf16 dense"`) and **are** mergeable. A Gemma 4 checkpoint whose
     linears or experts are `Linear::Gguf` / `Experts::Gguf` fails that dense-weight check.
2. **Adapter-to-model compatibility & `modules_to_save` ownership:**
   - `adapter.check_lora_layers(model)` must succeed (matching layer count, projection dimensions, and device).
   - If a different adapter has a `modules_to_save` weight still installed in the model,
     `adapter.merge_into(model, target_dtype)` requires its own saved entry for the same module
     to reference that exact array as an installed or inherited weight. Otherwise the call returns
     `Error::InvalidArgument` and directs the caller to `LoraAdapter::detach_from` or
     `LoraAdapter::merge_attached`.
3. **Atomicity:**
   - Every merged weight tensor (and any `target_dtype`-cast untargeted tensor) is constructed and evaluated
     in a single `crate::eval` batch **before** any field of `model` is mutated.
   - On success, all updated tensors are installed and `model.adapter` is set to `None`. On any error,
     `model` and `model.adapter` remain completely unchanged.

### Serving load-time fusion

`serve --fuse-adapter DIR` and router `models[].fuse_adapter` call
`serve::fuse_adapter::apply_fuse_adapter`. It computes the adapter summary, calls
`LoraAdapter::load_into`, then calls `merge_attached(model, None)`. This uses the dense
merge arithmetic below with each destination weight's existing dtype. On success
`model.adapter` is `None`. On merge error, the wrapper calls `detach_from` to restore
any installed `modules_to_save` weights and propagates the merge error.

For `cfg = adapter_config.json` and `st = adapter_model.safetensors`, the adapter
digest is `SHA256("rustymetal.fuse_adapter/1\0" || len_le64(cfg) || cfg || len_le64(st) || st)`.
Each length is an unsigned 64-bit little-endian byte count, followed by the corresponding
raw file bytes. `GET /props` exposes the full hex digest. Serving folds the first 16 hex
characters into the [KV persistence model ID](SERVE_PERSISTENCE.md#file-format-and-fingerprint).

The dense serving fixture in `tests/serve/fuse_adapter_serve.rs` checks 0-ULP logits
against `merge_into`, across CPU and GPU, and against the base for its `B = 0` adapter.
See the [serving reference](SERVE_REFERENCE.md#overview--flags) for the CLI preflight
and incompatible options.

### Checkpoint export preflight

The patched export checks the resolved destination against the source directory and refuses an alias,
including a symlink to the source, with `Error::InvalidArgument` (`check_patched_export_dirs`; also
invoked pre-mapping by `lora-train --null-basis --save-merged` before model weights are mapped). Both patched and full-rewrite exports
return `Error::Io` if the destination is an existing regular file. A source shard whose tensor offsets
exceed the data section returns `Error::Format` when its header is validated. These preflight failures
preserve the destination. `save_merged_checkpoint_with_opts` runs the selected preflight before applying
the adapter, so a preflight failure also preserves the in-memory model.

---

## 2. Per-Projection Merge Arithmetic

Let `R_dt(v)` denote IEEE-754 round-to-nearest-even to floating-point dtype `dt`.

### 2.1 Dense 2-D linear projection (`Linear::Dense { w, bias }`)
Given frozen dense weight `W` (`[out, in]` of dtype `dt_w`), optional dense `bias` (`[out]` of dtype `dt_b`),
`LoraLayer { a, b: B, scale: s, null_basis }` (`B: [out, r]` in `f32`, `s: f32`; ordinary LoRA stores
`a = A: [r, in]` in `f32` with `null_basis = None`, whereas live NB-LoRA on a residual-input projection
stores `a = A_nb: [r, k]` in `f32` alongside frozen `null_basis = Some(N_s)` with `N_s: [in, k]` in `f32`
and `1 <= k <= in`), and output dtype `dt_out = target_dtype.unwrap_or(dt_w)`:

1. `A_eff` (`[r, in]` in `f32`, via `LoraLayer::folded_a`):
   - Ordinary LoRA (`null_basis = None`): `A_eff = A` (`[r, in]`, no matmul).
   - Live NB-LoRA (`null_basis = Some(N_s)`): `A_eff = matmul(A_nb, N_s^T)` (`[r, in]` in `f32`),
     computed by the contract's Exact T2 dense `try_matmul`: `k` `f32` FMAs from `+0.0` in increasing
     basis-index order `0..k`.
2. `ba = matmul(B, A_eff)` (`[out, in]` in `f32`), computed by the contract's Exact T2 dense
   `try_matmul`: `r` `f32` FMAs from `+0.0` in increasing rank-index order `0..r` (matching §2.3).
3. `delta = mul(ba, s)` (`[out, in]` in `f32`, `BinaryOp::Mul` by `f32` scalar `s`).
4. `w32 = add(f32(W), delta)` (`[out, in]` in `f32`, exact widening `f32(W)` followed by `BinaryOp::Add`).
5. `W_merged = R_{dt_out}(w32)` (`try_astype(dt_out)?.try_contiguous()`).
6. `bias_merged`: unchanged when `target_dtype.is_none()`, else `R_{dt_out}(bias)`.

For an **untargeted** dense projection: when `target_dtype.is_none()`, `W` and `bias` are untouched (zero
buffer copy); when `target_dtype == Some(dt_out)`, `W` and `bias` are cast via `R_{dt_out}(...)` if their
dtype differs from `dt_out`.

### 2.2 Fused projections (`Projections::Fused { layer, sizes }`)
For fused QKV (`[q, k, v]`) or MLP (`[gate, up]`) projections of row sizes `[s_0, s_1, ...]`:
- Slice `W` along axis `0` into `[start_j .. start_j + s_j]`.
- For each slice `j`: if slice `j` carries a `LoraLayer`, compute `W_j'` by §2.1; otherwise keep `W_j`
  (or `R_{dt_out}(W_j)` when `target_dtype == Some(dt_out)`).
- Concatenate `[W_0', W_1', ...]` along axis `0` into a contiguous `[sum s_j, in]` array. Because `B @ A_eff`,
  `mul`, `add`, and `R_{dt_out}` act row-by-row on the leading axis, each merged slice row is **bit-identical**
  to merging an unfused `Projections::Separate` layer.

### 2.3 Dense packed MoE experts (`Experts::Dense { w: [E, out, in] }`)
Given dense 3-D expert weight `W` (`[E, out, in]` of dtype `dt_w`) and 3-D `LoraLayer` (`A: [E, r, in]` in `f32`,
`B: [E, out, r]` in `f32`, `s: f32`), with `dt_out = target_dtype.unwrap_or(dt_w)`:
1. `ba = matmul(B, A)` (`[E, out, in]` in `f32`; batched 3-D `try_matmul`, where each expert plane `e in 0..E`
   runs the identical 2-D T2 `B[e] @ A[e]` FMA chain).
2. `delta = mul(ba, s)` (`[E, out, in]` in `f32`).
3. `W_merged = R_{dt_out}(add(f32(W), delta))` (`[E, out, in]` in `dt_out`, contiguous).

### 2.4 `modules_to_save` and Model-Wide `target_dtype` Conversion
- Each `SavedModule` in `adapter.saved` writes `R_{dt_s}(master)` into its model slot, where
  `dt_s = target_dtype.unwrap_or(s.target_dtype)` (`master` is `f32`).
- When `target_dtype == Some(dt_out)` is given, untargeted dense linear layers, `embed_tokens`, `lm_head`, and
  standard `RmsNorm` weights are cast to `dt_out`. On Qwen3.5 hybrid models:
  - Zero-centred norms (`zc_raw = Some(raw)`) cast `raw' = R_{dt_out}(raw)` and recompute effective `weight = f32(raw') + 1.0` (`f32`, as `LlamaModel::load` constructs it).
  - `linear_attn.conv1d` casts `conv_w' = R_{dt_out}(conv_w)` and recomputes `conv_taps(&conv_w')`;
    `linear_attn.dt_bias` casts `dt_bias_raw' = R_{dt_out}(dt_bias_raw)` and recomputes `dt_bias = f32(dt_bias_raw')`;
    `linear_attn.{A_log, norm}` keep their stored `f32` precision (matching published Qwen3.5 `bf16` checkpoints).

---

## 3. Relationship Between Unmerged and Merged Forward Passes

- **At `B == 0` and `target_dtype == None`:** `ba = +0.0`, `delta = +0.0`, and `R_{dt_w}(f32(W) + 0.0)`
  preserves every finite value of `W` (turning `-0.0` weight entries, if any, into `+0.0`), leaving model
  logits bit-identical for all non-`-0` weights.
- **In `F32` (`dt_w = dt_out = F32`):** Unmerged `(x @ W^T) - ((x @ A_eff^T) @ (-B)^T) * s` and merged
  `x @ (W + (B @ A_eff) * s)^T` evaluate mathematically equal bilinear forms in different parenthesisations,
  agreeing within `LOGIT_TOL = 1e-5` row-normalised (`~2e-7` measured on the PEFT Qwen3 fixtures;
  [LORA_INTEROP.md](LORA_INTEROP.md) §3).
- **In `BF16` / `F16` (`dt_w = dt_out = BF16 | F16`):** Merging rounds `f32(W) + (B @ A_eff) * s` once onto the
  16-bit weight grid (just as PyTorch/PEFT's `PeftModel.merge_and_unload()` does on a `bf16` model), whereas
  the unmerged forward adds the `f32` LoRA branch `(x @ A_eff^T) @ B^T * s` in activation space before rounding
  to `dt`. Consequently, `rustymetal` merged `bf16` logits agree closely with PyTorch/PEFT's `bf16`
  `merge_and_unload()`, while running at full unadapted base-model speed with zero LoRA dispatches.
  - **Documented BF16 merge tolerance:** merged-vs-unmerged logits are compared row-normalised
    (`max_j |merged - unmerged| / max_j |unmerged|` per row) and must satisfy
    `BF16_MERGE_ROW_GAP_TOL = 1.0e-1` (`~5.06e-2` measured on the 2-layer dense + 4E MoE BF16 Gemma 4
    fixture `tests/gemma4/safetensors.rs::bf16_gemma4_lora_merge_round_trip_matches_documented_tolerance`,
    where top-$K$ MoE routing amplifies single-rounding weight perturbations). This is **not** a 0-ULP
    guarantee; the 0-ULP assertions on that path are the single-rounding oracle
    `BF16(f32(W) + (B @ A_eff) * s)` on each merged weight, `merge_attached` == `merge_into` logits bits,
    and `Device::Gpu == Device::Cpu` merged logits bits.

---

## 4. Official Hugging Face Dense MoE Safetensors & PEFT Per-Expert Adapter Interop

1. **Loading official Hugging Face per-expert MoE safetensors (`SparseMoe::load`):**
   - Alongside `mlx-lm`'s packed 3-D `{p}.switch_mlp.{gate,up,down}_proj.weight` (`[E, out, in]`),
     `SparseMoe::load` accepts standard Hugging Face per-expert 2-D dense float tensors
     `{p}.experts.{0..E}.{gate,up,down}_proj.weight` (`[out, in]`, unquantised float, matching shape and dtype
     across all `0..E` experts), stacking them once in ascending expert index order `e = 0, 1, ..., E - 1`
     into `Experts::Dense { w: [E, out, in] }`.
   - Quantised per-expert 2-D tensors (`experts.{e}.*.scales`) or missing/mixed layouts (both `switch_mlp.*`
     and `experts.0.*` present, or an expert index missing) fail closed (`Error::Unsupported` / `Error::Format`).
2. **Exporting dense MoE safetensors (`finetune::save_safetensors` / `save_checkpoint`):**
   - When `src_dir` contains packed `switch_mlp.gate_proj.weight`, `save_checkpoint` preserves `{p}.switch_mlp.{gate,up,down}_proj.weight` (`[E, out, in]`).
   - Otherwise (standard Hugging Face `src_dir` or `save_safetensors` without `src_dir`), dense MoE layers
     export `{p}.gate.weight` (router), per-expert 2-D `{p}.experts.{e}.{gate,up,down}_proj.weight` for
     `e in 0..E`, and optional `{p}.shared_expert.{gate,up,down}_proj.weight` + `{p}.shared_expert_gate.weight`.
   - Same-dtype `save_merged_checkpoint_with_opts` does not rewrite the whole checkpoint: it range-patches
     the merged tensors with `save_patched_safetensors` (APFS `fclonefileat`, streaming fallback).
3. **PEFT 2-D per-expert LoRA adapter load & opt-in save (`LoraAdapter::load` / `save_peft`):**
   - `LoraAdapter::load` / `load_into` accepts **either** `rustymetal`'s packed 3-D
     `...mlp.switch_mlp.{gate,up,down}_proj.lora_{A,B}.weight` (`[E, r, in]`, `[E, out, r]`) **or** Hugging Face
     PEFT's standard 2-D per-expert `...mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight` (`[r, in]`,
     `[out, r]` for every `e in 0..E`, with uniform rank/alpha across the `E` experts of a projection),
     stacking `e = 0..E` into `LoraLayer` (`f32`, contiguous). Mixing `switch_mlp.*` and `experts.{e}.*` for the
     same projection, missing any expert `0..E`, or non-uniform per-expert ranks (`rank_pattern` targeting one
     expert index differently from another) fails closed (`Error::Format` / `Error::Unsupported`).
   - `LoraAdapter::save_peft(dir)` writes 2-D per-expert `...mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight`
     tensors and leaf/Hugging Face `target_modules` (`mlp.experts.{e}.{gate,up,down}_proj`) so an MoE expert
     adapter trained in `rustymetal` loads directly into Python `peft.PeftModel.from_pretrained` / Unsloth.

### Dense Qwen4 in-memory merge

Same-dtype Qwen4 expert merges use the single-rounding oracle of §2.3 at
0 ULP. Routed-experts-only LoRA leaves the trunk frozen. A static binary
`[E, 1, 1]` mask selects packed expert slices during initialization, on
gradients before `grad_norm` and `AdamW::step`, and on updated parameters
after `AdamW::step` (before delta-norm computation), so unselected adapter
slices keep the exact positive-zero bit pattern.
The mask uses `try_where(mask, value, +0.0)` in the parameter dtype. This
preserves the selected value bits (including `-0.0`) and replaces unselected
values with `+0.0`, including `-0.0` and nonfinite values. Merge validates
unselected stored slices by bit pattern, so stored `-0.0` is refused there.
For each selected element the Exact F32 rank dot starts at `+0.0` and takes one
FMA per rank index in ascending order. Scale multiplication and base addition
are separate F32 operations, followed by one cast to the base dtype. The
reference F32 operations govern FTZ, signed zeros and nonfinite propagation.
Cacheless Exact checkpoint replay uses unfused hyper-connections and reuses
materialized PLE rows from the original forward. Its backward is bit-exact
across CPU and GPU.
