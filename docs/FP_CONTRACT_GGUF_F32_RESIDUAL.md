# FP Contract — Opt-In `f32`-Residual GGUF Mode (`--f32-residual`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Matmul", "Mixture of experts") and
[PLAN_NEXT.md](PLAN_NEXT.md) ("Decision 4: opt-in f32-residual mode for F16/BF16 GGUF").

## 1. Motivation & Model Identity

By default (`GgufLoadOptions { f32_residual: false, ..Default::default() }`), a GGUF file whose `token_embd.weight` is
`F16` or `BF16` runs its residual stream in that 16-bit dtype (matching safetensors checkpoints),
while a file with a quantised `token_embd.weight` runs an `F32` residual stream and converts any
float projection tensors to `F32` at load time.

`GgufLoadOptions` also has `skip_mtp` (default `false`): leave DeepSeek2 / GLM / GLM-5 / Qwen4 `nextn`
MTP blocks unloaded. It is not an f32-residual refusal.

Opting into `GgufLoadOptions { f32_residual: true, ..Default::default() }` (`--f32-residual`) selects a distinct,
contracted inference model closer to `llama.cpp`'s `F32`-activation execution on `F16` / `BF16` /
mixed GGUF files:

1. **Zero-copy 16-bit weights:** 2-D and 3-D float projection and expert weights (`F16`, `BF16`,
   `F32`) remain in their native file dtype (avoiding a 2x memory expansion on `F16` / `BF16` or
   mixed-precision GGUFs).
2. **`F32` residual stream:** `Embedding::forward` widens gathered `F16` / `BF16` rows exactly to
   `F32`; 1-D norms, biases, `ssm_a`, `ssm_dt.bias`, `ssm_norm`, and `ssm_conv1d` are stored in
   `F32`; residual additions, RoPE, SwiGLU, norms, and attention run in `F32` (with KV cache store
   governed as usual by `KvCacheConfig`, defaulting to `BF16`).

Default `Gguf::load_model()` (`f32_residual: false`) is unchanged bit-for-bit.

## 2. Mixed-Output Dense `matmul_f32` and `gather_matmul_f32`

For input `x` (`[..., M, K]` in `T_w`) and weight `w` (`[..., K, N]` in `T_w`) with
`T_w in {F32, BF16, F16}`:

- `Array::try_matmul_f32(&x, &w) -> Result<Array>` (`Dtype::F32`, `[..., M, N]`):
  Each output element `(b, i, j)` widens inputs `a_{i,k}, b_{k,j}` from `T_w` to `f32`, evaluates
  the standard contracted single left-to-right `f32` FMA chain from `+0.0`
  (`reference::linalg::dot_chain`), and stores the final `f32` accumulator directly as `Dtype::F32`
  **without an intermediate rounding to `T_w`** (preventing `F16` overflow when `|acc| > 65504.0`).
- `Array::try_gather_matmul_f32(&x, &idx, &w) -> Result<Array>` (`Dtype::F32`, `[T, slots, N]`):
  Same single `f32` FMA chain per routed `(t, slot, col)` stored directly as `Dtype::F32`; out-of-range
  `idx >= E` writes `CANONICAL_NAN_F32` (`0x7fc0_0000`).
- **Projection rule when `x` is `F32` and `W` is dense `T_w in {F16, BF16}`:**
  `Linear::forward(x)` evaluates `try_matmul_f32(&R_{T_w}(x), &W^T)` (plus `F32` bias if present),
  and `Experts::forward(x, idx)` evaluates `try_gather_matmul_f32(&R_{T_w}(x), idx, W)`. On the GPU,
  `Cast(F32 -> T_w)` fuses into `matvec{1,4}_{f16,bf16}_f32`'s prologue and `F32` residual/bias ops
  fuse into its epilogue, with `(head_kind, in_dtype, out_dtype)` included in the fusion cache key.
- `GPU == CPU` holds to **0 ULP** across tiled `matmul`, `matvec1`, `matvec4`, `matvec1n`,
  `gather_matmul`, and fused regions.

## 3. Scope (Inference-Only; Fail-Closed Training & Merge)

`--f32-residual` is an inference mode. These fail closed with `Error::Unsupported`:
`LoraAdapter::new` (`LoRA is not supported on --f32-residual models (inference-only; reload without --f32-residual)`),
`LoraAdapter::load`, `load_into`, and `load_gguf` (`LoRA adapters are not supported with --f32-residual`),
`LoraTrainer::new` (`LoRA training is not supported on --f32-residual models (inference-only)`),
`LoraAdapter::new_ia3` (`IA3 is not supported on --f32-residual models`),
`FullTrainer::new` (`full fine-tuning is not supported on --f32-residual models (inference-only)`),
`LoraAdapter::merge_into` (`LoRA merge is not supported on --f32-residual models (inference-only)`),
`abliterate::excise_model` (`excise_model is not supported on --f32-residual models`), and
WSP `check_wsp_supported` (`WSP weight editing is not supported on --f32-residual models`).

Reverse-mode autodiff (`grad.rs` & `moe/vjp.rs`) supports exact mixed-output `Prim::Matmul` and
`Prim::GatherMatmul` (`node.dtype() == F32`, `inputs[0].dtype() in {F16, BF16}`): cotangents are
accumulated in `F32` (`g @ f32(W)`, `f32(X)^T @ g`, and `F32` `GatherMatmulDw`) and rounded once
to each input's 16-bit dtype (`0-ULP` `GPU == CPU`), preserving `0-ULP` forward parity between
traced and untraced execution on `F32`-residual BF16 MoE models (`docs/FP_CONTRACT_EXTENT.md`).

For the student loss in `draft-train`, a frozen dense output head consumes the student hidden rows
cast to the head weight dtype. The projection and bias addition use that dtype, followed by the
target's `HeadPost`. The top-K KL converts the resulting logits to `F32` before log-softmax.
In reverse mode, the KL input cast narrows the F32 cotangent to the projection dtype.
When `HeadPost` applies scaling or softcapping, its VJP widens the cotangent for that
arithmetic and narrows it again before the same-dtype matmul VJP.
Narrowing uses the [RNE rules](FP_CONTRACT.md#conversions).
The feature loss still consumes the original `F32` student rows. Quantized and GGUF output heads
consume the student rows directly. Teacher capture and speculative inference use their usual
projection paths.
