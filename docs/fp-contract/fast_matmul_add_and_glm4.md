# FP Contract: Tier T1 `FastGgufMatmulAdd` & GLM-4.7-Flash MLA/MoE Fusions

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Scope and Tier Isolation

This note specifies the Tier T1 (`ExecMode::Fast`) decode fusions added in Sprint C2 (`fast-matmul-add-and-glm4`):
1. **`Prim::FastAddRmsNorm` model wiring:** wires the existing `Array::try_fast_add_rms_norm` (`t1_attn_add_rms_norm_<dt>_<wt>`, `msl/fast/norm_t1.metal`, specified in [FP_CONTRACT_LFM2.md](../FP_CONTRACT_LFM2.md) §5.3) into `nn/model.rs` (attention and linear-attention residual + `post_attn_norm`) and `deepseek2.rs` / `deepseek2/batch_decode.rs` (`o_proj` residual + `post_attn_norm`). Zero new MSL.
2. **`Prim::FastGgufMatmulAdd` (`t1_gguf_qmv_m1_add_<fmt>_<dt>` and `t1_gguf_{q4k,q5k,q6k,q40,q80,nvfp4}_qmv_add_nr<NR>_sg<NSG>_<dt>`, `Domain::FastGguf`):** fuses `M == 1` T1 GGUF QMV with an adjacent immutable residual buffer `RES [[buffer(5)]]`.
3. **`Prim::FastMlaKvPrep` (`t1_mla_kv_prep_<dt>_<wt>`, `msl/fast/norm_t1.metal`, `Domain::FastAttn`):** fuses MLA latent KV preparation (`kv_a_norm` on `kv_raw[..., :d_c]`, RoPE on `kv_raw[..., d_c:]`, and channel concatenation `[c_kv || k_pe]` into `[B, 1, T, d_c + d_r]`).
4. **`Prim::FastMoeCombineSigmoid` (`has_sh` / `has_res`, `t1_moe_combine_sigmoid_add_<lt>_<dt>`, `msl/fast/moe_route_t1.metal`, `Domain::FastMoe`):** fuses `t1_moe_combine_sigmoid` with optional immutable shared-expert output `SH [[buffer(3)]]` and/or residual `RES [[buffer(4)]]`.

All four are **T1 (`ExecMode::Fast`)** GPU-only operations (`Role::Opaque` in `fuse.rs`). They never execute under **T2 (`ExecMode::Exact`)** (`--exact`, `--t2`, `--cpu`, library defaults, training, or autodiff), and `crates/kernels/src/msl/*.metal` / `SOURCES` remain untouched.

---

## 1. `Prim::FastGgufMatmulAdd` (`0-ULP` Fused == Unfused Fast)

- **Trigger (high-level callers `Linear::forward_add_with`, `Mlp::forward_down_add_with`, `lora::feed_forward_add`, `nn/model.rs`, `deepseek2.rs`):**
  `ExecMode::Fast && Device::Gpu && MatmulImpl::Fast && !force_no_fast_fusion`, `Linear::Gguf { bias: None }` (no LoRA adapter), float activation `dt in {F32, F16, BF16}`, `M == 1` (`x.shape()[ndim - 2] == 1`), `K > 0 && K % 32 == 0`, `N > 0`, `supports_t1_fused_gguf(fmt)`, `residual.shape() == out_shape`, `residual.dtype() == dt`, and `residual.device() == Device::Gpu`. Any ineligible call silently falls back to unfused `forward_with` + `BinaryOp::Add`.
- **Direct builder (`Array::try_fast_gguf_matmul_add`):** validates float dtype, `ndim >= 2`, `M == 1`, `K > 0 && K % 32 == 0`, `N > 0`, `residual` matching output shape/dtype/device, `Device::Gpu`, `supports_t1_fused_gguf(fmt)`, and `u32` bounds; rejects invalid calls with verbatim `Error::InvalidArgument("fast_gguf_matmul_add: shape/dtype/device unsupported")`.
- **Numerical sequence (pinned):**
  - Runs the exact same QMV reduction body (`t1_gguf_qmv_m1_body` or `t1_{q4k,q5k,q6k,q40,q80,nvfp4}_qmv_body`) and schedule as unfused `Prim::FastGgufMatmul` (`t1_gguf_*_qmv`), producing bit-identical `f32` dot sum `acc`.
  - Applies an explicit intermediate `R_dt(acc)` boundary (`t1_from_f32<T>(acc)`) before the add, widens both operands to `f32`, performs one IEEE `f32` add (`DAZ`/`FTZ`), and stores via `t1_store_exact<T>` (bit-level RNE `rx_f32_to_bf16` + canonical `0x7fc0` NaN for `BF16`, canonical `0x7e00` + `half()` for `F16`, canonical `0x7fc00000` for `F32`):
    $$\text{out} = R_{\text{exact}, dt}\!\left(\text{f32}\!\left(R_{\text{t1}, dt}(\text{acc})\right) + \text{f32}(\text{res}_{dt})\right)$$
  - **Tolerance class:** **Strict `0-ULP` (`to_bits()`) fused == unfused Fast** across `F32`, `F16`, and `BF16` (including `BF16` subnormals, `F16`/`BF16` rounding boundaries, `is_nan()`, `±inf`, and `±0.0`).
  - **Safety:** `RES [[buffer(5)]]` is immutable (`device const T*`); no in-place residual aliasing under `MTLDispatchTypeConcurrent`.

---

## 2. `Prim::FastMlaKvPrep` (`t1_mla_kv_prep_<dt>_<wt>`)

- **Trigger (`deepseek2.rs`):** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion`, float `kv_raw [B, T, d_c + d_r]`, `d_c > 0`, `d_r > 0 && d_r % 2 == 0`, `w_norm [d_c]` in `kv_raw.dtype()` or `F32`, `cos`/`sin [T, d_r / 2]` in `F32`. Ineligible callers silently fall back to unfused slice + `RmsNorm` + `RoPE` + `Concat`.
- **Schedule:** One 256-thread threadgroup (8 simdgroups, `32 B` threadgroup scratch, 1 barrier) per `(b, t)` row (`rows = B * T`) writes `z_new [B, 1, T, d_c + d_r]`:
  - Columns `0..d_c`: `ss = sum_i f32(kv_raw[i])^2` reduced over the fixed 256-thread `simd_sum` + 8-lane `simd_sum` tree, `r = rsqrt(ss / float(d_c) + eps)`, `out[i] = t1_store_exact<T>((f32(kv_raw[i]) * r) * f32(w_norm[i]))`.
  - Columns `d_c..d_c + d_r`: RoPE over `(cos[t, j], sin[t, j])` in interleaved (`traditional != 0`: pairs `(2j, 2j+1)`) or split-half (`traditional == 0`: pairs `(j, j + d_r/2)`) layout, stored via `t1_store_exact<T>`.
- **Tolerance class:**
  - `0-ULP` repeat-run GPU `to_bits()` determinism.
  - Against unfused `RmsNorm` + `RoPE` + `Concat`: `c_kv` within `<= 8 ULP` on normal `f32` outputs (`<= 3 * 2^-8 * max(|v|, |v_ref|)` in `bf16`, `<= 3 * 2^-11 * max(|v|, |v_ref|) + 2 * 2^-24` in `f16`); `k_pe` within `<= 2 ULP` in `f32` (FMA contraction of `xv * c ± xp * s` under `fp contract(on)`), `<= 1 ULP` in `f16`/`bf16`.

---

## 3. `t1_moe_combine_sigmoid_add` (`Prim::FastMoeCombineSigmoid` with `has_sh` / `has_res`)

- **Trigger (`moe/layer.rs`, `deepseek2.rs`, `deepseek2/batch_decode.rs`):** Same static eligibility as `Prim::FastMoeCombineSigmoid` ([FP_CONTRACT_LFM2.md](../FP_CONTRACT_LFM2.md) §5.2: `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && !reap_on && n_group == 1 && sigmoid_routing && 1 <= top_k <= 16 && top_k <= E <= 512`), whenever at least one of shared-expert output `sh [T, D]` or residual `res [T, D]` (matching `y.dtype()` and `y.device()`) is present.
- **Numerical sequence (pinned):**
  - Identical register-resident sigmoid routing weight recomputation, 32-lane XOR butterfly sum, optional renormalization/scaling, and ascending-slot FMA accumulation as `t1_moe_combine_sigmoid`.
  - Applies explicit `t1_route_store_exact<T>` at every add boundary:
    1. `v = t1_route_store_exact<T>(acc)`
    2. If `has_sh`: `v = t1_route_store_exact<T>(f32(v) + f32(SH[out_idx]))`
    3. If `has_res`: `v = t1_route_store_exact<T>(f32(v) + f32(RES[out_idx]))`
  - Out-of-range expert index (`ex >= E`) or `NaN` selected logit emits canonical quiet NaN (`0x7fc00000` / `0x7e00` / `0x7fc0`).
- **Tolerance class:** **Strict `0-ULP` (`to_bits()`)** against unfused `Prim::FastMoeCombineSigmoid` followed by `Add(sh)` and `Add(res)` across all 5 `(lt, dt)` pairs (`f32/f32`, `f16/f16`, `bf16/bf16`, `f32/f16`, `f32/bf16`), and identical bounded tolerance vs T2 `route_v3` + `combine` + `Add(sh)` + `Add(res)`.
- **Safety:** `SH [[buffer(3)]]` and `RES [[buffer(4)]]` are immutable `device const T*` buffers.

---

## 4. `eval_single_cb` `T = 1` Decode Audit (`eval.rs:136,154`)

- `eval.rs` exposes `eval_in_with_submit(..., SUBMIT_DISPATCHES = 64)` for standard `eval` / `eval_submit` and `eval_single_cb` (`BATCH_MAX_DISPATCHES = 4096`) for short MTP draft graphs (`mtp.rs`, `qwen4/mtp_batch/propose.rs`).
- On multi-layer `T = 1` decode (30L Gemma 4 / 47L GLM-4.7-Flash), committing every `SUBMIT_DISPATCHES = 64` dispatches overlaps host graph encoding (~1 ms) with GPU execution (+3–5% measured in `docs/PERFORMANCE.md`, zero inter-CB GPU idle gaps). `eval_single_cb` remains reserved for short MTP draft graphs so full-model `T = 1` decode retains host/GPU overlap without regressing latency.

---

## 5. Pinned Refusal Strings

- Direct builder `Array::try_fast_gguf_matmul_add`: `Error::InvalidArgument("fast_gguf_matmul_add: shape/dtype/device unsupported")`
- CPU eval:
  - `Error::Unsupported("FastGgufMatmulAdd is GPU-only (ExecMode::Fast)")`
  - `Error::Unsupported("FastMlaKvPrep is GPU-only (ExecMode::Fast)")`
  - `Error::Unsupported("FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)")`
- Autodiff (`grad.rs`): `Error::Unsupported("autodiff requires ExecMode::Exact (T2)")`
