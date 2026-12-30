# FP Contract: Mixture of Experts (`rustymetal::moe`)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Mixture of experts (`reference::moe` ↔ `moe.metal`, `moe_bucket.metal`, `quant.metal`; `rustymetal::moe`)

Sources of the semantics, read 2026-12 on `main`: Hugging Face transformers
`models/qwen3_moe/modeling_qwen3_moe.py` (`Qwen3MoeTopKRouter.forward`, `Qwen3MoeExperts.forward`),
`models/qwen3_vl_moe/modeling_qwen3_vl_moe.py` (`Qwen3VLMoeTextTopKRouter.forward`),
`models/qwen2_moe/modeling_qwen2_moe.py` (`Qwen2MoeSparseMoeBlock.forward`); mlx-vlm
`mlx_vlm/models/qwen3_vl_moe/language.py` (`Qwen3VLMoESparseMoeBlock.__call__`). Where they differ we follow
HF and list the difference (llama.cpp's `build_moe_ffn`, for GGUF files: docs/moe.md). **Our definition fixes the bits**; agreement with either is a semantic match, not a
bit match.

One MoE layer, input `h` [T, D] in the activation dtype dt, E experts, k selected (1 ≤ k ≤ E). Every step is a
graph of contracted ops, so the layer is GPU == CPU by construction, and its structure does not depend on the
routing values (routing is data: one gathered-matmul node per projection, never one node per expert).

1. **Router logits** `l = Linear(h)` [T, E] in dt: the router is an ordinary dense or quantised `Linear` (HF:
   `F.linear` in the model dtype; the MLX checkpoint stores it 4-bit).
2. **Probabilities** `p = softmax(astype(l, f32))`: exact widening, then the fixed-tree softmax (above) in f32.
   p stays f32. (HF: `softmax(..., dtype=torch.float)`. mlx-vlm: `softmax(precise=True)` returns dt, so its
   probabilities are rounded to bf16 before selection, which creates ties ours does not have.)
3. **Selection** `idx = top_k(p, k)`, U32 [T, k]: the k entries that come first in the order "larger value
   first; values flushed by bit manipulation (subnormal = signed zero, -0 == +0); ties go to the lower expert
   index; NaN after every number" (exactly the first k of `argsort(neg(p))`, the sampling sort order). The k
   indices are returned in **ascending expert id**: the result is the selected set, the rank order is not
   kept. Only comparisons, no arithmetic. NaN: softmax turns a row with a NaN or +inf logit (or with every logit
   -inf) into all-NaN, so such a row selects experts 0..k-1 with NaN weights, and that token's output is
   NaN. A -inf logit among finite ones just gets probability 0 (exp(-inf) = 0 after the max subtraction). Top-k is piecewise
   constant: **no gradient flows through the selection**. `idx` is one graph node that feeds the expert
   matmuls and the weights, and the backward pass uses that same node (never a recomputed selection).
   (HF: `torch.topk`, tie order unspecified; mlx-vlm: `argpartition`, order unspecified.)
4. **Weights** `w = gather_last(p, idx)` (f32 bit move). If `norm_topk_prob`: `s = tree-sum(w)` (the fixed
   reduction tree over the k values in ascending-expert-id order), `w_j = ops::div(w_j, s)`. Then
   `w = R_dt(w)`, one rounding. (HF: the same in f32, `/=` then `.to(dtype)`; its sum order is unspecified.
   Qwen3-VL-MoE's HF router always renormalises; its config sets `norm_topk_prob: true`.)
5. **Experts** are packed: one tensor per projection, gate and up [E, I, D], down [E, D, I], dense in dt or
   MLX-quantised along the last axis (`wq` [E, N, K·bits/32], `scales`/`biases` [E, N, K/group]; the
   "Quantised matmul" format per expert), or GGUF block-quantised (an [E, N, K] `ffn_*_exps` tensor:
   expert e is stored rows e·N .. e·N+N−1, row by row `gguf_matmul(x, W_e)`). `gather_matmul(x, idx, W)` with x [T, k, K] (slot j's input row):
   `y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T`, row by row exactly `quantized_matmul(x[t, j], W_e)` for
   quantised experts (the "Quantised matmul family" definition: f32 weights `fma(scale, q, bias)`, 256-element
   segment chains folded in order, stored once in dt) and `matmul(x[t, j], W_e^T)` for dense experts (one FMA
   chain over K in k order from +0, stored once). An index ≥ E gives a row of the canonical NaN.
   The layer computes `g = gather_matmul(hb, idx, gate)`, `u = gather_matmul(hb, idx, up)` with `hb` = h
   broadcast over the k axis (a view), `a = swiglu(g, u)` (the dense MLP's definition), and
   `y = gather_matmul(a, idx, down)`, [T, k, D].
6. **Combine** `out[t, d] = R_dt(acc)` with `acc = +0; for j in 0..k: acc = fma(w[t, j], y[t, j, d], acc)`,
   j in **ascending expert id** (the order `idx` holds): `matmul(w [T, 1, k], y [T, k, D])`, one FMA chain per
   output, rounded once. Why ascending expert id: it is HF's accumulation order (`index_add_` per hit expert,
   experts ascending), and it depends only on the selected set, so the rank order of the probabilities
   (and how its ties break) cannot change the output. Why one chain: it is an existing T2 op with its VJP.
   HF rounds each product and each partial sum to dt; mlx-vlm rounds each product to dt, then sums over k.
   Ours differs from both by at most k + 1 dt roundings.
7. **Shared expert** (Qwen2-MoE; Qwen3-MoE has none): `se = Mlp(h)` (the dense MLP definition),
   `z = astype(Linear_sg(h), f32)` ([T, 1], `shared_expert_gate`), `sg = R_dt(div(1, add(1, exp(neg(z)))))`
   (separate f32 ops: sign-bit `neg`, owned `exp`, `add`, `div`), `sh = R_dt(sg * se)`, and the layer output
   is `R_dt(out + sh)`: added **exactly once, after** the routed combine. (HF:
   `expert_output + F.sigmoid(shared_expert_gate(x)) * shared_expert(x)`.)
8. The decoder block is the dense one with the MLP replaced: `x = x + moe(post_attention_norm(x))`.

For Hugging Face weights, `SparseMoe` resolves the shared MLP stem per layer as
either `shared_expert` or `shared_experts`. Either `shared_expert_gate.weight` or
`shared_experts_gate.weight` can supply the optional scalar gate independently
of the MLP stem. Both MLP stems in one layer or both gate aliases in one layer
raise `Error::Format`. A complete shared MLP without a scalar gate contributes
`se` directly. [Layer implementation](../../crates/rustymetal/src/moe/layer.rs)

- **Dense equivalence.** With E = 1, k = 1, no shared expert: `p = exp(0)/exp(0) = 1` for finite logits, the
  weight is 1 (renormalised or not), the gathered matmuls equal the dense (or quantised) MLP's matmuls, and `fma(1, y, +0) = y` for
  every y except y = -0 (gives +0; y is a stored chain result, so never subnormal). So the layer equals the
  dense MLP bit for bit except that a -0 output becomes +0, which changes the residual sum only when the
  residual is also -0.
- **Autodiff.** Quantised experts stay frozen; dense `gather_matmul` also has a deterministic `dW`
  VJP (`FP_CONTRACT_MOE_LORA.md`). `dx[t, j, :] = g[t, j, :] @ W_e` (W dense or `dequantize`d to dt), each output
  one FMA chain over N in order from +0; the broadcast of h over the k axis sums the slot gradients with the
  fixed tree (`sum_to_shape`). The combine's gradient is the matmul VJP (to w and to y). `gather_last`
  differentiates as a per-slot scatter of the gradient into its row position, summed over slots with the fixed
  tree. So the router input (and a dense router's weight) gets gradient through w, renormalisation, the
  gather and softmax; nothing flows through `idx`.
- **Schedules** (bits as above in every case): decode (up to 32 rows) runs `qmatvec`'s schedule (one lane
  per (column, K segment), folded in segment order) per (token, slot) row, reading only that row's
  expert. Prefill [buckets the T·k rows by expert](#gpu-bucketing), then runs the tiled (dequantising) matmul per
  (expert, row tile), reading only selected experts. Quantised
  experts and dense experts both use 32-row tiles (`gather_matmul_small`, and the quantised
  `gather_qmatmul_small` / `gather_gguf_qmatmul_small` siblings) when `rows <= e * GATHER_SMALL_ROWS_PER_EXPERT`
  (256), else 64-row tiles. Decode (`rows <= GATHER_QMV_MAX_ROWS`, 32) skips that tile path: dense experts
  run `gather_matvec1`, or `gather_matvec1n` when `N <= 640` (`NARROW_MAX_N`); GGUF experts run
  `gather_gguf_qmatvec`, or narrow `gather_gguf_qmatvec_n8` when `n > 0 && rows <= 16 && n.div_ceil(32) * rows < 160`.
  Same bits either way. A dispatch
  binds a fixed set of buffers (x, idx, the packed weight planes, output, parameters, bucket scratch): the
  count does not depend on E.
- **Fused nodes** (same bits as the steps above; `moe::route_ops` and the separate ops are the tested
  twins): steps 2-4 always run as two nodes, `RouteTopK` (softmax and top-k) and `RouteWeights`
  (softmax, gather, sum, divide, cast; its VJP is the separate ops' with the same `idx`); GGUF gate + up
  that share format and shape run as one `GatherGgufSwiGlu` node (`gather_gguf_qmatvec_swiglu`, or
  `gather_gguf_qmatvec_swiglu_n8` under the narrow rule above) exactly when T·k ≤ 32 (decode); MLX-quantised
  gate + up that share group, bits and shape run as `GatherQSwiGlu` (`moe.metal` `gather_qmatvec_swiglu`)
  on that same row bound; Gemma 4 GGUF GeGLU runs as `GatherGgufGeglu` (the swiglu kernel, with the GeGLU
  aux) on that bound. Otherwise the step-5 ops.
- **Chip independence.** Routing uses only bit-flushed comparisons (top-k), the fixed softmax tree with the
  owned exp, and correctly rounded `+ - * / fma`: nothing chip-specific beyond what `fpcheck` already
  measures. `fpcheck` runs a top-k probe (GPU vs reference on tie-heavy and NaN rows), so a run on another
  chip checks it.
- **Evidence:** `rustymetal/tests/moe_suite/` (`ops.rs`, `model.rs`, `lora/`, and `real.rs`, which
  is ignored and needs a checkpoint), `rustymetal/tests/train_suite/moe_train.rs`, and the
  `reference::moe` tests: top-k GPU == CPU == an independent
  oracle (ties, ±0, subnormals, NaN rows, all-equal rows, a tie storm); gathered matmul (dense and 4/8-bit,
  decode and prefill schedules, out-of-range indices) == per-row `quantized_matmul`/`matmul`; synthetic MoE
  models (dense and quantised experts, with and without a shared expert) GPU == CPU == a hand-written per-token
  forward; gradients == hand-built graphs and finite differences; the plan cache hits across routings;
  mutation checks listed there.

### GPU bucketing

Both Exact and Fast GPU paths select `moe_bucket_sram` for `E <= 512` and device-memory
`moe_bucket` for `E > 512` when building a bucket. Both use one threadgroup and deterministic
counting sort without atomics. For each row `r`, the bucket is `min(idx[idx_off + r], E)`, so
bucket `E` collects all out-of-range expert IDs. Work items are emitted in ascending bucket order
and rows within each bucket are in ascending row order.

The SRAM kernel scans the bucket row counts and tile counts with `rx_tg_excl_scan_u32`. Both
kernels write bit-identical item counts, populated `(expert, start, len)` items, row order,
bucket start offsets (consumed by `GatherMatmulDw`), and four indirect dispatch records.
The per-simdgroup histogram region stays reserved in the scratch layout. The device kernel
uses it as working storage and the SRAM kernel keeps its histograms in threadgroup memory.
`tests/fast_t1_profiled/moe_q40_and_bucket.rs` compares the written outputs and covers dispatch at
`E = 512` and `E = 513`.

### Fast tiled writeback

Bucketed Fast GGUF matmul first selects QMV when `rows = T * top_k <= E * 4` and `K` is a
multiple of 32. Otherwise, with `simdgroup_f16_f32`, it selects `t1_moe_gguf_mm16` for
`rows <= E * 32`, `t1_moe_gguf_mm32` for `E * 32 < rows <= E * 256`, and
`t1_moe_gguf_mm64` for `rows > E * 256`. The tile-selection tests cover the boundary at
`E * 32`, the gpt-oss-20B prefill shape at `E * 64`, and both even and odd multiples of 32 for `K`.
[Dispatch](../../crates/rustymetal/src/moe/dispatch.rs),
[Fast selection](../../crates/rustymetal/src/moe/fast_dispatch.rs),
[tests](../../crates/rustymetal/src/moe/tests.rs)

The dense and GGUF Fast `mm32` and `mm64` tile kernels cache row IDs in threadgroup memory
alongside the staged accumulators. `t1_moe_store_tile` writes each `8 × 32` strip to its original
routed rows. When `N % 4 == 0`, it converts four `f32` accumulators with `vec<OutT, 4>` and stores
them together. Otherwise it converts and stores each element via `t1_from_f32<OutT>`. BF16
output uses hardware conversion on both paths. Out-of-range expert IDs take the canonical
quiet-NaN fill before the tile epilogue. GGUF items with `len < 4` use the separate K-streaming
path.

### Fast bucketed Q4_0 gate/up QMV

`t1_moe_gguf_bucket_qmv_act_q4_0_*` serves the dual-bucket tail for SwiGLU and GeGLU
(`0 < len < m_cross`) and the single-bucket QMV path for OAI SwiGLU. Each simdgroup lane
walks 16-element segments at indices `lane`, `lane + 32`, and so on in both the one-row
and multi-row paths. Segments `2 * block` and `2 * block + 1` read the low and high
nibbles of the same 32-element verbatim block, respectively. Within each segment the
four packed words contribute consecutive activation quartets in ascending order. The
block's half scale is widened to FP32, and each weight is formed with
`fma(f32(code), scale, -8.0f * scale)` before the FP32 `dot`. The per-lane FP32 gate
and up accumulators are reduced with `simd_sum`.

Lane 0 loads the OAI expert biases and output row indices (`T1BucketActOai`) in the
epilogue, applies the fused activation to the FP32 sums, and converts the output once with
`t1_from_f32<T>`. SwiGLU uses `fast::exp` with the `g >= -80.0f` guard. GeGLU uses the
tanh approximation with its argument clamped to `[-15, 15]`. OAI SwiGLU adds the FP32
widened expert biases, upper-clamps the gate, symmetrically clamps the up value, and
applies the alpha-scaled sigmoid and the up `+ 1` in FP32. An out-of-range expert returns
before any expert weight load and writes canonical quiet NaN (`0x7fc00000` F32, `0x7e00`
F16, `0x7fc0` BF16). On the checked-in Apple M3 Ultra spill baseline, moving the OAI bias
and row loads into the lane-zero epilogue leaves `t1_moe_gguf_bucket_qmv_act_q4_0_*` at
`0x11` on the generic 16-element schedule while ratcheting five bucketed gate/up pipelines
(`iq2_xs_f16`, `iq3_s_f16`, `iq3_xxs_f16`, `ptq1_0_f32`, `q2_0_f32`) to zero lane-register
spills (`0x10`).

The `0-ULP` comparisons cover repeat determinism on the same GPU, the same row computed
with `rem == 1` or `rem >= 2`, and split `[E, 2I, K]` expert views versus separate gate/up
weights within this bucketed schedule. The T1-vs-T2 bound on finite outputs is
`abs(got - want) <= max(abs_tol, rel_tol * abs(want))`, with `(abs_tol, rel_tol)` of
`(2e-2, 1e-2)` for F32 and `(6e-2, 3e-2)` for F16 and BF16. The massive-activation case
uses max absolute error `1e-4 * scale` for F32 and `2e-2 * scale` for F16 and BF16, where
`scale = max(1, max(abs(want)))` over valid-expert T2 outputs.

Valid-expert special values follow the T1 FP32 dot and the selected epilogue. The
finite-weight GeGLU probe checks finite zero for signed-zero and tiny F32 subnormal
inputs, NaN classification for a NaN input, and non-finite results for either sign of
infinity when that input produces positive infinite gate and up sums. Its zero check
allows either sign and its NaN check allows any payload. The SwiGLU gate guard and OAI
clamps can change the classification of a non-finite intermediate. These checks apply
on the same GPU, with no cross-tier or cross-device special-value bit guarantee.
[Kernel](../../crates/kernels/src/msl/fast/moe_bucket_qmv_t1.metal) ·
[Tests](../../crates/rustymetal/tests/fast_t1_profiled/moe_q40_and_bucket.rs)

### Fast Q6_K gate/up QMV

Direct F32 and bucketed F16 and BF16 gate/up QMV read each 210-byte Q6_K super-block as
105 consecutive ushorts. Each SIMD lane visits 16-element segments at indices
`lane`, `lane + 32`, and so on, in either schedule. Within a segment, four
2-byte-aligned word pairs supply consecutive activation quartets. Each pair combines
the low nibbles and high two bits to form the unsigned codes. The weight is
`(f32(q) - 32.0f) * (f32(d) * f32(sc))`, where `d` is the half super-block scale
and `sc` is the signed segment scale. Subtracting 32 before multiplication makes
code 32 contribute zero for finite scales, including on large activations. Infinite
scales preserve the sign of nonzero products and produce NaN for a zero factor.
The per-lane FP32 gate and up sums accumulate one FP32 dot per quartet in increasing
K order and reduce with `simd_sum`.

The F16 and BF16 buckets work on four routed rows per chunk and two output columns per
SIMD group. A one-row remainder computes both columns together. For two or more
rows, the first column's full K pass, lane reduction and store complete before the
second column's K pass. Both schedules use the same per-row accumulation and
existing SwiGLU, GeGLU and biased OAI SwiGLU epilogues. Lane 0 rounds the output
once. An out-of-range expert produces canonical quiet NaN (F32 `0x7fc00000`,
F16 `0x7e00`, BF16 `0x7fc0`) before weight reads. For valid experts, special-value
classification also depends on the FP32 dot and selected epilogue. All three
specialized pipelines (`t1_moe_gguf_qmv_act_q6_k_f32`,
`t1_moe_gguf_bucket_qmv_act_q6_k_f16`, and `t1_moe_gguf_bucket_qmv_act_q6_k_bf16`)
have zero static threadgroup memory and no barriers, and the checked-in Apple M3
Ultra `spillcheck` baseline records only thread-invariant register spills (`0x10`,
zero lane-register spills) for all three; direct F16/BF16 and bucketed F32 stay on
the generic Q6_K gate/up schedules.

The Exact CPU and GPU comparison is 0 ULP. Same-GPU Fast repeat, fused split expert
views versus separate weights, and the F16 and BF16 buckets' `rem == 1` versus `rem >= 2` use
`to_bits()` equality (including multi-iteration `seg >= 32` coverage at `K = 768`). For finite
Fast versus Exact results, `abs(got - want) <= max(abs_tol, rel_tol * abs(want))`, with
`(2e-2, 1e-2)` for F32 and `(6e-2, 3e-2)` for F16 and BF16.
[Direct kernel](../../crates/kernels/src/msl/fast/moe_qmv_t1.metal) ·
[Bucketed kernel](../../crates/kernels/src/msl/fast/moe_bucket_act_spec_t1.metal) ·
[Tests](../../crates/rustymetal/tests/fast_t1_profiled/moe_q6k_act.rs)

### Fast GGUF decode for Q2_K

F16 Q2_K bucketed gate/up QMV handles at most two activation rows per pass to limit
live lane registers. Each row retains the same segment order, per-weight f32 FMA,
dot products, SIMD reduction and activation epilogue.

### Fast GGUF decode for Q5_K and Q8_0

Direct Q5_K MoE QMV and fused gate/up QMV assign one 16-weight segment per lane
per iteration. They read `qh` and `qs` from the verbatim super-block and form each
f32 weight with `fma(f32(q), f32(d) * sc, -(f32(dmin) * m))` before the dot product.
Bucketed Q5_K plain and gate/up QMV reuse their respective direct loops for a one-row remainder. The multi-row
gate/up path decodes four weights together and handles at most two activation
rows per pass (`ROW_CHUNK = 2`).
[Direct kernels](../../crates/kernels/src/msl/fast/moe_qmv_t1.metal) ·
[Bucketed kernels](../../crates/kernels/src/msl/fast/moe_bucket_qmv_t1.metal)

The checked-in Apple M3 Ultra baseline records thread-invariant register spills (`0x10`)
and zero lane-register spills for Q8_0 bucketed gate/up QMV (`ROW_CHUNK = 2`) across all
three dtypes (`f32`, `f16`, `bf16`).

### Fast `mm16` and fused `mm16_act` prefill (T1-only)

`moe_mm16_t1.metal` adds two `ExecMode::Fast`-only (`T1`) bucketed GGUF MoE prefill kernels
(`BM = 16, BK = 32, NSG = 4`, `1 × 4` along `N`, `6,528 B` unioned static threadgroup memory =
4 TGs/CU); `ExecMode::Exact` (`T2`) schedules and `0-ULP` semantics remain unchanged.

- **Approved decode carve-out & schedule selection:** the Fast predicate is
  `rows >= t1_moe_mm_min_rows && (rows > 48 || rows.saturating_mul(4) >= E)`.
  A matched tune profile can set the cutoff within `4..=32`. The default cutoff of 32
  keeps small decode and sparse MTP batches (`rows < 32`, including `E * 4 < rows < 32` such
  as `E = 2, rows = 16`, and sparse
  `rows <= 48 && rows * 4 < E`) on direct unbucketed QMV (`t1_moe_gguf_{q40,q4k,qmv}[_act]`) with
  `bucket_spec == None`, avoiding bucket-sort and indirect-dispatch overhead. Under
  `use_fast_bucketed_moe` (with `k > 0` and a T1-supported GGUF format):
  - `Prim::FastGatherGgufAct` requires `k % 32 == 0` for the Fast path and emits `bm = 16` (`gx = [ceil(N/8), ceil(K/8), ceil(N/32), ceil(K/64)]`).
    With `simdgroup_f16_f32`, it routes through the zero-sync dual-bucket partitioner below
    (`t1_moe_gguf_bucket_qmv_act` for cold experts `0 < m_exp < m_cross`, `t1_m5_moe_fp4_mm32_act` or
    `t1_moe_gguf_mm16_act` for heavy experts `m_exp >= m_cross`); without `simdgroup_f16_f32`, it uses single-bucket
    `moe_bucket` with `t1_moe_gguf_bucket_qmv_act` (`Q8_0`, `Q5_K`, `IQ1_S`/`IQ1_M`, and `TQ1_0`/`TQ2_0` cap bucketed gate/up QMV at
    `ROW_CHUNK = 2` in `moe_bucket_qmv_t1.metal` for zero lane-register spills).
  - `Prim::FastGatherGgufMatmul` (and `Prim::FastGatherGgufClampedRelu2` with `k % 32 == 0`) emits `bm = 16` for
    `rows <= E * 32` (sharing one `bm = 16` partition/bucket scratch with `FastGatherGgufAct`), `bm = 32` for
    `E * 32 < rows <= E * 256`, and `bm = 64` for `rows > E * 256`. With `simdgroup_f16_f32` and `k % 32 == 0`,
    bucketed calls take the dual-bucket partitioner below (`t1_moe_gguf_bucket_qmv` for cold tail + `t1_m5_moe_fp4_mm32`
    or `t1_moe_gguf_{mm16,mm32,mm64}` for hot heavy); when `!simdgroup_f16_f32` (`rows <= E * 4 && k % 32 == 0`) or
    when `k % 32 != 0` on `FastGatherGgufMatmul` with `simdgroup_f16_f32`, they use single-bucket `moe_bucket`
    (`t1_moe_gguf_bucket_qmv` or `t1_moe_gguf_{mm16,mm32,mm64}`). Other bucketed gathers fall back to T2
    (`bm = 32` or `64`).
- GPU eval captures one T1 threshold tuple before dispatch planning. Scratch allocation,
  the bucket producer, and all consumers use its MoE cutoff and tile selection throughout
  the eval, including across command-buffer flushes.
- **Rounding & activation boundary:**
  - `t1_moe_gguf_mm16` (`BN = 64`): short buckets `len < 4` take the zero-barrier K-streaming
    register-dot fast path (`f32` activation × `f32` dequantised weight across 16-element segments,
    `simd_sum`, single `t1_from_f32<T>` store). Buckets `4 <= len <= 16` stage activations
    (`As[16][40]`) and GGUF weights (`Bs[64][40]` via `T1DeqDispatch<F, 64, 32, 128, 40>`) in `half`,
    accumulate `simdgroup_half8x8` products in `simdgroup_float8x8` (`f32`) across ascending
    `BK = 32` slices, stage the `16 × 64` `f32` sums in `Cs[16][68]`, and narrow once on the
    `vec<T, 4>` (`N % 4 == 0`) or scalar `t1_from_f32<T>` store (hardware conversion for `BF16`).
  - `t1_moe_gguf_mm16_act` (`BN = 32` gate+up): executes the `BM = 16` MMA loop for all
    `1 <= len <= 16`, staging activations in `half` (`As[16][40]`) and gate/up weights in `half`
    (`Bs[0..32]` / `Bs[32..64]` via `T1DeqTile<F, 32u>`), accumulating unrounded `f32` `gate` and
    `up` sums across ascending `BK = 32` slices into `Cs_g[16][36]` and `Cs_u[16][36]`. Unlike the
    prior unfused prefill path (which narrowed `gate` and `up` to `T` before a separate T2
    activation dispatch), `mm16_act` applies fast SwiGLU
    (`aux == 0`: `(g < -80.0f) ? 0.0f : g / (1.0f + fast::exp(-g))`) or fast GeGLU
    (`aux != 0`: `0.5f * g * (1.0f + fast::tanh(clamp(0.7978845608028654f * (g + 0.044715f * g^3), -15.0f, 15.0f)))`)
    directly to the unrounded `f32` `gate` sum, multiplies by the unrounded `f32` `up` sum, and
    narrows once on the `vec<T, 4>` (`N % 4 == 0`) or scalar `t1_from_f32<T>` store.
  - Gemma 4 `down_exps_scale` continues to be applied in `f32` after the gathered `down` projection
    (`gemma4/batch_decode.rs`), preserving its existing rounding boundary (and fused as
    `w_route * down_exps_scale[e]` in `f32` on the permuted T1 combine path below).
- **Special values & canonical OOB qNaN:** Out-of-range expert IDs (`e >= P.e`) execute
  `t1_moe_fill_nan` before any expert weight load, writing canonical quiet NaN (`0x7fc00000` F32,
  `0x7e00` F16, `0x7fc0` BF16). On valid experts (`e < P.e`): signed-zero inputs produce finite
  zero; `f32` subnormal inputs underflow to `0.0h` when staged into `half` (yielding finite `0.0`
  on `mm16` `len >= 4` and `mm16_act`, while `mm16` `len < 4` stays in `f32`); `NaN` inputs
  propagate `NaN` across both kernels (the `g < -80.0f` SwiGLU guard evaluates `false` on `NaN`,
  so `NaN` is never silenced); `±Inf` inputs propagate non-finite values on `mm16` and on `mm16_act`
  except that an `-Inf` SwiGLU gate with finite `up` maps through `g < -80.0f` to `0.0`.
- **Scope of same-schedule bit assertions:** Bit-exact (`to_bits()`) checks for `mm16` / `mm16_act`
  apply strictly within the same T1 schedule on the same GPU (repeat determinism, split `[E, 2I, K]`
  view vs separate weights, and fixed-hardware golden hashes in `tests/quant_layouts/q4k_fast_golden.rs`, where
  each `rows40` hash covers the combined `mm16 + mm16_act` schedule). Cross-tier checks (`T1 Fast`
  vs `T2 Exact`) are tolerance-bounded (`tests/fast_t1_moe/mm16_act.rs`).
  The [bucketed Q4_0 tail](#fast-bucketed-q4_0-gateup-qmv) has its own schedule and bounds.

### Fast GGUF ClampedReLU2

The NemoChonk GGUF routed up projection can use `Prim::FastGatherGgufClampedRelu2`
with `P.aux == 2u`. The fused epilogue applies ClampedReLU2 at clamp `16.0_f32`
to the FP32 sum before rounding to the activation dtype. Q4_0 and Q4_K use the generic
dispatch for this epilogue. See the [NemoChonk contract](../FP_CONTRACT_NEMOCHONK.md)
for the operation order, fallback rules, and tolerances.

### Fast permuted `X_perm` -> `A_perm` -> `Y_perm` -> `inv_perm` combine (T1-only)

`moe_perm_t1.metal` (`Prim::FastMoePermGguf`, `crates/rustymetal/src/moe/fast_perm.rs`) adds a
layer-level `ExecMode::Fast`-only (`T1`) permuted prefill path for `SparseMoe` and `Gemma4MoeBranch`,
leaving `ExecMode::Exact` (`T2`), `moe_bucket` / `moe_bucket_sram` scratch layout, and standalone
`FastGatherGgufAct` / `FastGatherGgufMatmul` outputs completely unchanged:

- **Eligibility & standalone isolation:** Activated only inside `SparseMoe::forward_inner` and
  `Gemma4MoeBranch` (`run_gemma4_moe_mode` / `run_gemma4_moe_and_post_ffn_norms`) when all of:
  `mm == Fast && mm_down == Fast`, `Device::Gpu`, `fast_fusion_enabled()`, `simdgroup_f16_f32`,
  `!reap_collect::is_active()`, `!sigmoid_pre_input`, all three projections are `Experts::Gguf`
  with T1-supported formats (`gate` and `up` must match in format, shape and expert stride,
  `D > 0 && D % 32 == 0`, `I > 0 && I % 16 == 0`), `M >= 16` (`FAST_MOE_PERM_MIN_TOKENS = 16`),
  `use_fast_bucketed_moe(rows, E)`, `rows > E * 4`, and
  `ceil(rows / 16) + E + 1 <= 65535`. Mistral Small 4 (`mm_down == Exact`), REAP collection,
  Llama 4 (`sigmoid_pre_input`), decode/small-batch (`M < 16` or `rows <= E * 4`), CPU execution
  (`Error::Unsupported("FastMoePermGguf is GPU-only (ExecMode::Fast)")`), and autodiff
  (`Error::Unsupported("autodiff requires ExecMode::Exact (T2)")`) never enter or are refused
  fail-closed. The GPU dimensions and expert-stride spans must fit the dispatch index
  bounds, and scratch buffer size multiplication must fit `usize`. The weighted combine
  takes route weights in the activation dtype and optional GPU F32 down scales of shape
  `[E]`. The sigmoid combine additionally requires `1 <= top_k <= 16`, `E <= 512`, and
  logits in F32 or the activation dtype.
- **T2 scratch safety:** Uses the unmodified `bm = 16` `moe_bucket` / `moe_bucket_sram` scratch
  (`cnt = order + R`, preserving T2 `gather_matmul_dw`). `t1_moe_perm_gather_<dt>` gathers
  `H [T, D]` once into bucket-contiguous `half` `X_perm [R, D]` and writes `inv_perm[order[p]] = p`
  into a separate transient T1 `U32 [R]` scratch buffer.
- **Contiguous GEMM & coalesced combine boundary:**
  - `t1_moe_gguf_mm16_act_perm_<fmt>` (`BM = 16, BN = 32, BK = 32, NSG = 4`, `6,400 B` static SRAM
    = 4 TGs/CU) reads contiguous `half4` rows from `X_perm[start..start+len, :]`, applies the same
    SwiGLU (`aux == 0`) or GeGLU (`aux != 0`) as `t1_moe_gguf_mm16_act` to the unrounded
    `f32` gate sum, multiplies by the unrounded `f32` up sum, and narrows once to `half` in
    `A_perm [R, I]`. Eligible layer calls use the contiguous `half4` store.
  - `t1_moe_gguf_mm16_perm_<fmt>_<dt>` (`BM = 16, BN = 64, BK = 32, NSG = 4`, `6,400 B` static SRAM
    = 4 TGs/CU) reads contiguous `half4` rows from `A_perm[start..start+len, :]` on both the
    `len < 4` zero-barrier register-dot path and the `4 <= len <= 16` MMA path, and writes
    `T` into `Y_perm [R, D]`, reusing `X_perm`'s transient buffer after the encoder's buffer
    barrier. Eligible layer calls use the contiguous `vec<T, 4>` store.
  - `t1_moe_combine_perm_<dt>` (weighted + optional Gemma 4 `down_exps_scale` + optional `+ sh` /
    `+ res`) and `t1_moe_combine_perm_sigmoid_<lt>_<dt>` (v3 sigmoid weights-in-registers +
    optional `+ sh` / `+ res`) gather `p = inv_perm[row * top_k + j]` in ascending slot order
    `j = 0..top_k - 1`, multiply `w_j` (or `w_j * down_exps_scale[e]` in `f32`) with `Y_perm[p, :]`
    via `fma` in `f32`, and store via `t1_store_exact<T>` (exact RNE + canonical qNaN; coalesced
    `vec<T, 4>` when `D % 4 == 0` and optional `sh`/`res` offsets are 4-aligned). On
    `t1_moe_combine_perm_sigmoid`, each sigmoid route weight (after optional fixed-tree
    renormalization and `* scale`) is rounded once via `t1_store_exact<T>` before the FMA
    accumulation loop, matching `t1_moe_combine_sigmoid`. On both vector and scalar paths, optional
    shared-expert and residual additions execute with intermediate `T` rounding in source order:
    `v = R_T(acc)`, then `v = R_T(f32(v) + f32(sh))` when `has_sh`, then `v = R_T(f32(v) + f32(res))`
    when `has_res`.
- **Special values, OOB qNaN, & determinism:** Every OOB expert (`e >= P.e`) fills canonical qNaN
  in `A_perm` (`0x7e00`) and `Y_perm` (`0x7fc00000` / `0x7e00` / `0x7fc0`) before any weight load,
  and both combine kernels check `idx[row, j] >= E` (or NaN logit in sigmoid combine) and emit
  canonical qNaN across the affected token row. Same-schedule repeat calls, `forward_traced_with`
  vs `forward_with`, and split `[E, 2I, D]` vs separate expert weights are `0-ULP` bit-exact;
  cross-tier (`T1` permuted vs `T2 Exact`) parity and isolation are verified in
  `tests/fast_t1_moe/perm_combine.rs`, directed bit-exact checks for the single-store `f32 -> half`
  `A_perm` activation boundary, F32 `w_route * down_exps_scale` combine fusion, and ascending
  `inv_perm` slot accumulation live in `src/moe/fast_perm/tests.rs`, and all 115 permuted pipelines
  (across all 26 T1 GGUF formats) are audited for `0` register spills in `spillcheck --include-gemm`
  (with `mm16_act.rs` auditing `2 * 26 * 3 = 156` `t1_moe_gguf_mm16[_act]_*` pipelines).

### Zero-sync dual-bucket MoE `QMV <-> QMM` crossover and M5 `W4A16` heavy bucket (T1-only)

`moe_route_partition_t1.metal` (`crates/rustymetal/src/moe/crossover.rs`) and Phase 2 `m5_fp4_mm_t1.metal`
(`crates/rustymetal/src/eval/fast_m5_moe.rs`, `Domain::FastM5Tensor`) add zero-sync dual-bucket GPU partitioning
for `ExecMode::Fast` (`T1`) GGUF MoE ops while leaving `ExecMode::Exact` (`T2`), CPU execution, and
`moe_bucket` / `moe_bucket_sram` unchanged:

- **Static deterministic `m_cross` resolution (no runtime GPU micro-probe, no new CLI flags):**
  Driven strictly by `active_t1_thresholds()` (`T1Thresholds::t1_moe_mm_min_rows`, tuned offline by `rustymetal tune` /
  `tune_profile.json` and reset to `DEFAULT` by `--no-tune-profile`):
  - When `t1_moe_mm_min_rows == T1Thresholds::DEFAULT.t1_moe_mm_min_rows` (32): `m_cross = 4` on `Apple10`
    (`ctx.caps.metal4_tensor && !RUSTYMETAL_NO_M5_TENSOR=1`), `m_cross = 8` on `Apple7..Apple9`.
  - When `t1_moe_mm_min_rows` is explicitly customized in `[4..=31]`: `m_cross = t1_moe_mm_min_rows`.
- **Static direct fast path (`rows < m_cross` or `!bucketed(rows, E, t1_moe_mm_min_rows)`):**
  Stays on zero-overhead direct `t1_moe_gguf_{q40,q4k,qmv}[_act]` with `0` partition or indirect-buffer overhead.
- **Zero-sync dual-bucket indirect path (`Prim::FastGatherGgufMatmul`, `Prim::FastGatherGgufClampedRelu2`,
  `Prim::FastGatherGgufAct` with `simdgroup_f16_f32` and `K % 32 == 0`):**
  1. One shared `t1_moe_route_partition_sram` (`E <= 512`, `18,500 B` / `18.1 KiB` static SRAM, 0 atomics, WAR-free
     `simd_shuffle` exclusive scan and `ulong` `idx` indexing) or device-memory
     `t1_moe_route_partition` (`E > 512`) dispatch compacts active experts in deterministic ascending bucket & row order
     into:
     - **Tail view** (`0 < m_exp < m_cross`, 1 item per cold expert) + `tail_indirect_args[4]` (`(0, 0, 0)` when empty),
     - **Heavy view** (`m_exp >= m_cross`, chunked into `bm_heavy`-row tiles) + `heavy_indirect_args[4]` (`(0, 0, 0)` when empty).
  2. In the **same `MTLComputeCommandEncoder`** (`0` CPU readback, `0` CB splits):
     - Tail dispatches `t1_moe_gguf_bucket_qmv[_act]` via `tail_indirect_args` (no-op when `tail == 0`).
     - Heavy dispatches `t1_m5_moe_fp4_mm32[_act]` (when `Domain::FastM5Tensor` is active on `MXFP4` / `NVFP4` / `Q2_0` /
       `TQ1_0` / `TQ2_0` with `K >= 32`, `K % block_elems == 0`, `N, K <= i32::MAX`, non-aliasing output `Y`, and
       `P.aux == 0` for plain — declining `FastGatherGgufClampedRelu2` `P.aux == 2` to tiled QMM — or `P.aux <= 1` for
       fused SwiGLU/GeGLU) or tiled `t1_moe_gguf_{mm16,mm32,mm64}` / `t1_moe_gguf_mm16_act` via `heavy_indirect_args`
       (no-op when `heavy == 0`).
  3. Multiple projections sharing the same `idx` (e.g. `gate+up` `FastGatherGgufAct` and `down` `FastGatherGgufMatmul`)
     reuse one shared partition buffer via `eval`'s `moe_buckets` cache keyed on `(idx, idx_off, rows, E, bm, m_cross)`.
- **M5 `W4A16` FP4/ternary `matmul2d` semantics (`m5_fp4_mm_t1.metal`):**
  - Strictly inside lazy `Domain::FastM5Tensor` (`#if __METAL_VERSION__ >= 400`, `LanguageVersion::V4_0`, `MathMode::Safe`,
    `<= 8.5 KiB` static SRAM `<= 12 KiB` cap, F32 `cooperative_tensor<float>` accumulator, `0 B` extra epilogue SRAM,
    `ulong` pointer arithmetic, single unified `matmul2d` op selected via `Pol::PER_TILE_E8M0`).
  - `MXFP4`: FTZ-safe branchless `half2` `2^-15`-scaled E2M1 bit-pack (preserving `0x0200` `±0.5` under `MathMode::Safe`)
    with per-`BK = 32` FP32 `E8M0` scale guard (`e <= 240`, `241..254`, `255`, `K = 2880` safe).
  - `NVFP4`: widen-before-multiply `half2 -> float2` with per-16 `UE4M3` scale into normal `half` range and hoisted
    post-`matmul2d` FP32 `row_s2` scaling.
  - `Q2_0` (`BLK = 64`), `TQ1_0` / `TQ2_0` (`BLK = 256`): branchless ternary 2-bit unpack into `half4` × 4.
  - OOB experts (`e >= P.e`) write canonical quiet NaN (`0x7fc00000` / `0x7e00` / `0x7fc0`) before weight loads.
  - `spillcheck` audits `t1_moe_route_partition_sram`, `t1_moe_route_partition`, and all 45 Phase-2 `t1_m5_*fp4*`
    pipelines on `metal4_tensor` hosts (`crates/kernels/src/bin/spillcheck.rs`).
- **Tolerances & determinism:**
  - `0-ULP` (`to_bits()`) repeat bit-identity across 5 runs for fixed `(caps, T1Thresholds)` across mixed, `100%`-tail,
    and `100%`-heavy indirect grids.
  - Dual-bucket matches pure-QMV and pure-QMM within `<= 1e-4` (`F32`) / `<= 1e-3` (`F16`) across skewed expert counts
    `m_exp in {0, 1, 3, 4, 6, 8, 17}` and `K = 2880` `MXFP4`, preserving `±0.5 @ |x| = 5e-4` and
    `E8M0 in {0, 1, 127, 240, 241, 254, 255}` (`tests/fast_t1_moe/` and `tests/fast_m5_tensor.rs`).

### Virtual MoE extents & OOB-`NaN`-safe 2-bucket `SplitExperts`

`crates/rustymetal/src/moe/split.rs` and `crates/rustymetal/src/extent/` (`#![forbid(unsafe_code)]`)
mount virtual sparse MoE expert extensions onto sparse MoE decoders (`gemma4`, `lfm2moe`, `qwen4exp`,
`deepseek2`, `glm5next`, `nemotron_h_moe`) with zero new Metal shaders and `0-ULP` GPU == CPU parity
under `ExecMode::Exact`:

- **Homogeneous 1-launch collapse (`combine_experts_many`, `can_collapse_homogeneous`, `GgufWeight::try_concat_experts`):**
  When `!grad::is_tracing()` and every appended extent shares the exact `[N, K]` dimensions, device,
  and dense dtype or GGUF format of the Core `Experts` stack (with total virtual experts
  `E_tot <= MAX_EXPERTS = 4096`), `combine_experts_many` concatenates `[core, extras...]` along
  axis `0` once into a single resident `Experts::Dense` or `Experts::Gguf` projection so runtime
  dispatch stays 1-launch with zero extra overhead.
- **Heterogeneous OOB-`NaN`-safe 2-bucket `SplitExperts` (`Experts::Split`):**
  Because gathered MoE kernels emit canonical `NaN` (`0x7fc00000`) for out-of-range expert IDs,
  naive `y_A + y_B` would poison outputs. `SplitExperts` coalesces contiguous runs of homogeneous
  sibling extents into flat Bucket B (`Split(Core, concat(E1..EM))`) and routes 2-D `idx [T, k]`
  through a precomputed `[E_tot, 4]` `U32` LUT (`[is_core, is_ext, idx_a, idx_b]`):
  - `e in 0..E_core` maps to `[1, 0, e, u32::MAX]`,
  - `e in E_core..E_tot` maps to `[0, 1, u32::MAX, e - E_core]`,
  - out-of-range `idx >= E_tot` is guarded via `Array::try_where` with `oob = [u32::MAX]` so both
    `idx_a` and `idx_b` receive `u32::MAX` and emit canonical `NaN`.
  - Forward evaluates `y_a = eval(core, x, idx_a)` and `y_b = eval(extra, x, idx_b)` (casting `y_b`
    to `y_a.dtype()` if dtypes differ) and selects `Array::try_where(&is_ext, &y_b, &y_a)` (`0-ULP`
    bit-identical across GPU and CPU; DoRA base-weight norm extraction is refused in `lora/dora.rs`).
    During reverse-mode tracing (`grad::is_tracing()`), `SplitExperts::forward_with` registers an
    OOB-`NaN`-safe custom VJP (`moe/split.rs`) masking incoming cotangents per bucket
    (`g_A = where(is_ext, 0, g)` with `need_w = false`; `g_B = where(is_ext, g, 0)` with
    `need_w = true` for `Experts::Dense` Bucket B) and merging `dx = where(is_ext, dx_B, dx_A)`
    so OOB bucket `NaN`s never poison `dx` or `dW_B`, alongside exact mixed-output `GatherMatmul`
    VJP (`moe/vjp.rs`, accumulating in `F32` and rounding once to 16-bit input/weight dtypes;
    [FP_CONTRACT_EXTENT.md](../FP_CONTRACT_EXTENT.md) §6).
- **2-phase atomic mount, router & sidecar extension (`extent/{format,staging,mount,mount_io}.rs`, `preflight/extent.rs`):**
  - `.extent.gguf` (`adapter.type = "moe_extent"`, `EXTENT_SCHEMA_VERSION = 1`, `EXTENT_ALIGNMENT = 256`
    via `GgufWriter::new`, never `new_padded`) validates `extent.id` (`[a-z0-9_-]{1,64}`),
    `core_fingerprint_sha256`, quant-invariant `core_compat_sha256` (`rustymetal.extent.compat.v1`),
    duplicate `extent.id` / `doc_sha256` (`rustymetal.extent.doc.v1`), allowlisted `blk.{L}.*.extent.*`
    tensor names, finite F32 control tensors, `v3_routing n_group` divisibility (`de % n_group == 0`),
    and sidecar compatibility (`down_exps_scale` / `exp_probs_b` refused if the Core layer lacks them).
  - `.extent.open/` staging (`STAGING_SCHEMA = "rustymetal.extent.open/1"`) commits atomically on
    `manifest.json` using `.partial` (`create_new` + `O_NOFOLLOW | O_CLOEXEC` + `0o600` + `sync_all`
    -> `rename` -> dir `sync_all`), advisory `.lock` (`LOCK_EX | LOCK_NB` writers, `LOCK_SH | LOCK_NB`
    `--mount-staging` readers via `crates/metal/src/file_lock.rs`), and APFS `clone_file_exclusive`
    rollback snapshots (streaming copy fallback).
  - Routers are concatenated into resident `F32 [E_tot, D]` (`extend_router_many`, checked against
    Metal `maxBufferLength` via `router_wired_bytes`), and optional 1-D `F32` sidecars extend with
    default fill `1.0` (`down_exps_scale`) or `0.0` (`exp_probs_b`). All validation and buffer
    construction complete in Phase 1 before Phase 2 mutates `LlamaModel` or `MoeOffloadStore`.
  - Offloaded Rung 2/3 MoE layers mount sealed `.extent.gguf` files via `VirtualExpertSegment`
    ([FP_CONTRACT_SSD_OFFLOAD.md](../FP_CONTRACT_SSD_OFFLOAD.md#65-virtual-moe-extent-segments-virtualexpertsegment))
    and refuse `--mount-staging`. Preflight (`preflight/extent.rs`) checks `core_fds + mounted_extent_fds + staging_fds + 64`
    against soft `RLIMIT_NOFILE` (`> 80%` warning, `> 100%` refusal).
