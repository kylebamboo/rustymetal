# Floating-point contract: transposed quantised matmul (`QMatmulT`, `GgufMatmulT`, `GatherQMatmulT`, `GatherGgufMatmulT`)

This document pins the bit-exact schedule of the reverse-mode input cotangents (`dx`) of
`Prim::QMatmul`, `Prim::GgufMatmul`, `Prim::GatherQMatmul`, and `Prim::GatherGgufMatmul`, extending
the "Autodiff", "LoRA", "Quantised matmul family", "GGUF quantisation", and "Mixture of experts"
sections of [FP_CONTRACT.md](FP_CONTRACT.md) and [FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md).

## Numerical definition (bit-identical to dequantise-then-matmul)

The transposed quantised matmul primitives introduce **no new numerical definition**: every output
element is defined to equal the existing `dequantize`-then-`matmul` (or `dequantize`-then-`gather_matmul`)
VJP bit for bit on GPU and CPU, while reading packed weights directly without allocating or
materialising dense `[N, K]` or `[E, N, K]` weight buffers:

1. **`Prim::QMatmulT { group, bits }`** (VJP of `y = quantized_matmul(x, wq, scales, biases)` w.r.t.
   `x`, with `g` `[batch.., M, N]` of float dtype `dt` and packed MLX affine weight `[N, K]`):
   - Per weight element `(n, k)`, dequantise and **round to `dt`** (`Prim::Dequantize`):
     `w_dt(n, k) = R_dt(fma(R_f32(scales[n, k / group]), float(q[n, k]), R_f32(biases[n, k / group])))`.
   - Per output element `(b, m, k)` (`m in 0..M`, `k in 0..K`), accumulate **one single ascending
     FMA chain** over `n = 0..N` from `+0.0f` (`SEG = 0`, matching dense `Prim::Matmul`,
     `reference::linalg::dot_chain`), rounded to `dt` once:
     `acc_0 = +0.0f`, `acc_{n+1} = fma(R_f32(g[b, m, n]), w_dt(n, k), acc_n)`,
     `dx[b, m, k] = store_dt(acc_N)`.

2. **`Prim::GgufMatmulT(fmt)`** (VJP of `y = gguf_matmul(x, w)` w.r.t. `x`, for all 26 supported
   GGUF block formats: `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`,
   `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `MXFP4`, `NVFP4`,
   `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`):
   - Per weight element `(n, k)`, dequantise and **round to `dt`** (`Prim::GgufDequantize(fmt)`):
     `w_dt(n, k) = R_dt(dequant_f32(fmt, planes, K, n, k))`.
   - Per output element `(b, m, k)`, accumulate one ascending FMA chain over `n = 0..N` from `+0.0f`
     (`SEG = 0`), rounded to `dt` once:
     `dx[b, m, k] = store_dt(dot_chain(N, |n| R_f32(g[b, m, n]), |n| w_dt(n, k)))`.

3. **`Prim::GatherQMatmulT { group, bits }`** and **`Prim::GatherGgufMatmulT(fmt)`** (VJP of
   `Prim::GatherQMatmul` and `Prim::GatherGgufMatmul` w.r.t. `x` `[T, slots, K]`, with `g`
   `[T, slots, N]`, `idx` `U32 [T, slots]`, and packed experts `[E, N, K]`):
   - For each routed row `r = t * slots + j` with `e = idx[r]`:
     - If `e >= E`: `dx[t, j, :]` is filled with canonical NaN of `dt` (matching `GatherMatmul`).
     - If `e < E`: `dx[t, j, k] = store_dt(dot_chain(N, |n| R_f32(g[t, j, n]), |n| w_dt(e, n, k)))`
       (`SEG = 0`, `w_dt` rounded to `dt`).

Because both `w_dt` (including its rounding to `dt` before entering the FMA chain, significant for
`BF16` and `F16`) and the single unsegmented `n = 0..N` FMA chain (`SEG = 0`) match
`dequantize`-then-`matmul`, every LoRA / QLoRA gradient, optimizer step, and saved PEFT adapter
SHA-256 is unchanged to the bit.

## GPU schedule and static tile selection

- **Tiled B-loaders (`RxQuantTileT` in `quant.metal`, `RxGgufTileT` in `gguf.metal`):**
  Stage a `BK x BN` (`16 x 64`) tile `Bs[nn][c] = w_dt(n0 + nn, col0 + c)` directly from the packed
  words and scale/metadata planes (contiguous along `k = col0 + c`), applying `T::load(T::store(...))`
  as each value enters `Bs`, and feed `rx_mm_tiles<T, C, PF, /*SEG=*/0>`. Out-of-range rows
  `n0 + nn >= N` or columns `col0 + c >= K` (e.g. `K = 32 < BN = 64`) stage `0.0f` without reading
  out of bounds and are never stepped or stored.
- **Static tile rule (`QMM_T_SMALL_MAX_M` in `eval/quant.rs`):**
  - `QMatmulT` / `GgufMatmulT`: uses `RxMmSmall` (`32 x 64` tiles, `PF = true`) when `M <= QMM_T_SMALL_MAX_M`,
    and `RxMmBig` (`64 x 64` tiles, `PF = false`) when `M > QMM_T_SMALL_MAX_M` (same bits; locked by a
    unit test citing the M3 Ultra crossover measurement).
  - `GatherQMatmulT` / `GatherGgufMatmulT`: uses [shared GPU expert bucketing](fp-contract/moe.md#gpu-bucketing) and
    uses `RxMmSmall` when `T * slots <= E * GATHER_SMALL_ROWS_PER_EXPERT` (`256` rows/expert) and
    `RxMmBig` above (same bits; matching forward `GatherQMatmul` / `GatherGgufMatmul`).

## Opt-in Tier T1 `--fast-train` transposed GGUF backward (`FastGgufMatmulT`, `FastGatherGgufMatmulT`)

When `rustymetal extent step --fast-train` is explicitly enabled on `Device::Gpu`, reverse-mode
`dX = dY @ W` VJPs for `Q4_K`, `Q4_0`, and `MXFP4` dispatch `Prim::FastGgufMatmulT(fmt)` (profiler
label `t1_gguf_mm_t`, `t1_gguf_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}` in `gguf_mm_t_t1.metal`) and
`Prim::FastGatherGgufMatmulT(fmt)` (profiler label `t1_moe_gguf_mm_t`,
`t1_moe_gguf_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}` in `moe_mm_t_t1.metal`, sharing the row-major
transposed dequant helper `gguf_deq_t_t1.metal`). Both kernels use `BM = 32, BN_step = 32,
BK_out = 64, NSG = 4` (`<= 8,192 B` SRAM, `simdgroup_half8x8 -> float8x8`), emit canonical `NaN`
(`0x7fc00000`) for OOB expert rows `e >= E`, and fall back deterministically to T2 `GgufMatmulT` /
`GatherGgufMatmulT` on CPU, without `simdgroup_f16_f32`, for other formats, or when
`K_w % fmt.block_elems() != 0`. Numerical tolerances and scope rules are pinned in
[FP_CONTRACT_EXTENT.md §1](FP_CONTRACT_EXTENT.md#1-determinism-tiers--scope).

## Measured (not part of the contract; M3 Ultra)

Every run produces a **byte-identical** `adapter_model.safetensors` SHA-256 before and after:

| Model / run | Format | Before ms/step | After ms/step | Before peak | After peak | Adapter SHA-256 match |
|---|---|---:|---:|---:|---:|---|
| `Qwen3-Embedding-0.6B-Q8_0.gguf` (`real_model_lora_training`, 30 steps) | GGUF `Q8_0` | 160 ms | 131 ms (-18%) | 2259 MiB | 1641 MiB (-619 MiB) | identical (`2e5752c6…`) |
| `Qwen3-VL-4B-Instruct-4bit` (`lora_train --batch 4`, 10 steps) | MLX 4-bit | 897 ms | 734 ms (-18%) | 7319 MiB | 6627 MiB (-692 MiB) | identical (`9566fec8…`) |
| `Qwen3-8B-Q4_K_M.gguf` (`lora_train --batch 4`, 8 steps) | GGUF `Q4_K_M` | 1184 ms | 934 ms (-21%) | 15196 MiB | 12773 MiB (-2423 MiB) | identical (`6736f424…`) |
| `Qwen3.5-0.8B` (`lora_train --linear-attn`, 10 steps) | dense `BF16` | 246 ms | 246 ms | 3017 MiB | 3017 MiB | identical (`3f900bf5…`) |
| `Qwen3-30B-A3B-Q4_K_M.gguf` (`--targets attn+experts --batch 2`) | GGUF `Q4_K_M` 128E MoE | — | 1664 ms | — | 47516 MiB | 421.9M trainable params |

