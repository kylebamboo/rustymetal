# FP Contract: Quantised Matmul Family, MLX Affine & GGUF Decode

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## CUDA Exact quantization

CUDA T2 admits Q4_0, Q4_K, Q6_K, Q8_0, MXFP4, NVFP4, and KV TQ4 across F32,
F16, and BF16 activation storage. Q4_0, Q8_0, and Q6_K use 16-bit loads at their
native block strides. NVFP4 reads its metadata in 32-bit words. TQ4 code pairs
occupy individual 32-bit words and use shifted word loads during PV.

Forward GGUF uses F32 dequantization and ascending FMA from +0 within each
256-element segment. Add partials in segment order from -0 and store once.
Transpose rounds the dequantized value through activation storage before its
ascending chain. CUDA KV TQ4 flattens decode to a 1-D launch and limits
attention scratch passes to 65,535 rows. KV TQ4 uses independent half-warp masks for H_64 and its
16-lane subgroup reductions. Flush the quantizer input before the sign comparison.

## Quantised matmul family: f32 weights in the chain, pinned K segments

**A documented definition change (v2).** It applies to every T2 matmul over quantised weights:
`quantized_matmul` (MLX affine; `qmatvec`, `qmatvec_mr2`, `qmatmul`), `gguf_matmul` (every GGUF format; `gguf_qmatvec`, `gguf_qmatvec_n8`,
`gguf_qmatvec_mr2`, `gguf_qmatvec_mr4`, `gguf_qmatmul`), `gather_qmatmul` (quantised MoE experts; `gather_qmatvec`, `gather_qmatmul`) and
`gather_gguf_matmul` (GGUF MoE experts; `gather_gguf_qmatvec`, `gather_gguf_qmatmul`, and the decode gate + up `gather_gguf_qmatvec_swiglu`), in every schedule (`rx_qmv_row` and narrow-`N` `rx_qmv_row_n8` single-row matrix-vector, `rx_qmv_mr` multi-row matrix-vector, and `rx_mm_tiles` prefill tiles alike). Outputs differ from earlier versions: for
bf16/f16 activations through rule 1 (MLX affine models such as the 4B, GGUF files with an F16/BF16
embedding), and for every model through rule 2 whenever K > 256. Nothing else changes: dense
`matmul`, the dense `gather_matmul`, attention, the LoRA adapter matmuls and the stand-alone
`dequantize` / `gguf_dequantize` ops (stored tensors, still rounded to their dtype) keep their
definitions.

For one output `y[i, n]` with activation row `x` (dtype T, length K) and quantised weight row `n`:

1. **Weights stay f32.** `w_k = dequant_f32(W)[n, k]`: the format's dequantisation formula evaluated in f32
   with `reference::ops`, **without** the final rounding R to the activation dtype. Affine:
   `w = fma(load(scale), q, load(bias))` (scale and bias widened exactly from their stored dtype). GGUF:
   the formula listed under "Dequantisation" before its R (`reference::gguf::dequant_f32`). For f32
   activations R was already the identity, so rule 1 alone changes no f32 bit.
2. **Segments.** `S = 256` (`reference::linalg::QSEG`; one K-quant super-block, a multiple of every
   affine group (32/64/128) and every GGUF block (32/256), so a scale group never straddles a segment).
   Segment `s` (0 ≤ s < ceil(K/S)) holds k in `[s·S, min(K, (s+1)·S))`; when S does not divide K the last
   segment is shorter, and K < S is a single segment.
3. **Segment chains.** `p_s = +0; for k in segment s, in order: p_s = fma(load(x_k), w_k, p_s)`, each
   chain from +0 (`ops::fma`: one rounding per step, DAZ/FTZ).
4. **Fold.** A **sequential left fold in ascending segment order**, never a tree:
   `acc = p_0; for s in 1..: acc = add(acc, p_s)` (`ops::add`), with **no intermediate rounding** (every
   `p_s` and `acc` is f32; rule 5 is the only rounding). The matrix-vector kernel's threadgroup partials
   are combined the same way: one lane per column adds them in segment order, round after round of
   segments. Equivalent forms (same bits for every input): starting from `acc = -0` (the identity of
   `add` for every value that is not f32-subnormal, including ±0, ±inf and NaN, and a chain result is
   never subnormal under FTZ; kernels use it), and either operand order of one `add` (IEEE addition is
   commutative), so any order of exactly 2 segments or of the first two. Orders that move a later
   segment differ on some inputs (kill matrix: docs/MUTATION.md).
5. **Store.** `y = R_T(acc)`: the only rounding to T.

So `y = R_T(fold_s chain_s(load(x_k), dequant_f32(w_k)))`, and for K ≤ 256 `y = R_T(chain_k(...))`, the old
chain with f32 weights.

- **One definition for every row count.** The bits of an output depend only on its own x row and weight
  row: never on M, the batch, the number of rows in the call, the kernel chosen (single-row matrix-vector
  for 1 row, multi-row matrix-vector `rx_qmv_mr` up to `QMV_MAX_ROWS`, tiled above; the gathered decode
  schedule up to 32 rows) or its tile shape. Hence cached decode ==
  prefill, a batched (or padded) row == the same row alone, and training (prefill-shaped) computes the
  same function as inference.
- **The unfused graph.** `y = astype(fold_s(matmul(f32(x)[.., seg s], dequant_f32(W)[:, seg s].T)), T)` with
  the f32 `add`s in segment order: every op is an existing T2 op (a dense f32 matmul over a K-slice is
  exactly `p_s`), so the fused kernels are checked against this graph bit for bit.
- **No other split inside this family.** S and the fold order of the quantised matmul above are pinned,
  there are no atomics, and the default dense matmul stays one chain per output. Opt-in
  `MatmulImpl::SplitK` (`--matmul split-k`) is a separate dense path: `try_seg_matmul` /
  `try_seg_matmul_f32` and `try_gather_seg_matmul` / `try_gather_seg_matmul_f32`
  (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`). `gguf_matmul` and `gather_gguf_matmul` treat `SplitK` like
  `Exact`.
- **Kernels** (each a schedule of the definition above):
  - matrix-vector (`rx_qmv_row` for 1 row: `qmatvec`, `gguf_qmatvec`, the gathered kernels; `rx_qmv_row_n8` for 1 row
    with `N <= 1024`: `gguf_qmatvec_n8`, packing 8 columns × 4 segments per simdgroup so narrow-`N`, deep-`K`
    projections launch 4× more threadgroups and fold up to 32 segments per round; `rx_qmv_rows`
    runs `rx_qmv_row` for two weight matrices over one staged x; `rx_qmv_mr<MR, XSTAGE>` for `MR = 2` (`XSTAGE = 256`:
    `qmatvec_mr2`, `gguf_qmatvec_mr2`) and `MR = 4` (`XSTAGE = 128`: `gguf_qmatvec_mr4`), staging `XSTAGE`-float
    windows of `MR` x rows per simdgroup in a shared 16 KiB threadgroup buffer so each packed weight word is loaded
    and dequantised once across up to `MR` rows while accumulating each row's `S = 256` segment chain and
    single-barrier left fold in exact segment order): one lane per
    (output column, segment); 32 lanes of a simdgroup take 32 columns of the same segment, the simdgroups
    of a threadgroup take consecutive segments; each lane loads, dequantises and chains its own segment;
    the partials go through threadgroup memory and one lane per column folds them in segment order
    (rounds of up to 8 segments when K > 2048);
  - tiled (`rx_mm_tiles` with segment size S, every quantised prefill path): each thread's chains restart
    at +0 at every segment boundary (every 16th k tile) and are added into a running f32 total there (the
    left fold), so one extra accumulator per output is live.
- **Autodiff.** The first VJP of `Prim::QMatmul`, `Prim::GgufMatmul`, `Prim::GatherQMatmul` and
  `Prim::GatherGgufMatmul` is the packed transpose `QMatmulT` / `GgufMatmulT` / `GatherQMatmulT` /
  `GatherGgufMatmulT` (`try_quantized_matmul_t`, `try_gguf_matmul_t`, and the gather twins in `grad.rs`
  and `moe/vjp.rs`): `dx` only, quantised weights frozen. Those `*MatmulT` prims' own VJPs dequantise,
  then dense `matmul` or `gather_matmul`.
- **Accuracy.** Rule 1 removes one rounding per weight; rule 2 shortens the error-accumulating chain from
  K to S terms plus a fold of ceil(K/S) terms. Measured against f64 on real Qwen3-VL-4B 4-bit layers
  (`examples/qmm_quality`; docs/PERFORMANCE.md, "Performance analysis", split-K round): the f32 accumulator's
  mean error fell from about 1e-3 to about 1e-7 of the outputs' RMS, and the stored bf16 outputs' from
  1.2-1.7e-3 to 0.9-1.1e-3 (the floor of rounding the exact value to bf16).
- Evidence: `rustymetal/tests/quant.rs`, `gguf_quant/`, `moe_suite/ops.rs` (GPU == CPU == the unfused graph above
  == an independent host oracle, for every format in f32/f16/bf16; decode and prefill shapes, M = 16 and 17,
  K a multiple of S, K not a multiple of S, K < S; batched and strided x), the model, LoRA and MoE tests
  (cached decode == prefill, batched == single). Mutants caught: the merge-step kill matrix
  (`tests/qmm_mutants.rs`, docs/MUTATION.md); S changed on one side, the dequantised weight rounded to T
  again, decode and prefill segmented differently.

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

- **Format (MLX-compatible):** W [N, K] is quantised along K in groups of 32/64/128 at 4 or 8 bits, packed
  little-endian into u32 words (value j of a word at bits `[j·bits, (j+1)·bits)`), giving `wq` [N, K·bits/32].
  `scales` and `biases` are [N, K/group] in the model dtype.
- **Dequantisation:** `w[n,k] = R(fma(scale, q, bias))`, a single FMA rounded to the dtype as a stored
  dequantised weight would be. `q` converts to f32 exactly.
- `quantized_matmul(x, w)` is defined by "Quantised matmul family" above: f32 weights
  `fma(scale, q, bias)` in 256-element segment chains folded in order, one rounding to x's dtype. (Before
  v2 it was `matmul(x, dequantize(w).T)`, one chain over the rounded weights.) This gives MLX *format*
  compatibility, not MLX bit compatibility. `dequantize` itself still rounds: `R(fma(scale, q, bias))`.
- `rustymetal::quantize` (host side, deterministic, uses only `ops`): bias = group min, scale = (max - min) /
  (2^bits - 1) (1 for a constant group), both rounded to the dtype; then `q = clamp(rint((w - bias) / scale))`
  using the rounded parameters. Non-finite weights, and groups whose range or rounded parameters are not
  finite in the dtype, are rejected. Round-trip error is at most half a step (`s/2`) for f32. For f16/bf16
  it is at most `s/2 + (2^bits - 1)·|range/(2^bits - 1) - s| + |min - b|` (clamping after the scale and
  bias are rounded) plus the final rounding of the result to the dtype. For 8-bit bf16 that is about one
  step, not half (measured 0.8 on uniform data).
- Evidence: `rustymetal/tests/quant.rs`, and `reference::quant` tests for the bound in each dtype. In 3 dtypes × {4, 8} bits × {32, 64, 128} groups × decode and prefill
  shapes, dequantize equals the reference oracle and fused equals unfused on both streams, plus batched
  inputs. A two-rounding dequant (`s*q + b`) is detected. Since the fused and unfused kernels share the
  dequant helper, the oracle and CPU-stream comparisons are what guard the formula.

## GGUF quantisation (`reference::gguf` ↔ `crates/kernels/src/msl/gguf*.metal`)

T2 sources under `crates/kernels/src/msl/`: `gguf.metal`, `gguf_fp4.metal`, `gguf_iq1.metal`,
`gguf_iq2.metal`, `gguf_iq2s.metal`, `gguf_iq3.metal`, `gguf_moe.metal`, `gguf_qmv.metal`.

Source of the formats: llama.cpp `ggml/src/ggml-common.h` (`block_q8_0`, `block_q4_K`, `block_q6_K`) and
`ggml/src/ggml-quants.c` (`dequantize_row_q8_0`, `dequantize_row_q4_K`, `get_scale_min_k4`,
`dequantize_row_q6_K`), read at commit `39e0748` (2026-12); Q6_K (and `ggml-metal.metal`'s `dequantize_q6_K`)
read at commit `312cf03` (2026-12). The other types (`block_q2_K`, `block_q3_K`, `block_q5_K`, `block_q4_0`,
`block_q4_1`, `block_q5_0`, `block_q5_1`, `block_iq4_nl`, `block_iq4_xs`, `kvalues_iq4nl`, and their
`dequantize_row_*`; `ggml-metal.metal`'s `dequantize_*`) were also read at `312cf03`. `llama-quantize ... F32`
dequantises through `ggml.c`'s `type_traits[t].to_float`, which is exactly these C functions for every type here.
**Our reference defines the bits**; agreement with llama.cpp is a reported bound.

- **Blocks (GGUF, little-endian, packed, no padding).** A GGUF tensor with `ne = [K, N]` (K innermost) is N
  rows of K/QK blocks each, rows back to back; in rustymetal shape order it is `[N, K]` (the last axis is the
  quantised one, K a multiple of QK).
  - **Q8_0**: QK = 32, 34 bytes: `d` (f16), then `qs[32]` (int8, two's complement). Element `i` of the block
    is `qs[i]`.
  - **Q4_K**: QK = 256, 144 bytes: `d` (f16), `dmin` (f16), `scales[12]`, `qs[128]`. Byte `qs[32c + l]`
    (c in 0..4, l in 0..32) holds element `64c + l` in its low nibble and element `64c + 32 + l` in its high
    nibble. Element `e` belongs to sub-block `j = e / 32`, whose 6-bit scale and min are
    `get_scale_min_k4(j)`: for j < 4, `sc = scales[j] & 63`, `m = scales[j+4] & 63`; for j ≥ 4,
    `sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)`, `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`.
  - **Q6_K**: QK = 256, 210 bytes: `ql[128]` (low 4 bits), `qh[64]` (high 2 bits), `scales[16]` (int8, two's
    complement), `d` (f16, last). Element `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has the
    6-bit `q = lo | (hi << 4)` with `lo = ql[64h + 32(t & 1) + l]`'s low nibble for t < 2 and high nibble for
    t ≥ 2, and `hi = (qh[32h + l] >> 2t) & 3`. Its scale is `scales[e / 16]` (16 sub-blocks of 16).
  - **Q5_K**: QK = 256, 176 bytes: `d`, `dmin` (f16), `scales[12]` (as Q4_K), `qh[32]`, `qs[128]`. Element
    `e` has the 5-bit `q = lo | (hi << 4)`: `lo` is element e's nibble in `qs` exactly as for Q4_K, and
    `hi = (qh[e mod 32] >> (e / 32)) & 1`. Sub-block `j = e / 32`, (sc, m) = `get_scale_min_k4(j)`.
  - **Q3_K**: QK = 256, 110 bytes: `hmask[32]`, `qs[64]`, `scales[12]`, `d` (f16, last). Element
    `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has `lo = (qs[32h + l] >> 2t) & 3` and the high
    bit `hb = (hmask[l] >> (4h + t)) & 1 = (hmask[e mod 32] >> (e / 32)) & 1`; its signed 3-bit value is
    `q = lo - (hb ? 0 : 4)` in [-4, 3]. Scale `i = e / 16` (16 sub-blocks of 16) is 6 bits,
    `s = low4 | (high2 << 4)` with `low4 = scales[i] & 0xF` for i < 8 and `scales[i - 8] >> 4` for i ≥ 8,
    `high2 = (scales[8 + i mod 4] >> 2(i / 4)) & 3` (what the `kmask1`/`kmask2` shuffle in
    `dequantize_row_q3_K` computes), used as `s - 32` in [-32, 31].
  - **Q2_K**: QK = 256, 84 bytes: `scales[16]`, `qs[64]`, `d`, `dmin` (f16). Element `e = 128h + 32t + l`
    has `q = (qs[32h + l] >> 2t) & 3`; scale byte `scales[e / 16]` holds the 4-bit scale (low nibble) and
    4-bit min (high nibble).
  - **Q4_0** (QK = 32, 18 bytes: `d`, `qs[16]`), **Q4_1** (20 bytes: `d`, `m` (f16), `qs[16]`), **IQ4_NL** (18
    bytes, as Q4_0): element `j < 16` is the low nibble of `qs[j]`, element `j + 16` its high nibble.
    **Q5_0** (22 bytes: `d`, `qh[4]`, `qs[16]`), **Q5_1** (24 bytes: `d`, `m`, `qh[4]`, `qs[16]`): the same
    nibbles, plus the fifth bit of element `e` = bit `e` of `qh` read as a LE u32.
  - **IQ2_XXS**: QK = 256, 66 bytes: `d` (f16), `qs[64]` (8 sub-blocks `ib32` of 32 weights, each 8 bytes = two LE u32 words `aux0`, `aux1`). Bytes `l` (`0..4`) of `aux0` are four 8-bit indices into `iq2xxs_grid[256]` (each `u64` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order); bits 28..31 of `aux1` hold the 4-bit sub-block scale `sc`, and bits `7l .. 7l+6` (`l` in `0..4`) hold the low 7 sign bits `s7` of 8 weights, parity-completed to `signs8 = s7 | ((popcount(s7) & 1) << 7)` (`ksigns_iq2xs[s7]`).
  - **IQ2_XS**: QK = 256, 74 bytes: `d` (f16), `qs[64]` (32 LE u16 words `q16`, one per 8 weights: bits `0..8` are a 9-bit index into `iq2xs_grid[512]`, bits `9..15` are 7-bit `s7` completed via `ksigns_iq2xs`), `scales[8]` (one byte per 32 weights: low nibble = 4-bit scale of the first 16 weights, high nibble = 4-bit scale of the second 16 weights). Each `u64` entry of `iq2xs_grid[512]` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order.
  - **IQ2_S**: QK = 256, 82 bytes: `d` (f16), `qs[32]` (low 8 bits of 32 10-bit indices into `iq2s_grid[1024]`, one per 8 weights), `signs[32]` (explicit 8-bit sign masks, one byte per 8 weights), `qh[8]` (one byte per 32 weights: bits `2l .. 2l+1` are bits `8..9` of group `4·ib32 + l`'s 10-bit grid index), `scales[8]` (as `IQ2_XS`, 4-bit scale per 16 weights). Each `u64` entry of `iq2s_grid[1024]` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order.
  - **IQ3_XXS**: QK = 256, 98 bytes: `d` (f16), `qs[64]` (64 8-bit grid indices into `iq3xxs_grid[256]`, one per
    4 weights), `scales_and_signs[32]` (8 LE u32 words `aux32`, one per 32-weight sub-block). Bits 28..31 of
    `aux32` hold the 4-bit sub-block scale `l_s`, and bits `7l .. 7l+6` (l in 0..4) hold the low 7 sign bits `s7`
    of 8 weights, completed to 8 bits with even total popcount (`signs8 = s7 | ((popcount(s7) & 1) << 7)`,
    llama.cpp's `ksigns_iq2xs[s7]`). Each `u32` entry of `iq3xxs_grid[256]` packs four positive magnitudes from
    `{4, 12, 20, 28, 36, 44, 52, 62}` in LE byte order.
  - **IQ3_S**: QK = 256, 110 bytes: `d` (f16), `qs[64]` (low 8 bits of 64 9-bit grid indices into
    `iq3s_grid[512]`, one per 4 weights), `qh[8]` (bit `g mod 8` of `qh[g / 8]` is bit 8 of group `g`'s index),
    `signs[32]` (bit `e mod 8` of `signs[e / 8]` is element `e`'s sign bit), `scales[4]` (4-bit scale `sc` per
    32-weight sub-block `b`: low nibble for even `b`, high nibble for odd `b`). Each `u32` entry of
    `iq3s_grid[512]` packs four positive magnitudes from `{1, 3, 5, 7, 9, 11, 13, 15}` in LE byte order.
  - **IQ4_XS**: QK = 256, 136 bytes: `d` (f16), `scales_h` (LE u16), `scales_l[4]`, `qs[128]`. Element
    `e = 32b + 16u + j` (b in 0..8, u in 0..2, j in 0..16) is nibble u (low, then high) of `qs[16b + j]`; the
    6-bit scale of sub-block b is `ls = ((scales_l[b / 2] >> 4(b mod 2)) & 0xF) | (((scales_h >> 2b) & 3) << 4)`.
    IQ4_NL and IQ4_XS map a nibble n through `kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22,
    -10, 1, 13, 25, 38, 53, 69, 89, 113}`.
  - **MXFP4** (ggml_type 39, OCP MX): QK = 32, 17 bytes: `e` (E8M0), `qs[16]` (E2M1 nibbles, Q4_0 order).
    Planes: 4-bit `qs` [N, K/8] (MLX order), meta 16-bit holding `e`. A nibble n maps through `kvalues_mxfp4[16] = {0, 1, 2, 3, 4,
    6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` (E2M1 doubled; -0 reads +0) and the scale is
    `GGML_E8M0_TO_FP32_HALF(e)` = 2^(e - 128) (f32 bits `(e - 1) << 23`, subnormal `0x00200000 << e` for e < 2;
    e = 0xff is 2^127, not NaN).
  - **NVFP4** (ggml_type 40, NVIDIA FP4): QK = 64, 36 bytes: `d[4]` (UE4M3, one per 16 weights), `qs[32]` (E2M1
    nibbles; in each 16-weight group element j < 8 is the low nibble of byte j, element j + 8 its high nibble).
    Planes (PER 8): `qs` U32 [N, K/8] nibbles in element order; compact `meta` U32 [N, 1 + K/64] where word `0`
    of each row holds `row_scale_2.to_bits()` (`f32`, initialized to `1.0f32` at repack and multiplied in place
    by `apply_nvfp4_scales` from the required F32 `<name>.scale` tensor — scalar, one per row, or one per expert)
    and words `1 .. 1 + K/64` hold the 4 raw `u8` `UE4M3` block scales packed little-endian (`d0 | d1<<8 | d2<<16 | d3<<24`)
    per 64-weight block (`4.508 bpw` at `K = 4096`). `ue4m3_to_f32(x)` decodes the unsigned E4M3 value halved
    (`x == 0 || x == 0x7f -> 0.0`, `exp = (x >> 3) & 0xf`, `man = x & 7`; `exp == 0 -> man * 2^-10`, else
    `((exp + 119) << 23) | (man << 20)`, so `0x80 -> 0.0` and `0xff -> 240.0`, 0-ULP identical across `reference`, T2,
    and T1 Metal). The activation scale `<name>.input_scale` cancels (no activation quantisation) and is not read.
    A nibble maps through `kvalues_mxfp4` as for MXFP4.
  - **Q1_0** (41, 18 B / 128: f16 `d`, `qs[16]`, element j = bit j mod 8 of byte j / 8), **Q2_0** (42, 18 B / 64:
    `d`, `qs[16]`, element j = bits 2(j mod 4) of byte j / 4), **PTQ1_0** (143, 28 B / 128: `qs[24]`, `qh[2]`, `d`;
    base-3 digits `((b * 3^n mod 256) * 3) >> 8`, five per `qs` byte in a 16-byte stage then an 8-byte stage
    (element `16n + m` of byte m, then `80 + 8n + m`), four per `qh` byte (element `120 + 2n + h`)).
    Q2_0 and PTQ1_0 use the TQ2_0 planes (PER 16 two-bit codes `c`, 16-bit `d` per block).
    Q1_0 uses one verbatim raw 16-bit plane: nine little-endian words per block, with `d` first
    and one sign word per 16 weights. Its two kernel bindings refer to the same array.
  - **IQ1_S** (19, 50 B: `d`, `qs[32]`, `qh[8]` u16), **IQ1_M** (29, 56 B: `qs[32]`, `qh[16]`, `scales[8]`, f16 `d`
    in the top nibbles of the four scale u16s), **TQ1_0** (34, 54 B: `qs[48]` five base-3 digits per byte,
    `qh[4]` four, `d`), **TQ2_0** (35, 66 B: `qs[64]` 2-bit in Q2_K order, `d`). Planes (PER 16, 16-bit `d`
    per 256): TQ codes `c` (TQ1_0's digits `((b * 3^n mod 256) * 3) >> 8` decoded exactly at repack); IQ1
    words `idx0 | idx1 << 11 | s << 22 | neg0 << 25 | neg1 << 26` per 16 weights (`iq1s_grid` as 2-bit codes).
- **Dequantisation (the spec), in f32 with `reference::ops`, then one store R in the output dtype:**
  - Q8_0: `w = R(mul(f16→f32(d), i8→f32(q)))`.
  - Q4_K: `d1 = mul(f16→f32(d), u→f32(sc))`, `m1 = mul(f16→f32(dmin), u→f32(m))`,
    `w = R(sub(mul(d1, u→f32(q)), m1))`.
  - Q6_K: `w = R(mul(mul(f16→f32(d), i8→f32(sc)), i→f32(q - 32)))` (`q - 32` in integers, in [-32, 31]),
    the C evaluation order of llama.cpp's `d * sc[is] * q1`.
  - Q5_K: as Q4_K with the 5-bit q: `d1 = mul(d, sc)`, `m1 = mul(dmin, m)`, `w = R(sub(mul(d1, u→f32(q)), m1))`
    (llama.cpp: `d1 * ((ql & 0xF) + (qh & u1 ? 16 : 0)) - m1`).
  - Q3_K: `dl = mul(f16→f32(d), i→f32(s - 32))`, `w = R(mul(dl, i→f32(q)))`, q in [-4, 3] as above
    (llama.cpp: `dl = d_all * (scales[is] - 32)`, `dl * ((q >> shift) & 3) - (hm & m ? 0 : 4))`).
  - Q2_K: `dl = mul(d, u→f32(sc & 0xF))`, `ml = mul(dmin, u→f32(sc >> 4))`, `w = R(sub(mul(dl, u→f32(q)), ml))`.
  - Q4_0: `w = R(mul(i→f32(q - 8), d))`; Q5_0: `w = R(mul(i→f32(q - 16), d))` (llama.cpp: `x0*d`).
  - Q4_1, Q5_1: `w = R(add(mul(u→f32(q), d), m))` (llama.cpp: `x0*d + m`; an add, and `m` is the f16 min itself).
  - IQ2_XXS, IQ2_XS, IQ2_S: `db = mul(mul(d, add(0.5, u→f32(sc))), 0.25)` (`sc` per 32 weights in `IQ2_XXS`, per 16 weights in `IQ2_XS` / `IQ2_S`),
    `w = R(mul(mul(db, u→f32(grid_byte)), neg ? -1.0 : 1.0))` (llama.cpp: `db = d * (0.5f + sc) * 0.25f`,
    `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ3_XXS: `db = mul(mul(d, add(0.5, u→f32(aux32 >> 28))), 0.5)`,
    `w = R(mul(mul(db, u→f32(grid8)), neg ? -1.0 : 1.0))` (llama.cpp: `db = d * (0.5f + (aux32 >> 28)) * 0.5f`,
    `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ3_S: `db = mul(d, u→f32(1 + 2 * sc))`, `w = R(mul(mul(db, u→f32(grid9)), neg ? -1.0 : 1.0))`
    (llama.cpp: `db = d * (1 + 2 * sc)`, `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ4_NL: `w = R(mul(d, i→f32(kvalues_iq4nl[n])))`. IQ4_XS: `dl = mul(d, i→f32(ls - 32))`,
    `w = R(mul(dl, i→f32(kvalues_iq4nl[n])))` (llama.cpp: `dl * kvalues_iq4nl[qs[j] & 0xf]`).
  - NVFP4: `w = R(mul(i→f32(kvalues_mxfp4[n]), scale))` where `scale = mul(ue4m3_to_f32(d), row_scale_2)`
    is computed in f32 from the row's word-0 `row_scale_2` and the block's packed `u8` byte `d` (`0-ULP` identical
    to the prior expanded `meta` layout). Both f32 products can round with a tensor scale
    (llama.cpp applies its tensor scale to the matmul result).
  - Q1_0: `w = R(mul(bit ? 1.0 : -1.0, f16→f32(d)))`, the same f32 multiplication as the earlier
    expanded codes. Exact dequantisation pins the bits against the planar layout and the reference,
    including signed zeros, subnormal scales, infinities and NaNs. Q2_0 and PTQ1_0 dequantise as TQ2_0.
  - TQ1_0, TQ2_0: `w = R(mul(i→f32(c - 1), d))`. IQ1_S, IQ1_M: `w = R(mul(mul(d, u→f32(2s + 1)), add(g, ±0.125)))`
    (llama.cpp: `dl * (grid[j] + delta)`); all exact. Pinned to ggml 1.3.0's `dequantize_row_*` (FNV of the bits, also for NVFP4, Q1_0, Q2_0 and PTQ1_0).
  - MXFP4: `w = R(mul(2^(e - 128), i→f32(kvalues_mxfp4[n])))` (llama.cpp: `x0*d`). The product is exact
    except at the f32 limits: e < 2 is a subnormal scale read as zero (DAZ), e ≥ 252 can overflow to ±inf.
  - Every conversion is exact. **Every product is exact** in f32: d has ≤ 11 significant bits (subnormal f16
    widens to a normal f32 ≥ 2^-24), sc and m ≤ 6, q ≤ 8 (Q8_0) or 4 (Q4_K), so no product needs more than
    21 bits and none is tiny. Hence the only f32 rounding is Q4_K's `sub` (correctly rounded; its operands
    are multiples of 2^-24, so the result is never subnormal and FTZ never fires), and Q8_0 is exact in f32.
    It follows that fusing `d1*q - m1` into an fma, or associating `d*sc*q` differently, gives the same bits;
    those are equivalent forms, not mutants. Non-finite d or dmin propagate by IEEE rules (inf·0 = NaN,
    inf - inf = NaN; NaN stored canonical).
  - **Q6_K is exact in f32**: d ≤ 11 significant bits, the int8 scale ≤ 7 (|sc| ≤ 127, or 128 = one bit),
    `q - 32` ≤ 5 (|q - 32| ≤ 31, or 32 = one bit), so `d·sc` needs ≤ 18 bits and `d·sc·(q-32)` ≤ 23 < 24;
    every nonzero product is ≥ 2^-24 in magnitude (never tiny, FTZ never fires) and < 2^28 (no overflow).
    R is the only rounding. The other association `mul(d, mul(sc, q-32))` is therefore an equivalent form,
    including for non-finite d: inf times a zero `sc` or `q - 32` is NaN in either order, and the sign of a
    product of three factors does not depend on their grouping.
  - **Exactness of the other types** (same argument: count significant bits; d, dmin, m from f16 have ≤ 11
    and are multiples of 2^-24, so no nonzero product is below 2^-24 and FTZ never fires; none overflows f32):
    - Q5_K: `d·sc` ≤ 17 bits, `·q` (q ≤ 31) ≤ 22: exact; `dmin·m` exact. `sub` is the only f32 rounding
      (operands multiples of 2^-24, so never subnormal), as for Q4_K. `fma(d1, q, -m1)` is an equivalent form.
    - Q2_K: `d·sc` ≤ 15 bits, `·q` (q ≤ 3) ≤ 17: exact; `sub` the only rounding.
    - Q3_K: `s - 32` ≤ 5 bits (|·| ≤ 31, or 32 = one bit), q ≤ 2 bits (|q| ≤ 3, or 4 = one bit): ≤ 18 bits,
      **exact in f32**; R the only rounding. `mul(d, mul(s - 32, q))` is equivalent (also for non-finite d, as
      for Q6_K).
    - Q4_0, Q5_0: `q - 8` ≤ 3 bits, `q - 16` ≤ 4: **exact in f32**; R the only rounding.
    - Q4_1, Q5_1: `q·d` ≤ 15 / 16 bits, exact; the `add` is the only f32 rounding (operands multiples of 2^-24:
      never subnormal). A contracted `fma(q, d, m)` (clang contracts `x0*d + m` on arm64 by default) is
      therefore an equivalent form; `sub(mul(q, d), -m)` is identical too. Not equivalent: rounding `q·d`
      to f16 first, or adding `m` before scaling.
    - IQ2_XXS, IQ2_XS, IQ2_S: `0.5 + sc` = `(1 + 2·sc) · 0.5` ≤ 5 bits (`> 0`), `* 0.25` shifts exponent by `-2`, grid magnitudes `g` ∈ `{8, 25, 43}` (≤ 6 bits, `> 0`), so `db·g` needs ≤ 11 + 5 + 6 = 22 ≤ 24 significant bits, **exact in f32**; minimum nonzero `|db| ≥ 2^-27` and `|w| ≥ 2^-24` (both normal in f32, FTZ never fires), and `inf · 0` never occurs even for `d = ±inf`; R is the only rounding.
    - IQ3_XXS, IQ3_S: `0.5 + (aux32 >> 28)` = `(1 + 2·l_s) · 0.5` ≤ 5 bits (`> 0`), `1 + 2·sc` ≤ 5 bits (`> 0`),
      grid magnitudes `g` ∈ `{4..62}` (≤ 6 bits, `> 0`) or `{1..15}` (≤ 4 bits, `> 0`), so `db·g` needs ≤ 20 / 19
      significant bits, **exact in f32**; every nonzero value has `|w| ≥ 2^-24` (never subnormal), and because all
      scale multipliers and grid magnitudes are strictly positive, `inf · 0` never occurs even for `d = ±inf`; R is
      the only rounding.
    - IQ4_NL: table values ≤ 7 bits: ≤ 18, exact. IQ4_XS: 11 + 5 + 7 = 23 bits ≤ 24: **exact in f32**, R the
      only rounding; the other association is equivalent.
  - The output dtype R is chosen by the caller (f32, f16, bf16). For `gguf_matmul` it is x's dtype.
- **Matmul.** `gguf_matmul(x, W)` is defined by "Quantised matmul family" above: the f32 values of the
  formulas here (no R) in 256-element segment chains folded in order, then one store in x's dtype. The
  decode matrix-vector kernels (`rows <= QMV_MAX_ROWS`) and the tiled prefill kernel are schedules of the same definition. (Before
  v2 it was `matmul(x, dequantize(W, x.dtype).T)`.)
- **Storage.** Eligible verbatim weights can view the file's bytes directly. When the loader
  builds owned aligned planes, it moves bits only. Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0 and Q1_0 are
  **interleaved** (one array per row, bound as both `qs` and `meta`). Q8_0 uses its verbatim 34-byte
  layout (17 LE `u16` words per 32-weight block, with the `d` f16 at word 0 and 32 signed `i8` quants
  in words 1 through 16). The `Dtype::F16` array carries raw bits read via `ushort` / `packed_ushort2/4`
  with `PER = 4`, preserving T2 dequant and matmul results bit for bit. For Q4_K and Q5_K (`Dtype::U32`),
  each 256-element super-block holds the file's bytes **verbatim** as LE `u32` words (Q4_K: 4 + 32 = 36 words = 144 bytes,
  `d | dmin << 16`, `scales` as three LE words, and the 128 quant bytes in the file's own nibble order; Q5_K:
  4 + 8 + 32 = 44 words = 176 bytes, those 4 header words, 8 verbatim `qh` words where bit `j = kb/32` of byte
  `kb mod 32` is the fifth bit, and 32 quant words in Q4_K nibble order; `PER = 4` in both T2 and T1); for Q6_K, **verbatim** 210 bytes (105 LE `u16`s per 256-element super-block:
  `ql[128]`, `qh[64]`, `scales[16]`, `d` f16; 6.5625 bpw, matching the file exactly) carried in a `Dtype::F16` 16-bit
  raw bit-carrier (never passed to float arithmetic; kernels read 2-byte-aligned `packed_ushort2/4` with `PER = 4`,
  preserving every T2 dequant/matmul bit 0-ULP); for Q1_0, **verbatim** 18 bytes (9 LE `u16`s per 128-weight block:
  `d` f16 at word 0 followed by 8 sign words; 1.125 bpw, matching the file exactly) in the same `Dtype::F16` raw
  16-bit bit-carrier (read via `ushort` / `packed_ushort2/4` with `PER = 16`, preserving every T2 dequant/matmul bit
  0-ULP); for Q4_0, **verbatim** 18 bytes (9 LE `u16` elements per 32-weight block).
  The first word stores the F16 scale and the following 16 bytes store the codes for the first
  half in their low nibbles and the second half in their high nibbles. Exact Metal reads four
  codes from each packed word with the original ascending FMA order. See
  [Quantised weight row layout](../QUANT_LAYOUT.md) for the consumers and measurements.
  Q2_K stores each 256-weight block as 21 LE U32 words (84 bytes): four scale/min
  words, 16 quant words and the trailing `d | dmin << 16`. Its block stride is 4-byte aligned.
  Q3_K stores the 110 file bytes as 55 LE U16 elements in the raw F16 carrier:
  `hmask[32]`, `qs[64]`, `scales[12]` and `d`. Its block stride is 2-byte aligned.
  Both have `PER = 4` in Metal and retain 0-ULP Exact parity with the former planar layout.
  Q2_K reads scalar or packed U32s and reconstructs each weight before the dot.
  Q3_K reads scalar or packed U16s and forms the signed code before multiplying by
  the scaled `d`. Only binding offsets must be 4-byte aligned for the raw U16 carrier.
  The other types keep the same idea: a `qs` plane of low bits in MLX order (4-bit: element k in nibble k mod 8
  of word k/8, `per_word` 8; 2-bit: element k at bits 2(k mod 16) of word k/16, `per_word` 16) and one meta
  plane; single high bits are stored as element k at bit k mod 32 of a u32 word. Per block (32 weights) or
  super-block (256): IQ4_NL: meta F16 `d` (18 bytes, as GGUF). Q4_1: one word `d | m << 16` (20).
  Q5_0: `d` (zero-extended), then `qh` (24 bytes against GGUF's 22: 6.0 against 5.5 bpw). Q5_1: `d | m << 16`,
  `qh` (24). IQ2_XXS: `qs` as 16 words (`PER` 16,
  each packing two 8-bit grid indices in bits `0..15` and two 7-bit `s7` sign groups in bits `16..29`); meta `d`
  (zero-extended) and one LE word packing the eight 4-bit scales (72 against 66: 2.25 against 2.0625 bpw). IQ2_XS:
  `qs` as 16 verbatim LE words (`PER` 16, two `q16` groups per word); meta `d` (zero-extended) and 2 LE `scales`
  words (76 against 74: 2.375 against 2.3125 bpw). IQ2_S: `qs` as 16 words (`PER` 16, two `low8` index bytes in
  bits `0..15` and two `signs` bytes in bits `16..31`); meta `d` (zero-extended), 2 LE `qh` words, and 2 LE `scales`
  words (84 against 82: 2.625 against 2.5625 bpw). IQ3_XXS: `qs` as 16 LE words (`PER` 16,
  4 grid bytes per word); meta `d` (zero-extended) and 8 `aux32` words (100 against 98: 3.125 against 3.0625 bpw).
  IQ3_S: `qs` as 16 LE words (`PER` 16); meta `d` (zero-extended), `scales` as one LE word, 2 `qh` words, 8 `signs`
  words (112 against 110: 3.5 against 3.4375 bpw). IQ4_XS: `d | scales_h << 16`,
  `scales_l` as one LE word (136). Every quant word lies in one scale group, so each kernel loads one word and
  its group's parameters.
- **Agreement with llama.cpp (a bound, not a promise).** In f32, `dequantize_row_q8_0/q4_K/q6_K` round
  exactly as above (the products are exact, so its compiler's contraction choice cannot matter; its f16
  conversion is exact): bit-identical dequantised weights. Measured: 0 of 31,457,280 Q8_0 weights
  (Qwen3-Embedding-0.6B Q8_0, 14 tensors), 0 of 23,068,672 Q4_K weights and 0 of 163,697,664 Q6_K weights
  (its `llama-quantize` Q4_K_M copy; 10 and 5 tensors, `token_embd` included) differ from the F32 file that
  `llama-quantize ... F32` (Homebrew llama.cpp 1.1.1) writes. The other types, over every tensor of
  `llama-quantize --allow-requantize` copies of the same model (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K,
  Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS; counts summed over the files): 0 of 1,022,361,600 Q5_K,
  704,643,072 Q3_K, 264,241,152 Q2_K, 440,401,920 each of Q4_0, Q4_1, Q5_0 and Q5_1, and 430,964,736
  each of IQ4_NL and IQ4_XS weights differ (and 0 of the Q4_K and Q6_K tensors those files also hold).
  llama.cpp's Metal
  dequantisers differ: Q4_K's high-nibble path computes `d / 16` in half precision (inexact for small or
  subnormal d) and its f16 paths round to half. Its Q6_K Metal dequantiser computes `d·sc·q - d·sc·32`
  (q unsigned): for finite d every term and the difference are exact, so its f32 values equal ours, but an
  infinite d gives inf - inf = NaN where ours gives ±inf. Its matmuls (`vec_dot_*` with int8-quantised activations on
  the CPU; on Metal, half-precision operands (activations and dequantised weights rounded to f16)
  with reassociated simdgroup sums, see docs/EVAL.md) are different computations, so logits agree only to a
  tolerance. llama.cpp's Metal dequantisers for the other types (`312cf03`), against our f32 values: Q4_0 and
  Q5_0 compute `d·q + md` with `md = -8·d` (`-16·d`) in **half** precision, which overflows to ±inf for
  |d| ≥ 8188 (Q4_0) or 4094 (Q5_0) where ours is finite, and Q4_0/Q4_1 scale the high nibble by `d / 16`
  in half, inexact for small or subnormal d (the Q4_K issue); otherwise equal. Q3_K computes
  `dl·q - (hb ? 0 : 4·dl)` and Q2_K folds a half power-of-two `coef` into `dl`: exact for finite d (equal
  values), but an infinite d gives NaN where ours gives ±inf. Q5_K (`d / 16` in f32, exact), Q5_1, IQ4_NL
  and IQ4_XS compute our values. Every f16 path then rounds to half. Measured on that Q4_K_M file: greedy 20-token continuations equal `llama-simple`'s for 2 of 3
  prompts; the third differs at its first token, a near-tie (our top two logits differ by 0.006 of 27.4),
  and there `llama-simple` on the F32 copy (the same weights, no half-precision rounding of the
  quantised path) gives our tokens.
  The other types' files (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS),
  same model, 4 prompts each (3 raw ChatML, 1 plain; `generate --raw --add-special`): 43 of 44 greedy
  20-token continuations equal `llama-simple`'s byte for byte; the other (Q2_K, first prompt) diverges at
  its 8th token, and there `llama-simple` on that file's F32 copy gives exactly our continuation.
- Evidence: `rustymetal/tests/gguf_quant/`. GPU == CPU bits for dequantize, the matvec and the tiled matmul, in f32,
  f16 and bf16, on random blocks and adversarial ones (subnormal, ±0, ±inf and NaN `d`/`dmin`; q = -128 and
  127; 6-bit scale/min extremes 0 and 63 in every sub-block slot; Q6_K scales -128, 127, 0, -1 and q = 0,
  63); the reference against an independent
  decoder of the raw bytes written in the test and against hand-worked blocks; `gguf_matmul` == the unfused
  graph; the x-gradient. Real tensors (ignored tests, `RUSTYMETAL_GGUF`, `RUSTYMETAL_GGUF_Q4K`, and optionally
  `RUSTYMETAL_GGUF_F32`/`RUSTYMETAL_GGUF_Q4K_F32` for the llama.cpp comparison): finite dequant, matvec and tiled matmul ==
  the unfused segmented graph bit for bit. Mutants caught: Q8_0 product rounded to f16 (kernel; and reference), q read
  unsigned; Q4_K `d·sc` rounded to half (kernel), min high bits from the wrong byte, `d·(sc·q - m1/d)`
  (reference); the matvec chain or a tiled K walk reordered. The equivalent form `fma(d1, q, -m1)` passes,
  as the exact products predict. Q6_K mutants caught: `d·sc` rounded to half and the scale read unsigned
  (kernel); llama.cpp Metal's `d·sc·q - d·sc·32` (kernel and reference; only infinite d tells it apart);
  the `qh` pairs of t and t^1 swapped and the `ql` nibble/offset roles swapped (reference repack, caught by
  the independent decoder). The other association `d·(sc·(q-32))` passes, as predicted. `tests/gguf/`:
  a D = 256 model mixing Q6_K, Q4_K and Q8_0 like a Q4_K_M file equals its dequantised dense twin.
- Evidence for the other types (same tests, every `GgufFormat`): GPU == CPU == the independent decoder (a
  literal transcription of each `dequantize_row_*` loop, f64) for dequantize, the matvec and the tiled
  matmul in f32, f16 and bf16, on random blocks and adversarial ones (every quant, scale and high-bit byte
  0x00 or 0xff, or a mix of 0x00/0xff/0x0f/0xf0, with the special `d`/`dmin`/`m` values above); a
  hand-worked block per type (Q4_1's with an add that rounds); the x-gradient; `tests/gguf/`: a D = 256
  Qwen3 and Llama model using all 12 types equals its dequantised dense twin on both streams; the
  ignored `real_mixed_files` (`RUSTYMETAL_GGUF_MIX`, quantised=F32 file pairs) for the counts above. Mutants
  caught (20; each by the decoder test, most also by the matmul and gradient tests): Q5_K high-bit word
  shift (kernel), fifth bit weighted 8 (reference), high bit of sub-block j^1 (repack); Q3_K hmask sign
  swapped and `s - 31` (kernel), `high2` shift by 2(i mod 4) (reference); Q2_K scale/min nibbles swapped
  (kernel), `dl·q + ml` (reference); Q4_0 `q - 7` (kernel), nibble halves swapped (repack); Q4_1 `q·d`
  rounded to half (kernel), `q·d - m` (reference); Q5_0 fifth-bit byte (kernel), `q - 15` (reference);
  Q5_1 `q·d - m` (kernel), `(q + m)·d` (reference); IQ4_NL table entry -128 (kernel), `kvalues[15 - q]`
  (reference); IQ4_XS `scales_h` shift (kernel), `ls - 31` (reference). Equivalent forms pass, as the
  exact products predict: Q3_K `d·((s-32)·q)`, Q2_K `fma(dl, q, -ml)`, Q4_1 `fma(q, d, m)`.

### T1 GGUF tile staging

Dense and MoE T1 tiled GGUF matmuls stage 16 weight elements per thread in the threadgroup
`half` tile. The steps below apply to the `BK = 64` and `BK = 32` paths.
[Tile implementation](../../crates/kernels/src/msl/fast/gguf_deq_tile_t1.metal)

| Format | Staging |
|---|---|
| Q2_K | Read quant words with 4-byte-aligned packed loads. Compute `fma(float4(q), d1, -m1)` before narrowing once to half. QMV also reconstructs each weight before multiplying by the activation. |
| Q3_K | Read quant and high-mask bytes with 2-byte-aligned packed U16 loads. Recover signed codes `q_s = lo - (hb ? 0 : 4)` and evaluate `float4(q_s) * (d * (s - 32))` before narrowing once to half. Keeping the scaled `d` in f32 preserves zero weights when its magnitude exceeds the half range. |
| Q5_K | Cache the 16-byte header once per 256 weights (44-word verbatim stride). Load `qh` and `qs` via `packed_uint4`, reassemble 5-bit quants with `((q >> sh) & 0x0f0f0f0fu) \| (((qh >> j) & 0x01010101u) << 4u)`, compute `d1 = f32(d) * sc` and `m1 = f32(dmin) * m`, then narrow `fma(f32(q), d1, -m1)` to half once. For finite header scales, both scale products are exact in f32. |
| Q8_0 | Load the 34-byte (17-`ushort`) verbatim block's `d` (`bp[0]`) and 16 signed byte quants via two `packed_ushort4` reads (`bp + 1` or `bp + 9`), convert signed bytes to half and multiply by `half(d)` (unified `BK = 64` / `32` tile). |
| Q4_0 | Read the scale and the 16-byte payload with two packed ushort loads. Select low or high nibbles for this segment, subtract 8 in half and multiply by the half scale. Both tile widths zero-fill segments beyond K. |
| MXFP4 | Read twice E2M1 from the 16-entry `T1_MXFP4` lookup table. Multiply in f32 by `+0.0f` for exponent byte `e < 2` or by `2^(e - 128)` for `e >= 2`, then narrow once to half. Codes `0x0` and `0x8` stage as `0x0000` for every exponent. For `e < 2`, positive entries also stage as `0x0000` and negative entries as `0x8000`. The 32-wide tile caches the second exponent when there are two blocks. |
| NVFP4 | Use the same nibble decoder. Reload the row's word-0 `f32` `row_scale_2` when `k0 % 256 == 0`. The 32-wide tile caches each 4-byte scale word across both halves of its 64-weight block. Decode the selected byte with `t1_ue4m3_to_f32_half`, multiply by `row_scale_2` in f32, multiply the decoded nibble value by that result in f32, then narrow once to half. |

### T1 dense Q5_K decode

The specialized Fast Metal kernels handle `M = 1` and `K % 256 == 0`. Activation
rows must have unit column stride and start at offsets divisible by four elements.
For multiple batches, the batch stride must also be divisible by four elements.
`q5k_schedule` selects two output rows per simdgroup and two simdgroups per threadgroup.
[Dispatch](../../crates/rustymetal/src/eval/fast_quant.rs)

Eight lanes share each super-block. Lane `l` starts at block `l >> 3` and advances
by four blocks per iteration. Within that block it takes half `l & 1` of the
quant bytes for chunk `(l & 7) >> 1`, yielding 16 low-nibble and 16 high-nibble weights.
`t1_gguf_q5k_qmv` and `t1_gguf_q5k_qmv_add` load the header, `qh`, and `qs`
as three aligned `uint4` vectors per output row. `t1_gguf_q5k_act` loads each header
as `uint4` and streams `qh` and `qs` in two-word `uint2` groups, sharing activation
loads across gate and up projections.

Each decoded weight is `fma(f32(q), f32(d) * sc, -(f32(dmin) * m))` before the
f32 dot product. The kernels reduce lane sums with `simd_sum`. This reduction
reassociates the Exact tier's 256-element chains.
[Dense kernels](../../crates/kernels/src/msl/fast/gguf_q5k_t1.metal) ·
[MoE decode](moe.md#fast-gguf-decode-for-q5_k-and-q8_0)

### Two-level NVFP4 GGUF encoding

`rustymetal quantize` writes a positive F32 companion scale `S` per matrix (one for a
2-D tensor, one per expert for a 3-D tensor). The maximum absolute finite input in that
slice determines `S = max(ieee::div(amax, 2688), 2^-126)`. An all-zero slice uses
`S = 1`. The floor keeps the stored companion scale normal.

Each 16-weight sub-block encodes `ieee::div(amax_sub, ieee::mul(6, S))` in unsigned
E4M3FN, round to nearest ties to even and saturated to code `0x7e`. The effective
scale is `ieee::mul(ue4m3_to_f32(code), S)`, where the decoder returns half the
E4M3FN value. Each E2M1 nibble takes the first code minimizing absolute IEEE
binary32 error against the source value. Positive and negative zero encode
identically. This is a separate encoder from the pinned single-level GGUF quantizer.

### TQ1_0 and TQ2_0 GGUF encoding

`reference::gguf_quant::{quantize_tq1_0, quantize_tq2_0}` encode rows of `K` finite `f32`
values (`K % 256 == 0`) on the host with plain IEEE-754 binary32 (`reference::ops::ieee`,
subnormals kept), validating optional importance weights via `prepare_weights` (length,
finiteness, non-negativity; values ignored as in `ggml 1.3.0`) before `prepare`.

For each 256-weight block `b`:
1. `amax = fold(0.0, |m, v| if |v| > m { |v| } else { m })` in element order.
2. `id = if amax != 0.0 { ieee::div(1.0, amax) } else { 0.0 }` (unrounded `f32` `amax`
   drives the trits, not `f16(amax)`).
3. Each element maps to a ternary code `trit in {0, 1, 2}` (`-1, 0, +1`):
   `scaled = if id.is_finite() { ieee::mul(v, id) } else { ieee::div(v, amax) }`,
   `trit = (ieee::round(scaled) as i32 + 1) as u32` (round half away from zero). The
   `id.is_finite()` branch matches `ggml 1.3.0` byte-for-byte for all `amax == 0.0` and
   `amax >= 2^-128 + 2^-149` (`0x0020_0001`), while avoiding `+Inf` overflow UB on tiny
   subnormals `0 < amax <= 2^-128` (`0x0020_0000`, where `d` encodes as `0x0000`).
4. Block scale `d = f32_to_f16(amax)` via `scale16` (`amax <= 65519` -> `0x7bff`;
   `amax >= 65520` fails closed with an f16 overflow error).
5. `TQ1_0` (`54 B/256`: `qs[48]`, `qh[4]`, `d[2]`) packs base-3 digits with
   `ceil243(q) = (q * 256).div_ceil(243) as u8`: 5 trits/byte across `blk[m + 32*n]`
   (`qs[0..32]`), 5 trits/byte across `blk[160 + m + 16*n]` (`qs[32..48]`), and 4 trits/byte
   across `blk[240 + h + 4*n]` as `ceil243(q * 3)` (`qh[0..4]`). `TQ2_0` (`66 B/256`:
   `qs[64]`, `d[2]`) packs 2-bit codes `qs[32*h + m] = sum_{t=0..4} ((trit(blk[128*h + 32*t + m]) & 3) << (2*t))`
   and never emits code `3`.

Zero blocks (`+0.0` and `-0.0` identical) encode as `[0x80; 48] + [0x7f; 4] + [0x00, 0x00]`
for `TQ1_0` and `[0x55; 64] + [0x00, 0x00]` for `TQ2_0`. Because both encoders compute
identical trits and scales, `repack(TQ1_0, quantize_tq1_0(x))` and
`repack(TQ2_0, quantize_tq2_0(x))` produce bit-identical planes (`qs`, `meta`, `dequant_f32`,
and `ExecMode::Exact` GPU/CPU matmul/forward) for every valid finite input `x`.

### Dedicated Q8_0 and NVFP4 Fast matvecs

The dedicated `qmv` and `qmv_add` paths serve `M == 1`, and the dedicated fused `act` path
serves 1–4 activation rows. Dispatch requires `K % 32 == 0` for Q8_0 or `K % 64 == 0` for
NVFP4, unit activation column stride, and a four-element-aligned activation offset and batch
stride (batch stride is only checked for multiple batches). An eligible QMV schedule with
incompatible alignment uses the generic QMV kernel. The dedicated kernels reuse 16-weight
`float4 x[4]` chunks across `NR` rows (`2 * NR` for gate/up in `act`) without threadgroup SRAM.
Both formats use `(NR, NSG) = (2, 4)` for `act`. For `qmv` and `qmv_add`, both use
`(3, 4)` at `N >= 65536` and `(2, 2)` below that, except Q8_0 uses `(4, 2)` at
`4096 <= N < 65536`.
[Dispatch](../../crates/rustymetal/src/eval/fast_quant.rs)

In safe math, Q8_0 multiplies the widened signed byte by the f16 block scale widened to f32 before
the activation dot. NVFP4 decodes each E2M1 pair into a `half2` whose values are the signed
`kvalues_mxfp4` integers scaled by 2^-15. The FP16 bit shift for UE4M3 followed by widening and
multiplication by 128 matches the reference scale decoder for all 256 bytes.

For each 16-weight dot, NVFP4 applies `sc = ftz(ue4m3(d) * row_scale_2)` and multiplies the dot
by `(sc * 32768.0f)` in safe math. FTZ converts exponent-zero scales to signed zero before the
compensating multiplication, and the final multiply preserves IEEE `0.0 * NaN`. The magnitude
of the scaled dot is bounded by `(192 / 32768) * max(abs(x))`, so accumulation before the scale
is applied cannot overflow for finite activations. The factoring window is `abs(sc) < 2^112`
and each nonzero activation has `abs(x) >= 2^-111`. Within that window the compensating scale
stays finite, and each nonzero product with a scaled nibble is at least f32 minimum normal.
Outside this window the extra scale can overflow or intermediate activation products can flush
to zero. Cancellation and summation order still affect rounding.

The directed F32 regressions cover NVFP4 scale underflow and overflow witnesses for both
formats across `qmv`, `qmv_add`, and `act`. Fast to Exact tolerances for F32, F16, and BF16
are respectively `5e-4 / 3e-3 / 2e-2` for NVFP4 `qmv` and `5e-4 / 6e-3 / 3e-2` for `act`.
[Q8_0 shader](../../crates/kernels/src/msl/fast/gguf_q80_t1.metal) · [NVFP4 shader](../../crates/kernels/src/msl/fast/gguf_nvfp4_t1.metal) · [Regression tests](../../crates/rustymetal/tests/nvfp4_u8meta_and_q8_il.rs)

### Factored half2 E2M1 Fast QMV for dense MXFP4 and MoE FP4

Dense `MXFP4` QMV (`m1`, `m1_add`, `m4`, `m7`, `act` in `gguf_qmv_t1.metal`, plus `NVFP4` fallback /
multi-row `m4`/`m7`/`act`) and gathered MoE `MXFP4`/`NVFP4` QMV (`t1_moe_gguf_qmv`, `t1_moe_gguf_qmv_act`
in `moe_qmv_t1.metal`) share the compile-time `T1Fp4Qmv` trait in `gguf_fp4_t1.metal`. Every non-FP4
format instantiates the unchanged generic scalar loop (`T1Fp4Qmv<F>::ENABLED == false`), and
`ExecMode::Exact` (`gguf_fp4.metal`) remains `0-ULP` untouched.

- **Packed loads & activation reuse:** Each 16-weight segment reads two `u32` words via 4-byte-aligned
  `packed_uint2` (never 16-byte `uint4`), supporting non-power-of-2 row widths such as `K = 2880`.
  Permuted activation pairs `xe[4]` are loaded once per segment and reused across `NR = 2` output rows
  (and across `gate` and `up` in fused `act`). For `NVFP4`, each row's `row_scale_2` is hoisted once
  before the K-loop.
- **Widen-before-multiply invariant:** `t1_fp4_word_dot` decodes nibble pairs `(0,4)`, `(1,5)`, `(2,6)`,
  `(3,7)` into `half2` values equal to signed `kvalues_mxfp4 * 2^-15`, then widens each `half2` to
  `float2` *before* multiplying by `xe`. Multiplying in `half2` first would flush `±0.5` nibbles
  (`0x0200` = `2^-15`) to zero at small `|x|` (such as `|x| = 5e-4 < 2^-9`) across Apple7–Apple10 GPUs.
- **MXFP4 E8M0 double-edge scaling (`math_mode(safe)`):** Because `dot16` carries a `2^-15` factor
  relative to `kvalues_mxfp4`, `t1_mxfp4_apply_scale` restores `2^15 * 2^(e - 128) = 2^(e - 113)`:
  - For `e <= 240`: `dot16 * as_type<float>((e + 14) << 23)` applies a single normal f32 factor
    `2^(e - 113)` spanning `2^-113` (`e = 0`) through `2^127` (`e = 240`), immune to FTZ at `e = 0, 1`.
  - For `e > 240` (`241..=255`): `(dot16 * 32768.0f) * as_type<float>((e - 1) << 23)` applies `2^15`
    and then normal f32 `2^(e - 128)` (`2^113 .. 2^127`) in two steps so `e + 14 >= 255` never
    overflows to infinity.
  - The factoring window is `e in 2..=251` with nonzero `|x| >= 2^-111`; outside it, pre-scale vs
    post-scale FTZ or overflow can differ (`e < 2` for tiny nibbles with large `|x|`, or `e >= 252`
    for large nibbles with small `|x|`).
- **NVFP4 MoE & fallback QMV scaling (`math_mode(safe)`):** Uses `t1_fp4_ue4m3_scale_byte`,
  `t1_fp4_nvfp4_scale` (FTZ flush of exponent-zero `ue4m3(d) * row_scale_2` before multiplying by
  `32768.0f`), and safe-math multiplication `dot16 * sc` preserving IEEE `0.0 * NaN`, matching the
  dedicated `gguf_nvfp4_t1.metal` semantics and factoring window above.
- **Evidence:** Dense `MXFP4` (`m1`, `m1_add`, `m4`, `m7`, `act`) and MoE `MXFP4`/`NVFP4` (`qmv`,
  `qmv_act` SwiGLU/GeGLU/oai, optional bias) across `K in {2880, 4096}` and `{F32, F16, BF16}`, plus
  the 16-nibble `|x| = 5e-4` underflow canary × `e in {0, 1, 2, 127, 240, 241, 254, 255}`, `NVFP4`
  FTZ parity, `0-ULP` repeat determinism, and `kernelRegisterSpill = 0` in `spillcheck`.
  [FP4 helpers](../../crates/kernels/src/msl/fast/gguf_fp4_t1.metal) ·
  [Dense QMV](../../crates/kernels/src/msl/fast/gguf_qmv_t1.metal) ·
  [MoE QMV](../../crates/kernels/src/msl/fast/moe_qmv_t1.metal) ·
  [Dense FP4 QMV tests](../../crates/rustymetal/tests/fast_t1_gguf/fp4_qmv.rs) ·
  [MoE FP4 QMV tests](../../crates/rustymetal/tests/fast_t1_moe/fp4_qmv.rs)

### Tile staging and spill evidence

For Q1_0, T1 decode keeps the per-weight f32 multiplication in the same order as T2. The
`BK = 64` and `BK = 32` tiles cache the half scale at each 128-weight block boundary. Staging selects
between the scale and its negation by sign bit. Raw half results match bit-for-bit, including
signed zeros and half subnormals. The existing dense and MoE arithmetic bounds and zero-register-spill
requirement also cover Q1_0.

`T1GgufLowBit::deq_word_half4` for Q2_0 and PTQ1_0 extracts four codes with a single shift and mask,
converts them to half, subtracts one and multiplies by the half scale.
`T1GgufTQ` (`gguf_tq_t1.metal`, shared by `TQ1_0` and `TQ2_0`) caches the 256-weight block's half
scale (`load_sb`) and unpacks sixteen 2-bit codes per word with SWAR `half4` arithmetic in
`deq_word_half4` (with `ROW_CHUNK = 2` in `moe_bucket_qmv_t1.metal` to keep F32 ternary bucketed
gate/up QMV at zero register spills; dense and MoE parity and spill tests live in
`tests/fast_t1_gguf/tq.rs` and `tests/fast_t1_moe/tq.rs`).
[Low-bit implementation](../../crates/kernels/src/msl/fast/gguf_lowbit_t1.metal) ·
[Ternary implementation](../../crates/kernels/src/msl/fast/gguf_tq_t1.metal)

The [MXFP4 staging regression](../../crates/rustymetal/src/moe/tests.rs) checks all 4,096 exponent
and nibble pairs against the two-factor path on the host and both Metal tile widths. It also
exercises the cached second exponent and an odd 32-weight tail. The raw FP4 staging test pins
codes `0x0` and `0x8` to `0x0000` for its test scales. The dense identity-matmul tests include both tile
widths and compare every element of two Q5_K super-blocks. The spill regression requires
`kernelRegisterSpill = 0` for 168 GEMM pipelines (five dense and two MoE variants, eight
formats, three dtypes), 42 dedicated Q8_0 and NVFP4 decode pipelines, and Q5_K's nine
dense decode and 12 direct and bucketed MoE decode pipelines. The checked-in Apple M3 Ultra
baseline records the thread-invariant spill flag for the Q5_K decode pipelines.
[Staging and spill tests](../../crates/kernels/tests/t1_deq_tiles_spill.rs),
[dense tests](../../crates/rustymetal/tests/fast_t1_gguf/deq_tiles.rs)

### T1 dense GGUF `mm32` prefill

`t1_gguf_mm32` uses 128 threads arranged in a 2 × 2 simdgroup grid for
`BM = 32, BN = 64, BK = 32`. It stages activations and dequantized weights in
`half` with a stride of 40 elements and accumulates in `f32` across ascending
K slices. The two staging arrays use 7,680 B of static threadgroup memory.

Each simdgroup drains its `16 × 32` output in two `8 × 32` strips using
`Cs_sg[4][8][36]`. The 4,608 B of padded `f32` scratch aliases the staging
arrays. A simdgroup barrier makes each strip visible before its lanes drain it,
and another separates the first drain from the second strip's writes. The
epilogue narrows once. It uses `vec<T, 4>` when the full N tile and current
eight-row strip fit, and the batch output offset and N stride are multiples
of four elements. Otherwise it uses bounds-checked scalar stores.
[Metal implementation](../../crates/kernels/src/msl/fast/gguf_mm_t1.metal)

### Benchmark-only T1 GGUF `mm64x32` prefill

`bench_gguf_mm` can force `t1_gguf_mm64x32_<format>_<dtype>`. The kernel uses `BM = 64`,
`BN = 32`, `BK = 64` and four simdgroups in a 2 × 2 layout, each computing a 32 × 16 output
tile. It stages activations and dequantised weights in half with a stride of 72 half
elements and accumulates in f32 in ascending K groups of eight. The staging union uses
13,824 B of threadgroup memory, reused for the f32 store scratch. The epilogue narrows
once to the output dtype. `spillcheck --include-gemm` includes this kernel family.
[Metal implementation](../../crates/kernels/src/msl/fast/gguf_mm64_t1.metal).

### T1 dense GGUF `mm64` and fused `mm64_act` prefill

`gguf_mm64_t1.metal` implements two `ExecMode::Fast`-only (`T1`) `BM = 64, BK = 32, NSG = 4`
(`128`-thread, `10,240 B` static threadgroup SRAM) dense GGUF prefill kernels across all 26
T1-supported GGUF formats and `{F32, F16, BF16}`:

- **Schedule & capability boundary (`eval/fast_quant.rs`, `nn/layers.rs`, `gguf_quant.rs`):**
  - `Prim::FastGgufMatmul`: eligible rows below `min(t1_gemm_min_m, 8)` use QMV
    when `K % 32 == 0`. At or above that cutoff, the tiled path requires
    `simdgroup_f16_f32` (falling back to T2 without it). Both split-K and tile selection
    use a coarse tile count of `ceil(M / 64) * ceil(N / 64) * batch` with saturating
    multiplication in `usize`. Split-K takes precedence and runs `t1_gguf_mm16_sk`
    followed by `t1_gguf_sk_reduce`. It requires `K % 256 == 0` and either `M <= 32` with
    `K >= 1024` and fewer than 128 `16 × 32` tiles across the batch, or
    `32 < M <= 1024` with `K >= 4096` and at most 64 coarse tiles. The output must
    fit a nonzero `u32` element count, with room for at least two splits under the shape
    and 4 MiB scratch limits.

    Without split-K, the tiled path first checks `Domain::FastM5Tensor` (`try_encode_gguf_gpu`)
    when active: Phase-1 `t1_m5_gguf_mm64_*` on eligible `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`
    shapes (`M >= 32`, `N >= 1`, `K >= 32`, `K % 32 == 0`, contiguous non-aliasing `C`, `i32`-tile-stride-safe),
    and Phase-2 `t1_m5_fp4_mm32_*` (`eval/fast_m5_moe.rs`) on eligible `MXFP4`, `NVFP4`, `Q2_0`, `TQ1_0`, and `TQ2_0`
    shapes (`M >= 16`, `N >= 1`, `K >= 32`, `K % block_elems == 0`, contiguous non-aliasing `C`, `i32`-tile-stride-safe;
    [Apple M5 Metal 4.0 backend](../FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)).
    Otherwise, it selects `t1_gguf_mm16` for `M <= 16`. For `M > 16`,
    it selects `t1_gguf_mm32` when `M < t1_gemm_mm64_min_m` or when the output dtype is
    F16 or BF16 and the coarse tile count is in `1..=512`. The latter rule has no additional
    K threshold. The remaining tiled shapes use `t1_gguf_mm64` with
    `MatmulParams::T1_GGUF_MM64_THREADS = 128`.
    [Dispatch boundary tests](../../crates/rustymetal/src/eval/dispatch_tests.rs)
  - `Prim::FastGgufAct` uses `fast_gguf_act_schedule`. The direct API requires float GPU activations of rank at least 2,
    matching GPU GGUF weights of shape `[2*N, K]` with `N > 0`, a supported format, and
    `K % 32 == 0`. The collapsed row count, `N`, and `K` must fit `u32` and the
    row count must be nonzero. The projection path also requires a bias-free fused GGUF
    projection with equal gate and up widths. For 1–4 rows the schedule uses `qmv_act` without
    requiring `simdgroup_f16_f32`. The projection path restricts 2–4 rows to `N <= 2048`.
    From five rows, the schedule uses `t1_gguf_mm16_act` below `t1_gguf_act_mm64_min_rows`
    and `t1_gguf_mm64_act` at or above it. See the [threshold defaults and bounds](../FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact). Both tiled
    schedules require `simdgroup_f16_f32`. Without that capability, projection fusion declines
    the case, the direct array API returns `InvalidArgument`, and the encoder returns the
    Metal `Error::Unsupported`.
- **Rounding & activation boundary:**
  - `t1_gguf_mm64` (`BM = 64, BN = 64, BK = 32, NSG = 4`, `2 × 2` SG layout, `TM = 4, TN = 4`):
    stages activations (`As[64][40]`) and weights (`Bs[64][40]` via `T1DeqDispatch<F, 64, 32, 128, 40>`)
    in `half` (zeroing OOB `M`/`K`/`N` entries), accumulates `simdgroup_half8x8` products into
    `simdgroup_float8x8` (`f32`) across ascending `BK = 32` slices, drains via two warp-local
    `16 × 32` passes through unioned `Cs_sg[4][16][36]` (`9,216 B <= 10,240 B`) separated by
    `simdgroup_barrier(mem_flags::mem_threadgroup)`, and narrows once via `vec<T, 4>`
    (guarded by `(n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u) && (row_base + 16u <= p.m)`)
    or scalar `t1_from_f32<T>` (hardware conversion for `BF16`).
  - `t1_gguf_mm64_act` (`BM = 64, BN = 32` gate+up, `BK = 32, NSG = 4`, `4 × 1` M-split):
    stages activations (`As[64][40]`) and parallel gate/up weights (`Bs[0..32]` / `Bs[32..64]` via
    `T1DeqTile<F, 32u>`) in `half`, accumulates unrounded `f32` `gate` and `up` sums across
    ascending `BK = 32` slices into `acc_g[2][4]` and `acc_u[2][4]`, drains via two warp-local
    `8 × 32` passes through unioned `c_sg.{g,u}[4][8][36]` (`9,216 B <= 10,240 B`) separated by
    `simdgroup_barrier(mem_flags::mem_threadgroup)`, applies fast SwiGLU
    (`p.batch == 0`: scalar `(g < -80.0f) ? 0.0f : g / (1.0f + fast::exp(-g))`; vector
    `select(gv / (1.0f + fast::exp(-gv)), float4(0.0f), gv < -80.0f)`, which selects `0.0f`
    before multiplying by `u` and may evaluate `fast::exp(-gv)` in the masked lane) or fast GeGLU
    (`p.batch != 0`: `0.5f * g * (1.0f + fast::tanh(clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f)))`)
    to the unrounded `f32` gate sum, multiplies by the unrounded `u`, and narrows once via `vec<T, 4>`
    (guarded by `(n0 + BN <= p.n) && ((p.n & 3u) == 0u) && (row_base + 8u <= p.m)`) or scalar
    `t1_from_f32<T>`.
- **Special values and bit assertions.** The Q8_0 special-value regression checks zero, F32
  subnormal, NaN, and infinity activation rows against finite weights. F32 subnormals round to
  zero on half staging. In the SwiGLU epilogue the predicate is false for a NaN gate. Any gate
  sum below `-80.0f`, including negative infinity, selects `0.0f` before multiplication by
  `up`. The output is zero for finite `up` and NaN for infinite or NaN `up`.
  A gate sum of exactly `-80.0f` uses the exponential path.
  Same-schedule `to_bits()` repeat determinism holds on identical hardware; directed `Q8_0`
  bit-exact (`to_bits()`) regressions lock single-store `f32` retention across both vec4 (`N=64`)
  and scalar (`N=37`) epilogues for SwiGLU and GeGLU in `F16` and `BF16`; cross-tier (`T1 Fast`
  vs `T2 Exact`) checks are tolerance-bounded (`tests/fast_t1_gguf/gguf_mm64.rs`,
  `tests/fast_t1_gguf/gguf_mm64_act.rs`, `tests/fast_t1_gguf/gguf_core.rs`).
  Dense tiled regressions exercise all 26 T1 formats in F32, F16 and BF16 on aligned and
  ragged output tiles, checking repeat bit equality and tolerances against Exact. The
  profiled Q8_0 cases also check both sides of the F16 and BF16 crossover at 512 and 520
  coarse tiles. [Dense and fused regressions](../../crates/rustymetal/tests/fast_t1_gguf/gguf_mm64_act.rs) ·
  [Profiled cases](../../crates/rustymetal/tests/fast_t1_profiled/gguf_splitk.rs)
  The pipeline test checks a SIMD width of 32, capacity for a 128-thread launch,
  `static_threadgroup_memory_length == 10,240 B` and `kernelRegisterSpill == 0` across 22
  formats (`132` `t1_gguf_mm64[_act]_*` pipelines; `spillcheck --include-gemm` audits all 26
  formats, `156` `t1_gguf_mm64[_act]_*` and `78` `t1_gguf_mm64x32_*` pipelines). It also checks
  7,680 B and zero register spills for the F16 `mm32` pipelines for Q4_K, Q6_K and Q8_0.
  [Pipeline tests](../../crates/kernels/tests/t1_mm64_6kib.rs)

---

## Quantisation transcode codecs and fidelity proofs (`reference::transcode`)

Pure-Rust `C0` (`crates/reference/src/transcode/`, `#![deny(unsafe_code)]`, zero external
dependencies) provides 3-way quantised weight bit-layout codecs, bounded-scratch CUDA
un-shufflers, microscaling transcoders, and machine-checked fidelity certificates. All `f32`
arithmetic routes through `reference::ops` (no raw float math methods even on `f64`).

### Named decode schedules

- **`T2AppleGpuF32`:** IEEE-754 binary32 RNE with Apple-GPU signed DAZ/FTZ
  (`reference::ops`, `reference::gguf::dequant_f32`, `reference::quant::dequant_f32`, and
  two-step DAZ-safe `e < 2` scaling `mul(mul(x, 2^-64), 2^(e - 64))` / `mul(mul(x, 2^-64), 2^(e - 63))`
  for GGUF `MXFP4` and T2 `MXFP8`).
- **`IeeeF64ToRn32`:** exact `f64` product narrowed once to binary32 (OCP `MXFP8`
  `reference::mxfp8::decode_mxfp8_block32`). Diverges from `T2AppleGpuF32` on subnormal binary32
  results: witness `q = 0x01` (`2^-9`) and `e = 0x00` (`2^-127`) decodes to IEEE binary32
  subnormal `2^-136` (`0x0000_2000`) under `IeeeF64ToRn32` vs `+0.0` (`0x0000_0000`) under
  `T2AppleGpuF32` FTZ.

### Fidelity classes and certificate bounds

- **`LosslessRepack` (`0-ULP`, `max_abs_err == 0.0` in `f64`, `UlpDomain::F32`):**
  - Requires independent finite bit-exact widen-back on every stored metadata parameter
    (`dst_dt.load(dst_dt.store(x)).to_bits() == x.to_bits()`) and float-only dtype validation
    (`dt.is_float()`, rejecting `Dtype::U32` with `UnsupportedLayout`).
  - Requires exact finite decoded `f32` bit equality (`w_src.to_bits() == w_dst.to_bits()`,
    signed-zero aware) and exact finite `store_dt.store(w)` equality on every used code in the
    group.
  - Signed-zero witness: centered `Q4_0`/`Q8_0` with `d = -1.0, q = z` produces `-0.0`
    (`mul(0.0, -1.0)`), whereas MLX affine `fma(-1.0, z, z)` produces `+0.0`; both certificates
    refuse this mismatch (`RequiresRequant`, since zero signs disagree and neither certificate
    holds).
  - Independent metadata widen-back witness: `Q4_1 -> MLX BF16` with `d = half(0x3c01)`,
    `m = +0.0`, and all `q = 0` decodes `+0.0` in both graphs, yet `BF16` rounds `d` to `1.0`;
    metadata widen-back rejects this before code auditing (`RequiresRequant`), while `d = half(0x3c00)`
    passes `LosslessRepack`.
  - Dense `F32`/`F16`/`BF16` casts require finite source and exact `dst_dt.load(dst_dt.store(x)).to_bits() == x.to_bits()`.
- **`ExactNibblesFp16Offset` (per-used-code RN16 `<= 2` monotonic F16 steps, `UlpDomain::F16`):**
  - Admitted **only** for `Centered -> MlxFma` when integer codes and scale are bit-exact unchanged
    and **both** `dst_scale_dt == Dtype::F16` and `dst_bias_dt == Dtype::F16` (the F16 scale/bias
    pair, never a mixed scale dtype with an F16 bias) and the sole approximation is a rounded finite
    `F16` affine offset (`crates/reference/src/transcode/affine.rs`).
  - A blanket `<= 2 FP16 ULP` claim on centered-to-affine F16 offset rounding is false near
    cancellation: `s = half(0x3c01) = 1 + 2^-10` with `q = z = 3` yields `+0.0` under centered
    decode vs `half(0x9400) = -2^-10` under rounded affine bias (`5,120` monotonic F16 steps).
  - Certificate checks every used code (`[u64; 4]` bitmask, max 16/256): RN16 of both actual
    decode graphs must be finite, within `<= 2` monotonic F16 steps (folding `-0.0` and `+0.0`
    to integer `0` for step distance while requiring identical sign bits whenever both decode
    to zero). Failed certificates return `RequiresRequant`; requesting `LosslessRepack` when
    only `ExactNibblesFp16Offset` holds returns `FidelityMismatch`.
  - F16 offset ceilings for centered power-of-two shifts: `|d| <= 8188.0` (`0x6fff`) for `Q4_0`
    (`z = 8`; next F16 `8192.0 = 0x7000` overflows `-65536 -> -Inf`) and `|d| <= 511.75`
    (`0x5fff`) for `Q8_0` (`z = 128`; next F16 `512.0 = 0x6000` overflows `-Inf`).
- **`RequiresRequant`:** failed metadata/code certificates, centered destination offset mismatches
  (`Q41AddMul | MlxFma -> Centered` where `f64(src_b) != -f64(z) * f64(d)` or `Centered -> Centered`
  where `-f64(src_z) * f64(src_d) != -f64(dst_z) * f64(dst_d)`, using direct IEEE-754 `f64`
  equality — including signed-zero equality — at the metadata stage while retaining the subsequent
  per-used-code decoded-bit and signed-zero checks in `certify_affine_group`; specifying
  `dst_bias_dt` for a `Centered` destination fails closed with `UnsupportedLayout`), asymmetric affine-8 -> `Q8_0`,
  MLX group coalescing when `K % G_dst != 0` or sub-group `(s, b)` headers are not bit-identical,
  non-identity `g_idx` (`g_idx[k] != (k / G) as i32`, regardless of `desc_act`), Marlin
  `has_g_idx_sort`, `FP8 -> low-bit`, and `K/IQ/TQ -> other low-bit` families.

### Bit-layout swizzles, `Q8_0`, and bounded-scratch CUDA un-shufflers

- **Adjacent-pair (`PackedCarrier::{U8, U32, I32}`):** LE `b[k/2] = q[2*(k/2)] | (q[2*(k/2)+1] << 4)`,
  word `k/8` puts `q[k]` at bit `4 * (k % 8)`; requires `N * K / 2` bytes (`K % 8 == 0` for `U32`/`I32`).
- **Non-involutive split-half riffles:**
  - Split-half-32 (`Q4_0` 18 B, `Q4_1` 20 B, `MXFP4` 17 B): `qs[j] = (q[j] & 0xf) | ((q[j+16] & 0xf) << 4)`
    for `j < 16`. Distinct `swizzle_pair_to_split32` and `swizzle_split32_to_pair` (`f(f(x)) != x`).
  - Split-half-16 (`NVFP4` 36 B / 64 weights `[u8 d[4], qs[32]]`, `s < 4`):
    `qs[8*s + j] = (q[16*s + j] & 0xf) | ((q[16*s + j + 8] & 0xf) << 4)` for `j < 8`. Distinct
    `swizzle_pair_to_split16` and `swizzle_split16_to_pair`. Targeting GGUF `NVFP4` requires
    `K > 0 && K % 64 == 0` (else `UnsupportedLayout`).
- **`Q8_0 <-> MLX 8b <-> compressed-tensors`:** `u8 = (q_i8 as u8) ^ 0x80` (`-128 <-> 0`,
  `0 <-> 128`, `127 <-> 255`; never clamps `-128`). Require `CtFormat::{IntQuantized, PackQuantized}`
  and refuse non-zero `weight_zero_point` trailing pad bits (`UnsupportedLayout`).
- **Strip-streamed CUDA un-shufflers (`<= 1 MiB` un-shuffler scratch incl. tile scratch,
  `<= 4 MiB` total transcode scratch):**
  - Every strip sizer and strip entry point validates overflow-free checked shape products,
    fail-closed offset ranges (`start.checked_add(tile).is_some_and(|end| end <= dim)`), exact
    slice lengths, and `strip_bytes + *_TILE_SCRATCH_BYTES <= 1 MiB` before writing any output byte.
  - **AutoAWQ `gemm`** (`b = 4`, `G in {32, 64, 128}`, `K % G == 0`, `N % 8 == 0`):
    `AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]`, `AWQ_SHIFT = [0, 16, 4, 20, 8, 24, 12, 28]`;
    `8 × 8` tile un-interleave + transpose; refuses `version != "gemm"` (`UnsupportedLayout`).
  - **GPTQ `V1`/`V2`** (`b in {4, 8}`, `pack = 32 / b`, `G in {32, 64, 128}`): explicit
    `GptqVersion::{V1, V2}` and `GptqZeros::{Symmetric, Asymmetric(&[i32])}` (only explicit
    `sym = true, qzeros = None` permits implicit midpoint `1 << (b - 1)`; missing or truncated
    asymmetric `qzeros` -> `UnsupportedLayout`). `V1` unpacks per-field `z = stored + 1`
    (never `+ 0x1111_1111`) and refuses `z > (1 << b) - 1` (`InvalidScale`). `g_idx` out-of-range
    -> `UnsupportedLayout`; `g_idx[k] != (k / G) as i32` -> `RequiresRequant`.
  - **Marlin `16 × 64`** (`b in {4, 8}`, `K % 16 == 0`, `N % 64 == 0`, `G in {32, 64, 128}` or
    `G = K`): explicit `MarlinVariant { bits, group_size, sym, has_g_idx_sort }` (refuses
    `has_g_idx_sort` under non-requant); exact `perm[1024]` bijection (`i4 = [0,2,4,6,1,3,5,7]`,
    `i8 = [0,2,1,3]`), grouped `scale_perm` (64-block) vs channelwise `scale_perm_single` (32-block),
    `qzeros` strictly `scale_perm` (64-block). Accounts `MARLIN_TILE_SCRATCH_BYTES = 3,072 B`
    (Marlin 8b fits full-`K` at `64 × 16,336 + 3,072 = 1,048,576 B` with `G = K`, refuses full-`K`
    at `K >= 16,384`, and streams bounded `k_tile` slabs via `choose_strip_tile` / `unshuffle_marlin_k_strip`).

### Microscaling (`NVFP4`, `MXFP4`), Inkling-2, and `FP8`/`MXFP8`

- **`NVFP4` outer-scale conventions:** GGUF `s2` and ModelOpt `weight_scale_2` multiply
  `ue4m3_to_f32(d)` before `nvfp4_value(ops::mul(ue4m3_to_f32(d), s2).to_bits(), kv)`;
  CT `weight_global_scale` uses `ops::div(1.0, x)` (exporting reciprocal only if re-decode bits
  match on every active block); Inkling-2 uses `ops::div(amax, denom)`. Reject non-positive,
  subnormal, or non-finite outer operands/results, UE4M3 `0x7f` or `>= 0x80`, and E8M0 `0xff`
  (`InvalidScale`, even on all-zero blocks). Permit UE4M3 block `+0.0` (`0x00`). Audit E2M1
  code `8` (`-0.0` vs `+0.0`) under explicit `E2m1ZeroPolicy`.
- **MLX `nvfp4` folding:** folds `UE4M3(d) * s2` into single-level MLX `UE4M3FN` when the
  exact `f64` product lands on the `UE4M3FN` grid (`2^-9..=448.0`), or folds to byte `0x00` when
  `d == 0x00` or all used nibbles in the 16-weight block have zero magnitude (`(q & 0x07) == 0`);
  in every case post-fold decoded `f32` bits (including E2M1 code `8` signed-zero policy) must
  match on every used nibble.
- **`MXFP4 <-> NVFP4`:** rejects `E8M0 0xff` in both directions. In `transcode_mxfp4_to_nvfp4_rows`,
  Pass 1 validates every `E8M0` scale byte across all rows (including all-zero blocks) in `O(1)`
  stack scratch **before** surfacing any per-row or global exponent-span `RequiresRequant` error
  (so `InvalidScale` on `0xff` takes precedence over `RequiresRequant`). For live `p_min..=p_max`
  (`p = e - 127`), selects the highest admissible `k` in `[p_max - 8, p_min + 9]` intersected
  with `[-126, 127]` (or `[-126, 126]` when reciprocal must be normal), sets `k' = p - k`,
  repeats each MX32 scale across both NV16 halves, and requires post-placement decoded-bit
  equality (catching `e = 0` / `2^-128` NVFP4 intermediate half-scale flush and upper-edge
  overflow). `NV16 -> MX32` requires both live halves to share one exact power scale `e in 0..=254`
  and match decoded bits.
- **Inkling-2 `NVFP4` & `MXFP8`:** `is_w13` maps `src_r = if dst_r < n/2 { 2*dst_r } else { 2*(dst_r - n/2) + 1 }`
  on both weights and scales; `MXFP8` 2-D `[E, N/32, K/32]` scales expand across `is_w13` via
  `scale_1d[e, dst_r, kb] = scale_2d[e, src_r / 32, kb]` (never copied raw).
- **`FP8 E4M3`:** `weight_scale_inv` is multiplicative (`decode_e4m3fn(q) * scale`, never
  `1 / scale`); rejects `scale <= 0` or non-finite (`InvalidScale`) and `q in {0x7f, 0xff}` or
  non-finite product (`NonFiniteValue`).

### EXL2 pre-shuffle serialized reconstruction (`reference::transcode::exl2`)

Sibling to the EXL3 contract ([FP_CONTRACT_EXL3.md](../FP_CONTRACT_EXL3.md)) and the Sushi STQ contract ([FP_CONTRACT_STQ.md](../FP_CONTRACT_STQ.md)), sharing exact software
binary16 arithmetic (`reference::ops::half`).

- **Pinned upstream oracle:** `turboderp-org/exllamav2` commit `7dc12af3a81f34ac3f27cd7602ed539b638933ca`
  (`adaptivegptq.py:565-672`, `ext.py:301-350`, `qdq_util.cuh:22-39`, `q_matrix.cu:349-430`).
- **Profile admission:** Strictly raw serialized pre-shuffle checkpoints (`Exl2Profile::RawSerialized`).
  Runtime-prescaled inputs are deferred and refused (`InvalidExl2TensorLayout`).
- **Geometry & layout preflight:**
  - Logical `K` in `1..=65_536`, `N >= 1`, `K' >= 1`, `G >= 1` (`G <= K / 32`), exporter padding
    `Npad = ceil(N / 32) * 32` (all checked against overflow).
  - `q_weight`: LE `I32 [K', Npad]` (pre-shuffle, LSB-first at fixed output column `c`).
  - `q_groups`: LE `U16` or raw `I16` `[2 * G]` pairs `(b, start)` with `b in {8, 6, 5, 4, 3, 2}`
    (nonincreasing, no `7`), `start[0] == 0`, strictly increasing `start[g] < K'`, implicit final
    end `K'`, `(end - start) * 32 % b == 0`, positive group decoded length divisible by `32` and
    `<= 65_504` (`EXL2_MAX_GROUP_DECODED_ROWS`, matching stock ExLlamaV2's 16-bit remaining-row
    counter in `ext_qmatrix.cpp:341-360` / `q_matrix.cu:389-401`, where a single `65_536`-row group
    narrows to `0`), and decoded lengths summing to `K` (aggregate `K <= 65_536`, so `K = 65_536`
    requires `>= 2` groups).
  - `q_scale`: LE `I32 [G, Npad / 8]` (column `c` nibble at bit `4 * (c % 8)`).
  - `q_scale_max`: LE `F16 [G]` (every entry must be finite; else `NonFiniteDecodedWeightOrScale`).
  - `q_invperm`: `[K]` bijective indices in LE `I32` (nonnegative), `U16`, or raw `I16` (`0..K`,
    including `65_535` when `K = 65_536`). Logical input row `k` reads packed decoded row
    `q_invperm[k]`. When optional `q_perm` is supplied, verify dtype/length and
    `q_perm[q_invperm[k]] == k` for every `k`.
- **Three binary16 rounding points (subnormals preserved):**
  1. Group prescale: `h = f16_mul_rn(raw_max, 0x1c00)` (`0x1c00 = 2^-8`; e.g., `0x0100 -> 0x0001`,
     `0x0080 -> 0x0000` tie-to-even, `0x0081 -> 0x0001`).
  2. Column-group scale: `s = f16_mul_rn(RN16((nibble + 1)^2), h)` (`(nibble + 1)^2 in 1..=256`,
     exact in binary16).
  3. Weight decode: at group-local row `j`, extract `b` LSB-first bits at `j * b` (crossing into
     `start + (j * b)/32 + 1` at the same column only while inside the group), then
     `v = f16_mul_rn(RN16(code - (1 << (b - 1))), s)`. Any non-finite `s` or `v` fails with
     `NonFiniteDecodedWeightOrScale`.
- **Trimming & bounded strips:** `try_decode_strip(n_start, max_bytes)` caps width to
  `min(256, N - n_start, max_bytes / (K * 2))`, trims exporter padding (`c < N`, never emitting
  `N..Npad`), un-permutes directly into one contiguous `[strip_n, K]` F16 bit buffer, and returns
  no buffer on error.
- **Tolerance & killer test:** `0-ULP` bit equality (including `-0.0`, `max_abs_err == 0.0` over
  finite outputs widened to `f64`). Killer test: `cargo test -p rustymetal-reference transcode::exl2::exact_killer`.
  Oracle provenance: checked-in reproducible dual-oracle harnesses (`oracle_hw_fp16.c` ARMv8.2-A
  `FEAT_FP16` + `oracle_py_exact.py` Python 3 exact `fractions.Fraction`, approved under the
  2026-12-31 Design Lock Amendment, with live NVIDIA CUDA cross-verification deferred to the
  `v0.6.0` CUDA CI track) and manifest in `crates/reference/tests/fixtures/transcode/exl2/PROVENANCE.md`.

### Pinned `TranscodeError` strings

`TranscodeError`'s `Display` implementation emits ONLY the verbatim base string (with optional
diagnostic context exposed separately via `detail(&self) -> &str`):

| Variant | Verbatim `Display` string |
|---------|---------------------------|
| `UnsupportedLayout` | `unsupported quantized layout` |
| `InvalidScale` | `invalid quantization scale` |
| `NonFiniteValue` | `non-finite decoded value` |
| `RequiresRequant` | `conversion requires requantization` |
| `FidelityMismatch` | `requested fidelity cannot preserve decoded weights` |
| `UnsupportedExl3Codebook` | `unsupported EXL3 codebook` |
| `InvalidExl3TensorLayout` | `invalid EXL3 tensor layout` |
| `InvalidExl2TensorLayout` | `invalid EXL2 tensor layout` |
| `UnsupportedStqCodebook` | `unsupported STQ codebook` |
| `StqCodebookTableMismatch` | `STQ codebook table mismatch` |
| `InvalidStqTensorLayout` | `invalid STQ tensor layout` |
| `UnsupportedSeparateStqGlobalScale` | `unsupported separate STQ global scale` |
| `NonFiniteDecodedWeightOrScale` | `non-finite decoded weight or scale` |

---

## Reverse GGUF-to-HF/MLX synthesis (`gguf::hf_synth`, `tokenizer::hf_synth`)

M2 library APIs (`crates/rustymetal/src/gguf/hf_synth{,.rs,/{arch_cfg,atomic_io,planner,planner_helpers}.rs}`
and `crates/rustymetal/src/tokenizer/hf_synth.rs`; `#![deny(unsafe_code)]`, zero `mmap`, zero `Array`,
zero GPU initialization, zero upward `M3..M8` imports; not yet wired to a CLI subcommand) synthesize
canonical sorted HF/MLX metadata, tokenizers, and bounded tensor-export plans directly from `&Header`
and raw byte slices.

### Metadata, RoPE scaling, and fail-closed guards

- **Admitted architectures (`resolve_admitted_arch`):** `llama` / `mistral3` / `ministral3`
  (`MixtralForCausalLM` when `expert_count > 0`, `MistralForCausalLM` when active
  `sliding_window < context_length` without `sliding_window_pattern`, else `LlamaForCausalLM`),
  `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `gemma4` (`Gemma4ForCausalLM` / `gemma4_text`,
  `gelu_pytorch_tanh`, SWA/global `head_dim`, `rope_parameters`, optional PLE, `shared_kv`,
  double-wide shared-KV MLP, and parallel MoE), `nanbeige` (`NanbeigeForCausalLM` when `num_loops > 1`,
  else `LlamaForCausalLM`), `lfm2`, `lfm2moe` (sigmoid gating `expert_gating_func == 2`, `conv_L_cache >= 2`,
  `layer_types`), and `deepseek2` / `mistral4` / `kimi_k2` / `glm_moe_dsa` / `glm4_moe_lite`
  (`Mistral4ForCausalLM` for `mistral4`, `DeepseekV2ForCausalLM` for others; DSA indexer-marked
  `glm_moe_dsa` / `deepseek2` refused as `glm5next`).
- **Fail-closed header checks (scoped by API):**
  - *Both config synthesis (`synthesize_hf_config`) and tensor planning (`plan_gguf_to_hf_tensors`):*
    `resolve_admitted_arch`, `block_count > MAX_SYNTH_LAYERS` (`4096`),
    `block_count <= nextn_predict_layers` (refused before layer expansion; MTP layers `>= num_layers`
    are skipped), Prism Hadamard metadata (`prism.hadamard.version`), and non-parametric RoPE tables
    (`rope_freqs.weight`, `rope_factors_{long,short}.weight`, global or `blk.N.*`).
  - *Config synthesis (`synthesize_hf_config`):* active attention temperature scaling
    (`{arch}.attention.temperature_scale != 0.0`, including implicit `0.1` on `mistral4` + YaRN
    unless explicitly overridden to `0.0`), non-DeepSeek2 `value_length != key_length` or partial
    RoPE (`rope.dimension_count != head_dim`), Gemma 4 `value_length_swa != key_length_swa` or
    partial SWA RoPE (`rope.dimension_count_swa != key_length_swa`), non-plain RoPE scaling on
    `gemma4`/`lfm2`/`lfm2moe` (plain RoPE accepts absent/`none` or `linear` with absent/unit
    `rope.scaling.factor == 1.0`, plus absent or unit `rope.scale_linear == 1.0`), combined YaRN +
    non-unit `rope.scale_linear`, unsupported `rope.scaling.type` or non-positive linear/YaRN
    scaling factors, and MoE `expert_gating_func` guards (`!= 2` on `lfm2moe`, not in `{None, 1, 2}`
    on `deepseek2`, and—when supplied in the MoE path—`!= 1` on `llama`/`qwen2moe`/`qwen3moe`).
- **YaRN scaling (`synthesize_rope_scaling_json`):** emitted only when `rope.scaling.type == "yarn"`
  and `rope.scaling.factor = f > 1.0` (`f <= 0.0` fails; `0.0 < f <= 1.0` or absent omits
  `rope_scaling`; non-finite float header values fail `header_f64` validation). `beta_fast` and
  `beta_slow` honor finite, strictly positive `rope.scaling.yarn_beta_fast` /
  `rope.scaling.yarn_beta_slow` header overrides when present and fall back to `32.0` / `1.0` when
  missing or `<= 0.0`. `attention_factor` emits `1.0` for `Arch::DeepSeek2`, otherwise
  `base_af * extra` where `base_af` is `yarn_mscale(f, 1.0) / yarn_mscale(f, m)` when
  `rope.scaling.yarn_log_multiplier = m > 0` else `yarn_mscale(f, 1.0)` (via
  `reference::rope::yarn_mscale`), and `extra` is `rope.scaling.attn_factor` (`> 0.0`, default
  `1.0`). Emits `truncate = true`, with `original_max_position_embeddings` falling back through
  strictly positive (skipping `0`) `rope.scaling.original_context_length` -> `8192` (`mistral4`) ->
  strictly positive (skipping `0`) `context_length` -> `4096`.
- **Target quant exclusivity (`TargetQuantMeta`):** mutually exclusive `Dense`, `MlxAffine`
  (`group_size in {32, 64, 128}`, `bits in {2, 3, 4, 6, 8}`, default unquantized `lm_head`,
  `model.embed_tokens`, and router modules, rejecting reserved keys `bits`/`group_size`/`mode`),
  `MlxFp4` (`Mxfp4` `group_size = 32` or `Nvfp4` `group_size = 16`), `CudaHf`
  (`compressed-tensors`/`awq`/`gptq`/`fp8` with `group_size > 0`, `bits > 0`), and `ModelOptNvfp4`
  (sole variant emitting sibling `hf_quant_config.json` with `quant_algo = "NVFP4"`, `group_size = 16`).

### 0-ULP RoPE un-permutation, NVFP4 `.scale` lockstep, and `64 MiB` MoE slabs

- **Whole-row RoPE un-permutation (`rope_unpermute_heads`, `unpermute_raw_rows_checked`):** applies
  strictly to `Arch::Llama | Arch::Nanbeige` `blk.{i}.attn_{q,k}.{weight,bias}` via exact byte-slice
  copy `src = h * hd + 2 * i + j -> dst = h * hd + j * (hd / 2) + i` (`h < heads`, `i < hd / 2`,
  `j < 2`, `hd` even and positive, `heads * hd == rows`; `0-ULP`, zero dequantization for any
  `GgmlType` or 1-D bias), with slabs aligned to `head_dim`.
- **Lockstep `0-ULP` NVFP4 `.scale` handling:**
  - *Header-stage planner validation (`validate_nvfp4_scale_header`):* verifies that every
    `GgmlType::NVFP4` tensor has a present companion `.scale` header of `GgmlType::F32` with
    non-zero element count in `{1, lead, rows}` (packed 3-D MoE: `{1, E, E * out}`; legacy split
    expert: `{1, out}`; other tensors: `{1, shape[0], rows}`).
  - *Value-helper checks (`validate_nvfp4_scales`, `unpermute_f32_scale`,
    `unpermute_raw_rows_and_scale`, `slice_nvfp4_expert_scale`):* require `GgmlType::F32`, an
    admissible element count, and every scale value finite and strictly `> 0.0`. Q/K lockstep
    un-permutation (`unpermute_f32_scale`) accepts `len == 1` (invariant) or `len == heads * head_dim`
    and reorders via `f32::to_bits`/`f32::from_bits`. Split MoE expert slicing
    (`slice_nvfp4_expert_scale`) matches `len == 1` (`Broadcast(f32)`), then `len == E`
    (`PerExpert(f32)`), else `len == E * out` (`PerRow(&[f32])`), checked in that order when
    lengths coincide.
  - *Gemma 4 disambiguation:* model-owned `ffn_gate_inp.scale` and `ffn_down_exps.scale` are mapped
    as model tensors (`router.scale`, `router.per_expert_scale`), and `NVFP4` weights on those two
    tensors are refused.
- **MoE layout & bounded slabs (`plan_gguf_to_hf_tensors`, `plan_moe_expert_slabs`):** enforces
  `MOE_EXPERT_SLAB_BUDGET_BYTES = 64 MiB` per slab and `MAX_MOE_SLAB_DESCRIPTORS = 65_536` per slab
  list (`try_reserve_exact`, overflow-checked offsets; under `SplitPerExpert`, each split output
  expert receives its own slab list, so `65_536` caps each expert's list rather than the aggregate
  plan). Exports packed 3-D `ffn_{gate,up,down}_exps.weight` as either
  `MoeExportLayout::StackedSwitchMlp` (`switch_mlp.{gate,up,down}_proj.weight`) or
  `MoeExportLayout::SplitPerExpert` (`experts.{e}.{gate,up,down}_proj.weight`, or Mixtral
  `block_sparse_moe.experts.{e}.{w1,w3,w2}.weight`), reshapes 1-D `[D]` `ffn_gate_inp_shexp.weight` to
  `[1, D]` (`HfTensorTransform::Reshape1DtoRow`), and pre-validates legacy split
  `blk.{i}.ffn_{gate,up,down}.{e}.weight` groups (complete `0..expert_count`, uniform 2-D shape and
  dtype, no packed+split mixing, refused under `StackedSwitchMlp`).

### Tokenizer synthesis and atomic no-follow directory publication

- **`tokenizer::hf_synth` (`synthesize_hf_tokenizer_from_header`, `write_hf_tokenizer_files`):**
  admits GGUF `gpt2` (`qwen2`, `deepseek-r1-qwen`, `qwen35`, `qwen4`, `llama3`/`llama-v3`/`llama-bpe`,
  `lfm2`, `glm4`, `llama4`/`gpt-4o`, `inkling2`, `tekken`/`pixtral` allowing empty merges) and
  `gemma4` (`pre` absent or `gemma4`; `Replace(" " -> "▁")`, `Split(" ", MergedWithPrevious)`,
  `ByteFallback`). Reuses `classify_gguf_specials` (`tokenizer/gguf.rs`) and `Tokenizer::gguf_bos`
  for exact parity with `Tokenizer::from_gguf_header`; refuses `llama` SPM, `bert`/`wpm`, `t5`,
  unknown `pre`, duplicate token strings, and `phi-3`/`phi3`/`modern-bert`/`nomic-bert-moe`/`jina-bert-v3`
  (unmodelled `lstrip`/`rstrip`).
- **Atomic no-follow publication (`write_atomic_batch_nofollow`, `write_hf_metadata_dir`,
  `write_hf_tokenizer_files`):** binds the real target directory via `metal::sys::fs::open_dir_nofollow`
  (refusing symlinks and non-regular targets), enforces sidecar exclusivity (`hf_quant_config.json`
  forbidden unless `ModelOptNvfp4`; `chat_template.json` forbidden and `chat_template.jinja` emitted
  only when `tokenizer.chat_template` is non-empty), stages exclusive temp files with `sync_all`,
  re-verifies directory and temp `FileId` before every `rename_exclusive_at` (`!overwrite`) or
  `rename_replacing` (`overwrite`), and cleans up owned temps via RAII `StagedTempGuard` only when
  both directory and temp `FileId` match (never unlinking unproven or externally swapped files).
