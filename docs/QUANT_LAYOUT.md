# Quantised weight row layout

Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0 and Q1_0 weights are stored as **one array per row** in file byte order. Q2_K, Q4_K and Q5_K use `u32`. Q3_K, Q4_0, Q8_0, Q6_K and Q1_0 use `Dtype::F16` as a raw 16-bit carrier.

| type | layout per block / super-block | elements / block | bytes | planar layout it replaces |
|---|---|---|---|---|
| Q4_0 | verbatim: `d` (`f16`), then `qs[16]` as 9 LE `u16`s | 9 `u16` | 18 (the file's) | Pair-interleaved `u32` words |
| Q8_0 | verbatim: `d` (`f16`), then `qs[32]` (`i8`) as 17 LE `u16`s (`Dtype::F16` raw bit-carrier) | 17 `u16` | 34 (the file's) | QS plane + 2-byte F16 `d` META per 32-weight block |
| Q2_K | verbatim `scales[16]`, `qs[64]`, `d`, `dmin` | 21 `u32` | 84 | QS plane + 20-byte META per block |
| Q3_K | verbatim `hmask[32]`, `qs[64]`, `scales[12]`, `d` | 55 `u16` | 110 | QS plane + 48-byte META per block (was 112 B repacked) |
| Q4_K | verbatim: 4 header words (`d \| dmin << 16`, 12 scale/min bytes), then 32 quant words (`u32`) | 36 `u32` | 144 (the file's) | QS plane + 16-byte META per block |
| Q5_K | verbatim: 4 header words (`d \| dmin << 16`, 12 scale/min bytes), 8 `qh` words (`qh[32]`), then 32 quant words (`u32`, Q4_K nibble order) | 44 `u32` | 176 (the file's) | QS plane + 48-byte META per block |
| Q6_K | verbatim: `ql[128]`, `qh[64]`, `scales[16]`, `d` (`f16`) as 105 LE `u16`s (`Dtype::F16` raw bit-carrier) | 105 `u16` | 210 (the file's) | QS plane + 84-byte META per block (was 212 B repacked) |

Q4_0 and Q8_0 use 32-weight blocks. Q6_K and Q1_0 use 256- and 128-weight blocks respectively.
The `u16` blocks are 2-byte aligned, so their kernels read through `ushort` / `packed_ushort2/4`
in the `RxQRead` and `T1QRead` specializations. The `u32` formats use `packed_uint2/4`.
`GgufFormat::interleaved()` identifies the single-array property and `GgufFormat::verbatim()`
identifies formats whose stored bytes match the file. `GgufFormat::qs_dtype()` returns the carrier dtype.
`qs_per_row(k)` / `k_of_qs_row(elems)` convert between K and the row width. The `meta` plane does not exist:
`GgufWeight::planes()` returns `qs` twice (the same `Array`, no second copy) and every kernel binds that one buffer
as both QS and META.

Why: a decode matvec of the previous planar layout read each row from two address streams (the QS plane and
the 16-byte header plane). With the header next to its quants each row is one contiguous stream, and the
single-token kernel (`t1_gguf_q4k_qmv` / `_act`, `msl/fast/gguf_q4k_t1.metal`) loads a sub-block's 16 quant
bytes and the 16-byte header from adjacent lines.

## Q4_K is the file's bytes

Q4_K rows are the file's rows: 36 little-endian words per super-block, the 4 header words and the 128 quant bytes
as stored (byte `32c + l` of the quants is element `64c + l` as its low nibble and `64c + 32 + l` as its high
nibble). Loading is a copy, or nothing: a mapped file's tensor is the weight ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)).
The kernels read that order unchanged in value (every hash of `tests/quant_layouts/q4k_layout.rs` and `tests/quant_layouts/q4k_fast_golden.rs`
was recorded before the move): `RxGgufQ4K` / `T1GgufQ4K` have `PER` 4 and carry the nibble shift in `Meta::sh`
(0 for the low nibbles, 4 for the high ones; a function of `k / 32`, shared by a 16-element segment), so the generic
word loops are unchanged; `RxQL<RxGgufQ4K>::at` addresses the file word of 4 elements; the fast segment path walks
the 32-byte chunks. The T1 decode matvec (`gguf_q4k_t1.metal`) and the gathered MoE QMV (`moe_q4k_t1.metal`) use
8 lanes per super-block (`sb = lane >> 3`, then `sb += 4`), zero `simd_shuffle`, and one 16-byte `uint4` quant
load plus one `uint4` header load per lane. Lane `j = lane & 7` owns half of one 64-element chunk (`c = j >> 1`,
`h = j & 1`). The contribution is the localized per-super-block pairwise formula
`d * (sc.x * dot_lo + sc.y * dot_hi) - dmin * (mn.x * x_sum_lo + mn.y * x_sum_hi)` in f32, not folded across
super-blocks. It is not the exact tier: `|Δ_row| <= 8 * 2^-23 * ΣM_g` against T2 Exact
([fast_q4k.md](fp-contract/fast_q4k.md)). The fused gate/up kernel reuses one activation load for both halves.
The gathered MoE kernels offset expert `e` by `e * w_es` rows when the weight is a
row-range view of a larger stack (`GgufWeight::try_split_expert_rows`: the gate and up halves of a fused
`ffn_gate_up_exps` in place), `e * N` otherwise.

Q6_K rows are also the file's rows verbatim: 105 little-endian `u16`s (210 bytes: `ql[128]`, `qh[64]`, `scales[16]`,
`d`) per super-block, stored in a `Dtype::F16` 16-bit bit-carrier (zero new `Dtype` variant; viewed in place via
`FileImage::u16_view` whenever the tensor starts on a 4-byte boundary inside a window, with odd-row slices /
`try_split_expert_rows` falling back to an owned contiguous copy when `(offset * 2) % 4 != 0`). `RxGgufQ6K` and
`T1GgufQ6K` have `PER = 4` (matching Q4_K) and carry `(d * sc, qh16, nibble_shift)` in `Meta`, with `RxQRead<RxGgufQ6K>`
/ `T1QRead<T1GgufQ6K>` performing 2-byte-aligned `packed_ushort2/4` loads so every generic T2 and T1 dense/MoE template
stays structurally unchanged and every T2 hash in `tests/quant_layouts/quant_layout.rs` stays bit-identical (0-ULP). The T1 decode
kernel (`msl/fast/gguf_q6k_t1.metal`) uses a quarter-per-lane, zero-shuffle `packed_ushort4` schedule over the 105-`ushort`
super-block (eliminating `t1_q6k_hi_nibbles` and `simd_shuffle`). Direct F32 (`moe_qmv_t1.metal`) and 4-row
column-split F16 and BF16 bucketed (`moe_bucket_act_spec_t1.metal`) Q6_K MoE gate/up QMV decode quartets
directly from the same 105-`ushort` super-blocks ([MoE Q6_K contract](fp-contract/moe.md#fast-q6_k-gateup-qmv)).
The T1 tile callers use `T1DeqTile<F, BK>` in `gguf_deq_tile_t1.metal`. The `BK = 64` callers
are `t1_gguf_mm16`, `t1_gguf_mm16_act`, `t1_gguf_mm16_sk`, and `t1_moe_gguf_mm64`.
The `BK = 32` callers include `t1_gguf_mm32`, `t1_moe_gguf_mm32`, dense
`t1_gguf_mm64` and `t1_gguf_mm64_act`, `t1_m5_gguf_mm64` (`m5_gguf_mm_t1.metal`), and the standalone and permuted MoE `mm16`
and `mm16_act` kernels.
In both widths Q6_K reads the 210-byte super-block once. It reuses quant words and scales at
`(k0 & 127) == 64` for `BK = 64`, and at `(k0 & 127) ∈ {64, 96}` for `BK = 32`.

Q5_K rows are also the file's rows verbatim: 44 little-endian `u32` words (176 bytes: 4 header words, 8 `qh` words
where bit `j` of byte `l` is the fifth bit of element `32j + l`, and 32 `qs` words in Q4_K nibble order) per
256-element super-block. `FileImage::words_view` maps eligible tensors with a 16-byte-aligned base
in one file window ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)). The block stride is a multiple of
16 bytes, so row slices and `try_split_expert_rows` views preserve that alignment. Class 1 SSD
offload reads the same bytes directly into the QS arena. `RxGgufQ5K` and `T1GgufQ5K` have `PER = 4`
(matching Q4_K and Q6_K). Their `Meta` stores the two scale products and the high bits, with the
nibble shift in a separate field in T2 and packed into the high-bit field in T1. The T2 consumer
hashes in `tests/quant_layouts/quant_layout.rs` pin the output bits from the planar layout.
`T1DeqTile<T1GgufQ5K, BK>` loads `qh` and `qs` directly via `packed_uint4` and reassembles 5-bit quants with
`((q >> sh) & 0x0f0f0f0fu) | (((qh >> j) & 0x01010101u) << 4u)`.

Q8_0 rows are also the file's rows verbatim: 17 little-endian `u16`s (34 bytes: `d` f16 at word 0 followed by 32
signed `i8` quants in words 1..17) per 32-weight block, carried in the same raw 16-bit `Dtype::F16` carrier as Q6_K
and Q1_0 (`FileImage::u16_view` 4-byte aligned, Class 1 SSD offload, and Gemma4/DeepSeek2 2-arena `FusedGateUpDown`
when `(half_rows * (cols / 32) * 34) % 4 == 0`). `RxGgufQ8_0` and `T1GgufQ8_0` share `RxQReadU16`/`T1QReadU16`
(`packed_ushort2/4`) with Q6_K, keeping every T2 hash in `tests/quant_layouts/q80_layout.rs` bit-identical (`0-ULP`),
while `IQ4_NL` reads its own planar `F16` `M` directly. `T1DeqTile<T1GgufQ8_0, BK>` unifies `BK = 64/32` into one
template loading `bp[0]` + 2x `packed_ushort4`, and `gguf_q80_t1.metal` loads 2x `packed_ushort4` in `math_mode(safe)`.
DoRA row chunking (`lora/dora.rs`) realigns `2 mod 4` 2-byte carrier slices via `Prim::Copy`.

## Design: change the stored layout for every consumer (not a Fast-only copy)

| Option | Verdict |
|---|---|
| Keep planes canonical, add an interleaved copy for the Fast tier | rejected: +15.7 GB on Muse 1.5 (a 96 GB machine runs 72 GB models); dropping the planes would leave the exact tier, prefill, MoE, LoRA and the CPU path without their input |
| Interleaved array canonical, every consumer adapts its addressing | **chosen**: memory unchanged (the same bytes: 144 per super-block, 4 of header + 128 of quants, as before), no conversion at run time, one layout to test |

The change is addresses only: the exact tier's per-element `R(d1 * q - m1)` and 256-element chains are
untouched, so every T2 result is bit-identical (pinned below).

## Consumers audited

| Consumer | Change |
|---|---|
| `reference::gguf` (`repack_into_slices`, `dequant_f32`, `Planes`) | Q4_K writes/reads the interleaved row; `meta_per_row` is 0 |
| `GgufWeight` (`from_blocks`, `try_slice_rows`, `try_take_rows`, `from_planes`, `distinct_planes`) | one array; slicing is a row view of it, gather/stack touch it once |
| `Linear::fuse` (fused QKV, gate/up), MoE expert stacks, DoRA/LoRA merge, abliterate export, MTP weight lists | stack / slice / evaluate `qs` once; row views of `qs` serve both bindings |
| T2 kernels (`gguf.metal`, `gguf_iq1.metal`: dequantise, tiled matmul, transposed matmul, matvec, MoE gather) | `RxQL<F>::at` gives the quant index (4-byte word index for `u32` formats; `ushort` index for verbatim `RxGgufQ4_0` stride 9 `ushort`s, `RxGgufQ8_0` stride 17 `ushort`s, `RxGgufQ6K` stride 105 `ushort`s and `RxGgufQ1_0` stride 9 `ushort`s); `RxQRead<F>` specialises 2-byte-aligned `ushort` / `packed_ushort2/4` loads via `RxQReadU16` for `RxGgufQ4_0`/`RxGgufQ8_0`/`RxGgufQ6K` and `RxGgufQ1_0`; `RxGgufQ4_0` / `Q8_0` / `Q4K` / `Q5K` / `Q6K` / `Q1_0::meta` and `::seg` read the block header (stride 9 / 17 `ushort`s, 36 / 44 words, 105 / 9 `ushort`s); the fast segment paths `rx_gguf_seg_q4_0` / `rx_gguf_seg_q8_0` / `rx_gguf_seg_q4_k` / `rx_gguf_seg_q6_k` of `gguf_qmv.metal` likewise |
| T1 kernels (`gguf_mm_t1`, `m5_gguf_mm_t1`, `moe_mm_t1`, `*_qmv_t1`, `gguf_lowbit_t1`, bucket MoE) | `T1QL<F>::at` (`T1QL<T1GgufQ4_0 / Q8_0 / Q4K / Q5K / Q6K / Q1_0>`); `T1QRead<F>` dispatches `packed_uint2/4` for 4-byte formats, `T1QReadU16` (`packed_ushort2/4`) for verbatim `T1GgufQ4_0` (9-`ushort`), `T1GgufQ8_0` (17-`ushort`) and `T1GgufQ6K` (105-`ushort`), and `ushort` for verbatim 9-`ushort` `T1GgufQ1_0`; [T1 tile staging](fp-contract/quant.md#t1-gguf-tile-staging) covers specialized Q4_K, Q6_K, Q5_K, Q8_0, Q4_0, MXFP4, NVFP4 and Q1_0 paths and vectorized generic low-bit unpacking; `T1GgufQ4_0 / Q8_0 / Q4K / Q5K / Q6K / Q1_0::seg` and `load_sb` read the block header; `gguf_q40_t1.metal`, `gguf_q80_t1.metal` and `gguf_q6k_t1.metal` use 2-byte-aligned `packed_ushort4` loads (`as_type<uint2>` reassembly) |
| CPU executors (`eval/quant.rs`, `moe/cpu.rs`) and the K derivations (`grad.rs`, `moe/vjp.rs`, `array/quant.rs`) | `k_of_qs_row`; the CPU reads the header from `qs` |
| Other formats | unchanged (planes), see "Types not ported" |

`tests/quant_layouts/q4k_layout.rs`, `tests/quant_layouts/quant_layout.rs` (Q6_K / Q5_K) and `tests/quant_layouts/q80_layout.rs` (Q8_0, recorded on the planar layout before the change) hash every consumer (dequantise f32/f16/bf16, T2 matmul at M = 1..70, row slice,
row gather, fused stack, the transposed product through autodiff, the gathered expert matmul; GPU and CPU)
against values recorded before the change: all identical, and GPU == CPU.

## Results

Muse Glimmer 1.5 30B (15.7 GB), M3 Ultra, idle machine, `--attn flash`, 64 decode steps, interleaved A/B runs:

| | before (c4f1c16) | after |
|---|---|---|
| GPU time per token, 64 context | 36.7 ms | 33.5 ms |
| decode tok/s at 64 / 8k context | 26.4 / 24.8 | 28.6 / 26.8 |
| peak memory footprint, max RSS (`/usr/bin/time -l`) | 17.28 GB, 15.74 GB | 17.28 GB, 15.75 GB |
| load + 8 decode steps, wall | 4.12 s | 4.18 s |

Single-token matvec per shape (`examples/bench_muse_decode`, synthetic weights, cold ring, min GPU time), GB/s:

| shape | planar | `t1_gguf_q4k_*` (schedule) | llama.cpp kernel (same shapes) |
|---|---|---|---|
| qkv 8704x6656 | 439 | 488 (6x2) | 553 |
| o 6656x4096 | 402 | 442 (6x2) | 472 |
| gate/up + act 2x19968x6656 | 511 | 571 (2x2) | 671 |
| down 6656x19968 | 461 | 532 (6x1) | 609 |
| lm_head 202048x6656 | 544 | 644 (3x4) | 711 |

The interleaved layout alone, with the unchanged kernels, reads the same bytes and gives logits identical
byte for byte to the planar build over 300 teacher-forced decode steps (KL 0, top-1 300/300, equal logits
hash): the layout is pure data movement. The kernels measured with that layout changed the reduction order:
per 32-element sub-block `d * sc * sum(q * x) - dmin * m * sum(x)` instead of the per-element
`fma(d * sc, q, -dmin * m)` dot, f32 throughout. Against the planar build, for that earlier kernel:
top-1 300/300, mean KL 1.4e-5, max 8.0e-4 (`examples/decode_logits`; a different f32 grouping flips some
bf16 roundings downstream). The current T1 kernels (`gguf_q4k_t1.metal`, `moe_q4k_t1.metal`) are the
8-lane schedule above, bounded by `|Δ_row| <= 8 * 2^-23 * ΣM_g`. The exact tier (`--exact`) never runs them.

A load-only copy of the new access pattern reaches 677 to 788 GB/s on these shapes; with the arithmetic
and a constant activation about 540 to 690: the remaining distance to llama.cpp is ALU work per weight
(unpack, convert, FMA), not the memory system.

## Q6_K

Method (every type): time the current kernel on synthetic weights per decode shape (`examples/bench_muse_decode
[reps] [muse|qwen3] [format]`, cold ring, warm clock), time the reference implementation's own kernel on the same
shapes, prototype the interleaved layout and a lane-per-unit kernel on synthetic weights, port only if the prototype
wins by about 8% or more on the decode shapes and the type carries real bytes.

Single-token matvec per shape, GB/s (M3 Ultra, min GPU time; the reference kernel is wall time per matvec of a serial graph):

| shape | planar, generic T1 kernel | interleaved, `t1_gguf_q6k_*` | reference kernel |
|---|---|---|---|
| Muse qkv 8704x6656 | 531 | 652 | 597 |
| Muse o 6656x4096 | 497 | 562 | 515 |
| Muse gate/up + act 2x19968x6656 | 602 | 686 | 655 |
| Muse down 6656x19968 | 552 | 674 | 616 |
| Muse lm_head 202048x6656 | 650 | 777 | 647 |
| Qwen3-8B qkv 6144x4096 | 478 | 603 | 454 |
| Qwen3-8B o 4096x4096 | 422 | 498 | 409 |
| Qwen3-8B gate/up + act 2x12288x4096 | 551 | 616 | 549 |
| Qwen3-8B down 4096x12288 | 457 | 602 | 543 |
| Qwen3-8B lm_head 151936x4096 | 643 | 768 | 700 |

(+12 to +32%. A prototype on a 56-word padded block with aligned 16-byte loads was no faster than an
unpadded 53-word, 4-byte-aligned block, so that padding was not adopted. The shipped block is the file's
210 bytes, 105 `ushort`s, 2-byte aligned, read through `packed_ushort4`. Rows per simdgroup 3 or 4 lose 8 to 25%.)

Q6_K carries 26% of Qwen3-8B Q4_K_M's bytes (ffn_down, attn_v, lm_head), 22% of Mistral Small 4 Q4_K_M, 87% of
Qwen4 UD-Q6_K_XL (experts) and 90% of a plain Q6_K Muse 1.5. The T2 results are bit-identical (hash pins, GPU and CPU);
the Fast tier's kernel subtracts `32.0f` before the dot, per 8-element quarter: `d * sc * sum((q - 32) * x)` (`gguf_q6k_t1.metal`), not `sum(q * x) - 32 * sum(x)`.

## Q5_K

Fast dense decode uses eight lanes per verbatim super-block. Each lane handles 16 low-nibble
and 16 high-nibble weights. QMV and residual-add QMV read the header, `qh`, and `qs` as three
aligned `uint4` vectors per output row. Fused gate/up keeps the `uint4` header load and streams
`qh` and `qs` in `uint2` groups. Both schedules unpack the header in each lane and evaluate
`fma(q, d1, -m1)` per weight before the dot product.
[Dense decode contract](fp-contract/quant.md#t1-dense-q5_k-decode) ·
[MoE decode contract](fp-contract/moe.md#fast-gguf-decode-for-q5_k-and-q8_0)

The table records the earlier planar-to-interleaved transition.

| shape | planar, generic T1 kernel | interleaved, `t1_gguf_q5k_*` | reference kernel |
|---|---|---|---|
| Muse qkv 8704x6656 | 342 | 533 | 429 |
| Muse o 6656x4096 | 319 | 478 | 396 |
| Muse gate/up + act 2x19968x6656 | 397 | 665 | 468 |
| Muse down 6656x19968 | 349 | 559 | 451 |
| Muse lm_head 202048x6656 | 424 | 690 | 496 |
| Qwen3-8B qkv 6144x4096 | 314 | 466 | 385 |
| Qwen3-8B o 4096x4096 | 278 | 408 | 292 |
| Qwen3-8B gate/up + act 2x12288x4096 | 361 | 601 | 457 |
| Qwen3-8B down 4096x12288 | 304 | 531 | 428 |
| Qwen3-8B lm_head 151936x4096 | 420 | 695 | 521 |

## End to end

Historical M3 Ultra planar-to-interleaved A/B (before = the commit before that layout change, same machine, interleaved runs), `bench-decode`
64 steps at 64 context, `--attn flash`, 3 runs each; logits: 300 teacher-forced decode steps against the pre-change
build (`examples/decode_logits`). Peak memory (max RSS) and load time are unchanged.

| model | decode tok/s before -> after | GPU ms per token | top-1 | KL (mean / max) | max RSS before / after |
|---|---|---|---|---|---|
| Muse 1.5 Q6_K (89.7% Q6_K, 10.3% Q8_0) | 23.55 -> 27.0 (+14.6%) | 41.37 -> 36.02 | 299/300 (one near-tie) | 4.8e-6 / 7.7e-5 | 23.70 / 23.70 GB |
| Muse 1.5 Q5_K_M (71% Q5_K, 29% Q6_K) | 19.73 -> 28.4 (+44%) | 49.5 -> 33.8 | 300/300 | 1.0e-5 / 1.5e-3 | 20.24 / 20.23 GB |
| GLM-4.7-Flash UD-Q4_K_XL (Q4_K / Q5_K experts, gathered kernels) | 50.9 -> 51.5 | 18.12 -> 18.12 | 300/300 | 1.0e-11 / 1.9e-10 | 17.38 / 17.38 GB |
| Qwen3-8B Q4_K_M (26% Q6_K by bytes) | 75.7 -> 78.1 (+3%) | 12.3 -> 11.8 | 300/300 | 2.7e-6 / 4.5e-5 | 5.09 / 5.09 GB |

The Qwen3 figures use the undisturbed runs (other agents' GPU work slowed 3 of the 6 runs to about 18 ms).
KL is not zero because the Fast tier's kernels are not the exact tier's per-element chain: Q4_K uses the bounded
per-super-block pairwise form (`|Δ_row| <= 8 * 2^-23 * ΣM_g`), Q5_K applies `fma(d * sc, q, -dmin * m)` before
`* x`, and Q6_K subtracts `32.0f` before the dot. The exact tier (`--exact`) never runs them.

## Packed weight loads in the generic T1 kernels

The 4-byte-word formats' blocks are only 4-byte aligned, so `t1_load_seg_words`, `t1_load_seg_words_shared` and
`t1_moe_load_seg_words` read `packed_uint2/4` for every `u32` format, while verbatim Q4_0 (9 words), Q8_0 (17 words), Q6_K (105 words), and
Q1_0 (9 words) and Q3_K (55 words) are 2-byte aligned and use `packed_ushort2/4` / `ushort` (`T1QRead`).
The earlier packed-load measurements used synthetic weights (cold ring, min
of 100 reps, two alternating rounds, dense Qwen3-8B shapes and 64 experts x 1536 x 2048 with 8 slots at 8 and 32
rows through `t1_moe_gguf_qmv` and the bucketed kernels): Q4_0, Q5_0, Q8_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K and MXFP4
are within +-2% on every shape (single outliers of +30 to +60% in one of two rounds were load from other processes,
absent in the repeat); no format is gated.

Q2_K and Q3_K use the generic verbatim readers over 256-weight super-blocks. Q2_K blocks are 84
bytes apart, so even a 16-byte aligned tensor has blocks that support only 4-byte loads. Q3_K
blocks are 110 bytes apart. Metal binds the tensor at a 4-byte aligned offset, then reads
individual blocks at either 2-byte alignment using the raw U16 reader. A Q3_K row or expert
split whose binding would start at +2 bytes uses a raw-bit copy. T2 outputs retain the planar
output bits. T1 stages the reconstructed f32 values into half once.

## Other Fast matvec layouts

Q8_0 uses one raw 16-bit array with 17 words per block. Its dedicated Fast matvec, residual-add,
and gated activation kernels read the scale at word 0 and the signed bytes in words 1 through 16.
See [dispatch and rounding](fp-contract/quant.md#dedicated-q8_0-and-nvfp4-fast-matvecs).

Q5_0, IQ4_NL, IQ4_XS: at parity with the reference kernel on the same shapes (Q5_0 Muse qkv 478 vs 472, down 498 vs
503, lm_head 589 vs 585; IQ4_NL 501 vs 494, 501 vs 511, 647 vs 602; IQ4_XS 469 vs 466, 472 vs 493, 608 vs 575) and
no supported model file uses them: not ported.

Q4_0: ported, see the "Q4_0" section (the decision there replaces the earlier estimate of about 4% per token for Gemma 4, which put
only 30% of GPU time in dense Q4_0 matvecs; a dense Q4_0 model such as Muse 1.5 Q4_0 puts 77% there).

MXFP4 (gpt-oss): the dense matvec is 5 to 20% behind the reference kernel (Muse qkv 474 vs 553, down 480 vs 578,
lm_head 608 vs 684; Qwen3 down 410 vs 501), but gpt-oss keeps 84% of its bytes in the expert stacks, which run the
gathered kernels (a gathered T1 kernel, not the dense matvec, would be the lever) and only the Q8_0 attention is dense:
not ported; the expert kernel is the open item.

## Q4_0

Each 32-weight block uses its original 18 bytes as nine little-endian `ushort` elements.
The first element is the F16 scale `d`. The low nibble of byte `j` holds code `j`, and
the high nibble holds code `j + 16`, for `0 <= j < 16`. A row contains `9 * (K / 32)`
elements in a raw `Dtype::F16` carrier, with the same layout for mapped and owned weights.
`k_of_qs_row` accepts complete blocks and returns `32 * (width / 9)`.

The Exact and generic Fast policies consume four codes per 32-bit word and choose the nibble
half from the element offset. Their packed loads support 2-byte-aligned block starts.
Dense and MoE Fast GEMM, including M5 and transposed products, share the 16-weight staging
routine. The pinned [Exact layout test](../crates/rustymetal/tests/quant_layouts/q40_layout.rs)
covers odd and even block counts, CPU and GPU dequantization, matmul, transpose, row slices,
and gathered experts with the original output hashes.

Fast-tier decode kernels `t1_gguf_q40_{qmv,act}` (`msl/fast/gguf_q40_t1.metal`, K a multiple of 32) use one lane per 32-element block and
`d * sum((q - 8) * x)` per block (the regrouped `sum(q * x) - 8 * sum(x)` of a first version cancelled on the massive activations of some tokens: 300-step mean KL against the exact tier 7.8e-4 instead of 1.8e-5, covered by `t1_q4_0_decode_does_not_cancel_on_a_massive_activation`). The original schedule used two output rows per simdgroup and two simdgroups, or four for fused gate/up. Single-token matvec on
the Muse 1.5 shapes before verbatim mapping (`bench_muse_decode 150 muse q4_0`, cold ring, min GPU time, GB/s; the machine was shared, so +-5%):

| shape | planar, generic T1 kernel | pair-interleaved, `t1_gguf_q40_*` |
|---|---|---|
| qkv 8704x6656 | 498 | 609 |
| o 6656x4096 | 437 | 528 |
| gate/up + act 2x19968x6656 | 597 | 674 |
| down 6656x19968 | 505 | 640 |
| lm_head 202048x6656 | 651 | 775 |

(+13 to +27%; the earlier prototype measured 591 / 520 / 678 / 625 / 777.) The current format reconstructs these dot-product groups in registers. High-nibble unpacking uses exact 0-ULP
`fma(float4(as_type<uchar4>(q[w] & 0xf0f0f0f0u)), 0.0625f, -8.0f)` (eliminating `>> 4` + separate `- 8.0f`). For large
outputs (`N >= 65536`, e.g. Gemma 4 `lm_head` `262144x2816`), `q40_schedule` selects `(3, 4)` (`t1_gguf_q40_qmv[_add]_nr3_sg4_<dt>`,
12 cols/TG, cutting TGs from 65,536 to 21,846: cold-ring M3 Ultra `[262144, 2816]` 543.7 us / 764 GB/s F32 vs 593.6 us /
700 GB/s for `(2, 2)`, and 539.4 us / 770 GB/s BF16 vs 547.1 us / 759 GB/s; 0-ULP identical to `(2, 2)` and 0 register
spills). Smaller shapes use `(2, 2)` and fused gate/up uses `(2, 4)`. The `(4, 4)` plain QMV variant is
available for direct dispatch and spill checking. `tests/fast_t1_profiled/moe_q40_and_bucket.rs` checks all 256
packed byte values against Exact in isolated unpack cases, checks `(3, 4)` against `(2, 2)` for odd `N`
and odd block count in F32, F16 and BF16, and checks fused `qmv_add` against the unfused Fast sequence.
`tests/fast_t1_gguf/gguf_core.rs` covers the original Fast Q4_0 paths.

## NVFP4, Q1_0, Q2_0 and PTQ1_0 layouts

These formats use 16-weight segments in `reference::gguf::repack` and Metal
(the policies of `gguf_fp4.metal`, `gguf_iq1.metal`, `fast/gguf_fp4_t1.metal` and
`fast/gguf_lowbit_t1.metal`; the same kernels serve dense GEMM / matvec and the gathered MoE paths):

| type (ggml id) | file block | planes in memory | per weight (file / memory) |
|---|---|---|---|
| NVFP4 (40) | 64 weights, 36 B: `d[4]` UE4M3 per 16 weights, `qs[32]` | `qs`: 8 words of nibbles in element order; `meta` (`U32 [N, 1 + K/64]`): word `0` = `f32` `row_scale_2` per row, words `1..` = packed 4-per-`u32` LE `u8` `UE4M3` block scales | 4.5 / 4.508 bits (`K=4096`) |
| Q1_0 (41) | 128 weights, 18 B: f16 `d`, 16 B of sign bits | `qs`: 9 LE `u16` words, scale then eight sign words | 1.125 / 1.125 |
| Q2_0 (42) | 64 weights, 18 B: f16 `d`, 16 B of 2-bit `q` | `qs`: 4 words (the file's bytes); `meta`: f16 `d` | 2.25 / 2.25 |
| PTQ1_0 (143) | 128 weights, 28 B: `qs[24]`, `qh[2]` base-3 digits, f16 `d` | `qs`: 8 words of 2-bit codes (the digits decoded at repack); `meta`: f16 `d` | 1.75 / 2.125 |

NVFP4 computes `kvalues_mxfp4[q] * scale` in f32, where `scale = ue4m3_to_f32(d) * row_scale_2` is computed from the two fields in `meta`.
Both products can round. Q2_0 and PTQ1_0 compute `(c - 1) * d`. Q1_0 multiplies `d` by `+1` for a set bit and `-1` otherwise. These products are exact in f32 for finite `d`.
The block tests pin agreement with ggml 1.3.0 using FNV hashes in `reference/src/gguf/tests.rs`
and `tests/gguf_quant/synthetic.rs`. See [the GGUF contract](fp-contract/quant.md).

**NVFP4 tensor scales.** The GGUF loader requires the F32 tensor `<name>.scale` (one scalar,
one value per row, or one per expert). Repacking initializes word 0 of each row to the bits of
`1.0f32` and `apply_nvfp4_scales` multiplies that word by the applicable scale. The remaining
words store four raw UE4M3 bytes per 64-weight block in little-endian order. Each row occupies
`(4.5 * K + 32)` bits across both planes, or about 4.508 bits per weight at `K = 4096`.
Both Exact and Fast read these planes directly. The dedicated Fast matvec decodes E2M1 pairs
into `half2` values scaled by `2^-15`, computes each 16-weight activation dot, and uses safe math
to multiply the dot by `ftz(ue4m3(d) * row_scale_2) * 32768.0f`.
See [dispatch and rounding](fp-contract/quant.md#dedicated-q8_0-and-nvfp4-fast-matvecs).
The runtime does not read `<name>.input_scale`.
Loaders that rebuild expert stacks from raw rows (fused
`gate_up`, split experts, MiniCPM5's `attn_q` + `attn_gate`) refuse an NVFP4 tensor instead of dropping its scale; a per-row scale vector on rows the loader reorders (Llama / Nanbeige un-permuted `attn_q` / `attn_k`, Qwen3.5 un-tiled rows, pieces of a stacked tensor) is refused too (a scalar is fine), and so is an NVFP4 Gemma 4 `ffn_down_exps` (its own `.scale` is the model's down-projection scale).

**Verbatim Q1_0.** Each 128-weight block occupies 18 bytes, down from 34 bytes in the expanded
layout (47.06% less). The F16 carrier has shape `[N, 9 * (K / 128)]`. Both QS and META bind
the same buffer. Aligned file windows map in place, and Class 1 SSD offload reads directly
into the arena. Odd row prefixes that would put a binding at a 2-byte offset use an aligned copy.
`tests/quant_layouts/q10_layout.rs` pins every Exact consumer (dequantise, matmul, slice, gather,
fused stack, transposed VJP, gathered experts, and expert splits) on CPU and GPU against the
planar baseline hashes.

The following historical decode measurements used the expanded Q1_0 layout and predate compact
NVFP4 metadata and its dedicated matvec. The 2026-12-20 run of `bench_muse_decode 80 qwen3 FMT` used Qwen3-8B
shapes, Fast tier, F32 activations, and cold weights. The table reports minimum GPU microseconds
over 80 repetitions on a shared M3 Ultra.

| format | qkv 6144x4096 | o 4096x4096 | gate/up+act 2x12288x4096 | down 4096x12288 | lm_head 151936x4096 |
|---|---|---|---|---|---|
| Q4_0 (interleaved) | 45.8 | 21.5 | 89.1 | 61.1 | 468.4 |
| MXFP4 | 57.7 | 25.6 | 157.2 | 110.3 | 550.2 |
| NVFP4 | 59.7 | 43.7 | 156.6 | 109.8 | 647.3 |
| Q2_0 | 34.4 | 44.5 | 195.4 | 116.0 | 610.6 |
| Q1_0 | 59.1 | 25.5 | 113.5 | 67.0 | 610.4 |
| PTQ1_0 | 58.3 | 44.5 | 113.0 | 67.1 | 610.7 |

**Dedicated NVFP4 decode.** The locked `bench_muse_decode 80 qwen3 nvfp4` sweep on M3 Ultra
compared schedules at `4096 <= N < 65536` with the factored matvec from `259a17d4a769`.
Times are minimum GPU microseconds over 80 repetitions with F32 activations and cold weights.

| Qwen3 projection | `(4, 2)` baseline | `(2, 2)` selected | `(3, 4)` |
|---|---:|---:|---:|
| qkv 6144x4096 | 35.7 | 24.3 | 25.3 |
| o 4096x4096 | 18.2 | 17.3 | 18.5 |
| gate/up+act 2x12288x4096 | 83.7 | 82.6 | 82.4 |
| down 4096x12288 | 45.0 | 44.1 | 46.0 |
| lm_head 151936x4096 | 447.1 | 446.0 | 447.8 |
| 36-layer weighted total | 7,020.7 | 6,504.8 | 6,647.0 |

The weighted total counts each layer projection 36 times and `lm_head` once. The selected
`(2, 2)` schedule reduces this total by 7.3%. NVFP4 `qmv` and `qmv_add` use `(2, 2)` below
`N = 65536` and `(3, 4)` at and above that boundary. Fused `act` uses `(2, 4)` at every width.

Prefill goes through the fused `simdgroup_matrix` GEMM (`t1_gguf_mm*_{nvfp4,q1_0,q2_0,ptq1_0}`), within the
tolerance of the exact tier (`tests/fast_t1_gguf/gguf_core.rs`); the decode kernels do not regroup `sum(q x) - c sum(x)`, so a
massive activation does not cancel (`t1_new_formats_decode_does_not_cancel_on_a_massive_activation`).

**Real files** (12 chunks x 512 tokens of `corpus.txt`, KLD against the reference's logits of the same file, Fast / Exact):
see [QUANT_MATRIX.md](QUANT_MATRIX.md). Files with `prism.hadamard.*` metadata (Hadamard-folded weights: the input is rotated
before the matmul) are refused at load; they would otherwise run as a different, broken model.
