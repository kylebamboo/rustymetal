# FP Contract: Exact, Flash & MLA Attention

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## CUDA Exact attention

Default SDPA follows the reference dot, rounded scale multiply, rounded mask add,
fixed softmax tree, probability storage roundtrip, and ascending probability-value
chain. GQA maps a query head to `h / (H / Hkv)`. Retain full key chains, including
masked nonfinite operands, and validate widened position arithmetic before dispatch.
Zero keys produce +0 in the default path. Fully masked, nonempty rows produce NaN.
CUDA uses the staged scores, softmax and PV path for in-cap decode and prefill.
Each PV output uses a scalar ascending FMA chain. The staged path reuses its score
scratch in row passes and admits F32 queries over F16 or BF16 KV.

Opt-in Flash keeps absolute key positions in its 32-lane reductions, 128-key
segments and ascending partial merges. The running maximum, denominator, and
output numerator stay F32 through the final divide. Masked keys skip dot and PV.
Empty and negative-infinity blocks follow the reference skip rules. A fully
invisible row divides zero by zero. CUDA Flash requires Q, K, and V to have the
same dtype. F32 Q over 16-bit KV fails with
`CUDA Exact kernel layout is unsupported: cuda_flash_f32`. Flash retains the
BidirectionalWindow refusal.

## Attention (`reference::attention` ↔ `attention.metal`)

Fused attention is *defined* as the unfused graph `softmax((q @ kᵀ) * scale + mask) @ v`, op for op,
including every intermediate rounding R = store-then-load in the dtype:

- `s_j = R(dot_chain_d(q, k_j))`, then `s_j = R(s_j * R(scale))`, then (masked modes) `s_j = R(s_j + mask_j)`
  with `mask_j ∈ {+0, -inf}`.
- `p = R(softmax_row(s))`: fixed-tree max with bit-flush, exp, fixed-tree sum, divide.
- `o_d = dot_chain_j(p_j, v_jd)` in key order, stored once.
- All keys are visible with `AttnMask::None`. With `Causal`, key j is visible to query i iff
  `j <= offset + i` and, for window w > 0, `(offset + i) - j < w`. With `BidirectionalWindow`,
  visibility is `abs(i - j) <= half_window`. A fully masked row is NaN. Tk = 0 gives +0.
- Kernels (any schedule must give exactly the bits above):
  - Decode (few query rows): three stages, scores, then the softmax tree, then P @ V with each output one chain
    in key order.
  - Prefill: query rows in chunks, also in three stages: scores via the tiled matmul (then the scale and mask
    roundings), the unchanged softmax tree, and P @ V via the tiled matmul.
  - Causal skip: when a GPU-side check proves Q, K and V finite and no dot product can overflow, every masked
    score is exactly -inf. Fully masked tiles are then not computed, softmax stops at the query's position, and
    P @ V chains stop at the last visible key. Each skipped term changes nothing exactly, except that a chain
    ending at -0 becomes +0 when a skipped value has a clear sign bit, as the full chain would; the kernel applies
    that correction. When the check fails, nothing is skipped.
  - Decode scratch is bounded: rows run in passes under a fixed cap, and a row past the cap runs the single-pass
    fused kernel (which also serves Tk = 0): [FP_CONTRACT_ATTENTION_SCRATCH.md](../FP_CONTRACT_ATTENTION_SCRATCH.md).
  - GQA maps query head h to kv head `h / (H / Hkv)`.
- Evidence: `rustymetal/tests/attention_cfg/attention.rs`. Fused == unfused graph == CPU stream in f32/f16/bf16 (and
  f32 over 16-bit KV stores), for no mask, causal, KV-cache offsets, sliding windows (including
  256-aligned zero-copy SWA window views in `KvCache::attend_window`), GQA/MQA, Tk crossing
  256-key blocks, D up to 512, fully masked rows and inputs at odd offsets. Dropping the rounding
  of p is detected.

For Inkling 2’s Exact tiled relative-sink attention, see the
[visible key, softmax and ring indexing contract](../FP_CONTRACT_INKLING2.md#2-per-head-l2_clip-log-scale-tau-relative-position-bias-and-dynamic-sinks).

### CPU query-row scheduling

On CPU, `Prim::Attention` and `Prim::FlashAttention` gather and widen Q/K/V to row-major f32
on the caller before scheduling. The ring-free CPU fallback for `Prim::FastFlashAttention` also
uses the Flash scheduler when Q/K and V have the same head width. Its asymmetric-width branch
computes rows serially.

Each lane computes a contiguous range of complete rows in batch–head–query order, using each
row's original query position and GQA head. The caller computes the first range. The other lanes
are scoped workers, and any extra rows go to the first lanes, one per lane. Worker counts and
chunk boundaries preserve the exact stored bits, including signed zeros, subnormals and canonical
NaNs. Default attention retains all score and value terms, including masked positions, and returns
`+0` for empty keys. Exact Flash excludes masked keys from the dot products and value accumulation,
merges 128-key segments in ascending order and returns canonical NaN for empty keys.

Zero head width yields an empty output. Calls with fewer than two rows, zero keys, or fewer than
262,144 estimated work units run serially. The estimate is `B * H * Tq` times the per-row
work, using saturating arithmetic.

- Default attention uses `2 * Tk * D` per row.
- Flash uses `Tk + 2 * D * visible_upper` per row. The visibility bound is `Tk` for no mask and
  for bidirectional windows on the Fast CPU fallback. For causal attention it is
  `min(Tk, offset + Tq)`, capped at `window` when `window > 0`.

Eligible calls use the minimum of eight lanes, the available CPU count, the row count, and
`floor(total_work / 131_072)`, with at least one lane. If a worker cannot start, the scope joins
any started workers, discards the partial output and retries the whole call serially without logging.
A worker panic propagates. Output is returned only after successful completion.
[CPU parity and fallback tests](../../crates/rustymetal/src/eval/cpu_attention/tests.rs)

## Flash attention (opt-in; `reference::flash_attention` ↔ `flash_attention.metal`)

An **opt-in** attention mode (`AttnImpl::Flash`, `generate --attn flash`). It is never the default, and the
default (exact) attention above is unchanged. Flash attention is **its own numerical definition**: an online
softmax over fixed key blocks and fixed key segments, pinned below. GPU == CPU bit for bit (T2) and
deterministic, but its results differ from default attention by rounding. In the contract's sense it is a
**different model**: outputs, logits and tokens are compared with default attention only for closeness.
Over a window/sinks or quantised KV cache, flash has its own pinned definitions (one per combination):
[FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md).

Notation: `R(x)` = store-then-load in the activation dtype. `+ · fma` are `reference::ops`; `exp` is the owned
`exp_f32`; `max` is the selection max of "Reductions" (operands flushed by bits, NaN wins canonically, +0 beats
−0; commutative and associative, so its evaluation order never matters). All state is f32.

Constants: **block** B = 32 keys, **segment** S = 128 keys (4 blocks). Block β holds keys `32β .. min(32β+32, Tk)`,
segment σ holds blocks `4σ .. 4σ+3`. Both are processed in ascending key order.

Per query row (b, h, i), with KV head `h / (H / Hkv)` (GQA), every key is visible without a mask.
With a causal mask, key j is visible iff `j ≤ offset + i` and, with window w > 0,
`offset + i − j < w`. `Array::try_flash_attention` returns `Error::Unsupported` for
`AttnMask::BidirectionalWindow` on both CPU and GPU.

1. **Scores.** Visible key j: `s_j = R(dot_chain_d(q, k_j))`, `s_j = R(s_j · R(scale))`, and in masked modes
   `s_j = R(s_j + (+0))`, then flushed by bits (the default's rounding sequence for a visible key). A key that
   is not visible is *excluded*: `s_j = −inf`, and its dot product is never computed. (Default attention
   computes `R(s_j + −inf)` instead; the two differ only when `R(s_j · scale)` is +inf or NaN, where the
   default yields NaN.)
2. **Segment partial** (m, l, o_d), from (−inf, +0, +0). For each block β of the segment, in order:
   1. `m_b = max_j s_j` over the block's keys (padding lanes j ≥ Tk hold −inf).
   2. If `m_b = −inf` (no visible key, or every score −inf) the block is **skipped**: the state is unchanged.
   3. `m' = max(m, m_b)`.
   4. `α = exp(m − m')`. On the first contributing block m = −inf, so `m − m' = −inf` and α = +0 (also when
      m' = +inf); a NaN m' gives α = NaN.
   5. `p_j = exp(s_j − m')` for every key of the block (a masked key gives exp(−inf) = +0). p is f32, never
      rounded to the dtype.
   6. `σ_b` = 32-lane xor butterfly sum: lane t holds `p_{32β+t}` (+0 for j ≥ Tk); for off = 16, 8, 4, 2, 1:
      `v[t] = v[t] + v[t ^ off]`; σ_b = v[0] (every lane holds the same value, since + is commutative).
   7. `l = fma(l, α, σ_b)`.
   8. For each output dimension d: `c = o_d · α`, then one FMA chain over the block's **visible** keys in
      ascending order, `c = fma(p_j, v_jd, c)`; `o_d = c`. (Masked keys have p_j = +0 but are not chained, so a
      row's result depends only on its visible keys and their positions: a cached decode step equals the
      matching prefill row bit for bit, and inf/NaN in a masked key's v never reaches the output.)
   9. `m = m'`.
3. **Segment combine** (M, L, O_d), from (−inf, +0, +0). For each segment σ in ascending order, with partial
   (m, l, o): if `m = −inf` it is skipped; otherwise `M' = max(M, m)`, `a = exp(M − M')`, `c = exp(m − M')`,
   `L = fma(L, a, l · c)`, `O_d = fma(O_d, a, o_d · c)`, `M = M'`.
4. **Output.** `y_d = store(O_d / L)`: one f32 division (rounded once), then one store in the activation dtype
   (RNE, canonical NaN).

Special cases (all follow from the steps; none is a separate rule except the two skips):
- A row with no contributing block (fully masked, Tk = 0, or every visible score −inf): L = +0, O = +0, so
  `y = 0/0 = NaN`, as a fully masked row is NaN in default attention. (Default attention gives +0 for Tk = 0.)
- A NaN score makes that block's m_b NaN and the whole row NaN. A +inf score makes `p_j = exp(inf − inf) = NaN`
  and the row NaN (default attention: also NaN).
- Large finite scores never overflow: every exp argument is `≤ 0` (`s_j ≤ m'`, `m ≤ m'`).
- Tk not a multiple of 32 or 128: the last block and segment are partial (padding as in 2.1 and 2.6; the
  chains of 2.8 stop at Tk).
- inf or NaN in a visible key's v affect only the dimensions they touch, through the FMA chains
  (`fma(+0, inf, c) = NaN` even when that key's p underflowed to +0).

Kernels (each evaluates exactly the ops above, in the same order per row):
- **Decode** (Tq ≤ 4): one 128-thread threadgroup per (b, kv head, segment, R ≤ 8 rows of the GQA group);
  the group's query heads share each K/V read. Thread t computes key t's scores for all R rows (one dot chain
  each) into threadgroup memory; one simdgroup per row runs steps 2.1–2.7 (lane = key); thread t then runs
  the chains of 2.8 for dims t + 128c of all rows (c < DC; DC = 1, 2, 4 for D ≤ 128, 256, 512). Partials (m, l, o) are written as exact f32; a
  combine kernel (one thread per row and dimension) runs steps 3 and 4. With a single segment the decode
  kernel applies steps 3–4 itself.
- **Prefill** (Tq > 4): one threadgroup of 256 threads (128 for f32, D ≤ 128) per (b, kv head, 16
  rows). A thread runs 4 or 8 score chains (4 rows × 1 or 2 keys) and 8 or 16 value chains (2 or 4
  rows × 4 dims) over 64-key segment chunks, step 3 in registers. Head dims 257 to 512: 8 rows of 256
  threads over one 128-key chunk per segment (a 16-row q tile of 512 dims would fill the 32 KiB of
  threadgroup memory alone; [FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md), "Head dims above 256"). Segments no row of the threadgroup sees (m = −inf for every
  row: step 3 skips them) are not run.
- Autodiff through flash attention is refused (`Error::Unsupported`) in v1: training uses default attention.
- Shapes: D ≤ 512 (`flash::MAX_D`); the tile is a schedule choice, so every D has the same definition.
- Evidence: `rustymetal/tests/attention_fast/flash_attention.rs`. GPU == CPU on random and adversarial inputs (−inf masks, NaN
  and inf in q/k/v, scores up to 1e30, Tk = 1 and Tk off the 32/128 grid, GQA/MQA, sliding windows, cache
  offsets, f32/f16/bf16, both schedules, D up to 512 including 257, 300, 384, 510); both equal an independent hand-written oracle of the steps above;
  a decode row equals the matching prefill row, and a model's cached decode equals its prefill; mutants of
  the oracle (block order reversed, `l·α + σ` rounded twice instead of one fma, the rescale applied after
  the block's chain instead of before it, block size 16 or 64, segment size 256, the final division dropped)
  are each detected. Flash vs default attention is checked for closeness
  only.

## Fast QKV RMSNorm, RoPE, and transpose

`Prim::FastQkvRmsNormRope` dispatches `t1_qkv_rms_norm_rope_<dt>_<wt>` with one 32-lane SIMD
group per batch, token, and head. It returns Q/K/V views of one head-major output
`[B, H_q + H_k + H_v, T, D]`. Inputs are rank 3, with matching batch and sequence dimensions
and projection widths divisible by even `D` in `2..=512`. Activations share a dtype, and Q/K norm
weights share a dtype independently. Both use F32, F16, or BF16. Cosine and sine tables are F32
`[T, rotary_dim / 2]` with `rotary_dim <= D`. Epsilons must be finite.
See [the validator and encoder](../../crates/rustymetal/src/eval/fast_qkv_rope.rs).

- In safe math with contraction disabled, each F32 square rounds separately. An exponent-zero
  square becomes `+0.0` before lane accumulation and `simd_sum`. The usual inverse norm is
  `rsqrt(sum / D + eps)`. A NaN input or sum makes the entire normalized head canonical NaN.
  An infinite input or sum in the absence of NaN selects a zero inverse norm. Infinite input
  components then become canonical NaN, while finite components still go through the multiply
  by the zero inverse and their norm weight. NaN weights and NaN arithmetic results also
  canonicalize.
- The kernel multiplies `(x * inv) * weight` in F32. Each rotated pair rounds to the activation
  dtype before the F32 rotation, with split-half or interleaved pairing. NaN in either rounded
  member or in either table entry makes both rotated members canonical NaN. The final store
  uses `t1_store_exact`. V with unit RMSNorm uses weight one and skips rotation. Raw V uses a
  bit-copy transpose, preserving signed zeros and special-value payloads.
  [Metal implementation](../../crates/kernels/src/msl/fast/qkv_norm_rope_t1.metal)
- Model dispatch requires Fast GPU execution, enabled Fast fusion, eligible inputs, and
  `T >= T1_QKV_NORM_ROPE_MIN_T` (`2`). Shorter sequences use the unfused preparation path.
  The direct `Array::try_fast_qkv_rms_norm_rope` builder accepts `T = 1` for otherwise
  eligible inputs. The generic attention path also requires Q and K norms, no output gate,
  no active sparse sealed KV step (`!cache.dyadic_step(t)`), and no query temperature. Gemma 4 disables this fusion for pre-MLP probes. Its shared-KV
  layers fuse Q only, and its non-shared layers fuse Q/K plus unit V RMSNorm.
  The uncached generic decoder also uses eligible Fast QKV preparation and residual
  fusions. Its attention still calls `AttnImpl::Exact`. Generic activation checkpoint
  replay disables those Fast fusions.
  [Uncached decoder and replay](../../crates/rustymetal/src/checkpoint.rs) ·
  [Generic model](../../crates/rustymetal/src/nn/model.rs) · [Gemma 4](../../crates/rustymetal/src/gemma4.rs)
- The finite-value parity tests use `abs(got - ref) <= tol + tol * abs(ref)` with `tol`
  equal to `1e-4` for F32, `3e-3` for F16, and `1.5e-2` for BF16. They also check same-schedule
  bit repeats, strided views, FTZ squares, and special-value isolation.
  [QKV fusion tests](../../crates/rustymetal/tests/fast_qkv_rmsnorm_rope.rs)

## Fast flash prefill at D = 72

Symmetric Fast flash prefill supports head dimensions `64, 72, 128, 256, 512` on eligible
GPU inputs with `Tq >= 16` and `simdgroup_f16_f32`. The D = 72 specialization uses
`t1_attn_flash_prefill_d72_{f32,f16,bf16,f32_kvf16,f32_kvbf16}`. Each threadgroup uses
128 threads, 32 query rows, and 16 key/value rows. Q and the shared K/V tile have an
80-half row stride and occupy 7,680 bytes together. Each head row spans nine 8-wide
matrix fragments. The kernel reuses the K/V tile for F32 epilogue scratch after all
simdgroups finish reading V. The T1 split-K decode path supports dimensions
`64, 128, 256, 512`.

The T1 schedule stages Q, K, and V in `half`. It visits 16-key tiles in ascending
key order and accumulates each tile's Q·K scores in F32 across the nine head
fragments in order. It scales visible scores by `scale * log2(e)` and runs F32
online softmax with `fast::exp2`. When the running maximum changes, the kernel
rescales the normalizer and the output accumulator to the new maximum. Masked
entries contribute zero probability. Each probability contributes to the F32
normalizer before rounding to `half` for the P·V MMA, whose output accumulator
stays in F32. The epilogue reduces the row normalizer across four lanes, divides
the output accumulator by it when positive, and stores in the query dtype. A
fully masked row in the T1 kernel stores the F32 qNaN sentinel `0x7fc00000`
converted to the query dtype. With a bidirectional window and zero key rows,
dispatch uses Exact attention, which writes positive zero.

The finite-value regressions against Exact attention use
`abs(got - ref) <= tol + tol * abs(ref)`, with `tol` equal to `3e-3`, `4e-3`,
and `2e-2` for the tested F32, F16, and BF16 KV cases, respectively. The
padded-KV bidirectional-window test checks `3e-3` maximum absolute error on
visible rows and NaN on fully masked rows. That test also checks 0-ULP repeats
of the same T1 dispatch. The short-query tests check bit identity with the
selected T2 fallback (Flash for unmasked or causal, Exact for bidirectional
windows). The empty bidirectional-key test checks bit identity with Exact and
pins positive-zero bits.

[GPU dispatch](../../crates/rustymetal/src/eval/fast_attn.rs) ·
[Metal kernel](../../crates/kernels/src/msl/fast/flash_attn_t1.metal) ·
[Regression tests](../../crates/rustymetal/tests/attention_fast/flash_d72.rs)

## Fast flash decode split count

The single-query-per-group path in `fast_attn::encode_flash_decode` uses
`rows = B * H * Tq` and `vis_est = min(Tk, window)` for a positive window, or `Tk`
otherwise. The multi-query path can take precedence. The split-count helper uses
`min_keys = 16` for `D == 512 && rows <= 16` and `64` otherwise.
The count is `clamp(vis_est / min_keys, 1, clamp(ceil(target_tgs / max(rows, 1)), 2, 32))`,
with integer division for `vis_est / min_keys`. The active
`flash_decode_splitk_target_tgs` is 256 by default and accepts 128–512 inclusive.
An ungated one-split launch writes output directly without partials or a reducer. Gated decode
uses the reducer even with one split. See the [Fast dispatch thresholds](../FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact).

## Fast multi-query flash decode

- For nonempty GPU dispatches, profiling reports `t1_flash_attn` for a T1 dispatch from
  `Prim::FastFlashAttention` and `t1_flash_attn_t2_fallback` when that primitive
  encodes a T2 path. The encoder records fallback after dispatch selection for
  unsupported K/V strides, and when prefill falls through its capability, shape,
  or query-length checks. [GPU dispatch](../../crates/rustymetal/src/eval/fast_attn.rs) ·
  [Profile labels](../../crates/rustymetal/src/eval/profile.rs)
- `Prim::FastFlashAttention` can dispatch `t1_attn_flash_decode_mq_d{D}_{dt}` for
  dense ungated symmetric decode with `Tq in 2..=15`, `Tk > 0`, a common K/V head
  stride, `D in {64, 128, 256, 512}`, nonzero `B`, `H` and `Hkv`, `H % Hkv == 0`,
  and `B * Hkv <= 65535`. A missing multi-query decode pipeline or one unable to run
  128 threads within 32 KiB of threadgroup memory falls back to the existing decode
  schedule.
- Each threadgroup owns one KV head, one key split, and up to four contiguous
  `(query head within the GQA group, query index)` rows (two for `D = 512`).
  The core window is visible to every active row. At the boundaries, each row
  admits its own visible keys before score or value accumulation. A NaN in a
  masked key or value cannot affect that row.
- With `RT` rows per tile, the base threadgroup count is
  `groups = B * Hkv * ceil((H / Hkv) * Tq / RT)`. The split count is
  `clamp(floor(vis_est / min_keys), 1, clamp(floor(target_tgs / max(groups, 1)), 2, 32))`.
  Here `min_keys = 16` for `D == 512 && groups <= 16` and `64` otherwise.
- With wrapped dense SWA, the encoder takes `Tk = offset + Tq`. Visibility and split bounds
  are logical, and K/V loads map retained position `j` to `j % ring`.
  [Model-defined SWA rings](kvcache.md#model-defined-swa-rings)
- One split writes the normalized output directly. Multiple splits write
  `f32 (m, l, O[0..D])` and use `t1_attn_flash_decode_reduce`. The reducer checks
  raw f32 bits for NaNs in the split max and normalizer before testing `l > 0`.
  An empty row or a poisoned score yields a row of canonical quiet NaNs.
  A visible NaN confined to one value column poisons that output element.
  Canonical stores use `t1_store_exact` (`F32 0x7fc00000`, `F16 0x7e00`, `BF16 0x7fc0`).
- [Single-pass verify tests](../../crates/rustymetal/tests/single_pass_verify_kv.rs)
  cover tolerance against Exact, repeat determinism, unaligned views, causal and
  sliding-window NaN isolation, and direct and multi-split empty windows.

## Multi-head latent attention (MLA)

- **Exact CPU views.** `run_mla_cpu` reads the half-open element range `[offset, offset + size)`
  independently for contiguous Q and latent KV, then widens both inputs for `reference::mla::mla_attention`.
  This also covers contiguous batch slices with nonzero storage offsets.
- **Fast split-K partials (`t1_attn_mla_splitk`).** Both the vector and scalar paths start each lane's
  `nan_max` at zero. For each visible key they take the unsigned maximum of `nan_max` and the
  sign-cleared f32 bits (`bits & 0x7fffffff`) of the lane-local dot before `simd_sum`, the scaled
  score, and the updated softmax normalizer. After the loop, `nan_max > 0x7f800000` detects a NaN
  even if later keys were finite. A NaN in the RoPE tail can enter through the dot because it uses
  all `Dk` columns. The value accumulator uses the first `Dv` columns. In causal mode each query
  reads keys up to the exclusive bound `min(Tk, offset + query_index + 1)`.
- **Fast split-K simdgroup merge.** The lane check also covers the final local max, normalizer,
  and in-range output accumulators. A simdgroup with any flagged lane writes quiet NaNs for its
  max, normalizer, and output. The merge checks max and normalizer inputs and results for NaNs,
  and checks each merged output accumulator after folding the four simdgroup contributions with
  `fma`. A detected NaN marks the entire split partial `[m, l, o[Dv]]` with quiet NaNs.
- **Fast split-K reducer.** `t1_attn_mla_reduce` checks every split's max and normalizer for NaN
  before applying the `l > 0` filter. A NaN in either field makes every output dimension in the
  row a canonical quiet NaN. Otherwise an invalid normalization (`l_tot <= 0` or NaN), a NaN in
  the combined output accumulator, or a NaN quotient emits a canonical quiet NaN for the affected
  element through `t1_store_exact` (`F32 0x7fc00000`, `F16 0x7e00`, `BF16 0x7fc0`).
- **Regression coverage.** [`mla_decode_splitk.rs`](../../crates/rustymetal/tests/attention_fast/mla_decode_splitk.rs)
  checks a negative NaN in the RoPE tail followed by finite keys in both paths, canonical F16 and
  BF16 output bits in both paths, and a finite control with the NaN beyond the causal bound.

- **Fast matrix decode (`t1_attn_mla_decode_mm_*`).** Eligible `Tq in 1..=4` calls
  tile eight flattened `(head, query index)` rows per key split. Under a causal mask,
  Phase A processes keys common to all query rows through the exclusive bound
  `min(k_hi, offset + 1)`. Phase B handles at most three diagonal keys and uses a
  separate causal bound for each row. A device and threadgroup memory barrier orders
  Phase A's partial stores before Phase B reads them. The shared `t1_attn_mla_reduce`
  combines splits. [Single-pass verify tests](../../crates/rustymetal/tests/single_pass_verify_kv.rs)
  cover Phase A empty at a split boundary and causal isolation for NaNs in both
  value columns and the RoPE tail. See [Fast-mode eligibility](../FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact).

## Fast Split-K Radix-Trunk MMA (`radix_trunk_t1.metal`, T1 only)

- **Scope (`Slice 3a`).** Applies only to `ExecMode::Fast` on GPU for full-history native-`F16` GQA
  caches (`window == 0`, `k_start == 0 && k_end >= trunk_len`, `D in {64, 128, 256}`, `Q in {F16, F32}`,
  `trunk_len >= 128`, `2 <= B <= 16` slots with the same trunk view, including its logical length,
  and `G = sum_s m_s * gqa_ratio >= 16`). This grouped path builds
  `Prim::FastRadixTrunkDecodeBatch` with `use_mma = true`. Eligible spans routed through per-slot
  attention use the two-segment fallback (`use_mma = false`) for `t <= 32`, which reads the trunk
  in place and does not increment `radix_trunk_mma_dispatches_total`. Longer spans on that per-slot
  path materialize `[trunk, tail]` for tiled T1 flash prefill. T2 reassembles the raw bits in
  absolute key order and runs the configured full-cache attention (0-ULP in the Exact test at
  `trunk_len = 513`).
- **Split count.** With `g_tiles = ceil(G / 16)` and `base = max(1, H_kv * g_tiles)`, the MMA
  trunk split count is `min(max(clamp(ceil(64 / base), 1, 16), min_splits), clamp(ceil(trunk_len / 32), 1, 32))`,
  where `min_splits = 2` at `trunk_len >= 512` and `1` otherwise. Trunk splits precede tail splits.
- **Range preservation & staging.** `t1_attn_radix_trunk_mm` stages `Q` in its native dtype (`half` for
  `f16`, `float` for `f32_kvf16` so `F32` queries are never narrowed to `half`), `K` and `V` in native
  `half`, and probabilities `P` in `float` through `alignas(16)` bounds-checked threadgroup SRAM
  (zero-padding `g >= G` and `k >= k_hi`; masking padded scores to `-inf`).
- **Base-`e` partial ABI & raw-bit NaN merge.** Both `t1_attn_radix_trunk_mm` and `t1_attn_radix_trunk_seg`
  always emit base-`e` unnormalized `f32 (m, l, O[0..D])` partials into `[rows, splits_total, D + 2]`
  (never direct-writing normalized output even for 1 split). Every visible score is checked via raw-bit
  NaN/pos-inf predicates (`(bits & 0x7fffffff) > 0x7f800000` / `bits == 0x7f800000`, never `isnan()` under
  `math_mode(fast)`), writing row-wide `(qNaN, qNaN)` on poison, `(-inf, +0.0)` on truly empty splits
  (`k_lo >= k_hi`), and `(-inf, -0.0)` on non-empty splits whose visible keys all scored `-inf` (so
  merge still checks initialized `O[d]` for visible `0 * NaN` / `0 * Inf` poison). Non-finite visible `V`
  entries (`(bits & 0x7f800000) == 0x7f800000`, including on visible `-inf`-score keys) poison only their
  own output column without altering split-wide `(m, l)` or finite sibling columns.
  `t1_attn_radix_trunk_merge` folds splits `0 .. splits_total - 1` in deterministic ascending order:
  1. Check `m` and `l` for NaN.
  2. Skip truly empty splits (`m == -inf && bits(l) == 0x00000000`) without reading `O`; for non-empty
     all-`-inf`-score splits (`m == -inf && bits(l) == 0x80000000`), check `O[d]` for raw-bit
     non-finiteness before skipping.
  3. Reject `m == +inf`, `l < 0`, or raw-bit non-finite `O[d]`. Initialise `(m_acc, l_acc, o_acc)`
     directly from the first usable partial. For subsequent partials, update
     `m_new = (ms > m_acc) ? ms : m_acc`,
     `alpha = (m_acc == m_new) ? 1.0 : fast::exp(m_acc - m_new)`,
     `beta = (ms == m_new) ? 1.0 : fast::exp(ms - m_new)`,
     `l_acc = fma(l_acc, alpha, ls * beta)`, `o_acc = fma(o_acc, alpha, os * beta)`.
  4. Emit canonical `qNaN` (`0x7fc00000` / `0x7e00`) on poison, no usable partial, non-positive
     `l_acc`, or raw-bit non-finite `l_acc`, `o_acc`, or `o_acc / l_acc`. Otherwise store the
     quotient via one `t1_store_exact<QT>` conversion.
- **Evidence.** [`fast_t1_radix_trunk/main.rs`](../../crates/rustymetal/tests/fast_t1_radix_trunk/main.rs) &
  [`fast_t1_radix_trunk/edge_cases.rs`](../../crates/rustymetal/tests/fast_t1_radix_trunk/edge_cases.rs)
  (`check_close` `4e-3` abs/rel vs Exact & unshared T1 across `B in {2,4,8,16}`, `trunk_len in {128,513,2048}`,
  `tail_len in {0,1,17,64}`, `D in {64,128,256}`, GQA `{1,4,8}`, `G = 17`, mixed batches, independent
  `reference::ops` merge oracle, raw-bit `0x7fc00000`/`0x7e00` NaN and `±Inf` propagation on `col 0` and
  sibling columns, invisible future poison immunity, 5-row zero-copy segment fallback, `Exact` `0-ULP` at
  seam `513`, public `stores()`/`planes()` logical full-store parity, and 8-slot dedup/zero-leak + split-KV
  lifecycle proofs).
