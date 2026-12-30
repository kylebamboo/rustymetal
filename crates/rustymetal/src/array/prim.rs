//! Graph primitive definitions (`Prim`, `ReduceOp`) for lazy [`super::Array`] nodes.

use reference::attention::Mask as AttnMask;
use reference::elementwise::{BinaryOp, CompareOp, UnaryOp};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Prim {
    Binary(BinaryOp),
    Unary(UnaryOp),
    /// Materialise a strided input as a contiguous array (bit copy).
    Copy,
    /// Convert the input to the node's dtype (exact widen, RNE narrow).
    Cast,
    /// Reduce the last axis of a row-major input (fixed reduction tree).
    Reduce(ReduceOp),
    /// Softmax over the last axis of a row-major input.
    Softmax,
    /// RMSNorm over the last axis; inputs [x, weight].
    RmsNorm { eps_bits: u32 },
    /// LayerNorm over the last axis; inputs [x, weight, bias].
    LayerNorm { eps_bits: u32 },
    /// Comparison of two float inputs (broadcast) -> u32 0/1.
    Compare(CompareOp),
    /// Selection; inputs [cond u32, a, b] (broadcast); bit move.
    Where,
    /// Gather along the last axis; inputs [x [rows, v] row-major, idx u32 [rows] row-major].
    TakeAlongLast,
    /// Row scatter-add; inputs [base [v, d], idx u32 [n], src [n, d]], all row-major.
    ScatterAddRows,
    /// VJP placement of take_along_last; inputs [g [rows], idx u32 [rows]] -> [rows, v].
    ScatterAlongLast { v: usize },
    /// Fused SwiGLU; inputs [gate, up], same shape and dtype, row-major.
    SwiGlu,
    /// Fast decode adapter bank: immutable base, input, packed A/B, step and projection metadata.
    LoraMoeBankAdd,
    /// `dest` with `src` written at `at` along `axis`; inputs [dest, src]. May reuse dest's
    /// buffer in place when nothing else can observe it (see `Array::write_slice`).
    WriteSlice { axis: usize, at: usize },
    /// Concatenate inputs along `axis` (bit copies into one contiguous output).
    Concat { axis: usize },
    /// Row gather; inputs [table [V, D] row-major, indices (u32, row-major)].
    TakeRows,
    /// Rotary embedding; inputs [x row-major [.., T, D], cos [T, dims/2] f32, sin [T, dims/2] f32].
    Rope { traditional: bool },
    /// Fused attention; inputs [q [B,H,Tq,D], k [B,Hkv,Tk,D], v [B,Hkv,Tk,D]], row-major.
    Attention { scale_bits: u32, mask: AttnMask },
    /// Opt-in flash attention (`crate::flash`); inputs as `Attention`.
    FlashAttention { scale_bits: u32, mask: AttnMask },
    /// Dequantise; inputs [wq U32 [N, K*bits/32], scales [N, K/G], biases [N, K/G]] -> [N, K].
    Dequantize { group: u32, bits: u32 },
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, wq, scales, biases].
    QMatmul { group: u32, bits: u32 },
    /// g [.., M, N] @ dequantize(W [N, K]) (`SEG = 0` VJP); inputs [g view, wq, scales, biases].
    QMatmulT { group: u32, bits: u32 },
    /// GGUF dequantise; inputs [qs U32 [N, K/per_word], meta [N, ..]] -> [N, K] (node dtype).
    GgufDequantize(reference::gguf::GgufFormat),
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, qs, meta].
    GgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast GGUF matmul (`ExecMode::Fast`, `simdgroup_matrix`); inputs [x view, qs, meta].
    FastGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fused dense GGUF `[gate; up]` + SwiGLU|GeGLU for T=1 decode (`ExecMode::Fast`).
    FastGgufAct { fmt: reference::gguf::GgufFormat, is_geglu: bool },
    /// Tier T1 fast `M == 1` GGUF QMV + immutable residual add (`ExecMode::Fast`, GPU-only):
    /// inputs `[x, qs, meta, residual]`, strict 0-ULP vs unfused Fast `matmul` + `add`.
    FastGgufMatmulAdd(reference::gguf::GgufFormat),
    /// g [.., M, N] @ gguf_dequantize(W [N, K]) (`SEG = 0` VJP); inputs [g view, qs, meta].
    GgufMatmulT(reference::gguf::GgufFormat),
    /// Tier T1 opt-in `--fast-train` transposed GGUF `dX = dY @ W` (`simdgroup_matrix`); inputs [g view, qs, meta].
    FastGgufMatmulT(reference::gguf::GgufFormat),
    /// Batched matmul; inputs are views [batch.., M, K] and [batch.., K, N] whose batch dims
    /// collapse to one stride. Output [batch.., M, N].
    Matmul,
    /// Tier T1 fast dense matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastMatmul,
    /// Opt-in segmented split-K dense matmul (`QSEG = 256` segments folded left-to-right,
    /// `docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    SegMatmul,
    /// Philox-4x32-10 words (U32) or uniforms in (0, 1) (F32); no inputs.
    Random { key: [u32; 2], uniform: bool },
    /// Stable ascending argsort of the last axis of a row-major float input -> U32.
    Argsort,
    /// Inverse of a row-wise permutation -> U32. Its input is always an `Argsort` node
    /// (built only by `try_argsort_ranks`), so it is a permutation and the scatter is exact.
    InvertPermutation,
    /// Gather along the last axis; inputs [x [.., n], idx U32 [.., m]], both row-major.
    GatherLast,
    /// Sequential prefix sum over the last axis of a row-major input.
    Cumsum,
    /// Mixture of experts: the k largest of each row's last axis (selection order, ties to
    /// the lower index), as U32 indices in ascending order; input row-major float.
    TopK { k: u32 },
    /// MoE routing, fused (`moe::route`): `top_k(softmax(f32(l)), k)`; input logits [T, E].
    RouteTopK { k: u32 },
    /// MoE routing, fused: the combine weights; inputs [logits, idx (a `RouteTopK` node)].
    RouteWeights { norm: bool },
    /// Mixture of experts: x [T, s, K] (strided view) @ W[idx]^T; inputs [x, idx U32 [T, s],
    /// w [E, N, K] (strided view)] -> [T, s, N].
    GatherMatmul,
    /// Tier T1 fast gathered dense matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastGatherMatmul,
    /// Bucketed MoE weight gradient: `dW[e, n, k] = sum_{idx[m] == e} R_T(g[m, n] * x[m, k])`
    /// in ascending routed-row `m` order; inputs [x [T, s, K], idx U32 [T, s], g [T, s, N]] -> [E, N, K].
    GatherMatmulDw { e: u32 },
    /// Opt-in segmented split-K gathered matmul over dense experts (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    GatherSegMatmul,
    /// As `GatherMatmul` over MLX-quantised experts; inputs [x, idx, wq [E, N, K*bits/32],
    /// scales [E, N, K/G], biases [E, N, K/G]].
    GatherQMatmul { group: u32, bits: u32 },
    /// g [T, s, N] @ dequantize(W[idx]) (`SEG = 0` VJP); inputs [g, idx, wq, scales, biases].
    GatherQMatmulT { group: u32, bits: u32 },
    /// `swiglu(GatherQMatmul(gate), GatherQMatmul(up))`, decode rows only (`moe`);
    /// inputs [x, idx, gate wq, gate scales, gate biases, up wq, up scales, up biases].
    GatherQSwiGlu { group: u32, bits: u32 },
    /// As `GatherMatmul` over GGUF experts; inputs [x, idx, qs [E, N, K/per_word], meta [E, N, ..]].
    GatherGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast gathered GGUF matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastGatherGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast `simdgroup_matrix` flash attention (`ExecMode::Fast`, prefill `Tq >= 16`).
    FastFlashAttention { scale_bits: u32, mask: AttnMask, ring: u32 },
    /// Tier T1 pointer-array batched Split-K FlashDecoding across `B` slots (`[1, M_tot, H * D]`).
    FastFlashDecodeBatch { scale_bits: u32, num_slots: u16, max_vis: u32 },
    /// Tier T1 Split-K Radix-Trunk MMA / 2-segment decode over a shared native-`F16` KV trunk
    /// plus `B` per-slot private tails (`[1, M_tot, H * D]`, GPU-only).
    FastRadixTrunkDecodeBatch { scale_bits: u32, num_slots: u16, trunk_len: u32, max_tail_vis: u32, use_mma: bool, owner_id: u64 },
    /// g [T, s, N] @ gguf_dequantize(W[idx]) (`SEG = 0` VJP); inputs [g, idx, qs, meta].
    GatherGgufMatmulT(reference::gguf::GgufFormat),
    /// Tier T1 opt-in `--fast-train` transposed gathered GGUF `dX = dY @ W[idx]` (`simdgroup_matrix`);
    /// inputs [g, idx, qs, meta].
    FastGatherGgufMatmulT(reference::gguf::GgufFormat),
    /// `swiglu(GatherGgufMatmul(gate), GatherGgufMatmul(up))`, decode rows only (`moe`);
    /// inputs [x, idx, gate qs, gate meta, up qs, up meta].
    GatherGgufSwiGlu(reference::gguf::GgufFormat),
    /// `geglu(GatherGgufMatmul(gate), GatherGgufMatmul(up))` (Gemma 4 MoE, 0-ULP), decode rows only;
    /// inputs [x, idx, gate qs, gate meta, up qs, up meta].
    GatherGgufGeglu(reference::gguf::GgufFormat),
    /// Tier T1 coalesced K-parallel fused MoE `gate + up + SwiGLU|GeGLU` (`ExecMode::Fast`, decode).
    FastGatherGgufAct { fmt: reference::gguf::GgufFormat, is_geglu: bool },
    /// Tier T1 coalesced K-parallel fused MoE `gate + gate_bias + up + up_bias + swiglu_oai`
    /// (`ExecMode::Fast`, gpt-oss decode); inputs `[x, idx, g_qs, g_meta, u_qs, u_meta, g_bias, u_bias]`.
    FastGatherGgufSwiGluOai { fmt: reference::gguf::GgufFormat, alpha_bits: u32, limit_bits: u32 },
    /// Tier T1 coalesced K-parallel fused MoE `gather_gguf_matmul + expert bias`
    /// (`ExecMode::Fast`, gpt-oss decode); inputs `[x, idx, qs, meta, bias]`.
    FastGatherGgufMatmulBias(reference::gguf::GgufFormat),
    /// Tier T1 fused 1-matrix GGUF MoE `ClampedReLU2(clamp)` (`ExecMode::Fast`, `P.aux == 2u`,
    /// `c = as_type<float>(uint(P.w_ns))`); inputs `[x, idx, qs, meta]`.
    FastGatherGgufClampedRelu2 { fmt: reference::gguf::GgufFormat, clamp_bits: u32 },
    /// Multi-token MoE slot combine: `out[t, d] = sum_{j=0..k-1} w[t, j] * y[t, j, d]`;
    /// inputs `[w [T, k], y [T, k, D]] -> [T, D]` (0-ULP identical to `matmul(w [T, 1, k], y)`).
    MoeCombine,
    /// Gated delta rule (`crate::linear`); inputs [q, k, v, alpha, beta, state] (f32,
    /// row-major) -> f32 [state | y]. Never updates its state input in place.
    GatedDeltaRule,
    /// Gated DeltaProduct (`GDP-R`, `crate::linear::gdp`, Tier-2 `0-ULP`);
    /// inputs `[q, k, v, alpha, beta, state]` (+ optional `pad_mask U32 [B, T]`) -> f32 `[state | y]`.
    GatedDeltaProduct,
    /// Tier T1 fused Gated DeltaProduct (`ExecMode::Fast`, `msl/fast/gdp_t1.metal`, `Domain::FastGdp`).
    FastGatedDeltaProduct,
    /// Mamba2 selective-state-space scan (`crate::mamba2`); inputs [x, dt, da, B, C, state] (f32,
    /// row-major) -> f32 [state | y]. Never updates its state input in place.
    Mamba2Scan,
    /// Single-token (B=1, T=1) fused GatedDeltaNet pre-GDR (0-ULP T2): causal conv +
    /// SiLU + q/k L2 norm & q_scale + v cast + beta sigmoid + alpha exp.
    GdnPreT1 { hk: u32, hv: u32, dk: u32, dv: u32, kk: u32 },
    /// Single-token (B=1, T=1) fused GatedDeltaNet post-GDR (0-ULP T2): R_dt + RmsNorm(ones, eps)
    /// + norm_w * (sigmoid|silu)(z) + out_tiled head reorder.
    GdnPostNormT1 { hv: u32, dv: u32, out_tiled_hk: u32, sigmoid_gate: bool, eps_bits: u32 },
    /// Pointer-array batched GDN conv-window shift across `B` slots (`T=1` per slot, 0-ULP T2).
    GdnConvShiftBatch { kk: u32 },
    /// Pointer-array batched GDN pre-GDR across `B` slots (`T=1` per slot, 0-ULP T2).
    GdnPreBatch1 { hk: u32, hv: u32, dk: u32, dv: u32, kk: u32 },
    /// Pointer-array batched GDN GDR recurrence across `B` slots (`T>=1` per slot, 0-ULP T2).
    GdnGdrBatch1,
    /// Fused Qwen4 Hyper-Connection stream reduce (`0-ULP` T2): `inv_hc * sum_s(xn * sigmoid(gate))`.
    HcReduce { hc: u32 },
    /// Fused Qwen4 Hyper-Connection residual combine (`0-ULP` T2): `res_hc + block_out * (2 * sigmoid(inject))`.
    HcCombine { hc: u32 },
    /// Its VJP over one chunk (`crate::linear::grad`); inputs [q, k, v, alpha, beta, state, dy, dS] -> f32
    /// [Kc | Qc | dv | dbeta | dalpha | dS0] (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md).
    GatedDeltaRuleVjp,
    /// KV cache (docs/FP_CONTRACT.md "KV cache modes"): quantise rows; input x [.., D]
    /// row-major -> U32 [.., row words].
    KvQuantize(reference::kvcache::Quant),
    /// KV cache: the dense rows [B, Hkv, N, D] (node dtype) of a quantised store view
    /// [B, Hkv, N, row words] (rows contiguous, heads evenly spaced).
    KvDequantize(reference::kvcache::Quant),
    /// KV cache attention, exact or `flash`; inputs [q [B,H,Tq,D], k, v stores], each a
    /// row-major [B, Hkv, rows, D] (dtype) or [.., row words] (U32, quantised).
    KvAttention { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, quant: Option<reference::kvcache::Quant>, flash: bool },
    /// KV cache, multi-row calls: the probabilities [B, Hkv, G·Tq, nu] from rounded dot
    /// products (input, same shape) over a gathered key range: key position j at column j
    /// (j < sinks) or j - shift; +0 at invisible columns.
    KvSoftmaxDots { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// KV cache, multi-row calls: inputs [o (a matmul P x V) [B, Hkv, G·Tq, D], P, values
    /// [B, Hkv, nu, D]]: o, with every zero or NaN element recomputed as the chain over the
    /// visible columns only.
    KvPvFix { offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// Paged KV pool (Plan E): in-place single-block CoW bit copy inside `[num_blocks, Hkv, bs, D]`.
    PagedKvCopyBlock { src_blk: u32, dst_blk: u32 },
    /// Paged KV pool (Plan E): in-place scatter write of `[1, Hkv, T, D]` into physical blocks
    /// `block_ids` (`U32`) starting at logical position `start_pos`.
    PagedKvWrite { block_size: u32, start_pos: u32 },
    /// Paged KV pool (Plan E): exact full-mode block-table attention; inputs
    /// `[q [B,H,Tq,D], k_pool, v_pool [num_blocks,Hkv,bs,D], block_table U32 [B,max_blocks], seq_lens U32 [B], offsets U32 [B]]`.
    KvAttentionPaged { scale_bits: u32, block_size: u32, max_tk: u32 },
    /// Paged KV pool: T2 online-softmax flash attention over `[num_blocks, Hkv, bs, D]` pools (`D <= 512`).
    FlashAttentionPaged { scale_bits: u32, block_size: u32, max_tk: u32 },
    FastKvAttentionPaged { scale_bits: u32, block_size: u32, max_tk: u32, flash_fallback: bool },
    KvSealedMean,
    KvSealedEncode { layer: u32, is_v: bool, width: reference::tq4::CodeWidth },
    KvSealedAttention(crate::kvcache::tq4::sealed::Attention),
    PagedSealedAttention([u32; 17]),
    PagedDyadicHeader,
    PagedDyadicSign,
    PagedDyadicFold { start_block: u32 },
    /// Block-H64 Stage-1 TurboQuant SoA encode (`msl/kv_tq4.metal`, 0-ULP): `[B,Hkv,T,D]` -> packed
    /// `F16` buffer sliced into `(qs: U32 [B,Hkv,T,D/8], meta: F16 [B,Hkv,T,D/64])`.
    KvTq4Encode { kv_source_layer: u32, is_v: bool },
    /// Block-H64 Stage-1 TurboQuant SoA decode (`msl/kv_tq4.metal`, 0-ULP): `[qs, meta]` -> `[B,Hkv,N,D]`.
    KvTq4Decode,
    /// Block-H64 Stage-1 TurboQuant forward/inverse rotation (`msl/kv_tq4.metal`, 0-ULP).
    KvTq4Rotate { kv_source_layer: u32, hkv: u32, is_v: bool, inverse: bool },
    /// Block-H64 Stage-1 TurboQuant T2 Exact contiguous attention (`Tq4` or `TqK8V4`, 0-ULP).
    KvTq4Attention { scale_bits: u32, offset: u32, kv_source_layer: u32, k_q8: bool, k_q8_group: u32 },
    /// Block-H64 Stage-1 TurboQuant T2 Exact paged attention (`Tq4` or `TqK8V4`, 0-ULP).
    KvTq4AttentionPaged { scale_bits: u32, block_size: u32, max_tk: u32, kv_source_layer: u32, k_q8: bool, k_q8_group: u32 },
    /// Block-H64 Stage-1 TurboQuant T1 Fast Split-K FlashDecode contiguous (`ExecMode::Fast`, GPU-only).
    FastTq4FlashDecode { scale_bits: u32, offset: u32, causal: bool, kv_source_layer: u32, k_q8: bool, k_q8_group: u32 },
    /// Block-H64 Stage-1 TurboQuant T1 Fast Split-K FlashDecode paged (`ExecMode::Fast`, GPU-only).
    FastTq4FlashDecodePaged { scale_bits: u32, block_size: u32, max_tk: u32, kv_source_layer: u32, k_q8: bool, k_q8_group: u32 },
    /// Qwen4 on-device QSA block top-k, ascending block->key expansion, and tail append
    /// (`docs/FP_CONTRACT_QWEN4.md` §3.4); input `s_vis [B, Tq, pool_width]` (`F32`) ->
    /// packed `U32 [B * Tq * (1 + max_keys)]` (`[counts_flat | key_idx_flat]`).
    QsaSelect(kernels::QsaSelectParams),
    /// Qwen4 indirect-indexed sparse GQA attention (`docs/FP_CONTRACT_QWEN4.md` §3.5);
    /// inputs `[q [B, H, Tq, D], k [B, Hkv, cap, D], v [B, Hkv, cap, D], key_idx U32 [B, Tq, max_keys], counts U32 [B, Tq]]`.
    QsaAttention { scale_bits: u32 },
    /// Tier T1 fast `simdgroup_matrix` QSA sparse attention (`ExecMode::Fast`).
    FastQsaAttention { scale_bits: u32 },
    /// Fast shared-KV raw-window and selected compressed-row attention.
    FastCsa2Attention { scale_bits: u32, offset: u32, raw_start: u32, window: u32, has_comp: bool },
    /// Inkling 2 fused relative-position + dynamic zero-sink + causal/SWA GQA attention
    /// (`docs/FP_CONTRACT_INKLING2.md` §2.3);
    /// inputs `[q [B, H, Tq, D], k [B, Hkv, cap, D], v [B, Hkv, cap, D], rel_table F32 [B, H, Tq, E + 1]]`.
    RelSinkAttention { tk: u32, offset: u32, window: u32, extent: u32 },
    /// Tier T1 fast `simdgroup_matrix` Inkling 2 relative-position + zero-sink Flash prefill (`ExecMode::Fast`).
    FastRelSinkAttention { tk: u32, offset: u32, window: u32, extent: u32 },
    /// Tier T1 fused Inkling 2 causal depthwise shortconv (`ExecMode::Fast`).
    FastShortConv { k: u32, h_kv: u32, scale_bits: u32 },
    /// Tier T1 fused LFM2 gated shortconv (`ExecMode::Fast`, `msl/fast/shortconv_t1.metal`, `T >= 1`);
    /// inputs `[proj [B, T, 3*D], past [B, K-1, D], conv_w [D, K]]`, packed F32 output `[B * (T + K - 1), D]`.
    FastLfm2ShortConv { b: u32, t: u32, k: u32 },
    /// Tier T1 fused decode residual norm pair (`ExecMode::Fast`): inputs `[yo, w1, x, w2]`, output `[2, .., n]` =
    /// `s = R(x + R(rms_norm(yo, w1)))` then `R(rms_norm(s, w2))` (`msl/fast/norm_t1.metal`).
    FastNormAddNorm { eps1_bits: u32, eps2_bits: u32 },
    /// Tier T1 fused inter-block residual add + pre-RMSNorm (`ExecMode::Fast`, Nemotron-H / LFM2):
    /// inputs `[x, out, w]`, output `[2, .., n]` = `[s = R(x + out), h = R(rms_norm(s, w))]` (`msl/fast/norm_t1.metal`).
    FastAddRmsNorm { eps_bits: u32 },
    /// Tier T1 fused MoE `route_v3` sigmoid top-k selection (`ExecMode::Fast`, `n_group == 1`, `E <= 512`, `top_k <= 16`):
    /// inputs `[logits [T, E]]` (+ optional `bias F32 [E]`), output `U32 [T, k]` (`msl/fast/moe_route_t1.metal`).
    FastMoeRouteV3TopK { k: u32 },
    /// Tier T1 fused MoE softmax top-k routing (`ExecMode::Fast`, `E <= 512`, `top_k <= 16`):
    /// input `[logits [T, E]]`, packed output `[idx (U32 [T, k]) | w (dt [T, k])]` (`msl/fast/moe_route_t1.metal`).
    FastMoeRouteSoftmax { k: u32, norm: bool },
    /// Tier T1 fused MoE sigmoid weight-in-registers combine (`ExecMode::Fast`, `n_group == 1`, `E <= 512`, `top_k <= 16`):
    /// inputs `[y [T, top_k, D], logits [T, E], idx U32 [T, top_k]]` (+ optional `sh [T, D]`, + optional `res [T, D]`),
    /// output `[T, D]` (`msl/fast/moe_route_t1.metal`: `t1_moe_combine_sigmoid` / `t1_moe_combine_sigmoid_add`).
    FastMoeCombineSigmoid { norm: bool, scale_bits: u32, has_sh: bool, has_res: bool },
    /// Tier T1 permuted bucketed GGUF MoE prefill (`ExecMode::Fast`, `M >= 16`, `rows > E * 4`,
    /// `msl/fast/moe_perm_t1.metal`): `X_perm`+`inv_perm` -> `mm16_act_perm` -> `mm16_perm` ->
    /// coalesced `inv_perm` weighted/sigmoid combine. Internal to `SparseMoe` / `Gemma4MoeBranch`.
    FastMoePermGguf {
        gate_up_fmt: reference::gguf::GgufFormat,
        down_fmt: reference::gguf::GgufFormat,
        is_geglu: bool,
        sigmoid_combine: bool,
        norm_topk_prob: bool,
        scale_bits: u32,
        has_down_scale: bool,
        has_sh: bool,
        has_res: bool,
    },
    /// Tier T1 fused MoE per-expert down-scale + combine + post-FFN RMSNorm (`ExecMode::Fast`):
    /// inputs `[d_exp [rows, top_k, D], w_route [rows, top_k], idx U32 [rows, top_k], w_norm [D]]`
    /// (+ optional `down_scale F32 [E]`), output `[rows, D]` (`msl/fast/norm_t1.metal`).
    FastMoeCombineRmsNorm { eps_bits: u32 },
    /// Tier T1 fused Gemma 4 post-attention residual norm + 3 shared-`u` pre-norms (`ExecMode::Fast`):
    /// inputs `[yo, w_post_attn, x, w_ffn, w_pre_ffw2, router_scale]`, packed output
    /// `[r_in (F32) | u | h_mlp | h2]` (`msl/fast/norm_t1.metal`).
    FastGemma4PostAttnNorms { eps1_bits: u32, eps2_bits: u32 },
    /// Tier T1 fused Gemma 4 closing MoE FFN norm chain (`ExecMode::Fast`, `rows <= 4096, D <= 4096`):
    /// inputs `[yd1, w1, y2_or_dexp, w2, u]` (plus optional `scale F32 [1]`, optional `w_next [D]`,
    /// and when `has_combine`, `[w_route, idx, w_norm2]` plus optional `down_scale F32 [E]`),
    /// output `[rows, D]` (`!has_next`) or `[2, rows, D]` (`has_next`) (`msl/fast/norm_t1.metal`).
    FastGemma4PostFfnNorms {
        eps1_bits: u32,
        eps2_bits: u32,
        eps3_bits: u32,
        eps_y2_bits: u32,
        has_scale: bool,
        has_next: bool,
        has_combine: bool,
    },
    /// Tier T1 split-K decode attention of one query row with the pre-`o_proj` gate folded into the reduce
    /// (`ExecMode::Fast`): inputs `[q, k, v, gate [B, 1, H * D]]` as `FastFlashAttention` plus the gate; output
    /// `[B, 1, H * D]` = `R(R(o) * R(sigmoid(gate)))`. Built only by `Array::try_fast_flash_decode_gated`.
    FastFlashDecodeGated { scale_bits: u32, mask: AttnMask, ring: u32 },
    /// Tier T2 exact Multi-head Latent Attention (MLA) over compressed single-head latent KV cache
    /// (`Q: [B, H, Tq, Dk]`, `kv_lat: [B, 1, Tk, Dk]`, `V = kv_lat[..., :dv]`).
    MlaAttention { dv: u32, scale_bits: u32, offset: u32, causal: bool },
    /// Tier T1 fast Split-K register-resident MLA (`ExecMode::Fast`).
    FastMlaAttention { dv: u32, scale_bits: u32, offset: u32, causal: bool },
    MlaDyadicSeal { first: usize, blocks: usize },
    MlaDyadicReady,
    /// Tier T1 fused MLA latent KV preparation (`kv_a_norm + RoPE(k_pe) + concat`, `ExecMode::Fast`, GPU-only):
    /// inputs `[kv_raw [B, T, d_c + d_r], w_norm [d_c], cos [T, d_r/2], sin [T, d_r/2]]`, output `[B, 1, T, d_c + d_r]`.
    FastMlaKvPrep { d_c: u32, d_r: u32, eps_bits: u32, traditional: bool },
    /// Tier T1 zero-SRAM fused per-head QK-RMSNorm (+ optional unit V-RMSNorm) + RoPE +
    /// `[B, T, H, D] -> [B, H, T, D]` layout transpose (`ExecMode::Fast`, GPU-only,
    /// `msl/fast/qkv_norm_rope_t1.metal`): inputs `[yq, yk, yv, q_norm_w, k_norm_w, cos, sin]`,
    /// packed output `[B, hq + hk + hv, T, D]` sliced zero-copy along axis 1.
    FastQkvRmsNormRope { d: u16, half_r: u16, flags: u8, q_eps_bits: u32, k_eps_bits: u32, v_eps_bits: u32 },
    /// Tier T1 fused mHC pre-sublayer `n`-stream aggregation (`ExecMode::Fast`).
    FastMhcPreMix,
    /// Tier T1 fused 20-iter Sinkhorn-Knopp + post-sublayer mHC stream update (`ExecMode::Fast`).
    FastMhcSinkhornPost { iters: u32, eps_bits: u32, dsv4: bool },
    /// Tier T1 fused `float4` coalesced KDA channel-wise diagonal decay recurrence (`ExecMode::Fast`).
    FastKda,
    /// Same storage as the single input, different shape/strides/offset/device.
    View,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    Sum,
    Mean,
    Max,
    Argmax,
}
