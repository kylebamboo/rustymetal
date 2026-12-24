# Muse Glimmer decode fusions (Fast tier), December 2026

Measured on the M3 Ultra with `Muse-Glimmer-1.5-30B-INT4-Q4_K` (see [PERFORMANCE.md](PERFORMANCE.md) and
[QUANT_LAYOUT.md](QUANT_LAYOUT.md) for the profile and the matvec layout).

## Fused residual norm pairs

Muse Glimmer's 4-norm sandwich runs `x' = x + norm_post(yo)` then `h = norm_pre(x')` twice per layer (after
attention, after the FFN, the second joined to the next layer's input norm). In the Fast tier a decode row
(at most 16 rows, GPU, no steering or tap) takes one dispatch for each pair, `Prim::FastNormAddNorm`
(`msl/fast/norm_t1.metal`): one 1024-thread group per row, both sums of squares by simd-sum, `R` to the
activation dtype after every step as the separate ops do, f32 norm weights on narrower rows as
`RmsNorm::forward` runs them. Its sums use a 1024-thread tree, not the exact tier's 256-thread one, so
values can differ from the separate ops in the last place (f32) or after a rounding (half types); the Exact
tier, the CPU and prefill are unchanged. Paired A/B on the idle machine (same binary, fusion off / on, three
runs each, median GPU time per token): 64 context 33.3 -> 31.3 ms (28.7 -> 30.5 tok/s), 8k 36.6 -> 34.1 ms.
The matvec epilogue itself cannot hold a norm (a row's sum of squares spans every output of the matvec), so
the pair is its own dispatch, one fewer barrier and launch per norm.

Numerics of the pair fusion (real Muse, 300 teacher-forced decode steps, fusion off against on, `examples/decode_logits`):
top-1 299/300, mean KL 8.3e-6, max 2.4e-4: round-off of the 1024-thread against the 256-thread tree, comparable to the
Q4_K kernel's 1.4e-5. The exact tier keeps its 256-thread tree and is untouched. Only Muse Glimmer uses
`FastNormAddNorm` there and in Gemma 4 (below). Nemotron-H uses `FastAddRmsNorm` (`try_fast_add_rms_norm`),
the fourth kernel in `fast_fusion_caps().1`. GLM keeps its separate norms.

### Gemma 4

Gemma 4's layer has the same first pair: `u = x + post_attention_norm(yo)`, then the dense branch's pre-FFN norm of `u`
(`ffn_norm`; the MoE router and the expert branch read `u` too, which the pair also returns). `gemma4::forward_hidden_tapped`
takes that pair through the same builder (`muse::norm_pair`: Fast tier, GPU, at most 16 rows), so a decode token has 30
fewer dispatches and barriers (878 -> 848, 576 -> 544). The closing pair does not fit: Gemma multiplies the layer
output by `layer_output_scale` (rounded through f32) between the residual add and the next layer's input norm, and the
MoE branch adds `post_ffw_norm_1` and `post_ffw_norm_2` outputs before `post_ffw_norm`. Measured on the M3 Ultra (26B-A4B Q4_0,
bench_matrix, 192 steps, 3 runs each, fusion off / on): 98.3 -> 100.2 tok/s at 64, 93.5 -> 92.5 at 8k (GPU 9.73 -> 9.89 ms: noise),
80.4 -> 81.5 at 32k; paired `bench_decode` runs: GPU 9.19 -> 9.00 ms at 64 and 10.1 -> 9.7 ms at 8k, 0 to 2 % per token, within the run-to-run noise of this shared machine.
The kernel against the separate ops on Gemma-shaped rows: within 3 ulp (bf16, f16), 8 ulp (f32), pinned by `tests/gemma4/fusion.rs`; `decode_logits` with `DL_NOFUSE=1` (`force_no_fast_fusion`) reproduces the unfused run. Numerics: 300 teacher-forced decode steps (`decode_logits`) are as far from the unfused Fast tier (top-1 284/300, mean KL
4.4e-2) as the Exact tier is from it (281/300, 5.5e-2), and closer to the Exact tier (286/300, 2.4e-2); teacher-forced Gemma 4 decode on
generic text is that sensitive to any last-place change. That 16-row cap is `FastNormAddNorm` / `muse::norm_pair`, which dense Gemma 4 still uses. Prefill chunks of more than 16 rows on that pair are untouched, so a dense Gemma 4 `eval_ppl` chunk of 512 tokens does not take `FastNormAddNorm`. MoE `FastGemma4PostAttnNorms`, `FastGemma4PostFfnNorms`, and the fused combine below run through 4096 rows, so a 512-token MoE Gemma 4 prefill chunk does take those kernels. No new tok/s for that path is recorded here.

### Gemma 4: fused MoE norm ops (`FastMoeCombineRmsNorm`, `FastGemma4PostAttnNorms`, `FastGemma4PostFfnNorms`)

Three Fast-tier norm fusions serve Gemma 4 MoE (`msl/fast/norm_t1.metal`, `eval/fast_norm.rs`; each
one 1024-thread group per row, up to `FAST_GEMMA4_NORM_MAX_ROWS = 4096` rows covering both decode and `pp512`
prefill chunks while leaving global `FAST_NORM_PAIR_MAX_ROWS = 16` untouched for other architectures, GPU only, `D <= 4096`):

- `Prim::FastMoeCombineRmsNorm` (`t1_moe_combine_rms_norm_<dt>_<wt>`) folds the per-expert `down_exps_scale`
  multiply, the `combine(w_route, d_exp)` weighted sum and the trailing `post_ffw_norm_2` RMSNorm into one dispatch.
  A gathered expert index `e >= E` yields a canonical quiet NaN (`0x7fc00000`). Used standalone on PLE layers or
  when the closing FFN norm chain cannot fuse.
- `Prim::FastGemma4PostAttnNorms` (`t1_gemma4_post_attn_norms_<dt>_<wt>`) computes `u = x + post_attn_norm(yo)`
  once and emits the packed `[r_in (F32) | u | h_mlp | h2]` tuple the router and the MoE branch read: the
  router input `r_in` is the `f32` RMSNorm of `u` with `inv_sqrt_d * router_scale` applied on the fly, `h_mlp` is
  the dense branch's `ffn_norm(u)` and `h2` the MoE `pre_ffw_norm_2(u)`. MoE layers take this op in place of the
  `FastNormAddNorm` pair; dense Gemma 4 layers keep the pair (`FAST_NORM_PAIR_MAX_ROWS = 16`). `eps1` is `post_attn_norm.eps` (its own value).
  `layer_post_attn_norm.eps` and `pre_ffw_norm_2.eps` must be bit-equal to `rms_norm_eps` (`eps2`). It also needs
  `top_k <= 16`, and only runs under `ExecMode::Fast`, else the unfused ops run.
- `Prim::FastGemma4PostFfnNorms` (`t1_gemma4_post_ffn_norms_<dt>_<wt>`) fuses the closing MoE FFN norm chain
  `post_ffw_norm_1(yd_mlp) + y2 -> post_ffn_norm -> + u -> optional layer_output_scale -> optional next-layer input_norm`
  into one 1024-thread dispatch with exact RNE + canonical-NaN `T`-rounding at every intermediate boundary
  (`rows <= FAST_GEMMA4_NORM_MAX_ROWS` = 4096, `D <= 4096`, `ple.is_none()`, `next_norm` disabled on the final layer or when steering is active).
  When `has_combine = true` (`try_fast_gemma4_combine_post_ffn_norms`, `top_k <= 16`), it also folds the MoE
  `down_exps_scale`, `f32`-accumulated `combine(w_route, d_exp)`, and `post_ffw_norm_2` directly into the same
  dispatch (reducing `post_ffw_norm_1` and `post_ffw_norm_2` sums of squares together with zero DRAM round-trip
  for `y2`; `e >= E` when `has_down_scale` propagates canonical quiet NaN to both `x` and `h_nxt`).
- `Prim::FastMoeRouteSoftmax` (`t1_moe_route_softmax_<lt>_<dt>`, `msl/fast/moe_route_t1.metal`) fuses softmax,
  deterministic `t1_route_desc_key` top-`k` selection (ascending expert IDs), optional fixed-tree renormalization,
  and exact RNE store into one 1-simdgroup-per-row dispatch (`E <= 512`, `top_k <= 16`, `precise::exp`, 0 SRAM),
  emitting packed `[idx (U32) | w (dt)]`.

All four run in single-slot and batched Gemma 4 forward (`gemma4.rs`, `gemma4/batch_decode.rs`), and are bypassed under
`ExecMode::Exact`, row/size caps, `force_no_fast_fusion`, or eps mismatches. Dispatch lock and `0-ULP` bit-identity of
the fused combine+post-FFN dispatch against the two-dispatch Fast pair (`try_fast_moe_combine_rms_norm` then
`try_fast_gemma4_post_ffn_norms`) are pinned by `crates/rustymetal/tests/gemma4_fast/fast_norms.rs`, together with
parity versus the unfused T2 Exact chain: `BF16`/`F16` at most 3 ULP, or 6 ULP when `has_ds` folds
`down_exps_scale`; `F32` at most 16 ULP, or 32 ULP when `has_ds` (`F32` with `f32` weights is skipped).
Rows are 1, 16, and 512. At 512 rows only the corners `(has_ds, has_scale, has_next) = (true, true, true)` and
`(false, false, false)` run; the other corners run at 1 and 16 rows. A 17-row `FastNormAddNorm` /
`FastAddRmsNorm` does not fuse. Massive-activation non-cancellation, `e >= E` NaN propagation and silent
fallbacks above 4096 rows, `top_k > 16`, `D > 4096`, CPU, or `force_no_fast_fusion` are also pinned there and in
`crates/rustymetal/tests/gemma4_fast/s1_decode.rs` and `crates/rustymetal/tests/gemma4_fast/s2_decode.rs`.

## Attention gate fold

The attention gate folds into the decode reduce the same way: `Prim::FastFlashDecodeGated` (`Array::try_fast_flash_decode_gated`)
multiplies the reduced row by `R(sigmoid(gate))` in the split-K reduce, replacing the sigmoid/cast/multiply node. It is built
only for one query row, GPU, dense K/V and head sizes 64/128/256/512; every other input (several rows, other head sizes, the CPU)
composes the unfused ops, and a test checks that the gate is applied on both paths. Paired A/B (3 runs each): 31.36 -> 31.05 ms at 64 context, 34.1 -> 33.8 ms at 8k (30.8 -> 31.0 tok/s); 686 dispatches per token
against 741. The gate's `exp` is `precise::exp`: with the fast-math `exp` two decode steps of the 300-step check moved by KL 3e-2
(mean 3.1e-4); with it fold off against on gives top-1 300/300, mean KL 7.4e-6, max 3.2e-4. Final idle numbers (six runs
each, median GPU time per token): 31.1 ms at 64 context (31.0 tok/s), 33.7 ms at 8k (28.7 tok/s); 28.3 ms of it Q4_K
matvecs. Moving the K/V cache writes (0.56 ms) or the q/k norm + RoPE nodes (0.88 ms) off the critical path was
estimated at 0.3 ms and not done. GLM-4.7-Flash (MoE, other norms) decodes the same before and after the layout
(51.3 tok/s, 17.8 ms GPU, three runs each).

## Capabilities are decided when the op is built

Both fused ops are created only when the encoder can run them: the norm pair needs a pipeline of 1024-thread groups
(and at most 16 rows), the gated decode only needs one query row, `D` in `{64, 128, 256, 512}` and head-strided
(dense) K/V (it folds into the `simd_sum`-only split-K decode, so there is no `simdgroup_f16_f32` gate;
`fast_fusion_caps().0` is that same context-present flag for `FastFlashDecodeGated`, `FastGatherGgufSwiGluOai`
and `FastGatherGgufMatmulBias`, whenever a Metal context is present and `!FORCE_NO_FUSION`).
The Gemma 4 fused norms check the same 1024-thread-group capability (`fast_fusion_caps().1` probes
`t1_attn_norm_add_norm_f32_f32`, `t1_attn_add_rms_norm_f32_f32` (`FastAddRmsNorm`, used by Nemotron-H),
`t1_moe_combine_rms_norm_f32_f32`, `t1_gemma4_post_attn_norms_f32_f32`, and
`t1_gemma4_post_ffn_norms_f32_f32` (`FastGemma4PostFfnNorms`)). A
device or call without them gets the separate ops from the same builders (`Array::try_fast_norm_add_norm`,
`Array::try_fast_flash_decode_gated`), so a forward never fails at encode time; `tests/fast_t1_profiled/fast_fusion_caps.rs` simulates
a device without the capabilities (`force_no_fast_fusion`) and checks that the norms and the gate are still applied.

