# FP Contract: Inkling 2 (`inkling2` / `inkling2_loop`) Looped MoE Subsystems

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md).
Pins the numerical definition of the Inkling 2 (`inkling2`) and Inkling 2 Loop (`inkling2_loop`,
e.g. `Inkling-2-Mini`) decoder architectures:

1. **Owned `tanh_f32` and `softcap_f32` / `SiTU` MoE activation** (zero Metal math-library calls).
2. **Per-head `l2_clip`, logarithmic position scaling `tau`, 16-D relative-position bias, and dynamic attention sinks** (`rope.dimension_count = 0`).
3. **4-tap depthwise causal short convolutions** (`shortconv.l_cache`, static + global dynamic head taps) with per-slot rolling caches.
4. **Depth-wise Block Attention Residuals** (`attn_res.block_size` + `mix_stack` / `mix`).
5. **Looped core schedule** (`[core_start, core_end) x num_passes`) with prelude resets and rank-`R` cross-pass forget/gain message controllers (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`, `loop_msg_query`).
6. **Biased sigmoid top-`k` scaled MoE routing** (`exp_probs_b`, `eps = 1e-20`, `route_scale`), final logit softcapping, and unpadded vocabulary slicing (`0..vocab_size_unpadded`).

Every operation below has a pure-Rust reference (`reference::inkling2`) and runs as `Array` graphs of
contracted T2 primitives plus one dedicated T2 kernel, `Prim::RelSinkAttention`
(`rel_sink_attention.metal`, §2), so `Device::Gpu` and `Device::Cpu` produce bit-identical (`0 ULP`)
outputs on every run under `ExecMode::Exact`. Under `ExecMode::Fast` (the `generate` / `serve`
default) two Tier T1 kernels may replace T2 paths on the GPU: `Prim::FastRelSinkAttention`
(`fast/rel_sink_attn_t1.metal` plus `fast/rel_sink_decode_row_t1.metal`: the tile prefill for `Tq >= 16`, and for `Tq <= 4` and `D` 64 / 128 / 256 a dual-path BK=2 split-K decode plus the unchanged `_reduce` that merges the splits with the zero sink. `choose_rel_sink_decode_plan` (`REL_DECODE_GROUPED_MIN_TGS = 256`) selects head-grouped `t1_attn_rel_sink_decode_d{D}_{dt}` when `g_ratio > 1` and `groups * grouped_splits >= 256` (`G_BLK` is `8` / `4` / `2` for `D` 64 / 128 / 256, `groups = B * Hkv * Tq * ceil(g_ratio / G_BLK)`, `grouped_splits = (vis / 64).clamp(1, 512.div_ceil(groups.max(1)).clamp(2, 64))`, grid `(splits, groups, 1)`), and otherwise row-granular `t1_attn_rel_sink_decode_row_d{D}_{dt}` (`G_BLK = 1`, 128 threads / 4 simdgroups, no `simd_shuffle`, `rows = B * H * Tq`, `row_splits = (vis / 64).clamp(1, 1024.div_ceil(rows.max(1)).clamp(2, 32))`, grid `(splits, rows, 1)`). `g_ratio == 1` stays row-granular at every context. Both passes write partials `[m, l, o[D]]` at `(row * splits + sp) * (D + 2)` for the same reduce. Repeat-run GPU `to_bits()` matches; Fast vs T2 stays outside this 0-ULP Exact guarantee (the `check_close` bands in `tests/fast_t1_moe/rel_sink.rs` are f32 `3e-3`, f16 `4e-3`, bf16 `2e-2`). gpt-oss uses this decode for every Fast step; Inkling 2's forward gates Fast rel-sink on `Tq <= 4 || Tq >= 16` under `ExecMode::Fast` and `5..=15` stays on the exact prim) and `Prim::FastShortConv` (`fast/shortconv_t1.metal`, §3);
these are outside the 0-ULP guarantee. The MoE decode node shares `gguf_moe.metal` with the other
GGUF MoE architectures.

---

## 1. Owned `tanh_f32`, `softcap_f32`, and `situ_f32`

Metal math-library `tanh` is forbidden under the T2 contract ([FP_CONTRACT.md](FP_CONTRACT.md) "Not promised").
`tanh_f32(x)` is defined as a two-branch `f32` graph composition over `reference::ops` and `UnaryOp::Exp`
(`reference::math::exp_f32`), with every intermediate rounded in `f32` (no FMA contraction):

- Let `a = abs(x)` (sign-bit clear) and `small_cond = (a < 0.625_f32)` (`CompareOp::Lt` on bit-flushed operands).
- **Small-magnitude minimax polynomial (`small_cond`, fed selector-guarded `x_small`):**
  - `x_small = select(small_cond, x, +0.0_f32)` (guards the inactive polynomial branch so large `|x|`
    and `+-inf` never overflow `z * p` to `-inf` and poison reverse-mode `Mul` VJP with `0 * (-inf) = NaN`;
    every op order and rounding on the active `|x| < 0.625` branch is unchanged).
  - `z = x_small * x_small`
  - `P0 = -3.333328e-1_f32`, `P1 = 1.3331442e-1_f32`, `P2 = -5.3739716e-2_f32`,
    `P3 = 2.063909e-2_f32`, `P4 = -5.7049887e-3_f32`
  - `p = ((((P4 * z + P3) * z + P2) * z + P1) * z + P0)`
  - `poly = x_small + (x_small * (z * p))`
  (Maps `+-0.0 -> +0.0` under IEEE RNE and avoids `1 - exp(-2|x|)` cancellation near `0`.)
- **Large-magnitude overflow-free exponential ratio (`!small_cond`, including `+-inf` and `NaN`):**
  - `e = exp_f32(a * -2.0_f32)` (`0.0` at `+inf`, canonical `NaN` at `NaN`)
  - `mag = (1.0_f32 - e) / (1.0_f32 + e)`
  - `rat = select(x < 0.0_f32, neg(mag), mag)`
- `tanh_f32(x) = select(small_cond, poly, rat)` (`<= 1 ULP` from exact `tanh` across `f32`, `0 ULP` `GPU == CPU`,
  0-ULP forward identity with the unguarded polynomial). With unit or zero upstream cotangents,
  the VJP fixture covers signed zero, subnormals, both sides of the branch boundary, saturation,
  infinities, and NaN. It checks finite derivatives on the tested non-NaN inputs, zero derivatives
  at either infinity, and a NaN derivative for NaN input.

### Soft-capping and `SiTU` expert activation
For positive finite `cap`, `beta = activation.situ_beta`, and `lb = activation.situ_linear_beta`:
- `softcap_f32(x, cap) = tanh_f32(x * (1.0_f32 / cap)) * cap`.
- `sigmoid_f32(x) = 1.0_f32 / (1.0_f32 + exp_f32(x * -1.0_f32))`.
- `situ_f32(gate, up, beta, lb)`:
  1. `g_act = softcap_f32(gate, beta) * sigmoid_f32(gate)`.
  2. `u_act = softcap_f32(up, lb)` when `lb > 0.0`, else `up`.
  3. `situ_f32 = g_act * u_act`.

---

## 2. Per-Head `l2_clip`, Log-Scale `tau`, Relative-Position Bias, and Dynamic Sinks

Let `D` be `embedding_length`, `H` be `attention.head_count`, `H_kv` be `attention.head_count_kv`,
`D_h = attention.key_length == attention.value_length`, `D_rel = attention.relative_length`,
`E_rel = attention.relative_extent`, `W_swa = attention.sliding_window`, and `dt` be the model
activation dtype (`f32` for quantised-embedding GGUF files or `--f32-residual`; `R_dt(v)` rounds to `dt`).

1. **`l2_clip(x, scale, threshold)` over last axis of width `K` (`f32`):**
   - `u = f32(x) * f32(scale)` if `scale` is present, else `f32(x)`.
   - `ss = sum(u * u, axis=-1)` (contract reduction tree).
   - `denom = maximum(sqrt(ss), threshold)` (`BinaryOp::Maximum`).
   - `clip = (u / denom) * threshold` (`f32`, rounded to `dt` when feeding `dt` attention).
2. **Logarithmic position scale `tau(pos)` (`f32`, applied on non-SWA global layers only):**
   - For 0-based token position `pos`:
     `ratio = maximum(((pos as f32) + 1.0_f32) * (1.0_f32 / (log_scale_floor as f32)), 1.0_f32)`.
   - `tau(pos) = (log_f32(ratio) * log_scale_alpha) + 1.0_f32`.
3. **NoPE relative-position + dynamic-sink GQA attention:**
   - Given normalized attention inputs `inp_q, inp_k, inp_v` (`[B, T, D]` in `dt`):
     - `Q_raw = linear(attn_q, inp_q).reshape([B, T, H, D_h])`
     - `K_conv = convolve(linear(attn_k, inp_k), attn_k_conv, dyn_k)` (`[B, T, H_kv * D_h]`), reshaped `[B, T, H_kv, D_h]`
     - `V_conv = convolve(linear(attn_v, inp_v), attn_v_conv, dyn_v)` (`[B, T, H_kv * D_h]`), reshaped `[B, T, H_kv, D_h]`
     - `R_raw = linear(attn_rel, inp_q).reshape([B, T, H, D_rel])`
   - Head clipping and parameterless V-norm (`f32`):
     - `Q = l2_clip(Q_raw, Some(attn_q_clip), qk_clip)` (`attn_q_clip` `[H, D_h]`)
     - `K = l2_clip(K_conv, None, qk_clip)`
     - `V = rms_norm(f32(V_conv), 1_{D_h}, rms_norm_eps)`
     - `R = l2_clip(R_raw, Some(attn_rel_clip), relative_clip)` (`attn_rel_clip` `[H, D_rel]`)
     - On global (`!is_swa`) layers: `Q = Q * tau`, `R = R * tau`.
     - Round `Q, K, V` to `dt`; in cached mode, `K, V` write into logical slot `il` (`0..N_slot`) in
       `KvCacheConfig::store_dt(dt)` ([FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)) and are read
       in place by `Prim::RelSinkAttention` (`rel_sink_attention.metal` ↔
       `reference::inkling2::rel_sink_attention_row`, `D_h <= 256`) over only the visible key window
       `p_k in [w_0, min(p_q, T_kv - 1)]` (`w_0 = max(0, p_q + 1 - W_swa)` on SWA layers, `0` on global
       layers) without widening `[0..T_kv)` `BF16`/`F16` KV stores to `F32` or uploading host bias masks.
   - Relative-position bias and per-query dynamic sink (`f32`):
     - Let `E_layer = W_swa` on SWA layers and `E_rel` on global layers.
       `attn_rel_bias` (`[E_layer, D_rel]` in `f32`) is zero-padded with one trailing zero row at index
       `E_layer` -> `B_pad` (`[E_layer + 1, D_rel]`).
     - `sinks = f32(linear(attn_sink_proj, inp_q))` (`[B, T, H]`), transposed to `[B, H, T, 1]`.
     - `rel_table = matmul(R.transpose([0, 2, 1, 3]), B_pad^T) - sinks` (`[B, H, T, E_layer + 1]`, `f32`).
     - For query `i` at position `p_q = offset + i` and visible key `p_k in [w_0, min(p_q, T_kv - 1)]`:
       - Distance `d = p_q - p_k`; bucket `b(p_q, p_k) = min(d, E_layer)`.
       - Pre-softmax logit (`f32`, with explicit `+ 0.0_f32` canonicalizing `-0.0 -> +0.0` as in additive
         `+0.0` mask visibility):
         `score[b_s, h, i, p_k] = (f32(R_dt(dot_chain(Q[b_s, h, i], K[b_s, h_kv, p_k]))) * rsqrt(D_h as f32) + rel_table[b_s, h, i, b(p_q, p_k)]) + 0.0_f32`.
     - Zero-sink softmax: place the `0.0_f32` sink at reduction-tree column `0` and each visible key `p_k`
       at tree column `p_k + 1` (`first_l = (t + 256 - (w_0 + 1) % 256) % 256`, matching
       `reference::kvcache::slotted` and 0-ULP bit-identical to prepending `[0.0_f32]` to `[0..T_kv)` for
       finite non-overflowing evicted K/V), round each visible probability `p_l = R_dt(exp(s_l - m) / sum)`
       to `dt`, and accumulate `dot_chain(l = 0..n_vis-1, p_l, V[b_s, h_kv, w_0 + l, dd])` stored once in
       `dt` (`0.0` when `n_vis == 0`).
     - Reverse-mode autodiff uses the internal `rel_sink_attention_vjp_impl` to differentiate the
       256-aligned defining graph in 128-row query tiles
       ([FP_CONTRACT_GRAD_CHECKPOINT.md](FP_CONTRACT_GRAD_CHECKPOINT.md) §7). The multi-tile
       comparator uses flat stores (`cap >= tk`) and checks all four cotangents (`dQ`, `dK`,
       `dV`, `d_rel_table`) for bit equality across the chunked GPU, chunked CPU, and unfused GPU
       paths. The public flat-store helper `rel_sink_attention_vjp` rejects `cap < tk`.
     - For a validated wrapped primitive with a retained visible window, autodiff rotates the
       retained K/V suffix into logical order and prepends `(tk - cap) % 256` masked zero rows to
       preserve reduction-lane placement. It adjusts the query offset to the padded view, applies
       the tiled VJP, drops the padding from the active `dK`/`dV`, and rotates them back so each
       retained logical position `p_k` maps to gradient row `p_k % cap`.
   - A cached local logical slot stores K/V in a [model-defined SWA ring](fp-contract/kvcache.md#model-defined-swa-rings).
     Exact and Fast rel-sink kernels use logical positions for the mask, relative bucket, and
     softmax order. A wrapped load maps logical position `p_k` to physical row `p_k % R`.
     The Metal row helper uses a bitmask for power-of-two capacities and modulo for other
     capacities. Global slots retain full K/V, or use
     [sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv) when a sealed
     `--kv-quant` mode (`tq4`, `tq-k4v2`, `tq-k3v2`, or `auto`) is selected (routing through
     `tq4::sealed::attend` with the relative score table and zero sink, while local SWA rings stay
     lossless 16-bit; `--kv-window`, non-sealed `--kv-quant`, and dyadic sparse sealed KV stay
     refused).
     - The Exact tiled score pass (`rel_sink_scores`) computes the first physical row once per
       32-key SIMD group. It stages K in 16-column chunks using contiguous addresses where a tile
       fits before the ring seam and wraps addresses for tiles that reach it. The relative bias
       still uses the logical distance `(p_q - w_0) - l` for visible-key index `l`.
     - The Exact Metal PV passes (`rel_sink_pv` and `rel_sink_pv_wide`) start at `w_0` in a flat
       store or `w_0 % R` in a ring. They traverse one loop of 32 logical keys per tile, including
       full tiles that straddle the physical seam. A full tile prefetches V in two 16-row batches
       for the standard single-head path (`gc_cur == 1`) or four 8-row batches for the grouped and
       wide paths. The final partial tile processes only its remaining keys. Each output carries
       one `f32` FMA chain from `+0.0` in increasing logical key order and stores once in `dt`.
       [Exact Metal kernels](../crates/kernels/src/msl/rel_sink_attention.metal).
     - The parity fixtures compare wrapped CPU, flat Metal, and wrapped Metal output bits with
       flat CPU. It covers the single-head, grouped, and wide PV paths with F32 Q/KV, BF16 Q/KV,
       and F32 Q over BF16 KV. Its windows include full tiles and tails on both sides of a seam,
       and a window that starts after the ring wraps and is physically contiguous. Full-tile
       cases put the seam inside a tile and exactly at a tile boundary for power-of-two and
       non-power-of-two rings. Visible V values include NaN and positive infinity.
       [Parity fixture](../crates/rustymetal/src/inkling2/rel_attn.rs).
   - Output gate and post-attention shortconv:
     - `gated = attn_ctx * R_dt(sigmoid_f32(f32(linear(attn_gate, inp_q))))`.
     - `attn_out = convolve(linear(attn_output, gated), attn_post_conv, None)`.

---

## 3. Causal Short Convolutions (`convolve`, `K_conv = shortconv.l_cache >= 2`)

Each logical slot `il in 0..N_slot` holds a rolling state buffer of `K_conv - 1` rows across the slot's
concatenated conv channels `C_total = 2 * (H_kv * D_h) + 2 * D` (`K`, `V`, `attn_post`, `ffn_post`),
zero-initialized at position `0`.

Given `past` (`[B, K_conv - 1, C]` in `f32`), `cur` (`[B, T, C]` in `dt`), `weight` (`[C, K_conv]` in `f32`),
and optional `dynamic` (`[B, T, H_kv, K_conv]` in `f32`, present on global-layer `K` and `V` convs):

1. `x = concat([past, f32(cur)], axis=1)` (`[B, K_conv - 1 + T, C]`, `f32`);
   updated slot history is `x[:, T .. T + K_conv - 1, :]`.
2. Static causal depthwise conv (sequential left fold in ascending tap order `j = 0, 1, ..., K_conv - 1`,
   where `j = 0` is oldest lag `t - (K_conv - 1)` and `j = K_conv - 1` is current token `t`):
   `out = sum_{j=0}^{K_conv - 1} (x[:, j .. j + T, :] * weight[:, j])`.
3. Optional dynamic per-KV-head taps (sequential left fold in ascending `lag = 0, 1, ..., K_conv - 1`,
   where `lag = 0` weights current token `t` at window offset `K_conv - 1 - lag`, matching `inkling2.cpp`):
   `win_lag = x[:, (K_conv - 1 - lag) .. (K_conv - 1 - lag + T), :].reshape([B, T, H_kv, D_h])`;
   `out = out + (win_lag * dynamic[:, :, :, lag..lag+1]).reshape([B, T, C])`.
4. Scaled residual (`f32`, rounded once to `dt`):
   `n_eff = ((if dynamic.is_some() { 2 } else { 1 }) * K_conv + 1) as f32` (`5.0` static, `9.0` dynamic);
   `y = R_dt((f32(cur) + out) * rsqrt(n_eff))`.

---

## 4. Depth-Wise Block Attention Residuals (`mix`) and Block Boundaries

1. **`mix(blocks, cur, query)` (`f32`, rounded once to `dt`):**
   - Given `n = blocks.len()` saved block tensors `[b_0, ..., b_{n-1}]` (`[B, T, D]`), `cur` (`[B, T, D]`),
     and `query` (`[Q_cnt, D]` in `f32`, `Q_cnt in {1, 3, 4}`):
   - Normalize each tensor with unit-gamma `rms_norm(..., 1_D, 1e-6_f32)` in `f32` and stack along depth
     in **reverse-chronological block order followed by `cur`**:
     `states = [norm(b_{n-1}), norm(b_{n-2}), ..., norm(b_0), norm(cur)]` (`[B, T, n + 1, D]`, `f32`).
   - Scores: `scores = matmul(query, states^T) * rsqrt(D as f32)` (`[B, T, Q_cnt, n + 1]`, `f32`).
   - `probs = softmax(scores, -1)` (`[B, T, Q_cnt, n + 1]`, `f32`).
   - `mixed = R_dt(matmul(probs, states))` (`[B, T, Q_cnt, D]` in `dt`).
2. **Intra-block residual vs block boundary (`B_res = attn_res.block_size`):**
   - At physical layer `ip`: let `inp_sa = cur`.
   - After self-attention (`attn_out`):
     - If `ip % B_res == 0`: push `inp_sa` onto `blocks`, and set `ffn_inp = attn_out` (starts a new
       block residual stream without adding `inp_sa`).
     - Else (`ip % B_res != 0`): `ffn_inp = inp_sa + attn_out`.
   - After MoE FFN (`ffn_out`): `cur_next = ffn_inp + ffn_out` on every layer.
3. **Training activation checkpointing.** Sub-layer Attn / FFN checkpointing computes `nb` outside
   Attn on block boundaries so every `blocks[k]` has at most one consumer per chunk. An active WSP
   probe or REAP collector bypasses checkpointing. [Gradient checkpointing contract](FP_CONTRACT_GRAD_CHECKPOINT.md#11-inkling-2--inkling-2-loop-sub-layer--msgs-checkpointing)

---

## 5. Biased Sigmoid Top-`k` Scaled MoE (`situ_beta`, `situ_linear_beta`, `route_scale`)

For FFN input `h` (`[N, D]` in `dt`, after `mix` -> optional `loop_control` -> `rms_norm(ffn_norm, eps)`):
1. `logits = linear(f32(ffn_gate_inp), f32(h))` (`[N, E]`, `f32`, `expert_router_f32 = true`); `probs = sigmoid_f32(logits)`.
2. `sel = probs + f32(exp_probs_b)` when `exp_probs_b` is present, else `probs`.
3. `idx = top_k(sel, k)` (`[N, k]`, contract `Prim::TopK`: bit-flushed descending order, ties to lower
   expert index, output indices in ascending order).
4. Unbiased weights gathered at `idx`: `w_raw = gather_last(probs, idx)` (`[N, k]`, `f32`).
5. Renormalize with `eps_w = 1e-20_f32` and scale by `route_scale` (`expert_weights_scale`, default `1.0`):
   `w_sum = sum(w_raw, axis=-1, keepdims=true) + 1e-20_f32`;
   `w = R_dt((w_raw / w_sum) * route_scale)` (`[N, k]`).
6. Merged gate/up expert matmul (`MoeBucket` + `gather_gguf_matmul` for quantised experts, `gather_matmul`
   for float experts):
   - `gate_up = expert_mm(ffn_gate_up_exps, h, idx)` (`[N, k, 2 * D_ff]` in `dt`);
     `gate = f32(gate_up[.., 0..D_ff])`, `up = f32(gate_up[.., D_ff..2*D_ff])`.
   - `act = R_dt(situ_f32(gate, up, situ_beta, situ_linear_beta))` (`[N, k, D_ff]`).
   - `down = expert_mm(ffn_down_exps, act, idx)` (`[N, k, D]`).
7. Combine in ascending slot order `s = 0, 1, ..., k - 1` (sequential left fold):
   `moe_out = sum_{s=0}^{k - 1} (down[:, s, :] * w[:, s..s+1])`.

---

## 6. Looped Core Schedule (`inkling2_loop`) and Final Output Head

Parameters: physical layers `N_phys`, `0 < core_start < core_end <= N_phys` (both multiples of `B_res`),
`num_passes >= 2` (fixed loop; `loop.varying = true` is refused fail-closed), `gate_rank >= 1`.
Total logical cache slots: `N_slot = N_phys + (num_passes - 1) * (core_end - core_start)`.

1. **Input embedding:** `cur = rms_norm(embed(tokens), token_embd_norm, rms_norm_eps)`, `blocks = []`.
2. **Prelude (`ip = 0 .. core_start`, slot `il = ip`):** run `build_layer(il, ip)` without loop messages.
   Save `prelude = cur` and `prelude_blocks = blocks.clone()`.
3. **Looped core (`pass = 0 .. num_passes`):**
   - On `pass == 0`: for `ip in core_start .. core_end`, slot `il = ip`, run `build_layer(il, ip)` without
     loop messages.
   - On `pass > 0`:
     - Extract the previous pass's bank: `bank = blocks[prelude_blocks.len() + 1 ..].to_vec()`,
       `bank_out = cur`.
     - **Reset to prelude:** `cur = prelude.clone()`, `blocks = prelude_blocks.clone()`.
     - For `ip in core_start .. core_end`:
       - Logical cache slot `il = N_phys + (pass - 1) * (core_end - core_start) + (ip - core_start)`.
       - `messages = mix(&bank, &bank_out, loop_layers[ip - core_start].msg_query)` (`[B, T, 4, D]`),
         supplying `[msg_Q, msg_K, msg_V, msg_FFN]`.
       - Each of the 4 sub-inputs (`Q`, `K`, `V` after `attn_res` mixing and before input `rms_norm`;
         `FFN` after `ffn_res` mixing and before `ffn_norm`) is modulated by `loop_control(inp, msg_c, c)`:
         1. `g_in = R_dt(concat([rms_norm(f32(inp), 1_D, 1e-6), rms_norm(f32(msg_c), 1_D, 1e-6)], -1))` (`[N, 2*D]`).
         2. `h_r = linear(ctrl_down[c], g_in)` (`[N, gate_rank]`).
         3. `gain = R_dt(tanh_f32(f32(linear(ctrl_gain[c], h_r))))` (`[N, D]`).
         4. `forget = R_dt(tanh_f32(f32(linear(ctrl_forget[c], h_r))))` (`[N, D]`).
         5. `controlled = (inp - (forget * inp)) + (gain * msg_c)`.
4. **Coda (`ip = core_end .. N_phys`, slot `il = ip`):** continues from the last pass's `(cur, blocks)`
   without loop messages.
5. **Output head:**
   - `h_out = rms_norm(mix(&blocks, &cur, output_res_query), output_norm, rms_norm_eps)` (`[N, D]`).
   - `raw_logits = f32(linear(output, h_out))` (`[N, vocab_size]`, `f32`).
   - If `final_logit_softcapping != 0.0`: `capped = softcap_f32(raw_logits, final_logit_softcapping)`,
     else `raw_logits`.
   - Slice unpadded vocabulary: `logits = capped[:, 0..vocab_size_unpadded]`.
6. **Training activation checkpointing & DPO parity.** A positive `checkpoint_every` uses phase- and
   pass-isolated sub-layer chunks and zero-leaf `msgs` chunks on passes `> 0`. The Phase B estimate
   includes the extra logical slots and message activations from core replays. The scheduling
   predicate `requires_sequential_backward` (`crates/rustymetal/src/dpo/trainer/mod.rs:74-87,457-459`)
   is objective-independent: on looped models (`loop_cfg.num_passes > 1`),
   `DpoTrainer::eval_batch_grad` selects sequential chosen-then-rejected backward even at
   `checkpoint_every = 0` across all five preference objectives (`DPO`, `SimPO`, `ORPO`, `APO-Down`,
   `token-weighted`). The architecture-specific looped Inkling 2 bitwise matrix
   (`checkpoint_every in {0, 1, 2}` and `GPU == CPU`, `dpo_inkling2_loop_checkpoint_parity_zero_ulp`
   in `crates/rustymetal/src/dpo/tests.rs:366-418`) exercises `DpoConfig::dpo`; `APO-Down` and
   `token-weighted` joint-vs-sequential and `GPU == CPU` 0-ULP parity are pinned on
   `build_pref_model` with a selective `[true, false]` checkpoint mask
   (`crates/rustymetal/tests/train_suite/dpo/anchored_token.rs:172-179,370-384,589-601`).
   [Gradient checkpointing contract](FP_CONTRACT_GRAD_CHECKPOINT.md#4-sequential-dpo-pair-backward)

## 7. Weight-space patching

Inkling 2 and `inkling2_loop` are accepted by `check_wsp_supported`. The 48-slot probe, static
shortconv cotangent, pullback-space two-pass MGS, signed multi-record locator with optional
five-bucket filtering, scoped float-target detachment, and single-file APFS CoW GGUF export are
covered in [FP_CONTRACT_WSP.md](FP_CONTRACT_WSP.md) §9. The CLI can edit float targets on supported
mixed Hugging Face checkpoints and write `edits.json`. For `wsp build-cov`, an Exact
cacheless hidden forward captures expert indices, effective router weights, and raw
pre-down activations. The builder visits virtual slots in ascending order and folds
them into the Gram matrices of their selected physical layers. The MoE down weights
must be float `Experts::Dense`, and the taps are capped at 512 MiB per probe.
[Covariance CLI](CLI_WSP.md#build-a-covariance-cache)

---

## 8. Hugging Face Mixed-Precision Safetensors Loader & Streaming Export

`LlamaModel::load` accepts `model_type` or `text_config.model_type` in
`inkling2` / `inkling2_loop` / `inkling2_text` / `inkling2_loop_text`
(`nn/model.rs` `load_from_dir`). `hf-to-gguf` / float `quantize` also accept
`architectures[0]` `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`,
`Inkling2LoopForCausalLM`, or `Inkling2LoopForConditionalGeneration`
(`hf_to_gguf/inkling2.rs` `is_inkling2`). Per-tensor `hf_quant_config.json` selects `NVFP4`,
`MXFP8`, or float experts (the loader does not hardcode a layer split). Attention, embedding,
norm, controller, and router weights are float; AttnRes / cross-pass queries and router biases
are widened to `F32`; `NVFP4` uses `amax_denominator`; `MXFP8` is `F8_E4M3` plus an OCP `ue8m0`
scale:

1. **Tensor layout canonicalization:**
   - `mlp.experts.w13_weight` rows are interleaved `[gate_0, up_0, gate_1, up_1, ...]` per expert
     and are de-interleaved into `[gate_0..gate_{I-1}, up_0..up_{I-1}]` (`[E, 2*I, D]`).
   - `attn.rel_logits_proj.proj` (`[D_rel, E_layer]`) is transposed to `[E_layer, D_rel]` in `f32`
     before appending the trailing zero row.
   - Global-layer `attn.{k,v}_sconv.static_w` (`[K_conv, H_kv*D_h]`) is transposed and reversed
     along the tap axis (`out[c, k] = static_w[K_conv - 1 - k, c]`); SWA `[C, 1, K_conv]` weights
     squeeze directly to `[C, K_conv]`.
   - `middle_cycle_cross_pass_queries` and `middle_cycle_cross_pass_kv_queries` (`[2 * core_len, D]`)
     assemble each core layer `idx = ip - core_start`'s `[4, D]` `msg_query` as
     `[queries[2*idx], kv_queries[2*idx], kv_queries[2*idx + 1], queries[2*idx + 1]]`.
   - `mlp.gate.weight` (`BF16`) is widened to `F32` on load (§5).
   - AttnRes queries (`output_query`, `attn_queries.{i}`, `mlp_queries.{i}`) must be float.
     `q_cnt == 1` accepts `[D]` or `[1, D]`; `q_cnt > 1` accepts only `[q_cnt, D]`. The loaded
     array is reshaped to `[q_cnt, D]` `F32` (`load_query` / export `check_query`).
   - Direct shortconv weights must be float and `[C, 1, K_conv]` or `[C, K_conv]`
     (`load_sconv_direct` / export `check_sconv`).
2. **`NVFP4` experts (`GgufFormat::NVFP4` via `GgufWeight::from_nvfp4_planes`):**
   - Packed `U8 [E, N, K/2]` uses adjacent nibble order (`lo = byte & 0xf` is element `2j`,
     `hi = byte >> 4` is element `2j + 1`), mapping directly to little-endian `U32` `qs [E*N, K/8]`.
   - Companion `F32` `amax` and `outer_scale_denominator` scales must be finite and strictly positive
     (`!val.is_finite() || val <= 0.0` is refused fail-closed). The quotient
     `s_outer = div(amax_for_expert, denom_for_expert)` must pass the same check.
   - The per-16 `F8_E4M3` scale byte `d` is rejected if its sign bit is set (including
     `0x80`, negative zero) or if it is `0x7f`. The product
     `scale = mul(mul(0.5_f32, f8_e4m3_to_f32(d)), s_outer)` must be finite and must be
     positive when `d != 0`. Compact `meta` is `U32 [E*N, 1 + K/64]`, with
     `s_outer.to_bits()` in word 0 and four little-endian `d` bytes in each following word.
     [Scale validation and repack](../crates/rustymetal/src/inkling2/safetensors/quant.rs)
   - Dequantization and Exact T2 matmul use the weight defined by
     `reference::gguf::nvfp4_value(scale.to_bits(), KVALUES_MXFP4[q])`. Fast dispatch and
     staging are covered by the [GGUF quantization contract](fp-contract/quant.md#t1-gguf-tile-staging).
3. **`MXFP8` experts (`Experts::Dense { w: BF16 }` at load):**
   - `F8_E4M3 [E, N, K]` with OCP `ue8m0` `U8` scale (`[E, N, K/32]` or `[E, N/32, K/32]`; `0xff`
     NaN or any other shape is refused fail-closed).
   - Exact DAZ-safe `f32` value (`e in 0..=254`):
     - `e < 2`: `mul(mul(f8_e4m3_to_f32(q), 2^-64), 2^(e - 63))` (two exact normal `f32` products).
     - `e >= 2`: `mul(f8_e4m3_to_f32(q), 2^(e - 127))`.
   - Rounded once via `reference::fp::f32_to_bf16` (RNE, canonical `0x7fc0` NaN). `0-ULP` (`GPU == CPU`).
4. **Mapped-float detach on quant or skipped-tower loads:**
   - `detach_floats` is set when `hf_quant_config.json` names any `NVFP4` or `MXFP8` expert, when
     any non-`model.visual.*` / non-`mtp.*` tensor is `U8` or `F8_E4M3`, or when any
     `model.visual.*` or `mtp.*` tensor is present (`safetensors.rs` `load_with_options`).
   - Each loaded float then passes `detach_array`: `View` prims are walked to the root, and a root
     that already has storage is `try_copy`'d into owned pooled storage so dropping `Weights`
     releases the mapped window that also holds the quantised or vision bytes. A pure-float
     checkpoint (`detach_floats == false`) keeps the mapped view.
5. **Streaming `hf-to-gguf` upcast export (`--outtype f32|f16|bf16`):**
   - Any other `outtype` is `Error::InvalidArgument` (`outtype {name} (F32, F16 or BF16)`).
   - Streams 1 layer / 1 expert disk-to-disk via `FileExt::read_exact_at` (zero `mmap`, `<= 4 GiB`
     RSS), skipping `model.visual.*` and `mtp.*`, dequantizing `NVFP4`/`MXFP8` experts via
     the formulas above + single RNE rounding to `--outtype`. No `0-ULP` claim is made between an
     upcast export and the quantized `NVFP4` forward.
   - `model.visual.*` without `--text-only` is `Error::Unsupported`
     (`hf-to-gguf: Inkling 2 checkpoint contains model.visual.* vision tower; pass --text-only`).
     With `--text-only`, those tensors are skipped and a stderr note prints the count.
     `mtp.safetensors` inside the directory is skipped with
     `inkling2 hf: note: skipping mtp.safetensors (MTP drafter not loaded in this build)` after a
     canonical-path confinement check.
   - `--ple-only` is `Error::Unsupported`
     (`hf-to-gguf: Inkling 2 has no PLE tables; --ple-only is not supported`), checked before
     conversion. The SIGBUS input set is `input_files(dir)` plus `hf_quant_config.json`.
   - `quantize --type f16|bf16|f32` calls the same converter with `text_only: false`, so a vision
     tower still needs `hf-to-gguf --text-only` (`quantize` has no `--text-only`). A quantised
     `--type` uses `HfSource::open` → `Conversion::plan` and does not take this planner.

---

## 9. Cacheless Eval-Only Per-Depth Loop Exit NLL Probe (`inkling2_loop_depth_nlls`)

`rustymetal::nn::inkling2_loop_depth_nlls(model, tokens, mask)` (`nn/depth_probe.rs`), internal
`inkling2::forward_each_loop_depth_hidden` (`inkling2/depth_probe.rs`), and the C11 entry point
`rx_inkling2_loop_depth_nlls` (`crates/capi/src/models.rs`, `include/rustymetal.h`) evaluate
next-token mean NLL across every loop exit `k = 1..=num_passes` of an `inkling2_loop` model in one
cacheless, eval-only shared-prelude pass:

1. **Shared-prelude single pass and intermediate-exit isolation:**
   - Runs embedding + `tok_norm` and prelude layers `0..core_start` once (`cache = None`, `ck = false`),
     saving `(prelude, prelude_blocks)`.
   - For each pass `pass in 0..num_passes` (1-based depth `k = pass + 1`), runs core layers
     `core_start..core_end` (with `pass > 0` resetting to `(prelude, prelude_blocks)` and building
     cross-pass messages from `blocks[prelude_blocks.len() + 1..]`, logical slot `il = ip` on
     `pass == 0` and `N_phys + (pass - 1) * (core_end - core_start) + (ip - core_start)` on `pass > 0`),
     then runs `run_coda_and_output_mix` (`core_end..N_phys` + `output_res_query` depth mix + `[T, D]`
     reshape) and scores/drops `hidden_k` before pass `k + 1` begins.
   - Intermediate exits `k = 1..num_passes - 1` pass shallow-cloned `(cur.clone(), blocks.clone())`
     into the coda so coda block pushes never mutate the `blocks` vector entering pass `k + 1`. The
     final exit `k = num_passes` moves `(cur, blocks)` directly.
2. **Eval-only, LoRA dropout isolation, and active overlays:**
   - Installs RAII `lora::dropout_eval_guard()` (`lora/adapter/layer.rs`) to clear thread-local
     `ACTIVE_DROPOUT` for the duration of the probe and restore the prior state on drop/unwind.
   - Respects installed `model.adapter` and thread-local `ActiveAdapter` overrides (validated via
     `model.check_active_adapter()`) as well as in-place WSP edits.
3. **Chunked F32 NLL reduction and parity:**
   - `tokens` has length `T >= 2` (`id < vocab_size_unpadded`); `mask` has length `T - 1`, aligned to
     next-token targets `target[i] = tokens[i + 1]` predicted from hidden row `i` (`0 <= i < T - 1`).
   - Slices `hidden_k[0..T - 1]` when every target is scored, or gathers the selected row indices
     via `try_take_rows`, then streams rows through `LlamaModel::for_each_exact_logits_chunk`
     (`<= 128` rows per chunk, always `MatmulImpl::Exact`).
   - Each chunk computes `chunk_logits.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()?`,
     accumulates `sum_nll += f64::from(v)` in ascending scored-token order, and writes
     `(sum_nll / (n_scored as f64)) as f32` to output index `k - 1`.
   - Under `ExecMode::Exact` (the library/C11 default), every depth `k = 1..=num_passes` is `0-ULP`
     `GPU == CPU` and matches a standalone `num_passes = k` cacheless `forward_hidden` +
     `for_each_exact_logits_chunk` run. If the model is set to `ExecMode::Fast`, the decoder body
     follows `model.exec_mode` while the output projection stays `MatmulImpl::Exact`; `k = num_passes`
     still matches cacheless `forward_hidden` + `for_each_exact_logits_chunk` to `0 ULP`.
4. **Fail-closed refusals:**
   - `Error::Unsupported`: non-Inkling2 models, non-looped Inkling 2 (`loop_cfg == None`),
     `num_passes == 0`, active gradient tracing (`grad::is_tracing()`), active Inkling 2 WSP probe
     (`wsp_probe::is_active()`), active residual-stream steering (`model.steer.is_some()`), or
     sequence length exceeding `u32::MAX`.
   - `Error::InvalidArgument`: `tokens.len() < 2`, `mask.len() != tokens.len() - 1`, all-false mask
     (`n_scored == 0`), or any token id `>= vocab_size_unpadded`.

---

## 10. Stochastic Early-Pass Auxiliary Exit Loss (`--loop-aux-exit-weight`) & `--loop-passes` Clamping

1. **Preflight & `w = 0.0` identity (`validate_loop_aux_exit_weight`):**
   - `weight` must be finite in `[0.0, 0.5]`. When `weight == 0.0`, training takes the unmodified
     `batch_nll_sum` path (`0` extra ops, `0-ULP` identical to the un-flagged baseline).
   - When `weight > 0.0`, requires a single-span trainable looped model (`Inkling-2` or `Nanbeige`;
     `GLM 5.4` and non-looped / multi-span / `num_passes < 2` models are refused fail-closed with
     `Error::InvalidArgument`, checked header-only pre-load in `lora-train`).
   - `LoraTrainer::set_loop_aux_exit_weight` calls `no_pending()?` so `weight` cannot change across
     accumulated micro-batches.
2. **Deterministic early-pass sampling (`sample_aux_exit_pass`):**
   - Samples `k in 1..=P - 1` deterministically from `(seed, global_step, micro_idx)` via SplitMix64:
     - `z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add((u64::from(global_step) << 32) | u64::from(micro_idx))`
     - `z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9)`
     - `z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)`
     - `z ^= z >> 31`
     - `k = 1 + (z % (P - 1) as u64) as usize`
   - Because `global_step` equals `trainer.dropout_step` (persisted in `trainer_state.json`),
     cooperative yield (`exit 75`) and `--resume` sample the exact same `k` per micro-batch (`0-ULP`).
3. **Exact op order, future-pass isolation, and fork-add backward:**
   - **Inkling-2 (`inkling2::forward_hidden_with_aux`):** captures `(cur, blocks)` at the end of
     loop pass `k` (`pass + 1 == k`) before pass `k + 1` mutates `blocks`, then runs the coda +
     `output_res_query` depth mix under `lora::dropout_pass_guard(k as u32)` using only the
     truncated depth slots `blocks[0..=depth_k]` (matching §9 `inkling2_loop_depth_nlls`, zero
     future-pass leakage in forward or backward). Main pass `P` continues through the remaining
     passes and runs the coda under `dropout_pass_guard(0)`.
   - **Nanbeige (`checkpoint::hidden_nanbeige_with_aux`):** captures `x` at the end of pass `k`
     (`pass + 1 == k`) before the inter-pass norm.
   - **Loss & scaling (`batch_nll_sum_with_aux`, `batch_loss_with_aux`):** computes `main_sum` and
     `aux_sum` via the unmasked-row `LOSS_CHUNK_ROWS = 128` chunked-CE custom VJP and forms
     `total_sum = add(main_sum, mul(aux_sum, f32(w)))`. Single-batch `step_batch` (`batch_loss_with_aux`)
     divides each sum by `f32(targets)` (`BinaryOp::Div`), while `accumulate` + `apply` (`step_accum`)
     multiplies the accumulated sums and gradients once at optimizer step commit by
     `c = div(1.0, f32(total_targets))` (`BinaryOp::Mul`, matching `batch_loss` vs `accumulate`/`apply`).
     `loss_main` and `loss_aux` are reported separately in `StepStats` and checked for finiteness pre-commit.
   - **Checkpointing & T2 parity:** Unrolled trunk backward accumulates the fork gradient
     `g_in^(k) = g_from_pass_{k+1}^(k) + w * dL_k/dh^(k)` at pass `k` identically for `ck = 0` and
     `ck = 1` (`0-ULP` `ck = 0 == ck = 1` and `0-ULP` `Device::Gpu == Device::Cpu`, verified in
     `crates/rustymetal/tests/inkling2/loop_aux_and_guards.rs` with `dropout > 0`, unfrozen coda,
     `accum = 2`, and central finite-difference gradient checks).
4. **Runtime pass clamping (`LlamaModel::set_loop_passes`, `--loop-passes N`):**
   - Clamps a single-span looped decoder (`Inkling-2`, `Nanbeige`, `GLM 5.4`) to `N in 1..=P`
     (syncing `config.num_layers = nb.logical_layers()` on `Nanbeige` and truncating `loop_gates` on
     `GLM 5.4`). Refused header-only pre-load (`looped_layer_spans_from_path`, `exit 2`) for
     non-looped models, bidirectional encoders, or `N` outside `1..=P`. Clamped Inkling-2 depth `k`
     matches §9 `inkling2_loop_depth_nlls` entry `k - 1` to `0 ULP`.
