# Floating-Point Contract: NemoChonk (`nemochonk` / Mistral 5 Nano & Flash)

This contract specifies the Tier-2 (`ExecMode::Exact`, `0-ULP` GPU == CPU == `crates/reference`)
and Tier-1 (`ExecMode::Fast`, bounded) semantics for `Arch::NemoChonk`
(`general.architecture = "nemochonk"`, Hugging Face `nemotron_shortcut`: Mistral 5 Nano 95B-A7B
and Flash 422B-A24B).

In `ExecMode::Exact` (Tier 2), every primitive produces bit-identical `to_bits()` outputs between
`Device::Gpu`, `Device::Cpu`, and `crates/reference`. In `ExecMode::Fast` (Tier 1), dedicated
GDP, 2-matrix GGUF `ClampedReLU2`, and FP32 DSA decode fast paths run within the explicit bounds
documented in §3–§5 and §7.

---

## 1. Architecture & Schedule

- **Dimensions:** `d_model = 3072` (Nano, `40` trunk blocks + optional `blk.40` MTP) or `5632`
  (Flash, `52` trunk blocks); `vocab_size = 262144` (untied `token_embd.weight` and
  `output.weight`, `tie_word_embeddings = false`).
- **Positional encoding:** Pure `NoPE` (`rope::DEFAULT_PARTIAL_FACTORS = 0.0` for `"nemochonk"`
  and `"nemotron_shortcut"`). Zero RoPE dispatches on attention or DSA indexer.
- **Header-driven per-block schedule:** The GGUF loader sets `layers = block_count - nextn_predict_layers`
  and requires `layers > 0`. Each trunk block `i in 0..layers` has:
  - Mixer kind: `Gdp` iff `head_count_kv[i] == 0`, else `SparseMqa` (`head_count_kv[i] == 1`,
    uniform positive `head_count[i] == num_heads`; `head_count[i] == 0` or mismatch fails closed).
  - Optional FFN (`Option<NemoChonkFfnKind>`):
    - `None` (mixer-only) when `feed_forward_length[i] == 0 && expert_feed_forward_length[i] == 0`.
    - `Some(Dense(ff))` when `feed_forward_length[i] > 0 && expert_feed_forward_length[i] == 0`.
    - `Some(Moe(ff_exp))` when `feed_forward_length[i] == 0 && expert_feed_forward_length[i] > 0`.
    - Both non-zero in the same block is refused fail-closed with
      `"nemochonk: block {i} invalid FFN schedule: {reason}"`.
  - Inline MTP (`nextn_predict_layers in {0, 1}`): `0` leaves `mtp = None`; `> 1` fails closed with
    `"nemochonk: unsupported nextn_predict_layers {n} (expected 0 or 1)"`. When `1`, `blk.{layers}`
    must be Sparse-MQA + MoE (`head_count_kv[il] == 1`, `num_heads > 0`, `num_kv_heads == 1`,
    `head_count[il] == num_heads`, `feed_forward_length[il] == 0`,
    `expert_feed_forward_length[il] > 0`), else fails closed with
    `"nemochonk: MTP block {il} must be Sparse-MQA + MoE"`. MTP expert count is derived from
    `blk.{il}.ffn_up_exps.weight` `dims[2]` (cross-checked against `ffn_down_exps`, `ffn_gate_inp`,
    `exp_probs_b.bias`, and optional `nemochonk.mtp.expert_count`, never trunk `expert_count`, for
    REAP compatibility). MTP `expert_used_count` reads per-layer `nemochonk.expert_used_count[il]`
    directly (falling back to trunk `num_experts_per_tok` only when absent) and fails closed if
    `mtp_used == 0 || mtp_used > mtp_experts`.

---

## 2. Static FP32 3-Stream Wide Residual

`num_streams = 3` (`hyper_connection.count = 3`). The initial stream state is the token embedding
widened to `F32` and broadcast across 3 streams: `X in F32[B, T, 3, D]`.

At HF load / `hf_to_gguf` conversion (precomputed once in `F32` and stored in GGUF):
- `read[k]  = sigmoid_f32(read_logit[k])` (`hc_attn_read`, `hc_ffn_read`, `hc_moe_read`, `hc_head_read`)
- `write[k] = mul(2.0, sigmoid_f32(write_logit[k]))` (`hc_attn_write`, `hc_ffn_write`)
- `mix[i,j] = diag(sub(1.0, mul(max_forget, sigmoid_f32(-retention_logit[k]))))` with
  `max_forget = 0.1` (`hc_attn_mix`, `hc_ffn_mix`)

GGUF loader checks:
- All `hc_*_read`, `hc_*_write`, `hc_*_mix` weights must be finite; non-finite values fail closed
  with `"nemochonk: block {i} {param} contains non-finite weight"`.
- Every off-diagonal entry `(i != j)` of `hc_{attn,ffn}_mix.weight` must be `== 0.0` (diagonal
  static wide residual only, zero Sinkhorn); non-zero off-diagonals fail closed with
  `"nemochonk: hc_{name}_mix has non-zero off-diagonal entry at ({i},{j})"`.

Operations (strictly `F32`, **no FMA**):
- **Read (3-term left fold):**
  `sum = add(add(mul(read[0], X[0]), mul(read[1], X[1])), mul(read[2], X[2]))`
  `h_in = RMSNorm(sum, norm_weight, eps = 1e-5)` (cast to activation dtype for projections).
- **Write (diagonal update):**
  For each stream `k in 0..3`:
  `Y[k] = add(mul(mix[k, k], X[k]), mul(write[k], u_f32))`
- **Shortcut MoE order:** On blocks with an MoE FFN, `shortcut = read(hc_moe_read, ffn_pre_exp_norm)`
  is computed from `X` **before** the mixer writes to `X`; after the mixer writes, `cur =
  read(hc_ffn_read, ffn_norm)` feeds the shared expert while `shortcut` feeds the routed MoE path.
- **Final readout:** `read_head = add(add(mul(head_read[0], X[0]), mul(head_read[1], X[1])),
  mul(head_read[2], X[2]))`, then `output_norm` (`RMSNorm`, `eps = 1e-5`), then `output.weight`
  with `unemb_logits_in_fp32 = true` (hidden sliced to last token on `last_only` before `lm_head`).

---

## 3. Gated DeltaProduct (`GDP-3`) — Native `GatedDeltaProduct` & `FastGatedDeltaProduct`

Parameters: `H = ssm.group_count == ssm.time_step_rank` (`num_groups == num_heads`: `24` Nano,
`40` Flash; mismatch fails closed with `"nemochonk: gdp num_groups {g} must equal num_heads {h}"`),
`Dk = ssm.state_size = 128` (`<= MAX_DK = 256`), `Dv = ssm.inner_size / H = 64`,
`R = num_householder = 3` (`>= 1`), `K_conv = ssm.conv_kernel = 4`.

1. **Projections & layout:**
   - `q = wq(h)` `[B, T, H * Dk]`
   - `k = wk(h)` `[B, T, R * H * Dk]` (step-major `[R, H, Dk]` in GGUF; HF `[H, R, Dk]` reordered
     during `hf_to_gguf`)
   - `v = wv(h)` `[B, T, R * H * Dv]` (step-major `[R, H, Dv]` in GGUF)
   - `gate = wg(h)` `[B, T, H * Dv]`
   - `a = ssm_alpha(h)` `[B, T, H]`, `b = ssm_beta(h)` `[B, T, R * H]` (step-major `[R, H]` in GGUF)
   - Any GDP multi-step projection dim not divisible by `3 * H` fails closed with
     `"nemochonk: GDP projection {name:?} dim {got} is not divisible by 3 * {heads}"`.
2. **Causal depthwise `conv=4` + `SiLU`:**
   - `qkv = concat([q, k, v], -1)` with `conv_dim = H * (Dk + R * (Dk + Dv))` (`16896` Nano,
     `28160` Flash), matching the `llama.cpp PR #35028` GGUF schema (`blk.{i}.ssm_conv1d.weight`
     concatenates unreordered `q_conv1d` first, followed by `[H, 3, D] -> [3, H, D]` reordered
     `k_conv1d` and `v_conv1d`; implemented in `crates/rustymetal/src/nemochonk/{config,gdp}.rs`
     and `crates/rustymetal/src/hf_to_gguf/nemochonk/{plan,io}.rs`).
   - Tap accumulation order follows `FP_CONTRACT_LINEAR_ATTENTION.md`, followed by `silu_f32`.
3. **L2 normalization (`q, k` only; `v` unnormalized):**
   - `l2_norm(x) = x * rsqrt(sum_tree(x * x) + 1e-6)` over `Dk`.
   - `q_hat = l2_norm(q) * rsqrt(f32(Dk))` (`sigma = rsqrt(128.0)`).
   - `k_hat[r] = l2_norm(k[r])` for `r = 0..3`.
4. **Gates (`F32`):**
   - `ssm_a` stores precomputed `-exp_f32(A_log)` (`F32[H]`); `dt_bias` is `F32[H]`. Both must be
     finite at load.
   - `g = mul(ssm_a, softplus_f32(add(a_f32, dt_bias)))` where `softplus(x) = x > 20 ? x : log(1 + exp(x))`.
   - If `ssm.decay_min` (`< 0`) is present, clamp `g = min(max(g, decay_min), 0.0)`.
   - `alpha_0 = exp_f32(g)` (`[B, T, H]`).
   - `beta = R_dt(sigmoid_f32(b_f32))` widened to `F32` (**no `x2` multiplier**).
5. **Native `Prim::GatedDeltaProduct` (T2) & `Prim::FastGatedDeltaProduct` (T1):**
   - Recurrent state `S` has shape `[B, H, Dv=64, Dk=128]` (`F32`, `24.0 MiB` Nano / `50.0 MiB`
     Flash across all GDP layers; never triplicated).
   - The primitive requires six `F32` inputs on one device with shapes `q [B,T,Hk,Dk]`,
     `k [B,T,R,Hk,Dk]`, `v [B,T,R,Hv,Dv]`, `alpha [B,T,Hv]`, `beta [B,T,R,Hv]`,
     and `state [B,Hv,Dv,Dk]`. It requires positive dimensions, `Hv % Hk == 0`,
     and `Dk <= 256`. Value head `h` reads Q/K head `h / (Hv / Hk)`. The optional
     mask must be on the same device with shape `[B,T]`. U32 masks are used directly;
     other masks are cast to F32 and compared with zero.
   - **T2 `Prim::GatedDeltaProduct` (`crates/kernels/src/msl/gdp.metal`, `Domain::LinearAttn`,
     CPU and whole-tensor reference share `reference::linear_attention::gdp_column`):** Runs all `R` Householder steps
     per token in registers (`s_t` multiplied by `alpha_0` on `r == 0` only, then `R` rank-1 updates
     with `(k_hat[t, r], v[t, r], beta[t, r])` using stride-32 per-lane FMA chains `i = lane + 32*e`
     and butterfly xor `16, 8, 4, 2, 1` reduction `rx_butterfly_sum` / `lane_sum`, followed by
     **one** query readout in the same stride-32 FMA + xor `16, 8, 4, 2, 1` order per token).
     Each update uses `delta = mul(sub(v, dot(S, k)), beta)` and `S_i = fma(k_i, delta, S_i)`.
     GPU uses `gdp_t1_f32_e*` for a single token and `gdp_f32_e*` for longer chunks.
     For the same inputs, mask, and ordered recurrence, Exact returns bit-identical
     (`0-ULP`) state and readout across GPU, CPU, and `crates/reference`, comparing
     reference results with the corresponding F32 store semantics in §3.6.
     The finite-input parity fixture also checks the earlier flattened `GatedDeltaRule`.
   - **T1 `Prim::FastGatedDeltaProduct` (`crates/kernels/src/msl/fast/gdp_t1.metal`,
     `Domain::FastGdp`):** Uses `t1_gdp_f32_vec4_c{CPS}_e{NE4}` when `Dk % 4 == 0`
     and `q`, `k`, and `s_in` have 16-byte-aligned offsets. `NE4 = ceil(Dk / 128)`;
     each simdgroup handles one value column for `T <= 4` and two for `T > 4`. The
     scalar fallback uses `t1_gdp_f32_e{ceil(Dk / 32)}` with one value column. Both
     use `simd_sum` and FMA rank-1 state updates. Each lane accumulates `float4` dot
     products on the vector path and a scalar FMA chain on the scalar path. The Fast
     entry point on CPU uses the T2 primitive.
   - **Autodiff / VJP:** `Prim::GatedDeltaProduct`, `Prim::FastGatedDeltaProduct`, and
     `Prim::FastGatherGgufClampedRelu2` are inference-only; `grad.rs` refuses backward fail-closed
     with `Error::Unsupported`.
   - `s_next` is detached (`s1.try_copy()?`) when snapshotted so `[state | y]` is never pinned.
   - When step capture is requested without a pad mask, `gdp_with_steps` reruns GDP on
     axis-1 prefixes `0..m` for `m = 1..T-1`. Masked calls return no prefix states.
6. **Pad-token bitwise invariance:**
   - When `pad_mask` (`[B, T]`, non-zero = pad, `0` = real; shape mismatch returns
     `"gdp: pad_mask shape {got:?} must match [{b}, {t}]"`) is supplied:
     - `conv` window freezes across pad rows (carrying pre-pad `K-1` rows bit-identically).
     - Both tiers skip the padded token's `q/k/v/alpha/beta` in the recurrence, bypass
       state arithmetic, and write `+0.0` to `y`.
     - On an all-pad batch row, T2 CPU and GPU and both T1 GPU kernels copy the
       raw `s_in` bits, preserving NaN payloads, `-0.0`, and subnormals. The T1
       vector path copies `uint4` values and the scalar path copies `uint` values.
       Active T1 rows store the FP32 recurrence result. On active T2 rows the
       recurrence treats subnormal operands as signed zero (DAZ), flushes tiny
       results (FTZ), and canonicalizes NaNs on F32 stores.
     - Pad rows emit `+0.0` for mixer output.
7. **Post-recurrence gated group norm:**
   - Gate BEFORE norm: `g_y = mul(y, silu_f32(gate))` reshaped `[B, T, H, Dv]` (`num_groups == H`).
   - Per-head `RMSNorm(g_y, ones[Dv], eps = 1e-5)` reshaped `[B, T, H * Dv]`, multiplied by
     `ssm_norm.weight` (`[H * Dv]`), then `wo(out)`.

---

## 4. `ClampedReLU2(16.0)`, Shortcut Latent MoE & Router Bias

- **`ClampedReLU2(c)` (`c = 16.0`):**
  - Validate `c.is_finite() && c > 0.0`, else
    `"nemochonk: ClampedReLU2 clamp {c} must be finite and > 0"`.
  - T2 `0-ULP` sequence in `F32`:
    `t = softcap_f32(x_f32, c) = mul(tanh_f32(mul(x_f32, div(1.0, c))), c)` (`div(1.0, 16.0) = 0.0625`
    exact), `r = maximum(t, +0.0)` (`relu`, canonical NaN on NaN), `out = mul(r, r)`, rounded to
    activation dtype.
  - Boundary values: `+inf -> 256.0`, `-inf -> +0.0`, `-0.0 -> +0.0`, `NaN -> canonical 0x7fc00000`.
  - T1 fused 2-matrix GGUF `ClampedReLU2(16.0)` (`Prim::FastGatherGgufClampedRelu2`, strictly
    outside T2 `ExecMode::Exact` and gated strictly to `c == 16.0_f32`; other finite positive clamps
    fall back to unfused `softcap_f32` + `relu` + `mul`): reuses existing 1-matrix
    `t1_moe_gguf_qmv`, `t1_moe_gguf_bucket_qmv`, `t1_moe_gguf_mm16`, and `t1_moe_gguf_mm{32,64}`
    kernels (`0` new PSOs) via `P.aux == 2u` and `c = as_type<float>(uint(P.w_ns))`. Uses a
    fast-math-safe raw-bit NaN guard `(as_type<uint>(s) & 0x7fffffffu) > 0x7f800000u -> 0x7fc00000`,
    `s <= 0 -> +0.0`, and for `x = s / c > 0` evaluates the 5-term minimax polynomial on `x < 0.625`
    and `fast::tanh(clamp(x, -15.0f, 15.0f))` on `x >= 0.625`, squaring `c * th` in `F32` and
    rounding **once** to activation dtype (`+inf -> 256.0`, `-inf/-0 -> +0.0`, `NaN -> 0x7fc00000`).
    Fusion requires GPU Fast capabilities, a supported T1 GGUF format, positive `K` divisible
    by 32, and `ceil(rows / 16) + E < 65535` when bucketed. Interleaved Q4_0/Q4_K
    dispatch (`use_moe_q40_il`/`use_moe_q4k_il`) requires `P.aux <= 1u`. The finite
    output range `[0, 256]` fits the down projection's `half` input tiles.
  - Used by routed experts, shared experts, and dense MLP blocks.
- **Router (`router_bias_space = "score"` pinned):**
  - Refuse any `router_bias_space != "score"` fail-closed with
    `"nemochonk: router_bias_space {space:?} unsupported; only \"score\" is implemented"`.
  - `s[e] = sigmoid_f32(logit[e])`; top-`k` (`10`) selection on `add(s[e], exp_probs_b[e])`
    (ties lower expert id, `-0.0 == +0.0`, subnormals flushed, `NaN` last); weights are unbiased
    `s[e]` of the top-`k` experts, renormalized `w / (sum + 1e-20)` when `expert_weights_norm` is
    true, then multiplied by `expert_weights_scale` (`3.16`), rounded to activation dtype.
- **2-Matrix Latent MoE + `fc2_norm` (`ffn_routed_norm`):**
  - Refuse `blk.{i}.ffn_gate_exps.weight` fail-closed with
    `"nemochonk: block {i} unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"`.
  - `latent_in = ffn_latent_down(shortcut)` (`3072 -> 768` Nano / `5632 -> 1536` Flash).
  - Routed experts: `y_e = down_e(ClampedReLU2(16.0, up_e(latent_in)))`.
  - Combine routed FP32 latent partials (`dot_chain` FMA via `crate::moe::combine`) -> round **ONCE**
    to activation dtype -> `ffn_routed_norm` (`RMSNorm`, `eps = 1e-5`) -> `ffn_latent_up` ->
    add shared expert `ffn_down_shexp(ClampedReLU2(16.0, ffn_up_shexp(cur)))`.

---

## 5. Strict FP32 DSA Indexer & `16Q/1KV D=256` NoPE MQA

- **Indexer (`H_idx = 4` Nano / `8` Flash, `D_idx = 128`, `top_k = 2048`, `kpool = 1`):**
  - All indexer arithmetic runs strictly in `F32` (never narrowed to `F16`/`BF16`):
    - `k = LayerNorm_f32(indexer.attn_k(x), indexer.k_norm.weight, indexer.k_norm.bias, eps = 1e-6)`
      (`[B, T_q, D_idx]`, 1 shared key head), cached in `cache.qwen4_idx_k[i]`.
    - `kpool == 1`: `cache.qwen4_idx_pool[i]` is ALWAYS `None` (`0 B` allocated).
    - **Silent non-error fallback:** When `n_kv <= top_k` (`<= 2048`), skip `q` / `weights` / top-k
      selection and run full causal attention with zero warning.
    - When `n_kv > top_k`:
      - `q_in = LayerNorm_f32(x_f32, indexer.q_norm.weight, indexer.q_norm.bias, eps = 1e-6)`
      - `q = reshape(indexer.attn_q_b(q_in), [B, T_q, H_idx, D_idx])` (`F32`, unrounded `q_in`)
      - `w = mul(indexer.proj(x)_f32, rsqrt(f32(D_idx * H_idx)))` (`[B, T_q, H_idx]`)
      - `scores[b, t, s] = sum_{h=0..H_idx-1} mul(w[b, t, h], relu(dot_chain(q[b, t, h], k[b, s])))`
        (left fold over `h = 0..H_idx - 1`).
      - **T1 decode fast path (`T_q == 1`, `ExecMode::Fast`):** reshapes `[B, H_idx, D_idx]` @
        `[B, D_idx, T_k]` (`b_rs == 1`, zero-copy transpose of `k_vis`) through `FastMatmul`,
        selecting `t1_dense_mv_kc_m4_f32` for four index heads and `t1_dense_mv_kc_m8_f32`
        for eight when GPU GEMV layout and alignment requirements are met. Q, K and
        accumulation stay in F32.
      - Tiling: when `t_k > 4096` and `t_q > 64`, tile `t_q` into chunks of `<= 64` rows for
        `Prim::QsaSelect` (`r = 1`, `b_top = top_k`) to bound bitonic scratch memory.
      - Selection: top-`top_k` over causal-visible keys (`0..=offset + i`), ties lowest key index,
        `-0.0 == +0.0`, `NaN` last, selected indices emitted in ascending order.
- **NoPE MQA (`16` Q / `1` KV, `D = 256`):**
  - Scale `1.0 / sqrt(256.0) = 0.0625`.
  - Uses `sparse_gqa_attention_cached_with` (`Prim::QsaAttention` in Exact mode or
    `Prim::FastQsaAttention` in Fast mode when `Gathered`; exact causal attention when `AllCausal`).
  - **T1 split-K occupancy rule (`eval/fast_attn.rs` `encode_qsa_gpu`):** With `g = H / H_kv` and
    `base_tgs = T_q * B * H_kv * ceil(g / 8)`, low-occupancy calls (`base_tgs <= 4`, including
    `16Q/1KV` decode at `B = 1, T_q <= 2`) use `min_keys = 16` (one `BC = 16` tile) and
    `max_splits = 64` (reaching `128` TGs for `16Q/1KV` with `2048` keys); higher occupancy uses
    `(min_keys, max_splits) = (64, 32)`. `max_useful_splits = clamp(max_keys / min_keys, 1, max_splits)`,
    and when `base_tgs < 256 && max_useful_splits > 1`,
    `n_splits = clamp(min(ceil(256 / max(base_tgs, 1)), max_useful_splits), 2, max_splits)`, else `1`.

---

## 5.1 Inline Multi-Token Prediction (MTP — `blk.{layers}`)

When `nextn_predict_layers == 1` (and not suppressed via `skip_mtp`), `blk.{layers}` runs as a
plain single-stream Sparse-MQA + 2-matrix MoE draft block (zero `hc_*` hyper-connection tensors,
zero recurrent GDP state, default depth `NEMO_MTP_DEFAULT_K = 3`):

1. `e = RMSNorm(tok_embd(tokens), nextn.enorm, eps)` (rounded to activation dtype `act_dt`).
2. `h = RMSNorm(h_in, nextn.hnorm, eps)` (rounded to `act_dt`), where `h_in` is the trunk's
   post-`output_norm` hidden state (`[1, T, D]` F32) at step `0`, or the previous step's `h_next`
   (post-`shared_head_norm`) on chained steps `m >= 1`.
3. `x = F32(nextn.eh_proj(concat([e, h], axis=-1)))` (`[e, h]` order).
4. `cur = R_act(RMSNorm(x, attn_norm, eps))`.
5. `residual = add_f32(x, F32(mqa_dsa(cur)))` (1-layer MQA + FP32 DSA indexer cache with `O(1)`
   rollback/truncation; `--kv-window` / `--kv-quant` refused fail-closed).
6. `ffn_cur = R_act(RMSNorm(residual, ffn_norm, eps))`.
7. `routed = R_act(RMSNorm(x, ffn_pre_exp_norm, eps))` if `ffn_pre_exp_norm.weight` is present,
   else `ffn_cur`.
8. `out = add_f32(residual, F32(moe(ffn_cur, routed)))` (`blk.{il}.ffn_gate_exps.weight` refused
   fail-closed with `"nemochonk: block {il} unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"`).
9. `h_next = RMSNorm(out, nextn.shared_head_norm, eps)` (`F32`, forwarded to chained step `m + 1`).
10. Draft logits: `lm_head(h_next)` with `unemb_logits_in_fp32` (no second `output_norm`).

In `ExecMode::Exact` (Tier 2), `NemoChonkMtpHead` forward, chained `depth = 3`, REAP-pruned
mismatched MTP expert counts, and end-to-end speculative decode (`MtpHeadRef::generate_with_sampler_in`,
exercising `gdp_with_steps` rollback + MQA/DSA truncation) match CPU and unaccelerated token-by-token
decode **`0-ULP`** (`to_bits()`).

**Slot persistence (`"mtp_nemochonk"`):** `MtpState::NemoChonk` serializes `len`, optional `K`/`V`,
and optional `idx_k` under section `"mtp_nemochonk"` (`serve/slot_store.rs` decodes or cleanly drops
it when `mtp_cfg.is_none()`). `NemoChonkMtpState::read_state` refuses `--kv-window` / `--kv-quant`
overrides (`Error::Unsupported`) and fails closed with `Error::Format` on any shape/dtype invariant
violation: `len == 0` must carry neither `kv` nor `idx_k`; `len > 0` requires both `K` and `V` of
rank 4 with matching shapes `[B >= 1, 1, cap >= len, D > 0]` and matching dtypes, plus `idx_k` of
rank 3 `F32` with shape `[B, cap >= len, D_idx > 0]` matching batch `B`. Trunk weight accounting
(`NemoChonkExtra::arrays`) excludes MTP weights, which are walked separately by
`mtp::weights::head_arrays` to avoid double counting.

### External `--mtp-model` sidecar (`nemochonk::mtp_sidecar`, `gguf::nemochonk_sidecar`, `serve::spec_sidecar`)

A standalone NemoChonk MTP GGUF (`--mtp-model PATH` on `generate`/`serve`; per-model `"mtp_model"` in
`--models-config`, refused under `"defaults"`) attaches onto `model.nemochonk.mtp` (`from_sidecar = true`)
and executes the exact same 10-step Sparse-MQA + 2-matrix MoE draft block, `0-ULP` Exact speculative
decode, and `"mtp_nemochonk"` slot persistence as an inline MTP head.

- **Pre-load header-only validation (`precheck_mtp_model` / `precheck_gguf`):** runs before trunk
  weight loading (CLI exit `2` on `Error::InvalidArgument`) and refuses:
  - missing value (`"--mtp-model needs a value"`) or duplicate flag
    (`"duplicate --mtp-model: specify at most one MTP sidecar"`),
  - `--no-mtp`/`--mtp 0`, `--adapter`/`--lora*`/`--fuse-adapter`, `--draft-model`, or `--draft-head`
    (`"--mtp-model cannot be combined with --no-mtp/--mtp 0, --adapter, or --draft-model"`),
  - `--embeddings` (`"--embeddings cannot be combined with --mtp-model"`),
  - bidirectional encoders (`"--mtp-model does not apply to a bidirectional encoder model"`),
  - `rustymetal.draft_head` sidecars
    (`"--mtp-model expects a NemoChonk MTP GGUF, not a rustymetal.draft_head sidecar (use --draft-head)"`),
  - non-GGUF or non-`nemochonk` trunks (`"--mtp-model is only supported for NemoChonk GGUF checkpoints"`),
  - dual inline + external MTP when the trunk already contains `blk.{n}.nextn.*` or `nextn_predict_layers > 0`
    (`"nemochonk: inline blk.{block_idx} MTP and --mtp-model sidecar are mutually exclusive"`).
- **Sidecar layout & geometry validation (`validate_sidecar_gguf` / `validate_sidecar_tensors`):**
  rejects Hadamard-folded weights (`prism.hadamard.*`), requires `general.architecture == "nemochonk"`,
  `nextn_predict_layers in {0, 1}`, and strictly one `blk.{il}` block whose tensors belong to
  `MTP_LAYER_TENSORS` (companion NVFP4 `.scale` tensors allowed; `ffn_gate_exps.weight` and missing
  `blk.{il}.nextn.enorm.weight` refused). Verifies exact agreement with the trunk on `d_model`
  (including `eh_proj` `[2 * D, D]`), `vocab_size`, `num_heads`, `num_kv_heads`, `head_dim`,
  `dsa_num_heads`, `dsa_head_dim`, `dsa_top_k`, and `moe_latent_size`, plus
  `router_bias_space == "score"`, `expert_gating_func == 2`, `expert_shared_count == 1`,
  `feed_forward_length == 0`, `ff_exp > 0`, REAP-safe `mtp_experts` derived from sidecar tensor dims,
  and `mtp_used in 1..=mtp_experts`.
- **Effective depth, sizing & persistence identity:** `LlamaModel::effective_mtp_draft_k` keeps
  `NEMO_MTP_DEFAULT_K = 3` when `from_sidecar` is true and no explicit `--mtp` override is given
  (even on Rung 2/3 offloaded trunks), and CLI/config sets `ExplicitServeOverrides::SPEC_K` so a
  cached `tune_profile.json` `spec_k = 0` cannot disable the sidecar. Router memory estimates charge
  sidecar weight bytes plus `NEMO_MTP_KV_BYTES_PER_TOKEN = 1536` (`1.5 KiB/tok * ctx * slots`), and
  persistence folds `+mtp:<file_identity(sidecar)>` into `persist.model_id`.

---

## 6. Memory Accounting & `hf_to_gguf` Streaming Rules

- **KV + DSA accounting:**
  - Nano (`8` Sparse-MQA layers, `1` KV head, `D = 256`, BF16 store): `8.0 KiB/tok` K+V +
    `4.0 KiB/tok` FP32 shared `idx_k` (`0 B` `idx_pool`) = **`12.0 KiB/tok`** (`12288 B/tok`).
    With inline MTP loaded (`+1` Sparse-MQA + FP32 DSA layer = `+1.0 KiB/tok` K+V + `+0.5 KiB/tok`
    FP32 `idx_k` = **`+1.5 KiB/tok`**, `0 B` GDP state): **`13.5 KiB/tok`** (`13824 B/tok`).
  - Flash (`12` Sparse-MQA layers): `12.0 KiB/tok` K+V + `6.0 KiB/tok` FP32 `idx_k` = **`18.0 KiB/tok`**
    (**`19.5 KiB/tok`** with inline MTP loaded).
  - GDP-3 recurrent state (`S` FP32 `[H, 64, 128]` + 3-row `conv` `[3, conv_dim]`):
    **`~27.0 MiB` Nano** (`24.0 MiB` `S` + `~3.0 MiB` `conv`) / **`~56.25 MiB` Flash** (`50.0 MiB` `S`
    + `~6.25 MiB` `conv`).
- **`hf_to_gguf` & direct quantization streaming rules (`0-ULP`):**
  - Zero `mmap`, zero `unsafe`, zero GPU init: parse safetensors headers via plain `std::fs::File`,
    read tensor payloads via positioned `kernels::metal::sys::fs::read_exact_at` under the unified
    `SLAB_BUDGET_BYTES = 64 MiB` cap (`gguf_write::slab_rows_for_budget`) across `Direct`,
    `GdpReorderRows` (`[H, 3, D] -> [3, H, D]`, coalescing contiguous source-row runs within each
    ascending output-row slab where the slab step can split a `D`-row span;
    `hf_to_gguf/nemochonk/io.rs:238-301`), `GdpConvCat`, and `ExpertSlabs`
    (`hf_to_gguf/nemochonk/io.rs`, matching the unified `64 MiB` quantizer slab cap in
    `gguf_quantize.rs`) through chunked `GgufWriter::begin_tensor` / `write_tensor_chunk` /
    `end_tensor`.
  - `NemoChonkSource` (`hf_to_gguf/nemochonk.rs`) also backs `gguf_quantize::HfSource` (when
    `ple_export != PleOnly`), so `rustymetal quantize --input <nemochonk-hf-dir>` streams 2-D and
    3-D tensor rows without materializing a full tensor or intermediate GGUF, encoding ordinary
    quantized target rows via `quantize_row_into` (passthrough copies bytes, float targets cast,
    and `NVFP4` companions use `encode_nvfp4_scaled`), preserving per-expert imatrix weights and
    whole-file byte parity with two-step convert-then-quantize (verified for `NVFP4`, `TQ1_0`, and
    `TQ2_0` in `crates/rustymetal/tests/nemochonk/convert_and_surface.rs:315-328`;
    [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md) §4).
  - Structural REAP calibration (`reap-collect`) and raw-byte trunk slicing (`reap-slice`) preserve
    inline MTP blocks and validate `nemochonk.mtp.expert_count`; see [FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md) §§2–4.
  - Skip `*.qscale_weight` ONLY when paired `<base>.weight` is `BF16`/`F16`/`F32` (never multiply
    `W * qscale_weight`); verify BF16 finiteness directly on raw `u16` (`(bits & 0x7f80) != 0x7f80`,
    `0-ULP` copy). Emit once to stderr:
    `"hf_to_gguf: note: skipping {n} BF16 qscale_weight metadata tensors (weights already scaled)"`.
  - Refuse `FITQ`, `F8_E4M3`/`F8_E5M2`, orphan `*.qscale_weight`, and `consolidated-*.safetensors`.
  - Refuse a resolved destination that matches a discovered shard or a path in the
    [shared converter input list](QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output).

---

## 7. Numerical Tolerance Rule

- **Tier T2 (`ExecMode::Exact`):** **`0-ULP`** (`to_bits()` identical) across `Device::Gpu`,
  `Device::Cpu`, and `crates/reference` for every NemoChonk primitive, pad-mask invariance, and
  `hf_to_gguf` BF16 trunk copy.
- **Tier T1 (`ExecMode::Fast`, Slice 2):** Bounded, never cross-tier `0-ULP` tested against T2:
  - `Prim::FastGatedDeltaProduct`: the finite-input fixtures compare state and output against
    T2 using `abs(got - ref) <= 2e-5 + 2e-5 * abs(ref)`. The vec4 c1/c2 pad fixtures test
    state carry and `y == +0.0` with non-finite padded inputs. GDP keeps state in
    registers and requires zero threadgroup scratch, with no threadgroup allocation
    or binding. All 12 GPU pipelines require `kernelRegisterSpill=0`.
  - `Prim::FastGatherGgufClampedRelu2` (`P.aux == 2u`, `c == 16.0_f32` only, strictly outside T2):
    MXFP4 fixtures compare the single-rounded `F32 -> dt` epilogue against the unfused
    activation on F32 T1 matmul sums. The thresholds are `<= 8 ULP` (`F32`),
    `<= 3 * 2^-8 * max(|v|, |v_ref|)` (`BF16`), and
    `<= 3 * 2^-11 * max(|v|, |v_ref|) + 2 * 2^-24` (`F16`).
    For each affected existing pipeline, compare the ordinary and thread-invariant
    register-spill flags separately against the same-named baseline pipeline. Neither
    flag may change from 0 to 1.
  - T1 FP32 DSA decode (`t1_dense_mv_kc_{m4,m8}_f32`): 100% FP32 accumulation (`0` `half`).
  - T1 low-occupancy `FastQsaAttention` split-K (`16Q/1KV, D = 256, keys = 2048`, `Tq in {1, 2, 3}`
    with full and partial row counts): `tests/attention_fast/main.rs` checks
    `abs(got - ref) <= 2e-2 + 2e-2 * abs(ref)` against Exact.

`spillcheck` reports `kernelRegisterSpill` and `kernelThreadInvariantRegisterSpill`
separately and exits with status 1 if either flag is set on any audited pipeline.
It does not measure SRAM usage. The prior M3 Ultra reflection check (macOS build
`26C62`, candidate `219ebcf0`, baseline `1668c64d`) recorded ordinary/thread-invariant
flags `0/1` for all 12 GDP pipelines. All three existing MXFP4 bucket-QMV act
variants recorded `1/1` on both builds, and no shared pipeline gained either flag.

---

## 8. Slice 3: Pixtral `mmproj`, SSD MoE Pre-Mixer Overlap & `TurnRewindRing`

- **Pixtral `mmproj` (`vision.rs`, `vision/pixtral.rs`):**
  - Unlocked for `model.nemochonk.is_some()` via `vision::attach` and `qwen4::mm::embed`
    embedding splice in `nemochonk::forward` (`qwen4::mm::model_tokens` in `nemochonk::mtp`).
  - Validates adjacent-pair (`traditional = true`) 2-D rotary layout (`head_dim % 4 == 0`,
    `clip.vision.rope.dimension_count == head_dim` when present, `rope_type` normal/interleaved,
    not NeoX/half-split) before attaching; mismatch fails closed with
    `"mmproj: pixtral rotary pair layout mismatch for nemochonk"`. Missing
    `v.token_embd.img_break` or unpaired/wrong-shape projector biases (`mm.1.bias`/`mm.2.bias`)
    fail closed with `Error::Format`.
  - Vision encoder parity matches `<= 1e-4 * max(|ref|, 1)` and `0-ULP` GPU == CPU under
    `ExecMode::Exact`.
- **SSD MoE Pre-Mixer `pread` Overlap (`moe_store/`, `offload/plan.rs`, `nemochonk/`):**
  - `moe_store/gguf_scan.rs` scans trunk 2-matrix (`up`/`down`, `UpDownOnly`) Shortcut-MoE
    blocks (`28` Nano / `36` Flash, never inline `blk.{layers}` MTP, keeping `blk.40` resident)
    and refuses `ffn_gate_exps.weight` fail-closed.
  - Budget accounting (`moe_store/gguf_load.rs`) deducts resident trunk + inline `blk.{layers}`
    MTP (`~1.69 GiB`) + true `kv_est.peak_bytes` (`12.0`–`13.5 KiB/tok` + `Tq <= 64` DSA scratch +
    `27.0`/`56.25 MiB` GDP-3 state) + `T = 4` `KvSpecSteps` + `PrefillStagingRing` bounce reserve
    via `checked_mul(1 << 20)` BEFORE sizing `MoeOffloadStore` `pool_budget` (never
    `.max(total_moe_bytes)`).
  - Pre-mixer overlap (`nemochonk/forward.rs`, `moe_store/eval_node.rs`,
    `moe_store/dispatch_arch.rs`): routes `shortcut` pre-mixer (`NemoChonkMoe::prepare_routed`),
    submits mixer GPU work via stack-owned `eval_submit` (zero `thread_local!` `EvalTicket`s,
    zero MoE arena handles bound), stages decode experts via `Arc::get_mut`-checked `pread` +
    repack on CPU (`stage_decode_layer_overlap`, active when `0 < rows < 32` under
    `OffloadRung::HybridMoePool`), awaits `mixer_ticket.wait()?`, and dispatches
    `NemoChonkMoe::finish_routed` -> `moe_store::dispatch_arch::eval_prepared_span` with `0-ULP`
    Exact parity to resident NemoChonk.
  - Pinned `moe_store` safety errors (`moe_store/mod.rs`):
    - Arena in-use (`ArenaInUse`): `"offload: slot arena referenced by live Array or in-flight GPU batch (strong_count={strong_count}); moe_arena: attempted CPU write while {n} GPU command buffers hold this arena"` (`n = strong_count.saturating_sub(1)`).
    - Short `pread` (`ShortPread`): `"moe_store: short pread at offset {offset}: expected {expected} B, got {got} B ({detail})"`.
- **`TurnRewindRing` (`kvcache/rewind.rs`, `serve/radix/ring.rs`):**
  - Captures GDP-3 `conv` + `s` (`27.0 MiB` Nano / `56.25 MiB` Flash; `1 + 4` slots = `135`/`281 MiB`
    pageable host `Box<[u8]>` inside the `512 MiB` default host budget) and optional single-token
    3D `[1, 1, d]` (`d > 0`) or 4D mHC `[1, 1, s, d]` (`s > 0 && d > 0`) `mtp_last_hc`
    (`<= 32 KiB`, `MTP_LAST_HC_MAX_BYTES`), holding `0 B` wired Metal RAM and `0` KV /
    `idx_k` / MTP KV handles (`donatable(1, 1) == true` and `donatable(2, 2) == true` preserved;
    `owned_bytes() == 0` after drop).
  - `compute_arch_fingerprint` folds NemoChonk GDP/DSA dimensions and per-block `is_gdp` schedule.
