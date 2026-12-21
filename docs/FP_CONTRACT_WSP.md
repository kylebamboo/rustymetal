# Floating-Point Contract: Weight-Space Patching (WSP) Probes & Guards

This document pins the floating-point semantics for `rustmlx::steer` WSP probes
(`LlamaModel::attention_weights_at`, `LlamaModel::mlp_activations_at`, and Gemma 4
`LlamaModel::pre_mlp_states_at`) and the landed T0 acceptance guards in `rustmlx::wsp::guards`
(`80a7659db3e6`).

## 1. Execution Tier Invariant (Probes)

All WSP probes are read-only captures of tensors the contracted forward already computes, built
strictly from existing Tier-2 (`ExecMode::Exact`) `Array` primitives (`try_matmul`, `try_binary`,
`try_softmax(-1)`, `try_take_rows`, `try_slice`, `try_reshape`, `try_transpose`). Zero new Metal
shaders, zero new `Prim` variants, and zero external crates are introduced.

- **Exact-tier pinning independent of `ExecMode`:** WSP probes unconditionally force
  `MatmulImpl::Exact` and `AttnImpl::Exact`, skip `Projections::try_fast_gguf_act`, and take the
  separate-op residual + norm path rather than fused `muse::norm_pair` even when the model was
  loaded under `ExecMode::Fast`.
- **Contract:** Every WSP probe output is **0-ULP GPU == CPU** (`to_bits()`) and **0-ULP identical**
  whether `model.exec_mode` is `ExecMode::Exact` or `ExecMode::Fast`. A Fast-tier kernel never leaks
  into a T2 probe result.
- **Zero normal-forward overhead:** Normal `forward` / `hidden_states_at` / `forward_tapped` paths
  do not allocate probe state or add graph nodes when no probe is active.

## 2. `LlamaModel::attention_weights_at`

```rust
pub fn attention_weights_at(
    &self,
    tokens: &[u32],
    layers: &[usize],
    query_positions: &[usize],
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionWeightsTap>>>
```

Where `AttentionWeightsTap` is:

```rust
pub struct AttentionWeightsTap {
    pub layer: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub key_offset: usize,
    pub weights: Array, // [H, Q, T_k] in model activation dtype dt
}
```

### 2.1 Exact Op Sequence

For each tapped attention layer `i`, let `q: [1, H, T, D]` and `k: [1, H_kv, T, D]` be the
post-`q_norm`/`k_norm`, post-RoPE query and key tensors (including post-`q_temp` scaling when
configured and post-`output_gate` split when `a.output_gate` is true). On Gemma 4,
`head_dim = gl.head_dim` (`256` SWA / `512` global), `num_kv_heads = gl.num_kv_heads`,
`scale = 1.0_f32`, `window = if is_swa { sliding_window } else { 0 }`, and `k_eq_v` layers
(`!gl.has_v_proj`) require no `v` projection. On standard attention,
`scale = 1.0_f32 / (head_dim as f32).sqrt()` and `window = self.swa_window()?`.

1. **256-aligned key rectangle:** Let `p_min = query_positions[0]`, `p_max = *query_positions.last()`,
   and `k_end = p_max + 1`:
   - If `window > 0` (sliding-window attention):
     `key_offset = p_min.saturating_sub(window - 1) & !255`.
     Aligning `key_offset` to `256` (`RX_TG`) preserves `(j - key_offset) % 256 == j % 256` in
     `softmax_rows` (`norm.metal:19-28`), guaranteeing **0-ULP** bit identity with the full
     `[0, T)` softmax reduction tree (`docs/FP_CONTRACT_GEMMA4.md` §2.3.5).
   - If `window == 0` (global causal attention): `key_offset = 0`.
   - `T_k = k_end - key_offset`; slice `k_sub = k[:, :, key_offset..k_end, :]`.
2. **Per-layer byte cap (`ATTN_PROBE_MAX_BYTES`):** Before executing any layer, verify
   `H * Q * T_k * dt.size() <= 512 * 1024 * 1024` (512 MiB) using checked arithmetic; reject larger
   requests up front with `Error::InvalidArgument`.
3. **Query selection:** Contiguous ascending `p_min..=p_max` slices `q` directly; non-contiguous
   positions gather via `try_take_rows` into `[1, H, Q, D]`.
4. **GQA score & scale:** Reshape `q5 = [1, H_kv, G, Q, D]` (`G = H / H_kv`) and
   `k5 = [1, H_kv, 1, T_k, D]`, compute `s = q5.try_matmul(&k5_t)? * R_dt(scale)` via T2
   `Array::try_matmul` and `Array::scalar(scale, dev)?.try_astype(dt)?`.
5. **Normative `+ mask_dt` add:** Construct `mask_dt` of shape `[Q, T_k]` in dtype `dt` with
   entry `+0.0` when `visible(p, j_abs)` (`j_abs <= p && (window == 0 || p - j_abs < window)`,
   `j_abs = key_offset + kj`) and `-inf` otherwise. Compute `s = s.try_binary(&mask_dt, BinaryOp::Add)?`.
   The `+0.0` addition is normative and always applied so `-0.0` score products canonicalize to `+0.0`.
6. **Softmax & reshape:** `p = s.try_softmax(-1)?` (`reference::norm::softmax_row`, rounded once to
   `dt`; masked entries are exact `+0.0`), reshaped to `weights: [H, Q, T_k]`.
7. **Equivalence:** `p.try_matmul(&v5_sub)?` (where `v_sub = v[:, :, key_offset..k_end, :]`) is
   **0-ULP** bit-identical to `AttnImpl::Exact.attend(&q, &k, &v, scale, mask)` sliced at
   `query_positions` on finite `v`.

### 2.2 Hybrid `Mixer::Linear` & Early Exit

- Requesting a `Mixer::Linear` layer (e.g. Qwen3.5 Gated DeltaNet) returns `None` at that layer's
  output slot while `Mixer::Attention` layers return `Some(AttentionWeightsTap)`. Untapped linear
  layers below `stop_at` execute normally under `MatmulImpl::Exact`.
- `stop_at` is the maximum requested `Mixer::Attention` layer (if all requested layers are
  `Mixer::Linear`, returns `vec![None; layers.len()]` with zero forward work). At `i == stop_at`,
  the loop breaks immediately after capturing `weights`, skipping `P @ V`, `output_gate`, `o_proj`,
  norms, MLP/MoE, remaining layers, and `lm_head`.

## 3. `LlamaModel::mlp_activations_at`

```rust
pub fn mlp_activations_at(
    &self,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<MlpActivationTap>>
```

Each `MlpActivationTap { layer: usize, kind: MlpActivationKind }` captures the exact pre-`down` /
pre-`down_exps` activation tensor(s) in model dtype `dt` (and `U32` for routing indices), gathered
along the token axis to `[Q, ...]` when `token_positions = Some(pos)` (or `[T, ...]` when `None`):

- **`MlpActivationKind::Dense { act }`:** `[Q, I]` post-SwiGLU (standard `FeedForward::Dense`) or
  post-GeGLU (Gemma 4 dense), including gate/up LoRA/DoRA/IA³ and `down_proj` feedforward IA³
  `scale_input`.
- **`MlpActivationKind::Moe { idx, weights, expert_act, shared_act }`:** Standard
  `FeedForward::Moe` (`SparseMoe`), preserving the forward's exact routing (`sigmoid_pre_input`,
  `v3_routing` / `exp_probs_b`, or standard `route`):
  - `idx: U32 [Q, K]`, `weights: dt [Q, K]`
  - `expert_act: dt [Q, K, I_e]` pre-`moe.down` (including `gather_gguf_swiglu` / `gather_q_swiglu`
    / `try_swiglu`, expert gate/up adapters, and `down` IA³ `scale_input_gathered`)
  - `shared_act: Option<dt [Q, I_s]>` pre-`shared.mlp.down` (including shared gate/up adapters and
    shared `down` IA³ `scale_input`) when `moe.shared.is_some()`.
- **`MlpActivationKind::Gemma4Parallel { dense_act, idx, weights, expert_act }`:** Gemma 4 parallel
  dense + `Gemma4MoeBranch`:
  - `dense_act: dt [Q, I_dense]` pre-`mlp.down` (post-GeGLU from `h_mlp = post_attn_norm(u)`,
    including gate/up adapters and `down` IA³ `scale_input`)
  - `idx: U32 [Q, K]` and `weights: dt [Q, K]` routed from the post-attention residual `u`
    (`docs/FP_CONTRACT_GEMMA4.md` §3.2), **not** from `h_mlp`
  - `expert_act: dt [Q, K, I_e]` = `a_exp` pre-`down_exps`; `down_exps_scale` is applied after
    `down_exps` and is excluded from `expert_act`.

When `token_positions = Some(pos)`, the probe gathers `[Q, ...]` into a contiguous buffer before
retaining across streaming eval flushes so large `[T, I]` intermediates are freed immediately. At
`i == stop_at`, the loop breaks immediately after capturing the tap (skipping `down` / `down_exps`,
combine, post-FFN norms, remaining layers, and `lm_head`). `Mixer::Linear` layers are supported.

## 4. Gemma 4 `LlamaModel::pre_mlp_states_at`

`LlamaModel::pre_mlp_states_at` is supported on Gemma 4 (`muse` and `gpt_oss` remain refused with
`Error::Unsupported`).

- On Gemma 4 (both dense and parallel-MoE layers), `pre_mlp_states_at` forces the non-fused Exact
  path (`MatmulImpl::Exact`, skipping `muse::norm_pair`), captures
  `h_mlp = layer.post_attn_norm(&u)` (`[b * T, hidden_size]`, the dense FFN input), and breaks at
  `i == stop_at` before running the dense FFN or MoE branch.
- Gemma 4 MoE routing reads the pre-`post_attn_norm` post-attention residual `u`, **not** `h_mlp`.
  Callers inspecting Gemma 4 MoE routing use `mlp_activations_at` (`Gemma4Parallel`) or
  `Gemma4MoeBranch::route_tokens(u, eps, top_k)` (which takes `u`, not `h_mlp`).

## 5. Streaming `max_layers_per_pass` & Fail-Closed Validation

- **Single-pass streaming eval:** Inside the forward loop `0..=stop_at`, whenever
  `max_layers_per_pass` layers have accumulated since the previous flush (before `stop_at`), the
  probe calls `crate::eval(&[&x, ...pending_taps])` and clears `pending_taps`. At `i == stop_at`,
  only the remaining `pending_taps` are evaluated (never post-capture ops). By Tier-2 fusion
  invariance, results are **0-ULP** bit-identical for any `max_layers_per_pass >= 1` (e.g. `1` vs
  `L`) in `O(L)` compute.
- **Layer ordering & duplicates:** `layers` may be unsorted or contain duplicates; outputs are
  returned in the exact requested `layers` order (each unique layer is captured once). Empty
  `layers` returns `Ok(vec![])` after validating the other arguments.
- **Fail-closed refusals:**
  - `Error::Unsupported`: `check_tappable()` architectures (`deepseek2`, `glm5`, `nemotron_h`,
    `qwen4`, `nanbeige`, `inkling2`), plus `llama4`, `gpt_oss`, `muse`, and Gemma 4 inputs with
    non-empty `image_spans`.
  - `Error::InvalidArgument`: empty `tokens`, `max_layers_per_pass == 0`, any `layer >= num_layers`,
    empty / unsorted / duplicate / `>= T` `query_positions` or `token_positions`, or any requested
    attention layer exceeding `ATTN_PROBE_MAX_BYTES` (512 MiB).

## 6. Landed `wsp::guards` T0 Acceptance Guards (`80a7659db3e6`)

`crates/rustmlx/src/wsp/guards.rs` runs strictly on host `f64` (**T0 across machines**): zero
platform `libm`, zero FMA, all transcendentals via owned `reference::rope::{exp_f64, ln_f64}` and
`reference::ops::sqrt_f64`, and fixed ascending index accumulation:

- **`log_softmax_t0` / `kl_divergence_logits_t0`:**
  1. Reject empty, mismatched-length, or non-finite logit slices (`Error::InvalidArgument`).
  2. `max_v = max_i f64::from(xs[i])` in ascending `i`; `sum_exp = sum_i exp_f64(f64::from(xs[i]) - max_v)`;
     `lse = max_v + ln_f64(sum_exp)`; `lp[i] = f64::from(xs[i]) - lse`.
  3. Accumulate `kl += p * (lp[i] - lq[i])` in ascending `i` where `p = exp_f64(lp[i])` and
     `p > 0.0`. Clamp negative round-off (`if kl < 0.0 { 0.0 } else { kl }`).
- **`ppl_from_mean_nll_t0` / `check_ppl_guard_t0`:** `ppl = exp_f64(mean_nll)` (must be finite and
  `> 0.0`); `rel_change = (edited_ppl - base_ppl) / base_ppl <= max_rel_change`.
- **`base_nll_drift_t0` / `base_nll_drift_from_slices_t0`:** ascending mean in `f64`,
  `dd_nll = (edited_late_nll - edited_early_nll) - (base_late_nll - base_early_nll) <= max_nll_drift`.
- **`moe_router_drift_t0`:**
  - `normalize_sparse_into`: reject non-finite weights, map `|f64::from(w)|`, canonical ascending
    `(expert_id, weight.to_bits())` sort, merge duplicate `expert_id`s in ascending order, L1
    renormalize by `mass = sum(val)` (reject `mass <= 0.0 || !mass.is_finite()`).
  - Merge-walk `S_base U S_new` in ascending `expert_id` order accumulating per-token Jaccard
    `inter / union`, `TV = 0.5 * sum(|p - q|)`, and `D_JS = 0.5 * sum(kl_term_nats(p, m) + kl_term_nats(q, m))`
    where `m = 0.5 * (p + q)` and `kl_term_nats(p, m)` returns `p * ln_f64(p / m)` iff
    `p > 0.0 && m > 0.0 && (p / m) >= f64::MIN_POSITIVE`, else `0.0`.
  - Mean over `N` tokens multiplies by `1.0_f64 / (N as f64)`; `RouterDriftStats::js_distance_nats()`
    returns `sqrt_f64(mean_d_js_nats)` when `> 0.0`, else `0.0`.
- **Pinned default thresholds & operators:**
  - `DEFAULT_MAX_KL = 0.08` (`<=`)
  - `DEFAULT_MAX_PPL_REL_CHANGE = 0.01` (`<=`)
  - `DEFAULT_MAX_NLL_DRIFT = 0.35` nats (`<=`)
  - `DEFAULT_MIN_ROUTER_JACCARD = 0.80` (`>=`)
  - `DEFAULT_MAX_ROUTER_TV = 0.10` (`<=`)
  - `DEFAULT_MAX_ROUTER_D_JS_NATS = 0.015` nats (`<=`)

## 7. Verification & Test Suite

Locked by `crates/rustmlx/tests/wsp_probes/` and `crates/rustmlx/tests/wsp_loop_detect.rs`:
- 0-ULP GPU == CPU (`to_bits()`) across F32/F16/BF16 on Dense, `FeedForward::Moe`, synthetic hybrid
  `Mixer::Linear`+`Attention` (`output_gate = true`), and synthetic Gemma 4 (Dense + Parallel MoE,
  SWA + global, `head_dim = 256/512`, `k_eq_v`, `down_exps_scale` / `layer_output_scale`).
- 0-ULP SWA 256-aligned `key_offset` (`T > W + 512`) == unsliced `[0, T)` softmax and
  `weights @ v_sub` == `AttnImpl::Exact.attend`.
- 0-ULP `Fast`-loaded == `Exact`-loaded probes; 0-ULP `max_layers_per_pass = 1` == `L`; early-exit
  skip proof; LoRA & IA³ `scale_input` / `scale_input_gathered` equivalence; Gemma 4
  `pre_mlp_states_at` (`h_mlp` vs `u`) & `Gemma4MoeBranch::route_tokens`; fail-closed refusal matrix.
