# Floating-Point Contract: Weight-Space Patching (WSP) Probes, Guards & Edit Sessions

This document pins the floating-point semantics for `rustymetal::steer` WSP probes
(`LlamaModel::attention_weights_at`, `LlamaModel::mlp_activations_at`, and Gemma 4
`LlamaModel::pre_mlp_states_at`), the landed T0 acceptance guards in `rustymetal::wsp::guards`
(`80a7659db3e6`), and transactional `WeightEditSession`, `EditOp` rounding, and T0 `f64`
differential locators in `rustymetal::wsp::{session, ops, locate, mutate}`.

For `EncoderEditSession` on EmbeddingGemma and T5, see the
[encoder WSP contract](FP_CONTRACT_ENCODERS.md#8-encoder-weight-space-patching-wspencodereditsession).

## 1. Execution Tier Invariant (Probes)

The causal-model WSP probes are read-only captures of tensors the contracted forward already computes, built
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
     The mask is `steer/probes.rs` `compute_key_window` (`p_min.saturating_sub(window - 1) & !255`);
     nothing under `wsp/` computes `key_offset`. That `& !255` is this softmax-lane congruence.
     No comment next to the mask states a `MatmulImpl::Exact` K-tile rule.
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
   `query_positions` on finite `v` (`tests/wsp_probes`: `weights @ v_sub` versus that attend).
   The sources do not state a further modulo for all-`-0.0` `V` columns, and they do not state
   that `& !255` preserves `MatmulImpl::Exact` K-tile divisibility.

### 2.2 Hybrid `Mixer::Linear` & Early Exit

- Requesting a `Mixer::Linear` layer (e.g. Qwen3.5 Gated DeltaNet) returns `None` at that layer's
  output slot while `Mixer::Attention` layers return `Some(AttentionWeightsTap)`. Untapped linear
  layers below `stop_at` execute normally under `MatmulImpl::Exact`.
- `stop_at` is the maximum requested `Mixer::Attention` layer (if all requested layers are
  `Mixer::Linear`, returns `vec![None; layers.len()]` with zero forward work). At `i == stop_at`,
  the loop breaks immediately after capturing `weights`, skipping `P @ V`, `output_gate`, `o_proj`,
  norms, MLP/MoE, remaining layers, and `lm_head`.

### 2.3 `LlamaModel::attention_o_inputs_at`

```rust
pub fn attention_o_inputs_at(
    &self,
    tokens: &[u32],
    layers: &[usize],
    token_positions: Option<&[usize]>,
    max_layers_per_pass: usize,
) -> Result<Vec<Option<AttentionOInputTap>>>
```

Captures the exact Exact-tier pre-projection mixer wire `o_input` gathered along the token axis at
`token_positions` (`[T, W]` when `None`):

- **`Mixer::Attention`:** `o_input: dt [Q, H * head_dim]` — post-`P @ V`, post-`output_gate`
  `o ⊙ σ(gate)` when `a.output_gate == true`, with any IA³ input scaling applied before `o_proj` (on
  Gemma 4 using per-layer `gl.head_dim`, unit-weight V-norm, and SWA/global mask).
- **`Mixer::Linear` (Qwen3.5 Gated DeltaNet):** `o_input: dt [Q, Hv * Dv]` (`num_heads = Hv`,
  `head_dim = Dv`) in Hugging Face value-head order. The cacheless probe starts with zero
  convolution and recurrence state and uses the `T = 1` or `T > 1` Q/K normalization branch of
  the [Gated DeltaNet forward](FP_CONTRACT_LINEAR_ATTENTION.md). After the recurrence, cast `y` to
  `dt` and apply unit-weight RMSNorm. Multiply by `norm_w` in `f32` when `norm_w` is `F32` and in
  the RMSNorm output dtype otherwise. Widen the product to `f32`, multiply by SiLU of `f32(z)`
  (sigmoid when `sigmoid_gate` is set), cast to `dt`, and apply any `out_proj` IA³ input scaling
  before gathering rows. The probe returns `Error::Unsupported` (`"wsp: linear_attn.out_proj on
  tiled GGUF layout (layer {layer}) is unsupported; requires untiled HF column order"`) if
  `la.out_tiled.is_some()`.

At `i == stop_at` (the maximum requested `Mixer::Attention` or `Mixer::Linear` layer), the loop
breaks immediately after capturing `o_input` (skipping `o_proj`/`out_proj`, post-attention norm,
MLP/MoE, remaining layers, and `lm_head`). Output is **0-ULP GPU == CPU** independent of
`model.exec_mode`.

### 2.4 Exact MLA and KDA readout probes

DeepSeek2, non-looped GLM-5, and KimiLinear dispatch the three WSP probes
through their architecture-owned trunk layers. `attention_o_inputs_at` captures
the flattened MLA/DSA value readout or post-gate KDA output immediately before
its output projection. MLA/DSA uses `num_heads * v_head_dim` columns and KDA uses
`hv * dv`. `mlp_activations_at` captures the dense or MoE inputs to the down
projections. The GLM-5 path runs Exact mHC pre/post mixing as it advances to the
requested layers.

For MLA attention weights, causal masking selects `-inf` with `Array::try_where`
for future keys before softmax. This keeps future NaN and infinite scores out of
visible rows. On GLM-5/KimiLinear, `attention_weights_at` returns `None` for KDA
layers and refuses a requested DSA layer with an indexer or index-share group.
Use `attention_o_inputs_at` to capture the readout on those sparse DSA layers.
Looped GLM-5 is refused by the probe gate.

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
- **`MlpActivationKind::Moe { idx, weights, expert_act, shared_act, shared_gate }`:** Standard
  `FeedForward::Moe` (`SparseMoe`), preserving the forward's exact routing (`sigmoid_pre_input`,
  `v3_routing` / `exp_probs_b`, or standard `route`):
  - `idx: U32 [Q, K]`, `weights: dt [Q, K]`
  - `expert_act: dt [Q, K, I_e]` pre-`moe.down` (including `gather_gguf_swiglu` / `gather_q_swiglu`
    / `try_swiglu`, expert gate/up adapters, and `down` IA³ `scale_input_gathered`)
  - `shared_act: Option<dt [Q, I_s]>` pre-`shared.mlp.down` (including shared gate/up adapters and
    shared `down` IA³ `scale_input`) when `moe.shared.is_some()`
  - `shared_gate: Option<dt [Q, 1]>` = `σ(w_gate^T h_t)` computed once in `moe_forward_probed` when
    `moe.shared.gate.is_some()` (`Qwen2-MoE`, `Qwen3.5-MoE`) and reused in the forward continuation
    so forward output is **0-ULP** unchanged.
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
    non-empty `image_spans`. Specialized MLA/KDA, Nemotron-H/LFM2, and Qwen4 dense GGUF entry points
    dispatch before this generic gate. See §2.4, §5.1, and [Qwen4 dense GGUF probes](#qwen4-dense-gguf-probes).
  - `Error::InvalidArgument`: empty `tokens`, `max_layers_per_pass == 0`, any `layer >= num_layers`,
    empty / unsorted / duplicate / `>= T` `query_positions` or `token_positions`, or any requested
    attention tap exceeding `ATTN_PROBE_MAX_BYTES` (512 MiB). For `attention_o_inputs_at`, the
    cap is checked per requested layer on `Q * width * sizeof(dt)`, using `Hv * Dv` for a linear layer.

### 5.1 Nemotron-H and LFM2 Exact probes and residual taps

These entry points index the expanded decoder block stack. Nemotron-H uses the
original GGUF block index. LFM2 expands each physical layer into a mixer at
`2 * layer` and an FFN at `2 * layer + 1`.

- `attention_weights_at` returns `None` on non-attention blocks. It gathers
  selected queries and keeps the full `T = tokens.len()` key axis, returning
  `[H, Q, T]` with `key_offset = 0` even if the last query precedes the final token.
  It multiplies grouped Q by transposed K, multiplies by `1 / sqrt(head_dim)`
  cast to the query dtype, adds the causal mask (`+0.0` for `key <= query`,
  `-inf` otherwise), then applies softmax over all `T` keys. The 512 MiB
  per-layer cap uses the full key axis. LFM2 uses F32 activations.
- `attention_o_inputs_at` gathers the Exact pre-projection input on attention,
  Mamba2, and ShortConv blocks. FFN blocks return `None`. Head scaling and head
  locators require a full-attention block. Use `LinearAttnOut` for recurrent
  output projections.
- `mlp_activations_at` captures the pre-down activation on dense, routed, or
  shared FFN paths. A requested mixer-only block is an invalid argument.
  LFM2 refuses an exact pre-down MoE probe when gate, up, or down experts are
  offloaded. Nemotron-H refuses the probe when up or down experts are offloaded.
  Nemotron-H MoE exposes router IDs, weights, routed and shared
  activations even though its routed expert down weights cannot be edited.
- Both `hidden_states_at` and `hidden_states_at_exact` use the Exact cacheless
  prefix and return `[T, hidden_size]` immediately after the selected residual
  add, before the next block's norm or the terminal norm. They preserve requested
  order and duplicates. `forward_tapped`, `pre_mlp_states_at`, and attached
  residual steering still refuse these architectures.

[Probe and target implementation](../crates/rustymetal/src/nn/probes_nh.rs) ·
[Synthetic regression coverage](../crates/rustymetal/tests/wsp_core/nh_mamba2_lfm2.rs)

## 6. Landed `wsp::guards` T0 Acceptance Guards (`80a7659db3e6`)

`crates/rustymetal/src/wsp/guards.rs` delegates the log-softmax and KL primitives to
`reference::kl`. The guard runs strictly on host `f64` (**T0 across machines**): zero
platform `libm`, zero FMA, all transcendentals via owned `reference::rope::{exp_f64, ln_f64}` and
`reference::ops::sqrt_f64`, and fixed ascending index accumulation:

- **`log_softmax_t0` / `kl_divergence_logits_t0`:**
  1. `kl_divergence_logits_t0(baseline, edited)` is `KL(P_baseline || Q_edited)`: `P = softmax(baseline)`
     from the **first** argument and `Q = softmax(edited)` from the **second**. Swapping the slices
     is a different divergence and is not this guard (`guards.rs`).
  2. Reject empty, mismatched-length, or non-finite logit slices (`Error::InvalidArgument`).
  3. `max_v = max_i f64::from(xs[i])` in ascending `i`; `sum_exp = sum_i exp_f64(f64::from(xs[i]) - max_v)`;
     `lse = max_v + ln_f64(sum_exp)`; `lp[i] = f64::from(xs[i]) - lse` (and the same for `lq` on `edited`).
  4. Accumulate `kl += p * (lp[i] - lq[i])` in ascending `i` where `p = exp_f64(lp[i])` and
     `p > 0.0`. Clamp negative round-off (`if kl < 0.0 { 0.0 } else { kl }`).
- **`ppl_from_mean_nll_t0` / `check_ppl_guard_t0`:** `ppl = exp_f64(mean_nll)` (must be finite and
  `> 0.0`); `rel_change = (edited_ppl - base_ppl) / base_ppl <= max_rel_change`.
- **`base_nll_drift_t0` / `base_nll_drift_from_slices_t0`:** ascending mean in `f64`,
  `dd_nll = (edited_late_nll - edited_early_nll) - (base_late_nll - base_early_nll) <= max_nll_drift`.
- **`moe_router_drift_t0`:**
  - `normalize_sparse_into`: reject non-finite weights (`moe_router_drift_t0: non-finite {side} weight at token {token_idx}`),
    reject strictly negative weights `w < 0.0` (`moe_router_drift_t0: negative {side} weight at token {token_idx}`;
    `-0.0` is permitted and dropped below), widen via `f64::from(w)` (no `abs`), canonical ascending
    `(expert_id, weight.to_bits())` sort, merge duplicate `expert_id`s in ascending order, drop
    `!(val > 0.0)` (`+0.0` and `-0.0` do not enter Jaccard support), then L1 renormalize by
    `mass = sum(val)` (reject `mass <= 0.0 || !mass.is_finite()` with
    `moe_router_drift_t0: zero simplex mass at token {token_idx}`).
  - Merge-walk positive-mass `S_base U S_new` in ascending `expert_id` order accumulating per-token Jaccard
    `inter / union`, `TV = 0.5 * sum(|p - q|)`, and `D_JS = 0.5 * sum(kl_term_nats(p, m) + kl_term_nats(q, m))`
    where `m = 0.5 * (p + q)` and `kl_term_nats(p, m)` returns `p * ln_f64(p / m)` iff
    `p > 0.0 && m > 0.0 && (p / m) >= f64::MIN_POSITIVE`, else `0.0`.
  - Mean over `N` tokens multiplies by `1.0_f64 / (N as f64)`. `mean_d_js_nats` is that mean of
    `D_JS` and is in nats. `RouterDriftStats::js_distance()` (and deprecated alias
    `js_distance_nats()`) returns `sqrt_f64(mean_d_js_nats)` when `mean_d_js_nats > 0.0`, else
    `0.0`, so its unit is `sqrt(nats)`, not nats.
- **Pinned default thresholds & operators:**
  - `DEFAULT_MAX_KL = 0.08` (`<=`)
  - `DEFAULT_MAX_PPL_REL_CHANGE = 0.01` (`<=`)
  - `DEFAULT_MAX_NLL_DRIFT = 0.35` nats (`<=`)
  - `DEFAULT_MIN_ROUTER_JACCARD = 0.80` (`>=`)
  - `DEFAULT_MAX_ROUTER_TV = 0.10` (`<=`)
  - `DEFAULT_MAX_ROUTER_D_JS_NATS = 0.015` gates `mean_d_js_nats` (`<=`), the divergence in nats
    (`passes_default_guard` / `passes`). It does **not** gate `js_distance()` / deprecated
    `js_distance_nats()`. Comparing that square root to `0.015` does not match the guard.

### 6.1 Step and Stock W0 Guards in `wsp edit`

- `capture_w0_baseline_if_prior` captures stock `W0` before replaying an existing session or patch,
  using the same forward budget as candidate evaluation. Contrastive edits capture KL logits and
  per-token NLLs on the first record's positive sequence at its KL anchor, optional corpus mean NLL,
  and applicable router taps on the negative sequence. For Inkling 2, stock capture also tries the
  first domain round-robin selection when it differs from record 0, deduplicating by negative token
  sequence and query positions. The sweep checks the worst slot at the first probed record's router
  anchor. For `--kv-axioms`, stock KL/NLL anchors are deduplicated by `(prompt_tokens, key_pos)`
  and MoE router taps by `(layer, prompt_tokens, key_pos)`.
- The same candidate logits and NLLs feed both T0 comparisons. KL is
  `KL(P_baseline || Q_candidate)` in nats. The step ceiling is `--max-kl` and the stock ceiling
  is `--max-cum-kl`, which defaults to `max(0.06, max_kl)`. Both ceilings are finite and
  nonnegative, and equality passes. When NLL slices have equal lengths of at least two, split at
  `len / 2` and apply the signed late-minus-early drift in §6 to each baseline with the same
  inclusive `0.35` nats ceiling. When corpus means are available, both relative PPL deltas must
  be at most `0.01`. Applicable router comparisons use the §6 defaults on each baseline.
- A fresh contrastive edit or single-group `--kv-axioms` run shares the step and stock
  baselines and applies the cumulative KL ceiling independently. A fresh multi-group
  `--kv-axioms` run saves the initial step KL/NLL and optional corpus mean NLL as stock
  baselines and separately captures the deduplicated stock MoE router taps before group 0.
- `--kv-axioms` processes groups in ascending `(layer, Option<expert>)` order, with
  `None` before any expert ID. Step KL/NLL covers every distinct anchor in the invocation.
  After a group commits, the command refreshes those anchors and any corpus mean NLL from
  the committed weights if another group remains. Step router baselines come from each
  group's pre-edit taps. Candidate router taps are checked against those taps and the
  matching stock taps when a separate stock baseline exists. A missing stock entry for a
  candidate router tap with a step baseline returns an internal error and rolls back the group.
- If stock capture cannot finish within budget, the command loads any prior state or patch
  and skips new candidates. A candidate that fails either comparison is rolled back.
  Refreshing the step baselines costs one forward per distinct KL/NLL anchor plus one for an
  active corpus guard. If that refresh does not fit the budget, the sweep stops with the
  accepted group still committed.
  `edits.json` adds the cumulative values to `guards` and keeps the session's edit schema
  version. Guard metrics are updated as checks run, and `accepted` records whether any candidate
  committed during the invocation.
- **Looped-layer and forward-budget preflight (`examples/wsp/edit_preflight.rs`, `examples/wsp/common.rs`, `examples/wsp/edit_nullspace.rs`):**
  - `check_looped_layer_preflight` checks unified `nn::LoopedSpan` intervals (`nn/loop_spans.rs`:
    Inkling 2 Loop `core_start..core_end` with `num_passes > 1`, Nanbeige full-stack `0..phys_layers`
    with `loops > 1`, and GLM 5.4 / `glm_loop` `loop_start..loop_end` with `loop_cycles > 1`,
    including HF aliases `loop_start`/`loop_region_start`/`loop_start_layer`,
    `loop_end`/`loop_region_end`/`loop_end_layer`, `loop_cycles`/`num_loop_cycles`/`num_loops`, and
    the 78-layer `glm_loop` default `26..54 x 2`) and refuses any `target_layer` inside a looped span
    with `Error::InvalidArgument` unless `--allow-looped-layer` is passed (which emits a stderr
    amplification warning and continues; looped Nanbeige and looped GLM-5 remain refused by
    `check_wsp_supported`). `check_edit_header` runs this check from GGUF/HF headers before loading
    weights when `--layer` is explicit or a full-stack loop covers all physical layers, and
    `edit::run` re-checks the resolved layer after load.
  - `select_target_layer` (`select_looped_inkling2_target`) on looped Inkling 2
    (`cfg.num_passes > 1`) chooses the first eligible physical layer in
    `(cfg.core_end..num_layers).chain(0..cfg.core_start)` before falling back to `num_layers / 2`,
    where MoE eligibility requires float `Experts::Dense` down projections.
  - Before probing, `contrastive_coverage` reserves `overhead` (baselines, stock `W0` capture,
    locator/pullback taps, and verification sweeps), preserves at least `edit_costs[0]` while
    prefix-allocating `protect_costs`, and prefix-allocates remaining forwards to `edit_costs`
    (`min_required = overhead + sum(protect_costs) + sum(edit_costs)`). For `--kv-axioms`,
    `kv_probe_coverage` accounts for deduplicated stock/step KL and MoE router baselines,
    per-group axiom probes (`1 + 2 * (v_delta_f64.is_none())`), post-edit group guards, and
    inter-group step-baseline refreshes across ascending `(layer, Option<expert>)` groups.
    `check_probe_budget` warns whenever `budget < min_required` and returns `Error::InvalidArgument`
    under `--strict-budget` before probing or writing `edits.json` (checked header-only when
    metadata determines exact coverage without `--corpus`, and always checked after load). Without
    `--strict-budget`, contrastive runs with `coverage.edit == 0` skip probing (`accepted: false`)
    except domain-bucketed Inkling 2 runs, which fail closed listing all 5 canonical buckets.

### 6.2 Plain-text contrastive pairs

`--contrastive-pairs` converts JSONL records to the paired `LabeledContrastiveSpan`
representation. For each record, independently encode `shared_prefix + positive` and
`shared_prefix + negative` using the loaded model's `Tokenizer::encode(text, true)`.
Concatenation preserves the strings' bytes and inserts no separator. Computing the longest
common prefix `lcp` on the full token sequences accounts for tokenizer merges at the text
boundary. Refuse a record if `lcp >= pos_tokens.len()` or `lcp >= neg_tokens.len()`.
Otherwise store the positive sequence as `pos_tokens` and the negative sequence as
`prompt_tokens`, with half-open spans `[lcp, pos_tokens.len())` and
`[lcp, neg_tokens.len())` respectively. Set `kl_anchor_pos = lcp.saturating_sub(1)`
and carry `domain_bucket` through unchanged. The positive sequence supplies the KL/NLL
input at that anchor. Router drift uses the negative sequence where applicable.

With `--contrastive-pairs`, the five entries of `DEFAULT_PROTECT_TEXT_PAIRS` in
`wsp::miner` use the same conversion in constant order when both `--protect-spans` and
`--no-default-protect-spans` are absent. An explicit protect file supplies the protect
records whenever present. Bundled records have no domain bucket and enter the same protect
stage and forward budget as explicit protect records. The report counts the bundled records
in `protect_records_total` and leaves `protect_spans` null. Text-pair runs also leave
`contrastive_spans` null and record the converted pair count in `contrastive_records_total`.

## 7. Verification & Test Suite

Locked by `crates/rustymetal/tests/wsp_session_and_probes/probes/` and `crates/rustymetal/tests/wsp_core/loop_detect.rs`:
- 0-ULP GPU == CPU (`to_bits()`) across F32/F16/BF16 on Dense, `FeedForward::Moe`, synthetic hybrid
  `Mixer::Linear`+`Attention` (`output_gate = true`), and synthetic Gemma 4 (Dense + Parallel MoE,
  SWA + global, `head_dim = 256/512`, `k_eq_v`, `down_exps_scale` / `layer_output_scale`).
- 0-ULP SWA 256-aligned `key_offset` (`T > W + 512`) == unsliced `[0, T)` softmax and
  `weights @ v_sub` == `AttnImpl::Exact.attend`.
- 0-ULP `Fast`-loaded == `Exact`-loaded probes; 0-ULP `max_layers_per_pass = 1` == `L`; early-exit
  skip proof; LoRA & IA³ `scale_input` / `scale_input_gathered` equivalence; Gemma 4
  `pre_mlp_states_at` (`h_mlp` vs `u`) & `Gemma4MoeBranch::route_tokens`; fail-closed refusal matrix.
- `tests/wsp_core/hybrid_gdn_readout.rs` covers the Gated DeltaNet tap, detach, rollback, replay,
  and checkpoint export. `tests/wsp_core/hybrid_gdn_round1_fixes.rs` covers the JSON portable-export
  and `verify-quant` refusals and checks the readout projection against the measured directional
  change of the post-Gated DeltaNet residual.
- `tests/wsp_core/mla_and_kda_spine.rs` covers DeepSeek2, GLM-5 and KimiLinear
  probes, readout edits, rollback and GGUF export. `mla_and_kda_round1_fixes.rs`
  checks the DeepSeek2/KimiLinear directional finite-difference slopes and the
  visible-prefix MLA mask with non-finite future keys. `mla_and_kda_boundaries.rs`
  checks sparse token rows, repeated layer order, and export of only the columns
  surviving nested commit and rollback.

## 8. `WeightEditSession`, `EditOp`s & T0 Locators

`WeightEditSession::verify_model` calls `check_wsp_supported` (`mutate.rs`) and then
`ModelFingerprint::matches`. `check_wsp_supported` returns `Ok` when none of the refusals below
fire. After the architecture checks it requires a float WSP target, offloaded MoE,
or a Gemma 4 PLE table. Individual operations also validate their target storage.

- `Error::Unsupported` if `model.embed.is_host_offloaded()` (`"WSP weight editing is not supported with host-offloaded token embeddings"`), `model.adapter` is set (LoRA/IA³), `model.steer` is set (`ResidualSteer`),
  or `model.is_f32_residual()` (`--f32-residual`).
- `Error::Unsupported` naming the architecture for GLM-5 with `config.loop_cfg.is_some()`
  (`GLM-5 looped`), `nanbeige` (Nanbeige),
  `muse` (Muse), `gpt_oss` (gpt-oss), `llama4` (Llama 4), `nemochonk` (NemoChonk), `deepseek41` (DeepSeek-V4.1).
- **Dense float Qwen4 GGUF (`mutate.rs`):** `check_wsp_supported` accepts `Qwen4` when every routed
  MoE expert (`gate`, `up`, `down`) is dense float (`bf16`/`f16`/`f32`, not quantised or offloaded),
  `qwen4::check_ple_residency` passes (PLE tables over `8 GiB` require streaming), and
  `model.is_dense_float()` holds (`WSP requires dense floating-point Qwen4 trunk weights`).
  `W0Identity` records `source_kind = "gguf"` and optional `ple_identity` (checked separately on
  session replay against the bound PLE shard header). Merged Qwen4 CoW GGUF export is refused
  (`wsp/gguf_export.rs`: `"wsp: merged Qwen4 GGUF export is not supported"`). See
  [Qwen4 dense GGUF probes](#qwen4-dense-gguf-probes).
- `Error::Unsupported` when a standard, DeepSeek2, or GLM-5 trunk layer uses
  `FeedForward::Moe(m)` with `m.sigmoid_pre_input == true`:
  `"WSP weight editing is not supported on SparseMoe models with sigmoid_pre_input"`.
- **MLA/KDA trunk targets:** DeepSeek2 exposes the MLA `AttnOut`. Non-looped
  GLM-5 and KimiLinear expose `AttnOut` on DSA/MLA blocks and
  `LinearAttnOut` on KDA blocks. Each exposes `DenseMlp` or `SharedExpert`
  when the corresponding down projection exists. The routed-expert safe-target
  guard remains on by default. Opt-in session operations can target eligible
  dense float `MoeDown` weights under the usual target and mHC rules. KDA
  refuses attention-head edits. The session resolves against trunk layers, and
  eligible mapped float readouts and down projections can be detached before mutation.
- **Nemotron-H and LFM2 targets:** The session resolves eligible float
  `AttnOut` (attention output), `LinearAttnOut` (Mamba2 or ShortConv output),
  `DenseMlp` (dense down), and `SharedExpert` (shared down) by decoder block.
  These targets use the standard readout pullbacks and session basis rules.
  Nemotron-H refuses routed expert downs even with opt-in. LFM2 accepts
  eligible resident float routed expert downs with opt-in and refuses routed
  edits when gate, up, or down experts are offloaded. JSON replay checks the
  routed target before detaching mapped float weights. `build-cov` accepts
  dense float downs and eligible LFM2 MoE downs, and skips Nemotron-H MoE
  in automatic selection. Explicitly selecting a mixer-only block is an
  invalid argument.
- **GLM-5 mHC boundary:** If `hc_mult > 1` or any layer has `attn_mhc` or
  `ffn_mhc`, the token-dependent `H_post` write gain invalidates the identity
  residual-direction pullback. `ProjectColumns`, `ProjectExpertColumns`,
  `AddRank1`, model-backed directional locators, and protected/committed MGS
  basis operations fail closed with `Error::Unsupported`. Eligible
  `ScaleColumns`, DSA `ScaleAttentionHead`, and `AddLowRank` still apply
  under the standard session and rollback rules.
- **Gemma 4 PLE / shared-KV boundary (`g4.ple.is_some()` or `num_kv_shared_layers > 0`):**
  Gemma 4 E2B/E4B models are admitted by `check_wsp_supported` (including all-quantized GGUF
  checkpoints that carry a host-only `PleTable`), Exact probes (`attention_weights_at`,
  `attention_o_inputs_at`, `mlp_activations_at` — matching `gemma4.rs` Exact forward `0-ULP` with
  Stage A/B PLE and donor-to-shared KV reuse, while keeping the image-token probe refusal verbatim),
  and non-directional edits (`DampPleRows`, `ScaleColumns`, `ScaleAttentionHead`, `AddLowRank`).
  Shared-KV-without-PLE models (`g4.ple.is_none()`) also permit directional edits. When
  `g4.ple.is_some()` (or any layer has `gl.ple.is_some()`), residual-direction projection
  (`EditOp::ProjectColumns` / `effective_dir_f64`) and MGS basis methods
  (`seed_protected_ffn_direction`, `project_candidate`, `commit_direction`) fail closed with
  `Error::Unsupported`:
  `"wsp: residual-direction projection and MGS basis on Gemma 4 PLE models require Stage B Jacobian pullback (use DampPleRows, ScaleColumns, ScaleAttentionHead, or AddLowRank)"`.
  Persisted directional bases are subject to the same refusal (§11.2).
  Safetensors checkpoint export refuses any applied edit targeting a host-only
  `PleTable(id)` before reading the source tensor headers. `collect_patched_tensors`
  returns `Error::Unsupported` with
  `"collect_patched_tensors: host-only PleTable({id}) cannot be exported into safetensors"`.
  CoW GGUF export also refuses these overlays (§9.5).
- `resolve_column_target` refuses any `Linear::Dense { bias: Some(b), .. }` containing any non-zero
  element (`v != 0.0`) with `Error::Unsupported`:
  `"WSP edit on layer {layer} {target:?} refused: non-zero Linear::Dense.bias is not yet supported"`.
  All-zero `bias: Some(0)` is permitted.

`ModelFingerprint` stores process-local `NodeIds` (`Weak::ptr_eq` on the collected weight nodes),
monotonic per-table `ple_overlay_ids` (`PleTable::overlay_id`, shared across clones and strictly
distinct across independent loads or table replacement), `num_layers`, `hidden_size`, `is_gemma4`,
`is_gemma4_ple`, and `is_inkling2`. The weight nodes are each layer's `Linear::Dense` attention
`o` or Gated DeltaNet `out` weight, dense `down` `Linear::Dense` weight, MoE `down` `Experts::Dense`
weight and shared-expert `down` `Linear::Dense` weight when present, plus Gemma 4 `down_exps`
`Experts::Dense` and `down_exps_scale` when present. `matches` requires all fields on both `apply`
and `rollback`. A mismatch is `Error::InvalidArgument` (`"WeightEditSession model fingerprint mismatch ..."`).

`ColumnTarget::LinearAttnOut` resolves to `TargetKey::LinearAttnOut(layer)` on an untiled
`Mixer::Linear` with a `Linear::Dense` output. The bias and float storage checks apply to this target.
It uses `PullbackKind::AttnOut`, which is the identity pullback on Qwen3.5. The attention family
in `detach_mapped_float_wsp_targets_for` includes the untiled linear readout. The head-specific
locators and `ScaleAttentionHead` still require full attention.

`check_exclusivity` (before any in-place write) requires a float dtype, row-major layout,
`w.ref_count() == 1`, and `State::Ready` storage. It walks `base_arrays` plus Gemma 4 `zc_raw` on
`post_attn_norm`, `post_ffn_norm`, optional PLE `projection_norm` / per-layer `post_norm`, and
(when present) `pre_ffw_norm_2`, `post_ffw_norm_1`, and `post_ffw_norm_2`, and refuses unless
`Arc::strong_count(storage) == internal_refs + 1`.

For shared-expert edits, reports and session state use each layer's HF
`mlp.shared_expert.down_proj.weight` or `mlp.shared_experts.down_proj.weight`
spelling. Replay accepts either spelling as a shared-expert alias for the same
layer. Safetensors export resolves the spelling against the source checkpoint.
[Name inference](../crates/rustymetal/src/wsp/detach.rs) ·
[Replay and export](../crates/rustymetal/src/wsp/report_replay.rs)

### 8.1 T0 Host `f64` Vector Primitives & Two-Pass MGS Basis (`wsp::ops`, `wsp::session`)

All localization and orthogonal-basis routines run in **Tier 0 (T0)** host `f64` across machines:
plain IEEE-754 binary64 `+`, `-`, `*`, `/` with zero FMA (`mul_add` prohibited), correctly rounded
IEEE-754 square root via `reference::ops::sqrt_f64` (zero platform `libm` transcendentals), and
fixed ascending index order:

- **`dot_f64(a, b)`:** ascending `i in 0..min(a.len(), b.len())`, `s = 0.0_f64`,
  `s = R_f64(s + R_f64(a[i] * b[i]))`.
- **`norm_f64(v)` (two-pass max-abs-scaled Euclidean norm):**
  1. Pass 1 (ascending `x in v`): if `!x.is_finite()`, return `f64::NAN`; track `scale = max |x|`.
     If `scale == 0.0` (empty or all-zero slice), return `+0.0_f64`.
  2. Pass 2 (ascending `x in v`): `inv = R_f64(1.0_f64 / scale)`; accumulate
     `sum_sq = R_f64(sum_sq + R_f64(r * r))` where `r = R_f64(x * inv)`; return
     `R_f64(scale * sqrt_f64(sum_sq))`.
- **`normalize_f64(v)`:** `n = norm_f64(v)`; reject `!n.is_finite() || n == 0.0`
  (`Error::InvalidArgument`); return `R_f64(v[i] / n)` for `i in 0..v.len()`.
- **Prospective Two-Pass Modified Gram-Schmidt (`seed_protected_ffn_direction`,
  `project_candidate`, `commit_direction`):**
  - Reject out-of-range `layer`, non-finite or zero `d_raw`, and any `d_raw.len()` mismatch against
    existing protected or committed basis vectors at `layer` (`Error::InvalidArgument`).
  - Copy `v = d_raw.to_vec()` **once** before the loop. Two passes (`_pass in 0..2`) then update
    that same `v`. Pass 2 does **not** reload `d_raw`. Inside each pass, `project_candidate`
    subtracts protected basis `P` at `layer` and then committed basis `C` at `(layer, target)`
    (`(P then C)` per pass). `seed_protected_ffn_direction` runs the same two passes over `P` only.
    For each basis vector `b`, `c = dot_f64(&v, b)` and `v[i] = R_f64(v[i] - R_f64(c * b[i]))`
    in ascending `i`.
  - Compute `perp_norm = norm_f64(&v)` and `ratio = R_f64(perp_norm / raw_norm)`; reject
    `!ratio.is_finite() || ratio < collinearity_floor` (`DEFAULT_COLLINEARITY_FLOOR = 0.15`), else
    normalize `v[i] = R_f64(v[i] / perp_norm)`.
  - `project_candidate` is strictly read-only. `commit_direction` appends the normalized vector to
    `committed_basis[(layer, target)]` and records `(layer, target)` in the open `SnapshotFrame` so
    `rollback()` unwinds committed basis vectors in strict LIFO order.
  - **Pullback-space `g^2`-weighted MGS (Gemma 4 & Inkling 2):** At `WeightEditSession::new(model)`,
    immutable per-`(layer, TensorTarget)` diagonal pullback gains `g_eff: Vec<f64>` are cached
    (Gemma 4 `post_attn_norm` / `post_ffn_norm * post_ffw_norm_{1,2}` multiplied by
    `layer_output_scale`; Inkling 2 `1 + tap_last`; `None` on identity linear-residual models).
    When `g_eff` is present, `project_candidate` and `commit_direction` run two-pass MGS under the
    `g^2`-weighted inner product `⟨a, b⟩_g = Σ (g_i * a_i) * (g_i * b_i)` (zero FMA, zeroing
    channels where `g_i == 0.0`, orthonormalizing `protected_ffn_basis[layer]` in `g`-norm on the
    fly, and storing `g`-unit vectors in `committed_basis`) while returning the Euclidean-normalized
    residual vector so `EditOp` applies `effective_dir_f64` once with zero double-pullback and zero
    division by `g_i`. This enforces `d_prot^T (g ⊙ Δw) == 0` and sequential `u_1^T u_2 == 0`.

### 8.2 Gemma 4 Post-Norm Pullback (`effective_dir_f64`)

- On non-Gemma-4, non-Inkling-2 models (and `SharedExpert` / `StandardMoeDown`),
  `d_eff = normalize_f64(d_res)`.
- On Gemma 4 (`model.gemma4.is_some()`), post-norm gain tensors are read in `f32`
  (`try_astype(Dtype::F32)?.to_vec()?`), widened elementwise via `f64::from`, and combined in `f64`:
  - `AttnOut`: `g[i] = f64::from(post_attn_norm.w[i])`
  - `DenseMlp` without MoE (`gl.moe.is_none()`): `g[i] = f64::from(post_ffn_norm.w[i])`
  - `DenseMlp` with parallel MoE (`gl.moe.is_some()`):
    `g[i] = R_f64(f64::from(post_ffn_norm.w[i]) * f64::from(post_ffw_norm_1.w[i]))`
  - `Gemma4MoeDown`:
    `g[i] = R_f64(f64::from(post_ffn_norm.w[i]) * f64::from(post_ffw_norm_2.w[i]))`
- Read `s_l = gl.layer_output_scale.map_or(1.0_f64, |ls| f64::from(ls[0]))`; refuse
  `!s_l.is_finite() || s_l == 0.0` with `Error::InvalidArgument`:
  `"effective_dir_f64: Gemma 4 layer {layer} has non-finite or zero layer_output_scale ({s_l})"`.
- Multiply `pulled[i] = R_f64(R_f64(d_res[i] * g[i]) * s_l)` in `f64` (preserving sign of `s_l`)
  and normalize in `f64`: `d_eff = normalize_f64(&pulled)`.
- That product is the whole Gemma 4 pullback. `effective_dir_f64` does not read a pre-norm
  activation and does not project onto an RMSNorm tangent hyperplane. `normalize_f64` refuses a
  zero or non-finite `pulled` (`Error::InvalidArgument`, `"direction vector must be finite and non-zero"`),
  including a direction whose only non-zero entries sit on zero gain.
- T0 locators consume `d_eff: Vec<f64>` directly. Column projection edits (`ProjectColumns`,
  `ProjectExpertColumns`) widen `dir_f32` via `f64::from`, compute `d_eff` in `f64`, and perform a
  **single `x as f32` (RNE) cast** (`u_hat[i] = d_eff[i] as f32`) before host `f32` column updates.

### 8.3 T0 `f64` Differential Locators (`wsp::locate`)

Read-only matrix reads (`read_matrix_f32_slice`) require `State::Ready`, `w.dtype().is_float()`, and
`w.is_row_major()` (`Error::Unsupported` otherwise), widening stored bits via `Dtype::load` to `f32`
and streaming 1 expert `[D, I_e]` slice at a time on 3-D MoE tensors:

- **`locate_expert_columns_differential_t0` & `locate_columns_differential_t0`:**
  - `locate_columns_differential_t0` delegates to `locate_expert_columns_differential_t0` with
    `down_exps_scale_e = 1.0_f32`.
  - Let `s_e = f64::from(down_exps_scale_e)` (rejected if non-finite) and `d_norm = norm_f64(d_eff)`
    (returns `Ok(vec![])` when `!d_norm.is_finite() || d_norm == 0.0 || top_k == 0`).
  - For each `col in 0..d_ff`, accumulate in ascending `row in 0..d_model` with `s_e` applied **once
    per row inside the inner product** (never folded into `delta_a` or factored outside `dot`):
    `dot = R_f64(dot + R_f64(d_eff[row] * R_f64(s_e * f64::from(w_down[row * d_ff + col]))))`.
  - Compute `proj = R_f64(dot / d_norm)`, `delta_a = R_f64(mean_act_neg[col] - mean_act_pos[col])`,
    and `score = R_f64(proj * delta_a)` (signed, GLU-rescaling-invariant, no `||W[:, col]||`
    denominator).
  - Retain **strictly positive finite** entries (`score > 0.0 && score.is_finite()`), sort
    descending by `b.1.total_cmp(&a.1)` with ascending `col` tie-break (`a.0.cmp(&b.0)`), and
    short-return `min(top_k, pos_scores.len())` (never padded with `<= 0` or `NaN` scores).
- **`locate_down_proj_columns` static fallback (`mean_act_neg = None, mean_act_pos = None`):**
  - For each `col in 0..d_ff`, widen `col_buf[row] = f64::from(w_f32[row * d_ff + col])`, accumulate
    `dot` in ascending `row in 0..d_model` (`dot = R_f64(dot + R_f64(d_eff[row] * col_buf[row]))`),
    and compute `w_norm = norm_f64(&col_buf)`.
  - If `w_norm > 0.0 && w_norm.is_finite()`, compute
    `align = R_f64(dot.abs() / R_f64(d_norm * w_norm)).min(1.0_f64)`.
  - Filter `align > 0.0 && align.is_finite()`, sort descending by `b.score.total_cmp(&a.score)`
    with ascending `(layer, expert, col)` tie-break, and truncate to `top_k`.
- **`unconditional_moe_mean_act_t0` & `locate_moe_expert_columns`:**
  - `inv_t = R_f64(1.0_f64 / (T as f64))` (`T > 0`).
  - Accumulate in ascending `tok in 0..T` (and ascending `slot in 0..K` for `MlpActivationTap` with
    validated `idx: U32 [T * K]`, `weights: [T * K]`, `expert_act: [T, K, I_e]`): when expert `e`
    fires with finite pre-`down_exps_scale` router probability `r_te = f64::from(prob)`, update
    `acc[j] = R_f64(acc[j] + R_f64(r_te * f64::from(act[j])))` for `j in 0..d_ff` (`0.0` contributed
    when absent, eliminating `0.0 / 0.0 = NaN` on zero-fire spans).
  - Multiply each accumulator entry once at the end: `acc[j] = R_f64(acc[j] * inv_t)`.
    `down_exps_scale[e]` is **not** applied in activation means; it is applied once in
    `locate_expert_columns_differential_t0` (`1.0_f32` when `down_exps_scale` is absent on Gemma 4
    or on standard `FeedForward::Moe`; length mismatches against `num_e` fail closed with
    `Error::InvalidArgument`).
  - Stream `e in 0..num_e`, collect positive `ColumnScore`s, sort descending by
    `b.score.total_cmp(&a.score)` with ascending `(layer, expert, col)` tie-break, and truncate to
    `top_k`.
- **`locate_attention_heads_differential_t0` & `locate_attention_heads_differential`:**
  - Refuses `Mixer::Linear` layers with `Error::Unsupported`; uses per-layer `head_dim`
    (`gl.head_dim` on Gemma 4, `config.head_dim` otherwise) and pre-`o_proj` `AttentionOInputTap`
    activations `o_input` (post-`P @ V`, post-`output_gate`).
  - Accumulates `mean_o_neg` and `mean_o_pos` in T0 `f64` (`[H * hd]`), pulls `d_res` through
    `effective_dir_f64(model, layer, PullbackKind::AttnOut, d_res)`, and scores each head
    `h in 0..num_heads` by exact signed differential displacement:
    `score[h] = Σ_{col in h*hd..(h+1)*hd} (d_eff^T W_o[:, col] / ||d_eff||_2) * (mean_o_neg[col] - mean_o_pos[col])`.
  - Filter `score > 0.0 && score.is_finite()`, sort descending by `b.score.total_cmp(&a.score)`
    with ascending `(layer, head)` tie-break, and truncate to `top_k`.
- **`mean_shared_expert_act_t0`:**
  - Accumulates T0 `f64` mean `SharedExpert` pre-`down` activation from `MlpActivationKind::Moe`,
    weighting each token `t` by exact `f64::from(shared_gate[t])` (`σ(w_gate^T h_t)`) when
    `shared_gate` is `Some`, or `1.0` when `None`.
- **`locate_attention_heads` (scalar head-mass API):**
  - Retained for C11 ABI compatibility (`rx_wsp_locate_attention_heads`); refuses `Mixer::Linear`
    layers with `Error::Unsupported`; uses per-layer `head_dim` (`gl.head_dim` on Gemma 4,
    `config.head_dim` otherwise).
  - For each head `h in 0..num_heads` (`c0 = h * hd`), accumulate `proj_sq = 0.0_f64` in ascending
    `col in c0..c0 + hd`: compute ascending `dot` over `row in 0..d_model`,
    `p = R_f64(dot / d_norm)`, and `proj_sq = R_f64(proj_sq + R_f64(p * p))`.
  - Compute `head_proj = sqrt_f64(proj_sq)`,
    `delta_mass = R_f64(neg_head_mass[h] - pos_head_mass[h])`, and
    `score = R_f64(head_proj * delta_mass)`.
  - Filter `score > 0.0 && score.is_finite()`, sort descending by `b.score.total_cmp(&a.score)`
    with ascending `(layer, head)` tie-break, and truncate to `top_k`.

### 8.4 `EditOp` Rounding, Special-Value Rules & Rollback (`wsp::ops`, `wsp::session`, `wsp::mutate`)

- **Column, head, and scalar ops in this section use T2-consistent `f32` arithmetic.**
  - Stored column bits (`F32`, `F16`, `BF16`) widen via `Dtype::load` to `f32`, compute in fixed
    ascending row order `0..rows` exclusively through `reference::ops::{add, sub, mul, div, sqrt}`
    (Apple GPU DAZ/FTZ: subnormal inputs flush to signed zero; pre-rounding tininess `< 2^-126`
    flushes to signed zero; IEEE-754 RNE; canonical NaN on `sqrt`), and round once back to target
    bits via `Dtype::store` (RNE + canonical quiet NaN).
- **Raw-bit no-ops vs active edits:**
  - `alpha == 0.0` (`ProjectColumns`, `ProjectExpertColumns`, `AddRank1`), `scale == 1.0`
    (`ScaleColumns`, `ScaleAttentionHead`, `ScaleExpertColumns`, `ScaleExpertScalar`, and per-entry
    `m == 1.0` in `ScaleExpertScalarsBatch`), and `rollback()` copy raw stored bits without
    arithmetic or `Dtype::store`, preserving `-0.0`, subnormals, and custom NaN payloads verbatim.
  - The active edits described here run through `reference::ops` (and `Dtype::store` for columns), so subnormal
    inputs flush under DAZ/FTZ and NaNs canonicalize.
- **Per-op arithmetic & special cases:**
  - **`ProjectColumns` / `ProjectExpertColumns` (`alpha != 0.0`):**
    1. Ascending `dot`: `dot = 0.0_f32`; for `r in 0..rows`, `dot = add(dot, mul(u_hat[r], w[r]))`.
    2. `scaled = if alpha == 1.0 { dot } else { mul(alpha, dot) }` (`alpha == 1.0` skips the extra
       `mul`; `dot` is already DAZ/FTZ-flushed by `add`/`mul`).
    3. For `r in 0..rows`, `out[r] = sub(w[r], mul(u_hat[r], scaled))`.
    4. If `norm_preserving`: accumulate `s_old = add(s_old, mul(w[r], w[r]))` and
       `s_new = add(s_new, mul(out[r], out[r]))` in ascending `r`; `n_old = sqrt(s_old)`,
       `n_new = sqrt(s_new)`. Let `floor = self.collinearity_floor as f32` (default `0.15_f32`) and
       `NORM_PRESERVE_MAX_RATIO = 2.0_f32`. When
       `n_new >= mul(floor, n_old) && n_new > 0.0 && n_old.is_finite() && n_new.is_finite()`,
       compute `ratio = div(n_old, n_new).min(NORM_PRESERVE_MAX_RATIO)` and update
       `out[r] = mul(out[r], ratio)` in ascending `r`; otherwise (`n_new < mul(floor, n_old)`,
       `n_new == 0.0`, or either norm non-finite) **silently skip rescaling** and store `out`
       directly (preventing 50x–250x amplification of BF16/F16 rounding noise on collinear columns).
  - **`ScaleColumns` / `ScaleAttentionHead` / `ScaleExpertColumns` (`scale != 1.0`):**
    `out[r] = mul(w[r], scale)` for `r in 0..rows`, then `Dtype::store`. The uniform-scaling
    refusal is **one `EditOp`**: it does not union columns or scales across earlier `apply` calls
    or snapshot frames, and fires **strictly when `scale > 0.0 && scale != 1.0`** (`scale == 0.0`
    zeroes the branch and `scale < 0.0` negates it — neither cancels in RMSNorm):
    - `ScaleColumns`: if `model.gemma4.is_some()`, `cols.len() == in_features`, and
      `scale > 0.0 && scale != 1.0`, refuse
      (`"uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm"`).
      On Inkling 2 (`model.inkling2.is_some()`), if `target == ColumnTarget::AttnOut`,
      `layer % attn_res_block_size == 0` (block boundary where `ffn_inp = attn_out` enters
      `norm_depth_block`), `cols.len() == in_features`, and `scale > 0.0 && scale != 1.0`, refuse
      (`"uniform scaling across all columns on Inkling 2 block-boundary o_proj cancels in norm_depth_block"`).
    - `ScaleAttentionHead`: the same `cols.len() == in_features` and `scale > 0.0 && scale != 1.0`
      test on that one head's span `[head * head_dim, (head + 1) * head_dim)` on Gemma 4
      (`"uniform scaling across all attention heads on post-normed Gemma 4 matrix cancels in RMSNorm"`)
      and Inkling 2 block boundaries (`layer % attn_res_block_size == 0`).
    - `ScaleExpertColumns`: only `ExpertTarget::Gemma4MoeDown` (not `MoeDown`), and only when
      `(top_k == 1 || num_e == 1)`, `cols.len() == in_features`, and `scale > 0.0 && scale != 1.0`
      (`"uniform scaling across all columns on post-normed Gemma 4 expert matrix cancels in RMSNorm"`).
      When `top_k > 1 && num_e > 1`, scaling all columns of a single expert is permitted because
      `post_ffw_norm_2` normalizes the multi-expert sum.
  - **`AddRank1` (`alpha != 0.0`):** refused fail-closed (`Error::Unsupported`) on Gemma 4
    (`"EditOp::AddRank1 is not supported on post-normed Gemma 4 models"`) and Inkling 2 until
    pre-norm vs. residual coordinate semantics are pinned. On linear-residual models, for each
    `cols[idx]`, `av = mul(alpha, v_f32[idx])`, then `out[r] = add(w[r], mul(u_f32[r], av))` for
    `r in 0..rows`, then `Dtype::store`.
  - **`ScaleExpertScalar` & `ScaleExpertScalarsBatch` (`Gemma4DownExpsScale`, `F32 [E]`):**
    - Evaluates `(expert, m)` entries sequentially: pushes `(layer, expert, prev_bits)` onto
      `saved_scalars` and computes
      `next_bits = if m == 1.0 { prev_bits } else { round_to_src_dtype(mul(f32::from_bits(prev_bits), m), moe.down_exps_scale_src_dtype).to_bits() }`
      where `round_to_src_dtype` rounds through `f32_to_bf16` → `bf16_to_f32` for `BF16`,
      `f32_to_f16` → `f16_to_f32` for `F16`, and identity for `F32` (subnormals survive `m == 1.0`
      as raw bits and flush under DAZ/FTZ for any `m != 1.0`), ensuring in-memory guarded evaluation
      matches exported checkpoints **0-ULP**.
    - **Per-op uniform-scaling guard (this `multipliers` list only):** folds duplicate experts
      within the op via `entry = mul(entry, m)` starting from `1.0_f32`; refuses with
      `Error::InvalidArgument` (`"uniform scaling across all E experts cancels in Gemma 4 post_ffw_norm_2"`)
      if either:
      - `top_k == 1` and any expert has `m > 0.0 && (m - 1.0_f32).abs() > 1e-7`; or
      - `per_expert.len() == num_e`, `first > 0.0`, `(first - 1.0_f32).abs() > 1e-7`, and all
        entries satisfy `(v - first).abs() <= 1e-6`. Earlier `apply` calls are not consulted.
- **Safe-target guard:** Sessions start with routed-expert column edits disabled.
  The apply guard covers `ProjectExpertColumns`, `ScaleExpertColumns`, and
  `AddExpertLowRank` on `MoeDown` and `Gemma4MoeDown`. Use
  `set_allow_routed_experts(true)` or `set_routed_experts_only(true)` to enable those
  operations. Gemma 4 expert-scalar operations have separate validation. Rust report
  replay and state replay check this guard before their own scoped detach and edit
  application. Rust `*_with_routed_experts` entry points and the
  [CLI replay opt-in](CLI_WSP.md#routed-expert-edits-and-replay) permit these ops.
  C11/Python expose a live-session setter for projection and scaling. During
  restoration, the C11 entry point used by both bindings can detach mapped weights
  before invoking Rust state replay. That replay enforces the default guard before
  applying edits. Safetensors bundles are governed by their spine allowlist (§12.6).
- **In-place `copy_into_b{16,32}` scatter and rollback failure behavior**
  - Mutations stage only touched slices and dispatch `copy_into_b16` / `copy_into_b32` in one
    synchronous command buffer (`commit_and_wait`) on exclusive, materialized, unmapped float
    storage, preserving **0-ULP GPU == CPU** coherence.
  - `rollback()` prevalidates column, full-slice, PLE-overlay, and scalar restore targets
    before writing. It restores saved pre-frame values using their raw bits and pops the
    frame after all restores succeed. A restore-phase error can leave a partial unwind.
    The session retains the frame, advances `wsp_edit_epoch`, and leaves the model marked
    as mutated with no verified patch digest. Apply errors that may leave a partial write
    also advance `wsp_edit_epoch` and clear the verified digest.
  - On an apply or rollback error that advances `wsp_edit_epoch`, the C ABI copies
    `wsp_mutated()` to `wsp_dirty` and advances its separate
    [KV-cache epoch](capi.md#weight-edit-sessions-weighteditsession-rx_wsp_) before returning
    the error. A dirty apply error advances the session's expected cache epoch with the slot.
    A dirty rollback error advances the session's expected epoch only if it matched the
    slot before the increment. This preserves an existing session/slot epoch mismatch.
    Errors that leave `wsp_edit_epoch` unchanged preserve the slot's epoch and dirty flag.

### 8.5 Nested Snapshots and `edits.json` Schema 2 (`wsp::session`, `wsp::report`)

`snapshot` pushes one `SnapshotFrame` whose `applied_len_before` is `applied.len()` at that moment
(`applied` and `applied_ops` stay index-aligned: `apply` pushes both). `commit` pops the top frame
and returns `false` when none is open. If a parent frame is still open, column backups merge only
when `(TargetKey, col)` is new to the parent (the parent's first raw bits stay); `saved_scalars`,
protected-direction pushes, committed-direction pushes, and `unique_edited_added` are appended.
If no parent is open, those backups are dropped and the edits remain. `rollback` of a frame
truncates **both** `applied` and `applied_ops` to that frame's `applied_len_before`. An outer
rollback therefore drops log entries from a nested frame that was already `commit`ted, because
the parent's `applied_len_before` was captured before the inner edits. Scalar restore walks
`saved_scalars` in reverse and `BTreeMap::insert`s `(layer, expert)`, so the earliest bits in the
vec win after a nested append.

`edits_json` writes `schema_version` `2` (a JSON integer). `parse_edits_json_v2` reads
`schema_version` from the root, otherwise from `session.schema_version`, and reads `ops` the same
way (root, otherwise `session.ops`). Version `1` is `Error::Unsupported`
(`"edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"`). A missing
version is that same v1 error when `targets`, `applied`, or `session` is present, and
`Error::InvalidArgument` (`"edits.json: missing field schema_version"`) otherwise. Any other
version is `Error::Unsupported`. The serializer defines
**no** packed flag-bit constants and no bit shifts. `ops[]` stores raw `f32::to_bits` payloads as
JSON integers; `applied[]` is a summary and is not the replay source.

- **`applied[]`** (from `AppliedEdit`, one object per `apply`): `op_kind`, `layer`, `target_kind`,
  `gguf_tensor_name`, `expert` when `TargetKey::expert()` is `Some`, `cols`, and `scalar`.
  `scalar` is `Json::from_f64(f64::from(f32))` (JSON `null` when `from_f64` fails). It is not a
  `u32` bit pattern. For `ScaleExpertScalar` / `ScaleExpertScalarsBatch`, that summary `scalar` is
  only `multipliers[0].1`, and `cols` are the expert ids written (`BTreeMap` key order), not the
  full multiplier list.
- **`ops[]`** (zip of `applied` with `applied_ops`, replayed by `f32::from_bits` on each `u32`):
  every entry has `op_kind`, `layer`, `target_kind`, `safetensors_tensor_name`, `gguf_tensor_name`,
  and `cols`. Float fields, by `op_kind`:
  - `project_columns`: `dir_f32_bits`, `alpha_bits`, `norm_preserving`
  - `project_expert_columns`: `expert`, `dir_f32_bits`, `alpha_bits`, `norm_preserving`
  - `add_rank1`: `u_f32_bits`, `v_f32_bits`, `alpha_bits`
  - `scale_columns`: `scale_bits`
  - `scale_expert_columns`: `expert`, `scale_bits`
  - `scale_attention_head`: `head`, `scale_bits`
  - `scale_expert_scalar`: `expert`, `scale_bits`
  - `scale_expert_scalars_batch`: `multipliers` entries `[expert, scale_bits]`
  `dir_f32_bits` / `u_f32_bits` / `v_f32_bits` are arrays of those `u32` patterns. `norm_preserving`
  is a JSON bool, not a bit. Root siblings of the two arrays are `edit_count`,
  `unique_weights_edited`, `total_model_params`, `weights_edited_pct` (`Json::from_f64`),
  `per_layer_counts`, and `targets`.
- **Linear readout identifiers:** JSON uses `target_kind: "linear_attn_out"`, safetensors
  `<decoder-prefix>layers.<layer>.linear_attn.out_proj.weight`, and GGUF `blk.<layer>.ssm_out.weight`.
  `canonical_ops_digest` encodes this column target as byte `3` for v2 column ops and the v3
  `AddLowRank` op. Safetensors checkpoint replay exports the whole edited readout tensor.
  For KDA, safetensors collection checks these suffixes in order under the same
  decoder layer prefix: `linear_attn.out_proj.weight`, `linear_attn.o_proj.weight`,
  `kda.o_proj.weight`, `self_attn.o_proj.weight`, and `kda_out.weight`.
  GGUF checkpoint export resolves the architecture-specific disk name in §9.5.
- **`total_model_params`** (`wsp::detach::count_model_params`): float tensors once per `Node` id,
  plus the logical `shape` product of each `Linear::Gguf` / `Quantized` and
  `Experts::Gguf` / `Quantized` / `Offloaded` weight. Packed GGUF and quant planes are skipped
  in the float sum. Split-expert GGUF views from `try_split_expert_rows` share the packed `qs`
  plane (`distinct_planes()[0]`) and are counted separately: `GgufWeight::logical_ptr_id` is the
  `qs3` view node when a row view exists, otherwise `qs` (`gguf_quant.rs`). A zero id is not
  counted. Inkling 2 `w_kc`
  transpose caches are skipped. `weights_edited_pct` is `0` when `total_model_params == 0`.

## 9. Inkling 2 / Inkling 2 Loop WSP Probes, Pullback, Multi-Pass Locator & CoW GGUF Export

### 9.1 Ownership Detach & Exclusivity (`wsp::detach`, `wsp::mutate`)

- **Detachment:** `detach_mapped_float_wsp_targets(model)` calls
  `detach_mapped_float_wsp_targets_for(model, None, true, true)`. The scoped helper selects
  physical layers and attention output or FFN families. FFN candidates include dense and
  shared down projections, dense routed expert stacks, and Gemma 4 expert scales. Inkling 2
  candidates are float attention output and dense expert down projections. The helper
  stages copies of immutable (`StorageKind::Mapped` or `StorageKind::SharedHostReadOnly`, via
  `Array::is_immutable_weight()`), offset, unmaterialized, or storage-shared eligible arrays,
  evaluates them together, then replaces the targets. Call it before creating a session so
  `ModelFingerprint` captures the new node IDs.
- **Mutation guard:** `check_exclusivity` requires float, row-major, materialized weights with
  a single array reference. It refuses immutable weight backing (`Storage::is_immutable_backing()`,
  covering both `Mapped` and `SharedHostReadOnly`) for every model and checks the
  storage reference count against the distinct nodes inside the model. Read-only locators
  can read slices of mapped weights.
- **Replay and layout:** JSON replay collects touched layers and whether attention or FFN
  detachment is needed before opening the session. Inkling 2 and Gemma 4 use fused-v5 MoE
  layout. Other sessions use the saved `W0Identity` layout, then source tensor names when
  identity is absent, with fused-v5 as the fallback. Detaching a fused 3-D weight therefore
  preserves its layout.
- **Per-layer `Experts::Dense` boundary:** `wsp::mutate`, `inkling2::wsp_probe`, and
  `ModelFingerprint` inspect `Experts::Dense` vs `Experts::Gguf`/`Offloaded` strictly per physical
  layer (supporting mixed-precision Inkling 2 checkpoints and selective per-layer BF16 upcast).
- **Mixed HF Inkling 2 load & write boundary:** `wsp` load exempts Inkling 2 configs
  (`inkling2{,_loop,_text,_loop_text}` / `Inkling2{,Loop}For*`) from the quantized-config refusal
  and decouples read-only header scanning (`read_patched_source_tensor_names`) so `replay_edits_json`
  and `TargetKey::hf_tensor_name_for(..., is_inkling2 = true)` (`{lp}.attn.wo_ud.weight`,
  `{lp}.mlp.experts.w2_weight`) work on mixed HF directories, while `save_patched_safetensors` /
  `--save-checkpoint` / dir-out `apply-edits` refuse a source with `hf_quant_config.json`, a
  non-null `quantization` or `quantization_config` setting in the root or `text_config`, or
  recognized Inkling 2 shard headers containing a `U8` or `F8_E4M3` tensor outside the
  `model.visual.` and `mtp.` prefixes. Pure
  BF16 HF Inkling 2 directories retain `--save-checkpoint`.

### 9.2 Static ShortConv Cotangent Pullback (`effective_dir_f64`)

- On Inkling 2 (`model.inkling2.is_some()`), `attn_post_conv` (`AttnOut`) and `ffn_post_conv`
  (`StandardMoeDown`) apply `y[t, c] = R_dt((cur[t, c] * (1 + tap_last[c]) + past) * rsqrt(k + 1))`.
- The matched-prefix cotangent pullback runs in pure T0 `f64` with zero FMA, omitting the
  uniform positive scalar `rsqrt(k + 1)`:
  1. `g[c] = R_f64(1.0_f64 + f64::from(tap_last[c]))`
  2. `pulled[c] = R_f64(d_res[c] * g[c])`
  3. `d_eff = normalize_f64(&pulled)` (`g == 0` contributes `0.0`; `g < 0` flips sign; all-zero
     or non-finite `pulled` fails closed with `"direction vector must be finite and non-zero"`).
- Causal lag taps `taps[0..K-2]` bleed pre-conv perturbations into future positions `t+1..t+K-1`
  outside this same-token cotangent and are verified end-to-end by full-sequence KL/NLL guards.
- In `WeightEditSession` basis projection (`project_candidate`, `commit_direction`) on Inkling 2,
  two-pass MGS runs under the `g^2`-weighted inner product `g_dot(a, b, g) = sum((g[c]*a[c])*(g[c]*b[c]))`
  (zero FMA, zeroing `g[c] == 0` channels) and returns the Euclidean-normalized residual vector so
  `d_prot^T (g * u_hat) = 0` and sequential `u_1^T u_2 = 0` hold after `EditOp` applies
  `effective_dir_f64` once.

### 9.3 Signed Multi-Pass & Multi-Record T0 Locator (`locate_columns_multipass_t0`, `score_columns_multipass_raw_t0`, `MultiRecordColumnScorer`)

- **Per-record pass sum (`score_columns_multipass_raw_t0`, `locate_columns_multipass_t0`):**
  - When `slots.len() == 1`, `locate_columns_multipass_t0` delegates directly to
    `locate_columns_differential_t0` on the pulled `d_eff` and returns those exact bits (**0-ULP**,
    no extra `+ 0.0`). `score_columns_multipass_raw_t0` computes the identical per-column score
    without `> 0` filtering or `top_k` truncation (`d_norm == 0.0` yields `+0.0`; non-finite
    `d_norm` fails closed with `Error::InvalidArgument`).
  - When `slots.len() > 1`, each virtual slot `il` computes its signed differential score
    `s_il = (d_eff_il^T W[:, col] / ||d_eff_il||_2) * (mean_act_neg_il[col] - mean_act_pos_il[col])`
    using its own `d_eff_il` and shared physical `W` (after projecting per-slot `d_res = contrast_neg - contrast_pos`
    via `project_candidate` on the exact commit target — `AttnOut` or `ExpertDown(e)`, never
    `SharedDown` for `ExpertDown`, aborting fail-closed on collinearity with zero fallback),
    accumulates `total = s_0; total += s_i` in strictly ascending `slot_il` order, and retains
    `total > 0.0 && total.is_finite()` **only after** summing across all passes (allowing
    opposing-sign passes to cancel before filtering).
- **Across-record T0 mean & 5-bucket domain consistency (`MultiRecordColumnScorer`):**
  - Streams each record's full-width per-record pass-sum vector `total_r` in input order without
    retaining `WspInklingAccum` structs: `sum = total_0; sum += total_r` (`r = 1..N-1`), followed
    by one trailing multiply `mean = R_f64(sum * R_f64(1.0_f64 / (N as f64)))`. A column passes the
    mean test iff `mean > 0.0 && mean.is_finite()`. (For `N == 1` and 1 slot, `mean` is **0-ULP**
    identical to `locate_columns_differential_t0`.)
  - **5-bucket sign filter** (active iff every contrastive record carries `domain_bucket`; mixed
    presence, unknown bucket names, or any empty canonical bucket fail closed with
    `Error::InvalidArgument`): canonical UTF-8 order
    `["cli_devops", "code_refactoring", "multi_agent_coordination", "osworld_gui", "sql_api_data"]`.
    Each bucket sums its member `total_r` in input order (`bucket_sum = first; bucket_sum += next`)
    and votes yes iff `bucket_sum > 0.0 && bucket_sum.is_finite()`. A column survives iff it passes
    the mean test AND `(yes_count as f64) >= R_f64(min_c * 5.0_f64)` (default `min_c = 0.80`,
    where `0.80_f64 * 5.0_f64 == 4.0_f64` so 4-of-5 passes and 3-of-5 fails; `min_c == 0.0`
    disables only the fraction threshold while still validating all 5 buckets).
  - If the CLI budget limits probing, it selects records round-robin in canonical bucket order,
    taking records in file order within each bucket. It then sorts selected record indices
    ascending before scoring to preserve the file's accumulation order. If the selection
    cannot represent all five buckets, validation fails.
  - **Rank-1 edit direction:** Input-order mean of per-record slot-mean residual contrasts
    (single trailing `*(1.0 / N)`), projected once via `project_candidate` on the winning commit
    target (`EditOp` pulls through `effective_dir_f64` once). Protected direction seeding uses
    one input-order T0 mean `d_prot` and one `seed_protected_ffn_direction` call (no bucket vote).

### 9.4 48-Slot RAII Probe, Logits-Free Layer-Filtered Probe, 5-Site Exact Pinning & Worst-Slot Router Guard (`inkling2::wsp_probe`)

- Uses thread-local `PROBE_ACTIVE: Cell<bool>` + panic-safe RAII `ProbeStepGuard` / `enter_slot(il, ip)`
  with zero allocation on normal forward. Cacheless only; validates `query_positions` non-empty,
  strictly increasing, `< T`; caps staged tap bytes at `<= 512 MiB` before `eval`.
- Forces `ExecMode::Exact` probe-locally (without mutating `model.exec_mode`) at all 5 sites:
  `run_layer` `mm = MatmulImpl::Exact`, `fast_sc = false`, `use_fast_rel = false`,
  `depth_mix_normed` (`msgs` + `output_res_query`), and `logits_from_hidden`.
- **`probe_inkling2_accum_only(model, tokens, query_positions, target, target_phys_layer, include_moe)`:**
  Runs cacheless `ExecMode::Exact` `forward_hidden` WITHOUT computing `[T, V_unpad]` F32 logits,
  tapping ONLY slots where `phys_layer == target_phys_layer` (and `moe_act` only when
  `include_moe == true && target == WspProbeTarget::Moe`), evaluating only those slot taps in one
  batched `crate::eval(&roots)`. Every tapped slot's `contrast_mean`, `pre_o_mean`,
  `moe_uncond_mean` (when `include_moe`), and `router_sparse` are **0-ULP GPU == CPU** (`Exact`)
  and **0-ULP** identical to `probe_inkling2_step` on the tapped physical layer.
- **`probe_inkling2_router_only(model, tokens, query_positions)`:** Logits-free Exact probe
  capturing only unbiased 48-slot `(idx as u16, w_raw)` for paired `ref_rec` worst-slot router
  drift checks (**0-ULP** vs `probe_inkling2_step`). Router anchor retention is capped to `<= 8`
  anchors (`<= 1.2 MiB`), `alloc::clear_cache()` runs every 16 records plus phase switches and
  rollbacks. The shared WSP CLI loader lowers the idle Metal pool cap to `512 MiB` on GPU when
  known wired headroom is below `20 GiB` and the existing cap exceeds `512 MiB`.
- Lazy-slices `query_positions` inside tap hooks (indexed by logical slot `il`, never `.push()`)
  and evaluates `logits` (for `probe_inkling2_step`) plus active slot taps in ONE batched
  `crate::eval(&roots)`:
  - `--target attention`: pre-`o_proj` `gated_attn` and post-`attn_post_conv` contrast `ffn_inp`.
  - `--target moe`: per-layer `Experts::Dense` pre-`down` `act` (skipping quantized/offloaded
    layers) and post-`ffn_post_conv` contrast `ffn_out` (pre-residual-add).
  - Router guard: captures unbiased `F32` `(idx as u16, w_raw)` before `+ 1e-20`, `route_scale`,
    and `R_dt`; runs `moe_router_drift_t0` independently per virtual slot `il in 0..N_slot` and
    enforces thresholds on the **worst virtual slot** (`min_{il} mean_jaccard >= min_jaccard`,
    `max_{il} mean_tv <= max_tv`, `max_{il} mean_d_js_nats <= max_d_js_nats`) — never averaged
    across slots.
- **Looped `o_proj` cascade guidance:** Because core `o_proj` weights run up to 3x per token,
  chained sequences of 3–5+ edits on looped Inkling 2 `o_proj` should use tighter per-operator KL
  budgets (`--max-kl <= 0.012`), and CLI `--target attention` defaults `--top-cols` to `24` when
  omitted on Inkling 2. Default `wsp edit` layer selection prefers the first eligible unlooped
  coda (then pre-loop) layer and refuses looped core layers `core_start..core_end` unless
  `--allow-looped-layer` is passed (§6.1).

### 9.5 APFS CoW Float-Patch GGUF Export (`wsp::gguf_export`)

- `#![forbid(unsafe_code)]`, single-file GGUF only. Clones `base_gguf` via
  `kernels::metal::sys::clone_file_exclusive` (`CLONE_NOFOLLOW_ANY`) into a staged `.partial` file
  in `out_gguf`'s parent directory (falling back to an `8 MiB` `create_new | O_NOFOLLOW` streaming
  copy with a stderr warning on `EPERM`, `EACCES`, `EXDEV`, `EINVAL`, `ENOTSUP`, or `ENOSYS`).
  It patches only touched float tensor byte spans (`F32`/`F16`/`BF16`, `w.dtype() == src_dt`) via `FileExt::write_all_at`, `sync_all()`,
  verifies `still_ours()`, and commits via atomic `fs::rename`. Reloaded weights and Exact forward
  logits match the edited in-memory model **0-ULP** (`to_bits()`). A touched host-only
  `PleTable(id)` is refused by this exporter.
- **Qwen3.5 `blk.{l}.ssm_out.weight` (`TargetKey::LinearAttnOut(l)`) Inverse Byte Re-Tiling:**
  Before staging, requires an untiled `Mixer::Linear` with positive `D`, `Hk`, `Hv`, and `Dv`,
  `Hv % Hk == 0`, and `Hv * Dv` fitting in `usize`. The in-memory and GGUF tensors must both
  have logical shape `[D, Hv * Dv]` and matching float dtype. `general.architecture` must be
  `"qwen35"` or `"qwen35moe"`. The corresponding `{arch}.ssm.{group_count,time_step_rank,inner_size}`
  values must be non-negative integers matching `(Hk, Hv, Hv * Dv)`, even for `Hk == Hv`. Layout,
  dtype, and metadata refusals return `Error::Unsupported`. A missing GGUF tensor returns
  `Error::Format`. When `Hk < Hv`, let `R = Hv / Hk`. For each row, move the `Dv` contiguous
  elements of HF head `h` to disk slot `(h % R) * Hk + (h / R)`, the inverse of
  `gguf/hybrid.rs::untile`. For `(Hk, Hv) = (2, 6)`, the disk slots contain HF heads
  `[0, 3, 1, 4, 2, 5]`. The byte copy preserves `-0.0`, subnormals, and NaN payloads across
  `F32`/`F16`/`BF16`. Equal head counts use the verbatim row bytes.

- **KDA GGUF writeback for `LinearAttnOut`:** GLM-5 selects
  `blk.{l}.kda_out.weight` when present, otherwise `blk.{l}.ssm_out.weight`,
  after validating the GLM-5 GGUF architecture. KimiLinear requires
  `general.architecture = "kimi-linear"` and uses `blk.{l}.attn_output.weight`.
  Both paths write matching float tensor bytes in their existing column order.

- **Nemotron-H and LFM2 GGUF writeback:** The exporter validates
  `general.architecture` against `nemotron_h` / `nemotron_h_moe` or
  `lfm2` / `lfm2moe`, according to the loaded model. For Nemotron-H use
  `b = layer`. For LFM2 use integer division `b = layer / 2`.
  Names are `blk.{b}.attn_output.weight`, `blk.{b}.ffn_down.weight`, and
  `blk.{b}.ffn_down_shexp.weight`; `LinearAttnOut` uses
  `blk.{b}.ssm_out.weight` on Nemotron-H and
  `blk.{b}.shortconv.out_proj.weight` on LFM2. Eligible LFM2 routed edits
  write `blk.{b}.ffn_down_exps.weight`.

## 10. General Chain-Rule Invariants for Directional WSP

Every WSP-enabled architecture and target that admits directional editing MUST satisfy these six invariants (verified by
finite-difference directional-slope tests `⟨d_target, (f(W + ε ΔW) - f(W)) / ε⟩` in
`crates/rustymetal/tests/wsp_core/chain_rule.rs`):

1. **Exact Pre-Projection Activation Tap:** `locate_*` taps the exact vector `a_t` right-multiplying
   `W` (post-activations, clamps/offsets, pre-`o_proj` `output_gate` `o ⊙ σ(gate)`, gated norms, and
   pre-input routing weights) and weights by the exact post-projection scalar `m_t` (`r_{t,e} * s_e`
   once, `1.0` indicator for `sigmoid_pre_input`, `σ(s.gate(h_t))` for gated `SharedExpert`).
2. **Complete Chain-Rule Pullback (`effective_dir_f64`):** Composes every linear/diagonal map
   between `W a_t` and the tapped residual `z` in order (post-norm `⊙ g`, `layer_output_scale` `* s_L`
   preserving sign and refusing `0.0`/non-finite, residual-skip short-conv `⊙ (1 + tap_last)`).
3. **Pullback-Space MGS Orthogonality:** Runs two-pass MGS (`protected_ffn_basis` and
   `committed_basis`) in pulled-back weight space (`P^T d` / `g^2`-weighted inner product) so
   `d_prot^T (P Δw) = 0` and sequential `u_1^T u_2 = 0` hold strictly when `P` has non-uniform
   channel gains.
4. **Un-Normed Post-Block Residual Mining:** Mines residual contrast directions `d_res` strictly
   from un-normed post-block `hidden_states_at`, never from `pre_mlp_states_at` (which is reserved
   for router-input probing).
5. **Exact RMSNorm Cancellation Guard:** Uniform scaling cancels iff `scale > 0.0 && scale != 1.0`
   across *every* term entering the RMSNorm (`top_k == 1` or all `E` experts for multi-expert sums,
   or block-boundary `o_proj` on Inkling 2; never `scale <= 0.0`).
6. **Fail-Closed Gates in `check_wsp_supported` & `resolve_column_target`:** Explicitly refuses
   `SparseMoe.sigmoid_pre_input == true`, non-zero `Linear::Dense.bias`, `AddRank1` on non-identity
   pullback models, and residual-direction projection or MGS on Gemma 4 PLE (§8).

## 11. Session Persistence (`session.json` v1), Deterministic `W0Identity` & `--wsp-patch`

### 11.1 Header-Only `W0Identity` (`wsp::identity`, `nn::LlamaModel`, `finetune::export::patched`)

- `LlamaModel::load` populates `w0_identity: Option<W0Identity>` for dense `F32`/`F16`/`BF16`
  safetensors directories and Inkling 2 HF safetensors directories (`is_inkling2_hf_config` +
  `model.inkling2.is_some()`), leaving `None` for synthetic/in-memory and GGUF models. Process-local
  `NodeIds` remain in `ModelFingerprint` for in-process safety.
- `W0Identity` computes a path-independent, zero-mmap SHA-256 over:
  1. Domain separator `"rustymetal-w0-id-v1\0"`
  2. Structural tuple `(num_layers, hidden_size, vocab_size, is_gemma4, decoder_prefix)`
  3. Bounded `config.json` bytes (`<= 16 MiB`, symlinks allowed on read with `is_file()`)
  4. Tensor entries `(tensor_name, dtype, shape, byte_len, shard_name)` from shard headers
     (`<= 100 MiB`, read with `File::read_exact`), sorted by tensor name and shard name. Shard
     discovery uses the bounded index (`<= 64 MiB`, with `bad_weight_map_shard_name`) when present.
  5. Per-shard `(shard_name, shard_file_len, sorted __metadata__ entries)` in shard-name order.
   The identity covers these inputs and skips tensor payload bytes.
- WSP safetensors checkpoint exports (`wsp edit --save-checkpoint`,
  `wsp auto-deloop --save-checkpoint`, `wsp apply-edits`) with a nonempty edit log stamp
  `__metadata__["rustymetal.wsp_patch_sha256"]` into modified shard headers. The value is
  the hex encoding of `canonical_patch_digest(ops, collinearity_floor)` (§11.3). The identity
  includes this metadata when the exported checkpoint is loaded. The header-only
  `W0Identity::from_safetensors_dir_header_only` used by prelude creation derives the
  structural inputs from config and tensor names without loading a model.

### 11.2 `session.json` (`schema_version: 1`) 0-ULP Bit Semantics & Atomic I/O (`wsp::state`, `wsp::atomic_io`)

- Every `f64` value (`collinearity_floor_f64_bits_hex`, `protected_ffn_basis`, `committed_basis`)
  is encoded as a 16-character lowercase hex string (`{:016x}`) of `f64::to_bits()`, preserving
  `-0.0` and subnormals **0-ULP** without decimal rounding or JSON integer precision loss.
- `ops[]` retains exact `f32::to_bits()` (`u32`) for the original edit types and accepts the v3
  low-rank and PLE operation fields described in §12.3. The session schema remains v1.
- `committed_basis` entries use `target` (`attn_out`, `shared_down`, or `expert_down`)
  and `vectors_f64_bits_hex`. `expert_down` requires an integer `expert`. The other
  two targets accept null or absent `expert`. Linear readout keys use `committed_keys`
  with `target_kind: "linear_attn_out"` and null or absent `expert`.
- **Load validation (zero re-MGS):**
  - Verifies `is_file()` + bounded `take(256 MiB + 1)`, `schema_version == 1`, finite
    `collinearity_floor` in `(0.0, 1.0]`, and `committed_keys` absent (`[]`) or valid array.
    Parsing checks protected FFN orthonormality before model load validation, which
    requires an exact `W0Identity` match before target detachment or edit replay.
  - Rejects non-16-hex, uppercase hex, non-finite bits, dimension mismatches, basis counts
    `> min(hidden_size, 1024)`, and non-orthonormal vectors (`|norm - 1.0| > 1e-9` or
    `|dot(v_i, v_j)| > 1e-9` under the model's exact MGS inner product: Euclidean for
    `protected_ffn_basis` and linear-residual `committed_basis`, `g^2`-weighted pullback inner
    product for Gemma 4 / Inkling 2 `committed_basis`).
  - On Gemma 4 with model-level or per-layer PLE, refuses nonempty `protected_ffn_basis`
    or `committed_basis` before detaching edit targets or replaying operations.
  - GLM-5 mHC refuses session restore with either a nonempty `protected_ffn_basis`
    or a nonempty `committed_basis`, including sessions that carry both. Invalid vector
    lengths and non-finite vector bits return `Error::Format` during parsing. After
    parsing, the live mHC predicate from §8 returns `Error::Unsupported` for either
    populated basis before detaching targets or replaying edits. Empty vector lists
    are omitted from both parsed maps. With both maps empty, replay still validates
    every operation against the mHC rules.
  - Validates that committed basis components are zero in pullback coordinates with zero gain.
  - Replays `ops[]` inside a `snapshot()` frame, then installs exact `f64::from_bits` basis maps
    in `BTreeMap` order without re-running MGS. If replay fails, a successful rollback restores
    the weight bits to `W0`. If rollback also fails, the loader returns an internal error,
    marks the model dirty, and clears the overlay digest. The weights may be partially mutated.
  - Multi-round sessions split across `--session-state` are **0-ULP** (`to_bits()`) identical to
    contiguous in-process multi-round sessions.
- The state writer enforces the reader caps before staging (`min(hidden_size, 1024)` basis vectors
  per target, 65,536 ops, and 256 MiB of JSON). It refuses symlink and non-regular destinations.
  With `wsp edit --session-state`, the state path must also differ from the contrastive and
  protected span files, axiom file, covariance cache, corpus, `<out>/edits.json`, and requested
  checkpoint or GGUF export paths.
  Alias detection compares paths, existing device/inode pairs, and resolved paths, including
  symlink targets that do not exist yet. The CLI also refuses a symlink at `<out>/edits.json`
  when `--session-state` is set.
- The writer stages `.rxwsp-<tag>-<rand16>-<pid>-<seq>.tmp` with `O_NOFOLLOW | create_new` and
  mode `0o600`. It flushes and syncs the file, rechecks the destination and staged inode, and
  atomically renames it. The cleanup guard is disarmed if the staged path no longer names that
  inode and after a successful rename. Parent directory sync follows the rename. Permission,
  invalid-input, and unsupported-sync errors produce a warning and return success. Other
  directory-sync errors return an I/O error after the destination has been replaced.
- `wsp edit` writes the report and completes any requested export before saving state, which
  requires an accepted edit and zero open snapshots. Guard rejection or an export failure
  leaves prior session-state bytes intact. The C11 save requires zero open snapshots and
  an available `W0Identity`. The C11 load requires no active session and refuses if
  `LlamaModel::wsp_mutated()` or the slot's `wsp_dirty` flag is set. A full rollback to
  the unedited baseline followed by session close allows load on the same model handle.
  Load checks the saved identity and WSP support, then detaches mapped float targets before
  replay, including for empty `ops[]`. A successful nonempty replay or a replay error that
  leaves `wsp_mutated()` true marks the slot dirty and advances its KV-cache epoch. An empty
  replay or a failed replay that rolls back successfully preserves the current epoch.
  [C11 replay and epoch handling](../crates/capi/src/wsp_state.rs) ·
  [Session rollback and close](../crates/capi/src/wsp.rs)

### 11.3 `--wsp-patch` In-Memory Overlay & KV-Cache Fingerprint (`wsp::patch`, `serve::slot_store`)

- Auto-detects `edits.json` (schema v2/v3) and `session.json` (`schema_version: 1`), replays
  `ops[]` once onto `W0` in memory via `copy_into_b{16,32}` after scoped detachment of mapped
  float targets. This path uses the saved `collinearity_floor` for `session.json` and the
  default for `edits.json`. It skips installation of saved MGS bases and shard cloning,
  and preserves model provenance on empty replay. A successful nonempty replay on a pristine
  model records `wsp_mutated = true` and `wsp_patch_digest = Some(canonical_patch_digest(ops, floor))`.
  A nonempty replay on a previously mutated model leaves `wsp_mutated = true` and clears the digest.
  `canonical_patch_digest` equals `canonical_ops_digest(ops)` when
  `floor.to_bits() == DEFAULT_COLLINEARITY_FLOOR.to_bits()` and domain-separates
  `(ops_digest, floor.to_bits())` otherwise.
- For a case-insensitive `.safetensors` extension, the loader validates a bundle and applies its
  supported entries as ordered `AddLowRank` ops. The loader detaches mapped float targets
  by entry kind and layer. Attention readout entries request attention detach, dense and
  shared-expert down projections request FFN detach, and entries without an in-memory
  column target request both before application validates their support. In-place CLI
  replay skips MTP. Serve resolves the generic bundle’s region gains from its WSP scale
  flags, with unit gains as the default. On a pristine model the digest is derived from the applied ops
  and session floor, so serving and LoRA resume use the same provenance path as JSON replay.
- Successful applies and weight or op rollbacks advance `wsp_edit_epoch` using wrapping addition.
  A possibly dirty write failure invalidates the digest and also advances the epoch. Recovery
  restores the session's starting provenance only after unwinding all its edits, recovering any
  failed write frame, and retaining exclusive edit lineage. An empty bookkeeping rollback leaves
  provenance and epoch untouched. A replay rollback failure propagates an error and leaves the
  model marked as mutated with no digest. [LoRA resume provenance](FP_CONTRACT_LORA_RESUME.md#3-streaming-writes-per-file-atomic-replacement--fail-closed-guards)
- `serve` folds `;wsp=<64-hex>` into both `serve::slot_store::model_fingerprint` and
  `serve::loader::persist_for` (and single-model `model_id`) before warmup and
  `DiskPromptCache::open`, preventing stale unpatched `W0` `.rmxkv` cache hits.

#### 11.3.1 Read-only GLM-5 serving overlay

A Safetensors patch with `rustymetal.format = "wsp-lowrank-edit-v1"` takes the
serving overlay path. A Safetensors base is checked against the bundle's W0
identity, first from headers at CLI/router preflight and again during mount.
On GGUF the mount uses live target geometry without a Safetensors identity.
The loader hashes and parses the same byte buffer from one open file.

- The loader resolves trunk targets by physical block and live DSA/KDA output,
  dense MLP down or shared-expert down geometry. The final adapter check
  requires expert-packed factors for routed modules, so a nonzero-gain
  `dense_mlp` bundle entry with two-dimensional factors cannot be mounted as a routed expert down adapter.
  MTP target indices start at
  the trunk layer count and accept DSA output or shared-expert down. The mount
  rejects repeated or aliased live targets, including at zero gain.
- F32 factors are `P[out, r]` and `Q[in, r]`. Mount places `A = Qᵀ` and `B = P`
  into the regular additive adapter forward. For nonzero resolved F32 gain
  `s`, it computes
  `R_dt(f32(base) - (((f32(x) @ Aᵀ) @ neg(B)ᵀ) * s))`. This applies
  `s·P·Qᵀ` as an additive weight delta through the forward graph. Negative
  gains are allowed and zero gains omit the slot after validation. Missing
  MTP blocks are allowed when MTP was explicitly disabled or a separate draft
  path was selected. In that case the loader still checks factor geometry
  within the bundle and finite values, then skips live MTP checks. Otherwise,
  an MTP target without a loaded block is refused, including at zero gain.
- Mount requires a loaded GLM-5 backend (the internal backend also hosts
  Kimi-Linear). It refuses an F32-residual model, an installed `model.adapter`,
  or a model with WSP mutation or digest provenance. Without `--draft-head`,
  mounting also refuses `--lora` adapters and per-request `lora` selection.
  Serving preflight refuses this format with `--fuse-adapter` or router
  `models[].fuse_adapter`. See [serving load-time fusion](FP_CONTRACT_LORA_MERGE.md#serving-load-time-fusion).
  When a sidecar `--draft-head` is active, `serve` (`install_sidecar_lowrank`)
  and `draft-train` / `generate --draft-head` (`wsp::apply_draft_target_patch`)
  allow composing a `wsp-lowrank-edit-v1` overlay additively with additive
  `--lora` adapters (refusing non-additive DoRA/IA³ adapters with
  `"draft head: a WSP lowrank patch requires additive adapters"`). In `serve`,
  mounting installs a static adapter set without changing base weight storage
  or the base model's WSP mutation state. The JSON/generic-bundle replay API
  refuses this format.
- The adapter identity combines the bundle file SHA-256 with loop, coda and MTP
  scale bits, each narrowed to finite F32 and normalized to positive zero if
  zero. RAM KV namespaces use the adapter key. The slot and disk prompt-cache
  model ID includes `;lowrank=<64-hex-file-sha256>@<loop_hex>,<coda_hex>,<mtp_hex>`
  with eight hex digits per scale.

[Mount and persistence setup](../crates/rustymetal/src/serve/wsp_mount.rs) ·
[Factor checks and cache identity](../crates/rustymetal/src/wsp/lowrank_mount.rs) ·
[Forward hooks](../crates/rustymetal/src/nn/adapt.rs).

## 12. AlphaEdit Null-Space Projection, `.cov` Cache, `AddLowRank` (`edits.json` v3) & Path 1 Addendum

### 12.1 Covariance Accumulation & `.cov` Binary Cache (`RMXWCOV\0` v1) (`wsp::cov`, `wsp::cov_build`)

- **Dense `down_proj` (`wsp-cov-dense-mm32-v1`):** Streams unpadded token chunks of
  at most `clamp(ctx, 1, 512)` rows through `mlp_activations_at` (`ExecMode::Exact`, `0-ULP GPU == CPU`), transposes
  `z_t = act.try_t()?.try_contiguous()?`, and runs strip-triangular T2 `try_matmul_f32` over
  `strip_rows ∈ {1024, 512, 256, 128, 64}` (`0-ULP` invariant across strip heights), widening each
  lower-triangular strip entry via `f64::from` into `PackedTileCholesky` (`NB = 64`).
- **MoE `down_exps[e]` (`wsp-cov-moe-f64-v1`):** Host T0 `f64` accumulation in strictly ascending
  token then routing-slot `0..K` order (never `sqrt(r)` pre-scaled into `try_matmul_f32`):
  `r_eff = 1.0` when `moe.sigmoid_pre_input == true` (never double-weights), else
  `f64::from(router_weight)`. When `r_eff > 0.0`, accumulates `G[i, j] += r_eff * (f64::from(ki) *
  f64::from(kj))` (`i >= j`). Finite nonpositive effective weights are skipped. Zero-fire experts
  remain `+0.0` (factoring cleanly with `λ₂ I`). On Inkling 2 / Inkling 2 Loop (where
  `model.layers` is empty), plans over physical `ink.layers.len()` and captures Exact-pinned raw
  `(idx, w_eff, act)` taps via `inkling2::wsp_probe::probe_inkling2_moe_cov_taps` (`512 MiB` tap
  cap). For each corpus microbatch, all virtual slots are visited in ascending order
  and the token-then-routing-slot sums go to the corresponding physical-layer Gram.
  Inkling 2 refuses `--target dense` and requires float `Experts::Dense` down weights
  at each selected layer.
- **Base-`W0` covariance admission:** Requires a loaded `W0Identity`. At entry and before
  finalizing the cache, the builder refuses an effective LoRA/IA³ adapter (including
  a thread-local override), `model.wsp_mutated`, a recorded WSP patch digest, or a
  nonempty PLE damping overlay. It also checks the effective adapter before each
  microbatch. The builder compares the initial and final PLE overlay generations
  sampled with their entry counts under lock. Clones share the generation. An apply
  or restore with nonempty undo entries increments it. An apply followed by a restore
  between those samples aborts publication even when the final overlay is empty.
  [Builder](../crates/rustymetal/src/wsp/cov_build.rs) ·
  [PLE overlay state](../crates/rustymetal/src/ple_overlay.rs)
- **Non-finite abort:** A non-finite accumulation input or result aborts the build before
  publishing the final cache. The writer can stage entries before a later layer fails.
- **Binary format (`RMXWCOV\0` v1, little-endian):**
  `magic[8] = "RMXWCOV\0"` | `ver: u32 = 1` | `hdr_len: u64 (<= 16 MiB)` | `hdr_sha256: [u8; 32]` |
  `hdr_json` (`format: "rustymetal.wsp.cov/1"`, `w0_sha256`, `corpus_sha256`, `microbatch_tokens: 512`,
  `tile_nb: 64`, `token_count`, `entries[]` with `entry_sha256` & `trace_f64_bits_hex`) | raw LE
  `f64` tiles (`32,768 B` per tile). Reader loads TOC only and streams one target entry at a time,
  verifying `hdr_sha256`, `w0_sha256`, `dim == model_dim && dim <= 65536`, `byte_len == num_tiles *
  32768`, `entry_sha256`, finite lower-tri values, `diag >= 0.0`, and upper/padding bits `== 0u64`.
- **Adaptive `--layer-chunk`:** Defaults to `1` when per-layer packed Gram `>= 512 MiB` or
  the maximum target width is at least `28672`, otherwise `2`, capped at the model layer count.
  An explicit chunk must be in `1..=num_layers`. The builder refuses `--layer-chunk > 4` for
  `d_ff >= 14336` and `--layer-chunk > 1` for `d_ff >= 28672`.

### 12.2 T0 `f64` Column-Sparse Null-Space Solver & Multi-Round `K₁` Folding (`wsp::nullspace`)

- **Column-sparse default (`cols: Some(C)`):** Extracts the `|C| × |C|` lower-triangular principal
  submatrix `G_{C,C}` over sorted unique column indices `C` (`1 <= |C| <= d_ff`), leaving columns
  `j ∉ C` strictly untouched (`0-ULP` bit-identical). Full-width `cols: None` is opt-in only
  (`--dense-nullspace`).
- **System formation (plain IEEE-754 `f64`, zero FMA, `PackedTileCholesky` `factorize_t0(..., sqrt_f64)`):**
  1. Scale lower-tri `G_{C,C}` by `λ_null >= 0.0` (finite; `0.0` legal).
  2. Fold guard-accepted prior-round `K₁` vectors from `session.json` `committed_keys` (in commit
     order, when `λ_prev > 0.0`): `C₀[a, b] += λ_prev * (k[C[a]] * k[C[b]])` (`a >= b`).
  3. Add **absolute** `λ₂ > 0.0` (finite) to diagonal `0..|C|` (never `apply_relative_damping_t0`).
  4. Factor `C₀ = L Lᵀ` (`0-ULP` across threads and `R_BLK ∈ 1..=32`).
- **Regime-1 (`Δ_des[:, C] = U_raw V_{raw,C}ᵀ`, `1 <= r <= 32`):** When targeting a matrix behind
  post-norms / layer gains / shortconv (e.g., Gemma 4, Inkling 2), project `d_raw` via session MGS
  (`project_candidate`) and apply the target pullback (`effective_dir_f64`) exactly once to obtain
  `u_eff` before forming `U_raw = u_eff` and `V_{raw,C} = -α (u_effᵀ W[:, C])ᵀ`. Solve
  `C₀ Y_C = V_{raw,C}`; emit factors `(U = U_raw, V = λ₂ Y_C)`.
- **Regime-2 Woodbury (`W' K₁ ≈ V_*`, `1 <= r <= 32`, pre-down & pre-`down_exps_scale`, never
  `effective_dir_f64`):** Residual `R[m, a] = V_*[m, a] - Σ_{j=0..d_ff-1} f64::from(W[m, j]) * K₁[j, a]`;
  solve `C₀ Y_C = K_{1,C}`; form `S[a, b] = δ_{ab} + Σ_{p=0..|C|-1} K_{1,C}[p, a] * Y_C[p, b]`
  (ascending `p`); factor `S`; solve `S M = I_r`; emit `(U = R M, V = Y_C)`. Matches a
  same-schedule scalar IEEE-754 `f64` Woodbury reference on `C` to `0-ULP` (bit-identical `U` and
  `V`) on identical inputs, and matches the separate direct normal equation `ΔW_{:,C} (C₀_{C,C} +
  K_{1,C} K_{1,C}ᵀ) = R K_{1,C}ᵀ` within `<= 1e-12` in `f64` (the two schedules are algebraically
  equal but not generally bit-identical in IEEE-754 `f64`). `ΔW K₀ = 0` is NOT a `0-ULP` contract;
  T0 acceptance guards remain the accept test.
- The associative drivers append Regime-2 `K₁` vectors after applying the edit inside a
  snapshot, then evaluate the guards. Acceptance commits the keys with the edit. Rollback
  unwinds both in LIFO order. The vectors are finite with `norm > 0`, capped at 4096 per
  target, and serialized as 16-character lowercase `f64::to_bits` hex in `committed_keys`.

### 12.3 `EditOp::AddLowRank` / `AddExpertLowRank`, `edits.json` v3 & Coalesced Write-Back

- `EditOp::AddLowRank` (2-D dense) and `EditOp::AddExpertLowRank` (3-D MoE) store `cols: Option<Vec<u32>>`,
  `rank ∈ 1..=32`, and exact `f64` factor bits (`u_f64_bits_hex`, `v_f64_bits_hex`).
- Host write-back accumulates `ΔW[m, p] = Σ_{a=0..r-1} U[m, a] * V[p, a]` in ascending rank
  order in `f64`, adds the widened original weight in `f64`, casts the sum to `f32`, and passes
  it once to `Dtype::store`. The `f32` cast can round before the destination store for `F16`
  and `BF16`. A non-finite delta, sum, cast, or reloaded stored value aborts before weight mutation.
- Default `cols: Some(C)` uses per-column `saved_cols` snapshots (`O(rows * |C|)` RAM) and
  `write_columns_inplace`, leaving `j ∉ C` `0-ULP` bit-identical. Opt-in `cols: None` snapshots via
  `RawSliceBits` (capped at `8 GiB` uncommitted across open frames) and writes via chunked 1-D
  `write_slice_inplace_checked` (`MAX_CONTIGUOUS_STAGE_BYTES = 16 MiB`, `copy_into_b{16,32}`).
  If a copy fails after submission, immediate restoration includes the submitted chunk. If
  restoration fails, an existing snapshot retains the undo slice for outer rollback. The
  associative edit and unlearn drivers propagate rollback errors alongside the original error.
- `edits.json` emits `schema_version: 3` iff any `AddLowRank`, `AddExpertLowRank`, or `DampPleRows`
  op is present (else `schema_version: 2`). Replay accepts `2 | 3` (`0-ULP` vs live write-back) and
  refuses low-rank / PLE ops in `schema_version: 2`. `DampPleRows` stores `table_id` (`u16`),
  `rows` (`u64[]`), `scale_f32_bits` (`u32`), and `ple_shard_sha256` (string).

### 12.4 Path 1 Addendum — `unlearn`, `probe-depth`, `implant` & Copy-on-Read `PLE` Overlay

- **Span-only specificity (`wsp unlearn`):** Always enabled. The parser rejects explicit disabling.
  Probes run the full forget-side `neg_tokens()` and retain-side `pos_tokens()` sequences
  (cacheless `ExecMode::Exact`, `b = 1`) and sum stored `dt` router weights strictly over
  `neg_span` (forget) and `pos_span` (retain) in ascending token then slot `0..K` order (`acc += f64::from(w)`,
  missed experts stay `+0.0`, `mean = acc * (1.0 / N)` once). `ε = 0x1p-20`; `ratio = mean_f / (mean_r + ε)`;
  selects iff `ratio > 1.0 && ratio.is_finite()`, sorted `total_cmp` desc then `expert_id` asc.
  Default depth window is `start = floor(2L / 5)`, `end = ceil(3L / 4)`.
- **Unlearn provenance and output.** The cache must match the base identity and the expected
  corpus digest from `--cov-corpus-sha256`, tokenized `--retain-corpus`, or both when supplied.
  The text path uses the effective token prefix and the configured context and token cap.
  The report destination is preflighted and checked again by the atomic writer against
  the span inputs, covariance cache, optional retain text, and optional state path.
- **Mid-layer logit-lens / `IGD` (`wsp probe-depth`):** Single-stream gathers span predecessor rows
  from cacheless `hidden_states_at_exact` taps for the negative sequence.
  `for_each_exact_logits_chunk` normalizes and projects at most 128 rows per chunk. It scores
  next-token `log_softmax_t0` in natural-log units and refuses negative spans starting at `0`.
  `IGD = mean_mid - mean_final` in T0 `f64` (published with `igd_f64_bits_hex`). The flag
  is set for finite `IGD >= --igd-warn`. Qwen4 uses cacheless Exact probes with the head hyper-connection readout.
  Last layer matches cacheless `Exact` `forward` `0-ULP`. Default mid window: `L / 2 .. (7 * L + 9) / 10`.
- **Closed-form associative writes (`wsp implant`):** Splits target residual perturbation `δ[j] =
  f64::from(h_target[j]) - f64::from(h_ffn[j])` across active routed experts by frozen router gates
  in T0 `f64` (`s = Σ f64::from(g_e)`, refusing negative or non-finite gates and nonpositive or
  non-finite mass, `δ_e = δ * (g_e / s)`). Only positive shares produce a write, using each
  expert’s original routing slot to select its activation. The shared expert receives no write. It
  solves Regime-2 Woodbury (`1 <= r <= 32`) sharing `--session-state` and `.cov` with `wsp unlearn`,
  and gates via T0 KL / NLL drift / router drift with LIFO rollback.
- **Copy-on-Read `PLE` overlay (`EditOp::DampPleRows`):** Never writes `--ple` shards on disk.
  The Qwen4 row selector hashes forget-side negative-span positions with `PleAddressResolver`
  (`b = 1`, heads `n = 2` and `n = 3` when `ngram_size >= 3`). It excludes rows hit anywhere
  in the retain span records’ positive token sequences for those heads. `--retain-corpus` text
  verifies covariance provenance. The CLI loader accepts dense float Qwen4 with
  `--ple` and `--offload`. The overlay uses a bounded host
  `BTreeMap<(u16, u64), f32>` (`<= 65,536` rows). For an offloaded table, apply and LIFO
  rollback hold the `PleStepTicket` mutex and invalidate affected entries in `ShardedRowCache`.
  `--ple-damp 0.0` zeroes all PLE dtypes (including `Q8_0` and `F8_E4M3`) to canonical `+0.0`;
  fractional `(0.0, 1.0)` is dense float (`BF16`/`F16`/`F32`) only (single `R_dt` scale, refusing
  quantised PLE); `1.0` is a no-op. `session.json` records optional `ple_identity`.

  For offloaded rows, a submitted step retains the submitted damping factors and saves cache hits
  before overlay changes invalidate them. Finishing the step uses those values. It skips
  inserting the step’s fetched rows if the overlay version changed since submission.

### 12.5 Post-Edit Quantisation Verification: Float GGUF References & Activation-Weighted Pooled SNR (`wsp::verify_quant`)

- **Linear readout refusal:** Before building column work items, `verify-quant` returns
  `Error::Unsupported` for any target with `target_kind == "linear_attn_out"`, a
  `gguf_tensor_name` containing `.ssm_out`, or a `safetensors_tensor_name` ending in
  `.linear_attn.out_proj.weight`. This applies with or without `--imatrix` and with float or
  quantised GGUF tensors. Report column indices for this readout use HF order, while GGUF and
  [its imatrix](FP_CONTRACT_IMATRIX.md#4-gguf-tensor-naming--qwen35-value-head-tiling) use disk order
  with tiling when `Hk < Hv`.
- **Float GGUF reference columns (`read_float_gguf_column_streaming`):** `--base-float-gguf` and
  `--edited-float-gguf` accept only float GGUF reference tensors (`GgmlType::{F32, F16, BF16}`,
  verified via `info.ty.dtype().is_some()`), refusing quantised reference tensors fail-closed with
  `Error::Unsupported`. Each touched scalar element is streamed directly and widened to `f64` via
  `f64::from(dt.load(raw))`. The same scalar read applies to float tensors in the base and edited
  exports. Quantised export tensors use one block per row at byte offset
  `data_base + expert * nb[2] + row * nb[1] + blk_idx * nb[0]`, followed by
  `reference::gguf::repack` and `dequant_f32`. Both single-file and split GGUF inputs are
  supported for all four GGUF inputs: the scalar and block readers resolve each tensor's owning
  shard file and absolute byte offset (`shard_data_start + info.offset`) via
  `Gguf::tensor_file_offset`. Overflow in the sum returns `Error::Format`.
- **T0 `f64` activation-weighted pooled Edit-Delta SNR (`act_edit_snr_db`, `--imatrix` / `--min-act-snr-db`):**
  All arithmetic uses plain IEEE-754 `f64` (`+ - * /`, owned `reference::rope::ln_f64`, zero FMA)
  and **never** reuses `Imatrix::quant_weights()`'s `f32` `1.0` zero-count sentinel:
  1. Per-column weight `h` for edited `(gguf_name, expert = m, col = j)` with tensor input width `K`:
     - `Imatrix::from_gguf` rejects any non-finite raw F32 count with `Error::Format` before
       conversion. For a selected matrix, the decoded integer count must be positive.
       [GGUF count conversion](FP_CONTRACT_IMATRIX.md#4-gguf-tensor-naming--qwen35-value-head-tiling).
       Compute
       `h = f64::from(in_sum2[m * K + j]) / (counts[m] as f64)`.
     - The legacy `.dat` integer `ncall` must be positive. Compute
       `h = f64::from(stored[m * K + j]) / (ncall as f64)`.
     - `K` is the first dimension of the base export tensor. The GGUF imatrix width must equal
       `K`. The legacy value count must be divisible by `K` and contain the requested element.
       Missing entries, invalid widths or indices, decoded `count <= 0` / `ncall <= 0`, and negative
       or non-finite selected weights return `Error::InvalidArgument`.
  2. Process one work item per listed column, skipping `.scale` targets. The stable sort uses
     `(gguf_name, expert.unwrap_or(0), col)` and preserves report order for ties. For each column,
     in ascending row order, compute `dw = w_new - w_base`, `dq = q_new - q_base`, and
     `de = dq - dw`. Build `sig` and `err` by adding `dw * dw` and `de * de` respectively.
     - If `h == 0.0`, add `+0.0` to `num` and `den`. The column still counts in the unweighted report.
     - For `h > 0.0`, require finite signal and error powers, then execute
       `weight_sum += h`, `num += h * sig`, then `den += h * err`.
  3. Refuse `weight_sum == 0.0` (every selected column has `h == 0.0`).
  4. Require finite pooled `num` and `den` before applying the denominator floor.
     Set `denom = den` if `den > 1e-30` and `denom = 1e-30` otherwise (returning `NaN` if `err_sq`
     is `NaN` in `power_ratio_to_db_t0`).
     Compute `act_edit_snr_db = 10.0 * (ln_f64(num / denom) / LN_10)`.
     A non-finite result returns `Error::InvalidArgument`.
  5. **Gate and JSON.** Passing the unweighted gate requires `median_snr_delta_db >= 15.0 &&
     p05_snr_delta_db >= 10.0 && median_delta_cosine >= 0.97`, with
     `outlier_flagged = !(p05_snr_delta_db >= 10.0)` so `< 10.0` or unordered (`NaN`) `p05` values
     are flagged and fail the gate. The `p05` percentile uses linear interpolation in `total_cmp`
     order, returning exact ranks (`lo == hi` or `frac == 0.0`) directly and handling infinite
     endpoints (`(-Inf, -Inf) -> -Inf`, `(-Inf, finite) -> -Inf`, `(+Inf, +Inf) -> +Inf`,
     `(finite, +Inf) -> +Inf`, `(-Inf, +Inf) -> NaN`) before finite interpolation
     `a + frac * (b - a)`. Outside an exact rank, a NaN endpoint yields NaN. The JSON
     summary serializes non-finite statistics as `null`. With `--imatrix`, `passed` also requires
     `act_edit_snr_db >= min_act_snr_db`. The threshold defaults to `18.0` dB and equality passes
     this check. Without `--imatrix`, the activation-weighted fields are `null` and only the
     unweighted gate applies.

### 12.6 T0 `MXFP8` / `FP8` / `BF16` Frozen-Scale Subspace Error Feedback & `edit.safetensors` Interchange (`reference::mxfp8`, `wsp::edit_bundle`)

- **Exact OCP `FP8 E4M3FN` & `UE8M0` primitives (`crates/reference/src/mxfp8.rs`, T0 `f64`/`f32`, zero `libm`, zero `unsafe`):**
  - `decode_e4m3fn(byte: u8) -> f32` widens OCP `E4M3FN` (bias `7`, no infinities; `0x7f`/`0xff` -> canonical `f32` NaN `0x7fc0_0000`, max finite magnitude `448.0` at `0x7e`/`0xfe`, subnormals `(-1)^s * m * 2^-9` for `m in 1..=7`, signed zeros `0x00`/`0x80`).
  - `encode_e4m3fn_rne(val: f32)` performs bit-level IEEE-754 round-to-nearest-ties-to-even (RNE) onto the finite `E4M3FN` lattice, rejecting `NaN`, `±Inf`, and finite magnitudes `> 448.0` with `Err` and never emitting `0x7f` or `0xff`. `encode_e4m3fn_rne_saturating(val: f32)` rejects `NaN`/`±Inf` and saturates finite `|val| > 448.0` to `±448.0` (`0x7e`/`0xfe`).
  - `decode_ue8m0(exp_byte: u8) -> Result<f32, &'static str>` rejects `0xff` with `Err("UE8M0 NaN scale 0xff")`, maps `e == 0` to the exact IEEE `f32` subnormal `f32::from_bits(0x0040_0000)` (`2^-127`), and maps `e in 1..=254` to `f32::from_bits((e as u32) << 23)` (`2^(e - 127)`).
  - `decode_mxfp8_block32` decodes 32-element blocks in `f64` (`f64::from(decode_e4m3fn(w)) * f64::from(decode_ue8m0(e))`) before narrowing to `f32`, rejecting `0xff` scales and `0x7f`/`0xff` weight bytes fail-closed.
- **T0 factor preparation.** For `ΔW = P Q^T` with finite factors `P: [m, r]`,
  `Q: [n, r]` and `1 <= r <= 32`, two-pass modified Gram–Schmidt visits earlier
  columns in ascending order on each pass. It adds each pass's dot product to the same
  `R[j, k]`, subtracts that projection, then refuses a non-finite residual norm or one
  at most `1e-12`. It normalizes the residual and folds `R^T` into `P_orth = P R^T` using
  ascending rank order. Arithmetic uses separate `f64` operations and `reference::ops::sqrt_f64`.
- **MXFP8 feedback.** `n` must be divisible by 32. The shard path requires a scale of shape
  `[m, n / 32]` with dtype `F8_E8M0` or `U8`. Each row starts from its `P_orth` row.
  In each round, each block restarts from its original exponent and increments it while
  the target magnitude exceeds `448 * scale`, the bump budget permits it, and the exponent
  is below 254. If the target still exceeds the range at exponent 254, the operation fails.
  Each target is multiplied by the inverse scale in `f64`, narrowed to `f32` and passed to
  `encode_e4m3fn_rne_saturating`. With `w_hat` decoded at the candidate scale, each
  effective coefficient is `eff_p[a] = sum_j ((w_hat[j] - w_orig[j]) * q_orth[j, a])`.
  Between rounds the update is `p_cur[a] += p_orth[i, a] - eff_p[a]`. Only the final
  round's bytes and exponents are written for that row. The default is four rounds
  (allowed range `1..=16`) and one exponent step.
- **FP8 with F32/BF16 block scales.** The sidecar must have finite positive scales.
  A configured `weight_block_size = [bm, bn]` must contain positive integers and yield
  grid shape `[ceil(m / bm), ceil(n / bn)]`. The loader checks `quantization_config` or
  `quantization` in `text_config` first, then at the root of `config.json`. Without a
  block size it accepts only per-row `[m, 1]` (also `[m]`), per-column `[1, n]`,
  per-tensor `[1, 1]` or per-element `[m, n]` scales.
  The pre-pass uses the initial `P_orth` target and snapshots the original scales for
  every base-weight decode. With a nonzero bump budget the candidate is
  `min(max_abs_target / 448, original_scale * 2^max_scale_bump)` (the cap is infinite
  for a budget of 63 or more). The candidate is rounded to its stored scale dtype and
  advanced by one representable step if it rounded below the candidate. Non-finite
  candidates are refused. The selected tile scales stay fixed for feedback, including
  when zero-edit rows in bumped tiles are re-encoded. `blocks_bumped` compares the
  final stored scales with the originals.
- **Native float spines.** Offline `BF16` uses `patch_bf16_in_place(..., 1)` and runs
  MGS for validation and audit even in that mode. The actual one-round update uses
  the original factors, a separate `f64` product and sum in ascending rank order,
  then `(f64::from(w_old) + delta) as f32` followed by a BF16 store. Offline
  `F16` / `F32` use the same weight-write schedule with their own `Dtype::store` and
  refuse non-finite input, update or reload. Only the standalone BF16 reference API
  uses BF16 feedback for `rounds >= 2`.

#### Feedback report metrics

- Let `D = W_hat - W_orig`, `E = D Q_orth`, and `P* = P_orth`. For feedback formats
  and BF16, the gain range spans `dot(E[:, a], P*[:, a]) / sum_i P*[i, a]^2` over
  modes with a positive denominator. `gain_ratio` sums the numerators and denominators
  across modes before dividing. `subspace_rel_err = ||E - P*||_F / ||P*||_F`.
  An all-zero target reports unit gains and zero relative subspace error.
- `orth_rms_delta` is the square root of
  `sum_i max(||D[i, :]||² - ||E[i, :]||², 0) / (m * n)`, in weight units.
  `orth_noise_rel_rms` divides it by RMS of the original weights, or returns zero
  for zero original RMS. Native F16 and F32 instead report one full-matrix gain,
  the relative full-delta error, and the RMS of the full-delta error in those fields.
- The v1 `wsp_patch_report.json` serializes `blocks_bumped` as `raised_blocks`.
  The v1 `patch_manifest.json` identifies the format as
  `rustymetal.wsp.dirty_shard_overlay/1` and lists dirty and untouched shards.

#### Bundle parsing and application

- Bundles carry paired finite, non-empty 2-D `layer<N>.<module>.{P,Q}` tensors in
  `F32` or `BF16`, with a shared rank in `1..=32`. The reader accepts
  `__metadata__.factor_layout = "dim_by_r"` or `"r_by_dim"`; without a hint, exactly
  one candidate rank axis must match. The writer emits `"dim_by_r"` and refuses
  contradictory layout metadata.
- The bundle parser enforces the safe-target allowlist. It accepts attention output,
  dense and shared-expert down projections, and post-gate SSM / KDA / GDN readouts.
  `shortconv.out_proj` and `mamba.out_proj` resolve through the SSM output selector.
  Recurrent decay and convolution gates, MLA/DSA compression bottlenecks, mHC
  Sinkhorn biases, and unlisted targets are refused. For loaded models, bundle
  readout modules `SsmOut` and `KdaOut` resolve to `LinearAttnOut` and use the
  same target validation as other `EditOp::AddLowRank` calls.
- `WeightEditSession::apply_edit_bundle` uses the standard, Inkling 2, DeepSeek2,
  or GLM-5/KimiLinear trunk layer count and opens a nested snapshot. It skips
  out-of-range bundle entries when MTP is excluded and refuses them when MTP
  is included. On an error it rolls back that frame; if rollback
  fails, it returns `Error::Internal`, marks the model mutated, clears the digest and
  advances `wsp_edit_epoch`. A successful apply inside an outer snapshot can still
  be rolled back through the normal session rules in §8.4.

#### HF bundle directory publication

- The HF patcher refuses output that aliases the source directory, contains a resolved
  source shard or auxiliary file, or is an existing symlink, non-directory, or non-empty
  directory. It creates missing output parents before staging. It reads target bytes
  without mmap, including raw one-byte `F8_E8M0`, and patches shards in a sibling stage
  opened with `O_NOFOLLOW`. CoW copy fallback covers `EPERM`, `EACCES`, `EXDEV`,
  `EINVAL`, `ENOTSUP` and `ENOSYS`. `--copy-shards` forces streaming copies.
- The stage contains modified shards, untouched shards and auxiliary files in full
  mode, and CLI sidecars (`wsp_patch_report.json` and the optional `patch_manifest.json`).
  Dirty-only mode omits untouched shards and auxiliary files. HF patching still
  processes zero-gain entries.
- The patcher syncs every staged file and calls `sync_all` directly on the held
  staging-directory descriptor. Any stage sync error aborts before publication.
  The patcher rechecks the staging directory's device and inode and the destination's
  eligibility before one directory `rename` publishes the complete output.
- Before the rename, the cleanup guard attempts to remove the stage on error.
  Cleanup is best effort. When a staging path type or identity mismatch is detected
  by the creation or publication checks, the guard disarms to avoid removing a
  replacement path.
- After the rename the patcher syncs the parent directory. `EPERM`, `EACCES`,
  `EINVAL`, `ENOTSUP` and the corresponding permission denied, invalid input or
  unsupported error kinds produce a warning and leave the published output in place.
  Other parent sync failures return an I/O error and attempt rollback after publication.
  Rollback opens the parent without following a final symlink and checks the
  published directory's device and inode. It captures the entry with an exclusive
  rename into a private sibling directory and checks the captured identity again.
  If the identity matches, it unlinks the staged filenames through the captured
  directory descriptor and attempts to remove the empty directory. If the capture
  has a different identity, rollback attempts an exclusive restore. If the restore
  fails, it reports the path where the captured entry was preserved. The original
  sync error includes any rollback refusal or failure.
  [Publication rollback](../crates/rustymetal/src/wsp/edit_bundle_staging.rs)

[WSP CLI](CLI_WSP.md#rustymetal-wsp-apply-edits)

#### Portable adapter export

- PEFT, GGUF LoRA, and edit-safetensors serialize factors by narrowing F64 to F32
  and checking both values for finiteness. BF16 output then rounds the F32 value
  to nearest, ties to even with `f32_to_bf16`, widens the result with `bf16_to_f32`,
  and rejects a non-finite result with `Error::InvalidArgument` naming the factor.
  A finite F32 value can overflow at the BF16 rounding step.
- `export_edits_to_adapter` uses checkpoint metadata and reads selected base columns
  and pullback tensors with no GPU initialization. It guards the destination against
  aliasing the base or edit input and against being inside an HF base directory.
  For session JSON it parses the saved ops and `collinearity_floor`; session identity
  validation belongs to session load and overlay replay.
- JSON `LinearAttnOut` ops resolve to `EditModule::SsmOut`. With a GGUF base, these ops return
  `Error::Unsupported` before layer filtering or gain scaling for every portable output format.
  Precomputed `edit.safetensors` inputs take the factor export path, where the JSON-op guard
  does not run and the writer does not re-tile `ssm_out` factors.
- Full-coverage positive non-unit `ScaleColumns` or `ScaleAttentionHead` is refused
  for Gemma 4 post-normed targets and Inkling 2 block-boundary attention output.
  The Inkling 2 check requires a valid residual block size. Head scaling resolves
  per-layer head dimensions and checks the affected column range.
- `ProjectColumns` refuses loop-marked checkpoints before architecture-specific
  pullback. For HF, either config level may have `model_type = "glm_loop"` or
  `"glm_loop_text"` or integer `loop_cycles > 1`. Any tensor name containing
  `loop_region_gate` also triggers this guard. GGUF checks the same architecture
  tags and tensor substring, plus `<arch>.loop_cycles` and `glm_loop.loop_cycles`.
  Loop detection is independent of the architecture classification used for scale
  checks and leaves precomputed low-rank interchange available.
- `ProjectColumns` refuses `glm5`, `glm4`, `glm4_moe`, `glm4_moe_lite`, `glm_moe_dsa`,
  `glm5next`, and `glm5-next` checkpoints when the maximum recognized stream count
  exceeds `1`. GGUF prefixes `hc_mult`, `num_streams`, `hyper_connection_mult`, and
  `mhc.stream_count` with `<arch>.`. HF reads those four keys plus `mhc_stream_count`
  across both `text_config` and the top level. Only nonnegative integer values
  representable as `u64` contribute to the maximum. With no valid count,
  `glm5next` and `glm5-next` default to four streams and the other listed tags
  default to one. `glm5next`, `glm5-next`, `glm_moe_dsa`, and
  `glm4_moe_lite` retain unverified pullback classification when the metadata guard clears.
- The multistream tensor guard also runs independently of the architecture tag.
  Any matching tensor in the checkpoint triggers the guard, including one outside
  the edited layer. It checks `blk.<layer>.<tensor>` in GGUF and the selected decoder's
  `layers.<layer>.<tensor>` in HF, even if `config.json` cannot be parsed. The layer
  component must parse as `usize`. Exact suffixes are `attn_mhc_proj.weight`,
  `ffn_mhc_proj.weight`, the `attn_mhc_*` and `ffn_mhc_*` biases (`pre`, `post`, `res`),
  `mhc.b_res`, and `mhc.h_res`.
- If the multistream guard refuses an active projection, export returns
  `Error::Unsupported` before any PEFT, GGUF LoRA, or `edit-safetensors` writer runs,
  even when another edit has already produced factors in memory. Precomputed
  `AddLowRank` factors remain exportable.
- Gemma 4 pullback uses post-norm gains and the applicable layer output scale.
  Inkling 2 supports attention output pullback with the per-channel `1 + tap_last`
  short-conv gain. For other architectures export refuses recognized FFN post-norm,
  scale and short-conv markers. It also refuses attention post-norm markers on
  unverified architectures.
- General replay uses `RawColumnBits` and target-dtype rounding after each operation
  on columns touched by `ScaleColumns`, `ScaleAttentionHead` or `ProjectColumns`,
  folding in additive ops that touch those columns. For `AddLowRank`, typed replay
  elides columns whose `Q` row is all zero, whereas live session replay visits
  explicit zero-factor columns and its `+0.0` accumulation/store can flip `-0.0`
  to `+0.0`. This path requires `F32` / `F16` / `BF16` base weights. An isolated
  non-norm-preserving projection with distinct columns uses a rank-one factorization
  with an ordered `f32` dot. Additive components outside typed replay are
  concatenated as a single low-rank sum, even when additive ops share those columns.
- The result is one float factor delta. Region gains scale that delta. Sub-ULP
  additive ties, cancellation in the final subtraction (for example
  `f32(2^-30 - 1.0) == -1.0`), all-zero `AddLowRank` `Q`-row elision / `-0.0` to
  `+0.0` sign differences, projection factorization and factor storage can all
  differ from ordered weight replay. Use session replay for per-op rounding and
  raw-bit semantics.
- PEFT emits `lora_alpha = r` by default and rank/alpha patterns for heterogeneous
  ranks. GGUF LoRA sets `adapter.lora.alpha` to the maximum rank and multiplies each
  `lora_b` by `r_i / max_r` in `f64` before storage. The `edit-safetensors` writer
  requires the combined rank to fit its bundle rank limit. All three formats accept
  `F32` or `BF16` storage.

## 13. Streamed Exact prelude cache

`wsp cache-prelude` runs the embedding and the first `slot` physical layers, keeping
batch rows separate in the `[B, S, D]` residual. At the cache boundary it retains
existing BF16 bits or casts the residual once using the
[T2 conversion rules](FP_CONTRACT.md#conversions). The dense path uses Exact matmul
and attention, applies attention temperature to Q after RoPE, and passes the configured
uniform sliding window into the causal mask. The GLM-5.4 path runs only pre-loop layers
with `hc_mult == 1`. The separate `run_model_prelude_exact` Rust API can return both
the collapsed residual and the BF16 residual streams of a loaded GLM model at an
Exact logical slot boundary. [Dense executor](../crates/rustymetal/src/wsp/prelude_exec.rs) ·
[GLM-5.4 prelude contract](FP_CONTRACT_GLM5.md#streamed-wsp-prelude)

`ShardCatalog` reads headers and tensor bytes through dedicated regular-file handles
without mapping them. It checks each tensor end against shard length and rejects
duplicate names. If Darwin `F_NOCACHE` is unavailable, the catalog prints one warning to stderr,
`warning: wsp: F_NOCACHE unavailable for <path> (<reason>); continuing with OS page cache`,
and uses ordinary positioned reads. `StreamRing` uses two unpooled slots with tensor
starts aligned to 64 bytes. It checks the slot size against the buffer limit and runs
memory preflight before allocating the ring. `--skip-preflight` overrides a memory
refusal while slot bounds still apply. The worker reads layers in submission order.
Submission rejects out-of-range shard indices, destination spans outside the slot, and
overflowing file spans. The executor evaluates each layer and releases its views before
recycling storage. Recycling requires unique ownership. [Ring implementation](../crates/rustymetal/src/wsp/stream_ring.rs)

### Safetensors schema and validation

| Tensor | Dtype | Shape |
|---|---|---|
| `x0` | BF16 | `[B, S, D]` |
| `token_ids` | U32 | `[B, S]` |
| `seq_lens` | U32 | `[B]` |
| `x0_streams` | BF16 | `[B, S, hc_mult, D]`, required for `hc_mult > 1` |

`B` is the number of prompts retained up to the requested batch limit, `S` is the
requested row length, and `D` is the model hidden size. `seq_lens` records the
truncated token counts before right-padding. Padding uses the configured
`pad_token_id`, or `eos_token_id` when that key is absent, and defaults to 0 if
the selected value is unusable. Both streaming executors write a single residual stream.

The writer sets `rustymetal.format = "wsp-prelude-v1"` and `exec_mode = "exact"`.
Metadata includes the header-only `w0_sha256`, the SHA-256 digests of the original
prompts file and `tokenizer.json`, and `model_arch`, `slot`, `num_layers`,
`hidden_size`, `batch_size`, `seq_len`, `loop_swa_window`, and `hc_mult`.

For GLM Loop configs (`model_type` of `glm_loop` or `glm_loop_text` on `text_config` or
the root config, or root `architectures[0]` of `GlmLoopForConditionalGeneration` or
`GlmLoopForCausalLM`), the header-only model spec takes `model_arch` from the first
non-empty `model_type` on `text_config` or the root config, defaulting to `"glm_loop"`,
and takes `loop_swa_window` from the first valid integer `loop_swa_window` or
`sliding_window` on the selected config, defaulting to `128` to match GLM execution
dispatch. For other configs it preserves the existing lookup: `model_type` from
the selected config if the key is present, then the root if the key is absent
(defaulting to `"llama"` for an absent, empty, or non-string result). It takes
`loop_swa_window` if present, otherwise `sliding_window`, on the selected config
(defaulting to `0` for an absent or invalid result). The selected config is
non-null `text_config` when available and the root otherwise.
[Header-only model spec](../crates/rustymetal/src/wsp/prelude.rs) ·
[GLM executor](../crates/rustymetal/src/wsp/prelude_glm5.rs)

The writer publishes through the atomic file helper. `load_prelude` reads the header
and tensor payloads through the same open file. It checks metadata and geometry
before reading tensor payloads, including the model digest, architecture,
layer count, hidden size, loop window, stream count, slot range, and tensor shapes
and dtypes. After reading `seq_lens` it rejects values greater than `S`. Prompt and
tokenizer digests are syntax-checked provenance fields. The loader's expected model
spec compares the weight identity and model geometry. [Bundle implementation](../crates/rustymetal/src/wsp/prelude.rs)

## 14. Streaming contrastive discovery (`wsp discover`)

- **Schedule and Exact taps.** `rustymetal wsp discover` (`wsp/discover.rs`) streams
  one batched contrastive forward pass over `glm_loop` / `glm_loop_text` checkpoints
  through the zero-`mmap` `F_NOCACHE` `StreamRing` strictly under `ExecMode::Exact`
  (`MatmulImpl::Exact`, `0-ULP` GPU == CPU). Harmful and benign cohorts run separately
  across `Prelude (0..loop_start)`, `Loop (loop_cycles × loop_start..loop_end)` with
  ephemeral Pass-1 KV/Top-K snapshots, Pass-2 Two-Bank Sparse MLA SWA, and
  `apply_loop_region_gate` honoring `config.json`'s `loop_gate_norm_cast_bf16`
  (default `true`), `Coda (loop_end..num_layers)`, and optional `MTP`
  (`layers.{num_layers}`, region `"mtp78"`). MoE feed-forward blocks execute in
  row-independent chunks capped at `moe_chunk_tokens` (default `8192`),
  capturing `self_attn.o_proj` inputs (`o_flat`) and `mlp.shared_experts.down_proj`
  pre-down SwiGLU inputs (`Array::try_swiglu(g, u)`) without altering residual outputs
  (`0-ULP`).
- **MTP mask semantics.** For `mtp78` teacher-forcing alignment, each row's valid
  next-token count is `mtp_len = seq_len.saturating_sub(1).min(S - 1)` (never clamped
  up to `1`). Rows with `mtp_len == 0` are skipped in both cohorts; when `S == 1` or
  either cohort has zero valid MTP pairs, `mtp78` emits exact `0.0_f32` `P` and `Q`
  factors without fabricating padded pairs.
- **Exact feature-strip TSQR protocol, sampling domain, and cutoffs.** Contrastive
  cohorts require `batch_size in 1..=64` (`MAX_CONTRASTIVE_SAMPLES = 64`), enforced
  fail-closed pre-forward (`Error::InvalidArgument`). Every valid prompt receives the
  same uniform sub-chunk cap `splits_per_prompt <= 64 / valid_prompts`
  (`valid_prompts * splits_per_prompt <= 64`). With `r_clamped = rank.clamp(1, 64)`,
  the common split count is `min(ceil(r_clamped / valid_prompts), floor(64 / valid_prompts))`
  for a nonempty cohort. For a prompt of length `L`, set `k = min(L, splits_per_prompt)`.
  Span `j` is `[floor(j * L / k), floor((j + 1) * L / k))`. The span selection within
  a retained cohort is independent of row order. The sums and TSQR follow the actual
  row and column order. Identical retained cohorts with no carry cancel to an exact
  zero edit even if one cohort is reordered, as checked by the same-order,
  reversed and permuted cohort fixtures.
  [Span construction and accumulation](../crates/rustymetal/src/wsp/discover_strips.rs).
  Host statistics use plain IEEE-754 `f64` `+ - * /` and
  `reference::ops::sqrt_f64` (zero platform libm, zero FMA) over feature strips of width
  `C <= 256` (`STRIP_WIDTH`), reading each token's contiguous `[1, 1, w]` slice directly
  via `Array::read_f32_with_scratch` into reused `w * 4` (`f32`) + `w * 2` (`u16`) host
  scratch (`<= 1.5 KiB` total, zero `try_astype` / strided backing-span copy; non-row-major
  or `U32` activations fail closed with `Error::Format`). Across all `n = n_h + n_b + n_c`
  columns (`n_h, n_b <= 64`
  formed from the span means minus the global benign token mean `mu_b` in host
  `f64`, plus optional Pass-1 carry columns `n_c`), Phase 1 streams feature strips through T0 `f64` Householder QR (TSQR,
  Golub-Van Loan sign choice `alpha = -sign(x0) * norm`, `m = min(in_dim, n)`).
  For `in_dim > n` this yields triangular `R`. For `in_dim <= n`, use `R = X`
  directly with no triangularization. The reduction preserves the Gram matrix
  in exact arithmetic and uses no unsigned Gram cutoff or matrix inversion. Phase 2 forms symmetric
  `C_diff = R S R^T` (`m x m`) with signed diagonal weights `S`: `+w_cur / n_h` on
  harmful columns, `-w_cur / n_b` on benign columns, and `+w_carry` on Pass-1 carry
  columns (`(w_cur, w_carry) = (0.5, 0.5)` when both are present, `(0.0, 1.0)` for
  carry-only, `(1.0, 0.0)` for current-only). A single symmetric cyclic Jacobi pass
  (`JACOBI_TOL = 1e-14`, `<= 64` sweeps) retains all positive eigenmodes
  `lambda_k > 1e-12 * energy_ref` (`CONTRAST_ENERGY_TOL`) and
  `lambda_k > 1e-15 * lambda_0` (`ZERO_COL_TOL`), where
  `energy_ref = max(tr_h * w_cur / n_h, tr_b * w_cur / n_b) + tr_carry * w_carry`.
  If the largest eigenvalue of the signed reduced matrix `C_diff` is at or below
  `1e-12 * energy_ref`, Phase 2 retains no modes. With no retained modes, an
  intermediate visit produces empty carry and the final visit emits exact-zero
  `P` and `Q` factors, yielding no edit. For retained modes the solver forms
  `a_k = (1 / sqrt(lambda_k)) * S * R^T * e_k` (`X a_k = sqrt(lambda_k) Q e_k`).
  [Cancellation fixtures](../crates/rustymetal/src/wsp/discover_svd_tests.rs).
- **Banded `MatmulImpl::Exact` projection and T0 `f64` reconstruction.**
  Phase 3 materializes `F_pos = X A_pos` in `<= 4`-column micro-batches
  (`F_POS_MICRO_BATCH = 4`, rounded once to `F32` per micro-batch) and projects each
  micro-batch through output-row bands of `W` (`MAX_WEIGHT_BAND_BYTES = 256 KiB`,
  `band_rows = (256 KiB / (in_dim * 4)).clamp(1, out_dim)`, slicing `W[r0..r1, :]` and
  casting only that band to `F32` before `MatmulImpl::Exact` and reading
  output via `read_f32_with_scratch`, keeping full `K = in_dim` reduction `0-ULP`
  identical to unbanded `Exact` matmul on CPU and GPU). Each band reserves full
  simultaneous CPU evaluator staging `max(cast_stage, matmul_stage)` where
  `cast_stage = 3 * w_band_bytes` (when `dtype != F32`) and
  `matmul_stage = 2 * w_band_bytes + rhs_bytes + 2 * y_band_bytes`.
  The F32 weight band targets `<= 256 KiB` when a single row fits. Wider
  rows use one row per band. The staging charge uses the computed band size.
  `C_full` stores `(W F_pos)^T` as `[p, out_dim]` in `F32`. The solver forms
  `G_pos_W = C_full C_full^T` using host `f64` dot products in ascending output-row
  order, eigendecomposes `G_pos_W = Z diag(sigma^2) Z^T`, keeps up to `rank` modes with
  `sigma_k^2 > 1e-12 * sigma_0^2`, and forms `B_r = A_pos Z_r diag(sigma_r^{-1})`.
  Phase 4 reconstructs `V_r = X B_r` in T0 `f64` in one feature-strip pass,
  re-orthonormalizes `V_r` in-place via two-pass Modified Gram-Schmidt (dropping columns
  with residual norm `<= 1e-15 * orig_norm`), normalizes and sign-canonicalizes each
  column (largest-magnitude entry positive, tie-breaking on smallest index), and
  zero-pads trailing columns when rank-deficient. On Pass 1 (`!is_final_visit`),
  `p <= rank` carries `F_pos = X A_pos` directly with zero loss, while `p > rank` scales
  each orthonormal `v_c` by exact T0 `f64`
  `sqrt(v_c^T D_+ v_c) = sqrt(sum_k lambda_k (e_k^T (R b_c))^2)`. Non-finite
  activations, weights, carry values, or factors fail closed with `Error::Format`.
- **Accumulator RAM bound and `wsp-lowrank-edit-v1` rounding.** Before `StreamRing::open`,
  `preflight_discover_accum_budget` checks minimum `F32` loop-carry bytes across all
  looped targets plus exact worst-case simultaneous TSQR / banded-projection workspace
  (`gram_transient_peak_bytes`, using the exact uniform-split span bound over
  `1..=b.min(64)` and accounting for per-token `1.5 KiB` readback scratch, `mu_b` &
  strip `mu_dummy`, TSQR stack, Jacobi `2 * m^2 * 8 + m * 72` workspace,
  `s_weights`, `A_pos`/`E_pos`/`lam_pos`/`B_r`,
  `F_pos` micro-batch + CPU `Array` copy, computed banded
  weight CPU cast/matmul staging, `C_full`, `V_r`/`P`/`Q` + CPU `Array` copy, and
  column-by-column carry compaction scratch) against the hard `25 MiB` cap
  (`MAX_DISCOVER_ACCUM_BYTES`), refusing infeasible `(rank, width)` configurations with
  `Error::InvalidArgument`. Live carry and solver workspace must stay strictly below
  `25 MiB` (`MAX_DISCOVER_ACCUM_BYTES`). `AccumBudget` checks the bound before
  reservations, including column-by-column `CarrySketch::F64 -> F32` compaction.
  Active Pass-2 carry is consumed by value and released before factor build.
  Phase 2 reserves `n * 8` bytes for the signed-weight vector `s_weights` before
  allocation and releases the charge after the positive-mode solve, including on
  error. For `p` retained modes, it reserves `p * n * 8` bytes for `A_pos`. On a
  nonfinal visit it also reserves `p * m * 8` bytes for `E_pos` and `p * 8` bytes
  for `lam_pos` through carry reconstruction. The final visit omits both. The
  Phase 2 preflight includes `mu_b + R + s_weights + eigh(m) + max(C_diff, A_pos + E_pos + lam_pos)`,
  with matrix and vector terms measured in bytes at their maximum planned sizes.
  Retained output factors, including directly emitted zero-result factors, their
  writer-side clone, and the serialized bundle are outside the accumulator budget.
  Each entry of `Q` (`[in, r]`) is rounded from `V_r` to `F32` before computing
  `P = -W Q` (`[out, r]`) using the same banded `MatmulImpl::Exact` path. Zero
  values in the matmul result become `+0.0` in `P`. The atomic writer uses
  `<target>.P` and `<target>.Q` for the two row-major, little-endian tensors.
  Required metadata includes
  `rustymetal.format = "wsp-lowrank-edit-v1"`, `factor_layout = "dim_by_r"`,
  `exec_mode = "exact"`, lowercase 64-hex `w0_sha256`, `rank`, and JSON `targets`
  region map (`"loop" | "coda" | "mtp78"`). The writer emits targets ordered by
  numeric layer and module. It also records `model_arch`, `harmful_sha256`,
  `benign_sha256` and `tokenizer_sha256`. The loader checks the expected
  `w0_sha256` when supplied, requires exactly two finite rank-matched F32 tensors
  per target, and accepts those four provenance fields as optional.
  [Factor construction](../crates/rustymetal/src/wsp/discover_svd.rs) ·
  [Bundle writer and loader](../crates/rustymetal/src/wsp/discover_format.rs).

## 15. Streamed Exact loop tuning

- `wsp tune-loop` accepts GLM Loop HF Safetensors with two cycles, at most 28
  physical loop layers and at most one configured MTP block. A configured MTP
  block must be present. The `wsp-prelude-v1` slot must equal `loop_start` and its
  padded sequence width must fit `loop_swa_window`. The prelude and the
  `wsp-lowrank-edit-v1` bundle must match the checkpoint's W0 identity,
  architecture and tokenizer digest. Bundle targets must be attention output or
  shared-expert down projections with valid shapes and the physical layer's
  region (`loop`, `coda`, or `mtp78`). MTP targets require a prelude width of at
  least two. [Input validation](../crates/rustymetal/src/wsp/tune_loop_inputs.rs) ·
  [Evaluator](../crates/rustymetal/src/wsp/tune_loop.rs)
- The evaluator streams an unedited baseline, then one candidate per tuple of
  loop, coda and MTP gains. It sorts and deduplicates each finite F32 axis and
  canonicalizes signed zero. A candidate applies additive F32 factors with
  its region gain at the Exact attention output and shared-expert down projections.
  Each arm starts from the cached residual and owns its loop state. Pass-1 KV and
  Top-K entries are released after their corresponding Pass-2 layer. Trunk logits
  include `seq_lens[b]` rows per prompt. Teacher-forced MTP uses the following
  token's embedding and includes `seq_lens[b].saturating_sub(1)` rows.
  [Streamed forward pass](../crates/rustymetal/src/wsp/tune_loop_pass.rs)
- Target spines support native BF16, F16 and F32, or E4M3 with MXFP8 or F32/BF16
  block scales. The streamed forward path decodes the quantized attention output
  and shared-expert down weights to BF16 before overlay evaluation. It rejects
  reserved UE8M0 scale byte `0xff` and non-finite decoded values.
  [Spine decoding](../crates/rustymetal/src/wsp/tune_loop_quant.rs)
- The T0 KL guard averages `KL(P_base || Q_candidate)` in nats over the combined
  aligned trunk and MTP rows, with equal weight per row. The router guard compares
  mean sparse Jensen–Shannon divergence in nats on aligned valid routed rows,
  using Jaccard and TV limits of `0` and `1`. Both absent route sets yield zero
  divergence. The separate export audit patches scratch copies of the on-disk
  target and its scales. It scales each P entry by the gain in F64, accumulates
  the products with Q in rank order, and compares the resulting ideal edit to the
  stored edit column by column. The guard uses the minimum target p05 SNR in dB.
  A zero gain or an all-zero factor contributes positive infinity.
  [Forward guards](../crates/rustymetal/src/wsp/tune_loop_pass.rs) ·
  [Stored edit audit](../crates/rustymetal/src/wsp/tune_loop_quant.rs)
- A passing arm has finite mean KL at or below the KL ceiling, passes the router
  guard and meets the SNR floor. The winner maximizes the F64 sum of the F32
  gains, then prefers lower KL, lower router divergence, higher SNR, and the
  lexicographically smaller `(loop, coda, MTP)` tuple. Report schema v1 stores
  `exec_mode = "exact"`, W0 identity, thresholds, `peak_kv_banks`, candidates and
  the winner or `null`. A positive infinite candidate SNR is represented as
  `min_p05_snr_db: null` with `min_p05_snr_db_unbounded: true`.
  [Ranking and report](../crates/rustymetal/src/wsp/tune_loop.rs)
- Export stages the winner's patched shards and both reports together. It uses
  the retained shard and tokenizer descriptors and the captured config and
  optional index bytes. Descriptor stamps and source paths are rechecked after
  evaluation and before publication. The output follows the
  [HF bundle directory publication](#hf-bundle-directory-publication) rules.
  [Scored checkpoint](../crates/rustymetal/src/wsp/tune_loop_checkpoint.rs) ·
  [CLI](CLI_WSP.md#9-cli-rustymetal-wsp-tune-loop)

### Qwen4 dense GGUF probes

Qwen4 WSP probes use cacheless Exact attention and unfused hyper-connections.
The last post-block residual read through `head_hc` matches cacheless forward at
0 ULP. All Qwen4 probe taps are invariant under the surrounding Fast or Exact
mode. The attention tap computes the gate sigmoid in F32, casts to the attention
output dtype and multiplies before `o_proj`. The MLP tap exposes routed pre-down
activations before routing weights and exposes `shared_act` and `shared_gate`
separately. The shared locator widens both to F64 before multiplying.

The HC write computes sigmoid in F32, casts to the residual dtype, multiplies
by two, multiplies the block output by that coefficient and adds
the input residual. The VJP reverses the unfused graph through the head read
weights and per-stream grouped RMSNorm, then the HC write. The attention VJP
also reverses the intervening FFN and its HC read and write. The readout seed is
rounded to F32 then to the readout dtype before broadcasting over rows. Probe
arrays use Exact reference arithmetic and its existing rounding, FTZ, and
NaN rules. Locators widen tap and VJP elements to F64, reject nonfinite
directions and scores, and accumulate in token order before differencing the
span means. Protected directions are pulled back through the same
projection-specific graph before MGS. Regime-2 requires an explicit
`v_delta_f64_bits_hex` in pre-HC expert-output coordinates and uses those bits
directly. Raw pre-down activations remain the inputs to covariance accumulation.
PLE identifies the bound table header separately from W0 and streams above
8 GiB using the bounded 128 MiB cache.

The synthetic F32 directional-slope test compares centered differences at a
weight perturbation of `0.002` with the two VJP-based locators at absolute
`5e-4 + 0.01 * |score|` tolerance. The protected readout slope is below
`5e-4`, and its F64 inner product with the pulled-back protected direction is
below `1e-12`. The high-leverage synthetic Regime-2 write verifies each
coordinate of the realized expert-output delta within `3e-7`.
