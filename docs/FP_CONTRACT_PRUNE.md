# Floating-Point Contract: Structural Model Pruning (`rustymetal::prune`)

Companion area contract to [FP_CONTRACT.md](FP_CONTRACT.md) covering deterministic structural checkpoint pruning:
1. Multimodal tower stripping & wrapper normalization (`rustymetal prune strip-vision` and `rustymetal hf-to-gguf --text-only`).
2. Router-Weighted Expert Activation Pruning (`REAP`) calibration collection (`rustymetal prune reap-collect`) and raw-byte expert slicing (`rustymetal prune reap-slice`).
3. Dense MLP intermediate-width Delta-Ridge pruning (`rustymetal prune width-ridge` and `reference::cholesky` / `rustymetal::prune_ridge`).
4. Pre-output attention gate folding with Exact trial forwards and T0 gate statistics and KL (`rustymetal prune fold-gates`).

---

## 1. Tier Assignments

| Subcommand / Component | Tier | Contract |
|---|---|---|
| `prune strip-vision` (`prune::strip_vision`) | **Byte-exact (0 FP ops)** | Pure zero-copy raw-byte streaming over read-only `FileImage` views (`max_buffer = 0`, `peak_metal_alloc_bytes == 0`). Zero floating-point widening, narrowing, or arithmetic; every kept tensor's payload bytes (including `-0.0`, subnormals, and NaN payloads) are preserved bit-for-bit. |
| `prune reap-slice` (`prune::reap_slice`) | **Byte-exact (0 FP ops)** | Metadata-driven raw-byte container slicing (`Gguf::tensor_slice` + `GgufWriter::write_tensor_slices` for GGUF, preserving `general.alignment`; `StreamReader` + `write_safetensors_shard` for HF Safetensors). Zero dequantisation or requantisation, `peak_metal_alloc_bytes == 0`. Criterion evaluation `score[e]` runs in **T0** host `f64` plain IEEE-754 `/`. |
| `prune reap-collect` forward pass (`prune::reap_collect`) | **T2 (`ExecMode::Exact`)** | Forces `ExecMode::Exact`, `AttnImpl::Exact`, and `MatmulImpl::Exact`; refuses `ExecMode::Fast` (`E2.17`). Forward activations on Metal GPU equal the `reference` CPU stream bit-for-bit (`0 ULP`). |
| `prune reap-collect` host accumulation & JSON (`rustymetal.reap/1`) | **T0 across machines** | Host-only IEEE-754 `f64` `+`, `*`, `/` and `reference::ops::sqrt_f64` only (zero FMA, zero `mul_add`, zero `libm`, zero hardware `.sqrt()`). `GPU == CPU` produces byte-identical `rustymetal.reap/1` JSON (`0 ULP`), and JSON serialization/parsing round-trips finite `f64` bit-for-bit (`.to_bits()`). |
| `prune width-ridge` forward, activation & strip-triangular Gram/RHS (`prune::width_ridge`) | **T2 (`ExecMode::Exact`)** | Forces `ExecMode::Exact`, `AttnImpl::Exact`, and `MatmulImpl::Exact` (`E3.13` refuses `ExecMode::Fast`). Zero new MSL: reuses T2 `Prim::Matmul` (`matmul_f32` `RxMmBig` 64×64, `reference::linalg::dot_chain`) across preflight-selected power-of-two strip sizes `S_strip ∈ {1024, 512, 256, 128, 64}` (`0 ULP` lower-triangle parity across all `S_strip >= 64` and `GPU == CPU`). Rolling `H_l` `[N, d_model]` stores `BF16` bits updated in-place per `B = 512` microbatch through each newly pruned MLP. |
| `prune width-ridge` Pass-1 saliency, `PackedTileCholesky` & write-back (`reference::cholesky` / `rustymetal::prune_ridge`) | **T0 across machines** | Zero-`unsafe` host IEEE-754 `f64` `+`, `-`, `*`, `/` and `reference::ops::sqrt_f64` only (zero FMA, zero `fmla`/`fmadd`/`fnmsub` in `update_trailing_tile_t0`). In-place running subtraction matches scalar T0 at `0 ULP` (`.to_bits()`) across arbitrary `n >= 1`, `NB = 64`, `R_BLK ∈ 1..=32`, and `n_threads >= 1`. `W_new = W_old_S + Delta_W_S` rounds once `f64 -> f32` (RNE) then once via `Dtype::store`. |

---

## 2. Calibration Token Filtering & Microbatching (`reap-collect`)

1. **Pre-chunk valid-token compaction:** Calibration text is tokenized with `parse_special = true` and `add_special_tokens = false`. All BOS, EOS, PAD, SEP, and special/template control token IDs are filtered out into compact ascending document order **before** optional `--max-tokens N` truncation and `--ctx C` chunking (default `C = 512`).
2. **Unpadded final microbatch:** If `total_tokens` is not a multiple of `C`, the final partial chunk runs at its exact length `T' = total_tokens % C` (`1 <= T' < C`). Zero-padding and `Z * 0.0` masking are prohibited so negative activations never introduce `-0.0` sign flips into T2 kernels or T0 accumulators.
3. **Read-only forward tap:** Every calibration chunk runs cacheless from position `0` under `ExecMode::Exact`. Tapping MoE intermediate tensors never alters the model's forward residual stream. When a model carries trailing Multi-Token Prediction (`MTP` / `nextn`) MoE blocks (`qwen4` `blk.{L}`, `deepseek2` / `glm5` `blk.{L + m}`) and a chunk has `T_chunk > m + 1`, the shifted `(h_prev, &tokens[1..])` MTP cascade runs under `ExecMode::Exact` so trailing `blk.{L + m}` blocks record exact REAP statistics (`block.token_passes` tracks the exact token passes executed by each block). For `nemochonk`, trailing inline MTP blocks (`blk.{L..block_count}`) are not calibrated (`precheck_gguf_unloaded_mtp` exempts `"nemochonk"`, `inspect_loaded_model` inspects trunk blocks only, and `collect_reap_path` sets `pad_bc = None`), so `reap-collect` records statistics for the `L = block_count - nextn_predict_layers` trunk blocks only while `reap-slice` preserves the draft bank verbatim.

---

## 3. T0 Host `f64` REAP Accumulation (`reap-collect`)

For a physical MoE block $b$ with $E$ routed experts and top-$K$ active slots per token, let a single forward pass over $T_{\text{chunk}}$ tokens produce:
- Selected expert indices $\text{idx}[t, m] \in \{0, \dots, E-1\}$ (`U32 [T_chunk, K]`, ascending slot order $m = 0, \dots, K-1$).
- Top-$K$ renormalized router weights $w_{\text{dt}}[t, m]$ widened from the layer's activation dtype `dt` (`F16`, `BF16`, or `F32`) to `f32` via `Dtype::load`:
  - When the layer's forward pass already uses top-$K$ renormalized weights (`norm_topk_prob == true`, Gemma 4 `w_route`, Inkling 2 `route_scale`-normalized `w`, `gpt-oss` `route_softmax_selected`), $w_{\text{dt}} = w_{\text{fwd}}$ directly.
  - When a non-Gemma-4 layer's forward pass runs unnormalized (`norm_topk_prob == false`), the forward residual keeps $w_{\text{fwd}}$ untouched while the REAP tap computes top-$K$ renormalized $w_{\text{dt}}$ under the architecture's exact T2 routing rule: `route(..., true, dt)` (plain softmax renormalisation, `moe.rs:661-668` `route_weights_ops` sums and divides without an epsilon) or `route_v3(..., true, ...)` (grouped sigmoid, `+ 1e-20` in the top-$K$ denominator, `moe/route_v3.rs`) — `reap_collect.rs` `tap_sparse_moe`.
  - `Llama 4` `sigmoid_pre_input` (the only architecture that sets `sigmoid_pre_input: true`, `gguf/moe.rs:50`: `Some(2) if arch == Arch::Llama4`): the forward folds the per-slot sigmoid into the expert input ($hb = h \cdot w$, `moe/layer.rs:595-599`) and sums the expert outputs unweighted (`moe/layer.rs:657-662`), so the router weight is already applied to the input and must not be applied again. The tap therefore records $w_{\text{dt}} = 1.0_{\text{dt}}$ for every active slot (`tap_sparse_moe`: `Array::scalar(1.0, ...)` broadcast to $w_{\text{fwd}}$'s shape; locked by `g16_reap_collect_sigmoid_pre_input_uses_unit_weights_for_topk_gt_1` in `tests/gauge_fail_closed_matrix.rs`). `gpt-oss` is unaffected: it sets `sigmoid_pre_input: false`, routes with `route_softmax_selected` and taps through `tap_direct_moe` (`gpt_oss.rs`).
- Pre-down-scale expert down-projection output rows $y[t, m, 0..D_{\text{out}}]$ widened to `f32` **before** multiplying by any per-expert output scalar:
  - Standard `SparseMoe` and `gpt-oss` (including `down_bias`): $D_{\text{out}} = D$ (`hidden_size`).
  - **Gemma 4 (`gemma4_single_scale: true`):** $y = d_{\text{exp}}$ (`[T_chunk, K, D]`) **before** `ffn_down_exps.scale`, and $\text{scale}_e = \text{ffn\_down\_exps.scale}[e]$ (`1.0_f32` if absent). Because `w_route` is already top-$K$ renormalized (`route(&logits, top_k, true, dt)`), $|\text{scale}_e|$ is applied **exactly once** in the T0 product below and router weights are never renormalized after scaling.
  - **`nemotron_h` & `nemochonk` Latent-MoE (`nemotron_h_latent_norm: true`):** When `ffn_latent_down` / `ffn_latent_up` wrap the routed experts, $y$ is the expert `ffn_down_exps` output in latent width $D_{\text{out}} = L_{\text{latent}}$ prior to shared `ffn_latent_up` (and on `nemochonk`, prior to `ffn_routed_norm` + `ffn_latent_up`, tapped via `moe/reap_bridge.rs` with top-$K$ renormalized `route_v3` weights).

### 3.1 Fixed Iteration & Rounding Order

In strictly ascending token order $t = 0, \dots, T_{\text{chunk}} - 1$ and strictly ascending slot order $m = 0, \dots, K - 1$:

1. **Expert output Euclidean norm (ascending $k = 0, \dots, D_{\text{out}} - 1$):**
   $$s_{t,m} = \sum_{k=0}^{D_{\text{out}}-1} (\text{f64}(y[t, m, k]) \times \text{f64}(y[t, m, k])) \quad \text{from } +0.0_{\text{f64}}$$
   $$n_{t,m} = \text{reference::ops::sqrt\_f64}(s_{t,m})$$

2. **Optional token / loop-pass normalization (mutually exclusive):**
   - **`inkling2_loop` pass-norm (`inkling2_loop_pass_norm: true`, `token_weight: "none"`):** Let $h_{t,\tau}$ be the `f32`-widened FFN input `h_ffn` **before** `layer.ffn_norm` on logical loop pass $\tau$ at physical layer $b$. With $\varepsilon = \text{f64}(10^{-6}_{\text{f32}})$:
     $$\|h_{t,\tau}\|_2 = \text{reference::ops::sqrt\_f64}\!\left(\sum_{k=0}^{D-1} (\text{f64}(h_{t,\tau}[k]))^2\right), \qquad \tilde{n}_{t,m} = \frac{n_{t,m}}{\|h_{t,\tau}\|_2 + \varepsilon}$$
     All `num_passes` logical passes of a looped core layer accumulate into physical block `blocks[ip]`, incrementing `blocks[ip].token_passes` by $T_{\text{chunk}}$ on each pass ($\text{token\_passes} = \text{num\_passes} \times \text{total\_tokens}$).
   - **Post-combine RMS token weight (`--token-weight post-norm`, non-`inkling2_loop` only):** Let $y_{\text{comb}}[t, 0..D]$ be the `f32`-widened layer MoE output (before `post_ffw_norm_2` on Gemma 4; layer MoE output on `SparseMoe` / `NhMoe` / `NemoChonkMoe` / `gpt-oss`). With $\varepsilon = \text{f64}(10^{-6}_{\text{f32}})$:
     $$\text{rms}(y_{\text{comb}}[t]) = \text{reference::ops::sqrt\_f64}\!\left(\frac{\sum_{k=0}^{D-1} (\text{f64}(y_{\text{comb}}[t, k]))^2}{\text{f64}(D)}\right), \qquad \tilde{n}_{t,m} = \frac{n_{t,m}}{\text{rms}(y_{\text{comb}}[t]) + \varepsilon}$$
   - **Unweighted (`--token-weight none` on non-`inkling2_loop`):** $\tilde{n}_{t,m} = n_{t,m}$.

3. **Left-associated contribution & running sum (`e = idx[t, m]`):**
   $$c_{t,m} = ((\text{f64}(w_{\text{dt}}[t, m])) \times (\text{f64}(|\text{scale}_e|))) \times \tilde{n}_{t,m}$$
   $$\text{fire}[e] \leftarrow \text{fire}[e] + 1, \qquad \text{wsum}[e] \leftarrow \text{wsum}[e] + c_{t,m}$$
   Note the mandatory left-association $((w \times s) \times \tilde{n})$ — never $w \times (s \times \tilde{n})$ and never FMA.

4. **Fail-closed finiteness check (`E2.15`).** The accumulator checks every visited
   expert output, router weight and selected expert scale, plus the auxiliary rows
   read by the chosen normalization. It checks the row sum of squares, the normalized
   norm when used, the contribution, and the updated weighted sum. Unrouted experts'
   scale values are left unread. A non-finite value at a checked stage returns
   `Error::Format` before creating or modifying `--output`.
5. **Checked counters.** Overflow in the absolute token index, an expert's `fire`
   counter, or the chunk's `token_passes` increment returns `Error::InvalidArgument`.
   The accumulator publishes `fire`, `wsum`, and `token_passes` only after the entire
   chunk passes. The outer collector also checks the offset increment between chunks.
   [REAP accumulation and collection](../crates/rustymetal/src/prune/reap_collect.rs)

---

## 4. `rustymetal.reap/1` JSON Round-Trip & Deterministic Expert Selection (`reap-slice`)

1. **Exact IEEE-754 `f64` JSON (`<= 1,048,576 B`):**
   - `"wsum"` serializes each finite `f64` via Rust's shortest round-trip `Display` (`Json::from_f64`) and parses back via `str::parse::<f64>()` (`Number::as_f64`), preserving `.to_bits()` at `0 ULP` (note `-0.0_f64` cannot arise from non-negative products summed onto `+0.0_f64`, and parsed finite values round-trip identically).
   - Files exceeding `1,048,576` bytes (`E2.1` on read, `E2.13` on write), duplicate keys (`E2.3`), unknown/missing keys including legacy `wsum_q` (`E2.3`), unsupported/missing `"schema"` (`E2.2`), or `total_tokens == 0` (`E2.14`) fail closed.

2. **T0 Criterion Evaluation & Total-Order Tie-Breaking:**
   For each MoE block $b$ and expert $e \in \{0, \dots, E-1\}$:
   $$\text{score}_b[e] = \begin{cases} \text{wsum}_b[e] \,/\, \text{f64}(\max(\text{fire}_b[e], 1)) & (\text{reap-mean}) \\ \text{wsum}_b[e] \,/\, \text{f64}(\max(\text{token\_passes}_b, 1)) & (\text{reap-mass}) \end{cases}$$
   - Every $\text{score}_b[e]$ must be finite (`!score.is_finite()` fails closed with `E2.16` before sorting).
   - For standard ungrouped MoE (`n_group == 1`), rank all $E$ experts by:
     `b.score.total_cmp(&a.score).then_with(|| a.expert.cmp(&b.expert))`
     (descending score; exact ties broken by **ascending** original expert index), take the first `keep_experts`, and sort the surviving expert IDs into strictly ascending order `keep_indices[0] < ... < keep_indices[K_keep - 1]`.
   - For group-routed MoE (`n_group > 1` on `DeepSeek2 | Glm5Next | KimiLinear`), `--keep-experts` must satisfy `keep_experts % n_group == 0` (`E2.9`), `1 <= top_k <= keep_experts`, and `top_k <= (keep_experts / n_group) * topk_group` (`E2.8`). Within each contiguous group $g \in \{0, \dots, n_{\text{group}} - 1\}$ covering experts $[g \cdot (E / n_{\text{group}}), (g + 1) \cdot (E / n_{\text{group}}))$, select the top `keep_experts / n_group` experts by the same `total_cmp` + ascending-index key, then emit all `keep_experts` indices in strictly ascending expert ID order so every group retains uniform width `keep_experts / n_group`.

3. **Unnormalized-softmax router guard (`--allow-unnormalized-softmax`):**
   - If the model's router weights are not renormalised over the surviving `top_k` experts after pruning (`norm_topk_prob == false` / `{arch}.expert_weights_norm == false`), slicing inflates surviving experts' weights (their sum stayed `≤ 1` before and now scales the same output). `reap_slice` fails closed with `Error::Unsupported("reap-slice: unnormalized softmax router (norm_topk_prob == false) would inflate surviving expert weights after pruning; pass --allow-unnormalized-softmax to override")`; passing `--allow-unnormalized-softmax` prints a `stderr` warning (`reap-slice: WARNING: slicing unnormalized softmax router ...`) and proceeds.
   - Detection (`reap_slice.rs` `is_gguf_unnormalized_softmax` / `is_hf_unnormalized_softmax`): **GGUF** — an explicit `{arch}.expert_gating_func` of `2` or `3` counts as normalised (sigmoid gating); and **only when `{arch}.expert_gating_func` is absent**, the sigmoid-routed arch names `llama4`, `gpt-oss`, `gpt_oss`, `minicpm5_moe`, `minicpm5moe`, `nemotron_h`, `nemotron_h_moe`, `lfm2moe`, `nemochonk`, `inkling2`, `inkling2_loop`, `kimi-linear` count as normalised. Otherwise `{arch}.expert_weights_norm` (`bool`; a non-bool is `Error::Format`; absent defaults to `true` for `llama`, `qwen3moe`, `qwen35moe`, `qwen4exp`, `inkling2`, `inkling2_loop`, `kimi-linear`, `minicpm5_moe`, `gemma4`, and to `false` for every other arch). **HF** — `config.json` `scoring_func == "sigmoid"` or `moe_router_activation_func == "sigmoid"`, or `model_type` starting `llama4`, or one of `gpt_oss`, `gpt-oss`, `nemotron_h`, `nemotron_h_moe`, `lfm2_moe`, `lfm2moe`, `nemochonk`, `nemotron_shortcut`, `inkling2`, `inkling2_text`, `inkling2_loop`, `inkling2_loop_text`, `kimi_linear`, `kimi-linear`, `minicpm5_moe` counts as normalised. Otherwise `norm_topk_prob` (non-bool is `Error::Format`; absent defaults to `true` for `qwen3_vl_moe*`, `qwen3_5_moe*`, `mixtral`, `gemma4`, `gemma4_text`, `qwen4`, `qwen4exp`). A mistral4 GGUF without `expert_weights_norm` therefore fails closed as unnormalized rather than assuming normalised.

4. **Raw-Byte Slicing Invariant:**
   - GGUF 3-D `ffn_{gate,up,down,gate_up}_exps.weight` (`ne[2] == E`), 2-D `ffn_{gate,up,down,gate_up}_exps.bias` (`ne[1] == E`), 2-D `ffn_gate_inp.weight` (`ne[1] == E`), and 1-D `[E]` per-expert vectors (`ffn_gate_inp.bias`, `exp_probs_b`, `exp_probs_b.bias`, `exp_probs_b_vl`, `ffn_down_exps.scale`) are contiguous per expert along their outermost stored axis; the HF `classify_hf_tensor` 1-D router-vector list also accepts `exp_probs_b`, `exp_probs_b.bias`, `router_biases`, `router_biases.bias`, `mlp.router_biases[.bias]`, `feed_forward.router_biases[.bias]` (`tail.contains("router_bias") \|\| tail.contains("exp_probs_b")` counts as MoE). Slicing copies `[e * (nbytes / E) .. (e + 1) * (nbytes / E)]` verbatim for each `e in keep_indices` without touching block-quantised bits (`Q4_0`..`Q6_K`, `IQ*`, `TQ*`, `MXFP4`, etc.).
   - NVFP4 expert tensors with `.scale` / `.input_scale` companions (`E2.12`), shared-expert slice attempts (`E2.11`), and unrecognized `*_exps*` tensors (`E2.10`) fail closed with `Error::Unsupported`.
   - HF Safetensors checkpoints slice axis 0 of fused 3-D expert tensors and `[E, ...]` router/scale tensors zero-copy, and drop + renumber `ModuleList` `experts.{0..K_keep-1}.*` in ascending `keep_indices` order.
   - **NemoChonk trunk slicing & inline MTP preservation (`prune/reap_slice/nemochonk.rs`):**
     - **GGUF:** Trunk block count is `block_count - nextn_predict_layers`. Trailing `blk.{b}.*` tensors with `b >= trunk_blocks` are copied verbatim. Before creating output, `nemochonk_mtp_experts` validates every trailing MTP MoE tensor (`ffn_up_exps.weight` axis 2, `ffn_down_exps.weight` axis 2, `ffn_gate_inp.weight` axis 1, `exp_probs_b.bias` axis 0; stripping optional `nextn.`) against each other and any existing `nemochonk.mtp.expert_count` metadata (refusing zero or inconsistent counts with `Error::Format`), and writes/preserves `nemochonk.mtp.expert_count` (`U32`) alongside updated trunk `nemochonk.expert_count` / `nemochonk.expert_used_count` so repeated REAP passes retain the draft bank's original expert count.
     - **HF Safetensors (`model_type` `"nemochonk"` or `"nemotron_shortcut"` on root or `text_config`):** Reads and updates nested `"moe"` config objects (`patch_nested_moe`). `scan_hf_layout` maps `hybrid_layer_pattern` layer indices via `hf_to_gguf::nemochonk::hf_layer_to_block` (switching to direct `0..mixers` indexing when `max_layer < mixers && mixers < mapped.len()`, matching the converter's observed-index rule) and sets `nemotron_h_latent_norm: true` when trunk `routed_expert_*` tensors exist. Trunk `layers.*` recognize `shared_experts.*` (copied verbatim; 3-D refused), `experts.{e}.*` including `w1.qscale_weight` / `w2.qscale_weight` (dropped/renumbered), and `gate.weight` (2-D) / `gate.qscale_weight` (2-D or 1-D with `shape != [1]`, sliced on axis 0; other `gate.*` tails and `[1]` `gate.qscale_weight` fail closed with `Error::Unsupported`). Trailing `layers.{>= layers.len()}.*` and `mtp_layers.*` are copied verbatim; before creating output, all preserved MTP router tensors (`gate.weight`, `mlp.gate.weight`, `block_sparse_moe.gate.weight`, `router.proj.weight` 2-D axis 0; `router_biases`, `router_biases.bias`, `gate.bias`, `exp_probs_b.bias` 1-D axis 0) and any declared `nemochonk.mtp.expert_count` (root or `text_config`) are validated for consistency (`Error::Format` on mismatch), and top-level `nemochonk.mtp.expert_count` is emitted when absent.

---

## 5. Dense MLP Width Delta-Ridge Pruning (`width-ridge` & `reference::cholesky`)

### 5.1 Pre-Flight Guards, Token Compaction & Rolling `BF16` `H_l`

1. **Alignment, damping & sample-floor invariants:**
   - Target width $|S| = \text{new\_d\_ff}$ satisfies $\text{new\_d\_ff} \bmod 256 = 0$ unconditionally across `BF16`, `F16`, and `F32` (`E3.3`), with $256 \le \text{new\_d\_ff} \le d_{\text{ff}}$ (`E3.4`, `E3.5`; `--prune-ratio F` with $0 < F < 1$ computes $\lfloor d_{\text{ff}}(1 - F)/256 \rfloor \times 256$).
   - Relative damping parameter $\lambda_0$ must be finite and in $[0.01, 0.10]$ (`E3.6`, default $0.05$).
   - Calibration text is pre-filtered via §2.1 into $N_{\text{eff}}$ valid (non-BOS, non-EOS, non-PAD, non-template) tokens in ascending document order, enforcing exact integer sample floor $2 N_{\text{eff}} \ge 5 |S|$ (`E3.7`) before allocating $H_l$, $G_{SS}$, or $\text{RHS}$.
   - Microbatches use $B = 512$ with an **unpadded** final partial microbatch $B' = N_{\text{eff}} \bmod 512$ ($1 \le B' < 512$ when $N_{\text{eff}} \bmod 512 \ne 0$). Zero-padding and `Z * 0.0` masking are forbidden so negative activations never produce `-0.0` sign flips.

2. **Deterministic preflight strip selection (`S_strip`):**
   - `S_strip` is selected deterministically up front from $\{1024, 512, 256, 128, 64\}$ to fit the device single-buffer allocation ceiling and preflight scratch budget (emitting one `stderr` note if reduced below `1024`, and failing closed with `E3.14` below `64`). Mid-run GPU OOM retry is prohibited.
   - Because T2 `Prim::Matmul` (`matmul_f32`) defines every output element $(i, j)$ via `reference::linalg::dot_chain` over $t = 0, \dots, b - 1$ independently of strip height $M$ and width $N$, every `S_strip` $\in \{64, 128, 256, 512, 1024\}$ produces **0-ULP bit-identical** lower-triangle Gram and RHS values.

3. **Token-norm boundary (`--token-weight none|post-norm`):**
   - Let $z_t \in \mathbb{R}^{d_{\text{ff}}}$ be the `f32`-widened post-gating intermediate activation (`SwiGLU`, Gemma 4 `tanh`-`GeGLU`, or Nemotron-H `relu_sq`) under `ExecMode::Exact`.
   - With `--token-weight none`, $z'_t = z_t$.
   - With `--token-weight post-norm`, let $y_t \in \mathbb{R}^{d_{\text{model}}}$ be the `f32`-widened layer dense MLP output **before** any post-feedforward RMSNorm (`post_ffw_norm` / `post_feedforward_layernorm` on Gemma 4 and Muse-Glimmer). Under T2 ops:
     $$\text{rms}(y_t) = \text{sqrt}\!\left(\text{mean}_{m < d_{\text{model}}}(y_{t,m}^2)\right), \qquad z'_t = z_t \cdot \frac{1.0_{\text{f32}}}{\text{rms}(y_t) + 10^{-6}_{\text{f32}}}$$

### 5.2 Pass 1 (T0 Diagonal Saliency) & Pass 2 (T2 Strip Gram/RHS $\to$ T0 `f64`)

1. **Pass 1 (T0 host `f64` diagonal saliency):**
   In strictly ascending token order $t = 0, \dots, N_{\text{eff}} - 1$ and row order $m = 0, \dots, d_{\text{model}} - 1$ (from $+0.0_{\text{f64}}$, separate `*` then `+`):
   $$E_k = \frac{\sum_{t=0}^{N_{\text{eff}}-1} (\text{f64}(z'_{t,k}) \times \text{f64}(z'_{t,k}))}{\text{f64}(N_{\text{eff}})}, \qquad w^2_k = \sum_{m=0}^{d_{\text{model}}-1} (\text{f64}(g_m W_{\text{down}}[m, k]) \times \text{f64}(g_m W_{\text{down}}[m, k])), \qquad \text{score}_k = E_k \times w^2_k$$
   with the post-FFN norm gain $g_m$ folded in when the layer has one (Gemma 4 `post_ffn_norm.weight` $\times$ `post_ffw_norm_1.weight` when a routed MoE is present; Muse `post_ffn_norm.weight`), and $g_m = 1.0$ otherwise (`select_saliency_columns_t0(..., post_norm_gain)`; non-finite $g_m$ or $g_m W$ fails closed with `E3.11`). `width-ridge` refuses Gemma 4 PLE / shared-KV models, `deepseek41`, and `nemochonk` up front (`Error::Unsupported`), both before and inside `run_width_ridge_layers`.
   Columns $k \in \{0, \dots, d_{\text{ff}} - 1\}$ are ranked by `scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))`; the top $|S|$ kept indices $S$ and remaining $|P| = d_{\text{ff}} - |S|$ pruned indices $P$ are each sorted into strictly ascending column order.

2. **Pass 2 (T2 `matmul_f32` microbatch $\to$ T0 host `f64` accumulation):**
   - On each microbatch $c$ of $b$ tokens in ascending document order, `Z_ST` (`[|S|, b]` `F32`) and `Z_PT` (`[|P|, b]` `F32`) are gathered via `try_take_rows`.
   - For each strip $[r_0, r_1)$ of height $\le S_{\text{strip}}$, `A_strip = Z_ST[r0..r1, :]` and `B_cols = Z_ST[0..r1, :]^T` are zero-copy views evaluated with `try_matmul_f32` (`[r1 - r0, r1]` `F32`); when $|P| > 0$, `R = Z_PT^T @ W_old_P^T` (`[b, d_model]` `F32`) and `A_strip @ R` (`[r1 - r0, d_model]` `F32`) run with `try_matmul_f32`.
   - Lower-triangle entries $(i \ge j)$ accumulate in ascending microbatch order from $+0.0_{\text{f64}}$ into `PackedTileCholesky` (`NB = 64`, $32\text{ KiB}$ per tile; upper-triangle and ragged-tail padding remain untouched at $+0.0_{\text{f64}}$), and RHS accumulates into row-major `[d_model, |S|]` `f64`.
   - Host-only `accumulate_delta_ridge_microbatch_f32_to_f64` accumulates `G[i, j] += f64(z_s[t, i]) * f64(z_s[t, j])` and `r_target[t, m] = sum_{p < |P|} f64(w_old_p[m, p]) * f64(z_p[t, p])`, `RHS[m, s] += r_target[t, m] * f64(z_s[t, s])` in ascending $t, p$ order from $+0.0_{\text{f64}}$ (separate `*` then `+`).

### 5.3 T0 `PackedTileCholesky` Running-Subtraction Contract (Ruling #11)

All three T0 solver kernels in `reference::cholesky` (`rustymetal::prune_ridge`) use **in-place running subtraction** (separate `*` then `-`, zero FMA, `reference::ops::sqrt_f64` only):

1. **Relative damping (`apply_relative_damping_t0`):**
   - Sum diagonal in strictly ascending $k = 0, \dots, n - 1$ from $+0.0_{\text{f64}}$: $\text{tr} = \sum_{k=0}^{n-1} G[k, k]$.
   - Refuse non-finite or $\le 0$ $\lambda_0$ or $\text{tr}$ (`CholeskyError::InvalidDamping`; `tr == 0.0` maps to `E3.12`).
   - Compute $\lambda_{\text{eff}} = \lambda_0 \times (\text{tr} \,/\, \text{f64}(n))$ (never $(\lambda_0 \times \text{tr}) \,/\, n$) and add $A[k, k] \leftarrow G[k, k] + \lambda_{\text{eff}}$.

2. **Blocked right-looking Cholesky factorization (`factorize_t0`):**
   - Equivalent at `0 ULP` to the scalar sequence for every $0 \le j \le i < n$:
     $$s \leftarrow A[i, j]; \quad \text{for } p = 0, \dots, j - 1: \; s \leftarrow s - (L[i, p] \times L[j, p])$$
     with $L[j, j] = \text{sqrt\_f64}(s)$ (failing closed before `sqrt_f64` with exact global `CholeskyError::NotPositiveDefinite { index: j, diag: s }` whenever $\neg\text{is\_finite}(s) \lor s \le 0.0$, `E3.10`) and $L[i, j] = s \,/\, L[j, j]$ for $i > j$.
   - `update_trailing_tile_t0` unrolls 4 columns (`acc0..acc3`, ascending $p = 0, \dots, k_b - 1$, separate `*` then `-`, zero `fmla`/`fmadd`/`fnmsub`) with a scalar `c < c_lim` tail leaving ragged-tail padding and upper-triangle slots at $+0.0_{\text{f64}}$, so `raw_tiles()` is `.to_bits()`-identical across all `n_threads >= 1`.

3. **In-place multi-RHS forward & hoisted backward TRSM (`solve_rhs_rows_in_place_t0`):**
   - Solves $L (L^T X^T) = \text{RHS}^T$ directly in-place on row-major `rhs` `[d_model, n]` in row blocks of $R_{\text{BLK}} \in 1..=32$ (`DEFAULT_R_BLK = 32`, `E3.15`), parallelized across disjoint row chunks (`eff_threads = n_threads.max(1).min(n_rhs_rows.max(1))`).
   - **Forward TRSM ($L z = b$, strictly ascending $p = 0, \dots, i - 1$):**
     $$s \leftarrow b[\text{row}, i]; \quad \text{for } p = 0, \dots, i - 1: \; s \leftarrow s - (L[i, p] \times z[\text{row}, p]); \quad z[\text{row}, i] \leftarrow s \,/\, L[i, i]$$
   - **Backward TRSM ($L^T x = z$, strictly descending $p = n - 1, \dots, i + 1$):**
     $$s \leftarrow z[\text{row}, i]; \quad \text{for } p = n - 1 \text{ down to } i + 1: \; s \leftarrow s - (L[p, i] \times x[\text{row}, p]); \quad x[\text{row}, i] \leftarrow s \,/\, L[i, i]$$
     Hoisted `solve_row_block_t0` iterates `bi` descending $(n_t - 1) \dots (k + 1)$, `row` in $0..m$, `r2` descending $(r_b - 1) \dots 0$, and unit-stride inner `r` in $0..k_b$ (4-wide unrolled), followed by diagonal tile $(k, k)$ with `r` descending $(k_b - 1) \dots 0$ and `r2` descending $(k_b - 1) \dots (r + 1)$. This cuts $L$-tile DRAM reads by up to $32\times$ while remaining **0-ULP `.to_bits()`-identical** to the 5-line scalar reference across all `NB`, `R_BLK in 1..=32`, and `n_threads >= 1`.

4. **Delta-Ridge write-back & rolling compensation:**
   - For each $m < d_{\text{model}}$ and $s < |S|$ ($k = S[s]$): $w_{\text{new,f64}} = \text{f64}(W_{\text{old}}[m, k]) + \Delta W_S[m, s]$, narrowed via a single IEEE-754 RNE cast `w_f32 = w_new_f64 as f32` and stored via `Dtype::store(w_f32)` (refusing any non-finite value pre- or post-narrowing with `E3.11`). Zero-excitation calibration columns ($z_{t, k} \equiv +0.0$) yield $\Delta W_S[m, s] \equiv +0.0_{\text{f64}}$ (`0x0000_0000_0000_0000`) and preserve every non-zero finite $W_{\text{old}}[m, k]$ bit-for-bit (while IEEE-754 $-0.0 + +0.0$ normalizes $-0.0$ to $+0.0$).
   - `gate` / `up` rows (and optional `[d_ff]` biases) gather kept rows $S$ raw-byte verbatim; `H_l` updates in-place per `B = 512` microbatch through the pruned MLP before calibrating layer $l + 1$.
   - **Down-projection bias re-fit (`down_proj.bias`):** when the layer's `down` linear has a `[d_model]` bias and the layer has pruned columns ($|P| > 0$), the bias is re-fitted so the pruned MLP's mean output is unchanged. With $w_t = \alpha_t^2$ ($\alpha_t$ the `post-norm` scale, else $1$), $n = \sum_t w_t$, $m_z[s] = \frac{1}{n}\sum_t \alpha_t z_{t,s}$, $m_r[m] = \frac{1}{n}\sum_t \alpha_t r_{t,m}$ where $r_t = Z_P W_{\text{old},P}^T$, and $\text{dot}_m = \sum_s (W_{\text{new}}[m, s] - W_{\text{old}}[m, S[s]]) \, m_z[s]$ (using the stored/reloaded $W_{\text{new}}$):
     $$\Delta b[m] = m_r[m] - \text{dot}_m, \qquad b_{\text{new}} = \text{f64}(b_{\text{old}}[m]) + \Delta b[m] \xrightarrow{\text{RNE}} f32 \xrightarrow{\text{file\_dt.store}} \text{stored}$$
     (non-finite $\Delta b$ / pre- or post-narrow bias fails closed with `E3.11`; GGUF `ffn_down.bias` / HF `down_proj.bias`, written with `down_bias_bytes` and the same `file_dt`/`model_dt` pair as the weight). The re-fit is skipped ($\Delta b = 0$) when no bias exists or nothing is pruned.


## 6. Attention gate folding and Exact KL ratchet

- **Admission and order.** Muse-Glimmer and MiniCPM5 GGUFs and Qwen3.5 dense
  or MoE HF Safetensors supply candidates from their currently gated attention
  blocks. Qwen3.5 recurrent layers are skipped. Candidate validation precedes the
  trial limit and requires a float output projection unless dequantization is
  enabled. Each line of calibration text is encoded without added special
  tokens, filtered and split into at most 128 tokens per sequence. Calibration
  and trials require Exact execution, attention and matmul.
- **Gate statistics.** On the original model, take the incoming residual through
  the block’s input norm. Use the Muse standalone or fused gate projection, or
  the trailing `head_dim` rows of each packed query/gate head. Widen the raw gate
  to F32, run `sigmoid_f32` and cast back to the normalized input dtype. In
  token order, update each channel’s host F64 Welford mean and `M2` using
  `delta = x - mean`, `mean += delta / n`, `M2 += delta * (x - mean)`.
  Divide the sum of the channel `M2` values by `n * width` for the layer’s mean
  population variance. Try candidates in ascending variance, breaking ties by
  ascending physical layer index.
- **Trial projection.** Remove the gate from the forward, keeping only the
  query rows in each packed head. For output weight column `j`, compute each
  replacement element as `f32(f64(w) * mean[j])` and cast to its serialized
  dtype before casting to the trial projection dtype. The output bias is copied.
  Quantized GGUF output weights are dequantized to F32 and serialized as F32.
  Quantized HF output weights are dequantized and serialized in the activation
  dtype.
- **KL and rollback.** For each calibration token compute
  `KL(P_base || Q_trial)` from the original and trial F32 logits, using
  `reference::kl::kl_divergence_logits_t0_shifted`. For each nonempty, finite,
  equal-width logit row, compute `(f64(x_i) - max) - ln(sum_j exp(f64(x_j) - max))`
  for each distribution. The owned F64 exp and ln operate with ascending
  vocabulary scans. Sum `exp(lp_i) * (lp_i - lq_i)` in vocabulary order when
  `exp(lp_i) > 0`, then clamp a negative row result to zero. Accumulate rows in
  sequence and token order in F64 and divide by the total token count to get
  mean nats per token. Accept a finite mean at or below the cumulative limit
  when its signed increase over the last accepted mean (initially zero) is at
  or below the per-layer limit. A rejection or evaluation error restores the
  trial’s previous QKV, output projection and gate state.
- **Publication.** GGUF emits one file with a per-layer boolean
  `{arch}.attention.attn_gate_folded` marker and drops the folded gate tensors
  and stale output scale sidecars. HF copies query-row spans into staged shards,
  updates `attn_gate_folded` in the text config and rebuilds the shard index
  before publishing the new directory. It discovers the input shards before
  calibration. Dry runs skip publication.

[CLI flags](CLI_REFERENCE.md#85-rustymetal-prune-fold-gates) ·
[Fold implementation](../crates/rustymetal/src/prune/fold_gates.rs) ·
[Checkpoint I/O](../crates/rustymetal/src/prune/fold_gates_io.rs) ·
[KL ratchet](../crates/rustymetal/src/prune/ratchet.rs) ·
[Shared KL reference](../crates/reference/src/kl.rs).
