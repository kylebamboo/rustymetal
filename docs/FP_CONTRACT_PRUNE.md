# Floating-Point Contract: Structural Model Pruning (`rustymetal::prune`)

Companion area contract to [FP_CONTRACT.md](FP_CONTRACT.md) covering deterministic structural checkpoint pruning:
1. Multimodal tower stripping & wrapper normalization (`rustymetal prune strip-vision` and `rustymetal hf-to-gguf --text-only`).
2. Router-Weighted Expert Activation Pruning (`REAP`) calibration collection (`rustymetal prune reap-collect`) and raw-byte expert slicing (`rustymetal prune reap-slice`).

---

## 1. Tier Assignments

| Subcommand / Component | Tier | Contract |
|---|---|---|
| `prune strip-vision` (`prune::strip_vision`) | **Byte-exact (0 FP ops)** | Pure zero-copy raw-byte streaming over read-only `FileImage` views (`max_buffer = 0`, `peak_metal_alloc_bytes == 0`). Zero floating-point widening, narrowing, or arithmetic; every kept tensor's payload bytes (including `-0.0`, subnormals, and NaN payloads) are preserved bit-for-bit. |
| `prune reap-slice` (`prune::reap_slice`) | **Byte-exact (0 FP ops)** | Metadata-driven raw-byte container slicing (`Gguf::tensor_slice` + `GgufWriter::write_tensor_slices` for GGUF, preserving `general.alignment`; `StreamReader` + `write_safetensors_shard` for HF Safetensors). Zero dequantisation or requantisation, `peak_metal_alloc_bytes == 0`. Criterion evaluation `score[e]` runs in **T0** host `f64` plain IEEE-754 `/`. |
| `prune reap-collect` forward pass (`prune::reap_collect`) | **T2 (`ExecMode::Exact`)** | Forces `ExecMode::Exact`, `AttnImpl::Exact`, and `MatmulImpl::Exact`; refuses `ExecMode::Fast` (`E2.17`). Forward activations on Metal GPU equal the `reference` CPU stream bit-for-bit (`0 ULP`). |
| `prune reap-collect` host accumulation & JSON (`rustymetal.reap/1`) | **T0 across machines** | Host-only IEEE-754 `f64` `+`, `*`, `/` and `reference::ops::sqrt_f64` only (zero FMA, zero `mul_add`, zero `libm`, zero hardware `.sqrt()`). `GPU == CPU` produces byte-identical `rustymetal.reap/1` JSON (`0 ULP`), and JSON serialization/parsing round-trips finite `f64` bit-for-bit (`.to_bits()`). |

---

## 2. Calibration Token Filtering & Microbatching (`reap-collect`)

1. **Pre-chunk valid-token compaction:** Calibration text is tokenized with `parse_special = true` and `add_special_tokens = false`. All BOS, EOS, PAD, SEP, and special/template control token IDs are filtered out into compact ascending document order **before** optional `--max-tokens N` truncation and `--ctx C` chunking (default `C = 512`).
2. **Unpadded final microbatch:** If `total_tokens` is not a multiple of `C`, the final partial chunk runs at its exact length `T' = total_tokens % C` (`1 <= T' < C`). Zero-padding and `Z * 0.0` masking are prohibited so negative activations never introduce `-0.0` sign flips into T2 kernels or T0 accumulators.
3. **Read-only forward tap:** Every calibration chunk runs cacheless from position `0` under `ExecMode::Exact`. Tapping MoE intermediate tensors never alters the model's forward residual stream. When a model carries trailing Multi-Token Prediction (`MTP` / `nextn`) MoE blocks (`qwen4` `blk.{L}`, `deepseek2` / `glm5` `blk.{L + m}`) and a chunk has `T_chunk > m + 1`, the shifted `(h_prev, &tokens[1..])` MTP cascade runs under `ExecMode::Exact` so trailing `blk.{L + m}` blocks record exact REAP statistics (`block.token_passes` tracks the exact token passes executed by each block).

---

## 3. T0 Host `f64` REAP Accumulation (`reap-collect`)

For a physical MoE block $b$ with $E$ routed experts and top-$K$ active slots per token, let a single forward pass over $T_{\text{chunk}}$ tokens produce:
- Selected expert indices $\text{idx}[t, m] \in \{0, \dots, E-1\}$ (`U32 [T_chunk, K]`, ascending slot order $m = 0, \dots, K-1$).
- Top-$K$ renormalized router weights $w_{\text{dt}}[t, m]$ widened from the layer's activation dtype `dt` (`F16`, `BF16`, or `F32`) to `f32` via `Dtype::load`:
  - When the layer's forward pass already uses top-$K$ renormalized weights (`norm_topk_prob == true`, Gemma 4 `w_route`, Inkling 2 `route_scale`-normalized `w`, `gpt-oss` `route_softmax_selected`), $w_{\text{dt}} = w_{\text{fwd}}$ directly.
  - When a non-Gemma-4 layer's forward pass runs unnormalized (`norm_topk_prob == false` or `Llama 4` `sigmoid_pre_input`), the forward residual keeps $w_{\text{fwd}}$ untouched while the REAP tap computes top-$K$ renormalized $w_{\text{dt}}$ under the architecture's exact T2 routing rule (`route(..., true, dt)`, `route_v3(..., true, ...)`, or `round_dt(w_f32 / (sum_m w_f32 + 1e-20_f32))`).
- Pre-down-scale expert down-projection output rows $y[t, m, 0..D_{\text{out}}]$ widened to `f32` **before** multiplying by any per-expert output scalar:
  - Standard `SparseMoe` and `gpt-oss` (including `down_bias`): $D_{\text{out}} = D$ (`hidden_size`).
  - **Gemma 4 (`gemma4_single_scale: true`):** $y = d_{\text{exp}}$ (`[T_chunk, K, D]`) **before** `ffn_down_exps.scale`, and $\text{scale}_e = \text{ffn\_down\_exps.scale}[e]$ (`1.0_f32` if absent). Because `w_route` is already top-$K$ renormalized (`route(&logits, top_k, true, dt)`), $|\text{scale}_e|$ is applied **exactly once** in the T0 product below and router weights are never renormalized after scaling.
  - **`nemotron_h` Latent-MoE (`nemotron_h_latent_norm: true`):** When `ffn_latent_down` / `ffn_latent_up` wrap the routed experts, $y$ is the expert `ffn_down_exps` output in latent width $D_{\text{out}} = L_{\text{latent}}$ prior to shared `ffn_latent_up`.

### 3.1 Fixed Iteration & Rounding Order

In strictly ascending token order $t = 0, \dots, T_{\text{chunk}} - 1$ and strictly ascending slot order $m = 0, \dots, K - 1$:

1. **Expert output Euclidean norm (ascending $k = 0, \dots, D_{\text{out}} - 1$):**
   $$s_{t,m} = \sum_{k=0}^{D_{\text{out}}-1} (\text{f64}(y[t, m, k]) \times \text{f64}(y[t, m, k])) \quad \text{from } +0.0_{\text{f64}}$$
   $$n_{t,m} = \text{reference::ops::sqrt\_f64}(s_{t,m})$$

2. **Optional token / loop-pass normalization (mutually exclusive):**
   - **`inkling2_loop` pass-norm (`inkling2_loop_pass_norm: true`, `token_weight: "none"`):** Let $h_{t,\tau}$ be the `f32`-widened FFN input `h_ffn` **before** `layer.ffn_norm` on logical loop pass $\tau$ at physical layer $b$. With $\varepsilon = \text{f64}(10^{-6}_{\text{f32}})$:
     $$\|h_{t,\tau}\|_2 = \text{reference::ops::sqrt\_f64}\!\left(\sum_{k=0}^{D-1} (\text{f64}(h_{t,\tau}[k]))^2\right), \qquad \tilde{n}_{t,m} = \frac{n_{t,m}}{\|h_{t,\tau}\|_2 + \varepsilon}$$
     All `num_passes` logical passes of a looped core layer accumulate into physical block `blocks[ip]`, incrementing `blocks[ip].token_passes` by $T_{\text{chunk}}$ on each pass ($\text{token\_passes} = \text{num\_passes} \times \text{total\_tokens}$).
   - **Post-combine RMS token weight (`--token-weight post-norm`, non-`inkling2_loop` only):** Let $y_{\text{comb}}[t, 0..D]$ be the `f32`-widened layer MoE output (before `post_ffw_norm_2` on Gemma 4; layer MoE output on `SparseMoe` / `NhMoe` / `gpt-oss`). With $\varepsilon = \text{f64}(10^{-6}_{\text{f32}})$:
     $$\text{rms}(y_{\text{comb}}[t]) = \text{reference::ops::sqrt\_f64}\!\left(\frac{\sum_{k=0}^{D-1} (\text{f64}(y_{\text{comb}}[t, k]))^2}{\text{f64}(D)}\right), \qquad \tilde{n}_{t,m} = \frac{n_{t,m}}{\text{rms}(y_{\text{comb}}[t]) + \varepsilon}$$
   - **Unweighted (`--token-weight none` on non-`inkling2_loop`):** $\tilde{n}_{t,m} = n_{t,m}$.

3. **Left-associated contribution & running sum (`e = idx[t, m]`):**
   $$c_{t,m} = ((\text{f64}(w_{\text{dt}}[t, m])) \times (\text{f64}(|\text{scale}_e|))) \times \tilde{n}_{t,m}$$
   $$\text{fire}[e] \leftarrow \text{fire}[e] + 1, \qquad \text{wsum}[e] \leftarrow \text{wsum}[e] + c_{t,m}$$
   Note the mandatory left-association $((w \times s) \times \tilde{n})$ — never $w \times (s \times \tilde{n})$ and never FMA.

4. **Fail-closed finiteness check (`E2.15`):** Every input value ($y$, $w_{\text{dt}}$, $\text{scale}_e$, $h_{t,\tau}$, $y_{\text{comb}}$), intermediate ($c_{t,m}$), and updated accumulator ($\text{wsum}[e]$) is checked with `.is_finite()`. Any `NaN` or `±Inf` aborts immediately with `E2.15` before creating or modifying `--output`.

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

3. **Raw-Byte Slicing Invariant:**
   - GGUF 3-D `ffn_{gate,up,down,gate_up}_exps.weight` (`ne[2] == E`), 2-D `ffn_{gate,up,down,gate_up}_exps.bias` (`ne[1] == E`), 2-D `ffn_gate_inp.weight` (`ne[1] == E`), and 1-D `[E]` per-expert vectors (`ffn_gate_inp.bias`, `exp_probs_b`, `exp_probs_b.bias`, `exp_probs_b_vl`, `ffn_down_exps.scale`) are contiguous per expert along their outermost stored axis. Slicing copies `[e * (nbytes / E) .. (e + 1) * (nbytes / E)]` verbatim for each `e in keep_indices` without touching block-quantised bits (`Q4_0`..`Q6_K`, `IQ*`, `TQ*`, `MXFP4`, etc.).
   - NVFP4 expert tensors with `.scale` / `.input_scale` companions (`E2.12`), shared-expert slice attempts (`E2.11`), and unrecognized `*_exps*` tensors (`E2.10`) fail closed with `Error::Unsupported`.
   - HF Safetensors checkpoints slice axis 0 of fused 3-D expert tensors and `[E, ...]` router/scale tensors zero-copy, and drop + renumber `ModuleList` `experts.{0..K_keep-1}.*` in ascending `keep_indices` order.
