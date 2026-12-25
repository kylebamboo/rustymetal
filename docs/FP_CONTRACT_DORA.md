# Floating-Point Contract: LoRA+, DoRA / QDoRA, IA³, and PEFT Refusals

Companion contract to [`FP_CONTRACT.md`](FP_CONTRACT.md) ("LoRA" and "Autodiff"),
[`FP_CONTRACT_LORA_MERGE.md`](FP_CONTRACT_LORA_MERGE.md), and
[`FP_CONTRACT_MOE_LORA.md`](FP_CONTRACT_MOE_LORA.md). Every operation in this specification is
**Tier T2 (`Device::Gpu == Device::Cpu` 0-ULP bit-identical)**, requires **zero external crates**,
**zero new Metal shaders**, **zero Metal math-library transcendentals**, and **zero persistent
dequantised base-weight caches**.

---

## 1. LoRA+ Per-Parameter Learning-Rate Multipliers (`AdamW::lr_mults`)

Following Hayou, Ghosh & Yu (*LoRA+: Efficient Low Rank Adaptation of Large Models*, ICML 2024) and
Hugging Face PEFT `peft.optimizers.create_loraplus_optimizer`:

1. **Parameter group assignment (`loraplus_lr_ratio = η_B / η_A`):**
   - Scheduled base learning rate $\eta_t = \texttt{LrSchedule::lr\_at}(t)$ (`FP_CONTRACT_LR_SCHEDULE.md`)
     is the **`lora_A` learning rate** (multiplier `1.0_f32`).
   - Every **`lora_B`** tensor — both 2-D `[out, r]` and 3-D packed MoE `[E, out, r]` — receives
     multiplier `ratio = loraplus_lr_ratio` (`f32`, normal and `> 0.0`; default `1.0_f32`).
   - Every non-`B` trainable tensor keeps multiplier **`1.0_f32`**:
     - `lora_A` (`[r, in]` or `[E, r, in]`),
     - DoRA `lora_magnitude_vector` (`m`: `[out]` or `[E, out]`),
     - IA³ `ia3_l` (`[out, 1]`, `[1, in]`, `[E, out, 1]`, `[E, 1, in]`); an IA³ adapter has no
       `lora_B`, so `param_lr_mults` refuses any `ratio != 1.0` on it (`Error::InvalidArgument`),
     - `modules_to_save` full-rank `f32` masters (`RMSNorm` weights and untied dense `lm_head`).
   - `loraplus_lr_ratio` is an optimizer hyperparameter and is **never** serialized into
     `adapter_config.json`.
2. **Host-folded `AdamW` step (`rustymetal::optim::AdamW`):**
   - `set_lr_mults(mults)` fails closed (`Error::InvalidArgument`) unless `mults.len() == params.len()`
     and every `c in mults` satisfies `c.is_finite() && c >= 0.0`.
   - At step `t`, for parameter `k`, effective step size is folded on the host before graph build:
     ```text
     lr_k = if mults is None or mults[k] == 1.0_f32 {
                self.lr
            } else {
                reference::ops::mul(self.lr, mults[k])
            };
     ```
   - Both when `lr_mults` is `None` and when it is `Some`, `AdamW::step` refuses
     `!self.lr.is_finite()` (`Error::InvalidArgument`) before any product, and when `lr_mults` is
     `Some` also refuses any `f32` overflow (`!lr_k.is_finite()`) after each product — both
     **before** incrementing `self.t` or mutating `m, v`. (`AdamW::new` does not check finiteness
     at construction; refusal happens in `AdamW::step`.)
   - `lr_k` is uploaded as `Array::scalar(lr_k, p.device())` in `p_new = sub(p32, mul(upd, lr_k))`.
     At `ratio == 1.0_f32`, zero graph nodes or scalar bits change, preserving **0-ULP bit-identity**
     with plain `AdamW`.
   - Before building updates, AdamW checks the parameter and moment counts, matching parameter
     and moment shapes, and matching parameter, gradient, and moment devices. It rejects a
     step that would overflow the `u32` counter. It installs the new counter and both moment
     lists only after all parameter update graphs build successfully.
3. **Learning-rate scaling on reused layers:**
   - When `model.inkling2` has `loop_cfg` with `num_passes > 1`, physical layers `ip` in
     `core_start..core_end` execute `num_passes` times per forward pass. Both `LoraTrainer` and
     `DpoTrainer` multiply those core-layer parameters' `lr_mults` by
     `pass_scale = reference::ops::div(1.0_f32, num_passes as f32)` via
     `reference::ops::mul(base_mult, pass_scale)`, composing multiplicatively with LoRA+
     `loraplus_lr_ratio`. The factor also applies to saved per-layer norms in the core.
   - For Nanbeige with `loops > 1`, use `passes = loops` and scale every physical adapter slot
     and saved per-layer norm. Scale a saved `FinalNorm` only when `skip_loop_final_norm` is false.
     Saved `LmHead` keeps its multiplier of `1.0`. Parameters outside the reused set keep their
     original multipliers, including the LoRA+ ratio on `lora_B`.
4. **Per-parameter weight-decay multipliers (`AdamW::wd_mults`):**
   - `set_wd_mults(mults)` / `with_wd_mults(mults)` mirrors `lr_mults` and fails closed
     (`Error::InvalidArgument`) unless `mults.len() == params.len()` and every `c in mults`
     satisfies `c.is_finite() && c >= 0.0`.
   - At step `t`, before incrementing `self.t` or mutating `m, v`, host folding computes:
     ```text
     wd_k = if mults is None or mults[k] == 1.0_f32 {
                self.weight_decay
            } else if mults[k] == 0.0_f32 {
                0.0_f32
            } else {
                reference::ops::mul(self.weight_decay, mults[k])
            };
     ```
     Both when `wd_mults` is `None` and when it is `Some`, `AdamW::step` refuses
     `!self.weight_decay.is_finite()` before any product, and when `wd_mults` is `Some` also
     refuses `!wd_k.is_finite()` after each product (`Error::InvalidArgument`), both **before**
     `self.t` increments or `m` / `v` change. (`AdamW::new` does not check finiteness at
     construction; refusal happens in `AdamW::step`.) `FullTrainer`, `LoraTrainer`, and
     `DpoTrainer` always install `wd_mults` and may leave `lr_mults` as `None` or `Some`; every
     path enforces finite `lr` and `weight_decay` before mutating optimizer state.
   - With the default betas and epsilon (`0.9`, `0.999`, `1e-8`), moments initialized to
     `+0.0`, repeated `+0.0` gradients, effective decay `+0.0`, and a finite positive
     effective learning rate, normal `f32` working values and `+0.0` retain their parameter
     bits across steps (**0-ULP**) when the dtype round-trip preserves those bits.
   - AdamW still updates the moments when effective decay is zero. A nonzero prior first
     moment can move a parameter even when its current gradient and effective decay are
     both zero.
   - Default trainer wiring:
     - `FullTrainer`: `0.0` on non-`zc_raw` 1-D norm weights, linear biases, `LinDtBias`, `LinALog`,
       and `LinNorm`; `1.0` on 2-D weights (including `LinConvW`) and Qwen3.5 zero-centred `zc_raw`
       `δw` norms (where `δw -> 0` preserves `1 + δw -> 1`).
     - `LoraTrainer` / `DpoTrainer`: `0.0` on DoRA `dora.m`, IA³ `ia3_l`, and `modules_to_save` 1-D
       norms (`SavedKind::is_norm()`); `1.0` on LoRA `A`/`B` and 2-D `modules_to_save` (`lm_head`).

---

## 2. DoRA & QDoRA (`use_dora: true`)

### 2.1 PEFT Configuration & Safetensors Layout

1. **`adapter_config.json`:** `"peft_type": "LORA"`, `"use_dora": true` (`LoraConfig.use_dora: bool`,
   default `false`), and optional `"dora_skip_normed": true` (`LoraConfig.dora_skip_normed: bool`,
   default `false`; omitted from JSON when `false`). When `dora_skip_normed == true`, RMSNorm-followed
   projections (`Q`/`K` with `q_norm`/`k_norm` or Llama 4 RoPE `use_qk_norm`, Gemma 4 `V`/`O`/`Down`,
   and Muse `O`/`Down`) keep plain additive LoRA (`l.dora = None`, no `.lora_magnitude_vector`
   tensor) while all other targeted projections retain DoRA.
2. **`adapter_model.safetensors` keys (matching Hugging Face PEFT 0.14–0.22 `save_pretrained`, which
   strips `.default` and `.weight` from `DoraLinearLayer`):**
   - **2-D linear projection:**
     `base_model.model.{prefix}layers.{i}.{parent}.{name}.lora_magnitude_vector` (`F32 [out]`).
   - **3-D packed MoE expert (`LoraAdapter::save`):**
     `base_model.model.{prefix}layers.{i}.mlp.switch_mlp.{name}.lora_magnitude_vector` (`F32 [E, out]`).
   - **2-D unstacked PEFT MoE expert (`LoraAdapter::save_peft` / `--peft-experts`):**
     `base_model.model.{prefix}layers.{i}.mlp.experts.{e}.{name}.lora_magnitude_vector` (`F32 [out]`).
   - **Loader rules:** Accepts canonical `.lora_magnitude_vector` and raw state-dict alias
     `.lora_magnitude_vector.weight` (rejecting duplicates if both appear for one target), widens
     `F16`/`BF16`/`F32` to contiguous `F32`, and fails closed (`Error::Format`) if `use_dora == false`
     when magnitude keys exist, if `use_dora == true` when any targeted module/expert lacks a
     magnitude vector, or if shapes disagree.

### 2.2 Row-Chunked Direct Denominator `||W + s * B @ A||_2` (`DORA_NORM_CHUNK_ROWS = 256`)

1. **No algebraic expansion and no persistent dequant cache:**
   The row L2 norm $c_i = \|(W_{\text{dequant,f32}})_i + s (BA)_i\|_2$ is computed directly in
   contiguous output-row slices `lo..hi` of up to `DORA_NORM_CHUNK_ROWS = 256` rows (`hc = hi - lo`):
   - **Dense (`Linear::Dense` / `Experts::Dense`):** `w_c = f32(W[r0..r1, :])`.
   - **MLX affine (`Linear::Quantized` / `Experts::Quantized`):**
     `w_c = f32(dequantize(wq[r0..r1], scales[r0..r1], biases[r0..r1], group, bits))`.
   - **GGUF (`Linear::Gguf` / `Experts::Gguf`):**
     `w_c = GgufWeight::from_planes(format, [hc, cols], qs[r0..r1], meta[r0..r1]).try_dequantize(F32)`.
     On block-quantised GGUF `GatedDeltaNet.out` where `out_tiled = true` (`[Hv/Hk, Hk, Dv]` column
     layout), `w_c` is transposed `[hc, Hv/Hk, Hk, Dv] -> [hc, Hk, Hv/Hk, Dv] -> [hc, Hv*Dv]` so its
     input columns align identically with Hugging Face `lora_A` (`[r, Hv*Dv]`).
   - **Combined row norm (`F32`):**
     ```text
     ba_c = matmul(B[lo..hi, :], A)                     // [hc, in], F32
     v_c  = add(w_c, mul(ba_c, scalar(scale)))          // [hc, in], F32
     n_c  = sqrt(sum(mul(v_c, v_c), axis = -1))         // [hc], F32
     ```
   - Each chunk `n_c` is evaluated before advancing `lo`, bounding transient dequant scratch to
     `256 * in * 4` bytes (`4 MiB` at `in = 4096`) and retaining only `norm: F32 [out]` (or
     `F32 [E, out]`).
   - Because every row op is independent along axis `0`, `compute_dora_norm` is **0-ULP invariant**
     to the chunk size `C >= 1` on both `Device::Gpu` and `Device::Cpu`.
2. **Detached denominator (`stop_grad`, matching Liu et al. ICML 2024 §4.3 & PEFT `dora.py`) and
   zero-row guard:**
   - `raw_norm = ||W + s * B @ A||_2` (`>= +0.0_f32`) is treated as a detached constant during
     backpropagation (`stop_grad`). Forward construction, forward refresh, and dense merge
     must fail closed with `Error::InvalidArgument` on any non-finite raw norm before applying
     the zero-row guard or committing updates.
   - Real pretrained checkpoints (e.g. Qwen3.5 `linear_attn.in_proj_qkv`) may contain dead all-zero
     output rows (`raw_norm[i] == 0.0_f32`). To avoid `0.0 / 0.0 = NaN` without perturbing any
     non-zero row by an epsilon, the divisor is pinned as
     `denom = where(raw_norm == 0.0_f32, 1.0_f32, raw_norm)` in both forward application and dense
     `merge_into`.
   - At `LoraAdapter::new`, `B = +0.0`, `m` is initialized to `raw_norm` (`0.0_f32` on zero rows,
     `||dequant_f32(W)_i||_2` on non-zero rows, matching `torch.linalg.norm(W, dim=1)`), so
     `factor = div(m, denom)` is `+0.0_f32` on zero rows (`(+0.0) * (+0.0) == +0.0` / unscaled bias)
     and `1.0_f32` on non-zero rows (`0`-ULP bit-identity everywhere).
   - At `LoraAdapter::load`, `denom` is computed once from `(W, A, B, scale)`. Zero base-weight
     dequantisation occurs during inference (`generate`) or across `--accum` micro-batches.
   - At `LoraTrainer::update` (and `set_params`), `denom` is recomputed from `(W, A_new, B_new, scale)`
     before committing updated adapter weights.

### 2.3 Bias-Safe Forward, 3-D MoE Gather, and Dense `merge_into`

1. **2-D linear forward (`LoraLayer::apply(x32, base)` with `Some(dora)`):**
   Let `x_in` be `x32` (after Philox dropout when active), `h = x_in @ A^T`, `u = h @ (-B)^T`,
   `d = u * scale` (`+0.0` when `B = +0.0`), and `factor = div(m, norm)` (`1.0_f32` when `m == norm`):
   - **Unbiased (`bias = None`):**
     `y = R_{base.dtype}(mul(sub(f32(base), d), factor))`.
   - **Biased (`bias = Some(b)`, e.g. Qwen2 `q/k/v`):** `m / norm` scales `W` only, **never `bias`**.
     Using PEFT's additive-residual identity (`wx32 = sub(f32(base), f32(b))`,
     `fm1 = sub(factor, 1.0_f32)`):
     `y = R_{base.dtype}(sub(add(f32(base), mul(wx32, fm1)), mul(d, factor)))`.
   - **Zero-`B` identity (`B = +0.0, m == norm`):** `factor = 1.0_f32`, `fm1 = +0.0_f32`, `d = +0.0_f32`,
     so `y == base` **0-ULP bit-for-bit** (including `-0.0` and `bf16` biased projections).
2. **3-D packed MoE forward (`LoraLayer::apply_gathered(x32, idx, base)`):**
   `factor_all = div(m, norm)` (`F32 [E, out]`), gathered per `(token, slot)` via
   `factor = take_rows(factor_all, flatten(idx)).reshape([T, top_k, out])`, returning
   `R_{base.dtype}(mul(sub(f32(base), d), factor))`. In backward, `Prim::TakeRows` differentiates via
   deterministic serial `Prim::ScatterAddRows` (`0` atomics, `0` ULP).
3. **Dense `merge_into` / `merge_attached` & non-invertibility:**
   - On dense 2-D `[out, in]` or 3-D `Experts::Dense` `[E, out, in]` weights:
     `v = add(f32(W), mul(matmul(B, A), scale))`,
     then `raw_norm = sqrt(sum(mul(v, v), -1))`. The merge evaluates the raw norms and returns
     `Error::InvalidArgument` if any entry is non-finite or negative, before applying weight updates.
     After validation, compute `denom = where(raw_norm == 0.0_f32, 1.0_f32, raw_norm)`,
     then `W_merged = R_{dt_out}(mul(v, div(m_col, denom_col)))`, where `m_col` and `denom_col`
     append a trailing dimension of size `1`. Any bias is unscaled and cast to `target_dtype` when requested.
   - Because row L2 normalization erases pre-merge row magnitudes `||W_i||_2`, DoRA `merge_into` is
     mathematically non-invertible. There is no unmerge API.
   - Extracting a DoRA base from `Experts::Offloaded` fails closed (`from_experts_slice`):
     `offload: DoRA base-weight norm unsupported on Rung 2/3 MoE offload; use --offload none|engram`.

---

## 3. IA³ (`peft_type = "IA3"`) and Explicit `PREFIX_TUNING` Refusal

1. **Explicit `PREFIX_TUNING` refusal:**
   Loading an `adapter_config.json` with `"peft_type": "PREFIX_TUNING"` fails closed with
   `Error::Unsupported`, explicitly naming its incompatibility with recurrent `GatedDeltaNet`
   linear-attention states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots.
2. **IA³ configuration & safetensors (`crates/rustymetal/src/lora/ia3.rs`):**
   - `adapter_config.json`: `"peft_type": "IA3"`, `"target_modules"` (default
     `["k_proj", "v_proj", "down_proj"]`), `"feedforward_modules"` (default `["down_proj"]`; every
     entry must match a target or validation returns `Error::InvalidArgument`. Input scaling is
     supported for `Module::Down`, `SharedDown`, `O`, and `OutProj`. Other targeted projections
     return `Error::Unsupported` when requested for input scaling), `"init_ia3_weights"` (default `true`),
     and `"modules_to_save"`.
   - `adapter_model.safetensors`: `base_model.model.{prefix}layers.{i}.{parent}.{name}.ia3_l` (or
     `.ia3_l.weight` alias on load; `switch_mlp` `[E, ...]` or `experts.{e}` on MoE), stored in `F32`
     and initialized to `1.0_f32` when `init_ia3_weights == true` (`0.0_f32` when `false`):
     - Non-feedforward (`is_feedforward == false`): shape **`[out, 1]`** (or **`[E, out, 1]`**).
     - Feedforward (`is_feedforward == true`): shape **`[1, in]`** (or **`[E, 1, in]`**).
   - Loading evaluates the F32 vectors and `modules_to_save` masters, then returns
     `Error::Format` for NaN or either infinity with the tensor label and flat index.
     When a projection supplies both packed and per-expert vectors, the loader requires
     a complete set of experts, checks the packed vector for finiteness, then replaces it
     with the concatenated per-expert vectors in expert index order. Those vectors are
     checked as part of the final validation before installation.
3. **IA³ T2 forward & dense `merge_into`:**
   - **Output-scaled (`!is_feedforward`):** `y = R_{base.dtype}(mul(f32(base), l.reshape([out])))`
     (scaling `(x @ W^T + bias) * l`, matching PEFT `ia3/layer.py`; gathered via `take_rows` on 3-D MoE).
     Dense merge: `W_merged = R_{dt_out}(mul(f32(W), l))`, and if `bias = Some(b)`,
     `b_merged = R_{dt_out}(mul(f32(b), l.reshape([out])))`.
   - **Input-scaled (`is_feedforward`, e.g. `down_proj`):** scales the projection's **input** before
     `Linear` / `Experts`: `x_scaled = R_{x.dtype}(mul(f32(x), l.reshape([in])))`, then runs the
     projection `x_scaled @ W^T + bias` (`take_rows(l.reshape([E, in]), idx)` on 3-D MoE).
     Dense merge gives `W_merged = R_{dt_out}(mul(f32(W), l))`. A `+0.0_f32` input scale
     produces signed zeros with the sign of the corresponding finite weights. Any bias is
     unscaled and cast to `target_dtype` when requested.
   - **Unit-init identity (`l == 1.0_f32`):** Both paths satisfy `y == base` **0-ULP bit-for-bit**.

---

## 4. Low-rank delta norm and symmetric clamp

After AdamW proposes the next LoRA factors, compute the F32 Gram matrices
`G_A = A @ A^T` and `G_B = B^T @ B`. Reduce the elementwise product over both rank axes
with the fixed-tree sum, then take `abs(scale) * sqrt(max(trace, +0.0))`. Map a
negative infinite trace to positive infinity before the square root so the finite
update check also catches negative overflow. This gives the Frobenius norm of the low-rank additive delta without materializing `B @ A`. Use the
module's live forward scale (including rsLoRA and per-module rank/alpha). Row-normalized
RMS divides by `sqrt(d_out)`. Packed MoE computes both norms independently for each expert.
The two reported maxima describe the proposed factors before clamping.

An optional finite positive threshold `tau` caps the absolute or row-normalized norm.
For each matrix or expert, compute `rho = min(1, tau / max(metric, 1e-30))` and multiply both
factors by `sqrt(rho)`. The count measures matrices or experts with `rho < 1`. DoRA
recomputes its denominator from the resulting factors. The clamp leaves the AdamW
moments and proposed DoRA magnitude untouched. IA³ and full-rank saved modules are
excluded from the norm and clamp.

Both trainers evaluate the norm summaries, factors, and optimizer state in the same
update evaluation. A non-finite Frobenius maximum aborts before parameters, optimizer
state, or the dropout counter are committed. With the clamp disabled, finite updates
retain their prior loss and parameter bits (0 ULP). Trace-Gram and dense-delta norms
agree to relative error `<= 1e-5` in the fixtures, with exact positive zero for `B = 0`.
The clamp fixtures use the same relative tolerance for the resulting norm and A/B balance.

---

## 5. Test & Mutation Obligations

- **LoRA+:** `ratio == 1.0` bit-identical to baseline `LoraTrainer`; `ratio == 16.0` steps `B` at
  `16 * lr` while `A`, DoRA `m`, IA³ `l`, and `modules_to_save` masters step at `1 * lr`; `GPU == CPU`
  0-ULP; fail-closed on invalid/overflowing ratios.
- **DoRA / QDoRA:** `B = 0, m = norm` 0-ULP bit-identity across dense `bf16` (unbiased and biased),
  MLX 4-bit, GGUF (`Q8_0`/`Q4_K` and Qwen3.5 `out_tiled`), and 3-D MoE; chunk-size 0-ULP invariance
  (`CHUNK = 3` vs `256`); detached central finite-difference VJP check on `(A, B, m)`; dense
  `merge_into` parity with unmerged forward; PEFT `.lora_magnitude_vector` save/load round-trip.
- **IA³ & `PREFIX_TUNING`:** `l = 1.0` 0-ULP bit-identity on non-FFN and FFN targets (2-D & 3-D MoE);
  `GPU == CPU` 0-ULP training; dense `merge_into` parity (including biased output-scaled vs biased
  input-scaled projections); fail-closed `PREFIX_TUNING` refusal.
