# Floating-point contract: Sparse MoE Auto-Extents (`extent`)

This document specifies the floating-point, determinism, binary-format, streaming, and guard
contracts for `rustymetal extent` (`init`, `cache-teacher`, `step`, `exam`, `seal`) and virtual
MoE extent mounting (`--extent`, `--extent-dir`, `--mount-staging`). It is linked from
[FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Determinism Tiers & Scope

- **Slice 1 scope:** BF16 Cores (`LFM2-8B-A1B` and REAP `Gemma 4 26B-A4B`) with `+0` new Metal
  shaders, reusing BF16 `Matmul` / `GatherMatmul` / `geglu` / `SwiGLU` and per-layer activation
  checkpointing (`--grad-checkpoint`). Quantized Core backward (`--fast-train` T1
  `simdgroup_matrix` `dX`), Gemma 4 YOCO donor prefix caching, Qwen4 HC=4 prefix caching,
  `--allow-quant-transfer`, `extent compact`, and Metal 4 sparse IO are deferred to Slice 2/3.
- **Tier T2 (`ExecMode::Exact`, `GPU == CPU` `0-ULP` `to_bits()`):**
  - `extent cache-teacher`, `extent step` (Slice 1), `extent exam` forward passes, and local
    staging-only `imatrix` collection run strictly under `ExecMode::Exact` and
    `MatmulImpl::Exact`.
  - Refuses `ExecMode::Fast` with exit code `2` (`stderr`, no JSON receipt):
    `extent <cmd> requires ExecMode::Exact (T2)`.
  - Chunked vocabulary loss (`LOSS_CHUNK_ROWS = 128`) is bit-identical (`0-ULP`) to unchunked
    evaluation ([FP_CONTRACT_CHUNKED_LOSS.md](FP_CONTRACT_CHUNKED_LOSS.md)).
- **Tier T0 (host `f64`, cross-machine `0-ULP`):**
  - `RMTCACHE` v1 tail log-probability (`log_p_tail`), `kl65_exam_t0` 65-way KL scoring, T0
    Core-drift exit-30 guards (`kl`, `ppl_rel`, `router_tv`, `router_jaccard`, advisory
    `router_js`), and GGUF block quantization (`reference::gguf_quant::quantize`) use only owned
    `reference::rope::{exp_f64, ln_f64}`, `reference::ops::sqrt_f64`, and plain IEEE `f64`
    `+ - * /` in fixed ascending index order (no FMA, no platform libm).
  - T0 host `f64` exam/guard scalars are not claimed bit-equal to the T2 F32 training loss scalar.
- **Tier T1 (`ExecMode::Fast`, chip/OS-deterministic):**
  - Production inference (`generate`, `serve`) with mounted sealed extents and quantized `seal`
    outputs are bounded by post-seal `exam` and T0 Core-drift guards rather than `0-ULP` vs BF16
    Exact.
- **Step-0 anchor routing invariant:**
  - Across the 16 anchor probes at step 0, routed expert indices `idx` MUST be `0-ULP` identical
    to Core-only routing.
  - On `Gemma 4`, Core softmax combine weights shift slightly due to the longer denominator over
    `E_core + ΔE` logits; on `LFM2`, combine weights `s / (sum + 1e-20)` over the selected `top_k`
    experts are `0-ULP` identical when `idx` matches.

## 2. 65-Way Sparse Context-Distillation KL (`K = 64` + Explicit Tail)

The explicit 65th tail bucket prevents off-top-64 student probability mass from hiding inside a
64-way renormalization.

- **`cache-teacher` (`ExecMode::Exact`):**
  1. Compute full-vocab `F32` `log_softmax` after the model head (`Gemma 4` applies
     `softcap_f32` `C = 30.0`; `LFM2` uses raw head logits).
  2. Select the top-`64` token IDs by descending log-probability with ascending token-ID tie-break
     (`reference::moe::desc_key`, matching `docs/fp-contract/moe.md`), store `top_ids` sorted in
     ascending token-ID order (`extent/rmtc.rs`), and reject duplicate or out-of-range IDs
     (`id >= vocab_size`) with exit `2`:
     `extent cache-teacher: duplicate or out-of-range teacher token id`.
  3. Narrow each selected log-probability to IEEE `f16` RNE (`LE u16`), requiring finite values
     `<= 0.0`.
  4. On the host in T0 `f64` from the **stored** `f16` values sorted in ascending token-ID order:
     - `p_i = exp_f64(f64::from(f16_to_f32(stored_f16_i)))`
     - `sum64 = sum_{i in asc token id} p_i` (reject non-finite `sum64` with exit `2`:
       `extent cache-teacher: non-finite top-64 mass`)
     - `p_tail = 0.0` if `sum64 >= 1.0` else `1.0 - sum64`
     - `log_p_tail = f32::NEG_INFINITY` if `p_tail == 0.0` else `ln_f64(p_tail) as f32`
     - Zero epsilon is added to the simplex.
- **`step` (`F32`, chunked at `LOSS_CHUNK_ROWS = 128`):**
  1. Form `lp[0..64]` from the stored `f16` log-probs widened to `F32` in ascending token-ID
     order, with `lp[64] = log_p_tail`, then `log_p = log_softmax(lp)` (`F32`, 65-way).
  2. From student logits `z` (`F32`, after head post-processing):
     - `lse = logsumexp(z)` along vocab axis
     - `log_q_i = z[id_i] - lse` for `i in 0..64`
     - `sum_q = fixed_tree_sum(exp(log_q_i))`
     - `gap = 1.0 - sum_q`
     - `log_q_tail = log(gap)` if `gap > 0.0` else `-inf` (`gap <= 0.0` drops the 65th term and
       its gradient).
  3. Accumulate `p * (log_p - log_q)` over all 65 entries where `p = exp(log_p) > 0` (skipping
     `p == 0` and tail when `gap <= 0`). Do NOT clamp negative F32 training sums. Mean over all
     scored tokens (refuse `0` scored tokens with exit `2`: `extent step: no scored tokens`).
  4. Gradient flows through `lse` and the 64 gathered student logits (not discrete IDs), using a
     custom VJP over `LOSS_CHUNK_ROWS = 128` target rows so peak logit memory is
     `O(LOSS_CHUNK_ROWS * vocab_size)` and `0-ULP` identical to unchunked evaluation.
- **Host T0 `f64` 65-way KL (`kl65_exam_t0`) & closed-book `extent exam`:**
  - `kl65_exam_t0` (`extent/loss.rs`) evaluates the same 65-way algebra on `f64::from(z)` with
    `exp_f64` / `ln_f64` in ascending index order, clamping `KL < 0.0` to `0.0` here only.
    Mandatory adversarial invariant: adding `+10.0` to any student logit **outside** the cached
    top-64 strictly increases KL.
  - `rustymetal extent exam` (`extent/exam.rs`) runs closed-book greedy recall (`temp = 0`,
    `seed = 0`, `ExecMode::Exact`, stopping at EOS or `max_tokens`), scoring each probe via
    case-insensitive ASCII substring match against `expected.trim()` and passing iff
    `exam_score >= min_exam_score` (`0.85`) and every document's recall is `>= min_doc_recall`
    (`0.80`; else exit `20` with `failing_doc_ids`).

## 3. Pre-`top-k` LEGO Target Routing Margin Loss

- Computed on **raw pre-`top-k` `F32` router logits** `z` across `[core | sealed | open]` before
  softmax/sigmoid, `exp_probs_b`, and `top_k`:
  `L_margin = mean(relu(m - (max_{e in ΔE_open} z_e - z_(k))))`
- Pinned dyadic constants (exact `F32`):
  - `m = 0.5_f32` (`0x3f000000`)
  - `λ_margin = 0.0625_f32` (`0x3d800000`)
- `z_(k)` is the `k`-th largest value of `stop_grad(z)` across `[core | sealed | open]`.
- Ties in `max_{e in ΔE_open} z_e` select the lowest open expert ID; `relu(0)` has gradient `0`.
- `idx` has no VJP (`docs/fp-contract/moe.md`).

## 4. Total Objective & LEGO Anchor Loss

- Exact `F32` left-to-right summation order:
  `L = (((L_KL65 + λ_margin * L_margin) + L_LM) + λ_feat * L_match) + λ_router * L_router`
- Pinned dyadic defaults (exact `F32`): `λ_feat = 0.125_f32` (`0x3e000000`),
  `λ_router = 0.125_f32` (`0x3e000000`). Finite CLI overrides are echoed in the JSON receipt.
- `L_LM`: chunked next-token NLL (`LOSS_CHUNK_ROWS = 128`).
- `L_match`: MSE `mean((f32(h_s) - stop_grad(f32(h_a)))^2)` on the 16 anchor probes at
  pre-`lm_head` (`Gemma 4`: final RMSNorm before softcap; `LFM2`: `token_embd_norm`).
- `L_router`: `F32` Jensen-Shannon divergence on pre-round combine weights scattered to global
  expert IDs (unselected experts `+0.0`), `p = stop_grad(anchor)`, `m = 0.5 * (p + q)`,
  `JS = 0.5 * KL(p || m) + 0.5 * KL(q || m)` (skipping `p == 0` / `q == 0` terms).

## 5. Architecture-Specific Router, Scale & Initialization Rules

- **Global expert ID order:** `[E_core | sealed... | ΔE_open]`, `E_tot <= 4096` (`MAX_EXPERTS`)
  and `<= u16::MAX`. Lower global ID wins ties. Extents never write K/V.
- **Group-routed MoE (`n_group > 1`):** requires `ΔE % n_group == 0`; refused otherwise.
- **`Gemma 4` (`moe::route`):**
  - Pre-router projection:
    `r_in = rms_norm(f32(u), ones[D], eps) * div(1.0_f32, sqrt_f32(f32(D))) * router.scale`
    using `F32` `sqrt` then `div` (never `rsqrt`, never PLE `s_ctx`, never `f64` folded scale).
  - Open router initialization: `W = +0.0`,
    `b = median(non-selected raw core logits on 16 anchor probes) - 2.5_f32`.
    Median refuses non-finite values, sorts with `f32::total_cmp`, picks middle for odd `N`, and
    computes `((f64::from(a) + f64::from(b)) / 2.0) as f32` for even `N`.
    Refuses if `top_k >= E_core` (exit `2`:
    `extent init: top-k covers every core expert; no non-selected anchor logit`).
  - `down_exps_scale.extent` (`F32 [ΔE]`) is initialized to the Core layer's **median**
    `per_expert_scale` (refusing non-finite input with exit `2`:
    `extent init: down_exps_scale median input is non-finite`), NOT `1.0`, and applied post-merge
    as `R_dt(f32(d_exp) * s_e)`.
  - `W`, `b`, and `down_exps_scale.extent` are AdamW parameters; Core `router.scale` is frozen.
- **Open expert weight initialization (all architectures, `extent/study.rs`):**
  - `gate` and `up` (`BF16 [ΔE, I, D]`): uniform in `[-scale, scale]` where
    `scale = reference::ops::div(0.02_f32, reference::ops::sqrt(D as f32))` drawn sequentially from
    `reference::rng::Rng::new(seed)` and rounded once to `BF16`; `down` (`BF16 [ΔE, D, I]`): `+0.0`.
- **AdamW weight-decay gauge rule (all architectures):**
  - Decoupled weight decay applies `wd_mult = 0.0` to all 1D parameters (`router_b`,
    `down_exps_scale.extent`) and `wd_mult = 1.0` to all 2D/3D weights (`router_w`, `gate`, `up`,
    `down`), matching the repository optimizer gauge rule across fresh and resumed steps.
- **`LFM2-8B-A1B` (`route_v3`, `leading_dense_block_count = 2`):**
  - Refuse any target layer `< leading_dense_block_count` (exit `2`:
    `extent init: layer {i} has no router (refusing extent on a dense block)`).
  - Selection uses `top_k(sigmoid(z) + exp_probs_b)`; combine weights are `s / (sum + 1e-20)`.
  - Open router initialization from boundary selection score across 16 anchor probes:
    `boundary = min_{16 probes}(k-th selection score)`, `target = boundary - 0.0625_f32`,
    `z0 = -8.0_f32` if `target <= 0.0` else `f32(ln_f64(t) - ln_f64(1.0 - t))` where
    `t = min(f64::from(target), 1.0 - 2^-12)`. Set `W = +0.0`, `b = z0`, `exp_probs_b = +0.0`.
  - `exp_probs_b.extent` (`F32 [ΔE]`) is **off-tape and excluded from AdamW** (`grad == 0`):
    pinned at `+0.0` when `ΔE == 1`; for `ΔE > 1`, updated on the host after forward in ascending
    expert ID order:
    `b = (f64::from(b) + 0.001_f64 * sign(f64::from(top_k) / f64::from(E_concat) - f64::from(count) / f64::from(T))) as f32`.
    Non-finite output is refused without writing (exit `2`:
    `extent step: exp_probs_b update produced a non-finite bias`).

## 6. Split-Bucket Custom-VJP Backward, `RMTCACHE` v1, `RMSTREAM` v1 & Seal

- **OOB-`NaN`-safe split-bucket VJP:** All gathered MoE kernels emit canonical `NaN`
  (`0x7fc00000`) for `idx >= P.e`. For `is_ext = idx >= E_core`,
  `idx_A = where(is_ext, u32::MAX, idx)`, `idx_B = where(is_ext, idx - E_core, u32::MAX)`:
  - Forward: `y = where(is_ext, y_B, y_A)`.
  - Custom VJP: `g_A = where(is_ext, 0, g)` (`need_w = false`), `g_B = where(is_ext, g, 0)`
    (`need_w = true`), `dx = where(is_ext, dx_B, dx_A)`.
- **`RMTCACHE` v1 (`.extent.open/teacher_cache/<doc_sha256>.rmtc`):**
  `160 B` LE header (`b"RMTCACHE"`, `ver = 1`, `k_top = 64`, `rec_bytes = 392`, `vocab_size`,
  `flags` bit0=`exact`, `reserved = 0`, `seq_len: u64` `>= 2`, `sup_len: u64` `>= 1`, 32B `core_fp`,
  32B `doc_sha256`, 32B `tok_sha256`, 16B zero) -> `tokens: [u32; seq_len]` (8B pad) ->
  `sup_pos: [u32; sup_len]` (strictly asc `< seq_len - 1`, 8B pad) -> `records[sup_len]`
  (`top_ids: [u32; 64]`, `top_logprobs: [u16; 64]`, `logsumexp: f32`, `log_p_tail: f32`) ->
  `32 B` trailing SHA-256. Checked-math `file_len` validation runs before allocation.
- **`RMSTREAM` v1 (`.extent.open/prefix_stream/<key>.rmts`):**
  Write-once `0..L_start-1` (`no_grad`, T2 `Exact`) flat stream: `256 B` LE header padded to
  `16384 B` (`APFS_PAGE_SIZE`), `ChunkHeader` `64 B` padded to `256 B`
  (`METAL_BUFFER_OFFSET_ALIGN`), zero-copy `h_{L_start}` `[n_tok, hc, D]`, `tokens`, `sup_pos`,
  `RmtcRecord[n_sup]`, trailing `ChunkIndexEntry[]` + `32 B` SHA-256.
  Per-chunk token clamp aligned to `LOSS_CHUNK_ROWS = 128`:
  `chunk_max_tok = min(4096, ((half_buf_bytes - 256) / (h_tok_bytes + 400)) & !127)`.
  Epochs `1..E` read through 1 `PreadFile` (`F_NOCACHE`) into `2 x 64 MiB` `Unpooled`
  `HostMem::zeroed` (`128 MiB` total), overlapping `eval_submit` with `pread` of the next chunk.
- **Cold-extent elision & Stream #4 resident accounting:**
  Mounted sealed extents are excluded from proactive `PrefillStagingRing` prefetch during extent
  training; when `active_sealed_mask == 0`, sealed FDs issue `0` `pread` bytes. Trainable state
  remains 100% resident in unified RAM (`22 * N_bf16 + 20 * N_f32`); optimizer swapping is refused.
- **Base-vs-extent router logit temperature symmetry:**
  When mounting a BF16-trained `.extent.gguf` onto a quantized Core whose base router logits are
  cooled by `~1/s_l`, never scale `W_router_extent` alone by `s_l > 1`; either fold `R_l` alone
  at quant-transfer seal, or apply `s_l R_l` symmetrically to both base and extent `F32` router
  buffers in RAM. (In Slice 1, `extent seal --target-core <gguf>` binds `core_fingerprint_sha256`
  and matches per-`(layer, role)` GGUF quant types for `--quant auto` without folding `R_l`;
  quant-transfer `R_l` folding and `--allow-quant-transfer` are deferred to Slice 2, §1.)
- **Local `imatrix` & `--quant auto` seal:**
  Always written via `GgufWriter::new` (`general.alignment = 256`, NEVER `new_padded`). Local
  staging-only `in_sum2` `[ΔE, K]` + `counts` `[ΔE]` is accumulated under `Exact` via
  `ScatterAddRows` + `ops::add` (`count == 0` emits warning and uses unit `1.0`).
- **T0 Core-drift guards (exit `30` rollback on breach or guard `Err`, `extent/exam.rs`):**
  Evaluated over the 16 anchor probes comparing Core-only vs `[Core | Open]`: `kl` is the maximum
  per-position `reference::kl::kl_divergence_logits_t0(P_core || Q_open)`,
  `ppl_rel = (cand_ppl - base_ppl) / base_ppl` via `reference::kl::ppl_from_mean_nll_t0`, and
  `router_tv`, `router_jaccard`, and `router_js` are the means over all `(probe, target_layer, pos)`
  via `reference::kl::moe_router_drift_t0`. Equality passes; hard rollback triggers on `kl > 0.08`,
  `ppl_rel > 0.01`, `router_tv > 0.10`, `router_jaccard < 0.80`, optional `--max-router-js`
  breach, or any non-finite/zero-mass guard error. `router_js` is always computed and emitted in
  the 1-line JSON receipt.

## 7. REM Compaction (`extent compact`, Slice 2b)

Position-independent compaction of $N \ge 1$ sealed `.extent.gguf` sidecars
($E_{\text{old}}(L) = \sum_{j=0}^{N-1} \Delta E_j(L)$) into one denser `.extent.gguf`
sidecar ($1 \le M_L < E_{\text{old}}(L)$) with zero Core edits and zero sibling index remapping.

- **Pre-compaction invariants:**
  - Strict `core_fingerprint_sha256` match against the Core model; duplicate `extent.id` refused.
  - Total virtual experts $E_{\text{core}}(L) + E_{\text{old}}(L) \le \text{MAX\_EXPERTS}\ (4096)$.
  - Group-routed MoE (`n_group > 1`): both $E_{\text{old}}(L)$ and $M_L$ MUST satisfy
    $\Delta E \bmod n_{\text{group}} = 0$ (refused otherwise).
  - `NVFP4` tensors and decode-only `IQ1..3`/`TQ*` encoders are refused. Mixed-quant inputs across
    the same `(L, role)` are refused (in `--no-heal`, with
    `extent compact: --no-heal needs matching GgmlType ({a} vs {b} at blk.{l}.{role})`).
- **T2 / T0 `f64` REAP scoring & deterministic ranking:**
  - Forward activation collection runs under `ExecMode::Exact` and `MatmulImpl::Exact` (T2 `0-ULP`
    GPU == CPU), refusing `ExecMode::Fast` with exit `2`:
    `extent compact requires ExecMode::Exact (T2)`.
  - Host T0 `f64` accumulation iterates tokens $t = 0, \dots, T-1$, slots $m = 0, \dots, K-1$, and
    output channels $k = 0, \dots, D-1$ in strictly ascending order using plain IEEE-754 `f64`
    `+`, `*`, `/` and `reference::ops::sqrt_f64` only (zero FMA, zero libm):
    $$s_{t,m} = \sum_{k=0}^{D-1} (\text{f64}(y[t,m,k]) \times \text{f64}(y[t,m,k])), \quad n_{t,m} = \text{sqrt\_f64}(s_{t,m})$$
    $$c_{t,m} = ((\text{f64}(w_{\text{dt}}[t,m]) \times \text{f64}(|\text{scale}_e|)) \times n_{t,m})$$
    for every routed candidate extent expert $e = \text{idx}[t,m] - E_{\text{core}} \in [0, E_{\text{old}})$.
    Any non-finite intermediate value fails closed before committing chunk accumulators.
  - Criterion score (`reap-mean`: `wsum[e] / max(fire[e], 1)` or `reap-mass`:
    `wsum[e] / max(token_passes, 1)`) ranks candidates deterministically via
    `b.score.total_cmp(&a.score).then_with(|| a.expert.cmp(&b.expert))` (within each contiguous
    group when `n_group > 1`), then sorts surviving indices in strictly ascending order.
- **`--no-heal` (default, T0 byte-exact, `0` FP ops, `peak_metal_alloc_bytes == 0`):**
  - Slices per-expert raw payload spans `[local_e * stride .. (local_e + 1) * stride]` verbatim for
    all homogeneous non-`NVFP4` `(L, role)` tensors and `F32` control tensors without dequantizing
    or executing any floating-point operations.
  - Written atomically via `GgufWriter::new` (`general.alignment = 256`, never `new_padded`) +
    `O_NOFOLLOW` + `ReplacingFile` + `sync_all`, populating `extent.compacted_from`.
- **`--heal` (T2 `Exact` anchor-distillation + local `imatrix` + T0 exit-30 guard):**
  - Dequantizes the kept $M_L$ experts via `dequant_f32 -> BF16` and runs short `ExecMode::Exact`
    anchor-distillation against frozen `{e_1..e_N}` (65-way sparse KL + pre-head MSE + Core-anchor
    preservation, left-to-right `F32` summation, `AdamW` with `wd_mult = 0.0` on 1D controls and
    off-tape LFM2 `exp_probs_b`).
  - Collects local `ScatterAddRows` `imatrix` under `ExecMode::Exact`, encodes target `--quant`
    weights, and evaluates T0 `evaluate_core_drift_t0` on the final post-quantization compacted
    weights before publishing `--output`.
  - Any breach (`kl > 0.08`, `ppl_rel > 0.01`, `router_tv > 0.10`, `router_jaccard < 0.80`,
    optional `--max-router-js`, or guard `Err`) leaves `--output` untouched, emits
    `extent: ROLLED BACK compact (exit 30): breached [<guards>]` on `stderr`, emits the 1-line
    `rustymetal.extent/1` JSON receipt on `stdout`, and exits `30`.
  - Repeated runs produce bit-identical `.extent.gguf` output bytes (`0-ULP` SHA-256 parity).
