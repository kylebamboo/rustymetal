# Floating-point contract

This document is the single source of truth: `reference::ops` implements it, and every kernel must match
the reference built on those primitives. Every rule below was **measured** on Apple M3 Ultra (macOS 27.2.1) and verified bit-identical on Apple M4 Pro (macOS 27.0.1, `docs/fp-baselines/`), by the tests named alongside it.
If any of those tests fail after an OS, Xcode or hardware change, the bit-exactness
guarantees are void until this document has been re-checked.

## Tiers

| Tier | Guarantee | Status |
|---|---|---|
| T0 | Same input, chip and OS → same bits on every run. Host-only code with no kernel (the GGUF quantiser, the `f64` Procrustes and refusal-direction fits) is **T0 across machines**: it uses only `reference::ops` primitives, plain IEEE `f64` `+ − · /` and owned transcendentals (no FMA, no libm), so its bits are the same on every machine | required for every kernel and host fit; host fits pin 64-bit hex goldens |
| T1 | Same bits across Apple GPU generations and macOS updates | verified on M3 Ultra & M4 Pro (`docs/fp-baselines/`); re-run `fpcheck --full` on each new chip/OS |
| **T2** | GPU output == `reference` crate output, bit for bit | **the contract for every T2 kernel, library API, and training entry point** |
| T3 | Agreement within a stated tolerance with an independent approximation: every autodiff rule against central finite differences, and statistical checks of samplers | the suite's only tolerance-based tests; always alongside T2, never instead of it |

Naming note: the fast execution path below (`ExecMode::Fast`, `crates/kernels/src/msl/fast/`,
`*_t1.metal`, `CompileOptions::fast_t1()` / `CompileOptions::metal4_t1()`) is called "T1" in code and file names. It is outside T2
and is not a cross-generation guarantee in the sense of the T1 row above: it is deterministic for
a given chip, OS, and dispatch configuration (T0) and characterised empirically.

CUDA fatbin builds (`crates/kernels/build.rs`, `crates/kernels/src/cuda_embed/build_support.rs`)
compile exact sources in `crates/kernels/src/cuda/*.cu` with
`--fatbin -std=c++17 --compress-mode=size --fmad=false --ftz=true --prec-div=true --prec-sqrt=true -DRX_CUDA_EXACT=1`.
These sources carry the T2 requirement of 0 ULP (bit-for-bit) against `reference`.
Fast sources in `crates/kernels/src/cuda/fast/*.cu` compile in separate `nvcc` invocations with
`--fatbin -std=c++17 --compress-mode=size --use_fast_math -DRX_CUDA_FAST=1`.
Both tiers clear `NVCC_PREPEND_FLAGS` and `NVCC_APPEND_FLAGS` before invoking `nvcc`, emit a
`compute_80` PTX floor (`-gencode arch=compute_80,code=compute_80`) plus CUBIN targets from
`RUSTYMETAL_CUDA_ARCHS` (default `sm_80,sm_86,sm_89,sm_90,sm_120`), and forbid
`RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1` in release builds.

### CUDA Exact scope and certification

CUDA T2 requires SM80 or newer. Each admitted kernel must match the same revision of
`crates/reference` at 0 ULP, including zero signs and the canonical NaN bits in
computed output. The CUDA contracts for [core ops](fp-contract/ops.md#cuda-exact-core),
[attention](fp-contract/attention.md#cuda-exact-attention), and
[quantization](fp-contract/quant.md#cuda-exact-quantization) specify operation order
and layout admission. CUDA device and artifact certification is pending a passing
full native probe on each claimed route. Run `fpcheck --cuda-image embedded|ptx-jit|nvrtc --full`
from a clean build with a known harness commit and compiler. The embedded route
disables PTX JIT and requires the manifest to list a native CUBIN for the runtime SM.
Build with an explicit `RUSTYMETAL_CUDA_ARCHS` containing `sm_100` for SM100 embedded
certification. The default architecture list omits it. Record only observed full
passes in `docs/fp-baselines/CUDA-sm<SM>-<artifact>-<driver>.txt`.

On native CUDA, run the `rustymetal-kernels` `cuda_core` integration target with
`--features cuda`. Also run `rustymetal`'s `attention_cfg` integration target with
`--features cuda`, selecting the `cuda::` tests and
`attention_scratch::exact_decode_passes_and_fused_kernel_equal_the_cpu`.
These exercise public prefill and decode, scratch reuse, and TQ4 launch boundaries
against independent reference results.

## Dual-Mode Execution Policy (`ExecMode::Fast` vs `ExecMode::Exact`)

Production inference CLIs (`serve`, `generate`, `bench`, `bench-prefill`, `bench-decode`, `bench-long`,
`long-context`, `eval-ppl`) default to **`ExecMode::Fast`** (hardware `simdgroup_matrix` 8×8
units on Apple7+ GPUs, `math_mode(fast)`, `fp contract(on)`, plus Apple10/M5 Metal 4.0
`mpp::tensor_ops::matmul2d` in `Domain::FastM5Tensor` with `math_mode(safe)` on eligible prefill GEMMs), while **`--exact`** and **`--t2`**
route identically to **`ExecMode::Exact`** (the bit-exact T2 contract below). `bench` timing is Fast;
`bench --eval` forces **`ExecMode::Exact`**, `AttnImpl::Exact`, and `MatmulImpl::Exact` for the eval-v1
gates (timing stays Fast unless `--exact`, `--t2`, or `--cpu`).

- **Default boundary:** Library APIs (`Array`, `LlamaModel::load`, `Gguf::load_model`,
  `BertModel::load`), all training/calibration entry points (`lora-train`, `dpo-train`, `rl-train`,
  `draft-train`, `full-train`, `imatrix`), the `steer`, `abliterate`, `wsp`, `prune`, and `extent` CLIs, autodiff (`grad::value_and_grad`),
  and the entire T2 test suite stay strictly on **`ExecMode::Exact` (T2)** by default; `--cpu`
  always runs exact. Autodiff and training refuse `ExecMode::Fast`, with explicit GPU-only T1
  training boundaries: opt-in `extent step --fast-train` (accelerating `Q4_K`/`Q4_0`/`MXFP4` `dX`
  VJPs via `Prim::FastGgufMatmulT` / `Prim::FastGatherGgufMatmulT` while keeping prefix caching,
  anchor baselines, exam, and T0 drift guards strictly `Exact`/`T0`; see
  [FP_CONTRACT_EXTENT.md](FP_CONTRACT_EXTENT.md#1-determinism-tiers--scope)) and online rollouts in
  `dpo-train --loss vfdpo` and `rl-train` (GS-CISPO)
  on macOS GPU (where fresh GPU runs default to `fast-native-kv-v1`, entering `FastRolloutGuard`
  with tracing disabled and M5 tensor ops off solely during online rollout emission and restoring
  Exact before learner scoring, reference scoring, and VJP replay; `--exact-rollouts` or
  `--cpu` selects a compatible `exact-cacheless-prefix-v1` schedule, while resuming an existing
  Fast checkpoint with `--exact-rollouts` or `--cpu` fails closed as a saved schedule mismatch; see
  [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md)). `prune` `reap-collect`, `width-ridge` and `fold-gates`
  require Exact execution. `wsp` loads Exact and its probes force Exact matmul and attention even if the model is Fast.
- **What Fast changes:** dense / GGUF / MoE matmuls and flash attention on `simdgroup_matrix`
  (several with `half` operand tiles), plus split-K decode kernels (MLA, QSA, flash decode,
  `decode_pv_splitk_t1.metal`) and dual-path relative-position + zero-sink decode (`rel_sink_attn_t1.metal`:
  `Tq >= 16` tile prefill and head-grouped `Tq <= 4` decode; `rel_sink_decode_row_t1.metal`: row-granular
  `Tq <= 4` decode; `D` in {64, 128, 256}), and a one-row decode matvec (`dense_mv_t1.metal`: f16 / bf16 / f32 operands plus
  mixed `F32 × F16/BF16 -> F32` weights `t1_dense_mv_nc_f32_w16` / `t1_dense_mv_nc_f32_wbf16` that widen 16-bit weights
  per-element to `f32` in registers for 0-ULP parity with F32-widened weights; N-contiguous B such as the absorbed MLA
  `W_uk` / `W_uv` runs 128-col/TG `NSG=8` `t1_dense_mv_nc_*`, or narrow (N <= 640) K-contiguous B such as MoE routers;
  K is reduced across simdgroups and lanes in a fixed but reordered split reduction, so results differ from Exact in the
  last bits, instead of the sequential K chain). The same `dense_mv_t1.metal` file adds a multi-row, K-parallel
  dense GEMV for `M in 2..=8` (`t1_dense_mv_kc_m4_*` for `M in 2..=4`, `t1_dense_mv_kc_m8_*` for `M in 5..=8`): a
  K-contiguous B (`b_rs == 1`, `K % 8 == 0`, 4-aligned strides/offsets, same f16 / bf16 / f32 operand pairs and 5
  dtype tags), BN = 8 columns per threadgroup, 4 simdgroups x 32 lanes (128 threads), one weight `vec4` load shared
  across up to `MR` activation rows, zero threadgroup memory/barriers; dispatched `(ceil(N / 8), 1, batch)`
  before the GEMM paths, and yielding to `t1_dense_mm16_sk` only when `M >= 4`, `ceil(N / 8) * batch < 32` and
  `K >= 2048` (`MV_MR_SPLITK_MAX_TGS` / `MV_MR_SPLITK_MIN_K`). T2 has no split-K except the pinned-segment definitions (quantised
  matmuls, and dense matmuls under the opt-in `--matmul split-k`), and no floating-point atomics.
  Fast prefill GEMMs with `32 < M <= 1024` can use split-K `mm16_sk` on narrow
  outputs. The coarse `64 × 64` tile limit across the batch is inclusive at 64
  for GGUF (`K >= 4096`) and exclusive for dense float (`K >= 1024`).
  These kernels use
  f32 partials and a fixed-order reduction (same f32 accumulation and operand staging as the tile kernels, partial sums
  of K slices): the K order differs from Exact, GPU against CPU is not bit-equal there, and a model that amplifies
  reordering (Qwen4: 12-chunk KLD 0.01 from Exact either way) moves within that noise. Measured in
  [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md#qwen4-prefill-qwen35-35b-a3b-style-hybrid-december-2026).
  The MLA decode on `tq in 1..=4` (`mla_decode_mm_t1.metal`, December 2026) is a `simdgroup_matrix` kernel flattening
  contiguous `(h, qi)` rows (`r = h * tq + qi`, whole-head scratch chunks) into 8-row tiles over grid
  `(ceil(H * tq / 8), splits, B)` so rows in a tile share latent loads: the query stays float, the staged latent rows keep the latent's own type (half for an f16 latent, bfloat for a
  bf16 latent, which needs Apple9+; nothing is narrowed, so values outside the half range stay finite), scores and the output accumulate in float,
  scores are summed across simdgroups in a fixed order and keys are consumed in 32-key blocks, so its bits differ
  from the scalar split-K kernel and from Exact (deterministic: fixed order, no atomics). For causal multi-query verify
  (`tq in 2..=4`), a 2-phase causal split runs the unmasked `simdgroup_matrix` loop over common keys `[k_lo, min(k_hi, offset + 1))`
  (leaving `tq == 1` bit-identical) followed by a post-store `<= 3`-key diagonal epilogue over `[max(k_lo, offset + 1), k_hi)`
  so masked causal keys never enter `Q·K` or `P·V` (exact causal NaN isolation). Tolerance tests against the
  Exact tier: `tests/attention_fast/mla_decode_splitk.rs` and `tests/single_pass_verify_kv.rs`. It needs a f16 / bf16 latent, `dk` and `dv` multiples of 64 with `dk <= 576`, a latent element offset `kv_off % 8 == 0`, and at least 4096 visible keys (the default of `MIN_KEYS`, where `k_end = min(tk, offset + tq)` for causal), so an eligible decode can change
  kernel and last bits at that boundary. Fast MLA queries with `5 <= tq < 16` (or ineligible `1..=4` calls) use `t1_attn_mla_splitk`.
  Starting at `tq == 16`, the Q-tiled MLA prefill path takes precedence when `dk <= 576` and the GPU supports
  `simdgroup_f16_f32`. A verify row can differ in the last bits from the same token decoded alone.
  Speculative acceptance compares the target's verify logits with the draft (`spec.rs`, `serve`). The logprob
  paths read the logits of the pass that produced the token. `RUSTYMETAL_MLA_SCALAR=1` forces split-K for Fast MLA decode.
  `RUSTYMETAL_MLA_MM_MIN_KEYS` overrides the 4096-key floor with a minimum of 1. Both knobs are read once per process.
  For symmetric Fast flash with supported head dims, T1 split-K decode is eligible from
  the first key through 15 query rows. Dense ungated calls with `2 <= tq <= 15`
  can use [multi-query flash decode](fp-contract/attention.md#fast-multi-query-flash-decode).
  At 16 rows the symmetric encoder can still use single-query-per-group decode when prefill
  would launch fewer than 64 threadgroups. Q8's packed entry point caps calls at 15 rows.
  [T1 causal bounds](FP_CONTRACT_FLASH_KV.md#fast-split-k-flashdecoding-bounds) ·
  [Fast paged dense attention](fp-contract/kvcache.md#fast-paged-dense-attention) ·
  [Fast sealed-page routing and moments](fp-contract/kvcache.md#fast-sealed-page-routing-and-moments) ·
  [Fast paged quantized attention](FP_CONTRACT_TQ4.md#fast-paged-quantized-attention) ·
  [Classic absorbed MLA sparse KV](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)
  (`Prim::MlaDyadicSeal` and the sparse `Prim::FastMlaAttention` overload in `Domain::FastAttn`,
  `<= 16 KiB` static threadgroup memory)
- **Fast dispatch thresholds:** `T1Thresholds` is a validated tuple. A thread-local `T1ThresholdsGuard`
  takes precedence over the atomic process default and restores the prior scope on drop.
  `ExecMode::Exact` uses fixed schedules. Fast decoder serving binds per-model
  thresholds for setup and coordinator work. Fast generation binds them for the
  command. See [tune profile matching and fallback](SERVE_TUNING.md#tier-t1-tune-profile).
  The same tuple controls eligible dense and GGUF tiling, the
  [Fast GGUF MoE bucket crossover](fp-contract/moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only), and the
  [Fast flash decode split count](fp-contract/attention.md#fast-flash-decode-split-count).

  | Field | Default | Inclusive range |
  |---|---:|---:|
  | `t1_gemm_min_m` | 8 | 5–16 |
  | `t1_gemm_mm64_min_m` | 32 | 24–64 |
  | `t1_gguf_act_mm64_min_rows` | 32 | 24–64 |
  | `t1_moe_mm_min_rows` | 32 | 4–32 |
  | `flash_decode_splitk_target_tgs` | 256 | 128–512 |
  | `slc_strip_budget_mib` | 0 | 0–0 |

  The runtime packs `t1_moe_mm_min_rows` into bits 56–63 of the atomic T1 tuple.
  A schema-v2 profile that omits the field uses 32.

  In the eligible dense tiled path, `M` must reach `t1_gemm_min_m`. After split-K, the
  single-dispatch path checks `Domain::FastM5Tensor` (`try_encode_dense_gpu`) when active
  before falling through to `simdgroup_matrix`, which selects `t1_dense_mm16` through 16 rows,
  `t1_dense_mm32` below `t1_gemm_mm64_min_m`, and `t1_dense_mm64` from that threshold. Earlier
  matvec and split-K paths have their own gates.

  For eligible GGUF dispatch, the GEMM predicate is `M >= t1_gemm_min_m || M > 7`.
  By default, the explicit [tuning command](SERVE_TUNING.md#generating-a-tune-profile)
  runs bounded Fast GPU checkpoint calibration (`UnifiedProfileStore`, `schema_version: 1`
  under `$XDG_CACHE_HOME/rustymetal/profiles/<fingerprint>.json`): a `60 ms` schedule probe
  across up to 4 unique shapes per lever (`> 10%` separation over `t1_moe_mm_min_rows`
  `4` vs `32`, `t1_gemm_min_m` `5` vs `16` at `M = 6` GGUF / `M = 8` dense, and
  `t1_gemm_mm64_min_m` / `t1_gguf_act_mm64_min_rows` `24` vs `64` at `M = 32`) followed by
  [checkpoint profile KV calibration](fp-contract/kvcache.md#checkpoint-profile-kv-calibration).
  With legacy flags (`--out`, `--ledger`, `--steps`, `--long-ctx`, `--triplets`, `--seed`,
  `--ctx`, `--ctx-size`, or `--profile`), it runs the legacy A–B–A hill-climber writing
  schema-v2 `tune_profile.json`, including a six-token prefill and `t1_gemm_min_m`
  values `5` and `8` for GGUF:
  each candidate is compared with the current configuration in matched A–B–A triplets where
  both primary throughput ratios have 2.5th-percentile bootstrap bounds strictly
  above 1.0, secondary geometric mean ratios are at least 0.97 against both controls,
  and held-out triplets plus quality gates precede promotion (first greedy divergence
  gated at an inclusive 0.025 nats using the T0 host-`f64` log-probability gap on baseline logits).
- **Fast Q4_K decode:** Single-token decode (dense `gguf_q4k_t1.metal` and MoE `moe_q4k_t1.metal`) uses the 8-lanes/SB
  (`sb = lane >> 3; sb += 4u`) localized per-super-block regrouped sequence
  (`d*(sc0*dot_lo + sc1*dot_hi) - dmin*(m0*x_sum_lo + m1*x_sum_hi)` in `f32`, pairwise 16-elem dots/sums,
  ascending `sb`, fixed 32-lane `simd_sum`, single `t1_from_f32<T>`), with cancellation bound
  `|Δ_row| <= 8 * 2^-23 * ΣM_g` and 0-ULP schedule/batch/slice/dense-vs-MoE invariance:
  [fp-contract/fast_q4k.md](fp-contract/fast_q4k.md).
  Fast `M == 1` GGUF matmul+residual fusion (`Prim::FastGgufMatmulAdd`, strict 0-ULP vs unfused Fast via explicit
  `R_dt(acc)` boundary + `rx_f32_to_bf16` final BF16 store), MLA latent KV prep (`Prim::FastMlaKvPrep`), MoE
  sigmoid combine+shared+residual (`Prim::FastMoeCombineSigmoid` `has_sh`/`has_res`, `t1_moe_combine_sigmoid_add`,
  strict 0-ULP vs unfused `FastMoeCombineSigmoid` + `Add`), and zero-SRAM fused per-head QK-RMSNorm (+ optional
  weightless unit V-RMSNorm) + RoPE + `[B, T, H, D] -> [B, H, T, D]` transpose (`Prim::FastQkvRmsNormRope`,
  `t1_qkv_rms_norm_rope_<dt>_<wt>` in `qkv_norm_rope_t1.metal`, `(dt, wt) in {f32, f16, bf16}^2`, even `D <= 512`,
  partial `rope_dim <= D`, split-half or interleaved pairs in-register under `#pragma METAL fp math_mode(safe)` and
  `#pragma METAL fp contract(off)`; model call sites in `nn/model.rs` and `gemma4.rs` gate dispatch on
  `T >= 2` (`T1_QKV_NORM_ROPE_MIN_T = 2`), falling back at `T < 2` to unfused `RmsNorm + [Alias] + Rope [+ Cast]`,
  while direct `try_fast_qkv_rms_norm_rope` still accepts `T >= 1`). Q/K round to the activation dtype before
  rotation. Raw V transpose copies the input bits. The
  [QKV fusion contract](fp-contract/attention.md#fast-qkv-rmsnorm-rope-and-transpose)
  specifies the NaN/Inf handling, model dispatch gates, and parity tolerances.
  The matmul-add contract is in [fp-contract/fast_matmul_add_and_glm4.md](fp-contract/fast_matmul_add_and_glm4.md).
- **Mechanical shader & archive isolation:** All T1 shaders live under
  `crates/kernels/src/msl/fast/` (`prelude_t1.metal`, `prelude_m5_tensor_t1.metal`, `dense_matmul_t1.metal`,
  `m5_dense_matmul_t1.metal`, `m5_gguf_mm_t1.metal`, `m5_fp4_mm_t1.metal`,
  `gguf_policies_t1.metal`, `gguf_deq_tile_t1.metal`, `gguf_deq_t_t1.metal`, `gguf_mm_t1.metal`, `gguf_mm_t_t1.metal`, `gguf_mm64_t1.metal`, `gguf_q4k_t1.metal`,
  `gguf_q80_t1.metal`, `gguf_nvfp4_t1.metal`, `gguf_fp4_t1.metal`,
  `moe_mm_t1.metal`, `moe_mm_t_t1.metal`, `moe_mm16_t1.metal`, `moe_perm_t1.metal`, `moe_q4k_t1.metal`, `moe_route_partition_t1.metal`, `flash_attn_t1.metal`, `flash_attn_wide_t1.metal`, `flash_attn_mla_t1.metal`,
  `flash_decode_q8_affine_t1.metal`, `flash_decode_t1.metal`, `flash_decode_batch_t1.metal`, `flash_decode_paged_t1.metal`, `flash_attn_paged_t1.metal`, `flash_attn_paged_wide_t1.metal`, `flash_decode_mq_t1.metal`, `radix_trunk_t1.metal`, `flash_decode_tq4_t1.metal`, `flash_decode_sealed_tq4_t1.metal`, `flash_decode_dyadic_tq4_t1.metal`, `paged_dyadic_route_t1.metal`, `flash_decode_paged_sealed_tq4_t1.metal`, `flash_prefill_tq4_t1.metal`, `decode_pv_splitk_t1.metal`, `rel_sink_attn_t1.metal`, `rel_sink_decode_row_t1.metal`, `qkv_norm_rope_t1.metal`, `mla_dyadic_route_t1.metal`, `mla_dyadic_attn_t1.metal`, `lora_moe_t1.metal` (+ `step_control.h`), and the other attention shaders),
  compile with `CompileOptions::fast_t1()` into isolated `.metallib` archives tagged
  `|v3.2-fast-t1-s8|` (or `CompileOptions::metal4_t1()` / `|v4.0-m5-tensor-t1-s8|` for `Domain::FastM5Tensor`; `Domain::LoraMoe` compiles `lora_moe_t1.metal` + `step_control.h` with `msl/prelude.metal` + `msl/dtype.metal` under `CompileOptions::bit_exact()` for safe-math DAZ/FTZ and canonical NaN parity),
  and are mechanically barred from T2 sources by
  `crates/policy/tests/t1_isolation.rs` (`t1_t2_msl_isolation`).
- **Apple M5 Metal 4.0 T1 tensor-ops backend (`Domain::FastM5Tensor`, `m5_dense_matmul_t1.metal`, `m5_gguf_mm_t1.metal`, `m5_fp4_mm_t1.metal`):**
  Lazy Metal 4.0 (`LanguageVersion::V4_0`, `MathMode::Safe`, `precise = true`, `#pragma METAL fp math_mode(safe)`,
  archive tag `|v4.0-m5-tensor-t1-s8|`) `mpp::tensor_ops::matmul2d` (`64 × 64` for dense / Phase-1 GGUF and `32 × 64` / `32 × 32`
  for Phase-2 FP4/ternary dense & MoE, `execution_simdgroups<4>`, 128 threads/TG,
  `relaxed_precision = false`, `f32` accumulation) for `ExecMode::Fast` ONLY — zero impact on T2 `ExecMode::Exact` or M1–M4 compile cost.
  - *Activation precedence:* `RUSTYMETAL_NO_M5_TENSOR=1` (disabled, even on M5) > `RUSTYMETAL_FORCE_M5_TENSOR=1`
    (forced on whenever `ctx.caps.metal4` is true; fails closed on any pipeline error without silent fallback) >
    default opportunistic auto-enable iff `ctx.caps.metal4_tensor` (`GpuFamily::Apple10 && GpuFamily::Metal4`).
    Both environment variables are read once per process (`OnceLock`, matching `"1"`).
    In opportunistic mode only, a pipeline creation failure latches a process-wide fallback flag (logging once to stderr)
    and routes cleanly to `simdgroup_matrix`.
  - *Dense prefill (`t1_m5_dense_mm64_{nn,nt}_{f16,bf16,f32,f16_f32,bf16_f32}`):* evaluated on the single-dispatch
    tiled path after earlier split-K selection (split-K may still return first on eligible shapes, including under
    `RUSTYMETAL_FORCE_M5_TENSOR=1`), for `M >= 32, N >= 32, K >= 32` (`M, N, K <= i32::MAX`, `batch >= 1`), `a_cs == 1`, `b_cs == 1` (`nn`) or `b_rs == 1`
    (`nt`), contiguous non-aliasing `C` (read-only `A == B` self-products remain eligible), and verified `i32` tile-anchored stride spans (`63 * stride + 63 <= i32::MAX`
    and K-span safe) over tile-anchored 64-bit `ulong` `tensor_inline` views. Epilogue uses `0 B` extra threadgroup
    memory (`cT.store(tC)` for `float`, direct register drain via `t1_from_f32<Out>` for `half`/`bfloat`). Parity
    tuples below are `(absolute, relative)` bounds on finite outputs (`|got - want| <= abs + rel * |want|`). Dense
    `F32 × F32` uses `relaxed_precision = false` and is verified at `(1e-4, 2e-4)` vs T2 Exact including bidirectional
    high-mantissa-sensitivity cancellation inputs on both `NN` and `NT` (`F16 (5e-3, 5e-3)`, `BF16 (2e-2, 2e-2)`).
  - *GGUF prefill (`t1_m5_gguf_mm64_{q4_0,q4_k,q5_k,q6_k,q8_0}_{f16,bf16,f32}`):* evaluated on the single-dispatch
    tiled path after earlier split-K selection (split-K may still return first on eligible shapes, including under
    `RUSTYMETAL_FORCE_M5_TENSOR=1`), for `M >= 32`, `N >= 1`, `K >= 32`, `K % 32 == 0` (`M, N, K <= i32::MAX`, `batch >= 1`), contiguous `C` non-aliasing `A`, `QS`, or `MT`, and
    `i32`-tile-stride-safe operands. Reuses `T1DeqDispatch` (`gguf_deq_tile_t1.metal` unmodified) with homogeneous
    `half` staging (`As[64][40]` + `Bs[64][40]` = `10,240 B`, `3` TGs/core), 2× K-loop threadgroup barriers, tail
    zero-fill against stale NaNs, and `0 B` extra epilogue SRAM; `(absolute, relative)` parity vs T2 Exact on finite
    outputs: `F32/F16 (1.5e-2, 5e-3)`, `BF16 (3.5e-2, 2.5e-2)`.
  - *FP4 / Ternary dense prefill & grouped MoE (`m5_fp4_mm_t1.metal`, `t1_m5_fp4_mm32_*`, `t1_m5_moe_fp4_mm32[_act]_*`):*
    extends lazy `Domain::FastM5Tensor` (`#if __METAL_VERSION__ >= 400`, `LanguageVersion::V4_0`, `MathMode::Safe`) to
    `MXFP4`, `NVFP4`, `Q2_0`, `TQ1_0`, and `TQ2_0` for dense prefill (evaluated on the single-dispatch tiled path after
    split-K selection, for `M >= 16`, `N >= 1`, `K >= 32`, `K % block_elems == 0`, `M, N, K <= i32::MAX`, `batch >= 1`,
    contiguous non-aliasing `C`, `i32`-tile-stride-safe, `BM = 32, BN = 64, BK = 32`, `7,936 B <= 12 KiB` static SRAM)
    and dual-bucket heavy grouped MoE (`plain` `32 × 64` with `P.aux == 0` and fused `gate + up + SwiGLU|GeGLU` `32 × 32`
    with `P.aux <= 1`, `8,320 B <= 12 KiB` static SRAM, `0 B` extra epilogue SRAM via direct `cooperative_tensor<float>`
    drain, `ulong` pointer offsets, single unified `matmul2d` op selected via `Pol::PER_TILE_E8M0`). `MXFP4` uses the
    FTZ-safe branchless `half2` `2^-15`-scaled E2M1 bit-pack (preserving `0x0200` `±0.5` under `MathMode::Safe`) with
    per-K-tile FP32 `E8M0` scaling across `e <= 240`, `241..254`, and `255` (`K = 2880` safe); `NVFP4` widens
    `half2 -> float2` before multiplying the per-16 `UE4M3` scale into normal `half` range and hoists `row_s2` to the
    post-`matmul2d` FP32 epilogue.
  - *Repeat determinism & verification:* `0 ULP` (`to_bits()`) T0 repeat determinism on the same chip, OS, and dispatch
    configuration across all 10 dense (`NN`/`NT` × 5 dtype pairs), 15 Phase-1 GGUF, and Phase-2 FP4/ternary
    specializations (15 dense `{F16, BF16, F32}` + 10 grouped MoE plain `{F16, F32}` 5× repeat & parity, 10 grouped MoE
    SwiGLU/GeGLU `{F16, F32}` parity, and `<= 12 KiB` static SRAM across all 45 Phase-2 PSOs), NaN guard-band isolation,
    T2 Exact isolation, and guard checks verified in `crates/rustymetal/tests/fast_m5_tensor.rs`; `spillcheck` audits all
    45 Phase-2 PSOs on `metal4_tensor` hosts (`crates/kernels/src/bin/spillcheck.rs`).
- **Fast dense GGUF `mm32` prefill (`gguf_mm_t1.metal`):** The `32 × 64` tile uses
  `BK = 32`, 128 threads, and 7,680 B of static threadgroup SRAM. Four simdgroups
  drain two `8 × 32` strips each through scratch that aliases the staging arrays.
  [GGUF `mm32` contract](fp-contract/quant.md#t1-dense-gguf-mm32-prefill)
- **Fast dense GGUF `mm64` (`BK = 32`) and fused `mm64_act` prefill (`gguf_mm64_t1.metal`):**
  For eligible tiled Fast dense GGUF matmuls, split-K has first priority, followed by
  `Domain::FastM5Tensor` (`t1_m5_gguf_mm64_*` for `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` at `M >= 32`, or
  `t1_m5_fp4_mm32_*` for `MXFP4`/`NVFP4`/`Q2_0`/`TQ1_0`/`TQ2_0` at `M >= 16`) when active on eligible shapes. Otherwise, from
  `t1_gemm_mm64_min_m` rows (32 by default), the single-dispatch `simdgroup_matrix` path uses `mm32`
  for F16 or BF16 output with 1–512 batch-inclusive `64 × 64` tiles and `mm64`
  for the remaining shapes.
  The kernel runs `BM=64, BN=64, BK=32, NSG=4` with 128 threads, 10,240 B of unioned SRAM, and two
  warp-local `16×32` epilogue passes. Eligible `FastGgufAct` dispatches route `M = 1..=4`
  to `qmv_act`, then to `t1_gguf_mm16_act` below `t1_gguf_act_mm64_min_rows`
  and `t1_gguf_mm64_act` at or above it (32 rows by default).
  Both tiled activation kernels require `simdgroup_f16_f32`. The fused `mm64_act` uses
  `BM=64, BN=32` gate+up, `BK=32, NSG=4`, 10,240 B of unioned SRAM, and two warp-local
  `8×32` passes. It applies fast SwiGLU/GeGLU to the unrounded `f32` gate sum and multiplies
  by the unrounded `f32` up sum before a single narrowing store.
  [fp-contract/quant.md](fp-contract/quant.md#t1-dense-gguf-mm64-and-fused-mm64_act-prefill).
- **Fast MoE dual-bucket `QMV <-> QMM` crossover (`moe_route_partition_t1.metal`, `moe/crossover.rs`):**
  Bucketed T1 GGUF MoE (`Prim::FastGatherGgufMatmul`, `Prim::FastGatherGgufClampedRelu2`, `Prim::FastGatherGgufAct`
  with `simdgroup_f16_f32` and `K % 32 == 0`) uses static deterministic crossover `m_cross` driven by
  `active_t1_thresholds()` (`t1_moe_mm_min_rows`, tuned offline by `rustymetal tune` and reset by `--no-tune-profile`;
  no runtime GPU micro-probe): default `m_cross = 4` on `Apple10` (`caps.metal4_tensor && !RUSTYMETAL_NO_M5_TENSOR=1`),
  `m_cross = 8` on `Apple7..Apple9`, or explicit `t1_moe_mm_min_rows` when customized. Rows below `m_cross` (or below
  the bucket entry threshold) stay on direct unbucketed QMV; eligible bucketed calls run `t1_moe_route_partition[_sram]`
  to partition active experts into cold tail (`0 < m_exp < m_cross` -> indirect `t1_moe_gguf_bucket_qmv[_act]`) and hot
  heavy (`m_exp >= m_cross` -> indirect tiled `mm16`/`mm32`/`mm64` or `Apple10` M5 `t1_m5_moe_fp4_mm32[_act]`) in ONE
  `MTLComputeCommandEncoder` (`0` CPU readback, `0` CB splits, empty bucket `(0, 0, 0)` no-op grid). Repeat runs are
  `0-ULP` bit-identical (`5/5` runs); dual-bucket matches pure-QMV and pure-QMM within `<= 1e-4` (`F32`) / `<= 1e-3` (`F16`)
  on finite well-conditioned inputs. [Dual-bucket contract](fp-contract/moe.md#zero-sync-dual-bucket-moe-qmv--qmm-crossover-and-m5-w4a16-heavy-bucket-t1-only).
- **Fast MoE `mm16` / fused `mm16_act` & permuted combine prefill (`moe_mm16_t1.metal`, `moe_perm_t1.metal`):** Bucketed T1 GGUF MoE prefill
  (`rows >= t1_moe_mm_min_rows && (rows > 48 || rows.saturating_mul(4) >= E)`) stages activations
  and GGUF weights in `half` and accumulates `f32` across ascending `BK=32` slices. The standalone
  GGUF tiled path selects tile height `mm16` through `E * 32` rows, `mm32` through `E * 256` rows, and `mm64`
  above that. With `simdgroup_f16_f32` and `K % 32 == 0`, the dual-bucket partitioner above
  (`t1_moe_route_partition[_sram]`) takes precedence for `FastGatherGgufMatmul`, `FastGatherGgufClampedRelu2`,
  and `FastGatherGgufAct`; the single-bucket `rows <= E * 4` bucketed QMV path applies when `!simdgroup_f16_f32`
  or on non-dual-bucket fused bias/OAI ops. The fused kernel
  activates the unrounded `f32` gate sum and multiplies it by the unrounded `f32` up sum before one
  vec4/scalar store. The standalone kernel keeps the `len < 4`
  register-dot path. For layer-level `SparseMoe` and `Gemma4MoeBranch` prefill (`M >= 16`, `rows > E * 4`,
  `mm == mm_down == Fast`, `!reap_collect`, `!sigmoid_pre_input`), `Prim::FastMoePermGguf` gathers `X`
  once into bucket-contiguous `half` `X_perm` while writing `inv_perm[order[p]] = p` into a separate T1
  scratch buffer (leaving `moe_bucket` / `moe_bucket_sram` unchanged for T2), runs `t1_moe_gguf_mm16_act_perm`
  (`half` `A_perm`) and `t1_moe_gguf_mm16_perm` (`T` `Y_perm`), and finishes with coalesced `inv_perm`
  weighted combine (`t1_moe_combine_perm[_sigmoid]`, fusing `w_route * down_exps_scale` on Gemma 4 and
  optional `+ sh + res`). All paths write canonical OOB qNaN (`e >= P.e`) before weight loads and keep
  standalone `FastGatherGgufAct`/`Matmul` ops unpermuted.
  [Standalone MoE kernels](fp-contract/moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only).
  [Permuted MoE contract](fp-contract/moe.md#fast-permuted-x_perm---a_perm---y_perm---inv_perm-combine-t1-only).
- **CUDA Architecture-Suffixed Fast GEMM (`sm_90a` / `sm_100a` / `sm_120a`, T1 only):**
  Dedicated `ExecMode::Fast` suffix dispatch (`wgmma.mma_async` on `sm_90a`, `tcgen05.mma` + TMEM
  on `sm_100a`, warp `mma.sync` on `sm_120a`; `cluster = 1`, multicast OFF, swizzle OFF in
  baseline) behind a strict `ExecMode::Exact` firewall (Exact branches before Fast caps, registry,
  manifest, or cache and never inherits Fast Blackwell `12.8` / PTX `8.7` floors). Qualification-only
  on contiguous row-major dense `F16 × F16 -> F16` (`|got - ref| <= 5e-3 + 5e-3 * |ref|`, `0 ULP`
  repeat determinism) until a matching portable CUDA Fast warp-MMA baseline demonstrates `>= 10%`
  paired median GPU-time payback: [fp-contract/cuda-fast.md](fp-contract/cuda-fast.md#2-architecture-suffixed-fast-gemm-contract-table).
- **Measured quality (`Qwen3-8B Q4_K_M`, 1,020 tokens):** `|ΔPPL| = 0.00034`, full-vocab mean
  `KLD = 7.24e-7`, `100.000%` top-1 token match vs `--exact`, with `1.36×–1.56×` GPU prefill speedup.

## Compilation (enforced by `CompileOptions::bit_exact()` + `msl/prelude.metal`)

- `MTLCompileOptions.mathMode = Safe`
- `MTLCompileOptions.mathFloatingPointFunctions = Precise`
- `languageVersion = 3.2` (pinned)
- `#pragma METAL fp math_mode(safe)`
- `#pragma METAL fp contract(off)` — **required**. Without it the compiler fused `x*z+x` into
  an FMA for 35% of the inputs (`fp_probe::contraction_is_off`).
- Shaders are compiled at runtime by the OS compiler (`newLibraryWithSource`); no Xcode toolchain is needed.

## f32 arithmetic semantics (`reference::ops`)

| Rule | Evidence |
|---|---|
| `+ - * / sqrt fma` are IEEE-754 round-to-nearest-even | `fp_probe::arithmetic_matches_reference_ops` (1M mixed inputs each) |
| **DAZ**: subnormal inputs read as a zero of the same sign | same |
| **FTZ, tininess detected *before* rounding**: if the exact result's magnitude is below 2^-126, the result is a signed zero, even when IEEE rounding would round it up to 2^-126 | `fp_probe::ftz_tininess_is_detected_before_rounding` (a model that rounds first and then flushes is wrong in 32 mul cases and 132 fma cases, the fma ones including cancellations `a*b + c` that land near 2^-126) |
| `sqrt` correctly rounded, all 2^32 inputs | `probe::exhaustive` (`fpcheck --full`) |
| `/` correctly rounded: all 2^32 f16-valued pairs, plus 16M random pairs near the overflow/underflow extremes | `probe::exhaustive` (`fpcheck --full`) |
| `rsqrt` correctly rounded, all 2^32 inputs (MSL does not promise this; it was measured) | `probe::exhaustive` (`fpcheck --full`) |

Consequence: a reference op may use **only** `reference::ops::{add, sub, mul, div, sqrt, rsqrt, fma, rint, round}`
plus exact operations (comparisons, bit manipulation, exact int↔float conversions). Raw f32 `+`/`*` in
reference code is a bug, because it keeps subnormals that the GPU flushes.

## NaN

Owned kernels are compared on exact bits, including NaN; hardware probes accept any NaN. Every kernel stores the canonical NaN: f32 `0x7fc00000`, f16 `0x7e00`, bf16 `0x7fc0`. NaN payload propagation
is hardware-defined, so it is never part of the contract.

## Transcendentals

Never use `metal::exp`, `precise::exp` and similar, or `f32::exp` and similar. Every transcendental is
owned: written in `reference/src/math.rs` and mirrored line for line in `kernels/src/msl/math.metal`.
- `exp_f32`: all 2^32 inputs are bit-identical between GPU and reference (`probe::exhaustive`,
  about 5 s); accuracy is ≤ 3 ULP across the normal output range.
- `log_f32`: the musl/fdlibm `logf` reduction and polynomial as an exact op sequence (separate
  roundings, no fma; see `reference/src/math.rs`). Subnormal inputs flush to ±0 (as GPU arithmetic
  does), so they give -inf; x < 0 gives NaN. All 2^32 inputs are bit-identical GPU vs reference
  (fpcheck --full; all f16 and bf16 inputs in the fast check). Accuracy is ≤ 1 ULP for every normal
  positive input (checked exhaustively).
- `sqrt`, `rsqrt` elementwise are the hardware instructions, correctly rounded under the FTZ model:
  measured over all 2^32 inputs. They are not owned code, so any chip or OS change shows up in fpcheck.
- `logsumexp(x)` = `m + log(sum(exp(x - m)))` and `log_softmax(x)` = `(x - m) - log(sum(exp(x - m)))`,
  graphs of the ops above, with `m = where(|max(x)| == inf, 0, max(x))`. `logsumexp` never computes
  inf - inf: an all -inf row gives -inf, and a row containing +inf gives +inf. `log_softmax` of an all
  -inf row is NaN, since it is -inf - (-inf) and the distribution is undefined. In a row containing +inf,
  that element is NaN and the others are -inf. Mask rows so that at least one entry is finite.
- Reducing over an empty axis list returns the input unchanged: no reduction runs, so nothing is
  flushed or canonicalised.

## Conversions

These conversion rules apply to T2.

| Conversion | Rule |
|---|---|
| f16 → f32 | exact (hardware or reference) |
| f32 → f16 | hardware `half()` is exact RNE including f16 subnormal outputs; allowed (`fp_probe::hardware_conversions_match_measured_models`) |
| bf16 → f32 | bit shift |
| f32 → bf16 | **bit manipulation only** (`rx_f32_to_bf16`): RNE on the bits, **keeping** subnormal bits exactly as the CPU does. Hardware `bfloat()` zeroes subnormal inputs first |

Fast MoE tiled matmul uses hardware conversion for BF16 output. See the
[Fast tiled writeback](fp-contract/moe.md#fast-tiled-writeback) for the vector and scalar paths.

## Dtypes (f32, f16, bf16): "widen, compute, round"

Every op loads its inputs **exactly** into f32 and computes in f32 with the `reference::ops` semantics
above (DAZ, FTZ, correctly rounded). It stores the result in the output dtype with round-to-nearest-even
and a canonical NaN (`reference::dtype::Dtype::{load, store}` ↔ `dtype.metal`).

- For `+ - * / sqrt` this gives the correctly rounded f16/bf16 result. f32 has p = 24 ≥ 2p + 2 bits for
  f16 (p = 11) and bf16 (p = 8), so double rounding is harmless. The one exception is the f32 flush:
  bf16 values below 2^-126 are flushed, not rounded to bf16 subnormals.
- Reductions accumulate in f32 through the fixed tree and round once, at the end.
- Casts are load then store: exact widening, RNE narrowing, no arithmetic (so no DAZ). Raw subnormal
  bits survive f32↔bf16, as on the CPU.
- Binary ops require equal dtypes. There is no implicit promotion; use `astype`.
- Evidence: `rustymetal/tests/quant_layouts/dtypes.rs`. It tests every f16 and bf16 value for widen, round-trip,
  cross-casts and `exp`, plus tie-point and random f32→f16/bf16 narrowing, broadcast `+ - * /` over
  random bit patterns, and `sum`, all on both streams against an oracle built from `reference::fp`.

## Reductions

- The tree shape is part of the op's spec (`reference/src/reduce.rs`). Fixed 256-thread threadgroups,
  32-lane xor butterflies, no atomics, no dependence on device-reported sizes.
- The pipeline cache rejects any device whose `threadExecutionWidth` is not 32.
- One tree (`reference::reduce::tree`, `rx_tg_*`) serves sum, mean, max, argmax and the sums inside
  softmax and the norms.
- **mean** = tree-sum / n. The division is one rounding; n is converted to f32 with RNE on the host.
- **max / argmax are selections.** Values are flushed *by bit manipulation* before any compare, so the
  result never depends on whether the hardware flushes compare operands. NaN propagates (max returns the
  canonical NaN; argmax the first NaN's index). Ties, incl. +0 vs -0, go to +0 (max) or the lowest
  index (argmax). Both combines are commutative and associative: any grouping picks the same element
  (argmax rows > 2048: blocks + a merge). Empty rows: max -inf, mean NaN, argmax an error. `u32` indices.


## Softmax and norms (`reference::norm` ↔ `norm.metal`)

Row-wise fixed-tree softmax, RMSNorm, and two-pass LayerNorm: [fp-contract/ops.md](fp-contract/ops.md).

## Matmul (`reference::linalg` ↔ `matmul.metal`)

Single K-order FMA chain (`dot_chain`) across tiled and `matvec` schedules: [fp-contract/ops.md](fp-contract/ops.md) (opt-in segmented dense split-K: [FP_CONTRACT_DENSE_SPLIT_K.md](FP_CONTRACT_DENSE_SPLIT_K.md)).

[CPU dense matmul](fp-contract/ops.md#matmul-referencelinalg--matmulmetal) schedules independent output
elements for eligible calls. Worker count and chunk boundaries are 0-ULP invariant.

## RoPE (`reference::rope` ↔ `rope.metal`)

Host `f64` owned sin/cos tables, scaling schemes, and split-half / interleaved rotations: [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md) and [fp-contract/ops.md](fp-contract/ops.md).

## bf16/f16 model path

Exact widening on load, `f32` accumulation, and RNE rounding at unfused tensor boundaries: [fp-contract/ops.md](fp-contract/ops.md).

## Attention (`reference::attention` ↔ `attention.metal`)

Exact GQA scaled dot-product attention, causal skip, and bounded decode scratch ([FP_CONTRACT_ATTENTION_SCRATCH.md](FP_CONTRACT_ATTENTION_SCRATCH.md)): [fp-contract/attention.md](fp-contract/attention.md).

[CPU query-row scheduling](fp-contract/attention.md#cpu-query-row-scheduling) covers default and
same-width Exact Flash attention. Each mode preserves its own per-row arithmetic and gives the
same stored bits across worker counts and chunk boundaries.

[Inkling 2 Exact relative-sink attention](FP_CONTRACT_INKLING2.md#2-per-head-l2_clip-log-scale-tau-relative-position-bias-and-dynamic-sinks)
covers zero-sink softmax, 32-key PV tiles spanning the KV ring seam, and one logical-order FMA chain.

[Fast flash prefill at D = 72](fp-contract/attention.md#fast-flash-prefill-at-d--72)
covers the 32-query by 16-key tile and Exact fallback for empty bidirectional keys.

Exact CPU latent KV views and Fast split-K NaN propagation through the vector and scalar loops and shared reducer are covered under
[Multi-head latent attention (MLA)](fp-contract/attention.md#multi-head-latent-attention-mla).

[Fast split-K Radix-Trunk MMA](fp-contract/attention.md#fast-split-k-radix-trunk-mma-radix_trunk_t1metal-t1-only)
covers T1 dispatch, the trunk and tail partials, and the ordered merge. [GLM-5 DSA indexer, looped decoder, and MTP](FP_CONTRACT_GLM5.md)
covers DeepSeek2 GGUF promotion, DSA geometry and metadata refusals, query-LoRA inputs, causal top-k,
index sharing, loop gates, and streaming conversion.

## Flash attention (opt-in; `reference::flash_attention` ↔ `flash_attention.metal`)

Online softmax over 32-key blocks and 128-key segments (`AttnImpl::Flash`; window/quantised/paged KV combinations in [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md)): [fp-contract/attention.md](fp-contract/attention.md). Paged T2 online-softmax flash attention (`Prim::FlashAttentionPaged`, `msl/flash_attention_paged.metal`, lazy `Domain::FlashPaged`, `D <= 512`, `0-ULP` GPU == CPU == contiguous `try_flash_attention`): [Exact / CPU paged flash attention](fp-contract/kvcache.md#exact--cpu-paged-flash-attention-primflashattentionpaged).

[Fast split-K FlashDecoding bounds](FP_CONTRACT_FLASH_KV.md#fast-split-k-flashdecoding-bounds) covers causal window arithmetic, packed Q8 input validation, and the register-resident D = 512 Q8 decode schedule.

## Quantised matmul family: f32 weights in the chain, pinned K segments

Pinned `S = 256` (`QSEG`) `f32`-dequantised FMA segment chains folded left-to-right across all MLX affine, GGUF, and MoE gathered matmul kernels: [fp-contract/quant.md](fp-contract/quant.md); their transposed input-gradient (`dx`) kernels for QLoRA and extent training (including opt-in `--fast-train` T1 `FastGgufMatmulT` / `FastGatherGgufMatmulT` for `Q4_K`/`Q4_0`/`MXFP4`): [FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md) and [FP_CONTRACT_EXTENT.md](FP_CONTRACT_EXTENT.md#1-determinism-tiers--scope).

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

MLX-compatible 4/8-bit affine group quantisation, `dequantize`, and host `quantize`: [fp-contract/quant.md](fp-contract/quant.md).

## GGUF quantisation (`reference::gguf` ↔ `gguf.metal`, `gguf_iq1.metal`, `gguf_iq2.metal`, `gguf_iq2s.metal`, `gguf_iq3.metal`, `gguf_fp4.metal`)

Block layouts, `f32` dequantisation formulas, aligned plane repacking, and `llama.cpp` agreement bounds across `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`..`Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0` and `PTQ1_0`: [fp-contract/quant.md](fp-contract/quant.md). Opt-in `--f32-residual` keeps float GGUF projections in their file dtype and runs an F32 residual (`try_matmul_f32` / `try_gather_matmul_f32`, no intermediate rounding back to the weight dtype): [FP_CONTRACT_GGUF_F32_RESIDUAL.md](FP_CONTRACT_GGUF_F32_RESIDUAL.md).

Verbatim Q5_K uses 44 little-endian `u32` words per 256 weights for mapped loads and
[Class 1 SSD offload](FP_CONTRACT_SSD_OFFLOAD.md#61-byte-identity--3-way-layout-classification-offloadweightformat).
The [Q5_K dense decode contract](fp-contract/quant.md#t1-dense-q5_k-decode) covers the eight-lane
QMV, residual-add, and fused gate/up schedules. The [MoE decode contract](fp-contract/moe.md#fast-gguf-decode-for-q5_k-and-q8_0)
and [Fast Q6_K gate/up QMV](fp-contract/moe.md#fast-q6_k-gateup-qmv) cover direct and bucketed
paths and the recorded lane-register spill flags.

The [T1 GGUF tile contract](fp-contract/quant.md#t1-gguf-tile-staging) pins half-operand staging
for dense and MoE matmul, including the Q5_K rounding order and MXFP4's lookup and single f32
scale multiply, with signed half zero for exponent bytes below two.
Fast GGUF and MoE also support `TQ1_0` and `TQ2_0` via shared `gguf_tq_t1.metal`
(`T1GgufTQ1_0` / `T1GgufTQ2_0`, bringing all 26 GGUF formats into `supports_t1_fused_gguf`).
QMV decodes each weight as `float(code - 1) * float(d)` from a 2-bit code and its block's half scale.
GEMM caches the scale per 256 weights (`load_sb`) and stages the products in half using
vectorized SWAR unpacking (`deq_word_half4`). For finite scales and codes 0–2, staging is exact,
including half subnormals. For the `TQ2_0` code 3, staging overflows to signed
infinity when `|d| >= 32768`, while the F32 weight in QMV and Exact is finite.
In `moe_bucket_qmv_t1.metal`, ternary bucketed gate/up QMV processes at most two activation rows
per pass (`ROW_CHUNK = 2`) so the F32 ternary pipelines avoid lane-register spills on M3 Ultra.

Fast GGUF and MoE support `IQ1_S` and `IQ1_M` through the shared Metal GEMM and QMV
families. Each 16-weight word uses two lookups into the T1 IQ1 grid. GEMM computes
`(g + delta) * (d * (2s + 1))` in F32 and narrows once to half at tile staging.
QMV decodes weights in F32. Dense dispatch silently uses Exact on CPU, with
`K % 32 != 0`, or when GEMM lacks `simdgroup_f16_f32`. MoE dispatch uses the
existing QMV and GEMM capability checks. Identical Fast evaluations on the same
device and software stack are repeatable at 0 ULP.
The IQ1 bucketed gate/up QMV processes at most two activation rows per pass.
On M3 Ultra the four-row variant reports lane-register spills for F32 and BF16.
Dense GEMM uses `abs_tol + rel_tol * abs(exact)` with `(1e-2, 5e-3)` for
F32/F16 and `(3e-2, 2.5e-2)` for BF16. Dense QMV uses `2e-5`, `2e-3`, and
`1.6e-2` respectively, times `max(1e-3, sum(abs(x * w)))`. The MoE absolute
bounds for the same dtypes are `1e-2`, `2e-2`, and `4e-2`.
[Dedicated Q8_0 and NVFP4 Fast matvecs](fp-contract/quant.md#dedicated-q8_0-and-nvfp4-fast-matvecs)
and [Factored half2 E2M1 Fast QMV for dense MXFP4 and MoE FP4](fp-contract/quant.md#factored-half2-e2m1-fast-qmv-for-dense-mxfp4-and-moe-fp4)
cover the Fast FP4 and Q8_0 decode schedules, scaling rules, and tolerances.

The [benchmark-only GGUF `mm64x32` contract](fp-contract/quant.md#benchmark-only-t1-gguf-mm64x32-prefill)
covers the 64 × 32 output tile and its staging and rounding.

### GGUF quantisation (encoder: `reference::gguf_quant`)

Deterministic `reference::ops` block encoders (plain and `--imatrix`-weighted): [fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md), [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md), [FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md), [FP_CONTRACT_GGUF_QUANT_IQ3.md](FP_CONTRACT_GGUF_QUANT_IQ3.md), [FP_CONTRACT_GGUF_QUANT_IQ2.md](FP_CONTRACT_GGUF_QUANT_IQ2.md), and [FP_CONTRACT_GGUF_QUANT_IQ1.md](FP_CONTRACT_GGUF_QUANT_IQ1.md). Two-level `NVFP4` and ternary `TQ1_0`/`TQ2_0` encoders: [Two-level NVFP4](fp-contract/quant.md#two-level-nvfp4-gguf-encoding) and [TQ1_0 and TQ2_0](fp-contract/quant.md#tq1_0-and-tq2_0-gguf-encoding). Pure-Rust `C0` quantisation transcode codecs (`reference::transcode`), bounded-scratch AWQ/GPTQ/Marlin un-shufflers, microscaling transcoders, and fidelity proofs: [Quantisation transcode codecs](fp-contract/quant.md#quantisation-transcode-codecs-and-fidelity-proofs-referencetranscode); pure-Rust `C0` EXL3, EXL2, and Sushi STQ decoders over exact software binary16 arithmetic (`reference::ops::half`): [FP_CONTRACT_EXL3.md](FP_CONTRACT_EXL3.md), [EXL2 serialized reconstruction](fp-contract/quant.md#exl2-pre-shuffle-serialized-reconstruction-referencetranscodeexl2), and [FP_CONTRACT_STQ.md](FP_CONTRACT_STQ.md). M2 reverse GGUF-to-HF/MLX metadata, tokenizer, RoPE, NVFP4 `.scale`, and MoE synthesis: [Reverse GGUF-to-HF/MLX synthesis](fp-contract/quant.md#reverse-gguf-to-hfmlx-synthesis-ggufhf_synth-tokenizerhf_synth). Native importance-matrix collection (`rustymetal imatrix`), count normalisation, and validation at serialization and quantisation: [FP_CONTRACT_IMATRIX.md](FP_CONTRACT_IMATRIX.md).
The shared HF converter's [shard selection and atomic output](QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output)
and [weight encoding rules](QUANTIZE_SAFETENSORS.md#safetensors-input-convert_hf_to_ggufpy) cover
index fallback, output-path checks, non-finite input, and F16 overflow.
Post-edit quantisation verification streams columns from safetensors references and single-file
or split GGUF references and exports. It fails the p05 gate on NaN and can additionally gate
T0 pooled activation-weighted Edit-Delta SNR at an inclusive 18 dB by default.
[WSP verification contract](FP_CONTRACT_WSP.md#125-post-edit-quantisation-verification-float-gguf-references--activation-weighted-pooled-snr-wspverify_quant).
[T0 WSP feedback and edit bundle interchange](FP_CONTRACT_WSP.md#126-t0-mxfp8--fp8--bf16-frozen-scale-subspace-error-feedback--editsafetensors-interchange-referencemxfp8-wspedit_bundle)
covers MXFP8, FP8 sidecar scales, native float patching, and portable adapter rounding.

## Sign, selection and comparison ops

Bit-exact `neg`, `abs`, `maximum`, `minimum`, `relu`, `clamp`, flushed comparisons, `where`, `take_along_last`, `scatter_add_rows`, `cross_entropy`, and multi-axis reductions: [fp-contract/ops.md](fp-contract/ops.md).

## Fusion (`EvalOptions { fuse }`, on by default)

Connected elementwise region codegen, epilogues/prologues, alias views, and plan caching without changing a single bit: [fp-contract/fusion-autodiff.md](fp-contract/fusion-autodiff.md).

## Autodiff (`rustymetal::grad`)

Deterministic reverse-mode `vjp` / `value_and_grad`, batch-shared weight chains, explicit `SwiGlu` and `exp` VJPs, and `grad_norm`: [fp-contract/fusion-autodiff.md](fp-contract/fusion-autodiff.md). Activation checkpointing (interval, selective per-layer `--checkpoint-layers`, op-level SAC `--sac`, Inkling 2 sub-layer and `msgs` checkpointing, Nanbeige pass-bounded replay, and Llama 4 and gpt-oss layer groups), the query-row chunked attention and `RelSinkAttention` VJPs, the explicit GeGLU VJP, and the trainer commit checks for non-finite loss or gradient norm: [FP_CONTRACT_GRAD_CHECKPOINT.md](FP_CONTRACT_GRAD_CHECKPOINT.md).

## LoRA (`rustymetal::lora`)

The [LoRA contract](fp-contract/lora.md) covers PEFT config and finite tensor validation,
GGUF adapter tensor names, projection and scale refusals, and the conditions for the `B = 0` identity.
The [DoRA merge contract](FP_CONTRACT_DORA.md#23-bias-safe-forward-3-d-moe-gather-and-dense-merge_into)
covers finite, nonnegative raw norm validation and the zero-row denominator. The
[IA³ contract](FP_CONTRACT_DORA.md#3-ia³-peft_type--ia3-and-explicit-prefix_tuning-refusal)
covers input-vector orientation, zero-scale merge, and validation when per-expert tensors replace packed weights.
[Architecture-specific adapter behavior](fp-contract/lora.md#architecture-specific-adapter-behavior)
covers GLM-5 inference projections, the MiniCPM5 query gate, Nanbeige physical block reuse, and gpt-oss expert bias and Fast fusion guards.
[Fast mixed-adapter decode bank](fp-contract/lora.md#fast-mixed-adapter-decode-bank)
covers `Prim::LoraMoeBankAdd` (`Domain::LoraMoe`, `StepControlBlock` / `SlotControl`, `LoraMoeBank`), 0-ULP GPU == CPU parity, raw-bit bypass preservation, F32/BF16 packing rules, and GGUF activation-schedule and paged overcommit-isolation partitioning guards.
The [checkpoint export preflight](FP_CONTRACT_LORA_MERGE.md#checkpoint-export-preflight) covers
source aliases, truncated shard payloads, and destination validation before an adapter merge.
The [merge preconditions](FP_CONTRACT_LORA_MERGE.md) cover quantised bases, target dtypes,
and ownership of installed `modules_to_save` weights.
The preference contract covers [shifted head scores and selective objectives](FP_CONTRACT_DPO.md#shifted-head-scores-and-selective-objectives)
(packed `target_log_probs` / `score_preference_side`, Exact APO-Down, token-weighted preferences,
and `preference_objective` v1 checkpoint identity), [tokenized input](FP_CONTRACT_DPO.md#3-token-log-probabilities-padding-separation--loss-equations),
and [reference NLL caching](FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs), including
the init-adapter snapshot, Dynamic NTK batch checks, and sync-before-rename publication.
[LoRA checkpoint saves](FP_CONTRACT_LORA_RESUME.md#3-streaming-writes-per-file-atomic-replacement--fail-closed-guards)
reject completed steps above the learning-rate schedule length before staging files.

Sign-preserving `B = 0` adapter graph, `rslora` scaling, Philox Kaiming init, right-padded `batched == single` loss, and gradient accumulation: [fp-contract/lora.md](fp-contract/lora.md).
DoRA / LoRA+ / IA³, PEFT refusals, AdamW step validation and state commit, and low-rank Trace-Gram delta norm telemetry and symmetric clamping: [FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md).
LoRA dropout: [FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md).
`modules_to_save`: [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md).
MoE expert LoRA: [FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md).
Dense merge and export: [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md).
[Serving load-time fusion](FP_CONTRACT_LORA_MERGE.md#serving-load-time-fusion) specifies the same-dtype merge path and the adapter content identity used for KV persistence.
Dense LoRA Riemannion updates and transport follow the [Riemannion contract](FP_CONTRACT_RIEMANNION.md).

Preference optimisation (DPO, SimPO, ORPO, APO-Down, token-weighted): [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md).

cDPO, online VfDPO, GS-CISPO and PRIME implicit PRM are specified in [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md).
Full dense fine-tuning: [FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md).
Host `f64` learning-rate schedules (`constant` / `cosine` / `linear`): [FP_CONTRACT_LR_SCHEDULE.md](FP_CONTRACT_LR_SCHEDULE.md).
The checkpointed 128-row chunked cross-entropy shared by all trainers: [FP_CONTRACT_CHUNKED_LOSS.md](FP_CONTRACT_CHUNKED_LOSS.md).
Per-`N`-layer (`--checkpoint-every`), selective per-layer (`--checkpoint-layers`), and op-level SAC (`--sac`) activation checkpointing, sequential DPO pair backward, and the gradient-accumulation `4x1` vs `1x4` contract: [FP_CONTRACT_GRAD_CHECKPOINT.md](FP_CONTRACT_GRAD_CHECKPOINT.md).
Exact 0-ULP split-vs-contiguous `--resume` with WSP patch provenance checks, `train_plan` / Tail-EMA (`--ema-decay`) / `preference_objective` / `rl_objective` (including optional `rl_objective.prm`) / NB-LoRA (`--null-basis`, `nb_lora_state.safetensors`) / Riemannion v1 checkpoint bindings, PEFT warm-start via `--init-adapter`, save-time schedule and optimizer checks, streaming checkpoint writes with per-file atomic replacement, cooperative step-boundary yielding (`--yield-on-file`, `exit 75`), crash-safe in-process periodic checkpoints (`--save-every`, `--keep-last-checkpoints`, `<out>/checkpoints/step-DDDDDD/`, `latest.json`, `optimizer_kind`/`save_reason`, snapshot-local `loop_depth_ref.json`, and multi-hop DPO fork persistence), and zero-extra-`eval` JSONL telemetry / scoped streaming Metal kernel tracing (`--telemetry-jsonl`, `--trace-kernels`, `--trace-kernels-steps`): [FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md).

## Sampling (`reference::random`, `reference::sort` ↔ `random.metal`, `sort.metal`; `rustymetal::random`)

Philox-4x32-10 key splitting, uniform/Gumbel-max categorical draw, bitonic `argsort`, `cumsum`, `top_k`/`top_p` nucleus filtering, the extended `llama.cpp`-order stateful sampler chain (penalties, DRY, Mirostat v2, `top_n_sigma`, `typical_p`, `min_p`, XTC), and sign-preserving byte-level Grammar PDA logit masking + Rank 8 forced-token batched fast-forward (`response_format`, JSON Schema, GBNF `grammar`): [fp-contract/sampling.md](fp-contract/sampling.md), [FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md), and [FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md). The [grammar input contract](FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset) lists GBNF compilation and PDA state limits, the JSON Schema subset, and the shared cache's key and eviction rules. The [serving loop-guard contract](FP_CONTRACT_GRAMMAR_MASK.md#serving-loop-guard) pins 0-ULP unguarded/monitoring parity, speculative tail discard after a trigger, trigger priority and `hard_stop_id` overflow fallback, Mirostat v2 `mu` preservation across forced protocol closes, and bit-preserving `-inf` thought-opener suppression with singleton logit checks. `rustymetal bench --eval` gate determinism and `rustymetal-lb-v1` canonical hashing: [FP_CONTRACT_EVAL.md](FP_CONTRACT_EVAL.md).

The [MTP serving contract](FP_CONTRACT_SAMPLING_EXT.md#4-mtp-depth-and-draft-head-in-serve)
covers right-censored acceptance EWMAs (up to 8 depths), the RMVF v1 sidecar and full-vocabulary target verification.
The [generate MTP depth contract](FP_CONTRACT_SAMPLING_EXT.md#5-mtp-depth-in-generate)
covers the rolling acceptance ladder used by Qwen4, DeepSeek2, and GLM-5.
The [sidecar draft-head contract](FP_CONTRACT_SAMPLING_EXT.md#6-sidecar-draft-heads)
covers `rustymetal.draft_head` validation, 1,024-position draft mixer verification, Inkling 2
shortconv rollback, and bounded top-K KL distillation (`draft-train`).

## Mixture of experts (`reference::moe` ↔ `moe.metal`, `quant.metal`; `rustymetal::moe`)

`f32` router softmax, deterministic `top_k`, ascending-expert-id combine, shared-expert gating,
and shared GPU bucketing (`moe_bucket_sram` through 512 experts, `moe_bucket` above) are defined in the
[MoE contract](fp-contract/moe.md). The contract also covers Fast tile selection and writeback and links to the
[Gemma 4 Fast Q4_0 expert decode schedules](FP_CONTRACT_GEMMA4.md).

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustymetal::kvcache`)

Full, sliding-window + sinks (no-hole ring), 8-bit quantised, 16-bit store-dtype ([FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)) caches, legacy Block-H64 Stage-1 TurboQuant ([FP_CONTRACT_TQ4.md](FP_CONTRACT_TQ4.md)), [sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv) (`KvQuant::{SealedTq4, TqK4V2, TqK3V2, Auto}`, `Prim::{KvSealedMean, KvSealedEncode, KvSealedAttention}`, T2 `kv_sealed_tq4.metal` / T1 `Domain::SealedTq4Fast` incl. streaming H64 prefill with `t1_tq4_sealed_qrot_*` and Gemma 4 Fast shared-plane `k_eq_v`, RAII sealed speculative verification guards capped at `<= 15` draft tokens / `16` verify rows, and v3 persistence), atomic chunked prefill, turn-boundary rewind matching (including NemoChonk GDP-3 state and 3D/4D single-token `mtp_last_hc`), bit-preserving `KvCache::shrink_to_fit` / `shrink_to`, and speculative state capture with last-row logit selection: [fp-contract/kvcache.md](fp-contract/kvcache.md).

[MTP hidden-state capture](fp-contract/kvcache.md#mtp-hidden-state-capture) covers chunked and
batched forward with selective logits.
[Model-defined SWA rings](fp-contract/kvcache.md#model-defined-swa-rings) cover bounded KV storage,
logical key order, host UMA SWA checkpoint snapshots (`<= 64 KiB`), and rewind for Gemma 4, Muse Glimmer, and Inkling 2.
[KV memory preflight](fp-contract/kvcache.md#kv-memory-preflight) covers saturating plane-row sums
and the widened total for weights and peak KV bytes.
[SWA memory estimates](fp-contract/kvcache.md#model-defined-swa-memory-estimates) cover ring backing
and multi-turn rollback (including Inkling 2 GPU one-chunk SWA rollback). [GLM-5 memory estimates](FP_CONTRACT_GLM5.md#runtime-kv-memory-estimate)
cover latent backing at the resolved store dtype, indexer keys, KDA state, and Two-Bank Sparse MLA staging.
[Shared radix KV trunk](fp-contract/kvcache.md#shared-radix-kv-trunk) covers the native-F16 shared prefix and slot-private tails.
[TQ4 legacy v2 boundary layouts](FP_CONTRACT_TQ4.md#legacy-v2-boundary-layouts)
covers plane validation and bounded token replay after a protected attention boundary changes.
[Nanbeige](FP_CONTRACT_NANBEIGE.md) describes the inter-pass norm and logical KV slots.
[Persisted GLM-5 DSA indexer keys](fp-contract/kvcache.md#persisted-glm-5-dsa-indexer-keys) covers the `kpool == 1` layout and hydration checks.
[GLM-5.4 looped KV storage and Two-Bank Sparse MLA](fp-contract/kvcache.md#glm-54-glm_loop-106-slot-kv-storage-and-two-bank-sparse-mla) covers logical slots, bank ordering, and the query-chunk sizing target.
[Dyadic-Welford sparse sealed KV (T0 reference)](fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t0-reference),
[Dyadic-Welford sparse sealed KV (T1 Metal decode)](fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode),
[Model-forward sparse sealed KV](fp-contract/kvcache.md#model-forward-sparse-sealed-kv), and
[Checkpoint profile KV calibration](fp-contract/kvcache.md#checkpoint-profile-kv-calibration)
cover the opt-in block-count forest, sign-sketch routing, phase-damped summaries (`DyadicDeltaMode::{Off, DiagClamped, PhaseSmooth}` + `tau_mass`), `t1_tq4_dyadic_*` Metal decode (`Domain::SealedTq4Fast`, 36 zero-spill pipelines audited by `spillcheck`), model-forward cache integration, and Fast GPU checkpoint calibration KL gates.
[Classic absorbed MLA sparse KV](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)
covers incremental GPU page sealing, direct reduction of small retained page sets, cache
materialization at prefill and replay boundaries, matrix and scalar page gathers, and packed-tree
memory accounting. [KV storage dtype](FP_CONTRACT_KV_DTYPE.md#write-one-rounding-per-element)
covers legacy F32 latent appends and token replay on restores targeting BF16.
[Hybrid recurrent paging](fp-contract/kvcache.md#hybrid-recurrent-paging) covers the compacted
attention pool, exact-anchor reuse, recurrent state commit and memory estimates for Qwen3.5
hybrid and LFM2 / LFM2-MoE.
[Tiered sealed-page spilling](fp-contract/kvcache.md#tiered-sealed-page-spilling-lagrangian-dual-lru--v4-to-v2-down-tiering)
specifies the dual-LRU initial and reset price (`DEFAULT_PI_INIT = 0.0`), the per-step cold
admission cap `A = min(gpu_pages, max(kappa, DEFAULT_COLD_ADMISSION_CAP))`
(`DEFAULT_COLD_ADMISSION_CAP = 5`) with pure admitted-cold `M_admitted` price feedback and
pre-encoding full sealed GPU backing check, how selected cold faults reduce the deferred-read
budget, and the lossless hybrid recall checks. Saved-slot and disk-cache layout and restore checks are in [KV persistence](SERVE_PERSISTENCE.md#file-format-and-fingerprint). The [context-shift reference](SERVE_PERSISTENCE.md#context-shift---context-shift---keep-n-default-off) lists the model and cache eligibility checks for key re-rotation.

## Linear attention (gated delta rule)

Pinned in its own file: [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md) (the Qwen3.5
hybrid decoder: `Prim::GatedDeltaRule`, the Gated DeltaNet layer graph, the gated partial-RoPE attention, the
zero-centred norms, and the recurrent states in the KV cache). Its gradient and LoRA on hybrids:
[FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md). Qwen4 (`qwen4exp` / `qwen4_moe`)
multi-stream hyper-connections, lightning-indexer sparse attention, and N-gram per-layer embeddings:
[FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md). Llama 4 (`llama4` Scout / Maverick) iRoPE schedule,
sigmoid pre-input MoE routing, and tiled vision projector (`clip.projector_type = "llama4"`): [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md). Inkling 2 (`inkling2` /
`inkling2_loop`, including `*_text` HF `model_type`s) looped MoE, relative-position + dynamic-sink attention, shortconv, block attention
residuals, mixed-precision HF safetensors loader / streaming `hf-to-gguf` export (§8), and cacheless eval-only per-depth loop exit NLL probe (§9): [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md). Muse-Glimmer (`muse-glimmer`) 4-norm sandwich,
3:1 SWA + interleaved RoPE / NoPE schedule, pre-`o_proj` attention gate, and scaled softcapped logits / QLoRA:
[FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md). Gemma 4 (`gemma4`) owned `tanh`-GeGLU, heterogeneous
5:1 SWA / global `k_eq_v` attention, proportional RoPE, parallel Dense + 128E MoE, SPM-BPE merge validation
and byte decoding, and QLoRA:
[FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md), including the traced PLE or KV-sharing
[checkpoint refusal](FP_CONTRACT_GRAD_CHECKPOINT.md#1-activation-checkpointing). Mixtral (`mixtral` / `llama` MoE, incl. legacy split-expert GGUF)
and Phi-4 (`phi3`, fused `qkv_proj`/`gate_up_proj` and fail-closed LongRoPE check):
[FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md). Kimi-Linear (`kimi-linear`) KDA + NoPE MLA, no RoPE, sigmoid-routed MoE: [FP_CONTRACT_KIMI_LINEAR.md](FP_CONTRACT_KIMI_LINEAR.md). LFM2 (`lfm2` / `lfm2moe`) gated short convolutions and GQA on the Nemotron-H block stack, including T1 ShortConv decode and 0-ULP ShortConv prefill against the standalone T2 convolution on the same inputs: [FP_CONTRACT_LFM2.md](FP_CONTRACT_LFM2.md). MiniCPM5 (`minicpm5_moe`) gated attention and sigmoid MoE: [FP_CONTRACT_MINICPM5.md](FP_CONTRACT_MINICPM5.md). Nanbeige (`nanbeige`) looped Llama (physical blocks run `num_loops` times, one KV slot per logical layer): [FP_CONTRACT_NANBEIGE.md](FP_CONTRACT_NANBEIGE.md). Nemotron-H (`nemotron_h` / `nemotron_h_moe`) Mamba2 hybrid with squared-ReLU MLP: [FP_CONTRACT_NEMOTRON_H.md](FP_CONTRACT_NEMOTRON_H.md). NemoChonk (`nemochonk`, Mistral 5 Nano & Flash) 3-stream wide residual, GDP-3, shortcut latent MoE, NoPE DSA, Pixtral `mmproj`, SSD MoE pre-mixer `pread` overlap, and `TurnRewindRing` with T2 Exact and eligible T1 Fast paths: [FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md) (including raw-bit all-pad GDP state carry on T2 and T1). DeepSeek V4.1 (`deepseek41`, T2 Exact and eligible T1 Fast paths) compressed MQA (CSA2), unitary VO-RoPE, lagged hyper-connections (`mhc::sinkhorn_knopp_dsv4`), Engram lookup tables and checked Unicode 15.1.0 token-map derivation/validation (`reference::engram_vocab`, `tokenizer::engram_map`), and `sqrtsoftplus` clamped-SwiGLU routing: [FP_CONTRACT_DEEPSEEK41.md](FP_CONTRACT_DEEPSEEK41.md). BERT & `nomic-bert` bidirectional encoders, owned
`erf_f32`/`gelu_erf_f32` (and `tanh` GELU for GGUF `bert`), pooling/Matryoshka/L2-norm, and HF/GGUF WordPiece tokenizer validation:
[FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md); RoBERTa, ModernBERT, Jina-BERT v2, NeoBERT, EuroBERT, EmbeddingGemma and
T5 encoders, bidirectional sliding-window attention, HF tokenizer post-processor ID validation, and Unigram UTF-8 boundaries and score validation: [FP_CONTRACT_ENCODERS.md](FP_CONTRACT_ENCODERS.md). Causal `Qwen3-Embedding` (`Last`/`Mean` pooling, Matryoshka truncation, L2 norm, `base64` wire encoding) and `Qwen3-Reranker` (`yes`/`no` log-softmax scoring with shared-prefix KV reuse):
[FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md). Host T0 16 kHz WAV decoding and log-mel, `qwen2.5o` Whisper projection, multimodal `inputs_embeds` splicing, zero-KV readout, and `/v1/chat/completions`, stateless `/v1/responses`, and `/v1/messages` audio (`input_audio` / `audio_url`, mixed text + image + audio turns, pre-decode placeholder and header-only budget admission, Exact T2 `0-ULP` prefill/greedy decode): [FP_CONTRACT_AUDIO_MULTIMODAL.md](FP_CONTRACT_AUDIO_MULTIMODAL.md), including per-frame vision projection, RIFF chunk bounds, pre-decode context admission, and modality-specific handles in the shared projector cache. NVMe SSD offload (`--offload`, `--ple`/`--shard`/`--engram`, `--moe-cache-mib`, `--pin-moe-layers`; PLE/Engram streaming, Rung 2/3 MoE slot pool, and Slice 3 speculative router lookahead):
[FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md) covers MoE placement (including NemoChonk 2-matrix `UpDownOnly` pre-mixer `pread` overlap and budget accounting),
[expert slot ownership during prefill seeding and decode](FP_CONTRACT_SSD_OFFLOAD.md#62-moeslotdirectory-determinism--two-phase-atomic-rollback),
[virtual MoE extent segments](FP_CONTRACT_SSD_OFFLOAD.md#65-virtual-moe-extent-segments-virtualexpertsegment) (with resident 1-launch collapse and OOB-`NaN`-safe 2-bucket `SplitExperts` in [fp-contract/moe.md](fp-contract/moe.md#virtual-moe-extents--oob-nan-safe-2-bucket-splitexperts)),
WSP offload guards (§6), and lookahead eligibility and scoring (§7).

## Residual-stream steering, abliteration, WSP & structural pruning (`reference::procrustes`, `reference::abliterate` ↔ `rustymetal::steer`, `rustymetal::abliterate`, `rustymetal::wsp`, `rustymetal::prune`)

[Abliteration verification](FP_CONTRACT_ABLITERATE.md#phase-5b-verification-harness-rustymetalabliterateverify)
defines the checked repetition span. [REAP accumulation](FP_CONTRACT_PRUNE.md#31-fixed-iteration--rounding-order)
defines checked token offsets and counters and the chunk commit boundary.

See the [Gemma 4 Exact text probes](FP_CONTRACT_GEMMA4.md#354-exact-text-probes)
for PLE and donor KV reuse, and the [WSP session contract](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators)
for the PLE directional-edit boundary, host-only PLE checkpoint export refusals,
and per-layer shared-expert aliases. The [discovery contract](FP_CONTRACT_WSP.md#14-streaming-contrastive-discovery-wsp-discover)
covers Exact TSQR, including the Phase 2 signed-weight and retained eigenvalue budget.
The [Inkling 2 contract](FP_CONTRACT_INKLING2.md) covers physical-layer covariance
from Exact virtual-slot taps.

The [encoder WSP contract](FP_CONTRACT_ENCODERS.md#8-encoder-weight-space-patching-wspencodereditsession)
covers EmbeddingGemma and T5 Exact probes, architecture-specific edit rules,
bit-exact nested rollback, and single-file GGUF export with split metadata and
source header validation.

[Streaming WSP discovery](FP_CONTRACT_WSP.md#14-streaming-contrastive-discovery-wsp-discover)
covers Exact GLM Loop taps, host F64 contrastive statistics, banded Exact factor
construction, and the `wsp-lowrank-edit-v1` schema.

The [plain-text contrastive pair contract](FP_CONTRACT_WSP.md#62-plain-text-contrastive-pairs)
defines full-string tokenization, divergence spans, the KL anchor, and bundled protect records.

The [step and stock W0 guard contract](FP_CONTRACT_WSP.md#61-step-and-stock-w0-guards-in-wsp-edit)
covers dual T0 checks in `wsp edit`, including resumed sessions, in-memory overlays,
per-group step refreshes against fixed stock baselines in `--kv-axioms`, looped-layer preflight
(`--allow-looped-layer` and looped Inkling 2 unlooped-coda/pre-loop default selection), and
forward-budget coverage preflight (`--strict-budget`).

The [Exact mixer readout probe](FP_CONTRACT_WSP.md#23-llamamodelattention_o_inputs_at) captures
the Qwen3.5 Gated DeltaNet `out_proj` input in Hugging Face value-head order. The
[CoW GGUF export contract](FP_CONTRACT_WSP.md#95-apfs-cow-float-patch-gguf-export-wspgguf_export)
specifies metadata validation and byte re-tiling for Qwen3.5 `ssm_out` checkpoint
writeback. The [MLA/KDA probe contract](FP_CONTRACT_WSP.md#24-exact-mla-and-kda-readout-probes)
covers DeepSeek2, non-looped GLM-5 and KimiLinear, including architecture-specific
KDA writeback and the [mHC directional refusal](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators).
The WSP contract covers [Nemotron-H and LFM2 Exact probes and residual taps](FP_CONTRACT_WSP.md#51-nemotron-h-and-lfm2-exact-probes-and-residual-taps),
[Qwen4 dense GGUF probes](FP_CONTRACT_WSP.md#qwen4-dense-gguf-probes),
[session basis validation, pre-detach GLM-5 mHC refusal, and C11 replay admission and cache effects](FP_CONTRACT_WSP.md#112-sessionjson-schema_version-1-0-ulp-bit-semantics--atomic-io-wspstate-wspatomic_io)
and [portable export checks for checkpoint-wide mHC and BF16 factor overflow](FP_CONTRACT_WSP.md#portable-adapter-export).

See [WSP edit and rollback failure behavior](FP_CONTRACT_WSP.md#84-editop-rounding-special-value-rules--rollback-wspops-wspsession-wspmutate)
for dirty weight provenance and C ABI KV-cache invalidation.

Host `f64` Procrustes fit (T0 across machines) and the `ResidualSteer` hook (`Transform`, `BlendTarget`, `Multi`; T2 by construction from existing `Array` ops): [FP_CONTRACT_STEER.md](FP_CONTRACT_STEER.md). Host `f64` refusal-direction estimators (T0 across machines), the `ProjectOut` / `ProjectOutSubspace` / `AddDirection` steering ops, weight projection, LoRA export, MoE expert surgery, verification and auto-selection, with per-architecture support: [FP_CONTRACT_ABLITERATE.md](FP_CONTRACT_ABLITERATE.md). Weight-space patching (WSP) Exact-tier attention/MLP/pre-MLP probes (`attention_weights_at`, `attention_o_inputs_at`, `mlp_activations_at`, Gemma 4 `pre_mlp_states_at`, 256-aligned SWA slicing, streaming `max_layers_per_pass`), pullback-space MGS, T0 host `f64` acceptance guards (`rustymetal::wsp::guards`), Inkling 2 multi-record T0 scoring with five-bucket filtering, `session.json` v1 persistence, and in-memory overlays with KV-cache fingerprinting, T0 AlphaEdit solves over cached covariance, v3 low-rank report operands, and PLE overlay cache semantics: [FP_CONTRACT_WSP.md](FP_CONTRACT_WSP.md), including [streamed Exact prelude caching](FP_CONTRACT_WSP.md#13-streamed-exact-prelude-cache) for dense HF and GLM-5.4 pre-loop layers. Structural model pruning (`prune strip-vision` raw-byte multimodal stripping, `prune reap-collect` Exact-tier MoE tapping + T0 host `f64` `rustymetal.reap/1` accumulation, and `prune reap-slice` zero-dequant GGUF/Safetensors expert slicing including NemoChonk trunk pruning with inline MTP preservation): [FP_CONTRACT_PRUNE.md](FP_CONTRACT_PRUNE.md).

[Exact attention gate folding](FP_CONTRACT_PRUNE.md#6-attention-gate-folding-and-exact-kl-ratchet)
uses T0 gate statistics and a shifted-log-softmax KL ratchet against the
original checkpoint. The [GLM-5 WSP serving overlay](FP_CONTRACT_WSP.md#1131-read-only-glm-5-serving-overlay)
uses additive trunk and MTP adapters, keys KV state by the mounted bundle and resolved
gains, and refuses load-time adapter fusion.

The [HF bundle directory publication contract](FP_CONTRACT_WSP.md#hf-bundle-directory-publication)
covers stage sync, the directory rename commit point, and rollback after hard parent
sync errors. [Streamed Exact loop tuning](FP_CONTRACT_WSP.md#15-streamed-exact-loop-tuning)
uses a cached GLM Loop prelude, T0 forward guards and a stored edit-delta audit to
select a scale tuple and optionally publish the winner.

The [JSON Schema bounds contract](FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset)
specifies exact decimal classification and directed rounding for integer schemas. The compiler
rejects non-null string and numeric bounds on `$ref` nodes and untyped nodes, including inferred
objects and arrays.

The [Sparse MoE Auto-Extents contract](FP_CONTRACT_EXTENT.md) pins T2 Exact 65-way sparse KL,
pre-`top-k` LEGO routing margin, LEGO anchor loss, Gemma 4 / LFM2 / Qwen4 router & scale initialization,
quantized Core training (`Q4_K`/`Q4_0`/`MXFP4`, opt-in `--fast-train` T1 `simdgroup_matrix` `dX` VJP,
and `--allow-t2-quant-backward`), `RMTCACHE` v1, `RMSTREAM` v1 (including Gemma 4 YOCO donor KV / `ple_all`
and `Qwen4` `hc = 4` prefix caching), `--allow-quant-transfer` (`core_compat_sha256`) + symmetric `s_l R_l`
router scaling, split-bucket custom-VJP backward, T0 Core-drift exit-30 guards, and Slice 2b REAP-guided
REM compaction (`extent compact --no-heal` / `--heal`).

## Intentional bit-changing spec updates

Changes that deliberately alter output bits (each keeps `GPU == CPU` 0-ULP):

- **Embedding L2 normalisation unified on `F.normalize`.** The causal embedding path (`embed::postprocess_embedding_1d`,
  `embed_tokens`, `/v1/embeddings`) now uses the shared `embed::l2_normalize_f32`, `x / max(sqrt(tree_sum(x^2)), 1e-12)`,
  like BERT and the other encoders, instead of `x * rsqrt(max(tree_sum(x^2), 1e-24))`. Causal embeddings can differ from
  earlier releases in the last bits: [FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md) §3.
- **mHC Sinkhorn-Knopp unified on per-row max shift (`rustymetal::mhc::sinkhorn_knopp`).** Manifold-constrained
  hyper-connection projection (`[..., n, n]`) shifts each row independently by `m_row = max_axes(f32(logits), [-1], keepdims=true)`
  (`shifted = f32(logits) - m_row`, dropping `glm5`'s earlier second `max_axes(m_row, [-2])` matrix-wide shift), then
  evaluates `m_0 = exp_f32(shifted)` and `iters` alternating row-then-column divisions `(m / (sum_axes(m, [-1]) + eps))`
  followed by `(m / (sum_axes(m, [-2]) + eps))` (`eps = 1e-20_f32` by default) strictly through `Array` / `reference::ops`
  with no artificial FTZ threshold clamp (`eval/cpu.rs` and GPU share DAZ/FTZ `reference::ops` + `math::exp_f32` `0-ULP`).
  Rows sitting `> ~87.34` below another row's peak no longer collapse to FTZ zero; any `NaN` or `+inf` logit produces
  canonical NaN `0x7fc00000` (`+inf - +inf = NaN`), while `-inf` entries alongside a finite entry in the row evaluate to
  `+0.0` (`GPU == CPU` 0-ULP).

## Rules for future ops
- **Comparisons and boolean casts** (`any`, `all`, `astype(bool)` when added) flush operands by bit
  manipulation before comparing, as max, argmax and the comparison ops above already do. Hardware may
  treat subnormal compare operands as zero; MLX has reported `any` and `astype(bool)` doing so. The
  result must not depend on that.
- **Rounding mode.** Metal cannot select the f32 arithmetic rounding mode. Round-to-nearest-even is a
  measured property (`fpcheck`'s exhaustive and boundary sweeps), never an assumption, so every new chip
  or OS is re-checked.
- **Conversion rounding.** Conversion rounding is the MSL 3.2 default (ties-to-even), measured. The
  language version is pinned, and Metal 4's conversion-rounding controls are not used. T2 narrowing to bf16
  uses bit manipulation because the hardware conversion flushes subnormals.

## Not promised

- The accumulation order of `simdgroup_matrix` or Metal 4.0 `mpp::tensor_ops::matmul2d`. It is undocumented and may change. Any kernel that uses them is an
  isolated T1 fast path (`crates/kernels/src/msl/fast/`, `ExecMode::Fast`) with its own empirical characterisation, never T2.
- Any Metal math-library transcendental (`exp`, `log`, `tanh`, ...), even with precise functions enabled.
- Behaviour under fast or relaxed math, or with contraction enabled.
- Stability across OS, Xcode or GPU changes without re-running `fpcheck --full`.
- NaN payloads (outputs are canonicalised).
- f64 (Apple GPUs have none).

## Test obligations

- Changing a primitive in `reference::ops`, the prelude pragmas, `CompileOptions::bit_exact()`, or the pinned
  language version requires `fpcheck --full` to report CONTRACT INTACT before the change is merged.
- Every new kernel ships with a bit-exact test against its `reference` twin. Unary f16/bf16 ops are tested
  exhaustively (2^16 inputs); unary f32 ops get an exhaustive 2^32 sweep where it's cheap (~1–5 s), and otherwise
  dense sampling of the boundaries.
- Every new machine or OS: run `fpcheck --full` and commit its record under `docs/fp-baselines/`.
- Every new arithmetic kernel gets a **non-equivalent** mutation check, one that changes the number or
  order of roundings (an `fma`, a reassociation, a reordered loop), which the GPU==CPU test must catch.
  Commuting the operands of a single IEEE `+` or `*` is bit-identical, so it is not a valid mutation (seen
  with RoPE: swapping `a*c + b*s` to `b*s + a*c` passes, as it should; fusing to `fma` is caught). The
  query-tile chunked `RelSinkAttention` VJP mutation checks (descending vs ascending `dK`/`dV` fold, `dt` vs
  `F32` fold, `-0.0 -> +0.0` normalization, clamped bucket order, 256-lane `w0` alignment, and SWA mask) live
  in [`vjp_edges_and_mutants.rs`](../crates/rustymetal/tests/inkling2_long_ctx/vjp_edges_and_mutants.rs).
  [`vjp_parity.rs`](../crates/rustymetal/tests/inkling2_long_ctx/vjp_parity.rs) checks the
  300-row ragged tail for bit parity and requires finite gradients with 200 keys.
- [`gauge_lint`](../crates/policy/tests/gauge_lint/main.rs) checks specialized architecture dispositions,
  GGUF LoRA RoPE mapping, host `exp` and `ln` calls in WSP and abliteration, WSP example tap sites,
  and the relative floor and cap in norm-preserving rescaling. [Developer checks](developing.md#engineering-rules)

## Running

```
cargo run  --release -p rustymetal-kernels --bin fpcheck -- --full   # versioned contract check -> docs/fp-baselines/
cargo test --release                                     # fast suite (~1 s of GPU work)
cargo test --release -- --ignored --nocapture            # exhaustive 2^32 sweeps (~10 s total)
```

Run both on every macOS or Xcode update and on every new chip.
