# CUDA Architecture-Suffixed Fast GEMM Contract

This document defines the floating-point, artifact-target, and mode-isolation contract for
architecture-suffixed CUDA Fast (`ExecMode::Fast`, Tier T1) kernels. It is linked from the
[Dual-Mode Execution Policy](../FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
and must be updated before any new specialized SM row, operation tuple, or swizzle schedule is
admitted.

## 1. Strict Exact Firewall (`ExecMode::Exact`)

`ExecMode::Exact` (Tier T2) branches **before** consulting Fast `CudaArchCaps`, the Fast variant
registry, the Fast suffix manifest, or the Fast PTX disk cache.

- Exact remains strictly **0 ULP / bit-for-bit** against `crates/reference` (including signed-zero,
  canonical NaN, DAZ/FTZ tininess-before-rounding, conversion, and accumulation witnesses).
- Exact's embedded C6 fatbin build (`crates/kernels/src/cuda_embed/build_support.rs`) compiles with
  the generic `arch=compute_80,code=compute_80` PTX floor + `RUSTYMETAL_CUDA_ARCHS` CUBINs and exact
  ordered flags `--fmad=false --ftz=true --prec-div=true --prec-sqrt=true -DRX_CUDA_EXACT=1`.
- Exact's runtime C4 NVRTC JIT path (`crates/kernels/src/cuda_runtime/{modules.rs,source.rs}`)
  compiles with the unchanged per-device unsuffixed `--gpu-architecture=compute_<major><minor>`
  target via `NvrtcCompileOptions::bit_exact(sm.0, sm.1)` plus `--std=c++17 -DRX_CUDA_EXACT=1`
  (never suffixed, never routed through Fast).
- Fast's Blackwell floor (`driver >= 12080`, CUDA 12.8+, PTX 8.7+) is **never** applied to Exact.
- Exact effective source/headers, ordered compile flags, serialized Exact manifest, and Exact result
  bits must compare byte-identical with Fast rows enabled, disabled, or poisoned.
- Missing portable Fast registration or a rejected Fast artifact can never divert a Fast request
  into Exact.

## 2. Architecture-Suffixed Fast GEMM Contract Table

Capability rows match checked `(major, minor)` compute capability **exactly**; `sm_120` is never
treated as a superset of `sm_90` or `sm_100`. Unknown required context attributes disable the
affected specialized row.

| Checked CC | Virtual -> Real Target | Instruction Family & Schedule | Active Cluster / Multicast | Min Driver / Compiler / Emitted PTX | Qualification Status |
| --- | --- | --- | --- | --- | --- |
| `(9, 0)` | `compute_90a` -> `sm_90a` | `wgmma.mma_async` (K-major 8x8 core-matrix staging, `fence.proxy.async.shared::cta` on writing lanes before converged CTA barrier, converged `wgmma.fence` / issue / `commit_group` / `wait_group` before reads/reuse) | `cluster = 1`, multicast OFF | `12000` / CUDA `12.0` / PTX `8.0` | Qualification-only (pending paired C5 payback) |
| `(10, 0)` | `compute_100a` -> `sm_100a` | `tcgen05.mma` + TMEM (`512 x 128` 32-bit cells = `256 KiB`/CTA addressable; K-major 8x8 core-matrix staging, `fence.proxy.async.shared::cta` on writing lanes before converged CTA barrier, 4-register zero `disable-output-lane` mask + explicit predicate `enable-input-d`, legal 32-column power-of-two allocation, `cta_group::1`, collective alloc/dealloc, elected issue, mbarrier completion + fences, and Layout F per-warp `(warp * 32) << 16` TMEM readback across all 4 warps; **no `wgmma`**) | `cluster = 1`, multicast OFF | `12080` / CUDA `12.8` / PTX `8.7` | Qualification-only (pending paired C5 payback) |
| `(12, 0)` | `compute_120a` -> `sm_120a` | Warp `mma.sync` only (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`; **no `wgmma`**, **no `tcgen05`**); baseline swizzle OFF | `cluster = 1` (policy ceiling `12` deferred), multicast OFF | `12080` / CUDA `12.8` / PTX `8.7` | Qualification-only (pending paired C5 payback) |

Deferred outside Slice 2: clustered launch (`cluster > 1`) via `cuLaunchKernelEx`, TMA multicast,
CUDA graph capture integration (Slice C5), and `sm_101` / `sm_121` specialized rows.

## 3. First Qualification Candidate: Contiguous Row-Major Dense F16 GEMM

Each of the three instruction families qualifies first on one narrow, deterministic operation tuple:

- **Operation:** Single-batch (`batch = 1`) plain contiguous row-major dense `F16 x F16 -> F16`
  prefill GEMM: `C[m, n] = sum_{k=0..K-1} A[m, k] * B[k, n]`.
- **Dtype & Layout:**
  - `A`: `[M, K]` row-major contiguous (`a_cs == 1`, `a_rs == K`), `F16` (`u16` IEEE binary16 bits),
    16-byte aligned base pointer/offset.
  - `B`: `[K, N]` row-major contiguous (`b_cs == 1`, `b_rs == N`), `F16`, 16-byte aligned base
    pointer/offset.
  - `C`: `[M, N]` row-major contiguous (`c_cs == 1`, `c_rs == N`), `F16`, 16-byte aligned base
    pointer/offset, non-aliasing with `A` and `B` (read-only `A == B` self-products are permitted).
  - Positive dimensions (`M > 0`, `N > 0`, `0 < K <= u32::MAX - 15` so rounded `BK = 16` tile
    iteration never wraps in 32-bit, with widened 64-bit K-loop/tail coordinates inside the
    kernels), checked 64-bit byte spans and launch grid dimensions within the active context's
    queried `max_grid_dim`, `max_block_dim`, `max_threads_per_block`, and non-opt-in
    `max_shared_mem_per_block` ceilings (`warp_size == 32`).
- **Staging, Proxy Ordering, Accumulation & Cast Order:**
  - Inputs remain `F16` through staging; matrix multiply accumulates in `F32` across strictly
    increasing `K` tile order with fixed intra-tile reduction schedule and **no FP atomics**.
  - Async-proxy MMA schedules (`sm_90a` WGMMA and `sm_100a` `tcgen05.mma`) issue
    `fence.proxy.async.shared::cta` on every writing lane after generic shared-memory staging stores
    and before the converged CTA barrier / async MMA issue so generic writes are ordered before
    async-proxy reads (PTX ISA 8.7 §9.7.15.6.1, §9.7.16.5.5).
  - One final round-to-nearest-even (`RN`) `F32 -> F16` narrowing cast occurs at output store.
  - Swizzle is **OFF** in the baseline qualification schedule. Any future swizzled schedule is a
    distinct variant requiring identical logical producer/consumer coordinates after pointer
    advancement and its own paired payback ablation.
- **Tile Ownership & Tail Rule (`RaggedCutoff`):**
  - One CTA owns each output tile (`cluster = 1`).
  - All `M`, `N`, and `K` bounds are checked before global loads and stores.
  - Out-of-bounds staging lanes are explicitly zero-filled with `+0.0h` (`0x0000`) on every `K`
    step so stale shared memory / scratch can never enter an MMA tile; all CTA barriers remain
    converged across active and tail lanes.
  - Non-conforming or ragged tiles must pass poisoned-scratch and output-canary overrun checks.
- **Input Envelope & Error Predicate:**
  - Positive qualification uses finite range-bounded inputs against C4 Exact / `crates/reference` on
    identical `F16` inputs and logical layout under the repository's dense `F16` fixture bound:
    `|got - ref| <= 5e-3 + 5e-3 * |ref|` (matching `docs/FP_CONTRACT.md` and
    `crates/rustymetal/tests/fast_t1_gguf/dense.rs`).
  - Cancellation, subnormal, near-overflow, nonfinite (`±Inf`, `NaN`), and signed-zero witnesses
    are tested explicitly to characterize the admissible envelope and guard/refusal behavior.
  - Missing operand/numeric evidence requires either an independently qualified portable Fast route
    or fail-closed refusal.
  - **Repeat Determinism:** `0 ULP` bit-for-bit identical output across repeated runs on identical
    GPU, driver, compiler/artifact/flags, schedule, dtype/layout, and inputs. No cross-SM bit parity
    is claimed across `sm_90a`, `sm_100a`, and `sm_120a`.
  - `F32`, `BF16`, quantized, and fused variants are excluded from this first qualification and
    require their own approved operation contract (e.g., C5a QMV has distinct per-format predicates
    and decoded-weight guards).

## 4. Artifact Verification, Driver Floors & Pinned Diagnostics

- **Prebuilt First (Zero NVRTC Dependency):** Verified embedded native CUBINs require a trusted
  build manifest binding `(tier, full_suffix, family, variant, entry_symbol, abi_revision,
  compiler_provenance, image_kind, digest)` corroborated by build-time tool inspection (`nvcc`
  version + `cuobjdump`/`nvdisasm` suffix proof + corroborating PTX). A verified embedded native
  image checks driver floor (`>= 12000` on Hopper, `>= 12080` on Blackwell) and digest before
  driver load without touching NVRTC, PTX floor checks, or the JIT disk cache.
- **JIT PTX Route & Actual Suffix Acceptance:** NVRTC 12.8 omits `sm_120a` while `nvcc` 12.8 lists
  `compute_120a` and NVRTC 12.9.1 lists `sm_120a`. Numeric compiler version is only a floor; JIT
  requires an actual exact-option (`--gpu-architecture=compute_Xa`) compile of a live instruction
  witness before consulting the Fast PTX disk cache, plus strict validation of unique emitted
  `.target sm_Xa`, `.version major.minor`, `.address_size 64`, and entry/parameter ABI. Never
  rewrite PTX directives or retry with an unsuffixed or adjacent target.
- **Fast Cache Isolation:** Fast JIT uses a dedicated cache key domain and directory namespace
  distinct from Exact (`PtxCache`), length-framing effective source, headers, tier/variant/suffix,
  family, entry/ABI, ordered flags, compiler version + binary identity, and `Ptx` kind (CUBINs in
  the disk PTX cache are refused). Every hit is revalidated for metadata, PTX header/ABI, and
  current context floors before driver load.
- **Raw Driver Error Classification & Checked Bind:** `cuModuleLoadDataEx` classifies raw
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (`222`) and `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`) before
  C2 wraps errors as `ShaderCompile`. `AUTO_*` diagnostics emit **only** after checked bind
  verifies an active encoder, matching context, reflected `cuFuncGetParamInfo` parameter layout,
  and launch resource bounds.

| Pinned Diagnostic Line | Condition |
| --- | --- |
| `E_CUDA_PTX_FLOOR: CUDA Fast on <sm> requires CUDA 12.8 or newer and PTX 8.7 or newer for JIT` | Blackwell (`sm_100a` / `sm_120a`) driver/compiler/PTX floor failure or raw `222` on Blackwell PTX load (never emitted for Exact; Hopper 12.0/8.0 uses existing typed errors). |
| `E_CUDA_SM_TARGET: CUDA Fast artifact target <actual> does not match <expected>` | Mismatched suffix, tier, family, variant, ABI, image kind, untrusted provenance, bad digest, duplicate slot, Fast cache semantic mismatch, or raw `209`. |
| `E_CUDA_NVRTC_TARGET: installed NVRTC cannot compile <target>` | Missing NVRTC or failed exact-suffix compile acceptance when no verified embedded image matches. |
| `SUBOPTIMAL_FALLBACK: CUDA Fast shape or device is outside the specialized kernel contract` | Ordinary capability/shape/stride/resource miss **only** when an independently registered portable Fast variant is eligible and binds cleanly; otherwise fail closed. |
| `AUTO_SM90_WGMMA`, `AUTO_SM100_TCGEN05`, `AUTO_SM120_MMA_SYNC` | Emitted once after checked bind succeeds for the matching specialized family. |

## 5. Payback Gate & Qualification-Only Default Admission

Slice C5a covers portable packed QMV, dense Flash, and sealed attention and does **not** yet
provide a matching plain contiguous row-major `F16 x F16 -> F16` portable warp-MMA GEMM baseline
for the required `128 x 4096 x 4096` ablation. QMV and Flash baselines measure different
operations and may not be substituted.

Accordingly, all three specialized dense `F16` rows remain **qualification-only** until a matching
portable CUDA Fast warp-MMA entry lands and a paired untraced GPU ablation (`rustmlx-gate bench
--task cuda-check-s2-nvrtc-sm-auto-edit --example bench_cuda_fast_dispatch -- --m 128 --n 4096
--k 4096 --ablate-arch`) demonstrates:

- `median_specialized <= 0.90 * median_portable` (`>= 10%` lower median CUDA-event GPU time,
  including any required operand guard/staging/tail/merge cost),
- identical dense `F16` tolerance (`5e-3 + 5e-3 * |ref|`), layout, shape, GPU, and driver,
- separate swizzle ablation with architecture held fixed, dropping any variant that fails payback.
