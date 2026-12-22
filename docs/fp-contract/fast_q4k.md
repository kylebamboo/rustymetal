# FP Contract: Tier T1 Regrouped Q4_K Decode QMV (Dense & MoE)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Scope and Tier Isolation

This note specifies the Tier T1 (`ExecMode::Fast`) single-token / decode Q4_K kernels:
- Dense decode: `t1_gguf_q4k_qmv_nr{2_sg2,3_sg4,6_sg1,6_sg2}_<dt>` and `t1_gguf_q4k_act_nr2_sg2_<dt>` in `crates/kernels/src/msl/fast/gguf_q4k_t1.metal` (`Domain::FastGguf`).
- MoE decode: `t1_moe_gguf_q4k_qmv_nr2_sg2_<dt>` and `t1_moe_gguf_q4k_act_nr2_sg4_<dt>` in `crates/kernels/src/msl/fast/moe_q4k_t1.metal` (`Domain::FastMoe`).

This is a **T1 (`ExecMode::Fast`)** specification: it is deterministic (T0) on a given chip and OS, bounded against T2 Exact, and never alters **T2 (`ExecMode::Exact`)** (`--exact`, `--t2`, `--cpu`, `try_gguf_matmul`, `try_gather_gguf_matmul`, autodiff, or `crates/kernels/src/msl/*.metal`).

## Pinned Numerical Sequence

Each 32-lane simdgroup assigns **8 lanes per super-block** and walks super-blocks `sb = lane >> 3; sb < nsb; sb += 4` (`nsb = K >> 8`, `K % 256 == 0`, 4 super-blocks per iteration, 32 elements per lane) in strictly ascending `sb` order:

- Lane assignment: `j = lane & 7` (`0..7`), `c = j >> 1` (`0..3`, 64-element chunk), `h = j & 1` (`0..1`, 16-element half).
- Activation load (`t1_q4k_load_x`, computed once per `sb` and reused across all `NR` rows, and across gate + up in `act`):
  - `x[0..4]` = `float4(xp[0..4])` (16 low-nibble elements of chunk `c`, half `h`, widened exactly to `f32`)
  - `x[4..8]` = `float4(xp[8..12])` (16 high-nibble elements of chunk `c`, half `h`, widened exactly to `f32`)
  - Pairwise 16-element activation sums (depth-4 tree, `sum4(v) = (v.x + v.y) + (v.z + v.w)`):
    - `x_sum_lo = (sum4(x[0]) + sum4(x[1])) + (sum4(x[2]) + sum4(x[3]))`
    - `x_sum_hi = (sum4(x[4]) + sum4(x[5])) + (sum4(x[6]) + sum4(x[7]))`
- Weight & header load (16-byte alignment contract; super-block `blk` is 36 `u32` words = 144 bytes, `144 % 16 == 0`):
  - 16-byte quant load: `q = *reinterpret_cast<device const uint4*>(blk + 4u + c * 8u + h * 4u)` (max byte offset `143 < 144`).
  - 16-byte header load: `hdr = *reinterpret_cast<device const uint4*>(blk)` (`d = float(dd.x)`, `dmin = float(dd.y)` from `as_type<half2>(hdr.x)`, and branchless 6-bit `(sc0, mn0)` / `(sc1, mn1)` for sub-blocks `2*c` and `2*c + 1` matching `get_scale_min_k4`).
- Unpack & pairwise 16-element quant dots (all `f32`, no `half` intermediate, no per-element `fma(q, d1, neg_m1)`):
  - `q_lo[i] = float4(as_type<uchar4>(q[i] & 0x0f0f0f0fu))`
  - `q_hi[i] = float4(as_type<uchar4>((q[i] >> 4u) & 0x0f0f0f0fu))`
  - `dot_lo = (dot(x[0], q_lo[0]) + dot(x[1], q_lo[1])) + (dot(x[2], q_lo[2]) + dot(x[3], q_lo[3]))`
  - `dot_hi = (dot(x[4], q_hi[0]) + dot(x[5], q_hi[1])) + (dot(x[6], q_hi[2]) + dot(x[7], q_hi[3]))`
- **Localized per-`sb` contribution (never hoisted or folded across super-blocks `sb`):**
  - `c_l = d * (float(sc0) * dot_lo + float(sc1) * dot_hi) - dmin * (float(mn0) * x_sum_lo + float(mn1) * x_sum_hi)`
  - Accumulate in ascending `sb` order: `acc[r] += c_l`.
- Final reduction & store:
  - Fixed 32-lane `s = simd_sum(acc[r])`.
  - Optional MoE bias (`P.aux == 1`): `s += t1_to_f32(BIAS[e * P.n + col])`.
  - Fused gate/up activation (`act`): SwiGLU (`(g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f`) or clamped GeGLU (`0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)))`), multiplied by `u`.
  - Single output conversion `t1_from_f32<T>(...)`.

Under `CompileOptions::fast_t1()` (`math_mode(fast)`, `fp contract(on)`), the compiler may contract adjacent products and additions to FMA; the source expression structure above is the pinned specification.

## Bounded Tolerance & Cancellation Bound

Unlike per-element `fma(d * sc, q, -dmin * m)`, the localized regrouped form subtracts the super-block `dmin * m * sum(x)` term after forming the 16-element `sum(q * x)`. When a massive activation lands on an exact-zero weight (`d * sc * q == dmin * m`), cancellation is bounded by the magnitude of the two regrouped terms rather than `sum |w_k * x_k|`.

Define for each super-block `sb` and lane half `j` (group `g = (sb, j)`, `sb = 0..nsb-1`, `j = 0..7`, covering 16 low-nibble and 16 high-nibble elements):
$$M_g = |d| \cdot (|sc_0| \cdot |\text{dot\_lo}_g| + |sc_1| \cdot |\text{dot\_hi}_g|) + |d_{\min}| \cdot (|m_0| \cdot |x_{\text{sum\_lo}, g}| + |m_1| \cdot |x_{\text{sum\_hi}, g}|)$$

Against T2 Exact (`try_gguf_matmul` / `try_gather_gguf_matmul`) in `f32` (depth-4 16-element pairwise tree):
$$|\Delta_{\text{row}}| \le 8 \cdot 2^{-23} \cdot \sum_{g} M_g$$

Typical ordinary-input relative error is `<= 2e-7` of row scale (comfortably within the `2e-5 * scale` F32, `2e-3 * scale` F16, and `1.6e-2 * scale` BF16 decode tolerances).

## Determinism, Invariance, and Safety Guards

- **T0 determinism & 0-ULP invariance:** Identical `to_bits()` across repeated calls, across `(NR, NSG)` schedules (`(2, 2)`, `(3, 4)`, `(6, 1)`, `(6, 2)`), across `batch = 1` vs `batch = 3`, across row slices (`try_slice_rows`), and between dense `t1_gguf_q4k_qmv` and MoE `t1_moe_gguf_q4k_qmv` (and `act` vs `swiglu`/`geglu`) on matching rows.
- **MoE safety guards:**
  - Host eligibility (`use_moe_q4k_il`): `fmt == Q4K`, unbucketed (`rows < 32` and `!use_fast_bucketed_moe`), `K % 256 == 0`, `aux <= 1`, `x_cs == 1`, `x_off % 4 == 0`, `(t <= 1 || x_ts % 4 == 0)`, `(kk <= 1 || x_js % 4 == 0)`, and 16-byte-aligned `QS` byte offset (`qs_off_bytes % 16 == 0`); otherwise deterministic silent fallback to generic `t1_moe_gguf_qmv[_act]`.
  - Kernel bounds: emits canonical quiet NaN (`0x7fc00000u`) when `e >= P.e` before reading `QS`; respects `t1_gg_exp_rows(P, P.n)` for split-expert views; clamps lane row pointers with `min(n_base + r, P.n - 1u)`.
- **Zero register spills:** Verified `kernelRegisterSpill=0` across all 21 dense and MoE Q4_K decode pipelines by `spillcheck` (note: on macOS 27.3 `26C62`, Metal sets the platform-wide `kernelThreadInvariantRegisterSpill=1` bit across existing T1 decode kernels including `q6k` and `q40`).
