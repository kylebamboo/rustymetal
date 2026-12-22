# FP Contract: Tier T1 Coalesced Regrouped Q4_K Decode QMV (Dense & MoE)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Scope and Tier Isolation

This note specifies the Tier T1 (`ExecMode::Fast`) single-token / decode Q4_K kernels:
- Dense decode: `t1_gguf_q4k_qmv_nr{4,6,8}_sg2_<dt>` and `t1_gguf_q4k_act_nr4_sg2_<dt>` in `crates/kernels/src/msl/fast/gguf_q4k_t1.metal` (`Domain::FastGguf`).
- MoE decode: `t1_moe_gguf_q4k_qmv_nr4_sg2_<dt>` and `t1_moe_gguf_q4k_act_nr4_sg2_<dt>` in `crates/kernels/src/msl/fast/moe_q4k_t1.metal` (`Domain::FastMoe`).

This is a **T1 (`ExecMode::Fast`)** specification: it is deterministic (T0) on a given chip and OS, bounded against T2 Exact, and never alters **T2 (`ExecMode::Exact`)** (`--exact`, `--t2`, `--cpu`, `try_gguf_matmul`, `try_gather_gguf_matmul`, autodiff, or `crates/kernels/src/msl/*.metal`).

## Pinned Numerical Sequence

Each 32-lane simdgroup walks super-blocks `kb = 0, 1, ..., nsb - 1` (`nsb = K >> 8`, `K % 256 == 0`) in strictly ascending order. All 32 lanes cooperate on one 256-element super-block per iteration:

- Lane assignment: `chunk = lane >> 3` (`0..3`), `sub = lane & 7` (`0..7`).
- Activation load (10 VGPRs reused across all `NR` output rows):
  - `x_lo = float4(a4[kb * 64 + chunk * 16 + sub])` (low-nibble elements `64*chunk + 4*sub .. +3`, widened exactly to `f32`)
  - `x_hi = float4(a4[kb * 64 + chunk * 16 + sub + 8])` (high-nibble elements `64*chunk + 32 + 4*sub .. +3`, widened exactly to `f32`)
  - Pairwise 4-element activation sums:
    - `x_sum_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)`
    - `x_sum_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w)`
- Weight & header load (4-byte alignment contract; super-block `blk` is 36 `u32` words = 144 bytes):
  - Coalesced 128-byte quant load: `q = *(device const uint*)(blk + 4u + lane)` (max byte offset `143 < 144`).
  - 4-byte-safe header broadcast: `hdr = *reinterpret_cast<device const packed_uint4*>(blk)` (`d = float(dd.x)`, `dmin = float(dd.y)` from `as_type<half2>(hdr.x)`, and 6-bit `(sc0, mn0)` / `(sc1, mn1)` for sub-blocks `2*chunk` and `2*chunk + 1` matching `get_scale_min_k4`).
- Unpack & pairwise 4-element quant dots (all `f32`, no `half` intermediate):
  - `q_lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu))`
  - `q_hi = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu))`
  - `dot_lo = (q_lo.x * x_lo.x + q_lo.y * x_lo.y) + (q_lo.z * x_lo.z + q_lo.w * x_lo.w)`
  - `dot_hi = (q_hi.x * x_hi.x + q_hi.y * x_hi.y) + (q_hi.z * x_hi.z + q_hi.w * x_hi.w)`
- **Localized per-`kb` contribution (never hoisted or folded across super-blocks `kb`):**
  - `c_l = d * (float(sc0) * dot_lo + float(sc1) * dot_hi) - dmin * (float(mn0) * x_sum_lo + float(mn1) * x_sum_hi)`
  - Accumulate in ascending `kb` order: `acc[r] += c_l`.
- Final reduction & store:
  - Fixed 32-lane `s = simd_sum(acc[r])`.
  - Optional MoE bias (`P.aux == 1`): `s += t1_to_f32(BIAS[e * P.n + col])`.
  - Fused gate/up activation (`act`): SwiGLU (`(g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f`) or clamped GeGLU (`0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)))`), multiplied by `u`.
  - Single output conversion `t1_from_f32<T>(...)`.

Under `CompileOptions::fast_t1()` (`math_mode(fast)`, `fp contract(on)`), the compiler may contract adjacent products and additions to FMA; the source expression structure above is the pinned specification.

## Bounded Tolerance & Cancellation Bound

Unlike per-element `fma(d * sc, q, -dmin * m)`, the localized regrouped form subtracts the super-block `dmin * m * sum(x)` term after forming `sum(q * x)`. When a massive activation lands on an exact-zero weight (`d * sc * q == dmin * m`), cancellation is bounded by the magnitude of the two regrouped terms rather than `sum |w_k * x_k|`.

Define for each super-block `kb` and lane `l` (group `g = (kb, l)`):
$$M_g = |d| \cdot (|sc_0| \cdot |\text{dot\_lo}| + |sc_1| \cdot |\text{dot\_hi}|) + |d_{\min}| \cdot (|m_0| \cdot |x_{\text{sum\_lo}}| + |m_1| \cdot |x_{\text{sum\_hi}}|)$$

Against T2 Exact (`try_gguf_matmul` / `try_gather_gguf_matmul`) in `f32`:
$$|\Delta_{\text{row}}| \le 4 \cdot 2^{-23} \cdot \sum_{g} M_g$$

Typical ordinary-input relative error is `<= 2e-7` of row scale (comfortably within the `2e-5 * scale` F32, `2e-3 * scale` F16, and `1.6e-2 * scale` BF16 decode tolerances).

## Determinism, Invariance, and Safety Guards

- **T0 determinism & 0-ULP invariance:** Identical `to_bits()` across repeated calls, across `(NR, NSG)` schedules (`(4, 2)`, `(6, 2)`, `(8, 2)`), across `batch = 1` vs `batch = 3`, across row slices (`try_slice_rows`), and between dense `t1_gguf_q4k_qmv` and MoE `t1_moe_gguf_q4k_qmv` (and `act` vs `swiglu`/`geglu`) on matching rows.
- **MoE safety guards:**
  - Host eligibility (`use_moe_q4k_il`): `fmt == Q4K`, unbucketed (`rows < 32` and `!use_fast_bucketed_moe`), `K % 256 == 0`, `aux <= 1`, `x_cs == 1`, `x_off % 4 == 0`, `(t <= 1 || x_ts % 4 == 0)`, `(kk <= 1 || x_js % 4 == 0)`, and 4-byte-aligned `QS` byte offset (`qs_off_bytes % 4 == 0`); otherwise deterministic silent fallback to generic `t1_moe_gguf_qmv[_act]`.
  - Kernel bounds: emits canonical quiet NaN (`0x7fc00000u`) when `e >= P.e` before reading `QS`; respects `t1_gg_exp_rows(P, P.n)` for split-expert views; clamps lane row pointers with `min(n_base + r, P.n - 1u)`.
- **Zero register spills:** Verified `0/0` (`kernelRegisterSpill=0`, `kernelThreadInvariantRegisterSpill=0`) by `spillcheck`.
