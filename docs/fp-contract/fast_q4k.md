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
  - 16-byte header load: `hdr = *reinterpret_cast<device const uint4*>(blk)` (`d = float(dd.x)`, `dmin = float(dd.y)` from `as_type<half2>(hdr.x)`).
  - 6-bit scales: `c >= 2` selects the high-sub-block reconstruction (`(s2 & 0x0f0f0f0f) | ((s0 & 0xc0c0c0c0) >> 2)` and the matching min word from `s2`/`s1`); otherwise the low 6-bit masks `s0 & 0x3f3f3f3f` and `s1 & 0x3f3f3f3f`. `sc_sh = (c & 1) << 4` then yields `(sc0, sc1)` / `(mn0, mn1)` for sub-blocks `2*c` and `2*c + 1`, matching `reference::gguf::scale_min_k4` (`get_scale_min_k4`).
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
  - Optional MoE bias on the qmv epilogue only, when `P.aux != 0`: `s += t1_to_f32(BIAS[e * P.n + col])`. Host eligibility admits only `aux <= 1`, so on the fast path this is `aux == 1`. The act kernel does not read `BIAS`; there `P.aux != 0` only selects GeGLU.
  - Fused gate/up activation (`act`), then multiplied by `u`. Dense selects GeGLU when `p.m != 0`, MoE when `P.aux != 0`; otherwise SwiGLU.
    - SwiGLU: `(g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f`
    - GeGLU: `inner = 0.7978845608028654f * (g + 0.044715f * g * g * g)`, then `0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)))`
  - Single output conversion `t1_from_f32<T>(...)`.
- **Schedule** (`q4k_schedule` in `crates/rustymetal/src/eval/fast_quant.rs`): fused `act` is `(2, 2)`; otherwise `n >= 65536` → `(3, 4)`, `n < 4096` → `(2, 2)`, `k >= 16384` → `(6, 1)`, else `(6, 2)`. MoE does not use that table: `t1_moe_gguf_q4k_qmv` is fixed `(2, 2)` and `t1_moe_gguf_q4k_act` is fixed `(2, 4)` (`moe/fast_dispatch.rs`).

Under `CompileOptions::fast_t1()` (`math_mode(fast)`, `fp contract(on)`), the compiler may contract adjacent products and additions to FMA; the source expression structure above is the pinned specification.

## Bounded Tolerance & Cancellation Bound

Unlike per-element `fma(d * sc, q, -dmin * m)`, the localized regrouped form subtracts the super-block `dmin * m * sum(x)` term after forming the 16-element `sum(q * x)`. When a massive activation lands on an exact-zero weight (`d * sc * q == dmin * m`), cancellation is bounded by the magnitude of the two regrouped terms rather than `sum |w_k * x_k|`.

Define for each super-block `sb` and lane half `j` (group `g = (sb, j)`, `sb = 0..nsb-1`, `j = 0..7`, covering 16 low-nibble and 16 high-nibble elements):
$$M_g = |d| \cdot (|sc_0| \cdot |\text{dot\_lo}_g| + |sc_1| \cdot |\text{dot\_hi}_g|) + |d_{\min}| \cdot (|m_0| \cdot |x_{\text{sum\_lo}, g}| + |m_1| \cdot |x_{\text{sum\_hi}, g}|)$$

Against T2 Exact (`try_gguf_matmul` / `try_gather_gguf_matmul`) in `f32` (depth-4 16-element pairwise tree):
$$|\Delta_{\text{row}}| \le 8 \cdot 2^{-23} \cdot \sum_{g} M_g$$

Ordinary inputs are tested at `2e-5 * scale` (F32), `2e-3 * scale` (F16), and `1.6e-2 * scale` (BF16) by `t1_interleaved_decode_kernels_match_t2_exact_on_every_schedule` (`crates/rustymetal/tests/fast_t1_gguf/gguf_core.rs`). The qmv rows of the massive-activation test (`K = 2048`) and the DC-offset qmv rows (`K = 1024`) assert `|Δ_row| <= 8 * 2^-23 * Σ M_g` in that file; the MoE DC-offset qmv rows assert the same bound in `tests/fast_t1_profiled/moe_q4k.rs`. The fused-act half of the massive-activation test uses a propagated bound, not that bare assert.

## Determinism, Invariance, and Safety Guards

- **0-ULP invariance** (`t1_q4k_dc_offset_and_zero_ulp_schedule_batch_slice_dense_moe_invariance`): identical `to_bits()` across `(NR, NSG)` schedules (`(2, 2)`, `(3, 4)`, `(6, 1)`, `(6, 2)`), across `batch = 1` vs `batch = 3`, across odd-row `try_slice_rows`, and between dense `t1_gguf_q4k_{qmv,act}` and MoE `t1_moe_gguf_q4k_{qmv,act}` for both SwiGLU and GeGLU on matching rows. The `(6, 1)` pair is `n = 64, K = 16384` against `n = 4096, K = 16384`. The `8 * 2^-23` asserts in that test are the `K = 1024` DC-offset rows, not the `K = 16384` schedule pair.
- **MoE safety guards:**
  - Host eligibility (`use_moe_q4k_il`) requires `fmt == Q4K`, unbucketed dispatch
    under the [active T1 MoE threshold](moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only),
    `rows < 32`, `k > 0`, `K % 256 == 0`, `aux <= 1`, `x_cs == 1`, `x_off % 4 == 0`,
    `(t <= 1 || x_ts % 4 == 0)`, `(kk <= 1 || x_js % 4 == 0)`, and a 16-byte-aligned
    `QS` byte offset. Unbucketed rows that fail the specialised layout checks use
    the generic `t1_moe_gguf_qmv[_act]` path.
  - Kernel bounds: lane 0 writes canonical quiet NaN (`0x7fc00000u`) for `col < P.n` when `e >= P.e`, then returns before reading `QS`; expert rows use `t1_gg_exp_rows(P, P.n)` for split-expert views; the partial-row path clamps with `min(n_base + r, P.n - 1u)`. The dense kernels clamp the same way with `p.n`.
- **Spillcheck coverage:** `spillcheck` enumerates 21 Q4_K decode pipelines (15 dense `t1_gguf_q4k_*`: 4 qmv schedules × 3 dtypes plus one act schedule × 3 dtypes; 6 MoE `t1_moe_gguf_q4k_*`: qmv `(2, 2)` and act `(2, 4)` × 3 dtypes). `crates/kernels/src/bin/spillcheck.rs` asserts those name counts (`count("t1_gguf_q4k_") == 15`, `count("t1_moe_gguf_q4k_") == 6`). The process exits 0 only when both `kernelRegisterSpill` and `kernelThreadInvariantRegisterSpill` are clear. On macOS 27.3 `26C62`, Metal sets the platform-wide thread-invariant bit on existing T1 decode kernels (including `q6k` and `q40`), so a green exit is not a register-spill result. This note does not record a `kernelRegisterSpill=0` measurement for the 8-lane pipelines.
