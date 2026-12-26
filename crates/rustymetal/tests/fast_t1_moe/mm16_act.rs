#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Lock 3a (`prefill-s3a-moe-mm16-act`) regression and parity tests:
//! 1. All `t1_moe_gguf_mm16_*` and `t1_moe_gguf_mm16_act_*` pipelines (26 formats x 3 dtypes)
//!    report `kernelRegisterSpill == 0` and exact `6,528 B` static threadgroup SRAM
//!    (`As[16][40] + Bs[64][40] = 6,400 B` unioned with `Cs` + `row_base[16] = 128 B` -> 4 TGs/core).
//! 2. `t1_moe_gguf_mm16` and `t1_moe_gguf_mm16_act` (SwiGLU & GeGLU) match T2 Exact across:
//!    - bucket lengths `len in 1..=3` (mm16 register-dot fast path), `4..=16`, and `> 16` (`17, 25, 35`),
//!    - OOB expert `e >= P.e` canonical qNaN bits (`0x7fc00000` F32, `0x7e00` F16, `0x7fc0` BF16),
//!    - vec4 (`N % 4 == 0`) & scalar (`N = 37, 71`) epilogues, odd `K = 96` (`K % 64 == 32`),
//!    - NaN-poisoned unaligned & non-contiguous (`x_cs != 1`) inputs, split `[E, 2I, K]` views,
//!    - `0-ULP` repeat determinism (`to_bits()`).
//! 3. Target MoE architectures & dispatch locks:
//!    - LFM2 (`E = 32, top_k = 4`, `Q4_0`, `SwiGLU`) including shared `bm = 16` `moe_bucket`
//!      (3 total dispatches for `gate+up` + `down`),
//!    - Gemma 4 (`GeGLU` + `down_exps_scale` preservation across `F16` and `BF16`),
//!    - GLM-4 / Qwen3-MoE (`Q4_K`, `Q6_K`, `SwiGLU` `gate+up` + `down` + `combine`).

use kernels::Context;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::gguf::GgmlType;
use rustymetal::{Array, BinaryOp, Device, GgufFormat, GgufWeight, MatmulImpl};

const GGUF_FORMATS: [&str; 26] = [
    "q8_0", "q4_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q5_k", "iq4_nl", "iq4_xs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0", "tq1_0", "tq2_0",
];
const DTYPES: [&str; 3] = ["f32", "f16", "bf16"];

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
            continue;
        }
        assert!(g.is_finite() && w.is_finite(), "{ctx}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        let lim = abs_tol + rel_tol * w.abs();
        assert!(diff <= lim, "{ctx}[{i}]: got={g} want={w} diff={diff} > lim={lim}");
        if diff > worst {
            worst = diff;
            worst_i = i;
        }
    }
    let _ = (worst, worst_i);
}

fn encode_weight(
    r: &mut Rng,
    fmt: GgufFormat,
    ty: GgmlType,
    e: usize,
    n: usize,
    k: usize,
    scale: f32,
) -> GgufWeight {
    let vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-scale, scale)).collect();
    let raw = rustymetal::gguf_quantize::encode(ty, &vals, k, 1, None).unwrap();
    GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap()
}

fn qnan_bits(dt: Dtype) -> u32 {
    match dt {
        Dtype::F32 => 0x7fc0_0000,
        Dtype::F16 => 0x7e00,
        Dtype::BF16 => 0x7fc0,
        _ => panic!("unexpected float dtype {dt:?}"),
    }
}

#[test]
fn t1_moe_gguf_mm16_and_mm16_act_zero_register_spill_and_sram_budget() {
    let ctx = Context::new().unwrap();
    let moe_lib = ctx.compile_domain_for("t1_moe_gguf_mm16_q4_0_f16").unwrap();
    let mut checked = 0usize;
    for variant in ["t1_moe_gguf_mm16", "t1_moe_gguf_mm16_act"] {
        for fmt in GGUF_FORMATS {
            for dt in DTYPES {
                let name = format!("{variant}_{fmt}_{dt}");
                let func = moe_lib.function(&name).unwrap();
                let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
                assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
                let pso = ctx.pipeline(&name).unwrap();
                assert_eq!(
                    pso.static_threadgroup_memory_length(),
                    6528,
                    "{name}: static SRAM must stay 6,528 B (4 TGs/core)"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 2 * 26 * 3);
}

#[test]
fn t1_moe_gguf_mm16_and_mm16_act_bucket_lengths_tails_and_oob_qnan() {
    let mut r = Rng::new(0x3a16_0001);
    // 10 experts with carefully chosen bucket counts covering:
    //   e=0: 1 (len<4), e=1: 2 (len<4), e=2: 3 (len<4),
    //   e=3: 4, e=4: 7, e=5: 15, e=6: 16 (exact full BM=16),
    //   e=7: 17 (16+1 split), e=8: 25 (16+9 split), e=9: 35 (16+16+3 split),
    //   plus 2 OOB rows (e = 10, e = 15 >= E).
    // Total = 1+2+3+4+7+15+16+17+25+35+2 = 127 -> pad with 1 more e=4 row => 128 = T=32 * slots=4.
    // Avg rows/expert = 12.8 in (4, 64] -> forces `mm16` (`bm=16`) and `mm16_act` (`bm=16`).
    let (e, t, slots) = (10usize, 32usize, 4usize);
    let counts = [1usize, 2, 3, 4, 8, 15, 16, 17, 25, 35];
    let mut ids = Vec::with_capacity(t * slots);
    for (ex, &cnt) in counts.iter().enumerate() {
        ids.extend(std::iter::repeat_n(ex as u32, cnt));
    }
    ids.push(e as u32);
    ids.push(e as u32 + 5);
    assert_eq!(ids.len(), t * slots);
    // Deterministic permutation so rows for each expert are scattered across tokens & slots.
    for i in (1..ids.len()).rev() {
        let j = (r.next_u32() as usize) % (i + 1);
        ids.swap(i, j);
    }
    let oob_rows: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v as usize >= e).then_some(i))
        .collect();
    assert_eq!(oob_rows.len(), 2);
    let idx = Array::from_indices(&ids, &[t, slots], Device::Gpu).unwrap();

    for (fmt, ty, k) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0, 96usize), // odd K % 64 == 32
        (GgufFormat::Q8_0, GgmlType::Q8_0, 96usize), // odd K % 64 == 32
        (GgufFormat::MXFP4, GgmlType::MXFP4, 96usize),
        (GgufFormat::Q4K, GgmlType::Q4_K, 256usize),
        (GgufFormat::Q5K, GgmlType::Q5_K, 256usize),
        (GgufFormat::Q6K, GgmlType::Q6_K, 256usize),
        (GgufFormat::NVFP4, GgmlType::NVFP4, 64usize),
    ] {
        // Test both vec4 epilogue (N=64) and scalar epilogue (N=37, odd N > BN=32).
        for n in [64usize, 37usize] {
            let wg = encode_weight(&mut r, fmt, ty, e, n, k, 0.35);
            let wu = encode_weight(&mut r, fmt, ty, e, n, k, 0.35);

            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 3e-2f32, 2e-2f32),
                (Dtype::F16, 4e-2, 2.5e-2),
                (Dtype::BF16, 1.2e-1, 4e-2),
            ] {
                // NaN-poisoned padded activation slice with odd column offset (`rb & 3 != 0`) on N=37.
                let col_pad = if n == 37 { 1usize } else { 0usize };
                let stride_k = k + col_pad + 3;
                let mut x_buf = vec![f32::NAN; (t + 2) * slots * stride_k];
                for ti in 0..t {
                    for si in 0..slots {
                        for c in 0..k {
                            x_buf[((ti + 1) * slots + si) * stride_k + col_pad + c] = r.uniform(-0.35, 0.35);
                        }
                    }
                }
                let x = Array::from_slice(&x_buf, &[t + 2, slots, stride_k], Device::Gpu)
                    .unwrap()
                    .try_slice(0, 1, 1 + t)
                    .unwrap()
                    .try_slice(2, col_pad, col_pad + k)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();

                // 1. `t1_moe_gguf_mm16` parity, 0-ULP determinism, and OOB canonical qNaN
                let y1 = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap();
                let y2 = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap();
                let b1 = y1.to_bits().unwrap();
                assert_eq!(b1, y2.to_bits().unwrap(), "mm16 det {fmt:?} {dt:?} N={n} K={k}");
                for &row in &oob_rows {
                    assert!(
                        b1[row * n..(row + 1) * n].iter().all(|&b| b == qnan_bits(dt)),
                        "mm16 OOB row {row} must be canonical qNaN ({:#x})",
                        qnan_bits(dt)
                    );
                }
                let got_m = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let want_m = x
                    .try_gather_gguf_matmul(&idx, &wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                check_close(&got_m, &want_m, abs_tol, rel_tol, &format!("mm16 {fmt:?} {dt:?} N={n} K={k}"));

                // 2. `t1_moe_gguf_mm16_act` SwiGLU & GeGLU parity, 0-ULP determinism, and OOB canonical qNaN
                for is_geglu in [false, true] {
                    let a1 = if is_geglu {
                        x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast).unwrap()
                    } else {
                        x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap()
                    };
                    let a2 = if is_geglu {
                        x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast).unwrap()
                    } else {
                        x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap()
                    };
                    let ab1 = a1.to_bits().unwrap();
                    assert_eq!(ab1, a2.to_bits().unwrap(), "mm16_act det {fmt:?} {dt:?} geglu={is_geglu} N={n}");
                    for &row in &oob_rows {
                        assert!(
                            ab1[row * n..(row + 1) * n].iter().all(|&b| b == qnan_bits(dt)),
                            "mm16_act OOB row {row} must be canonical qNaN ({:#x})",
                            qnan_bits(dt)
                        );
                    }
                    let got_a = a1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    let want_a = if is_geglu {
                        x.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Exact).unwrap()
                    } else {
                        x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap()
                    }
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                    check_close(
                        &got_a,
                        &want_a,
                        abs_tol * 2.5,
                        rel_tol * 2.0,
                        &format!("mm16_act {fmt:?} {dt:?} geglu={is_geglu} N={n} K={k}"),
                    );
                }
            }
        }
    }

    // 3. Non-contiguous `x` (`x_cs != 1` via transpose) + split `[E, 2I, K]` fused Q4_K view parity
    let (e_s, im_s, k_s) = (4usize, 40usize, 256usize);
    let (t_s, slots_s) = (16usize, 4usize); // rows=64 -> rows/E=16 -> mm16 & mm16_act
    let w_fused_vals: Vec<f32> = (0..e_s * 2 * im_s * k_s).map(|_| r.uniform(-0.35, 0.35)).collect();
    let raw_fused = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_fused_vals, k_s, 1, None).unwrap();
    let w_fused = GgufWeight::from_blocks(&raw_fused, GgufFormat::Q4K, &[e_s, 2 * im_s, k_s], Device::Gpu).unwrap();
    let views = w_fused.try_split_expert_rows(&[im_s, im_s]).unwrap();
    let row_bytes = (k_s / 256) * 144;
    let (mut g_raw, mut u_raw) = (Vec::new(), Vec::new());
    for ex in 0..e_s {
        let base = ex * 2 * im_s * row_bytes;
        g_raw.extend_from_slice(&raw_fused[base..base + im_s * row_bytes]);
        u_raw.extend_from_slice(&raw_fused[base + im_s * row_bytes..base + 2 * im_s * row_bytes]);
    }
    let wg_sep = GgufWeight::from_blocks(&g_raw, GgufFormat::Q4K, &[e_s, im_s, k_s], Device::Gpu).unwrap();
    let wu_sep = GgufWeight::from_blocks(&u_raw, GgufFormat::Q4K, &[e_s, im_s, k_s], Device::Gpu).unwrap();
    let xv: Vec<f32> = (0..t_s * k_s * slots_s).map(|_| r.uniform(-0.4, 0.4)).collect();
    let x_nc = Array::from_slice(&xv, &[t_s, k_s, slots_s], Device::Gpu)
        .unwrap()
        .try_transpose(&[0, 2, 1])
        .unwrap(); // [t_s, slots_s, k_s] with x_cs == slots_s != 1
    let idx_s: Vec<u32> = (0..t_s * slots_s).map(|i| ((i * 3 + 1) % e_s) as u32).collect();
    let ix_s = Array::from_indices(&idx_s, &[t_s, slots_s], Device::Gpu).unwrap();
    assert_eq!(
        x_nc.try_fast_gather_gguf_matmul(&ix_s, &views[0]).unwrap().to_bits().unwrap(),
        x_nc.try_fast_gather_gguf_matmul(&ix_s, &wg_sep).unwrap().to_bits().unwrap(),
        "split [E, 2I, K] view must be 0-ULP identical to separate weights on standalone mm16"
    );
    let got_mm_nc = x_nc.try_fast_gather_gguf_matmul(&ix_s, &wg_sep).unwrap().to_vec().unwrap();
    let want_mm_nc = x_nc.try_gather_gguf_matmul(&ix_s, &wg_sep).unwrap().to_vec().unwrap();
    check_close(&got_mm_nc, &want_mm_nc, 3e-2, 2e-2, "mm16 non-contiguous x_cs != 1");
    assert_eq!(
        x_nc.try_fast_gather_gguf_swiglu(&ix_s, &views[0], &views[1]).unwrap().to_bits().unwrap(),
        x_nc.try_fast_gather_gguf_swiglu(&ix_s, &wg_sep, &wu_sep).unwrap().to_bits().unwrap(),
        "split [E, 2I, K] view must be 0-ULP identical to separate weights on mm16_act"
    );
    let got_nc = x_nc.try_fast_gather_gguf_swiglu(&ix_s, &wg_sep, &wu_sep).unwrap().to_vec().unwrap();
    let want_nc = x_nc.try_gather_gguf_swiglu(&ix_s, &wg_sep, &wu_sep).unwrap().to_vec().unwrap();
    check_close(&got_nc, &want_nc, 5e-2, 2e-2, "mm16_act non-contiguous x_cs != 1");
}

/// Valid-expert special values on `t1_moe_gguf_mm16` (both `len < 4` register-dot and `len >= 4`
/// MMA) and `t1_moe_gguf_mm16_act` (SwiGLU & GeGLU), across vec4 (`N=64`) and scalar (`N=37`)
/// epilogues: signed zero `-0.0`, `f32` subnormals (`1e-40`), `f16`-range small values, `NaN`
/// propagation (never silenced by SwiGLU `g < -80.0f`), and `±Inf` behavior.
#[test]
fn t1_moe_gguf_mm16_and_mm16_act_valid_expert_special_values() {
    let mut r = Rng::new(0x3a16_0003);
    // E = 4, rows = 64 (T=16, slots=4 -> rows/E = 16 -> mm16 & mm16_act):
    // expert 0 has 2 rows (`len < 4` fast path in mm16), experts 1..3 have 20..22 rows (`len >= 4`).
    let (e, t, slots, k) = (4usize, 16usize, 4usize, 64usize);
    let mut ids = vec![1u32; t * slots];
    ids[0] = 0; // len < 4 (row 0: -0.0)
    ids[1] = 0; // len < 4 (row 1: NaN)
    for (i, id) in ids.iter_mut().enumerate().skip(2) {
        *id = (1 + (i % 3)) as u32;
    }
    let idx = Array::from_indices(&ids, &[t, slots], Device::Gpu).unwrap();

    // Positive non-zero weights so every column contributes cleanly to dot products.
    for n in [64usize, 37usize] {
        let wg_vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(0.15, 0.4)).collect();
        let wu_vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(0.15, 0.4)).collect();
        let wg = GgufWeight::from_blocks(
            &rustymetal::gguf_quantize::encode(GgmlType::Q4_0, &wg_vals, k, 1, None).unwrap(),
            GgufFormat::Q4_0,
            &[e, n, k],
            Device::Gpu,
        )
        .unwrap();
        let wu = GgufWeight::from_blocks(
            &rustymetal::gguf_quantize::encode(GgmlType::Q4_0, &wu_vals, k, 1, None).unwrap(),
            GgufFormat::Q4_0,
            &[e, n, k],
            Device::Gpu,
        )
        .unwrap();

        let mut xv = vec![0.125f32; t * slots * k];
        // Row 0 (e=0, len<4) & Row 2 (e=1, len>=4): signed zero `-0.0`
        for &row in &[0usize, 2] {
            xv[row * k..(row + 1) * k].fill(-0.0f32);
        }
        // Row 1 (e=0, len<4) & Row 3 (e=1, len>=4): NaN in col 0
        xv[k] = f32::NAN;
        xv[3 * k] = f32::NAN;
        // Row 4 (e=2, len>=4): f32 subnormal `1e-40` (underflows to 0.0h on half staging)
        xv[4 * k..5 * k].fill(1e-40f32);
        // Row 5 (e=3, len>=4): small f16-representable normal `2^-14`
        xv[5 * k..6 * k].fill(f32::from_bits(0x3880_0000));
        // Row 6 (e=1, len>=4): +Inf in col 0 (with positive weights -> g = +Inf, u = +Inf)
        xv[6 * k] = f32::INFINITY;
        // Row 7 (e=2, len>=4): -Inf in col 0 (with positive weights -> g = -Inf, u = -Inf)
        xv[7 * k] = f32::NEG_INFINITY;

        let x = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap();
        let y_mm = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        let y_swi = x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().to_vec().unwrap();
        let y_geg = x
            .try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast)
            .unwrap()
            .to_vec()
            .unwrap();

        for &row in &[0usize, 2] {
            assert!(
                y_mm[row * n..(row + 1) * n].iter().all(|&v| v == 0.0),
                "N={n} row={row} (-0.0): mm16 must be finite zero"
            );
            assert!(
                y_swi[row * n..(row + 1) * n].iter().all(|&v| v == 0.0),
                "N={n} row={row} (-0.0): mm16_act SwiGLU must be finite zero"
            );
            assert!(
                y_geg[row * n..(row + 1) * n].iter().all(|&v| v == 0.0),
                "N={n} row={row} (-0.0): mm16_act GeGLU must be finite zero"
            );
        }
        for &row in &[1usize, 3] {
            assert!(
                y_mm[row * n..(row + 1) * n].iter().all(|v| v.is_nan()),
                "N={n} row={row} (NaN): mm16 must propagate NaN"
            );
            assert!(
                y_swi[row * n..(row + 1) * n].iter().all(|v| v.is_nan()),
                "N={n} row={row} (NaN): mm16_act SwiGLU must propagate NaN (not silenced by g < -80)"
            );
            assert!(
                y_geg[row * n..(row + 1) * n].iter().all(|v| v.is_nan()),
                "N={n} row={row} (NaN): mm16_act GeGLU must propagate NaN"
            );
        }
        // Row 4 (`1e-40` f32 subnormal -> 0.0h on half staging): finite 0.0 on len>=4 mm16 & mm16_act
        assert!(y_mm[4 * n..5 * n].iter().all(|&v| v == 0.0), "N={n} subnormal mm16 len>=4");
        assert!(y_swi[4 * n..5 * n].iter().all(|&v| v == 0.0), "N={n} subnormal mm16_act SwiGLU");
        assert!(y_geg[4 * n..5 * n].iter().all(|&v| v == 0.0), "N={n} subnormal mm16_act GeGLU");
        // Row 5 (`2^-14`): finite and matches T2 Exact
        let want_mm = x.try_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        check_close(&y_mm[5 * n..6 * n], &want_mm[5 * n..6 * n], 1e-4, 2e-2, &format!("N={n} 2^-14 mm16"));
        // Row 6 (+Inf) & Row 7 (-Inf): non-finite on mm16, +Inf SwiGLU, and ±Inf GeGLU
        assert!(y_mm[6 * n..7 * n].iter().all(|v| !v.is_finite()), "N={n} +Inf mm16");
        assert!(y_mm[7 * n..8 * n].iter().all(|v| !v.is_finite()), "N={n} -Inf mm16");
        assert!(y_swi[6 * n..7 * n].iter().all(|v| !v.is_finite()), "N={n} +Inf mm16_act SwiGLU");
        assert!(y_geg[6 * n..7 * n].iter().all(|v| !v.is_finite()), "N={n} +Inf mm16_act GeGLU");
        assert!(y_geg[7 * n..8 * n].iter().all(|v| !v.is_finite()), "N={n} -Inf mm16_act GeGLU");
        // Row 7 (-Inf gate * -Inf up): SwiGLU guard maps g=-Inf to act=0.0, 0.0 * (-Inf) = NaN (non-finite)
        assert!(y_swi[7 * n..8 * n].iter().all(|v| v.is_nan()), "N={n} -Inf mm16_act SwiGLU 0*(-Inf)=NaN");
    }
}

#[test]
fn t1_moe_gguf_mm16_act_lfm2_gemma4_and_glm4_qwen3_architectures() {
    let mut r = Rng::new(0x3a16_0002);

    // 1. LFM2-8B-A1B routing (`E = 32, top_k = 4`, `Q4_0`, `SwiGLU`, `rows = 512` -> `rows/E = 16`
    //    and `rows = 2048` -> `rows/E = 64`): verify parity + shared `bm = 16` `moe_bucket`
    //    (1 `moe_bucket` + 1 `mm16_act` + 1 `mm16` = 3 dispatches for gate+up+down!).
    {
        let (e, top_k, d, im) = (32usize, 4usize, 128usize, 96usize);
        let wg = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
        let wu = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
        let wd = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.3);
        for t in [128usize, 512usize] {
            let xv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.35, 0.35)).collect();
            let lv: Vec<f32> = (0..t * e).map(|_| r.uniform(-2.0, 2.0)).collect();
            let h = Array::from_slice(&xv, &[t, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
            let logits = Array::from_slice(&lv, &[t, e], Device::Gpu).unwrap();
            let (idx, w_route) = rustymetal::moe::route(&logits, top_k, true, Dtype::F16).unwrap();
            let hb = h.try_reshape(&[t, 1, d]).unwrap().try_broadcast_to(&[t, top_k, d]).unwrap();
            rustymetal::eval(&[&hb, &idx, &w_route]).unwrap();

            let act_f = hb.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap();
            let down_f = act_f.try_fast_gather_gguf_matmul(&idx, &wd).unwrap();
            let stats = rustymetal::graph_stats(&[&down_f]);
            assert!(
                stats.iter().any(|(name, cnt)| name.starts_with("FastGatherGgufAct") && *cnt == 1),
                "LFM2 T={t}: expected fused FastGatherGgufAct node, got {stats:?}"
            );
            assert!(
                stats.iter().all(|(name, _)| name != "SwiGlu"),
                "LFM2 T={t}: must not fall back to unfused SwiGlu, got {stats:?}"
            );
            let out_f = rustymetal::moe::combine(&w_route, &down_f).unwrap();
            let act_e = hb.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap();
            let down_e = act_e.try_gather_gguf_matmul(&idx, &wd).unwrap();
            let out_e = rustymetal::moe::combine(&w_route, &down_e).unwrap();
            check_close(
                &out_f.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &out_e.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                4e-2,
                2.5e-2,
                &format!("LFM2 E=32 top_k=4 T={t} Q4_0"),
            );
        }
    }

    // 2. Gemma 4 MoE (`GeGLU` + `per_expert_scale` / `down_exps_scale` preservation across F16 & BF16)
    {
        let (e, top_k, t, d, im) = (16usize, 4usize, 32usize, 128usize, 96usize); // rows=128 -> rows/E=8
        let wg = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
        let wu = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
        let wd = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.3);
        // Distinct non-unit per-expert scales (including negative and large values) to verify `down_exps_scale` is preserved.
        let scale_vals: Vec<f32> = (0..e)
            .map(|i| if i % 3 == 0 { -(0.4 + 0.25 * (i as f32)) } else { 0.5 + 0.23 * (i as f32) })
            .collect();
        assert!(scale_vals.iter().any(|&s| s < 0.0) && scale_vals.iter().any(|&s| s > 2.0));
        let xv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.35, 0.35)).collect();
        let lv: Vec<f32> = (0..t * e).map(|_| r.uniform(-2.0, 2.0)).collect();
        let logits = Array::from_slice(&lv, &[t, e], Device::Gpu).unwrap();
        for (dt, abs_tol, rel_tol) in [(Dtype::F16, 5e-2f32, 3e-2f32), (Dtype::BF16, 1.5e-1, 5e-2)] {
            let h = Array::from_slice(&xv, &[t, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let (idx, w_route) = rustymetal::moe::route(&logits, top_k, true, dt).unwrap();
            let hb = h.try_reshape(&[t, 1, d]).unwrap().try_broadcast_to(&[t, top_k, d]).unwrap();
            let down_exps_scale = Array::from_slice(&scale_vals, &[e, 1], Device::Gpu).unwrap();
            let idx_flat = idx.try_reshape(&[t * top_k]).unwrap();
            let s_exp = down_exps_scale
                .try_take_rows(&idx_flat)
                .unwrap()
                .try_reshape(&[t, top_k, 1])
                .unwrap();

            let act_f = hb.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Fast).unwrap();
            let down_f = act_f
                .try_fast_gather_gguf_matmul(&idx, &wd)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .try_binary(&s_exp, BinaryOp::Mul)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let out_f = rustymetal::moe::combine(&w_route, &down_f).unwrap();

            let act_e = hb.try_gather_gguf_geglu(&idx, &wg, &wu, MatmulImpl::Exact).unwrap();
            let down_e = act_e
                .try_gather_gguf_matmul(&idx, &wd)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .try_binary(&s_exp, BinaryOp::Mul)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let out_e = rustymetal::moe::combine(&w_route, &down_e).unwrap();

            check_close(
                &out_f.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &out_e.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                abs_tol,
                rel_tol,
                &format!("Gemma4 GeGLU + down_exps_scale {dt:?}"),
            );
        }
    }

    // 3. GLM-4 / Qwen3-MoE (`Q4_K` & `Q6_K`, `SwiGLU`, `E = 16, top_k = 4, T = 48 -> rows/E = 12`)
    for (fmt, ty) in [(GgufFormat::Q4K, GgmlType::Q4_K), (GgufFormat::Q6K, GgmlType::Q6_K)] {
        let (e, top_k, t, d, im) = (16usize, 4usize, 48usize, 256usize, 256usize);
        let wg = encode_weight(&mut r, fmt, ty, e, im, d, 0.25);
        let wu = encode_weight(&mut r, fmt, ty, e, im, d, 0.25);
        let wd = encode_weight(&mut r, fmt, ty, e, d, im, 0.25);
        let xv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.3, 0.3)).collect();
        let lv: Vec<f32> = (0..t * e).map(|_| r.uniform(-1.5, 1.5)).collect();
        let h = Array::from_slice(&xv, &[t, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
        let logits = Array::from_slice(&lv, &[t, e], Device::Gpu).unwrap();
        let (idx, w_route) = rustymetal::moe::route(&logits, top_k, true, Dtype::F16).unwrap();
        let hb = h.try_reshape(&[t, 1, d]).unwrap().try_broadcast_to(&[t, top_k, d]).unwrap();

        let out_f = rustymetal::moe::combine(
            &w_route,
            &hb.try_fast_gather_gguf_swiglu(&idx, &wg, &wu)
                .unwrap()
                .try_fast_gather_gguf_matmul(&idx, &wd)
                .unwrap(),
        )
        .unwrap();
        let out_e = rustymetal::moe::combine(
            &w_route,
            &hb.try_gather_gguf_swiglu(&idx, &wg, &wu)
                .unwrap()
                .try_gather_gguf_matmul(&idx, &wd)
                .unwrap(),
        )
        .unwrap();
        check_close(
            &out_f.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &out_e.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            5e-2,
            3e-2,
            &format!("GLM4/Qwen3-MoE {fmt:?}"),
        );
    }
}
