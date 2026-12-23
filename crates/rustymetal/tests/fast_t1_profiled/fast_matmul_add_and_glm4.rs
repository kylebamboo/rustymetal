//! Integration, 0-ULP parity, mutation, refusal, and T2-isolation tests for Sprint C2
//! (`fast-matmul-add-and-glm4`):
//! 1. `Prim::FastGgufMatmulAdd` strict 0-ULP (`to_bits()`) fused == unfused Fast across
//!    F32/F16/BF16, Q4_K/Q5_K/Q6_K/Q4_0/Q8_0, unaligned slices, mutation catching skipped
//!    `R_dt(acc)` and residual rounding boundaries, and `is_nan()`/`±inf`/`±0`/subnormals.
//! 2. `Prim::FastMlaKvPrep` parity + repeat `to_bits()` determinism across dtypes and RoPE modes.
//! 3. `Prim::FastMoeCombineSigmoidAdd` strict 0-ULP (`to_bits()`) vs unfused
//!    `FastMoeCombineSigmoid` + `Add(sh)` + `Add(res)`, plus `bad_w` qNaN handling.
//! 4. End-to-end `nn/model.rs` and `deepseek2.rs` wiring (`FastAddRmsNorm`, `FastGgufMatmulAdd`,
//!    `FastMlaKvPrep`, `FastMoeCombineSigmoidAdd`), `force_no_fast_fusion` fallback, and T2 Exact
//!    `0-ULP` GPU == CPU lock.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::encode as gguf_encode;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{Linear, RmsNorm};
use rustymetal::{
    Array, BinaryOp, Device, Dtype, ExecMode, GgufFormat, GgufWeight, MatmulImpl,
    force_no_fast_fusion, graph_stats,
};
use std::sync::Mutex;

static FUSION_LOCK: Mutex<()> = Mutex::new(());

fn quant_weight(data: &[f32], n: usize, k: usize, fmt: GgufFormat, ty: GgmlType, dev: Device) -> GgufWeight {
    let raw = gguf_encode(ty, data, k, 1, None).unwrap();
    GgufWeight::from_blocks(&raw, fmt, &[n, k], dev).unwrap()
}

fn rand_vec(seed: u64, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut rng = reference::rng::Rng::new(seed);
    (0..len).map(|_| rng.uniform(lo, hi)).collect()
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn stats_count(roots: &[&Array], prim: &str) -> usize {
    graph_stats(roots)
        .into_iter()
        .find(|(k, _)| k == prim)
        .map_or(0, |(_, c)| c)
}

#[test]
fn fast_gguf_matmul_add_strict_zero_ulp_all_formats_schedules_and_fallbacks() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = FUSION_LOCK.lock().unwrap();
    force_no_fast_fusion(false);

    // Covers Q4_K (nr2_sg2 at N=37, nr6_sg2 at N=4096), Q5_K, Q6_K, Q4_0, and Q8_0 (generic m1).
    let cases: &[(GgufFormat, GgmlType, usize, usize)] = &[
        (GgufFormat::Q4K, GgmlType::Q4_K, 37, 256),
        (GgufFormat::Q4K, GgmlType::Q4_K, 4096, 256),
        (GgufFormat::Q5K, GgmlType::Q5_K, 35, 256),
        (GgufFormat::Q6K, GgmlType::Q6_K, 33, 256),
        (GgufFormat::Q4_0, GgmlType::Q4_0, 39, 64),
        (GgufFormat::Q8_0, GgmlType::Q8_0, 31, 64),
    ];

    for &(fmt, ty, n, k) in cases {
        let wv = rand_vec(0x51a0 ^ (n as u64) ^ ((fmt as u64) << 16), n * k, -0.5, 0.5);
        let wg = quant_weight(&wv, n, k, fmt, ty, Device::Gpu);
        let xv = rand_vec(0x77b1 ^ (k as u64), k, -1.5, 1.5);
        let rv = rand_vec(0x99c2 ^ (n as u64), n, -1.5, 1.5);

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let res = Array::from_slice(&rv, &[1, 1, n], Device::Gpu).unwrap().try_astype(dt).unwrap();

            let fused = x.try_fast_gguf_matmul_add(&wg, &res).unwrap();
            let unfused = x.try_fast_gguf_matmul(&wg).unwrap().try_binary(&res, BinaryOp::Add).unwrap();
            assert_eq!(
                fused.to_bits().unwrap(),
                unfused.to_bits().unwrap(),
                "{fmt:?} {dt:?} N={n} K={k}: fused != unfused Fast (must be strict 0-ULP)"
            );

            // Repeat determinism.
            let fused2 = x.try_fast_gguf_matmul_add(&wg, &res).unwrap();
            assert_eq!(fused.to_bits().unwrap(), fused2.to_bits().unwrap());
        }
    }

    // Non-4-aligned activation slice offset exercises the generic `t1_gguf_qmv_m1_add` path on Q4_K.
    let (n, k) = (19usize, 256usize);
    let wv = rand_vec(0x1234, n * k, -0.5, 0.5);
    let wg = quant_weight(&wv, n, k, GgufFormat::Q4K, GgmlType::Q4_K, Device::Gpu);
    let x_big = Array::from_slice(&rand_vec(0x2345, k + 5, -1.0, 1.0), &[1, k + 5], Device::Gpu).unwrap();
    let x_unaligned = x_big.try_slice(1, 1, 1 + k).unwrap(); // offset = 1 (mod 4 != 0)
    let r_big = Array::from_slice(&rand_vec(0x3456, n + 3, -1.0, 1.0), &[1, n + 3], Device::Gpu).unwrap();
    let r_sliced = r_big.try_slice(1, 1, 1 + n).unwrap();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let xu = x_unaligned.try_astype(dt).unwrap();
        let rs = r_sliced.try_astype(dt).unwrap();
        let fused = xu.try_fast_gguf_matmul_add(&wg, &rs).unwrap();
        let unfused = xu.try_fast_gguf_matmul(&wg).unwrap().try_binary(&rs, BinaryOp::Add).unwrap();
        assert_eq!(fused.to_bits().unwrap(), unfused.to_bits().unwrap(), "unaligned Q4_K {dt:?}");
    }

    // High-level Linear::forward_add_with selection + silent fallbacks.
    let lin = Linear::Gguf { w: wg.clone(), bias: None };
    let x1 = Array::from_slice(&rand_vec(0x4567, k, -1.0, 1.0), &[1, 1, k], Device::Gpu).unwrap();
    let r1 = Array::from_slice(&rand_vec(0x5678, n, -1.0, 1.0), &[1, 1, n], Device::Gpu).unwrap();
    let out_fast = lin.forward_add_with(&x1, &r1, MatmulImpl::Fast).unwrap();
    assert_eq!(stats_count(&[&out_fast], "FastGgufMatmulAdd"), 1);
    assert_eq!(stats_count(&[&out_fast], "Binary(Add)"), 0);

    // Silent fallback on force_no_fast_fusion(true).
    force_no_fast_fusion(true);
    let out_nofuse = lin.forward_add_with(&x1, &r1, MatmulImpl::Fast).unwrap();
    assert_eq!(stats_count(&[&out_nofuse], "FastGgufMatmulAdd"), 0);
    assert_eq!(out_fast.to_bits().unwrap(), out_nofuse.to_bits().unwrap());
    force_no_fast_fusion(false);

    // Silent fallback on Exact, M == 2, bias present, and CPU.
    let out_exact = lin.forward_add_with(&x1, &r1, MatmulImpl::Exact).unwrap();
    assert_eq!(stats_count(&[&out_exact], "FastGgufMatmulAdd"), 0);
    let x2 = Array::from_slice(&rand_vec(0x6789, 2 * k, -1.0, 1.0), &[1, 2, k], Device::Gpu).unwrap();
    let r2 = Array::from_slice(&rand_vec(0x789a, 2 * n, -1.0, 1.0), &[1, 2, n], Device::Gpu).unwrap();
    let out_m2 = lin.forward_add_with(&x2, &r2, MatmulImpl::Fast).unwrap();
    assert_eq!(stats_count(&[&out_m2], "FastGgufMatmulAdd"), 0);
    let lin_bias = Linear::Gguf {
        w: wg,
        bias: Some(Array::from_slice(&vec![0.1f32; n], &[n], Device::Gpu).unwrap()),
    };
    let out_bias = lin_bias.forward_add_with(&x1, &r1, MatmulImpl::Fast).unwrap();
    assert_eq!(stats_count(&[&out_bias], "FastGgufMatmulAdd"), 0);
    let wc = quant_weight(&wv, n, k, GgufFormat::Q4K, GgmlType::Q4_K, Device::Cpu);
    let lin_cpu = Linear::Gguf { w: wc, bias: None };
    let x1_c = Array::from_slice(&rand_vec(0x4567, k, -1.0, 1.0), &[1, 1, k], Device::Cpu).unwrap();
    let r1_c = Array::from_slice(&rand_vec(0x5678, n, -1.0, 1.0), &[1, 1, n], Device::Cpu).unwrap();
    let out_cpu = lin_cpu.forward_add_with(&x1_c, &r1_c, MatmulImpl::Fast).unwrap();
    assert_eq!(stats_count(&[&out_cpu], "FastGgufMatmulAdd"), 0);
    assert_eq!(out_exact.to_bits().unwrap(), out_cpu.to_bits().unwrap(), "T2 Exact GPU == CPU");
}

#[test]
fn fast_gguf_matmul_add_mutation_rdt_boundary_and_special_values() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = FUSION_LOCK.lock().unwrap();
    force_no_fast_fusion(false);

    // Craft Q8_0 weights with exact scale 1.0 (0x3c00) so row dots equal exact sums of inputs:
    // - F16: ulp(1.0) = 2^-10. acc = 1.0 + 3*2^-13 (0.375 ulp), res = 3*2^-13:
    //   With R_dt(acc): R_f16(acc) = 1.0 -> R_f16(1.0 + 0.375 ulp) = 1.0 (0x3c00).
    //   Without R_dt(acc) (mutation): R_f16(1.0 + 0.75 ulp) = 1.0 + 1 ulp (0x3c01)!
    // - BF16: ulp(1.0) = 2^-7. acc = 1.0 + 3*2^-10 (0.375 ulp), res = 3*2^-10:
    //   With R_dt(acc): R_bf16(acc) = 1.0 -> R_bf16(1.0 + 0.375 ulp) = 1.0 (0x3f80).
    //   Without R_dt(acc) (mutation): R_bf16(1.0 + 0.75 ulp) = 1.0 + 1 ulp (0x3f81)!
    let (n, k) = (16usize, 32usize);
    let mut raw_q8 = Vec::with_capacity(n * GgufFormat::Q8_0.block_bytes());
    for row in 0..n {
        raw_q8.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 scale = 1.0
        let mut qs = [0i8; 32];
        if row == 0 {
            qs[0] = 1;
            qs[1] = 1;
        } else if row == 1 {
            qs[0] = 1;
            qs[2] = 1;
        } else if row == 2 {
            // zero row -> acc = +0.0
        } else {
            qs[0] = 1;
            qs[3] = -1;
        }
        for q in qs {
            raw_q8.push(q as u8);
        }
    }
    let wg = GgufWeight::from_blocks(&raw_q8, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();

    // F16 mutation proof + special values.
    let mut xv_f16 = vec![0.0f32; k];
    xv_f16[0] = 1.0;
    xv_f16[1] = 3.0 * 2.0f32.powi(-13);
    xv_f16[2] = 3.0 * 2.0f32.powi(-13);
    let x_f16 = Array::from_slice(&xv_f16, &[1, k], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let mut rv_f16_bits = vec![0u16; n];
    rv_f16_bits[0] = Dtype::F16.store(3.0 * 2.0f32.powi(-13)) as u16;
    rv_f16_bits[1] = Dtype::F16.store(5.0 * 2.0f32.powi(-13)) as u16;
    rv_f16_bits[2] = 0x8000; // -0.0
    rv_f16_bits[3] = 0x7c00; // +inf
    rv_f16_bits[4] = 0xfc00; // -inf
    rv_f16_bits[5] = 0x7e01; // non-canonical NaN
    rv_f16_bits[6] = 0x0001; // F16 min subnormal
    rv_f16_bits[7] = 0x03ff; // F16 max subnormal
    let r_f16 = Array::from_bits16(&rv_f16_bits, &[1, n], Dtype::F16, Device::Gpu).unwrap();
    let fused_f16 = x_f16.try_fast_gguf_matmul_add(&wg, &r_f16).unwrap().to_bits().unwrap();
    let unfused_f16 = x_f16
        .try_fast_gguf_matmul(&wg)
        .unwrap()
        .try_binary(&r_f16, BinaryOp::Add)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_f16, unfused_f16, "F16 special/boundary values must be strict 0-ULP");
    assert_eq!(fused_f16[0], 0x3c00, "F16 mutation guard: R_dt(acc) must round before add");
    assert_eq!(fused_f16[1], 0x3c01, "F16 residual boundary guard");
    assert_eq!(fused_f16[5], 0x7e00, "F16 NaN must canonicalize to 0x7e00");

    // BF16 mutation proof + subnormal / special values.
    let mut xv_bf16 = vec![0.0f32; k];
    xv_bf16[0] = 1.0;
    xv_bf16[1] = 3.0 * 2.0f32.powi(-10);
    xv_bf16[2] = 3.0 * 2.0f32.powi(-10);
    let x_bf16 = Array::from_slice(&xv_bf16, &[1, k], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
    let mut rv_bf16_bits = vec![0u16; n];
    rv_bf16_bits[0] = Dtype::BF16.store(3.0 * 2.0f32.powi(-10)) as u16;
    rv_bf16_bits[1] = Dtype::BF16.store(5.0 * 2.0f32.powi(-10)) as u16;
    rv_bf16_bits[2] = 0x8000; // -0.0
    rv_bf16_bits[3] = 0x7f80; // +inf
    rv_bf16_bits[4] = 0xff80; // -inf
    rv_bf16_bits[5] = 0x7fc1; // non-canonical NaN
    rv_bf16_bits[6] = 0x0001; // BF16 min subnormal
    rv_bf16_bits[7] = 0x007f; // BF16 max subnormal
    rv_bf16_bits[8] = 0x0080; // BF16 min normal
    let r_bf16 = Array::from_bits16(&rv_bf16_bits, &[1, n], Dtype::BF16, Device::Gpu).unwrap();
    let fused_bf16 = x_bf16.try_fast_gguf_matmul_add(&wg, &r_bf16).unwrap().to_bits().unwrap();
    let unfused_bf16 = x_bf16
        .try_fast_gguf_matmul(&wg)
        .unwrap()
        .try_binary(&r_bf16, BinaryOp::Add)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_bf16, unfused_bf16, "BF16 special/subnormal/boundary values must be strict 0-ULP");
    assert_eq!(fused_bf16[0], 0x3f80, "BF16 mutation guard: R_dt(acc) must round before add");
    assert_eq!(fused_bf16[1], 0x3f81, "BF16 residual boundary guard");
    assert_eq!(fused_bf16[5], 0x7fc0, "BF16 NaN must canonicalize to 0x7fc0");

    // F32 special values: NaN, +inf, -inf, +inf + -inf, +0.0 + -0.0.
    let mut xv_f32 = vec![0.0f32; k];
    xv_f32[0] = f32::INFINITY;
    let x_f32 = Array::from_slice(&xv_f32, &[1, k], Device::Gpu).unwrap();
    let mut rv_f32 = vec![0.0f32; n];
    rv_f32[0] = f32::NEG_INFINITY; // +inf + -inf -> canonical qNaN
    rv_f32[1] = f32::INFINITY; // +inf + +inf -> +inf
    rv_f32[2] = -0.0; // +0.0 + -0.0 -> +0.0
    rv_f32[3] = f32::from_bits(0x7fc0_1234); // payload NaN -> canonical 0x7fc00000
    let r_f32 = Array::from_slice(&rv_f32, &[1, n], Device::Gpu).unwrap();
    let fused_f32 = x_f32.try_fast_gguf_matmul_add(&wg, &r_f32).unwrap().to_bits().unwrap();
    let unfused_f32 = x_f32
        .try_fast_gguf_matmul(&wg)
        .unwrap()
        .try_binary(&r_f32, BinaryOp::Add)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_f32, unfused_f32, "F32 NaN/inf/signed-zero must be strict 0-ULP");
    assert_eq!(fused_f32[0], 0x7fc0_0000, "+inf + -inf -> canonical qNaN");
    assert!(f32::from_bits(fused_f32[0]).is_nan());
}

#[test]
fn fast_mla_kv_prep_parity_and_determinism() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = FUSION_LOCK.lock().unwrap();
    force_no_fast_fusion(false);

    for &(b, t, d_c, d_r, trad) in &[
        (1usize, 1usize, 512usize, 64usize, true),
        (1, 1, 512, 64, false),
        (2, 3, 300, 32, true),
        (2, 4, 64, 16, false),
    ] {
        let kv_v = rand_vec(0xa100 ^ (d_c as u64) ^ (t as u64), b * t * (d_c + d_r), -2.0, 2.0);
        let w_v = rand_vec(0xb200 ^ (d_c as u64), d_c, 0.5, 1.5);
        let cos_v = rand_vec(0xc300 ^ (d_r as u64), t * (d_r / 2), -1.0, 1.0);
        let sin_v = rand_vec(0xd400 ^ (d_r as u64), t * (d_r / 2), -1.0, 1.0);
        let cos = Array::from_slice(&cos_v, &[t, d_r / 2], Device::Gpu).unwrap();
        let sin = Array::from_slice(&sin_v, &[t, d_r / 2], Device::Gpu).unwrap();

        for &(dt, wt) in &[
            (Dtype::F32, Dtype::F32),
            (Dtype::F16, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::F16, Dtype::F32),
            (Dtype::BF16, Dtype::F32),
        ] {
            let kv = Array::from_slice(&kv_v, &[b, t, d_c + d_r], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let w = Array::from_slice(&w_v, &[d_c], Device::Gpu).unwrap().try_astype(wt).unwrap();
            let eps = 1e-6f32;

            let got = kv.try_fast_mla_kv_prep(&w, &cos, &sin, d_c, d_r, eps, trad).unwrap();
            let got2 = kv.try_fast_mla_kv_prep(&w, &cos, &sin, d_c, d_r, eps, trad).unwrap();
            assert_eq!(got.to_bits().unwrap(), got2.to_bits().unwrap(), "MLA KV prep determinism");

            let norm = RmsNorm::new(w.clone(), eps);
            let c_kv = norm.forward(&kv.try_slice(2, 0, d_c).unwrap()).unwrap().try_reshape(&[b, 1, t, d_c]).unwrap();
            let k_pe = kv
                .try_slice(2, d_c, d_c + d_r)
                .unwrap()
                .try_reshape(&[b, 1, t, d_r])
                .unwrap()
                .try_rope(&cos, &sin, trad)
                .unwrap();
            let want = Array::try_concatenate(&[&c_kv, &k_pe], 3).unwrap();

            let gv = got.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let wv = want.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let tol = match dt {
                Dtype::F32 => 8.0 * 2.0f32.powi(-23),
                Dtype::F16 => 3.0 * 2.0f32.powi(-11),
                Dtype::BF16 => 3.0 * 2.0f32.powi(-8),
                Dtype::U32 => 0.0,
            };
            let floor = if dt == Dtype::F16 { 2.0 * 2.0f32.powi(-24) } else { 1e-6 };
            for (i, (&a, &ref_v)) in gv.iter().zip(&wv).enumerate() {
                let lim = tol * a.abs().max(ref_v.abs()).max(1e-3) + floor;
                assert!(
                    (a - ref_v).abs() <= lim,
                    "b={b} t={t} d_c={d_c} d_r={d_r} trad={trad} {dt:?}/{wt:?} [{i}]: {a} vs {ref_v} (lim {lim})"
                );
            }
        }
    }
}

#[test]
fn fast_moe_combine_sigmoid_add_strict_zero_ulp_vs_unfused_and_bad_idx() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = FUSION_LOCK.lock().unwrap();
    force_no_fast_fusion(false);

    for &(t, e, top_k, d) in &[(1usize, 64usize, 4usize, 512usize), (3, 16, 2, 273)] {
        let y_v = rand_vec(0xe100 ^ (d as u64), t * top_k * d, -1.5, 1.5);
        let l_v = rand_vec(0xe200 ^ (e as u64), t * e, -3.0, 3.0);
        let sh_v = rand_vec(0xe300 ^ (d as u64), t * d, -1.5, 1.5);
        let res_v = rand_vec(0xe400 ^ (d as u64), t * d, -1.5, 1.5);
        let mut idx_v = Vec::with_capacity(t * top_k);
        for row in 0..t {
            for j in 0..top_k {
                idx_v.push(((row * 3 + j * 2) % e) as u32);
            }
        }
        let idx = Array::from_indices(&idx_v, &[t, top_k], Device::Gpu).unwrap();

        for &(lt, dt) in &[
            (Dtype::F32, Dtype::F32),
            (Dtype::F16, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::F32, Dtype::F16),
            (Dtype::F32, Dtype::BF16),
        ] {
            let y = Array::from_slice(&y_v, &[t, top_k, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let logits = Array::from_slice(&l_v, &[t, e], Device::Gpu).unwrap().try_astype(lt).unwrap();
            let sh = Array::from_slice(&sh_v, &[t, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let res = Array::from_slice(&res_v, &[t, d], Device::Gpu).unwrap().try_astype(dt).unwrap();

            for &(norm, scale) in &[(true, 1.0f32), (true, 2.5), (false, 1.0)] {
                let base = y.try_fast_moe_combine_sigmoid(&logits, &idx, norm, scale).unwrap();
                for &(use_sh, use_res) in &[(true, false), (false, true), (true, true)] {
                    let fused = y
                        .try_fast_moe_combine_sigmoid_add(
                            &logits,
                            &idx,
                            use_sh.then_some(&sh),
                            use_res.then_some(&res),
                            norm,
                            scale,
                        )
                        .unwrap();
                    let mut unfused = base.clone();
                    if use_sh {
                        unfused = unfused.try_binary(&sh, BinaryOp::Add).unwrap();
                    }
                    if use_res {
                        unfused = unfused.try_binary(&res, BinaryOp::Add).unwrap();
                    }
                    assert_eq!(
                        fused.to_bits().unwrap(),
                        unfused.to_bits().unwrap(),
                        "t={t} e={e} k={top_k} d={d} {lt:?}/{dt:?} norm={norm} scale={scale} sh={use_sh} res={use_res}"
                    );
                }
            }
        }
    }

    // Out-of-range expert index emits canonical qNaN.
    let y = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
    let logits = Array::from_slice(&[0.1f32, 0.2, 0.3, 0.4], &[1, 4], Device::Gpu).unwrap();
    let sh = Array::from_slice(&[0.5f32; 4], &[1, 4], Device::Gpu).unwrap();
    let res = Array::from_slice(&[0.25f32; 4], &[1, 4], Device::Gpu).unwrap();
    let bad_idx = Array::from_indices(&[0u32, 99], &[1, 2], Device::Gpu).unwrap();
    for (dt, qnan) in [(Dtype::F32, 0x7fc0_0000u32), (Dtype::F16, 0x7e00), (Dtype::BF16, 0x7fc0)] {
        let out = y
            .try_astype(dt)
            .unwrap()
            .try_fast_moe_combine_sigmoid_add(
                &logits,
                &bad_idx,
                Some(&sh.try_astype(dt).unwrap()),
                Some(&res.try_astype(dt).unwrap()),
                true,
                1.0,
            )
            .unwrap();
        assert!(out.to_bits().unwrap().iter().all(|&b| b == qnan), "{dt:?} bad idx must emit canonical qNaN");
    }
}

struct SynthGguf {
    specs: Vec<TensorSpec>,
    blobs: Vec<Vec<u8>>,
    seed: u64,
}

impl SynthGguf {
    fn new(seed: u64) -> Self {
        Self { specs: Vec::new(), blobs: Vec::new(), seed }
    }
    fn add_f32(&mut self, name: impl Into<String>, shape: &[usize], scale: f32, center: f32) {
        self.seed += 1;
        let data = rand_vec(self.seed, shape.iter().product(), center - scale, center + scale);
        let mut dims = shape.to_vec();
        dims.reverse();
        self.specs.push(TensorSpec { name: name.into(), ty: GgmlType::F32, dims });
        self.blobs.push(f32_bytes(&data));
    }
    fn add_q8(&mut self, name: impl Into<String>, n: usize, k: usize) {
        self.seed += 1;
        let data = rand_vec(self.seed, n * k, -0.25, 0.25);
        let raw = gguf_encode(GgmlType::Q8_0, &data, k, 1, None).unwrap();
        self.specs.push(TensorSpec { name: name.into(), ty: GgmlType::Q8_0, dims: vec![k, n] });
        self.blobs.push(raw);
    }
    fn finish(self, md: &[(String, Value)]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut w = GgufWriter::new(&mut buf, md, self.specs).unwrap();
        for b in &self.blobs {
            w.write_tensor(b).unwrap();
        }
        w.finish().unwrap();
        buf
    }
}

fn build_synthetic_llama_q8_gguf() -> Vec<u8> {
    let (vocab, d, inter, heads, kv_heads) = (64usize, 64usize, 128usize, 2usize, 2usize);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.embedding_length".into(), Value::U32(d as u32)),
        ("llama.attention.head_count".into(), Value::U32(heads as u32)),
        ("llama.attention.head_count_kv".into(), Value::U32(kv_heads as u32)),
        ("llama.feed_forward_length".into(), Value::U32(inter as u32)),
        ("llama.rope.freq_base".into(), Value::F32(10000.0)),
        ("llama.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
    ];
    let mut b = SynthGguf::new(100);
    b.add_f32("token_embd.weight", &[vocab, d], 0.5, 0.0);
    b.add_f32("output_norm.weight", &[d], 0.2, 1.0);
    b.add_q8("output.weight", vocab, d);
    b.add_f32("blk.0.attn_norm.weight", &[d], 0.2, 1.0);
    b.add_q8("blk.0.attn_q.weight", d, d);
    b.add_q8("blk.0.attn_k.weight", d, d);
    b.add_q8("blk.0.attn_v.weight", d, d);
    b.add_q8("blk.0.attn_output.weight", d, d);
    b.add_f32("blk.0.ffn_norm.weight", &[d], 0.2, 1.0);
    b.add_q8("blk.0.ffn_gate.weight", inter, d);
    b.add_q8("blk.0.ffn_up.weight", inter, d);
    b.add_q8("blk.0.ffn_down.weight", d, inter);
    b.finish(&md)
}

fn build_synthetic_glm4_mla_q8_gguf() -> Vec<u8> {
    let (vocab, d, h, d_c, d_nope, d_r, d_v) = (64usize, 64usize, 2usize, 32usize, 16usize, 16usize, 16usize);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (128usize, 4usize, 2usize, 64usize, 64usize);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("deepseek2".into())),
        ("deepseek2.block_count".into(), Value::U32(2)),
        ("deepseek2.embedding_length".into(), Value::U32(d as u32)),
        ("deepseek2.attention.head_count".into(), Value::U32(h as u32)),
        ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
        ("deepseek2.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
        ("deepseek2.attention.value_length".into(), Value::U32(d_v as u32)),
        ("deepseek2.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("deepseek2.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("deepseek2.rope.freq_base".into(), Value::F32(10000.0)),
        ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("deepseek2.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("deepseek2.expert_count".into(), Value::U32(e as u32)),
        ("deepseek2.expert_used_count".into(), Value::U32(k_used as u32)),
        ("deepseek2.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("deepseek2.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("deepseek2.expert_weights_norm".into(), Value::Bool(true)),
        ("deepseek2.expert_gating_func".into(), Value::U32(2)), // sigmoid, n_group=1
        ("deepseek2.expert_weights_scale".into(), Value::F32(1.0)),
    ];
    let mut b = SynthGguf::new(500);
    b.add_f32("token_embd.weight", &[vocab, d], 0.5, 0.0);
    b.add_f32("output_norm.weight", &[d], 0.2, 1.0);
    b.add_q8("output.weight", vocab, d);

    for i in 0..2usize {
        let p = format!("blk.{i}");
        b.add_f32(format!("{p}.attn_norm.weight"), &[d], 0.2, 1.0);
        b.add_q8(format!("{p}.attn_q.weight"), h * (d_nope + d_r), d);
        b.add_q8(format!("{p}.attn_kv_a_mqa.weight"), d_c + d_r, d);
        b.add_f32(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.2, 1.0);
        b.add_f32(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
        b.add_f32(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        b.add_q8(format!("{p}.attn_output.weight"), d, h * d_v);
        b.add_f32(format!("{p}.ffn_norm.weight"), &[d], 0.2, 1.0);
        if i == 0 {
            b.add_q8(format!("{p}.ffn_gate.weight"), ff_dense, d);
            b.add_q8(format!("{p}.ffn_up.weight"), ff_dense, d);
            b.add_q8(format!("{p}.ffn_down.weight"), d, ff_dense);
        } else {
            b.add_f32(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.3, 0.0);
            b.add_f32(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            b.add_f32(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            b.add_f32(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            b.add_f32(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.2, 0.0);
            b.add_q8(format!("{p}.ffn_gate_shexp.weight"), ff_sh, d);
            b.add_q8(format!("{p}.ffn_up_shexp.weight"), ff_sh, d);
            b.add_q8(format!("{p}.ffn_down_shexp.weight"), d, ff_sh);
        }
    }
    b.finish(&md)
}

#[test]
fn model_and_deepseek2_wire_fast_fusions_and_keep_t2_exact_untouched() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = FUSION_LOCK.lock().unwrap();
    force_no_fast_fusion(false);

    // 1. Dense LlamaModel (`nn/model.rs`): Fast T=1 wires FastAddRmsNorm + FastGgufMatmulAdd.
    let llama_path = TmpPath::new("rmx_c2_llama", "model.gguf");
    std::fs::write(&llama_path, build_synthetic_llama_q8_gguf()).unwrap();
    let mut m_fast = Gguf::open(&llama_path, Device::Gpu).unwrap().load_model().unwrap();
    m_fast.exec_mode = ExecMode::Fast;
    let mut c_fast = m_fast.new_cache();
    let y_fast = m_fast.forward(&[3], &mut c_fast, true).unwrap();
    assert_eq!(stats_count(&[&y_fast], "FastAddRmsNorm"), 1);
    assert_eq!(stats_count(&[&y_fast], "FastGgufMatmulAdd"), 1);
    let bits_fast = y_fast.to_bits().unwrap();

    // Repeat determinism.
    let mut c_fast2 = m_fast.new_cache();
    assert_eq!(m_fast.forward(&[3], &mut c_fast2, true).unwrap().to_bits().unwrap(), bits_fast);

    // force_no_fast_fusion(true) disables FastAddRmsNorm and FastGgufMatmulAdd silently.
    force_no_fast_fusion(true);
    let mut c_nf = m_fast.new_cache();
    let y_nf = m_fast.forward(&[3], &mut c_nf, true).unwrap();
    assert_eq!(stats_count(&[&y_nf], "FastAddRmsNorm"), 0);
    assert_eq!(stats_count(&[&y_nf], "FastGgufMatmulAdd"), 0);
    let nf_v = y_nf.to_vec().unwrap();
    let f_v: Vec<f32> = bits_fast.iter().map(|&b| f32::from_bits(b)).collect();
    for (i, (&a, &b)) in f_v.iter().zip(&nf_v).enumerate() {
        assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "dense model [{i}]: {a} vs {b}");
    }
    force_no_fast_fusion(false);

    // T2 Exact lock: zero Fast* nodes and strict 0-ULP GPU == CPU.
    let m_exact_g = Gguf::open(&llama_path, Device::Gpu).unwrap().load_model().unwrap();
    let m_exact_c = Gguf::open(&llama_path, Device::Cpu).unwrap().load_model().unwrap();
    let mut cg = m_exact_g.new_cache();
    let mut cc = m_exact_c.new_cache();
    let yg = m_exact_g.forward(&[3], &mut cg, true).unwrap();
    assert!(graph_stats(&[&yg]).iter().all(|(k, _)| !k.starts_with("Fast")), "T2 must emit zero Fast* nodes");
    let yc = m_exact_c.forward(&[3], &mut cc, true).unwrap();
    assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "dense T2 Exact GPU == CPU");

    // 2. GLM-4.7-Flash-style DeepSeek2 (`deepseek2.rs`): layer 0 dense + layer 1 V3 sigmoid MoE.
    let ds_path = TmpPath::new("rmx_c2_glm4", "model.gguf");
    std::fs::write(&ds_path, build_synthetic_glm4_mla_q8_gguf()).unwrap();
    let mut ds_fast = Gguf::open(&ds_path, Device::Gpu).unwrap().load_model().unwrap();
    ds_fast.exec_mode = ExecMode::Fast;
    let mut dcf = ds_fast.new_cache();
    let dy_fast = ds_fast.forward(&[5], &mut dcf, true).unwrap();
    assert_eq!(stats_count(&[&dy_fast], "FastMlaKvPrep"), 2);
    assert_eq!(stats_count(&[&dy_fast], "FastAddRmsNorm"), 2);
    assert_eq!(stats_count(&[&dy_fast], "FastGgufMatmulAdd"), 1);
    assert_eq!(stats_count(&[&dy_fast], "FastMoeCombineSigmoid"), 1);
    assert_eq!(stats_count(&[&dy_fast], "Binary(Add)"), 0);
    let ds_bits_fast = dy_fast.to_bits().unwrap();

    // Repeat determinism.
    let mut dcf2 = ds_fast.new_cache();
    assert_eq!(ds_fast.forward(&[5], &mut dcf2, true).unwrap().to_bits().unwrap(), ds_bits_fast);

    // force_no_fast_fusion(true) disables all 4 Sprint C2 fusions silently and agrees tightly.
    force_no_fast_fusion(true);
    let mut dcnf = ds_fast.new_cache();
    let dy_nf = ds_fast.forward(&[5], &mut dcnf, true).unwrap();
    assert_eq!(stats_count(&[&dy_nf], "FastMlaKvPrep"), 0);
    assert_eq!(stats_count(&[&dy_nf], "FastAddRmsNorm"), 0);
    assert_eq!(stats_count(&[&dy_nf], "FastGgufMatmulAdd"), 0);
    assert_eq!(stats_count(&[&dy_nf], "FastMoeCombineSigmoid"), 0);
    let dnf_v = dy_nf.to_vec().unwrap();
    let df_v: Vec<f32> = ds_bits_fast.iter().map(|&b| f32::from_bits(b)).collect();
    for (i, (&a, &b)) in df_v.iter().zip(&dnf_v).enumerate() {
        assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "deepseek2 model [{i}]: {a} vs {b}");
    }
    force_no_fast_fusion(false);

    // T2 Exact lock on DeepSeek2: zero Fast* nodes and strict 0-ULP GPU == CPU.
    let ds_exact_g = Gguf::open(&ds_path, Device::Gpu).unwrap().load_model().unwrap();
    let ds_exact_c = Gguf::open(&ds_path, Device::Cpu).unwrap().load_model().unwrap();
    let mut dcg = ds_exact_g.new_cache();
    let mut dcc = ds_exact_c.new_cache();
    let dyg = ds_exact_g.forward(&[5], &mut dcg, true).unwrap();
    assert!(graph_stats(&[&dyg]).iter().all(|(k, _)| !k.starts_with("Fast")), "DeepSeek2 T2 must emit zero Fast* nodes");
    let dyc = ds_exact_c.forward(&[5], &mut dcc, true).unwrap();
    assert_eq!(dyg.to_bits().unwrap(), dyc.to_bits().unwrap(), "DeepSeek2 T2 Exact GPU == CPU");
}
