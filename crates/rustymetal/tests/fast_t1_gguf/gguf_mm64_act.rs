#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T1 fused `t1_gguf_mm64_act` (`BM=64, BN=32` gate+up, `BK=32, NSG=4`, `10,240 B` SRAM,
//! 2-pass `c_sg.{g,u}[4][8][36]`): all-format parity/tails/determinism, directed bit-exact
//! single-store F32-retention regressions, special-value & `-80.0` threshold boundary locks,
//! error/autodiff refusals, and real `nn::Mlp` prefill fusion.

use rustymetal::gguf::GgmlType;
use rustymetal::nn::{Linear, Mlp, Projections};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl};

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn nan_poisoned_2d(vals: &[f32], m: usize, k: usize, r_off: usize, c_off: usize, dt: Dtype) -> Array {
    let mp = m + r_off + 3;
    let kp = k + c_off + 5;
    let mut buf = vec![f32::NAN; mp * kp];
    for r in 0..m {
        for c in 0..k {
            buf[(r + r_off) * kp + (c + c_off)] = vals[r * k + c];
        }
    }
    Array::from_slice(&buf, &[mp, kp], Device::Gpu)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_slice(0, r_off, r_off + m)
        .unwrap()
        .try_slice(1, c_off, c_off + k)
        .unwrap()
}

fn raw_blocks_any(fmt: GgufFormat, ty: GgmlType, w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    if matches!(fmt, GgufFormat::IQ1S | GgufFormat::IQ1M) {
        return super::iq1_blocks::iq1_blocks(fmt, n * (k / 256), 0x64ac_7121);
    }
    if let Ok(raw) = rustymetal::gguf_quantize::encode(ty, w_f32, k, 1, None) {
        return raw;
    }
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        if matches!(
            fmt,
            GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ2S | GgufFormat::IQ3XXS | GgufFormat::IQ3S
        ) {
            blk[0] = 0x00;
            blk[1] = 0x20; // 2^-7
        } else {
            blk[0] = 0x00;
            blk[1] = 0x30; // 0.125
        }
        if bsz >= 4 {
            blk[2] = 0x00;
            blk[3] = 0x2c; // 0.0625
        }
        for (j, byte) in blk.iter_mut().enumerate().skip(4) {
            *byte = ((bi * 37 + j * 13 + 7) & 0xff) as u8;
        }
        if matches!(fmt, GgufFormat::Q3K | GgufFormat::Q6K) {
            blk[bsz - 2] = 0x00;
            blk[bsz - 1] = 0x2c;
        }
    }
    out
}

fn exact_act(x: &Array, wg: &GgufWeight, n: usize, is_geglu: bool) -> Vec<f32> {
    let gu = x.try_gguf_matmul(wg).unwrap().try_astype(Dtype::F32).unwrap();
    let g = gu.try_slice(-1, 0, n).unwrap();
    let u = gu.try_slice(-1, n, 2 * n).unwrap();
    let y = if is_geglu {
        rustymetal::gemma4::geglu(&g, &u).unwrap()
    } else {
        Array::try_swiglu(&g, &u).unwrap()
    };
    y.to_vec().unwrap()
}

const T1_FORMATS: [(GgufFormat, GgmlType); 24] = [
    (GgufFormat::Q8_0, GgmlType::Q8_0),
    (GgufFormat::Q4K, GgmlType::Q4_K),
    (GgufFormat::Q6K, GgmlType::Q6_K),
    (GgufFormat::Q4_0, GgmlType::Q4_0),
    (GgufFormat::Q4_1, GgmlType::Q4_1),
    (GgufFormat::Q5_0, GgmlType::Q5_0),
    (GgufFormat::Q5_1, GgmlType::Q5_1),
    (GgufFormat::Q2K, GgmlType::Q2_K),
    (GgufFormat::Q3K, GgmlType::Q3_K),
    (GgufFormat::Q5K, GgmlType::Q5_K),
    (GgufFormat::IQ4NL, GgmlType::IQ4_NL),
    (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
    (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
    (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
    (GgufFormat::IQ2S, GgmlType::IQ2_S),
    (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
    (GgufFormat::IQ3S, GgmlType::IQ3_S),
    (GgufFormat::IQ1S, GgmlType::IQ1_S),
    (GgufFormat::IQ1M, GgmlType::IQ1_M),
    (GgufFormat::MXFP4, GgmlType::MXFP4),
    (GgufFormat::NVFP4, GgmlType::NVFP4),
    (GgufFormat::Q1_0, GgmlType::Q1_0),
    (GgufFormat::Q2_0, GgmlType::Q2_0),
    (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
];

#[test]
fn t1_gguf_mm32_and_mm64_all_formats_match_t2_exact() {
    let mut rng = reference::rng::Rng::new(0x6432_7022);
    let x_vals: Vec<f32> = (0..65 * 256).map(|_| rng.uniform(-0.35, 0.35)).collect();
    let w_vals: Vec<f32> = (0..128 * 256).map(|_| rng.uniform(-0.35, 0.35)).collect();

    for (fmt, ty) in T1_FORMATS {
        // K includes an odd 32-weight block for the formats that permit it.
        let k = if fmt.block_elems() == 32 { 96 } else { 256 };
        for (m, n) in [(24, 64), (17, 65), (64, 128), (65, 65)] {
            let raw = raw_blocks_any(fmt, ty, &w_vals[..n * k], n, k);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 1.5e-2f32, 5e-3f32),
                (Dtype::F16, 1.5e-2, 5e-3),
                (Dtype::BF16, 3.5e-2, 2.5e-2),
            ] {
                let x = Array::from_slice(&x_vals[..m * k], &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x.try_fast_gguf_matmul(&wg).unwrap();
                let exact = x.try_gguf_matmul(&wg).unwrap();
                let label = format!("dense {fmt:?} {dt:?} M={m} N={n} K={k}");
                assert_eq!(
                    fast.to_bits().unwrap(),
                    x.try_fast_gguf_matmul(&wg).unwrap().to_bits().unwrap(),
                    "{label}: repeat determinism"
                );
                check_close(
                    &fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                    &exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                    abs_tol,
                    rel_tol,
                    &label,
                );
            }
        }
    }
}

/// Fused `t1_gguf_mm64_act` (`BM=64, BN=32`, `BK=32, NSG=4`, `10,240 B` SRAM) across all T1
/// GGUF formats, `F32`/`F16`/`BF16`, SwiGLU & GeGLU, aligned (`N=64` vec4) & unaligned (`N=37`
/// scalar) epilogues, all Lock 2 tail shapes `M in {4, 5, 16, 17, 31, 32, 63, 64, 65, 512}`,
/// `NaN`-poisoned guard bands, `0-ULP` repeat determinism, and error/autodiff refusals.
#[test]
fn t1_gguf_mm64_act_all_formats_tails_and_determinism() {
    let mut r = reference::rng::Rng::new(0x64ac_7022);
    let k = 256usize;
    let w_base: Vec<f32> = (0..128 * k).map(|_| r.uniform(-0.35, 0.35)).collect();
    let x_base: Vec<f32> = (0..512 * k).map(|_| r.uniform(-0.35, 0.35)).collect();

    // 1. All formats on `t1_gguf_mm64_act` across aligned vec4 (`N=64, M=32`) and unaligned
    //    scalar (`N=37, M=65`) epilogues, both SwiGLU and GeGLU, all 3 dtypes.
    for (fmt, ty) in T1_FORMATS {
        for &(m, n) in &[(32usize, 64usize), (65, 37)] {
            let raw = raw_blocks_any(fmt, ty, &w_base[..2 * n * k], 2 * n, k);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k], Device::Gpu).unwrap();
            for (dt, abs_tol, rel_tol) in [
                (Dtype::F32, 2e-2f32, 1.5e-2f32),
                (Dtype::F16, 2.5e-2, 1.5e-2),
                (Dtype::BF16, 6e-2, 4e-2),
            ] {
                let x = Array::from_slice(&x_base[..m * k], &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                for is_geglu in [false, true] {
                    let y1 = x.try_fast_gguf_act(&wg, is_geglu).unwrap();
                    let y2 = x.try_fast_gguf_act(&wg, is_geglu).unwrap();
                    assert_eq!(
                        y1.to_bits().unwrap(),
                        y2.to_bits().unwrap(),
                        "mm64_act det {fmt:?} {dt:?} M={m} N={n} geglu={is_geglu}"
                    );
                    let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                    let want = exact_act(&x, &wg, n, is_geglu);
                    check_close(
                        &got,
                        &want,
                        abs_tol,
                        rel_tol,
                        &format!("mm64_act {fmt:?} {dt:?} M={m} N={n} geglu={is_geglu}"),
                    );
                }
            }
        }
    }

    // 2. Full Lock 2 row-count sweep (`M = 4, 5, 16, 17, 31, 32, 63, 64, 65, 512`) across key
    //    formats (including odd `K=96` on Q4_0/Q8_0/MXFP4) and NaN-poisoned misaligned `A` views.
    for (fmt, ty, k_case) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0, 96usize),
        (GgufFormat::Q4K, GgmlType::Q4_K, 256),
        (GgufFormat::Q6K, GgmlType::Q6_K, 256),
        (GgufFormat::Q4_0, GgmlType::Q4_0, 96),
        (GgufFormat::Q5K, GgmlType::Q5_K, 256),
        (GgufFormat::MXFP4, GgmlType::MXFP4, 96),
        (GgufFormat::NVFP4, GgmlType::NVFP4, 256),
    ] {
        for n in [64usize, 37] {
            let raw = raw_blocks_any(fmt, ty, &w_base[..2 * n * k_case], 2 * n, k_case);
            let wg = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k_case], Device::Gpu).unwrap();
            for &m in &[4usize, 5, 16, 17, 31, 32, 63, 64, 65, 512] {
                let x = Array::from_slice(&x_base[..m * k_case], &[m, k_case], Device::Gpu)
                    .unwrap()
                    .try_astype(Dtype::F16)
                    .unwrap();
                for is_geglu in [false, true] {
                    let got = x
                        .try_fast_gguf_act(&wg, is_geglu)
                        .unwrap()
                        .try_astype(Dtype::F32)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    let want = exact_act(&x, &wg, n, is_geglu);
                    check_close(
                        &got,
                        &want,
                        2.5e-2,
                        1.5e-2,
                        &format!("sweep {fmt:?} F16 M={m} N={n} K={k_case} geglu={is_geglu}"),
                    );
                }
            }
            // Contiguous misaligned-offset `A` (`a_off == 1`, scalar `As` path in `mm64_act`) and
            // NaN-poisoned guard band (`M = 65`).
            let mut flat = vec![f32::NAN; 1 + 65 * k_case + 3];
            flat[1..1 + 65 * k_case].copy_from_slice(&x_base[..65 * k_case]);
            let x_mis = Array::from_slice(&flat, &[flat.len()], Device::Gpu)
                .unwrap()
                .try_astype(Dtype::F16)
                .unwrap()
                .try_slice(0, 1, 1 + 65 * k_case)
                .unwrap()
                .try_reshape(&[65, k_case])
                .unwrap();
            assert_eq!(x_mis.offset(), 1, "must exercise scalar As path with a_off % 4 != 0");
            let got_mis = x_mis
                .try_fast_gguf_act(&wg, false)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let want_mis = exact_act(&x_mis, &wg, n, false);
            check_close(&got_mis, &want_mis, 2.5e-2, 1.5e-2, &format!("misaligned a_off=1 {fmt:?} N={n}"));
            let x_p = nan_poisoned_2d(&x_base[..65 * k_case], 65, k_case, 1, 1, Dtype::F16);
            let got = x_p
                .try_fast_gguf_act(&wg, false)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let want = exact_act(&x_p, &wg, n, false);
            check_close(&got, &want, 2.5e-2, 1.5e-2, &format!("poison {fmt:?} N={n}"));
        }
    }

    // 3. Verbatim error paths & autodiff refusal on lifted `try_fast_gguf_act`.
    const WANT_ERR: &str = "fast_gguf_act shape/device/format unsupported";
    let raw_q8 = raw_blocks_any(GgufFormat::Q8_0, GgmlType::Q8_0, &w_base[..64 * 64], 64, 64);
    let wg_q8 = GgufWeight::from_blocks(&raw_q8, GgufFormat::Q8_0, &[64, 64], Device::Gpu).unwrap();
    let wc_q8 = GgufWeight::from_blocks(&raw_q8, GgufFormat::Q8_0, &[64, 64], Device::Cpu).unwrap();
    let raw_odd = raw_blocks_any(GgufFormat::Q8_0, GgmlType::Q8_0, &w_base[..33 * 64], 33, 64);
    let wg_odd = GgufWeight::from_blocks(&raw_odd, GgufFormat::Q8_0, &[33, 64], Device::Gpu).unwrap();
    let raw_tq = vec![0u8; 16 * GgufFormat::TQ2_0.block_bytes()];
    let wg_tq = GgufWeight::from_blocks(&raw_tq, GgufFormat::TQ2_0, &[16, 256], Device::Gpu).unwrap();

    let x_cpu = Array::from_slice(&vec![0.1f32; 64 * 64], &[64, 64], Device::Cpu).unwrap();
    let x_gpu = Array::from_slice(&vec![0.1f32; 64 * 64], &[64, 64], Device::Gpu).unwrap();
    let x_zero = Array::from_slice(&[], &[0, 64], Device::Gpu).unwrap();
    let x_256 = Array::from_slice(&vec![0.1f32; 64 * 256], &[64, 256], Device::Gpu).unwrap();
    for err in [
        x_cpu.try_fast_gguf_act(&wc_q8, false).unwrap_err(),
        x_gpu.try_fast_gguf_act(&wc_q8, false).unwrap_err(),
        x_gpu.try_fast_gguf_act(&wg_odd, false).unwrap_err(),
        x_zero.try_fast_gguf_act(&wg_q8, false).unwrap_err(),
        x_256.try_fast_gguf_act(&wg_tq, false).unwrap_err(),
    ] {
        match err {
            rustymetal::Error::InvalidArgument(msg) => assert_eq!(msg, WANT_ERR),
            other => panic!("expected InvalidArgument({WANT_ERR:?}), got {other:?}"),
        }
    }
    let err_ad = rustymetal::grad::value_and_grad(
        |xs| xs[0].try_fast_gguf_act(&wg_q8, false)?.try_sum_axes(&[0, 1], false),
        std::slice::from_ref(&x_gpu),
    )
    .unwrap_err();
    assert!(
        matches!(&err_ad, rustymetal::Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
        "unexpected autodiff error: {err_ad:?}"
    );
}

/// Build a single 34-byte `Q8_0` block (f16 scale `d_bits`, 32 signed i8 quants).
fn make_q8_0_block(d_bits: u16, qs: [i8; 32]) -> [u8; 34] {
    let mut blk = [0u8; 34];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for (i, &q) in qs.iter().enumerate() {
        blk[2 + i] = q as u8;
    }
    blk
}

fn host_fast_act_single_store_bits(dt: Dtype, g: f32, u: f32, is_geglu: bool) -> u32 {
    let act = if is_geglu {
        let inner = (0.797_884_6_f32 * (g + 0.044715f32 * g * g * g)).clamp(-15.0, 15.0);
        0.5f32 * g * (1.0f32 + inner.tanh())
    } else if g < -80.0f32 {
        0.0f32
    } else {
        g / (1.0f32 + (-g).exp())
    };
    let prod = act * u;
    match dt {
        Dtype::F16 => u32::from(reference::fp::f32_to_f16(prod)),
        Dtype::BF16 => u32::from(reference::fp::f32_to_bf16(prod)),
        Dtype::F32 => prod.to_bits(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn host_early_narrowed_act_bits(dt: Dtype, g: f32, u: f32, is_geglu: bool) -> u32 {
    let g_narrow = dt.load(dt.store(g));
    let u_narrow = dt.load(dt.store(u));
    host_fast_act_single_store_bits(dt, g_narrow, u_narrow, is_geglu)
}

fn make_uniform_q8_0_gate_up(
    n: usize,
    gate_s0: [u8; 34],
    gate_s1: [u8; 34],
    up_s0: [u8; 34],
    up_s1: [u8; 34],
) -> GgufWeight {
    let mut raw = Vec::with_capacity(2 * n * 2 * 34);
    for _ in 0..n {
        raw.extend_from_slice(&gate_s0);
        raw.extend_from_slice(&gate_s1);
    }
    for _ in 0..n {
        raw.extend_from_slice(&up_s0);
        raw.extend_from_slice(&up_s1);
    }
    GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[2 * n, 64], Device::Gpu).unwrap()
}

/// Directed bit-exact (`to_bits()`) regression pinning the single-store F32-accumulation ->
/// activation -> multiply -> final destination narrowing boundary of `t1_gguf_mm64_act` across
/// BOTH vec4 (`N=64`) and scalar (`N=37`) epilogues, all 4 simdgroups & both drain passes (`M=64`),
/// `F16` and `BF16`, SwiGLU and GeGLU:
/// - SwiGLU/saturated-GeGLU gate round-down (`33 + 2^-6` F16 -> `49.53125` vs early `49.5`;
///   `33 + 2^-3` BF16 -> `49.75` vs early `49.5`) and companion gate round-up (`33 + 3*2^-6` F16 ->
///   `49.5625` vs early `49.59375`; `33 + 3*2^-3` BF16 -> `50.0` vs early `50.25`) across two
///   separate `BK=32` slices, plus `up` F32 retention (`1090.0` vs `1089.0` F16; `1096.0` vs `1088.0` BF16).
/// - Unsaturated nonlinear GeGLU (`inner ~ 1.88..1.91 < 15`) with two `BK=32` slice terms for both
///   round-down and round-up in F16 and BF16, proving `0.5 * g * (1 + tanh(...))` retains F32
///   through the multiply before single destination narrowing.
#[test]
fn t1_gguf_mm64_act_single_store_f32_retention_bit_exact() {
    let m = 64usize;
    let k = 64usize; // Two BK=32 slices: slice 0 (k=0..32) and slice 1 (k=32..64).
    let zero_blk = make_q8_0_block(0x0000, [0i8; 32]);

    // f16 scale bits: 1.0 = 0x3c00, 0.5 = 0x3800, 2^-3 = 0x3000, 2^-6 = 0x2400, 2^-7 = 0x2000, 2^-10 = 0x1400.
    let mut qs_33 = [0i8; 32];
    qs_33[0] = 33;
    let blk_33 = make_q8_0_block(0x3c00, qs_33);

    let mut qs_1 = [0i8; 32];
    qs_1[0] = 1;
    let blk_2m6 = make_q8_0_block(0x2400, qs_1); // 2^-6
    let blk_2m3 = make_q8_0_block(0x3000, qs_1); // 2^-3
    let blk_2m10 = make_q8_0_block(0x1400, qs_1); // 2^-10
    let blk_2m7 = make_q8_0_block(0x2000, qs_1); // 2^-7

    let mut qs_3 = [0i8; 32];
    qs_3[0] = 3;
    let blk_1p5 = make_q8_0_block(0x3800, qs_3); // 0.5 * 3 = 1.5

    let mut qs_2 = [0i8; 32];
    qs_2[0] = 2;
    let blk_2 = make_q8_0_block(0x3c00, qs_2); // 2.0 at k=0

    let mut qs_k1_1 = [0i8; 32];
    qs_k1_1[1] = 1;
    let blk_half_k1 = make_q8_0_block(0x3800, qs_k1_1); // 0.5 at k=1 (independent up multiplier)

    for n in [64usize, 37] {
        // --- 1. SwiGLU & saturated GeGLU: gate round-down (even rows) and gate round-up (odd rows) ---
        for (dt, eps, eps_blk, want_dn_val, want_up_val) in [
            (Dtype::F16, 2.0f32.powi(-6), blk_2m6, 49.53125f32, 49.5625f32),
            (Dtype::BF16, 2.0f32.powi(-3), blk_2m3, 49.75f32, 50.0f32),
        ] {
            let wg = make_uniform_q8_0_gate_up(n, blk_33, eps_blk, blk_1p5, zero_blk);
            let mut xv = vec![0.0f32; m * k];
            for row in 0..m {
                xv[row * k] = 1.0; // slice 0 -> 33.0 (gate), 1.5 (up)
                xv[row * k + 32] = if row % 2 == 0 { 1.0 } else { 3.0 }; // slice 1 -> +eps or +3*eps
            }
            let x = Array::from_slice(&xv, &[m, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();

            let g_dn = 33.0f32 + eps;
            let g_up = 33.0f32 + 3.0f32 * eps;
            let u = 1.5f32;
            let lit_dn = dt.store(want_dn_val);
            let lit_up = dt.store(want_up_val);

            for is_geglu in [false, true] {
                let want_dn = host_fast_act_single_store_bits(dt, g_dn, u, is_geglu);
                let early_dn = host_early_narrowed_act_bits(dt, g_dn, u, is_geglu);
                let want_up = host_fast_act_single_store_bits(dt, g_up, u, is_geglu);
                let early_up = host_early_narrowed_act_bits(dt, g_up, u, is_geglu);
                assert_eq!(want_dn, lit_dn, "host single-store round-down literal mismatch {dt:?} geglu={is_geglu}");
                assert_eq!(want_up, lit_up, "host single-store round-up literal mismatch {dt:?} geglu={is_geglu}");
                assert_ne!(want_dn, early_dn, "round-down fixture must separate single-store from early rounding");
                assert_ne!(want_up, early_up, "round-up fixture must separate single-store from early rounding");

                let got = x.try_fast_gguf_act(&wg, is_geglu).unwrap().to_bits().unwrap();
                for row in 0..m {
                    let want = if row % 2 == 0 { want_dn } else { want_up };
                    for c in 0..n {
                        assert_eq!(
                            got[row * n + c],
                            want,
                            "single-store gate {dt:?} N={n} geglu={is_geglu} row={row} col={c}: got=0x{:04x} want=0x{:04x}",
                            got[row * n + c],
                            want
                        );
                    }
                }
            }

            // Companion `up` F32 retention fixture (`gate = 33.0`, `up = 33 + eps` across 2 BK=32 slices).
            let wg_u = make_uniform_q8_0_gate_up(n, blk_33, zero_blk, blk_33, eps_blk);
            let mut xv_u = vec![0.0f32; m * k];
            for row in 0..m {
                xv_u[row * k] = 1.0;
                xv_u[row * k + 32] = 1.0;
            }
            let x_u = Array::from_slice(&xv_u, &[m, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            for is_geglu in [false, true] {
                let want_u = host_fast_act_single_store_bits(dt, 33.0, g_dn, is_geglu);
                let early_u = host_early_narrowed_act_bits(dt, 33.0, g_dn, is_geglu);
                assert_ne!(want_u, early_u, "up-retention fixture must separate single-store from early rounding");
                let got_u = x_u.try_fast_gguf_act(&wg_u, is_geglu).unwrap().to_bits().unwrap();
                for row in 0..m {
                    for c in 0..n {
                        assert_eq!(
                            got_u[row * n + c],
                            want_u,
                            "single-store up {dt:?} N={n} geglu={is_geglu} row={row} col={c}: got=0x{:04x} want=0x{:04x}",
                            got_u[row * n + c],
                            want_u
                        );
                    }
                }
            }
        }

        // --- 2. Directed unsaturated nonlinear GeGLU (`inner ~ 1.88..1.91 < 15.0`) ---
        // Exercises `0.5 * g * (1 + fast::tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))` in F32 through
        // multiply with both round-down (even rows) and round-up (odd rows) across 2 BK=32 slices.
        for (dt, eps, eps_blk, u_dn, u_up) in [
            (Dtype::F16, 2.0f32.powi(-10), blk_2m10, 1.5f32, 2.5f32),
            (Dtype::BF16, 2.0f32.powi(-7), blk_2m7, 2.5f32, 1.5f32),
        ] {
            let wg = make_uniform_q8_0_gate_up(n, blk_2, eps_blk, blk_half_k1, zero_blk);
            let mut xv = vec![0.0f32; m * k];
            for row in 0..m {
                xv[row * k] = 1.0; // k=0: gate += 2.0
                if row % 2 == 0 {
                    xv[row * k + 1] = u_dn * 2.0; // k=1: up = 0.5 * (2 * u_dn) = u_dn
                    xv[row * k + 32] = 1.0; // k=32 (slice 1): gate += eps
                } else {
                    xv[row * k + 1] = u_up * 2.0; // k=1: up = u_up
                    xv[row * k + 32] = 3.0; // k=32 (slice 1): gate += 3 * eps
                }
            }
            let x = Array::from_slice(&xv, &[m, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();

            let g_dn = 2.0f32 + eps;
            let g_up = 2.0f32 + 3.0f32 * eps;
            let want_dn = host_fast_act_single_store_bits(dt, g_dn, u_dn, true);
            let early_dn = host_early_narrowed_act_bits(dt, g_dn, u_dn, true);
            let want_up = host_fast_act_single_store_bits(dt, g_up, u_up, true);
            let early_up = host_early_narrowed_act_bits(dt, g_up, u_up, true);
            assert_ne!(want_dn, early_dn, "GeGLU round-down must separate single-store from early rounding");
            assert_ne!(want_up, early_up, "GeGLU round-up must separate single-store from early rounding");

            let got = x.try_fast_gguf_act(&wg, true).unwrap().to_bits().unwrap();
            for row in 0..m {
                let want = if row % 2 == 0 { want_dn } else { want_up };
                for c in 0..n {
                    assert_eq!(
                        got[row * n + c],
                        want,
                        "unsaturated GeGLU single-store {dt:?} N={n} row={row} col={c}: got=0x{:04x} want=0x{:04x}",
                        got[row * n + c],
                        want
                    );
                }
            }
        }
    }
}

/// Special-value boundary checks (`-0.0`, `1e-40` subnormal, `NaN`, `+Inf`, `-Inf`, SwiGLU
/// `-80.0` threshold boundary at `g = -128.0`, `g = -81.0`, `g = -80.0`) on both `t1_gguf_mm64`
/// and `t1_gguf_mm64_act` (vec4 `N=64` and scalar `N=37`, SwiGLU & GeGLU), plus real `nn::Mlp`
/// prefill fusion verification and T2 `0-ULP` preservation.
#[test]
fn t1_gguf_mm64_and_mm64_act_special_values_and_mlp_fusion() {
    let k = 64usize;
    let m = 64usize;
    for n in [64usize, 37] {
        // Positive constant weight (+1.0 everywhere) so sign of gate/up sums matches `x`.
        let w_pos = vec![1.0f32; 2 * n * k];
        let raw_gu = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w_pos, k, 1, None).unwrap();
        let wg_gu = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q8_0, &[2 * n, k], Device::Gpu).unwrap();
        let raw_m = rustymetal::gguf_quantize::encode(GgmlType::Q8_0, &w_pos[..n * k], k, 1, None).unwrap();
        let wg_m = GgufWeight::from_blocks(&raw_m, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();

        // Rows 0..8 carry distinct special inputs across all K columns:
        //   row 0: -0.0, row 1: 1e-40 (f32 subnormal -> 0.0h), row 2: NaN, row 3: +Inf,
        //   row 4: -Inf, row 5: -2.0 (g = u = -128 < -80 -> SwiGLU clamps to 0.0),
        //   row 6: 63*(-1.25) + (-2.25) (g = u = -81.0 < -80 -> exp(81) is finite in f32, so
        //          yielding 0.0 proves the `< -80.0f` clamp is active rather than exp overflow),
        //   row 7: 64*(-1.25) (g = u = -80.0 == -80 -> strict `<` takes the unmasked exp branch,
        //          producing nonzero finite ~+1.155e-31; mutating `<` to `<=` fails).
        // Remaining rows (8..64): finite 0.125.
        let mut xv = vec![0.125f32; m * k];
        xv[0..k].fill(-0.0f32);
        xv[k..2 * k].fill(1e-40f32);
        xv[2 * k..3 * k].fill(f32::NAN);
        xv[3 * k..4 * k].fill(f32::INFINITY);
        xv[4 * k..5 * k].fill(f32::NEG_INFINITY);
        xv[5 * k..6 * k].fill(-2.0f32);
        xv[6 * k..7 * k].fill(-1.25f32);
        xv[7 * k - 1] = -2.25f32;
        xv[7 * k..8 * k].fill(-1.25f32);
        let x = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();

        let ym = x.try_fast_gguf_matmul(&wg_m).unwrap().to_vec().unwrap();
        for c in 0..n {
            assert_eq!(ym[c], 0.0, "mm64 N={n} -0.0 row col {c}");
            assert_eq!(ym[n + c], 0.0, "mm64 N={n} subnormal row col {c}");
            assert!(ym[2 * n + c].is_nan(), "mm64 N={n} NaN row col {c}");
            assert!(!ym[3 * n + c].is_finite(), "mm64 N={n} +Inf row col {c}");
            assert!(!ym[4 * n + c].is_finite(), "mm64 N={n} -Inf row col {c}");
            assert_eq!(ym[6 * n + c], -81.0, "mm64 N={n} g=-81.0 row col {c}");
            assert_eq!(ym[7 * n + c], -80.0, "mm64 N={n} g=-80.0 row col {c}");
            assert!(ym[8 * n + c].is_finite() && ym[8 * n + c] > 0.0, "mm64 N={n} finite row col {c}");
        }

        let want_neg80 = (-80.0f32 / (1.0f32 + 80.0f32.exp())) * (-80.0f32);
        for is_geglu in [false, true] {
            let ya = x.try_fast_gguf_act(&wg_gu, is_geglu).unwrap().to_vec().unwrap();
            for c in 0..n {
                assert_eq!(ya[c], 0.0, "mm64_act N={n} geglu={is_geglu} -0.0 col {c}");
                assert_eq!(ya[n + c], 0.0, "mm64_act N={n} geglu={is_geglu} subnormal col {c}");
                assert!(
                    ya[2 * n + c].is_nan(),
                    "mm64_act N={n} geglu={is_geglu} NaN must propagate (never silenced by g < -80), got {}",
                    ya[2 * n + c]
                );
                assert!(!ya[3 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} +Inf col {c}");
                assert!(!ya[4 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} -Inf col {c}");
                if !is_geglu {
                    assert_eq!(ya[5 * n + c], 0.0, "mm64_act N={n} SwiGLU g=-128 < -80 must yield 0.0 col {c}");
                    assert_eq!(
                        ya[6 * n + c],
                        0.0,
                        "mm64_act N={n} SwiGLU g=-81.0 < -80 must clamp to 0.0 (not unmasked exp(81)) col {c}"
                    );
                    let got_neg80 = ya[7 * n + c];
                    assert!(
                        got_neg80.is_finite()
                            && got_neg80 > 0.0
                            && (got_neg80 - want_neg80).abs() <= 1e-2 * want_neg80,
                        "mm64_act N={n} SwiGLU g=-80.0 must stay unmasked (strict `< -80`): got={got_neg80:e} want={want_neg80:e} col {c}"
                    );
                } else {
                    assert!(ya[5 * n + c].is_finite(), "mm64_act N={n} GeGLU g=-128 must stay finite col {c}");
                    assert!(ya[6 * n + c].is_finite(), "mm64_act N={n} GeGLU g=-81 must stay finite col {c}");
                    assert!(ya[7 * n + c].is_finite(), "mm64_act N={n} GeGLU g=-80 must stay finite col {c}");
                }
                assert!(ya[8 * n + c].is_finite(), "mm64_act N={n} geglu={is_geglu} finite row col {c}");
            }
        }
    }

    // Real `nn::Mlp` prefill fusion (`M = 1, 16, 32, 64`) + T2 Exact `0-ULP` GPU==CPU.
    let mut r = reference::rng::Rng::new(0x0000_64f1);
    let (d_model, d_ff) = (256usize, 256usize);
    let w_gu_f: Vec<f32> = (0..2 * d_ff * d_model).map(|_| r.uniform(-0.2, 0.2)).collect();
    let w_dn_f: Vec<f32> = (0..d_model * d_ff).map(|_| r.uniform(-0.2, 0.2)).collect();
    let raw_gu = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_gu_f, d_model, 1, None).unwrap();
    let raw_dn = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &w_dn_f, d_ff, 1, None).unwrap();
    let w_gu_g = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4K, &[2 * d_ff, d_model], Device::Gpu).unwrap();
    let w_dn_g = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4K, &[d_model, d_ff], Device::Gpu).unwrap();
    let w_gu_c = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4K, &[2 * d_ff, d_model], Device::Cpu).unwrap();
    let w_dn_c = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4K, &[d_model, d_ff], Device::Cpu).unwrap();

    let mlp_g = Mlp {
        gate_up: Projections::Fused {
            layer: Linear::Gguf { w: w_gu_g, bias: None },
            sizes: vec![d_ff, d_ff],
        },
        down: Linear::Gguf { w: w_dn_g, bias: None },
    };
    let mlp_c = Mlp {
        gate_up: Projections::Fused {
            layer: Linear::Gguf { w: w_gu_c, bias: None },
            sizes: vec![d_ff, d_ff],
        },
        down: Linear::Gguf { w: w_dn_c, bias: None },
    };

    for m_rows in [1usize, 16, 32, 64] {
        let xv: Vec<f32> = (0..m_rows * d_model).map(|_| r.uniform(-0.25, 0.25)).collect();
        let xg = Array::from_slice(&xv, &[1, m_rows, d_model], Device::Gpu).unwrap();
        let xc = Array::from_slice(&xv, &[1, m_rows, d_model], Device::Cpu).unwrap();

        let y_fast = mlp_g.forward_with(&xg, MatmulImpl::Fast).unwrap();
        let fast_v = y_fast.to_vec().unwrap();
        let y_exact_g = mlp_g.forward(&xg).unwrap();
        let y_exact_c = mlp_c.forward(&xc).unwrap();
        assert_eq!(
            y_exact_g.to_bits().unwrap(),
            y_exact_c.to_bits().unwrap(),
            "M={m_rows}: Exact MLP must remain 0-ULP GPU==CPU"
        );
        check_close(
            &fast_v,
            &y_exact_c.to_vec().unwrap(),
            2e-2,
            1.5e-2,
            &format!("Mlp Fast vs Exact M={m_rows}"),
        );
    }
}
