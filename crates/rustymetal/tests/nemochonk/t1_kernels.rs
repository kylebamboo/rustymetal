//! Slice 2A (`nemochonk-t1-gdp-and-mxfp4-kernels`) tests:
//! 1. Native T2 `Prim::GatedDeltaProduct` (`gdp.metal` / `reference::linear_attention::gated_delta_product`)
//!    0-ULP GPU == CPU == `crates/reference` == Slice 1 flattened `GatedDeltaRule`, bitwise pad
//!    invariance with non-finite pad `k/v` isolation, and all 3 verbatim `gdp:` refusals.
//! 2. Native T1 `Prim::FastGatedDeltaProduct` (`gdp_t1.metal`, `Domain::FastGdp`) accuracy, bitwise
//!    pad invariance, all vector/scalar schedules (`c1`/`c2` x `e1`/`e2`, scalar fallback), and
//!    `NemoChonkGdpLayer::forward` (`Fast` vs `Exact`, `capture_steps`).
//! 3. T1 `P.aux == 2u` `MXFP4` `ClampedReLU2(16.0)` across all 5 MoE row regimes (`qmv`,
//!    `bucket_qmv`, `mm16`, `mm32`, `mm64`), `Q4_0`/`Q4_K` `aux <= 1` gate, boundary values
//!    (`+inf -> 256`, `-inf/-0 -> +0`, `NaN -> qNaN`, `e >= E -> qNaN`), tolerances (`<= 8 ULP`
//!    f32 / `3*2^-8` bf16 / `3*2^-11 + 2*2^-24` f16), and `NemoChonkMoe::forward` (`Fast` vs `Exact`).
//! 4. T1 FP32 DSA decode (`t1_dense_mv_kc_{m4,m8}_f32`, 100% FP32, `H_idx in {4, 8}`, `D_idx = 128`,
//!    `T_k > 2048`).

use crate::{Rng, inner_msg, make_gdp_layer};
use rustymetal::bert::LayerNorm;
use rustymetal::gguf::GgmlType;
use rustymetal::moe::Experts;
use rustymetal::nemochonk::{DEFAULT_RELU_CLAMP, NemoChonkDsaIndexer, NemoChonkMoe, clamped_relu2};
use rustymetal::nn::{Linear, RmsNorm};
use rustymetal::qwen4::QsaSelection;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl};

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    let ab = a.to_bits() as i32;
    let bb = b.to_bits() as i32;
    let map = |x: i32| if x < 0 { i32::MIN - x } else { x };
    map(ab).abs_diff(map(bb))
}

fn assert_crelu2_epilogue_tol(got: &[f32], want: &[f32], dt: Dtype, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            continue;
        }
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}, want={w}");
        if w == 0.0 {
            assert_eq!(g.to_bits(), 0.0f32.to_bits(), "{label}[{i}]: expected +0.0, got {g} ({:#x})", g.to_bits());
            continue;
        }
        match dt {
            Dtype::F32 => {
                let u = ulp_diff_f32(g, w);
                assert!(u <= 8, "{label}[{i}]: f32 diff {u} ULP > 8 (got={g}, want={w})");
            }
            Dtype::BF16 => {
                let tol = 3.0 * 2.0f32.powi(-8) * g.abs().max(w.abs());
                assert!((g - w).abs() <= tol, "{label}[{i}]: bf16 |{g}-{w}|={} > {tol}", (g - w).abs());
            }
            Dtype::F16 => {
                let tol = 3.0 * 2.0f32.powi(-11) * g.abs().max(w.abs()) + 2.0 * 2.0f32.powi(-24);
                assert!((g - w).abs() <= tol, "{label}[{i}]: f16 |{g}-{w}|={} > {tol}", (g - w).abs());
            }
            _ => unreachable!(),
        }
    }
}

fn assert_finite_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        let bound = abs_tol + rel_tol * w.abs();
        assert!(diff <= bound, "{label}[{i}]: got={g} want={w} diff={diff} > {bound}");
    }
}

/// Flatten GDP inputs `[B, T, R, ...]` into Slice 1 `GatedDeltaRule` inputs (`T_eff = R * T`) for
/// exact bit-for-bit regression checking.
fn flattened_gdr_oracle(
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    s0: &Array,
) -> (Vec<u32>, Vec<u32>) {
    let dev = q.device();
    let &[b, t, hk, dk] = q.shape() else { panic!("q 4-D") };
    let &[_, _, r, hv, dv] = v.shape() else { panic!("v 5-D") };
    let t_eff = t * r;
    let (q_flat, alpha_flat) = if r == 1 {
        (q.try_reshape(&[b, t_eff, hk, dk]).unwrap(), alpha.try_reshape(&[b, t_eff, hv]).unwrap())
    } else {
        let zq = Array::scalar(0.0, dev).unwrap().try_broadcast_to(&[b, t, r - 1, hk, dk]).unwrap();
        let qf = Array::try_concatenate(&[&zq, &q.try_reshape(&[b, t, 1, hk, dk]).unwrap()], 2)
            .unwrap()
            .try_reshape(&[b, t_eff, hk, dk])
            .unwrap();
        let one_a = Array::scalar(1.0, dev).unwrap().try_broadcast_to(&[b, t, r - 1, hv]).unwrap();
        let af = Array::try_concatenate(&[&alpha.try_reshape(&[b, t, 1, hv]).unwrap(), &one_a], 2)
            .unwrap()
            .try_reshape(&[b, t_eff, hv])
            .unwrap();
        (qf, af)
    };
    let k_flat = k.try_reshape(&[b, t_eff, hk, dk]).unwrap();
    let v_flat = v.try_reshape(&[b, t_eff, hv, dv]).unwrap();
    let beta_flat = beta.try_reshape(&[b, t_eff, hv]).unwrap();
    let (s1, y_flat) = Array::try_gated_delta_rule(&q_flat, &k_flat, &v_flat, &alpha_flat, &beta_flat, s0).unwrap();
    let y = y_flat
        .try_reshape(&[b, t, r, hv, dv])
        .unwrap()
        .try_slice(2, r - 1, r)
        .unwrap()
        .try_reshape(&[b, t, hv, dv])
        .unwrap();
    (s1.to_bits().unwrap(), y.to_bits().unwrap())
}

#[test]
fn native_gdp_t2_0ulp_vs_reference_and_flattened_gdr_plus_refusals() {
    let mut rng = Rng::new(0x6D92_0001);
    let cases: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        // (b, t, r, hk, hv, dk, dv)
        (1, 1, 3, 2, 2, 8, 4),     // T=1 gdp_t1_f32_e1
        (1, 1, 3, 2, 4, 128, 16),  // T=1 GQA Dk=128
        (2, 5, 3, 2, 4, 64, 8),    // T>1 GQA Dk=64
        (1, 3, 1, 2, 2, 132, 6),   // R=1 non-multiple-of-128 Dk=132 (e5)
        (1, 2, 3, 1, 2, 256, 8),   // MAX_DK=256 (e8)
    ];
    for &(b, t, r, hk, hv, dk, dv) in cases {
        let qv = rng.vec(b * t * hk * dk, 0.25);
        let kv = rng.vec(b * t * r * hk * dk, 0.25);
        let vv = rng.vec(b * t * r * hv * dv, 0.35);
        let av = rng.pos_vec(b * t * hv, 0.5, 0.45);
        let bv = rng.pos_vec(b * t * r * hv, 0.05, 0.45);
        let mut sv = rng.vec(b * hv * dv * dk, 0.2);
        sv[0] = -0.0;

        let dims = reference::linear_attention::GdpDims { b, t, r, hk, hv, dk, dv };
        let (ref_s, ref_y) = reference::linear_attention::gated_delta_product(&dims, &qv, &kv, &vv, &av, &bv, None, &sv);
        let ref_s_bits: Vec<u32> = ref_s.iter().map(|v| v.to_bits()).collect();
        let ref_y_bits: Vec<u32> = ref_y.iter().map(|&v| Dtype::F32.store(v)).collect();

        for dev in [Device::Cpu, Device::Gpu] {
            let q = Array::from_slice(&qv, &[b, t, hk, dk], dev).unwrap();
            let k = Array::from_slice(&kv, &[b, t, r, hk, dk], dev).unwrap();
            let v = Array::from_slice(&vv, &[b, t, r, hv, dv], dev).unwrap();
            let a = Array::from_slice(&av, &[b, t, hv], dev).unwrap();
            let be = Array::from_slice(&bv, &[b, t, r, hv], dev).unwrap();
            let s0 = Array::from_slice(&sv, &[b, hv, dv, dk], dev).unwrap();

            let (s1, y1) = Array::try_gated_delta_product(&q, &k, &v, &a, &be, &s0, None).unwrap();
            assert_eq!(s1.to_bits().unwrap(), ref_s_bits, "GDP T2 state != ref ({b},{t},{r},{hk},{hv},{dk},{dv}) {dev:?}");
            assert_eq!(y1.to_bits().unwrap(), ref_y_bits, "GDP T2 y != ref ({b},{t},{r},{hk},{hv},{dk},{dv}) {dev:?}");

            let (gdr_s, gdr_y) = flattened_gdr_oracle(&q, &k, &v, &a, &be, &s0);
            assert_eq!(s1.to_bits().unwrap(), gdr_s, "GDP T2 state != flattened GDR ({b},{t},{r},{dk}) {dev:?}");
            assert_eq!(y1.to_bits().unwrap(), gdr_y, "GDP T2 y != flattened GDR ({b},{t},{r},{dk}) {dev:?}");
        }
    }

    // Native pad_mask bitwise invariance with NaN/Inf injected directly into padded k/v/q/alpha/beta
    // AND -0.0 in s_in (both B=2 mixed pad/real and all-pad T=1).
    let (b, t, r, hk, hv, dk, dv) = (2usize, 4usize, 3usize, 1usize, 2usize, 128usize, 8usize);
    let mut qv = rng.vec(b * t * hk * dk, 0.25);
    let mut kv = rng.vec(b * t * r * hk * dk, 0.25);
    let mut vv = rng.vec(b * t * r * hv * dv, 0.3);
    let mut av = rng.pos_vec(b * t * hv, 0.5, 0.4);
    let mut bv = rng.pos_vec(b * t * r * hv, 0.1, 0.4);
    let mut sv = rng.vec(b * hv * dv * dk, 0.2);
    for (i, s) in sv.iter_mut().enumerate() {
        match i % 7 {
            0 => *s = -0.0,
            1 => *s = f32::from_bits(0x7fc0_1234), // distinct quiet NaN payload
            2 => *s = f32::from_bits(0x0000_0001), // positive subnormal
            _ => {}
        }
    }
    // Row 0: [real, pad, real, pad] (active -> canonicalizes NaN payload & flushes subnormal);
    // Row 1: [pad, pad, pad, pad] (all-pad -> preserves NaN payload 0x7fc01234, -0.0, subnormal 0x1).
    let mask = vec![0u32, 1, 0, 1, 1, 1, 1, 1];
    for bi in 0..b {
        for ti in 0..t {
            if mask[bi * t + ti] != 0 {
                let q0 = (bi * t + ti) * hk * dk;
                for x in &mut qv[q0..q0 + hk * dk] {
                    *x = f32::NAN;
                }
                let k0 = (bi * t + ti) * r * hk * dk;
                for (j, x) in kv[k0..k0 + r * hk * dk].iter_mut().enumerate() {
                    *x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                }
                let v0 = (bi * t + ti) * r * hv * dv;
                for (j, x) in vv[v0..v0 + r * hv * dv].iter_mut().enumerate() {
                    *x = if j % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
                }
                let a0 = (bi * t + ti) * hv;
                for x in &mut av[a0..a0 + hv] {
                    *x = f32::NAN;
                }
                let b0 = (bi * t + ti) * r * hv;
                for x in &mut bv[b0..b0 + r * hv] {
                    *x = f32::INFINITY;
                }
            }
        }
    }
    let dims = reference::linear_attention::GdpDims { b, t, r, hk, hv, dk, dv };
    let (ref_s, ref_y) = reference::linear_attention::gated_delta_product(&dims, &qv, &kv, &vv, &av, &bv, Some(&mask), &sv);
    let ref_s_bits: Vec<u32> = ref_s.iter().map(|v| v.to_bits()).collect();
    let ref_y_bits: Vec<u32> = ref_y.iter().map(|&v| Dtype::F32.store(v)).collect();
    // Row 1 is all-pad: state must equal s_in bit-for-bit (preserving -0.0) and all y must be +0.0.
    let s_stride = hv * dv * dk;
    let raw_sv_bits: Vec<u32> = sv.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        &ref_s_bits[s_stride..],
        &raw_sv_bits[s_stride..],
        "all-pad row must preserve s_in bitwise incl. NaN payload 0x7fc01234, -0.0, subnormal"
    );
    // Active row 0 had NaN payload 0x7fc01234 at index 1 -> computed store must canonicalize to 0x7fc00000.
    let active_s_canonical: Vec<u32> = ref_s_bits[..s_stride]
        .iter()
        .map(|&bits| Dtype::F32.store(f32::from_bits(bits)))
        .collect();
    assert_eq!(active_s_canonical[1], 0x7fc0_0000u32, "active row must canonicalize NaN");
    let mut expected_s_bits = active_s_canonical;
    expected_s_bits.extend_from_slice(&raw_sv_bits[s_stride..]);
    for bi in 0..b {
        for ti in 0..t {
            if mask[bi * t + ti] != 0 {
                let lo = (bi * t + ti) * hv * dv;
                assert!(ref_y_bits[lo..lo + hv * dv].iter().all(|&u| u == 0.0f32.to_bits()));
            }
        }
    }
    for dev in [Device::Cpu, Device::Gpu] {
        let q = Array::from_slice(&qv, &[b, t, hk, dk], dev).unwrap();
        let k = Array::from_slice(&kv, &[b, t, r, hk, dk], dev).unwrap();
        let v = Array::from_slice(&vv, &[b, t, r, hv, dv], dev).unwrap();
        let a = Array::from_slice(&av, &[b, t, hv], dev).unwrap();
        let be = Array::from_slice(&bv, &[b, t, r, hv], dev).unwrap();
        let s0 = Array::from_slice(&sv, &[b, hv, dv, dk], dev).unwrap();
        let pm = Array::from_indices(&mask, &[b, t], dev).unwrap();
        let (s1, y1) = Array::try_gated_delta_product(&q, &k, &v, &a, &be, &s0, Some(&pm)).unwrap();
        assert_eq!(s1.to_bits().unwrap(), expected_s_bits, "GDP T2 padded state mismatch on {dev:?}");
        assert_eq!(y1.to_bits().unwrap(), ref_y_bits, "GDP T2 padded y mismatch on {dev:?}");

        // Explicit all-pad T=1 case (`gdp_t1_f32_e*`): raw s_in bits preserved verbatim.
        let s_t1_in = vec![f32::from_bits(0x7fc0_1234), -0.0, f32::from_bits(0x0000_0001), 1.5, -2.0, 0.0, f32::from_bits(0x7fc0_beef), f32::from_bits(0x8000_0001)];
        let s_t1_raw: Vec<u32> = s_t1_in.iter().map(|v| v.to_bits()).collect();
        let (st1_out, yt1_out) = Array::try_gated_delta_product(
            &Array::from_slice(&[f32::NAN; 8], &[1, 1, 1, 8], dev).unwrap(),
            &Array::from_slice(&[f32::INFINITY; 24], &[1, 1, 3, 1, 8], dev).unwrap(),
            &Array::from_slice(&[f32::NEG_INFINITY; 3], &[1, 1, 3, 1, 1], dev).unwrap(),
            &Array::from_slice(&[f32::NAN], &[1, 1, 1], dev).unwrap(),
            &Array::from_slice(&[f32::INFINITY; 3], &[1, 1, 3, 1], dev).unwrap(),
            &Array::from_slice(&s_t1_in, &[1, 1, 1, 8], dev).unwrap(),
            Some(&Array::from_indices(&[1u32], &[1, 1], dev).unwrap()),
        )
        .unwrap();
        assert_eq!(st1_out.to_bits().unwrap(), s_t1_raw, "all-pad T=1 must preserve exact s_in bits on {dev:?}");
        assert_eq!(yt1_out.to_bits().unwrap(), vec![0.0f32.to_bits()], "all-pad T=1 y != +0.0 on {dev:?}");
    }

    // Verbatim pinned InvalidArgument refusal strings.
    let z = |sh: &[usize]| Array::scalar(0.0, Device::Cpu).unwrap().try_broadcast_to(sh).unwrap().try_contiguous().unwrap();
    let e_dk = Array::try_gated_delta_product(&z(&[1, 1, 1, 260]), &z(&[1, 1, 3, 1, 260]), &z(&[1, 1, 3, 1, 4]), &z(&[1, 1, 1]), &z(&[1, 1, 3, 1]), &z(&[1, 1, 4, 260]), None).unwrap_err();
    assert_eq!(inner_msg(e_dk), "gdp: k_head_dim 260 exceeds MAX_DK (256)");
    let e_nh = Array::try_gated_delta_product(&z(&[1, 1, 1, 8]), &z(&[1, 1, 0, 1, 8]), &z(&[1, 1, 0, 1, 4]), &z(&[1, 1, 1]), &z(&[1, 1, 0, 1]), &z(&[1, 1, 4, 8]), None).unwrap_err();
    assert_eq!(inner_msg(e_nh), "gdp: num_householder (0) must be >= 1");
    let bad_pm = Array::from_indices(&[0u32, 1], &[1, 2], Device::Cpu).unwrap();
    let e_pm = Array::try_gated_delta_product(&z(&[1, 3, 1, 8]), &z(&[1, 3, 3, 1, 8]), &z(&[1, 3, 3, 1, 4]), &z(&[1, 3, 1]), &z(&[1, 3, 3, 1]), &z(&[1, 1, 4, 8]), Some(&bad_pm)).unwrap_err();
    assert_eq!(inner_msg(e_pm), "gdp: pad_mask shape [1, 2] must match [1, 3]");
}

#[test]
fn fast_gdp_t1_accuracy_pad_invariance_and_layer_steps() {
    let mut rng = Rng::new(0xFA57_6D93);
    // Cover all T1 GDP kernel variants:
    // - vec4_c1_e1 (T <= 4, Dk = 128)
    // - vec4_c2_e1 (T > 4, Dk = 128)
    // - vec4_c1_e2 / c2_e2 (Dk = 256)
    // - scalar fallback (Dk = 66, not divisible by 4)
    let cases: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (1, 1, 3, 2, 2, 128, 64), // Nano decode shape: vec4_c1_e1
        (1, 4, 3, 2, 4, 128, 32), // MTP verify T=4 GQA: vec4_c1_e1
        (2, 8, 3, 2, 4, 128, 17), // Prefill T>4 odd Dv: vec4_c2_e1
        (1, 2, 3, 1, 2, 256, 16), // Dk=256 T<=4: vec4_c1_e2
        (1, 6, 3, 1, 2, 256, 16), // Dk=256 T>4: vec4_c2_e2
        (1, 3, 3, 2, 2, 66, 8),   // Scalar fallback: t1_gdp_f32_e3
    ];
    for &(b, t, r, hk, hv, dk, dv) in cases {
        let qv = rng.vec(b * t * hk * dk, 0.12);
        let kv = rng.vec(b * t * r * hk * dk, 0.12);
        let vv = rng.vec(b * t * r * hv * dv, 0.25);
        let av = rng.pos_vec(b * t * hv, 0.5, 0.45);
        let bv = rng.pos_vec(b * t * r * hv, 0.05, 0.4);
        let sv = rng.vec(b * hv * dv * dk, 0.15);

        let q = Array::from_slice(&qv, &[b, t, hk, dk], Device::Gpu).unwrap();
        let k = Array::from_slice(&kv, &[b, t, r, hk, dk], Device::Gpu).unwrap();
        let v = Array::from_slice(&vv, &[b, t, r, hv, dv], Device::Gpu).unwrap();
        let a = Array::from_slice(&av, &[b, t, hv], Device::Gpu).unwrap();
        let be = Array::from_slice(&bv, &[b, t, r, hv], Device::Gpu).unwrap();
        let s0 = Array::from_slice(&sv, &[b, hv, dv, dk], Device::Gpu).unwrap();

        let (s_t2, y_t2) = Array::try_gated_delta_product(&q, &k, &v, &a, &be, &s0, None).unwrap();
        let (s_t1, y_t1) = Array::try_fast_gated_delta_product(&q, &k, &v, &a, &be, &s0, None).unwrap();
        let (s_t1_b, y_t1_b) = Array::try_fast_gated_delta_product(&q, &k, &v, &a, &be, &s0, None).unwrap();
        assert_eq!(s_t1.to_bits().unwrap(), s_t1_b.to_bits().unwrap(), "T1 GDP repeat determinism (state)");
        assert_eq!(y_t1.to_bits().unwrap(), y_t1_b.to_bits().unwrap(), "T1 GDP repeat determinism (y)");

        assert_finite_close(&s_t1.to_vec().unwrap(), &s_t2.to_vec().unwrap(), 2e-5, 2e-5, &format!("T1 GDP state ({b},{t},{r},{dk},{dv})"));
        assert_finite_close(&y_t1.to_vec().unwrap(), &y_t2.to_vec().unwrap(), 2e-5, 2e-5, &format!("T1 GDP y ({b},{t},{r},{dk},{dv})"));
    }

    // Cover c1/c2 at the dispatch boundary, both vector widths, and the scalar fallback.
    for (t, dk, dv) in [(4, 128, 8), (5, 128, 9), (4, 256, 8), (5, 256, 9), (3, 66, 8)] {
        let (b, r, hk, hv) = (2usize, 3usize, 1usize, 2usize);
        let mut qv = rng.vec(b * t * hk * dk, 0.15);
        let mut kv = rng.vec(b * t * r * hk * dk, 0.15);
        let mut vv = rng.vec(b * t * r * hv * dv, 0.25);
        let mut av = rng.pos_vec(b * t * hv, 0.5, 0.4);
        let mut bv = rng.pos_vec(b * t * r * hv, 0.1, 0.35);
        let mut sv = rng.vec(b * hv * dv * dk, 0.15);
        let s_stride = hv * dv * dk;
        sv[0] = -0.0;
        for (i, s) in sv[s_stride..].iter_mut().enumerate() {
            match i % 7 {
                0 => *s = -0.0,
                1 => *s = f32::from_bits(0x7fc0_1234),
                2 => *s = f32::from_bits(0x0000_0001),
                _ => {}
            }
        }
        let mut mask = vec![0u32; b * t];
        mask[1] = 1; // row 0 interior pad
        mask[t - 1] = 1; // row 0 ends with a pad but must store updated state
        for ti in 0..t {
            mask[t + ti] = 1; // row 1 all-pad
        }
        for bi in 0..b {
            for ti in 0..t {
                if mask[bi * t + ti] != 0 {
                    qv[(bi * t + ti) * hk * dk] = f32::NAN;
                    kv[(bi * t + ti) * r * hk * dk] = f32::INFINITY;
                    vv[(bi * t + ti) * r * hv * dv] = f32::NEG_INFINITY;
                    av[(bi * t + ti) * hv] = f32::NAN;
                    bv[(bi * t + ti) * r * hv] = f32::NAN;
                }
            }
        }
        let q = Array::from_slice(&qv, &[b, t, hk, dk], Device::Gpu).unwrap();
        let k = Array::from_slice(&kv, &[b, t, r, hk, dk], Device::Gpu).unwrap();
        let v = Array::from_slice(&vv, &[b, t, r, hv, dv], Device::Gpu).unwrap();
        let a = Array::from_slice(&av, &[b, t, hv], Device::Gpu).unwrap();
        let be = Array::from_slice(&bv, &[b, t, r, hv], Device::Gpu).unwrap();
        let s0 = Array::from_slice(&sv, &[b, hv, dv, dk], Device::Gpu).unwrap();
        let pm = Array::from_indices(&mask, &[b, t], Device::Gpu).unwrap();
        let (s_t2, _) = Array::try_gated_delta_product(&q, &k, &v, &a, &be, &s0, Some(&pm)).unwrap();
        let (s_t1, y_t1) = Array::try_fast_gated_delta_product(&q, &k, &v, &a, &be, &s0, Some(&pm)).unwrap();
        let s_bits = s_t1.to_bits().unwrap();
        let y_bits = y_t1.to_bits().unwrap();
        assert_finite_close(
            &s_t1.to_vec().unwrap()[..s_stride],
            &s_t2.to_vec().unwrap()[..s_stride],
            2e-5,
            2e-5,
            &format!("T1 GDP active row with trailing pad (T={t}, Dk={dk}, Dv={dv})"),
        );
        assert_eq!(
            &s_bits[s_stride..],
            &sv[s_stride..].iter().map(|v| v.to_bits()).collect::<Vec<_>>()[..],
            "T1 GDP all-pad row (T={t}, Dk={dk}, Dv={dv}) must preserve s_in bitwise incl. NaN payload, -0.0, and subnormal"
        );
        for bi in 0..b {
            for ti in 0..t {
                if mask[bi * t + ti] != 0 {
                    let lo = (bi * t + ti) * hv * dv;
                    assert!(y_bits[lo..lo + hv * dv].iter().all(|&u| u == 0.0f32.to_bits()), "T1 GDP pad y != +0.0");
                }
            }
        }
    }

    // NemoChonkGdpLayer::forward in MatmulImpl::Fast vs Exact (including capture_steps = true).
    let gdp = make_gdp_layer(Device::Gpu);
    let x = Array::from_slice(&rng.vec(4 * 16, 0.35), &[1, 4, 16], Device::Gpu).unwrap();
    let (y_ex, st_ex, steps_ex) = gdp.forward(&x, None, None, MatmulImpl::Exact, true).unwrap();
    let (y_fa, st_fa, steps_fa) = gdp.forward(&x, None, None, MatmulImpl::Fast, true).unwrap();
    assert_eq!(steps_ex.len(), 3);
    assert_eq!(steps_fa.len(), 3);
    assert_finite_close(&y_fa.to_vec().unwrap(), &y_ex.to_vec().unwrap(), 5e-4, 5e-4, "NemoChonkGdpLayer Fast vs Exact y");
    assert_finite_close(&st_fa.s.to_vec().unwrap(), &st_ex.s.to_vec().unwrap(), 5e-4, 5e-4, "NemoChonkGdpLayer Fast vs Exact s");
    for (m, (sf, se)) in steps_fa.iter().zip(&steps_ex).enumerate() {
        assert_finite_close(&sf.s.to_vec().unwrap(), &se.s.to_vec().unwrap(), 5e-4, 5e-4, &format!("GDP capture step {m}"));
    }
}

#[test]
fn t1_moe_mxfp4_clamped_relu2_all_regimes_boundaries_and_q40_q4k_gate() {
    let mut rng = Rng::new(0xC1A4_2E16);
    // All 5 GPU dispatch regimes for MXFP4:
    // 1. qmv: rows=4 < 32
    // 2. bucket_qmv: rows=32 <= E*4 (E=8)
    // 3. mm16: E*4 < rows=40 <= E*32 (E=4)
    // 4. mm32: E*32 < rows=144 <= E*256 (E=2)
    // 5. mm64: rows=520 > E*256 (E=2)
    let regimes: &[(&str, usize, usize, usize, usize, usize)] = &[
        ("qmv", 4, 2, 2, 40, 64),
        ("bucket_qmv", 8, 16, 2, 40, 64),
        ("mm16", 4, 20, 2, 40, 64),
        ("mm32", 2, 72, 2, 40, 64),
        ("mm64", 2, 260, 2, 40, 64),
    ];
    for &(name, e, t, slots, n, k) in regimes {
        let rows = t * slots;
        let w_f32 = rng.vec(e * n * k, 1.8);
        let raw = rustymetal::gguf_quantize::encode(GgmlType::MXFP4, &w_f32, k, 1, None).unwrap();
        let w_gpu = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e, n, k], Device::Gpu).unwrap();
        let xv = rng.vec(rows * k, 1.5);
        let idx_v: Vec<u32> = (0..rows).map(|r| ((r * 5 + r / 3) % e) as u32).collect();
        let idx = Array::from_indices(&idx_v, &[t, slots], Device::Gpu).unwrap();
        let x_base = Array::from_slice(&xv, &[t, slots, k], Device::Gpu).unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = x_base.try_astype(dt).unwrap();
            let fused = x.try_fast_gather_gguf_clamped_relu2(&idx, &w_gpu, DEFAULT_RELU_CLAMP).unwrap();
            let fused2 = x.try_fast_gather_gguf_clamped_relu2(&idx, &w_gpu, DEFAULT_RELU_CLAMP).unwrap();
            assert_eq!(fused.to_bits().unwrap(), fused2.to_bits().unwrap(), "MXFP4 {name} {dt:?} repeat determinism");
            // Reference epilogue on the exact same unrounded F32 T1 matmul sums (single rounding to `dt`):
            // verifies `P.aux == 2u` epilogue matches `ClampedReLU2(16.0)` within <= 8 ULP (F32) /
            // 3*2^-8 (BF16) / 3*2^-11 + 2*2^-24 (F16).
            let plain_f32 = x.try_astype(Dtype::F32).unwrap().try_fast_gather_gguf_matmul(&idx, &w_gpu).unwrap();
            let ref_act = clamped_relu2(&plain_f32, DEFAULT_RELU_CLAMP).unwrap().try_astype(dt).unwrap();
            assert_crelu2_epilogue_tol(
                &fused.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                &ref_act.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
                dt,
                &format!("MXFP4 {name} {dt:?}"),
            );
        }
    }

    // Boundary values in P.aux == 2u: +inf -> 256.0, -inf -> +0.0, -0.0 -> +0.0, NaN -> qNaN, e >= E -> qNaN.
    let (e, n, k) = (2usize, 8usize, 32usize);
    let mut w_pos = vec![0.0f32; e * n * k];
    for i in 0..e * n {
        w_pos[i * k] = 1.0;
    }
    let raw = rustymetal::gguf_quantize::encode(GgmlType::MXFP4, &w_pos, k, 1, None).unwrap();
    let w_gpu = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e, n, k], Device::Gpu).unwrap();
    let mut x_edge = vec![0.0f32; 6 * k];
    x_edge[0] = f32::INFINITY;     // +inf -> 256.0
    x_edge[k] = f32::NEG_INFINITY; // -inf -> +0.0
    x_edge[2 * k] = -0.0;          // -0.0 -> +0.0
    x_edge[3 * k] = f32::NAN;      // NaN -> canonical qNaN (must NOT become 256.0 via minNum)
    x_edge[4 * k] = 500.0;         // large finite -> 256.0
    x_edge[5 * k] = 1.0;           // paired with out-of-range expert id e=99 -> qNaN
    let x_arr = Array::from_slice(&x_edge, &[6, 1, k], Device::Gpu).unwrap();
    let idx_arr = Array::from_indices(&[0u32, 0, 0, 0, 0, 99], &[6, 1], Device::Gpu).unwrap();
    let out_bits = x_arr.try_fast_gather_gguf_clamped_relu2(&idx_arr, &w_gpu, DEFAULT_RELU_CLAMP).unwrap().to_bits().unwrap();
    assert_eq!(out_bits[0], 256.0f32.to_bits(), "+inf must map to 256.0");
    assert_eq!(out_bits[n], 0.0f32.to_bits(), "-inf must map to +0.0");
    assert_eq!(out_bits[2 * n], 0.0f32.to_bits(), "-0.0 must map to +0.0");
    assert_eq!(out_bits[3 * n], 0x7fc0_0000u32, "NaN must map to canonical qNaN");
    assert_eq!(out_bits[4 * n], 256.0f32.to_bits(), "large positive must saturate to 256.0");
    assert_eq!(out_bits[5 * n], 0x7fc0_0000u32, "e >= E must emit canonical qNaN");

    // Verify Q4_0 and Q4_K bypass `use_moe_q40_il` / `use_moe_q4k_il` when `P.aux == 2u`.
    for (gty, fmt, kk) in [(GgmlType::Q4_0, GgufFormat::Q4_0, 64usize), (GgmlType::Q4_K, GgufFormat::Q4K, 256usize)] {
        let wv = rng.vec(4 * 32 * kk, 0.8);
        let rb = rustymetal::gguf_quantize::encode(gty, &wv, kk, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&rb, fmt, &[4, 32, kk], Device::Gpu).unwrap();
        let xg = Array::from_slice(&rng.vec(4 * kk, 0.9), &[2, 2, kk], Device::Gpu).unwrap();
        let ig = Array::from_indices(&[0u32, 1, 2, 3], &[2, 2], Device::Gpu).unwrap();
        let got = xg.try_fast_gather_gguf_clamped_relu2(&ig, &wg, DEFAULT_RELU_CLAMP).unwrap().to_vec().unwrap();
        let plain = xg.try_fast_gather_gguf_matmul(&ig, &wg).unwrap();
        let want = clamped_relu2(&plain, DEFAULT_RELU_CLAMP).unwrap().to_vec().unwrap();
        // `plain` runs interleaved `q40_qmv`/`q4k_qmv` (`p.aux == 0`) while `got` bypasses to
        // generic `t1_moe_gguf_qmv` (`p.aux == 2`), so K-reduction differs by FP32 reassociation.
        assert_finite_close(&got, &want, 1e-5, 1e-5, &format!("{fmt:?} aux==2 gate"));
        assert!(got.iter().all(|&v| (0.0..=256.0).contains(&v)), "{fmt:?} aux==2 must apply ClampedReLU2");
    }

    // Pinned clamp refusal string preserved verbatim.
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = x_arr.try_fast_gather_gguf_clamped_relu2(&idx_arr, &w_gpu, bad).unwrap_err();
        assert_eq!(inner_msg(err), format!("nemochonk: ClampedReLU2 clamp {bad} must be finite and > 0"));
    }

    // Subnormal positive clamp c = f32::from_bits(1) must NOT fuse into P.aux == 2u: with zero
    // matmul sum it must fall back to unfused DAZ softcap_f32 (0 * inf = NaN), matching exact parity.
    let c_sub = f32::from_bits(1);
    let x_zero = Array::from_slice(&vec![0.0f32; k], &[1, 1, k], Device::Gpu).unwrap();
    let idx_zero = Array::from_indices(&[0u32], &[1, 1], Device::Gpu).unwrap();
    let sub_fast = x_zero.try_fast_gather_gguf_clamped_relu2(&idx_zero, &w_gpu, c_sub).unwrap();
    let sub_unfused = clamped_relu2(&x_zero.try_fast_gather_gguf_matmul(&idx_zero, &w_gpu).unwrap(), c_sub).unwrap();
    assert_eq!(sub_fast.to_bits().unwrap(), sub_unfused.to_bits().unwrap(), "subnormal clamp must fall back to unfused");
    assert!(sub_fast.to_bits().unwrap().iter().all(|&b| b == 0x7fc0_0000u32), "subnormal clamp with 0 sum must yield canonical NaN");

    // NemoChonkMoe::forward end-to-end with MXFP4 Experts: Fast (P.aux == 2u) vs Exact (0-ULP GPU==CPU).
    let (d, l_dim, ff, ne, top_k, rows) = (32usize, 32usize, 64usize, 4usize, 2usize, 6usize);
    let router_w = rng.vec(ne * d, 0.3);
    let exp_b = rng.vec(ne, 0.1);
    let ld_w = rng.vec(l_dim * d, 0.3);
    let lu_w = rng.vec(d * l_dim, 0.3);
    let rn_w = rng.pos_vec(l_dim, 0.9, 0.2);
    let up_raw = rustymetal::gguf_quantize::encode(GgmlType::MXFP4, &rng.vec(ne * ff * l_dim, 0.5), l_dim, 1, None).unwrap();
    let dn_raw = rustymetal::gguf_quantize::encode(GgmlType::MXFP4, &rng.vec(ne * l_dim * ff, 0.4), ff, 1, None).unwrap();
    let sh_up = rng.vec(ff * d, 0.25);
    let sh_dn = rng.vec(d * ff, 0.25);
    let cur_v = rng.vec(rows * d, 0.4);
    let sc_v = rng.vec(rows * d, 0.4);

    let build_moe = |dev: Device, dt: Dtype| -> NemoChonkMoe {
        let mk = |v: &[f32], sh: &[usize]| Array::from_slice(v, sh, dev).unwrap().try_astype(dt).unwrap();
        NemoChonkMoe {
            router: Linear::Dense { w: Array::from_slice(&router_w, &[ne, d], dev).unwrap(), bias: None },
            exp_probs_b: Array::from_slice(&exp_b, &[ne], dev).unwrap(),
            latent_down: Linear::Dense { w: mk(&ld_w, &[l_dim, d]), bias: None },
            latent_up: Linear::Dense { w: mk(&lu_w, &[d, l_dim]), bias: None },
            routed_norm: RmsNorm::new(Array::from_slice(&rn_w, &[l_dim], dev).unwrap(), 1e-5),
            up: Experts::Gguf { w: GgufWeight::from_blocks(&up_raw, GgufFormat::MXFP4, &[ne, ff, l_dim], dev).unwrap() },
            down: Experts::Gguf { w: GgufWeight::from_blocks(&dn_raw, GgufFormat::MXFP4, &[ne, l_dim, ff], dev).unwrap() },
            shared_up: Linear::Dense { w: mk(&sh_up, &[ff, d]), bias: None },
            shared_down: Linear::Dense { w: mk(&sh_dn, &[d, ff]), bias: None },
            top_k,
            norm_topk_prob: true,
            scale: 3.16,
            relu_clamp: DEFAULT_RELU_CLAMP,
        }
    };
    for dt in [Dtype::F32, Dtype::BF16] {
        let moe_cpu = build_moe(Device::Cpu, dt);
        let moe_gpu = build_moe(Device::Gpu, dt);
        let cur_c = Array::from_slice(&cur_v, &[rows, d], Device::Cpu).unwrap().try_astype(dt).unwrap();
        let sc_c = Array::from_slice(&sc_v, &[rows, d], Device::Cpu).unwrap().try_astype(dt).unwrap();
        let cur_g = Array::from_slice(&cur_v, &[rows, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let sc_g = Array::from_slice(&sc_v, &[rows, d], Device::Gpu).unwrap().try_astype(dt).unwrap();

        let exact_c = moe_cpu.forward(&cur_c, &sc_c, MatmulImpl::Exact).unwrap();
        let exact_g = moe_gpu.forward(&cur_g, &sc_g, MatmulImpl::Exact).unwrap();
        assert_eq!(exact_g.to_bits().unwrap(), exact_c.to_bits().unwrap(), "NemoChonkMoe MXFP4 Exact GPU==CPU 0-ULP {dt:?}");

        let fast_g = moe_gpu.forward(&cur_g, &sc_g, MatmulImpl::Fast).unwrap();
        let (atol, rtol) = if dt == Dtype::F32 { (2e-3, 2e-3) } else { (6e-2, 4e-2) };
        assert_finite_close(
            &fast_g.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &exact_g.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            atol,
            rtol,
            &format!("NemoChonkMoe MXFP4 Fast vs Exact {dt:?}"),
        );
    }
}

#[test]
fn t1_fp32_dsa_decode_dispatches_mv_kc_m4_m8_f32_zero_half() {
    let mut rng = Rng::new(0xD5A1_0128);
    let (d, d_idx, top_k, offset) = (32usize, 128usize, 64usize, 2048usize);
    let prev_vals = rng.vec(offset * d_idx, 0.2);
    let x_vals = rng.vec(d, 0.25);

    for h_idx in [4usize, 8usize] {
        let wq_v = rng.vec(h_idx * d_idx * d, 0.15);
        let wk_v = rng.vec(d_idx * d, 0.15);
        let wp_v = rng.vec(h_idx * d, 0.15);
        let mk_idx = |dev: Device| -> NemoChonkDsaIndexer {
            NemoChonkDsaIndexer {
                q_input_norm: LayerNorm {
                    weight: Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap(),
                    bias: Array::from_slice(&vec![0.0f32; d], &[d], dev).unwrap(),
                    eps: 1e-6,
                },
                k_norm: LayerNorm {
                    weight: Array::from_slice(&vec![1.0f32; d_idx], &[d_idx], dev).unwrap(),
                    bias: Array::from_slice(&vec![0.0f32; d_idx], &[d_idx], dev).unwrap(),
                    eps: 1e-6,
                },
                wq_b: Linear::Dense { w: Array::from_slice(&wq_v, &[h_idx * d_idx, d], dev).unwrap(), bias: None },
                wk: Linear::Dense { w: Array::from_slice(&wk_v, &[d_idx, d], dev).unwrap(), bias: None },
                weights_proj: Linear::Dense { w: Array::from_slice(&wp_v, &[h_idx, d], dev).unwrap(), bias: None },
                num_heads: h_idx,
                head_dim: d_idx,
                top_k,
            }
        };
        let idx = mk_idx(Device::Gpu);
        let prev_k = Array::from_slice(&prev_vals, &[1, offset, d_idx], Device::Gpu).unwrap();
        let x = Array::from_slice(&x_vals, &[1, 1, d], Device::Gpu).unwrap();
        let cfg = rustymetal::kvcache::KvCacheConfig::default();

        let (sel_ex, _) = idx.select_keys(&x, Some(&prev_k), Some(&cfg), offset, MatmulImpl::Exact).unwrap();
        let (sel_fa, _) = idx.select_keys(&x, Some(&prev_k), Some(&cfg), offset, MatmulImpl::Fast).unwrap();
        let (ex_k, ex_c) = match sel_ex {
            QsaSelection::Gathered { key_idx, counts, .. } => (key_idx.to_bits().unwrap(), counts.to_bits().unwrap()),
            QsaSelection::AllCausal => panic!("expected Gathered for t_k={} > top_k={top_k}", offset + 1),
        };
        let (fa_k, fa_c) = match sel_fa {
            QsaSelection::Gathered { key_idx, counts, .. } => (key_idx.to_bits().unwrap(), counts.to_bits().unwrap()),
            QsaSelection::AllCausal => panic!("expected Gathered"),
        };
        assert_eq!(fa_c, ex_c, "DSA decode Fast vs Exact counts mismatch (H_idx={h_idx})");
        // FP32 scores match to within FP32 rounding, so top-64 selected key sets must overlap >= 95%.
        let overlap = fa_k.iter().filter(|id| ex_k.contains(id)).count();
        assert!(
            overlap >= top_k - 2,
            "DSA decode Fast (t1_dense_mv_kc_m{h_idx}_f32) vs Exact overlap too low: {overlap}/{top_k}"
        );
    }
}

#[test]
fn aligned_lm_head_q4k_and_q8_decode_and_verify() {
    // Keep the real vocabulary and K alignment with one super-block per row.
    // Constant rows and one active input lane give an exact, nonzero oracle for both schedules.
    let (n, k) = (262_144, 256);
    let mut x = vec![0.0; 4 * k];
    for (row, vals) in x.chunks_exact_mut(k).enumerate() {
        vals[0] = (row + 1) as f32;
    }
    for (format, decode, verify) in [
        (GgufFormat::Q4K, "t1_gguf_q4k_qmv_nr6_sg2_f32", "t1_gguf_qmv_m4_q4_k_f32"),
        (GgufFormat::Q8_0, "t1_gguf_q80_qmv_nr3_sg4_f32", "t1_gguf_qmv_m4_q8_0_f32"),
    ] {
        let ctx = rustymetal::context().unwrap();
        ctx.pipeline(decode).unwrap();
        ctx.pipeline(verify).unwrap();
        let a = reference::gguf_quant::quantize(format, &[1.0; 256], None).unwrap();
        let b = reference::gguf_quant::quantize(format, &[-1.0; 256], None).unwrap();
        let raw: Vec<_> = (0..n).flat_map(|i| if i % 2 == 0 { &a } else { &b }).copied().collect();
        let w = GgufWeight::from_blocks(&raw, format, &[n, k], Device::Gpu).unwrap();
        for m in [1, 4] {
            let x = Array::from_slice(&x[..m * k], &[m, k], Device::Gpu).unwrap();
            let exact = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
            let fast = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
            assert!(exact[0] > 0.0 && exact[1] < 0.0);
            reference::check::assert_max_diff_le(&fast, &exact, 1e-5, &format!("{format:?}, M={m}"));
        }
    }
}
