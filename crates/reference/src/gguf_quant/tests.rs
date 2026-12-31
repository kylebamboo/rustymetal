use super::*;
use crate::gguf::{dequant_f32, repack, scale_min_k4};
use crate::rng::Rng;

const ALL: [GgufFormat; 5] = [GgufFormat::Q8_0, GgufFormat::Q4K, GgufFormat::Q6K, GgufFormat::Q5_0, GgufFormat::Q5K];
/// The formats with a scale search (sub-block grids).
const GRIDDED: [GgufFormat; 4] = [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K, GgufFormat::Q5_0];

/// Dequantise with the pinned (contract) decoder.
fn dequant(fmt: GgufFormat, raw: &[u8], k: usize) -> Vec<f32> {
    let p = repack(fmt, raw, 1, k).unwrap();
    (0..k).map(|i| dequant_f32(fmt, &p, k, 0, i)).collect()
}

fn q(fmt: GgufFormat, x: &[f32]) -> Vec<u8> {
    quantize(fmt, x, None).unwrap()
}

#[test]
fn constants() {
    assert_eq!(GROUP_MAX_EPS.to_bits(), 0x2690_1d7d); // C 1e-15f
    assert_eq!(TENTH.to_bits(), 0x3dcc_cccd); // C 0.1f
    // nearest_int rounds half to even on its domain, like rint
    for v in [0.5f32, 1.5, 2.5, -0.5, -1.5, 7.49, -7.51, 4_194_303.0, -4_194_303.0, 1e-30] {
        assert_eq!(nearest_int(v), crate::ops::rint(v) as i32, "{v}");
    }
}

/// The two candidate-grid sites that the GGUF reference's build fuses give the same iscale numerators
/// fused or not, for every grid index: unfusing them is an equivalent form, not a mutant
/// (it survives every byte-level test, as this predicts).
#[test]
fn candidate_grids_do_not_depend_on_fusion() {
    for is in 0..=20 {
        let i = is as f32;
        assert_eq!(add(fma(i, TENTH, -1.0), 15.0), add(add(mul(i, TENTH), -1.0), 15.0), "q4_K {is}");
    }
    for is in -9..=9 {
        let i = is as f32;
        assert_eq!(fma(i, TENTH, 32.0), add(mul(i, TENTH), 32.0), "q6_K {is}");
    }
    // but the fused rmin + rdelta*is alone does differ (is = 7, 9): the + 15 absorbs it
    assert_ne!(fma(7.0, TENTH, -1.0), add(mul(7.0, TENTH), -1.0));
}

#[test]
fn zero_rows_are_zero_bytes() {
    for fmt in ALL {
        let k = fmt.block_elems() * 2;
        let mut zero = vec![0u8; k / fmt.block_elems() * fmt.block_bytes()];
        if fmt == GgufFormat::Q5_0 {
            // d = 0 / -16 = -0 (f16 0x8000) and every quant trunc(0 + 16.5) = 16: qh all ones
            for blk in zero.chunks_mut(22) {
                blk[..6].copy_from_slice(&[0x00, 0x80, 0xff, 0xff, 0xff, 0xff]);
            }
        }
        assert_eq!(q(fmt, &vec![0.0; k]), zero, "{fmt:?}");
        assert!(dequant(fmt, &zero, k).iter().all(|&v| v == 0.0), "{fmt:?}");
        // -0 alone is zero too
        assert_eq!(q(fmt, &vec![-0.0; k]), q(fmt, &vec![0.0; k]), "{fmt:?}");
        // subnormals are kept (IEEE, as llama.cpp computes): they quantise without error; their
        // bytes are llama.cpp's (ignored tests/gguf_quant_reference.rs::subnormal_rows_match_ggml)
        let tiny: Vec<f32> = (0..k).map(|i| if i % 2 == 0 { -0.0 } else { f32::from_bits(1 + i as u32) * if i % 4 == 1 { -1.0 } else { 1.0 } }).collect();
        assert!(quantize(fmt, &tiny, None).is_ok(), "{fmt:?}");
    }
}

#[test]
fn q8_0_known_blocks() {
    // amax 127: d = 1 exactly, id = 1; roundf ties go away from zero
    let mut x = [0.0f32; 32];
    x[..9].copy_from_slice(&[127.0, -127.0, 2.5, -2.5, 0.5, -0.5, 1.5, 3.5, 1e-40]);
    let mut want = vec![0x00, 0x3c];
    want.extend([127i8, -127, 3, -3, 1, -1, 2, 4].map(|v| v as u8));
    want.extend([0u8; 24]);
    assert_eq!(q(GgufFormat::Q8_0, &x), want);
    // constant 1: d = 1/127 -> f16 0x2008, q = 127; a single spike: only that q is nonzero
    let mut want = vec![0x08, 0x20];
    want.extend([127u8; 32]);
    assert_eq!(q(GgufFormat::Q8_0, &[1.0; 32]), want);
    let mut spike = [0.0f32; 32];
    spike[5] = -5.0;
    let b = q(GgufFormat::Q8_0, &spike);
    assert_eq!(u16::from_le_bytes([b[0], b[1]]), f32_to_f16(5.0 / 127.0));
    assert!(b[2..].iter().enumerate().all(|(i, &v)| v == if i == 5 { (-127i8) as u8 } else { 0 }));
    // the largest representable block (d just below f16 max), then one past it
    assert!(quantize_q8_0(&[65504.0 * 127.0; 32], None).is_ok());
    assert!(quantize_q8_0(&[65520.0 * 127.0; 32], None).unwrap_err().contains("not representable"));
}

#[test]
fn q4_k_known_blocks() {
    // constant 1.0: every sub-block has min 0 (clamped), max 1, all L = 15, scale 1/15
    // (no search candidate beats it), mins -0 -> lm 0 and dmin 0
    let b = q(GgufFormat::Q4K, &[1.0; 256]);
    let d = f32_to_f16(div(div(1.0, 15.0), 63.0));
    assert_eq!(&b[..4], &[d.to_le_bytes()[0], d.to_le_bytes()[1], 0, 0]);
    assert_eq!(&b[4..16], &[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0x0f, 0x0f, 0x0f, 0x0f]);
    assert!(b[16..].iter().all(|&v| v == 0xff));
    let s: [u8; 12] = b[4..16].try_into().unwrap();
    assert!((0..8).all(|j| scale_min_k4(j, &s) == (63, 0)));
    // constant -1.0: min == max -> scale 0, the_min 1: d = 0, all L = 0, dmin = f16(1/63)
    let b = q(GgufFormat::Q4K, &[-1.0; 256]);
    let dmin = f32_to_f16(div(1.0, 63.0));
    assert_eq!(&b[..4], &[0, 0, dmin.to_le_bytes()[0], dmin.to_le_bytes()[1]]);
    assert_eq!(&b[4..16], &[0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xf0, 0xf0, 0xf0, 0xf0]);
    assert!(b[16..].iter().all(|&v| v == 0));
    assert!(dequant(GgufFormat::Q4K, &b, 256).iter().all(|&w| w == -mul(f16_to_f32(dmin), 63.0)));
    // a single spike in sub-block 2: other sub-blocks dequantise to exact zeros
    let mut x = [0.0f32; 256];
    x[70] = 0.75;
    let b = q(GgufFormat::Q4K, &x);
    let s: [u8; 12] = b[4..16].try_into().unwrap();
    assert_eq!((0..8).map(|j| scale_min_k4(j, &s)).collect::<Vec<_>>(), [(0, 0), (0, 0), (63, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]);
    let w = dequant(GgufFormat::Q4K, &b, 256);
    assert!(w.iter().enumerate().all(|(i, &v)| (i == 70) == (v != 0.0)));
    assert!((w[70] - 0.75).abs() <= 0.75 / 15.0 / 2.0 * 1.01, "{}", w[70]);
}

#[test]
fn q6_k_known_blocks() {
    // constant 1.0 (hand-worked): make_qx gives -1/32 (no candidate is strictly better),
    // iscale = 4096, d = 2^-12 (0x0c00), every scale -128, every L = 0: exact reconstruction
    let b = q(GgufFormat::Q6K, &[1.0; 256]);
    let mut want = vec![0u8; 192];
    want.extend([0x80u8; 16]);
    want.extend([0x00, 0x0c]);
    assert_eq!(b, want);
    assert!(dequant(GgufFormat::Q6K, &b, 256).iter().all(|&w| w == 1.0));
    // A zero block followed by the pinned non-zero block uses two full format strides.
    let fmt = GgufFormat::Q6K;
    let mut row = vec![0.0; fmt.block_elems()];
    row.extend([1.0; 256]);
    let mut expected = vec![0; fmt.block_bytes()];
    expected.extend(want);
    assert_eq!(expected.len(), 2 * fmt.block_bytes());
    assert_eq!(q(fmt, &row), expected);
    // a single spike at element 0: sub-block 0 scale -128 with L = 0 at the spike and 32
    // (q - 32 = 0) elsewhere; the other sub-blocks have scale 0 and keep make_qx's L = 0
    let mut x = [0.0f32; 256];
    x[0] = 1.0;
    let b = q(GgufFormat::Q6K, &x);
    let mut want = vec![0u8; 128];
    want.extend((0..64).map(|l| if (1..16).contains(&l) { 2u8 } else { 0 }));
    want.push(0x80);
    want.extend([0u8; 15]);
    want.extend([0x00, 0x0c]);
    assert_eq!(b, want);
    let w = dequant(GgufFormat::Q6K, &b, 256);
    assert!(w[0] == 1.0 && w[1..].iter().all(|&v| v == 0.0));
    // +-max: a sub-block holding both signs of its largest magnitude
    let mut x = [0.0f32; 256];
    x[..4].copy_from_slice(&[-3.0, 3.0, 1.0, -1.0]);
    let w = dequant(GgufFormat::Q6K, &q(GgufFormat::Q6K, &x), 256);
    assert!((w[0] + 3.0).abs() < 0.1 && (w[1] - 3.0).abs() < 0.2, "{:?}", &w[..4]);
}

#[test]
fn non_finite_and_bad_shapes_are_errors() {
    for fmt in ALL {
        let k = fmt.block_elems();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = vec![0.5; 2 * k];
            x[k + 3] = bad;
            let e = quantize(fmt, &x, None).unwrap_err();
            assert!(e.contains("not finite") && e.contains(&format!("index {}", k + 3)), "{e}");
        }
        assert!(quantize(fmt, &vec![0.0; k + 1], None).is_err());
        assert!(quantize(fmt, &[], None).unwrap().is_empty());
        // the largest finite inputs: an error (f16 scale overflow), never garbage
        assert!(quantize(fmt, &vec![f32::MAX; k], None).is_err(), "{fmt:?}");
        assert!(quantize(fmt, &vec![-f32::MAX; k], None).is_err(), "{fmt:?}");
        // importance weights: length and finiteness checked
        let x = vec![0.5; k];
        assert!(quantize(fmt, &x, Some(&[1.0])).is_err());
        assert!(quantize(fmt, &x, Some(&vec![1.0; k])).is_ok());
        if fmt != GgufFormat::Q8_0 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut w = vec![1.0; k];
                w[7] = bad;
                let e = quantize(fmt, &x, Some(&w)).unwrap_err();
                assert!(e.contains("weight") && e.contains("index 7") && e.contains("not finite"), "{fmt:?} {bad}: {e}");
            }
        }
    }
    // Every non-Q8_0 format rejects strictly negative weights, keeps -Inf as "not finite",
    // and accepts -0.0 bit-identically to +0.0; Q8_0 ignores weights (including negative).
    const ALL_NON_Q8_0: [GgufFormat; 20] = [
        GgufFormat::Q4_0,
        GgufFormat::Q4_1,
        GgufFormat::Q5_0,
        GgufFormat::Q5_1,
        GgufFormat::Q2K,
        GgufFormat::Q3K,
        GgufFormat::Q4K,
        GgufFormat::Q5K,
        GgufFormat::Q6K,
        GgufFormat::IQ4NL,
        GgufFormat::IQ4XS,
        GgufFormat::IQ3XXS,
        GgufFormat::IQ3S,
        GgufFormat::MXFP4,
        GgufFormat::NVFP4,
        GgufFormat::Q1_0,
        GgufFormat::Q2_0,
        GgufFormat::PTQ1_0,
        GgufFormat::TQ1_0,
        GgufFormat::TQ2_0,
    ];
    for fmt in ALL_NON_Q8_0 {
        let k = fmt.block_elems();
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        for bad in [-1.0f32, -f32::MIN_POSITIVE] {
            let mut w = vec![1.0; k];
            w[7] = bad;
            let e = quantize(fmt, &x, Some(&w)).unwrap_err();
            assert_eq!(e, format!("{}: weight {bad} at index 7 is negative", fmt.name()), "{fmt:?}");
        }
        let mut w_ninf = vec![1.0; k];
        w_ninf[7] = f32::NEG_INFINITY;
        let e = quantize(fmt, &x, Some(&w_ninf)).unwrap_err();
        assert!(e.contains("weight") && e.contains("index 7") && e.contains("not finite"), "{fmt:?} -inf: {e}");
        let mut w_pz = vec![1.0; k];
        w_pz[7] = 0.0;
        let mut w_nz = vec![1.0; k];
        w_nz[7] = -0.0;
        assert_eq!(quantize(fmt, &x, Some(&w_nz)).unwrap(), quantize(fmt, &x, Some(&w_pz)).unwrap(), "{fmt:?} -0.0");
    }
    let mut w_q8 = vec![1.0f32; 32];
    w_q8[7] = -1.0;
    assert_eq!(quantize(GgufFormat::Q8_0, &[0.5; 32], Some(&w_q8)).unwrap(), quantize(GgufFormat::Q8_0, &[0.5; 32], None).unwrap());
}

/// Importance weights for `rows(..)`: an imatrix-like per-column profile (positive, spread
/// over decades, a few zero columns), repeated for every row of 256.
fn weights_for(x: &[f32], seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let col: Vec<f32> = (0..256).map(|c| if c % 61 == 7 { 0.0 } else { mul(r.uniform(0.01, 1.0), r.uniform(0.01, 1.0)) * [1e-3f32, 1.0, 40.0][c % 3] }).collect();
    (0..x.len()).map(|i| col[i % 256]).collect()
}

/// Q8_0 ignores weights; Q6_K with the weights `x^2` is the unweighted Q6_K (the GGUF reference's
/// `make_qx_quants` uses `x*x` exactly when it has no weights).
#[test]
fn weights_identities() {
    let x = rows(13, 32);
    let w = weights_for(&x, 1);
    assert_eq!(quantize(GgufFormat::Q8_0, &x, Some(&w)).unwrap(), q(GgufFormat::Q8_0, &x));
    let x2: Vec<f32> = x.iter().map(|&v| mul(v, v)).collect();
    assert_eq!(quantize(GgufFormat::Q6K, &x, Some(&x2)).unwrap(), q(GgufFormat::Q6K, &x));
    // the weights matter for both k-quants
    for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
        assert_ne!(quantize(fmt, &x, Some(&w)).unwrap(), q(fmt, &x), "{fmt:?}");
    }
}

/// Subnormal weights read as zero (DAZ), as subnormal inputs do.
#[test]
/// Subnormal weights are kept (IEEE) but negligible next to the normal ones here.
fn subnormal_weights_are_negligible() {
    let x = rows(19, 4);
    let mut w = weights_for(&x, 3);
    let mut wz = w.clone();
    for i in (0..w.len()).step_by(3) {
        w[i] = f32::from_bits(1 + i as u32);
        wz[i] = 0.0;
    }
    for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
        assert_eq!(quantize(fmt, &x, Some(&w)).unwrap(), quantize(fmt, &x, Some(&wz)).unwrap(), "{fmt:?}");
    }
}

#[test]
fn q5_known_blocks() {
    // Q5_0: max -16 gives d = 1 (f16 0x3c00), id = 1, q = trunc(x + 16.5) = x + 16 for the
    // integers -16..=15; the fifth bits go to qh
    let x: Vec<f32> = (0..32).map(|i| (i as f32) - 16.0).collect();
    let b = q(GgufFormat::Q5_0, &x);
    assert_eq!(&b[..2], &[0x00, 0x3c]);
    assert_eq!(u32::from_le_bytes(b[2..6].try_into().unwrap()), 0xffff_0000);
    assert!((0..16).all(|j| b[6 + j] == (j as u8) | ((j as u8) << 4)), "{:?}", &b[6..]);
    assert_eq!(dequant(GgufFormat::Q5_0, &b, 32), x);
    // the first of equal magnitudes sets the sign: +2 first gives d = -1/8
    let mut y = [0.0f32; 32];
    (y[3], y[9]) = (2.0, -2.0);
    let b = q(GgufFormat::Q5_0, &y);
    assert_eq!(u16::from_le_bytes([b[0], b[1]]), f32_to_f16(-0.125));
    let w = dequant(GgufFormat::Q5_0, &b, 32);
    assert!(w[3] == 2.0 && (w[9] + 2.0).abs() <= 0.125, "{w:?}");
    // Q5_K constant 1.0: L = 31 everywhere, all fifth bits set, exact reconstruction
    let b = q(GgufFormat::Q5K, &[1.0; 256]);
    assert!(b[16..48].iter().all(|&h| h == 0xff), "qh {:?}", &b[16..48]);
    assert!(b[48..].iter().all(|&v| v == 0xff));
    assert!(dequant(GgufFormat::Q5K, &b, 256).iter().all(|&v| (v - 1.0).abs() < 1e-3));
}

#[test]
fn weighted_known_blocks() {
    // zeros stay zero bytes with any weights
    for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
        assert_eq!(quantize(fmt, &[0.0; 256], Some(&[1.0; 256])).unwrap(), q(fmt, &[0.0; 256]), "{fmt:?}");
    }
    // Q4_K constant 1.0, uniform weights: make_qkx3 gives scale 1/15, min 0 for every
    // sub-block (the search finds nothing strictly better), make_qp gives code 63 from
    // iscale 63/(1/15), and every L is 15: exact reconstruction as in the plain path
    let b = quantize(GgufFormat::Q4K, &[1.0; 256], Some(&[1.0; 256])).unwrap();
    let s: [u8; 12] = b[4..16].try_into().unwrap();
    assert!((0..8).all(|j| scale_min_k4(j, &s) == (63, 0)), "{s:?}");
    assert!(b[16..].iter().all(|&v| v == 0xff));
    assert!(dequant(GgufFormat::Q4K, &b, 256).iter().all(|&v| (v - 1.0).abs() < 1e-3), "{:?}", &dequant(GgufFormat::Q4K, &b, 256)[..4]);
    // Q6_K constant 1.0 with any uniform weights: the same bytes as the plain path (the
    // search is scale-invariant in w)
    assert_eq!(quantize(GgufFormat::Q6K, &[1.0; 256], Some(&[3.0; 256])).unwrap(), q(GgufFormat::Q6K, &[1.0; 256]));
}

/// Weighted Q4_K and Q6_K still put every value on the nearest point of its sub-block's
/// grid (the weights move the grid, not the final rounding), and stay deterministic and
/// row-separable.
#[test]
fn weighted_round_trip_is_nearest_grid_point() {
    let x = rows(17, 64);
    let w = weights_for(&x, 2);
    for fmt in GRIDDED {
        if fmt == GgufFormat::Q5_0 {
            continue; // weighted Q5_0's sigma2 is per row: not separable (pinned in the harness test)
        }
        let raw = quantize(fmt, &x, Some(&w)).unwrap();
        assert_eq!(raw, quantize(fmt, &x, Some(&w)).unwrap());
        let per: Vec<u8> = x.chunks(256).zip(w.chunks(256)).flat_map(|(r, wr)| quantize(fmt, r, Some(wr)).unwrap()).collect();
        assert_eq!(raw, per, "{fmt:?}");
        let p = repack(fmt, &raw, 1, x.len()).unwrap();
        let (sub, qmax) = sub_qmax(fmt);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (i, &xv) in x.iter().enumerate() {
            let wv = dequant_f32(fmt, &p, x.len(), 0, i) as f64;
            let blk = &raw[(i / 256) * fmt.block_bytes()..][..fmt.block_bytes()];
            let (step, a) = grid(fmt, blk, (i % 256) / sub);
            let mut best = f64::INFINITY;
            for qq in 0..=qmax {
                let d = (xv as f64 - (a + step * qq as f64)).abs();
                assert!(d.is_finite(), "{fmt:?} element {i}: non-finite grid distance");
                if d < best { best = d; }
            }
            let e = (xv as f64 - wv).abs();
            assert!(e <= best + step.abs() * 1e-6 + 1e-30, "{fmt:?} element {i}: |{xv} - {wv}| = {e}, nearest {best}");
            // the weighted error the imatrix path minimises
            num += w[i] as f64 * e * e;
            den += w[i] as f64 * (xv as f64).powi(2);
        }
        let rms = (num / den).sqrt();
        assert!(rms < rms_bound(fmt), "{fmt:?} weighted relative RMS error {rms}");
    }
}

/// Rows of Gaussian-like values with outliers and both signs, at several scales.
fn rows(seed: u64, n: usize) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut v = Vec::with_capacity(n * 256);
    for i in 0..n {
        let s = [1e-3f32, 0.05, 1.0, 300.0][i % 4];
        for _ in 0..256 {
            let mut g = (0..4).fold(0.0f32, |a, _| add(a, r.uniform(-1.0, 1.0)));
            if r.next_u32().is_multiple_of(50) {
                g = mul(g, 12.0);
            }
            v.push(mul(g, s));
        }
    }
    v
}

#[test]
fn deterministic() {
    let x = rows(3, 64);
    for fmt in ALL {
        let a = q(fmt, &x);
        assert_eq!(a, q(fmt, &x), "{fmt:?}");
        // blocks are independent: one row at a time gives the same bytes
        let per: Vec<u8> = x.chunks(256).flat_map(|r| q(fmt, r)).collect();
        assert_eq!(a, per, "{fmt:?}");
    }
}

/// Q8_0: |x - w| <= d/2 + 127 |d - d16| (d = amax/127 unrounded; the second term is the f16
/// rounding of the stored scale), up to f32 rounding.
#[test]
fn q8_0_round_trip_bound() {
    let x = rows(11, 64);
    let w = dequant(GgufFormat::Q8_0, &q(GgufFormat::Q8_0, &x), x.len());
    let mut worst = 0.0f64;
    for (b, (xb, wb)) in x.chunks(32).zip(w.chunks(32)).enumerate() {
        let amax = crate::check::max_finite_f32(xb.iter().map(|v| v.abs())) as f64;
        let d = amax / 127.0;
        let d16 = f16_to_f32(f32_to_f16(div(amax as f32, 127.0))) as f64;
        let bound = 0.5 * d + 127.0 * (d - d16).abs();
        for (&xv, &wv) in xb.iter().zip(wb) {
            let e = (xv as f64 - wv as f64).abs();
            assert!(e <= bound * (1.0 + 1e-6), "block {b}: |{xv} - {wv}| = {e} > {bound}");
            if d >= 2f64.powi(-14) {
                worst = worst.max(e / d); // normal f16 d: |d - d16| <= d * 2^-11
            }
        }
    }
    assert!(worst <= 0.5 + 127.0 / 2048.0 + 1e-6, "{worst}"); // <= d (1/2 + 127 * 2^-11)
}

/// Q4_K and Q6_K: every element's code is the nearest point of its sub-block's grid
/// (`d*sc*q - dmin*m` over q in 0..=15, or `d*sc*(q - 32)` over q in 0..=63), up to the
/// rounding of the division that picks it: |x - w| <= min_q |x - grid(q)| + step * 2^-20.
/// Hence |x - w| <= step / 2 for x inside the grid's range.
#[test]
fn k_quant_round_trip_is_nearest_grid_point() {
    let x = rows(5, 64);
    for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
        let raw = q(fmt, &x);
        let p = repack(fmt, &raw, 1, x.len()).unwrap();
        let (sub, qmax) = sub_qmax(fmt);
        let mut rel = (0.0f64, 0.0f64);
        for (i, &xv) in x.iter().enumerate() {
            let w = dequant_f32(fmt, &p, x.len(), 0, i) as f64;
            // the grid from two decoded points of the same sub-block: grid(q) = a + step*q
            let blk = &raw[(i / 256) * fmt.block_bytes()..][..fmt.block_bytes()];
            let (step, a) = grid(fmt, blk, (i % 256) / sub);
            let mut best = f64::INFINITY;
            for qq in 0..=qmax {
                let d = (xv as f64 - (a + step * qq as f64)).abs();
                assert!(d.is_finite(), "{fmt:?} element {i}: non-finite grid distance");
                if d < best { best = d; }
            }
            let e = (xv as f64 - w).abs();
            assert!(e <= best + step.abs() * 1e-6 + 1e-30, "{fmt:?} element {i}: |{xv} - {w}| = {e}, nearest {best}");
            rel = (rel.0 + e * e, rel.1 + (xv as f64).powi(2));
        }
        let rms = (rel.0 / rel.1).sqrt();
        assert!(rms < rms_bound(fmt), "{fmt:?} relative RMS error {rms}");
    }
}

/// (sub-block length, largest quant) of a gridded format.
fn sub_qmax(fmt: GgufFormat) -> (usize, i32) {
    match fmt {
        GgufFormat::Q4K => (32, 15),
        GgufFormat::Q5K | GgufFormat::Q5_0 => (32, 31),
        _ => (16, 63),
    }
}

fn rms_bound(fmt: GgufFormat) -> f64 {
    match fmt {
        GgufFormat::Q4K => 0.12,
        GgufFormat::Q5K | GgufFormat::Q5_0 => 0.07,
        _ => 0.05,
    }
}

/// (step, offset) of sub-block j's dequantisation grid, decoded from the raw block bytes.
fn grid(fmt: GgufFormat, blk: &[u8], j: usize) -> (f64, f64) {
    if fmt == GgufFormat::Q5_0 {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        (d, -16.0 * d)
    } else if fmt == GgufFormat::Q4K || fmt == GgufFormat::Q5K {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let (sc, m) = scale_min_k4(j, blk[4..16].try_into().unwrap());
        (d * sc as f64, -dmin * m as f64)
    } else {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
        let s = d * (blk[192 + j] as i8) as f64;
        (s, -32.0 * s)
    }
}

#[test]
fn mxfp4_round_trip() {
    use crate::gguf::KVALUES_MXFP4;
    let fmt = GgufFormat::MXFP4;
    // exactly representable rows (E2M1 * 2^s, amax 6 * 2^s) survive bit-exactly
    for s in [-20i32, -3, 0, 5, 40] {
        let mut row: Vec<f32> = (0..64).map(|i| KVALUES_MXFP4[(i * 7) % 16] as f32 * 0.5 * 2f32.powi(s)).collect();
        row[3] = 6.0 * 2f32.powi(s);
        row[35] = -6.0 * 2f32.powi(s);
        let raw = quantize(fmt, &row, None).unwrap();
        assert_eq!(raw.len(), 2 * 17);
        let p = repack(fmt, &raw, 1, 64).unwrap();
        for (k, &x) in row.iter().enumerate() {
            assert_eq!(dequant_f32(fmt, &p, 64, 0, k), x, "s {s} k {k}");
        }
    }
    // random rows: every value decodes to its nearest grid point of the block's scale, and the
    // relative RMS error is that of a 4-bit float grid
    let mut r = Rng::new(0x3f4);
    let row: Vec<f32> = (0..32 * 64).map(|_| r.uniform(-1.0, 1.0) * 2f32.powi((r.next_u32() % 9) as i32 - 4)).collect();
    let raw = quantize(fmt, &row, None).unwrap();
    let p = repack(fmt, &raw, 1, row.len()).unwrap();
    let (mut num, mut den) = (0f64, 0f64);
    for (k, &x) in row.iter().enumerate() {
        let w = dequant_f32(fmt, &p, row.len(), 0, k);
        let d = f32::from_bits(crate::gguf::e8m0_to_f32_half_bits(raw[17 * (k / 32)])) as f64;
        let mut best = f64::INFINITY;
        for &q in &KVALUES_MXFP4 {
            let dist = (q as f64 * d - x as f64).abs();
            assert!(dist.is_finite(), "k {k}: non-finite grid distance");
            if dist < best { best = dist; }
        }
        assert_eq!((w as f64 - x as f64).abs(), best, "k {k}");
        num += (w as f64 - x as f64).powi(2);
        den += (x as f64).powi(2);
    }
    // (the OCP shared exponent floor(log2(amax)) - 2 clips magnitudes in [6, 8) * 2^s to 6 * 2^s)
    assert!((num / den).sqrt() < 0.16, "relative RMS {}", (num / den).sqrt());
    assert_eq!(quantize(fmt, &[0.0; 32], None).unwrap()[0], 0, "all-zero block: e = 0");
    assert!(quantize(fmt, &[1.0; 31], None).is_err());
}

/// `quantize_mxfp4` == the GGUF reference's `ggml_quantize_chunk(GGML_TYPE_MXFP4, ...)` (Homebrew
/// ggml 1.3.0, run once offline on these values): FNV-1a of the block bytes.
#[test]
fn mxfp4_matches_pinned_reference_quantize() {
    let x: Vec<f32> = (0..32 * 256).map(|i: i64| (((i * 7919) % 2001 - 1000) as f64 / 37.0 * 2f64.powi(((i / 32) % 9 - 4) as i32)) as f32).collect();
    let raw = quantize(GgufFormat::MXFP4, &x, None).unwrap();
    let h = raw.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    assert_eq!((raw.len(), h), (4352, 0xca9b_b33e_b7be_46c6));
}

/// Q4_1 and Q5_1 == the GGUF reference's `ggml_quantize_chunk` (Homebrew ggml 1.3.0, run once
/// offline on these values; weighted: one imatrix row repeated for the 8 rows): FNV-1a of the bytes.
#[test]
fn q4_1_and_q5_1_match_pinned_reference_quantize() {
    let (nr, npr) = (8usize, 256usize);
    let x: Vec<f32> = (0..(nr * npr) as i64).map(|i| (((i * 7919) % 2001 - 1000) as f64 / 37.0 * 2f64.powi(((i / 32) % 9 - 4) as i32)) as f32).collect();
    let w: Vec<f32> = (0..npr).map(|j| (1.0 + ((j * 31) % 17) as f64 / 8.0) as f32).collect();
    let fnv = |raw: &[u8]| raw.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    for (fmt, plain, weighted) in [
        (GgufFormat::Q4_1, 0x075c_4a69_9e94_3baau64, 0xb034_8a80_2b6c_229du64),
        (GgufFormat::Q5_1, 0x7d8f_9fc9_d8dd_6c1f, 0x370e_53a0_0e17_7923),
    ] {
        assert_eq!(fnv(&quantize(fmt, &x, None).unwrap()), plain, "{fmt:?} plain");
        let mut raw = Vec::new();
        for row in x.chunks(npr) {
            raw.extend(quantize(fmt, row, Some(&w)).unwrap());
        }
        assert_eq!(fnv(&raw), weighted, "{fmt:?} weighted");
    }
}

/// NVFP4, Q1_0, Q2_0 and PTQ1_0 == the GGUF reference's `ggml_quantize_chunk` (Homebrew ggml 1.3.0, run
/// once offline on these values): FNV-1a of the block bytes.
#[test]
fn nvfp4_and_low_bit_match_pinned_reference_quantize() {
    let x: Vec<f32> = (0..32 * 256).map(|i: i64| (((i * 7919) % 2001 - 1000) as f64 / 37.0 * 2f64.powi(((i / 32) % 9 - 4) as i32)) as f32).collect();
    let fnv = |raw: &[u8]| raw.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    for (fmt, len, want) in [
        (GgufFormat::NVFP4, 4608, 0xf24c_c15e_2bcc_0f9au64),
        (GgufFormat::Q1_0, 1152, 0xd867_fac1_8209_2634),
        (GgufFormat::Q2_0, 2304, 0xb0e7_be0a_2ccc_aeb0),
        (GgufFormat::PTQ1_0, 1792, 0x3605_1806_33e0_3e24),
        (GgufFormat::TQ1_0, 1728, 0xabaf_0666_f238_806a),
        (GgufFormat::TQ2_0, 2112, 0x31ba_a2ee_036d_0920),
    ] {
        let raw = quantize(fmt, &x, None).unwrap();
        assert_eq!((raw.len(), fnv(&raw)), (len, want), "{fmt:?}");
    }
}

/// The UE4M3 scale of a 16-weight group saturates at 0x7e (448) from amax / 6 = 256 on, as ggml's `ggml_fp32_to_ue4m3`
/// does (checked against ggml 1.3.0 `ggml_quantize_chunk` with amax 1530, 1800, 2000, 2700 and 1.5).
#[test]
fn nvfp4_scale_saturates_like_the_reference() {
    for (amax, want) in [(1800.0f32, 0x7eu8), (1530.0, 0x7e), (2000.0, 0x7e), (2700.0, 0x7e), (1.5, 0x28)] {
        let mut x = [0.5f32; 64];
        x[0] = amax;
        assert_eq!(quantize(GgufFormat::NVFP4, &x, None).unwrap()[0], want, "amax {amax}");
    }
}

/// Round trips: values on each format's grid survive exactly; the others decode to the nearest grid point.
#[test]
fn nvfp4_and_low_bit_round_trip() {
    let mut r = Rng::new(0x41);
    for fmt in [GgufFormat::NVFP4, GgufFormat::Q1_0, GgufFormat::Q2_0, GgufFormat::PTQ1_0, GgufFormat::TQ1_0, GgufFormat::TQ2_0] {
        let be = fmt.block_elems();
        let row: Vec<f32> = (0..4 * be).map(|_| r.uniform(-2.0, 2.0)).collect();
        let raw = quantize(fmt, &row, None).unwrap();
        assert_eq!(raw.len(), 4 * fmt.block_bytes(), "{fmt:?}");
        let p = repack(fmt, &raw, 1, row.len()).unwrap();
        let (mut num, mut den) = (0f64, 0f64);
        for (k, &x) in row.iter().enumerate() {
            let w = dequant_f32(fmt, &p, row.len(), 0, k);
            num += (w as f64 - x as f64).powi(2);
            den += (x as f64).powi(2);
        }
        let rel = (num / den).sqrt();
        let bound = match fmt {
            GgufFormat::NVFP4 => 0.16,
            GgufFormat::Q1_0 => 0.7,
            _ => 0.9,
        };
        assert!(rel < bound, "{fmt:?} relative RMS {rel}");
        assert_eq!(quantize(fmt, &vec![0.0; be], None).unwrap().len(), fmt.block_bytes());
        assert!(quantize(fmt, &vec![1.0; be - 1], None).is_err());
    }
    // exactly representable rows survive: Q2_0 and PTQ1_0 take {-d, 0, d} (and Q2_0 2d), Q1_0 +-d
    let row: Vec<f32> = (0..128).map(|i| [0.5f32, -0.5, 0.0, 0.25][i % 4].copysign(if i % 3 == 0 { -1.0 } else { 1.0 }) * 2.0).collect();
    for fmt in [GgufFormat::Q2_0, GgufFormat::PTQ1_0] {
        let raw = quantize(fmt, &row, None).unwrap();
        let p = repack(fmt, &raw, 1, 128).unwrap();
        for (k, &x) in row.iter().enumerate() {
            let w = dequant_f32(fmt, &p, 128, 0, k);
            assert!(w == x || (x.abs() == 0.5 && w.abs() == 1.0) || x == 0.0, "{fmt:?} k {k}: {x} -> {w}");
        }
    }
}

#[test]
fn nvfp4_scaled_roundtrips_all_e4m3fn_codes() {
    use crate::gguf::{KVALUES_MXFP4, ue4m3_to_f32};
    use crate::ops::ieee::mul;
    for scale in [1e-4, 1.0, 1e3, f32::MIN_POSITIVE] {
        for code in 0..=0x7e {
            let d = mul(ue4m3_to_f32(code), scale);
            let mut src = [0.0; 64];
            for (i, x) in src.iter_mut().enumerate() {
                *x = mul(d, KVALUES_MXFP4[(i % 16 + 1) % 16] as f32);
            }
            let mut bytes = [0; 36];
            encode_nvfp4_scaled(&src, scale, &mut bytes).unwrap();
            // At the scale floor, IEEE rounding of effective subnormals still preserves the grid.
            assert_eq!(bytes[..4], [code; 4], "code {code:#x}, scale {scale:e}");
            for (i, &x) in src.iter().enumerate() {
                let b = bytes[4 + i / 16 * 8 + i % 8];
                let nib = if i % 16 < 8 { b & 15 } else { b >> 4 };
                let want = if x == 0.0 { 0.0 } else { x };
                assert_eq!(mul(d, KVALUES_MXFP4[nib as usize] as f32).to_bits(), want.to_bits());
            }
        }
    }
    let mut bytes = [0; 36];
    let midpoint = 6.0 * (15.0 / 1024.0);
    encode_nvfp4_scaled(&[midpoint; 64], 1.0, &mut bytes).unwrap();
    assert_eq!(bytes[..4], [0x08; 4]);
}

#[test]
fn nvfp4_scaled_extremes_zero_and_scale_refusals() {
    use crate::gguf::ue4m3_to_f32;
    use crate::ops::ieee::mul;
    let mut out = [255; 36];
    assert_eq!(nvfp4_slice_scale(0.0).to_bits(), 1.0f32.to_bits());
    assert_eq!(nvfp4_slice_scale(f32::from_bits(1)).to_bits(), f32::MIN_POSITIVE.to_bits());
    encode_nvfp4_scaled(&[-0.0; 64], 1.0, &mut out).unwrap();
    assert_eq!(out, [0; 36]);
    encode_nvfp4_scaled(&[0.0; 64], 1.0, &mut out).unwrap();
    assert_eq!(out, [0; 36]);

    let scale = nvfp4_slice_scale(f32::MAX);
    encode_nvfp4_scaled(&[f32::MAX; 64], scale, &mut out).unwrap();
    assert_eq!(out[..4], [0x7e; 4]);
    assert_eq!(out[4..], [0x77; 32]);
    assert_eq!(mul(12.0, mul(ue4m3_to_f32(0x7e), scale)).to_bits(), f32::MAX.to_bits());

    for scale in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        assert_eq!(
            encode_nvfp4_scaled(&[0.0; 64], scale, &mut out).unwrap_err(),
            format!("nvfp4: scale {scale} must be finite and > 0")
        );
    }
    assert_eq!(
        encode_nvfp4_scaled(&[0.0; 64], f32::MAX, &mut out).unwrap_err(),
        format!("nvfp4: scale {:e} overflows encoding range", f32::MAX)
    );
}

#[test]
fn nvfp4_scaled_gaussian_rms_below_point_sixteen() {
    use crate::gguf::{apply_nvfp4_scales, dequant_f32, repack};
    let mut rng = Rng::new(0x4e56_f004);
    let src: Vec<_> = (0..4096).map(|_| {
        let u = f64::from(rng.uniform(0.001, 1.0));
        let theta = f64::from(rng.uniform(0.0, 1.0)) * std::f64::consts::TAU;
        ((-2.0 * u.ln()).sqrt() * theta.cos()) as f32
    }).collect();
    let scale = nvfp4_slice_scale(crate::check::max_finite_f32(src.iter().map(|x| x.abs())));
    let mut bytes = vec![0; src.len() / 64 * 36];
    encode_nvfp4_scaled(&src, scale, &mut bytes).unwrap();
    let mut p = repack(GgufFormat::NVFP4, &bytes, 1, src.len()).unwrap();
    apply_nvfp4_scales(&mut p.meta, 1, src.len(), &[scale]).unwrap();
    let rms = (src.iter().enumerate().map(|(i, &x)| {
        let y = dequant_f32(GgufFormat::NVFP4, &p, src.len(), 0, i);
        (f64::from(x) - f64::from(y)).powi(2)
    }).sum::<f64>() / src.len() as f64).sqrt();
    assert!(rms < 0.16, "NVFP4 scaled RMS {rms}");
}

#[test]
fn iq3_encoders_round_trip_errors_and_determinism() {
    let x = rows(29, 16);
    let w = weights_for(&x, 7);
    for (fmt, name, bsz, rms_max) in [
        (GgufFormat::IQ3XXS, "iq3_xxs", 98usize, 0.40f64),
        (GgufFormat::IQ3S, "iq3_s", 110, 0.30),
    ] {
        // Zero rows (+0.0 and -0.0) emit all-zero blocks and dequantise to 0.0.
        assert_eq!(quantize(fmt, &[0.0; 256], None).unwrap(), vec![0u8; bsz]);
        assert_eq!(quantize(fmt, &[-0.0; 256], None).unwrap(), vec![0u8; bsz]);
        assert!(dequant(fmt, &vec![0u8; bsz], 256).iter().all(|&v| v == 0.0));
        // Pinned validation & overflow error strings.
        assert_eq!(quantize(fmt, &[0.0; 255], None).unwrap_err(), format!("{name}: row of 255 values is not a multiple of 256"));
        let mut nf = vec![0.25f32; 256];
        nf[11] = f32::NAN;
        assert_eq!(quantize(fmt, &nf, None).unwrap_err(), format!("{name}: value NaN at index 11 is not finite"));
        assert_eq!(quantize(fmt, &[0.25; 256], Some(&[1.0; 3])).unwrap_err(), format!("{name}: 3 weights for 256 values"));
        let mut huge = vec![0.25f32; 256];
        huge[0] = 1e25;
        let mut sparse = vec![1.0f32; 256];
        sparse[0] = 0.0;
        assert_eq!(
            quantize(fmt, &huge, Some(&sparse)).unwrap_err(),
            format!("{name}: block 0: the scale search overflowed (input too large)")
        );
        let big_err = quantize(fmt, &[1e10f32; 256], None).unwrap_err();
        assert!(big_err.starts_with(&format!("{name}: block 0: d ")) && big_err.contains("is not representable in f16 (input too large)"), "{big_err}");
        // Determinism + row-separability + round-trip RMS (plain and weighted).
        for weights in [None, Some(w.as_slice())] {
            let raw = quantize(fmt, &x, weights).unwrap();
            assert_eq!(raw.len(), 16 * bsz);
            let per: Vec<u8> = x
                .chunks(256)
                .enumerate()
                .flat_map(|(i, r)| quantize(fmt, r, weights.map(|ww| &ww[i * 256..(i + 1) * 256])).unwrap())
                .collect();
            assert_eq!(raw, per, "{name} separable");
            let dq = dequant(fmt, &raw, x.len());
            let (num, den) = x.iter().zip(&dq).fold((0.0f64, 0.0f64), |(n, d), (&a, &b)| {
                (n + f64::from(a - b).powi(2), d + f64::from(a).powi(2))
            });
            let rms = (num / den).sqrt();
            assert!(rms < rms_max, "{name} RMS {rms} >= {rms_max}");
        }
    }
    // Exhaustive all-26 GgufFormat coverage: every format encodes directly into `&mut [u8]` cleanly.
    let one_row = rows(41, 1);
    let one_w = weights_for(&one_row, 13);
    assert_eq!(GgufFormat::ALL.len(), 26);
    for fmt in GgufFormat::ALL {
        let raw = quantize(fmt, &one_row, Some(&one_w)).unwrap();
        assert_eq!(raw.len(), fmt.raw_len(1, 256).unwrap(), "{fmt:?} raw_len");
        let mut into_buf = vec![0xA5u8; raw.len()];
        quantize_row_into(fmt, &one_row, Some(&one_w), &mut into_buf).unwrap();
        assert_eq!(into_buf, raw, "{fmt:?} quantize_row_into weighted");
        if matches!(fmt, GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ1S) {
            assert!(quantize_row_into(fmt, &one_row, None, &mut into_buf).is_err(), "{fmt:?} requires weights");
        } else {
            let plain = quantize(fmt, &one_row, None).unwrap();
            let mut plain_buf = vec![0x5Au8; plain.len()];
            quantize_row_into(fmt, &one_row, None, &mut plain_buf).unwrap();
            assert_eq!(plain_buf, plain, "{fmt:?} quantize_row_into plain");
        }
        assert!(repack(fmt, &raw, 1, 256).is_ok(), "{fmt:?} repack");
    }
}
