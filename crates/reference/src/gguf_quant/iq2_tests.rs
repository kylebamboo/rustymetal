use super::*;
use crate::gguf::{dequant_f32, repack};
use crate::rng::Rng;

fn dequant(fmt: GgufFormat, raw: &[u8], k: usize) -> Vec<f32> {
    let p = repack(fmt, raw, 1, k).unwrap();
    (0..k).map(|i| dequant_f32(fmt, &p, k, 0, i)).collect()
}

fn rows(seed: u64, n_blocks: usize) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n_blocks * 256)
        .map(|_| r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0) + r.uniform(-1.0, 1.0))
        .collect()
}

fn weights_for(x: &[f32], seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..x.len()).map(|i| if i % 73 == 5 { 0.0 } else { r.uniform(0.05, 4.0) }).collect()
}

#[test]
fn iq2_encoders_validation_missing_weights_zero_rows_and_overflow() {
    let ones = [1.0f32; 256];
    for (fmt, name, bsz, requires_w) in [
        (GgufFormat::IQ2XXS, "iq2_xxs", 66usize, true),
        (GgufFormat::IQ2XS, "iq2_xs", 74, true),
        (GgufFormat::IQ2S, "iq2_s", 82, false),
    ] {
        // Zero rows (+0.0 and -0.0) emit all-zero blocks and dequantise to 0.0.
        let w_opt = if requires_w { Some(ones.as_slice()) } else { None };
        assert_eq!(quantize(fmt, &[0.0; 256], w_opt).unwrap(), vec![0u8; bsz]);
        assert_eq!(quantize(fmt, &[-0.0; 256], w_opt).unwrap(), vec![0u8; bsz]);
        assert!(dequant(fmt, &vec![0u8; bsz], 256).iter().all(|&v| v == 0.0));
        // -0.0 importance weights match +0.0 identically.
        let neg_zero_w = [-0.0f32; 256];
        let pos_zero_w = [0.0f32; 256];
        assert_eq!(
            quantize(fmt, &[0.25; 256], Some(&neg_zero_w)).unwrap(),
            quantize(fmt, &[0.25; 256], Some(&pos_zero_w)).unwrap(),
            "{name} -0.0 vs +0.0 weights"
        );
        // Empty input succeeds with valid weights (and fails closed for missing weights on xxs/xs).
        assert_eq!(quantize(fmt, &[], Some(&[])).unwrap(), Vec::<u8>::new());
        if requires_w {
            assert_eq!(
                quantize(fmt, &[0.25; 256], None).unwrap_err(),
                format!("{name}: importance weights are required")
            );
            assert_eq!(
                quantize(fmt, &[], None).unwrap_err(),
                format!("{name}: importance weights are required")
            );
        } else {
            assert_eq!(quantize(fmt, &[], None).unwrap(), Vec::<u8>::new());
        }
        // Pinned validation strings.
        assert_eq!(
            quantize(fmt, &[0.0; 255], None).unwrap_err(),
            format!("{name}: row of 255 values is not a multiple of 256")
        );
        let mut nf = vec![0.25f32; 256];
        nf[11] = f32::NAN;
        assert_eq!(
            quantize(fmt, &nf, Some(&ones)).unwrap_err(),
            format!("{name}: value NaN at index 11 is not finite")
        );
        assert_eq!(
            quantize(fmt, &[0.25; 256], Some(&[1.0; 3])).unwrap_err(),
            format!("{name}: 3 weights for 256 values")
        );
        let mut nf_w = vec![1.0f32; 256];
        nf_w[7] = f32::INFINITY;
        assert_eq!(
            quantize(fmt, &[0.25; 256], Some(&nf_w)).unwrap_err(),
            format!("{name}: weight inf at index 7 is not finite")
        );
        let mut neg_w = vec![1.0f32; 256];
        neg_w[9] = -0.5;
        assert_eq!(
            quantize(fmt, &[0.25; 256], Some(&neg_w)).unwrap_err(),
            format!("{name}: weight -0.5 at index 9 is negative")
        );
        // Overflow: huge value paired with zero weight -> NaN in w[j] -> scale search overflow.
        let mut huge = vec![0.25f32; 256];
        huge[0] = 1e25;
        let mut sparse = vec![1.0f32; 256];
        sparse[0] = 0.0;
        assert_eq!(
            quantize(fmt, &huge, Some(&sparse)).unwrap_err(),
            format!("{name}: block 0: the scale search overflowed (input too large)")
        );
        // Overflow: d not representable in f16.
        let big_err = quantize(fmt, &[1e10f32; 256], Some(&ones)).unwrap_err();
        assert!(
            big_err.starts_with(&format!("{name}: block 0: d "))
                && big_err.contains("is not representable in f16 (input too large)"),
            "{big_err}"
        );
    }
}

#[test]
fn iq2_encoders_determinism_separability_and_rms() {
    let x = rows(31, 16);
    let w = weights_for(&x, 11);
    for (fmt, name, bsz, rms_max, plain_ok) in [
        (GgufFormat::IQ2XXS, "iq2_xxs", 66usize, 0.55f64, false),
        (GgufFormat::IQ2XS, "iq2_xs", 74, 0.50, false),
        (GgufFormat::IQ2S, "iq2_s", 82, 0.45, true),
    ] {
        let weight_cases: Vec<Option<&[f32]>> =
            if plain_ok { vec![None, Some(w.as_slice())] } else { vec![Some(w.as_slice())] };
        for weights in weight_cases {
            let raw = quantize(fmt, &x, weights).unwrap();
            assert_eq!(raw.len(), 16 * bsz);
            let raw2 = quantize(fmt, &x, weights).unwrap();
            assert_eq!(raw, raw2, "{name} repeat determinism");
            let per: Vec<u8> = x
                .chunks(256)
                .enumerate()
                .flat_map(|(i, r)| quantize(fmt, r, weights.map(|ww| &ww[i * 256..(i + 1) * 256])).unwrap())
                .collect();
            assert_eq!(raw, per, "{name} row separability");
            let dq = dequant(fmt, &raw, x.len());
            let (num, den) = x.iter().zip(&dq).fold((0.0f64, 0.0f64), |(n, d), (&a, &b)| {
                let diff = f64::from(a) - f64::from(b);
                let af = f64::from(a);
                (n + diff * diff, d + af * af)
            });
            assert!(num < den * rms_max * rms_max, "{name} MSE/energy {} >= {}", num / den, rms_max * rms_max);
        }
    }
}
