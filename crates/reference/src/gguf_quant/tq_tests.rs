use super::*;
use crate::gguf::{dequant_f32, repack};
use crate::rng::Rng;

fn dequant(fmt: GgufFormat, raw: &[u8], k: usize) -> Vec<f32> {
    let p = repack(fmt, raw, 1, k).unwrap();
    (0..k).map(|i| dequant_f32(fmt, &p, k, 0, i)).collect()
}

#[test]
fn tq_zero_blocks_ties_subnormals_overflow_and_errors() {
    let mut want_tq1_zero = vec![0x80u8; 48];
    want_tq1_zero.extend([0x7fu8; 4]);
    want_tq1_zero.extend([0x00, 0x00]);
    let mut want_tq2_zero = vec![0x55u8; 64];
    want_tq2_zero.extend([0x00, 0x00]);

    for (fmt, want_zero) in [(GgufFormat::TQ1_0, &want_tq1_zero), (GgufFormat::TQ2_0, &want_tq2_zero)] {
        let pz = quantize(fmt, &[0.0; 256], None).unwrap();
        let nz = quantize(fmt, &[-0.0; 256], None).unwrap();
        assert_eq!(&pz, want_zero, "{fmt:?} +0.0 zero block");
        assert_eq!(nz, pz, "{fmt:?} -0.0 == +0.0");
        assert!(dequant(fmt, &pz, 256).iter().all(|&v| v.to_bits() == 0));

        // Ties: +-0.5 round away from zero to +-1; +-0x3effffff round to 0.
        let mut x = [0.0f32; 256];
        x[0] = 1.0;
        x[1] = 0.5;
        x[2] = -0.5;
        x[3] = f32::from_bits(0x3eff_ffff);
        x[4] = -f32::from_bits(0x3eff_ffff);
        let w = dequant(fmt, &quantize(fmt, &x, None).unwrap(), 256);
        assert_eq!(&w[..5], &[1.0, 1.0, -1.0, 0.0, 0.0], "{fmt:?} ties");

        // Unrounded f32 amax (not f16(amax)) drives trits: 0.5001 / 1.0004 < 0.5 -> 0.
        let mut unrounded = [0.0f32; 256];
        unrounded[0] = 1.0004;
        unrounded[1] = 0.5001;
        let wu = dequant(fmt, &quantize(fmt, &unrounded, None).unwrap(), 256);
        assert_eq!(wu[1].to_bits(), 0, "{fmt:?} unrounded amax threshold");

        // Subnormals: 0x0000_0001, 0x0020_0000 (div(1,amax)==+Inf), 0x0020_0001 (finite), 2^-25, 2^-24.
        for (bits, want_d) in [
            (0x0000_0001u32, 0x0000u16),
            (0x0020_0000, 0x0000),
            (0x0020_0001, 0x0000),
            (0x3300_0000, 0x0000), // 2^-25
            (0x3380_0000, 0x0001), // 2^-24
        ] {
            let a = f32::from_bits(bits);
            let mut sub = [0.0f32; 256];
            sub[0] = a;
            sub[1] = -a;
            sub[2] = 0.0;
            let raw = quantize(fmt, &sub, None).unwrap();
            let p = repack(fmt, &raw, 1, 256).unwrap();
            assert_eq!(p.meta[0], u32::from(want_d), "{fmt:?} amax={bits:#010x}");
            // Packed 2-bit codes for elements 0, 1, 2 must be trit 2 (+1), trit 0 (-1), trit 1 (0).
            assert_eq!(p.qs[0] & 0x3f, 0b01_00_10, "{fmt:?} trits amax={bits:#010x}");
            if want_d == 0x0001 {
                assert_eq!(dequant_f32(fmt, &p, 256, 0, 0).to_bits(), a.to_bits());
                assert_eq!(dequant_f32(fmt, &p, 256, 0, 1).to_bits(), (-a).to_bits());
            } else {
                assert_eq!(dequant_f32(fmt, &p, 256, 0, 0), 0.0);
            }
        }

        // f16 scale limits: 65504 and 65519 succeed (0x7bff); 65520 refuses via scale16.
        for ok_v in [65504.0f32, 65519.0] {
            let raw = quantize(fmt, &[ok_v; 256], None).unwrap();
            let d = u16::from_le_bytes([raw[raw.len() - 2], raw[raw.len() - 1]]);
            assert_eq!(d, 0x7bff, "{fmt:?} {ok_v}");
        }
        let err = quantize(fmt, &[65520.0; 256], None).unwrap_err();
        assert_eq!(
            err,
            format!("{}: block 0: scale {:e} is not representable in f16 (input too large)", fmt.name(), 65520.0f32),
        );

        // Verbatim prepare & prepare_weights errors + ignored valid weights.
        assert_eq!(
            quantize(fmt, &[0.0; 255], None).unwrap_err(),
            format!("{}: row of 255 values is not a multiple of 256", fmt.name()),
        );
        let mut bad = [0.0f32; 256];
        bad[5] = f32::NAN;
        assert_eq!(
            quantize(fmt, &bad, None).unwrap_err(),
            format!("{}: value NaN at index 5 is not finite", fmt.name()),
        );
        let valid_w: Vec<f32> = (0..256).map(|i| (i % 7) as f32).collect();
        assert_eq!(quantize(fmt, &x, Some(&valid_w)).unwrap(), quantize(fmt, &x, None).unwrap());
        assert_eq!(quantize(fmt, &[], None).unwrap(), Vec::<u8>::new());
    }

    // All 26 GgufFormat variants are wired in `gguf_quant::quantize` (weighted succeeds for all).
    let ones = [1.0f32; 256];
    assert_eq!(GgufFormat::ALL.len(), 26);
    for fmt in GgufFormat::ALL {
        let raw = quantize(fmt, &[0.0; 256], Some(&ones)).unwrap();
        assert_eq!(raw.len(), fmt.raw_len(1, 256).unwrap(), "{fmt:?}");
    }
}

#[test]
fn tq1_and_tq2_repack_identity_and_ternary_grid_roundtrip() {
    let mut rng = Rng::new(0x7012_2026);
    let mut row: Vec<f32> = (0..8 * 256).map(|_| rng.uniform(-2.0, 2.0)).collect();
    // Mix in ties, signed zeros, and tiny subnormal block (guard path).
    row[256..512].fill(0.0);
    row[256] = f32::from_bits(0x0020_0000);
    row[257] = -f32::from_bits(0x0020_0000);
    row[512..768].fill(-0.0);
    row[768] = 1.0;
    row[769] = 0.5;
    row[770] = -0.5;

    let raw1 = quantize_tq1_0(&row, None).unwrap();
    let raw2 = quantize_tq2_0(&row, None).unwrap();
    // TQ2_0 must never emit 2-bit code 3 in any qs byte.
    for blk in raw2.as_chunks::<66>().0 {
        for &b in &blk[..64] {
            for s in [0, 2, 4, 6] {
                assert_ne!((b >> s) & 3, 3, "TQ2_0 emitted forbidden code 3");
            }
        }
    }
    let p1 = repack(GgufFormat::TQ1_0, &raw1, 1, row.len()).unwrap();
    let p2 = repack(GgufFormat::TQ2_0, &raw2, 1, row.len()).unwrap();
    assert_eq!(p1.qs, p2.qs, "repack(TQ1_0).qs == repack(TQ2_0).qs");
    assert_eq!(p1.meta, p2.meta, "repack(TQ1_0).meta == repack(TQ2_0).meta");

    // Exact {-d, 0, +d} ternary-grid roundtrip across subnormal & normal f16 scales.
    for d_bits in [0x0001u16, 0x0017, 0x03ff, 0x0400, 0x3c00, 0x4200, 0x7bff] {
        let d = f16_to_f32(d_bits);
        let grid_row: Vec<f32> = (0..256)
            .map(|i| match i % 4 {
                0 => d,
                1 => -d,
                2 => 0.0,
                _ => -0.0,
            })
            .collect();
        for fmt in [GgufFormat::TQ1_0, GgufFormat::TQ2_0] {
            let raw = quantize(fmt, &grid_row, None).unwrap();
            let got = dequant(fmt, &raw, 256);
            for (k, (&x, &y)) in grid_row.iter().zip(&got).enumerate() {
                let want = if x == 0.0 { 0.0f32.to_bits() } else { x.to_bits() };
                assert_eq!(y.to_bits(), want, "{fmt:?} d_bits={d_bits:#06x} k={k}");
            }
        }
    }
}
