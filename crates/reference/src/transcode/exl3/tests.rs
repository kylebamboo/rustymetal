//! Exhaustive 0-ULP killer test suite for `reference::transcode::exl3`.

use super::*;
use crate::fp::{CANONICAL_NAN_F16, f16_to_f32, f32_to_f16};
use crate::ops::half::{f16_add_rn, f16_fma_rn, f16_mul_rn, f16_sub_rn, is_finite_f16};
use crate::ops::ieee;
use crate::transcode::{
    ERR_INVALID_EXL3_TENSOR_LAYOUT, ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
    ERR_UNSUPPORTED_EXL3_CODEBOOK, TranscodeError,
};

const FIX_LUT_THREEINST: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/lut_threeinst.bin");
const FIX_LUT_MCG: &[u8] = include_bytes!("../../../tests/fixtures/transcode/exl3/lut_mcg.bin");
const FIX_LUT_MUL1: &[u8] = include_bytes!("../../../tests/fixtures/transcode/exl3/lut_mul1.bin");

const FIX_TILE_3INST_2K2: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_threeinst_2k2.out.bin");
const FIX_TILE_MCG_2K14: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_mcg_2k14.out.bin");
const FIX_TILE_MUL1_2K3: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_mul1_2k3.out.bin");
const FIX_TILE_MUL1_2K5: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_mul1_2k5.out.bin");
const FIX_TILE_MUL1_2K7: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_mul1_2k7.out.bin");
const FIX_TILE_MUL1_2K8: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl3/tile_mul1_2k8.out.bin");
const FIX_PLANE256_OFF128: &[u8] = include_bytes!(
    "../../../tests/fixtures/transcode/exl3/plane256_mul1_2k5_off128_128.out.bin"
);

const FNV_LUT_THREEINST: u64 = 0xfad4_31e7_e926_6898;
const FNV_LUT_MCG: u64 = 0x7bb3_6b05_a3b8_85a7;
const FNV_LUT_MUL1: u64 = 0x55e1_c748_ed9f_0cd7;
const FNV_PLANE256_OFF128: u64 = 0xb806_575e_427f_ce04;

/// Frozen independent-oracle FNV-1a-64 digests for all 27 admitted `(codebook, two_k)` tiles.
const ALL_27_DIGESTS: &[(Codebook, u8, u64)] = &[
    (Codebook::ThreeInst, 2, 0x208f_e8a4_63f6_969c),
    (Codebook::ThreeInst, 4, 0x6de3_792c_20d2_1819),
    (Codebook::ThreeInst, 6, 0x9270_2c15_b32b_8561),
    (Codebook::ThreeInst, 8, 0x3680_f9bd_e964_16c9),
    (Codebook::ThreeInst, 10, 0x1408_24b9_1365_1d4e),
    (Codebook::ThreeInst, 12, 0xd5e7_1d0d_a634_c637),
    (Codebook::ThreeInst, 14, 0xe6c8_6bf3_e3b7_68aa),
    (Codebook::ThreeInst, 16, 0xa6a8_ef0a_33a4_eab7),
    (Codebook::Mcg, 2, 0x14d0_5392_16ad_7bde),
    (Codebook::Mcg, 4, 0x80e5_b71d_4cc3_e014),
    (Codebook::Mcg, 6, 0x0ac8_fa30_d433_80a3),
    (Codebook::Mcg, 8, 0x1ce0_2f27_4c51_303f),
    (Codebook::Mcg, 10, 0xc90b_1ee5_a682_9b5f),
    (Codebook::Mcg, 12, 0xcabf_187b_0e0f_6991),
    (Codebook::Mcg, 14, 0x3b25_7fb0_5c02_bc8a),
    (Codebook::Mcg, 16, 0x3aca_4b4a_15a7_00f9),
    (Codebook::Mul1, 2, 0x6b95_5870_b899_0d47),
    (Codebook::Mul1, 3, 0x299b_9e2d_7f89_2591),
    (Codebook::Mul1, 4, 0x1d80_cc3a_c4e3_d34d),
    (Codebook::Mul1, 5, 0x01bb_daf5_9878_bae6),
    (Codebook::Mul1, 6, 0x7c54_6e71_4359_44e8),
    (Codebook::Mul1, 7, 0x0c39_05c7_b9be_88ad),
    (Codebook::Mul1, 8, 0x00b8_ba42_34e2_3425),
    (Codebook::Mul1, 10, 0xe552_fe4a_2717_79eb),
    (Codebook::Mul1, 12, 0xd8a0_b686_a993_1c7a),
    (Codebook::Mul1, 14, 0xf8a1_8c43_fde6_30c6),
    (Codebook::Mul1, 16, 0x9ba1_0b2d_119b_cb2c),
];

fn fnv1a64_u16_le(vals: &[u16]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn fill_scales_bytes(rng: &mut u64, len: usize) -> Vec<u8> {
    const SPECIALS: [u16; 12] = [
        0x3c00, 0xbc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3800, 0xb800, 0x4200,
        0xc000,
    ];
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let bits = if let Some(&s) = SPECIALS.get(i) {
            s
        } else {
            let r = splitmix64(rng);
            let sign = if (r & 1) != 0 { 0x8000u16 } else { 0u16 };
            let exp = (10 + ((r >> 1) % 8)) as u16;
            let man = ((r >> 8) & 0x3ff) as u16;
            sign | (exp << 10) | man
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn assert_u16_bits_match_fixture(got: &[u16], expected_bytes: &[u8], ctx: &str) {
    assert_eq!(got.len() * 2, expected_bytes.len(), "{ctx}: byte length mismatch");
    let mut max_abs_err = 0.0f64;
    for (i, (&g, chunk)) in got.iter().zip(expected_bytes.as_chunks::<2>().0.iter()).enumerate() {
        let want = u16::from_le_bytes(*chunk);
        assert!(is_finite_f16(g), "{ctx}[{i}]: non-finite output {g:#06x}");
        assert_eq!(g, want, "{ctx}[{i}]: got {g:#06x} != want {want:#06x}");
        let gf = f64::from(f16_to_f32(g));
        let wf = f64::from(f16_to_f32(want));
        let d = (gf - wf).abs();
        if d > max_abs_err {
            max_abs_err = d;
        }
    }
    assert!(max_abs_err == 0.0, "{ctx}: max_abs_err {max_abs_err} != 0.0");
}

fn markers_for(cb: Codebook) -> CodebookMarkers {
    match cb {
        Codebook::ThreeInst => CodebookMarkers::default(),
        Codebook::Mcg => CodebookMarkers { mcg: true, ..CodebookMarkers::default() },
        Codebook::Mul1 => CodebookMarkers { mul1: true, ..CodebookMarkers::default() },
    }
}

fn synth_tile_case(cb: Codebook, two_k: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize) {
    let cb_idx = match cb {
        Codebook::ThreeInst => 0u64,
        Codebook::Mcg => 1u64,
        Codebook::Mul1 => 2u64,
    };
    let w = 8 * usize::from(two_k);
    let tbytes = 64 * (2 * w);
    let mut rng = 0xE313_0000_0000_0000u64 ^ (cb_idx << 32) ^ (u64::from(two_k) << 16) ^ 0x5a5au64;
    let mut trellis = Vec::with_capacity(tbytes);
    for _ in 0..tbytes {
        trellis.push((splitmix64(&mut rng) & 0xff) as u8);
    }
    let suh = fill_scales_bytes(&mut rng, 128);
    let svh = fill_scales_bytes(&mut rng, 128);
    (trellis, suh, svh, w)
}

fn lut_upstream_bits_and_fnv() {
    for (cb, fix, expected_fnv, label) in [
        (Codebook::ThreeInst, FIX_LUT_THREEINST, FNV_LUT_THREEINST, "ThreeInst"),
        (Codebook::Mcg, FIX_LUT_MCG, FNV_LUT_MCG, "Mcg"),
        (Codebook::Mul1, FIX_LUT_MUL1, FNV_LUT_MUL1, "Mul1"),
    ] {
        let lut = lut_for(cb);
        assert_u16_bits_match_fixture(lut, fix, label);
        assert_eq!(fnv1a64_u16_le(lut), expected_fnv, "{label} FNV-1a-64 mismatch");
    }

    // Prove 256-slot lane bijection covers every (row, col) in 16x16 exactly once.
    let perm = build_lane_perm();
    let mut seen = [[false; 16]; 16];
    for &(r, c) in &perm {
        assert!(r < 16 && c < 16, "lane perm out of range ({r}, {c})");
        assert!(!seen[usize::from(r)][usize::from(c)], "duplicate lane perm ({r}, {c})");
        seen[usize::from(r)][usize::from(c)] = true;
    }
}

fn half_dyadic_edges_and_fma_witness() {
    // Single-round half-FMA witness vs double-rounding f32-FMA-then-narrow mutant.
    assert_eq!(f16_fma_rn(0x2401, 0x27fe, 0x3c01), 0x3c01);
    let mutant = f32_to_f16(ieee::fma(f16_to_f32(0x2401), f16_to_f32(0x27fe), f16_to_f32(0x3c01)));
    assert_eq!(mutant, 0x3c02, "f32-FMA-then-narrow mutant must diverge to 0x3c02");

    // Signed zero rules.
    assert_eq!(f16_add_rn(0x8000, 0x8000), 0x8000);
    assert_eq!(f16_add_rn(0x8000, 0x0000), 0x0000);
    assert_eq!(f16_add_rn(0x0000, 0x8000), 0x0000);
    assert_eq!(f16_add_rn(0x3c00, 0xbc00), 0x0000); // exact nonzero cancellation -> +0.0
    assert_eq!(f16_sub_rn(0x8000, 0x8000), 0x0000);
    assert_eq!(f16_sub_rn(0x8000, 0x0000), 0x8000);
    assert_eq!(f16_mul_rn(0x8000, 0x3c00), 0x8000);
    assert_eq!(f16_mul_rn(0x8000, 0xbc00), 0x0000);
    assert_eq!(f16_fma_rn(0x8000, 0x3c00, 0x8000), 0x8000);
    assert_eq!(f16_fma_rn(0x0000, 0x3c00, 0x8000), 0x0000);
    assert_eq!(f16_fma_rn(0x4000, 0x4200, 0xc600), 0x0000); // 2 * 3 + (-6) -> +0.0

    // Subnormal, tie-to-even, carry to min normal, and signed underflow.
    assert_eq!(f16_mul_rn(0x0100, 0x1c00), 0x0001);
    assert_eq!(f16_mul_rn(0x0080, 0x1c00), 0x0000);
    assert_eq!(f16_mul_rn(0x0081, 0x1c00), 0x0001);
    assert_eq!(f16_mul_rn(0x8001, 0x3800), 0x8000); // -2^-24 * 0.5 = -2^-25 -> -0.0
    assert_eq!(f16_mul_rn(0x0001, 0x3800), 0x0000); // +2^-25 -> +0.0
    assert_eq!(f16_add_rn(0x03ff, 0x0001), 0x0400); // max subnormal + min subnormal = min normal
    assert_eq!(f16_fma_rn(0x0001, 0x0001, 0x0001), 0x0001);
    // Exact tiny positive product breaks tie at 0x0001 + 2^-25 -> rounds up to 0x0002?
    // Check 0x3c01 + 0x1000 (2^-11): exact midpoint between 0x3c01 (odd) and 0x3c02 -> 0x3c02.
    assert_eq!(f16_add_rn(0x3c01, 0x1000), 0x3c02);
    assert_eq!(f16_add_rn(0x3c00, 0x1000), 0x3c00); // tie to even

    // Overflow boundary (65520 ties to Inf; 65519 -> 65504) and intermediate FMA overflow.
    assert_eq!(f16_add_rn(0x7bff, 0x4c00), 0x7c00); // 65504 + 16 = 65520 -> +Inf
    assert_eq!(f16_add_rn(0x7bff, 0x4b80), 0x7bff); // 65504 + 15 = 65519 -> 65504
    assert_eq!(f16_fma_rn(0x7bff, 0x4000, 0xfbff), 0x7bff); // 65504*2 - 65504 = 65504 exact!

    // Infinities and canonical NaN.
    assert_eq!(f16_add_rn(0x7c00, 0x7c00), 0x7c00);
    assert_eq!(f16_add_rn(0x7c00, 0xfc00), CANONICAL_NAN_F16);
    assert_eq!(f16_mul_rn(0x7c00, 0x0000), CANONICAL_NAN_F16);
    assert_eq!(f16_mul_rn(0x7c00, 0xbc00), 0xfc00);
    assert_eq!(f16_fma_rn(0x7c00, 0x4000, 0xfc00), CANONICAL_NAN_F16);
    assert_eq!(f16_fma_rn(0x7c00, 0x0000, 0x3c00), CANONICAL_NAN_F16);
    assert_eq!(f16_add_rn(0x7e01, 0x3c00), CANONICAL_NAN_F16);
    assert_eq!(f16_fma_rn(0x3c00, 0x3c00, 0xfe55), CANONICAL_NAN_F16);
}

fn dense_tiles_match_scalar_oracle() {
    let mut out = vec![0u16; EXL3_TILE_ELEMS];
    for &(cb, two_k, want_fnv) in ALL_27_DIGESTS {
        let (trellis, suh, svh, w) = synth_tile_case(cb, two_k);
        let input = Exl3Input {
            k: 128,
            n: 128,
            trellis_shape: [8, 8, w],
            trellis_dtype: TrellisDtype::I16,
            trellis: &trellis,
            markers: markers_for(cb),
            suh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &suh }),
            su: None,
            svh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &svh }),
            sv: None,
        };
        let dec = match Exl3Decoder::try_new(input) {
            Ok(d) => d,
            Err(e) => panic!("Exl3Decoder::try_new failed for ({cb:?}, 2k={two_k}): {e:?}"),
        };
        assert_eq!(dec.codebook(), cb);
        assert_eq!(dec.rate().two_k_bits(), two_k);
        if let Err(e) = dec.try_decode_tile(0, 0, &mut out) {
            panic!("try_decode_tile failed for ({cb:?}, 2k={two_k}): {e:?}");
        }
        assert_eq!(
            fnv1a64_u16_le(&out),
            want_fnv,
            "FNV mismatch on ({cb:?}, 2k={two_k}, W={w})"
        );
        let full_fix: Option<&[u8]> = match (cb, two_k) {
            (Codebook::ThreeInst, 2) => Some(FIX_TILE_3INST_2K2),
            (Codebook::Mcg, 14) => Some(FIX_TILE_MCG_2K14),
            (Codebook::Mul1, 3) => Some(FIX_TILE_MUL1_2K3),
            (Codebook::Mul1, 5) => Some(FIX_TILE_MUL1_2K5),
            (Codebook::Mul1, 7) => Some(FIX_TILE_MUL1_2K7),
            (Codebook::Mul1, 8) => Some(FIX_TILE_MUL1_2K8),
            _ => None,
        };
        if let Some(fix) = full_fix {
            assert_u16_bits_match_fixture(&out, fix, &format!("{cb:?}_2k{two_k}"));
        }
    }
}

fn nonzero_offsets_and_legacy_scales() {
    let (k, n, w) = (256usize, 256usize, 40usize);
    let tbytes = (k / 16) * (n / 16) * (2 * w);
    let mut rng = 0xCAFE_BABE_2562_5600u64;
    let mut trellis = Vec::with_capacity(tbytes);
    for _ in 0..tbytes {
        trellis.push((splitmix64(&mut rng) & 0xff) as u8);
    }
    let mut su_words = [0u16; 16];
    let mut sv_words = [0u16; 16];
    for i in 0..16 {
        su_words[i] = splitmix64(&mut rng) as u16;
        sv_words[i] = splitmix64(&mut rng) as u16;
    }
    // Force word-boundary LSB/MSB signs at word 8 (row 128, col 128).
    su_words[8] = (su_words[8] & 0x7ffe) | 0x0001;
    sv_words[8] = (sv_words[8] & 0x7ffe) | 0x8000;
    let su_bytes: Vec<u8> = su_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sv_bytes: Vec<u8> = sv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    for (su_dt, sv_dt) in [
        (LegacySignDtype::I16, LegacySignDtype::U16),
        (LegacySignDtype::U16, LegacySignDtype::I16),
    ] {
        let dec = match Exl3Decoder::try_new(Exl3Input {
            k,
            n,
            trellis_shape: [16, 16, w],
            trellis_dtype: TrellisDtype::I16,
            trellis: &trellis,
            markers: markers_for(Codebook::Mul1),
            suh: None,
            su: Some(LegacySignView { dtype: su_dt, len: 16, bytes: &su_bytes }),
            svh: None,
            sv: Some(LegacySignView { dtype: sv_dt, len: 16, bytes: &sv_bytes }),
        }) {
            Ok(d) => d,
            Err(e) => panic!("256x256 legacy try_new failed: {e:?}"),
        };
        let mut out_128 = vec![0u16; EXL3_TILE_ELEMS];
        if let Err(e) = dec.try_decode_tile(128, 128, &mut out_128) {
            panic!("256x256 off(128,128) decode failed: {e:?}");
        }
        assert_u16_bits_match_fixture(&out_128, FIX_PLANE256_OFF128, "plane256_off128");
        assert_eq!(fnv1a64_u16_le(&out_128), FNV_PLANE256_OFF128);

        let mut strip_tiles = Vec::new();
        if let Err(e) = dec.try_decode_macro_strip(128, |n_start, tile| {
            strip_tiles.push((n_start, tile.to_vec()));
            Ok(())
        }) {
            panic!("try_decode_macro_strip failed: {e:?}");
        }
        assert_eq!(strip_tiles.len(), 2);
        assert_eq!(strip_tiles[0].0, 0);
        assert_eq!(strip_tiles[1].0, 128);
        assert_ne!(strip_tiles[0].1, strip_tiles[1].1, "neighboring tiles must be dissimilar");
        assert_eq!(strip_tiles[1].1, out_128);
    }
}

fn mutations_diverge() {
    let (trellis, suh, svh, w) = synth_tile_case(Codebook::Mul1, 5);
    let rate = match Rate::try_from_width(w) {
        Ok(r) => r,
        Err(e) => panic!("Rate::try_from_width({w}) failed: {e:?}"),
    };
    let lut = lut_for(Codebook::Mul1);
    let dec = match Exl3Decoder::try_new(Exl3Input {
        k: 128,
        n: 128,
        trellis_shape: [8, 8, w],
        trellis_dtype: TrellisDtype::I16,
        trellis: &trellis,
        markers: markers_for(Codebook::Mul1),
        suh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &suh }),
        su: None,
        svh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &svh }),
        sv: None,
    }) {
        Ok(d) => d,
        Err(e) => panic!("mutation baseline decoder failed: {e:?}"),
    };
    let mut base = vec![0u16; EXL3_TILE_ELEMS];
    assert!(dec.try_decode_tile(0, 0, &mut base).is_ok());

    // Build a clean unpacked 128x128 tile for FWHT/scale mutants.
    let mut unpacked = Box::new([0u16; EXL3_TILE_ELEMS]);
    for tr in 0..8 {
        for tc in 0..8 {
            let sub = &trellis[(tr * 8 + tc) * (2 * w)..(tr * 8 + tc + 1) * (2 * w)];
            assert!(trellis::unpack_subtile(sub, rate, lut, &mut unpacked, tr * 16, tc * 16).is_ok());
        }
    }
    let suh_u16: Vec<u16> = suh.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    let svh_u16: Vec<u16> = svh.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();

    // (a) Wrong left-axis local precision (F32 instead of F16).
    let mut left_f32_col = [0u16; 128];
    let mut found_left_diff = false;
    for c in 0..128 {
        for (r, slot) in left_f32_col.iter_mut().enumerate() {
            *slot = unpacked[r * 128 + c];
        }
        let mut ref_col = left_f32_col;
        fwht_128_norm(&mut ref_col, false);
        fwht_128_norm(&mut left_f32_col, true);
        if ref_col != left_f32_col {
            found_left_diff = true;
            break;
        }
    }
    assert!(found_left_diff, "wrong left/right local precision mutant must diverge");

    // (b) Wrong right-axis local precision (F16 instead of F32) + wrong scaling placement
    //     (0x2da8 after the 5 stages instead of before) + in-place overwritten partner.
    let mut row_sample = [0u16; 128];
    row_sample.copy_from_slice(&unpacked[0..128]);
    let mut ref_row = row_sample;
    fwht_128_norm(&mut ref_row, true);

    let mut late_scale = row_sample;
    fwht::local_four_f32(&mut late_scale);
    for m in [4usize, 8, 16, 32, 64] {
        let prev = late_scale;
        for (idx, dst) in late_scale.iter_mut().enumerate() {
            let own = if (idx & m) != 0 { prev[idx] ^ 0x8000 } else { prev[idx] };
            *dst = f16_add_rn(own, prev[idx ^ m]);
        }
    }
    for x in &mut late_scale {
        *x = f16_mul_rn(*x, INV_SQRT_128_F16);
    }
    assert_ne!(late_scale, ref_row, "late 0x2da8 scaling mutant must diverge");

    let mut inplace_mut = row_sample;
    fwht::local_four_f32(&mut inplace_mut);
    for x in &mut inplace_mut {
        *x = f16_mul_rn(*x, INV_SQRT_128_F16);
    }
    for m in [4usize, 8, 16, 32, 64] {
        for idx in 0..128 {
            let own = if (idx & m) != 0 { inplace_mut[idx] ^ 0x8000 } else { inplace_mut[idx] };
            let partner = inplace_mut[idx ^ m];
            inplace_mut[idx] = f16_add_rn(own, partner);
        }
    }
    assert_ne!(inplace_mut, ref_row, "in-place overwritten stage partner mutant must diverge");

    // (c) Wrong final scale order: svh before suh diverges on a pinned finite 1-ULP witness.
    // (1 + 2^-10)*(1 + 2^-10)*1.5 -> 0x3e03, whereas ((1 + 2^-10)*1.5)*(1 + 2^-10) -> 0x3e04.
    let v_w = 0x3c01u16;
    let sk_w = 0x3c01u16;
    let sn_w = 0x3e00u16;
    assert_eq!(f16_mul_rn(f16_mul_rn(v_w, sk_w), sn_w), 0x3e03);
    assert_eq!(f16_mul_rn(f16_mul_rn(v_w, sn_w), sk_w), 0x3e04);
    assert_ne!(
        f16_mul_rn(f16_mul_rn(v_w, sk_w), sn_w),
        f16_mul_rn(f16_mul_rn(v_w, sn_w), sk_w),
        "swapped suh/svh scaling order must diverge"
    );

    // (d) Lane map transpose mutant, halfword-swap mutant, and broken ring wrap mutant.
    let sub0 = &trellis[0..2 * w];
    let mut trans_sub = [0u16; 256];
    let mut ref_sub = [0u16; 256];
    for (i, &(r, c)) in LANE_PERM.iter().enumerate() {
        let st = match state_at(sub0, rate, i) {
            Ok(s) => s,
            Err(e) => panic!("state_at failed: {e:?}"),
        };
        ref_sub[usize::from(r) * 16 + usize::from(c)] = lut[usize::from(st)];
        trans_sub[usize::from(c) * 16 + usize::from(r)] = lut[usize::from(st)];
    }
    assert_ne!(trans_sub, ref_sub, "lane transpose mutant must diverge");

    let mut swapped_sub = sub0.to_vec();
    for chunk in swapped_sub.as_chunks_mut::<4>().0.iter_mut() {
        let tmp = [chunk[2], chunk[3], chunk[0], chunk[1]];
        *chunk = tmp;
    }
    let st_ref = state_at(sub0, rate, 0);
    let st_swap = state_at(&swapped_sub, rate, 0);
    assert_ne!(st_ref, st_swap, "halfword swap mutant must diverge");

    // Broken ring wrap: state 0 wraps across the low bits of the last LE u32 word (bytes len-4..len-2).
    let mut wrap_mut = sub0.to_vec();
    let tail_low_byte = wrap_mut.len() - 4;
    wrap_mut[tail_low_byte] ^= 0xff;
    assert_ne!(
        state_at(sub0, rate, 0),
        state_at(&wrap_mut, rate, 0),
        "ring wrap mutant must diverge"
    );

    // Silence unused warning while verifying scale slice non-empty.
    assert_eq!(suh_u16.len() + svh_u16.len(), 256);
}

fn assert_err_display<T: std::fmt::Debug>(
    res: Result<T, TranscodeError>,
    want: &str,
    check: impl FnOnce(&TranscodeError) -> bool,
    ctx: &str,
) {
    let err = match res {
        Ok(v) => panic!("{ctx}: expected Err({want:?}), got Ok({v:?})"),
        Err(e) => e,
    };
    assert!(check(&err), "{ctx}: wrong variant {err:?}");
    assert_eq!(err.to_string(), want, "{ctx}: verbatim Display mismatch");
    assert!(!err.detail().is_empty(), "{ctx}: detail must be non-empty");
}

fn typed_refusals_and_untouched_output() {
    let (trellis, suh, svh, w) = synth_tile_case(Codebook::Mul1, 5);
    let base_input = || Exl3Input {
        k: 128,
        n: 128,
        trellis_shape: [8, 8, w],
        trellis_dtype: TrellisDtype::I16,
        trellis: &trellis,
        markers: markers_for(Codebook::Mul1),
        suh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &suh }),
        su: None,
        svh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &svh }),
        sv: None,
    };

    // UnsupportedExl3Codebook cases.
    let is_cb = |e: &TranscodeError| matches!(e, TranscodeError::UnsupportedExl3Codebook { .. });
    for (label, markers) in [
        ("q4nx", CodebookMarkers { q4nx: true, ..CodebookMarkers::default() }),
        ("r4nx", CodebookMarkers { r4nx: true, ..CodebookMarkers::default() }),
        ("other", CodebookMarkers { other_unsupported: true, ..CodebookMarkers::default() }),
        ("dual_mcg_mul1", CodebookMarkers { mcg: true, mul1: true, ..CodebookMarkers::default() }),
        ("frac_threeinst", CodebookMarkers::default()),
        ("frac_mcg", CodebookMarkers { mcg: true, ..CodebookMarkers::default() }),
    ] {
        let mut inp = base_input();
        inp.markers = markers;
        assert_err_display(Exl3Decoder::try_new(inp), ERR_UNSUPPORTED_EXL3_CODEBOOK, is_cb, label);
    }

    // InvalidExl3TensorLayout cases, starting with direct public Rate::try_from_width boundary.
    let is_lay = |e: &TranscodeError| matches!(e, TranscodeError::InvalidExl3TensorLayout { .. });
    for bad_w in [0usize, 1, 8, 15, 25, 72, 136, 144, 255 * 16, usize::MAX] {
        assert_err_display(
            Rate::try_from_width(bad_w),
            ERR_INVALID_EXL3_TENSOR_LAYOUT,
            is_lay,
            "rate_try_from_width",
        );
    }
    for bad_w in [0usize, 8, 15, 72, 136, 144] {
        let mut inp = base_input();
        inp.trellis_shape = [8, 8, bad_w];
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "bad_w");
    }
    {
        let mut inp = base_input();
        inp.k = 0;
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "k=0");
    }
    {
        let mut inp = base_input();
        inp.n = 192;
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "n=192");
    }
    {
        let mut inp = base_input();
        inp.trellis_dtype = TrellisDtype::Other;
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "trellis_dt");
    }
    {
        let mut inp = base_input();
        inp.trellis_shape = [7, 8, w];
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "shape");
    }
    {
        let mut inp = base_input();
        inp.trellis = &trellis[..trellis.len() - 2];
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "trunc");
    }
    {
        let mut inp = base_input();
        inp.suh = None;
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "missing_su");
    }
    {
        let leg = [0u8; 16];
        let mut inp = base_input();
        inp.su = Some(LegacySignView { dtype: LegacySignDtype::I16, len: 8, bytes: &leg });
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "dup_su");
    }
    {
        let mut inp = base_input();
        inp.svh = Some(ScaleF16View { dtype: ScaleF16Dtype::Other, len: 128, bytes: &svh });
        assert_err_display(Exl3Decoder::try_new(inp), ERR_INVALID_EXL3_TENSOR_LAYOUT, is_lay, "svh_dt");
    }

    // NonFiniteDecodedWeightOrScale: poisoned input scale & finite inputs overflowing to Inf.
    let is_nf =
        |e: &TranscodeError| matches!(e, TranscodeError::NonFiniteDecodedWeightOrScale { .. });
    for poison in [0x7c00u16, 0xfc00, 0x7e00, 0x7fff] {
        let mut bad_suh = suh.clone();
        bad_suh[0..2].copy_from_slice(&poison.to_le_bytes());
        let mut inp = base_input();
        inp.suh = Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &bad_suh });
        assert_err_display(
            Exl3Decoder::try_new(inp),
            ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
            is_nf,
            "poison_scale",
        );
    }

    // Finite scales causing decode overflow must fail AND leave sentinel output untouched.
    let huge_scale: Vec<u8> = (0..128).flat_map(|_| 0x7bffu16.to_le_bytes()).collect();
    let mut ov_inp = base_input();
    ov_inp.suh = Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &huge_scale });
    ov_inp.svh = Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: 128, bytes: &huge_scale });
    let ov_dec = match Exl3Decoder::try_new(ov_inp) {
        Ok(d) => d,
        Err(e) => panic!("finite huge-scale decoder construction should succeed: {e:?}"),
    };
    let mut sentinel = vec![0xdeadu16; EXL3_TILE_ELEMS];
    assert_err_display(
        ov_dec.try_decode_tile(0, 0, &mut sentinel),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        is_nf,
        "finite_overflow",
    );
    assert!(sentinel.iter().all(|&x| x == 0xdead), "overflow failure must not modify caller output");

    // Bad/overflowing starts and output-size errors leave sentinel untouched.
    let ok_dec = match Exl3Decoder::try_new(base_input()) {
        Ok(d) => d,
        Err(e) => panic!("valid decoder failed: {e:?}"),
    };
    for (ks, ns, lbl) in [(64, 0, "misaligned_k"), (0, 64, "misaligned_n"), (128, 0, "oob_k"), (usize::MAX, 0, "ov_k")] {
        assert_err_display(
            ok_dec.try_decode_tile(ks, ns, &mut sentinel),
            ERR_INVALID_EXL3_TENSOR_LAYOUT,
            is_lay,
            lbl,
        );
        assert!(sentinel.iter().all(|&x| x == 0xdead), "{lbl}: sentinel mutated");
    }
    let mut short_out = vec![0xbeefu16; EXL3_TILE_ELEMS - 1];
    assert_err_display(
        ok_dec.try_decode_tile(0, 0, &mut short_out),
        ERR_INVALID_EXL3_TENSOR_LAYOUT,
        is_lay,
        "short_out",
    );
    assert!(short_out.iter().all(|&x| x == 0xbeef), "short_out sentinel mutated");
}

fn bounded_zero_copy_scales_and_late_poison() {
    // (a) Wide legacy carrier (K=128, N=65_536, W=16): decoder holds borrowed views only
    //     (zero O(K+N) scale heap expansion) and decodes absolute-indexed final tile (0, 65_408).
    assert!(
        !std::mem::needs_drop::<Exl3Decoder<'_>>(),
        "Exl3Decoder must hold borrowed views only (no owned heap buffers)"
    );
    let (k, n, w) = (128usize, 65_536usize, 16usize);
    let n_tiles = n / 16; // 4096
    let sub_bytes = 2 * w; // 32
    let mut wide_trellis = vec![0u8; 8 * n_tiles * sub_bytes];
    let mut rng = 0x51DE_1E6A_C700_0001u64;
    let last_n_tile = n_tiles - 8;
    let mut single_trellis = vec![0u8; 64 * sub_bytes];
    for tr in 0..8 {
        for tc in 0..8 {
            let wide_off = (tr * n_tiles + last_n_tile + tc) * sub_bytes;
            let single_off = (tr * 8 + tc) * sub_bytes;
            for b in 0..sub_bytes {
                let byte = (splitmix64(&mut rng) & 0xff) as u8;
                wide_trellis[wide_off + b] = byte;
                single_trellis[single_off + b] = byte;
            }
        }
    }
    let su_bytes: Vec<u8> = (0..8).flat_map(|_| (splitmix64(&mut rng) as u16).to_le_bytes()).collect();
    let mut sv_words = vec![0u16; n / 16];
    let tail_word_start = (n - 128) / 16;
    for w_slot in &mut sv_words[tail_word_start..tail_word_start + 8] {
        *w_slot = splitmix64(&mut rng) as u16;
    }
    let sv_bytes: Vec<u8> = sv_words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tail_sv_bytes: Vec<u8> =
        sv_words[tail_word_start..tail_word_start + 8].iter().flat_map(|x| x.to_le_bytes()).collect();

    fn build_wide<'a>(
        k: usize,
        n: usize,
        w: usize,
        trellis: &'a [u8],
        su_bytes: &'a [u8],
        sv_slice: &'a [u8],
    ) -> Result<Exl3Decoder<'a>, TranscodeError> {
        Exl3Decoder::try_new(Exl3Input {
            k,
            n,
            trellis_shape: [k / 16, n / 16, w],
            trellis_dtype: TrellisDtype::I16,
            trellis,
            markers: CodebookMarkers::default(),
            suh: None,
            su: Some(LegacySignView { dtype: LegacySignDtype::U16, len: k / 16, bytes: su_bytes }),
            svh: None,
            sv: Some(LegacySignView { dtype: LegacySignDtype::I16, len: n / 16, bytes: sv_slice }),
        })
    }
    let wide_dec = match build_wide(k, n, w, &wide_trellis, &su_bytes, &sv_bytes) {
        Ok(d) => d,
        Err(e) => panic!("wide legacy decoder failed: {e:?}"),
    };
    match (wide_dec.suh, wide_dec.svh) {
        (AxisScaleView::LegacySign(su_view), AxisScaleView::LegacySign(sv_view)) => {
            assert_eq!(su_view.as_ptr(), su_bytes.as_ptr(), "suh must borrow su_bytes in place");
            assert_eq!(su_view.len(), su_bytes.len(), "suh borrowed length mismatch");
            assert_eq!(sv_view.as_ptr(), sv_bytes.as_ptr(), "svh must borrow sv_bytes in place");
            assert_eq!(sv_view.len(), sv_bytes.len(), "svh borrowed length mismatch");
        }
        other => panic!("expected borrowed LegacySign views, got {other:?}"),
    }
    let single_dec = match build_wide(128, 128, w, &single_trellis, &su_bytes, &tail_sv_bytes) {
        Ok(d) => d,
        Err(e) => panic!("single tail decoder failed: {e:?}"),
    };
    let mut wide_out = vec![0u16; EXL3_TILE_ELEMS];
    let mut single_out = vec![0u16; EXL3_TILE_ELEMS];
    assert!(wide_dec.try_decode_tile(0, n - 128, &mut wide_out).is_ok());
    assert!(single_dec.try_decode_tile(0, 0, &mut single_out).is_ok());
    assert_eq!(wide_out, single_out, "wide legacy absolute-indexed tile must match standalone tile");

    // Mutating inactive word 0 must not change tile (0, n - 128); flipping active tail word bit 0 must.
    let mut sv_inact = sv_bytes.clone();
    sv_inact[0] ^= 0xff;
    let dec_inact = match build_wide(k, n, w, &wide_trellis, &su_bytes, &sv_inact) {
        Ok(d) => d,
        Err(e) => panic!("inactive-mut wide decoder failed: {e:?}"),
    };
    let mut out_inact = vec![0u16; EXL3_TILE_ELEMS];
    assert!(dec_inact.try_decode_tile(0, n - 128, &mut out_inact).is_ok());
    assert_eq!(out_inact, wide_out, "inactive early sign word must not affect tail tile");

    let mut sv_act = sv_bytes;
    sv_act[tail_word_start * 2] ^= 0x01;
    let dec_act = match build_wide(k, n, w, &wide_trellis, &su_bytes, &sv_act) {
        Ok(d) => d,
        Err(e) => panic!("active-mut wide decoder failed: {e:?}"),
    };
    let mut out_act = vec![0u16; EXL3_TILE_ELEMS];
    assert!(dec_act.try_decode_tile(0, n - 128, &mut out_act).is_ok());
    assert_ne!(out_act, wide_out, "active tail sign bit flip must alter decoded tail tile");

    // (b) Full-vector preflight rejects a late poisoned modern F16 scale at index `dim - 1`
    //     on both suh and svh during try_new without decoding that tile.
    let is_nf =
        |e: &TranscodeError| matches!(e, TranscodeError::NonFiniteDecodedWeightOrScale { .. });
    let (pk, pn) = (256usize, 4096usize);
    let p_trellis = vec![0u8; (pk / 16) * (pn / 16) * sub_bytes];
    let ok_suh: Vec<u8> = (0..pk).flat_map(|_| 0x3c00u16.to_le_bytes()).collect();
    let ok_svh: Vec<u8> = (0..pn).flat_map(|_| 0x3c00u16.to_le_bytes()).collect();
    fn try_modern<'a>(
        pk: usize,
        pn: usize,
        w: usize,
        trellis: &'a [u8],
        suh_b: &'a [u8],
        svh_b: &'a [u8],
    ) -> Result<Exl3Decoder<'a>, TranscodeError> {
        Exl3Decoder::try_new(Exl3Input {
            k: pk,
            n: pn,
            trellis_shape: [pk / 16, pn / 16, w],
            trellis_dtype: TrellisDtype::I16,
            trellis,
            markers: CodebookMarkers::default(),
            suh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: pk, bytes: suh_b }),
            su: None,
            svh: Some(ScaleF16View { dtype: ScaleF16Dtype::F16, len: pn, bytes: svh_b }),
            sv: None,
        })
    }

    let ok_modern = match try_modern(pk, pn, w, &p_trellis, &ok_suh, &ok_svh) {
        Ok(d) => d,
        Err(e) => panic!("valid modern decoder failed: {e:?}"),
    };
    match (ok_modern.suh, ok_modern.svh) {
        (AxisScaleView::ModernF16(suh_view), AxisScaleView::ModernF16(svh_view)) => {
            assert_eq!(suh_view.as_ptr(), ok_suh.as_ptr(), "suh must borrow ok_suh in place");
            assert_eq!(suh_view.len(), ok_suh.len(), "suh modern borrowed length mismatch");
            assert_eq!(svh_view.as_ptr(), ok_svh.as_ptr(), "svh must borrow ok_svh in place");
            assert_eq!(svh_view.len(), ok_svh.len(), "svh modern borrowed length mismatch");
        }
        other => panic!("expected borrowed ModernF16 views, got {other:?}"),
    }

    let mut late_svh = ok_svh.clone();
    late_svh[(pn - 1) * 2..pn * 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert_err_display(
        try_modern(pk, pn, w, &p_trellis, &ok_suh, &late_svh),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        is_nf,
        "late_poison_svh_dim_minus_1",
    );

    let mut late_suh = ok_suh;
    late_suh[(pk - 1) * 2..pk * 2].copy_from_slice(&0xfc00u16.to_le_bytes());
    assert_err_display(
        try_modern(pk, pn, w, &p_trellis, &late_suh, &ok_svh),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        is_nf,
        "late_poison_suh_dim_minus_1",
    );
}

pub(super) fn run_exact_killer() {
    lut_upstream_bits_and_fnv();
    half_dyadic_edges_and_fma_witness();
    dense_tiles_match_scalar_oracle();
    nonzero_offsets_and_legacy_scales();
    mutations_diverge();
    typed_refusals_and_untouched_output();
    bounded_zero_copy_scales_and_late_poison();
}
