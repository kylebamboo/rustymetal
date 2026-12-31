//! Exhaustive 0-ULP killer test suite for `reference::transcode::exl2`.

use super::*;
use crate::fp::{f16_to_f32, f32_to_f16};
use crate::ops::half::{f16_mul_rn, i16_to_f16_exact, is_finite_f16};
use crate::ops::ieee;
use crate::transcode::{
    ERR_INVALID_EXL2_TENSOR_LAYOUT, ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE, TranscodeError,
};

const FIX_Q_WEIGHT: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/q_weight.bin");
const FIX_Q_GROUPS: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/q_groups.bin");
const FIX_Q_SCALE: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/q_scale.bin");
const FIX_Q_SCALE_MAX: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/q_scale_max.bin");
const FIX_Q_INVPERM: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/q_invperm.bin");
const FIX_EXPECTED_NK: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/exl2/expected_nk.bin");

const FNV_EXL2_MIXED: u64 = 0x7950_f495_1056_7a60;
const BASE_K: usize = 192;
const BASE_N: usize = 257;
const BASE_NPAD: usize = 288;
const BASE_G: usize = 6;
const BASE_KPRIME: usize = 28;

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

fn base_input() -> Exl2Input<'static> {
    Exl2Input {
        profile: Exl2Profile::RawSerialized,
        k: BASE_K,
        n: BASE_N,
        q_weight_shape: [BASE_KPRIME, BASE_NPAD],
        q_weight_dtype: Exl2WordDtype::I32,
        q_weight: FIX_Q_WEIGHT,
        q_groups_len: BASE_G * 2,
        q_groups_dtype: Exl2GroupDtype::U16,
        q_groups: FIX_Q_GROUPS,
        q_scale_shape: [BASE_G, BASE_NPAD / 8],
        q_scale_dtype: Exl2WordDtype::I32,
        q_scale: FIX_Q_SCALE,
        q_scale_max_len: BASE_G,
        q_scale_max_dtype: Exl2ScaleMaxDtype::F16,
        q_scale_max: FIX_Q_SCALE_MAX,
        q_invperm: Exl2PermView {
            dtype: Exl2PermDtype::I32,
            len: BASE_K,
            bytes: FIX_Q_INVPERM,
        },
        q_perm: None,
    }
}

fn assert_u16_bits_match_bytes(got: &[u16], expected_bytes: &[u8], ctx: &str) {
    assert_eq!(got.len() * 2, expected_bytes.len(), "{ctx}: byte length mismatch");
    let mut max_abs_err = 0.0f64;
    for (i, (&g, chunk)) in got.iter().zip(expected_bytes.as_chunks::<2>().0.iter()).enumerate() {
        let want = u16::from_le_bytes(*chunk);
        assert!(is_finite_f16(g), "{ctx}[{i}]: non-finite output {g:#06x}");
        assert_eq!(g, want, "{ctx}[{i}]: got {g:#06x} != want {want:#06x}");
        let d = (f64::from(f16_to_f32(g)) - f64::from(f16_to_f32(want))).abs();
        if d > max_abs_err {
            max_abs_err = d;
        }
    }
    assert!(max_abs_err == 0.0, "{ctx}: max_abs_err {max_abs_err} != 0.0");
}

fn mixed_strip_matches_stock_reconstruct() {
    let dec = match Exl2Decoder::try_new(base_input()) {
        Ok(d) => d,
        Err(e) => panic!("Exl2Decoder::try_new failed: {e:?}"),
    };
    assert_eq!(dec.k(), BASE_K);
    assert_eq!(dec.n(), BASE_N);
    assert_eq!(dec.n_pad(), BASE_NPAD);
    assert_eq!(dec.groups().len(), BASE_G);

    // Default 256-column strip boundary splits N=257 into 256 + 1.
    let (w0, s0) = match dec.try_decode_strip(0, usize::MAX) {
        Ok(v) => v,
        Err(e) => panic!("strip 0 failed: {e:?}"),
    };
    assert_eq!(w0, 256);
    let (w1, s1) = match dec.try_decode_strip(256, usize::MAX) {
        Ok(v) => v,
        Err(e) => panic!("strip 1 failed: {e:?}"),
    };
    assert_eq!(w1, 1);

    let mut full = Vec::with_capacity(BASE_N * BASE_K);
    full.extend_from_slice(&s0);
    full.extend_from_slice(&s1);
    assert_u16_bits_match_bytes(&full, FIX_EXPECTED_NK, "exl2_mixed_strip");
    assert_eq!(fnv1a64_u16_le(&full), FNV_EXL2_MIXED);

    // Exercise matching q_perm + U16/raw-I16 carriers for q_groups and permutations.
    let mut inv_u16 = Vec::with_capacity(BASE_K * 2);
    let mut perm_vec = vec![0u16; BASE_K];
    for (k, chunk) in FIX_Q_INVPERM.as_chunks::<4>().0.iter().enumerate() {
        let p = i32::from_le_bytes(*chunk) as u16;
        inv_u16.extend_from_slice(&p.to_le_bytes());
        perm_vec[usize::from(p)] = k as u16;
    }
    let perm_u16: Vec<u8> = perm_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
    for (g_dt, p_dt) in [
        (Exl2GroupDtype::I16, Exl2PermDtype::U16),
        (Exl2GroupDtype::U16, Exl2PermDtype::I16),
    ] {
        let mut inp = base_input();
        inp.q_groups_dtype = g_dt;
        inp.q_invperm = Exl2PermView { dtype: p_dt, len: BASE_K, bytes: &inv_u16 };
        inp.q_perm = Some(Exl2PermView { dtype: p_dt, len: BASE_K, bytes: &perm_u16 });
        let d = match Exl2Decoder::try_new(inp) {
            Ok(d) => d,
            Err(e) => panic!("U16/I16 carrier try_new failed: {e:?}"),
        };
        let (_, tail) = match d.try_decode_strip(256, usize::MAX) {
            Ok(v) => v,
            Err(e) => panic!("U16/I16 tail strip failed: {e:?}"),
        };
        assert_eq!(tail, s1);
    }

    // K = 65_536 boundary case exercising index 65_535 under raw I16 (bits 0xffff) and U16.
    let k_max = EXL2_MAX_K;
    let n_min = 1usize;
    let n_pad = 32usize;
    let k_packed = k_max / 16; // 2-bit: 16 weights per 32-bit word -> 4096 packed rows
    let q_weight = vec![0u8; k_packed * n_pad * 4];
    let q_groups: Vec<u8> = [2u16, 0u16].iter().flat_map(|v| v.to_le_bytes()).collect();
    let q_scale = vec![0u8; 4 * 4];
    let q_scale_max = 0x3c00u16.to_le_bytes();
    // Reverse permutation so logical row 0 maps to packed row 65_535 (0xffff).
    let mut inv_65k = Vec::with_capacity(k_max * 2);
    for k in 0..k_max {
        inv_65k.extend_from_slice(&((k_max - 1 - k) as u16).to_le_bytes());
    }
    for dt in [Exl2PermDtype::U16, Exl2PermDtype::I16] {
        let dec65 = match Exl2Decoder::try_new(Exl2Input {
            profile: Exl2Profile::RawSerialized,
            k: k_max,
            n: n_min,
            q_weight_shape: [k_packed, n_pad],
            q_weight_dtype: Exl2WordDtype::I32,
            q_weight: &q_weight,
            q_groups_len: 2,
            q_groups_dtype: Exl2GroupDtype::U16,
            q_groups: &q_groups,
            q_scale_shape: [1, 4],
            q_scale_dtype: Exl2WordDtype::I32,
            q_scale: &q_scale,
            q_scale_max_len: 1,
            q_scale_max_dtype: Exl2ScaleMaxDtype::F16,
            q_scale_max: &q_scale_max,
            q_invperm: Exl2PermView { dtype: dt, len: k_max, bytes: &inv_65k },
            q_perm: Some(Exl2PermView { dtype: dt, len: k_max, bytes: &inv_65k }),
        }) {
            Ok(d) => d,
            Err(e) => panic!("K=65536 ({dt:?}) try_new failed: {e:?}"),
        };
        let (cols, vals) = match dec65.try_decode_strip(0, k_max * 2) {
            Ok(v) => v,
            Err(e) => panic!("K=65536 decode failed: {e:?}"),
        };
        assert_eq!(cols, 1);
        assert_eq!(vals.len(), k_max);
        // code=0, b=2 -> centered=-2, nibble=0 -> factor=1, h=2^-8 -> s=2^-8 -> v=-2^-7 = 0xa000
        assert_eq!(vals[0], 0xa000);
        assert_eq!(vals[k_max - 1], 0xa000);
    }
}

fn scale_rounding_and_seams() {
    // Subnormal h witnesses from raw q_scale_max * 2^-8.
    assert_eq!(f16_mul_rn(0x0100, EXL2_PRESCALE_F16), 0x0001);
    assert_eq!(f16_mul_rn(0x0080, EXL2_PRESCALE_F16), 0x0000);
    assert_eq!(f16_mul_rn(0x0081, EXL2_PRESCALE_F16), 0x0001);

    // Witness 1: eliding rounding point 1 (h = RN16(max * 2^-8)) diverges.
    // raw_max = 0x0080 -> h = 0x0000 -> s = 0x0000; skipping point 1 gives 128*2^-24*2^-8*256 = 2^-17 != 0.
    let raw_max_1 = 0x0080u16;
    let h_1 = f16_mul_rn(raw_max_1, EXL2_PRESCALE_F16);
    let s_exact_1 = f16_mul_rn(i16_to_f16_exact(256), h_1);
    let s_elide_1 =
        f32_to_f16(ieee::mul(ieee::mul(f16_to_f32(raw_max_1), f16_to_f32(EXL2_PRESCALE_F16)), 256.0));
    assert_eq!(s_exact_1, 0x0000);
    assert_ne!(s_elide_1, s_exact_1, "eliding point 1 must diverge");

    // Witness 2: eliding rounding point 2 (s = RN16((nibble+1)^2 * h)) diverges.
    // Choose h = 0x3c01 (1 + 2^-10), nibble = 2 ((2+1)^2 = 9), centered = 3:
    // s = RN16(9 * (1 + 2^-10)) = RN16(9 + 9*2^-10) -> rounds in F16; fused F32 differs.
    let mut found_p2 = false;
    for nib in 0i16..16 {
        let sq = (nib + 1) * (nib + 1);
        let h = 0x3c01u16;
        let s_f16 = f16_mul_rn(i16_to_f16_exact(sq), h);
        for c in [-3i16, 3, 5, 7, -11, 13] {
            let v_exact = f16_mul_rn(i16_to_f16_exact(c), s_f16);
            let v_elide = f32_to_f16(ieee::mul(
                f32::from(c),
                ieee::mul(f32::from(sq), f16_to_f32(h)),
            ));
            if v_exact != v_elide {
                found_p2 = true;
                break;
            }
        }
        if found_p2 {
            break;
        }
    }
    assert!(found_p2, "eliding point 2 must diverge on pinned witness");

    // Signed zero witness: negative scale with centered code == 0 produces -0.0; positive gives +0.0.
    let s_neg = f16_mul_rn(i16_to_f16_exact(1), f16_mul_rn(0xba00, EXL2_PRESCALE_F16));
    let s_pos = f16_mul_rn(i16_to_f16_exact(1), f16_mul_rn(0x3a00, EXL2_PRESCALE_F16));
    assert_eq!(f16_mul_rn(i16_to_f16_exact(0), s_neg), 0x8000);
    assert_eq!(f16_mul_rn(i16_to_f16_exact(0), s_pos), 0x0000);

    // Verify 3-, 5-, and 6-bit word-seam crossings directly against unpack_code.
    let dec = match Exl2Decoder::try_new(base_input()) {
        Ok(d) => d,
        Err(e) => panic!("base_input failed: {e:?}"),
    };
    for (g_idx, seam_j, b) in [(1usize, 5usize, 6u8), (2, 6, 5), (4, 10, 3)] {
        let g = &dec.groups()[g_idx];
        assert_eq!(g.bits, b);
        let c = 17usize;
        let got = match unpack_code(FIX_Q_WEIGHT, BASE_NPAD, g, seam_j, c) {
            Ok(v) => v,
            Err(e) => panic!("unpack_code seam b={b} failed: {e:?}"),
        };
        let bp = seam_j * usize::from(b);
        let r0 = g.packed_start + bp / 32;
        let bo = bp % 32;
        assert!(bo + usize::from(b) > 32, "seam_j={seam_j} for b={b} must cross word boundary");
        let o0 = (r0 * BASE_NPAD + c) * 4;
        let o1 = ((r0 + 1) * BASE_NPAD + c) * 4;
        let w0 = u32::from_le_bytes([
            FIX_Q_WEIGHT[o0],
            FIX_Q_WEIGHT[o0 + 1],
            FIX_Q_WEIGHT[o0 + 2],
            FIX_Q_WEIGHT[o0 + 3],
        ]);
        let w1 = u32::from_le_bytes([
            FIX_Q_WEIGHT[o1],
            FIX_Q_WEIGHT[o1 + 1],
            FIX_Q_WEIGHT[o1 + 2],
            FIX_Q_WEIGHT[o1 + 3],
        ]);
        let want = (((w0 >> bo) | (w1 << (32 - bo))) & ((1u32 << b) - 1)) as u16;
        assert_eq!(got, want);
        // Wrong stride mutant (N instead of Npad) diverges.
        let bad_off = (r0 * BASE_N + c) * 4;
        let bad_w0 = u32::from_le_bytes([
            FIX_Q_WEIGHT[bad_off],
            FIX_Q_WEIGHT[bad_off + 1],
            FIX_Q_WEIGHT[bad_off + 2],
            FIX_Q_WEIGHT[bad_off + 3],
        ]);
        assert_ne!(bad_w0, w0, "wrong same-column stride mutant must diverge");
    }

    // Wrong permutation direction mutant (using q_perm in place of q_invperm) diverges.
    let mut perm_i32 = vec![0i32; BASE_K];
    for (k, chunk) in FIX_Q_INVPERM.as_chunks::<4>().0.iter().enumerate() {
        perm_i32[i32::from_le_bytes(*chunk) as usize] = k as i32;
    }
    let perm_bytes: Vec<u8> = perm_i32.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut swapped_inp = base_input();
    swapped_inp.q_invperm = Exl2PermView { dtype: Exl2PermDtype::I32, len: BASE_K, bytes: &perm_bytes };
    let swapped_dec = match Exl2Decoder::try_new(swapped_inp) {
        Ok(d) => d,
        Err(e) => panic!("swapped perm decoder failed: {e:?}"),
    };
    let (_, ref_c0) = match dec.try_decode_strip(0, BASE_K * 2) {
        Ok(v) => v,
        Err(e) => panic!("ref col0 failed: {e:?}"),
    };
    let (_, mut_c0) = match swapped_dec.try_decode_strip(0, BASE_K * 2) {
        Ok(v) => v,
        Err(e) => panic!("swapped col0 failed: {e:?}"),
    };
    assert_ne!(ref_c0, mut_c0, "non-involutive permutation direction mutant must diverge");
}

fn strip_cap_and_padding_trim() {
    let dec = match Exl2Decoder::try_new(base_input()) {
        Ok(d) => d,
        Err(e) => panic!("base_input failed: {e:?}"),
    };
    let row_bytes = BASE_K * 2;

    // Exact 1-row cap and multi-row small caps stitched across all 257 cols match expected_nk.
    for cap in [row_bytes, row_bytes * 7 + 13, row_bytes * 64] {
        let mut stitched = Vec::with_capacity(BASE_N * BASE_K);
        let mut n_start = 0usize;
        while n_start < BASE_N {
            let (cols, buf) = match dec.try_decode_strip(n_start, cap) {
                Ok(v) => v,
                Err(e) => panic!("capped strip cap={cap} start={n_start} failed: {e:?}"),
            };
            assert!((1..=EXL2_MAX_STRIP_COLS).contains(&cols));
            assert!(buf.len() * 2 <= cap);
            stitched.extend_from_slice(&buf);
            n_start += cols;
        }
        assert_u16_bits_match_bytes(&stitched, FIX_EXPECTED_NK, &format!("stitched_cap_{cap}"));
    }

    // Nonzero column start slice matches exact sub-range of expected_nk.
    let (cols, slice) = match dec.try_decode_strip(17, row_bytes * 11) {
        Ok(v) => v,
        Err(e) => panic!("nonzero n_start=17 failed: {e:?}"),
    };
    assert_eq!(cols, 11);
    assert_u16_bits_match_bytes(
        &slice,
        &FIX_EXPECTED_NK[17 * row_bytes..(17 + 11) * row_bytes],
        "nonzero_n_start_17",
    );

    // Poisoning padding columns [257..288) must have zero effect on logical [0..257) output.
    let mut poisoned_w = FIX_Q_WEIGHT.to_vec();
    for r in 0..BASE_KPRIME {
        for c in BASE_N..BASE_NPAD {
            let off = (r * BASE_NPAD + c) * 4;
            poisoned_w[off..off + 4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        }
    }
    let mut poisoned_s = FIX_Q_SCALE.to_vec();
    for g in 0..BASE_G {
        for word_c in (BASE_N / 8 + 1)..(BASE_NPAD / 8) {
            let off = (g * (BASE_NPAD / 8) + word_c) * 4;
            poisoned_s[off..off + 4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        }
    }
    let mut inp = base_input();
    inp.q_weight = &poisoned_w;
    inp.q_scale = &poisoned_s;
    let dec_p = match Exl2Decoder::try_new(inp) {
        Ok(d) => d,
        Err(e) => panic!("poisoned padding decoder failed: {e:?}"),
    };
    let (_, p0) = match dec_p.try_decode_strip(0, usize::MAX) {
        Ok(v) => v,
        Err(e) => panic!("poisoned strip 0 failed: {e:?}"),
    };
    let (_, p1) = match dec_p.try_decode_strip(256, usize::MAX) {
        Ok(v) => v,
        Err(e) => panic!("poisoned strip 1 failed: {e:?}"),
    };
    let mut p_full = Vec::with_capacity(BASE_N * BASE_K);
    p_full.extend_from_slice(&p0);
    p_full.extend_from_slice(&p1);
    assert_u16_bits_match_bytes(&p_full, FIX_EXPECTED_NK, "padding_trim_isolation");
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

fn typed_refusals() {
    let is_lay = |e: &TranscodeError| matches!(e, TranscodeError::InvalidExl2TensorLayout { .. });
    let is_nf =
        |e: &TranscodeError| matches!(e, TranscodeError::NonFiniteDecodedWeightOrScale { .. });

    // Profile refusal.
    {
        let mut inp = base_input();
        inp.profile = Exl2Profile::RuntimePrescaled;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "profile");
    }
    // K/N/Npad bounds & overflow.
    for (k, n, lbl) in [(0, 32, "k=0"), (EXL2_MAX_K + 1, 32, "k>65536"), (32, 0, "n=0"), (32, usize::MAX, "npad_ov")] {
        let mut inp = base_input();
        inp.k = k;
        inp.n = n;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, lbl);
    }
    // Illegal 7-bit, ascending, nonzero-first, repeated start, out-of-bounds start, non-integral,
    // integral-but-not-32-divisible, aggregate K mismatch.
    type BadGroupCase<'a> = (&'a str, &'a [(u16, u16)], usize);
    let bad_groups: &[BadGroupCase<'_>] = &[
        ("7bit", &[(7, 0), (6, 8), (5, 14), (4, 19), (3, 23), (2, 26)], BASE_K),
        ("ascending", &[(6, 0), (8, 8), (5, 14), (4, 19), (3, 23), (2, 26)], BASE_K),
        ("nonzero_first", &[(8, 1), (6, 8), (5, 14), (4, 19), (3, 23), (2, 26)], BASE_K),
        ("repeated_start", &[(8, 0), (6, 8), (5, 8), (4, 19), (3, 23), (2, 26)], BASE_K),
        ("oob_start", &[(8, 0), (6, 8), (5, 14), (4, 19), (3, 23), (2, 28)], BASE_K),
        ("non_integral", &[(8, 0), (6, 8), (5, 14), (4, 19), (3, 24), (2, 26)], BASE_K),
        ("not_div32", &[(8, 0), (6, 7), (5, 14), (4, 19), (3, 23), (2, 26)], BASE_K),
        ("agg_k_mismatch", &[(8, 0), (6, 8), (5, 14), (4, 19), (3, 23), (2, 26)], BASE_K + 32),
    ];
    for &(lbl, pairs, k_val) in bad_groups {
        let gbytes: Vec<u8> = pairs.iter().flat_map(|&(b, s)| [b.to_le_bytes(), s.to_le_bytes()]).flatten().collect();
        let mut inp = base_input();
        inp.k = k_val;
        inp.q_groups = &gbytes;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, lbl);
    }

    // Wrong dtype and length checks on every tensor.
    {
        let mut inp = base_input();
        inp.q_weight_dtype = Exl2WordDtype::Other;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qw_dt");
    }
    {
        let mut inp = base_input();
        inp.q_weight = &FIX_Q_WEIGHT[..FIX_Q_WEIGHT.len() - 4];
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qw_len");
    }
    {
        let mut inp = base_input();
        inp.q_groups_dtype = Exl2GroupDtype::Other;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qg_dt");
    }
    {
        let mut inp = base_input();
        inp.q_scale_dtype = Exl2WordDtype::Other;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qs_dt");
    }
    {
        let mut inp = base_input();
        inp.q_scale = &FIX_Q_SCALE[..FIX_Q_SCALE.len() - 4];
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qs_len");
    }
    {
        let mut inp = base_input();
        inp.q_scale_max_dtype = Exl2ScaleMaxDtype::Other;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qsm_dt");
    }
    {
        let mut inp = base_input();
        inp.q_invperm.dtype = Exl2PermDtype::Other;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "qip_dt");
    }

    // Duplicate, negative, out-of-range q_invperm, and inconsistent q_perm pair.
    {
        let mut dup = FIX_Q_INVPERM.to_vec();
        let first = [dup[0], dup[1], dup[2], dup[3]];
        dup[4..8].copy_from_slice(&first);
        let mut inp = base_input();
        inp.q_invperm.bytes = &dup;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "dup_invperm");
    }
    {
        let mut neg = FIX_Q_INVPERM.to_vec();
        neg[0..4].copy_from_slice(&(-1i32).to_le_bytes());
        let mut inp = base_input();
        inp.q_invperm.bytes = &neg;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "neg_invperm");
    }
    {
        let mut oob = FIX_Q_INVPERM.to_vec();
        oob[0..4].copy_from_slice(&(BASE_K as i32).to_le_bytes());
        let mut inp = base_input();
        inp.q_invperm.bytes = &oob;
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "oob_invperm");
    }
    {
        let mut inp = base_input();
        // Passing q_invperm itself as q_perm fails since q_invperm is non-involutive.
        inp.q_perm = Some(inp.q_invperm);
        assert_err_display(Exl2Decoder::try_new(inp), ERR_INVALID_EXL2_TENSOR_LAYOUT, is_lay, "bad_perm_pair");
    }

    // Strip cap too small (1 byte below one column) and out-of-range n_start.
    let ok_dec = match Exl2Decoder::try_new(base_input()) {
        Ok(d) => d,
        Err(e) => panic!("ok_dec failed: {e:?}"),
    };
    assert_err_display(
        ok_dec.try_decode_strip(0, BASE_K * 2 - 1),
        ERR_INVALID_EXL2_TENSOR_LAYOUT,
        is_lay,
        "cap_below_one_col",
    );
    assert_err_display(
        ok_dec.try_decode_strip(BASE_N, usize::MAX),
        ERR_INVALID_EXL2_TENSOR_LAYOUT,
        is_lay,
        "n_start_oob",
    );

    // Non-finite q_scale_max and finite-scale decode overflow.
    for poison in [0x7c00u16, 0xfc00, 0x7e00] {
        let mut bad_max = FIX_Q_SCALE_MAX.to_vec();
        bad_max[0..2].copy_from_slice(&poison.to_le_bytes());
        let mut inp = base_input();
        inp.q_scale_max = &bad_max;
        assert_err_display(
            Exl2Decoder::try_new(inp),
            ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
            is_nf,
            "poison_q_scale_max",
        );
    }
    // Finite raw_max=0x7bff (65504) -> h=255.875 -> nibble=15 -> factor=256 -> s=256*255.875=65504
    // -> 8-bit centered=-128 -> v = -128 * 65504 -> -Inf!
    {
        let mut huge_max = FIX_Q_SCALE_MAX.to_vec();
        huge_max[0..2].copy_from_slice(&0x7bffu16.to_le_bytes());
        let mut huge_scale = FIX_Q_SCALE.to_vec();
        huge_scale[0..4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        let mut inp = base_input();
        inp.q_scale_max = &huge_max;
        inp.q_scale = &huge_scale;
        let dec = match Exl2Decoder::try_new(inp) {
            Ok(d) => d,
            Err(e) => panic!("finite huge max decoder should construct: {e:?}"),
        };
        assert_err_display(
            dec.try_decode_strip(0, BASE_K * 2),
            ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
            is_nf,
            "finite_scale_weight_overflow",
        );
    }
}

pub(super) fn run_exact_killer() {
    mixed_strip_matches_stock_reconstruct();
    scale_rounding_and_seams();
    strip_cap_and_padding_trim();
    typed_refusals();
}
