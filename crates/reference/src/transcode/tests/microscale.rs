//! Mandatory CPU-only killer test (`microscale_exact_killer`) and exhaustive dyadic MXFP8 oracle.

use super::{
    assert_invalid_scale, assert_non_finite, assert_requires_requant, assert_unsupported, must_ok,
};
use crate::transcode::affine::UsedCodes;
use crate::transcode::microscale::{
    E2m1ZeroPolicy, Nvfp4OuterScale, certify_ct_reciprocal_export, choose_mxfp4_to_nvfp4_k,
    decode_fp8_block_scale, decode_mxfp8_elem, fold_nvfp4_block_to_mlx, resolve_nvfp4_outer_scale,
    transcode_mxfp4_to_nvfp4_rows, transcode_nvfp4_to_mxfp4_rows, validate_e8m0_scale,
    validate_ue4m3_scale,
};
use crate::transcode::DecodeSchedule;

fn dyadic_mxfp8_oracle(q: u8, e: u8, schedule: DecodeSchedule) -> Option<u32> {
    let sign = u32::from(q >> 7) << 31;
    let q_exp = (q >> 3) & 0x0f;
    let q_man = q & 0x07;
    if q_exp == 0 && q_man == 0 {
        return Some(sign);
    }
    let (sig, exp_q): (u32, i32) = if q_exp == 0 {
        (u32::from(q_man), -9)
    } else {
        (8 + u32::from(q_man), i32::from(q_exp) - 10)
    };
    let leading = 31 - sig.leading_zeros();
    let norm_sig = sig << (23 - leading);
    let bin_exp = exp_q + (i32::from(e) - 127) + (leading as i32);
    if bin_exp > 127 {
        return None;
    }
    if bin_exp >= -126 {
        let biased = (bin_exp + 127) as u32;
        return Some(sign | (biased << 23) | (norm_sig & 0x007f_ffff));
    }
    match schedule {
        DecodeSchedule::T2AppleGpuF32 => Some(sign),
        DecodeSchedule::IeeeF64ToRn32 => {
            let shift = (-126 - bin_exp) as u32;
            if shift >= 25 {
                return Some(sign);
            }
            let q_sub = norm_sig >> shift;
            let rem = norm_sig & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            let mut m = q_sub;
            if rem > half || (rem == half && (m & 1) == 1) {
                m += 1;
            }
            Some(sign | m)
        }
    }
}

fn make_mxfp4_block(e: u8, nibble: u8) -> [u8; 17] {
    let mut blk = [0u8; 17];
    blk[0] = e;
    let byte = (nibble & 0x0f) | ((nibble & 0x0f) << 4);
    blk[1..17].fill(byte);
    blk
}

pub(in crate::transcode) fn run_microscale_exact_killer() {
    let (mut nv_out, mut s2_out) = ([0u8; 36], [0.0_f32; 1]);
    let mut mx_e00 = [0u8; 34];
    mx_e00[0..17].copy_from_slice(&make_mxfp4_block(0x00, 4));
    mx_e00[17..34].copy_from_slice(&make_mxfp4_block(0x00, 0));
    assert_requires_requant(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_e00, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "MXFP4 e=0x00 kv=4 flush",
    );

    let mut mx_e01 = [0u8; 34];
    mx_e01[0..17].copy_from_slice(&make_mxfp4_block(0x01, 2));
    mx_e01[17..34].copy_from_slice(&make_mxfp4_block(0x01, 0));
    assert_requires_requant(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_e01, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "MXFP4 e=0x01 kv=2 flush",
    );

    let mut mx_eff_zero = [0u8; 34];
    mx_eff_zero[0] = 0xff;
    mx_eff_zero[17] = 127;
    assert_invalid_scale(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_eff_zero, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "E8M0 0xff rejected on zero block",
    );
    assert_invalid_scale(validate_e8m0_scale(0xff), "validate_e8m0_scale(0xff)");

    let mut mx_fe_ok = [0u8; 34];
    mx_fe_ok[0..17].copy_from_slice(&make_mxfp4_block(0xfe, 2));
    mx_fe_ok[17..34].copy_from_slice(&make_mxfp4_block(0xfe, 2));
    must_ok(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_fe_ok, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "e=0xfe kv=2 passes",
    );
    let mut mx_fe_ovf = [0u8; 34];
    mx_fe_ovf[0..17].copy_from_slice(&make_mxfp4_block(0xfe, 7));
    mx_fe_ovf[17..34].copy_from_slice(&make_mxfp4_block(0xfe, 0));
    assert_non_finite(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_fe_ovf, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "e=0xfe kv=12 overflows",
    );

    let pair_code8 = [0x88u8; 8];
    assert_eq!(
        must_ok(
            fold_nvfp4_block_to_mlx(0x38, 1.0, &pair_code8, E2m1ZeroPolicy::StrictOcpSignedZero, E2m1ZeroPolicy::StrictOcpSignedZero),
            "code 8 matching strict policy",
        ),
        0x00
    );
    assert_requires_requant(
        fold_nvfp4_block_to_mlx(0x38, 1.0, &pair_code8, E2m1ZeroPolicy::StrictOcpSignedZero, E2m1ZeroPolicy::GgufCollapsedPlusZero),
        "code 8 mismatched zero policy at s2=1.0",
    );

    for ok_b in [0x00u8, 0x01, 0x7e] {
        must_ok(validate_ue4m3_scale(ok_b), "valid UE4M3 byte");
    }
    for bad_b in [0x7fu8, 0x80, 0xb8, 0xff] {
        assert_invalid_scale(validate_ue4m3_scale(bad_b), "invalid UE4M3 byte");
    }

    let mut mx_span17 = [0u8; 34];
    mx_span17[0..17].copy_from_slice(&make_mxfp4_block(2, 2));
    mx_span17[17..34].copy_from_slice(&make_mxfp4_block(19, 2));
    must_ok(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_span17, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "17-binade delta passes",
    );
    let mut mx_rt = [0u8; 34];
    must_ok(
        transcode_nvfp4_to_mxfp4_rows(
            &nv_out, &s2_out, 1, 64,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut mx_rt,
        ),
        "NVFP4 -> MXFP4 roundtrip",
    );
    assert_eq!(mx_rt, mx_span17);

    let mut nv_diff = nv_out;
    nv_diff[1] = 0x38;
    assert_requires_requant(
        transcode_nvfp4_to_mxfp4_rows(
            &nv_diff, &s2_out, 1, 64,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut mx_rt,
        ),
        "NV16 differing live halves",
    );

    let mut mx_span18 = [0u8; 34];
    mx_span18[0..17].copy_from_slice(&make_mxfp4_block(2, 2));
    mx_span18[17..34].copy_from_slice(&make_mxfp4_block(20, 2));
    assert_requires_requant(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_span18, 1, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_out, &mut s2_out,
        ),
        "18-binade delta refused",
    );

    assert_eq!(must_ok(choose_mxfp4_to_nvfp4_k(127, 127, false), "k max 127"), 127);
    assert_eq!(must_ok(choose_mxfp4_to_nvfp4_k(127, 127, true), "k max 126 reciprocal"), 126);
    assert_eq!(must_ok(choose_mxfp4_to_nvfp4_k(-127, -127, false), "k min -127"), -118);
    assert_requires_requant(choose_mxfp4_to_nvfp4_k(-127, 127, false), "full E8M0 span requant");
    for bad_p in [i32::MIN, -128, 128, i32::MAX] {
        assert_unsupported(choose_mxfp4_to_nvfp4_k(bad_p, bad_p, false), "out-of-domain E8M0 exp");
    }
    assert_eq!(must_ok(resolve_nvfp4_outer_scale(Nvfp4OuterScale::CompressedTensorsReciprocal(4.0)), "CT 1/4"), 0.25);
    let mut u2 = UsedCodes::empty();
    u2.insert(2);
    assert_eq!(must_ok(certify_ct_reciprocal_export(0.25, &[0x38], &[u2], E2m1ZeroPolicy::GgufCollapsedPlusZero), "CT exact recip"), 4.0);
    let mut u16_bad = UsedCodes::empty();
    u16_bad.insert(16);
    let mut u0_16_bad = UsedCodes::empty();
    u0_16_bad.insert(0);
    u0_16_bad.insert(16);
    for (bad_u, lbl) in [(UsedCodes::empty(), "CT empty mask"), (u16_bad, "CT {16}"), (u0_16_bad, "CT {0,16}")] {
        assert_unsupported(
            certify_ct_reciprocal_export(0.25, &[0x38], &[bad_u], E2m1ZeroPolicy::GgufCollapsedPlusZero),
            lbl,
        );
    }
    assert_requires_requant(
        certify_ct_reciprocal_export(f32::from_bits(254 << 23), &[0x38], &[u2], E2m1ZeroPolicy::GgufCollapsedPlusZero),
        "CT reciprocal of 2^127",
    );
    assert_requires_requant(
        certify_ct_reciprocal_export(f32::from_bits(0x3fff_ffff), &[0x38], &[u2], E2m1ZeroPolicy::GgufCollapsedPlusZero),
        "CT reciprocal 1/(1/s2) != s2 on 0x3fff_ffff",
    );

    // Reverse NVFP4 -> MXFP4 witness mapping finite weights to reserved E8M0 0xff -> InvalidScale.
    let mut nv_to_eff = [0u8; 36];
    nv_to_eff[0..4].fill(0x40);
    nv_to_eff[4..36].fill(0x11);
    let s2_pow127 = [f32::from_bits(254 << 23)];
    assert_invalid_scale(
        transcode_nvfp4_to_mxfp4_rows(
            &nv_to_eff, &s2_pow127, 1, 64,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut mx_rt,
        ),
        "reverse NVFP4 -> MXFP4 d=0x40 s2=2^127 maps to reserved E8M0 0xff",
    );

    // O(1) extrema scratch across N=524,289, K=64 (would exceed 4 MiB with Vec<i32> extrema).
    let n_big = 524_289usize;
    let mut mx_big = vec![0u8; n_big * 34];
    for r in 0..n_big {
        let e = if r == n_big - 1 { 130 } else { 127 };
        mx_big[r * 34] = e;
        mx_big[r * 34 + 1] = 0x22;
        mx_big[r * 34 + 17] = e;
        mx_big[r * 34 + 18] = 0x22;
    }
    let mut nv_big = vec![0u8; n_big * 36];
    let mut s2_big = vec![0.0_f32; n_big];
    must_ok(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_big, n_big, 64, false, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_big, &mut s2_big,
        ),
        "N=524289 shared s2 O(1) extrema scratch",
    );
    assert_eq!(s2_big[0], 512.0);
    assert_eq!(s2_big[n_big - 1], 512.0);
    must_ok(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_big, n_big, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_big, &mut s2_big,
        ),
        "N=524289 per-row s2 O(1) extrema scratch",
    );
    assert_eq!(s2_big[0], 512.0);
    assert_eq!(s2_big[n_big - 1], 4096.0);
    // Reserved 0xff on an all-zero block in the final row must still fail closed in both modes.
    mx_big[(n_big - 1) * 34 + 17] = 0xff;
    mx_big[(n_big - 1) * 34 + 18] = 0x00;
    for per_row in [false, true] {
        assert_invalid_scale(
            transcode_mxfp4_to_nvfp4_rows(
                &mx_big, n_big, 64, per_row, false,
                E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
                &mut nv_big, &mut s2_big,
            ),
            "N=524289 trailing zero-block 0xff rejected",
        );
    }

    let mut mx_2r = [0u8; 68];
    mx_2r[0..17].copy_from_slice(&make_mxfp4_block(2, 2));
    mx_2r[17..34].copy_from_slice(&make_mxfp4_block(2, 2));
    mx_2r[34..51].copy_from_slice(&make_mxfp4_block(40, 2));
    mx_2r[51..68].copy_from_slice(&make_mxfp4_block(40, 2));
    let (mut nv_2r, mut s2_2r) = ([0u8; 72], [0.0_f32; 2]);
    assert_requires_requant(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_2r, 2, 64, false, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_2r, &mut s2_2r,
        ),
        "38-binade cross-row span refuses shared s2",
    );
    must_ok(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_2r, 2, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_2r, &mut s2_2r,
        ),
        "per-row s2 succeeds",
    );
    assert_ne!(s2_2r[0].to_bits(), s2_2r[1].to_bits());

    // Mixed-failure precedence: row 0 infeasible (127 vs 145) + row 1 all-zero 0xff -> InvalidScale.
    let mut mx_mixed = [0u8; 68];
    mx_mixed[0..17].copy_from_slice(&make_mxfp4_block(127, 2));
    mx_mixed[17..34].copy_from_slice(&make_mxfp4_block(145, 2));
    mx_mixed[34] = 0xff;
    mx_mixed[51] = 127;
    let (mut nv_sent, mut s2_sent) = ([0xa5u8; 72], [f32::from_bits(0x3f12_3456); 2]);
    assert_invalid_scale(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_mixed, 2, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_sent, &mut s2_sent,
        ),
        "per-row infeasible row 0 + row 1 zero-block 0xff must return InvalidScale",
    );
    assert!(nv_sent.iter().all(|&b| b == 0xa5), "sentinel nv_out must remain untouched");
    assert!(s2_sent.iter().all(|&v| v.to_bits() == 0x3f12_3456), "sentinel s2_out untouched");
    // Control: once row 1 scale is valid, row 0 infeasibility surfaces RequiresRequant untouched.
    mx_mixed[34] = 127;
    assert_requires_requant(
        transcode_mxfp4_to_nvfp4_rows(
            &mx_mixed, 2, 64, true, false,
            E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero,
            &mut nv_sent, &mut s2_sent,
        ),
        "per-row infeasible row 0 with valid row 1 scales returns RequiresRequant",
    );
    assert!(nv_sent.iter().all(|&b| b == 0xa5), "control sentinel nv_out untouched");
    assert!(s2_sent.iter().all(|&v| v.to_bits() == 0x3f12_3456), "control sentinel s2_out untouched");

    let pair_nz = [0x22u8; 8];
    assert_eq!(must_ok(fold_nvfp4_block_to_mlx(0x05, 2.0, &pair_nz, E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero), "pow2 subnormal fold"), 0x0a);
    assert_requires_requant(fold_nvfp4_block_to_mlx(0x09, 0.5, &pair_nz, E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero), "subnormal boundary loss");
    assert_eq!(must_ok(fold_nvfp4_block_to_mlx(0x38, 1.5, &pair_nz, E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero), "non-pow2 1.0*1.5=1.5"), 0x3c);
    assert_requires_requant(fold_nvfp4_block_to_mlx(0x38, 1.3, &pair_nz, E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero), "off-grid 1.3");
    assert_invalid_scale(fold_nvfp4_block_to_mlx(0x7f, 1.0, &[0u8; 8], E2m1ZeroPolicy::GgufCollapsedPlusZero, E2m1ZeroPolicy::GgufCollapsedPlusZero), "zero block NaN scale");

    assert_eq!(must_ok(decode_fp8_block_scale(0x38, 2.0), "FP8 multiplicative"), 2.0);
    assert_invalid_scale(decode_fp8_block_scale(0x38, 0.0), "FP8 zero scale");
    assert_invalid_scale(decode_fp8_block_scale(0x38, -1.0), "FP8 negative scale");
    assert_invalid_scale(decode_fp8_block_scale(0x38, f32::NAN), "FP8 NaN scale");
    assert_non_finite(decode_fp8_block_scale(0x7f, 1.0), "FP8 NaN weight");
    assert_non_finite(decode_fp8_block_scale(0x7e, f32::MAX), "FP8 overflow");

    let ieee_w = must_ok(decode_mxfp8_elem(0x01, 0x00, DecodeSchedule::IeeeF64ToRn32), "MXFP8 IEEE witness");
    let t2_w = must_ok(decode_mxfp8_elem(0x01, 0x00, DecodeSchedule::T2AppleGpuF32), "MXFP8 T2 witness");
    assert_eq!(ieee_w.to_bits(), 0x0000_2000);
    assert_eq!(t2_w.to_bits(), 0x0000_0000);

    for e in 0u8..=255u8 {
        for q in 0u8..=255u8 {
            for sched in [DecodeSchedule::IeeeF64ToRn32, DecodeSchedule::T2AppleGpuF32] {
                let res = decode_mxfp8_elem(q, e, sched);
                if e == 0xff {
                    assert_invalid_scale(res, "exhaustive e=0xff");
                } else if q == 0x7f || q == 0xff {
                    assert_non_finite(res, "exhaustive q=NaN");
                } else {
                    match dyadic_mxfp8_oracle(q, e, sched) {
                        Some(want_bits) => {
                            let got = must_ok(res, "exhaustive finite MXFP8");
                            assert_eq!(got.to_bits(), want_bits, "q={q:#04x} e={e:#04x} {sched:?}");
                        }
                        None => assert_non_finite(res, "exhaustive MXFP8 overflow"),
                    }
                }
            }
        }
    }
}
