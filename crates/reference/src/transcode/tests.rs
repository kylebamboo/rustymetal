//! Mandatory CPU-only killer tests (`affine_exact_killer`, `microscale_exact_killer`)
//! and exhaustive dyadic oracle checks for `reference::transcode`.

mod layout;
pub(super) use layout::run_layout_killer;

use super::affine::{
    AffineGraph, MetadataWidenCheck, UsedCodes, centered_to_mlx_group, certify_affine_group,
    certify_metadata_exact, coalesce_mlx_groups, mlx4_to_q4_0_row, mlx4_to_q4_1_row,
    mlx8_to_q8_0_row, q4_0_to_mlx4_row, q4_1_to_mlx4_row, q4_1_to_w4a16_centered_group,
    q8_0_to_mlx8_row, split_mlx_groups,
};
use super::microscale::{
    E2m1ZeroPolicy, Nvfp4OuterScale, certify_ct_reciprocal_export, choose_mxfp4_to_nvfp4_k,
    decode_fp8_block_scale, decode_mxfp8_elem, fold_nvfp4_block_to_mlx, resolve_nvfp4_outer_scale,
    transcode_mxfp4_to_nvfp4_rows, transcode_nvfp4_to_mxfp4_rows, validate_e8m0_scale,
    validate_ue4m3_scale,
};
use super::{
    DecodeSchedule, FidelityClass, TranscodeError, UlpDomain, certify_dense_cast_lossless,
    f16_monotonic_steps,
};
use crate::dtype::Dtype;
use crate::fp::{f16_to_f32, f32_to_f16};

pub(super) fn must_ok<T, E: std::fmt::Debug>(r: Result<T, E>, ctx: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{ctx}: unexpected Err({e:?})"),
    }
}

pub(super) fn must_err<T: std::fmt::Debug>(
    r: Result<T, TranscodeError>,
    ctx: &str,
) -> TranscodeError {
    match r {
        Ok(v) => panic!("{ctx}: expected Err, got Ok({v:?})"),
        Err(e) => e,
    }
}

pub(super) fn assert_requires_requant<T: std::fmt::Debug>(
    r: Result<T, TranscodeError>,
    ctx: &str,
) {
    let e = must_err(r, ctx);
    assert!(matches!(e, TranscodeError::RequiresRequant { .. }), "{ctx}: got {e:?}");
}

pub(super) fn assert_unsupported<T: std::fmt::Debug>(r: Result<T, TranscodeError>, ctx: &str) {
    let e = must_err(r, ctx);
    assert!(matches!(e, TranscodeError::UnsupportedLayout { .. }), "{ctx}: got {e:?}");
}

pub(super) fn assert_invalid_scale<T: std::fmt::Debug>(r: Result<T, TranscodeError>, ctx: &str) {
    let e = must_err(r, ctx);
    assert!(matches!(e, TranscodeError::InvalidScale { .. }), "{ctx}: got {e:?}");
}

pub(super) fn assert_non_finite<T: std::fmt::Debug>(r: Result<T, TranscodeError>, ctx: &str) {
    let e = must_err(r, ctx);
    assert!(matches!(e, TranscodeError::NonFiniteValue { .. }), "{ctx}: got {e:?}");
}

fn assert_fidelity_mismatch<T: std::fmt::Debug>(r: Result<T, TranscodeError>, ctx: &str) {
    let e = must_err(r, ctx);
    assert!(matches!(e, TranscodeError::FidelityMismatch { .. }), "{ctx}: got {e:?}");
}

pub(super) fn run_affine_exact_killer() {
    // 1. Counterexample witness: s = half(0x3c01), q = z = 3 -> 5,120 F16 steps.
    let s_3c01 = f16_to_f32(0x3c01);
    let b_rounded = f16_to_f32(f32_to_f16(-3.0 * s_3c01));
    let w_centered = AffineGraph::Centered { bits: 4, z: 3, d_f32: s_3c01 }.decode(3);
    let w_affine = AffineGraph::MlxFma { s_f32: s_3c01, b_f32: b_rounded }.decode(3);
    assert_eq!(f32_to_f16(w_centered), 0x0000);
    assert_eq!(f32_to_f16(w_affine), 0x9400);
    assert_eq!(f16_monotonic_steps(0x0000, 0x9400), Some(5120));

    let all4 = UsedCodes::all_for_bits(4);
    assert_requires_requant(
        centered_to_mlx_group(4, 3, s_3c01, &all4, Dtype::F16, FidelityClass::ExactNibblesFp16Offset),
        "q=z=3 s=0x3c01 must fail ExactNibblesFp16Offset",
    );

    let mut no_q3 = UsedCodes::empty();
    for q in 0u8..16u8 {
        if q != 3 {
            no_q3.insert(q);
        }
    }
    let (_, _, rep_bounded) = must_ok(
        centered_to_mlx_group(4, 3, s_3c01, &no_q3, Dtype::F16, FidelityClass::ExactNibblesFp16Offset),
        "q!=3 s=0x3c01 should pass ExactNibblesFp16Offset",
    );
    assert_eq!(rep_bounded.achieved, FidelityClass::ExactNibblesFp16Offset);
    assert_eq!(rep_bounded.ulp_domain, UlpDomain::F16);
    assert!(rep_bounded.max_ulp >= 1 && rep_bounded.max_ulp <= 2);
    assert_fidelity_mismatch(
        centered_to_mlx_group(4, 3, s_3c01, &no_q3, Dtype::F16, FidelityClass::LosslessRepack),
        "q!=3 s=0x3c01 under LosslessRepack must return FidelityMismatch",
    );

    // 2. Independent metadata widen-back witness: Q4_1 -> BF16 with d=half(0x3c01), m=+0, all q=0.
    let mut q41_bad = [0u8; 20];
    q41_bad[0..2].copy_from_slice(&0x3c01u16.to_le_bytes());
    let (mut w_out, mut s_out, mut b_out) = ([0u32; 4], [0u32; 1], [0u32; 1]);
    assert_requires_requant(
        q4_1_to_mlx4_row(&q41_bad, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out),
        "Q4_1 -> BF16 d=0x3c01 all q=0 must refuse metadata rounding",
    );
    let mut q41_ok = [0u8; 20];
    q41_ok[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let rep_ctrl = must_ok(
        q4_1_to_mlx4_row(&q41_ok, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out),
        "Q4_1 -> BF16 d=0x3c00 exact control",
    );
    assert_eq!(rep_ctrl.achieved, FidelityClass::LosslessRepack);
    assert_eq!(rep_ctrl.max_abs_err, 0.0);

    // 2b. Direct certify_affine_group metadata binding & bounded-class forgery witnesses.
    let mut q0_only = UsedCodes::empty();
    q0_only.insert(0);
    let mut q1_only = UsedCodes::empty();
    q1_only.insert(1);
    let fake_bf16_meta = MetadataWidenCheck {
        src_scale_f32: 1.0,
        dst_scale_dt: Dtype::BF16,
        src_bias_f32: Some(0.0),
        dst_bias_dt: Some(Dtype::BF16),
        allow_f16_offset_rounding: false,
    };
    assert_requires_requant(
        certify_affine_group(
            AffineGraph::Q41AddMul { d_f32: f16_to_f32(0x3c01), m_f32: 0.0 },
            AffineGraph::MlxFma { s_f32: 1.0, b_f32: 0.0 },
            &q0_only,
            &fake_bf16_meta,
            Dtype::BF16,
            FidelityClass::LosslessRepack,
        ),
        "direct certify_affine_group BF16 scale change at q=0 with forged meta",
    );
    let rep_direct_ctrl = must_ok(
        certify_affine_group(
            AffineGraph::Q41AddMul { d_f32: f16_to_f32(0x3c00), m_f32: 0.0 },
            AffineGraph::MlxFma { s_f32: 1.0, b_f32: 0.0 },
            &q0_only,
            &fake_bf16_meta,
            Dtype::BF16,
            FidelityClass::LosslessRepack,
        ),
        "direct certify_affine_group exact BF16 control",
    );
    assert_eq!(rep_direct_ctrl.achieved, FidelityClass::LosslessRepack);
    let meta_changed_scale = MetadataWidenCheck {
        src_scale_f32: 1.0,
        dst_scale_dt: Dtype::F16,
        src_bias_f32: Some(0.0),
        dst_bias_dt: Some(Dtype::F16),
        allow_f16_offset_rounding: true,
    };
    assert_requires_requant(
        certify_affine_group(
            AffineGraph::Centered { bits: 4, z: 0, d_f32: 1.0 },
            AffineGraph::MlxFma { s_f32: f16_to_f32(0x3c01), b_f32: 0.0 },
            &q1_only,
            &meta_changed_scale,
            Dtype::F16,
            FidelityClass::ExactNibblesFp16Offset,
        ),
        "changed scale with exact offset under allow_f16_offset_rounding=true",
    );

    // 2c. UsedCodes domain validation: empty, {16}, {0,16} rejected; 4b/8b endpoints pass.
    let empty_u = UsedCodes::empty();
    let mut only16 = UsedCodes::empty();
    only16.insert(16);
    let mut zero_and_16 = UsedCodes::empty();
    zero_and_16.insert(0);
    zero_and_16.insert(16);
    for (mask, lbl) in [(empty_u, "empty"), (only16, "{16}"), (zero_and_16, "{0,16}")] {
        assert_unsupported(
            centered_to_mlx_group(4, 8, -1.0, &mask, Dtype::F16, FidelityClass::LosslessRepack),
            lbl,
        );
        assert_unsupported(
            centered_to_mlx_group(4, 8, 1.0, &mask, Dtype::F16, FidelityClass::LosslessRepack),
            lbl,
        );
    }
    assert_unsupported(
        centered_to_mlx_group(8, 128, 1.0, &empty_u, Dtype::F16, FidelityClass::LosslessRepack),
        "8b empty mask",
    );
    let mut end4 = UsedCodes::empty();
    end4.insert(0);
    end4.insert(15);
    must_ok(
        centered_to_mlx_group(4, 8, 1.0, &end4, Dtype::F16, FidelityClass::LosslessRepack),
        "4b valid endpoints {0,15}",
    );
    let mut end8 = UsedCodes::empty();
    end8.insert(0);
    end8.insert(255);
    must_ok(
        centered_to_mlx_group(8, 128, 1.0, &end8, Dtype::F16, FidelityClass::LosslessRepack),
        "8b valid endpoints {0,255}",
    );

    // 3. Dtype::U32 guard on dense cast and affine metadata.
    assert_unsupported(certify_dense_cast_lossless(Dtype::U32, Dtype::F32, 0), "dense src U32");
    assert_unsupported(certify_dense_cast_lossless(Dtype::F32, Dtype::U32, 0), "dense dst U32");
    assert_unsupported(
        centered_to_mlx_group(4, 8, 1.0, &all4, Dtype::U32, FidelityClass::LosslessRepack),
        "affine dst U32",
    );
    assert_unsupported(
        certify_metadata_exact(&MetadataWidenCheck {
            src_scale_f32: 1.0,
            dst_scale_dt: Dtype::U32,
            src_bias_f32: None,
            dst_bias_dt: None,
            allow_f16_offset_rounding: false,
        }),
        "metadata dst_scale_dt U32",
    );

    // 4. Signed-zero center witness: d = -1.0, q = z = 8 -> centered -0.0 vs FMA +0.0.
    let mut q8_only = UsedCodes::empty();
    q8_only.insert(8);
    assert_eq!(AffineGraph::Centered { bits: 4, z: 8, d_f32: -1.0 }.decode(8).to_bits(), 0x8000_0000);
    assert_eq!(AffineGraph::MlxFma { s_f32: -1.0, b_f32: 8.0 }.decode(8).to_bits(), 0x0000_0000);
    assert_requires_requant(
        centered_to_mlx_group(4, 8, -1.0, &q8_only, Dtype::F16, FidelityClass::LosslessRepack),
        "signed-zero d=-1 q=z=8 under LosslessRepack",
    );
    assert_requires_requant(
        centered_to_mlx_group(4, 8, -1.0, &q8_only, Dtype::F16, FidelityClass::ExactNibblesFp16Offset),
        "signed-zero d=-1 q=z=8 under zero-sign rule",
    );
    let meta_sz = MetadataWidenCheck {
        src_scale_f32: -1.0,
        dst_scale_dt: Dtype::F16,
        src_bias_f32: Some(8.0),
        dst_bias_dt: Some(Dtype::F16),
        allow_f16_offset_rounding: true,
    };
    assert_requires_requant(
        certify_affine_group(
            AffineGraph::Centered { bits: 4, z: 8, d_f32: -1.0 },
            AffineGraph::MlxFma { s_f32: -1.0, b_f32: 8.0 },
            &q8_only,
            &meta_sz,
            Dtype::F16,
            FidelityClass::ExactNibblesFp16Offset,
        ),
        "direct certify_affine_group zero-sign refusal",
    );

    // 5. F16 offset ceilings: Q4_0 8188 vs 8192, Q8_0 511.75 vs 512.
    let (_, b_q4_ok, r_q4_ok) = must_ok(
        centered_to_mlx_group(4, 8, f16_to_f32(0x6fff), &all4, Dtype::F16, FidelityClass::LosslessRepack),
        "Q4_0 d=8188 exact",
    );
    assert_eq!(r_q4_ok.achieved, FidelityClass::LosslessRepack);
    assert_eq!(Dtype::F16.load(b_q4_ok), -65504.0);
    assert_requires_requant(
        centered_to_mlx_group(4, 8, f16_to_f32(0x7000), &all4, Dtype::F16, FidelityClass::ExactNibblesFp16Offset),
        "Q4_0 d=8192 overflows F16 offset",
    );

    let all8 = UsedCodes::all_for_bits(8);
    let (_, b_q8_ok, r_q8_ok) = must_ok(
        centered_to_mlx_group(8, 128, f16_to_f32(0x5fff), &all8, Dtype::F16, FidelityClass::LosslessRepack),
        "Q8_0 d=511.75 exact",
    );
    assert_eq!(r_q8_ok.achieved, FidelityClass::LosslessRepack);
    assert_eq!(Dtype::F16.load(b_q8_ok), -65504.0);
    assert_requires_requant(
        centered_to_mlx_group(8, 128, f16_to_f32(0x6000), &all8, Dtype::F16, FidelityClass::ExactNibblesFp16Offset),
        "Q8_0 d=512 overflows F16 offset",
    );

    // 6. Min F16 subnormal (0x0001), exact general z, and F32 precision failure.
    let (_, _, r_sub) = must_ok(
        centered_to_mlx_group(4, 8, f16_to_f32(0x0001), &all4, Dtype::F16, FidelityClass::LosslessRepack),
        "min F16 subnormal 0x0001",
    );
    assert_eq!(r_sub.achieved, FidelityClass::LosslessRepack);

    let (s_gz, b_gz, r_gz) = must_ok(
        centered_to_mlx_group(4, 3, 0.25, &all4, Dtype::F16, FidelityClass::LosslessRepack),
        "exact general z=3 d=0.25",
    );
    assert_eq!(r_gz.achieved, FidelityClass::LosslessRepack);
    let (z_back, _, r_w4) = must_ok(
        q4_1_to_w4a16_centered_group(s_gz as u16, b_gz as u16, &all4, Dtype::F16, FidelityClass::LosslessRepack),
        "Q4_1 -> W4A16 exact z=3",
    );
    assert_eq!(z_back, 3);
    assert_eq!(r_w4.achieved, FidelityClass::LosslessRepack);

    assert_requires_requant(
        centered_to_mlx_group(4, 3, f32::from_bits(0x3f80_0001), &all4, Dtype::F32, FidelityClass::LosslessRepack),
        "F32 s=0x3f80_0001 z=3 precision loss",
    );

    // 7. Row roundtrips + asymmetric affine-8 refusal.
    let mut q40 = [0u8; 18];
    q40[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for i in 0..16 {
        q40[2 + i] = ((i as u8) & 0x0f) | (((15 - i as u8) & 0x0f) << 4);
    }
    let mut q40_back = [0u8; 18];
    must_ok(q4_0_to_mlx4_row(&q40, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out), "q4_0->mlx4");
    must_ok(mlx4_to_q4_0_row(&w_out, &s_out, &b_out, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut q40_back), "mlx4->q4_0");
    assert_eq!(q40, q40_back);

    let mut q41 = [0u8; 20];
    q41[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    q41[2..4].copy_from_slice(&0xc000u16.to_le_bytes());
    q41[4..20].copy_from_slice(&q40[2..18]);
    let mut q41_back = [0u8; 20];
    must_ok(q4_1_to_mlx4_row(&q41, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out), "q4_1->mlx4");
    must_ok(mlx4_to_q4_1_row(&w_out, &s_out, &b_out, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut q41_back), "mlx4->q4_1");
    assert_eq!(q41, q41_back);

    let mut q80 = [0u8; 34];
    q80[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for i in 0..32 {
        q80[2 + i] = ((i as i8) * 4 - 64) as u8;
    }
    let (mut w8, mut s8, mut b8, mut q80_back) = ([0u32; 8], [0u32; 1], [0u32; 1], [0u8; 34]);
    must_ok(q8_0_to_mlx8_row(&q80, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut w8, &mut s8, &mut b8), "q8_0->mlx8");
    must_ok(mlx8_to_q8_0_row(&w8, &s8, &b8, 32, Dtype::F16, FidelityClass::LosslessRepack, &mut q80_back), "mlx8->q8_0");
    assert_eq!(q80, q80_back);

    assert_requires_requant(
        mlx8_to_q8_0_row(&w8, &s8, &[Dtype::F16.store(-100.0)], 32, Dtype::F16, FidelityClass::LosslessRepack, &mut q80_back),
        "asymmetric affine-8 -> Q8_0",
    );

    // 7b. BF16 lossless roundtrips with |w| > 65504 (Q4_0 d=0x7000, Q8_0 d=0x6000, Q4_1 d=0x7000).
    let mut q40_big = q40;
    q40_big[0..2].copy_from_slice(&0x7000u16.to_le_bytes());
    let mut q40_big_rt = [0u8; 18];
    must_ok(q4_0_to_mlx4_row(&q40_big, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out), "Q4_0 d=0x7000 -> BF16");
    must_ok(mlx4_to_q4_0_row(&w_out, &s_out, &b_out, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut q40_big_rt), "BF16 -> Q4_0 d=0x7000");
    assert_eq!(q40_big_rt, q40_big);

    let mut q80_big = [0u8; 34];
    q80_big[0..2].copy_from_slice(&0x6000u16.to_le_bytes());
    for i in 0..32 {
        q80_big[2 + i] = (((i as i32) * 8 - 128) as i8) as u8;
    }
    let mut q80_big_rt = [0u8; 34];
    must_ok(q8_0_to_mlx8_row(&q80_big, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut w8, &mut s8, &mut b8), "Q8_0 d=0x6000 -> BF16");
    must_ok(mlx8_to_q8_0_row(&w8, &s8, &b8, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut q80_big_rt), "BF16 -> Q8_0 d=0x6000");
    assert_eq!(q80_big_rt, q80_big);

    let mut q41_big = q41;
    q41_big[0..2].copy_from_slice(&0x7000u16.to_le_bytes());
    q41_big[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
    let mut q41_big_rt = [0u8; 20];
    must_ok(q4_1_to_mlx4_row(&q41_big, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut w_out, &mut s_out, &mut b_out), "Q4_1 d=0x7000 -> BF16");
    must_ok(mlx4_to_q4_1_row(&w_out, &s_out, &b_out, 32, Dtype::BF16, FidelityClass::LosslessRepack, &mut q41_big_rt), "BF16 -> Q4_1 d=0x7000");
    assert_eq!(q41_big_rt, q41_big);

    // 8. MLX group split & coalesce (identical, differing, K=96 -> RequiresRequant).
    let (mut sp_s, mut sp_b) = ([0u32; 4], [0u32; 4]);
    must_ok(split_mlx_groups(&[0x3c00, 0x4000], &[0xc400, 0xc800], 128, 64, &mut sp_s, &mut sp_b), "split 64->32");
    assert_eq!(sp_s, [0x3c00, 0x3c00, 0x4000, 0x4000]);
    let (mut co_s, mut co_b) = ([0u32; 2], [0u32; 2]);
    must_ok(coalesce_mlx_groups(&sp_s, &sp_b, 128, 64, &mut co_s, &mut co_b), "coalesce 32->64 identical");
    assert_eq!(co_s, [0x3c00, 0x4000]);
    assert_requires_requant(
        coalesce_mlx_groups(&[0x3c00, 0x3c01, 0x4000, 0x4000], &sp_b, 128, 64, &mut co_s, &mut co_b),
        "coalesce differing headers",
    );
    let (mut co_96s, mut co_96b) = ([0u32; 1], [0u32; 1]);
    assert_requires_requant(
        coalesce_mlx_groups(&[0x3c00; 3], &[0xc400; 3], 96, 64, &mut co_96s, &mut co_96b),
        "coalesce K=96 G_dst=64",
    );

    // 9. Dense BF16/F16 widen-back bit checks.
    assert_eq!(must_ok(certify_dense_cast_lossless(Dtype::F16, Dtype::F32, 0x8000), "-0.0 F16->F32"), 0x8000_0000);
    assert_eq!(must_ok(certify_dense_cast_lossless(Dtype::F32, Dtype::BF16, 1.0_f32.to_bits()), "1.0 F32->BF16"), 0x3f80);
    assert_requires_requant(
        certify_dense_cast_lossless(Dtype::F16, Dtype::BF16, 0x3c01),
        "F16(0x3c01) -> BF16 loses precision",
    );
    assert_non_finite(
        certify_dense_cast_lossless(Dtype::F32, Dtype::F16, f32::NAN.to_bits()),
        "NaN dense cast",
    );
}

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

pub(super) fn run_microscale_exact_killer() {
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
