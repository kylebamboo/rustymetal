//! Mandatory CPU-only killer tests (`affine_exact_killer`, `microscale_exact_killer`,
//! `layout_killer`) for `reference::transcode`.

mod layout;
mod microscale;
pub(super) use layout::run_layout_killer;
pub(super) use microscale::run_microscale_exact_killer;

use super::affine::{
    AffineGraph, MetadataWidenCheck, UsedCodes, centered_to_mlx_group, certify_affine_group,
    certify_metadata_exact, coalesce_mlx_groups, mlx4_to_q4_0_row, mlx4_to_q4_1_row,
    mlx8_to_q8_0_row, q4_0_to_mlx4_row, q4_1_to_mlx4_row, q4_1_to_w4a16_centered_group,
    q8_0_to_mlx8_row, split_mlx_groups,
};
use super::{
    FidelityClass, TranscodeError, UlpDomain, certify_dense_cast_lossless, f16_monotonic_steps,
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

    // 2b'. Centered-dst source bias binding & mixed-dtype F32-scale/F16-bias midpoint refusal.
    let meta_centered_f32 = MetadataWidenCheck {
        src_scale_f32: 1.0,
        dst_scale_dt: Dtype::F32,
        src_bias_f32: None,
        dst_bias_dt: None,
        allow_f16_offset_rounding: false,
    };
    let b_tiny = f32::from_bits(0x3300_0000); // 2^-25
    assert_requires_requant(
        certify_affine_group(
            AffineGraph::MlxFma { s_f32: 1.0, b_f32: b_tiny },
            AffineGraph::Centered { bits: 4, z: 0, d_f32: 1.0 },
            &q1_only,
            &meta_centered_f32,
            Dtype::F32,
            FidelityClass::LosslessRepack,
        ),
        "MlxFma b=2^-25 -> Centered z=0 used={1} must reject dropped bias",
    );
    assert_requires_requant(
        certify_affine_group(
            AffineGraph::Q41AddMul { d_f32: 1.0, m_f32: b_tiny },
            AffineGraph::Centered { bits: 4, z: 0, d_f32: 1.0 },
            &q1_only,
            &meta_centered_f32,
            Dtype::F32,
            FidelityClass::LosslessRepack,
        ),
        "Q41AddMul m=2^-25 -> Centered z=0 used={1} must reject dropped min",
    );
    assert_invalid_scale(
        certify_affine_group(
            AffineGraph::MlxFma { s_f32: 1.0, b_f32: f32::NAN },
            AffineGraph::Centered { bits: 4, z: 0, d_f32: 1.0 },
            &q1_only,
            &meta_centered_f32,
            Dtype::F32,
            FidelityClass::LosslessRepack,
        ),
        "MlxFma non-finite bias -> Centered must return InvalidScale",
    );
    let rep_centered_ctrl = must_ok(
        certify_affine_group(
            AffineGraph::MlxFma { s_f32: 1.0, b_f32: 0.0 },
            AffineGraph::Centered { bits: 4, z: 0, d_f32: 1.0 },
            &q1_only,
            &meta_centered_f32,
            Dtype::F32,
            FidelityClass::LosslessRepack,
        ),
        "MlxFma b=0 -> Centered z=0 exact control",
    );
    assert_eq!(rep_centered_ctrl.achieved, FidelityClass::LosslessRepack);
    let d_mid = f32::from_bits(0x3eab_6aab);
    let b_mid_f32 = (-3.0_f64 * f64::from(d_mid)) as f32;
    for src_b in [f16_to_f32(0xbc04), b_mid_f32] {
        let meta_mixed_mid = MetadataWidenCheck {
            src_scale_f32: d_mid,
            dst_scale_dt: Dtype::F32,
            src_bias_f32: Some(src_b),
            dst_bias_dt: Some(Dtype::F16),
            allow_f16_offset_rounding: true,
        };
        assert_requires_requant(
            certify_affine_group(
                AffineGraph::Centered { bits: 4, z: 3, d_f32: d_mid },
                AffineGraph::MlxFma { s_f32: d_mid, b_f32: f16_to_f32(0xbc04) },
                &q0_only,
                &meta_mixed_mid,
                Dtype::F16,
                FidelityClass::ExactNibblesFp16Offset,
            ),
            "mixed F32 scale + F16 bias midpoint double-rounding must fail",
        );
    }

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
