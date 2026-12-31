#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{check_gemma4_norm_tg, check_norm_pair_tg};
use crate::alloc::fault::GPU_COUNTERS;
use crate::array::Prim;
use crate::{Array, Device, Dtype, Error};

fn norm_output_prim(output: &Array) -> Prim {
    let (prim, inputs) = output.pending().unwrap();
    if matches!(prim, Prim::View) {
        inputs[0].pending().unwrap().0
    } else {
        prim
    }
}

#[test]
fn fast_moe_norm_builders_share_top_k_and_width_boundaries() {
    // The MoE permutation unit test toggles forced fallback under the same lock.
    let _serial = GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let norm_cap = super::fast_fusion_caps().1;
    let eps = 1e-6;
    for (top_k, d, eligible) in [(16, 4096, true), (17, 4096, false), (16, 4097, false)] {
        let d_exp = Array::from_slice(&vec![1.0; top_k * d], &[1, top_k, d], dev).unwrap();
        let routes = Array::from_slice(&vec![1.0; top_k], &[1, top_k], dev).unwrap();
        let idx = Array::from_indices(&vec![0; top_k], &[1, top_k], dev).unwrap();
        let hidden = Array::from_slice(&vec![1.0; d], &[1, d], dev).unwrap();
        let norm = Array::from_slice(&vec![1.0; d], &[d], dev).unwrap();

        let combined = d_exp.try_fast_moe_combine_rms_norm(&routes, &idx, &norm, None, eps).unwrap();
        let (ffn, _) = hidden
            .try_fast_gemma4_combine_post_ffn_norms(
                &norm, &d_exp, &routes, &idx, &norm, None, &norm, &hidden, None, None, eps, eps, eps, eps,
            )
            .unwrap();
        let fused = eligible && norm_cap;
        assert_eq!(
            matches!(norm_output_prim(&combined), Prim::FastMoeCombineRmsNorm { .. }),
            fused,
            "k={top_k}, d={d}"
        );
        assert_eq!(
            matches!(norm_output_prim(&ffn), Prim::FastGemma4PostFfnNorms { has_combine: true, .. }),
            fused,
            "k={top_k}, d={d}"
        );
    }
}

#[test]
fn fast_gemma4_post_norm_builders_share_width_boundary() {
    let _serial = GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let norm_cap = super::fast_fusion_caps().1;
    let eps = 1e-6;
    for (d, eligible) in [(4096, true), (4097, false)] {
        let hidden = Array::from_slice(&vec![1.0; d], &[1, d], dev).unwrap();
        let norm = Array::from_slice(&vec![1.0; d], &[d], dev).unwrap();
        let (_, _, _, router) = hidden
            .try_fast_gemma4_post_attn_norms(&norm, &hidden, &norm, &norm, &norm, eps, eps)
            .unwrap();
        let (ffn, _) = hidden
            .try_fast_gemma4_post_ffn_norms(&norm, &hidden, &norm, &hidden, None, None, eps, eps, eps)
            .unwrap();
        let fused = eligible && norm_cap;
        assert_eq!(
            matches!(norm_output_prim(&router), Prim::FastGemma4PostAttnNorms { .. }),
            fused,
            "d={d}"
        );
        assert_eq!(
            matches!(norm_output_prim(&ffn), Prim::FastGemma4PostFfnNorms { has_combine: false, .. }),
            fused,
            "d={d}"
        );
    }
}

#[test]
fn fast_gemma4_post_ffn_encoder_enforces_width_boundary() {
    let _serial = GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let eps_bits = 1e-6f32.to_bits();
    for d in [4096, 4097] {
        let hidden = Array::from_slice(&vec![1.0; d], &[1, d], dev).unwrap();
        let norm = Array::from_slice(&vec![1.0; d], &[d], dev).unwrap();
        // Bypass the builder's fallback to exercise the encoder's own guard.
        let out = Array::op(
            Prim::FastGemma4PostFfnNorms {
                eps1_bits: eps_bits,
                eps2_bits: eps_bits,
                eps3_bits: eps_bits,
                eps_y2_bits: 0,
                has_scale: false,
                has_next: false,
                has_combine: false,
            },
            Dtype::F32,
            vec![1, d],
            dev,
            vec![hidden.clone(), norm.clone(), hidden.clone(), norm, hidden],
        )
        .unwrap();
        if d == 4097 {
            assert_eq!(
                out.eval(),
                Err(Error::Internal("FastGemma4PostFfnNorms requires D <= 4096".into()))
            );
        } else if super::fast_fusion_caps().1 {
            out.eval().unwrap();
        }
    }
}

#[test]
fn fast_gemma4_norm_prims_refuse_cpu_with_verbatim_strings() {
    let d_exp = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
    let w_route = Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Cpu).unwrap();
    let idx = Array::from_indices(&[0u32, 1], &[1, 2], Device::Cpu).unwrap();
    let w_norm = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    let comb = Array::op(
        Prim::FastMoeCombineRmsNorm { eps_bits: 1e-6f32.to_bits() },
        Dtype::F32,
        vec![1, 4],
        Device::Cpu,
        vec![d_exp, w_route, idx, w_norm.clone()],
    )
    .unwrap();
    match comb.to_vec() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "FastMoeCombineRmsNorm is GPU-only (ExecMode::Fast)");
        }
        other => panic!("expected verbatim Unsupported error, got {other:?}"),
    }

    let yo = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let x = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let post = Array::op(
        Prim::FastGemma4PostAttnNorms {
            eps1_bits: 1e-6f32.to_bits(),
            eps2_bits: 1e-6f32.to_bits(),
        },
        Dtype::F32,
        vec![4, 1, 4],
        Device::Cpu,
        vec![yo, w_norm.clone(), x, w_norm.clone(), w_norm.clone(), w_norm],
    )
    .unwrap();
    match post.to_vec() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "FastGemma4PostAttnNorms is GPU-only (ExecMode::Fast)");
        }
        other => panic!("expected verbatim Unsupported error, got {other:?}"),
    }

    let x_cpu = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let o_cpu = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let w_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    let add_norm = Array::op(
        Prim::FastAddRmsNorm { eps_bits: 1e-5f32.to_bits() },
        Dtype::F32,
        vec![2, 1, 4],
        Device::Cpu,
        vec![x_cpu, o_cpu, w_cpu],
    )
    .unwrap();
    match add_norm.to_vec() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "FastAddRmsNorm is GPU-only (ExecMode::Fast)");
        }
        other => panic!("expected verbatim Unsupported error, got {other:?}"),
    }

    let yd_cpu = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let y2_cpu = Array::from_slice(&[0.5f32; 4], &[1, 4], Device::Cpu).unwrap();
    let u_cpu = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let wn_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    let post_ffn = Array::op(
        Prim::FastGemma4PostFfnNorms {
            eps1_bits: 1e-6f32.to_bits(),
            eps2_bits: 1e-6f32.to_bits(),
            eps3_bits: 1e-6f32.to_bits(),
            eps_y2_bits: 0,
            has_scale: false,
            has_next: false,
            has_combine: false,
        },
        Dtype::F32,
        vec![1, 4],
        Device::Cpu,
        vec![yd_cpu, wn_cpu.clone(), y2_cpu, wn_cpu, u_cpu],
    )
    .unwrap();
    match post_ffn.to_vec() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "FastGemma4PostFfnNorms is GPU-only (ExecMode::Fast)");
        }
        other => panic!("expected verbatim Unsupported error, got {other:?}"),
    }

    let post_ffn_comb = Array::op(
        Prim::FastGemma4PostFfnNorms {
            eps1_bits: 1e-6f32.to_bits(),
            eps2_bits: 1e-6f32.to_bits(),
            eps3_bits: 1e-6f32.to_bits(),
            eps_y2_bits: 1e-6f32.to_bits(),
            has_scale: false,
            has_next: false,
            has_combine: true,
        },
        Dtype::F32,
        vec![1, 4],
        Device::Cpu,
        vec![
            Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap(),
            Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap(),
            Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap(),
            Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap(),
            Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap(),
            Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Cpu).unwrap(),
            Array::from_indices(&[0u32, 1], &[1, 2], Device::Cpu).unwrap(),
            Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap(),
        ],
    )
    .unwrap();
    match post_ffn_comb.to_vec() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "FastGemma4PostFfnNorms is GPU-only (ExecMode::Fast)");
        }
        other => panic!("expected verbatim Unsupported error, got {other:?}"),
    }
}

#[test]
fn fast_gemma4_combine_post_ffn_norms_rejects_invalid_inputs() {
    let yd_u32 = Array::from_indices(&[0u32; 4], &[1, 4], Device::Cpu).unwrap();
    let w = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    let d_exp = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
    let w_route = Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Cpu).unwrap();
    let idx = Array::from_indices(&[0u32, 1], &[1, 2], Device::Cpu).unwrap();
    let u = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let err = yd_u32
        .try_fast_gemma4_combine_post_ffn_norms(
            &w, &d_exp, &w_route, &idx, &w, None, &w, &u, None, None, 1e-6, 1e-6, 1e-6, 1e-6,
        )
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(m) if m.starts_with("fast_gemma4_combine_post_ffn_norms requires float input")),
        "unexpected non-float error: {err:?}"
    );

    let yd = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let bad_d_exp = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let err2 = yd
        .try_fast_gemma4_combine_post_ffn_norms(
            &w, &bad_d_exp, &w_route, &idx, &w, None, &w, &u, None, None, 1e-6, 1e-6, 1e-6, 1e-6,
        )
        .unwrap_err();
    assert!(
        matches!(&err2, Error::InvalidArgument(m) if m.starts_with("fast_gemma4_combine_post_ffn_norms:")),
        "unexpected shape error: {err2:?}"
    );
}

#[test]
fn fast_add_rms_norm_pipeline_under_1024_threads_returns_verbatim_internal_error() {
    assert!(check_norm_pair_tg(1024).is_ok());
    for bad in [0usize, 128, 256, 512, 1023] {
        match check_norm_pair_tg(bad) {
            Err(Error::Internal(msg)) => {
                assert_eq!(
                    msg,
                    "fused norm pair on a pipeline under 1024 threads (refused at op construction)"
                );
            }
            other => panic!("expected verbatim Internal error for {bad}, got {other:?}"),
        }
    }
}

#[test]
fn fast_gemma4_norm_pipeline_under_1024_threads_returns_verbatim_internal_error() {
    assert!(check_gemma4_norm_tg(1024).is_ok());
    for bad in [0usize, 128, 256, 512, 1023] {
        match check_gemma4_norm_tg(bad) {
            Err(Error::Internal(msg)) => {
                assert_eq!(
                    msg,
                    "fused Gemma4 norm kernel on a pipeline under 1024 threads (refused at op construction)"
                );
            }
            other => panic!("expected verbatim Internal error for {bad}, got {other:?}"),
        }
    }
}

#[test]
fn fast_gemma4_norm_prims_and_fast_bytes_view_refuse_autodiff() {
    let d_exp = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
    let w_route = Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Gpu).unwrap();
    let idx = Array::from_indices(&[0u32, 1], &[1, 2], Device::Gpu).unwrap();
    let w_norm = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();
    let err = crate::grad::value_and_grad(
        |p| {
            p[0].try_fast_moe_combine_rms_norm(&w_route, &idx, &w_norm, None, 1e-6)?
                .try_sum_axes(&[0, 1], false)
        },
        std::slice::from_ref(&d_exp),
    )
    .unwrap_err();
    assert!(
        matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
        "unexpected grad error: {err:?}"
    );

    let yo = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Gpu).unwrap();
    let x = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Gpu).unwrap();
    for pick_rin in [false, true] {
        let err = crate::grad::value_and_grad(
            |p| {
                let (u, _, _, r_in) = p[0].try_fast_gemma4_post_attn_norms(
                    &w_norm, &x, &w_norm, &w_norm, &w_norm, 1e-6, 1e-6,
                )?;
                let t = if pick_rin { r_in } else { u };
                t.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&yo),
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "pick_rin={pick_rin}: unexpected grad error: {err:?}"
        );
    }

    for pick_h in [false, true] {
        let err = crate::grad::value_and_grad(
            |p| {
                let (s, h) = p[0].try_fast_add_rms_norm(&yo, &w_norm, 1e-5)?;
                let t = if pick_h { h } else { s };
                t.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&x),
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "pick_h={pick_h}: unexpected grad error: {err:?}"
        );
    }

    let sc = Array::from_slice(&[0.9f32], &[1], Device::Gpu).unwrap();
    for pick_next in [false, true] {
        let err = crate::grad::value_and_grad(
            |p| {
                let (z, h_nxt) = p[0].try_fast_gemma4_post_ffn_norms(
                    &w_norm,
                    &x,
                    &w_norm,
                    &x,
                    Some(&sc),
                    Some(&w_norm),
                    1e-6,
                    1e-6,
                    1e-6,
                )?;
                let t = if pick_next { h_nxt.unwrap() } else { z };
                t.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&yo),
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "pick_next={pick_next}: unexpected grad error: {err:?}"
        );
        let err_c = crate::grad::value_and_grad(
            |p| {
                let (z, h_nxt) = p[0].try_fast_gemma4_combine_post_ffn_norms(
                    &w_norm,
                    &d_exp,
                    &w_route,
                    &idx,
                    &w_norm,
                    None,
                    &w_norm,
                    &x,
                    Some(&sc),
                    Some(&w_norm),
                    1e-6,
                    1e-6,
                    1e-6,
                    1e-6,
                )?;
                let t = if pick_next { h_nxt.unwrap() } else { z };
                t.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&yo),
        )
        .unwrap_err();
        assert!(
            matches!(&err_c, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "combine pick_next={pick_next}: unexpected grad error: {err_c:?}"
        );
    }
}

#[test]
fn fast_fusion_caps_enables_simd_sum_decode_fusions_when_context_present() {
    assert!(super::fast_fusion_enabled());
    let (decode_cap, norm_cap) = super::fast_fusion_caps();
    assert_eq!(decode_cap, crate::context().is_ok());
    if let Ok(ctx) = crate::context() {
        let want_norm = [
            "t1_attn_norm_add_norm_f32_f32",
            "t1_attn_add_rms_norm_f32_f32",
            "t1_moe_combine_rms_norm_f32_f32",
            "t1_gemma4_post_attn_norms_f32_f32",
            "t1_gemma4_post_ffn_norms_f32_f32",
        ]
        .iter()
        .all(|k| ctx.pipeline(k).is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 1024));
        assert_eq!(norm_cap, want_norm);
        for k in [
            "t1_gemma4_post_ffn_norms_f32_f32",
            "t1_gemma4_post_ffn_norms_f16_f16",
            "t1_gemma4_post_ffn_norms_bf16_bf16",
            "t1_gemma4_post_ffn_norms_f16_f32",
            "t1_gemma4_post_ffn_norms_bf16_f32",
        ] {
            let p = ctx.pipeline(k).unwrap();
            assert!(
                p.max_total_threads_per_threadgroup() >= 1024,
                "{k} max_total_threads_per_threadgroup={} < 1024",
                p.max_total_threads_per_threadgroup()
            );
        }
    }
}
