#![allow(clippy::unwrap_used, clippy::expect_used)] // unit test code
//! Unit tests for `Prim::FastMoePermGguf` (`moe/fast_perm.rs`, `msl/fast/moe_perm_t1.metal`):
//! - OOB expert canonical qNaN (`0x7fc00000` F32, `0x7e00` F16, `0x7fc0` BF16) + NaN logit on
//!   both weighted (with/without `down_exps_scale`, `sh`, `res`) and sigmoid combine paths
//! - Bucket lengths `len = 1..3` (`mm16_perm` register-dot fast path), `4..16`, `> 16` (`17, 25`)
//! - Non-4-aligned scalar fallback (`vec4_ok == 0`) on `perm_gather` and `combine_perm[_sigmoid]`
//! - Gemma 4 `GeGLU` + `down_exps_scale` + `run_gemma4_moe_and_post_ffn_norms` parity vs Exact
//! - Exact dispatch counts (`5` dispatches with fresh `moe_bucket`, `4` when reusing `bm = 16`)
//! - Verbatim CPU (`FastMoePermGguf is GPU-only (ExecMode::Fast)`) & autodiff refusal strings
//! - Eligibility boundaries (`M = 15` vs `16`, `rows = E * 4` vs `E * 4 + 1`, `mm_down == Exact`)

use super::*;
use crate::gguf::GgmlType;
use crate::moe::{Experts, combine};
use crate::nn::{Linear, RmsNorm};
use crate::{BinaryOp, GgufFormat, GgufWeight};
use reference::rng::Rng;

fn encode_w(r: &mut Rng, fmt: GgufFormat, ty: GgmlType, e: usize, n: usize, k: usize, sc: f32) -> GgufWeight {
    let vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-sc, sc)).collect();
    let raw = crate::gguf_quantize::encode(ty, &vals, k, 1, None).unwrap();
    GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap()
}

fn qnan_bits(dt: Dtype) -> u32 {
    match dt {
        Dtype::F32 => 0x7fc0_0000,
        Dtype::F16 => 0x7e00,
        Dtype::BF16 => 0x7fc0,
        _ => panic!("unexpected dtype {dt:?}"),
    }
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
            continue;
        }
        assert!(g.is_finite() && w.is_finite(), "{ctx}[{i}]: non-finite got={g} want={w}");
        let lim = abs_tol + rel_tol * w.abs();
        assert!((g - w).abs() <= lim, "{ctx}[{i}]: got={g} want={w} diff={} > {lim}", (g - w).abs());
    }
}

#[test]
fn fast_moe_perm_cpu_and_autodiff_refuse_with_verbatim_strings() {
    let (e, t, top_k, d, im) = (4usize, 16usize, 4usize, 32usize, 32usize);
    let raw_gu = vec![0u8; e * im * (d / 32) * GgufFormat::Q4_0.block_bytes()];
    let raw_dn = vec![0u8; e * d * (im / 32) * GgufFormat::Q4_0.block_bytes()];

    // CPU refusal (verbatim string)
    let h_cpu = Array::from_slice(&vec![0.1f32; t * d], &[t, d], Device::Cpu).unwrap();
    let idx_cpu = Array::from_indices(&vec![0u32; t * top_k], &[t, top_k], Device::Cpu).unwrap();
    let w_cpu = Array::from_slice(&vec![0.25f32; t * top_k], &[t, top_k], Device::Cpu).unwrap();
    let l_cpu = Array::from_slice(&vec![0.1f32; t * e], &[t, e], Device::Cpu).unwrap();
    let wg_c = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4_0, &[e, im, d], Device::Cpu).unwrap();
    let wd_c = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4_0, &[e, d, im], Device::Cpu).unwrap();

    for out in [
        try_fast_moe_perm_gguf_weighted(&h_cpu, &idx_cpu, &wg_c, &wg_c, &wd_c, &w_cpu, None, None, None, false).unwrap(),
        try_fast_moe_perm_gguf_sigmoid(&h_cpu, &idx_cpu, &wg_c, &wg_c, &wd_c, &l_cpu, true, 1.0, None, None, false).unwrap(),
    ] {
        match out.to_vec() {
            Err(Error::Unsupported(msg)) => assert_eq!(msg, "FastMoePermGguf is GPU-only (ExecMode::Fast)"),
            other => panic!("expected verbatim CPU refusal, got {other:?}"),
        }
    }

    // Autodiff refusal (verbatim string)
    let h_gpu = Array::from_slice(&vec![0.1f32; t * d], &[t, d], Device::Gpu).unwrap();
    let idx_gpu = Array::from_indices(&vec![0u32; t * top_k], &[t, top_k], Device::Gpu).unwrap();
    let w_gpu = Array::from_slice(&vec![0.25f32; t * top_k], &[t, top_k], Device::Gpu).unwrap();
    let wg_g = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q4_0, &[e, im, d], Device::Gpu).unwrap();
    let wd_g = GgufWeight::from_blocks(&raw_dn, GgufFormat::Q4_0, &[e, d, im], Device::Gpu).unwrap();
    let err = crate::grad::value_and_grad(
        |p| {
            try_fast_moe_perm_gguf_weighted(&p[0], &idx_gpu, &wg_g, &wg_g, &wd_g, &w_gpu, None, None, None, false)?
                .try_sum_axes(&[0, 1], false)
        },
        std::slice::from_ref(&h_gpu),
    )
    .unwrap_err();
    assert!(
        matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
        "unexpected autodiff error: {err:?}"
    );
}

#[test]
fn fast_moe_perm_bucket_lengths_oob_qnan_scalar_unaligned_and_special_values() {
    let mut r = Rng::new(0x3b16_0001);
    // 10 experts, T = 32, top_k = 4 (R = 128):
    //   e=0: 1, e=1: 2, e=2: 3 (len < 4 register-dot path in mm16_perm),
    //   e=3: 4, e=4: 8, e=5: 15, e=6: 16, e=7: 17, e=8: 25, e=9: 35,
    //   plus 2 OOB slots (e = 10, e = 15 >= E).
    let (e, t, top_k, d, im) = (10usize, 32usize, 4usize, 96usize, 64usize); // odd D % 64 == 32
    let counts = [1usize, 2, 3, 4, 8, 15, 16, 17, 25, 35];
    let mut ids = Vec::with_capacity(t * top_k);
    for (ex, &cnt) in counts.iter().enumerate() {
        ids.extend(std::iter::repeat_n(ex as u32, cnt));
    }
    ids.push(e as u32);
    ids.push(e as u32 + 5);
    for i in (1..ids.len()).rev() {
        let j = (r.next_u32() as usize) % (i + 1);
        ids.swap(i, j);
    }
    // Keep slot 0..top_k of each token unique-ish and track which token rows have any OOB slot.
    let mut oob_tokens = vec![false; t];
    for tok in 0..t {
        if ids[tok * top_k..(tok + 1) * top_k].iter().any(|&v| v as usize >= e) {
            oob_tokens[tok] = true;
        }
    }
    assert!(oob_tokens.iter().any(|&b| b), "must have >= 1 OOB token row");

    let idx = Array::from_indices(&ids, &[t, top_k], Device::Gpu).unwrap();
    let wg = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
    let wu = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.3);
    let wd = encode_w(&mut r, GgufFormat::Q8_0, GgmlType::Q8_0, e, d, im, 0.3); // mixed format!

    let hv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.35, 0.35)).collect();
    let wv: Vec<f32> = (0..t * top_k).map(|_| r.uniform(0.1, 0.5)).collect();
    let shv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.2, 0.2)).collect();
    let resv: Vec<f32> = (0..t * d).map(|_| r.uniform(-0.2, 0.2)).collect();
    let dsv: Vec<f32> = (0..e).map(|i| if i % 2 == 0 { -(0.5 + 0.2 * i as f32) } else { 0.7 + 0.15 * i as f32 }).collect();
    let lv: Vec<f32> = (0..t * e).map(|_| r.uniform(-2.0, 2.0)).collect();
    let down_scale = Array::from_slice(&dsv, &[e], Device::Gpu).unwrap();
    let logits_f32 = Array::from_slice(&lv, &[t, e], Device::Gpu).unwrap();

    for (dt, abs_tol, rel_tol) in [
        (Dtype::F32, 3.5e-2f32, 2.5e-2f32),
        (Dtype::F16, 4.5e-2, 3e-2),
        (Dtype::BF16, 1.5e-1, 5e-2),
    ] {
        // Test both 4-aligned (vec4_ok == 1) and offset-1 contiguous slice (vec4_ok == 0)!
        for unaligned in [false, true] {
            let mk_2d = |vals: &[f32]| -> Array {
                let mut buf = if unaligned { vec![f32::NAN] } else { vec![] };
                buf.extend_from_slice(vals);
                if unaligned { buf.push(f32::NAN); }
                let a = Array::from_slice(&buf, &[buf.len()], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let s = if unaligned { a.try_slice(0, 1, 1 + vals.len()).unwrap() } else { a };
                s.try_reshape(&[t, d]).unwrap()
            };
            let h = mk_2d(&hv);
            let sh = mk_2d(&shv);
            let res = mk_2d(&resv);
            let w_route = Array::from_slice(&wv, &[t, top_k], Device::Gpu).unwrap().try_astype(dt).unwrap();

            // 1. Weighted SwiGLU + sh + res + down_exps_scale
            let out_w1 = try_fast_moe_perm_gguf_weighted(
                &h, &idx, &wg, &wu, &wd, &w_route, Some(&down_scale), Some(&sh), Some(&res), false,
            ).unwrap();
            let out_w2 = try_fast_moe_perm_gguf_weighted(
                &h, &idx, &wg, &wu, &wd, &w_route, Some(&down_scale), Some(&sh), Some(&res), false,
            ).unwrap();
            let b_w1 = out_w1.to_bits().unwrap();
            assert_eq!(b_w1, out_w2.to_bits().unwrap(), "weighted det {dt:?} unaligned={unaligned}");
            for (tok, &is_oob) in oob_tokens.iter().enumerate() {
                if is_oob {
                    assert!(
                        b_w1[tok * d..(tok + 1) * d].iter().all(|&b| b == qnan_bits(dt)),
                        "weighted OOB tok {tok} {dt:?} unaligned={unaligned} must be canonical qNaN"
                    );
                }
            }
            // Exact T2 reference on valid tokens
            let hb = h.try_reshape(&[t, 1, d]).unwrap().try_broadcast_to(&[t, top_k, d]).unwrap();
            let a_ref = hb.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap();
            let mut y_ref = a_ref.try_gather_gguf_matmul(&idx, &wd).unwrap();
            let s_ref = down_scale.try_reshape(&[e, 1]).unwrap()
                .try_take_rows(&idx.try_reshape(&[t * top_k]).unwrap()).unwrap()
                .try_reshape(&[t, top_k, 1]).unwrap();
            y_ref = y_ref.try_astype(Dtype::F32).unwrap().try_binary(&s_ref, BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
            let ref_w = combine(&w_route, &y_ref).unwrap()
                .try_binary(&sh, BinaryOp::Add).unwrap()
                .try_binary(&res, BinaryOp::Add).unwrap()
                .try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got_w = out_w1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            for (tok, &is_oob) in oob_tokens.iter().enumerate() {
                if !is_oob {
                    check_close(
                        &got_w[tok * d..(tok + 1) * d],
                        &ref_w[tok * d..(tok + 1) * d],
                        abs_tol,
                        rel_tol,
                        &format!("weighted {dt:?} unaligned={unaligned} tok={tok}"),
                    );
                }
            }

            // 2. Sigmoid combine + sh + res + OOB qNaN + NaN logit
            let out_s1 = try_fast_moe_perm_gguf_sigmoid(
                &h, &idx, &wg, &wu, &wd, &logits_f32, true, 1.5, Some(&sh), Some(&res), false,
            ).unwrap();
            let out_s2 = try_fast_moe_perm_gguf_sigmoid(
                &h, &idx, &wg, &wu, &wd, &logits_f32, true, 1.5, Some(&sh), Some(&res), false,
            ).unwrap();
            let b_s1 = out_s1.to_bits().unwrap();
            assert_eq!(b_s1, out_s2.to_bits().unwrap(), "sigmoid det {dt:?} unaligned={unaligned}");
            for (tok, &is_oob) in oob_tokens.iter().enumerate() {
                if is_oob {
                    assert!(
                        b_s1[tok * d..(tok + 1) * d].iter().all(|&b| b == qnan_bits(dt)),
                        "sigmoid OOB tok {tok} {dt:?} unaligned={unaligned} must be canonical qNaN"
                    );
                }
            }
            let w_sig = super::super::fast_route::lazy_v3_weights(&logits_f32, &idx, true, 1.5, dt).unwrap();
            let y_ref_unscaled = a_ref.try_gather_gguf_matmul(&idx, &wd).unwrap();
            let ref_s = combine(&w_sig, &y_ref_unscaled).unwrap()
                .try_binary(&sh, BinaryOp::Add).unwrap()
                .try_binary(&res, BinaryOp::Add).unwrap()
                .try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got_s = out_s1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            for (tok, &is_oob) in oob_tokens.iter().enumerate() {
                if !is_oob {
                    check_close(
                        &got_s[tok * d..(tok + 1) * d],
                        &ref_s[tok * d..(tok + 1) * d],
                        abs_tol,
                        rel_tol,
                        &format!("sigmoid {dt:?} unaligned={unaligned} tok={tok}"),
                    );
                }
            }
        }
    }

    // 3. Valid-expert special values: NaN in H never silenced by SwiGLU g < -80, and NaN logit -> canonical qNaN
    let clean_ids: Vec<u32> = (0..t * top_k).map(|i| (i % e) as u32).collect();
    let clean_idx = Array::from_indices(&clean_ids, &[t, top_k], Device::Gpu).unwrap();
    let mut hv_sp = vec![0.125f32; t * d];
    hv_sp[0..d].fill(-0.0f32); // tok 0: -0.0
    hv_sp[d] = f32::NAN; // tok 1: NaN in col 0
    let h_sp = Array::from_slice(&hv_sp, &[t, d], Device::Gpu).unwrap();
    let w_sp = Array::from_slice(&vec![0.25f32; t * top_k], &[t, top_k], Device::Gpu).unwrap();
    let y_sp = try_fast_moe_perm_gguf_weighted(&h_sp, &clean_idx, &wg, &wu, &wd, &w_sp, None, None, None, false)
        .unwrap().to_vec().unwrap();
    assert!(y_sp[0..d].iter().all(|&v| v == 0.0), "tok 0 (-0.0) must be finite zero");
    assert!(y_sp[d..2 * d].iter().all(|v| v.is_nan()), "tok 1 (NaN) must propagate NaN");

    let mut lv_nan = lv.clone();
    lv_nan[2 * e + clean_ids[2 * top_k] as usize] = f32::NAN;
    let logits_nan = Array::from_slice(&lv_nan, &[t, e], Device::Gpu).unwrap();
    let s_nan = try_fast_moe_perm_gguf_sigmoid(&h_sp, &clean_idx, &wg, &wu, &wd, &logits_nan, true, 1.0, None, None, false)
        .unwrap().to_bits().unwrap();
    assert!(s_nan[2 * d..3 * d].iter().all(|&b| b == qnan_bits(Dtype::F32)), "NaN logit must emit canonical qNaN");
}

#[test]
fn fast_moe_perm_gemma4_geglu_down_exps_scale_and_post_ffn_norms_parity() {
    let mut r = Rng::new(0x3b16_0002);
    let (e, top_k, t, d, im) = (16usize, 4usize, 32usize, 128usize, 96usize); // rows=128 > E*4=64, T=32 >= 16
    let wg = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wu = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wd = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.25);
    let ds_vals: Vec<f32> = (0..e).map(|i| if i % 3 == 0 { -(0.6 + 0.25 * i as f32) } else { 0.8 + 0.2 * i as f32 }).collect();
    let rs_vals: Vec<f32> = (0..d).map(|_| r.uniform(0.5, 1.5)).collect();
    let unit_d_f32 = Array::from_slice(&vec![1.0f32; d], &[d], Device::Gpu).unwrap();
    let inv_sqrt_d = Array::from_slice(&[1.0f32 / (d as f32).sqrt()], &[1], Device::Gpu).unwrap();

    for (dt, abs_tol, rel_tol) in [(Dtype::F16, 6e-2f32, 3.5e-2f32), (Dtype::BF16, 1.8e-1, 6e-2)] {
        let mk_norm = |r: &mut Rng| RmsNorm {
            weight: Array::from_slice(&(0..d).map(|_| r.uniform(0.7, 1.3)).collect::<Vec<_>>(), &[d], Device::Gpu)
                .unwrap().try_astype(dt).unwrap(),
            eps: 1e-6,
            zc_raw: None,
        };
        let router_w = Array::from_slice(&(0..e * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[e, d], Device::Gpu)
            .unwrap().try_astype(Dtype::F32).unwrap();
        let moe = crate::gemma4::Gemma4MoeBranch {
            router_scale: Array::from_slice(&rs_vals, &[d], Device::Gpu).unwrap(),
            router: Linear::Dense { w: router_w, bias: None },
            pre_ffw_norm_2: mk_norm(&mut r),
            post_ffw_norm_1: mk_norm(&mut r),
            post_ffw_norm_2: mk_norm(&mut r),
            gate_exps: Experts::Gguf { w: wg.clone() },
            up_exps: Experts::Gguf { w: wu.clone() },
            down_exps: Experts::Gguf { w: wd.clone() },
            down_exps_scale: Some(Array::from_slice(&ds_vals, &[e], Device::Gpu).unwrap()),
            down_exps_scale_src_dtype: Dtype::F32,
        };
        let gl = crate::gemma4::Gemma4LayerExtra {
            head_dim: 64,
            num_kv_heads: 2,
            has_v_proj: true,
            mlp_intermediate: 64,
            post_attn_norm: mk_norm(&mut r),
            post_ffn_norm: mk_norm(&mut r),
            layer_output_scale: Some(Array::from_slice(&[0.85f32], &[1], Device::Gpu).unwrap()),
            ple: None,
            moe: None,
        };
        let u = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.4, 0.4)).collect::<Vec<_>>(), &[t, d], Device::Gpu)
            .unwrap().try_astype(dt).unwrap();
        let yd1 = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.4, 0.4)).collect::<Vec<_>>(), &[t, d], Device::Gpu)
            .unwrap().try_astype(dt).unwrap();

        assert!(gemma4_perm_eligible(
            &u, t, top_k, d, &moe.gate_exps, &moe.up_exps, &moe.down_exps, moe.down_exps_scale.as_ref(), MatmulImpl::Fast, true,
        ));
        assert!(!gemma4_perm_eligible(
            &u, 15, top_k, d, &moe.gate_exps, &moe.up_exps, &moe.down_exps, moe.down_exps_scale.as_ref(), MatmulImpl::Fast, true,
        ));
        assert!(!gemma4_perm_eligible(
            &u, t, top_k, d, &moe.gate_exps, &moe.up_exps, &moe.down_exps, moe.down_exps_scale.as_ref(), MatmulImpl::Exact, true,
        ));

        let (z_fast, _) = crate::gemma4::run_gemma4_moe_and_post_ffn_norms(
            true, &gl, &moe, &yd1, &u, t, d, 1e-6, top_k, &unit_d_f32, &inv_sqrt_d, MatmulImpl::Fast, None, None,
        ).unwrap();
        let stats = crate::graph_stats(&[&z_fast]);
        assert!(
            stats.iter().any(|(name, cnt)| name.starts_with("FastMoePermGguf") && *cnt == 1),
            "Gemma4 {dt:?}: expected FastMoePermGguf node, got {stats:?}"
        );
        let (z_fast2, _) = crate::gemma4::run_gemma4_moe_and_post_ffn_norms(
            true, &gl, &moe, &yd1, &u, t, d, 1e-6, top_k, &unit_d_f32, &inv_sqrt_d, MatmulImpl::Fast, None, None,
        ).unwrap();
        assert_eq!(z_fast.to_bits().unwrap(), z_fast2.to_bits().unwrap(), "Gemma4 {dt:?} determinism");

        let (z_exact, _) = crate::gemma4::run_gemma4_moe_and_post_ffn_norms(
            false, &gl, &moe, &yd1, &u, t, d, 1e-6, top_k, &unit_d_f32, &inv_sqrt_d, MatmulImpl::Exact, None, None,
        ).unwrap();
        check_close(
            &z_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &z_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            abs_tol,
            rel_tol,
            &format!("Gemma4 FastMoePermGguf vs Exact {dt:?}"),
        );

        // Verify `down_exps_scale` actually takes effect (scaled != unscaled).
        let mut moe_unscaled = moe.clone();
        moe_unscaled.down_exps_scale = None;
        let (z_unscaled, _) = crate::gemma4::run_gemma4_moe_and_post_ffn_norms(
            true, &gl, &moe_unscaled, &yd1, &u, t, d, 1e-6, top_k, &unit_d_f32, &inv_sqrt_d, MatmulImpl::Fast, None, None,
        ).unwrap();
        assert_ne!(z_fast.to_bits().unwrap(), z_unscaled.to_bits().unwrap(), "down_exps_scale must affect Gemma4 output");
    }
}

#[test]
fn fast_moe_perm_dispatch_count_is_five_fresh_and_four_with_reused_bucket() {
    let mut r = Rng::new(0x3b16_0003);
    let (e, top_k, t, d, im) = (8usize, 4usize, 32usize, 128usize, 96usize);
    let wg = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wu = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wd = encode_w(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.25);
    let h = Array::from_slice(&vec![0.25f32; t * d], &[t, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let idx = Array::from_indices(&(0..t * top_k).map(|i| (i % e) as u32).collect::<Vec<_>>(), &[t, top_k], Device::Gpu).unwrap();
    let w = Array::from_slice(&vec![0.25f32; t * top_k], &[t, top_k], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    crate::eval(&[&h, &idx, &w]).unwrap();

    // 1. Fresh moe_bucket: 1 moe_bucket + 1 perm_gather + 1 mm16_act_perm + 1 mm16_perm + 1 combine_perm = 5
    let out1 = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w, None, None, None, false).unwrap();
    let d0 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0);
    crate::eval_with(&[&out1], crate::EvalOptions { fuse: false }).unwrap();
    let used1 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0) - d0;
    assert_eq!(used1, 5, "fresh FastMoePermGguf must run 5 dispatches (got {used1})");

    // 2. Two FastMoePermGguf nodes sharing the same `idx` in one eval share 1 moe_bucket: 5 + 4 = 9
    let a = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w, None, None, None, false).unwrap();
    let b = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w, None, None, None, true).unwrap();
    let d1 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0);
    crate::eval_with(&[&a, &b], crate::EvalOptions { fuse: false }).unwrap();
    let used2 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0) - d1;
    assert_eq!(used2, 9, "shared bm=16 moe_bucket across two FastMoePermGguf nodes must run 5+4=9 dispatches (got {used2})");

    // 3. `force_no_fast_fusion` cleanly disables `can_fast_moe_perm_gguf` and `gemma4_perm_eligible`.
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(can_fast_moe_perm_gguf(&h, &idx, &wg, &wu, &wd, MatmulImpl::Fast, MatmulImpl::Fast, None, None, None));
    crate::eval::fast_norm::force_no_fast_fusion(true);
    let disabled = !can_fast_moe_perm_gguf(&h, &idx, &wg, &wu, &wd, MatmulImpl::Fast, MatmulImpl::Fast, None, None, None);
    crate::eval::fast_norm::force_no_fast_fusion(false);
    assert!(disabled, "force_no_fast_fusion(true) must disable FastMoePermGguf");
}

/// Encode one exact 32-element `Q8_0` block (IEEE FP16 scale `d` + 32 `i8` quants).
fn q8_0_block(d_f32: f32, qs: [i8; 32]) -> [u8; 34] {
    let mut out = [0u8; 34];
    let d_bits = Dtype::F16.store(d_f32) as u16;
    out[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for (i, &q) in qs.iter().enumerate() {
        out[2 + i] = q as u8;
    }
    out
}

/// Directed `Q8_0` bit-exact (`to_bits()`) fixture locking `moe_perm_t1.metal:167-190`'s
/// unrounded F32 gate/up -> activation -> multiply -> `half A_perm` single-store boundary
/// across both short-bucket (`len < 4`) and MMA (`len >= 4`) down paths, for SwiGLU
/// (`0x5231`, `0x5232`, `0x6442` vs early narrowing `0x5230`, `0x5233`, `0x6441`) and
/// unsaturated nonlinear GeGLU (both round-down and round-up).
#[test]
fn fast_moe_perm_single_store_f32_act_to_half_aperm_bit_exact() {
    let (e, t, top_k, d, im) = (3usize, 32usize, 1usize, 64usize, 32usize);
    // e=0: len=2 (<4 register-dot), e=1: len=2 (<4 register-dot), e=2: len=28 (16+12 MMA).
    let mut ids = vec![2u32; t];
    ids[0] = 0;
    ids[1] = 0;
    ids[2] = 1;
    ids[3] = 1;
    let idx = Array::from_indices(&ids, &[t, top_k], Device::Gpu).unwrap();

    // H[tok, 0] = 1.0 (BK=32 slice 0) and H[tok, 32] = 1.0 (BK=32 slice 1), rest 0.0.
    let mut hv = vec![0.0f32; t * d];
    for tok in 0..t {
        hv[tok * d] = 1.0;
        hv[tok * d + 32] = 1.0;
    }
    let h = Array::from_slice(&hv, &[t, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let w_unit = Array::from_slice(&vec![1.0f32; t * top_k], &[t, top_k], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();

    let mut q1 = [0i8; 32];
    q1[0] = 1;
    let mut q3 = [0i8; 32];
    q3[0] = 3;
    let mut q33 = [0i8; 32];
    q33[0] = 33;
    let zero_blk = q8_0_block(0.0, [0i8; 32]);

    // Build identical expert weights across all 3 experts (2 blocks per row for D=64):
    //   col 0 (SwiGLU gate round-down): g = 33 + 2^-6,     u = 1.5         -> 0x5231 (early: 0x5230)
    //   col 1 (SwiGLU gate round-up):   g = 33 + 3*2^-6,   u = 1.5         -> 0x5232 (early: 0x5233)
    //   col 2 (SwiGLU up rounding):     g = 33,            u = 33 + 2^-6   -> 0x6442 (early: 0x6441)
    //   col 3 (GeGLU unsat round-down): g = 2 + 2^-10,     u = 1.5
    //   col 4 (GeGLU unsat round-up):   g = 2 + 3*2^-10,   u = 2.5
    let mut g_raw = Vec::with_capacity(e * im * 2 * 34);
    let mut u_raw = Vec::with_capacity(e * im * 2 * 34);
    for _ex in 0..e {
        for col in 0..im {
            let (gb0, gb1, ub0, ub1) = match col {
                0 => (q8_0_block(1.0, q33), q8_0_block(2.0f32.powi(-6), q1), q8_0_block(1.5, q1), zero_blk),
                1 => (q8_0_block(1.0, q33), q8_0_block(2.0f32.powi(-6), q3), q8_0_block(1.5, q1), zero_blk),
                2 => (q8_0_block(1.0, q33), zero_blk, q8_0_block(1.0, q33), q8_0_block(2.0f32.powi(-6), q1)),
                3 => (q8_0_block(2.0, q1), q8_0_block(2.0f32.powi(-10), q1), q8_0_block(1.5, q1), zero_blk),
                4 => (q8_0_block(2.0, q1), q8_0_block(2.0f32.powi(-10), q3), q8_0_block(2.5, q1), zero_blk),
                _ => (zero_blk, zero_blk, zero_blk, zero_blk),
            };
            g_raw.extend_from_slice(&gb0);
            g_raw.extend_from_slice(&gb1);
            u_raw.extend_from_slice(&ub0);
            u_raw.extend_from_slice(&ub1);
        }
    }
    let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();
    let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();

    // Exact identity selector down projection: row `c` (c < I) selects `A_perm[c]` with weight 1.0.
    let mut d_raw = Vec::with_capacity(e * d * 34);
    for _ex in 0..e {
        for row in 0..d {
            let mut qr = [0i8; 32];
            if row < im {
                qr[row] = 1;
            }
            d_raw.extend_from_slice(&q8_0_block(1.0, qr));
        }
    }
    let wd = GgufWeight::from_blocks(&d_raw, GgufFormat::Q8_0, &[e, d, im], Device::Gpu).unwrap();

    // 1. SwiGLU single-store bit-exact verification across both len < 4 (tok 0..4) and MMA (tok 4..32)
    let out_swi = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w_unit, None, None, None, false)
        .unwrap()
        .to_bits()
        .unwrap();
    for tok in 0..t {
        let base = tok * d;
        assert_eq!(out_swi[base], 0x5231, "tok={tok} SwiGLU gate round-down: early-narrowed would be 0x5230");
        assert_eq!(out_swi[base + 1], 0x5232, "tok={tok} SwiGLU gate round-up: early-narrowed would be 0x5233");
        assert_eq!(out_swi[base + 2], 0x6442, "tok={tok} SwiGLU up retention: early-narrowed would be 0x6441");
    }

    // 2. Unsaturated GeGLU single-store bit-exact verification across both len < 4 and MMA
    let host_geglu_f16 = |g: f32, u: f32| -> u32 {
        let inner = (0.797_884_6_f32 * (g + 0.044715f32 * g * g * g)).clamp(-15.0, 15.0);
        let act = 0.5f32 * g * (1.0f32 + inner.tanh());
        Dtype::F16.store(act * u)
    };
    let g3 = 2.0f32 + 2.0f32.powi(-10);
    let g4 = 2.0f32 + 3.0f32 * 2.0f32.powi(-10);
    let want_c3 = host_geglu_f16(g3, 1.5);
    let early_c3 = host_geglu_f16(Dtype::F16.load(Dtype::F16.store(g3)), 1.5);
    let want_c4 = host_geglu_f16(g4, 2.5);
    let early_c4 = host_geglu_f16(Dtype::F16.load(Dtype::F16.store(g4)), 2.5);
    assert_eq!(want_c3, 0x41de);
    assert_eq!(want_c4, 0x44e5);
    assert_ne!(want_c3, early_c3, "GeGLU col 3 fixture must distinguish F32 vs early F16 narrowing");
    assert_ne!(want_c4, early_c4, "GeGLU col 4 fixture must distinguish F32 vs early F16 narrowing");

    let out_geg = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w_unit, None, None, None, true)
        .unwrap()
        .to_bits()
        .unwrap();
    for tok in 0..t {
        let base = tok * d;
        assert_eq!(out_geg[base + 3], want_c3, "tok={tok} GeGLU unsat round-down (early={early_c3:#x})");
        assert_eq!(out_geg[base + 4], want_c4, "tok={tok} GeGLU unsat round-up (early={early_c4:#x})");
    }
}

/// Directed bit-exact (`to_bits()`) Lock 3b combine checks on BOTH vector (`vec4_ok == 1`) and
/// scalar (`vec4_ok == 0`, offset-1 `sh = 0.0` slice) paths:
/// 1. Gemma 4 F32 `w_route * down_exps_scale` fusion: `Y=1, w_route=0.75`, `scale=1+2^-11` (F16)
///    / `1+2^-8` (BF16) -> exact `0x3a01` / `0x3f41` vs `0x3a00` / `0x3f40` if `scale * Y` narrows early.
/// 2. Exact 3-slot non-associative cancellation & absorption pinning ascending `inv_perm` slot
///    order (`j = 0..top_k-1`) vs bucket storage-order (`p` ascending) reduction.
#[test]
fn fast_moe_perm_combine_f32_scale_fusion_and_ascending_inv_perm_order_bit_exact() {
    let mut q1 = [0i8; 32];
    q1[0] = 1;
    let mut q2 = [0i8; 32];
    q2[0] = 2;
    let mut qm1 = [0i8; 32];
    qm1[0] = -1;
    let zero_blk = q8_0_block(0.0, [0i8; 32]);

    // --- Part A: Gemma 4 F32 `w_route * down_exps_scale` fusion (F16 -> 0x3a01, BF16 -> 0x3f41) ---
    {
        let (e, t, top_k, d, im) = (2usize, 32usize, 1usize, 32usize, 32usize);
        // e=0: len=2 (<4 register-dot), e=1: len=30 (16+14 MMA).
        let mut ids = vec![1u32; t];
        ids[0] = 0;
        ids[1] = 0;
        let idx = Array::from_indices(&ids, &[t, top_k], Device::Gpu).unwrap();

        let mut hv = vec![0.0f32; t * d];
        for tok in 0..t {
            hv[tok * d] = 1.0;
        }
        // gate col 0 = 32.0 (silu(32.0) == 32.0f exact), up col 0 = 2^-5 => A_perm[p, 0] == 1.0h exact.
        // down rows 0..d select col 0 with weight 1.0 => Y_perm[p, 0..d] == 1.0 exact.
        let (mut g_raw, mut u_raw, mut d_raw) = (Vec::new(), Vec::new(), Vec::new());
        for _ex in 0..e {
            for col in 0..im {
                g_raw.extend_from_slice(&if col == 0 { q8_0_block(32.0, q1) } else { zero_blk });
                u_raw.extend_from_slice(&if col == 0 { q8_0_block(2.0f32.powi(-5), q1) } else { zero_blk });
            }
            for _row in 0..d {
                d_raw.extend_from_slice(&q8_0_block(1.0, q1));
            }
        }
        let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();
        let wd = GgufWeight::from_blocks(&d_raw, GgufFormat::Q8_0, &[e, d, im], Device::Gpu).unwrap();

        for (dt, scale_val, want_bits, early_bits) in [
            (Dtype::F16, 1.0f32 + 2.0f32.powi(-11), 0x3a01u32, 0x3a00u32),
            (Dtype::BF16, 1.0f32 + 2.0f32.powi(-8), 0x3f41u32, 0x3f40u32),
        ] {
            let h = Array::from_slice(&hv, &[t, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let w_route = Array::from_slice(&vec![0.75f32; t * top_k], &[t, top_k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let down_scale = Array::from_slice(&[scale_val; 2], &[e], Device::Gpu).unwrap();
            // Offset-1 contiguous zero `sh` forces `vec4_ok == 0` scalar combine path (`+ 0.0` exact identity).
            let mut sh_buf = vec![0.0f32; t * d + 2];
            sh_buf[0] = f32::NAN;
            sh_buf[t * d + 1] = f32::NAN;
            let sh_unaligned = Array::from_slice(&sh_buf, &[t * d + 2], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap()
                .try_slice(0, 1, 1 + t * d)
                .unwrap()
                .try_reshape(&[t, d])
                .unwrap();

            for (path_tag, sh_opt) in [("vec4", None), ("scalar", Some(&sh_unaligned))] {
                let bits = try_fast_moe_perm_gguf_weighted(
                    &h, &idx, &wg, &wu, &wd, &w_route, Some(&down_scale), sh_opt, None, false,
                )
                .unwrap()
                .to_bits()
                .unwrap();
                assert!(
                    bits.iter().all(|&b| b == want_bits),
                    "{dt:?} {path_tag}: expected {want_bits:#x} (early-rounded would be {early_bits:#x}), got first={:#x}",
                    bits[0]
                );
            }
        }
    }

    // --- Part B: 3-slot non-associative cancellation & absorption (ascending `inv_perm` slot order) ---
    {
        let (e, t, top_k, d, im) = (3usize, 16usize, 3usize, 32usize, 32usize);
        // Distinct exact per-expert Y outputs: e=0 -> +2.0, e=1 -> -1.0, e=2 -> +1.0.
        // `moe_bucket` places e=0 before e=1 before e=2 in `Y_perm` storage order.
        let (mut g_raw, mut u_raw, mut d_raw) = (Vec::new(), Vec::new(), Vec::new());
        for ex in 0..e {
            for col in 0..im {
                g_raw.extend_from_slice(&if col == 0 { q8_0_block(32.0, q1) } else { zero_blk });
                u_raw.extend_from_slice(&if col == 0 { q8_0_block(2.0f32.powi(-5), q1) } else { zero_blk });
            }
            let d_blk = match ex {
                0 => q8_0_block(1.0, q2),  // Y_0 = +2.0
                1 => q8_0_block(1.0, qm1), // Y_1 = -1.0
                _ => q8_0_block(1.0, q1),  // Y_2 = +1.0
            };
            for _row in 0..d {
                d_raw.extend_from_slice(&d_blk);
            }
        }
        let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q8_0, &[e, im, d], Device::Gpu).unwrap();
        let wd = GgufWeight::from_blocks(&d_raw, GgufFormat::Q8_0, &[e, d, im], Device::Gpu).unwrap();

        let mut hv = vec![0.0f32; t * d];
        for tok in 0..t {
            hv[tok * d] = 1.0;
        }
        let h = Array::from_slice(&hv, &[t, d], Device::Gpu).unwrap();

        let mut ids = vec![0u32; t * top_k];
        let mut wv = vec![0.0f32; t * top_k];
        for tok in 0..t {
            let (row_idx, row_w): ([u32; 3], [f32; 3]) = match tok % 4 {
                // Descending [2, 1, 0]: terms [+1.0, -1.0, +2^-25]
                //   slot order:    (1.0 + -1.0) + 2^-25 = 2^-25 (0x3300_0000)
                //   storage order: (2^-25 + -1.0) + 1.0 = 0.0   (0x0000_0000)
                0 => ([2, 1, 0], [1.0, 1.0, 2.0f32.powi(-26)]),
                // Ascending [0, 1, 2]: terms [+2^-25, -1.0, +1.0]
                //   slot order:    (2^-25 + -1.0) + 1.0 = 0.0   (0x0000_0000)
                1 => ([0, 1, 2], [2.0f32.powi(-26), 1.0, 1.0]),
                // Descending [2, 1, 0]: terms [+1.0, +2^-24, +2^-24]
                //   slot order:    (1.0 + 2^-24) + 2^-24 = 1.0          (0x3f80_0000)
                //   storage order: (2^-24 + 2^-24) + 1.0 = 1.0 + 2^-23  (0x3f80_0001)
                2 => ([2, 1, 0], [1.0, -2.0f32.powi(-24), 2.0f32.powi(-25)]),
                // Ascending [0, 1, 2]: terms [+2^-24, +2^-24, +1.0]
                //   slot order:    (2^-24 + 2^-24) + 1.0 = 1.0 + 2^-23  (0x3f80_0001)
                _ => ([0, 1, 2], [2.0f32.powi(-25), -2.0f32.powi(-24), 1.0]),
            };
            ids[tok * 3..tok * 3 + 3].copy_from_slice(&row_idx);
            wv[tok * 3..tok * 3 + 3].copy_from_slice(&row_w);
        }
        let idx = Array::from_indices(&ids, &[t, top_k], Device::Gpu).unwrap();
        let w_route = Array::from_slice(&wv, &[t, top_k], Device::Gpu).unwrap();
        let mut sh_buf = vec![0.0f32; t * d + 2];
        sh_buf[0] = f32::NAN;
        sh_buf[t * d + 1] = f32::NAN;
        let sh_unaligned = Array::from_slice(&sh_buf, &[t * d + 2], Device::Gpu)
            .unwrap()
            .try_slice(0, 1, 1 + t * d)
            .unwrap()
            .try_reshape(&[t, d])
            .unwrap();

        let expected = [0x3300_0000u32, 0x0000_0000, 0x3f80_0000, 0x3f80_0001];
        for (path_tag, sh_opt) in [("vec4", None), ("scalar", Some(&sh_unaligned))] {
            let bits = try_fast_moe_perm_gguf_weighted(&h, &idx, &wg, &wu, &wd, &w_route, None, sh_opt, None, false)
                .unwrap()
                .to_bits()
                .unwrap();
            for tok in 0..t {
                let want = expected[tok % 4];
                assert!(
                    bits[tok * d..(tok + 1) * d].iter().all(|&b| b == want),
                    "{path_tag} tok={tok} (case {}): expected {want:#010x}, got {:#010x}",
                    tok % 4,
                    bits[tok * d]
                );
            }
        }
    }
}
