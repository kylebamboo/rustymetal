//! T0 `f64::to_bits()` hex goldens for all 5 WSP locators, 0-ULP `to_bits()` edited column/scalar
//! output & DAZ/FTZ verification across F32/F16/BF16, atomic multi-target `rollback()`
//! exclusivity pre-validation, and defensive locator/MGS guard tests (`docs/FP_CONTRACT_WSP.md` §8).

use super::models_and_guards::write_dense_moe_sized;
use super::moe_synth::TmpPath;
use super::{G4SynthSpec, write_dense_qwen3, write_gemma4_gguf};
use reference::dtype::Dtype;
use reference::ops::{add, div, mul, sqrt, sub};
use rustymetal::gguf::Gguf;
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Mixer};
use rustymetal::steer::{MlpActivationKind, MlpActivationTap};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, TensorTarget, WeightEditSession, locate_attention_heads,
    locate_columns_differential_t0, locate_down_proj_columns, locate_expert_columns_differential_t0,
    locate_moe_expert_columns, normalize_f64,
};
use rustymetal::{Array, Device, Error};

/// Independent reference formula for projected column bits (`docs/FP_CONTRACT_WSP.md` §8.4).
fn ref_project_col(dt: Dtype, orig: &[u32], u_hat: &[f32], alpha: f32, norm_preserving: bool) -> Vec<u32> {
    if alpha == 0.0 {
        return orig.to_vec();
    }
    let w: Vec<f32> = orig.iter().map(|&b| dt.load(b)).collect();
    let mut dot = 0.0_f32;
    for (&u, &x) in u_hat.iter().zip(&w) {
        dot = add(dot, mul(u, x));
    }
    let scaled = if alpha == 1.0 { dot } else { mul(alpha, dot) };
    let mut out: Vec<f32> = u_hat.iter().zip(&w).map(|(&u, &x)| sub(x, mul(u, scaled))).collect();
    if norm_preserving {
        let (mut s_old, mut s_new) = (0.0_f32, 0.0_f32);
        for (&xo, &xn) in w.iter().zip(&out) {
            s_old = add(s_old, mul(xo, xo));
            s_new = add(s_new, mul(xn, xn));
        }
        let (n_old, n_new) = (sqrt(s_old), sqrt(s_new));
        let floor = rustymetal::wsp::DEFAULT_COLLINEARITY_FLOOR as f32;
        if n_new >= mul(floor, n_old) && n_new > 0.0 && n_old.is_finite() && n_new.is_finite() {
            let ratio = div(n_old, n_new).min(rustymetal::wsp::NORM_PRESERVE_MAX_RATIO);
            for v in &mut out {
                *v = mul(*v, ratio);
            }
        }
    }
    out.into_iter().map(|v| dt.store(v)).collect()
}

fn ref_scale_col(dt: Dtype, orig: &[u32], scale: f32) -> Vec<u32> {
    if scale == 1.0 {
        return orig.to_vec();
    }
    orig.iter().map(|&b| dt.store(mul(dt.load(b), scale))).collect()
}

fn ref_rank1_col(dt: Dtype, orig: &[u32], u_f32: &[f32], v_col: f32, alpha: f32) -> Vec<u32> {
    if alpha == 0.0 {
        return orig.to_vec();
    }
    let av = mul(alpha, v_col);
    orig.iter().zip(u_f32).map(|(&b, &u)| dt.store(add(dt.load(b), mul(u, av)))).collect()
}

fn extract_col(flat_bits: &[u32], expert_base: usize, rows: usize, in_f: usize, col: usize) -> Vec<u32> {
    (0..rows).map(|r| flat_bits[expert_base + r * in_f + col]).collect()
}

fn splice_cols(base: &mut [u32], expert_base: usize, rows: usize, in_f: usize, cols: &[(usize, Vec<u32>)]) {
    for (col, bits) in cols {
        for r in 0..rows {
            base[expert_base + r * in_f + *col] = bits[r];
        }
    }
}

fn dense_down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    let FeedForward::Dense(mlp) = &m.layers[layer].mlp else { panic!() };
    let Linear::Dense { w, .. } = &mlp.down else { panic!() };
    w.to_bits().unwrap()
}

fn attn_out_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    let Mixer::Attention(a) = &m.layers[layer].mixer else { panic!() };
    let Linear::Dense { w, .. } = &a.o else { panic!() };
    w.to_bits().unwrap()
}

fn g4_spec_1l(
    weight_bf16: bool, n_exp: usize, eff: usize,
    scales: Option<Vec<f32>>, g_ffn: Option<Vec<f32>>, g_2: Option<Vec<f32>>,
) -> G4SynthSpec {
    G4SynthSpec {
        weight_bf16, has_moe: true, n_layers: 1, d: 8, im: 16, hd_swa: 8, hd_glo: 8,
        n_exp, top_k: 2, eff, down_exps_scales: scales,
        custom_post_ffn_norm: g_ffn, custom_post_ffw_norm_1: None, custom_post_ffw_norm_2: g_2,
    }
}

fn make_g4_tap(t: usize, k: usize, eff: usize, idx: &[u32], w: &[f32], act: &[f32]) -> MlpActivationTap {
    MlpActivationTap {
        layer: 0,
        kind: MlpActivationKind::Gemma4Parallel {
            dense_act: Array::from_slice(&vec![0.0_f32; t * 16], &[t, 16], Device::Cpu).unwrap(),
            idx: Array::from_indices(idx, &[t, k], Device::Cpu).unwrap(),
            weights: Array::from_slice(w, &[t, k], Device::Cpu).unwrap(),
            expert_act: Array::from_slice(act, &[t, k, eff], Device::Cpu).unwrap(),
        },
    }
}

#[test]
fn t0_locator_hex_goldens_differential_and_non_power_of_two_expert_scale() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // (d) `locate_columns_differential_t0` (`test_1a` scores + non-power-of-two `d_eff`).
    let w_1a: Vec<f32> = vec![3.0, -2.0, 1e-3, 2.0, 1.0, 0.0, 0.0, 0.0, 2.0, 5.0];
    let got_1a = locate_columns_differential_t0(
        &w_1a, 2, 5, &[1.0, 0.0], &[-2.0, -2.5, 2.0, 2.0, 3.0], &[0.0, -0.5, 1.0, 1.0, 1.0], 10,
    )
    .unwrap();
    assert_eq!(
        got_1a.iter().map(|&(c, s)| (c, s.to_bits())).collect::<Vec<_>>(),
        vec![
            (1, 0x4010_0000_0000_0000_u64), // 4.0
            (3, 0x4000_0000_0000_0000_u64), // 2.0 (tie broken ascending: 3 before 4)
            (4, 0x4000_0000_0000_0000_u64), // 2.0
            (2, 0x3f50_624d_e000_0000_u64), // f64::from(1e-3_f32) * 1.0
        ]
    );

    let w_npot: Vec<f32> = vec![0.41, -0.23, 0.17, -0.59, 0.31, -0.19, 0.27, -0.13, -0.37];
    let got_npot = locate_columns_differential_t0(
        &w_npot, 3, 3, &[0.3, -0.7, 0.5], &[0.89, 0.71, 0.61], &[0.23, 0.29, 0.83], 10,
    )
    .unwrap();
    assert_eq!(
        got_npot.iter().map(|&(c, s)| (c, s.to_bits())).collect::<Vec<_>>(),
        vec![(0, 0x3fdf_1c4b_871c_43d3_u64), (2, 0x3f2f_a6cc_7c32_3205_u64)]
    );

    // (e) `locate_expert_columns_differential_t0` with non-power-of-two `s_e = 0.3_f32`:
    // Contracted per-row `dot += d_eff[row] * (s_e * w)` gives `0x3fcc_d0bb_4cd1_0220_u64` on col 0,
    // distinguishing it from BOTH folding `s_e` into `delta_a` (`0x3fcc_d0bb_4cd1_0222_u64`) and
    // factoring `s_e` outside `dot` (`0x3fcc_d0bb_4cd1_0221_u64`).
    let w_exp: Vec<f32> = vec![0.33, 0.41, -0.77, -0.29, 0.55, 0.63, 0.91, 0.47];
    let d_exp = [0.87_f64, -0.31, 0.53, 0.89];
    let got_exp = locate_expert_columns_differential_t0(
        &w_exp, 4, 2, &d_exp, 0.3_f32, &[0.83, 0.91], &[0.19, 0.27], 2,
    )
    .unwrap();
    let got_exp_bits: Vec<(usize, u64)> = got_exp.iter().map(|&(c, s)| (c, s.to_bits())).collect();
    assert_eq!(
        got_exp_bits,
        vec![(0, 0x3fcc_d0bb_4cd1_0220_u64), (1, 0x3fc5_3aa0_9a50_df36_u64)]
    );
    assert_ne!(got_exp_bits[0].1, 0x3fcc_d0bb_4cd1_0222_u64, "must not fold s_e into delta_a");
    assert_ne!(got_exp_bits[0].1, 0x3fcc_d0bb_4cd1_0221_u64, "must not factor s_e outside dot");
}

#[test]
fn t0_locator_hex_goldens_attention_heads_static_fallback_and_full_gemma4_moe() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // (a) `locate_attention_heads` & (b) `locate_down_proj_columns` static fallback on 1-layer model.
    let dir = TmpPath::dir("wsp-edit", "bit-exact-loc-dense");
    write_dense_qwen3(&dir, Dtype::F32, 1, 801);
    let mut dm = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let d_res32: Vec<f64> = (0..32_i32).map(|i| f64::from((i * 5 + 3) % 11 - 5) * 0.17).collect();
    let d_eff32 = normalize_f64(&d_res32).unwrap();

    {
        let Mixer::Attention(a) = &mut dm.layers[0].mixer else { panic!() };
        let Linear::Dense { w, .. } = &mut a.o else { panic!() };
        let w_o: Vec<f32> = (0..32_i32)
            .flat_map(|r| (0..32_i32).map(move |c| ((r * 7 + c * 13 + 3) % 29 - 14) as f32 * 0.03))
            .collect();
        *w = Array::from_slice(&w_o, &[32, 32], Device::Gpu).unwrap();
        w.eval().unwrap();
    }
    {
        let FeedForward::Dense(mlp) = &mut dm.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mut mlp.down else { panic!() };
        let mut w_d = Vec::with_capacity(32 * 48);
        for (r, &de) in d_eff32.iter().enumerate() {
            for c in 0..48 {
                let v = if c == 7 {
                    (de * 1.5) as f32
                } else if c == 19 {
                    0.0_f32
                } else {
                    (((r * 11 + c * 5 + 1) % 23) as i32 - 11) as f32 * 0.07
                };
                w_d.push(v);
            }
        }
        *w = Array::from_slice(&w_d, &[32, 48], Device::Gpu).unwrap();
        w.eval().unwrap();
    }

    let heads = locate_attention_heads(
        &dm, 0, &d_res32, &[0.85, 0.30, 0.72, 0.91], &[0.20, 0.55, 0.31, 0.44], 4,
    )
    .unwrap();
    assert_eq!(
        heads.iter().map(|h| (h.head, h.score.to_bits())).collect::<Vec<_>>(),
        vec![
            (0, 0x3fd5_4672_74ad_09f7_u64),
            (3, 0x3fc8_3bb3_2fff_06f0_u64),
            (2, 0x3fc3_6f12_8d20_0315_u64),
        ]
    );

    let stat = locate_down_proj_columns(&dm, 0, ColumnTarget::DenseMlp, &d_res32, None, None, 4).unwrap();
    assert_eq!(
        stat.iter().map(|s| (s.col, s.score.to_bits())).collect::<Vec<_>>(),
        vec![
            (7, 0x3fef_ffff_ffff_fffc_u64),
            (13, 0x3fd7_dc30_6d48_9bb9_u64), // periodic tie with col 36 broken ascending
            (36, 0x3fd7_dc30_6d48_9bb9_u64),
            (5, 0x3fd2_32fd_439e_bdfa_u64),
        ]
    );

    // (c) `locate_moe_expert_columns` full-model Gemma 4 path with custom post-norms, non-power-of-two
    // `down_exps_scale`, and zero-fire experts (2 and 3) on `pos_tap`.
    let tmp = TmpPath::dir("wsp-edit", "bit-exact-loc-g4");
    let path = tmp.join("g4_moe_golden.gguf");
    let sp = g4_spec_1l(
        false, 4, 3, Some(vec![0.3, -0.7, 1.1, 0.6]),
        Some(vec![1.2, 0.8, 1.5, 0.7, 1.1, 0.9, 1.3, 0.6]),
        Some(vec![0.9, 1.3, 0.6, 1.1, 0.7, 1.4, 0.8, 1.2]),
    );
    write_gemma4_gguf(&path, &sp);
    let mut g4 = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    {
        let moe = g4.gemma4.as_mut().unwrap().layers[0].moe.as_mut().unwrap();
        let Experts::Dense { w } = &mut moe.down_exps else { panic!() };
        let flat: Vec<f32> = (0..4usize)
            .flat_map(|e| (0..8usize).flat_map(move |r| (0..3usize).map(move |c| (((e * 17 + r * 7 + c * 11 + 2) % 19) as i32 - 9) as f32 * 0.09)))
            .collect();
        *w = Array::from_slice(&flat, &[4, 8, 3], Device::Gpu).unwrap();
        w.eval().unwrap();
    }

    let neg_tap = make_g4_tap(
        3, 2, 3, &[0, 1, 2, 0, 1, 3], &[0.7, 0.3, 0.6, 0.4, 0.8, 0.2],
        &[1.2, -0.4, 0.5, -0.8, 0.5, -0.3, 0.9, 0.3, -0.7, 0.5, -0.2, 0.8, -1.1, 0.2, -0.6, 0.7, -0.5, 0.4],
    );
    let pos_tap = make_g4_tap(
        2, 2, 3, &[0, 1, 0, 1], &[0.6, 0.4, 0.5, 0.5],
        &[0.3, 0.5, -0.1, 0.2, 0.6, 0.3, 0.1, 0.4, 0.2, 0.4, 0.3, 0.5],
    );
    let d_res8 = [0.6_f64, -0.3, 0.5, 0.9, -0.4, 0.7, -0.2, 0.8];
    let moe_scores =
        locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d_res8, &neg_tap, &pos_tap, 10).unwrap();
    assert_eq!(
        moe_scores.iter().map(|s| (s.expert.unwrap(), s.col, s.score.to_bits())).collect::<Vec<_>>(),
        vec![
            (2, 0, 0x3fb7_67b5_8508_226a_u64),
            (3, 0, 0x3f9a_f853_0aed_b498_u64),
            (0, 0, 0x3f96_1a5b_aed7_5d33_u64),
            (1, 0, 0x3f87_945a_306a_4c19_u64),
            (3, 2, 0x3f83_b1ae_918b_3cf0_u64),
            (3, 1, 0x3f82_6346_2bee_40d2_u64),
        ]
    );
}

#[test]
fn bit_exact_edited_columns_across_f32_f16_bf16_and_f32_subnormal_daz_ftz() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, in_f) = (32usize, 48usize);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir_path = TmpPath::dir("wsp-edit", &format!("bit-exact-cols-{dt:?}"));
        write_dense_qwen3(&dir_path, dt, 1, 810);
        let mut model = LlamaModel::load(&dir_path, Device::Gpu).unwrap();

        // Inject special values: col 0 row 0 = -0.0; col 9 = [2.5, 0, ...] (zero-norm skip);
        // F32: row 1 = +subnormal `0x0040_0001`, row 2 = -subnormal `0x8000_0007`, col 6 row 3 =
        // custom quiet NaN `0x7fc1_2345`, col 10 row 0 = `3.0e20` (overflow-norm skip).
        {
            let FeedForward::Dense(mlp) = &mut model.layers[0].mlp else { panic!() };
            let Linear::Dense { w, .. } = &mut mlp.down else { panic!() };
            let mut vals = w.to_vec().unwrap();
            vals[0] = -0.0_f32;
            for r in 0..rows {
                vals[r * in_f + 9] = if r == 0 { 2.5_f32 } else { 0.0_f32 };
            }
            if dt == Dtype::F32 {
                vals[in_f] = f32::from_bits(0x0040_0001);
                vals[2 * in_f] = f32::from_bits(0x8000_0007);
                vals[3 * in_f + 6] = f32::from_bits(0x7fc1_2345);
                vals[10] = 3.0e20_f32;
            }
            let a = Array::from_slice(&vals, &[rows, in_f], Device::Gpu).unwrap();
            *w = if dt == Dtype::F32 { a } else { a.astype(dt) };
            w.eval().unwrap();
        }

        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
        let orig_down = dense_down_bits(&model, 0);
        let orig_attn = attn_out_bits(&model, 0);
        let mut sess = WeightEditSession::new(&model).unwrap();

        // `u_hat[1] == 0.0` & `u_hat[2] == 0.0` distinguish `reference::ops` DAZ/FTZ from plain IEEE-754.
        let mut dir_f32: Vec<f32> = (0..rows).map(|r| ((r as f32) - 12.0) * 0.13).collect();
        dir_f32[1] = 0.0;
        dir_f32[2] = 0.0;
        let d_res_f64: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
        let u_hat: Vec<f32> = normalize_f64(&d_res_f64).unwrap().into_iter().map(|x| x as f32).collect();
        let u_axis0: Vec<f32> = (0..rows).map(|r| if r == 0 { 1.0_f32 } else { 0.0_f32 }).collect();

        // 0. Raw-bit no-ops (`alpha == 0.0`, `scale == 1.0`) preserve F32 subnormals & custom NaN payload.
        sess.snapshot();
        for op in [
            EditOp::ProjectColumns {
                layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 6],
                dir_f32: dir_f32.clone(), alpha: 0.0, norm_preserving: true,
            },
            EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 6], scale: 1.0 },
            EditOp::AddRank1 {
                layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 6],
                u_f32: vec![0.5_f32; rows], v_f32: vec![0.3, -0.7], alpha: 0.0,
            },
        ] {
            sess.apply(&mut model, &op).unwrap();
        }
        assert_eq!(dense_down_bits(&model, 0), orig_down, "{dt:?}: raw-bit no-ops must preserve bits");
        assert!(sess.rollback(&mut model).unwrap());

        // 1. `ProjectColumns` (`norm_preserving = false`, `alpha = 1.0` and `alpha = 0.65`).
        for alpha in [1.0_f32, 0.65_f32] {
            sess.snapshot();
            sess.apply(
                &mut model,
                &EditOp::ProjectColumns {
                    layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 3],
                    dir_f32: dir_f32.clone(), alpha, norm_preserving: false,
                },
            )
            .unwrap();
            let mut exp = orig_down.clone();
            let c0 = ref_project_col(dt, &extract_col(&orig_down, 0, rows, in_f, 0), &u_hat, alpha, false);
            let c3 = ref_project_col(dt, &extract_col(&orig_down, 0, rows, in_f, 3), &u_hat, alpha, false);
            splice_cols(&mut exp, 0, rows, in_f, &[(0, c0), (3, c3)]);
            let got = dense_down_bits(&model, 0);
            assert_eq!(got, exp, "{dt:?}: ProjectColumns(np=false, alpha={alpha}) bits mismatch");
            if dt == Dtype::F32 {
                assert_eq!(got[in_f], 0x0000_0000, "F32 +subnormal must flush to +0.0");
                assert_eq!(got[2 * in_f], 0x8000_0000, "F32 -subnormal must flush to -0.0");
            }
            assert!(sess.rollback(&mut model).unwrap());
            assert_eq!(dense_down_bits(&model, 0), orig_down);
        }

        // 2. `ProjectColumns` (`norm_preserving = true`, general + zero-norm skip + overflow-norm skip).
        sess.snapshot();
        sess.apply(
            &mut model,
            &EditOp::ProjectColumns {
                layer: 0, target: ColumnTarget::DenseMlp, cols: vec![1, 5],
                dir_f32: dir_f32.clone(), alpha: 0.85, norm_preserving: true,
            },
        )
        .unwrap();
        let mut exp_np = orig_down.clone();
        let c1 = ref_project_col(dt, &extract_col(&orig_down, 0, rows, in_f, 1), &u_hat, 0.85, true);
        let c5 = ref_project_col(dt, &extract_col(&orig_down, 0, rows, in_f, 5), &u_hat, 0.85, true);
        splice_cols(&mut exp_np, 0, rows, in_f, &[(1, c1), (5, c5)]);
        assert_eq!(dense_down_bits(&model, 0), exp_np, "{dt:?}: ProjectColumns(np=true) bits mismatch");
        assert!(sess.rollback(&mut model).unwrap());

        sess.snapshot();
        let skip_cols = if dt == Dtype::F32 { vec![9, 10] } else { vec![9] };
        sess.apply(
            &mut model,
            &EditOp::ProjectColumns {
                layer: 0, target: ColumnTarget::DenseMlp, cols: skip_cols.clone(),
                dir_f32: u_axis0.clone(), alpha: 1.0, norm_preserving: true,
            },
        )
        .unwrap();
        let mut exp_skip = orig_down.clone();
        for &sc in &skip_cols {
            let cs = ref_project_col(dt, &extract_col(&orig_down, 0, rows, in_f, sc), &u_axis0, 1.0, true);
            splice_cols(&mut exp_skip, 0, rows, in_f, &[(sc, cs)]);
        }
        let got_skip = dense_down_bits(&model, 0);
        assert_eq!(got_skip, exp_skip, "{dt:?}: ProjectColumns(np=true) skip path bits mismatch");
        assert!(extract_col(&got_skip, 0, rows, in_f, 9).iter().all(|&b| b == 0));
        assert!(sess.rollback(&mut model).unwrap());
        assert_eq!(dense_down_bits(&model, 0), orig_down);

        // 3. `ScaleColumns` & `ScaleAttentionHead` (`scale = 2.0` DAZ subnormal flush + NaN canon on F32).
        sess.snapshot();
        sess.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 6], scale: 2.0 })
            .unwrap();
        sess.apply(&mut model, &EditOp::ScaleAttentionHead { layer: 0, head: 2, scale: 0.43 }).unwrap();
        let mut exp_sc = orig_down.clone();
        let sc0 = ref_scale_col(dt, &extract_col(&orig_down, 0, rows, in_f, 0), 2.0);
        let sc6 = ref_scale_col(dt, &extract_col(&orig_down, 0, rows, in_f, 6), 2.0);
        splice_cols(&mut exp_sc, 0, rows, in_f, &[(0, sc0), (6, sc6)]);
        let got_sc = dense_down_bits(&model, 0);
        assert_eq!(got_sc, exp_sc, "{dt:?}: ScaleColumns bits mismatch");
        if dt == Dtype::F32 {
            assert_eq!(got_sc[in_f], 0x0000_0000, "DAZ must flush subnormal before * 2.0");
            assert_eq!(got_sc[3 * in_f + 6], 0x7fc0_0000, "Dtype::store must canonicalize NaN payload");
        }
        let mut exp_at = orig_attn.clone();
        for c in 16..24 {
            let ca = ref_scale_col(dt, &extract_col(&orig_attn, 0, rows, 32, c), 0.43);
            splice_cols(&mut exp_at, 0, rows, 32, &[(c, ca)]);
        }
        assert_eq!(attn_out_bits(&model, 0), exp_at, "{dt:?}: ScaleAttentionHead bits mismatch");
        assert!(sess.rollback(&mut model).unwrap());
        assert_eq!(dense_down_bits(&model, 0), orig_down);
        assert_eq!(attn_out_bits(&model, 0), orig_attn);
        if dt == Dtype::F32 {
            assert_eq!(dense_down_bits(&model, 0)[in_f], 0x0040_0001);
            assert_eq!(dense_down_bits(&model, 0)[3 * in_f + 6], 0x7fc1_2345);
        }

        // 4. `AddRank1` multi-column exact `to_bits()`.
        let u_r1: Vec<f32> = (0..rows).map(|r| ((r as f32) - 8.5) * 0.07).collect();
        let v_r1 = vec![0.41_f32, -0.29_f32];
        sess.snapshot();
        sess.apply(
            &mut model,
            &EditOp::AddRank1 {
                layer: 0, target: ColumnTarget::DenseMlp, cols: vec![2, 14],
                u_f32: u_r1.clone(), v_f32: v_r1.clone(), alpha: 0.73,
            },
        )
        .unwrap();
        let mut exp_r1 = orig_down.clone();
        let r1_2 = ref_rank1_col(dt, &extract_col(&orig_down, 0, rows, in_f, 2), &u_r1, v_r1[0], 0.73);
        let r1_14 = ref_rank1_col(dt, &extract_col(&orig_down, 0, rows, in_f, 14), &u_r1, v_r1[1], 0.73);
        splice_cols(&mut exp_r1, 0, rows, in_f, &[(2, r1_2), (14, r1_14)]);
        assert_eq!(dense_down_bits(&model, 0), exp_r1, "{dt:?}: AddRank1 bits mismatch");
        assert!(sess.rollback(&mut model).unwrap());
        assert_eq!(dense_down_bits(&model, 0), orig_down);
    }
}

#[test]
fn bit_exact_moe_and_gemma4_expert_edits_scalars_and_zero_scale_rollback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Standard `FeedForward::Moe` across F32/F16/BF16: `ProjectExpertColumns` & `ScaleExpertColumns`.
    let (n_exp, d, ie) = (3usize, 16usize, 12usize);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir_path = TmpPath::dir("wsp-edit", &format!("bit-exact-moe-{dt:?}"));
        write_dense_moe_sized(&dir_path, dt, n_exp, d, ie, 820);
        let mut m = LlamaModel::load(&dir_path, Device::Gpu).unwrap();
        let read_moe = |m: &LlamaModel| -> Vec<u32> {
            let FeedForward::Moe(moe) = &m.layers[0].mlp else { panic!() };
            let Experts::Dense { w } = &moe.down else { panic!() };
            w.to_bits().unwrap()
        };
        let orig = read_moe(&m);
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let mut sess = WeightEditSession::new(&m).unwrap();
        sess.set_allow_routed_experts(true);
        let dir_f32: Vec<f32> = (0..d).map(|i| ((i as f32) - 5.5) * 0.19).collect();
        let u_hat: Vec<f32> = normalize_f64(&dir_f32.iter().map(|&x| f64::from(x)).collect::<Vec<_>>())
            .unwrap()
            .into_iter()
            .map(|x| x as f32)
            .collect();

        sess.snapshot();
        sess.apply(
            &mut m,
            &EditOp::ProjectExpertColumns {
                layer: 0, target: ExpertTarget::MoeDown, expert: 1, cols: vec![0, 7],
                dir_f32: dir_f32.clone(), alpha: 0.9, norm_preserving: true,
            },
        )
        .unwrap();
        sess.apply(
            &mut m,
            &EditOp::ScaleExpertColumns {
                layer: 0, target: ExpertTarget::MoeDown, expert: 2, cols: vec![3, 11], scale: 0.35,
            },
        )
        .unwrap();
        let mut exp = orig.clone();
        let b1 = d * ie;
        let p0 = ref_project_col(dt, &extract_col(&orig, b1, d, ie, 0), &u_hat, 0.9, true);
        let p7 = ref_project_col(dt, &extract_col(&orig, b1, d, ie, 7), &u_hat, 0.9, true);
        splice_cols(&mut exp, b1, d, ie, &[(0, p0), (7, p7)]);
        let b2 = 2 * d * ie;
        let s3 = ref_scale_col(dt, &extract_col(&orig, b2, d, ie, 3), 0.35);
        let s11 = ref_scale_col(dt, &extract_col(&orig, b2, d, ie, 11), 0.35);
        splice_cols(&mut exp, b2, d, ie, &[(3, s3), (11, s11)]);
        assert_eq!(read_moe(&m), exp, "{dt:?}: MoeDown expert column edit bits mismatch");
        assert!(sess.rollback(&mut m).unwrap());
        assert_eq!(read_moe(&m), orig, "{dt:?}: MoeDown rollback must be bit-exact");
    }

    // 2. Gemma 4 `Gemma4MoeDown` (F32 & BF16) + `ScaleExpertScalar` (`scale = 0.0` rollback & DAZ) + `Batch`.
    let g_ffn = vec![1.25_f32, 0.8, 1.5, 0.7, 1.1, 0.9, 1.3, 0.6];
    let g_2 = vec![0.9_f32, 1.3, 0.6, 1.1, 0.7, 1.4, 0.8, 1.2];
    let sub_bits = 0x0040_0001_u32;
    for weight_bf16 in [false, true] {
        let dt = if weight_bf16 { Dtype::BF16 } else { Dtype::F32 };
        let tmp = TmpPath::dir("wsp-edit", &format!("bit-exact-g4-{dt:?}"));
        let path = tmp.join("g4_exact.gguf");
        let sp = g4_spec_1l(
            weight_bf16, 4, 6,
            Some(vec![0.8, -0.5, f32::from_bits(sub_bits), 1.3]),
            Some(g_ffn.clone()), Some(g_2.clone()),
        );
        write_gemma4_gguf(&path, &sp);
        let mut g4 = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        let read_g4_exps = |m: &LlamaModel| -> Vec<u32> {
            let moe = m.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap();
            let Experts::Dense { w } = &moe.down_exps else { panic!() };
            w.to_bits().unwrap()
        };
        let read_g4_scales = |m: &LlamaModel| -> Vec<u32> {
            m.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap()
        };
        let orig_exps = read_g4_exps(&g4);
        let orig_scales = read_g4_scales(&g4);

        let dir_f32 = vec![0.6_f32, -0.3, 0.5, 0.9, -0.4, 0.7, -0.2, 0.8];
        let pulled: Vec<f64> = (0..8)
            .map(|i| f64::from(dir_f32[i]) * (f64::from(g_ffn[i]) * f64::from(g_2[i])))
            .collect();
        let u_hat: Vec<f32> = normalize_f64(&pulled).unwrap().into_iter().map(|x| x as f32).collect();

        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4).unwrap();
        let mut gs = WeightEditSession::new(&g4).unwrap();
        gs.set_allow_routed_experts(true);

        // Single `ScaleExpertScalar { scale: 0.0 }` -> `-0.0` (`0x8000_0000`), then bit-exact rollback!
        gs.snapshot();
        gs.apply(&mut g4, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: 0.0 }).unwrap();
        assert_eq!(read_g4_scales(&g4)[1], (-0.0_f32).to_bits());
        assert!(gs.rollback(&mut g4).unwrap());
        assert_eq!(read_g4_scales(&g4), orig_scales, "single ScaleExpertScalar(0.0) rollback must be bit-exact");

        // `Gemma4MoeDown` edits + `ScaleExpertScalar(1.0)` raw-bit noop + `ScaleExpertScalarsBatch` DAZ flush.
        gs.snapshot();
        gs.apply(
            &mut g4,
            &EditOp::ProjectExpertColumns {
                layer: 0, target: ExpertTarget::Gemma4MoeDown, expert: 1, cols: vec![1, 4],
                dir_f32: dir_f32.clone(), alpha: 0.75, norm_preserving: false,
            },
        )
        .unwrap();
        gs.apply(
            &mut g4,
            &EditOp::ScaleExpertColumns {
                layer: 0, target: ExpertTarget::Gemma4MoeDown, expert: 3, cols: vec![0, 5], scale: 0.42,
            },
        )
        .unwrap();
        gs.apply(&mut g4, &EditOp::ScaleExpertScalar { layer: 0, expert: 2, scale: 1.0 }).unwrap();
        assert_eq!(read_g4_scales(&g4)[2], sub_bits, "scale == 1.0 must preserve subnormal raw bits");
        gs.apply(
            &mut g4,
            &EditOp::ScaleExpertScalarsBatch { layer: 0, multipliers: vec![(0, 0.35), (2, 2.0), (3, 0.75)] },
        )
        .unwrap();

        let mut exp_w = orig_exps.clone();
        let eb1 = 8 * 6;
        let c1 = ref_project_col(dt, &extract_col(&orig_exps, eb1, 8, 6, 1), &u_hat, 0.75, false);
        let c4 = ref_project_col(dt, &extract_col(&orig_exps, eb1, 8, 6, 4), &u_hat, 0.75, false);
        splice_cols(&mut exp_w, eb1, 8, 6, &[(1, c1), (4, c4)]);
        let eb3 = 3 * 8 * 6;
        let s0 = ref_scale_col(dt, &extract_col(&orig_exps, eb3, 8, 6, 0), 0.42);
        let s5 = ref_scale_col(dt, &extract_col(&orig_exps, eb3, 8, 6, 5), 0.42);
        splice_cols(&mut exp_w, eb3, 8, 6, &[(0, s0), (5, s5)]);
        assert_eq!(read_g4_exps(&g4), exp_w, "{dt:?}: Gemma4MoeDown edited bits mismatch");

        let exp_scales = vec![
            mul(f32::from_bits(orig_scales[0]), 0.35).to_bits(),
            orig_scales[1],
            0x0000_0000_u32, // DAZ flushes `0x0040_0001` before `* 2.0`
            mul(f32::from_bits(orig_scales[3]), 0.75).to_bits(),
        ];
        assert_eq!(read_g4_scales(&g4), exp_scales, "{dt:?}: ScaleExpertScalarsBatch bits mismatch");

        assert!(gs.rollback(&mut g4).unwrap());
        assert_eq!(read_g4_exps(&g4), orig_exps, "{dt:?}: Gemma4MoeDown rollback must be bit-exact");
        assert_eq!(read_g4_scales(&g4), orig_scales, "{dt:?}: Gemma4 scales rollback must be bit-exact");
    }
}

#[test]
fn rollback_prevalidates_all_targets_atomically_before_pop_or_write() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Multi-target `AttnOut(0)` + `DenseMlp(0)` with a live `Array` clone on `DenseMlp(0)`.
    let dir = TmpPath::dir("wsp-edit", "atomic-rollback");
    write_dense_qwen3(&dir, Dtype::F32, 2, 830);
    let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let (orig_attn, orig_down) = (attn_out_bits(&model, 0), dense_down_bits(&model, 0));

    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.snapshot();
    let cand = [1.0_f64, 0.0, 0.0, 0.0];
    sess.commit_direction(0, TensorTarget::SharedDown, &cand).unwrap();
    sess.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0, 3], scale: 0.5 })
        .unwrap();
    sess.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![1, 4], scale: 0.25 })
        .unwrap();
    let (edited_attn, edited_down) = (attn_out_bits(&model, 0), dense_down_bits(&model, 0));
    assert_ne!(edited_attn, orig_attn);
    assert_ne!(edited_down, orig_down);

    // Clone the SECOND target (`DenseMlp(0)`, ordered after `AttnOut(0)` in `BTreeMap<TargetKey, _>`).
    let leaked_dense_w = {
        let FeedForward::Dense(mlp) = &model.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mlp.down else { panic!() };
        w.clone()
    };
    let err = sess.rollback(&mut model).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("ref_count")), "got {err:?}");
    assert_eq!(attn_out_bits(&model, 0), edited_attn, "AttnOut(0) must not partially roll back");
    assert_eq!(dense_down_bits(&model, 0), edited_down);
    assert_eq!(sess.open_snapshots(), 1);
    assert_eq!(sess.edit_count(), 2);
    assert!(sess.project_candidate(0, TensorTarget::SharedDown, &cand).is_err());

    drop(leaked_dense_w);
    assert!(sess.rollback(&mut model).unwrap());
    assert_eq!(attn_out_bits(&model, 0), orig_attn);
    assert_eq!(dense_down_bits(&model, 0), orig_down);
    assert_eq!((sess.open_snapshots(), sess.edit_count(), sess.unique_weights_edited()), (0, 0, 0));
    assert!(sess.project_candidate(0, TensorTarget::SharedDown, &cand).is_ok());

    // 2. Multi-target `AttnOut(0)` + Gemma 4 `ScaleExpertScalar` (`saved_scalars`) pre-validation.
    let tmp = TmpPath::dir("wsp-edit", "atomic-rollback-g4");
    let path = tmp.join("g4_rb.gguf");
    write_gemma4_gguf(&path, &g4_spec_1l(true, 4, 8, Some(vec![0.9, -0.5, 1.1, 0.7]), None, None));
    let mut g4 = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4).unwrap();
    let g4_attn_orig = attn_out_bits(&g4, 0);
    let g4_scale_orig = g4.gemma4.as_ref().unwrap().layers[0]
        .moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap();
    let mut gs = WeightEditSession::new(&g4).unwrap();
    gs.snapshot();
    gs.apply(&mut g4, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 })
        .unwrap();
    gs.apply(&mut g4, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: 0.0 }).unwrap();
    let g4_attn_edited = attn_out_bits(&g4, 0);
    let leaked_scale = g4.gemma4.as_ref().unwrap().layers[0]
        .moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().clone();
    assert!(matches!(gs.rollback(&mut g4), Err(Error::Unsupported(_))));
    assert_eq!(attn_out_bits(&g4, 0), g4_attn_edited);
    assert_eq!(gs.open_snapshots(), 1);
    drop(leaked_scale);
    assert!(gs.rollback(&mut g4).unwrap());
    assert_eq!(attn_out_bits(&g4, 0), g4_attn_orig);
    assert_eq!(
        g4.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap(),
        g4_scale_orig
    );
}

#[test]
fn defensive_guards_moe_tap_down_scale_len_row_major_and_mgs_dim() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. MGS basis dimension mismatch guard (`seed_protected_ffn_direction` & `project_candidate`).
    let dir = TmpPath::dir("wsp-edit", "defensive-guards");
    write_dense_qwen3(&dir, Dtype::F32, 2, 840);
    let mut dm = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut sess = WeightEditSession::new(&dm).unwrap();
    let mut seed32 = [0.0_f64; 32];
    seed32[0] = 1.0;
    sess.seed_protected_ffn_direction(0, &seed32).unwrap();
    assert!(matches!(
        sess.seed_protected_ffn_direction(0, &[0.0_f64; 31]),
        Err(Error::InvalidArgument(ref s)) if s.contains("length")
    ));
    assert!(matches!(
        sess.project_candidate(0, TensorTarget::SharedDown, &[0.0_f64; 33]),
        Err(Error::InvalidArgument(ref s)) if s.contains("length")
    ));
    sess.commit_direction(1, TensorTarget::SharedDown, &[1.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        sess.project_candidate(1, TensorTarget::SharedDown, &[0.0, 1.0, 0.0, 0.0]),
        Err(Error::InvalidArgument(ref s)) if s.contains("length")
    ));
    assert!(matches!(
        sess.seed_protected_ffn_direction(1, &[0.0, 1.0, 0.0, 0.0]),
        Err(Error::InvalidArgument(ref s)) if s.contains("length")
    ));

    // 2. `read_matrix_f32_slice` rejects non-row-major (transposed) weight views on read-only locators.
    {
        let FeedForward::Dense(mlp) = &mut dm.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mut mlp.down else { panic!() };
        *w = Array::from_slice(&vec![0.1_f32; 48 * 32], &[48, 32], Device::Gpu).unwrap().t();
    }
    assert!(matches!(
        locate_down_proj_columns(&dm, 0, ColumnTarget::DenseMlp, &[1.0_f64; 32], None, None, 4),
        Err(Error::Unsupported(ref s)) if s.contains("row-major")
    ));

    // 3. `locate_moe_expert_columns`: absent `down_exps_scale` (`None` -> `s_e = 1.0`), wrong-length
    // `down_exps_scale` (`Error::InvalidArgument`), and malformed `MlpActivationTap` (`idx` dtype/len).
    let tmp = TmpPath::dir("wsp-edit", "defensive-g4-moe");
    let path = tmp.join("g4_noscale.gguf");
    write_gemma4_gguf(&path, &g4_spec_1l(false, 4, 4, None, None, None));
    let mut g4 = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let d8 = [1.0_f64; 8];
    let good_tap = make_g4_tap(1, 2, 4, &[0, 1], &[0.7, 0.3], &[1.0_f32; 8]);
    let zero_tap = make_g4_tap(1, 2, 4, &[0, 1], &[0.7, 0.3], &[-1.0_f32; 8]);
    assert!(locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d8, &good_tap, &zero_tap, 4).is_ok());

    let bad_dtype_tap = MlpActivationTap {
        layer: 0,
        kind: MlpActivationKind::Gemma4Parallel {
            dense_act: Array::from_slice(&[0.0_f32; 16], &[1, 16], Device::Cpu).unwrap(),
            idx: Array::from_slice(&[0.0_f32, 1.0], &[1, 2], Device::Cpu).unwrap(),
            weights: Array::from_slice(&[0.7, 0.3], &[1, 2], Device::Cpu).unwrap(),
            expert_act: Array::from_slice(&[1.0_f32; 8], &[1, 2, 4], Device::Cpu).unwrap(),
        },
    };
    assert!(matches!(
        locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d8, &bad_dtype_tap, &zero_tap, 4),
        Err(Error::InvalidArgument(ref s)) if s.contains("U32")
    ));
    let short_idx_tap = MlpActivationTap {
        layer: 0,
        kind: MlpActivationKind::Gemma4Parallel {
            dense_act: Array::from_slice(&[0.0_f32; 16], &[1, 16], Device::Cpu).unwrap(),
            idx: Array::from_indices(&[0u32], &[1, 1], Device::Cpu).unwrap(),
            weights: Array::from_slice(&[0.7, 0.3], &[1, 2], Device::Cpu).unwrap(),
            expert_act: Array::from_slice(&[1.0_f32; 8], &[1, 2, 4], Device::Cpu).unwrap(),
        },
    };
    assert!(matches!(
        locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d8, &short_idx_tap, &zero_tap, 4),
        Err(Error::InvalidArgument(ref s)) if s.contains("tokens * top_k")
    ));

    g4.gemma4.as_mut().unwrap().layers[0].moe.as_mut().unwrap().down_exps_scale =
        Some(Array::from_slice(&[1.0_f32, 1.0, 1.0], &[3], Device::Gpu).unwrap());
    assert!(matches!(
        locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d8, &good_tap, &zero_tap, 4),
        Err(Error::InvalidArgument(ref s)) if s.contains("down_exps_scale len")
    ));
}
