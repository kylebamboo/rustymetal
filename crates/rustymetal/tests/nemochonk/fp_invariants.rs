//! Tier-2 (`0-ULP`) FP invariant tests: `fc2_norm` single-rounding (`BF16`/`F16`) vs
//! `reference::linalg::dot_chain`, unrounded `F32` `q_in` on `BF16` DSA `wq_b`, and
//! `GDP-3` interior-pad + `B=2` mixed-row bitwise invariance (`docs/FP_CONTRACT_NEMOCHONK.md`).

use crate::{Rng, TinyNcSpec, build_tiny_nemochonk_gguf, make_gdp_layer};
use rustymetal::bert::LayerNorm;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::moe::Experts;
use rustymetal::nemochonk::{DEFAULT_RELU_CLAMP, NemoChonkDsaIndexer, NemoChonkMixer, NemoChonkMoe};
use rustymetal::nn::{Linear, RmsNorm};
use rustymetal::qwen4::QsaSelection;
use rustymetal::{Array, Device, Dtype, MatmulImpl};

#[test]
fn fc2_norm_single_round_bf16_f16_matches_reference_dot_chain() {
    let (d, l_dim, ff, e, top_k) = (4usize, 4usize, 8usize, 4usize, 2usize);
    let mut rng = Rng::new(0xFC20_B16F);
    let router_w = rng.vec(e * d, 0.4);
    let exp_b = rng.vec(e, 0.1);
    let lat_down_w = rng.vec(l_dim * d, 0.5);
    let up_w = rng.vec(e * ff * l_dim, 0.6);
    let down_w = rng.vec(e * l_dim * ff, 0.6);
    let rn_w = rng.pos_vec(l_dim, 0.85, 0.3);
    let mut eye = vec![0.0f32; d * l_dim];
    for i in 0..d {
        eye[i * l_dim + i] = 1.0;
    }
    let zeros_sh = vec![0.0f32; ff * d];

    for dt in [Dtype::BF16, Dtype::F16] {
        let round = |v: f32| dt.load(dt.store(v));
        for rows in [2usize, 6usize] {
            let cur_raw = rng.vec(rows * d, 0.7);
            let sc_raw = rng.vec(rows * d, 0.7);

            // Reference: exact F32 down partials -> F32 dot_chain combine -> SINGLE round to `dt` -> RMSNorm.
            let mut ref_single_bits: Vec<u32> = Vec::with_capacity(rows * d);
            let mut ref_double_bits: Vec<u32> = Vec::with_capacity(rows * d);
            let sc_r: Vec<f32> = sc_raw.iter().map(|&v| round(v)).collect();
            let ld_r: Vec<f32> = lat_down_w.iter().map(|&v| round(v)).collect();
            let up_r: Vec<f32> = up_w.iter().map(|&v| round(v)).collect();
            let dn_r: Vec<f32> = down_w.iter().map(|&v| round(v)).collect();
            let rw_f32 = &router_w;
            for r in 0..rows {
                let x = &sc_r[r * d..(r + 1) * d];
                let mut scores = [0.0f32; 4];
                let mut sel_scores = [0.0f32; 4];
                for ex in 0..e {
                    let lg = reference::linalg::dot_chain(d, |k| x[k], |k| rw_f32[ex * d + k]);
                    let s = reference::ops::div(1.0, reference::ops::add(1.0, reference::math::exp_f32(-lg)));
                    scores[ex] = s;
                    sel_scores[ex] = reference::ops::add(s, exp_b[ex]);
                }
                let idxs = reference::moe::top_k_row(&sel_scores, top_k);
                let mut ws: Vec<f32> = idxs.iter().map(|&ei| scores[ei as usize]).collect();
                let denom = reference::ops::add(reference::reduce::sum_row_f32(&ws), 1e-20);
                for wv in &mut ws {
                    *wv = round(reference::ops::mul(reference::ops::div(*wv, denom), 3.16));
                }
                let lat: Vec<f32> = (0..l_dim)
                    .map(|j| round(reference::linalg::dot_chain(d, |k| x[k], |k| ld_r[j * d + k])))
                    .collect();
                let mut down_f32 = vec![vec![0.0f32; l_dim]; top_k];
                let mut down_dt = vec![vec![0.0f32; l_dim]; top_k];
                for (slot, &ei) in idxs.iter().enumerate() {
                    let ei = ei as usize;
                    let act: Vec<f32> = (0..ff)
                        .map(|j| {
                            let u = round(reference::linalg::dot_chain(
                                l_dim,
                                |k| lat[k],
                                |k| up_r[(ei * ff + j) * l_dim + k],
                            ));
                            let sc = reference::ops::mul(
                                reference::inkling2::tanh_f32(reference::ops::mul(u, reference::ops::div(1.0, 16.0))),
                                16.0,
                            );
                            let rl = reference::elementwise::binary_f32(reference::elementwise::BinaryOp::Maximum, sc, 0.0);
                            round(reference::ops::mul(rl, rl))
                        })
                        .collect();
                    for j in 0..l_dim {
                        let p = reference::linalg::dot_chain(ff, |k| act[k], |k| dn_r[(ei * l_dim + j) * ff + k]);
                        down_f32[slot][j] = p;
                        down_dt[slot][j] = round(p);
                    }
                }
                let comb_single: Vec<f32> = (0..l_dim)
                    .map(|j| round(reference::linalg::dot_chain(top_k, |s| ws[s], |s| down_f32[s][j])))
                    .collect();
                let comb_double: Vec<f32> = (0..l_dim)
                    .map(|j| round(reference::linalg::dot_chain(top_k, |s| ws[s], |s| down_dt[s][j])))
                    .collect();
                let norm_s = reference::norm::rms_norm_row(&comb_single, &rn_w, 1e-5);
                let norm_d = reference::norm::rms_norm_row(&comb_double, &rn_w, 1e-5);
                for j in 0..d {
                    let ns = round(norm_s[j]);
                    let nd = round(norm_d[j]);
                    ref_single_bits.push(dt.store(reference::ops::add(0.0, ns)));
                    ref_double_bits.push(dt.store(reference::ops::add(0.0, nd)));
                }
            }
            if dt == Dtype::BF16 && rows == 6 {
                assert_ne!(ref_single_bits, ref_double_bits, "test vectors must distinguish single vs double rounding");
            }

            for dev in [Device::Cpu, Device::Gpu] {
                let mk_dt = |v: &[f32], sh: &[usize]| Array::from_slice(v, sh, dev).unwrap().try_astype(dt).unwrap();
                let moe = NemoChonkMoe {
                    router: Linear::Dense { w: Array::from_slice(&router_w, &[e, d], dev).unwrap(), bias: None },
                    exp_probs_b: Array::from_slice(&exp_b, &[e], dev).unwrap(),
                    latent_down: Linear::Dense { w: mk_dt(&lat_down_w, &[l_dim, d]), bias: None },
                    latent_up: Linear::Dense { w: mk_dt(&eye, &[d, l_dim]), bias: None },
                    routed_norm: RmsNorm::new(Array::from_slice(&rn_w, &[l_dim], dev).unwrap(), 1e-5),
                    up: Experts::Dense { w: mk_dt(&up_w, &[e, ff, l_dim]) },
                    down: Experts::Dense { w: mk_dt(&down_w, &[e, l_dim, ff]) },
                    shared_up: Linear::Dense { w: mk_dt(&zeros_sh, &[ff, d]), bias: None },
                    shared_down: Linear::Dense { w: mk_dt(&zeros_sh, &[d, ff]), bias: None },
                    top_k,
                    norm_topk_prob: true,
                    scale: 3.16,
                    relu_clamp: DEFAULT_RELU_CLAMP,
                };
                let cur = mk_dt(&cur_raw, &[rows, d]);
                let sc = mk_dt(&sc_raw, &[rows, d]);
                let got = moe.forward(&cur, &sc, MatmulImpl::Exact).unwrap().to_bits().unwrap();
                assert_eq!(got, ref_single_bits, "fc2_norm single-round mismatch for {dt:?} rows={rows} on {dev:?}");
            }
        }
    }
}

#[test]
fn dsa_indexer_bf16_wq_b_keeps_q_in_unrounded_f32() {
    let (d, h_idx, d_idx, top_k) = (4usize, 2usize, 4usize, 2usize);
    let x_vals: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0,
        1.001, 2.002, 3.003, 4.004,
        0.5, -1.5, 2.5, -0.5,
        -2.0, 0.25, 1.75, 0.0,
    ];
    let wq_raw: Vec<f32> = (0..h_idx * d_idx * d)
        .map(|i| (((i * 7 + 1) % 13) as f32 - 6.0) * 0.125)
        .collect();
    let wk_raw: Vec<f32> = (0..d_idx * d).map(|i| (((i * 5 + 3) % 11) as f32 - 5.0) * 0.125).collect();
    let wp_raw: Vec<f32> = (0..h_idx * d).map(|i| (((i * 3 + 2) % 9) as f32 - 4.0) * 0.125).collect();
    let q_ln_w = vec![1.003_906_3f32, 0.996_093_75, 1.001_953_1, 0.998_046_9];
    let q_ln_b = vec![0.001_23f32, -0.002_34, 0.003_45, -0.004_56];

    let mut cpu_bf16 = Vec::new();
    let mut gpu_bf16 = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let mk_idx = |wq_dt: Dtype| -> NemoChonkDsaIndexer {
            NemoChonkDsaIndexer {
                q_input_norm: LayerNorm {
                    weight: Array::from_slice(&q_ln_w, &[d], dev).unwrap(),
                    bias: Array::from_slice(&q_ln_b, &[d], dev).unwrap(),
                    eps: 1e-6,
                },
                k_norm: LayerNorm {
                    weight: Array::from_slice(&vec![1.0f32; d_idx], &[d_idx], dev).unwrap(),
                    bias: Array::from_slice(&vec![0.0f32; d_idx], &[d_idx], dev).unwrap(),
                    eps: 1e-6,
                },
                wq_b: Linear::Dense {
                    w: Array::from_slice(&wq_raw, &[h_idx * d_idx, d], dev).unwrap().try_astype(wq_dt).unwrap(),
                    bias: None,
                },
                wk: Linear::Dense { w: Array::from_slice(&wk_raw, &[d_idx, d], dev).unwrap(), bias: None },
                weights_proj: Linear::Dense { w: Array::from_slice(&wp_raw, &[h_idx, d], dev).unwrap(), bias: None },
                num_heads: h_idx,
                head_dim: d_idx,
                top_k,
            }
        };
        let x = Array::from_slice(&x_vals, &[1, 4, d], dev).unwrap();
        let idx_bf16 = mk_idx(Dtype::BF16);
        let idx_f32_w = NemoChonkDsaIndexer {
            wq_b: Linear::Dense {
                w: Array::from_slice(&wq_raw, &[h_idx * d_idx, d], dev)
                    .unwrap()
                    .try_astype(Dtype::BF16)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap(),
                bias: None,
            },
            ..mk_idx(Dtype::F32)
        };
        let (sel_bf16, _) = idx_bf16.select_keys(&x, None, None, 0, MatmulImpl::Exact).unwrap();
        let (sel_f32, _) = idx_f32_w.select_keys(&x, None, None, 0, MatmulImpl::Exact).unwrap();
        let b_idx = match sel_bf16 {
            QsaSelection::Gathered { key_idx, .. } => key_idx.to_bits().unwrap(),
            QsaSelection::AllCausal => panic!("expected Gathered"),
        };
        let f_idx = match sel_f32 {
            QsaSelection::Gathered { key_idx, .. } => key_idx.to_bits().unwrap(),
            QsaSelection::AllCausal => panic!("expected Gathered"),
        };
        assert_eq!(b_idx, f_idx, "BF16 wq_b must match widened-F32 wq_b with unrounded F32 q_in on {dev:?}");
        if dev == Device::Cpu {
            cpu_bf16 = b_idx;
        } else {
            gpu_bf16 = b_idx;
        }
    }
    assert_eq!(gpu_bf16, cpu_bf16, "BF16 wq_b GPU vs CPU must be 0-ULP");

    // Also confirm GGUF loader widens BF16 `indexer.attn_q_b.weight` to F32 at load.
    let spec = TinyNcSpec { weight_ty: GgmlType::BF16, ..TinyNcSpec::default() };
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-bf16-idx", "gguf");
    std::fs::write(&tmp, &bytes).unwrap();
    let m = Gguf::open(&tmp, Device::Cpu).unwrap().load_model().unwrap();
    let nc = m.nemochonk.as_ref().unwrap();
    let mqa = match &nc.layers[2].mixer {
        NemoChonkMixer::Mqa(m) => m,
        _ => panic!("expected MQA block 2"),
    };
    match &mqa.indexer.wq_b {
        Linear::Dense { w, .. } => assert_eq!(w.dtype(), Dtype::F32, "loader must widen BF16 indexer.attn_q_b.weight to F32"),
        _ => panic!("expected dense wq_b"),
    }
}

#[test]
fn gdp3_interior_pad_and_b2_mixed_row_0ulp_gpu_cpu() {
    let mut rng = Rng::new(0x1234_5678);
    let d = 16usize;
    let r0_real = rng.vec(3 * d, 0.45);
    let r1_real = rng.vec(3 * d, 0.45);
    let poison_nan = [f32::NAN; 16];
    let poison_inf = [
        f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::NAN, 1e30, -1e30, 0.0, -0.0,
        f32::NAN, 1.0, -1.0, 2.0, -2.0, f32::INFINITY, f32::NEG_INFINITY, -0.0,
    ];

    // 1. Interior pad (B=1, T=5): [real0, pad(NaN), real1, pad(inf), real2], mask=[0,1,0,1,0].
    let mut interior = Vec::with_capacity(5 * d);
    interior.extend_from_slice(&r0_real[0..d]);
    interior.extend_from_slice(&poison_nan);
    interior.extend_from_slice(&r0_real[d..2 * d]);
    interior.extend_from_slice(&poison_inf);
    interior.extend_from_slice(&r0_real[2 * d..3 * d]);

    // 2. B=2 mixed-row (T=4):
    //    row 0 = [r0_0, pad(NaN), r0_1, pad(inf)] (mask [0,1,0,1])
    //    row 1 = [r1_0, r1_1, r1_2, pad(NaN)]     (mask [0,0,0,1])
    let mut b2 = Vec::with_capacity(8 * d);
    b2.extend_from_slice(&r0_real[0..d]);
    b2.extend_from_slice(&poison_nan);
    b2.extend_from_slice(&r0_real[d..2 * d]);
    b2.extend_from_slice(&poison_inf);
    b2.extend_from_slice(&r1_real[0..3 * d]);
    b2.extend_from_slice(&poison_nan);

    let conv_dim = make_gdp_layer(Device::Cpu).cfg.conv_dim();
    let mut s0_b1 = rng.vec(2 * 4 * 8, 0.25);
    s0_b1[0] = -0.0;
    let conv0_b1 = rng.vec(3 * conv_dim, 0.2);

    let mut gpu_int = Vec::new();
    let mut cpu_int = Vec::new();
    let mut gpu_b2 = Vec::new();
    let mut cpu_b2 = Vec::new();

    for dev in [Device::Cpu, Device::Gpu] {
        let gdp = make_gdp_layer(dev);
        let init1 = rustymetal::linear::LinearState {
            conv: Array::from_slice(&conv0_b1, &[1, 3, conv_dim], dev).unwrap(),
            s: Array::from_slice(&s0_b1, &[1, 2, 4, 8], dev).unwrap(),
        };
        let (y_ref, st_ref, _) = gdp
            .forward(&Array::from_slice(&r0_real, &[1, 3, d], dev).unwrap(), Some(&init1), None, MatmulImpl::Exact, false)
            .unwrap();
        let mask_int = Array::from_indices(&[0u32, 1, 0, 1, 0], &[1, 5], dev).unwrap();
        let (y_int, st_int, _) = gdp
            .forward(&Array::from_slice(&interior, &[1, 5, d], dev).unwrap(), Some(&init1), Some(&mask_int), MatmulImpl::Exact, false)
            .unwrap();
        for (dst_t, src_t) in [(0, 0), (2, 1), (4, 2)] {
            assert_eq!(
                y_int.try_slice(1, dst_t, dst_t + 1).unwrap().to_bits().unwrap(),
                y_ref.try_slice(1, src_t, src_t + 1).unwrap().to_bits().unwrap(),
                "interior pad real token {dst_t} mismatch on {dev:?}"
            );
        }
        for pad_t in [1, 3] {
            let pb = y_int.try_slice(1, pad_t, pad_t + 1).unwrap().to_bits().unwrap();
            assert!(pb.iter().all(|&b| b == 0.0f32.to_bits()), "interior pad token {pad_t} not +0.0 on {dev:?}");
        }
        assert_eq!(st_int.s.to_bits().unwrap(), st_ref.s.to_bits().unwrap(), "interior pad S mismatch on {dev:?}");
        assert_eq!(st_int.conv.to_bits().unwrap(), st_ref.conv.to_bits().unwrap(), "interior pad conv mismatch on {dev:?}");

        let (y_r0, st_r0, _) = gdp
            .forward(&Array::from_slice(&r0_real[..2 * d], &[1, 2, d], dev).unwrap(), None, None, MatmulImpl::Exact, false)
            .unwrap();
        let (y_r1, st_r1, _) = gdp
            .forward(&Array::from_slice(&r1_real, &[1, 3, d], dev).unwrap(), None, None, MatmulImpl::Exact, false)
            .unwrap();
        let mask_b2 = Array::from_indices(&[0u32, 1, 0, 1, 0, 0, 0, 1], &[2, 4], dev).unwrap();
        let (y_b2, st_b2, _) = gdp
            .forward(&Array::from_slice(&b2, &[2, 4, d], dev).unwrap(), None, Some(&mask_b2), MatmulImpl::Exact, false)
            .unwrap();

        assert_eq!(y_b2.try_slice(0, 0, 1).unwrap().try_slice(1, 0, 1).unwrap().to_bits().unwrap(), y_r0.try_slice(1, 0, 1).unwrap().to_bits().unwrap());
        assert_eq!(y_b2.try_slice(0, 0, 1).unwrap().try_slice(1, 2, 3).unwrap().to_bits().unwrap(), y_r0.try_slice(1, 1, 2).unwrap().to_bits().unwrap());
        assert_eq!(y_b2.try_slice(0, 1, 2).unwrap().try_slice(1, 0, 3).unwrap().to_bits().unwrap(), y_r1.to_bits().unwrap());
        assert_eq!(st_b2.s.try_slice(0, 0, 1).unwrap().to_bits().unwrap(), st_r0.s.to_bits().unwrap());
        assert_eq!(st_b2.s.try_slice(0, 1, 2).unwrap().to_bits().unwrap(), st_r1.s.to_bits().unwrap());
        assert_eq!(st_b2.conv.try_slice(0, 0, 1).unwrap().to_bits().unwrap(), st_r0.conv.to_bits().unwrap());
        assert_eq!(st_b2.conv.try_slice(0, 1, 2).unwrap().to_bits().unwrap(), st_r1.conv.to_bits().unwrap());

        if dev == Device::Gpu {
            gpu_int = y_int.to_bits().unwrap();
            gpu_b2 = y_b2.to_bits().unwrap();
        } else {
            cpu_int = y_int.to_bits().unwrap();
            cpu_b2 = y_b2.to_bits().unwrap();
        }
    }
    assert_eq!(gpu_int, cpu_int, "interior pad GPU vs CPU must be 0-ULP");
    assert_eq!(gpu_b2, cpu_b2, "B=2 mixed-row pad GPU vs CPU must be 0-ULP");
}
