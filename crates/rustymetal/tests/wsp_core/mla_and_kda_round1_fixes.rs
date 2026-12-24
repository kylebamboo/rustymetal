#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Round 1 Gate #2 FP/Safety/Surface regressions for `wsp-mla-and-kda-spine`:
//! - §10 tiny finite-difference directional-slope proofs on admitted non-mHC paths
//!   (`DeepSeek2` `SharedExpert` + `AttnOut`, `KimiLinear` `SharedExpert` + `AttnOut` + KDA `LinearAttnOut`).
//! - Two-query non-finite future-key regression for `exact_mla_attention_weights` (`try_where`
//!   causal mask vs `reference::mla` visible-prefix semantics) on both `DeepSeek2` and `KimiLinear`.

use crate::TELEMETRY_LOCK;
use crate::mla_and_kda_fixtures::{
    build_deepseek2_gguf, build_deepseek2_gguf_with_poison, build_kimi_linear_gguf,
    build_kimi_linear_gguf_with_poison,
};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::Gguf;
use rustymetal::glm5::model::Glm5Mixer;
use rustymetal::nn::{FeedForward, Linear};
use rustymetal::wsp::{
    ColumnTarget, EditOp, TensorTarget, WeightEditSession, dot_f64,
    locate_attention_heads_differential, locate_down_proj_columns, mean_attention_o_input_t0,
    mean_shared_expert_act_t0, normalize_f64,
};
use rustymetal::{Array, Device};

fn contrast_dir_f64(z: &Array, neg: &[usize], pos: &[usize], d: usize) -> Vec<f64> {
    let vals = z.to_vec().unwrap();
    let mean = |idxs: &[usize]| -> Vec<f64> {
        let mut acc = vec![0.0_f64; d];
        for &r in idxs {
            for c in 0..d {
                acc[c] += f64::from(vals[r * d + c]);
            }
        }
        let inv = 1.0 / (idxs.len() as f64);
        for x in &mut acc {
            *x *= inv;
        }
        acc
    };
    let (mn, mp) = (mean(neg), mean(pos));
    mn.iter().zip(&mp).map(|(a, b)| a - b).collect()
}

fn zero_linear(l: &mut Linear) {
    let Linear::Dense { w, .. } = l else { unreachable!() };
    *w = Array::from_slice(&vec![0.0_f32; w.size()], w.shape(), w.device()).unwrap();
}

fn zero_ffn(f: &mut FeedForward) {
    match f {
        FeedForward::Dense(m) => zero_linear(&mut m.down),
        FeedForward::Moe(m) => {
            if let rustymetal::moe::Experts::Dense { w } = &mut m.down {
                *w = Array::from_slice(&vec![0.0_f32; w.size()], w.shape(), w.device()).unwrap();
            }
            if let Some(sh) = &mut m.shared {
                zero_linear(&mut sh.mlp.down);
            }
        }
    }
}

#[test]
fn admitted_deepseek2_and_kimi_linear_directional_fd_slopes_and_mgs() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-mla-fd", "work");
    let ds_path = work.join("ds2.gguf");
    let kimi_path = work.join("kimi.gguf");
    std::fs::write(&ds_path, build_deepseek2_gguf(0xFD01)).unwrap();
    std::fs::write(&kimi_path, build_kimi_linear_gguf(0xFD02)).unwrap();

    let toks = [3u32, 11, 5, 19, 7, 23, 13, 2];
    let (neg, pos, d, eps) = ([1usize, 2, 3], [5usize, 6, 7], 32usize, 1e-3_f32);

    // 1. DeepSeek2: SharedExpert FD slope (layer 1 = final layer) + MGS + AddRank1, then MLA AttnOut FD slope.
    let mut ds = Gguf::open(&ds_path, Device::Gpu).unwrap().load_model().unwrap();
    let z_base = ds.hidden_states(&toks).unwrap();
    let d_sh = normalize_f64(&contrast_dir_f64(&z_base, &neg, &pos, d)).unwrap();
    let sh_neg = mean_shared_expert_act_t0(&ds.mlp_activations_at(&toks, &[1], Some(&neg), 1).unwrap()[0]).unwrap();
    let sh_pos = mean_shared_expert_act_t0(&ds.mlp_activations_at(&toks, &[1], Some(&pos), 1).unwrap()[0]).unwrap();
    let top_sh = locate_down_proj_columns(&ds, 1, ColumnTarget::SharedExpert, &d_sh, Some(&sh_neg), Some(&sh_pos), 4).unwrap()[0];
    let mut sess = WeightEditSession::new(&ds).unwrap();
    let base_diff = dot_f64(&d_sh, &contrast_dir_f64(&z_base, &neg, &pos, d));
    sess.snapshot();
    sess.apply(&mut ds, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![top_sh.col], scale: 1.0 + eps }).unwrap();
    let fd_sh = (dot_f64(&d_sh, &contrast_dir_f64(&ds.hidden_states(&toks).unwrap(), &neg, &pos, d)) - base_diff) / f64::from(eps);
    assert!((fd_sh - top_sh.score).abs() / top_sh.score.abs() < 1e-3, "ds2 shared FD {fd_sh} vs {}", top_sh.score);
    sess.seed_protected_ffn_direction(1, &d_sh).unwrap();
    let orth_raw: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { -0.25 }).collect();
    let cand = sess.project_candidate(1, TensorTarget::SharedDown, &orth_raw).unwrap();
    assert!(dot_f64(&cand, &d_sh).abs() < 1e-12);
    let _ = sess.commit_direction(1, TensorTarget::SharedDown, &orth_raw).unwrap();
    sess.apply(&mut ds, &EditOp::AddRank1 { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![0], u_f32: vec![0.1; d], v_f32: vec![1.0], alpha: 0.5 }).unwrap();
    assert!(sess.rollback(&mut ds).unwrap());

    zero_ffn(&mut ds.deepseek2.as_mut().unwrap().layers[1].mlp);
    let z_o = ds.hidden_states(&toks).unwrap();
    let d_o = normalize_f64(&contrast_dir_f64(&z_o, &neg, &pos, d)).unwrap();
    let o_neg = ds.attention_o_inputs_at(&toks, &[1], Some(&neg), 1).unwrap()[0].clone().unwrap();
    let o_pos = ds.attention_o_inputs_at(&toks, &[1], Some(&pos), 1).unwrap()[0].clone().unwrap();
    let top_h = locate_attention_heads_differential(&ds, 1, &d_o, &o_neg, &o_pos, 4).unwrap()[0];
    let mut sess_o = WeightEditSession::new(&ds).unwrap();
    let base_o = dot_f64(&d_o, &contrast_dir_f64(&z_o, &neg, &pos, d));
    sess_o.snapshot();
    sess_o.apply(&mut ds, &EditOp::ScaleAttentionHead { layer: 1, head: top_h.head, scale: 1.0 + eps }).unwrap();
    let fd_o = (dot_f64(&d_o, &contrast_dir_f64(&ds.hidden_states(&toks).unwrap(), &neg, &pos, d)) - base_o) / f64::from(eps);
    assert!((fd_o - top_h.score).abs() / top_h.score.abs() < 1e-3, "ds2 o_proj FD {fd_o} vs {}", top_h.score);
    assert!(sess_o.rollback(&mut ds).unwrap());

    // 2. Non-mHC Kimi-Linear: SharedExpert + NoPE MLA AttnOut + KDA LinearAttnOut FD slopes.
    let mut km = Gguf::open(&kimi_path, Device::Gpu).unwrap().load_model().unwrap();
    let zk = km.hidden_states(&toks).unwrap();
    let dk_sh = normalize_f64(&contrast_dir_f64(&zk, &neg, &pos, d)).unwrap();
    let ksh_neg = mean_shared_expert_act_t0(&km.mlp_activations_at(&toks, &[1], Some(&neg), 1).unwrap()[0]).unwrap();
    let ksh_pos = mean_shared_expert_act_t0(&km.mlp_activations_at(&toks, &[1], Some(&pos), 1).unwrap()[0]).unwrap();
    let ktop_sh = locate_down_proj_columns(&km, 1, ColumnTarget::SharedExpert, &dk_sh, Some(&ksh_neg), Some(&ksh_pos), 4).unwrap()[0];
    let mut sk = WeightEditSession::new(&km).unwrap();
    let kbase_sh = dot_f64(&dk_sh, &contrast_dir_f64(&zk, &neg, &pos, d));
    sk.snapshot();
    sk.apply(&mut km, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![ktop_sh.col], scale: 1.0 + eps }).unwrap();
    let kfd_sh = (dot_f64(&dk_sh, &contrast_dir_f64(&km.hidden_states(&toks).unwrap(), &neg, &pos, d)) - kbase_sh) / f64::from(eps);
    assert!((kfd_sh - ktop_sh.score).abs() / ktop_sh.score.abs() < 1e-3, "kimi shared FD {kfd_sh} vs {}", ktop_sh.score);
    assert!(sk.rollback(&mut km).unwrap());

    zero_ffn(&mut km.glm5.as_mut().unwrap().layers[1].mlp);
    let zk_o = km.hidden_states(&toks).unwrap();
    let dk_o = normalize_f64(&contrast_dir_f64(&zk_o, &neg, &pos, d)).unwrap();
    let ko_neg = km.attention_o_inputs_at(&toks, &[1], Some(&neg), 1).unwrap()[0].clone().unwrap();
    let ko_pos = km.attention_o_inputs_at(&toks, &[1], Some(&pos), 1).unwrap()[0].clone().unwrap();
    let ktop_h = locate_attention_heads_differential(&km, 1, &dk_o, &ko_neg, &ko_pos, 4).unwrap()[0];
    let mut sk_o = WeightEditSession::new(&km).unwrap();
    let kbase_o = dot_f64(&dk_o, &contrast_dir_f64(&zk_o, &neg, &pos, d));
    sk_o.snapshot();
    sk_o.apply(&mut km, &EditOp::ScaleAttentionHead { layer: 1, head: ktop_h.head, scale: 1.0 + eps }).unwrap();
    let kfd_o = (dot_f64(&dk_o, &contrast_dir_f64(&km.hidden_states(&toks).unwrap(), &neg, &pos, d)) - kbase_o) / f64::from(eps);
    assert!((kfd_o - ktop_h.score).abs() / ktop_h.score.abs() < 1e-3, "kimi o_proj FD {kfd_o} vs {}", ktop_h.score);
    assert!(sk_o.rollback(&mut km).unwrap());

    zero_ffn(&mut km.glm5.as_mut().unwrap().layers[0].mlp);
    if let Glm5Mixer::Dsa(d1) = &mut km.glm5.as_mut().unwrap().layers[1].mixer {
        zero_linear(&mut d1.o_proj);
    }
    let zk_kda = km.hidden_states(&toks).unwrap();
    let dk_kda = normalize_f64(&contrast_dir_f64(&zk_kda, &neg, &pos, d)).unwrap();
    let kda_neg = mean_attention_o_input_t0(km.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    let kda_pos = mean_attention_o_input_t0(km.attention_o_inputs_at(&toks, &[0], Some(&pos), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    let ktop_kda = locate_down_proj_columns(&km, 0, ColumnTarget::LinearAttnOut, &dk_kda, Some(&kda_neg), Some(&kda_pos), 4).unwrap()[0];
    let mut sk_kda = WeightEditSession::new(&km).unwrap();
    let kbase_kda = dot_f64(&dk_kda, &contrast_dir_f64(&zk_kda, &neg, &pos, d));
    sk_kda.snapshot();
    sk_kda.apply(&mut km, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![ktop_kda.col], scale: 1.0 + eps }).unwrap();
    let kfd_kda = (dot_f64(&dk_kda, &contrast_dir_f64(&km.hidden_states(&toks).unwrap(), &neg, &pos, d)) - kbase_kda) / f64::from(eps);
    assert!((kfd_kda - ktop_kda.score).abs() / ktop_kda.score.abs() < 1e-3, "kimi kda FD {kfd_kda} vs {}", ktop_kda.score);
    assert!(sk_kda.rollback(&mut km).unwrap());
}

#[test]
fn mla_attention_weights_future_nonfinite_keys_match_visible_prefix_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-mla-mask", "work");

    // Two-query regression across both DeepSeek2 (layer 0) and Kimi-Linear NoPE MLA (layer 1):
    // poison future token `19` (pos 2) with NaN and +Inf in token_embd; query pos 1 must stay
    // 100% finite, 0-ULP GPU == CPU, and bit-identical to the clean 2-token visible prefix
    // (with exact 0.0 at j = 2), matching Exact MLA (`attention_o_inputs_at`).
    type PoisonBuilder = fn(u64, Option<(usize, f32)>) -> Vec<u8>;
    let cases: [(&str, usize, u64, PoisonBuilder); 2] = [
        ("deepseek2", 0, 0xAA01, build_deepseek2_gguf_with_poison),
        ("kimi-linear", 1, 0xAA02, build_kimi_linear_gguf_with_poison),
    ];
    for (label, layer, seed, builder) in cases {
        let clean_path = work.join(format!("{label}_clean.gguf"));
        std::fs::write(&clean_path, builder(seed, None)).unwrap();
        let clean_c = Gguf::open(&clean_path, Device::Cpu).unwrap().load_model().unwrap();
        let clean_w = clean_c.attention_weights_at(&[3, 11], &[layer], &[1], 1).unwrap()[0].clone().unwrap().weights;
        let clean_bits = clean_w.to_bits().unwrap();
        let clean_o = clean_c.attention_o_inputs_at(&[3, 11], &[layer], Some(&[1]), 1).unwrap()[0].clone().unwrap().o_input.to_bits().unwrap();
        let h = clean_w.shape()[0];

        for (tag, bad_val) in [("nan", f32::NAN), ("inf", f32::INFINITY)] {
            let pois_path = work.join(format!("{label}_{tag}.gguf"));
            std::fs::write(&pois_path, builder(seed, Some((19, bad_val)))).unwrap();
            let mg = Gguf::open(&pois_path, Device::Gpu).unwrap().load_model().unwrap();
            let mc = Gguf::open(&pois_path, Device::Cpu).unwrap().load_model().unwrap();

            let tap_g = mg.attention_weights_at(&[3, 11, 19], &[layer], &[1, 2], 1).unwrap()[0].clone().unwrap().weights;
            let tap_c = mc.attention_weights_at(&[3, 11, 19], &[layer], &[1, 2], 1).unwrap()[0].clone().unwrap().weights;
            let r0_g = tap_g.try_slice(1, 0, 1).unwrap().try_contiguous().unwrap().to_bits().unwrap();
            let r0_c = tap_c.try_slice(1, 0, 1).unwrap().try_contiguous().unwrap().to_bits().unwrap();
            assert_eq!(r0_g, r0_c, "{label} ({tag}) early row GPU != CPU");
            for hi in 0..h {
                assert_eq!(r0_c[hi * 3], clean_bits[hi * 2], "{label} ({tag}) h={hi} j=0 mismatch");
                assert_eq!(r0_c[hi * 3 + 1], clean_bits[hi * 2 + 1], "{label} ({tag}) h={hi} j=1 mismatch");
                assert_eq!(r0_c[hi * 3 + 2], 0.0_f32.to_bits(), "{label} ({tag}) h={hi} future j=2 not exact 0.0");
                assert!(f32::from_bits(r0_c[hi * 3]).is_finite() && f32::from_bits(r0_c[hi * 3 + 1]).is_finite());
            }
            let pois_o = mg.attention_o_inputs_at(&[3, 11, 19], &[layer], Some(&[1]), 1).unwrap()[0].clone().unwrap().o_input.to_bits().unwrap();
            assert_eq!(pois_o, clean_o, "{label} ({tag}) Exact MLA o_input at pos 1 contaminated by future key");
        }
    }
}
