#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression suite for `wsp-chain-rule-fixes` (L1–L11):
//! finite-difference directional-slope invariants in `ExecMode::Exact`, pullback-space MGS,
//! Exact pre-`o_proj` `o_gated` tap, gated `SharedExpert`, Gemma 4 `layer_output_scale`,
//! and fail-closed guards & rounding (`docs/FP_CONTRACT_WSP.md`, `docs/FP_CONTRACT_ABLITERATE.md`).

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
#[path = "../support/wsp_chain_synth.rs"]
mod synth;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::abliterate::{NORM_PRESERVE_MAX_RATIO as ABL_MAX_RATIO, ProjectionMode, project_weight_left};
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::gguf::Gguf;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::report::collect_patched_tensors;
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, NORM_PRESERVE_MAX_RATIO, TensorTarget, WeightEditSession,
    check_wsp_supported, dot_f64, locate_attention_heads_differential, locate_down_proj_columns,
    locate_moe_expert_columns, mean_shared_expert_act_t0, norm_f64, normalize_f64,
};
use rustymetal::{Array, Device, Error, ExecMode, safetensors};
use synth::{
    D, G4Spec, H, HD, V, contrast_dir_f64, mean_rows_f64, synth_vals, write_dense_model,
    write_gemma4_gguf, write_qwen2_moe, zero_dense_mlp_down,
};
use tmp_path::TmpPath;

#[test]
fn standard_dense_l1_hidden_states_and_directional_slope() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-cr", "dense");
    write_dense_model(&dir, Dtype::F32, 101);
    let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    model.exec_mode = ExecMode::Exact;
    let toks = [3u32, 11, 27, 4, 19, 8, 52, 15, 6, 22];
    let neg = [2usize, 3, 4];
    let pos = [6usize, 7, 8];

    // L1: Perturb layer 1's MLP down_proj heavily on column 0 along e_0:
    // `hidden_states_at(&[1])` must capture layer 1's MLP write whereas `pre_mlp_states_at(&[1])`
    // is invariant to layer 1's MLP weights.
    let pre_before = model.pre_mlp_states_at(&toks, &[1]).unwrap()[0].to_bits().unwrap();
    let hid_before = model.hidden_states_at(&toks, &[1]).unwrap()[0].to_bits().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.snapshot();
    sess.apply(&mut model, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1, 2], scale: 3.0 }).unwrap();
    let pre_after = model.pre_mlp_states_at(&toks, &[1]).unwrap()[0].to_bits().unwrap();
    let hid_after = model.hidden_states_at(&toks, &[1]).unwrap()[0].to_bits().unwrap();
    assert_eq!(pre_before, pre_after, "L1: pre_mlp_states_at(L) cannot observe layer L MLP writes");
    assert_ne!(hid_before, hid_after, "L1: hidden_states_at(L) captures layer L MLP writes");
    sess.rollback(&mut model).unwrap();

    // FD directional-slope invariant for `mlp.down_proj` at layer 1.
    let z_base = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let d_unit = normalize_f64(&contrast_dir_f64(&z_base, &neg, &pos, D)).unwrap();
    let neg_tap = model.mlp_activations_at(&toks, &[1], Some(&neg), 1).unwrap().pop().unwrap();
    let pos_tap = model.mlp_activations_at(&toks, &[1], Some(&pos), 1).unwrap().pop().unwrap();
    let MlpActivationKind::Dense { act: a_neg } = &neg_tap.kind else { panic!() };
    let MlpActivationKind::Dense { act: a_pos } = &pos_tap.kind else { panic!() };
    let f_dim = a_neg.shape()[1];
    let mean_neg = mean_rows_f64(a_neg, &(0..neg.len()).collect::<Vec<_>>(), f_dim);
    let mean_pos = mean_rows_f64(a_pos, &(0..pos.len()).collect::<Vec<_>>(), f_dim);
    let top = locate_down_proj_columns(&model, 1, ColumnTarget::DenseMlp, &d_unit, Some(&mean_neg), Some(&mean_pos), 4).unwrap()[0];

    let eps = 1e-3_f32;
    let base_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_base, &neg, &pos, D));
    sess.snapshot();
    sess.apply(&mut model, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![top.col], scale: 1.0 + eps }).unwrap();
    let z_pert = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let pert_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_pert, &neg, &pos, D));
    let fd_slope = (pert_diff - base_diff) / f64::from(eps);
    let rel_err = (fd_slope - top.score).abs() / top.score.abs();
    assert!(rel_err < 1e-3, "dense mlp FD slope {fd_slope} vs analytic {} (rel_err={rel_err:.3e})", top.score);
    sess.rollback(&mut model).unwrap();

    // FD directional-slope invariant for `o_proj` (zero layer-1 MLP down so `z = x_mid = x + W_o o`).
    zero_dense_mlp_down(&mut model, 1);
    let z_base_o = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let d_o = normalize_f64(&contrast_dir_f64(&z_base_o, &neg, &pos, D)).unwrap();
    let o_neg = model.attention_o_inputs_at(&toks, &[1], Some(&neg), 1).unwrap().pop().unwrap().unwrap();
    let o_pos = model.attention_o_inputs_at(&toks, &[1], Some(&pos), 1).unwrap().pop().unwrap().unwrap();
    let top_h = locate_attention_heads_differential(&model, 1, &d_o, &o_neg, &o_pos, 4).unwrap()[0];
    let mut sess_o = WeightEditSession::new(&model).unwrap();
    let base_o_diff = dot_f64(&d_o, &contrast_dir_f64(&z_base_o, &neg, &pos, D));
    sess_o.snapshot();
    sess_o.apply(&mut model, &EditOp::ScaleAttentionHead { layer: 1, head: top_h.head, scale: 1.0 + eps }).unwrap();
    let z_pert_o = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let pert_o_diff = dot_f64(&d_o, &contrast_dir_f64(&z_pert_o, &neg, &pos, D));
    let fd_o = (pert_o_diff - base_o_diff) / f64::from(eps);
    let rel_o = (fd_o - top_h.score).abs() / top_h.score.abs();
    assert!(rel_o < 1e-3, "dense o_proj FD slope {fd_o} vs analytic {} (rel_err={rel_o:.3e})", top_h.score);
    sess_o.rollback(&mut model).unwrap();
}

#[test]
fn standard_moe_directional_slope_and_l9_sigmoid_pre_input_refusal() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-cr", "moe");
    write_qwen2_moe(&dir, Dtype::F32, 202, None);
    let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    model.exec_mode = ExecMode::Exact;
    let toks = [2u32, 9, 17, 25, 31, 44, 53, 12, 7, 18];
    let neg = [1usize, 2, 3];
    let pos = [6usize, 7, 8];

    let z_base = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let d_unit = normalize_f64(&contrast_dir_f64(&z_base, &neg, &pos, D)).unwrap();
    let neg_tap = model.mlp_activations_at(&toks, &[1], Some(&neg), 1).unwrap().pop().unwrap();
    let pos_tap = model.mlp_activations_at(&toks, &[1], Some(&pos), 1).unwrap().pop().unwrap();
    let top = locate_moe_expert_columns(&model, 1, ExpertTarget::MoeDown, &d_unit, &neg_tap, &pos_tap, 4).unwrap()[0];
    let exp = top.expert.unwrap();

    let eps = 1e-3_f32;
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.set_allow_routed_experts(true);
    let base_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_base, &neg, &pos, D));
    sess.snapshot();
    sess.apply(&mut model, &EditOp::ScaleExpertColumns { layer: 1, target: ExpertTarget::MoeDown, expert: exp, cols: vec![top.col], scale: 1.0 + eps }).unwrap();
    let z_pert = model.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let pert_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_pert, &neg, &pos, D));
    let fd_slope = (pert_diff - base_diff) / f64::from(eps);
    let rel_err = (fd_slope - top.score).abs() / top.score.abs();
    assert!(rel_err < 1e-3, "MoE FD slope {fd_slope} vs analytic {} (rel_err={rel_err:.3e})", top.score);
    sess.rollback(&mut model).unwrap();

    // L9: `SparseMoe.sigmoid_pre_input == true` must be refused fail-closed with pinned string.
    if let FeedForward::Moe(m) = &mut model.layers[0].mlp {
        m.sigmoid_pre_input = true;
    }
    let err = check_wsp_supported(&model).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref msg) if msg == "WSP weight editing is not supported on SparseMoe models with sigmoid_pre_input"),
        "expected L9 refusal, got {err:?}"
    );
    assert!(matches!(WeightEditSession::new(&model), Err(Error::Unsupported(_))));
}

#[test]
fn gated_shared_expert_l5_attribution_and_slope_match() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-cr", "sh-gate");
    // Strong shared-expert gate weight so `σ(w_gate^T h_t)` varies sharply across tokens.
    let gate_w: Vec<f32> = (0..D).map(|i| if i % 2 == 0 { 2.5 } else { -2.5 }).collect();
    write_qwen2_moe(&dir, Dtype::F32, 303, Some(&gate_w));
    let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    mg.exec_mode = ExecMode::Exact;
    let toks = [1u32, 5, 13, 21, 33, 41, 49, 57, 3, 19];

    // Pick tokens with highest vs lowest `shared_gate` as `neg` vs `pos`.
    let full_g = mg.mlp_activations_at(&toks, &[1], None, 1).unwrap().pop().unwrap();
    let full_c = mc.mlp_activations_at(&toks, &[1], None, 1).unwrap().pop().unwrap();
    let MlpActivationKind::Moe { shared_gate: Some(sg_g), .. } = &full_g.kind else { panic!("missing shared_gate") };
    let MlpActivationKind::Moe { shared_gate: Some(sg_c), .. } = &full_c.kind else { panic!("missing shared_gate") };
    assert_eq!(sg_g.to_bits().unwrap(), sg_c.to_bits().unwrap(), "L5 shared_gate GPU != CPU 0-ULP");

    let g_vals = sg_g.to_vec().unwrap();
    let mut order: Vec<usize> = (0..toks.len()).collect();
    order.sort_by(|&a, &b| g_vals[b].total_cmp(&g_vals[a]));
    let mut neg = vec![order[0], order[1]];
    let mut pos = vec![order[toks.len() - 2], order[toks.len() - 1]];
    neg.sort_unstable();
    pos.sort_unstable();
    assert!(g_vals[neg[0]] - g_vals[pos[0]] > 0.3, "expected large gate contrast, got {:?}", g_vals);

    let z_base = mg.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let d_unit = normalize_f64(&contrast_dir_f64(&z_base, &neg, &pos, D)).unwrap();
    let neg_tap = mg.mlp_activations_at(&toks, &[1], Some(&neg), 1).unwrap().pop().unwrap();
    let pos_tap = mg.mlp_activations_at(&toks, &[1], Some(&pos), 1).unwrap().pop().unwrap();

    // L5: Exact gate-weighted T0 mean via `mean_shared_expert_act_t0`.
    let mean_neg_g = mean_shared_expert_act_t0(&neg_tap).unwrap();
    let mean_pos_g = mean_shared_expert_act_t0(&pos_tap).unwrap();
    let top = locate_down_proj_columns(&mg, 1, ColumnTarget::SharedExpert, &d_unit, Some(&mean_neg_g), Some(&mean_pos_g), 4).unwrap()[0];

    let eps = 1e-3_f32;
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut mg).unwrap();
    let mut sess = WeightEditSession::new(&mg).unwrap();
    let base_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_base, &neg, &pos, D));
    sess.snapshot();
    sess.apply(&mut mg, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![top.col], scale: 1.0 + eps }).unwrap();
    let z_pert = mg.hidden_states_at(&toks, &[1]).unwrap().pop().unwrap();
    let pert_diff = dot_f64(&d_unit, &contrast_dir_f64(&z_pert, &neg, &pos, D));
    let fd_slope = (pert_diff - base_diff) / f64::from(eps);
    let rel_err = (fd_slope - top.score).abs() / top.score.abs();
    assert!(rel_err < 1e-3, "L5 gated SharedExpert FD slope {fd_slope} vs analytic {} (rel_err={rel_err:.3e})", top.score);
    sess.rollback(&mut mg).unwrap();

    // Verify ungated raw mean would mis-estimate the slope materially.
    let MlpActivationKind::Moe { shared_act: Some(an), .. } = &neg_tap.kind else { panic!() };
    let MlpActivationKind::Moe { shared_act: Some(ap), .. } = &pos_tap.kind else { panic!() };
    let raw_neg = mean_rows_f64(an, &(0..neg.len()).collect::<Vec<_>>(), an.shape()[1]);
    let raw_pos = mean_rows_f64(ap, &(0..pos.len()).collect::<Vec<_>>(), ap.shape()[1]);
    let raw_scores = locate_down_proj_columns(&mg, 1, ColumnTarget::SharedExpert, &d_unit, Some(&raw_neg), Some(&raw_pos), 24).unwrap();
    let raw_for_col = raw_scores.iter().find(|s| s.col == top.col).map_or(0.0, |s| s.score);
    let raw_rel = (fd_slope - raw_for_col).abs() / fd_slope.abs();
    assert!(raw_rel > 0.05, "expected ungated raw score to diverge from true FD slope (raw_rel={raw_rel:.3e})");
}

#[test]
fn attention_output_gate_l6_and_gemma4_swa_key_offset_l3() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Part A (L6): Qwen3.5 full-attention model with `attn_output_gate = true`.
    // Head 0 is gated OFF (`σ(gate_0) ≈ 0`); head 2 is gate-driven (`σ(gate_2)` high on neg, low on pos).
    let dir = TmpPath::dir("wsp-cr", "q35-gate");
    let f = 64usize;
    let cfg = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":2,
        "num_attention_heads":{H},"num_key_value_heads":2,"head_dim":{HD},"intermediate_size":{f},
        "vocab_size":{V},"rms_norm_eps":1e-06,"attn_output_gate":true,
        "layer_types":["full_attention","full_attention"],
        "linear_conv_kernel_dim":4,"linear_key_head_dim":8,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"linear_value_head_dim":8,"tie_word_embeddings":true,
        "rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}"#
    );
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(404);
    let mut arrs = Vec::new();
    // Embed tokens 0..31 with positive dim-0, 32..63 with negative dim-0 so gates separate cleanly.
    let mut emb = vec![0.0_f32; V * D];
    for t in 0..V {
        for c in 0..D {
            emb[t * D + c] = r.uniform(-0.2, 0.2);
        }
        emb[t * D] = if t < 32 { 2.5 } else { -2.5 };
        emb[t * D + 1] = 2.0; // constant bias feature
    }
    arrs.push(("model.embed_tokens.weight".into(), Array::from_slice(&emb, &[V, D], Device::Cpu).unwrap()));
    for i in 0..2 {
        let lp = format!("model.layers.{i}");
        let mut q_w = synth_vals(2 * H * HD * D, 400 + i as u64, 0.15);
        if i == 0 {
            // For head h, rows [2*h*HD .. (2*h+1)*HD] are query, [(2*h+1)*HD .. (2*h+2)*HD] are gate.
            // Head 0 gate: strongly negative via dim 1 (`σ(-20) ≈ 0`).
            for row in HD..2 * HD {
                for c in 0..D { q_w[row * D + c] = 0.0; }
                q_w[row * D + 1] = -10.0;
            }
            // Head 2 gate: strongly driven by dim 0 (`+10` on neg tokens <32, `-10` on pos tokens >=32).
            for row in (5 * HD)..(6 * HD) {
                for c in 0..D { q_w[row * D + c] = 0.0; }
                q_w[row * D] = 8.0;
            }
            // Heads 1 & 3 gate: near zero constant.
            for h_idx in [1usize, 3] {
                for row in ((2 * h_idx + 1) * HD)..((2 * h_idx + 2) * HD) {
                    for c in 0..D { q_w[row * D + c] = 0.0; }
                    q_w[row * D + 1] = -8.0;
                }
            }
        }
        arrs.push((format!("{lp}.self_attn.q_proj.weight"), Array::from_slice(&q_w, &[2 * H * HD, D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.self_attn.k_proj.weight"), Array::from_slice(&synth_vals(2 * HD * D, 410 + i as u64, 0.2), &[2 * HD, D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.self_attn.v_proj.weight"), Array::from_slice(&synth_vals(2 * HD * D, 420 + i as u64, 0.3), &[2 * HD, D], Device::Cpu).unwrap()));
        // Give head 0 huge `o_proj` weights to prove gating suppresses it completely!
        let mut o_w = synth_vals(D * H * HD, 430 + i as u64, 0.25);
        if i == 0 {
            for row in 0..D {
                for col in 0..HD { o_w[row * H * HD + col] *= 20.0; }
            }
        }
        arrs.push((format!("{lp}.self_attn.o_proj.weight"), Array::from_slice(&o_w, &[D, H * HD], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.self_attn.q_norm.weight"), Array::from_slice(&[0.0; HD], &[HD], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.self_attn.k_norm.weight"), Array::from_slice(&[0.0; HD], &[HD], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.input_layernorm.weight"), Array::from_slice(&[0.0; D], &[D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.post_attention_layernorm.weight"), Array::from_slice(&[0.0; D], &[D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.mlp.gate_proj.weight"), Array::from_slice(&synth_vals(f * D, 440 + i as u64, 0.2), &[f, D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.mlp.up_proj.weight"), Array::from_slice(&synth_vals(f * D, 450 + i as u64, 0.2), &[f, D], Device::Cpu).unwrap()));
        arrs.push((format!("{lp}.mlp.down_proj.weight"), Array::from_slice(&vec![0.0_f32; D * f], &[D, f], Device::Cpu).unwrap()));
    }
    arrs.push(("model.norm.weight".into(), Array::from_slice(&[0.0; D], &[D], Device::Cpu).unwrap()));
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();

    let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let mut mf = LlamaModel::load(&dir, Device::Gpu).unwrap();
    mf.exec_mode = ExecMode::Fast;
    let toks = [2u32, 5, 8, 11, 35, 42, 51, 60];
    let neg = [1usize, 2, 3];
    let pos = [4usize, 5, 6];

    // 0-ULP GPU == CPU == Fast on `attention_o_inputs_at`.
    let og = mg.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].clone().unwrap();
    let oc = mc.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].clone().unwrap();
    let of = mf.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].clone().unwrap();
    assert_eq!(og.o_input.to_bits().unwrap(), oc.o_input.to_bits().unwrap(), "L6 o_input GPU != CPU");
    assert_eq!(og.o_input.to_bits().unwrap(), of.o_input.to_bits().unwrap(), "L6 o_input Fast != Exact");

    let op = mg.attention_o_inputs_at(&toks, &[0], Some(&pos), 1).unwrap()[0].clone().unwrap();
    let z0 = mg.hidden_states_at(&toks, &[0]).unwrap().pop().unwrap();
    let d_unit = normalize_f64(&contrast_dir_f64(&z0, &neg, &pos, D)).unwrap();
    let ranked = locate_attention_heads_differential(&mg, 0, &d_unit, &og, &op, H).unwrap();
    assert_eq!(ranked[0].head, 2, "L6 gate-driven head 2 must rank first, got {:?}", ranked);
    let h0_score = ranked.iter().find(|h| h.head == 0).map_or(0.0, |h| h.score);
    assert!(h0_score < 1e-3 * ranked[0].score, "L6 gated-off head 0 must score ~0 (got {h0_score} vs {})", ranked[0].score);

    // FD directional-slope match on head 2.
    let eps = 1e-3_f32;
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut mg).unwrap();
    let mut sess = WeightEditSession::new(&mg).unwrap();
    let base_diff = dot_f64(&d_unit, &contrast_dir_f64(&z0, &neg, &pos, D));
    sess.snapshot();
    sess.apply(&mut mg, &EditOp::ScaleAttentionHead { layer: 0, head: 2, scale: 1.0 + eps }).unwrap();
    let z0_p = mg.hidden_states_at(&toks, &[0]).unwrap().pop().unwrap();
    let fd = (dot_f64(&d_unit, &contrast_dir_f64(&z0_p, &neg, &pos, D)) - base_diff) / f64::from(eps);
    let rel = (fd - ranked[0].score).abs() / ranked[0].score.abs();
    assert!(rel < 1e-3, "L6 gated-attention FD slope {fd} vs analytic {} (rel={rel:.3e})", ranked[0].score);
    sess.rollback(&mut mg).unwrap();

    // Part B (L3): Gemma 4 SWA with `key_offset > 0` (`pos >= sliding_window`, `p_min >= 272` -> `key_offset = 256`).
    let g4_dir = TmpPath::dir("wsp-cr", "g4-swa");
    let g4_path = g4_dir.join("g4_swa.gguf");
    let sp = G4Spec {
        n_layers: 2,
        top_k: 2,
        swa_window: 16,
        layer_scales: vec![1.0, 1.0],
        post_attn: (0..D).map(|i| 0.5 + 0.02 * (i as f32)).collect(),
        post_ffn: vec![1.0; D],
        post_ffw_1: vec![1.0; D],
        post_ffw_2: vec![1.0; D],
    };
    write_gemma4_gguf(&g4_path, &sp);
    let g4 = Gguf::open(&g4_path, Device::Gpu).unwrap().load_model().unwrap();
    let long_toks: Vec<u32> = (0..280u32).map(|i| (i * 7 + 3) % (V as u32)).collect();
    let neg_swa = [272usize, 273, 274, 275];
    let pos_swa = [276usize, 277, 278, 279];

    // Confirm `attention_weights_at` has `key_offset == 256 > 0` (where old sink-mass collapsed to 0).
    let wt = g4.attention_weights_at(&long_toks, &[0], &neg_swa, 1).unwrap()[0].clone().unwrap();
    assert_eq!(wt.key_offset, 256, "expected 256-aligned SWA key_offset > 0");

    let o_neg_g4 = g4.attention_o_inputs_at(&long_toks, &[0], Some(&neg_swa), 1).unwrap()[0].clone().unwrap();
    let o_pos_g4 = g4.attention_o_inputs_at(&long_toks, &[0], Some(&pos_swa), 1).unwrap()[0].clone().unwrap();
    let z_g4 = g4.hidden_states_at(&long_toks, &[0]).unwrap().pop().unwrap();
    let d_g4 = normalize_f64(&contrast_dir_f64(&z_g4, &neg_swa, &pos_swa, D)).unwrap();
    let g4_heads = locate_attention_heads_differential(&g4, 0, &d_g4, &o_neg_g4, &o_pos_g4, H).unwrap();
    assert!(!g4_heads.is_empty() && g4_heads[0].score > 0.0, "L3 Gemma 4 SWA head locator must return non-empty positive ranking");
}

#[test]
fn gemma4_l4_layer_output_scale_and_l2_pullback_mgs() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g4_dir = TmpPath::dir("wsp-cr", "g4-l2-l4");
    let g4_path = g4_dir.join("g4.gguf");
    let post_attn: Vec<f32> = (0..D).map(|i| if i % 2 == 0 { 3.5 } else { 0.3 }).collect();
    let post_ffn: Vec<f32> = (0..D).map(|i| if i < D / 2 { 4.0 } else { 0.25 }).collect();
    let post_ffw_1: Vec<f32> = (0..D).map(|i| if i % 3 == 0 { 3.0 } else { 0.4 }).collect();
    let post_ffw_2: Vec<f32> = (0..D).map(|i| if i % 3 == 1 { 3.2 } else { 0.35 }).collect();
    let s_neg = -1.5_f32;
    let sp = G4Spec {
        n_layers: 2,
        top_k: 2,
        swa_window: 16,
        layer_scales: vec![s_neg, 0.0], // layer 0 negative scale, layer 1 dead zero scale!
        post_attn: post_attn.clone(),
        post_ffn: post_ffn.clone(),
        post_ffw_1: post_ffw_1.clone(),
        post_ffw_2: post_ffw_2.clone(),
    };
    write_gemma4_gguf(&g4_path, &sp);
    let mut g4 = Gguf::open(&g4_path, Device::Gpu).unwrap().load_model().unwrap();
    g4.exec_mode = ExecMode::Exact;
    let toks = [1u32, 7, 13, 21, 29, 37, 45, 53];
    let neg = [1usize, 2, 3];
    let pos = [4usize, 5, 6];

    // L4 (zero scale): layer 1 (`layer_output_scale == 0.0`) must be refused with pinned string.
    let d_any = vec![1.0_f64; D];
    let err_zero = locate_down_proj_columns(&g4, 1, ColumnTarget::DenseMlp, &d_any, None, None, 2).unwrap_err();
    assert!(
        matches!(err_zero, Error::InvalidArgument(ref m) if m == "effective_dir_f64: Gemma 4 layer 1 has non-finite or zero layer_output_scale (0)"),
        "expected L4 zero layer_output_scale refusal, got {err_zero:?}"
    );

    // L4 (negative scale = -1.5): verify exact sign match on actual Gemma 4 forward!
    let z0 = g4.hidden_states_at(&toks, &[0]).unwrap().pop().unwrap();
    let d_res = normalize_f64(&contrast_dir_f64(&z0, &neg, &pos, D)).unwrap();
    let neg_t = g4.mlp_activations_at(&toks, &[0], Some(&neg), 1).unwrap().pop().unwrap();
    let pos_t = g4.mlp_activations_at(&toks, &[0], Some(&pos), 1).unwrap().pop().unwrap();
    let MlpActivationKind::Gemma4Parallel { dense_act: an, .. } = &neg_t.kind else { panic!() };
    let MlpActivationKind::Gemma4Parallel { dense_act: ap, .. } = &pos_t.kind else { panic!() };
    let mn = mean_rows_f64(an, &(0..neg.len()).collect::<Vec<_>>(), an.shape()[1]);
    let mp = mean_rows_f64(ap, &(0..pos.len()).collect::<Vec<_>>(), ap.shape()[1]);
    let scored = locate_down_proj_columns(&g4, 0, ColumnTarget::DenseMlp, &d_res, Some(&mn), Some(&mp), 8).unwrap();
    assert!(!scored.is_empty(), "L4 negative layer_output_scale must locate positive columns");

    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4).unwrap();
    let mut sess = WeightEditSession::new(&g4).unwrap();
    let eps = 1e-3_f32;
    let base_diff = dot_f64(&d_res, &contrast_dir_f64(&z0, &neg, &pos, D));
    let mut positive_sign_matches = 0usize;
    for cand in &scored {
        sess.snapshot();
        sess.apply(&mut g4, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![cand.col], scale: 1.0 + eps }).unwrap();
        let z0_p = g4.hidden_states_at(&toks, &[0]).unwrap().pop().unwrap();
        let fd = (dot_f64(&d_res, &contrast_dir_f64(&z0_p, &neg, &pos, D)) - base_diff) / f64::from(eps);
        if fd > 0.0 {
            positive_sign_matches += 1;
        }
        sess.rollback(&mut g4).unwrap();
    }
    assert!(positive_sign_matches > scored.len() / 2, "L4 negative layer_output_scale sign must match forward FD ({positive_sign_matches}/{})", scored.len());

    // L2: Pullback-space MGS on Gemma 4 (`post_ffn_norm * post_ffw_norm_1 * layer_output_scale`).
    let g_eff: Vec<f64> = post_ffn
        .iter()
        .zip(&post_ffw_1)
        .map(|(&a, &b)| (f64::from(a) * f64::from(b)) * f64::from(s_neg))
        .collect();
    let d_prot: Vec<f64> = (0..D).map(|i| if i % 4 == 0 { 1.0 } else { -0.35 }).collect();
    let d_raw1: Vec<f64> = (0..D).map(|i| ((i as f64) * 0.17).sin() + 0.5).collect();
    let d_raw2: Vec<f64> = (0..D).map(|i| ((i as f64) * 0.29).cos() - 0.3).collect();

    sess.snapshot();
    sess.seed_protected_ffn_direction(0, &d_prot).unwrap();
    let d1 = sess.commit_direction(0, TensorTarget::SharedDown, &d_raw1).unwrap();
    let d2 = sess.commit_direction(0, TensorTarget::SharedDown, &d_raw2).unwrap();

    // Check sequential pulled-back orthogonality `|u_1^T u_2| < 1e-12`.
    let pull = |d: &[f64]| normalize_f64(&d.iter().zip(&g_eff).map(|(&x, &g)| x * g).collect::<Vec<_>>()).unwrap();
    let u1 = pull(&d1);
    let u2 = pull(&d2);
    let u12 = dot_f64(&u1, &u2).abs();
    assert!(u12 < 1e-12, "L2 sequential Gemma 4 pulled-back edits not orthogonal: |u_1^T u_2| = {u12:.3e}");

    // Apply `ProjectColumns` using `d1` and verify `|⟨d_prot, Δz⟩| < 1e-6` where `Δz = g_eff ⊙ Δw`.
    let read_col0 = |m: &LlamaModel| -> Vec<f64> {
        let FeedForward::Dense(mlp) = &m.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mlp.down else { panic!() };
        let v = w.to_vec().unwrap();
        let cols = w.shape()[1];
        (0..D).map(|r| f64::from(v[r * cols])).collect()
    };
    let w_before = read_col0(&g4);
    let d1_f32: Vec<f32> = d1.iter().map(|&x| x as f32).collect();
    sess.apply(&mut g4, &EditOp::ProjectColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], dir_f32: d1_f32, alpha: 1.0, norm_preserving: false }).unwrap();
    let w_after = read_col0(&g4);
    let dz: Vec<f64> = w_after.iter().zip(&w_before).zip(&g_eff).map(|((&a, &b), &g)| g * (a - b)).collect();
    let leak = dot_f64(&normalize_f64(&d_prot).unwrap(), &dz).abs();
    assert!(leak < 1e-6, "L2 Gemma 4 protected direction leak |⟨d_prot, Δz⟩| = {leak:.3e} >= 1e-6");
    sess.rollback(&mut g4).unwrap();
}

#[test]
fn guards_and_rounding_l7_l8_l10_l11() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // --- L7 + L8 on Gemma 4 (`top_k = 1` vs `top_k = 2`) ---
    let tmp = TmpPath::dir("wsp-cr", "guards");
    let g4_k1_path = tmp.join("g4_k1.gguf");
    let g4_k2_path = tmp.join("g4_k2.gguf");
    let mk_sp = |top_k| G4Spec {
        n_layers: 1,
        top_k,
        swa_window: 16,
        layer_scales: vec![1.0],
        post_attn: vec![1.0; D],
        post_ffn: vec![1.0; D],
        post_ffw_1: vec![1.0; D],
        post_ffw_2: vec![1.0; D],
    };
    write_gemma4_gguf(&g4_k1_path, &mk_sp(1));
    write_gemma4_gguf(&g4_k2_path, &mk_sp(2));
    let mut g4_k1 = Gguf::open(&g4_k1_path, Device::Gpu).unwrap().load_model().unwrap();
    let mut g4_k2 = Gguf::open(&g4_k2_path, Device::Gpu).unwrap().load_model().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4_k1).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4_k2).unwrap();
    let mut s1 = WeightEditSession::new(&g4_k1).unwrap();
    let mut s2 = WeightEditSession::new(&g4_k2).unwrap();
    s1.set_allow_routed_experts(true);
    s2.set_allow_routed_experts(true);

    // L7: AddRank1 refused on Gemma 4 with exact pinned string.
    let r1_err = s2.apply(&mut g4_k2, &EditOp::AddRank1 {
        layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], u_f32: vec![1.0; D], v_f32: vec![1.0], alpha: 0.5,
    }).unwrap_err();
    assert!(matches!(r1_err, Error::Unsupported(ref m) if m == "EditOp::AddRank1 is not supported on post-normed Gemma 4 models"));

    // L8: `scale == 0.0` and `scale < 0.0` ALLOWED on all-cols Gemma 4 `ScaleColumns`; `scale == 0.5` REFUSED.
    let all_im: Vec<usize> = (0..48).collect();
    assert!(matches!(s2.apply(&mut g4_k2, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: all_im.clone(), scale: 0.5 }), Err(Error::InvalidArgument(_))));
    s2.snapshot();
    s2.apply(&mut g4_k2, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: all_im.clone(), scale: 0.0 }).unwrap();
    s2.apply(&mut g4_k2, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: all_im, scale: -0.5 }).unwrap();
    s2.rollback(&mut g4_k2).unwrap();

    // L8: `ScaleExpertColumns` all-cols ALLOWED for `top_k = 2`, REFUSED for `top_k = 1` (`scale = 0.5`), ALLOWED for `scale <= 0`.
    let all_eff: Vec<usize> = (0..32).collect();
    s2.snapshot();
    s2.apply(&mut g4_k2, &EditOp::ScaleExpertColumns { layer: 0, target: ExpertTarget::Gemma4MoeDown, expert: 0, cols: all_eff.clone(), scale: 0.5 }).unwrap();
    s2.rollback(&mut g4_k2).unwrap();
    assert!(matches!(s1.apply(&mut g4_k1, &EditOp::ScaleExpertColumns { layer: 0, target: ExpertTarget::Gemma4MoeDown, expert: 0, cols: all_eff.clone(), scale: 0.5 }), Err(Error::InvalidArgument(_))));
    s1.snapshot();
    s1.apply(&mut g4_k1, &EditOp::ScaleExpertColumns { layer: 0, target: ExpertTarget::Gemma4MoeDown, expert: 0, cols: all_eff, scale: -0.5 }).unwrap();
    s1.rollback(&mut g4_k1).unwrap();

    // L8: `ScaleExpertScalar` for `top_k = 1` REFUSED for `scale = 0.5`, ALLOWED for `0.0`, `-0.5`, `1.0`.
    assert!(matches!(s1.apply(&mut g4_k1, &EditOp::ScaleExpertScalar { layer: 0, expert: 0, scale: 0.5 }), Err(Error::InvalidArgument(_))));
    s1.snapshot();
    s1.apply(&mut g4_k1, &EditOp::ScaleExpertScalar { layer: 0, expert: 0, scale: 0.0 }).unwrap();
    s1.apply(&mut g4_k1, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: -0.5 }).unwrap();
    s1.apply(&mut g4_k1, &EditOp::ScaleExpertScalar { layer: 0, expert: 2, scale: 1.0 }).unwrap();
    s1.rollback(&mut g4_k1).unwrap();

    // --- L10: Non-zero `Linear::Dense.bias` refusal, zero `bias` allowed ---
    let dense_dir = tmp.join("dense_bias");
    write_dense_model(&dense_dir, Dtype::BF16, 505);
    let mut dm = LlamaModel::load(&dense_dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut dm).unwrap();
    let mut ds = WeightEditSession::new(&dm).unwrap();
    if let FeedForward::Dense(mlp) = &mut dm.layers[0].mlp
        && let Linear::Dense { bias, .. } = &mut mlp.down
    {
        let mut bv = vec![0.0_f32; D];
        bv[3] = 0.25;
        let b_arr = Array::from_slice(&bv, &[D], Device::Gpu).unwrap();
        b_arr.eval().unwrap();
        *bias = Some(b_arr);
    }
    let bias_err = ds.apply(&mut dm, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 }).unwrap_err();
    assert!(
        matches!(bias_err, Error::Unsupported(ref m) if m == "WSP edit on layer 0 DenseMlp refused: non-zero Linear::Dense.bias is not yet supported"),
        "expected L10 bias refusal, got {bias_err:?}"
    );
    // All-zero bias must be allowed!
    if let FeedForward::Dense(mlp) = &mut dm.layers[0].mlp
        && let Linear::Dense { bias, .. } = &mut mlp.down
    {
        let b_zero = Array::from_slice(&vec![0.0_f32; D], &[D], Device::Gpu).unwrap();
        b_zero.eval().unwrap();
        *bias = Some(b_zero);
    }
    ds.snapshot();
    ds.apply(&mut dm, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 }).unwrap();
    ds.rollback(&mut dm).unwrap();

    // --- L10: Gemma 4 `down_exps_scale` BF16 & F16 pre-round matches exported checkpoint 0-ULP ---
    for (tag, dt) in [("bf16", Dtype::BF16), ("f16", Dtype::F16)] {
        let src_dir = tmp.join(format!("g4_scale_{tag}"));
        let out_dir = tmp.join(format!("g4_scale_{tag}_out"));
        let disk_scale = Array::from_slice(&[1.0_f32, 1.125, 0.875, 1.25], &[4], Device::Cpu).unwrap().try_astype(dt).unwrap();
        let mut ts = g4st::tensors();
        for (n, a) in &mut ts {
            if n.ends_with(".router.per_expert_scale") {
                *a = disk_scale.clone();
            }
        }
        g4st::write_single(&src_dir, &g4st::config_json(), &ts);
        let mut gm = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut gm).unwrap();
        let mut gs = WeightEditSession::new(&gm).unwrap();
        gs.apply(&mut gm, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: 0.731_f32 }).unwrap();
        let in_mem_bits = gm.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap();
        let patches = collect_patched_tensors(&gm, &src_dir, &gs).unwrap();
        save_patched_safetensors(&src_dir, &out_dir, &patches, &PatchOpts::default()).unwrap();
        let reloaded = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
        let rel_bits = reloaded.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap().to_bits().unwrap();
        assert_eq!(in_mem_bits, rel_bits, "L10 {tag}: in-memory pre-rounded down_exps_scale != exported checkpoint 0-ULP");
    }

    // --- L11: Collinear BF16 column with `alpha = 1.0`, `norm_preserving = true` stays bounded ---
    // Column 0 = collinear with `u_hat` (only BF16 rounding noise ~4e-3 survives projection -> skip rescale).
    // Column 1 = `sqrt(1 - 0.25^2) * u_hat + 0.25 * v_perp` (`n_new = 0.25 * n_old >= 0.15 * n_old`, ratio = 4.0 -> capped at 2.0).
    let u_raw: Vec<f64> = (0..D).map(|i| ((i as f64) * 0.31 + 0.7).sin()).collect();
    let u_hat = normalize_f64(&u_raw).unwrap();
    let v_raw: Vec<f64> = (0..D).map(|i| ((i as f64) * 0.53 - 0.4).cos()).collect();
    let vu = dot_f64(&v_raw, &u_hat);
    let v_perp = normalize_f64(&v_raw.iter().zip(&u_hat).map(|(&v, &u)| v - vu * u).collect::<Vec<_>>()).unwrap();
    let u_f32: Vec<f32> = u_hat.iter().map(|&x| x as f32).collect();

    let n_cols = 96usize;
    let mut w_vals = vec![0.0_f32; D * n_cols];
    for r in 0..D {
        w_vals[r * n_cols] = (2.0 * u_hat[r]) as f32; // col 0: collinear with u_hat
        w_vals[r * n_cols + 1] = (2.0 * (0.968_245_836_5 * u_hat[r] + 0.25 * v_perp[r])) as f32; // col 1: n_new ≈ 0.25 * n_old
    }
    if let FeedForward::Dense(mlp) = &mut dm.layers[0].mlp
        && let Linear::Dense { w, bias } = &mut mlp.down
    {
        *bias = None;
        let a = Array::from_slice(&w_vals, &[D, n_cols], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
        a.eval().unwrap();
        *w = a;
    }
    let mut ds_l11 = WeightEditSession::new(&dm).unwrap();
    ds_l11.apply(&mut dm, &EditOp::ProjectColumns {
        layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], dir_f32: u_f32.clone(), alpha: 1.0, norm_preserving: true,
    }).unwrap();
    let w_after_wsp = match &dm.layers[0].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let col_norm = |buf: &[f32], col: usize| -> f64 {
        norm_f64(&(0..D).map(|r| f64::from(buf[r * n_cols + col])).collect::<Vec<_>>())
    };
    let n0_wsp = col_norm(&w_after_wsp, 0);
    let n1_wsp = col_norm(&w_after_wsp, 1);
    assert!(n0_wsp < 0.1, "L11 WSP collinear BF16 col must not blow up noise (got norm {n0_wsp})");
    assert!(n1_wsp <= f64::from(NORM_PRESERVE_MAX_RATIO) * 0.55, "L11 WSP ratio cap must bound col 1 norm (got {n1_wsp})");

    // Abliterate `project_weight_left` (`ProjectionMode::NormPreserving`, BF16, GPU == CPU 0-ULP).
    let wg = Array::from_slice(&w_vals, &[D, n_cols], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
    let wc = Array::from_slice(&w_vals, &[D, n_cols], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
    let dg = Array::from_slice(&u_f32, &[D], Device::Gpu).unwrap();
    let dc = Array::from_slice(&u_f32, &[D], Device::Cpu).unwrap();
    let og = project_weight_left(&wg, &dg, 1.0, ProjectionMode::NormPreserving).unwrap();
    let oc = project_weight_left(&wc, &dc, 1.0, ProjectionMode::NormPreserving).unwrap();
    assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap(), "L11 abliterate NormPreserving GPU != CPU");
    let abl_f32 = og.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let n0_abl = col_norm(&abl_f32, 0);
    let n1_abl = col_norm(&abl_f32, 1);
    assert!(n0_abl < 0.1, "L11 abliterate collinear BF16 col must not blow up noise (got norm {n0_abl})");
    assert!(n1_abl <= f64::from(ABL_MAX_RATIO) * 0.55, "L11 abliterate ratio cap must bound col 1 norm (got {n1_abl})");
}
