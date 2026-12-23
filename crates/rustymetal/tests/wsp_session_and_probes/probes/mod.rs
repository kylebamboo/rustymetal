#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Bit-exact WSP probes (`attention_weights_at`, `mlp_activations_at`, Gemma 4 `pre_mlp_states_at`)
//! across Dense, MoE, Hybrid `Mixer::Linear`+`Attention`, and Gemma 4 Dense/Parallel-MoE
//! (`docs/FP_CONTRACT_WSP.md`).

#[allow(unused_imports)]
pub(crate) use crate::moe_synth;

mod gemma4_and_edges;

/// Serializes the process-global `alloc::dispatches()` measurement in
/// `early_exit_ordering_cap_and_fail_closed_validation` against GPU work from sibling tests in this
/// binary. Every other active test holds a read guard for its whole body (so they stay parallel
/// with each other), while the measuring test takes the write guard around its dispatch-count
/// window so no concurrent thread issues a dispatch while the counters are read.
pub(crate) static GPU_DISPATCH_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

use moe_synth::TmpPath;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::lora::{Ia3Config, LoraAdapter, LoraConfig};
use rustymetal::nn::{FeedForward, LlamaModel, Mixer};
use rustymetal::steer::{MlpActivationKind, MlpActivationTap};
use rustymetal::{Array, AttnImpl, AttnMask, BinaryOp, Device, ExecMode, safetensors};
use std::path::Path;

pub(crate) fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

pub(crate) fn assert_mlp_tap_bits_eq(a: &MlpActivationTap, b: &MlpActivationTap, label: &str) {
    assert_eq!(a.layer, b.layer, "{label}: layer mismatch");
    match (&a.kind, &b.kind) {
        (MlpActivationKind::Dense { act: x }, MlpActivationKind::Dense { act: y }) => {
            assert_eq!(x.shape(), y.shape(), "{label}: dense shape");
            assert_eq!(bits(x), bits(y), "{label}: dense act bits");
        }
        (
            MlpActivationKind::Moe { idx: i1, weights: w1, expert_act: e1, shared_act: s1, shared_gate: g1 },
            MlpActivationKind::Moe { idx: i2, weights: w2, expert_act: e2, shared_act: s2, shared_gate: g2 },
        ) => {
            assert_eq!(bits(i1), bits(i2), "{label}: moe idx bits");
            assert_eq!(bits(w1), bits(w2), "{label}: moe weights bits");
            assert_eq!(bits(e1), bits(e2), "{label}: moe expert_act bits");
            assert_eq!(s1.is_some(), s2.is_some(), "{label}: moe shared presence");
            if let (Some(x), Some(y)) = (s1, s2) {
                assert_eq!(bits(x), bits(y), "{label}: moe shared_act bits");
            }
            assert_eq!(g1.is_some(), g2.is_some(), "{label}: moe shared_gate presence");
            if let (Some(x), Some(y)) = (g1, g2) {
                assert_eq!(bits(x), bits(y), "{label}: moe shared_gate bits");
            }
        }
        (
            MlpActivationKind::Gemma4Parallel { dense_act: d1, idx: i1, weights: w1, expert_act: e1 },
            MlpActivationKind::Gemma4Parallel { dense_act: d2, idx: i2, weights: w2, expert_act: e2 },
        ) => {
            assert_eq!(bits(d1), bits(d2), "{label}: g4 dense_act bits");
            assert_eq!(bits(i1), bits(i2), "{label}: g4 idx bits");
            assert_eq!(bits(w1), bits(w2), "{label}: g4 weights bits");
            assert_eq!(bits(e1), bits(e2), "{label}: g4 expert_act bits");
        }
        _ => panic!("{label}: mismatched MlpActivationKind variants"),
    }
}

pub(crate) fn write_dense_qwen3(dir: &Path, dt: Dtype, layers: usize, swa: Option<usize>, seed: u64) {
    let (v, d, h, hkv, hd, f) = (64usize, 32usize, 4usize, 2usize, 8usize, 48usize);
    let mtype = if swa.is_some() { "mistral" } else { "qwen3" };
    let swa_json = swa.map_or(String::new(), |w| format!(r#","sliding_window":{w},"max_position_embeddings":2048"#));
    let cfg = format!(
        r#"{{"model_type":"{mtype}","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true{swa_json}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        arrs.push((name, if dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.4, 0.0);
    for i in 0..layers {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 0.3, 0.0);
        }
        if swa.is_none() {
            add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0);
            add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.3, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.3, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.3, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.2, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.2, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.2, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn write_dense_moe(dir: &Path, dt: Dtype, seed: u64) {
    let (v, d, h, hkv, hd, e, top_k, ie, is) = (64usize, 32usize, 4usize, 2usize, 8usize, 4usize, 2usize, 24usize, 16usize);
    let layers = 2usize;
    let cfg = format!(
        r#"{{"model_type":"qwen2_moe","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ie},"moe_intermediate_size":{ie},
        "shared_expert_intermediate_size":{is},"num_experts":{e},"num_experts_per_tok":{top_k},
        "decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{v},"rms_norm_eps":1e-06,
        "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        arrs.push((name, if dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.4, 0.0);
    for i in 0..layers {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
        }
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.2, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.2, 1.0);
        add(format!("{lp}.mlp.gate.weight"), &[e, d], 0.4, 0.0);
        add(format!("{lp}.mlp.switch_mlp.gate_proj.weight"), &[e, ie, d], 0.25, 0.0);
        add(format!("{lp}.mlp.switch_mlp.up_proj.weight"), &[e, ie, d], 0.25, 0.0);
        add(format!("{lp}.mlp.switch_mlp.down_proj.weight"), &[e, d, ie], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[is, d], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert.up_proj.weight"), &[is, d], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert.down_proj.weight"), &[d, is], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, d], 0.25, 0.0);
    }
    add("model.norm.weight".into(), &[d], 0.2, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn write_hybrid_qwen35(dir: &Path, dt: Dtype, seed: u64) {
    let (v, d, f, hk, hv, dk, dv, ck) = (64usize, 32usize, 48usize, 2usize, 4usize, 8usize, 8usize, 4usize);
    let conv_c = 2 * hk * dk + hv * dv;
    let cfg = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":4,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"attn_output_gate":true,
        "layer_types":["linear_attention","full_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim":{ck},"linear_key_head_dim":{dk},"linear_num_key_heads":{hk},
        "linear_num_value_heads":{hv},"linear_value_head_dim":{dv},"tie_word_embeddings":true,
        "rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, force_f32: bool| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        arrs.push((name, if force_f32 || dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0, false);
    for i in 0..4usize {
        let lp = format!("model.layers.{i}");
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.2, 0.0, false);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.2, 0.0, false);
        if i % 2 == 0 {
            add(format!("{lp}.linear_attn.in_proj_qkv.weight"), &[conv_c, d], 0.15, 0.0, false);
            add(format!("{lp}.linear_attn.in_proj_z.weight"), &[hv * dv, d], 0.15, 0.0, false);
            add(format!("{lp}.linear_attn.in_proj_b.weight"), &[hv, d], 0.15, 0.0, false);
            add(format!("{lp}.linear_attn.in_proj_a.weight"), &[hv, d], 0.15, 0.0, false);
            add(format!("{lp}.linear_attn.conv1d.weight"), &[conv_c, 1, ck], 0.15, 0.0, false);
            add(format!("{lp}.linear_attn.dt_bias"), &[hv], 0.1, 0.0, false);
            add(format!("{lp}.linear_attn.A_log"), &[hv], 0.2, 0.5, true);
            add(format!("{lp}.linear_attn.norm.weight"), &[dv], 0.2, 1.0, true);
            add(format!("{lp}.linear_attn.out_proj.weight"), &[d, hv * dv], 0.15, 0.0, false);
        } else {
            add(format!("{lp}.self_attn.q_proj.weight"), &[2 * 2 * 16, d], 0.15, 0.0, false);
            add(format!("{lp}.self_attn.k_proj.weight"), &[16, d], 0.15, 0.0, false);
            add(format!("{lp}.self_attn.v_proj.weight"), &[16, d], 0.15, 0.0, false);
            add(format!("{lp}.self_attn.o_proj.weight"), &[d, 2 * 16], 0.15, 0.0, false);
            add(format!("{lp}.self_attn.q_norm.weight"), &[16], 0.2, 0.0, false);
            add(format!("{lp}.self_attn.k_norm.weight"), &[16], 0.2, 0.0, false);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.15, 0.0, false);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.15, 0.0, false);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.15, 0.0, false);
    }
    add("model.norm.weight".into(), &[d], 0.2, 0.0, false);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn dense_and_moe_probes_gpu_eq_cpu_zero_ulp_across_dtypes_and_exec_modes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gate = GPU_DISPATCH_GATE.read().unwrap_or_else(|e| e.into_inner());
    let toks = [3u32, 11, 27, 4, 19, 8, 52, 15, 6];
    let qpos = [0usize, 3, 6, 8];
    let tpos_nc = [1usize, 4, 8];
    let tpos_c = [2usize, 3, 4];

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        // 1. Dense model
        let dir = TmpPath::dir("wsp-probes", &format!("dense-{dt:?}"));
        write_dense_qwen3(&dir, dt, 3, None, 101);
        let mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
        let mut mg_fast = LlamaModel::load(&dir, Device::Gpu).unwrap();
        mg_fast.exec_mode = ExecMode::Fast;

        let ag1 = mg.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        let ag3 = mg.attention_weights_at(&toks, &[0, 1, 2], &qpos, 3).unwrap();
        let ac = mc.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        let af = mg_fast.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        for l in 0..3 {
            let (tg1, tg3, tc, tf) = (ag1[l].as_ref().unwrap(), ag3[l].as_ref().unwrap(), ac[l].as_ref().unwrap(), af[l].as_ref().unwrap());
            assert_eq!((tg1.layer, tg1.head_dim, tg1.num_kv_heads, tg1.key_offset), (l, 8, 2, 0));
            assert_eq!(tg1.weights.shape(), &[4, qpos.len(), 9]);
            assert_eq!(bits(&tg1.weights), bits(&tc.weights), "dense {dt:?} L{l} attn GPU != CPU");
            assert_eq!(bits(&tg1.weights), bits(&tg3.weights), "dense {dt:?} L{l} attn max_layers 1 != 3");
            assert_eq!(bits(&tg1.weights), bits(&tf.weights), "dense {dt:?} L{l} attn Fast != Exact");
        }

        let mg_all = mg.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mg_all3 = mg.mlp_activations_at(&toks, &[0, 1, 2], None, 3).unwrap();
        let mc_all = mc.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mf_all = mg_fast.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mg_nc = mg.mlp_activations_at(&toks, &[0, 2], Some(&tpos_nc), 1).unwrap();
        let mg_c = mg.mlp_activations_at(&toks, &[1], Some(&tpos_c), 1).unwrap();
        for l in 0..3 {
            assert_mlp_tap_bits_eq(&mg_all[l], &mc_all[l], &format!("dense {dt:?} L{l} GPU==CPU"));
            assert_mlp_tap_bits_eq(&mg_all[l], &mg_all3[l], &format!("dense {dt:?} L{l} chunk 1==3"));
            assert_mlp_tap_bits_eq(&mg_all[l], &mf_all[l], &format!("dense {dt:?} L{l} Fast==Exact"));
        }
        // Check token_positions gather == slicing `None` to 0 ULP
        let MlpActivationKind::Dense { act: a0_full } = &mg_all[0].kind else { panic!("dense") };
        let MlpActivationKind::Dense { act: a0_nc } = &mg_nc[0].kind else { panic!("dense") };
        let idx_nc = Array::from_indices(&[1u32, 4, 8], &[3], Device::Gpu).unwrap();
        assert_eq!(bits(a0_nc), bits(&a0_full.try_take_rows(&idx_nc).unwrap()), "dense {dt:?} non-contig gather");
        let MlpActivationKind::Dense { act: a1_full } = &mg_all[1].kind else { panic!("dense") };
        let MlpActivationKind::Dense { act: a1_c } = &mg_c[0].kind else { panic!("dense") };
        assert_eq!(bits(a1_c), bits(&a1_full.try_slice(0, 2, 5).unwrap()), "dense {dt:?} contig gather");

        // Equivalence: `act -> down` == FFN output from `pre_mlp_states_at` to 0 ULP
        let pre = mg.pre_mlp_states_at(&toks, &[0]).unwrap();
        let FeedForward::Dense(mlp0) = &mg.layers[0].mlp else { panic!("dense") };
        let want_ffn = mlp0.forward_with(&pre[0], rustymetal::MatmulImpl::Exact).unwrap();
        let got_ffn = mlp0.down.forward_with(a0_full, rustymetal::MatmulImpl::Exact).unwrap();
        assert_eq!(bits(&got_ffn), bits(&want_ffn), "dense {dt:?}: act->down != FFN output");

        // 2. Standard FeedForward::Moe with shared expert
        let mdir = TmpPath::dir("wsp-probes", &format!("moe-{dt:?}"));
        write_dense_moe(&mdir, dt, 202);
        let mg = LlamaModel::load(&mdir, Device::Gpu).unwrap();
        let mc = LlamaModel::load(&mdir, Device::Cpu).unwrap();
        let mut mg_fast = LlamaModel::load(&mdir, Device::Gpu).unwrap();
        mg_fast.exec_mode = ExecMode::Fast;

        let ag = mg.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
        let ac = mc.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
        let af = mg_fast.attention_weights_at(&toks, &[0, 1], &qpos, 2).unwrap();
        for l in 0..2 {
            assert_eq!(bits(&ag[l].as_ref().unwrap().weights), bits(&ac[l].as_ref().unwrap().weights), "moe {dt:?} L{l} attn GPU!=CPU");
            assert_eq!(bits(&ag[l].as_ref().unwrap().weights), bits(&af[l].as_ref().unwrap().weights), "moe {dt:?} L{l} attn Fast!=Exact");
        }
        let mmg1 = mg.mlp_activations_at(&toks, &[0, 1], None, 1).unwrap();
        let mmg2 = mg.mlp_activations_at(&toks, &[0, 1], None, 2).unwrap();
        let mmc = mc.mlp_activations_at(&toks, &[0, 1], None, 1).unwrap();
        let mmf = mg_fast.mlp_activations_at(&toks, &[0, 1], None, 1).unwrap();
        let mm_pos = mg.mlp_activations_at(&toks, &[1], Some(&tpos_nc), 1).unwrap();
        for l in 0..2 {
            assert_mlp_tap_bits_eq(&mmg1[l], &mmc[l], &format!("moe {dt:?} L{l} GPU==CPU"));
            assert_mlp_tap_bits_eq(&mmg1[l], &mmg2[l], &format!("moe {dt:?} L{l} chunk 1==2"));
            assert_mlp_tap_bits_eq(&mmg1[l], &mmf[l], &format!("moe {dt:?} L{l} Fast==Exact"));
            let MlpActivationKind::Moe { idx, weights, expert_act, shared_act, .. } = &mmg1[l].kind else { panic!("moe") };
            assert_eq!(idx.dtype(), Dtype::U32);
            assert_eq!(idx.shape(), &[toks.len(), 2]);
            assert_eq!(weights.shape(), &[toks.len(), 2]);
            assert_eq!(expert_act.shape(), &[toks.len(), 2, 24]);
            assert_eq!(shared_act.as_ref().unwrap().shape(), &[toks.len(), 16]);
        }
        let MlpActivationKind::Moe { idx: i_full, expert_act: e_full, shared_act: s_full, .. } = &mmg1[1].kind else { panic!("moe") };
        let MlpActivationKind::Moe { idx: i_sub, expert_act: e_sub, shared_act: s_sub, .. } = &mm_pos[0].kind else { panic!("moe") };
        assert_eq!(bits(i_sub), bits(&i_full.try_take_rows(&idx_nc).unwrap()), "moe {dt:?} idx gather");
        assert_eq!(e_sub.shape(), &[3, 2, 24]);
        assert_eq!(bits(s_sub.as_ref().unwrap()), bits(&s_full.as_ref().unwrap().try_take_rows(&idx_nc).unwrap()), "moe {dt:?} shared gather");
        // Verify expert_act gather matches row-by-row slice
        for (qi, &p) in tpos_nc.iter().enumerate() {
            assert_eq!(
                bits(&e_sub.try_slice(0, qi, qi + 1).unwrap()),
                bits(&e_full.try_slice(0, p, p + 1).unwrap()),
                "moe {dt:?} expert_act gather row {qi}"
            );
        }
    }
}

#[test]
fn hybrid_linear_and_gated_attention_probes_zero_ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gate = GPU_DISPATCH_GATE.read().unwrap_or_else(|e| e.into_inner());
    let toks = [5u32, 13, 29, 7, 41, 2];
    let qpos = [1usize, 4, 5];
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TmpPath::dir("wsp-probes", &format!("hybrid-{dt:?}"));
        write_hybrid_qwen35(&dir, dt, 303);
        let mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
        let mut mg_fast = LlamaModel::load(&dir, Device::Gpu).unwrap();
        mg_fast.exec_mode = ExecMode::Fast;

        let ag = mg.attention_weights_at(&toks, &[0, 1, 2, 3], &qpos, 1).unwrap();
        let ac = mc.attention_weights_at(&toks, &[0, 1, 2, 3], &qpos, 4).unwrap();
        let af = mg_fast.attention_weights_at(&toks, &[0, 1, 2, 3], &qpos, 2).unwrap();
        assert!(ag[0].is_none() && ag[2].is_none(), "Mixer::Linear must return None");
        assert!(ac[0].is_none() && ac[2].is_none());
        for l in [1usize, 3] {
            let (tg, tc, tf) = (ag[l].as_ref().unwrap(), ac[l].as_ref().unwrap(), af[l].as_ref().unwrap());
            assert_eq!((tg.layer, tg.head_dim, tg.num_kv_heads), (l, 16, 1));
            assert_eq!(tg.weights.shape(), &[2, 3, 6]);
            assert_eq!(bits(&tg.weights), bits(&tc.weights), "hybrid {dt:?} L{l} attn GPU!=CPU");
            assert_eq!(bits(&tg.weights), bits(&tf.weights), "hybrid {dt:?} L{l} attn Fast!=Exact");
        }
        // All-linear layer request returns all None cleanly
        let only_lin = mg.attention_weights_at(&toks, &[0, 2], &qpos, 1).unwrap();
        assert_eq!(only_lin.len(), 2);
        assert!(only_lin.iter().all(Option::is_none));

        // MLP activations work across both Linear and Attention layers
        let mg_m = mg.mlp_activations_at(&toks, &[0, 1, 2, 3], Some(&[0, 3, 5]), 1).unwrap();
        let mc_m = mc.mlp_activations_at(&toks, &[0, 1, 2, 3], Some(&[0, 3, 5]), 4).unwrap();
        let mf_m = mg_fast.mlp_activations_at(&toks, &[0, 1, 2, 3], Some(&[0, 3, 5]), 2).unwrap();
        for l in 0..4 {
            assert_mlp_tap_bits_eq(&mg_m[l], &mc_m[l], &format!("hybrid {dt:?} L{l} mlp GPU==CPU"));
            assert_mlp_tap_bits_eq(&mg_m[l], &mf_m[l], &format!("hybrid {dt:?} L{l} mlp Fast==Exact"));
        }
    }
}

#[test]
fn swa_256_aligned_key_offset_and_attend_equivalence_zero_ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gate = GPU_DISPATCH_GATE.read().unwrap_or_else(|e| e.into_inner());
    // T = 600 > W + 512 (W = 64): query_positions = [550, 580, 599]
    // key_offset = (550 - 63) & !255 = 487 & !255 = 256; k_end = 600; T_k = 344.
    let (w, t) = (64usize, 600usize);
    let qpos = [550usize, 580, 599];
    let toks: Vec<u32> = (0..t).map(|i| ((i * 17 + 3) % 64) as u32).collect();

    for dt in [Dtype::F32, Dtype::BF16] {
        let dir = TmpPath::dir("wsp-probes", &format!("swa-{dt:?}"));
        write_dense_qwen3(&dir, dt, 1, Some(w), 404);
        let mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();

        let tg = mg.attention_weights_at(&toks, &[0], &qpos, 1).unwrap()[0].clone().unwrap();
        let tc = mc.attention_weights_at(&toks, &[0], &qpos, 1).unwrap()[0].clone().unwrap();
        assert_eq!(tg.key_offset, 256, "256-aligned key_offset mismatch");
        assert_eq!(tg.key_offset % 256, 0);
        assert_eq!(tg.weights.shape(), &[4, 3, 600 - 256]);
        assert_eq!(bits(&tg.weights), bits(&tc.weights), "SWA {dt:?} GPU != CPU");

        // Recompute layer 0 Q/K/V directly to check:
        // (1) sliced [256, 600) softmax == full unsliced [0, 600) softmax to 0 ULP,
        // (2) SWA boundary (p - j == W - 1 visible, p - j == W exact +0.0),
        // (3) weights @ v_sub == AttnImpl::Exact.attend to 0 ULP.
        for dev in [Device::Gpu, Device::Cpu] {
            let m = if dev == Device::Gpu { &mg } else { &mc };
            let tap = if dev == Device::Gpu { &tg } else { &tc };
            let c = &m.config;
            let (cos, sin) = rustymetal::rope::scaled_tables(0, t, c.head_dim, c.rope_theta, &c.rope_scaling, t as u64, dev).unwrap();
            let x = m.embed.forward(&toks, dev).unwrap().try_reshape(&[1, t, c.hidden_size]).unwrap();
            let h = m.layers[0].input_norm.forward(&x).unwrap();
            let Mixer::Attention(a) = &m.layers[0].mixer else { panic!("attn") };
            let qkv = a.qkv.forward(&h).unwrap();
            let heads = |y: &Array, nh: usize, nm: &Option<rustymetal::nn::RmsNorm>| {
                let y = y.try_reshape(&[1, t, nh, c.head_dim]).unwrap();
                match nm { Some(nm) => nm.forward(&y).unwrap(), None => y }.try_transpose(&[0, 2, 1, 3]).unwrap()
            };
            let q = heads(&qkv[0], c.num_heads, &a.q_norm).try_rope(&cos, &sin, false).unwrap();
            let k = heads(&qkv[1], c.num_kv_heads, &a.k_norm).try_rope(&cos, &sin, false).unwrap();
            let v = heads(&qkv[2], c.num_kv_heads, &None);
            let scale = 1.0 / (c.head_dim as f32).sqrt();

            // Unsliced [0, T) softmax on the same 3 query positions
            let idx = Array::from_indices(&[550u32, 580, 599], &[3], dev).unwrap();
            let q_sel = q.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[t, c.num_heads * c.head_dim]).unwrap()
                .try_take_rows(&idx).unwrap().try_reshape(&[1, 3, c.num_heads, c.head_dim]).unwrap()
                .try_transpose(&[0, 2, 1, 3]).unwrap();
            let g = c.num_heads / c.num_kv_heads;
            let q5 = q_sel.try_reshape(&[1, c.num_kv_heads, g, 3, c.head_dim]).unwrap();
            let k5_full = k.try_reshape(&[1, c.num_kv_heads, 1, t, c.head_dim]).unwrap();
            let sc = Array::scalar(scale, dev).unwrap().try_astype(dt).unwrap();
            let mut s_full = q5.try_matmul(&k5_full.try_transpose(&[0, 1, 2, 4, 3]).unwrap()).unwrap()
                .try_binary(&sc, BinaryOp::Mul).unwrap();
            let mut mask_full = vec![f32::NEG_INFINITY; 3 * t];
            for (qi, &p) in qpos.iter().enumerate() {
                for j in p.saturating_sub(w - 1)..=p {
                    mask_full[qi * t + j] = 0.0;
                }
            }
            let mf = Array::from_slice(&mask_full, &[3, t], dev).unwrap().try_astype(dt).unwrap();
            s_full = s_full.try_binary(&mf, BinaryOp::Add).unwrap();
            let p_full = s_full.try_softmax(-1).unwrap().try_reshape(&[c.num_heads, 3, t]).unwrap();
            let p_full_tail = p_full.try_slice(2, 256, 600).unwrap();
            assert_eq!(bits(&tap.weights), bits(&p_full_tail), "SWA {dt:?} {dev:?}: sliced != unsliced softmax");

            // Masked boundary check: p - j == W is exact +0.0 (never -0.0); p - j == W - 1 is > 0
            let w_bits = bits(&tap.weights);
            let t_k = 600 - 256;
            let pos_zero_bits = if dt == Dtype::F32 { 0.0f32.to_bits() } else { dt.store(0.0) };
            for hi in 0..c.num_heads {
                for (qi, &p) in qpos.iter().enumerate() {
                    let j_out = (p - w) - 256;
                    let j_in = (p - (w - 1)) - 256;
                    assert_eq!(w_bits[(hi * 3 + qi) * t_k + j_out], pos_zero_bits, "SWA masked entry not +0.0");
                    assert_ne!(w_bits[(hi * 3 + qi) * t_k + j_in], pos_zero_bits, "SWA visible boundary zero");
                }
            }

            // weights @ v_sub == AttnImpl::Exact.attend at qpos to 0 ULP
            let v_sub = v.try_slice(2, 256, 600).unwrap().try_reshape(&[1, c.num_kv_heads, 1, t_k, c.head_dim]).unwrap();
            let p5 = tap.weights.try_reshape(&[1, c.num_kv_heads, g, 3, t_k]).unwrap();
            let pv = p5.try_matmul(&v_sub).unwrap().try_reshape(&[1, c.num_heads, 3, c.head_dim]).unwrap();
            let o_full = AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: 0, window: w as u32 }).unwrap();
            let o_sel = o_full.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[t, c.num_heads * c.head_dim]).unwrap()
                .try_take_rows(&idx).unwrap().try_reshape(&[1, 3, c.num_heads, c.head_dim]).unwrap()
                .try_transpose(&[0, 2, 1, 3]).unwrap();
            assert_eq!(bits(&pv), bits(&o_sel), "SWA {dt:?} {dev:?}: weights @ v_sub != AttnImpl::Exact.attend");
        }
    }
}

#[test]
fn lora_and_ia3_scale_input_reflected_in_mlp_activations_zero_ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gate = GPU_DISPATCH_GATE.read().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-probes", "ia3-lora");
    write_dense_qwen3(&dir, Dtype::F32, 2, None, 505);
    let toks = [1u32, 9, 17, 25, 33];

    // 1. IA³ with feedforward_modules = ["down_proj"] (`scale_input`)
    let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let base_act = mg.mlp_activations_at(&toks, &[0], None, 1).unwrap();
    let ia3_cfg = Ia3Config {
        target_modules: LoraConfig::parse_targets("gate_proj,up_proj,down_proj").unwrap(),
        feedforward_modules: vec!["down_proj".into()],
        ..Default::default()
    };
    let mut ad_g = LoraAdapter::new_ia3(&mg, ia3_cfg.clone()).unwrap();
    let mut ad_c = LoraAdapter::new_ia3(&mc, ia3_cfg).unwrap();
    // Perturb IA³ scales away from 1.0 so `scale_input` visibly changes `act`.
    let perturb = |ad: &mut LoraAdapter| {
        let mut ps = ad.params();
        for (k, p) in ps.iter_mut().enumerate() {
            let v: Vec<f32> = (0..p.size()).map(|i| 1.0 + 0.1 * (((i + k) % 5) as f32 + 1.0)).collect();
            *p = Array::from_slice(&v, p.shape(), p.device()).unwrap();
        }
        ad.set_params(ps).unwrap();
    };
    perturb(&mut ad_g);
    perturb(&mut ad_c);
    mg.adapter = Some(ad_g);
    mc.adapter = Some(ad_c);

    let ia3_g = mg.mlp_activations_at(&toks, &[0, 1], None, 1).unwrap();
    let ia3_c = mc.mlp_activations_at(&toks, &[0, 1], None, 2).unwrap();
    assert_mlp_tap_bits_eq(&ia3_g[0], &ia3_c[0], "IA3 L0 GPU==CPU");
    assert_mlp_tap_bits_eq(&ia3_g[1], &ia3_c[1], "IA3 L1 GPU==CPU");
    let MlpActivationKind::Dense { act: a_base } = &base_act[0].kind else { panic!("dense") };
    let MlpActivationKind::Dense { act: a_ia3 } = &ia3_g[0].kind else { panic!("dense") };
    assert_ne!(bits(a_base), bits(a_ia3), "IA³ scale_input must visibly affect mlp_activations_at");

    // Feeding captured `a_ia3` directly into `mlp0.down` must match block 0 post-block residual delta to 0 ULP!
    let pre0 = mg.pre_mlp_states_at(&toks, &[0]).unwrap();
    let post0 = mg.hidden_states_at(&toks, &[0]).unwrap();
    let FeedForward::Dense(mlp0) = &mg.layers[0].mlp else { panic!("dense") };
    let yd_from_tap = mlp0.down.forward(a_ia3).unwrap();
    // Compute layer 0 post-attention residual `x_mid` directly and check `x_mid + down(a_ia3) == post0` to 0 ULP!
    let c = &mg.config;
    let t = toks.len();
    let (cos, sin) = rustymetal::rope::scaled_tables(0, t, c.head_dim, c.rope_theta, &c.rope_scaling, t as u64, Device::Gpu).unwrap();
    let x0 = mg.embed.forward(&toks, Device::Gpu).unwrap().try_reshape(&[1, t, c.hidden_size]).unwrap();
    let h0 = mg.layers[0].input_norm.forward(&x0).unwrap();
    let Mixer::Attention(a0) = &mg.layers[0].mixer else { panic!("attn") };
    let qkv = a0.qkv.forward(&h0).unwrap();
    let heads = |y: &Array, nh: usize, nm: &Option<rustymetal::nn::RmsNorm>| {
        let y = y.try_reshape(&[1, t, nh, c.head_dim]).unwrap();
        match nm { Some(nm) => nm.forward(&y).unwrap(), None => y }.try_transpose(&[0, 2, 1, 3]).unwrap()
    };
    let q = heads(&qkv[0], c.num_heads, &a0.q_norm).try_rope(&cos, &sin, false).unwrap();
    let k = heads(&qkv[1], c.num_kv_heads, &a0.k_norm).try_rope(&cos, &sin, false).unwrap();
    let v = heads(&qkv[2], c.num_kv_heads, &None);
    let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0 / (c.head_dim as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).unwrap();
    let yo = a0.o.forward(&o.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, t, c.num_heads * c.head_dim]).unwrap()).unwrap();
    let x_mid = x0.try_binary(&yo, BinaryOp::Add).unwrap().try_reshape(&[t, c.hidden_size]).unwrap();
    let got_post0 = x_mid.try_binary(&yd_from_tap, BinaryOp::Add).unwrap();
    assert_eq!(bits(&got_post0), bits(&post0[0]), "IA³ x_mid + down(captured act) != hidden_states_at[0]");
    // Also verify `a_ia3` != unscaled post-gate/up SwiGLU `s` (proving `scale_input` is included)
    let l_g = mg.adapter.as_ref().unwrap().get(0, rustymetal::lora::Module::Gate).unwrap();
    let l_u = mg.adapter.as_ref().unwrap().get(0, rustymetal::lora::Module::Up).unwrap();
    let gu = mlp0.gate_up.forward(&pre0[0]).unwrap();
    let s_pre_ia3 = Array::try_swiglu(&l_g.apply(&pre0[0], &gu[0]).unwrap(), &l_u.apply(&pre0[0], &gu[1]).unwrap()).unwrap();
    assert_ne!(bits(a_ia3), bits(&s_pre_ia3), "IA³ captured act must include down_proj scale_input");
}
