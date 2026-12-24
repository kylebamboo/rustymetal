//! Multi-dtype bit-exact rollback, MoE + Gemma 4 post-norm pullback, exclusivity/refusal guards,
//! T0 locators + 1-expert streaming, < 2 MB `owned_bytes` ceiling, and `edits_json()` contract.

use super::moe_synth::TmpPath;
use super::{G4SynthSpec, write_dense_qwen3, write_gemma4_gguf};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::gguf::Gguf;
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::moe::Experts;
use rustymetal::nn::{Config, FeedForward, Linear, LlamaModel, Mixer, Weights};
use rustymetal::steer::{PositionTarget, ResidualSteer, SteerOp};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, WeightEditSession, dot_f64, locate_attention_heads,
    locate_columns_differential_t0, locate_down_proj_columns, locate_moe_expert_columns, norm_f64,
};
use rustymetal::{Array, Device, Error, alloc, json, safetensors};
use std::path::Path;

pub(crate) fn write_dense_moe_sized(dir: &Path, dt: Dtype, n_exp: usize, d: usize, ie: usize, seed: u64) {
    let (v, h, hkv, hd, top_k, is, layers) = (32usize, 4usize, 2usize, d / 4, 2usize, 16usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen2_moe","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ie},"moe_intermediate_size":{ie},
        "shared_expert_intermediate_size":{is},"num_experts":{n_exp},"num_experts_per_tok":{top_k},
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
        add(format!("{lp}.mlp.gate.weight"), &[n_exp, d], 0.4, 0.0);
        for e in 0..n_exp {
            add(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), &[ie, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.up_proj.weight"), &[ie, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.down_proj.weight"), &[d, ie], 0.25, 0.0);
        }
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
    let (v, d, f, hk, hv, dk, dv, ck) = (32usize, 32usize, 48usize, 2usize, 4usize, 8usize, 8usize, 4usize);
    let conv_c = 2 * hk * dk + hv * dv;
    let cfg = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":2,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"attn_output_gate":true,
        "layer_types":["linear_attention","full_attention"],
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
    for i in 0..2usize {
        let lp = format!("model.layers.{i}");
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.2, 0.0, false);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.2, 0.0, false);
        if i == 0 {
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

fn down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    let FeedForward::Dense(mlp) = &m.layers[layer].mlp else { panic!() };
    let Linear::Dense { w, .. } = &mlp.down else { panic!() };
    w.to_bits().unwrap()
}

#[test]
fn bit_exact_snapshot_apply_rollback_across_f32_f16_bf16_and_bit_noops() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TmpPath::dir("wsp-edit", &format!("dtypes-{dt:?}"));
        write_dense_qwen3(&dir, dt, 2, 111);
        let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();

        // Inject `-0.0` and subnormal bit patterns into column 0 of layer 0 down_proj before session.
        {
            let FeedForward::Dense(mlp) = &mut model.layers[0].mlp else { panic!() };
            let Linear::Dense { w, .. } = &mut mlp.down else { panic!() };
            let mut vals = w.to_vec().unwrap();
            vals[0] = -0.0_f32;
            vals[48] = match dt {
                Dtype::F32 => f32::from_bits(0x0000_0007),
                Dtype::F16 => 5.9604645e-8_f32, // F16 smallest subnormal
                Dtype::BF16 => f32::from_bits(0x0001_0000), // BF16 subnormal
                _ => unreachable!(),
            };
            if dt == Dtype::F32 {
                // Custom quiet NaN payload on column 0 row 2 (must survive bit no-ops & rollback).
                vals[2 * 48] = f32::from_bits(0x7fc1_2345);
            }
            let a = Array::from_slice(&vals, &[32, 48], Device::Gpu).unwrap();
            *w = if dt == Dtype::F32 { a } else { a.astype(dt) };
            w.eval().unwrap();
        }
        let orig0 = down_bits(&model, 0);
        let mut session = WeightEditSession::new(&model).unwrap();

        // Bit no-ops (`alpha == 0.0`, `scale == 1.0`) preserve `-0.0` and subnormals bit-identically.
        session.snapshot();
        let dir_v = vec![1.0_f32; 32];
        session
            .apply(
                &mut model,
                &EditOp::ProjectColumns {
                    layer: 0,
                    target: ColumnTarget::DenseMlp,
                    cols: vec![0, 1],
                    dir_f32: dir_v.clone(),
                    alpha: 0.0,
                    norm_preserving: true,
                },
            )
            .unwrap();
        session
            .apply(
                &mut model,
                &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 1.0 },
            )
            .unwrap();
        assert_eq!(down_bits(&model, 0), orig0, "{dt:?}: bit no-ops must not perturb bits");
        assert!(session.rollback(&mut model).unwrap());

        // Outer frame + inner frame committed into outer -> outer rollback still unwinds all!
        session.snapshot();
        session.snapshot();
        session
            .apply(
                &mut model,
                &EditOp::ProjectColumns {
                    layer: 0,
                    target: ColumnTarget::DenseMlp,
                    cols: vec![0, 4, 15],
                    dir_f32: dir_v.clone(),
                    alpha: 1.0,
                    norm_preserving: true,
                },
            )
            .unwrap();
        let after_edit = down_bits(&model, 0);
        assert_ne!(after_edit, orig0, "{dt:?}: projection must modify columns");
        assert!(session.commit(), "inner commit merges into outer frame");
        assert_eq!(session.open_snapshots(), 1);
        assert!(session.rollback(&mut model).unwrap(), "outer rollback unwinds merged inner edit");
        assert_eq!(down_bits(&model, 0), orig0, "{dt:?}: merged-frame rollback must be bit-exact");
        assert_eq!(session.edit_count(), 0);

        // Single-frame commit drops backup and retains applied edits.
        session.snapshot();
        session
            .apply(
                &mut model,
                &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![3], scale: 0.5 },
            )
            .unwrap();
        assert!(session.commit());
        assert_eq!(session.open_snapshots(), 0);
        assert_eq!(session.edit_count(), 1);
        assert!(!session.rollback(&mut model).unwrap());
    }
}

#[test]
fn moe_and_gemma4_dense_moe_snapshot_rollback_and_post_norm_pullback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Standard FeedForward::Moe (`Experts::Dense` + `SharedExpert`)
    let dir = TmpPath::dir("wsp-edit", "std-moe");
    write_dense_moe_sized(&dir, Dtype::BF16, 4, 32, 24, 222);
    let mut moe_m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut moe_m).unwrap();
    let exp_bits_before = {
        let FeedForward::Moe(m) = &moe_m.layers[0].mlp else { panic!() };
        let Experts::Dense { w } = &m.down else { panic!() };
        w.to_bits().unwrap()
    };
    let mut ms = WeightEditSession::new(&moe_m).unwrap();
    ms.set_allow_routed_experts(true);
    ms.snapshot();
    ms.apply(
        &mut moe_m,
        &EditOp::ProjectExpertColumns {
            layer: 0,
            target: ExpertTarget::MoeDown,
            expert: 2,
            cols: vec![1, 7, 23],
            dir_f32: vec![1.0_f32; 32],
            alpha: 1.0,
            norm_preserving: false,
        },
    )
    .unwrap();
    ms.apply(
        &mut moe_m,
        &EditOp::ScaleExpertColumns {
            layer: 0,
            target: ExpertTarget::MoeDown,
            expert: 1,
            cols: vec![0, 5],
            scale: 0.25,
        },
    )
    .unwrap();
    ms.apply(
        &mut moe_m,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::SharedExpert,
            cols: vec![0, 3],
            dir_f32: vec![1.0_f32; 32],
            alpha: 1.0,
            norm_preserving: false,
        },
    )
    .unwrap();
    assert!(ms.rollback(&mut moe_m).unwrap());
    let exp_bits_after = {
        let FeedForward::Moe(m) = &moe_m.layers[0].mlp else { panic!() };
        let Experts::Dense { w } = &m.down else { panic!() };
        w.to_bits().unwrap()
    };
    assert_eq!(exp_bits_before, exp_bits_after, "FeedForward::Moe rollback must be bit-exact");

    // 2. Gemma 4 Parallel MoE: verify post-norm pullback `d_eff = normalize(d ⊙ g)` strictly
    //    reduces post-norm projection along `d` vs plain `d`, and verify uniform-scaling refusal.
    let tmp = TmpPath::dir("wsp-edit", "g4-pullback");
    let p_moe = tmp.join("g4_moe.gguf");
    let d = 16usize;
    let g_ffn: Vec<f32> = (0..d).map(|i| if i < d / 2 { 4.0 } else { 0.25 }).collect();
    let g_1: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { 3.0 } else { 0.5 }).collect();
    let g_2: Vec<f32> = (0..d).map(|i| if i % 2 == 1 { 3.5 } else { 0.4 }).collect();
    let sp = G4SynthSpec {
        weight_bf16: false,
        has_moe: true,
        n_layers: 2,
        d,
        im: 24,
        hd_swa: 8,
        hd_glo: 16,
        n_exp: 4,
        top_k: 2,
        eff: 16,
        down_exps_scales: Some(vec![0.8, -0.5, 1.2, 0.9]),
        custom_post_ffn_norm: Some(g_ffn.clone()),
        custom_post_ffw_norm_1: Some(g_1.clone()),
        custom_post_ffw_norm_2: Some(g_2.clone()),
    };
    write_gemma4_gguf(&p_moe, &sp);
    let mut g4 = Gguf::open(&p_moe, Device::Gpu).unwrap().load_model().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4).unwrap();
    let mut gs = WeightEditSession::new(&g4).unwrap();
    gs.set_allow_routed_experts(true);

    // Uniform positive scaling across all columns on post-normed Gemma 4 dense matrix is refused.
    assert!(matches!(
        gs.apply(
            &mut g4,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: (0..24).collect(), scale: 0.5 }
        ),
        Err(Error::InvalidArgument(_))
    ));
    // Single-expert all-column scaling is allowed when `top_k > 1 && num_e > 1` (L8); rollback cleanly.
    gs.snapshot();
    gs.apply(
        &mut g4,
        &EditOp::ScaleExpertColumns {
            layer: 0,
            target: ExpertTarget::Gemma4MoeDown,
            expert: 0,
            cols: (0..16).collect(),
            scale: 0.5,
        },
    )
    .unwrap();
    assert!(gs.rollback(&mut g4).unwrap());

    // Measure post-norm component along `d_res` before & after `ProjectColumns` (`post_ffn_norm ⊙ post_ffw_norm_1`).
    let d_res: Vec<f32> = (0..d).map(|i| if i % 3 == 0 { 1.0 } else { 0.5 }).collect();
    let d_res_f64: Vec<f64> = d_res.iter().map(|&x| f64::from(x)).collect();
    let d_unit: Vec<f64> = {
        let n = norm_f64(&d_res_f64);
        d_res_f64.iter().map(|&x| x / n).collect()
    };
    let read_dense_col = |m: &LlamaModel, col: usize| -> Vec<f64> {
        let FeedForward::Dense(mlp) = &m.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mlp.down else { panic!() };
        let v = w.to_vec().unwrap();
        (0..d).map(|r| f64::from(v[r * 24 + col])).collect()
    };
    let col_orig = read_dense_col(&g4, 0);
    // Plain-d projection (ignoring post-norm gain g):
    let plain_dot = dot_f64(&d_unit, &col_orig);
    let plain_col: Vec<f64> = col_orig.iter().zip(&d_unit).map(|(&x, &u)| x - plain_dot * u).collect();
    let post_norm_proj = |col: &[f64], g_a: &[f32], g_b: &[f32]| -> f64 {
        let scaled: Vec<f64> = col.iter().enumerate().map(|(r, &x)| x * f64::from(g_a[r]) * f64::from(g_b[r])).collect();
        dot_f64(&d_unit, &scaled).abs()
    };
    let plain_residual = post_norm_proj(&plain_col, &g_ffn, &g_1);

    gs.snapshot();
    gs.apply(
        &mut g4,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![0],
            dir_f32: d_res.clone(),
            alpha: 1.0,
            norm_preserving: false,
        },
    )
    .unwrap();
    let pulled_col = read_dense_col(&g4, 0);
    let pulled_residual = post_norm_proj(&pulled_col, &g_ffn, &g_1);
    assert!(
        pulled_residual < 1e-5 && pulled_residual < plain_residual * 0.01,
        "post-norm pullback failed: pulled={pulled_residual}, plain={plain_residual}"
    );

    // Also test Gemma 4 per-layer head_dim scaling on L1 global (head_dim=16) + Gemma4MoeDown + rollback.
    gs.apply(&mut g4, &EditOp::ScaleAttentionHead { layer: 1, head: 0, scale: 0.5 }).unwrap();
    gs.apply(
        &mut g4,
        &EditOp::ProjectExpertColumns {
            layer: 0,
            target: ExpertTarget::Gemma4MoeDown,
            expert: 1,
            cols: vec![2, 5],
            dir_f32: d_res,
            alpha: 1.0,
            norm_preserving: false,
        },
    )
    .unwrap();
    gs.apply(&mut g4, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: 0.0 }).unwrap();
    let g4_json = json::parse(&gs.edits_json()).unwrap();
    assert!(g4_json.get("targets").unwrap().as_array().unwrap().iter().any(|t| {
        t.get("gguf_tensor_name").and_then(|v| v.as_str()) == Some("blk.0.ffn_down_exps.scale")
    }));
    assert!(gs.rollback(&mut g4).unwrap());
    assert_eq!(read_dense_col(&g4, 0), col_orig);

    // 3. Gemma 4 Dense (31B-style, `gl.moe == None`): pullback uses `post_ffn_norm` only.
    let p_dense = tmp.join("g4_dense.gguf");
    let sp_dense = G4SynthSpec {
        has_moe: false,
        down_exps_scales: None,
        custom_post_ffw_norm_1: None,
        custom_post_ffw_norm_2: None,
        ..sp
    };
    write_gemma4_gguf(&p_dense, &sp_dense);
    let mut g4d = Gguf::open(&p_dense, Device::Gpu).unwrap().load_model().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4d).unwrap();
    let mut gds = WeightEditSession::new(&g4d).unwrap();
    let d_res2: Vec<f32> = (0..d).map(|i| if i % 3 == 0 { 1.0 } else { 0.5 }).collect();
    gds.snapshot();
    gds.apply(
        &mut g4d,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![0],
            dir_f32: d_res2,
            alpha: 1.0,
            norm_preserving: false,
        },
    )
    .unwrap();
    let pulled_31b = read_dense_col(&g4d, 0);
    let ones = vec![1.0_f32; d];
    assert!(post_norm_proj(&pulled_31b, &g_ffn, &ones) < 1e-5);
    assert!(gds.rollback(&mut g4d).unwrap());
}

#[test]
fn exclusivity_fingerprint_and_architecture_refusals() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-edit", "refusals");
    write_dense_qwen3(&dir, Dtype::F32, 2, 333);

    // 1. Mapped storage refused universally; after detach, external zero-copy view of owned
    //    `Storage` (`strong_count > internal_refs`) -> Unsupported ("shared externally").
    let text = std::fs::read(dir.join("config.json")).unwrap();
    let cfg = Config::from_json(&json::parse_bytes(&text).unwrap()).unwrap();
    let weights_alive = Weights::open_dir(&dir, Device::Gpu).unwrap();
    let mut model_shared = LlamaModel::from_weights(cfg, &weights_alive, Device::Gpu).unwrap();
    let mut sess_shared = WeightEditSession::new(&model_shared).unwrap();
    let err_mapped = sess_shared
        .apply(
            &mut model_shared,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert!(matches!(err_mapped, Error::Unsupported(ref s) if s.contains("file-mapped")), "got {err_mapped:?}");
    drop(sess_shared);
    drop(weights_alive);
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model_shared).unwrap();
    let mut sess_shared = WeightEditSession::new(&model_shared).unwrap();
    let leaked_storage_view = {
        let FeedForward::Dense(mlp) = &model_shared.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mlp.down else { panic!() };
        w.try_slice(0, 0, 1).unwrap()
    };
    let err = sess_shared
        .apply(
            &mut model_shared,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("shared externally")), "got {err:?}");
    drop(leaked_storage_view);
    // Dropping `leaked_storage_view` restores exclusivity!
    sess_shared
        .apply(
            &mut model_shared,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap();

    // 2. Cloned target `Array` (`ref_count == 2`) -> Unsupported.
    let mut model_clone = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut sess_clone = WeightEditSession::new(&model_clone).unwrap();
    let leaked_handle = {
        let FeedForward::Dense(mlp) = &model_clone.layers[0].mlp else { panic!() };
        let Linear::Dense { w, .. } = &mlp.down else { panic!() };
        w.clone()
    };
    let err = sess_clone
        .apply(
            &mut model_clone,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("ref_count")), "got {err:?}");
    drop(leaked_handle);

    // 3. Wrong-model fingerprint mismatch -> InvalidArgument.
    let mut other_model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let err = sess_clone
        .apply(
            &mut other_model,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref s) if s.contains("fingerprint")), "got {err:?}");

    // 4. Attached `ResidualSteer` hook and attached `LoraAdapter` -> Unsupported.
    let steer_dir = Array::from_slice(&[0.0_f32; 32], &[32], Device::Gpu).unwrap();
    other_model.steer = Some(
        ResidualSteer::new(0, PositionTarget::All, SteerOp::AddDirection { dir: steer_dir, alpha: 1.0 })
            .unwrap(),
    );
    assert!(matches!(WeightEditSession::new(&other_model), Err(Error::Unsupported(_))));
    other_model.steer = None;
    let adapter = LoraAdapter::new(&other_model, LoraConfig { r: 4, alpha: 8.0, ..LoraConfig::default() }).unwrap();
    adapter.install_into(&mut other_model).unwrap();
    assert!(matches!(WeightEditSession::new(&other_model), Err(Error::Unsupported(_))));
}

#[test]
fn locators_t0_goldens_tie_break_and_moe_streaming() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Hybrid model: `locate_attention_heads` refuses `Mixer::Linear` (L0), works on `Attention` (L1).
    let dir_hyb = TmpPath::dir("wsp-edit", "hybrid-loc");
    write_hybrid_qwen35(&dir_hyb, Dtype::F32, 404);
    let hyb = LlamaModel::load(&dir_hyb, Device::Gpu).unwrap();
    assert!(matches!(hyb.layers[0].mixer, Mixer::Linear(_)));
    let d_res = vec![1.0_f64; 32];
    let err = locate_attention_heads(&hyb, 0, &d_res, &[0.8, 0.2], &[0.3, 0.4], 2).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "expected Unsupported on Mixer::Linear, got {err:?}");
    let heads = locate_attention_heads(&hyb, 1, &d_res, &[0.9, 0.2], &[0.1, 0.5], 2).unwrap();
    assert_eq!(heads.len(), 1, "head 1 has negative delta_mass so must be excluded");
    assert_eq!(heads[0].head, 0);

    // 2. Dense static fallback + differential tie-break & T0 `f64::to_bits()` golden.
    let tie_w = vec![2.0_f32, 2.0, 2.0, 0.0, 0.0, 0.0];
    let tie_res = locate_columns_differential_t0(
        &tie_w, 2, 3, &[1.0, 0.0], &[3.0, 3.0, 3.0], &[1.0, 1.0, 1.0], 3,
    )
    .unwrap();
    assert_eq!(
        tie_res.iter().map(|&(c, s)| (c, s.to_bits())).collect::<Vec<_>>(),
        vec![(0, 4.0_f64.to_bits()), (1, 4.0_f64.to_bits()), (2, 4.0_f64.to_bits())],
        "equal scores must tie-break ascending by col index with exact T0 bits"
    );

    let dir_d = TmpPath::dir("wsp-edit", "dense-loc");
    write_dense_qwen3(&dir_d, Dtype::F32, 1, 505);
    let dm = LlamaModel::load(&dir_d, Device::Gpu).unwrap();
    let stat1 = locate_down_proj_columns(&dm, 0, ColumnTarget::DenseMlp, &d_res, None, None, 5).unwrap();
    let stat2 = locate_down_proj_columns(&dm, 0, ColumnTarget::DenseMlp, &d_res, None, None, 5).unwrap();
    assert_eq!(stat1.len(), 5);
    for (a, b) in stat1.iter().zip(&stat2) {
        assert_eq!((a.col, a.score.to_bits()), (b.col, b.score.to_bits()));
    }

    // 3. Gemma 4 Parallel MoE `locate_moe_expert_columns` with real `mlp_activations_at` taps.
    let tmp = TmpPath::dir("wsp-edit", "g4-moe-loc");
    let path = tmp.join("g4_loc.gguf");
    let sp = G4SynthSpec {
        weight_bf16: true,
        has_moe: true,
        n_layers: 1,
        d: 16,
        im: 24,
        hd_swa: 8,
        hd_glo: 8,
        n_exp: 8,
        top_k: 2,
        eff: 16,
        down_exps_scales: Some(vec![0.9, -0.5, 1.1, 0.7, -0.8, 1.0, 0.6, 1.2]),
        custom_post_ffn_norm: None,
        custom_post_ffw_norm_1: None,
        custom_post_ffw_norm_2: None,
    };
    write_gemma4_gguf(&path, &sp);
    let g4 = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let neg_taps = g4.mlp_activations_at(&[1, 3, 5, 7], &[0], None, 1).unwrap();
    let pos_taps = g4.mlp_activations_at(&[2, 4, 6, 8], &[0], None, 1).unwrap();
    let d16: Vec<f64> = (0..16).map(|i| if i % 2 == 0 { 1.0 } else { -0.5 }).collect();
    let top_a = locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d16, &neg_taps[0], &pos_taps[0], 6).unwrap();
    let top_b = locate_moe_expert_columns(&g4, 0, ExpertTarget::Gemma4MoeDown, &d16, &neg_taps[0], &pos_taps[0], 6).unwrap();
    assert!(!top_a.is_empty() && top_a.len() <= 6);
    assert!(top_a.iter().all(|c| c.score > 0.0 && c.score.is_finite() && c.expert.is_some()));
    for (a, b) in top_a.iter().zip(&top_b) {
        assert_eq!((a.layer, a.expert, a.col, a.score.to_bits()), (b.layer, b.expert, b.col, b.score.to_bits()));
    }
}

#[test]
fn moe_64_col_edit_owned_bytes_under_2mb_and_edits_json_dedup() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-edit", "moe-64col-mem");
    // 16 experts x [64, 128] BF16 -> 256 KiB total experts; 64 cols edited across 4 experts = 8 KiB staging.
    write_dense_moe_sized(&dir, Dtype::BF16, 16, 64, 128, 606);
    let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();
    session.set_allow_routed_experts(true);

    let before_owned = alloc::owned_bytes();
    session.snapshot();
    let dir_v = vec![1.0_f32; 64];
    let cols_16: Vec<usize> = (0..16).collect();
    for e in 0..4usize {
        session
            .apply(
                &mut model,
                &EditOp::ProjectExpertColumns {
                    layer: 0,
                    target: ExpertTarget::MoeDown,
                    expert: e,
                    cols: cols_16.clone(),
                    dir_f32: dir_v.clone(),
                    alpha: 1.0,
                    norm_preserving: false,
                },
            )
            .unwrap();
    }
    let after_edit_owned = alloc::owned_bytes();
    let delta_bytes = (after_edit_owned - before_owned).max(0);
    assert!(
        delta_bytes < 2 * 1024 * 1024,
        "64-col MoE edit allocated {delta_bytes} owned bytes (must be < 2 MB)"
    );

    // Repeat edit on already-edited columns `(layer=0, expert=0, cols 0..4)` must NOT double-count!
    session
        .apply(
            &mut model,
            &EditOp::ScaleExpertColumns {
                layer: 0,
                target: ExpertTarget::MoeDown,
                expert: 0,
                cols: vec![0, 1, 2, 3],
                scale: 0.75,
            },
        )
        .unwrap();
    session
        .apply(&mut model, &EditOp::ScaleAttentionHead { layer: 1, head: 0, scale: 0.8 })
        .unwrap();

    let report_str = session.edits_json();
    let doc = json::parse(&report_str).unwrap();
    assert_eq!(doc.get("edit_count").unwrap().as_u64(), Some(6));
    // 64 expert cols * 64 rows + 16 head cols * 64 rows = 80 * 64 = 5120 unique weights (no double count!)
    assert_eq!(doc.get("unique_weights_edited").unwrap().as_u64(), Some(5120));
    let total_params = doc.get("total_model_params").unwrap().as_u64().unwrap();
    assert!(total_params > 5120);
    let pct = doc.get("weights_edited_pct").unwrap().as_f64().unwrap();
    assert!((pct - (5120.0 * 100.0 / total_params as f64)).abs() < 1e-12);

    let targets = doc.get("targets").unwrap().as_array().unwrap();
    assert!(targets.iter().any(|t| {
        t.get("gguf_tensor_name").and_then(|v| v.as_str()) == Some("blk.0.ffn_down_exps.weight")
            && t.get("expert").and_then(|v| v.as_u64()) == Some(0)
            && t.get("col_indices").and_then(|v| v.as_array()).map(<[_]>::len) == Some(16)
    }));
    assert!(targets.iter().any(|t| {
        t.get("gguf_tensor_name").and_then(|v| v.as_str()) == Some("blk.1.attn_output.weight")
    }));

    assert!(session.rollback(&mut model).unwrap());
    let after_rb_owned = alloc::owned_bytes();
    assert!((after_rb_owned - before_owned).max(0) < 2 * 1024 * 1024);
    assert_eq!(session.unique_weights_edited(), 0);
}
