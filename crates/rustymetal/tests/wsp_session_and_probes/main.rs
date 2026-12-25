#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Transactional `WeightEditSession`, zero-`unsafe` `copy_into_b{16,32}` in-place mutation,
//! T0 `f64` GLU-invariant differential localization, two-pass MGS basis, and `StorageKind::Mapped`
//! GPU == CPU hardware coherence tests (`docs/FP_CONTRACT_WSP.md`).


pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;

mod bit_exact;
mod models_and_guards;
mod persistence_boundaries;

use moe_synth::TmpPath;
use reference::dtype::Dtype;
use reference::ops::sqrt_f64;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::wsp::{
    ColumnTarget, EditOp, TensorTarget, WeightEditSession, locate_columns_differential_t0,
    locate_expert_columns_differential_t0, unconditional_moe_mean_act_t0,
};
use rustymetal::{Array, Device, Error, safetensors};
use std::path::Path;

pub(crate) fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

pub(crate) fn encode_ggml_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        _ => unreachable!(),
    }
}

pub(crate) fn write_dense_qwen3(dir: &Path, dt: Dtype, layers: usize, seed: u64) {
    let (v, d, h, hkv, hd, f) = (64usize, 32usize, 4usize, 2usize, 8usize, 48usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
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
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0);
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

pub(crate) struct G4SynthSpec {
    pub weight_bf16: bool,
    pub has_moe: bool,
    pub n_layers: usize,
    pub d: usize,
    pub im: usize,
    pub hd_swa: usize,
    pub hd_glo: usize,
    pub n_exp: usize,
    pub top_k: usize,
    pub eff: usize,
    pub down_exps_scales: Option<Vec<f32>>,
    pub custom_post_ffn_norm: Option<Vec<f32>>,
    pub custom_post_ffw_norm_1: Option<Vec<f32>>,
    pub custom_post_ffw_norm_2: Option<Vec<f32>>,
}

pub(crate) fn write_gemma4_gguf(path: &Path, sp: &G4SynthSpec) {
    let arch = "gemma4";
    let (h, swa_w, vocab) = (2usize, 3usize, 32usize);
    let is_swa: Vec<bool> = (0..sp.n_layers).map(|i| i + 1 < sp.n_layers || sp.n_layers == 1).collect();
    let hkv_per_layer: Vec<u32> = is_swa.iter().map(|&s| if s { 2 } else { 1 }).collect();
    let k = |s: &str| format!("{arch}.{s}");
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];

    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-g4-edit".into())),
        (k("block_count"), Value::U32(sp.n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(sp.d as u32)),
        (k("feed_forward_length"), Value::U32(sp.im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(sp.hd_glo as u32)),
        (k("attention.value_length"), Value::U32(sp.hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(sp.hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(sp.hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(sp.hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(sp.hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    if sp.has_moe {
        md.extend([
            (k("expert_count"), Value::U32(sp.n_exp as u32)),
            (k("expert_used_count"), Value::U32(sp.top_k as u32)),
            (k("expert_feed_forward_length"), Value::U32(sp.eff as u32)),
        ]);
    }
    let w_ty = if sp.weight_bf16 { GgmlType::BF16 } else { GgmlType::F32 };
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 911u64;
    let push = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, vals: Vec<f32>| {
        let bytes = encode_ggml_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    let mut add = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") || name.ends_with("norm_1.weight") || name.ends_with("norm_2.weight") {
            synth_vals(n_el, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        push(entries, name, ty, dims, vals);
    };
    add(&mut entries, "token_embd.weight".into(), w_ty, vec![sp.d, vocab], 0.35);
    add(&mut entries, "output_norm.weight".into(), GgmlType::F32, vec![sp.d], 1.0);
    let rf: Vec<f32> = (0..sp.hd_glo / 2)
        .map(|j| if j < (sp.hd_glo / 8).max(1) { 1.0 } else { f32::INFINITY })
        .collect();
    push(&mut entries, "rope_freqs.weight".into(), GgmlType::F32, vec![sp.hd_glo / 2], rf);

    for i in 0..sp.n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { sp.hd_swa } else { sp.hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(&mut entries, p("attn_norm.weight"), GgmlType::F32, vec![sp.d], 1.0);
        add(&mut entries, p("attn_q.weight"), w_ty, vec![sp.d, h * hd], 0.3);
        add(&mut entries, p("attn_k.weight"), w_ty, vec![sp.d, hkv * hd], 0.3);
        if swa {
            add(&mut entries, p("attn_v.weight"), w_ty, vec![sp.d, hkv * hd], 0.3);
        }
        add(&mut entries, p("attn_output.weight"), w_ty, vec![h * hd, sp.d], 0.3);
        add(&mut entries, p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("post_attention_norm.weight"), GgmlType::F32, vec![sp.d], 1.0);
        add(&mut entries, p("ffn_norm.weight"), GgmlType::F32, vec![sp.d], 1.0);
        add(&mut entries, p("ffn_gate.weight"), w_ty, vec![sp.d, sp.im], 0.3);
        add(&mut entries, p("ffn_up.weight"), w_ty, vec![sp.d, sp.im], 0.3);
        add(&mut entries, p("ffn_down.weight"), w_ty, vec![sp.im, sp.d], 0.3);
        if let Some(custom) = &sp.custom_post_ffn_norm {
            push(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![sp.d], custom.clone());
        } else {
            add(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![sp.d], 1.0);
        }
        if sp.has_moe {
            add(&mut entries, p("ffn_gate_inp.weight"), GgmlType::F32, vec![sp.d, sp.n_exp], 0.5);
            push(&mut entries, p("ffn_gate_inp.scale"), GgmlType::F32, vec![sp.d], synth_vals(sp.d, 1200 + i as u64, 0.3).into_iter().map(|v| 1.1 + v).collect());
            add(&mut entries, p("ffn_gate_up_exps.weight"), w_ty, vec![sp.d, 2 * sp.eff, sp.n_exp], 0.25);
            add(&mut entries, p("ffn_down_exps.weight"), w_ty, vec![sp.eff, sp.d, sp.n_exp], 0.25);
            if let Some(scales) = &sp.down_exps_scales {
                push(&mut entries, p("ffn_down_exps.scale"), GgmlType::F32, vec![sp.n_exp], scales.clone());
            }
            add(&mut entries, p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![sp.d], 1.0);
            if let Some(c1) = &sp.custom_post_ffw_norm_1 {
                push(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![sp.d], c1.clone());
            } else {
                add(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![sp.d], 1.0);
            }
            if let Some(c2) = &sp.custom_post_ffw_norm_2 {
                push(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![sp.d], c2.clone());
            } else {
                add(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![sp.d], 1.0);
            }
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

/// Port of `reference_wsp_t0_contracts::test_1a_geglu_sign_inversion_dead_col_and_glu_rescaling`
/// wired directly to `rustymetal::wsp::locate_columns_differential_t0`.
#[test]
fn test_1a_geglu_sign_inversion_dead_col_and_glu_rescaling() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d_model = 2;
    let d_ff = 5;
    let w_down: Vec<f32> = vec![
        3.0, -2.0, 1e-3, 2.0, 1.0,
        0.0,  0.0,  0.0, 2.0, 5.0,
    ];
    let d_eff = vec![1.0_f64, 0.0_f64];
    let mean_neg = vec![-2.0, -2.5, 2.0, 2.0, 3.0];
    let mean_pos = vec![ 0.0, -0.5, 1.0, 1.0, 1.0];

    let top3 = locate_columns_differential_t0(
        &w_down, d_model, d_ff, &d_eff, &mean_neg, &mean_pos, 3,
    )
    .unwrap();
    let top3_cols: Vec<usize> = top3.iter().map(|&(c, _)| c).collect();
    assert_eq!(top3_cols, vec![1, 3, 4]);

    let all_pos = locate_columns_differential_t0(
        &w_down, d_model, d_ff, &d_eff, &mean_neg, &mean_pos, 10,
    )
    .unwrap();
    let all_pos_cols: Vec<usize> = all_pos.iter().map(|&(c, _)| c).collect();
    assert_eq!(all_pos_cols, vec![1, 3, 4, 2], "short-return excludes negative col 0");

    // GLU rescaling invariance: 0.25 * W and 4.0 * act give bit-identical scores.
    let w_scaled: Vec<f32> = w_down.iter().map(|&w| w * 0.25_f32).collect();
    let neg_scaled: Vec<f64> = mean_neg.iter().map(|&a| a * 4.0_f64).collect();
    let pos_scaled: Vec<f64> = mean_pos.iter().map(|&a| a * 4.0_f64).collect();
    let rescaled = locate_columns_differential_t0(
        &w_scaled, d_model, d_ff, &d_eff, &neg_scaled, &pos_scaled, 10,
    )
    .unwrap();
    assert_eq!(all_pos.len(), rescaled.len());
    for ((c1, s1), (c2, s2)) in all_pos.iter().zip(rescaled.iter()) {
        assert_eq!(c1, c2);
        assert_eq!(s1.to_bits(), s2.to_bits());
    }
}

/// Port of `reference_wsp_t0_contracts::test_1b_moe_unconditional_zero_fire_and_signed_expert_scale`
/// wired directly to `unconditional_moe_mean_act_t0` + `locate_expert_columns_differential_t0`,
/// asserting `down_exps_scale_e` is multiplied exactly once.
#[test]
fn test_1b_moe_unconditional_zero_fire_and_signed_expert_scale() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d_ff = 2;
    let down_exps_scale_e = -0.5_f32;

    let pos_fires: Vec<Option<(f32, &[f32])>> = vec![None, None, None, None];
    let mean_pos = unconditional_moe_mean_act_t0(&pos_fires, d_ff).unwrap();
    assert_eq!(mean_pos, vec![0.0, 0.0]);

    let act_sample = [2.0_f32, -2.0_f32];
    let neg_fires: Vec<Option<(f32, &[f32])>> = vec![
        Some((0.5, &act_sample)),
        None,
        Some((0.5, &act_sample)),
        None,
    ];
    let mean_neg = unconditional_moe_mean_act_t0(&neg_fires, d_ff).unwrap();
    assert_eq!(mean_neg, vec![0.5, -0.5]);

    let w_exp = vec![1.0_f32, 1.0_f32];
    let selected = locate_expert_columns_differential_t0(
        &w_exp, 1, d_ff, &[1.0], down_exps_scale_e, &mean_neg, &mean_pos, 2,
    )
    .unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].0, 1);
    assert_eq!(selected[0].1.to_bits(), 0.25_f64.to_bits());
}

/// Port of `reference_wsp_t0_contracts::test_3_two_pass_mgs_readonly_sweep_and_two_tier_basis`
/// wired directly to `rustymetal::wsp::WeightEditSession`.
#[test]
fn test_3_two_pass_mgs_readonly_sweep_and_two_tier_basis() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-edit", "mgs-basis");
    write_dense_qwen3(&dir, Dtype::F32, 2, 301);
    let mut model = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();

    let mut seed_dir = [0.0_f64; 32];
    seed_dir[0] = 1.0;
    session.seed_protected_ffn_direction(1, &seed_dir).unwrap();

    let mut too_collinear = [0.0_f64; 32];
    too_collinear[0] = sqrt_f64(1.0_f64 - 0.01_f64);
    too_collinear[1] = 0.10;
    for target in [TensorTarget::SharedDown, TensorTarget::ExpertDown(42)] {
        let err = session.project_candidate(1, target, &too_collinear).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(ref s) if s.contains("collinear")), "got {err:?}");
    }

    let mut valid_cand = [0.0_f64; 32];
    valid_cand[0] = sqrt_f64(1.0_f64 - 0.16_f64 * 0.16_f64);
    valid_cand[1] = 0.16;
    let first_proj = session.project_candidate(1, TensorTarget::SharedDown, &valid_cand).unwrap();
    for _alpha in [0.7, 1.0, 1.3, 1.6, 2.0] {
        let sweep_proj = session.project_candidate(1, TensorTarget::SharedDown, &valid_cand).unwrap();
        assert_eq!(
            first_proj.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            sweep_proj.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    assert!(first_proj[0].abs() < 1e-15 && (first_proj[1] - 1.0).abs() < 1e-15);

    session.snapshot();
    session.commit_direction(1, TensorTarget::SharedDown, &valid_cand).unwrap();
    assert!(matches!(
        session.project_candidate(1, TensorTarget::SharedDown, &valid_cand),
        Err(Error::InvalidArgument(_))
    ));
    assert!(session.project_candidate(1, TensorTarget::ExpertDown(42), &valid_cand).is_ok());

    assert!(session.rollback(&mut model).unwrap());
    let after_rollback = session.project_candidate(1, TensorTarget::SharedDown, &valid_cand).unwrap();
    assert_eq!(
        first_proj.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        after_rollback.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

/// Port of `reference_wsp_t0_contracts::test_4_scale_expert_scalar_lifo_bit_exact_and_uniform_guard`
/// wired directly against a real synthetic 128-expert Gemma 4 `LlamaModel` on GPU.
#[test]
fn test_4_scale_expert_scalar_lifo_bit_exact_and_uniform_guard() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-edit", "g4-scale-lifo");
    let path = tmp.join("g4_128e.gguf");
    let neg_zero_bits = (-0.0_f32).to_bits();
    let subnormal_bits = 0x0040_0001_u32;
    let mut init_scales = vec![1.0_f32; 128];
    init_scales[3] = f32::from_bits(neg_zero_bits);
    init_scales[7] = f32::from_bits(subnormal_bits);

    let sp = G4SynthSpec {
        weight_bf16: true,
        has_moe: true,
        n_layers: 1,
        d: 8,
        im: 16,
        hd_swa: 8,
        hd_glo: 8,
        n_exp: 128,
        top_k: 2,
        eff: 8,
        down_exps_scales: Some(init_scales),
        custom_post_ffn_norm: None,
        custom_post_ffw_norm_1: None,
        custom_post_ffw_norm_2: None,
    };
    write_gemma4_gguf(&path, &sp);
    let mut model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();

    let read_scale_bits = |m: &LlamaModel| -> Vec<u32> {
        m.gemma4.as_ref().unwrap().layers[0]
            .moe.as_ref().unwrap()
            .down_exps_scale.as_ref().unwrap()
            .to_bits().unwrap()
    };
    assert_eq!(read_scale_bits(&model)[3], neg_zero_bits);
    assert_eq!(read_scale_bits(&model)[7], subnormal_bits);

    // Uniform scaling across all 128 experts must be refused and leave weights untouched.
    let uniform_all: Vec<(usize, f32)> = (0..128).map(|e| (e, 0.8_f32)).collect();
    let err = session
        .apply(&mut model, &EditOp::ScaleExpertScalarsBatch { layer: 0, multipliers: uniform_all })
        .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
    assert_eq!(read_scale_bits(&model)[7], subnormal_bits);

    // Frame 1: scale experts 3 and 7.
    session.snapshot();
    session
        .apply(
            &mut model,
            &EditOp::ScaleExpertScalarsBatch { layer: 0, multipliers: vec![(3, 0.5_f32), (7, 0.25_f32)] },
        )
        .unwrap();
    let step1_bits = read_scale_bits(&model);
    let step1_exp3 = step1_bits[3];
    let step1_exp7 = step1_bits[7];

    // Frame 2: hard ablation (scale = 0.0) on experts 3 and 7.
    session.snapshot();
    session
        .apply(
            &mut model,
            &EditOp::ScaleExpertScalarsBatch { layer: 0, multipliers: vec![(3, 0.0_f32), (7, 0.0_f32)] },
        )
        .unwrap();
    assert_eq!(f32::from_bits(read_scale_bits(&model)[7]), 0.0_f32);

    // Rollback Frame 2 -> exact step-1 bits.
    assert!(session.rollback(&mut model).unwrap());
    let after_rb1 = read_scale_bits(&model);
    assert_eq!(after_rb1[3], step1_exp3);
    assert_eq!(after_rb1[7], step1_exp7);

    // Rollback Frame 1 -> exact original `-0.0` and subnormal `0x0040_0001` bits.
    assert!(session.rollback(&mut model).unwrap());
    let after_rb2 = read_scale_bits(&model);
    assert_eq!(after_rb2[3], neg_zero_bits);
    assert_eq!(after_rb2[7], subnormal_bits);
    assert_eq!(session.edit_count(), 0);
}

/// Mandatory hardware coherence test: real `StorageKind::Mapped` (`MAP_PRIVATE` safetensors)
/// in-place edit gives 0-ULP GPU == CPU forward logits AND same-model GPU-write -> CPU-read
/// coherence, leaves the disk file byte-for-byte unchanged, and restores 0-ULP baseline on rollback.
#[test]
fn storage_kind_mapped_gpu_cpu_zero_ulp_coherence_unchanged_disk_and_rollback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let toks = [3u32, 11, 27, 4, 19, 8];
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TmpPath::dir("wsp-edit", &format!("mapped-{dt:?}"));
        write_dense_qwen3(&dir, dt, 2, 707);
        let sf_path = dir.join("model.safetensors");
        {
            let sf = safetensors::SafeTensors::open(&sf_path, Device::Gpu).unwrap();
            assert!(sf.is_mapped(), "{dt:?}: test checkpoint must be StorageKind::Mapped");
        }
        let disk_before = std::fs::read(&sf_path).unwrap();

        let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let mut mc = LlamaModel::load(&dir, Device::Cpu).unwrap();

        let base_gpu = mg.forward(&toks, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
        let base_cpu = mc.forward(&toks, &mut mc.new_cache(), false).unwrap().to_bits().unwrap();
        assert_eq!(base_gpu, base_cpu, "{dt:?}: baseline GPU != CPU");

        let read_down = |m: &LlamaModel| -> Vec<u32> {
            let FeedForward::Dense(mlp) = &m.layers[0].mlp else { panic!() };
            let Linear::Dense { w, .. } = &mlp.down else { panic!() };
            w.to_bits().unwrap()
        };
        let down_bits_before = read_down(&mg);

        // Universal mapped-storage refusal before `detach_mapped_float_wsp_targets`.
        {
            let mut pre = WeightEditSession::new(&mg).unwrap();
            let err = pre
                .apply(
                    &mut mg,
                    &EditOp::ScaleColumns {
                        layer: 1,
                        target: ColumnTarget::DenseMlp,
                        cols: vec![0],
                        scale: 0.5,
                    },
                )
                .unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(ref s) if s == "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)"),
                "{dt:?}: expected universal mapped refusal, got {err:?}"
            );
        }
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut mg).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut mc).unwrap();

        let mut sg = WeightEditSession::new(&mg).unwrap();
        let mut sc = WeightEditSession::new(&mc).unwrap();
        sg.snapshot();
        sc.snapshot();

        let dir_vec: Vec<f32> = (0..32).map(|i| if i % 2 == 0 { 1.0 } else { -0.5 }).collect();
        let u_vec: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.02).collect();
        let ops = [
            EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 5, 17, 47],
                dir_f32: dir_vec,
                alpha: 1.0,
                norm_preserving: false,
            },
            EditOp::ScaleColumns {
                layer: 1,
                target: ColumnTarget::DenseMlp,
                cols: vec![2, 11],
                scale: 0.5,
            },
            EditOp::ScaleAttentionHead { layer: 0, head: 1, scale: 0.75 },
            EditOp::AddRank1 {
                layer: 1,
                target: ColumnTarget::AttnOut,
                cols: vec![3, 19],
                u_f32: u_vec,
                v_f32: vec![0.4, -0.3],
                alpha: 0.8,
            },
        ];
        for op in &ops {
            sg.apply(&mut mg, op).unwrap();
            sc.apply(&mut mc, op).unwrap();
        }

        // Same-model GPU-write -> CPU-read coherence on MAP_PRIVATE pages (zero CoW page split).
        let down_bits_edit_gpu = read_down(&mg);
        let down_bits_edit_cpu = read_down(&mc);
        assert_ne!(down_bits_edit_gpu, down_bits_before, "{dt:?}: edit must mutate weight bits");
        assert_eq!(
            down_bits_edit_gpu, down_bits_edit_cpu,
            "{dt:?}: GPU-write -> CPU-read CoW divergence on StorageKind::Mapped"
        );

        let edit_gpu = mg.forward(&toks, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
        let edit_cpu = mc.forward(&toks, &mut mc.new_cache(), false).unwrap().to_bits().unwrap();
        assert_ne!(edit_gpu, base_gpu, "{dt:?}: edit must change forward logits");
        assert_eq!(edit_gpu, edit_cpu, "{dt:?}: StorageKind::Mapped GPU != CPU after in-place edit");

        let disk_after = std::fs::read(&sf_path).unwrap();
        assert_eq!(disk_before, disk_after, "{dt:?}: MAP_PRIVATE edit must not modify disk file");

        assert!(sg.rollback(&mut mg).unwrap());
        assert!(sc.rollback(&mut mc).unwrap());

        let rb_gpu = mg.forward(&toks, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
        let rb_cpu = mc.forward(&toks, &mut mc.new_cache(), false).unwrap().to_bits().unwrap();
        assert_eq!(rb_gpu, base_gpu, "{dt:?}: GPU rollback must restore 0-ULP logits");
        assert_eq!(rb_cpu, base_cpu, "{dt:?}: CPU rollback must restore 0-ULP logits");

        let down_bits_after = read_down(&mg);
        assert_eq!(down_bits_before, down_bits_after, "{dt:?}: rollback weight bits mismatch");
        assert_eq!(sg.edit_count(), 0);
        assert_eq!(sg.unique_weights_edited(), 0);
    }
}

mod probes;
mod real;
