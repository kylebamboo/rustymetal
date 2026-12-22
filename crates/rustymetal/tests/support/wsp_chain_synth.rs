//! Synthetic `2-layer, d=64` model fixtures (`F32`/`BF16`) for `tests/wsp_chain_rule.rs`.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::{Array, Device, safetensors};
use std::path::Path;

pub(crate) const D: usize = 64;
pub(crate) const H: usize = 4;
pub(crate) const HD: usize = 16;
pub(crate) const V: usize = 64;

pub(crate) fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            (((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32) * scale
        })
        .collect()
}

pub(crate) fn mean_rows_f64(arr: &Array, pos: &[usize], d: usize) -> Vec<f64> {
    let vals = arr.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let mut acc = vec![0.0_f64; d];
    for &p in pos {
        for (dst, &v) in acc.iter_mut().zip(&vals[p * d..(p + 1) * d]) {
            *dst += f64::from(v);
        }
    }
    let inv = 1.0_f64 / (pos.len() as f64);
    for x in &mut acc {
        *x *= inv;
    }
    acc
}

pub(crate) fn contrast_dir_f64(arr: &Array, neg: &[usize], pos: &[usize], d: usize) -> Vec<f64> {
    let mn = mean_rows_f64(arr, neg, d);
    let mp = mean_rows_f64(arr, pos, d);
    mn.iter().zip(&mp).map(|(&a, &b)| a - b).collect()
}

pub(crate) fn zero_dense_mlp_down(model: &mut LlamaModel, layer: usize) {
    let FeedForward::Dense(mlp) = &mut model.layers[layer].mlp else { panic!() };
    let Linear::Dense { w, .. } = &mut mlp.down else { panic!() };
    let z = Array::from_slice(&vec![0.0_f32; w.size()], w.shape(), w.device())
        .unwrap()
        .try_astype(w.dtype())
        .unwrap();
    z.eval().unwrap();
    *w = z;
}

pub(crate) fn write_dense_model(dir: &Path, dt: Dtype, seed: u64) {
    let f = 96usize;
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
        "num_key_value_heads":2,"head_dim":{HD},"intermediate_size":{f},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        arrs.push((name, if dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..2 {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", 2 * HD, D), ("v_proj", 2 * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
        }
        add(format!("{lp}.self_attn.q_norm.weight"), &[HD], 0.15, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[HD], 0.15, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, D], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, D], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[D, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[D], 0.15, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[D], 0.15, 1.0);
    }
    add("model.norm.weight".into(), &[D], 0.15, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

pub(crate) fn write_qwen2_moe(dir: &Path, dt: Dtype, seed: u64, custom_sh_gate: Option<&[f32]>) {
    let (e, top_k, ie, is) = (4usize, 2usize, 32usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen2_moe","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
        "num_key_value_heads":2,"head_dim":{HD},"intermediate_size":64,"moe_intermediate_size":{ie},
        "shared_expert_intermediate_size":{is},"num_experts":{e},"num_experts_per_tok":{top_k},
        "decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{V},"rms_norm_eps":1e-06,
        "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs = Vec::new();
    let mut mk = |shape: &[usize], scale: f32, center: f32| -> Array {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        if dt == Dtype::F32 { a } else { a.astype(dt) }
    };
    arrs.push(("model.embed_tokens.weight".into(), mk(&[V, D], 0.5, 0.0)));
    for i in 0..2 {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", 2 * HD, D), ("v_proj", 2 * HD, D), ("o_proj", D, H * HD)] {
            arrs.push((format!("{lp}.self_attn.{n}.weight"), mk(&[o, k], 0.2, 0.0)));
        }
        arrs.push((format!("{lp}.input_layernorm.weight"), mk(&[D], 0.15, 1.0)));
        arrs.push((format!("{lp}.post_attention_layernorm.weight"), mk(&[D], 0.15, 1.0)));
        arrs.push((format!("{lp}.mlp.gate.weight"), mk(&[e, D], 0.35, 0.0)));
        for ex in 0..e {
            arrs.push((format!("{lp}.mlp.experts.{ex}.gate_proj.weight"), mk(&[ie, D], 0.25, 0.0)));
            arrs.push((format!("{lp}.mlp.experts.{ex}.up_proj.weight"), mk(&[ie, D], 0.25, 0.0)));
            arrs.push((format!("{lp}.mlp.experts.{ex}.down_proj.weight"), mk(&[D, ie], 0.25, 0.0)));
        }
        arrs.push((format!("{lp}.mlp.shared_expert.gate_proj.weight"), mk(&[is, D], 0.25, 0.0)));
        arrs.push((format!("{lp}.mlp.shared_expert.up_proj.weight"), mk(&[is, D], 0.25, 0.0)));
        arrs.push((format!("{lp}.mlp.shared_expert.down_proj.weight"), mk(&[D, is], 0.25, 0.0)));
        if let Some(gw) = custom_sh_gate {
            let a = Array::from_slice(gw, &[1, D], Device::Cpu).unwrap();
            arrs.push((format!("{lp}.mlp.shared_expert_gate.weight"), if dt == Dtype::F32 { a } else { a.astype(dt) }));
        } else {
            arrs.push((format!("{lp}.mlp.shared_expert_gate.weight"), mk(&[1, D], 0.25, 0.0)));
        }
    }
    arrs.push(("model.norm.weight".into(), mk(&[D], 0.15, 1.0)));
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

pub(crate) struct G4Spec {
    pub n_layers: usize,
    pub top_k: usize,
    pub swa_window: usize,
    pub layer_scales: Vec<f32>,
    pub post_attn: Vec<f32>,
    pub post_ffn: Vec<f32>,
    pub post_ffw_1: Vec<f32>,
    pub post_ffw_2: Vec<f32>,
}

pub(crate) fn write_gemma4_gguf(path: &Path, sp: &G4Spec) {
    let (im, n_exp, eff, hd_swa, hd_glo) = (48usize, 4usize, 32usize, HD, HD);
    let is_swa: Vec<bool> = (0..sp.n_layers).map(|i| i == 0).collect();
    let hkv: Vec<u32> = is_swa.iter().map(|&s| if s { 2 } else { 1 }).collect();
    let k = |s: &str| format!("gemma4.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("general.name".into(), Value::String("synth-g4-chain-rule".into())),
        (k("block_count"), Value::U32(sp.n_layers as u32)),
        (k("context_length"), Value::U32(512)),
        (k("embedding_length"), Value::U32(D as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(H as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv.clone()))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(sp.swa_window as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(V as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(sp.top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..V).map(|i| format!("t{i}")).collect()))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; V]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let push_f32 = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, dims: Vec<usize>, vals: Vec<f32>| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((TensorSpec { name, dims, ty: GgmlType::F32 }, bytes));
    };
    push_f32(&mut entries, "token_embd.weight".into(), vec![D, V], synth_vals(V * D, 11, 0.3));
    push_f32(&mut entries, "output_norm.weight".into(), vec![D], vec![1.0; D]);
    for i in 0..sp.n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (hd, nkv) = (if is_swa[i] { hd_swa } else { hd_glo }, hkv[i] as usize);
        let s = (i as u64 + 1) * 1000;
        push_f32(&mut entries, p("attn_norm.weight"), vec![D], vec![1.0; D]);
        push_f32(&mut entries, p("post_attention_norm.weight"), vec![D], sp.post_attn.clone());
        push_f32(&mut entries, p("ffn_norm.weight"), vec![D], vec![1.0; D]);
        push_f32(&mut entries, p("post_ffw_norm.weight"), vec![D], sp.post_ffn.clone());
        push_f32(&mut entries, p("attn_q_norm.weight"), vec![hd], vec![1.0; hd]);
        push_f32(&mut entries, p("attn_k_norm.weight"), vec![hd], vec![1.0; hd]);
        push_f32(&mut entries, p("attn_q.weight"), vec![D, H * hd], synth_vals(H * hd * D, s + 1, 0.25));
        push_f32(&mut entries, p("attn_k.weight"), vec![D, nkv * hd], synth_vals(nkv * hd * D, s + 2, 0.25));
        if is_swa[i] {
            push_f32(&mut entries, p("attn_v.weight"), vec![D, nkv * hd], synth_vals(nkv * hd * D, s + 3, 0.25));
        }
        push_f32(&mut entries, p("attn_output.weight"), vec![H * hd, D], synth_vals(D * H * hd, s + 4, 0.25));
        push_f32(&mut entries, p("ffn_gate.weight"), vec![D, im], synth_vals(im * D, s + 5, 0.25));
        push_f32(&mut entries, p("ffn_up.weight"), vec![D, im], synth_vals(im * D, s + 6, 0.25));
        push_f32(&mut entries, p("ffn_down.weight"), vec![im, D], synth_vals(D * im, s + 7, 0.25));
        push_f32(&mut entries, p("layer_output_scale.weight"), vec![1], vec![sp.layer_scales[i]]);
        push_f32(&mut entries, p("ffn_gate_inp.weight"), vec![D, n_exp], synth_vals(n_exp * D, s + 8, 0.35));
        push_f32(&mut entries, p("ffn_gate_inp.scale"), vec![D], vec![1.0; D]);
        push_f32(&mut entries, p("ffn_gate_exps.weight"), vec![D, eff, n_exp], synth_vals(n_exp * eff * D, s + 9, 0.2));
        push_f32(&mut entries, p("ffn_up_exps.weight"), vec![D, eff, n_exp], synth_vals(n_exp * eff * D, s + 10, 0.2));
        push_f32(&mut entries, p("ffn_down_exps.weight"), vec![eff, D, n_exp], synth_vals(n_exp * D * eff, s + 11, 0.2));
        push_f32(&mut entries, p("ffn_down_exps.scale"), vec![n_exp], vec![0.9, 1.1, 0.8, 1.2]);
        push_f32(&mut entries, p("pre_ffw_norm_2.weight"), vec![D], vec![1.0; D]);
        push_f32(&mut entries, p("post_ffw_norm_1.weight"), vec![D], sp.post_ffw_1.clone());
        push_f32(&mut entries, p("post_ffw_norm_2.weight"), vec![D], sp.post_ffw_2.clone());
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}
