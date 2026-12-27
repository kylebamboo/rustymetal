//! Synthetic model fixtures for Slice 2a (`paged-kv-hybrid-recurrent`) tests.

use super::det_vec;
use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Build an in-memory synthetic `Qwen35Hybrid` model (`BF16`, `head_dim = 64`,
/// `partial_rotary_factor = 0.5`, `attn_output_gate = true`) with `kinds[i] == true` for GDN.
pub(super) fn build_qwen35_hybrid(kinds: &[bool], dev: Device) -> Result<LlamaModel> {
    let (v, d, h, hkv, hd, ff) = (80usize, 48usize, 4usize, 2usize, 64usize, 64usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 8usize, 4usize);
    let conv_c = 2 * hk * dk + hv * dv;
    let kinds_json = format!(
        "[{}]",
        kinds
            .iter()
            .map(|&lin| if lin { "\"linear_attention\"" } else { "\"full_attention\"" })
            .collect::<Vec<_>>()
            .join(",")
    );
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":{},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ff},"vocab_size":{v},"rms_norm_eps":1e-6,
        "attn_output_gate":true,"full_attention_interval":4,"layer_types":{kinds_json},"linear_conv_kernel_dim":{kc},
        "linear_key_head_dim":{dk},"linear_num_key_heads":{hk},"linear_num_value_heads":{hv},"linear_value_head_dim":{dv},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}}}"#,
        kinds.len()
    );
    let config = Config::from_json(&rustymetal::json::parse(&cfg_json)?)?;
    let mut r = Rng::new(3501);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], lo: f32, hi: f32, dt: Dtype| -> Result<()> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(lo, hi)).collect();
        let a = Array::from_slice(&vals, shape, dev)?;
        wts.insert(name, if dt == Dtype::F32 { a } else { a.try_astype(dt)? });
        Ok(())
    };
    let p = "model.language_model";
    add(format!("{p}.embed_tokens.weight"), &[v, d], -0.4, 0.4, Dtype::BF16)?;
    let s_d = 1.0 / (d as f32).sqrt();
    for (i, &lin) in kinds.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            let lp = format!("{l}.linear_attn");
            add(format!("{lp}.in_proj_qkv.weight"), &[conv_c, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_z.weight"), &[hv * dv, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_b.weight"), &[hv, d], -2.0 * s_d, 2.0 * s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_a.weight"), &[hv, d], -4.0 * s_d, 4.0 * s_d, Dtype::BF16)?;
            add(format!("{lp}.conv1d.weight"), &[conv_c, 1, kc], -0.6, 0.6, Dtype::BF16)?;
            add(format!("{lp}.dt_bias"), &[hv], -0.8, 0.8, Dtype::BF16)?;
            add(format!("{lp}.A_log"), &[hv], -1.5, 1.5, Dtype::F32)?;
            add(format!("{lp}.norm.weight"), &[dv], 0.6, 1.4, Dtype::F32)?;
            add(format!("{lp}.out_proj.weight"), &[d, hv * dv], -0.25, 0.25, Dtype::BF16)?;
        } else {
            add(format!("{l}.self_attn.q_proj.weight"), &[h * hd * 2, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.o_proj.weight"), &[d, h * hd], -0.2, 0.2, Dtype::BF16)?;
            add(format!("{l}.self_attn.q_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16)?;
            add(format!("{l}.self_attn.k_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16)?;
        }
        add(format!("{l}.mlp.gate_proj.weight"), &[ff, d], -s_d, s_d, Dtype::BF16)?;
        add(format!("{l}.mlp.up_proj.weight"), &[ff, d], -s_d, s_d, Dtype::BF16)?;
        add(format!("{l}.mlp.down_proj.weight"), &[d, ff], -0.2, 0.2, Dtype::BF16)?;
        add(format!("{l}.input_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
        add(format!("{l}.post_attention_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
    }
    add(format!("{p}.norm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
    LlamaModel::from_weights(config, &Weights::from_arrays(wts), dev)
}

/// Write a tiny synthetic `lfm2` or `lfm2moe` GGUF (`head_dim = 64` for dense + TQ4 + sealed KV).
pub(super) fn write_tiny_lfm2_gguf(path: &Path, moe: bool) -> Result<()> {
    let (d, nh, nkv, hd, k, e, topk, ff, fe, v) = (64usize, 1, 1, 64, 3, 4, 2, 64, 32, 64);
    let layers = if moe { "CCACA" } else { "CACA" };
    let arch = if moe { "lfm2moe" } else { "lfm2" };
    let key = |s: &str| format!("{arch}.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), Value::U32(layers.len() as u32)),
        (key("context_length"), Value::U32(256)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::U32(ff as u32)),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("rope.freq_base"), Value::F32(10000.0)),
        (key("shortconv.l_cache"), Value::U32(k as u32)),
        (key("vocab_size"), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    if moe {
        md.extend([
            (key("expert_count"), Value::U32(e as u32)),
            (key("expert_used_count"), Value::U32(topk as u32)),
            (key("expert_feed_forward_length"), Value::U32(fe as u32)),
            (key("leading_dense_block_count"), Value::U32(2)),
            (key("expert_gating_func"), Value::U32(2)),
        ]);
    }
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut seed = 700u64;
    let add = |seed: &mut u64, specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, shape: &[usize], scale: f32, bias: f32| {
        *seed += 1;
        let vals: Vec<f32> = det_vec(*seed, shape.iter().product(), scale).into_iter().map(|x| x + bias).collect();
        blobs.push(f32_bytes(&vals));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add(&mut seed, &mut specs, &mut blobs, "token_embd.weight".into(), &[v, d], 0.4, 0.0);
    add(&mut seed, &mut specs, &mut blobs, "token_embd_norm.weight".into(), &[d], 0.1, 1.0);
    if !moe {
        add(&mut seed, &mut specs, &mut blobs, "output.weight".into(), &[v, d], 0.3, 0.0);
    }
    for (i, ch) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(&mut seed, &mut specs, &mut blobs, p("attn_norm.weight"), &[d], 0.1, 1.0);
        add(&mut seed, &mut specs, &mut blobs, p("ffn_norm.weight"), &[d], 0.1, 1.0);
        if ch == 'C' {
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.in_proj.weight"), &[3 * d, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.conv.weight"), &[d, k], 0.5, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.out_proj.weight"), &[d, d], 0.2, 0.0);
        } else {
            add(&mut seed, &mut specs, &mut blobs, p("attn_q.weight"), &[nh * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_k.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_v.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_output.weight"), &[d, nh * hd], 0.2, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_q_norm.weight"), &[hd], 0.1, 1.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_k_norm.weight"), &[hd], 0.1, 1.0);
        }
        if !moe || i < 2 {
            add(&mut seed, &mut specs, &mut blobs, p("ffn_gate.weight"), &[ff, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("ffn_up.weight"), &[ff, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("ffn_down.weight"), &[d, ff], 0.2, 0.0);
        } else {
            add(&mut seed, &mut specs, &mut blobs, p("ffn_gate_inp.weight"), &[e, d], 0.4, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("exp_probs_b.bias"), &[e], 0.2, 0.0);
            for (part, out, inp) in [("gate", fe, d), ("up", fe, d), ("down", d, fe)] {
                seed += 1;
                let vals = det_vec(seed, e * out * inp, 0.25);
                let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap();
                blobs.push(raw);
                specs.push(TensorSpec { name: p(&format!("ffn_{part}_exps.weight")), ty: GgmlType::Q8_0, dims: vec![inp, out, e] });
            }
        }
    }
    let mut w = GgufWriter::new(File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

/// Write a tiny synthetic `nemotron_h` (Mamba2) GGUF to confirm it remains refused.
pub(super) fn write_tiny_nemotron_h_mamba_gguf(path: &Path) -> Result<()> {
    let (d, h, ps, g, n, k, nh, nkv, hd, v) = (32, 4, 8, 2, 16, 4, 4, 2, 8, 48);
    let (di, cd) = (h * ps, h * ps + 2 * g * n);
    let pat = "MA";
    let md = vec![
        ("general.architecture".into(), Value::String("nemotron_h".into())),
        ("nemotron_h.block_count".into(), Value::U32(2)),
        ("nemotron_h.context_length".into(), Value::U32(128)),
        ("nemotron_h.embedding_length".into(), Value::U32(d as u32)),
        ("nemotron_h.feed_forward_length".into(), Value::Array(ArrayValue::U32(vec![0, 0]))),
        ("nemotron_h.attention.head_count".into(), Value::U32(nh as u32)),
        ("nemotron_h.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![0, nkv as u32]))),
        ("nemotron_h.attention.key_length".into(), Value::U32(hd as u32)),
        ("nemotron_h.attention.value_length".into(), Value::U32(hd as u32)),
        ("nemotron_h.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nemotron_h.ssm.conv_kernel".into(), Value::U32(k as u32)),
        ("nemotron_h.ssm.state_size".into(), Value::U32(n as u32)),
        ("nemotron_h.ssm.group_count".into(), Value::U32(g as u32)),
        ("nemotron_h.ssm.inner_size".into(), Value::U32(di as u32)),
        ("nemotron_h.ssm.time_step_rank".into(), Value::U32(h as u32)),
        ("nemotron_h.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut seed = 900u64;
    let mut add = |name: String, shape: &[usize], bias: f32| {
        seed += 1;
        let vals: Vec<f32> = det_vec(seed, shape.iter().product(), 0.2).into_iter().map(|x| x + bias).collect();
        blobs.push(f32_bytes(&vals));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[v, d], 0.0);
    add("output_norm.weight".into(), &[d], 1.0);
    add("output.weight".into(), &[v, d], 0.0);
    for (i, ch) in pat.chars().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(nm("attn_norm.weight"), &[d], 1.0);
        if ch == 'M' {
            add(nm("ssm_in.weight"), &[di + cd + h, d], 0.0);
            add(nm("ssm_conv1d.weight"), &[cd, k], 0.0);
            add(nm("ssm_conv1d.bias"), &[cd], 0.0);
            add(nm("ssm_dt.bias"), &[h], -0.5);
            add(nm("ssm_a"), &[h, 1], -1.0);
            add(nm("ssm_d"), &[h, 1], 1.0);
            add(nm("ssm_norm.weight"), &[g, di / g], 1.0);
            add(nm("ssm_out.weight"), &[d, di], 0.0);
        } else {
            add(nm("attn_q.weight"), &[nh * hd, d], 0.0);
            add(nm("attn_k.weight"), &[nkv * hd, d], 0.0);
            add(nm("attn_v.weight"), &[nkv * hd, d], 0.0);
            add(nm("attn_output.weight"), &[d, nh * hd], 0.0);
        }
    }
    let mut w = GgufWriter::new(File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}
