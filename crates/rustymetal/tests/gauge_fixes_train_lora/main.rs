#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression suite for `gauge-fixes-train-lora` (`G5, G9, G10, G11, G17`):
//! - G5: GGUF LoRA Q/K RoPE un-permutation parity on `llama`, `mistral3`, and `ministral3`.
//! - G9 & G10 (`optim_and_loop.rs`): `AdamW::wd_mults` 0-ULP invariance + Inkling 2 Loop LR & dropout.
//! - G11 (`dora_normed.rs`): `--dora` RMSNorm-followed projection warning & `--dora-skip-normed`.
//! - G17: Tied multimodal safetensors checkpoint export excludes stale `*.lm_head.weight`.

#[path = "../support/gemma4_safetensors.rs"]
pub(crate) mod g4st;
#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod dora_normed;
mod optim_and_loop;

use reference::rng::Rng;
use rustymetal::finetune::save_checkpoint;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::lora::{LoraAdapter, LoraConfig, Module};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::safetensors::{self, SafeTensors};
use rustymetal::{Array, Device};
use std::collections::HashMap;
use tmp_path::TmpPath;

pub(crate) fn mk_arr(seed: u64, shape: &[usize], scale: f32, center: f32, dev: Device) -> Array {
    let mut rng = Rng::new(seed);
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| center + rng.uniform(-scale, scale)).collect();
    Array::from_slice(&v, shape, dev).unwrap()
}

pub(crate) fn build_dense_model(
    seed: u64,
    layers: usize,
    qk_norm: bool,
    with_bias: bool,
    tied: bool,
    dev: Device,
) -> (Config, HashMap<String, Array>, LlamaModel) {
    build_dense_model_with_vocab(seed, layers, 32, qk_norm, with_bias, tied, dev)
}

fn build_dense_model_with_vocab(
    seed: u64,
    layers: usize,
    v: usize,
    qk_norm: bool,
    with_bias: bool,
    tied: bool,
    dev: Device,
) -> (Config, HashMap<String, Array>, LlamaModel) {
    let (d, h, hkv, hd, f) = (16usize, 2usize, 2usize, 8usize, 24usize);
    let cfg_json = format!(
        r#"{{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "{}",
            "hidden_size": {d},
            "num_hidden_layers": {layers},
            "num_attention_heads": {h},
            "num_key_value_heads": {hkv},
            "head_dim": {hd},
            "intermediate_size": {f},
            "vocab_size": {v},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": {tied}
        }}"#,
        if qk_norm { "qwen3" } else { "llama" }
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(seed);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.3, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.2, 0.0);
            if with_bias {
                put(format!("{p}.self_attn.{n}.bias"), &[d], 0.1, 0.0);
            }
        }
        if qk_norm {
            put(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
            put(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        }
        put(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.2, 0.0);
        if with_bias {
            put(format!("{p}.mlp.down_proj.bias"), &[d], 0.1, 0.0);
        }
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    if !tied {
        put("lm_head.weight".into(), &[v, d], 0.25, 0.0);
    }
    let m = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(arrays.clone()), dev).unwrap();
    (cfg, arrays, m)
}

fn f32_bytes(a: &Array) -> Vec<u8> {
    a.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn permute_f32_rows(a: &Array, heads: usize) -> Vec<u8> {
    let vals = a.to_vec().unwrap();
    let rows = a.shape()[0];
    let cols = a.shape()[1];
    let hd = rows / heads;
    let half = hd / 2;
    let mut out = vec![0.0f32; vals.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let dst = h * hd + 2 * i + j;
                let src = h * hd + j * half + i;
                out[dst * cols..(dst + 1) * cols].copy_from_slice(&vals[src * cols..(src + 1) * cols]);
            }
        }
    }
    out.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_arch_gguf(path: &std::path::Path, arch: &str, c: &Config, arrays: &HashMap<String, Array>) {
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.alignment".into(), Value::U32(32)),
        (format!("{arch}.block_count"), Value::U32(c.num_layers as u32)),
        (format!("{arch}.embedding_length"), Value::U32(c.hidden_size as u32)),
        (format!("{arch}.feed_forward_length"), Value::U32(c.intermediate_size as u32)),
        (format!("{arch}.attention.head_count"), Value::U32(c.num_heads as u32)),
        (format!("{arch}.attention.head_count_kv"), Value::U32(c.num_kv_heads as u32)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(c.rms_norm_eps)),
        (format!("{arch}.rope.freq_base"), Value::F32(c.rope_theta as f32)),
        (format!("{arch}.context_length"), Value::U32(256)),
    ];
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |gname: String, hf: &str, perm_heads: Option<usize>| {
        let a = arrays.get(hf).unwrap();
        let dims: Vec<usize> = a.shape().iter().copied().rev().collect();
        let bytes = match perm_heads {
            Some(nh) => permute_f32_rows(a, nh),
            None => f32_bytes(a),
        };
        tensors.push((gname, dims, bytes));
    };
    push("token_embd.weight".into(), "model.embed_tokens.weight", None);
    for i in 0..c.num_layers {
        let p = format!("model.layers.{i}");
        push(format!("blk.{i}.attn_norm.weight"), &format!("{p}.input_layernorm.weight"), None);
        push(format!("blk.{i}.ffn_norm.weight"), &format!("{p}.post_attention_layernorm.weight"), None);
        push(format!("blk.{i}.attn_q.weight"), &format!("{p}.self_attn.q_proj.weight"), Some(c.num_heads));
        push(format!("blk.{i}.attn_k.weight"), &format!("{p}.self_attn.k_proj.weight"), Some(c.num_kv_heads));
        push(format!("blk.{i}.attn_v.weight"), &format!("{p}.self_attn.v_proj.weight"), None);
        push(format!("blk.{i}.attn_output.weight"), &format!("{p}.self_attn.o_proj.weight"), None);
        push(format!("blk.{i}.ffn_gate.weight"), &format!("{p}.mlp.gate_proj.weight"), None);
        push(format!("blk.{i}.ffn_up.weight"), &format!("{p}.mlp.up_proj.weight"), None);
        push(format!("blk.{i}.ffn_down.weight"), &format!("{p}.mlp.down_proj.weight"), None);
    }
    push("output_norm.weight".into(), "model.norm.weight", None);
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|(name, dims, _)| TensorSpec { name: name.clone(), ty: GgmlType::F32, dims: dims.clone() })
        .collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, _, b) in &tensors {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

/// G5: GGUF LoRA Q/K RoPE un-permutation matches merged model (`< 1e-5` max abs logit diff) across
/// `llama`, `mistral3`, and `ministral3`.
#[test]
fn g5_gguf_lora_rope_unpermutation_parity_llama_mistral3_ministral3() {
    let dir = TmpPath::dir("rustymetal-g5-gguf-lora", "parity");
    let seq = [1u32, 5, 11, 19, 3, 7];
    let (cfg, base_arrays, base_model) = build_dense_model_with_vocab(505, 2, 704, false, false, true, Device::Cpu);
    let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 17, ..LoraConfig::default() };
    let mut ad = LoraAdapter::new(&base_model, lcfg).unwrap();
    let mut rng = Rng::new(77);
    let non_zero_params: Vec<Array> = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                let vals: Vec<f32> = (0..p.size()).map(|_| rng.uniform(-0.35, 0.35)).collect();
                Array::from_slice(&vals, p.shape(), p.device()).unwrap()
            } else {
                p.clone()
            }
        })
        .collect();
    ad.set_params(non_zero_params).unwrap();

    // Reference: merge adapter into a fresh copy of the dense model and convert via hf-to-gguf.
    let mut merged = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(base_arrays.clone()), Device::Cpu).unwrap();
    ad.merge_into(&mut merged, None).unwrap();
    let merged_logits = merged.forward(&seq, &mut merged.new_cache(), false).unwrap().to_vec().unwrap();

    let hf_dir = dir.join("merged-hf");
    std::fs::create_dir_all(&hf_dir).unwrap();
    let merged_cfg_json = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":24,"vocab_size":704,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
    std::fs::write(hf_dir.join("config.json"), merged_cfg_json).unwrap();
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::copy(fixtures.join("tokenizer_llama3.json"), hf_dir.join("tokenizer.json")).unwrap();
    std::fs::write(
        hf_dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<|begin_of_text|>","eos_token":"<|eot_id|>"}"#,
    )
    .unwrap();
    rustymetal::finetune::save_safetensors(&merged, &hf_dir).unwrap();
    let merged_gguf = dir.join("merged-llama.gguf");
    rustymetal::hf_to_gguf::convert_hf_dir(
        &hf_dir,
        &merged_gguf,
        &rustymetal::hf_to_gguf::ConvertOptions {
            pre_tokenizer: Some("llama-bpe".into()),
            ..rustymetal::hf_to_gguf::ConvertOptions::new(GgmlType::F32)
        },
    )
    .unwrap();
    let merged_gguf_model = Gguf::open(&merged_gguf, Device::Cpu).unwrap().load_model().unwrap();
    let merged_gguf_logits = merged_gguf_model.forward(&seq, &mut merged_gguf_model.new_cache(), false).unwrap().to_vec().unwrap();
    let hf_gguf_diff = merged_logits
        .iter()
        .zip(&merged_gguf_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(hf_gguf_diff < 1e-5, "merged hf-to-gguf diff {hf_gguf_diff} >= 1e-5");

    let mods = [
        (Module::Q, "attn_q", Some(cfg.num_heads)),
        (Module::K, "attn_k", Some(cfg.num_kv_heads)),
        (Module::V, "attn_v", None),
        (Module::O, "attn_output", None),
    ];

    for arch in ["llama", "mistral3", "ministral3"] {
        let base_gguf_path = dir.join(format!("base-{arch}.gguf"));
        write_arch_gguf(&base_gguf_path, arch, &cfg, &base_arrays);

        let lora_gguf_path = dir.join(format!("lora-{arch}.gguf"));
        let mut tensors = Vec::new();
        for i in 0..cfg.num_layers {
            for (m, gpart, perm_heads) in mods {
                let l = ad.get(i, m).unwrap();
                let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
                tensors.push((format!("blk.{i}.{gpart}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
                let b_bytes = match perm_heads {
                    Some(nh) => permute_f32_rows(&l.b, nh),
                    None => f32_bytes(&l.b),
                };
                tensors.push((format!("blk.{i}.{gpart}.weight.lora_b"), vec![r, fout], b_bytes));
            }
        }
        let md: Vec<(String, Value)> = vec![
            ("general.architecture".into(), Value::String(arch.into())),
            ("general.type".into(), Value::String("adapter".into())),
            ("adapter.type".into(), Value::String("lora".into())),
            ("adapter.lora.alpha".into(), Value::F32(4.0)),
        ];
        let specs: Vec<TensorSpec> = tensors
            .iter()
            .map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() })
            .collect();
        let mut w = GgufWriter::new(std::fs::File::create(&lora_gguf_path).unwrap(), &md, specs).unwrap();
        for (_, _, b) in &tensors {
            w.write_tensor(b).unwrap();
        }
        w.finish().unwrap();

        let mut g_model = Gguf::open(&base_gguf_path, Device::Cpu).unwrap().load_model().unwrap();
        let g_lora = LoraAdapter::load_gguf(&lora_gguf_path, &g_model).unwrap();
        g_model.adapter = Some(g_lora);
        let got_logits = g_model.forward(&seq, &mut g_model.new_cache(), false).unwrap().to_vec().unwrap();
        let max_diff = merged_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "G5 {arch}: GGUF LoRA vs merged logits max abs diff = {max_diff} (expected < 1e-5)"
        );

        // Non-vacuity check: unpermuted Q/K lora_b must disagree noticeably with merged_logits.
        let unperm_path = dir.join(format!("lora-unperm-{arch}.gguf"));
        let mut bad_tensors = Vec::new();
        for i in 0..cfg.num_layers {
            for (m, gpart, _) in mods {
                let l = ad.get(i, m).unwrap();
                let (r, fin, fout) = (l.a.shape()[0], l.a.shape()[1], l.b.shape()[0]);
                bad_tensors.push((format!("blk.{i}.{gpart}.weight.lora_a"), vec![fin, r], f32_bytes(&l.a)));
                bad_tensors.push((format!("blk.{i}.{gpart}.weight.lora_b"), vec![r, fout], f32_bytes(&l.b)));
            }
        }
        let bspecs: Vec<TensorSpec> = bad_tensors
            .iter()
            .map(|(n, dims, _)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: dims.clone() })
            .collect();
        let mut bw = GgufWriter::new(std::fs::File::create(&unperm_path).unwrap(), &md, bspecs).unwrap();
        for (_, _, b) in &bad_tensors {
            bw.write_tensor(b).unwrap();
        }
        bw.finish().unwrap();
        g_model.adapter = Some(LoraAdapter::load_gguf(&unperm_path, &g_model).unwrap());
        let bad_logits = g_model.forward(&seq, &mut g_model.new_cache(), false).unwrap().to_vec().unwrap();
        let bad_diff = merged_logits
            .iter()
            .zip(&bad_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bad_diff > 1e-3, "G5 {arch}: test is vacuous (unpermuted control diff = {bad_diff})");
    }
}

/// G17: Tied multimodal `save_checkpoint` omits stale `language_model.lm_head.weight` and
/// `lm_head.weight` passthrough tensors while preserving genuine non-decoder tensors (`model.visual.*`).
#[test]
fn g17_tied_multimodal_export_excludes_stale_lm_head_passthrough() {
    let dir = TmpPath::dir("rustymetal-g17", "tied-mm");
    let src_dir = dir.join("src");
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&src_dir).unwrap();
    let (v, d, h, hkv, hd, f) = (32usize, 16usize, 2usize, 2usize, 8usize, 24usize);
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {{
                "model_type": "qwen3_5_text",
                "hidden_size": {d},
                "num_hidden_layers": 1,
                "num_attention_heads": {h},
                "num_key_value_heads": {hkv},
                "head_dim": {hd},
                "intermediate_size": {f},
                "vocab_size": {v},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true,
                "layer_types": ["full_attention"],
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 4,
                "linear_num_value_heads": 2,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4
            }}
        }}"#
    );
    std::fs::write(src_dir.join("config.json"), &cfg_json).unwrap();

    let p = "model.language_model.";
    let owned: Vec<(String, Array)> = vec![
        (format!("{p}embed_tokens.weight"), mk_arr(1, &[v, d], 0.3, 0.0, Device::Cpu)),
        (format!("{p}layers.0.input_layernorm.weight"), mk_arr(2, &[d], 0.1, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.q_proj.weight"), mk_arr(3, &[2 * d, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.k_proj.weight"), mk_arr(4, &[d, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.v_proj.weight"), mk_arr(5, &[d, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.o_proj.weight"), mk_arr(6, &[d, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.q_norm.weight"), mk_arr(7, &[hd], 0.1, 0.0, Device::Cpu)),
        (format!("{p}layers.0.self_attn.k_norm.weight"), mk_arr(8, &[hd], 0.1, 0.0, Device::Cpu)),
        (format!("{p}layers.0.post_attention_layernorm.weight"), mk_arr(9, &[d], 0.1, 0.0, Device::Cpu)),
        (format!("{p}layers.0.mlp.gate_proj.weight"), mk_arr(10, &[f, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.mlp.up_proj.weight"), mk_arr(11, &[f, d], 0.2, 0.0, Device::Cpu)),
        (format!("{p}layers.0.mlp.down_proj.weight"), mk_arr(12, &[d, f], 0.2, 0.0, Device::Cpu)),
        (format!("{p}norm.weight"), mk_arr(13, &[d], 0.1, 0.0, Device::Cpu)),
        ("model.visual.patch_embed.weight".into(), mk_arr(14, &[4, 4], 0.2, 0.0, Device::Cpu)),
        ("language_model.lm_head.weight".into(), mk_arr(15, &[v, d], 0.2, 0.0, Device::Cpu)),
        ("lm_head.weight".into(), mk_arr(16, &[v, d], 0.2, 0.0, Device::Cpu)),
    ];
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(src_dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();

    let m = LlamaModel::load(&src_dir, Device::Cpu).unwrap();
    assert!(m.lm_head.is_none(), "expected tied lm_head");
    assert!(m.config.language_model_prefix, "expected multimodal language_model_prefix");
    save_checkpoint(&m, &src_dir, &out_dir).unwrap();

    let st = SafeTensors::open(out_dir.join("model.safetensors"), Device::Cpu).unwrap();
    let names: Vec<&str> = st.names().collect();
    assert!(names.contains(&"model.language_model.embed_tokens.weight"));
    assert!(names.contains(&"model.visual.patch_embed.weight"), "visual passthrough must stay: {names:?}");
    assert!(!names.contains(&"language_model.lm_head.weight"), "stale language_model.lm_head.weight leaked: {names:?}");
    assert!(!names.contains(&"lm_head.weight"), "stale lm_head.weight leaked: {names:?}");
}
