#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::profile_key::TrainProfileKeyInputs;
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::lora::{LoraAdapter, LoraConfig};
use crate::nn::{Config, LlamaModel, Weights};
use crate::preflight::Facts;
use crate::{Array, Device, Dtype, json, safetensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rmx-train-probe-adm-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn mib(n: u64) -> u64 {
    n << 20
}

pub(super) fn gib(n: u64) -> u64 {
    n << 30
}

pub(super) fn facts_with_wired(wired_bytes: u64) -> Facts {
    Facts {
        gpu: "Apple M3 Ultra".into(),
        recommended_working_set: wired_bytes,
        physical_memory: Some(wired_bytes.saturating_mul(2)),
        wired_limit_mb: Some(wired_bytes >> 20),
        wired_limit_bytes: Some(wired_bytes),
        reclaimable_bytes: Some(wired_bytes.saturating_mul(2)),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    }
}

pub(super) fn tiny_qwen3_model(layers: usize, with_lm_head: bool) -> LlamaModel {
    tiny_qwen3_model_on(layers, with_lm_head, Device::Cpu)
}

pub(crate) fn tiny_qwen3_model_on(layers: usize, with_lm_head: bool, dev: Device) -> LlamaModel {
    let (v, d, inter) = (32usize, 16usize, 32usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(
            name,
            Array::from_slice(&vec![val; n], shape, dev)
                .unwrap()
                .try_astype(Dtype::BF16)
                .unwrap(),
        );
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.1);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.1);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[8], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[8], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap();
    let mut lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    if with_lm_head {
        lcfg = lcfg.with_lm_head();
    }
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    m
}

pub(super) fn base_key_inputs(dpo_seq_widths: Option<(usize, usize)>, max_seq_len: usize) -> TrainProfileKeyInputs {
    TrainProfileKeyInputs {
        rustymetal_git_sha: "abc1234".into(),
        trainer: "dpo-train".into(),
        loss_and_ref_policy: "Dpo:ref_cache=1".into(),
        gpu_device_signature: "M3U;80;84;24A".into(),
        model_arch_fingerprint: "v1:fam=qwen3:L=2".into(),
        model_header_sample_sha256: "a".repeat(64),
        wsp_patch_digest: None,
        offload_mode: "none".into(),
        map_weight_files: true,
        adapter_and_kernel_flags: "r=2".into(),
        max_seq_len,
        dpo_seq_widths,
        dynamic_ntk_cap: None,
        budget_bytes: gib(8),
        pinned_batch: None,
        accum: 1,
        ema_footprint: None,
        riemannion: None,
    }
}

pub(super) fn write_tiny_f32_qwen3_gguf(path: &Path) {
    let (n_layers, d, im, h, hd, vocab) = (2usize, 16usize, 32usize, 2usize, 8usize, 32usize);
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layers as u32)),
        ("qwen3.context_length".into(), Value::U32(128)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(im as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(h as u32)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(h as u32)),
        ("qwen3.attention.key_length".into(), Value::U32(hd as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(10_000.0)),
        ("qwen3.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        let bytes = val.to_le_bytes().repeat(n);
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
    };
    add("token_embd.weight".into(), vec![d, vocab], 0.1);
    add("output_norm.weight".into(), vec![d], 1.0);
    add("output.weight".into(), vec![d, vocab], 0.1);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), vec![d], 1.0);
        add(p("attn_q.weight"), vec![d, d], 0.1);
        add(p("attn_k.weight"), vec![d, d], 0.1);
        add(p("attn_v.weight"), vec![d, d], 0.1);
        add(p("attn_output.weight"), vec![d, d], 0.1);
        add(p("attn_q_norm.weight"), vec![hd], 1.0);
        add(p("attn_k_norm.weight"), vec![hd], 1.0);
        add(p("ffn_norm.weight"), vec![d], 1.0);
        add(p("ffn_gate.weight"), vec![d, im], 0.1);
        add(p("ffn_up.weight"), vec![d, im], 0.1);
        add(p("ffn_down.weight"), vec![im, d], 0.1);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

pub(super) fn write_gemma4_gguf_array_meta(path: &Path) {
    let (n_layers, d, im, eff, h, hd_glo, hd_swa, swa_w, vocab) =
        (4usize, 16usize, 24usize, 12usize, 2usize, 16usize, 8usize, 4usize, 32usize);
    let is_swa = reference::muse::swa_pattern_from_period(n_layers, 3);
    assert_eq!(is_swa, vec![true, true, false, true]);
    let hkv_per_layer: Vec<u64> = vec![2, 2, 1, 2];
    let ffn_per_layer: Vec<u64> = vec![im as u64; n_layers];
    let eff_per_layer: Vec<u64> = vec![eff as u64; n_layers];
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(128)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::Array(ArrayValue::U64(ffn_per_layer))),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U64(hkv_per_layer.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.dimension_count".into(), Value::U32(hd_glo as u32)),
        ("gemma4.rope.dimension_count_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(swa_w as u32)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::U32(3)),
        ("gemma4.expert_count".into(), Value::U32(4)),
        ("gemma4.expert_used_count".into(), Value::U32(2)),
        ("gemma4.expert_feed_forward_length".into(), Value::Array(ArrayValue::U64(eff_per_layer))),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        let bytes = match ty {
            GgmlType::F32 => val.to_le_bytes().repeat(n),
            GgmlType::BF16 => reference::fp::f32_to_bf16(val).to_le_bytes().repeat(n),
            _ => unreachable!(),
        };
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.1);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], 1.0);
    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.1);
        add(p("attn_k.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.1);
        if swa {
            add(p("attn_v.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.1);
        }
        add(p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.1);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, im], 0.1);
        add(p("ffn_up.weight"), GgmlType::BF16, vec![d, im], 0.1);
        add(p("ffn_down.weight"), GgmlType::BF16, vec![im, d], 0.1);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, 4], 0.1);
        add(p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_up_exps.weight"), GgmlType::BF16, vec![d, 2 * eff, 4], 0.1);
        add(p("ffn_down_exps.weight"), GgmlType::BF16, vec![eff, d, 4], 0.1);
        add(p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

/// Write a tiny 2-layer loadable HF Gemma 4 SafeTensors directory (layer 0 SWA + layer 1
/// forced-Global `attention_k_eq_v`, parallel Dense + 4-expert MoE, untied `lm_head`).
pub(super) fn write_tiny_hf_gemma4_dir(dir: &Path) {
    let (d, h, hkv_s, hkv_g, hd_s, hd_g, f_dim, i_moe, e, top_k, v) =
        (32usize, 4usize, 2usize, 1usize, 8usize, 16usize, 32usize, 16usize, 4usize, 2usize, 64usize);
    std::fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "text_config": {{"model_type":"gemma4_text",
    "hidden_size": {d}, "num_hidden_layers": 2, "num_attention_heads": {h},
    "num_key_value_heads": {hkv_s}, "head_dim": {hd_s}, "global_head_dim": {hd_g},
    "num_global_key_value_heads": {hkv_g}, "attention_k_eq_v": true,
    "intermediate_size": {f_dim}, "moe_intermediate_size": {i_moe}, "num_experts": {e},
    "top_k_experts": {top_k}, "enable_moe_block": true, "vocab_size": {v},
    "rms_norm_eps": 1e-06, "sliding_window": 4, "tie_word_embeddings": false,
    "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": 30.0,
    "layer_types": ["sliding_attention", "sliding_attention"],
    "rope_parameters": {{
      "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
      "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
    }}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let prefix = "model.language_model.";
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], val: f32, dt: Dtype| {
        let n: usize = shape.iter().product();
        let a = Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap();
        let a = if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() };
        ts.push((name, a));
    };
    add(format!("{prefix}embed_tokens.weight"), &[v, d], 0.1, Dtype::BF16);
    for i in 0..2 {
        let l = format!("{prefix}layers.{i}");
        let (hd, hkv, has_v) = if i == 0 { (hd_s, hkv_s, true) } else { (hd_g, hkv_g, false) };
        add(format!("{l}.self_attn.q_proj.weight"), &[h * hd, d], 0.1, Dtype::BF16);
        add(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.1, Dtype::BF16);
        if has_v {
            add(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.1, Dtype::BF16);
        }
        add(format!("{l}.self_attn.o_proj.weight"), &[d, h * hd], 0.1, Dtype::BF16);
        add(format!("{l}.self_attn.q_norm.weight"), &[hd], 1.0, Dtype::BF16);
        add(format!("{l}.self_attn.k_norm.weight"), &[hd], 1.0, Dtype::BF16);
        add(format!("{l}.input_layernorm.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.post_attention_layernorm.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.pre_feedforward_layernorm.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.post_feedforward_layernorm.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.mlp.gate_proj.weight"), &[f_dim, d], 0.1, Dtype::BF16);
        add(format!("{l}.mlp.up_proj.weight"), &[f_dim, d], 0.1, Dtype::BF16);
        add(format!("{l}.mlp.down_proj.weight"), &[d, f_dim], 0.1, Dtype::BF16);
        add(format!("{l}.layer_scalar"), &[1], 1.0, Dtype::F32);
        add(format!("{l}.router.proj.weight"), &[e, d], 0.1, Dtype::F32);
        add(format!("{l}.router.scale"), &[d], 1.0, Dtype::F32);
        add(format!("{l}.router.per_expert_scale"), &[e], 1.0, Dtype::F32);
        add(format!("{l}.experts.gate_up_proj"), &[e, 2 * i_moe, d], 0.1, Dtype::BF16);
        add(format!("{l}.experts.down_proj"), &[e, d, i_moe], 0.1, Dtype::BF16);
        add(format!("{l}.pre_feedforward_layernorm_2.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.post_feedforward_layernorm_1.weight"), &[d], 1.0, Dtype::BF16);
        add(format!("{l}.post_feedforward_layernorm_2.weight"), &[d], 1.0, Dtype::BF16);
    }
    add(format!("{prefix}norm.weight"), &[d], 1.0, Dtype::BF16);
    add("lm_head.weight".into(), &[v, d], 0.1, Dtype::BF16);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

/// Write a tiny header-only GGUF (zero tensors) with an arbitrary `block_count` and optional
/// `sliding_window` to test header-only layer-count bounds without allocating real tensors.
pub(super) fn write_header_only_gguf(path: &Path, arch: &str, block_count: u32, sliding_window: Option<u32>) {
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(block_count)),
        (format!("{arch}.embedding_length"), Value::U32(32)),
        (format!("{arch}.attention.head_count"), Value::U32(2)),
        (format!("{arch}.vocab_size"), Value::U32(64)),
    ];
    if let Some(sw) = sliding_window {
        md.push((format!("{arch}.attention.sliding_window"), Value::U32(sw)));
    }
    let f = std::fs::File::create(path).unwrap();
    let w = GgufWriter::new(f, &md, vec![]).unwrap();
    w.finish().unwrap();
}
