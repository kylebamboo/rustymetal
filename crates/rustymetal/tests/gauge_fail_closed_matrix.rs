#![allow(clippy::unwrap_used, clippy::expect_used)] // integration test
//! Regression matrix for `gauge-fixes-prune-imatrix-abliterate` (`G1-G4, G6-G8, G12-G16, G18`).

#[path = "support/tmp_path.rs"]
mod tmp_path;

use reference::rng::Rng;
use reference::rope::{exp_f64, ln_f64};
use rustymetal::abliterate::{
    DirectionBundle, DirectionConfig, DirectionFit, ExciseConfig, ExpertSelection, LayerDirection,
    NORM_PRESERVE_MAX_RATIO, NORM_PRESERVE_REL_FLOOR, ProjectionMode, SteerLayers,
    check_excise_supported, eval_chunked_ppl, excise_model, kl_divergence_logits, norm_f64,
    project_experts_left, project_weight_left, project_weight_right, refusal_token_log_mass,
};
use rustymetal::deepseek2::{DeepSeek2Config, DeepSeek2Extra};
use rustymetal::gemma4::{Gemma4Config, Gemma4Extra, resolve_gemma4_layer_topology};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::glm5::{Glm5Config, Glm5Extra};
use rustymetal::gpt_oss::{GptOssConfig, GptOssExtra};
use rustymetal::imatrix::{CollectOptions, collect_imatrix};
use rustymetal::moe::{V3RoutingConfig, route, route_v3};
use rustymetal::nemochonk::{
    DEFAULT_RELU_CLAMP, NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig, NemoChonkExtra,
    NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
};
use rustymetal::nemotron_h::{NemotronHConfig, NemotronHExtra, NhKind, NhMixer, relu_sq};
use rustymetal::nn::{Config, FeedForward, LlamaModel, Weights};
use rustymetal::prune::reap::{
    REAP_SCHEMA, ReapArtifact, ReapBlock, ReapCriterion, ReapCriterionMeta, ReapModelMeta,
    TokenWeight,
};
use rustymetal::prune::reap_collect::{
    ReapCollectOptions, ReapNormMode, accumulate_reap_step_t0, collect_reap_model,
    filter_valid_calibration_tokens,
};
use rustymetal::prune::reap_slice::{ReapSliceOptions, reap_slice_path};
use rustymetal::prune::safetensors_stream::StreamReader;
use rustymetal::prune::width_ridge::{
    WidthRidgeOptions, WidthTarget, select_saliency_columns_t0, width_ridge_dry_run_path,
    width_ridge_path,
};
use rustymetal::{Array, BinaryOp, Device, Dtype, Error, MatmulImpl, json};
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

fn f32b(vals: &[f32]) -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() }

fn write_gguf(path: &Path, meta: &[(&str, Value)], tensors: &[(&str, GgmlType, &[usize], &[u8])]) {
    let md: Vec<(String, Value)> = meta.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    let specs = tensors.iter().map(|(n, ty, d, _)| TensorSpec { name: (*n).into(), ty: *ty, dims: d.to_vec() }).collect();
    let mut w = GgufWriter::new(Vec::new(), &md, specs).unwrap();
    for (_, _, _, data) in tensors { w.write_tensor(data).unwrap(); }
    std::fs::write(path, w.finish().unwrap()).unwrap();
}

fn write_st(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let (mut h, mut off, mut body) = (String::from("{\"__metadata__\":{\"format\":\"pt\"}"), 0usize, Vec::new());
    for (name, dt, sh, bytes) in entries {
        let end = off + bytes.len();
        h.push_str(&format!(",\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":{sh:?},\"data_offsets\":[{off},{end}]}}"));
        body.extend_from_slice(bytes);
        off = end;
    }
    h.push('}');
    let hb = h.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + body.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(&body);
    std::fs::write(path, out).unwrap();
}

fn tiny_dense_model(dev: Device, dt: Dtype, tied: bool) -> LlamaModel {
    let (v, d, h, hkv, hd, f) = (32usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut r = Rng::new(5050);
    let mut arrays = HashMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product::<usize>()).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name.to_string(), Array::from_slice(&vals, shape, dev).unwrap().astype(dt));
    };
    add("model.embed_tokens.weight", &[v, d], 0.5, 0.0);
    if !tied { add("lm_head.weight", &[v, d], 0.5, 0.0); }
    for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
    }
    for (n, o, k) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
        add(&format!("model.layers.0.mlp.{n}.weight"), &[o, k], 0.25, 0.0);
    }
    add("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0);
    add("model.norm.weight", &[d], 0.1, 1.0);
    let text = format!(
        r#"{{"model_type":"llama","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":{tied}}}"#
    );
    LlamaModel::from_weights(Config::from_json(&json::parse(&text).unwrap()).unwrap(), &Weights::from_arrays(arrays), dev).unwrap()
}

fn tiny_moe_model(
    dev: Device, num_experts: usize, top_k: usize, v3_routing: V3RoutingConfig,
    exp_probs_b: Option<Vec<f32>>, sigmoid_pre_input: bool,
) -> LlamaModel {
    let (v, d, h, hkv, hd, mi) = (32usize, 16usize, 2usize, 2usize, 8usize, 16usize);
    let mut r = Rng::new(7171);
    let mut arrays = HashMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product::<usize>()).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name.to_string(), Array::from_slice(&vals, shape, dev).unwrap());
    };
    add("model.embed_tokens.weight", &[v, d], 0.5, 0.0);
    for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
    }
    add("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0);
    add("model.layers.0.mlp.gate.weight", &[num_experts, d], 0.5, 0.0);
    add("model.layers.0.mlp.switch_mlp.gate_proj.weight", &[num_experts, mi, d], 0.25, 0.0);
    add("model.layers.0.mlp.switch_mlp.up_proj.weight", &[num_experts, mi, d], 0.25, 0.0);
    add("model.layers.0.mlp.switch_mlp.down_proj.weight", &[num_experts, d, mi], 0.25, 0.0);
    add("model.norm.weight", &[d], 0.1, 1.0);
    let text = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{mi},"moe_intermediate_size":{mi},"num_experts":{num_experts},"num_experts_per_tok":{top_k},"norm_topk_prob":true,"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    );
    let mut m = LlamaModel::from_weights(Config::from_json(&json::parse(&text).unwrap()).unwrap(), &Weights::from_arrays(arrays), dev).unwrap();
    if let FeedForward::Moe(ref mut moe) = m.layers[0].mlp {
        moe.v3_routing = v3_routing;
        moe.sigmoid_pre_input = sigmoid_pre_input;
        moe.exp_probs_b = exp_probs_b.map(|b| Array::from_slice(&b, &[num_experts], dev).unwrap());
    }
    m
}

#[test]
fn g1_g8_imatrix_refuses_unsupported_architectures_fail_closed() {
    let opts = CollectOptions { chunk_size: 4, max_chunks: Some(1), process_output: false, datasets: vec![] };
    let tokens = [1u32, 2, 3, 4];

    let mut m_go = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    m_go.gpt_oss = Some(Box::new(GptOssExtra {
        config: GptOssConfig { sliding_window: 4, is_swa: vec![true], num_experts: 4, num_experts_per_tok: 2, expert_intermediate_size: 16 },
        layers: vec![],
    }));
    assert_eq!(collect_imatrix(&m_go, &tokens, &opts, |_, _| {}).unwrap_err(), Error::Unsupported("imatrix: gpt-oss models are not yet supported".into()));

    let ds_cfg = DeepSeek2Config { q_lora_rank: None, kv_lora_rank: 8, qk_nope_head_dim: 4, qk_rope_head_dim: 4, v_head_dim: 4, num_heads: 2, attn_scale: 0.35, rope_traditional: true, mistral4: false, exact_moe_down: false };
    let mut m_ds = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    m_ds.layers.clear();
    m_ds.deepseek2 = Some(Box::new(DeepSeek2Extra { config: ds_cfg.clone(), layers: vec![], mtp: None }));
    assert_eq!(collect_imatrix(&m_ds, &tokens, &opts, |_, _| {}).unwrap_err(), Error::Unsupported("imatrix: DeepSeek2 models are not yet supported".into()));

    let mut m_g5 = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    m_g5.layers.clear();
    m_g5.glm5 = Some(Box::new(Glm5Extra {
        config: Glm5Config {
            mla: ds_cfg, layer_types: vec![], hc_mult: 1, mhc_sinkhorn_iters: 20, index_num_heads: 0, index_head_dim: 0,
            index_rope_dim: 0, index_rope_traditional: false, index_rope_at_tail: false, index_k_norm_eps: 1e-6, index_weights_scale: 1.0,
            index_score_scale: 1.0, index_hadamard: false,
            index_topk: 0, index_kpool: 1, index_kpool_always_select_tail: false, index_share_for_mtp_iteration: false,
            index_share_groups: vec![], kda_num_k_heads: 0, kda_num_v_heads: 0, kda_head_k_dim: 0, kda_head_v_dim: 0, kda_conv_kernel: 0, mla_nope: false, loop_cfg: None,
        },
        layers: vec![], loop_gates: vec![], mtp: None,
    }));
    assert_eq!(collect_imatrix(&m_g5, &tokens, &opts, |_, _| {}).unwrap_err(), Error::Unsupported("imatrix: GLM-5 models are not yet supported".into()));

    let mut m_nh = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    m_nh.layers.clear();
    m_nh.nemotron_h = Some(Box::new(NemotronHExtra {
        config: NemotronHConfig { mamba: None, lfm2: None, kinds: vec![NhKind::Mlp], ff: vec![32], num_experts: 0, num_experts_per_tok: 0, norm_topk_prob: false, routed_scale: 1.0 },
        layers: vec![],
    }));
    assert_eq!(collect_imatrix(&m_nh, &tokens, &opts, |_, _| {}).unwrap_err(), Error::Unsupported("imatrix: Nemotron-H models are not yet supported".into()));

    let mut m_nc = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    m_nc.layers.clear();
    m_nc.nemochonk = Some(Box::new(NemoChonkExtra {
        config: NemoChonkConfig {
            num_streams: 3, blocks: vec![NemoChonkBlockSpec { is_gdp: true, ffn: Some(NemoChonkFfnKind::Dense(16)) }],
            gdp: NemoChonkGdpConfig { num_groups: 2, num_heads: 2, k_head_dim: 8, v_head_dim: 8, conv_kernel: 4, num_householder: 3, decay_min: None },
            dsa: NemoChonkDsaConfig { num_heads: 2, head_dim: 8, top_k: 4, norm_eps: 1e-6 },
            moe: NemoChonkMoeConfig { num_experts: 4, num_experts_per_tok: 2, latent_size: 8, shared_experts: 1, norm_topk_prob: true, routed_scale: 1.0, router_bias_space: "score".into(), relu_clamp: DEFAULT_RELU_CLAMP },
            unemb_logits_in_fp32: true,
        },
        head_read: [0.33; 3], layers: vec![], mtp: None,
    }));
    assert_eq!(collect_imatrix(&m_nc, &tokens, &opts, |_, _| {}).unwrap_err(), Error::Unsupported("imatrix: NemoChonk models are not yet supported".into()));
}

#[test]
fn g2_imatrix_uses_route_v3_and_matches_sparse_moe_forward() {
    let bias = vec![-10.0_f32, -10.0, 20.0, 25.0];
    let v3 = V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.5, n_group: 1, topk_group: 1 };
    let m_cpu = tiny_moe_model(Device::Cpu, 4, 2, v3.clone(), Some(bias.clone()), false);
    let m_gpu = tiny_moe_model(Device::Gpu, 4, 2, v3, Some(bias), false);
    let tokens = [1u32, 2, 3, 4, 5, 6];
    let opts = CollectOptions { chunk_size: tokens.len(), max_chunks: Some(1), process_output: true, datasets: vec![] };

    let im_cpu = collect_imatrix(&m_cpu, &tokens, &opts, |_, _| {}).unwrap();
    let im_gpu = collect_imatrix(&m_gpu, &tokens, &opts, |_, _| {}).unwrap();
    assert_eq!(im_cpu.entries, im_gpu.entries, "G2 imatrix V3 GPU == CPU bit-exact");

    let h_pre = m_cpu.pre_mlp_states_at(&tokens, &[0]).unwrap().remove(0);
    let FeedForward::Moe(ref moe) = m_cpu.layers[0].mlp else { panic!("expected MoE") };
    let logits = moe.router.forward_with(&h_pre, MatmulImpl::Exact).unwrap();
    let (idx_v3, _) = route_v3(&logits, moe.top_k, moe.norm_topk_prob, &moe.v3_routing, moe.exp_probs_b.as_ref(), Dtype::F32).unwrap();
    let (idx_plain, _) = route(&logits, moe.top_k, moe.norm_topk_prob, Dtype::F32).unwrap();
    let count_of = |idx: &Array| -> Vec<i64> {
        let mut c = vec![0i64; 4];
        for id in idx.to_bits().unwrap() { c[id as usize] += 1; }
        c
    };
    let expected = count_of(&idx_v3);
    assert_ne!(expected, count_of(&idx_plain), "fixture must distinguish route_v3 from plain route");
    assert_eq!(im_cpu.entries.get("blk.0.ffn_gate_exps.weight").unwrap().counts, expected);
    assert_eq!(expected, vec![0, 0, tokens.len() as i64, tokens.len() as i64]);
}

#[test]
fn g3_width_ridge_refuses_gemma4_ple_kv_sharing_and_nemochonk() {
    let work = TmpPath::dir("gauge-g3-wr", "root");
    let calib = work.join("calib.txt");
    std::fs::write(&calib, "hello world calibration text").unwrap();
    let opts = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    let g4_err = Error::Unsupported("width-ridge: Gemma 4 PLE / shared-KV models are not supported".into());
    let nc_err = Error::Unsupported("width-ridge: NemoChonk models are not supported".into());

    let g4_ple = work.join("gemma4-ple.gguf");
    write_gguf(&g4_ple, &[("general.architecture", Value::String("gemma4".into())), ("gemma4.block_count", Value::U32(2)), ("gemma4.embedding_length_per_layer_input", Value::U32(256))], &[]);
    assert_eq!(width_ridge_dry_run_path(&g4_ple, &calib, &opts).unwrap_err(), g4_err);

    let g4_skv = work.join("gemma4-skv.gguf");
    write_gguf(&g4_skv, &[("general.architecture", Value::String("gemma4".into())), ("gemma4.block_count", Value::U32(4)), ("gemma4.attention.shared_kv_layers", Value::U32(2))], &[]);
    assert_eq!(width_ridge_dry_run_path(&g4_skv, &calib, &opts).unwrap_err(), g4_err);

    let g4_hf = work.join("gemma4-ple-hf");
    std::fs::create_dir_all(&g4_hf).unwrap();
    std::fs::write(g4_hf.join("config.json"), r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","num_hidden_layers":4,"hidden_size_per_layer_input":256,"num_kv_shared_layers":2,"intermediate_size":512}}"#).unwrap();
    assert_eq!(width_ridge_dry_run_path(&g4_hf, &calib, &opts).unwrap_err(), g4_err);

    let nc_gguf = work.join("nemochonk.gguf");
    write_gguf(&nc_gguf, &[("general.architecture", Value::String("nemochonk".into())), ("nemochonk.block_count", Value::U32(2))], &[]);
    assert_eq!(width_ridge_dry_run_path(&nc_gguf, &calib, &opts).unwrap_err(), nc_err);

    let nc_hf = work.join("nemochonk-hf");
    std::fs::create_dir_all(&nc_hf).unwrap();
    std::fs::write(nc_hf.join("config.json"), r#"{"model_type":"nemochonk","num_hidden_layers":2,"intermediate_size":512}"#).unwrap();
    assert_eq!(width_ridge_dry_run_path(&nc_hf, &calib, &opts).unwrap_err(), nc_err);
}

#[test]
fn g7_width_ridge_post_norm_gain_weights_saliency_ranking() {
    let energy = [1.0_f64, 1.0_f64];
    let w_down = [2.0_f32, 0.0, 0.0, 1.0];
    let (keep_unw, _, sc_unw) = select_saliency_columns_t0(&energy, &w_down, 2, 2, 1, 1, 0, "down", None).unwrap();
    assert_eq!(keep_unw, vec![0]);
    assert!((sc_unw[0] - 4.0).abs() < 1e-12 && (sc_unw[1] - 1.0).abs() < 1e-12);

    let gain = [0.1_f64, 10.0_f64];
    let (keep_w, _, sc_w) = select_saliency_columns_t0(&energy, &w_down, 2, 2, 1, 1, 0, "down", Some(&gain)).unwrap();
    assert_eq!(keep_w, vec![1], "post_norm_gain must flip column ranking");
    assert!((sc_w[0] - 0.04).abs() < 1e-12 && (sc_w[1] - 100.0).abs() < 1e-12);
}

#[test]
fn g14_width_ridge_down_bias_eliminates_pruned_dc_mean_shift() {
    let work = TmpPath::dir("gauge-g14-bias", "root");
    let (gguf_in, gguf_out, calib) = (work.join("nh-biased.gguf"), work.join("nh-biased-pruned.gguf"), work.join("calib.txt"));
    let (v, d, old_ff, new_ff) = (64usize, 16usize, 512usize, 256usize);
    let mut r = Rng::new(9014);
    let mut mk = |n: usize, scale: f32, center: f32| -> Vec<f32> { (0..n).map(|_| center + r.uniform(-scale, scale)).collect() };
    let emb: Vec<f32> = mk(v * d, 0.5, 0.25).into_iter().map(|x| Dtype::BF16.load(Dtype::BF16.store(x))).collect();
    let (up_w, down_w, down_b, out_w) = (mk(old_ff * d, 0.25, 0.1), mk(d * old_ff, 0.08, 0.02), mk(d, 0.5, 0.1), mk(v * d, 0.2, 0.0));
    let ones = vec![1.0_f32; d];
    let chars: Vec<char> = ('a'..='z').chain('A'..='Z').chain('0'..='8').collect();
    let mut vocab: Vec<String> = vec!["<unk>".into(), "\u{2581}".into()];
    vocab.extend(chars.iter().map(|c| c.to_string()));
    assert_eq!(vocab.len(), v - 1);
    vocab.push("!".into());
    let calib_txt: String = (0..700).map(|t| chars[t % chars.len()]).collect();
    std::fs::write(&calib, &calib_txt).unwrap();

    write_gguf(
        &gguf_in,
        &[
            ("general.architecture", Value::String("nemotron_h".into())),
            ("nemotron_h.block_count", Value::U32(1)),
            ("nemotron_h.embedding_length", Value::U32(d as u32)),
            ("nemotron_h.feed_forward_length", Value::Array(ArrayValue::U32(vec![old_ff as u32]))),
            ("nemotron_h.attention.head_count", Value::Array(ArrayValue::U32(vec![2]))),
            ("nemotron_h.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0]))),
            ("nemotron_h.attention.key_length", Value::U32(8)),
            ("nemotron_h.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("nemotron_h.context_length", Value::U32(1024)),
            ("nemotron_h.ssm.inner_size", Value::U32(16)),
            ("nemotron_h.ssm.time_step_rank", Value::U32(2)),
            ("nemotron_h.ssm.state_size", Value::U32(8)),
            ("nemotron_h.ssm.group_count", Value::U32(1)),
            ("nemotron_h.ssm.conv_kernel", Value::U32(4)),
            ("tokenizer.ggml.model", Value::String("llama".into())),
            ("tokenizer.ggml.tokens", Value::Array(ArrayValue::String(vocab))),
            ("tokenizer.ggml.scores", Value::Array(ArrayValue::F32(vec![0.0; v]))),
            ("tokenizer.ggml.token_type", Value::Array(ArrayValue::I32(vec![1; v]))),
        ],
        &[
            ("token_embd.weight", GgmlType::F32, &[d, v], &f32b(&emb)),
            ("blk.0.attn_norm.weight", GgmlType::F32, &[d], &f32b(&ones)),
            ("blk.0.ffn_up.weight", GgmlType::F32, &[d, old_ff], &f32b(&up_w)),
            ("blk.0.ffn_down.weight", GgmlType::F32, &[old_ff, d], &f32b(&down_w)),
            ("blk.0.ffn_down.bias", GgmlType::F32, &[d], &f32b(&down_b)),
            ("output_norm.weight", GgmlType::F32, &[d], &f32b(&ones)),
            ("output.weight", GgmlType::F32, &[d, v], &f32b(&out_w)),
        ],
    );

    let mut opts = WidthRidgeOptions::new(WidthTarget::KeepDff(new_ff));
    opts.skip_preflight = true;
    let rep = width_ridge_path(&gguf_in, &gguf_out, &calib, Device::Cpu, &opts).unwrap();
    assert_eq!((rep.old_d_ff, rep.new_d_ff, rep.dense_layers_pruned), (old_ff, new_ff, 1));

    let g_orig = Gguf::open(&gguf_in, Device::Cpu).unwrap();
    let m_orig = g_orig.load_model().unwrap();
    let tok = rustymetal::tokenizer::Tokenizer::from_gguf(&g_orig).unwrap();
    let g_new = Gguf::open(&gguf_out, Device::Cpu).unwrap();
    let m_new = g_new.load_model().unwrap();
    let valid_ids = filter_valid_calibration_tokens(&tok, &tok.encode(&calib_txt, false).unwrap(), &[]);
    assert!(valid_ids.len() >= 640);

    let eval_mlp_mean = |m: &LlamaModel| -> Vec<f64> {
        let x0 = m.embed.forward(&valid_ids, Device::Cpu).unwrap();
        let nh = m.nemotron_h.as_ref().unwrap();
        let h_n = nh.layers[0].norm.forward(&x0).unwrap();
        let NhMixer::Mlp { ref up, ref down } = nh.layers[0].mixer else { panic!("expected ReluSq Mlp") };
        let z = relu_sq(&up.forward_with(&h_n, MatmulImpl::Exact).unwrap()).unwrap();
        let y = down.forward_with(&z, MatmulImpl::Exact).unwrap().to_vec().unwrap();
        let mut mean = vec![0.0_f64; d];
        for t in 0..valid_ids.len() {
            for c in 0..d { mean[c] += f64::from(y[t * d + c]); }
        }
        mean.iter_mut().for_each(|v| *v /= valid_ids.len() as f64);
        mean
    };
    let max_dc_err = reference::check::max_abs_diff_f64(&eval_mlp_mean(&m_orig), &eval_mlp_mean(&m_new));
    assert!(max_dc_err < 1e-5, "G14 down_bias must eliminate DC mean shift (max err = {max_dc_err:e})");
    assert_ne!(g_orig.raw_bytes("blk.0.ffn_down.bias").unwrap(), g_new.raw_bytes("blk.0.ffn_down.bias").unwrap());
}

#[test]
fn g4_g13_reap_slice_unnormalized_softmax_and_hf_router_biases() {
    let work = TmpPath::dir("gauge-g4-g13", "root");
    let reap_p = work.join("reap.json");
    let reap = ReapArtifact {
        schema: REAP_SCHEMA.into(),
        model: ReapModelMeta { arch: "qwen3_moe".into(), block_count: 1, expert_count: 4, expert_used_count: 2, hidden_size: 8 },
        total_tokens: 4,
        criterion_meta: ReapCriterionMeta { renormalize_router_weights: true, gemma4_single_scale: false, inkling2_loop_pass_norm: false, nemotron_h_latent_norm: false, token_weight: TokenWeight::None },
        blocks: vec![Some(ReapBlock { token_passes: 4, fire: vec![1; 4], wsum: vec![1.0, 9.0, 2.0, 8.0] })],
    };
    std::fs::write(&reap_p, reap.to_json_bytes().unwrap()).unwrap();

    let want_refusal = Error::Unsupported("reap-slice: unnormalized softmax router (norm_topk_prob == false) would inflate surviving expert weights after pruning; pass --allow-unnormalized-softmax to override".into());
    let opts_no = ReapSliceOptions { keep_experts: 2, criterion: ReapCriterion::ReapMean, top_k: Some(2), allow_unnormalized_softmax: false, on_tensor: None };

    // GGUF unnormalized softmax (`expert_weights_norm = false`) refused without opt-in
    let gguf_unnorm = work.join("qwen3-unnorm.gguf");
    write_gguf(
        &gguf_unnorm,
        &[("general.architecture", Value::String("qwen3moe".into())), ("qwen3moe.block_count", Value::U32(1)), ("qwen3moe.expert_count", Value::U32(4)), ("qwen3moe.expert_used_count", Value::U32(2)), ("qwen3moe.expert_weights_norm", Value::Bool(false))],
        &[("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[8, 4], &f32b(&[1.0; 32])), ("blk.0.ffn_down_exps.weight", GgmlType::F32, &[4, 8, 4], &f32b(&[1.0; 128]))],
    );
    let gguf_out = work.join("qwen3-unnorm-out.gguf");
    assert_eq!(reap_slice_path(&gguf_unnorm, &reap_p, &gguf_out, &opts_no).unwrap_err(), want_refusal);
    assert!(!gguf_out.exists());

    // CLI `--allow-unnormalized-softmax` succeeds and emits loud stderr warning
    let cli = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["prune", "reap-slice", "--input", gguf_unnorm.to_str().unwrap(), "--reap", reap_p.to_str().unwrap(), "--output", gguf_out.to_str().unwrap(), "--keep-experts", "2", "--allow-unnormalized-softmax"])
        .output().unwrap();
    assert!(cli.status.success(), "{}", String::from_utf8_lossy(&cli.stderr));
    let stderr = String::from_utf8_lossy(&cli.stderr);
    assert!(stderr.contains("WARNING") && stderr.contains("--allow-unnormalized-softmax"), "{stderr}");

    // GGUF `mistral4` with absent `mistral4.expert_weights_norm` defaults to unnormalized softmax (`Arch::DeepSeek2`)
    let gguf_m4 = work.join("mistral4-unnorm.gguf");
    write_gguf(
        &gguf_m4,
        &[("general.architecture", Value::String("mistral4".into())), ("mistral4.block_count", Value::U32(1)), ("mistral4.expert_count", Value::U32(4)), ("mistral4.expert_used_count", Value::U32(2))],
        &[("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[8, 4], &f32b(&[1.0; 32])), ("blk.0.ffn_down_exps.weight", GgmlType::F32, &[4, 8, 4], &f32b(&[1.0; 128]))],
    );
    let gguf_m4_out = work.join("mistral4-unnorm-out.gguf");
    assert_eq!(reap_slice_path(&gguf_m4, &reap_p, &gguf_m4_out, &opts_no).unwrap_err(), want_refusal);
    assert!(!gguf_m4_out.exists());
    reap_slice_path(&gguf_m4, &reap_p, &gguf_m4_out, &ReapSliceOptions { allow_unnormalized_softmax: true, ..opts_no.clone() }).unwrap();

    // HF unnormalized softmax (absent `norm_topk_prob` on `qwen3_moe` defaults to false) refused without opt-in
    let hf_unnorm = work.join("hf-unnorm");
    std::fs::create_dir_all(&hf_unnorm).unwrap();
    std::fs::write(hf_unnorm.join("config.json"), r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"num_experts":4,"num_experts_per_tok":2}"#).unwrap();
    write_st(&hf_unnorm.join("model.safetensors"), &[("model.layers.0.mlp.gate.weight", "F32", &[4, 8], &f32b(&[1.0; 32])), ("model.layers.0.mlp.experts.down_proj", "F32", &[4, 8, 4], &f32b(&[1.0; 128]))]);
    let hf_unnorm_out = work.join("hf-unnorm-out");
    assert_eq!(reap_slice_path(&hf_unnorm, &reap_p, &hf_unnorm_out, &opts_no).unwrap_err(), want_refusal);
    reap_slice_path(&hf_unnorm, &reap_p, &hf_unnorm_out, &ReapSliceOptions { allow_unnormalized_softmax: true, ..opts_no.clone() }).unwrap();

    // G13: HF `router_biases` and `exp_probs_b` sliced along axis 0 (sigmoid router allowed without override)
    let hf_rb = work.join("hf-router-biases");
    std::fs::create_dir_all(&hf_rb).unwrap();
    std::fs::write(hf_rb.join("config.json"), r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"num_experts":4,"num_experts_per_tok":2,"scoring_func":"sigmoid","norm_topk_prob":false}"#).unwrap();
    write_st(&hf_rb.join("model.safetensors"), &[
        ("model.layers.0.mlp.gate.weight", "F32", &[4, 8], &f32b(&[1.0; 32])),
        ("model.layers.0.mlp.experts.down_proj", "F32", &[4, 8, 4], &f32b(&[1.0; 128])),
        ("model.layers.0.router_biases", "F32", &[4], &f32b(&[10.0, 20.0, 30.0, 40.0])),
        ("model.layers.0.exp_probs_b", "F32", &[4], &f32b(&[1.0, 2.0, 3.0, 4.0])),
    ]);
    let hf_rb_out = work.join("hf-router-biases-out");
    reap_slice_path(&hf_rb, &reap_p, &hf_rb_out, &opts_no).unwrap();
    let rdr = StreamReader::open(hf_rb_out.join("model.safetensors")).unwrap();
    assert_eq!(rdr.info("model.layers.0.router_biases").unwrap().shape, vec![2]);
    assert_eq!(rdr.info("model.layers.0.exp_probs_b").unwrap().shape, vec![2]);
    let st_out = rustymetal::safetensors::SafeTensors::open(hf_rb_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(st_out.get("model.layers.0.router_biases").unwrap().to_vec().unwrap(), vec![20.0, 40.0]);
    assert_eq!(st_out.get("model.layers.0.exp_probs_b").unwrap().to_vec().unwrap(), vec![2.0, 4.0]);

    // Bad rank (2-D `router_biases`) fails closed
    let hf_bad = work.join("hf-rb-bad");
    std::fs::create_dir_all(&hf_bad).unwrap();
    std::fs::write(hf_bad.join("config.json"), r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"num_experts":4,"num_experts_per_tok":2,"scoring_func":"sigmoid"}"#).unwrap();
    write_st(&hf_bad.join("model.safetensors"), &[
        ("model.layers.0.mlp.gate.weight", "F32", &[4, 8], &f32b(&[1.0; 32])),
        ("model.layers.0.mlp.experts.down_proj", "F32", &[4, 8, 4], &f32b(&[1.0; 128])),
        ("model.layers.0.router_biases", "F32", &[4, 2], &f32b(&[1.0; 8])),
    ]);
    let err = reap_slice_path(&hf_bad, &reap_p, &work.join("hf-rb-bad-out"), &opts_no).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("unrecognized expert tensor")), "{err}");
}

#[test]
fn g16_reap_collect_sigmoid_pre_input_uses_unit_weights_for_topk_gt_1() {
    let m = tiny_moe_model(Device::Cpu, 4, 2, V3RoutingConfig::default(), None, true);
    let tokens = [1u32, 2, 3, 4];
    let blk = collect_reap_model(&m, &tokens, &ReapCollectOptions::default()).unwrap().blocks[0].clone().unwrap();

    let h_pre = m.pre_mlp_states_at(&tokens, &[0]).unwrap().remove(0);
    let FeedForward::Moe(ref moe) = m.layers[0].mlp else { panic!("expected MoE") };
    let (t, d) = (tokens.len(), m.config.hidden_size);
    let l32 = moe.router.forward_with(&h_pre, MatmulImpl::Exact).unwrap().try_astype(Dtype::F32).unwrap();
    let idx = l32.try_top_k(2).unwrap();
    let w_fwd = rustymetal::moe::sigmoid(&l32.try_gather_last(&idx).unwrap(), Dtype::F32).unwrap();
    let hb = h_pre.try_reshape(&[t, 1, d]).unwrap().try_broadcast_to(&[t, 2, d]).unwrap()
        .try_binary(&w_fwd.try_reshape(&[t, 2, 1]).unwrap(), BinaryOp::Mul).unwrap();
    let a = Array::try_swiglu(&moe.gate.forward_with(&hb, &idx, MatmulImpl::Exact).unwrap(), &moe.up.forward_with(&hb, &idx, MatmulImpl::Exact).unwrap()).unwrap();
    let y = moe.down.forward_with(&a, &idx, MatmulImpl::Exact).unwrap();

    let (idx_u32, y_f32) = (idx.to_bits().unwrap(), y.to_vec().unwrap());
    let mut expected = ReapBlock::new_zeroed(4);
    accumulate_reap_step_t0(&mut expected, 0, 0, t, 2, d, 4, &idx_u32, &vec![1.0_f32; t * 2], &y_f32, None, ReapNormMode::None).unwrap();
    assert_eq!((blk.fire, &blk.wsum), (expected.fire, &expected.wsum));

    let w_vec = w_fwd.to_vec().unwrap();
    let mut w_norm = vec![0.0_f32; t * 2];
    for i in 0..t {
        let sum = w_vec[2 * i] + w_vec[2 * i + 1] + 1e-20_f32;
        w_norm[2 * i] = w_vec[2 * i] / sum;
        w_norm[2 * i + 1] = w_vec[2 * i + 1] / sum;
    }
    let mut old_buggy = ReapBlock::new_zeroed(4);
    accumulate_reap_step_t0(&mut old_buggy, 0, 0, t, 2, d, 4, &idx_u32, &w_norm, &y_f32, None, ReapNormMode::None).unwrap();
    assert_ne!(blk.wsum, old_buggy.wsum);
}

#[test]
fn g6_abliterate_rescale_norms_bounds_dense_and_moe() {
    assert_eq!(NORM_PRESERVE_REL_FLOOR, 0.2_f32);
    assert_eq!(NORM_PRESERVE_MAX_RATIO, 2.0_f32);
    let c1 = (1.0_f64 - 0.18_f64 * 0.18).sqrt() as f32;
    let c2 = (1.0_f64 - 0.20_f64 * 0.20).sqrt() as f32;
    let c3 = (1.0_f64 - 0.25_f64 * 0.25).sqrt() as f32;
    let w_data = [
        1.0_f32, c1, c2, c3, 0.6,
        0.0, 0.18, 0.20, 0.25, 0.8,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let d_data = [1.0_f32, 0.0, 0.0, 0.0];
    let (wg, wc) = (Array::from_slice(&w_data, &[4, 5], Device::Gpu).unwrap(), Array::from_slice(&w_data, &[4, 5], Device::Cpu).unwrap());
    let (dg, dc) = (Array::from_slice(&d_data, &[4], Device::Gpu).unwrap(), Array::from_slice(&d_data, &[4], Device::Cpu).unwrap());

    let og = project_weight_left(&wg, &dg, 1.0, ProjectionMode::NormPreserving).unwrap();
    let oc = project_weight_left(&wc, &dc, 1.0, ProjectionMode::NormPreserving).unwrap();
    assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap(), "G6 dense GPU == CPU 0-ULP");

    let out = oc.to_vec().unwrap();
    let col_norm = |col: usize| norm_f64(&(0..4).map(|r| f64::from(out[r * 5 + col])).collect::<Vec<_>>());
    assert!(col_norm(0) < 1e-6);
    assert!((col_norm(1) - 0.18).abs() < 1e-6, "0.18 <= 0.2 must skip rescale");
    assert!((col_norm(2) - 0.20).abs() < 1e-6, "0.20 <= 0.2 must skip rescale");
    assert!((col_norm(3) - 0.50).abs() < 1e-6, "0.25 must clamp ratio at 2.0 -> 0.50");
    assert!((col_norm(4) - 1.00).abs() < 1e-6, "0.80 must preserve norm 1.0");

    let e_data = [w_data.as_slice(), w_data.as_slice()].concat();
    let (eg, ec) = (Array::from_slice(&e_data, &[2, 4, 5], Device::Gpu).unwrap(), Array::from_slice(&e_data, &[2, 4, 5], Device::Cpu).unwrap());
    let moe_g = project_experts_left(&eg, &dg, &[true, false], 1.0, ProjectionMode::NormPreserving).unwrap();
    let moe_c = project_experts_left(&ec, &dc, &[true, false], 1.0, ProjectionMode::NormPreserving).unwrap();
    assert_eq!(moe_g.to_bits().unwrap(), moe_c.to_bits().unwrap(), "G6 MoE GPU == CPU 0-ULP");
    assert_eq!(moe_c.try_slice(0, 0, 1).unwrap().try_reshape(&[4, 5]).unwrap().to_bits().unwrap(), oc.to_bits().unwrap());
}

#[test]
fn g12_g15_abliterate_gemma4_refusal_and_tied_embed_guard_forces_standard() {
    let d = 16usize;
    let dir: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let bundle = DirectionBundle {
        hidden_size: d,
        layers: vec![LayerDirection {
            layer: 0,
            fit: DirectionFit {
                d, rank: 1, n_harmful: 1, n_harmless: 1, config: DirectionConfig::default(),
                dir: dir.clone(), basis: dir, raw_norm: 1.0, harmless_cosine: 0.0, cohens_d: 2.0,
                mean_proj_harmful: 1.0, mean_proj_harmless: -1.0,
            },
        }],
    };

    let mut m_g4 = tiny_dense_model(Device::Cpu, Dtype::F32, false);
    let g4_cfg = Gemma4Config {
        sliding_window: 4, is_swa: vec![false], head_dim_global: 8, head_dim_swa: 8, num_kv_heads_per_layer: vec![2],
        rope_freq_base_global: 10000.0, rope_freq_base_swa: 10000.0, final_logit_softcapping: 30.0, num_experts: 0,
        num_experts_per_tok: 0, expert_intermediate_size: 0, hidden_size_per_layer_input: 0, vocab_size_per_layer_input: 0,
        num_kv_shared_layers: 0, use_double_wide_mlp: false,
    };
    let topo = resolve_gemma4_layer_topology(&g4_cfg, 1, 32, &[]).unwrap();
    m_g4.gemma4 = Some(Box::new(Gemma4Extra { config: g4_cfg, topology: topo, ple: None, rope_freqs_global: None, layers: vec![] }));
    let embed_only = ExciseConfig {
        target: SteerLayers::Single(0), mode: ProjectionMode::NormPreserving, alpha: 1.0,
        include_attn_out: false, include_mlp_down: false, include_embed: true, allow_tied_embed: true,
        project_bias: false, moe_experts: ExpertSelection::None,
    };
    assert_eq!(check_excise_supported(&m_g4, &embed_only).unwrap_err(), Error::Unsupported("excise_model is not supported on Gemma 4 models".into()));

    let mut m_tied = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    let tied_no = ExciseConfig { allow_tied_embed: false, ..embed_only.clone() };
    assert_eq!(
        check_excise_supported(&m_tied, &tied_no).unwrap_err(),
        Error::Unsupported("excise_model --include-embed on tied embeddings would also mutate lm_head; pass --allow-tied-embed to opt in (forces standard projection mode on embed_tokens)".into())
    );

    let all_toks: Vec<u32> = (0..m_tied.config.vocab_size as u32).collect();
    let orig_tied = m_tied.embed.forward(&all_toks, Device::Cpu).unwrap();
    let dir_arr = DirectionBundle::basis_array(&bundle.layers[0].fit, Device::Cpu).unwrap();
    let expected_std = project_weight_right(&orig_tied, &dir_arr, 1.0, ProjectionMode::Standard).unwrap();
    let expected_np = project_weight_right(&orig_tied, &dir_arr, 1.0, ProjectionMode::NormPreserving).unwrap();
    assert_ne!(expected_std.to_bits().unwrap(), expected_np.to_bits().unwrap());

    assert!(excise_model(&mut m_tied, &bundle, &embed_only).unwrap().embed_modified);
    assert_eq!(m_tied.embed.forward(&all_toks, Device::Cpu).unwrap().to_bits().unwrap(), expected_std.to_bits().unwrap());

    let mut m_untied = tiny_dense_model(Device::Cpu, Dtype::F32, false);
    let orig_untied = m_untied.embed.forward(&all_toks, Device::Cpu).unwrap();
    let want_untied_np = project_weight_right(&orig_untied, &dir_arr, 1.0, ProjectionMode::NormPreserving).unwrap();
    excise_model(&mut m_untied, &bundle, &tied_no).unwrap();
    assert_eq!(m_untied.embed.forward(&all_toks, Device::Cpu).unwrap().to_bits().unwrap(), want_untied_np.to_bits().unwrap());
}

#[test]
fn g18_abliterate_kl_and_verify_match_t0_reference_rope_bit_exact() {
    let p_logits = [-2.3_f32, 0.7, 3.1, -0.4, 1.9, -4.5, 0.0, 2.2];
    let q_logits = [-1.8_f32, 1.2, 2.5, -0.9, 2.1, -3.9, 0.3, 1.7];
    let log_softmax_t0 = |xs: &[f32]| -> Vec<f64> {
        let mut max_v = f64::NEG_INFINITY;
        for &x in xs {
            assert!(x.is_finite(), "non-finite logit {x}");
            if f64::from(x) > max_v { max_v = f64::from(x); }
        }
        let lse = max_v + ln_f64(xs.iter().map(|&x| exp_f64(f64::from(x) - max_v)).sum());
        xs.iter().map(|&x| f64::from(x) - lse).collect()
    };
    let (lp, lq) = (log_softmax_t0(&p_logits), log_softmax_t0(&q_logits));
    let mut kl_ref = 0.0_f64;
    for i in 0..lp.len() {
        let p = exp_f64(lp[i]);
        if p > 0.0 { kl_ref += p * (lp[i] - lq[i]); }
    }
    assert_eq!(kl_divergence_logits(&p_logits, &q_logits).unwrap().to_bits(), kl_ref.max(0.0).to_bits());

    let mut max_v = f64::NEG_INFINITY;
    for &x in &p_logits {
        assert!(x.is_finite(), "non-finite logit {x}");
        if f64::from(x) > max_v { max_v = f64::from(x); }
    }
    let lse = max_v + ln_f64(p_logits.iter().map(|&x| exp_f64(f64::from(x) - max_v)).sum());
    let mass = exp_f64(f64::from(p_logits[1]) - lse) + exp_f64(f64::from(p_logits[3]) - lse) + exp_f64(f64::from(p_logits[7]) - lse);
    assert_eq!(refusal_token_log_mass(&p_logits, &[1, 3, 7]).unwrap().to_bits(), ln_f64(mass).to_bits());

    let m = tiny_dense_model(Device::Cpu, Dtype::F32, true);
    let ppl = eval_chunked_ppl(&m, &[1, 2, 3, 4, 5, 6], 6).unwrap();
    assert_eq!(ppl.ppl.to_bits(), exp_f64(ppl.mean_nll).to_bits());
}
