#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::json::{self, Json};
use rustymetal::lora::LoraAdapter;
use rustymetal::nn::LlamaModel;
use rustymetal::serve::fuse_adapter::{
    apply_fuse_adapter, compute_fused_adapter_summary, validate_router_fuse_startup,
};
use rustymetal::serve::{
    ModelEntryConfig, PersistConfig, PreloadedModel, RouterConfig, RouterShutdownHandle,
    ServeConfig, ShutdownHandle, parse_router_config_json, serve_router_preloaded,
    serve_router_with_listener, serve_with_listener,
};
use rustymetal::sha256::Sha256;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode, safetensors};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::symlink;
use std::path::Path;
use std::sync::mpsc;

const V: usize = 64;
const D: usize = 32;
const HD: usize = 16;
const F: usize = 64;

fn write_dense_qwen3_dir(dir: &Path, dt: Dtype) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut vocab = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        .chars()
        .enumerate()
    {
        vocab.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    let mut r = Rng::new(0xF05E_1234);
    let mut mk = |shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(dt)
    };
    let tensors = [
        ("model.embed_tokens.weight", mk(&[V, D], 0.3, 0.0)),
        ("model.layers.0.self_attn.q_proj.weight", mk(&[D, D], 0.25, 0.0)),
        ("model.layers.0.self_attn.k_proj.weight", mk(&[D, D], 0.25, 0.0)),
        ("model.layers.0.self_attn.v_proj.weight", mk(&[D, D], 0.25, 0.0)),
        ("model.layers.0.self_attn.o_proj.weight", mk(&[D, D], 0.25, 0.0)),
        ("model.layers.0.self_attn.q_norm.weight", mk(&[HD], 0.1, 1.0)),
        ("model.layers.0.self_attn.k_norm.weight", mk(&[HD], 0.1, 1.0)),
        ("model.layers.0.input_layernorm.weight", mk(&[D], 0.1, 1.0)),
        ("model.layers.0.post_attention_layernorm.weight", mk(&[D], 0.1, 1.0)),
        ("model.layers.0.mlp.gate_proj.weight", mk(&[F, D], 0.25, 0.0)),
        ("model.layers.0.mlp.up_proj.weight", mk(&[F, D], 0.25, 0.0)),
        ("model.layers.0.mlp.down_proj.weight", mk(&[D, F], 0.25, 0.0)),
        ("model.norm.weight", mk(&[D], 0.1, 1.0)),
        ("lm_head.weight", mk(&[V, D], 0.3, 0.0)),
    ];
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (*k, a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn write_peft_lora_dir(dir: &Path, zero_b: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"peft_type":"LORA","r":4,"lora_alpha":16,"target_modules":["q_proj","v_proj","o_proj","down_proj"]}"#;
    std::fs::write(dir.join("adapter_config.json"), cfg).unwrap();

    let mut r = Rng::new(0xAD49_7777);
    let mut mk = |shape: &[usize], scale: f32, zeros: bool| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = if zeros {
            vec![0.0; n]
        } else {
            (0..n).map(|_| r.uniform(-scale, scale)).collect()
        };
        Array::from_slice(&vals, shape, Device::Cpu).unwrap()
    };
    let tensors = [
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", mk(&[4, D], 0.6, false)),
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", mk(&[D, 4], 0.6, zero_b)),
        ("base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", mk(&[4, D], 0.6, false)),
        ("base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight", mk(&[D, 4], 0.6, zero_b)),
        ("base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight", mk(&[4, D], 0.6, false)),
        ("base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight", mk(&[D, 4], 0.6, zero_b)),
        ("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight", mk(&[4, F], 0.6, false)),
        ("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight", mk(&[D, 4], 0.6, zero_b)),
    ];
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (*k, a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[]).unwrap();
}

fn row_gap(a: &[f32], b: &[f32], cols: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (ra, rb) in a.chunks(cols).zip(b.chunks(cols)) {
        let scale = reference::check::max_finite_f64(rb.iter().map(|&y| f64::from(y).abs())).max(1e-12);
        let ra64: Vec<f64> = ra.iter().map(|&x| f64::from(x)).collect();
        let rb64: Vec<f64> = rb.iter().map(|&y| f64::from(y)).collect();
        worst = worst.max(reference::check::max_abs_diff_f64(&ra64, &rb64) / scale);
    }
    worst
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    if let Some(b) = body {
        write!(
            s,
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
        .unwrap();
    } else {
        write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    }
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, body_out) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body_out.to_owned())
}

struct SingleGuard(ShutdownHandle);
impl Drop for SingleGuard {
    fn drop(&mut self) {
        self.0.shutdown();
    }
}

struct RouterGuard(RouterShutdownHandle);
impl Drop for RouterGuard {
    fn drop(&mut self) {
        self.0.shutdown();
    }
}

fn greedy_completion_text(addr: SocketAddr, model_field: Option<&str>, prompt: &str) -> (String, Vec<f64>) {
    let model_kv = model_field.map_or_else(String::new, |m| format!(r#""model":"{m}","#));
    let req = format!(r#"{{{model_kv}"prompt":"{prompt}","max_tokens":6,"temperature":0.0,"logprobs":1}}"#);
    let (status, body) = http_req(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(status, 200, "POST /v1/completions failed: {body}");
    let j = json::parse(&body).unwrap();
    let choice = &j.get("choices").and_then(Json::as_array).unwrap()[0];
    let text = choice.get("text").and_then(Json::as_str).unwrap().to_owned();
    let lps: Vec<f64> = choice
        .get("logprobs")
        .and_then(|lp| lp.get("token_logprobs"))
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .filter_map(Json::as_f64)
        .collect();
    (text, lps)
}

#[test]
fn single_model_fuse_adapter_exact_parity_lora_adapters_empty_and_kv_isolation() {
    let tmp = TmpPath::dir("serve-fuse-single", "case");
    let model_f32 = tmp.join("model_f32");
    let model_bf16 = tmp.join("model_bf16");
    let ad_dir = tmp.join("ad");
    let ad_zero_b = tmp.join("ad_zero_b");
    let slots_dir = tmp.join("slots");
    write_dense_qwen3_dir(&model_f32, Dtype::F32);
    write_dense_qwen3_dir(&model_bf16, Dtype::BF16);
    write_peft_lora_dir(&ad_dir, false);
    write_peft_lora_dir(&ad_zero_b, true);

    // 1. Verify exact domain-separated content SHA-256 formula.
    let cfg_raw = std::fs::read(ad_dir.join("adapter_config.json")).unwrap();
    let st_raw = std::fs::read(ad_dir.join("adapter_model.safetensors")).unwrap();
    let mut h = Sha256::new();
    h.update(b"rustymetal.fuse_adapter/1\0");
    h.update_u64_le(cfg_raw.len() as u64);
    h.update(&cfg_raw);
    h.update_u64_le(st_raw.len() as u64);
    h.update(&st_raw);
    let want_sha = h.finalize_hex();
    let pre_summary = compute_fused_adapter_summary(&ad_dir).unwrap();
    assert_eq!(pre_summary.sha256, want_sha);
    assert_eq!(pre_summary.peft_type, "LORA");
    assert!(!pre_summary.has_modules_to_save);
    assert_eq!(pre_summary.fingerprint_tag, format!("fuse_adapter={}", &want_sha[..16]));

    let tok = Tokenizer::from_file(model_f32.join("tokenizer.json")).unwrap();
    let prompt = "abcd";
    let prompt_ids = tok.encode(prompt, false).unwrap();

    // 2. Reference merged model via LoraAdapter::load_into + merge_into (0-ULP oracle).
    let mut ref_model = LlamaModel::load(&model_f32, Device::Cpu).unwrap();
    ref_model.exec_mode = ExecMode::Exact;
    let ad_loaded = LoraAdapter::load(&ad_dir, &ref_model).unwrap();
    ad_loaded.merge_into(&mut ref_model, None).unwrap();
    let ref_logits = ref_model.forward(&prompt_ids, &mut ref_model.new_cache(), false).unwrap();
    let ref_logits_bits = ref_logits.to_bits().unwrap();
    let ref_logits_vec = ref_logits.to_vec().unwrap();

    // 3. apply_fuse_adapter on CPU and GPU (0-ULP vs merge_into and 0-ULP GPU == CPU).
    let mut fused_cpu = LlamaModel::load(&model_f32, Device::Cpu).unwrap();
    fused_cpu.exec_mode = ExecMode::Exact;
    let summary = apply_fuse_adapter(&mut fused_cpu, &ad_dir).unwrap();
    assert_eq!(summary, pre_summary);
    assert!(fused_cpu.adapter.is_none());
    let fused_cpu_bits = fused_cpu
        .forward(&prompt_ids, &mut fused_cpu.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_cpu_bits, ref_logits_bits, "apply_fuse_adapter must be 0-ULP bit-identical to merge_into");

    let mut fused_gpu = LlamaModel::load(&model_f32, Device::Gpu).unwrap();
    fused_gpu.exec_mode = ExecMode::Exact;
    let gpu_summary = apply_fuse_adapter(&mut fused_gpu, &ad_dir).unwrap();
    assert_eq!(gpu_summary, summary);
    let fused_gpu_bits = fused_gpu
        .forward(&prompt_ids, &mut fused_gpu.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_gpu_bits, fused_cpu_bits, "apply_fuse_adapter GPU == CPU must be 0-ULP");

    // 4. B == 0 adapter must be 0-ULP identical to un-fused base.
    let mut base_model = LlamaModel::load(&model_f32, Device::Cpu).unwrap();
    base_model.exec_mode = ExecMode::Exact;
    let base_bits = base_model
        .forward(&prompt_ids, &mut base_model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_ne!(fused_cpu_bits, base_bits, "non-zero adapter must alter logits");
    let mut zero_b_model = LlamaModel::load(&model_f32, Device::Cpu).unwrap();
    zero_b_model.exec_mode = ExecMode::Exact;
    apply_fuse_adapter(&mut zero_b_model, &ad_zero_b).unwrap();
    let zero_b_bits = zero_b_model
        .forward(&prompt_ids, &mut zero_b_model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(zero_b_bits, base_bits, "B == 0 fused adapter must be 0-ULP vs base");

    // 5. Bounded parity vs unmerged runtime --lora (FP_CONTRACT_LORA_MERGE §3: <= 1e-5 F32, <= 1e-1 BF16).
    let mut lora_f32 = LlamaModel::load(&model_f32, Device::Cpu).unwrap();
    lora_f32.exec_mode = ExecMode::Exact;
    LoraAdapter::load_into(&ad_dir, &mut lora_f32).unwrap();
    let lora_f32_vec = lora_f32.forward(&prompt_ids, &mut lora_f32.new_cache(), false).unwrap().to_vec().unwrap();
    assert!(row_gap(&ref_logits_vec, &lora_f32_vec, V) <= 1e-5);

    let mut fused_bf16 = LlamaModel::load(&model_bf16, Device::Cpu).unwrap();
    fused_bf16.exec_mode = ExecMode::Exact;
    apply_fuse_adapter(&mut fused_bf16, &ad_dir).unwrap();
    let fused_bf16_vec = fused_bf16.forward(&prompt_ids, &mut fused_bf16.new_cache(), false).unwrap().to_vec().unwrap();
    let mut lora_bf16 = LlamaModel::load(&model_bf16, Device::Cpu).unwrap();
    lora_bf16.exec_mode = ExecMode::Exact;
    LoraAdapter::load_into(&ad_dir, &mut lora_bf16).unwrap();
    let lora_bf16_vec = lora_bf16.forward(&prompt_ids, &mut lora_bf16.new_cache(), false).unwrap().to_vec().unwrap();
    assert!(row_gap(&fused_bf16_vec, &lora_bf16_vec, V) <= 1.0e-1);

    // 6. Live HTTP server: 0-ULP tokens/logprobs, GET /lora-adapters == [], GET /props has "fused_adapter", KV isolated.
    let listener_ref = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_ref = listener_ref.local_addr().unwrap();
    let (tx_ref, rx_ref) = mpsc::channel();
    let (ref_text, ref_lps, un_props) = std::thread::scope(|s| {
        let h = s.spawn(|| {
            serve_with_listener(
                listener_ref,
                &ref_model,
                &tok,
                ServeConfig { slots: 1, ctx_size: 64, ..Default::default() },
                Some(tx_ref),
            )
        });
        let _guard = SingleGuard(rx_ref.recv().unwrap());
        let (st_p, props_body) = http_req(addr_ref, "GET", "/props", None);
        assert_eq!(st_p, 200);
        let (t, lps) = greedy_completion_text(addr_ref, None, prompt);
        drop(_guard);
        let _ = h.join().unwrap();
        (t, lps, props_body)
    });
    assert!(json::parse(&un_props).unwrap().get("fused_adapter").is_none(), "unset /props must omit fused_adapter");

    let fused_cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        fuse_adapter: Some(ad_dir.clone()),
        fused_adapter: Some(summary.clone()),
        persist: PersistConfig {
            slot_save_path: Some(slots_dir.clone()),
            model_id: "base-model-id".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let listener_fused = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_fused = listener_fused.local_addr().unwrap();
    let (tx_f, rx_f) = mpsc::channel();
    let (fused_text, fused_lps, lora_body, fused_props) = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener_fused, &fused_cpu, &tok, fused_cfg, Some(tx_f)));
        let _guard = SingleGuard(rx_f.recv().unwrap());
        let (st_lora, lora_body) = http_req(addr_fused, "GET", "/lora-adapters", None);
        assert_eq!(st_lora, 200);
        let (st_p, props_body) = http_req(addr_fused, "GET", "/props", None);
        assert_eq!(st_p, 200);
        let (text, lps) = greedy_completion_text(addr_fused, None, prompt);
        let (st_save, save_body) = http_req(
            addr_fused,
            "POST",
            "/slots/0?action=save",
            Some(r#"{"filename":"fused.bin"}"#),
        );
        assert_eq!(st_save, 200, "save slot failed: {save_body}");
        drop(_guard);
        let _ = h.join().unwrap();
        (text, lps, lora_body, props_body)
    });
    assert_eq!(lora_body, "[]");
    let fp = json::parse(&fused_props).unwrap();
    let fa = fp.get("fused_adapter").expect("fused /props must include fused_adapter");
    assert_eq!(fa.get("peft_type").and_then(Json::as_str), Some("LORA"));
    assert_eq!(fa.get("sha256").and_then(Json::as_str), Some(want_sha.as_str()));
    assert_eq!(fa.get("has_modules_to_save").and_then(Json::as_bool), Some(false));
    assert_eq!(fused_text, ref_text);
    for (a, b) in fused_lps.iter().zip(&ref_lps) {
        assert_eq!(a.to_bits(), b.to_bits(), "logprobs must match 0-ULP: {a} vs {b}");
    }

    // 7. Un-fused base server refuses restoring fused.bin with HTTP 400 (contains ;fuse_adapter=<sha16>).
    let base_cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        persist: PersistConfig {
            slot_save_path: Some(slots_dir),
            model_id: "base-model-id".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let listener_base = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_base = listener_base.local_addr().unwrap();
    let (tx_b, rx_b) = mpsc::channel();
    let (restore_status, restore_body) = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener_base, &base_model, &tok, base_cfg, Some(tx_b)));
        let _guard = SingleGuard(rx_b.recv().unwrap());
        let resp = http_req(
            addr_base,
            "POST",
            "/slots/0?action=restore",
            Some(r#"{"filename":"fused.bin"}"#),
        );
        drop(_guard);
        let _ = h.join().unwrap();
        resp
    });
    assert_eq!(restore_status, 400, "un-fused server must reject fused slot state: {restore_body}");
    assert!(
        restore_body.contains(&format!("fuse_adapter: file \\\"{}\\\" vs server \\\"<absent>\\\"", &want_sha[..16])),
        "{restore_body}"
    );
}

#[test]
fn router_models_config_fuse_and_lora_coexistence_lazy_load_and_persist_isolation() {
    let tmp = TmpPath::dir("serve-fuse-router", "case");
    let model_dir = tmp.join("model");
    let ad_dir = tmp.join("ad");
    let ad_toctou = tmp.join("ad_toctou");
    let slots_dir = tmp.join("slots");
    write_dense_qwen3_dir(&model_dir, Dtype::F32);
    write_peft_lora_dir(&ad_dir, false);
    write_peft_lora_dir(&ad_toctou, false);

    let summary = compute_fused_adapter_summary(&ad_dir).unwrap();
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let mut ref_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    ref_model.exec_mode = ExecMode::Exact;
    LoraAdapter::load_into(&ad_dir, &mut ref_model).unwrap();
    LoraAdapter::merge_attached(&mut ref_model, None).unwrap();
    let ref_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ref_addr = ref_listener.local_addr().unwrap();
    let (tx_r, rx_r) = mpsc::channel();
    let (ref_text, ref_lps) = std::thread::scope(|s| {
        let h = s.spawn(|| {
            serve_with_listener(
                ref_listener,
                &ref_model,
                &tok,
                ServeConfig { slots: 1, ctx_size: 64, ..Default::default() },
                Some(tx_r),
            )
        });
        let _guard = SingleGuard(rx_r.recv().unwrap());
        let out = greedy_completion_text(ref_addr, None, "abcd");
        drop(_guard);
        let _ = h.join().unwrap();
        out
    });

    // 1. Disk router: rt_lora (preloaded), fused (lazy), base (lazy), toctou (lazy).
    let cfg_json = format!(
        r#"{{
            "memory_budget": "4G",
            "defaults": {{"slots": 1, "ctx_size": 64, "cpu": true, "exact": true}},
            "models": [
                {{"alias": "rt_lora", "path": "{m}", "preload": true, "lora": ["{a}"]}},
                {{"alias": "fused", "path": "{m}", "preload": false, "fuse_adapter": "{a}"}},
                {{"alias": "base", "path": "{m}", "preload": false}},
                {{"alias": "toctou", "path": "{m}", "preload": false, "fuse_adapter": "{t}"}}
            ]
        }}"#,
        m = model_dir.display(),
        a = ad_dir.display(),
        t = ad_toctou.display(),
    );
    let mut loaded = parse_router_config_json(&cfg_json).unwrap();
    for entry in &mut loaded.models {
        entry.serve.persist.slot_save_path = Some(slots_dir.clone());
    }
    validate_router_fuse_startup(&loaded.models).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|s| {
        let h = s.spawn(|| serve_router_with_listener(listener, loaded.router, loaded.models, Some(tx)));
        let _guard = RouterGuard(rx.recv().unwrap());

        let (st_rt, rt_loras) = http_req(addr, "GET", "/lora-adapters?model=rt_lora", None);
        assert_eq!(st_rt, 200, "{rt_loras}");
        assert!(rt_loras.contains(r#""id":0"#), "{rt_loras}");
        let (st_rp, rt_props) = http_req(addr, "GET", "/props?model=rt_lora", None);
        assert_eq!(st_rp, 200);
        assert!(json::parse(&rt_props).unwrap().get("fused_adapter").is_none());

        let (st_load, load_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"fused"}"#));
        assert_eq!(st_load, 200, "lazy load fused failed: {load_body}");
        let (st_fl, fused_loras) = http_req(addr, "GET", "/lora-adapters?model=fused", None);
        assert_eq!(st_fl, 200);
        assert_eq!(fused_loras, "[]");
        let (st_fp, fused_props) = http_req(addr, "GET", "/props?model=fused", None);
        assert_eq!(st_fp, 200);
        let fp = json::parse(&fused_props).unwrap();
        assert_eq!(
            fp.get("fused_adapter").and_then(|f| f.get("sha256")).and_then(Json::as_str),
            Some(summary.sha256.as_str())
        );

        let (fused_text, fused_lps) = greedy_completion_text(addr, Some("fused"), "abcd");
        assert_eq!(fused_text, ref_text);
        for (a, b) in fused_lps.iter().zip(&ref_lps) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let (rt_text, rt_lps) = greedy_completion_text(addr, Some("rt_lora"), "abcd");
        assert_eq!(rt_text, fused_text);
        for (a, b) in rt_lps.iter().zip(&fused_lps) {
            assert!((a - b).abs() <= 1e-4, "F32 fused vs --lora logprob drift: {a} vs {b}");
        }

        let (st_sv, sv_body) = http_req(
            addr,
            "POST",
            "/slots/0?action=save&model=fused",
            Some(r#"{"filename":"router_fused.bin"}"#),
        );
        assert_eq!(st_sv, 200, "{sv_body}");
        let (st_lb, lb_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"base"}"#));
        assert_eq!(st_lb, 200, "{lb_body}");
        let (st_rs, rs_body) = http_req(
            addr,
            "POST",
            "/slots/0?action=restore&model=base",
            Some(r#"{"filename":"router_fused.bin"}"#),
        );
        assert_eq!(st_rs, 400, "{rs_body}");
        assert!(
            rs_body.contains(&format!("fuse_adapter: file \\\"{}\\\" vs server \\\"<absent>\\\"", &summary.sha256[..16])),
            "{rs_body}"
        );

        // Post-startup symlink TOCTOU -> HTTP 400 pre-eviction (healthy sibling stays Ready).
        std::fs::remove_dir_all(&ad_toctou).unwrap();
        symlink(&ad_dir, &ad_toctou).unwrap();
        let (st_bad, bad_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"toctou"}"#));
        assert_eq!(st_bad, 400, "{bad_body}");
        assert!(bad_body.contains("refusing symlink or non-directory"), "{bad_body}");
        let (st_still, _) = http_req(addr, "GET", "/props?model=fused", None);
        assert_eq!(st_still, 200, "healthy sibling must not be evicted on invalid fuse_adapter");

        drop(_guard);
        let _ = h.join().unwrap();
    });

    // 2. serve_router_preloaded fuses automatically when fuse_adapter.is_some() && fused_adapter.is_none().
    let mut pre_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    pre_model.exec_mode = ExecMode::Exact;
    let pre_cfg = ModelEntryConfig::from_serve(
        "pre_fused",
        None,
        ServeConfig {
            slots: 1,
            ctx_size: 64,
            fuse_adapter: Some(ad_dir),
            ..Default::default()
        },
    );
    let pre_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let pre_addr = pre_listener.local_addr().unwrap();
    let (tx_p, rx_p) = mpsc::channel();
    std::thread::scope(|s| {
        let h = s.spawn(|| {
            serve_router_preloaded(
                pre_listener,
                RouterConfig::default(),
                vec![PreloadedModel { cfg: pre_cfg, model: pre_model, draft: None, tok }],
                vec![],
                Some(tx_p),
            )
        });
        let _guard = RouterGuard(rx_p.recv().unwrap());
        let (st_pp, pre_props) = http_req(pre_addr, "GET", "/props?model=pre_fused", None);
        assert_eq!(st_pp, 200);
        assert_eq!(
            json::parse(&pre_props)
                .unwrap()
                .get("fused_adapter")
                .and_then(|f| f.get("sha256"))
                .and_then(Json::as_str),
            Some(summary.sha256.as_str())
        );
        let (pre_text, pre_lps) = greedy_completion_text(pre_addr, Some("pre_fused"), "abcd");
        assert_eq!(pre_text, ref_text);
        for (a, b) in pre_lps.iter().zip(&ref_lps) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        drop(_guard);
        let _ = h.join().unwrap();
    });
}
