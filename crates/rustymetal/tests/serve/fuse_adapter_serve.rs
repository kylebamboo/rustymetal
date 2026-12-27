#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::json::{self, Json};
use rustymetal::lora::LoraAdapter;
use rustymetal::nn::LlamaModel;
use rustymetal::serve::fuse_adapter::{
    apply_fuse_adapter, fuse_adapter_identity_salt, validate_router_fuse_startup,
};
use rustymetal::serve::{
    PersistConfig, RouterShutdownHandle, ServeConfig, ShutdownHandle, parse_router_config_json,
    serve_router_with_listener, serve_with_listener,
};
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

fn write_dense_qwen3_dir(dir: &Path) {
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
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::F32)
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

fn write_peft_lora_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"peft_type":"LORA","r":4,"lora_alpha":16,"target_modules":["q_proj","v_proj","o_proj","down_proj"]}"#;
    std::fs::write(dir.join("adapter_config.json"), cfg).unwrap();

    let mut r = Rng::new(0xAD49_7777);
    let mut mk = |shape: &[usize], scale: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap()
    };
    let tensors = [
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", mk(&[4, D], 0.6)),
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", mk(&[D, 4], 0.6)),
        ("base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", mk(&[4, D], 0.6)),
        ("base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight", mk(&[D, 4], 0.6)),
        ("base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight", mk(&[4, D], 0.6)),
        ("base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight", mk(&[D, 4], 0.6)),
        ("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight", mk(&[4, F], 0.6)),
        ("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight", mk(&[D, 4], 0.6)),
    ];
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (*k, a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[]).unwrap();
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
    let req = format!(
        r#"{{{model_kv}"prompt":"{prompt}","max_tokens":6,"temperature":0.0,"logprobs":1}}"#
    );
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
    let model_dir = tmp.join("model");
    let ad_dir = tmp.join("ad");
    let slots_dir = tmp.join("slots");
    write_dense_qwen3_dir(&model_dir);
    write_peft_lora_dir(&ad_dir);

    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let prompt = "abcd";
    let prompt_ids = tok.encode(prompt, false).unwrap();

    // 1. Reference merged model via LoraAdapter::load_into + merge_attached(model, None).
    let mut ref_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    ref_model.exec_mode = ExecMode::Exact;
    LoraAdapter::load_into(&ad_dir, &mut ref_model).unwrap();
    LoraAdapter::merge_attached(&mut ref_model, None).unwrap();
    assert!(ref_model.adapter.is_none());
    let ref_logits_bits = ref_model
        .forward(&prompt_ids, &mut ref_model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();

    // 2. Serve fused model via apply_fuse_adapter: 0-ULP bit-identical logits + empty /lora-adapters.
    let mut fused_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    fused_model.exec_mode = ExecMode::Exact;
    let salt = apply_fuse_adapter(&mut fused_model, &ad_dir).unwrap();
    assert!(salt.starts_with("+fuse:"), "{salt}");
    assert_eq!(salt, fuse_adapter_identity_salt(&ad_dir));
    assert!(fused_model.adapter.is_none());
    let fused_logits_bits = fused_model
        .forward(&prompt_ids, &mut fused_model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(fused_logits_bits, ref_logits_bits, "apply_fuse_adapter must be 0-ULP bit-identical to load_into+merge_attached");

    // Verify fused weights actually differ from un-fused base model.
    let mut base_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    base_model.exec_mode = ExecMode::Exact;
    let base_logits_bits = base_model
        .forward(&prompt_ids, &mut base_model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_ne!(fused_logits_bits, base_logits_bits, "adapter must materially alter logits");

    // 3. Serve ref_model vs fused_model over HTTP: 0-ULP identical tokens & logprobs, /lora-adapters == [].
    let ref_cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        ..Default::default()
    };
    let listener_ref = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_ref = listener_ref.local_addr().unwrap();
    let (tx_ref, rx_ref) = mpsc::channel();
    let (ref_text, ref_lps) = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener_ref, &ref_model, &tok, ref_cfg, Some(tx_ref)));
        let _guard = SingleGuard(rx_ref.recv().unwrap());
        let out = greedy_completion_text(addr_ref, None, prompt);
        drop(_guard);
        let _ = h.join().unwrap();
        out
    });

    let fused_cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        fuse_adapter: Some(ad_dir.clone()),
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
    let (fused_text, fused_lps, lora_body, save_status) = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener_fused, &fused_model, &tok, fused_cfg, Some(tx_f)));
        let _guard = SingleGuard(rx_f.recv().unwrap());
        let (st_lora, lora_body) = http_req(addr_fused, "GET", "/lora-adapters", None);
        assert_eq!(st_lora, 200);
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
        (text, lps, lora_body, st_save)
    });
    assert_eq!(lora_body, "[]", "fused server must leave /lora-adapters empty");
    assert_eq!(save_status, 200);
    assert_eq!(fused_text, ref_text);
    assert_eq!(fused_lps.len(), ref_lps.len());
    for (a, b) in fused_lps.iter().zip(&ref_lps) {
        assert_eq!(a.to_bits(), b.to_bits(), "logprobs must match 0-ULP: {a} vs {b}");
    }

    // 4. Un-fused base server pointing at the same --slot-save-path refuses restoring fused.bin (HTTP 400).
    let base_cfg = ServeConfig {
        slots: 1,
        ctx_size: 64,
        persist: PersistConfig {
            slot_save_path: Some(slots_dir.clone()),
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
        restore_body.contains("different model") || restore_body.contains("fingerprint"),
        "expected fingerprint mismatch refusal, got: {restore_body}"
    );
}

#[test]
fn router_models_config_fuse_and_lora_coexistence_lazy_load_and_persist_isolation() {
    let tmp = TmpPath::dir("serve-fuse-router", "case");
    let model_dir = tmp.join("model");
    let ad_dir = tmp.join("ad");
    let ad_toctou = tmp.join("ad_toctou");
    let slots_dir = tmp.join("slots");
    write_dense_qwen3_dir(&model_dir);
    write_peft_lora_dir(&ad_dir);
    write_peft_lora_dir(&ad_toctou);

    // Reference exact merged output.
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

    // Router config: "rt_lora" preloaded with runtime --lora, "fused" lazy (preload:false) with fuse_adapter,
    // "base" lazy un-fused sharing the same slot_save_path, and "toctou" lazy for post-startup tamper test.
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

        // Runtime-LoRA sibling reports 1 adapter on /lora-adapters.
        let (st_rt, rt_loras) = http_req(addr, "GET", "/lora-adapters?model=rt_lora", None);
        assert_eq!(st_rt, 200, "{rt_loras}");
        assert!(rt_loras.contains(r#""id":0"#), "expected runtime lora adapter: {rt_loras}");

        // Lazy-load "fused" via POST /models/load.
        let (st_load, load_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"fused"}"#));
        assert_eq!(st_load, 200, "lazy load fused failed: {load_body}");

        // Fused model reports empty /lora-adapters and 0-ULP identical completions to reference merge.
        let (st_fl, fused_loras) = http_req(addr, "GET", "/lora-adapters?model=fused", None);
        assert_eq!(st_fl, 200);
        assert_eq!(fused_loras, "[]", "fused router model must expose empty /lora-adapters");

        let (fused_text, fused_lps) = greedy_completion_text(addr, Some("fused"), "abcd");
        assert_eq!(fused_text, ref_text);
        assert_eq!(fused_lps.len(), ref_lps.len());
        for (a, b) in fused_lps.iter().zip(&ref_lps) {
            assert_eq!(a.to_bits(), b.to_bits(), "router fused logprobs must match 0-ULP: {a} vs {b}");
        }
        // Runtime --lora sibling serves the same adapter cleanly alongside fused (F32 base: logprobs within 1e-4).
        let (rt_text, rt_lps) = greedy_completion_text(addr, Some("rt_lora"), "abcd");
        assert_eq!(rt_text, fused_text, "F32 fused vs runtime --lora greedy text should match");
        assert_eq!(rt_lps.len(), fused_lps.len());
        for (a, b) in rt_lps.iter().zip(&fused_lps) {
            assert!((a - b).abs() <= 1e-4, "F32 fused vs --lora logprob drift: {a} vs {b}");
        }

        // Save slot on "fused", lazy-load "base", and confirm "base" refuses restoring fused slot (isolated persist_for IDs).
        let (st_sv, sv_body) = http_req(
            addr,
            "POST",
            "/slots/0?action=save&model=fused",
            Some(r#"{"filename":"router_fused.bin"}"#),
        );
        assert_eq!(st_sv, 200, "save fused slot failed: {sv_body}");
        let (st_lb, lb_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"base"}"#));
        assert_eq!(st_lb, 200, "lazy load base failed: {lb_body}");
        let (st_rs, rs_body) = http_req(
            addr,
            "POST",
            "/slots/0?action=restore&model=base",
            Some(r#"{"filename":"router_fused.bin"}"#),
        );
        assert_eq!(st_rs, 400, "base router model must refuse fused slot state: {rs_body}");

        // Lazy POST /models/load TOCTOU check: swap ad_toctou to a symlink after startup -> HTTP 400.
        std::fs::remove_dir_all(&ad_toctou).unwrap();
        symlink(&ad_dir, &ad_toctou).unwrap();
        let (st_bad, bad_body) = http_req(addr, "POST", "/models/load", Some(r#"{"model":"toctou"}"#));
        assert_eq!(st_bad, 400, "tampered lazy fuse_adapter must return HTTP 400: {bad_body}");
        assert!(bad_body.contains("refusing symlink or non-directory"), "{bad_body}");

        drop(_guard);
        let _ = h.join().unwrap();
    });
}
