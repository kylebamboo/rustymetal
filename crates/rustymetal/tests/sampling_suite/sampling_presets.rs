#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/agentic.rs"]
mod agentic;

use rustymetal::json::{self, Json};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::LlamaModel;
use rustymetal::random::SamplerChainParams;
use rustymetal::serve::chat::thinking_disabled_with_defaults;
use rustymetal::serve::{
    MAX_GENERATION_CONFIG_BYTES, ModelEntryConfig, PreloadedModel, ResolvedSamplingConfig, RouterConfig,
    SamplingArch, SamplingContext, SamplingDefaults, ServeConfig, ShutdownHandle, ValidationMode,
    check_models_config_cli_flags, load_generation_config_with_warnings, parse_cli_sampling_flag,
    parse_router_config_json, refuse_decoder_options, serve_router_preloaded, serve_with_listener,
    validate_serve_sampling,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error};
use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rmx-sampling-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body_part.to_string())
}

fn spawn_server(model: LlamaModel, tok: Tokenizer, cfg: ServeConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn base_serve_cfg(alias: &str) -> ServeConfig {
    ServeConfig {
        port: 0, slots: 1, ctx_size: 256, prefill_chunk: 32, default_max_tokens: 32,
        alias: alias.into(), api_key: None, reasoning_split: false,
        kv_config: KvCacheConfig::default(), ..ServeConfig::default()
    }
}

fn tiny_model_with_arch(arch: Option<SamplingArch>) -> (LlamaModel, Tokenizer) {
    let mut m = agentic::build_tiny_model(Device::Cpu);
    m.sampling_arch = arch;
    let tok = agentic::build_agentic_tokenizer();
    (m, tok)
}

#[test]
fn sampling_arch_structural_tags_and_preset_table() {
    // Structural tags only — exact table values for every supported family.
    assert_eq!(SamplingArch::from_arch_tag("qwen4exp"), Some(SamplingArch::Qwen4Exp));
    assert_eq!(SamplingArch::from_arch_tag("qwen4_moe"), Some(SamplingArch::Qwen4Exp));
    assert_eq!(SamplingArch::from_arch_tag("nemochonk"), Some(SamplingArch::NemoChonk));
    assert_eq!(SamplingArch::from_arch_tag("mistral5"), None); // deferred until Mistral 5 loader lands
    assert_eq!(SamplingArch::from_arch_tag("gemma4"), Some(SamplingArch::Gemma4));
    assert_eq!(SamplingArch::from_arch_tag("gemma4_text"), Some(SamplingArch::Gemma4));
    assert_eq!(SamplingArch::from_arch_tag("qwen3"), Some(SamplingArch::Qwen3));
    assert_eq!(SamplingArch::from_arch_tag("qwen3_moe"), Some(SamplingArch::Qwen3));
    assert_eq!(SamplingArch::from_arch_tag("qwen35"), Some(SamplingArch::Qwen35));
    assert_eq!(SamplingArch::from_arch_tag("qwen3_5_text"), Some(SamplingArch::Qwen35));
    assert_eq!(SamplingArch::from_arch_tag("lfm2"), Some(SamplingArch::Lfm2));
    assert_eq!(SamplingArch::from_arch_tag("lfm2moe"), Some(SamplingArch::Lfm2));
    assert_eq!(SamplingArch::from_arch_tag("llama"), None);
    assert_eq!(SamplingArch::from_arch_tag("qwen2"), None);
    assert_eq!(SamplingArch::from_arch_tag("mistral4"), None);

    // HF config: text_config.model_type and top-level model_type.
    let hf_nested = json::parse(r#"{"model_type":"vl","text_config":{"model_type":"nemochonk"}}"#).unwrap();
    assert_eq!(SamplingArch::from_hf_config(&hf_nested), Some(SamplingArch::NemoChonk));
    let hf_top = json::parse(r#"{"model_type":"nemochonk"}"#).unwrap();
    assert_eq!(SamplingArch::from_hf_config(&hf_top), Some(SamplingArch::NemoChonk));

    // Qwen4 Thinking vs Non-Thinking.
    let q4_t = SamplingArch::Qwen4Exp.preset(false);
    assert_eq!(q4_t.temperature, Some(1.0));
    assert_eq!(q4_t.top_p, Some(0.95));
    assert_eq!(q4_t.top_k, Some(20));
    assert_eq!(q4_t.presence_penalty, Some(0.0));

    let q4_nt = SamplingArch::Qwen4Exp.preset(true);
    assert_eq!(q4_nt.temperature, Some(0.7));
    assert_eq!(q4_nt.top_p, Some(0.8));
    assert_eq!(q4_nt.top_k, Some(20));
    assert_eq!(q4_nt.presence_penalty, Some(1.5));

    // NemoChonk: explicitly top_p=1.0, min_p=0.005 in both modes (avoids top_p=0.95 loop trap).
    for disable_think in [false, true] {
        let nc = SamplingArch::NemoChonk.preset(disable_think);
        assert_eq!(nc.temperature, Some(1.0));
        assert_eq!(nc.top_p, Some(1.0));
        assert_eq!(nc.min_p, Some(0.005));
        assert_eq!(nc.top_k, None);
    }

    // Gemma4, Qwen3/3.5, Lfm2.
    let g4 = SamplingArch::Gemma4.preset(false);
    assert_eq!((g4.temperature, g4.top_p, g4.top_k), (Some(1.0), Some(0.95), Some(64)));
    let q3_t = SamplingArch::Qwen3.preset(false);
    let q3_nt = SamplingArch::Qwen35.preset(true);
    assert_eq!((q3_t.temperature, q3_t.top_p, q3_t.top_k), (Some(0.6), Some(0.95), Some(20)));
    assert_eq!((q3_nt.temperature, q3_nt.top_p, q3_nt.top_k), (Some(0.7), Some(0.8), Some(20)));
    let lfm = SamplingArch::Lfm2.preset(false);
    assert_eq!((lfm.temperature, lfm.min_p), (Some(0.3), Some(0.15)));
}

#[test]
fn five_layer_precedence_zero_clobber_and_greedy_guard() {
    let dir = temp_dir("precedence");
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"temperature": 0.9, "top_p": 0.92, "repetition_penalty": 1.05}"#,
    )
    .unwrap();
    let cli = SamplingDefaults { top_p: Some(0.88), ..SamplingDefaults::default() };
    let resolved = ResolvedSamplingConfig::build(Some(SamplingArch::Qwen4Exp), Some(&dir), true, cli);

    // 1. Omitted L1 fields follow L2 > L3 > L4 > L5 (Qwen4 Non-Thinking).
    let mut p = SamplerChainParams::default();
    resolved.resolve_request(SamplingDefaults::default(), SamplingContext::chat(true), &mut p);
    assert_eq!(p.temperature, 0.9); // L3 wins over L4 (0.7)
    assert_eq!(p.top_p, 0.88); // L2 wins over L3 (0.92) & L4 (0.8)
    assert_eq!(p.top_k, 20); // L4 fills
    assert_eq!(p.presence_penalty, 1.5); // L4 fills
    assert_eq!(p.repeat_penalty, 1.05); // L3 repetition_penalty alias

    // 2. Greedy-override guard: L1 {"temperature": 0.0} suppresses L2, L3, L4 -> SamplerChainParams::default()!
    let mut greedy = SamplerChainParams::default();
    resolved.resolve_request(
        SamplingDefaults { temperature: Some(0.0), ..SamplingDefaults::default() },
        SamplingContext::chat(true),
        &mut greedy,
    );
    assert_eq!(greedy, SamplerChainParams::default());
    assert!(greedy.is_basic());

    // -0.0 also canonicalizes to +0.0 and triggers greedy-override guard.
    let mut neg_zero = SamplerChainParams::default();
    resolved.resolve_request(
        SamplingDefaults { temperature: Some(-0.0), ..SamplingDefaults::default() },
        SamplingContext::chat(true),
        &mut neg_zero,
    );
    assert_eq!(neg_zero.temperature.to_bits(), 0.0f32.to_bits());
    assert_eq!(neg_zero, SamplerChainParams::default());
    assert!(neg_zero.is_basic());

    // 3. L1 {"temperature": 0.0, "presence_penalty": 0.5} honors BOTH while suppressing L2/L3/L4.
    let mut greedy_with_pp = SamplerChainParams::default();
    resolved.resolve_request(
        SamplingDefaults { temperature: Some(0.0), presence_penalty: Some(0.5), ..Default::default() },
        SamplingContext::chat(true),
        &mut greedy_with_pp,
    );
    assert_eq!((greedy_with_pp.temperature, greedy_with_pp.presence_penalty), (0.0, 0.5));
    assert_eq!((greedy_with_pp.top_p, greedy_with_pp.top_k, greedy_with_pp.repeat_penalty), (1.0, 0, 1.0));

    // 4. Explicit 0.0 / 0 / 1.0 in L1 are NEVER clobbered by lower layers.
    let mut explicit_zeros = SamplerChainParams::default();
    resolved.resolve_request(
        SamplingDefaults { top_p: Some(1.0), top_k: Some(0), presence_penalty: Some(0.0), ..Default::default() },
        SamplingContext::chat(true),
        &mut explicit_zeros,
    );
    assert_eq!((explicit_zeros.temperature, explicit_zeros.top_p, explicit_zeros.top_k, explicit_zeros.presence_penalty), (0.9, 1.0, 0, 0.0));

    // 5. apply_presets == false (/v1/completions, /api/generate) is strictly L1 > L5.
    let mut raw = SamplerChainParams::default();
    resolved.resolve_request(SamplingDefaults::default(), SamplingContext::raw(), &mut raw);
    assert_eq!(raw, SamplerChainParams::default());

    // 6. --no-arch-sampling-defaults disables L3 and L4 (L1 > L2 > L5).
    let no_arch = ResolvedSamplingConfig::build(Some(SamplingArch::Qwen4Exp), Some(&dir), false, cli);
    let mut p_no_arch = SamplerChainParams::default();
    no_arch.resolve_request(SamplingDefaults::default(), SamplingContext::chat(true), &mut p_no_arch);
    assert_eq!(p_no_arch.temperature, 0.0); // L5
    assert_eq!(p_no_arch.top_p, 0.88); // L2
    assert_eq!(p_no_arch.top_k, 0); // L5
    assert_eq!(p_no_arch.presence_penalty, 0.0); // L5
    assert_eq!(p_no_arch.repeat_penalty, 1.0); // L5

    // 7. NemoChonk greedy guard: {"temperature": 0.0} suppresses min_p=0.005 so is_basic()==true.
    let nc = ResolvedSamplingConfig::build(Some(SamplingArch::NemoChonk), None, true, SamplingDefaults::default());
    let mut nc_greedy = SamplerChainParams::default();
    nc.resolve_request(
        SamplingDefaults { temperature: Some(0.0), ..SamplingDefaults::default() },
        SamplingContext::chat(false),
        &mut nc_greedy,
    );
    assert_eq!(nc_greedy, SamplerChainParams::default());
    assert!(nc_greedy.is_basic());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn greedy_32_step_parity_and_chat_vs_raw_endpoints() {
    // Baseline: --no-arch-sampling-defaults with default greedy sampling.
    let (m_base, tok_base) = tiny_model_with_arch(Some(SamplingArch::Qwen4Exp));
    let mut cfg_base = base_serve_cfg("qwen4-test");
    cfg_base.arch_sampling_defaults = false;
    let (h_base, j_base) = spawn_server(m_base, tok_base, cfg_base);

    // Preset-enabled Qwen4 server with L2 --presence-penalty 1.0 + Qwen4 Non-Thinking pp=1.5.
    let (m_pre, tok_pre) = tiny_model_with_arch(Some(SamplingArch::Qwen4Exp));
    let mut cfg_pre = base_serve_cfg("qwen4-test");
    cfg_pre.sampling_defaults.presence_penalty = Some(1.0);
    let (h_pre, j_pre) = spawn_server(m_pre, tok_pre, cfg_pre);

    // 1. Explicit {"temperature": 0.0} on Qwen4 Non-Thinking stays 0-ULP 32-step bit-identical!
    let chat_greedy = r#"{"model":"qwen4-test","temperature":0.0,"enable_thinking":false,"max_tokens":32,"cache_prompt":false,"messages":[{"role":"user","content":"Hello world"}]}"#;
    let (c1, b1) = http_req(h_base.local_addr(), "POST", "/v1/chat/completions", chat_greedy);
    let (c2, b2) = http_req(h_pre.local_addr(), "POST", "/v1/chat/completions", chat_greedy);
    assert_eq!((c1, c2), (200, 200));
    let txt = |b: &str| {
        json::parse(b).unwrap().get("choices").unwrap().as_array().unwrap()[0]
            .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string()
    };
    assert_eq!(txt(&b1), txt(&b2), "greedy chat must be bit-identical regardless of L2/L4 defaults");

    // 2. /v1/completions and /api/generate omit temperature -> untouched (L1 > L5), bit-identical!
    let raw_req = r#"{"model":"qwen4-test","prompt":"Hello world","max_tokens":32,"cache_prompt":false}"#;
    let (cr1, br1) = http_req(h_base.local_addr(), "POST", "/v1/completions", raw_req);
    let (cr2, br2) = http_req(h_pre.local_addr(), "POST", "/v1/completions", raw_req);
    assert_eq!((cr1, cr2), (200, 200));
    let raw_txt = |b: &str| json::parse(b).unwrap().get("content").unwrap().as_str().unwrap().to_string();
    assert_eq!(raw_txt(&br1), raw_txt(&br2), "/v1/completions must ignore L2/L4 defaults");

    let gen_req = r#"{"model":"qwen4-test","prompt":"Hello world","raw":true,"stream":false,"options":{"num_predict":16}}"#;
    let (cg1, bg1) = http_req(h_base.local_addr(), "POST", "/api/generate", gen_req);
    let (cg2, bg2) = http_req(h_pre.local_addr(), "POST", "/api/generate", gen_req);
    assert_eq!((cg1, cg2), (200, 200));
    let gen_txt = |b: &str| json::parse(b).unwrap().get("response").unwrap().as_str().unwrap().to_string();
    assert_eq!(gen_txt(&bg1), gen_txt(&bg2), "/api/generate must ignore L2/L4 defaults");

    // 3. Responses API echoes resolved preset (Thinking vs Non-Thinking, null receives preset).
    let (cres_t, bres_t) = http_req(
        h_pre.local_addr(),
        "POST",
        "/v1/responses",
        r#"{"model":"qwen4-test","input":"Hi","max_output_tokens":4,"temperature":null}"#,
    );
    assert_eq!(cres_t, 200, "{bres_t}");
    let jres_t = json::parse(&bres_t).unwrap();
    assert_eq!(jres_t.get("temperature").unwrap().as_f64(), Some(1.0));
    assert_eq!(jres_t.get("top_p").unwrap().as_f64(), Some(0.95));

    let (cres_nt, bres_nt) = http_req(
        h_pre.local_addr(),
        "POST",
        "/v1/responses",
        r#"{"model":"qwen4-test","input":"Hi","max_output_tokens":4,"reasoning":{"effort":"none"}}"#,
    );
    assert_eq!(cres_nt, 200, "{bres_nt}");
    let jres_nt = json::parse(&bres_nt).unwrap();
    assert!((jres_nt.get("temperature").unwrap().as_f64().unwrap() - 0.7).abs() < 1e-5);
    assert!((jres_nt.get("top_p").unwrap().as_f64().unwrap() - 0.8).abs() < 1e-5);

    // 4. Anthropic /v1/messages & Ollama /api/chat succeed with thinking off/on & preset resolution.
    let (ca, ba) = http_req(
        h_pre.local_addr(),
        "POST",
        "/v1/messages",
        r#"{"model":"qwen4-test","max_tokens":4,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Hi"}]}"#,
    );
    assert_eq!(ca, 200, "{ba}");

    let (co, bo) = http_req(
        h_pre.local_addr(),
        "POST",
        "/api/chat",
        r#"{"model":"qwen4-test","stream":false,"think":false,"options":{"num_predict":4},"messages":[{"role":"user","content":"Hi"}]}"#,
    );
    assert_eq!(co, 200, "{bo}");

    h_base.shutdown();
    h_pre.shutdown();
    j_base.join().unwrap();
    j_pre.join().unwrap();
}

#[test]
fn chat_template_kwargs_default_thinking_mode_and_override() {
    let (m, tok) = tiny_model_with_arch(Some(SamplingArch::Qwen4Exp));
    let mut cfg = base_serve_cfg("qwen4-nt");
    cfg.chat_template_kwargs = Some(r#"{"enable_thinking":false}"#.into());
    let (h, jh) = spawn_server(m, tok, cfg);

    // GET /props startup default mode reflects Non-Thinking preset (temp=0.7, top_p=0.8, pp=1.5).
    let (cp, bp) = http_req(h.local_addr(), "GET", "/props", "");
    assert_eq!(cp, 200);
    let jp = json::parse(&bp).unwrap();
    let dparams = jp.get("default_generation_settings").unwrap().get("params").unwrap();
    assert!((dparams.get("temperature").unwrap().as_f64().unwrap() - 0.7).abs() < 1e-5);
    assert!((dparams.get("top_p").unwrap().as_f64().unwrap() - 0.8).abs() < 1e-5);
    assert!((dparams.get("presence_penalty").unwrap().as_f64().unwrap() - 1.5).abs() < 1e-5);

    // Request omitting thinking controls inherits Non-Thinking preset on /v1/responses.
    let (c1, b1) = http_req(
        h.local_addr(),
        "POST",
        "/v1/responses",
        r#"{"model":"qwen4-nt","input":"Hi","max_output_tokens":4}"#,
    );
    assert_eq!(c1, 200, "{b1}");
    let j1 = json::parse(&b1).unwrap();
    assert!((j1.get("temperature").unwrap().as_f64().unwrap() - 0.7).abs() < 1e-5);

    // Per-request enable_thinking: true overrides server default_kwargs back to Thinking preset.
    let (c2, b2) = http_req(
        h.local_addr(),
        "POST",
        "/v1/responses",
        r#"{"model":"qwen4-nt","input":"Hi","max_output_tokens":4,"enable_thinking":true}"#,
    );
    assert_eq!(c2, 200, "{b2}");
    let j2 = json::parse(&b2).unwrap();
    assert!((j2.get("temperature").unwrap().as_f64().unwrap() - 1.0).abs() < 1e-5);

    // Direct helper check for chat_template_kwargs precedence.
    let def_off = vec![("enable_thinking".to_string(), Json::Bool(false))];
    assert!(thinking_disabled_with_defaults(&json::parse(r#"{}"#).unwrap(), &def_off));
    assert!(!thinking_disabled_with_defaults(&json::parse(r#"{"enable_thinking":true}"#).unwrap(), &def_off));
    assert!(thinking_disabled_with_defaults(
        &json::parse(r#"{"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}}"#).unwrap(),
        &[]
    ));

    h.shutdown();
    jh.join().unwrap();
}

#[test]
fn bounds_and_narrowing_http_400_and_200() {
    let (m, tok) = tiny_model_with_arch(Some(SamplingArch::Qwen4Exp));
    let (h, jh) = spawn_server(m, tok, base_serve_cfg("qwen4-bounds"));

    // Invalid bounds & f64->f32 narrowing -> fail-closed HTTP 400 with exact pinned strings.
    let bad_cases = [
        (r#"{"presence_penalty":-2.0001,"messages":[{"role":"user","content":"hi"}]}"#, "presence_penalty must be finite and in [-2.0, 2.0], got "),
        (r#"{"presence_penalty":2.0001,"messages":[{"role":"user","content":"hi"}]}"#, "presence_penalty must be finite and in [-2.0, 2.0], got "),
        (r#"{"presence_penalty":1e39,"messages":[{"role":"user","content":"hi"}]}"#, "presence_penalty must be finite and in [-2.0, 2.0], got inf"),
        (r#"{"presence_penalty":-1e39,"messages":[{"role":"user","content":"hi"}]}"#, "presence_penalty must be finite and in [-2.0, 2.0], got -inf"),
        (r#"{"frequency_penalty":-2.0001,"messages":[{"role":"user","content":"hi"}]}"#, "frequency_penalty must be finite and in [-2.0, 2.0], got "),
        (r#"{"frequency_penalty":2.0001,"messages":[{"role":"user","content":"hi"}]}"#, "frequency_penalty must be finite and in [-2.0, 2.0], got "),
        (r#"{"frequency_penalty":1e39,"messages":[{"role":"user","content":"hi"}]}"#, "frequency_penalty must be finite and in [-2.0, 2.0], got inf"),
        (r#"{"frequency_penalty":-1e39,"messages":[{"role":"user","content":"hi"}]}"#, "frequency_penalty must be finite and in [-2.0, 2.0], got -inf"),
        (r#"{"temperature":-0.01,"messages":[{"role":"user","content":"hi"}]}"#, "temperature must be finite and in [0.0, inf), got "),
        (r#"{"temperature":1e39,"messages":[{"role":"user","content":"hi"}]}"#, "temperature must be finite and in [0.0, inf), got inf"),
        (r#"{"top_p":-0.01,"messages":[{"role":"user","content":"hi"}]}"#, "top_p must be finite and in [0.0, 1.0], got "),
        (r#"{"top_p":1.01,"messages":[{"role":"user","content":"hi"}]}"#, "top_p must be finite and in [0.0, 1.0], got "),
        (r#"{"top_p":1e39,"messages":[{"role":"user","content":"hi"}]}"#, "top_p must be finite and in [0.0, 1.0], got inf"),
        (r#"{"min_p":-0.01,"messages":[{"role":"user","content":"hi"}]}"#, "min_p must be finite and in [0.0, 1.0], got "),
        (r#"{"min_p":1.01,"messages":[{"role":"user","content":"hi"}]}"#, "min_p must be finite and in [0.0, 1.0], got "),
        (r#"{"min_p":1e39,"messages":[{"role":"user","content":"hi"}]}"#, "min_p must be finite and in [0.0, 1.0], got inf"),
        (r#"{"top_k":-1,"messages":[{"role":"user","content":"hi"}]}"#, "\"top_k\" must be a non-negative integer"),
    ];
    for (body, want) in bad_cases {
        let (code, resp) = http_req(h.local_addr(), "POST", "/v1/chat/completions", body);
        assert_eq!(code, 400, "body={body} resp={resp}");
        let msg = json::parse(&resp)
            .unwrap()
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Json::as_str)
            .unwrap()
            .to_string();
        assert!(msg.contains(want), "body={body} expected {want:?} in {msg:?}");
    }

    // Valid boundary values -> HTTP 200 (-2.0, 2.0, -0.0 -> +0.0, 0.0, 1.0).
    for ok_body in [
        r#"{"temperature":0.0,"presence_penalty":-2.0,"frequency_penalty":2.0,"top_p":0.0,"min_p":1.0,"max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"temperature":-0.0,"presence_penalty":-0.0,"top_p":1.0,"min_p":0.0,"top_k":0,"max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#,
    ] {
        let (code, resp) = http_req(h.local_addr(), "POST", "/v1/chat/completions", ok_body);
        assert_eq!(code, 200, "body={ok_body} resp={resp}");
    }

    h.shutdown();
    jh.join().unwrap();
}

#[test]
fn malformed_generation_config_hardening_and_size_cap() {
    // 1. Missing file -> silent, empty defaults (fallback to L4).
    let d_missing = temp_dir("gc-missing");
    let (defs, warns) = load_generation_config_with_warnings(&d_missing);
    assert!(defs.is_empty());
    assert!(warns.is_empty());

    // 2. Trailing comma -> warns + ignores file.
    let d_comma = temp_dir("gc-comma");
    std::fs::write(d_comma.join("generation_config.json"), r#"{"temperature": 0.5,}"#).unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_comma);
    assert!(defs.is_empty());
    assert_eq!(warns.len(), 1);
    assert!(warns[0].starts_with("sampling defaults: ignoring "), "{}", warns[0]);

    // 3. Non-object root `[]` -> warns + ignores file.
    let d_arr = temp_dir("gc-arr");
    std::fs::write(d_arr.join("generation_config.json"), "[]").unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_arr);
    assert!(defs.is_empty());
    assert_eq!(warns.len(), 1);
    assert!(warns[0].contains("root must be a JSON object"), "{}", warns[0]);

    // 4. Size cap: 1_048_577 bytes -> exact pinned warning + ignores file.
    let d_big = temp_dir("gc-big");
    let big_path = d_big.join("generation_config.json");
    let mut big = vec![b' '; MAX_GENERATION_CONFIG_BYTES + 1];
    big[0] = b'{';
    big[MAX_GENERATION_CONFIG_BYTES] = b'}';
    std::fs::write(&big_path, &big).unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_big);
    assert!(defs.is_empty());
    assert_eq!(
        warns,
        vec![format!(
            "sampling defaults: ignoring {}: exceeds 1048576 byte limit",
            big_path.display()
        )]
    );

    // 5. Non-regular file (subdirectory named generation_config.json).
    let d_nonfile = temp_dir("gc-nonfile");
    let sub = d_nonfile.join("generation_config.json");
    std::fs::create_dir(&sub).unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_nonfile);
    assert!(defs.is_empty());
    assert_eq!(
        warns,
        vec![format!("sampling defaults: ignoring {}: not a regular file", sub.display())]
    );

    // 6. Per-field skip: bad presence_penalty + good top_k & repetition_penalty.
    let d_partial = temp_dir("gc-partial");
    let partial_path = d_partial.join("generation_config.json");
    std::fs::write(
        &partial_path,
        r#"{"presence_penalty": 9.0, "top_k": 20, "repetition_penalty": 1.15, "temperature": 1e-40}"#,
    )
    .unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_partial);
    assert_eq!(defs.top_k, Some(20));
    assert_eq!(defs.repeat_penalty, Some(1.15));
    assert_eq!(defs.presence_penalty, None);
    assert_eq!(defs.temperature, None); // subnormal rejected
    assert_eq!(warns.len(), 2, "{warns:?}");
    assert!(
        warns.iter().any(|w| w.starts_with(&format!("sampling defaults: ignoring {} field \"presence_penalty\": ", partial_path.display()))),
        "{warns:?}"
    );
    assert!(
        warns.iter().any(|w| w.starts_with(&format!("sampling defaults: ignoring {} field \"temperature\": ", partial_path.display()))),
        "{warns:?}"
    );

    // 7. "do_sample": false -> exact pinned warning, skips stochastic keys, preserves non-stochastic keys.
    let d_nosample = temp_dir("gc-nosample");
    let ns_path = d_nosample.join("generation_config.json");
    std::fs::write(
        &ns_path,
        r#"{"do_sample": false, "temperature": 0.8, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "presence_penalty": 0.5, "repetition_penalty": 1.1}"#,
    )
    .unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&d_nosample);
    assert_eq!(
        warns,
        vec![format!(
            "sampling defaults: ignoring stochastic fields in {}: do_sample is false",
            ns_path.display()
        )]
    );
    assert_eq!(defs.temperature, None);
    assert_eq!(defs.top_p, None);
    assert_eq!(defs.top_k, None);
    assert_eq!(defs.min_p, None);
    assert_eq!(defs.presence_penalty, Some(0.5));
    assert_eq!(defs.repeat_penalty, Some(1.1));
    // Lower layer L4 fills skipped stochastic keys while preserving L3 non-stochastic keys.
    let resolved = ResolvedSamplingConfig::build(Some(SamplingArch::Qwen4Exp), Some(&d_nosample), true, SamplingDefaults::default());
    let p = resolved.resolved_params(false);
    assert_eq!(p.temperature, 1.0); // L4 Qwen4 Thinking
    assert_eq!(p.top_p, 0.95); // L4
    assert_eq!(p.top_k, 20); // L4
    assert_eq!(p.presence_penalty, 0.5); // L3 preserved!
    assert_eq!(p.repeat_penalty, 1.1); // L3 preserved!

    // 8. `.gguf` file path is NEVER probed even if a malformed generation_config.json sits next to it.
    let d_gguf = temp_dir("gc-gguf");
    let gguf_file = d_gguf.join("model.gguf");
    std::fs::write(&gguf_file, b"GGUF").unwrap();
    std::fs::write(d_gguf.join("generation_config.json"), "{bad json").unwrap();
    let (defs, warns) = load_generation_config_with_warnings(&gguf_file);
    assert!(defs.is_empty());
    assert!(warns.is_empty());

    for d in [d_missing, d_comma, d_arr, d_big, d_nonfile, d_partial, d_nosample, d_gguf] {
        std::fs::remove_dir_all(&d).ok();
    }
}

#[test]
fn models_config_refuses_sampling_default_cli_flags() {
    let cases = [
        ("--no-arch-sampling-defaults", "arch_sampling_defaults"),
        ("--temp", "sampling_defaults.temperature"),
        ("--temperature", "sampling_defaults.temperature"),
        ("--top-p", "sampling_defaults.top_p"),
        ("--top-k", "sampling_defaults.top_k"),
        ("--min-p", "sampling_defaults.min_p"),
        ("--presence-penalty", "sampling_defaults.presence_penalty"),
        ("--pres-penalty", "sampling_defaults.presence_penalty"),
    ];
    for (flag, field) in cases {
        let err = check_models_config_cli_flags([flag]).unwrap_err();
        let want = format!(
            "with --models-config only --host, --port, --api-key, --metrics, --memory-budget, --prefill-time-budget-ms, --prefetch and --no-mmap apply on the command line; refusing {flag} (set \"{field}\" in the file, per model or under \"defaults\")"
        );
        assert!(matches!(err, Error::InvalidArgument(ref m) if m == &want), "flag={flag} err={err:?}");
    }
}

#[test]
fn refuses_sampling_default_options() {
    assert!(refuse_decoder_options(&ServeConfig::default()).is_ok());

    let no_arch = ServeConfig { arch_sampling_defaults: false, ..ServeConfig::default() };
    let err = refuse_decoder_options(&no_arch).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "--no-arch-sampling-defaults does not apply to a bidirectional encoder model"),
        "{err:?}"
    );

    let with_defaults = ServeConfig {
        sampling_defaults: SamplingDefaults { temperature: Some(0.7), ..SamplingDefaults::default() },
        ..ServeConfig::default()
    };
    let err = refuse_decoder_options(&with_defaults).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "sampling default options (--temp/--top-p/--top-k/--min-p/--presence-penalty) does not apply to a bidirectional encoder model"),
        "{err:?}"
    );
}

#[test]
fn rejects_invalid_server_defaults() {
    // 1. Direct ServeConfig::validate() & validate_serve_sampling (ServerConfig mode, incl. subnormal temp).
    for bad in [
        SamplingDefaults { temperature: Some(-0.01), ..Default::default() },
        SamplingDefaults { temperature: Some(1e-40), ..Default::default() },
        SamplingDefaults { temperature: Some(f32::INFINITY), ..Default::default() },
        SamplingDefaults { top_p: Some(-0.01), ..Default::default() },
        SamplingDefaults { top_p: Some(1.01), ..Default::default() },
        SamplingDefaults { min_p: Some(-0.01), ..Default::default() },
        SamplingDefaults { min_p: Some(1.01), ..Default::default() },
        SamplingDefaults { presence_penalty: Some(-2.0001), ..Default::default() },
        SamplingDefaults { presence_penalty: Some(2.0001), ..Default::default() },
        SamplingDefaults { presence_penalty: Some(f32::NEG_INFINITY), ..Default::default() },
        SamplingDefaults { frequency_penalty: Some(2.0001), ..Default::default() },
        SamplingDefaults { repeat_penalty: Some(0.0), ..Default::default() },
        SamplingDefaults { repeat_penalty: Some(1e-40), ..Default::default() },
    ] {
        assert!(validate_serve_sampling(&bad, ValidationMode::ServerConfig).is_err(), "{bad:?}");
        let cfg = ServeConfig { sampling_defaults: bad, ..ServeConfig::default() };
        assert!(matches!(cfg.validate(), Err(Error::InvalidArgument(_))), "{bad:?}");
    }

    // 2. --models-config JSON parsing: valid inheritance + invalid values rejected pre-bind.
    let ok = parse_router_config_json(
        r#"{
            "defaults": {
                "arch_sampling_defaults": true,
                "sampling_defaults": { "temperature": 0.8, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "presence_penalty": -0.0 }
            },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "arch_sampling_defaults": false, "sampling_defaults": { "temperature": 0.4 } }
            ]
        }"#,
    )
    .unwrap();
    assert!(ok.models[0].serve.arch_sampling_defaults);
    assert_eq!(ok.models[0].serve.sampling_defaults.temperature, Some(0.8));
    assert_eq!(ok.models[0].serve.sampling_defaults.presence_penalty.unwrap().to_bits(), 0.0f32.to_bits());
    assert!(!ok.models[1].serve.arch_sampling_defaults);
    assert_eq!(ok.models[1].serve.sampling_defaults.temperature, Some(0.4));
    assert_eq!(ok.models[1].serve.sampling_defaults.top_p, Some(0.9)); // inherited

    for (field, bad_val) in [
        ("temperature", "-0.01"),
        ("temperature", "1e39"),
        ("temperature", "1e-40"),
        ("top_p", "-0.01"),
        ("top_p", "1.01"),
        ("top_p", "1e39"),
        ("min_p", "-0.01"),
        ("min_p", "1.01"),
        ("min_p", "1e39"),
        ("top_k", "-1"),
        ("presence_penalty", "-2.0001"),
        ("presence_penalty", "2.0001"),
        ("presence_penalty", "1e39"),
        ("presence_penalty", "-1e39"),
    ] {
        let raw = format!(
            r#"{{ "models": [ {{ "alias": "a", "path": "/tmp/a.gguf", "sampling_defaults": {{ "{field}": {bad_val} }} }} ] }}"#
        );
        let err = parse_router_config_json(&raw).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref m) if m.starts_with(&format!("{field} must be "))),
            "field={field} val={bad_val} err={err:?}"
        );
    }

    // 3. CLI flag parser helper.
    let mut dst = SamplingDefaults::default();
    assert!(parse_cli_sampling_flag("--temp", "-0.0", &mut dst).is_ok());
    assert_eq!(dst.temperature.unwrap().to_bits(), 0.0f32.to_bits());
    assert!(parse_cli_sampling_flag("--presence-penalty", "-2.0", &mut dst).is_ok());
    assert!(parse_cli_sampling_flag("--pres-penalty", "2.0", &mut dst).is_ok());
    assert!(parse_cli_sampling_flag("--top-k", "0", &mut dst).is_ok());
    for (flag, val) in [
        ("--temp", "-0.01"),
        ("--temperature", "1e39"),
        ("--temp", "1e-40"),
        ("--top-p", "1.01"),
        ("--top-p", "-0.01"),
        ("--min-p", "1e39"),
        ("--top-k", "-1"),
        ("--presence-penalty", "2.0001"),
        ("--pres-penalty", "-1e39"),
    ] {
        assert!(parse_cli_sampling_flag(flag, val, &mut dst).is_err(), "{flag} {val}");
    }
}

#[test]
fn props_schema_canonicalization_and_router_parity() {
    // 1. Single-model /props with NemoChonk + -0.0 presence_penalty canonicalized to 0.
    let (m_single, tok_single) = tiny_model_with_arch(Some(SamplingArch::NemoChonk));
    let mut cfg = base_serve_cfg("nemochonk-alias");
    cfg.sampling_defaults.presence_penalty = Some(-0.0);
    let (h, jh) = spawn_server(m_single, tok_single, cfg);

    let (code, body) = http_req(h.local_addr(), "GET", "/props", "");
    assert_eq!(code, 200);
    assert!(!body.contains("-0"), "/props must never emit -0: {body}");
    let j = json::parse(&body).unwrap();
    assert_eq!(j.get("total_slots").unwrap().as_u64(), Some(1));
    assert_eq!(j.get("model_alias").unwrap().as_str(), Some("nemochonk-alias"));
    assert_eq!(j.get("exec_mode").unwrap().as_str(), Some("exact"));
    let dgs = j.get("default_generation_settings").unwrap();
    assert_eq!(dgs.get("n_ctx").unwrap().as_u64(), Some(256));
    assert_eq!(dgs.get("n_predict").unwrap().as_u64(), Some(32));
    let dparams = dgs.get("params").unwrap();
    assert_eq!(dparams.get("temperature").unwrap().as_f64(), Some(1.0));
    assert_eq!(dparams.get("top_p").unwrap().as_f64(), Some(1.0));
    assert!((dparams.get("min_p").unwrap().as_f64().unwrap() - 0.005).abs() < 1e-6);
    assert_eq!(dparams.get("presence_penalty").unwrap().as_f64(), Some(0.0));
    assert_eq!(dparams.get("repeat_last_n").unwrap().as_u64(), Some(64));

    let sd = j.get("sampling_defaults").unwrap();
    assert_eq!(sd.get("arch").unwrap().as_str(), Some("nemochonk"));
    assert_eq!(sd.get("arch_defaults_enabled").unwrap().as_bool(), Some(true));
    assert_eq!(sd.get("source").unwrap().as_str(), Some("mixed"));
    assert!(sd.get("thinking").unwrap().as_object().is_some());
    assert!(sd.get("non_thinking").unwrap().as_object().is_some());
    h.shutdown();
    jh.join().unwrap();

    // 2. Alias substring must NEVER trigger a preset (unknown arch named "qwen4-alias" -> arch: null, engine_default).
    let (m_unk, tok_unk) = tiny_model_with_arch(None);
    let (h_unk, jh_unk) = spawn_server(m_unk, tok_unk, base_serve_cfg("qwen4-alias"));
    let (code_u, body_u) = http_req(h_unk.local_addr(), "GET", "/props", "");
    assert_eq!(code_u, 200);
    let ju = json::parse(&body_u).unwrap();
    let sdu = ju.get("sampling_defaults").unwrap();
    assert!(sdu.get("arch").unwrap().is_null());
    assert_eq!(sdu.get("source").unwrap().as_str(), Some("engine_default"));
    assert_eq!(ju.get("default_generation_settings").unwrap().get("params").unwrap().get("temperature").unwrap().as_f64(), Some(0.0));
    h_unk.shutdown();
    jh_unk.join().unwrap();

    // 3. Multi-model router /props uses the exact same shared format_props_json.
    let (m_r, tok_r) = tiny_model_with_arch(Some(SamplingArch::Gemma4));
    let entry = ModelEntryConfig::from_serve("g4", None, base_serve_cfg("g4"));
    let pre = PreloadedModel { cfg: entry, model: m_r, draft: None, tok: tok_r };
    let rcfg = RouterConfig { port: 0, default_model: Some("g4".into()), ..RouterConfig::default() };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let rjh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, rcfg, vec![pre], vec![], Some(tx)).unwrap();
        res.unwrap();
    });
    let rh = rx.recv().unwrap();
    let (code_r, body_r) = http_req(rh.local_addr(), "GET", "/props?model=g4", "");
    assert_eq!(code_r, 200, "{body_r}");
    let jr = json::parse(&body_r).unwrap();
    assert_eq!(jr.get("sampling_defaults").unwrap().get("arch").unwrap().as_str(), Some("gemma4"));
    assert_eq!(jr.get("sampling_defaults").unwrap().get("source").unwrap().as_str(), Some("arch_preset"));
    assert_eq!(jr.get("default_generation_settings").unwrap().get("params").unwrap().get("top_k").unwrap().as_u64(), Some(64));
    rh.shutdown();
    rjh.join().unwrap();

    // 4. Verify all 5 source provenance labels: engine_default, cli, generation_config, arch_preset, mixed.
    let d_gc = temp_dir("props-src");
    std::fs::write(d_gc.join("generation_config.json"), r#"{"temperature": 0.65, "top_p": 0.9, "top_k": 20}"#).unwrap();
    let only_cli = ResolvedSamplingConfig::build(
        Some(SamplingArch::Qwen4Exp),
        None,
        false,
        SamplingDefaults { temperature: Some(0.5), ..Default::default() },
    );
    assert_eq!(only_cli.source_label(false), "cli");
    let only_gc = ResolvedSamplingConfig::build(Some(SamplingArch::Qwen3), Some(&d_gc), true, SamplingDefaults::default());
    assert_eq!(only_gc.source_label(false), "generation_config");
    let only_arch = ResolvedSamplingConfig::build(Some(SamplingArch::Qwen3), None, true, SamplingDefaults::default());
    assert_eq!(only_arch.source_label(false), "arch_preset");
    let only_eng = ResolvedSamplingConfig::build(None, None, true, SamplingDefaults::default());
    assert_eq!(only_eng.source_label(false), "engine_default");
    let mixed = ResolvedSamplingConfig::build(
        Some(SamplingArch::Qwen4Exp),
        Some(&d_gc),
        true,
        SamplingDefaults { min_p: Some(0.05), ..Default::default() },
    );
    assert_eq!(mixed.source_label(false), "mixed");
    std::fs::remove_dir_all(&d_gc).ok();
}

#[test]
fn cli_invalid_sampling_flag_exits_2_with_pinned_message() {
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    for (flag, val, expected_range) in [
        ("--temp", "-0.01", "a finite float >= 0.0"),
        ("--temperature", "1e39", "a finite float >= 0.0"),
        ("--top-p", "1.01", "a finite float in [0.0, 1.0]"),
        ("--min-p", "-0.01", "a finite float in [0.0, 1.0]"),
        ("--top-k", "-1", "a non-negative integer"),
        ("--presence-penalty", "2.0001", "a finite float in [-2.0, 2.0]"),
        ("--pres-penalty", "-1e39", "a finite float in [-2.0, 2.0]"),
    ] {
        let out = std::process::Command::new(bin)
            .args(["serve", flag, val, "/nonexistent/model.gguf"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "flag={flag} val={val}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let want = format!("{flag}: expected {expected_range}, got \"{val}\"");
        assert!(stderr.contains(&want), "flag={flag} val={val} want={want:?} stderr={stderr}");
    }
}
