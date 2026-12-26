//! Integration tests for `tq4-kv-s3-cli-serve-accounting`:
//! - CLI / `--models-config` parsing & pinned refusals (`--kv-quant tq4|tq-k8v4`,
//!   `--[no-]kv-tq4-protect-boundaries`)
//! - `resolve_kv_config` MLA auto-bypass + pinned stderr notice + `store_dt(F32)` widening fix
//! - Fail-closed draft/MTP constructor guards (`DraftModelProposer::new`,
//!   `generate_speculative_chain`, `check_draft_arch`, `MtpHeadRef::new_state`)
//! - End-to-end `serve_with_listener_spec` with TQ4 target + draft (`for_draft`) + `GET /props`
//!   `"kv_quant"` and MLA auto-bypass `"kv_quant":"none"`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
#[path = "../deepseek2/fixture.rs"]
mod ds2_fixture;

#[path = "../../examples/eval_ppl/main.rs"]
mod eval_ppl_cli;

use rustymetal::gguf::{ArrayValue, GgufLoadOptions, Header, Value};
use rustymetal::json;
use rustymetal::kvcache::{
    ERR_DRAFT_MTP_TQ4, ERR_TQ4_PROTECT_REQUIRES_TQ4, KvCacheConfig, KvQuant, check_flash_kv,
    parse_kv_quant, resolve_kv_config,
};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::offload::cli::{parse_kv_flag, validate_kv_cli_flags};
use rustymetal::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustymetal::serve::{
    ServeConfig, check_draft_arch, check_models_config_cli_flags, parse_router_config_json,
    serve_with_listener, serve_with_listener_spec,
};
use rustymetal::spec::{DraftModelProposer, generate_speculative_chain};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

const V: usize = 64;

fn build_tiny_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0..V - 4).map(|i| format!("t{i}")).collect();
    let mut types = vec![1i32; V - 4];
    for sp in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<pad>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32((V - 3) as u32)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

fn build_gqa_model_64(dev: Device, seed: u64, layers: usize) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 128,
            "num_hidden_layers": {layers},
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 64,
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = seed;
    let mut next = |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, 128], 0.3, 0.0);
    put("model.norm.weight".into(), &[128], 0.1, 1.0);
    put("lm_head.weight".into(), &[V, 128], 0.2, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[128], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[128, 128], 0.2, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[128, 128], 0.2, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[128, 128], 0.2, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[128, 128], 0.2, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[64], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[64], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[128], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[64, 128], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[64, 128], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[128, 64], 0.2, 0.0);
    }
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let (head, body) = buf.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body.to_string())
}

#[test]
fn cli_and_models_config_tq4_flags_and_refusals() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Shared offload::cli boolean parser + validator
    let mut kv = KvCacheConfig::default();
    let mut explicit = false;
    assert!(parse_kv_flag("--no-kv-tq4-protect-boundaries", &mut kv, &mut explicit));
    assert!(explicit && !kv.tq4_protect_boundaries);
    assert_eq!(validate_kv_cli_flags(&kv, explicit, false).unwrap_err(), ERR_TQ4_PROTECT_REQUIRES_TQ4);
    kv.quant = parse_kv_quant("tq4").unwrap();
    assert!(validate_kv_cli_flags(&kv, explicit, false).is_ok());
    assert!(parse_kv_flag("--kv-tq4-protect-boundaries", &mut kv, &mut explicit));
    assert!(kv.tq4_protect_boundaries);
    kv.quant = parse_kv_quant("tq-k8v4").unwrap();
    assert!(validate_kv_cli_flags(&kv, explicit, false).is_ok());
    kv.quant = parse_kv_quant("q8").unwrap();
    assert_eq!(validate_kv_cli_flags(&kv, explicit, false).unwrap_err(), ERR_TQ4_PROTECT_REQUIRES_TQ4);

    // --models-config JSON parsing & refusal
    let ok_json = parse_router_config_json(
        r#"{
            "defaults": { "kv_quant": "tq4", "kv_tq4_protect_boundaries": false },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "kv_quant": "tq-k8v4", "kv_tq4_protect_boundaries": true },
                { "alias": "c", "path": "/tmp/c.gguf", "kv_quant": "q8" },
                { "alias": "d", "path": "/tmp/d.gguf", "kv_quant": "none" }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(ok_json.models[0].serve.kv_config.quant, Some(KvQuant::Tq4));
    assert!(!ok_json.models[0].serve.kv_config.tq4_protect_boundaries);
    assert_eq!(ok_json.models[1].serve.kv_config.quant, Some(KvQuant::TqK8V4));
    assert!(ok_json.models[1].serve.kv_config.tq4_protect_boundaries);
    assert_eq!(ok_json.models[2].serve.kv_config.quant, Some(KvQuant::Q8));
    assert!(ok_json.models[2].serve.kv_config.tq4_protect_boundaries, "non-TQ4 override resets inherited flag");
    assert_eq!(ok_json.models[3].serve.kv_config.quant, None);
    assert!(ok_json.models[3].serve.kv_config.tq4_protect_boundaries);

    let bad_override = parse_router_config_json(
        r#"{
            "defaults": { "kv_quant": "tq4", "kv_tq4_protect_boundaries": false },
            "models": [ { "alias": "a", "path": "/tmp/a.gguf", "kv_quant": "q8", "kv_tq4_protect_boundaries": false } ]
        }"#,
    )
    .unwrap_err();
    assert!(
        matches!(bad_override, Error::InvalidArgument(ref m) if m == ERR_TQ4_PROTECT_REQUIRES_TQ4),
        "{bad_override:?}"
    );

    let bad_defaults = parse_router_config_json(
        r#"{
            "defaults": { "kv_tq4_protect_boundaries": false },
            "models": [ { "alias": "a", "path": "/tmp/a.gguf", "kv_quant": "q8" } ]
        }"#,
    )
    .unwrap_err();
    assert!(
        matches!(bad_defaults, Error::InvalidArgument(ref m) if m == ERR_TQ4_PROTECT_REQUIRES_TQ4),
        "{bad_defaults:?}"
    );

    let bad_json = parse_router_config_json(
        r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf", "kv_quant": "q8", "kv_tq4_protect_boundaries": true } ] }"#,
    )
    .unwrap_err();
    assert!(matches!(bad_json, Error::InvalidArgument(ref m) if m == ERR_TQ4_PROTECT_REQUIRES_TQ4), "{bad_json:?}");

    let cli_hint = check_models_config_cli_flags(["--kv-tq4-protect-boundaries", "--no-kv-tq4-protect-boundaries"])
        .unwrap_err()
        .to_string();
    assert!(cli_hint.contains("--kv-tq4-protect-boundaries (set \"kv_tq4_protect_boundaries\""), "{cli_hint}");
    assert!(cli_hint.contains("--no-kv-tq4-protect-boundaries (set \"kv_tq4_protect_boundaries\""), "{cli_hint}");

    // eval_ppl CLI flags & flash support
    let a = eval_ppl_cli::parse_args(
        ["-m", "m.gguf", "-f", "c.txt", "--attn", "flash", "--kv-quant", "tq4", "--no-kv-tq4-protect-boundaries"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    let (attn, cfg) = a.kv_mode().unwrap().unwrap();
    assert_eq!(attn, rustymetal::AttnImpl::Flash);
    assert_eq!(cfg.quant, Some(KvQuant::Tq4));
    assert!(!cfg.tq4_protect_boundaries);
    check_flash_kv(false, cfg.quant).unwrap();
    assert!(check_flash_kv(true, cfg.quant).is_err());

    let bad_eval = eval_ppl_cli::parse_args(
        ["-m", "m.gguf", "-f", "c.txt", "--kv-quant", "q8", "--kv-tq4-protect-boundaries"]
            .into_iter()
            .map(String::from),
    )
    .unwrap_err();
    assert_eq!(bad_eval, ERR_TQ4_PROTECT_REQUIRES_TQ4);
}

#[test]
fn mla_auto_bypass_notice_store_dt_and_mtp_guards() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = ds2_fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, V).unwrap();
    let mla = ds2_fixture::load("tq4_s3_mla", &bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
    assert_eq!(mla.activation_dtype(), Dtype::F32);

    // 1. Tq4 & TqK8V4 auto-bypass with exact pinned stderr notice + BF16 default store_dt (no F32 widening)
    for (q, mode_str) in [(KvQuant::Tq4, "tq4"), (KvQuant::TqK8V4, "tq-k8v4")] {
        let cfg = KvCacheConfig { quant: Some(q), tq4_protect_boundaries: true, ..Default::default() };
        let (resolved, notice) = resolve_kv_config(&mla, cfg);
        assert_eq!(resolved.quant, None);
        assert_eq!(resolved.store_dt(Dtype::F32), Dtype::BF16);
        assert_eq!(
            notice.as_deref(),
            Some(format!(
                "preflight: note: --kv-quant {mode_str} bypassed on compressed MLA latent cache (keeping bf16 c_kv + k_rope)"
            )
            .as_str())
        );
        // Idempotent second call produces no duplicate notice
        let (resolved2, notice2) = resolve_kv_config(&mla, resolved);
        assert_eq!(resolved2, resolved);
        assert!(notice2.is_none());
        // Resolved cache builds and runs forward cleanly
        let mut cache = mla.new_cache_with(resolved).unwrap();
        let logits = mla.forward(&[1, 2, 3], &mut cache, true).unwrap();
        assert_eq!(logits.shape(), &[1, V]);
    }

    // Explicit F32 store_dtype is preserved in notice and resolved store_dt
    let cfg_f32 = KvCacheConfig { quant: Some(KvQuant::Tq4), store_dtype: Some(Dtype::F32), ..Default::default() };
    let (res_f32, notice_f32) = resolve_kv_config(&mla, cfg_f32);
    assert_eq!(res_f32.store_dt(Dtype::F32), Dtype::F32);
    assert_eq!(
        notice_f32.as_deref(),
        Some("preflight: note: --kv-quant tq4 bypassed on compressed MLA latent cache (keeping f32 c_kv + k_rope)")
    );

    // Unbypassed Q8 fails closed in new_cache_with (protects --low-mem probe)
    assert!(mla.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }).is_err());

    // 2. MtpHeadRef::new_state fail-closed guard on Tq4 & TqK8V4; succeeds with for_draft()
    let mtp = mla.mtp_head().expect("synthetic deepseek2 has MTP head");
    for q in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let bad = KvCacheConfig { quant: Some(q), ..Default::default() };
        let err = mtp.new_state(bad).err().unwrap();
        assert!(matches!(err, Error::InvalidArgument(ref s) if s == ERR_DRAFT_MTP_TQ4), "{err:?}");
        assert!(mtp.new_state(bad.for_draft()).is_ok());
    }

    // 3. Non-MLA GQA passes resolve_kv_config untouched with no notice
    let gqa = build_gqa_model_64(Device::Cpu, 17, 3);
    let tq4_cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() };
    let (res_gqa, notice_gqa) = resolve_kv_config(&gqa, tq4_cfg);
    assert_eq!(res_gqa, tq4_cfg);
    assert!(notice_gqa.is_none());
}

#[test]
fn draft_constructor_guards_and_serve_props_wiring() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let target = build_gqa_model_64(Device::Cpu, 101, 3);
    let draft = build_gqa_model_64(Device::Cpu, 202, 2);
    let tok = build_tiny_tokenizer();

    // 1. All public draft guards fail closed on Tq4 & TqK8V4 verbatim
    for q in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let bad = KvCacheConfig { quant: Some(q), ..Default::default() };

        let e1 = DraftModelProposer::new(&draft, bad).err().unwrap();
        assert!(matches!(e1, Error::InvalidArgument(ref s) if s == ERR_DRAFT_MTP_TQ4), "{e1:?}");

        let e2 = check_draft_arch(&target, &draft, bad).err().unwrap();
        assert!(matches!(e2, Error::InvalidArgument(ref s) if s == ERR_DRAFT_MTP_TQ4), "{e2:?}");

        let mut cache = target.new_cache_with(bad).unwrap();
        let params = SamplerChainParams::default();
        let mut st = SamplerState::new(&params, DryBreakers::default(), &[1, 2]);
        let e3 = generate_speculative_chain(
            &target, &mut cache, &draft, bad, &[1, 2], 4, &[], &params, &mut st, Key::new(0), 2, |_| {},
        )
        .err()
        .unwrap();
        assert!(matches!(e3, Error::InvalidArgument(ref s) if s == ERR_DRAFT_MTP_TQ4), "{e3:?}");

        // With for_draft(), check_draft_arch, DraftModelProposer::new, and generate_speculative_chain all succeed
        check_draft_arch(&target, &draft, bad.for_draft()).unwrap();
        let _proposer = DraftModelProposer::new(&draft, bad.for_draft()).unwrap();
        let mut c_ok = target.new_cache_with(bad).unwrap();
        let mut st_ok = SamplerState::new(&params, DryBreakers::default(), &[1, 2]);
        let (out, _) = generate_speculative_chain(
            &target, &mut c_ok, &draft, bad.for_draft(), &[1, 2], 3, &[], &params, &mut st_ok, Key::new(0), 2, |_| {},
        )
        .unwrap();
        assert_eq!(out.len(), 3);
    }

    // 2. serve_with_listener_spec with TQ4 target + draft succeeds (using for_draft) and reports "kv_quant":"tq4" in /props
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let cfg = ServeConfig {
            slots: 1,
            ctx_size: 128,
            prefill_chunk: 64,
            kv_config: KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
            ..ServeConfig::default()
        };
        let t_ref = &target;
        let d_ref = &draft;
        let tok_ref = &tok;
        std::thread::scope(|s| {
            let jh = s.spawn(move || {
                let (_, res) = serve_with_listener_spec(listener, t_ref, Some(d_ref), tok_ref, cfg, Some(tx)).unwrap();
                res.unwrap();
            });
            let handle = rx.recv().unwrap();
            let (code, body) = http_get(handle.local_addr(), "/props");
            assert_eq!(code, 200, "{body}");
            let j = json::parse(&body).unwrap();
            assert_eq!(j.get("kv_quant").and_then(json::Json::as_str), Some("tq4"), "{body}");
            handle.shutdown();
            jh.join().unwrap();
        });
    }

    // 3. serve_with_listener on MLA model with TQ4 auto-bypasses and reports "kv_quant":"none" in /props
    {
        let bytes = ds2_fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, V).unwrap();
        let mla = ds2_fixture::load("tq4_s3_serve_mla", &bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let cfg = ServeConfig {
            slots: 1,
            ctx_size: 128,
            prefill_chunk: 64,
            kv_config: KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
            ..ServeConfig::default()
        };
        let m_ref = &mla;
        let tok_ref = &tok;
        std::thread::scope(|s| {
            let jh = s.spawn(move || {
                let (_, res) = serve_with_listener(listener, m_ref, tok_ref, cfg, Some(tx)).unwrap();
                res.unwrap();
            });
            let handle = rx.recv().unwrap();
            let (code, body) = http_get(handle.local_addr(), "/props");
            assert_eq!(code, 200, "{body}");
            let j = json::parse(&body).unwrap();
            assert_eq!(j.get("kv_quant").and_then(json::Json::as_str), Some("none"), "{body}");
            handle.shutdown();
            jh.join().unwrap();
        });
    }
}

#[test]
fn tq4_verify_five_through_sixteen_uses_packed_t1_decode() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = build_gqa_model_64(Device::Gpu, 72, 2);
    model.exec_mode = rustymetal::ExecMode::Fast;
    model.attn_impl = rustymetal::AttnImpl::Flash;
    for quant in [KvQuant::Tq4, KvQuant::TqK8V4, KvQuant::Q8] {
        let cfg = KvCacheConfig { quant: Some(quant), tq4_protect_boundaries: false, ..Default::default() };
        let mut cache = model.new_cache_with(cfg).unwrap();
        model.forward(&[7; 96], &mut cache, true).unwrap().eval().unwrap();
        let prefix = cache.len();
        let max_t = if quant == KvQuant::Q8 { 15 } else { 16 };
        let expected = if quant == KvQuant::Q8 { "FastFlashAttention" } else { "FastTq4FlashDecode" };
        for t in 5..=max_t {
            let logits = cache.forward_speculative(&model, &[9; 16][..t]).unwrap();
            assert!(rustymetal::graph_stats(&[&logits]).iter().any(|(name, _)| name == expected), "{quant:?} Tq={t}");
            assert!(logits.to_vec().unwrap().iter().all(|v| v.is_finite()));
            cache.truncate_speculative(prefix).unwrap();
        }
    }
}

#[test]
fn classic_mla_sparse_load_decode_and_non_mla_refusal() -> rustymetal::Result<()> {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = ds2_fixture::build_synthetic_deepseek2_latent_gguf(
        "deepseek2", 1, true, false, V, (16, 512, 64),
    )?;
    let mut mla = ds2_fixture::load("dyadic_mla", &bytes, Device::Gpu, GgufLoadOptions::default())?;
    mla.exec_mode = rustymetal::ExecMode::Fast;
    let cfg = KvCacheConfig {
        dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(1)),
        ..Default::default()
    };
    for quant in [None, Some(KvQuant::Tq4), Some(KvQuant::TqK8V4)] {
        let resolved = rustymetal::offload::cli::resolve_kv_at_load(
            "test", &mla, KvCacheConfig { quant, ..cfg }, None, 256, 1, false,
        )?;
        assert_eq!(resolved.quant, None);
        assert_eq!(resolved.dyadic_sparse, cfg.dyadic_sparse);
        assert!(mla.new_cache_with(resolved).is_ok());
    }
    let bad = KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..cfg };
    let err = rustymetal::offload::cli::resolve_kv_at_load("test", &mla, bad, None, 256, 1, false).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref e) if e == "mla_append: sliding-window and quantized MLA latent caches are not yet supported"));
    let zero = KvCacheConfig { dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(0)), ..cfg };
    let err = mla.new_cache_with(zero).err().unwrap();
    assert!(matches!(err, Error::InvalidArgument(ref e) if e == "dyadic sparse top_k must be >= 1"));
    let mtp = mla.mtp_head().unwrap();
    let err = mtp.new_state(cfg).err().unwrap();
    assert!(matches!(err, Error::InvalidArgument(ref e) if e == ERR_DRAFT_MTP_TQ4));
    let gqa = build_gqa_model_64(Device::Cpu, 17, 3);
    let err = rustymetal::offload::cli::resolve_kv_at_load("test", &gqa, cfg, None, 256, 1, false).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref e) if e == "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2"));

    let mut cache = mla.new_cache_with(cfg)?;
    mla.forward(&[1; 145], &mut cache, true)?.eval()?;
    let _ = rustymetal::alloc::kernel_profile();
    rustymetal::alloc::set_kernel_profile(true);
    let decode = mla.forward(&[2], &mut cache, true).and_then(|logits| logits.to_vec());
    rustymetal::alloc::set_kernel_profile(false);
    assert!(decode?.iter().all(|value| value.is_finite()));
    let profile = rustymetal::alloc::kernel_profile();
    assert!(profile.iter().any(|(label, _, _)| label == "t1_mla_dyadic_attn"), "{profile:?}");
    cache.truncate_stateless(0)?;
    assert_eq!(cache.bytes(), 0);
    Ok(())
}

#[test]
fn classic_mla_sparse_batch_decode_matches_independent_slots() -> rustymetal::Result<()> {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = ds2_fixture::build_synthetic_deepseek2_latent_gguf(
        "deepseek2", 0, false, false, V, (16, 512, 64),
    )?;
    let mut model = ds2_fixture::load("dyadic_mla_batch", &bytes, Device::Gpu, GgufLoadOptions::default())?;
    model.exec_mode = rustymetal::ExecMode::Fast;
    let cfg = KvCacheConfig {
        dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(1)),
        ..Default::default()
    };
    let prefill = |token, len| -> rustymetal::Result<_> {
        let mut cache = model.new_cache_with(cfg)?;
        model.forward(&vec![token; len], &mut cache, true)?.eval()?;
        Ok(cache)
    };
    let (mut a, mut b) = (prefill(1, 145)?, prefill(2, 151)?);
    let mut expected = model.forward(&[3], &mut prefill(1, 145)?, true)?.to_bits()?;
    expected.extend(model.forward(&[4], &mut prefill(2, 151)?, true)?.to_bits()?);
    assert_eq!(model.forward_batch_decode(&[3, 4], &mut [&mut a, &mut b])?.to_bits()?, expected);
    assert_eq!((a.len(), b.len()), (146, 152));
    Ok(())
}

#[test]
fn classic_mla_sparse_glm_refuses_trained_and_looped_attention() -> rustymetal::Result<()> {
    use rustymetal::gguf::{GgmlType, Gguf};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    use rustymetal::glm5::{Glm5LoopConfig, model::Glm5Mixer};

    let bytes = ds2_fixture::build_synthetic_deepseek2_latent_gguf(
        "glm_moe_dsa", 0, false, false, V, (16, 512, 64),
    )?;
    let path = ds2_fixture::write_temp_gguf("dyadic_glm_source", &bytes)?;
    let source = Gguf::open(&path, Device::Cpu)?;
    let mut md = source.header().metadata.clone();
    md.extend([
        ("glm_moe_dsa.attention.index_head_count".into(), Value::U32(1)),
        ("glm_moe_dsa.attention.index_head_dim".into(), Value::U32(16)),
    ]);
    let mut specs: Vec<_> = source.tensors().iter()
        .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
        .collect();
    for (name, out) in [("indexer_q", 16), ("indexer_k", 16), ("indexer_weights", 1)] {
        specs.push(TensorSpec { name: format!("blk.0.{name}.weight"), ty: GgmlType::F32, dims: vec![64, out] });
    }
    let mut bytes = Vec::new();
    let mut writer = GgufWriter::new(&mut bytes, &md, specs)?;
    for tensor in source.tensors() {
        writer.write_tensor(&source.raw_bytes(&tensor.name)?)?;
    }
    for out in [16, 16, 1] {
        writer.write_tensor(&vec![0; 64 * out * 4])?;
    }
    writer.finish()?;

    let mut model = ds2_fixture::load("dyadic_indexed_glm", &bytes, Device::Gpu, GgufLoadOptions::default())?;
    model.exec_mode = rustymetal::ExecMode::Fast;
    let cfg = KvCacheConfig {
        dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(1)),
        ..Default::default()
    };
    let check = |model: &LlamaModel, want: &str| {
        let err = rustymetal::offload::cli::resolve_kv_at_load("test", model, cfg, None, 256, 1, false).unwrap_err();
        assert_eq!(err, Error::Unsupported(want.into()));
        assert_eq!(model.new_cache_with(cfg).err(), Some(err));
    };
    const TRAINED: &str = "dyadic sparse MLA does not support trained DSA indexer attention";
    check(&model, TRAINED);
    let glm = model.glm5.as_mut().unwrap();
    let Glm5Mixer::Dsa(dsa) = &mut glm.layers[0].mixer else { panic!("fixture needs an MLA layer") };
    assert!(dsa.indexer.take().is_some());
    dsa.share_group = Some(0);
    check(&model, TRAINED);
    let glm = model.glm5.as_mut().unwrap();
    let Glm5Mixer::Dsa(dsa) = &mut glm.layers[0].mixer else { panic!("fixture needs an MLA layer") };
    dsa.share_group = None;
    glm.config.mla_nope = true;
    glm.config.loop_cfg = Some(Glm5LoopConfig {
        loop_start: 0,
        loop_end: 1,
        loop_cycles: 2,
        loop_swa_window: 128,
        loop_gate_norm_cast_bf16: true,
    });
    check(&model, "dyadic sparse MLA does not support looped two-bank attention");
    model.glm5.as_mut().unwrap().config.loop_cfg = None;
    assert!(model.new_cache_with(cfg).is_ok());
    Ok(())
}
