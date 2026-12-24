#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 1 multimodal embedding tests:
//! - Causal (`LlamaModel::hidden_from_embeds` / `embed_inputs_embeds`) & bidirectional
//!   (`BertModel::encode_inputs_embeds` / `embed_inputs_embeds` / `embed_batch_inputs_embeds`)
//!   `0-ULP` GPU == CPU parity
//! - Text-only bit-identity vs `embed_tokens` / `BertModel::embed_truncated`
//! - Trained delimiter row retention (`vis_start`/`vis_end`/`aud_start`/`aud_end`)
//! - Post-splice `Pooling::Last` (`expanded_seq_len - 1`, single and ragged batch)
//! - Span, delimiter, placeholder, and `max_position_embeddings` fail-closed guards
//! - Causal zero-KV `--embeddings` HTTP server (`GET /slots` == `[]`, `POST /v1/embeddings` 200,
//!   chat/completions/messages/rerank/ollama chat+generate refused with HTTP 400 verbatim)

use rustymetal::bert::{BertArch, BertConfig, BertModel, GeluKind, Pooling};
use rustymetal::embed::{
    DelimiterIds, EmbedOptions, EmbedPooling, MediaSpan, embed_inputs_embeds, embed_tokens,
    validate_placeholder_count,
};
use rustymetal::encoder::EncoderModel;
use rustymetal::mmproj::Modality;
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::{
    ServeConfig, parse_router_config_json, serve_encoder_with_listener, serve_with_listener,
    serve_with_listener_spec,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

fn det_vec(n: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..n).map(|k| (((k as f32) * 0.137 + seed).sin()) * scale).collect()
}

fn build_tiny_causal(dev: Device, max_pos: Option<usize>) -> LlamaModel {
    let (v, d, h, hkv, hd, inter) = (64usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("model.embed_tokens.weight".into(), arr(det_vec(v * d, 0.1, 0.3), &[v, d]));
    map.insert("model.norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.self_attn.q_proj.weight".into(), arr(det_vec(d * d, 0.2, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.k_proj.weight".into(), arr(det_vec(d * d, 0.3, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.v_proj.weight".into(), arr(det_vec(d * d, 0.4, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.o_proj.weight".into(), arr(det_vec(d * d, 0.5, 0.2), &[d, d]));
    map.insert("model.layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 0.6, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 0.7, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 0.8, 0.2), &[d, inter]));

    let cfg = Config {
        hidden_size: d,
        num_layers: 1,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: inter,
        vocab_size: v,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling: rustymetal::rope::Scaling::None,
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap();
    m.max_position_embeddings = max_pos;
    m
}

fn build_tiny_eurobert(dev: Device, max_pos: usize, with_dense: bool) -> BertModel {
    let (v, d, h, hkv, hd, inter) = (64usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("embed_tokens.weight".into(), arr(det_vec(v * d, 1.1, 0.3), &[v, d]));
    map.insert("norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.self_attn.q_proj.weight".into(), arr(det_vec(d * d, 1.2, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.k_proj.weight".into(), arr(det_vec(d * d, 1.3, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.v_proj.weight".into(), arr(det_vec(d * d, 1.4, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.o_proj.weight".into(), arr(det_vec(d * d, 1.5, 0.2), &[d, d]));
    map.insert("layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 1.6, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 1.7, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 1.8, 0.2), &[d, inter]));
    if with_dense {
        map.insert("dense_2.weight".into(), arr(det_vec(12 * d, 2.1, 0.2), &[12, d]));
    }
    let cfg = BertConfig {
        arch: BertArch::EuroBert,
        hidden_size: d,
        num_layers: 1,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: inter,
        vocab_size: v,
        max_position_embeddings: max_pos,
        type_vocab_size: 0,
        pad_token_id: 0,
        pos_id_offset: 0,
        layer_norm_eps: 1e-6,
        pre_norm: true,
        gelu: GeluKind::Erf,
        rotary_dim: hd,
        rope_theta: 250_000.0,
        local_rope_theta: None,
        global_attn_every_n_layers: 0,
        local_attention: 0,
        rope_scaling: rustymetal::rope::Scaling::None,
        rope_interleaved: false,
        default_pooling: Pooling::Last,
        normalize_by_default: true,
        quantization: None,
        num_labels: None,
    };
    BertModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn causal_inputs_embeds_0ulp_parity_delimiter_retention_and_guards() {
    let m_cpu = build_tiny_causal(Device::Cpu, Some(16));
    let m_gpu = build_tiny_causal(Device::Gpu, Some(16));
    let opts = EmbedOptions { pooling: EmbedPooling::Last, dimensions: Some(8), normalize: true };

    // 1. Text-only (empty spans) is 0-ULP bit-identical to embed_tokens on both CPU & GPU
    let text_toks = [2u32, 5, 9, 13, 17];
    let ref_cpu = embed_tokens(&m_cpu, &text_toks, opts).unwrap();
    let spliced_empty_cpu = embed_inputs_embeds(&m_cpu, &text_toks, &[], opts).unwrap();
    let spliced_empty_gpu = embed_inputs_embeds(&m_gpu, &text_toks, &[], opts).unwrap();
    assert_eq!(bits(&ref_cpu), bits(&spliced_empty_cpu));
    assert_eq!(bits(&ref_cpu), bits(&spliced_empty_gpu));

    // 2. Multimodal vision + audio spans: [txt, vis_start(10), pad, pad, pad, vis_end(11), aud_start(12), pad, pad, aud_end(13), tail(14)]
    let mm_toks = [2u32, 10, 1, 1, 1, 11, 12, 1, 1, 13, 14];
    let vis_data = det_vec(3 * 16, 3.1, 0.5);
    let aud_data = det_vec(2 * 16, 4.2, 0.5);
    let vis_cpu = Array::from_slice(&vis_data, &[3, 16], Device::Cpu).unwrap();
    let aud_cpu = Array::from_slice(&aud_data, &[2, 16], Device::Cpu).unwrap();
    let vis_gpu = Array::from_slice(&vis_data, &[3, 16], Device::Gpu).unwrap();
    let aud_gpu = Array::from_slice(&aud_data, &[2, 16], Device::Gpu).unwrap();

    let spans_cpu = [
        MediaSpan { modality: Modality::Vision, start: 1, end: 5, embeds: &vis_cpu },
        MediaSpan { modality: Modality::Audio, start: 6, end: 9, embeds: &aud_cpu },
    ];
    let spans_gpu = [
        MediaSpan { modality: Modality::Vision, start: 1, end: 5, embeds: &vis_gpu },
        MediaSpan { modality: Modality::Audio, start: 6, end: 9, embeds: &aud_gpu },
    ];

    for pooling in [EmbedPooling::Last, EmbedPooling::Mean] {
        let o = EmbedOptions { pooling, dimensions: Some(12), normalize: true };
        let vc = embed_inputs_embeds(&m_cpu, &mm_toks, &spans_cpu, o).unwrap();
        let vg = embed_inputs_embeds(&m_gpu, &mm_toks, &spans_gpu, o).unwrap();
        assert_eq!(bits(&vc), bits(&vg), "causal GPU == CPU 0-ULP failed for {pooling:?}");
        // L2 norm == 1.0
        let norm: f32 = vc.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }

    // 3. Trained delimiter retention: changing vis_start token id (10 -> 20) MUST change output,
    //    whereas changing interior pad token id (1 -> 25) MUST NOT change output!
    let mut mm_diff_delim = mm_toks;
    mm_diff_delim[1] = 20;
    let mut mm_diff_pad = mm_toks;
    mm_diff_pad[2] = 25;
    mm_diff_pad[3] = 26;
    let base_out = embed_inputs_embeds(&m_cpu, &mm_toks, &spans_cpu, opts).unwrap();
    let diff_delim_out = embed_inputs_embeds(&m_cpu, &mm_diff_delim, &spans_cpu, opts).unwrap();
    let diff_pad_out = embed_inputs_embeds(&m_cpu, &mm_diff_pad, &spans_cpu, opts).unwrap();
    assert_ne!(bits(&base_out), bits(&diff_delim_out), "delimiter row must be retained from text table");
    assert_eq!(bits(&base_out), bits(&diff_pad_out), "interior pad rows must be replaced by projector");

    // 4. Span & context guards (pinned strings verbatim)
    let bad_len = [MediaSpan { modality: Modality::Vision, start: 1, end: 4, embeds: &vis_cpu }];
    let err = embed_inputs_embeds(&m_cpu, &mm_toks, &bad_len, opts).unwrap_err().to_string();
    assert!(err.contains("embed: vision span [2,4) length 2 != projector rows 3"), "{err}");

    let bad_order = [
        MediaSpan { modality: Modality::Audio, start: 6, end: 9, embeds: &aud_cpu },
        MediaSpan { modality: Modality::Vision, start: 1, end: 5, embeds: &vis_cpu },
    ];
    let err = embed_inputs_embeds(&m_cpu, &mm_toks, &bad_order, opts).unwrap_err().to_string();
    assert!(err.contains("embed: vision spans overlap or are out of order"), "{err}");

    let over_ctx = vec![2u32; 17];
    let err = embed_inputs_embeds(&m_cpu, &over_ctx, &[], opts).unwrap_err().to_string();
    assert!(err.contains("multimodal sequence length 17 exceeds max_position_embeddings 16"), "{err}");

    // 5. Distinct delimiter IDs and placeholder count guards
    assert!(DelimiterIds { vis_start: Some(10), vis_end: Some(11), aud_start: Some(12), aud_end: Some(13) }.validate_distinct().is_ok());
    assert!(DelimiterIds { vis_start: Some(10), vis_end: Some(10), aud_start: None, aud_end: None }.validate_distinct().is_err());
    let err = validate_placeholder_count(&[1, 99, 2], 99, 2, Modality::Vision).unwrap_err().to_string();
    assert!(err.contains("prompt holds 1 vision placeholder tokens for 2 vision inputs"), "{err}");
}

#[test]
fn eurobert_inputs_embeds_0ulp_parity_post_splice_last_and_batch() {
    let b_cpu = build_tiny_eurobert(Device::Cpu, 16, true);
    let b_gpu = build_tiny_eurobert(Device::Gpu, 16, true);

    // 1. Text-only 0-ULP bit-identity vs embed_truncated (including dense_head + Matryoshka + L2)
    let toks = [3u32, 7, 11, 15];
    let ref_cpu = b_cpu.embed_truncated(&toks, Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    let mm_empty_cpu = b_cpu.embed_inputs_embeds(&toks, &[], Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    let mm_empty_gpu = b_gpu.embed_inputs_embeds(&toks, &[], Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&ref_cpu), bits(&mm_empty_cpu));
    assert_eq!(bits(&ref_cpu), bits(&mm_empty_gpu));

    // 2. Spliced vision rows (F16 cast via single RNE -> F32 base), 0-ULP GPU == CPU
    let mm_toks = [3u32, 10, 1, 1, 1, 11, 19]; // expanded len = 7; Pooling::Last = index 6
    let vis_f16_cpu = Array::from_slice(&det_vec(3 * 16, 5.1, 0.4), &[3, 16], Device::Cpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let vis_f16_gpu = Array::from_slice(&det_vec(3 * 16, 5.1, 0.4), &[3, 16], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let sp_c = [MediaSpan { modality: Modality::Vision, start: 1, end: 5, embeds: &vis_f16_cpu }];
    let sp_g = [MediaSpan { modality: Modality::Vision, start: 1, end: 5, embeds: &vis_f16_gpu }];

    let vc = b_cpu.embed_inputs_embeds(&mm_toks, &sp_c, Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    let vg = b_gpu.embed_inputs_embeds(&mm_toks, &sp_g, Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&vc), bits(&vg), "EuroBERT multimodal GPU == CPU must be 0-ULP");

    // Verify post-splice Pooling::Last picks index 6 (changing token at index 6 changes vector)
    let mut mm_toks_tail = mm_toks;
    mm_toks_tail[6] = 27;
    let vc_tail = b_cpu.embed_inputs_embeds(&mm_toks_tail, &sp_c, Some(Pooling::Last), Some(8), true).unwrap().to_vec().unwrap();
    assert_ne!(bits(&vc), bits(&vc_tail), "Pooling::Last must depend on post-splice final token");

    // 3. Ragged multimodal batch: row 0 (len 7 with vision span), row 1 (len 4 text-only) -> 0-ULP GPU == CPU
    let batch_c = b_cpu
        .embed_batch_inputs_embeds(&[(&mm_toks, &sp_c), (&toks, &[])], 0, Some(Pooling::Last), Some(8), true)
        .unwrap()
        .to_vec()
        .unwrap();
    let batch_g = b_gpu
        .embed_batch_inputs_embeds(&[(&mm_toks, &sp_g), (&toks, &[])], 0, Some(Pooling::Last), Some(8), true)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(bits(&batch_c), bits(&batch_g));
    assert_eq!(batch_c.len(), 16);

    // 4. Post-splice context overflow guard on RoPE EuroBERT
    let over = vec![3u32; 17];
    let err = b_cpu.encode_inputs_embeds(&over, &[], None).unwrap_err().to_string();
    assert!(err.contains("multimodal sequence length 17 exceeds max_position_embeddings 16"), "{err}");
}

fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let status = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let body_out = resp.split_once("\r\n\r\n").map_or("", |(_, b)| b).to_string();
    (status, body_out)
}

#[test]
fn causal_serve_embeddings_only_zero_kv_and_refuses_generation_routes() {
    let model = build_tiny_causal(Device::Cpu, Some(128));
    let tok_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer_qwen.json");
    let tok = Tokenizer::from_file(tok_path).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 0,
        ctx_size: 128,
        alias: "omni-small".into(),
        embeddings_only: true,
        default_pooling: Some(Pooling::Last),
        ..ServeConfig::default()
    };
    let handle = std::thread::spawn(move || {
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let sh = rx.recv().unwrap();
    let addr = sh.local_addr();

    // 1. GET /slots -> empty array `[]` (0 KV slots allocated!)
    let (code, body) = http_req(addr, "GET", "/slots", "");
    assert_eq!(code, 200, "{body}");
    assert_eq!(body.trim(), "[]", "zero KV slots expected in --embeddings mode");

    // 2. POST /v1/embeddings succeeds with HTTP 200
    let (code, body) = http_req(addr, "POST", "/v1/embeddings", r#"{"input":[1,2,3,4]}"#);
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"object\":\"embedding\""), "{body}");

    // 3. Chat, completions, messages, responses, rerank, and Ollama chat/generate all refused HTTP 400 verbatim
    for (route, payload) in [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}]}"#),
        ("/v1/completions", r#"{"prompt":"hi"}"#),
        ("/v1/messages", r#"{"model":"omni-small","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#),
        ("/v1/responses", r#"{"input":"hi"}"#),
        ("/v1/rerank", r#"{"query":"q","documents":["d1"]}"#),
        ("/api/chat", r#"{"model":"omni-small","messages":[{"role":"user","content":"hi"}]}"#),
        ("/api/generate", r#"{"model":"omni-small","prompt":"hi"}"#),
    ] {
        let (code, body) = http_req(addr, "POST", route, payload);
        assert_eq!(code, 400, "{route}: expected 400, got {code} ({body})");
        assert!(
            body.contains("server started with --embeddings (use POST /v1/embeddings)"),
            "{route}: unexpected body {body}"
        );
    }

    sh.shutdown();
    handle.join().unwrap();
}

fn build_tiny_wordpiece_tokenizer() -> Tokenizer {
    let tok_json = r###"{
      "version": "1.0",
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": {
        "type": "BertProcessing",
        "sep": ["[SEP]", 2],
        "cls": ["[CLS]", 1]
      },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": { "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "rust": 6 }
      }
    }"###;
    Tokenizer::from_json(&rustymetal::json::parse_bytes(tok_json.as_bytes()).unwrap()).unwrap()
}

fn parse_first_ollama_embedding(body: &str) -> Vec<f32> {
    let root = rustymetal::json::parse_bytes(body.as_bytes()).unwrap();
    root.get("embeddings")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn causal_serve_context_length_exceeded_ollama_pooling_and_draft_refusal() {
    let tok = build_tiny_wordpiece_tokenizer();
    let mut model = build_tiny_causal(Device::Cpu, Some(8));
    // GGUF pooling_type = 1 (Mean) with default_pooling = None tests GGUF propagation to /api/embed.
    model.pooling_type = Some(1);
    let ids = tok.encode("hello world rust", true).unwrap();
    let want_mean = embed_tokens(&model, &ids, EmbedOptions { pooling: EmbedPooling::Mean, dimensions: None, normalize: true }).unwrap();
    let want_last = embed_tokens(&model, &ids, EmbedOptions { pooling: EmbedPooling::Last, dimensions: None, normalize: true }).unwrap();
    assert_ne!(bits(&want_mean), bits(&want_last));

    // Item 4: router config & serve_with_listener_spec refuse embeddings_only + draft_model
    let bad_router = r#"{ "models": [ { "alias": "e", "path": "/tmp/m.gguf", "embeddings": true, "draft_model": "/tmp/d.gguf" } ] }"#;
    let err = parse_router_config_json(bad_router).unwrap_err().to_string();
    assert!(err.contains("\"embeddings\" cannot be combined with \"draft_model\""), "{err}");

    let draft = build_tiny_causal(Device::Cpu, Some(8));
    let draft_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let draft_cfg = ServeConfig { embeddings_only: true, ..ServeConfig::default() };
    let err = serve_with_listener_spec(draft_listener, &model, Some(&draft), &tok, draft_cfg, None)
        .err()
        .expect("draft + embeddings_only must fail")
        .to_string();
    assert!(err.contains("--embeddings cannot be combined with --draft-model"), "{err}");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 2,
        ctx_size: 128,
        alias: "omni-causal".into(),
        embeddings_only: true,
        default_pooling: None,
        ..ServeConfig::default()
    };
    let handle = std::thread::spawn(move || {
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let sh = rx.recv().unwrap();
    let addr = sh.local_addr();

    // Item 3: input within ctx_size (128) but > max_position_embeddings (8) returns HTTP 400 "context_length_exceeded"
    let (code, body) = http_req(addr, "POST", "/v1/embeddings", r#"{"input":[1,2,3,4,5,6,1,2,3,4]}"#);
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("\"type\":\"context_length_exceeded\""), "{body}");
    assert!(body.contains("multimodal sequence length 10 exceeds max_position_embeddings 8"), "{body}");

    // Item 2: causal POST /api/embed honors sched.default_embed_pooling() (Mean from GGUF pooling_type=1)
    let (code, body) = http_req(addr, "POST", "/api/embed", r#"{"input":"hello world rust"}"#);
    assert_eq!(code, 200, "{body}");
    let got = parse_first_ollama_embedding(&body);
    assert_eq!(bits(&got), bits(&want_mean));

    sh.shutdown();
    handle.join().unwrap();
}

#[test]
fn encoder_serve_refuses_pooling_none_and_honors_default_pooling_on_ollama_embed() {
    let tok = build_tiny_wordpiece_tokenizer();

    // Item 1: startup refuses default_pooling == Some(Pooling::None) verbatim
    let enc_refuse = EncoderModel::Bert(build_tiny_eurobert(Device::Cpu, 16, false));
    let bad_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let bad_cfg = ServeConfig {
        default_pooling: Some(Pooling::None),
        ..ServeConfig::default()
    };
    let err = serve_encoder_with_listener(
        enc_refuse,
        build_tiny_wordpiece_tokenizer(),
        bad_cfg,
        bad_listener,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "pooling_type \"none\" is not supported on /v1/embeddings"),
        "{err:?}"
    );

    // Item 2: encoder POST /api/embed honors cfg.default_pooling (Mean overrides model default Last)
    let bert_ref = build_tiny_eurobert(Device::Cpu, 16, false);
    let ids = tok.encode("hello world rust", true).unwrap();
    let want_mean = bert_ref.embed_truncated(&ids, Some(Pooling::Mean), None, true).unwrap().to_vec().unwrap();
    let want_last = bert_ref.embed_truncated(&ids, Some(Pooling::Last), None, true).unwrap().to_vec().unwrap();
    assert_ne!(bits(&want_mean), bits(&want_last));

    let enc = EncoderModel::Bert(build_tiny_eurobert(Device::Cpu, 16, false));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd = Arc::clone(&shutdown);
    let cfg = ServeConfig {
        alias: "eurobert-test".into(),
        default_pooling: Some(Pooling::Mean),
        ..ServeConfig::default()
    };
    let handle = std::thread::spawn(move || {
        serve_encoder_with_listener(enc, tok, cfg, listener, sd).unwrap();
    });

    assert_eq!(http_req(addr, "GET", "/health", "").0, 200);
    let (code, body) = http_req(addr, "POST", "/api/embed", r#"{"input":"hello world rust"}"#);
    assert_eq!(code, 200, "{body}");
    let got = parse_first_ollama_embedding(&body);
    assert_eq!(bits(&got), bits(&want_mean));

    shutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
}

fn build_vision_tokenizer() -> Tokenizer {
    let tok_json = r###"{
      "version": "1.0",
      "added_tokens": [
        { "id": 10, "content": "<|vision_start|>", "special": true },
        { "id": 11, "content": "<|image_pad|>", "special": true },
        { "id": 12, "content": "<|vision_end|>", "special": true }
      ],
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": { "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {
          "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "rust": 6,
          "<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12
        }
      }
    }"###;
    Tokenizer::from_json(&rustymetal::json::parse_bytes(tok_json.as_bytes()).unwrap()).unwrap()
}

fn encode_24bit_bmp(w: u32, h: u32, salt: u32) -> Vec<u8> {
    let row_bytes = (w * 3) as usize;
    let pad = (4 - (row_bytes % 4)) % 4;
    let pixel_bytes = (row_bytes + pad) * h as usize;
    let file_size = 54 + pixel_bytes;
    let mut b = Vec::with_capacity(file_size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(file_size as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 23 + y * 11 + salt * 37) % 251) as u8;
            let g = ((x * 7 + y * 31 + salt * 13) % 251) as u8;
            let bl = ((x * 19 + y * 17 + salt * 53) % 251) as u8;
            b.extend_from_slice(&[bl, g, r]);
        }
        b.resize(b.len() + pad, 0);
    }
    b
}

fn b64_bytes(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        for s in [18, 12, 6, 0] {
            out.push(LUT[((n >> s) & 63) as usize] as char);
        }
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn write_tiny_1kernel_vis_gguf(path: &std::path::Path, proj_dim: usize) {
    use rustymetal::gguf::{ArrayValue, GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    let (e, heads, ff, p, side) = (16usize, 2usize, 32usize, 4usize, 2usize);
    let ts: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("v.patch_embd.weight", vec![p, p, 3, e], det_vec(p * p * 3 * e, 0.1, 0.15)),
        ("v.patch_embd.bias", vec![e], det_vec(e, 0.2, 0.1)),
        ("v.position_embd.weight", vec![e, side * side], det_vec(e * side * side, 0.3, 0.2)),
        ("v.blk.0.ln1.weight", vec![e], vec![1.0; e]),
        ("v.blk.0.ln1.bias", vec![e], det_vec(e, 0.4, 0.05)),
        ("v.blk.0.attn_qkv.weight", vec![e, 3 * e], det_vec(e * 3 * e, 0.5, 0.15)),
        ("v.blk.0.attn_qkv.bias", vec![3 * e], det_vec(3 * e, 0.6, 0.05)),
        ("v.blk.0.attn_out.weight", vec![e, e], det_vec(e * e, 0.7, 0.15)),
        ("v.blk.0.attn_out.bias", vec![e], det_vec(e, 0.8, 0.05)),
        ("v.blk.0.ln2.weight", vec![e], vec![1.0; e]),
        ("v.blk.0.ln2.bias", vec![e], det_vec(e, 0.9, 0.05)),
        ("v.blk.0.ffn_up.weight", vec![e, ff], det_vec(e * ff, 1.0, 0.15)),
        ("v.blk.0.ffn_up.bias", vec![ff], det_vec(ff, 1.1, 0.05)),
        ("v.blk.0.ffn_down.weight", vec![ff, e], det_vec(ff * e, 1.2, 0.15)),
        ("v.blk.0.ffn_down.bias", vec![e], det_vec(e, 1.3, 0.05)),
        ("v.post_ln.weight", vec![e], vec![1.0; e]),
        ("v.post_ln.bias", vec![e], det_vec(e, 1.4, 0.05)),
        ("mm.0.weight", vec![4 * e, 4 * e], det_vec(4 * e * 4 * e, 1.5, 0.15)),
        ("mm.0.bias", vec![4 * e], det_vec(4 * e, 1.6, 0.05)),
        ("mm.2.weight", vec![4 * e, proj_dim], det_vec(4 * e * proj_dim, 1.7, 0.15)),
        ("mm.2.bias", vec![proj_dim], det_vec(proj_dim, 1.8, 0.05)),
    ];
    let md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("general.basename".into(), Value::String("jina-embeddings-v5.1-omni-small-retrieval-vision".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.vision.projector_type".into(), Value::String("qwen3vl_merger".into())),
        ("clip.vision.patch_size".into(), Value::U32(p as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(e as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.attention.head_count".into(), Value::U32(heads as u32)),
        ("clip.vision.projection_dim".into(), Value::U32(proj_dim as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
        ("clip.vision.image_min_pixels".into(), Value::U32(4 * 64)),
        ("clip.vision.image_max_pixels".into(), Value::U32(16 * 64)),
        ("clip.use_gelu_erf".into(), Value::Bool(true)),
    ];
    let specs: Vec<TensorSpec> = ts.iter().map(|(n, d, _)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: d.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, vals) in &ts {
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

fn parse_first_openai_embedding(body: &str) -> Vec<f32> {
    let root = rustymetal::json::parse_bytes(body.as_bytes()).unwrap();
    root.get("data").unwrap().as_array().unwrap()[0]
        .get("embedding").unwrap().as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

#[test]
fn qwen3vl_decoupled_attach_1d_rope_dual_mmproj_video_and_http_vision_0ulp() {
    use rustymetal::ExecMode;
    use rustymetal::embed::{concat_frame_embeds, expand_vision_placeholders};
    use rustymetal::gguf::Value;
    use rustymetal::gguf_write::GgufWriter;
    use rustymetal::mmproj::{ModelMetadata, classify_and_validate};
    use rustymetal::serve::serve_encoder_with_vision;

    let dir = crate::tmp_path::TmpPath::dir("mm_embed_s2", "e2e");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    write_tiny_1kernel_vis_gguf(&vis_path, 16);
    {
        let f = std::fs::File::create(&aud_path).unwrap();
        let md = vec![
            ("general.architecture".into(), Value::String("clip".into())),
            ("general.basename".into(), Value::String("jina-embeddings-v5.1-omni-small-retrieval-audio".into())),
            ("clip.has_audio_encoder".into(), Value::Bool(true)),
            ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
            ("clip.audio.projection_dim".into(), Value::U32(16)),
        ];
        GgufWriter::new(f, &md, vec![]).unwrap().finish().unwrap();
    }

    let tok = build_vision_tokenizer();
    let meta = ModelMetadata { basename: Some("jina-embeddings-v5.1-omni-small-retrieval".into()), name: None, hidden_size: 16 };
    let single_cls = classify_and_validate(std::slice::from_ref(&vis_path), &meta, false).unwrap();
    let dual_cls = classify_and_validate(&[vis_path.clone(), aud_path.clone()], &meta, false).unwrap();
    assert_eq!((single_cls.modality_count(), dual_cls.modality_count()), (1, 2));

    let bmp0 = encode_24bit_bmp(16, 16, 1);
    let bmp1 = encode_24bit_bmp(16, 16, 2);
    let bmp2 = encode_24bit_bmp(16, 16, 3);
    let uri0 = format!("data:image/bmp;base64,{}", b64_bytes(&bmp0));
    let uri1 = format!("data:image/bmp;base64,{}", b64_bytes(&bmp1));

    // 1. Decoupled Qwen3Vl attach on standard causal LlamaModel (qwen4 == None, 1D RoPE)
    //    + single- vs dual-mmproj 0-ULP + per-frame video 0-ULP + GPU == CPU 0-ULP
    let mut c_cpu = build_tiny_causal(Device::Cpu, Some(64));
    let mut c_gpu = build_tiny_causal(Device::Gpu, Some(64));
    let mut c_dual = build_tiny_causal(Device::Cpu, Some(64));
    let s_cpu = rustymetal::vision::attach(&mut c_cpu, &tok, &single_cls.vision.as_ref().unwrap().path, ExecMode::Exact, (None, None)).unwrap();
    let s_gpu = rustymetal::vision::attach(&mut c_gpu, &tok, &single_cls.vision.as_ref().unwrap().path, ExecMode::Exact, (None, None)).unwrap();
    let s_dual = rustymetal::vision::attach(&mut c_dual, &tok, &dual_cls.vision.as_ref().unwrap().path, ExecMode::Exact, (None, None)).unwrap();

    let raw = tok.encode("hello <|vision_start|><|image_pad|><|vision_end|>", true).unwrap();
    let n0 = s_cpu.plan(&bmp0).unwrap();
    let (toks_img, spans_img) = expand_vision_placeholders(&raw, s_cpu.marker_ids(), &[n0], 64).unwrap();
    let mut p0_c = s_cpu.prepare(&bmp0).unwrap().0;
    let mut p0_g = s_gpu.prepare(&bmp0).unwrap().0;
    let mut p0_d = s_dual.prepare(&bmp0).unwrap().0;
    s_cpu.ensure(&mut p0_c).unwrap();
    s_gpu.ensure(&mut p0_g).unwrap();
    s_dual.ensure(&mut p0_d).unwrap();
    let opts = EmbedOptions { pooling: EmbedPooling::Last, dimensions: None, normalize: true };
    let v_cpu = embed_inputs_embeds(&c_cpu, &toks_img, &[MediaSpan { modality: Modality::Vision, start: spans_img[0].0, end: spans_img[0].1, embeds: &p0_c.entry.as_ref().unwrap().embeds }], opts).unwrap();
    let v_gpu = embed_inputs_embeds(&c_gpu, &toks_img, &[MediaSpan { modality: Modality::Vision, start: spans_img[0].0, end: spans_img[0].1, embeds: &p0_g.entry.as_ref().unwrap().embeds }], opts).unwrap();
    let v_dual = embed_inputs_embeds(&c_dual, &toks_img, &[MediaSpan { modality: Modality::Vision, start: spans_img[0].0, end: spans_img[0].1, embeds: &p0_d.entry.as_ref().unwrap().embeds }], opts).unwrap();
    assert_eq!(bits(&v_cpu), bits(&v_gpu), "causal decoupled Qwen3Vl GPU == CPU must be 0-ULP");
    assert_eq!(bits(&v_cpu), bits(&v_dual), "single- vs dual-mmproj image-only must be 0-ULP");

    // 3-frame video: per-frame slices bit-identical to single image + 0-ULP GPU == CPU
    let mut p1_c = s_cpu.prepare(&bmp1).unwrap().0;
    let mut p2_c = s_cpu.prepare(&bmp2).unwrap().0;
    let mut p1_g = s_gpu.prepare(&bmp1).unwrap().0;
    let mut p2_g = s_gpu.prepare(&bmp2).unwrap().0;
    for (st, p) in [(&s_cpu, &mut p1_c), (&s_cpu, &mut p2_c), (&s_gpu, &mut p1_g), (&s_gpu, &mut p2_g)] {
        st.ensure(p).unwrap();
    }
    let vid_c = concat_frame_embeds(&[&p0_c.entry.as_ref().unwrap().embeds, &p1_c.entry.as_ref().unwrap().embeds, &p2_c.entry.as_ref().unwrap().embeds]).unwrap();
    let vid_g = concat_frame_embeds(&[&p0_g.entry.as_ref().unwrap().embeds, &p1_g.entry.as_ref().unwrap().embeds, &p2_g.entry.as_ref().unwrap().embeds]).unwrap();
    let f0_slice = vid_c.try_slice(0, 0, n0).unwrap().to_vec().unwrap();
    let f0_single = p0_c.entry.as_ref().unwrap().embeds.to_vec().unwrap();
    assert_eq!(bits(&f0_slice), bits(&f0_single), "per-frame video ViT must be 0-ULP identical to single image");
    let (toks_vid, spans_vid) = expand_vision_placeholders(&raw, s_cpu.marker_ids(), &[n0 * 3], 64).unwrap();
    let vv_c = embed_inputs_embeds(&c_cpu, &toks_vid, &[MediaSpan { modality: Modality::Vision, start: spans_vid[0].0, end: spans_vid[0].1, embeds: &vid_c }], opts).unwrap();
    let vv_g = embed_inputs_embeds(&c_gpu, &toks_vid, &[MediaSpan { modality: Modality::Vision, start: spans_vid[0].0, end: spans_vid[0].1, embeds: &vid_g }], opts).unwrap();
    assert_eq!(bits(&vv_c), bits(&vv_g), "3-frame causal video GPU == CPU must be 0-ULP");

    // 2. Causal zero-KV HTTP /v1/embeddings with image_url, input_image, video_frames & guards
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig { host: "127.0.0.1".into(), port: 0, slots: 0, ctx_size: 64, alias: "omni-s2-causal".into(), embeddings_only: true, default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let tok_srv = build_vision_tokenizer();
    let handle = std::thread::spawn(move || { let _ = serve_with_listener(listener, &c_cpu, &tok_srv, cfg, Some(tx)).unwrap(); });
    let sh = rx.recv().unwrap();
    let addr = sh.local_addr();

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{{"type":"text","text":"hello "}},{{"type":"image_url","image_url":{{"url":"{uri0}"}}}}]}}"#));
    assert_eq!(code, 200, "{body}");
    let http_img = parse_first_openai_embedding(&body);
    assert_eq!(bits(&http_img), bits(&v_cpu), "HTTP image_url must match direct embed_inputs_embeds 0-ULP");

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","input_image":"{uri0}"}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&http_img));

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","video_frames":["{uri0}"]}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&http_img), "1-frame video must be 0-ULP identical to single image");

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","video_frames":["{uri0}","{uri1}"]}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_ne!(bits(&parse_first_openai_embedding(&body)), bits(&http_img));

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", r#"{"input":{"image_url":"https://example.com/x.png"}}"#);
    assert_eq!(code, 400);
    assert!(body.contains("remote image URLs are not supported"), "{body}");

    sh.shutdown();
    handle.join().unwrap();

    // 3. Bidirectional EuroBERT encoder HTTP /v1/embeddings with attached vision store (0-ULP GPU == CPU)
    let eb_cpu = build_tiny_eurobert(Device::Cpu, 64, false);
    let eb_gpu = build_tiny_eurobert(Device::Gpu, 64, false);
    let enc_store_c = rustymetal::vision::load_store_for_encoder(&vis_path, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok).unwrap();
    let enc_store_g = rustymetal::vision::load_store_for_encoder(&vis_path, Device::Gpu, ExecMode::Exact, (None, None), 16, &tok).unwrap();
    let mut pe_c = enc_store_c.prepare(&bmp0).unwrap().0;
    let mut pe_g = enc_store_g.prepare(&bmp0).unwrap().0;
    enc_store_c.ensure(&mut pe_c).unwrap();
    enc_store_g.ensure(&mut pe_g).unwrap();
    let ev_c = eb_cpu.embed_inputs_embeds(&toks_img, &[MediaSpan { modality: Modality::Vision, start: spans_img[0].0, end: spans_img[0].1, embeds: &pe_c.entry.as_ref().unwrap().embeds }], Some(Pooling::Last), None, true).unwrap().to_vec().unwrap();
    let ev_g = eb_gpu.embed_inputs_embeds(&toks_img, &[MediaSpan { modality: Modality::Vision, start: spans_img[0].0, end: spans_img[0].1, embeds: &pe_g.entry.as_ref().unwrap().embeds }], Some(Pooling::Last), None, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&ev_c), bits(&ev_g), "EuroBERT attached vision GPU == CPU must be 0-ULP");

    let elistener = TcpListener::bind("127.0.0.1:0").unwrap();
    let eaddr = elistener.local_addr().unwrap();
    let eshutdown = Arc::new(AtomicBool::new(false));
    let esd = Arc::clone(&eshutdown);
    let ecfg = ServeConfig { alias: "omni-s2-eurobert".into(), default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let ehandle = std::thread::spawn(move || {
        serve_encoder_with_vision(EncoderModel::Bert(eb_cpu), build_vision_tokenizer(), ecfg, Some(enc_store_c), elistener, esd).unwrap();
    });
    assert_eq!(http_req(eaddr, "GET", "/health", "").0, 200);
    let (code, body) = http_req(eaddr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","image_url":"{uri0}"}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&ev_c), "encoder HTTP vision must match direct EuroBERT 0-ULP");
    let (code, body) = http_req(eaddr, "POST", "/v1/embeddings", r#"{"input":"hello","encoding_format":"int8"}"#);
    assert_eq!(code, 400);
    assert!(body.contains("unsupported \\\"encoding_format\\\" \\\"int8\\\""), "{body}");

    eshutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(eaddr);
    ehandle.join().unwrap();
}
