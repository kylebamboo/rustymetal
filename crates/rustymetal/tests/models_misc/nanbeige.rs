//! Nanbeige (`nanbeige`; docs/FP_CONTRACT_NANBEIGE.md): a tiny random looped Llama against a float64
//! PyTorch reference of the Hugging Face forward (scripts/gen_nanbeige_fixture.py), GPU == CPU, the
//! loop schedule and the refusals of the edits a shared-weight stack cannot take.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::gguf::Gguf;
use rustymetal::{Device, Dtype};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny").join(name)
}

/// A `.npy` of little-endian f32, C order: (shape, data).
fn read_npy(name: &str) -> (Vec<usize>, Vec<f32>) {
    let b = std::fs::read(fixture(name)).unwrap();
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
    let shape = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect();
    (shape, b[10 + hlen..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn tokens() -> Vec<u32> {
    let s = std::fs::read_to_string(fixture("tokens.json")).unwrap();
    s.trim().trim_matches(['[', ']']).split(',').map(|x| x.trim().parse().unwrap()).collect()
}

fn check(model: &str, reference: &str) {
    let _g = serial();
    let toks = tokens();
    let (shape, want) = read_npy(reference);
    let mut got = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(fixture(model), dev).unwrap().load_model().unwrap();
        // f32 K/V rows: the default cache stores bf16, not the f64 reference
        let kv = || m.new_cache_with(rustymetal::kvcache::KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
        let all = m.forward(&toks, &mut kv(), false).unwrap().to_vec().unwrap();
        let mut c = kv();
        let step: Vec<f32> = toks.iter().flat_map(|&t| m.forward(&[t], &mut c, false).unwrap().to_vec().unwrap()).collect();
        let worst = reference::check::max_abs_diff(&all, &step);
        assert!(worst < 2e-4, "{model} {dev:?}: cached prefill vs decode differ by {worst}");
        got.push(all);
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got[0]), bits(&got[1]), "{model}: GPU != CPU");
    assert_eq!(got[0].len(), shape[0] * shape[1]);
    let worst = reference::check::max_abs_diff(&got[0], &want);
    let scale = reference::check::max_finite_f32(want.iter().map(|x| x.abs()));
    eprintln!("{model}: max |rustymetal - torch f64| = {worst:e} (logit scale {scale})");
    assert!(worst < 1e-4 * scale.max(1.0), "{model}: logits differ from the f64 reference by {worst}");
}

#[test]
fn looped_stack_matches_torch_reference() {
    check("model.gguf", "ref_logits.npy");
}

#[test]
fn skip_loop_final_norm_matches_torch_reference() {
    check("model_skip.gguf", "ref_logits_skip.npy");
}

#[test]
fn single_loop_with_tied_embeddings_matches_torch_reference() {
    check("model_tied.gguf", "ref_logits_tied.npy");
}

#[test]
fn loops_share_weights_and_own_kv_slots() {
    let _g = serial();
    let m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!((m.layers.len(), m.config.num_layers), (3, 6));
    let skip = Gguf::open(fixture("model_skip.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let toks = tokens();
    let (a, b) = (m.forward(&toks, &mut m.new_cache(), true).unwrap().to_vec().unwrap(), skip.forward(&toks, &mut skip.new_cache(), true).unwrap().to_vec().unwrap());
    assert!(a.iter().zip(&b).any(|(x, y)| x != y), "the inter-loop norm must change the logits");
    // the second pass reads its own K/V rows: after a prefill every logical layer holds the tokens
    let mut c = m.new_cache();
    m.forward(&toks, &mut c, true).unwrap();
    assert_eq!(c.len(), toks.len());
}

fn request_depth_trace(device: Device) -> Vec<Vec<u32>> {
    let mut trace = Vec::new();
    for fixture_name in ["model.gguf", "model_skip.gguf"] {
        let load = || Gguf::open(fixture(fixture_name), device).unwrap().load_model().unwrap();
        let model = load();
        for passes in [0, 3, usize::MAX] {
            assert!(matches!(model.nanbeige_request(passes), Err(rustymetal::Error::InvalidArgument(_))));
        }
        let depths = [1, 2];
        let mut requests = depths.map(|passes| model.nanbeige_request(passes).unwrap());
        let mut oracles = depths.map(|passes| {
            let mut oracle = load();
            oracle.set_loop_passes(passes).unwrap();
            let cache = oracle.new_cache();
            (oracle, cache)
        });
        let prompt = tokens();
        for (i, (request, (oracle, cache))) in requests.iter_mut().zip(&mut oracles).enumerate() {
            assert_eq!(request.loop_passes(), depths[i]);
            assert_eq!(request.cache().num_layers(), model.layers.len() * depths[i]);
            assert_eq!(request.cache().num_layers(), cache.num_layers());
            let cold = request.forward(&prompt[..2], false).unwrap().to_bits().unwrap();
            let want = oracle.forward(&prompt[..2], cache, false).unwrap().to_bits().unwrap();
            assert_eq!(cold, want, "{fixture_name} {device:?} depth {} cold prefill", depths[i]);
            trace.push(cold);
        }

        // Resume each warm prefix and then interleave greedy decoding on the shared model.
        let mut next = [0; 2];
        for step in 0..4 {
            for (i, (request, (oracle, cache))) in requests.iter_mut().zip(&mut oracles).enumerate() {
                let input = if step == 0 { &prompt[2..] } else { std::slice::from_ref(&next[i]) };
                let got = request.forward(input, true).unwrap();
                let want = oracle.forward(input, cache, true).unwrap();
                let logits = got.to_bits().unwrap();
                assert_eq!(logits, want.to_bits().unwrap(), "{fixture_name} {device:?} depth {} warm step {step}", depths[i]);
                next[i] = got.try_argmax(-1).unwrap().to_bits().unwrap()[0];
                assert_eq!(next[i], want.try_argmax(-1).unwrap().to_bits().unwrap()[0]);
                assert_eq!(request.cache().len(), cache.len());
                trace.push(logits);
            }
        }

        // The two requests cannot change the model's original depth or default forward.
        assert_eq!(model.cache_layers(), model.layers.len() * 2);
        let baseline = model.forward(&prompt, &mut model.new_cache(), false).unwrap().to_bits().unwrap();
        let full_depth = model.nanbeige_request(2).unwrap().forward(&prompt, false).unwrap().to_bits().unwrap();
        assert_eq!(baseline, full_depth);
    }
    trace
}

#[test]
fn request_depth_matches_separate_startup_depths_on_cpu() {
    let _g = serial();
    request_depth_trace(Device::Cpu);
}

#[test]
fn request_depth_is_exact_across_devices() {
    let _g = serial();
    assert_eq!(request_depth_trace(Device::Cpu), request_depth_trace(Device::Gpu));
}

#[test]
fn http_loop_depth_keeps_contiguous_slot_prefixes_isolated() {
    use rustymetal::gguf::{ArrayValue, Header, Value};
    use rustymetal::json;
    use rustymetal::serve::{ServeConfig, serve_with_listener};
    use rustymetal::tokenizer::Tokenizer;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    let _g = serial();
    let model = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let mut vocab = vec!["Ġ".into()];
    vocab.extend((b'!'..=b'_').map(|byte| char::from(byte).to_string()));
    let tok = Tokenizer::from_gguf_header(&Header {
        version: 3, alignment: 32, tensors: vec![], data_start: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(vocab))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; 64]))),
        ],
    }).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let cfg = ServeConfig { ctx_size: 128, prefill_chunk: 4, slots: 2, ..Default::default() };
    std::thread::scope(|s| {
        struct Stop(rustymetal::serve::ShutdownHandle);
        impl Drop for Stop {
            fn drop(&mut self) { self.0.shutdown(); }
        }
        let server = s.spawn(|| serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
        let handle = Stop(rx.recv_timeout(Duration::from_secs(10)).unwrap());
        let run = |depth: Option<u8>| {
            let depth = depth.map_or_else(String::new, |n| format!(",\"loop_depth\":{n}"));
            let body = format!(r#"{{"prompt":"ABC DEF GH IJK","temperature":0,"max_tokens":3,"logprobs":1,"cache_prompt":true{depth}}}"#);
            let mut conn = TcpStream::connect(addr).unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            write!(conn, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        };
        let (shallow, deep) = {
            let shallow = s.spawn(move || run(Some(1)));
            let deep = run(Some(2));
            (shallow.join().unwrap(), deep)
        };
        let again = run(Some(1));
        let default = run(None);
        let bad = run(Some(3));
        drop(handle);
        server.join().unwrap().unwrap().1.unwrap();
        let response = |raw: &str| {
            let (head, body) = raw.split_once("\r\n\r\n").unwrap();
            assert!(head.contains(" 200 "), "{raw}");
            json::parse(body).unwrap()
        };
        let (a, b, c, d) = (response(&shallow), response(&deep), response(&again), response(&default));
        for (value, depth) in [(&a, 1), (&b, 2), (&c, 1), (&d, 2)] {
            let usage = value.get("usage").unwrap();
            assert_eq!(usage.get("effective_loop_depth").and_then(json::Json::as_u64), Some(depth));
            assert_eq!(usage.get("prompt_tokens_details").unwrap().get("cached_tokens").and_then(json::Json::as_u64), Some(0));
        }
        assert_eq!(a.get("choices"), c.get("choices"));
        assert_eq!(b.get("choices"), d.get("choices"));
        assert!(bad.starts_with("HTTP/1.1 400 "), "{bad}");
    });

    // Single-slot check: a failed `loop_depth: 1` admission (invalid grammar) must not poison
    // the slot for a subsequent default-depth request; `"loop_depth": null` is treated as omitted;
    // `/v1/messages`, `/v1/responses`, `/api/chat`, and `/api/generate` also enforce `loop_depth`.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let cfg = ServeConfig { ctx_size: 128, prefill_chunk: 4, slots: 1, ..Default::default() };
    std::thread::scope(|s| {
        struct Stop(rustymetal::serve::ShutdownHandle);
        impl Drop for Stop {
            fn drop(&mut self) { self.0.shutdown(); }
        }
        let server = s.spawn(|| serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
        let handle = Stop(rx.recv_timeout(Duration::from_secs(10)).unwrap());
        let post = |path: &str, body: &str| {
            let mut conn = TcpStream::connect(addr).unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            write!(conn, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        };
        let bad_grammar = post(
            "/v1/completions",
            r#"{"prompt":"ABC DEF","temperature":0,"max_tokens":2,"loop_depth":1,"grammar":"root ::= (("}"#,
        );
        assert!(bad_grammar.starts_with("HTTP/1.1 400 "), "{bad_grammar}");
        let recovered = post(
            "/v1/completions",
            r#"{"prompt":"ABC DEF","temperature":0,"max_tokens":2,"loop_depth":null}"#,
        );
        assert!(recovered.starts_with("HTTP/1.1 200 "), "slot poisoned after failed loop_depth admission: {recovered}");
        for (path, body) in [
            ("/v1/messages", r#"{"model":"nb","max_tokens":2,"messages":[{"role":"user","content":"ABC"}],"loop_depth":99}"#),
            ("/v1/responses", r#"{"model":"nb","max_output_tokens":2,"input":"ABC","loop_depth":99}"#),
            ("/api/chat", r#"{"model":"nb","stream":false,"messages":[{"role":"user","content":"ABC"}],"loop_depth":99}"#),
            ("/api/generate", r#"{"model":"nb","stream":false,"raw":true,"prompt":"ABC","loop_depth":99}"#),
        ] {
            let resp = post(path, body);
            assert!(resp.starts_with("HTTP/1.1 400 "), "{path} ignored invalid loop_depth: {resp}");
        }
        let ok_ollama = post(
            "/api/generate",
            r#"{"model":"nb","stream":false,"raw":true,"prompt":"ABC","options":{"temperature":0,"num_predict":2},"loop_depth":1}"#,
        );
        assert!(ok_ollama.starts_with("HTTP/1.1 200 "), "{ok_ollama}");
        drop(handle);
        server.join().unwrap().unwrap().1.unwrap();
    });
}

#[test]
fn edits_that_assume_one_weight_set_per_layer_are_refused() {
    let _g = serial();
    use rustymetal::abliterate::{DirectionBundle, ExciseConfig, Rank1LoraConfig, excise_model, to_rank1_lora};
    let mut m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let toks = tokens();
    let names = |r: Result<(), rustymetal::Error>, what: &str| {
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("Nanbeige"), "{what}: {e:?}");
    };
    names(m.hidden_states_at(&toks, &[0]).map(drop), "hidden_states_at");
    names(m.steerable_layers().map(drop), "steerable_layers");
    let bundle = DirectionBundle { hidden_size: m.config.hidden_size, layers: vec![] };
    names(excise_model(&mut m, &bundle, &ExciseConfig::dense_default(4)).map(drop), "excise_model");
    names(to_rank1_lora(&m, &bundle, &Rank1LoraConfig::default_for(4)).map(drop), "to_rank1_lora");
    assert_eq!(m.adapter_unsupported_arch(), None);
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

/// A synthetic stand-in for the Nanbeige chat template (the same constructs, no vendor text) byte for byte
/// against Python jinja2; the real template gets the same check locally (`tests/real_template_local.rs`).
#[test]
fn template_renders_byte_exact_against_python_jinja2() {
    use rustymetal::json::{self, Json};
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("nanbeige_template_cases.json")).unwrap() else { panic!("cases are an object") };
    let t = rustymetal::tokenizer::jinja::ChatTemplate::parse(&String::from_utf8(fixture_bytes("nanbeige_chat_template.jinja")).unwrap()).unwrap();
    assert!(cases.len() >= 20);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

/// Ids of the GGUF vocabulary (SentencePiece with `metaspace.prepend_scheme = "first"`) against
/// llama.cpp's tokenizer (ignored; RUSTYMETAL_NANBEIGE_VOCAB: any Nanbeige4.3 GGUF).
#[test]
#[ignore]
fn gguf_tokenizer_matches_reference_ids() {
    use rustymetal::json::{self, Json};
    let path = std::env::var("RUSTYMETAL_NANBEIGE_VOCAB").expect("RUSTYMETAL_NANBEIGE_VOCAB");
    let tok = rustymetal::tokenizer::Tokenizer::from_gguf(&Gguf::open(path, Device::Cpu).unwrap()).unwrap();
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("nanbeige_tok_cases.json")).unwrap() else { panic!("cases are an object") };
    let mut bad = vec![];
    for (text, ids) in &cases {
        let want: Vec<u32> = ids.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = tok.encode_with(text, false, true).unwrap();
        if got != want {
            bad.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "{} of {} differ:\n{}", bad.len(), cases.len(), bad.join("\n"));
}

/// Building an adapter succeeds with physical (weight-tied) layer count, while `merge_into`
/// stays fail-closed on GGUF looped stacks.
#[test]
fn adapters_build_with_physical_layer_count() {
    let _g = serial();
    let mut m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let ad = rustymetal::lora::LoraAdapter::new(&m, rustymetal::lora::LoraConfig::default()).unwrap();
    assert_eq!(ad.num_layers(), m.layers.len());
    let err = ad.merge_into(&mut m, None).unwrap_err();
    assert!(matches!(err, rustymetal::Error::Unsupported(ref msg) if msg.contains("Nanbeige")), "{err:?}");
}

/// Cacheless `hidden_states` matches cached Exact prefill (activation-dtype KV store) `0-ULP`
/// bit-for-bit with both inter-pass norm enabled (`model.gguf`) and disabled (`model_skip.gguf`).
#[test]
fn cacheless_matches_cached_exact_prefill_with_and_without_inter_pass_norm() {
    let _g = serial();
    let toks = tokens();
    for model in ["model.gguf", "model_skip.gguf"] {
        for dev in [Device::Cpu, Device::Gpu] {
            let m = Gguf::open(fixture(model), dev).unwrap().load_model().unwrap();
            let mut kv = m
                .new_cache_with(rustymetal::kvcache::KvCacheConfig {
                    store_dtype: Some(m.activation_dtype()),
                    ..Default::default()
                })
                .unwrap();
            let cached = m.forward(&toks, &mut kv, false).unwrap().to_bits().unwrap();
            let cacheless = m
                .logits_from_hidden(&m.hidden_states(&toks).unwrap())
                .unwrap()
                .to_bits()
                .unwrap();
            assert_eq!(cacheless, cached, "{model} {dev:?}: cacheless != cached Exact prefill");
        }
    }
}
