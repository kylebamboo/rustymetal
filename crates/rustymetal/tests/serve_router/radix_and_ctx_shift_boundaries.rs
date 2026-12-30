use crate::TmpPath;
use crate::admission_boundaries::{RouterFixture, assert_error, preload};
use crate::fixture::{build_tiny_model, slots, tiny_entry_cfg};
use rustymetal::json::Json;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::serve::chat::{MediaParts, ThoughtProtocol};
use rustymetal::serve::engine::{EnqueueError, GenerationJob, JobEvent};
use rustymetal::serve::media::{MAX_IMAGES_PER_REQUEST, image_bytes_from_url, splice};
use rustymetal::serve::slot_store::validate_filename;
use rustymetal::serve::{LoraSpec, ModelEntryConfig, RouterConfig, auto_slots_from, usable_memory};
use rustymetal::{Device, Error};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

const SEED: u64 = 0x4142_4344;

fn one_slot() -> ModelEntryConfig {
    let mut cfg = tiny_entry_cfg("alpha", 8, 1);
    cfg.serve.slots = 1;
    cfg
}

fn start(cfg: ModelEntryConfig) -> RouterFixture {
    RouterFixture::start(RouterConfig::default(), vec![preload(cfg, SEED)], vec![])
}

fn completion(router: &RouterFixture, prompt: &str, anchor: Option<usize>, cache_prompt: bool) -> (u64, u64, String) {
    let prompt = Json::String(prompt.into()).to_json();
    let anchor_json = anchor.map_or_else(|| "null".into(), |n| n.to_string());
    let body = format!(
        r#"{{"model":"alpha","prompt":{prompt},"temperature":0,"max_tokens":1,"cache_prompt":{cache_prompt},"cache_prefix_tokens":{anchor_json}}}"#
    );
    let (status, response) = router.request("POST", "/v1/completions", "", &body);
    assert_eq!(status, 200, "{response:?}");
    let usage = response.get("usage").unwrap();
    let n = usage.get("prompt_tokens").and_then(Json::as_u64).unwrap();
    let cached = usage
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .and_then(Json::as_u64)
        .unwrap();
    let text = response.get("choices").and_then(Json::as_array).unwrap()[0]
        .get("text")
        .and_then(Json::as_str)
        .unwrap();
    (n, cached, text.into())
}

fn erase(router: &RouterFixture) -> u64 {
    let (status, response) = router.request("POST", "/slots/0?model=alpha&action=erase", "", "{}");
    assert_eq!(status, 200, "{response:?}");
    assert_eq!(response.get("id_slot").and_then(Json::as_u64), Some(0));
    response.get("n_erased").and_then(Json::as_u64).unwrap()
}

#[test]
fn radix_matches_duplicate_partial_and_disjoint_prompts_after_slot_erase() {
    let dir = TmpPath::dir("radix-probes", "slots");
    let mut cfg = one_slot();
    cfg.serve.persist.slot_save_path = Some(dir.to_path_buf());
    let router = start(cfg);
    assert_eq!(erase(&router), 0);
    assert_error(
        router.request(
            "POST",
            "/v1/completions",
            "",
            r#"{"model":"alpha","prompt":"","max_tokens":1}"#,
        ),
        400,
        "invalid_request_error",
        "encoded to 0 tokens",
    );

    let prompt = "abcdefghijklmnop";
    let cold = completion(&router, prompt, Some(12), true);
    assert_eq!((cold.0, cold.1), (16, 0));
    assert!(erase(&router) >= 16);
    let warm = completion(&router, prompt, Some(12), true);
    assert_eq!(warm, (16, 12, cold.2));
    assert!(erase(&router) >= 16);
    assert_eq!(completion(&router, "abcdefghiXYZ", None, true).1, 9);
    erase(&router);
    assert_eq!(completion(&router, "Zbcdefghijklmnop", None, true).1, 0);
    erase(&router);
    let no_cache = completion(&router, prompt, Some(12), false);
    assert_eq!((no_cache.0, no_cache.1), (16, 0));
    assert_eq!(no_cache.2, warm.2);
}

#[test]
fn radix_lru_refreshes_a_partial_hit_and_evicts_the_oldest_unreferenced_prefix() {
    let dir = TmpPath::dir("radix-lru", "slots");
    let mut cfg = one_slot();
    cfg.serve.persist.slot_save_path = Some(dir.to_path_buf());
    let router = start(cfg);
    for first in 'a'..='f' {
        let prompt = format!("{first}0123456789xyz");
        assert_eq!(completion(&router, &prompt, Some(12), true).1, 0);
        erase(&router);
    }
    assert_eq!(completion(&router, "a0123456!", None, true).1, 8);
    erase(&router);
    assert_eq!(completion(&router, "g0123456789xyz", Some(12), true).1, 0);
    erase(&router);
    assert_eq!(
        completion(&router, "a0123456?", None, true).1,
        8,
        "the partial hit refreshes the original entry"
    );
    erase(&router);
    assert_eq!(
        completion(&router, "b0123456?", None, true).1,
        0,
        "the untouched oldest entry was evicted"
    );
    erase(&router);
    assert_eq!(completion(&router, "g0123456?", None, true).1, 8);
}

#[test]
fn slot_actions_reject_stale_ids_and_restore_only_an_existing_snapshot() {
    let dir = TmpPath::dir("router-slot-action", "slots");
    let mut cfg = one_slot();
    cfg.serve.persist.slot_save_path = Some(dir.to_path_buf());
    let router = start(cfg);
    let route = |action| format!("/slots/0?model=alpha&action={action}");
    assert_error(
        router.request("POST", "/slots/1?model=alpha&action=erase", "", "{}"),
        400,
        "invalid_request_error",
        "out of range (0..1)",
    );
    assert_error(
        router.request("POST", &route("restore"), "", r#"{"filename":"absent.kv"}"#),
        404,
        "not_found_error",
        "no saved slot file",
    );
    let prompt = "abcdefghijklmnop";
    assert_eq!(completion(&router, prompt, None, true).1, 0);
    let snapshot = r#"{"filename":"warm.kv"}"#;
    let (status, saved) = router.request("POST", &route("save"), "", snapshot);
    assert_eq!(status, 200, "{saved:?}");
    let saved_tokens = saved.get("n_saved").and_then(Json::as_u64).unwrap();
    assert!(saved_tokens >= 16);
    assert_eq!(erase(&router), saved_tokens);
    assert_eq!(erase(&router), 0);
    let (status, restored) = router.request("POST", &route("restore"), "", snapshot);
    assert_eq!(status, 200, "{restored:?}");
    assert_eq!(restored.get("n_restored").and_then(Json::as_u64), Some(saved_tokens));
    assert_eq!(completion(&router, "abcdefghijklmnop!", None, true).1, 16);
}

#[test]
fn queued_cancellation_preserves_the_slot_and_shutdown_refuses_a_stale_scheduler_handle() {
    let router = start(one_slot());
    let sched = router
        .handle
        .router()
        .get_handle("alpha")
        .unwrap()
        .loaded()
        .unwrap()
        .sched;
    let timeout = Duration::from_secs(10);
    let enqueue = |cancelled| {
        let (tx, rx) = mpsc::channel();
        sched
            .try_enqueue(GenerationJob {
                cache: Default::default(),
                req_id: sched.alloc_req_id(),
                prompt_tokens: b"abc".iter().copied().map(u32::from).collect(),
                system_prefix_len: 0,
                history_calls: 0,
                explicit_prefix_len: None,
                cache_prompt: false,
                stream: false,
                protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
                split_reasoning: false,
                max_new: 0,
                loop_guard: None,
                params: Default::default(),
                custom_dry_breakers: false,
                seed: SEED,
                stop_strings: vec![],
                grammar: None,
                tools: None,
                ext: Default::default(),
                lora: Default::default(),
                media: vec![],
                audio: vec![],
                cancelled: Arc::new(AtomicBool::new(cancelled)),
                tx,
            })
            .map(|()| rx)
    };
    assert!(matches!(
        enqueue(true).unwrap().recv_timeout(timeout),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    assert_eq!(slots(&router.handle, "alpha")[0].n_past, 0);
    assert!(matches!(
        enqueue(false).unwrap().recv_timeout(timeout),
        Ok(JobEvent::Done {
            prompt_tokens: 3,
            reused_tokens: 0,
            completion_tokens: 0,
            ..
        })
    ));
    router.handle.shutdown();
    assert!(matches!(enqueue(false), Err(EnqueueError::Shutdown)));
}

#[test]
fn context_shift_clamps_oversized_keep_and_preserves_the_expected_head_and_tail() {
    let mut cfg = one_slot();
    cfg.serve.ctx_size = 32;
    cfg.serve.prefill_chunk = 8;
    let plain = start(cfg.clone());
    cfg.serve.persist.context_shift = true;
    cfg.serve.persist.n_keep = i64::MAX;
    let shifted = start(cfg);
    let input = "0123456789abcdefghijklmnopqrstuv";
    assert_eq!(input.len(), 32);
    assert_error(
        plain.request(
            "POST",
            "/v1/completions",
            "",
            &format!(r#"{{"model":"alpha","prompt":"{input}","max_tokens":1}}"#),
        ),
        400,
        "context_length_exceeded",
        "exceeds server ctx_size (32)",
    );
    let reference = format!("{}{}", &input[..16], &input[24..]);
    let trimmed = completion(&plain, &reference, None, false);
    assert_eq!(trimmed.0, 24);
    assert_eq!(completion(&shifted, input, None, false), trimmed);
}

#[test]
fn context_shift_rejects_zero_discard_and_windowed_cache_then_can_cut_to_an_exact_head() {
    let model = build_tiny_model(SEED, Device::Cpu);
    let tokens = [17, 31, 45, 63];
    let mut full = model.new_cache();
    model.forward(&tokens, &mut full, false).unwrap().to_bits().unwrap();
    for (keep, discard) in [(0, 0), (4, 1), (5, 1)] {
        assert!(matches!(
            full.shift_context_for_test(&model, keep, discard),
            Err(Error::InvalidArgument(message)) if message.contains("outside 4 cached tokens")
        ));
        assert_eq!(full.len(), tokens.len());
    }
    full.shift_context_for_test(&model, 2, 2).unwrap();
    assert_eq!(full.len(), 2);
    let mut fresh = model.new_cache();
    model
        .forward(&tokens[..2], &mut fresh, false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(
        model.forward(&[7], &mut full, false).unwrap().to_bits().unwrap(),
        model.forward(&[7], &mut fresh, false).unwrap().to_bits().unwrap()
    );

    let mut ring = model
        .new_cache_with(KvCacheConfig {
            window: Some(2),
            prefill_chunk: Some(2),
            ..Default::default()
        })
        .unwrap();
    model.forward(&tokens, &mut ring, false).unwrap().to_bits().unwrap();
    model.forward(&[77, 88], &mut ring, false).unwrap().to_bits().unwrap();
    assert!(
        matches!(ring.shift_context_for_test(&model, 1, 2), Err(Error::Unsupported(message)) if message.contains("window"))
    );
    assert_eq!(ring.len(), 6);
}

#[test]
fn auto_slot_caps_keep_one_slot_when_resources_or_splitk_rows_are_exhausted() {
    const GIB: u64 = 1 << 30;
    let huge = auto_slots_from(Some(u64::MAX), u64::MAX, 1, 0, true);
    assert_eq!((huge.slots, huge.ram_cap, huge.splitk_cap), (1, 0, 32));
    let before = auto_slots_from(Some(4 * GIB + 1 + 3 * 4096 - 1), 1, 4096, 0, true);
    let at = auto_slots_from(Some(4 * GIB + 1 + 3 * 4096), 1, 4096, 0, true);
    assert_eq!((before.slots, at.slots), (2, 3));
    let split = auto_slots_from(None, 0, 0, 32, true);
    assert_eq!((split.slots, split.ram_cap, split.splitk_cap), (1, usize::MAX, 0));
    assert_eq!(usable_memory(Some(16 * GIB), Some(u64::MAX)), Some(0));
}

#[test]
fn lora_scale_refusals_leave_global_values_and_matching_radix_entries_intact() {
    let root = TmpPath::dir("router-lora-boundary", "data");
    let path = root.join("adapter");
    let slots = root.join("slots");
    std::fs::create_dir(&slots).unwrap();
    let mut cfg = one_slot();
    cfg.serve.persist.slot_save_path = Some(slots);
    cfg.serve.lora = vec![LoraSpec {
        path: path.to_str().unwrap().into(),
        scale: 0.5,
    }];
    let loaded = preload(cfg, SEED);
    LoraAdapter::new(
        &loaded.model,
        LoraConfig {
            r: 2,
            ..LoraConfig::all_linear()
        },
    )
    .unwrap()
    .save(&path)
    .unwrap();
    let router = RouterFixture::start(RouterConfig::default(), vec![loaded], vec![]);
    let endpoint = "/lora-adapters?model=alpha";
    let scale = || {
        let (status, entries) = router.request("GET", endpoint, "", "");
        assert_eq!(status, 200, "{entries:?}");
        entries.as_array().unwrap()[0]
            .get("scale")
            .and_then(Json::as_f64)
            .unwrap()
    };
    let prompt = "abcdefghijklmnop";
    assert_eq!(scale().to_bits(), 0.5_f64.to_bits());
    assert_eq!(completion(&router, prompt, Some(12), true).1, 0);
    erase(&router);
    for (body, message) in [
        ("{", "invalid JSON"),
        ("{}", "must be an array"),
        (r#"[{"id":-1}]"#, "integer"),
        (r#"[{"id":18446744073709551615}]"#, "unknown LoRA adapter id"),
        (r#"[{"id":0,"scale":1e39}]"#, "finite number"),
        (r#"[{"id":0,"scale":"0.5"}]"#, "finite number"),
    ] {
        assert_error(
            router.request("POST", endpoint, "", body),
            400,
            "invalid_request_error",
            message,
        );
        assert_eq!(scale().to_bits(), 0.5_f64.to_bits());
    }
    assert_eq!(completion(&router, prompt, None, true).1, 12);
    erase(&router);
    assert_eq!(
        router.request("POST", endpoint, "", r#"[{"id":0,"scale":-0.5}]"#).0,
        200
    );
    assert_eq!(scale().to_bits(), (-0.5_f64).to_bits());
    assert_eq!(completion(&router, prompt, None, true).1, 0);
}

#[test]
fn slot_filename_and_media_limits_respect_bytes_and_preserve_the_request() {
    let name = format!("{}x", "é".repeat(127));
    assert_eq!(name.len(), 255);
    assert_eq!(validate_filename(&name), Ok(()));
    assert_eq!(
        validate_filename(&(name + "x")).unwrap_err(),
        "filename must be 1..=255 bytes"
    );
    assert!(
        validate_filename("x\u{0085}y")
            .unwrap_err()
            .contains("control characters")
    );

    for (url, reason) in [
        ("data:image/png;base64", "Invalid uri-encoded"),
        ("data:text/plain;base64,AA==", "Invalid uri format"),
        ("data:image/png,AA==", "must be base64"),
        ("data:image/png;base64,====", "Invalid base64 value"),
        ("data:image/png;base64,AA_=", "invalid base64 character"),
    ] {
        assert!(
            matches!(image_bytes_from_url(url), Err(Error::InvalidArgument(message)) if message.contains(reason)),
            "{url:?}"
        );
    }
    let mut media = MediaParts {
        marker: "<image>".into(),
        files: vec![],
    };
    for i in 0..MAX_IMAGES_PER_REQUEST {
        media.push_url("  data:image/png;base64, A A = =  ").unwrap();
        assert_eq!(media.files.len(), i + 1);
        assert_eq!(media.files[i], [0]);
    }
    assert!(
        matches!(media.push_url("AA=="), Err(Error::InvalidArgument(message)) if message.contains("more than 16 images"))
    );
    assert_eq!(media.files, vec![vec![0]; MAX_IMAGES_PER_REQUEST]);
}

#[test]
fn image_splicing_updates_only_boundaries_after_each_placeholder() {
    let pad = 9;
    let mut tokens = vec![1, pad, 2, pad, 3];
    let (mut before, mut between, mut at_second, mut end) = (1, 2, 3, 5);
    assert!(matches!(
        splice(&mut tokens, pad, &[vec![10]], &mut [&mut end]),
        Err(Error::InvalidArgument(message)) if message.contains("2 image placeholder tokens for 1 images")
    ));
    assert_eq!(tokens, [1, 9, 2, 9, 3]);
    assert_eq!(end, 5);
    splice(
        &mut tokens,
        pad,
        &[vec![10, 11], vec![12, 13, 14]],
        &mut [&mut before, &mut between, &mut at_second, &mut end],
    )
    .unwrap();
    assert_eq!(tokens, [1, 10, 11, 2, 12, 13, 14, 3]);
    assert_eq!((before, between, at_second, end), (1, 3, 4, 8));
}

#[test]
fn shared_prefix_survives_its_origin_and_releasing_one_borrower() {
    let model = build_tiny_model(SEED, Device::Cpu);
    let seed = [32, 51, 71, 91];
    let mut origin = model.new_cache();
    model.forward(&seed, &mut origin, false).unwrap().to_bits().unwrap();

    let root = origin.export_shared_stateless_at_for_test(0).unwrap();
    let prefix = origin.export_shared_stateless_at_for_test(3).unwrap();
    assert!(origin.export_shared_stateless_at_for_test(seed.len() + 1).is_err());
    assert_eq!(origin.len(), seed.len());
    let (mut first, mut second) = (model.new_cache(), model.new_cache());
    first.import_shared_prefix_for_test(&prefix).unwrap();
    second.import_shared_prefix_for_test(&prefix).unwrap();
    drop(origin);
    drop(prefix);

    assert_eq!((first.len(), second.len()), (3, 3));
    model.forward(&[12, 13], &mut first, false).unwrap().to_bits().unwrap();
    first.import_shared_prefix_for_test(&root).unwrap();
    assert_eq!((first.len(), second.len()), (0, 3));
    drop(first);

    let mut reference = model.new_cache();
    model
        .forward(&seed[..3], &mut reference, false)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(
        model.forward(&[29], &mut second, false).unwrap().to_bits().unwrap(),
        model.forward(&[29], &mut reference, false).unwrap().to_bits().unwrap()
    );
}

#[test]
fn optional_auxiliary_lane_leaves_the_single_foreground_slot_warm() {
    use crate::fixture::raw_http_headers;
    let router = start(one_slot());
    let prompt = "abcdefghijklmnop";
    assert_eq!(completion(&router, prompt, None, true).1, 0);
    let before = slots(&router.handle, "alpha");
    let (status, headers, body) = raw_http_headers(
        router.handle.local_addr(), "POST", "/v1/chat/completions", "x-rustymetal-lane: aux\r\n",
        r#"{"model":"alpha","messages":[{"role":"user","content":"title please"}],"max_tokens":1}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(headers.to_ascii_lowercase().contains("x-rustymetal-prefix-break: none"));
    let after = slots(&router.handle, "alpha");
    assert_eq!(before[0].n_past, after[0].n_past);
    assert_eq!(before[0].rewind_ring_entries, after[0].rewind_ring_entries);
    assert_eq!(before[0].rewind_ring_bytes, after[0].rewind_ring_bytes);
    assert_eq!(completion(&router, prompt, None, true).1, 15);
}

#[test]
fn stream_and_json_expose_prefix_break_and_anthropic_cache_creation() {
    use crate::fixture::raw_http_headers;
    let mut cfg = one_slot();
    cfg.serve.chat_template = Some("qwen3".into());
    let router = RouterFixture::start(
        RouterConfig { metrics: true, ..RouterConfig::default() }, vec![preload(cfg, SEED)], vec![],
    );
    let addr = router.handle.local_addr();
    let message = |system| format!(
        r#"{{"model":"alpha","system":"{system}","messages":[{{"role":"user","content":"explain an idea"}}],"max_tokens":1}}"#
    );
    let (code, head, body) = raw_http_headers(addr, "POST", "/v1/messages", "", &message("original"));
    assert_eq!(code, 200, "{body}");
    assert!(head.contains("x-rustymetal-prefix-break: none"), "{head}");
    let first = rustymetal::json::parse(&body).unwrap();
    let usage = first.get("usage").unwrap();
    assert_eq!(usage.get("input_tokens"), usage.get("cache_creation_input_tokens"));

    let (code, head, body) = raw_http_headers(addr, "POST", "/v1/messages", "", &message("edited"));
    assert_eq!(code, 200, "{body}");
    assert!(head.contains("x-rustymetal-prefix-break: system;token="), "{head}");
    assert!(head.contains("Access-Control-Expose-Headers: x-rustymetal-prefix-break"), "{head}");

    let (code, _, body) = raw_http_headers(addr, "POST", "/v1/chat/completions", "",
        r#"{"model":"alpha","messages":[{"role":"user","content":"other"}],"max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}"#);
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"prefix_break\":"), "{body}");
    let (code, _, body) = raw_http_headers(addr, "POST", "/v1/responses", "",
        r#"{"model":"alpha","input":"another prompt","max_output_tokens":1,"stream":true}"#);
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"prefix_break\":"), "{body}");
    let (code, _, metrics) = raw_http_headers(addr, "GET", "/metrics", "", "");
    assert_eq!(code, 200, "{metrics}");
    assert!(metrics.contains("rustymetal_prefix_breaks_total{reason=\"system\"} "), "{metrics}");
}

#[test]
fn concurrent_aux_requests_neither_borrow_nor_publish_foreground_prefixes() {
    use crate::fixture::raw_http_headers;
    use std::sync::Barrier;

    let mut cfg = one_slot();
    cfg.serve.slots = 2;
    let router = start(cfg);
    let warm_prompt = "abcdefghijklmnop";
    let aux_only_prompt = "ZYXWVUTSRQPONMLK";
    let cold = completion(&router, warm_prompt, Some(12), true);
    assert_eq!((cold.0, cold.1), (16, 0));
    let addr = router.handle.local_addr();
    let barrier = Barrier::new(3);
    std::thread::scope(|scope| {
        let aux = |prompt| {
            barrier.wait();
            let body = format!(
                r#"{{"model":"alpha","prompt":"{prompt}","temperature":0,"max_tokens":1,"cache_prompt":true,"cache_prefix_tokens":12}}"#
            );
            let (status, _, raw) = raw_http_headers(
                addr,
                "POST",
                "/v1/completions",
                "x-rustymetal-lane: aux\r\n",
                &body,
            );
            assert_eq!(status, 200, "{raw}");
            let response = rustymetal::json::parse(&raw).unwrap();
            let usage = response.get("usage").unwrap();
            assert_eq!(usage.get("prompt_tokens").and_then(Json::as_u64), Some(16));
            assert_eq!(
                usage
                    .get("prompt_tokens_details")
                    .unwrap()
                    .get("cached_tokens")
                    .and_then(Json::as_u64),
                Some(0),
                "auxiliary prompt borrowed foreground KV: {raw}"
            );
            response.get("choices").unwrap().as_array().unwrap()[0]
                .get("text")
                .unwrap()
                .as_str()
                .unwrap()
                .to_owned()
        };
        let same_prefix = scope.spawn(move || aux(warm_prompt));
        let private_prefix = scope.spawn(move || aux(aux_only_prompt));
        barrier.wait();
        let foreground = completion(&router, warm_prompt, Some(12), true);
        assert_eq!(foreground, (16, 15, cold.2.clone()));
        assert_eq!(same_prefix.join().unwrap(), cold.2);
        let aux_text = private_prefix.join().unwrap();
        let foreground = completion(&router, aux_only_prompt, Some(12), true);
        assert_eq!(foreground, (16, 0, aux_text));
    });
}
