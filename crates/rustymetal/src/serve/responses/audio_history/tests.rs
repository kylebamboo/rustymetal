#![allow(clippy::unwrap_used)] // Test fixtures and assertions.

use super::*;
use crate::audio::wav::PCM_DECODE_CALLS;
use crate::json::parse;
use std::sync::{Barrier, Mutex, atomic::AtomicUsize};

const MIB: usize = 1024 * 1024;
static TEST_BUDGET: AtomicUsize = AtomicUsize::new(0);
static LOCK: Mutex<()> = Mutex::new(());

fn audio(data: &str) -> String {
    format!(r#"{{"type":"input_audio","format":"wav","data":"{data}"}}"#)
}

fn request(parts: &str, extra: &str) -> Json {
    parse(&format!(
        r#"{{"input":[{{"role":"user","content":[{parts}]}}]{extra}}}"#
    ))
    .unwrap()
}

fn child(id: &str, store: bool) -> Json {
    parse(&format!(
        r#"{{"input":"hello","previous_response_id":"{id}","store":{store}}}"#
    ))
    .unwrap()
}

fn capture() -> (usize, usize, usize) {
    let (calls, bytes) = audio_parts::WAV_DECODED.with(std::cell::Cell::get);
    (calls, bytes, PCM_DECODE_CALLS.with(std::cell::Cell::get))
}

fn error(root: &Json, store: &ResponseStore, projector: bool) -> HttpErr {
    resolve_for_generation(root, store, projector)
        .err()
        .unwrap()
}

#[test]
fn preflight_refusals_decode_no_wav_or_pcm() {
    let _lock = LOCK.lock().unwrap();
    ActiveWav::use_test_counter(&TEST_BUDGET);
    let store = ResponseStore::default();
    let wav = audio("YQ==");
    let malformed = audio("!");
    let before = capture();
    assert_eq!(
        error(&request(&malformed, ""), &store, false).2,
        format!("unsupported: {}", crate::vision::media::NO_AUDIO_PROJECTOR)
    );
    let explicit = "audio input on /v1/responses requires explicit store:true or store:false";
    for extra in ["", r#","store":null"#] {
        assert_eq!(error(&request(&malformed, extra), &store, true).2, explicit);
    }
    assert_eq!(
        error(&request(&malformed, r#","store":1"#), &store, true).2,
        "\"store\" must be a boolean"
    );
    assert_eq!(
        error(
            &request(
                &malformed,
                r#","store":false,"kv_spill_escalate_exact":true"#
            ),
            &store,
            true
        )
        .2,
        audio_parts::SPILL_ERROR
    );
    let nested = parse(&format!(r#"{{"input":[{{"role":"user","content":[{wav}]}},{{"type":"function_call_output","call_id":"call","output":[{wav},{wav},{wav},{malformed}]}}],"store":false}}"#)).unwrap();
    assert_eq!(
        error(&nested, &store, true).2,
        "invalid argument: 5 audio clips in one request (at most 4)"
    );
    let final_leaf = parse(&format!(r#"{{"input":[{{"role":"user","content":[{wav}]}},{{"type":"function_call_output","call_id":"call","output":[{wav},{malformed}]}}],"store":false}}"#)).unwrap();
    assert_eq!(
        error(&final_leaf, &store, true).2,
        "invalid argument: Invalid base64 value: invalid base64 character"
    );
    assert_eq!(
        resolve_for_count(&final_leaf, &store).err().unwrap().2,
        audio_parts::COUNT_ERROR
    );

    let cap = ActiveWav::acquire(64 * MIB).unwrap();
    assert_eq!(ActiveWav::bytes(), 64 * MIB);
    assert_eq!(
        error(&request(&wav, r#","store":false"#), &store, true),
        (
            429,
            "rate_limit_error",
            "server audio preparation budget is full".into()
        )
    );
    assert_eq!(capture(), before);
    drop(cap);
    let accepted = request(
        &[&wav; 4]
            .into_iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(","),
        r#","store":false"#,
    );
    let owners = resolve_for_generation(&accepted, &store, true).unwrap();
    assert_eq!(capture(), (before.0 + 4, before.1 + 4, before.2));
    assert_eq!(ActiveWav::bytes(), 4);
    drop(owners);
    assert_eq!(ActiveWav::bytes(), 0);
}

#[test]
fn exact_wav_limits_cover_per_clip_aggregate_and_predecode_store_charge() {
    let _lock = LOCK.lock().unwrap();
    ActiveWav::use_test_counter(&TEST_BUDGET);
    let store = ResponseStore::default();
    let input = |digits| request(&audio(&"A".repeat(digits)), r#","store":false"#);
    let digits_16_mib = (16 * MIB * 4).div_ceil(3);
    let before = capture();
    let at_limit = resolve_for_generation(&input(digits_16_mib), &store, true).unwrap();
    assert_eq!(at_limit.audio.0[0].wav.capacity(), 16 * MIB);
    drop(at_limit);
    let decoded = (before.0 + 1, before.1 + 16 * MIB, before.2);
    assert_eq!(capture(), decoded);
    assert_eq!(
        error(&input(digits_16_mib + 1), &store, true).2,
        "invalid argument: audio: input size 16777217 bytes exceeds limit (16777216 bytes)"
    );
    let want_store = request(&audio(&"A".repeat(digits_16_mib)), r#","store":true"#);
    assert_eq!(error(&want_store, &store, true), history_too_large());
    assert_eq!(capture(), decoded);
    drop(want_store);

    let inherited = Arc::new(vec![0; 12 * MIB]);
    let items =
        vec![parse(r#"{"type":"function_call_output","call_id":"c","output":[{}]}"#).unwrap()];
    let sidecar = AudioHistory(vec![Binding {
        item: 0,
        part: 0,
        wav: inherited.clone(),
    }]);
    store
        .insert_audio("parent".into(), items, Vec::new(), sidecar)
        .unwrap();
    let combined = |digits| {
        let clip = audio(&"A".repeat(digits));
        parse(&format!(r#"{{"input":[{{"type":"function_call_output","call_id":"d","output":[{clip}]}}],"store":false,"previous_response_id":"parent"}}"#)).unwrap()
    };
    let digits_12_mib = 16 * MIB;
    assert_eq!(
        error(&combined(digits_12_mib + 2), &store, true).2,
        "audio: combined decoded WAV size exceeds 25165824 bytes"
    );
    assert_eq!(capture(), decoded);
    let exact = resolve_for_generation(&combined(digits_12_mib), &store, true).unwrap();
    assert_eq!(ActiveWav::bytes(), 24 * MIB);
    assert_eq!(capture(), (decoded.0 + 1, decoded.1 + 12 * MIB, decoded.2));
    assert!(Arc::ptr_eq(&exact.audio.0[0].wav, &inherited));
    drop(exact);
    assert_eq!(ActiveWav::bytes(), 0);
}

#[test]
fn branches_charge_full_clip_and_survive_parent_eviction_without_wire_or_token_state() {
    let _lock = LOCK.lock().unwrap();
    ActiveWav::use_test_counter(&TEST_BUDGET);
    let store = ResponseStore::default();
    let source = request(&audio("YQ=="), r#","store":true"#);
    let RequestAudio {
        linked,
        audio,
        active,
    } = resolve_for_generation(&source, &store, true).unwrap();
    let weak = Arc::downgrade(&audio.0[0].wav);
    assert!(!Json::Array(linked.items.clone()).to_json().contains("YQ=="));
    assert!(
        !Json::Array(linked.items.clone())
            .to_json()
            .contains("input_audio")
    );
    store
        .insert_audio("parent".into(), linked.items, Vec::new(), audio)
        .unwrap();
    drop(active);
    let before = capture();
    assert_eq!(
        resolve_for_count(&child("parent", false), &store)
            .err()
            .unwrap()
            .2,
        audio_parts::COUNT_ERROR
    );
    assert_eq!(store.exact_recall_tokens("parent"), None);

    let pinned = Barrier::new(3);
    let evicted = Barrier::new(3);
    std::thread::scope(|scope| {
        for id in ["left", "right"] {
            let (store, weak, pinned, evicted) = (&store, &weak, &pinned, &evicted);
            scope.spawn(move || {
                ActiveWav::use_test_counter(&TEST_BUDGET);
                let before = capture();
                let mut branch =
                    resolve_for_generation(&child("parent", true), store, true).unwrap();
                let wav = weak.upgrade().unwrap();
                assert!(Arc::ptr_eq(&branch.audio.0[0].wav, &wav));
                assert_eq!(capture(), before);
                pinned.wait();
                evicted.wait();
                assert_eq!(branch.audio.clips().next(), Some(&b"a"[..]));
                store
                    .insert_audio(
                        id.into(),
                        std::mem::take(&mut branch.linked.items),
                        Vec::new(),
                        std::mem::take(&mut branch.audio),
                    )
                    .unwrap();
            });
        }
        pinned.wait();
        assert_eq!(ActiveWav::bytes(), 2);
        for i in 0..256 {
            store.insert_with_tokens(
                format!("unrelated-{i}"),
                vec![Json::Null],
                Vec::new(),
                None,
                None,
            );
            let (entries, bytes) = store.usage();
            assert!(entries <= 256 && bytes <= HISTORY_LIMIT);
        }
        assert_eq!(error(&child("parent", false), &store, true).0, 404);
        evicted.wait();
    });
    let mut replay = resolve_for_generation(&child("left", false), &store, true).unwrap();
    assert!(Arc::ptr_eq(
        &replay.audio.0[0].wav,
        &weak.upgrade().unwrap()
    ));
    assert_eq!(capture(), before);
    let oversized = vec![Json::String("x".repeat(HISTORY_LIMIT))];
    assert_eq!(
        store.insert_audio(
            "oversized".into(),
            std::mem::take(&mut replay.linked.items),
            oversized,
            std::mem::take(&mut replay.audio)
        ),
        Err(history_too_large())
    );
    assert_eq!(error(&child("oversized", false), &store, true).0, 404);
    drop(replay);
    drop(store);
    assert!(weak.upgrade().is_none());
    assert_eq!(ActiveWav::bytes(), 0);
}

#[test]
fn concurrent_wav_leases_enforce_the_process_boundary_and_release_on_abort() {
    let _lock = LOCK.lock().unwrap();
    ActiveWav::use_test_counter(&TEST_BUDGET);
    let start = Barrier::new(5);
    let acquired = Barrier::new(5);
    let release = Barrier::new(5);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                ActiveWav::use_test_counter(&TEST_BUDGET);
                start.wait();
                let lease = ActiveWav::acquire(16 * MIB).unwrap();
                acquired.wait();
                release.wait();
                drop(lease);
            });
        }
        start.wait();
        acquired.wait();
        assert_eq!(ActiveWav::bytes(), 64 * MIB);
        assert_eq!(ActiveWav::acquire(1).err().unwrap().0, 429);
        release.wait();
    });
    assert_eq!(ActiveWav::bytes(), 0);
}

#[test]
fn byte_lru_charges_each_entry_for_the_same_wav_owner() {
    let store = ResponseStore::default();
    let shared = Arc::new(vec![0; 9 * MIB]);
    let weak = Arc::downgrade(&shared);
    for id in ["first", "second"] {
        let items = vec![parse(r#"{"role":"user","content":[{}]}"#).unwrap()];
        let sidecar = AudioHistory(vec![Binding {
            item: 0,
            part: 0,
            wav: shared.clone(),
        }]);
        store
            .insert_audio(id.into(), items, Vec::new(), sidecar)
            .unwrap();
        let (entries, bytes) = store.usage();
        assert_eq!(entries, 1);
        assert!(bytes > 9 * MIB && bytes <= HISTORY_LIMIT);
    }
    assert_eq!(
        store.snapshot(Some("first"), |_| Ok(())).err().unwrap().0,
        404
    );
    drop(shared);
    assert_eq!(weak.strong_count(), 1);
    drop(store);
    assert!(weak.upgrade().is_none());
}

fn request_scheduler(
    model: &crate::nn::LlamaModel,
    tok: &crate::tokenizer::Tokenizer,
) -> Arc<crate::serve::engine::SharedScheduler> {
    use crate::serve::{chat::ChatRenderConfig, engine::SharedScheduler, media};
    let cfg = ChatRenderConfig::build(tok, false, false, None, None).unwrap();
    let sched = SharedScheduler::new_with_watcher(
        "test".into(), 128, 1, 4, false, None, false, crate::ExecMode::Exact, Arc::new(cfg), None,
    );
    media::attach_front(&sched, model, tok).unwrap();
    sched
}

fn http_request(path: &str, body: String) -> crate::serve::http::HttpRequest {
    crate::serve::http::HttpRequest {
        method: "POST".into(),
        path: path.into(),
        query: String::new(),
        headers: Default::default(),
        body: body.into_bytes(),
    }
}

fn connected_stream() -> (std::net::TcpStream, std::net::TcpStream) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    (listener.accept().unwrap().0, peer)
}

#[test]
fn responses_spill_escalation_requires_a_linked_parent_before_prompt_fit() {
    use crate::serve::http_audio_exact::{audio_fixture::build_chat_omni_tokenizer, fixture};
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "spill_parent");
    let tok = build_chat_omni_tokenizer();
    let model = fixture::model(crate::Device::Cpu, &dir, false);
    let sched = request_scheduler(&model, &tok);
    sched.signal_shutdown();
    let (mut stream, _peer) = connected_stream();
    let error_for = |stream: &mut std::net::TcpStream, body| {
        let req = http_request("/v1/responses", body);
        super::super::handle_responses(stream, &req, &sched, &tok).unwrap_err()
    };
    for parent in ["", r#","previous_response_id":null"#] {
        let oversized = "hello ".repeat(256);
        let body = format!(r#"{{"input":"{oversized}","kv_spill_escalate_exact":true{parent}}}"#);
        assert_eq!(
            error_for(&mut stream, body),
            (400, "invalid_request_error", "kv_spill_escalate_exact requires previous_response_id".into())
        );
    }
    assert_eq!(
        error_for(&mut stream, r#"{"input":"hello","kv_spill_escalate_exact":"true"}"#.into()),
        (400, "invalid_request_error", "\"kv_spill_escalate_exact\" must be a boolean".into())
    );
    assert_eq!(
        error_for(&mut stream, r#"{"input":"hello","kv_spill_escalate_exact":false}"#.into()),
        crate::serve::engine::EnqueueError::Shutdown.to_http(),
    );
    let with_audio = request(&audio("!"), r#","store":false,"kv_spill_escalate_exact":true"#);
    assert_eq!(
        error_for(&mut stream, with_audio.to_json()),
        (400, "invalid_request_error", "audio input cannot be combined with kv_spill_escalate_exact".into()),
    );
}

#[test]
fn mixed_media_image_cap_refuses_messages_and_responses_before_wav_decode() {
    use crate::serve::http_audio_exact::{audio_fixture::build_chat_omni_tokenizer, fixture};
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "mixed_image_cap");
    let tok = build_chat_omni_tokenizer();
    let model = fixture::model(crate::Device::Cpu, &dir, true);
    let sched = request_scheduler(&model, &tok);
    let (mut stream, _peer) = connected_stream();
    let before = capture();
    let images = |leaf: &str, count| vec![leaf; count].join(",");
    let msgs = images(r#"{"type":"image","source":{"type":"base64","data":"YQ=="}}"#, 17);
    let wav = audio("YQ==");
    let request = http_request("/v1/messages", format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"c","content":[{msgs},{wav}]}}]}}]}}"#
    ));
    let err = crate::serve::anthropic::handle_messages(&mut stream, &request, &sched, &tok).unwrap_err();
    let expected = "invalid argument: more than 16 images in one request";
    assert_eq!(err, bad(expected));
    assert_eq!(capture(), before);

    let prior_images = images(r#"{"type":"input_image","image_url":"data:image/png;base64,YQ=="}"#, 16);
    sched.responses.insert_with_tokens(
        "parent".into(),
        vec![parse(&format!(r#"{{"role":"user","content":[{prior_images}]}}"#)).unwrap()],
        Vec::new(), None, None,
    );
    let request = http_request("/v1/responses", format!(
        r#"{{"previous_response_id":"parent","store":false,"input":[{{"type":"function_call_output","call_id":"c","output":[
        {wav},{{"type":"input_image","image_url":"data:image/png;base64,YQ=="}}]}}]}}"#
    ));
    let err = super::super::handle_responses(&mut stream, &request, &sched, &tok).unwrap_err();
    assert_eq!(err, bad(expected));
    assert_eq!(capture(), before);
}

#[test]
fn responses_enqueue_rejection_releases_pinned_wav_and_active_budget() {
    use crate::serve::http_audio_exact::{audio_fixture::build_chat_omni_tokenizer, fixture};
    let _lock = LOCK.lock().unwrap();
    ActiveWav::use_test_counter(&TEST_BUDGET);
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "enqueue_reject");
    let tok = build_chat_omni_tokenizer();
    let model = fixture::model(crate::Device::Cpu, &dir, false);
    let sched = request_scheduler(&model, &tok);
    let wav = Arc::new(crate::audio::encode_pcm16_wav_16k(&[0.25; 960]));
    let weak = Arc::downgrade(&wav);
    let items = vec![parse(r#"{"role":"user","content":[{}]}"#).unwrap()];
    sched.responses.insert_audio(
        "parent".into(), items, Vec::new(), AudioHistory(vec![Binding { item: 0, part: 0, wav }]),
    ).unwrap();
    sched.signal_shutdown();
    let (mut stream, _peer) = connected_stream();
    let req = http_request("/v1/responses", child("parent", true).to_json());
    let (wav_calls, wav_bytes, pcm_calls) = capture();
    assert_eq!(ActiveWav::bytes(), 0);
    assert_eq!(
        super::super::handle_responses(&mut stream, &req, &sched, &tok).unwrap_err(),
        crate::serve::engine::EnqueueError::Shutdown.to_http(),
    );
    assert_eq!(capture(), (wav_calls, wav_bytes, pcm_calls + 1));
    assert_eq!(ActiveWav::bytes(), 0);
    assert_eq!(weak.strong_count(), 1);
    assert_eq!(sched.responses.usage().0, 1);
    drop(sched);
    assert!(weak.upgrade().is_none());
}
