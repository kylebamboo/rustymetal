use super::audio_fixture::{
    b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, encode_24bit_bmp, http_req,
    write_tiny_vis_gguf,
};
use super::http_audio_apis::fixture::{Server, config};
use crate::tmp_path::TmpPath;
use rustymetal::json;
use rustymetal::serve::media::configure_vision_with_headroom;
use rustymetal::serve::serve_with_listener;
use rustymetal::vision::media::{VisionResidency, VisionResidencySnapshot};
use rustymetal::{Device, Error, ExecMode, vision};
use std::net::TcpListener;
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[test]
fn unreserved_vision_rechecks_exact_headroom_after_eviction_and_failed_load() {
    let dir = TmpPath::dir("vision-residency", "retry");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let store = vision::load_store_for_encoder(
        &path,
        Device::Cpu,
        ExecMode::Exact,
        (None, None),
        16,
        &build_chat_omni_tokenizer(),
    )
    .unwrap();
    let weights = store.vision_projector_bytes();
    let needed = weights + vision::DEFAULT_MEDIA_BUDGET as u64;
    let available = Arc::new(AtomicU64::new(needed - 1));
    let probes = Arc::new(AtomicUsize::new(0));
    // Advance the caller's clock between operations, with a large TTL relative to this fixture.
    let ttl = Duration::from_secs(3600);
    configure_vision_with_headroom(&store, VisionResidency::LazyUnreserved, ttl, {
        let (available, probes) = (Arc::clone(&available), Arc::clone(&probes));
        move || {
            probes.fetch_add(1, Ordering::Relaxed);
            Some(available.load(Ordering::Relaxed))
        }
    })
    .unwrap();
    assert_eq!(
        store.projector_reservation(VisionResidency::LazyUnreserved),
        (0, 0)
    );
    assert_eq!(
        store.projector_reservation(VisionResidency::Lazy),
        (weights, 1)
    );

    let bmp = encode_24bit_bmp(24, 24);
    let (mut queued, ids) = store.prepare(&bmp).unwrap();
    let handle = queued.handle;
    assert_eq!(
        probes.load(Ordering::Relaxed),
        0,
        "planning must preserve headroom"
    );
    let refusal = Error::ResourceExhausted(format!(
        "mmproj: insufficient vision projector headroom (need {needed} bytes, available {})",
        needed - 1,
    ));
    assert_eq!(store.ensure(&mut queued), Err(refusal.clone()));
    assert!(queued.entry.is_none());
    assert_eq!(store.vision_residency(), VisionResidencySnapshot::default());

    // At equality, load once and serve a hot cache hit even if free headroom drops.
    available.store(needed, Ordering::Relaxed);
    store.ensure(&mut queued).unwrap();
    let entry = queued.entry.take().unwrap();
    let bits = entry.embeds.to_bits().unwrap();
    let row_bytes = (entry.embeds.size() * 4) as u64;
    drop(entry);
    drop(queued);
    let resident = VisionResidencySnapshot {
        is_vision_loaded: true,
        vision_resident_bytes: weights,
        vision_loads: 1,
        vision_evictions: 0,
    };
    assert_eq!(store.vision_residency(), resident);
    available.store(needed - 1, Ordering::Relaxed);
    let (mut back_to_back, same_ids) = store.prepare(&bmp).unwrap();
    assert_eq!(same_ids, ids);
    assert_eq!(
        store.evict_idle_encoders(Instant::now() + ttl),
        0,
        "queued cache hit holds a lease"
    );
    store.ensure(&mut back_to_back).unwrap();
    assert_eq!(
        back_to_back
            .entry
            .as_ref()
            .unwrap()
            .embeds
            .to_bits()
            .unwrap(),
        bits
    );
    assert_eq!(probes.load(Ordering::Relaxed), 2);
    drop(back_to_back);
    assert_eq!(
        store.evict_idle_encoders(Instant::now()),
        0,
        "cache hit restarts idle time"
    );
    assert_eq!(
        store.evict_idle_encoders(Instant::now() + ttl),
        weights + row_bytes
    );
    let evicted = VisionResidencySnapshot {
        vision_loads: 1,
        vision_evictions: 1,
        ..Default::default()
    };
    assert_eq!(store.vision_residency(), evicted);

    let (mut retry, retry_ids) = store.prepare(&bmp).unwrap();
    assert_eq!((retry.handle, retry_ids), (handle, ids));
    assert_eq!(store.ensure(&mut retry), Err(refusal));
    assert_eq!(store.vision_residency(), evicted);
    let backup = dir.join("saved.gguf");
    std::fs::rename(&path, &backup).unwrap();
    available.store(needed, Ordering::Relaxed);
    assert!(matches!(store.ensure(&mut retry), Err(Error::Io(_))));
    assert!(retry.entry.is_none());
    assert_eq!(
        store.vision_residency(),
        evicted,
        "file I/O failure cannot charge residency"
    );
    std::fs::rename(&backup, &path).unwrap();
    store.ensure(&mut retry).unwrap();
    assert_eq!(retry.entry.unwrap().embeds.to_bits().unwrap(), bits);
    assert_eq!(
        store.vision_residency(),
        VisionResidencySnapshot {
            vision_loads: 2,
            vision_evictions: 1,
            ..resident
        }
    );
    assert_eq!(probes.load(Ordering::Relaxed), 5);
}

#[test]
fn vision_cli_refuses_numeric_overflow_and_empty_residency() {
    for (flag, diagnostic) in [
        (
            "--vision-idle-ttl=18446744073709551616",
            r#"--vision-idle-ttl: expected a non-negative integer in seconds, got "18446744073709551616""#,
        ),
        (
            "--vision-idle-ttl=0.5",
            r#"--vision-idle-ttl: expected a non-negative integer in seconds, got "0.5""#,
        ),
        (
            "--vision-residency=",
            r#"--vision-residency: expected lazy, lazy-unreserved, or eager, got """#,
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["serve", flag])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{flag}: {stderr}");
        assert_eq!(
            stderr.lines().next(),
            Some(format!("invalid argument: {diagnostic}").as_str())
        );
    }
}

#[test]
fn vision_http_budget_refusal_recovers_and_zero_ttl_keeps_unreserved_weights() {
    let dir = TmpPath::dir("vision-residency", "wire-retry");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let tok = build_chat_omni_tokenizer();
    let mut model = build_tiny_causal(Device::Cpu, Some(128));
    let store = vision::attach(&mut model, &tok, &path, ExecMode::Exact, (None, None)).unwrap();
    let weights = store.vision_projector_bytes();
    let needed = weights + vision::DEFAULT_MEDIA_BUDGET as u64;
    let budget = Arc::new(AtomicU64::new(needed - 1));
    configure_vision_with_headroom(&store, VisionResidency::LazyUnreserved, Duration::ZERO, {
        let budget = Arc::clone(&budget);
        move || Some(budget.load(Ordering::Relaxed))
    })
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        serve_with_listener(listener, &model, &tok, config(128), Some(tx))
            .unwrap()
            .1
            .unwrap();
    });
    let handle = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let server = Server(
        handle.local_addr(),
        Box::new(move || handle.shutdown()),
        Some(thread),
    );
    let request = |data: &str| {
        let body = format!(
            r#"{{"input":[{{"type":"image_url","image_url":{{"url":"data:image/bmp;base64,{data}"}}}}]}}"#
        );
        let (status, payload) = http_req(server.0, "POST", "/v1/embeddings", &body);
        (status, json::parse(&payload).unwrap())
    };
    let (status, malformed) = request("!");
    assert_eq!(status, 400, "{malformed:?}");
    assert!(
        malformed
            .get("error")
            .unwrap()
            .get("message")
            .unwrap()
            .as_str()
            .unwrap()
            .contains("Invalid base64")
    );
    assert_eq!(store.vision_residency(), VisionResidencySnapshot::default());

    let first = b64_bytes(&encode_24bit_bmp(24, 24));
    let (status, refused) = request(&first);
    assert_eq!(status, 503, "{refused:?}");
    let err = refused.get("error").unwrap();
    assert_eq!(
        err.get("type").unwrap().as_str(),
        Some("vision_projector_oom")
    );
    assert_eq!(store.vision_residency(), VisionResidencySnapshot::default());

    budget.store(needed, Ordering::Relaxed);
    let (status, accepted) = request(&first);
    assert_eq!(status, 200, "{accepted:?}");
    assert_eq!(
        store.evict_idle_encoders(Instant::now() + Duration::from_secs(3600)),
        0
    );

    // A different image forces a new encode while the admitted tower is still resident.
    budget.store(0, Ordering::Relaxed);
    let (status, another) = request(&b64_bytes(&encode_24bit_bmp(32, 24)));
    assert_eq!(status, 200, "{another:?}");
    let (status, hot) = request(&first);
    assert_eq!(status, 200, "{hot:?}");
    assert_eq!(hot.get("data"), accepted.get("data"));
    assert_eq!(
        store.vision_residency(),
        VisionResidencySnapshot {
            is_vision_loaded: true,
            vision_resident_bytes: weights,
            vision_loads: 1,
            vision_evictions: 0,
        }
    );
}
