#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::core::{build_chatml_tokenizer, build_tiny_model};
use rustymetal::extent::{
    MountedExtentInfo, MountedExtentSummary, StagingFingerprintInfo, extents_fingerprint_tag,
};
use rustymetal::json;
use rustymetal::serve::extent::fold_extent_identity;
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::Device;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

fn http_get(addr: std::net::SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(stream, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (_, body) = resp.split_once("\r\n\r\n").unwrap();
    body.to_owned()
}

#[test]
fn serve_props_exposes_extents_and_staging_and_folds_persist_model_id() {
    let model = build_tiny_model(Device::Cpu);
    let tok = build_chatml_tokenizer();

    // 1. Without extents: GET /props omits "extents" and "staging_mounted".
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = ServeConfig { slots: 1, ctx_size: 64, ..Default::default() };
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener, &model, &tok, cfg, Some(tx)));
        let handle = rx.recv().unwrap();
        let body = http_get(addr, "/props");
        handle.shutdown();
        let _ = h.join().unwrap();
        body
    });
    let j0 = json::parse(&jh).unwrap();
    assert!(j0.get("extents").is_none(), "unmounted /props must omit extents");
    assert!(j0.get("staging_mounted").is_none(), "unmounted /props must omit staging_mounted");

    // 2. With mounted extents + staging: GET /props includes both + PersistConfig.model_id folds tag.
    let ext_info = vec![MountedExtentInfo {
        id: "chem_v1".into(),
        sha256: "a".repeat(64),
        layers: vec![0, 1],
        experts_per_layer: vec![1, 2],
        doc_count: 3,
    }];
    let st_info = StagingFingerprintInfo {
        id: "live_ws".into(),
        generation: 4,
        step_seq: 9,
        manifest_sha256: "b".repeat(64),
    };
    let tag = extents_fingerprint_tag(&ext_info, Some(&st_info));
    let summary = MountedExtentSummary {
        extents: ext_info.clone(),
        staging_mounted: true,
        staging: Some(st_info),
        fingerprint_tag: tag.clone(),
    };

    let mut id_base = "core.gguf[100:1]".to_owned();
    let mut id_ext = id_base.clone();
    fold_extent_identity(&mut id_ext, Some(&summary));
    assert_eq!(id_ext, format!("{id_base};{tag}"));
    // Idempotent fold.
    fold_extent_identity(&mut id_ext, Some(&summary));
    assert_eq!(id_ext, format!("{id_base};{tag}"));
    // Unmounted fold leaves model_id untouched.
    fold_extent_identity(&mut id_base, None);
    assert_eq!(id_base, "core.gguf[100:1]");

    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let cfg2 = ServeConfig {
        slots: 1,
        ctx_size: 64,
        mounted_extents: Some(summary),
        ..Default::default()
    };
    let (tx2, rx2) = mpsc::channel();
    let body2 = std::thread::scope(|s| {
        let h = s.spawn(|| serve_with_listener(listener2, &model, &tok, cfg2, Some(tx2)));
        let handle = rx2.recv().unwrap();
        let body = http_get(addr2, "/props");
        handle.shutdown();
        let _ = h.join().unwrap();
        body
    });
    let j1 = json::parse(&body2).unwrap();
    assert_eq!(j1.get("staging_mounted").and_then(json::Json::as_bool), Some(true));
    let arr = j1.get("extents").and_then(json::Json::as_array).unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0].get("id").and_then(json::Json::as_str), Some("chem_v1"));
    assert_eq!(arr[0].get("doc_count").and_then(json::Json::as_u64), Some(3));
}
