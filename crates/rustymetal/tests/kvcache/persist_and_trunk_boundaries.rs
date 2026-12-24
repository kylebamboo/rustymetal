//! KV persistence and trunk ownership through the router's normal HTTP endpoints.

use super::shrink::dense_model_with_dtype;
use crate::tmp_path::TmpPath;
use rustymetal::json::{Json, parse};
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::serve::{
    ModelEntryConfig, PersistConfig, PreloadedModel, RouterConfig, ServeConfig,
    serve_router_preloaded,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype, ExecMode};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

const LAYERS: usize = 2;
const HD: usize = 64;

pub(super) fn tokenizer() -> Tokenizer {
    let vocab = (0..64)
        .map(|id| {
            let token = if id == 0 {
                "[UNK]".into()
            } else {
                format!("t{id}")
            };
            (token, parse(&id.to_string()).unwrap())
        })
        .collect();
    Tokenizer::from_json(
        &parse(&format!(
            r#"{{"pre_tokenizer":{{"type":"BertPreTokenizer"}},
            "model":{{"type":"WordPiece","unk_token":"[UNK]","vocab":{}}}}}"#,
            Json::Object(vocab).to_json(),
        ))
        .unwrap(),
    )
    .unwrap()
}

fn entry(alias: &str, kv: KvCacheConfig, persist: PersistConfig) -> PreloadedModel {
    let cfg = ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 64,
        kv_config: kv,
        persist,
        ..Default::default()
    };
    let mut cfg = ModelEntryConfig::from_serve(alias, None, cfg);
    cfg.device = Device::Cpu;
    cfg.exec_mode = ExecMode::Exact;
    PreloadedModel {
        cfg,
        model: dense_model_with_dtype(
            LAYERS,
            1,
            2,
            HD,
            2 * HD,
            Device::Cpu,
            kv.store_dtype.unwrap_or(Dtype::BF16),
        ),
        draft: None,
        tok: tokenizer(),
    }
}

pub(super) fn run_router<T>(models: Vec<PreloadedModel>, run: impl FnOnce(SocketAddr) -> T) -> T {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let cfg = RouterConfig {
            metrics: true,
            memory_budget_bytes: Some(1 << 30),
            ..Default::default()
        };
        serve_router_preloaded(listener, cfg, models, vec![], Some(tx))
            .unwrap()
            .1
            .unwrap();
    });
    let handle = match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(handle) => handle,
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            thread.join().unwrap();
            panic!("router exited before reporting readiness");
        }
        Err(e) => panic!("router readiness: {e}"),
    };
    let result = run(handle.local_addr());
    handle.shutdown();
    thread.join().unwrap();
    result
}

fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let timeout = Duration::from_secs(10);
    let mut sock = TcpStream::connect_timeout(&addr, timeout).unwrap();
    sock.set_read_timeout(Some(timeout)).unwrap();
    sock.set_write_timeout(Some(timeout)).unwrap();
    write!(
        sock,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    ).unwrap();
    let mut response = String::new();
    sock.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    (
        head.split_whitespace().nth(1).unwrap().parse().unwrap(),
        body.into(),
    )
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Completion {
    cached: u64,
    text: String,
}

pub(super) fn complete(addr: SocketAddr, prompt: &str) -> Completion {
    let body = format!(
        r#"{{"model":"alpha","prompt":{},"max_tokens":1,"temperature":0,"cache_prompt":true}}"#,
        Json::String(prompt.into()).to_json(),
    );
    let (status, body) = http(addr, "POST", "/v1/completions", &body);
    assert_eq!(status, 200, "{body}");
    let reply = parse(&body).unwrap();
    let cached = reply
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    let text = reply.get("choices").unwrap().as_array().unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned();
    Completion { cached, text }
}

pub(super) fn slot(addr: SocketAddr, action: &str, filename: &str) -> (u16, Json) {
    let (status, body) = http(
        addr,
        "POST",
        &format!("/slots/0?action={action}&model=alpha"),
        &format!(r#"{{"filename":"{filename}"}}"#),
    );
    (status, parse(&body).unwrap())
}

pub(super) fn saved(addr: SocketAddr, dir: &Path, filename: &str, n: u64) -> Vec<u8> {
    let (status, reply) = slot(addr, "save", filename);
    assert_eq!(status, 200, "{reply:?}");
    assert_eq!(
        reply.get("n_saved").and_then(Json::as_u64),
        Some(n),
        "{reply:?}"
    );
    fs::read(dir.join(filename)).unwrap()
}

pub(super) fn read_u64(bytes: &[u8], offset: &mut usize) -> usize {
    let end = *offset + 8;
    let value = u64::from_le_bytes(bytes[*offset..end].try_into().unwrap());
    *offset = end;
    usize::try_from(value).unwrap()
}

pub(super) fn field(bytes: &[u8], offset: &mut usize) -> Range<usize> {
    let len = read_u64(bytes, offset);
    let field = *offset..*offset + len;
    *offset = field.end;
    field
}

#[derive(Debug)]
struct Layout {
    kind: Range<usize>,
    fingerprint: Range<usize>,
    layers: usize,
    first_tag: usize,
}

fn layout(bytes: &[u8]) -> Layout {
    assert_eq!(&bytes[..8], b"RMXKVST\0");
    let mut offset = 12;
    let kind = field(bytes, &mut offset);
    let fingerprint = field(bytes, &mut offset);
    let tokens = read_u64(bytes, &mut offset);
    offset += 4 * tokens;
    assert_eq!(read_u64(bytes, &mut offset), 1);
    assert_eq!(&bytes[field(bytes, &mut offset)], b"kv");
    assert_eq!(read_u64(bytes, &mut offset), tokens);
    let layers = offset;
    assert_eq!(read_u64(bytes, &mut offset), LAYERS);
    Layout {
        kind,
        fingerprint,
        layers,
        first_tag: offset,
    }
}

fn set_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn change_version(bytes: &mut [u8], version: u32) {
    bytes[8..12].copy_from_slice(&version.to_le_bytes());
}

fn flip_checksum(bytes: &mut [u8]) {
    *bytes.last_mut().unwrap() ^= 1;
}

#[test]
fn slot_restore_refuses_malformed_v1_and_v2_states_without_replacing_live_rows() {
    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (quant, version) in [
        (None, 1),
        (Some(KvQuant::Tq4), 2),
        (Some(KvQuant::TqK8V4), 2),
    ] {
        let dir = TmpPath::dir("kv-persist-boundaries", "slots");
        let kv = KvCacheConfig {
            quant,
            tq4_protect_boundaries: false,
            ..Default::default()
        };
        let persist = PersistConfig {
            slot_save_path: Some(dir.to_path_buf()),
            ..Default::default()
        };
        run_router(vec![entry("alpha", kv, persist)], |addr| {
            assert_eq!(complete(addr, "t1 t2 t3 t4 t5 t6").cached, 0);
            let good = saved(addr, &dir, "good.bin", 6);
            assert_eq!(&good[8..12], &u32::to_le_bytes(version), "{quant:?}");
            let wire = layout(&good);
            assert_eq!(&good[wire.kind], b"slot");

            assert_eq!(complete(addr, "t7 t8 t9 t10").cached, 0);
            let live = saved(addr, &dir, "live.bin", 4);
            let rejects = |bytes: &[u8], status, reason: &str| {
                fs::write(dir.join("invalid.bin"), bytes).unwrap();
                let (actual, json) = slot(addr, "restore", "invalid.bin");
                assert_eq!(actual, status, "{quant:?} {reason}: {json:?}");
                let msg = json
                    .get("error")
                    .unwrap()
                    .get("message")
                    .unwrap()
                    .as_str()
                    .unwrap();
                assert!(
                    msg.contains(reason),
                    "{quant:?}: expected {reason:?} but got {msg:?}"
                );
                assert!(
                    saved(addr, &dir, "after.bin", 4) == live,
                    "{quant:?}: slot changed after {reason}"
                );
            };

            // Keep the original fingerprint so this exercises the version guard after identity.
            let wrong_version = 3 - version;
            let mut bad = good.clone();
            change_version(&mut bad, wrong_version);
            rejects(
                &bad,
                400,
                &format!(
                    "version {wrong_version} does not match cache mode (expected version {version})"
                ),
            );

            bad.clone_from(&good);
            change_version(&mut bad, 3);
            rejects(&bad, 400, "this build reads versions 1..=2");
            rejects(&good[..11], 500, "truncated file");
            bad.clone_from(&good);
            bad[0] = b'X';
            rejects(&bad, 400, "bad magic");

            bad.clone_from(&good);
            set_u64(&mut bad, wire.layers, 3);
            rejects(&bad, 400, "KV state has 3 layers, this model's cache has 2");

            // The first layer tag is followed by the first K array header. Its first
            // three fields are presence, dtype, and rank before the u64 dimensions.
            let k_array = wire.first_tag + 1;
            let dims = k_array + 3;
            assert_eq!(good[k_array], 1);
            assert_eq!(good[k_array + 2], 4);
            bad.clone_from(&good);
            set_u64(&mut bad, dims, u64::MAX);
            rejects(&bad, 400, "KV state: shape overflow");

            if version == 2 {
                // U32 K values (split TQ4 or Q8 words) and F32 have the same wire size.
                // A valid-size F32 array must still fail the quantized plane dtype check.
                assert_eq!(good[k_array + 1], 3);
                bad.clone_from(&good);
                bad[k_array + 1] = 0;
                rejects(&bad, 400, "tq4 layer 0 plane mismatch");

                // Move packed width into the head dimension without changing byte count.
                let mut word_dim = dims + 24;
                let words = read_u64(&good, &mut word_dim);
                assert!(words > 1);
                bad.clone_from(&good);
                set_u64(&mut bad, dims + 8, u64::try_from(words).unwrap());
                set_u64(&mut bad, dims + 24, 1);
                rejects(&bad, 400, "tq4 layer 0 plane mismatch");
            }

            bad.clone_from(&good);
            flip_checksum(&mut bad);
            rejects(&bad, 400, "checksum mismatch");
            rejects(&good[..good.len() - 1], 500, "truncated file");
            bad.clone_from(&good);
            bad.push(0);
            rejects(&bad, 400, "trailing bytes past checksum");

            let (status, reply) = slot(addr, "restore", "good.bin");
            assert_eq!(status, 200, "{quant:?} {reply:?}");
            assert_eq!(reply.get("n_restored").and_then(Json::as_u64), Some(6));
            assert!(
                saved(addr, &dir, "restored.bin", 6) == good,
                "{quant:?} roundtrip changed stored bits"
            );
        });
    }
}

fn disk_paths(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rmxkv"))
        .collect()
}

fn trunk_router_models(disk: Option<&Path>) -> Vec<PreloadedModel> {
    let kv = KvCacheConfig {
        store_dtype: Some(Dtype::F16),
        ..Default::default()
    };
    vec![
        entry(
            "alpha",
            kv,
            PersistConfig {
                cache_disk: disk.map(Path::to_path_buf),
                cache_disk_min_tokens: 128,
                ..Default::default()
            },
        ),
        entry("beta", kv, PersistConfig::default()),
    ]
}

fn owned_trunk_bytes(addr: SocketAddr, model: &str) -> u64 {
    let (status, metrics) = http(addr, "GET", "/metrics", "");
    assert_eq!(status, 200, "{metrics}");
    let label = format!("rustymetal:model_radix_trunk_resident_bytes{{model=\"{model}\"}} ");
    metrics
        .lines()
        .find_map(|line| line.strip_prefix(&label))
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn router_attributes_fresh_and_reloaded_trunks_and_discards_corrupt_disk_entries() {
    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    const SHARED_ROWS: usize = 128;
    let dir = TmpPath::dir("kv-persist-boundaries", "disk");
    // Prefix publication keeps the final prompt token out of the reusable KV.
    let prefix = "t2 ".repeat(SHARED_ROWS + 1);
    let extension = format!("{prefix}t3");
    let seed = prefix.trim_end();
    let warm_reference = run_router(trunk_router_models(None), |addr| {
        let below = "t1 ".repeat(SHARED_ROWS);
        assert_eq!(complete(addr, below.trim_end()).cached, 0);
        assert_eq!(complete(addr, "t4 t4").cached, 0);
        assert_eq!(
            complete(addr, &format!("{below}t3")).cached,
            (SHARED_ROWS - 1) as u64
        );
        assert_eq!(
            owned_trunk_bytes(addr, "alpha"),
            0,
            "127 rows reuse without a trunk"
        );

        // The disjoint prefix takes reset_fresh on a populated slot before publishing
        // the 128-row prefix. With no disk configured, the next hit comes from RAM.
        assert_eq!(complete(addr, seed).cached, 0);
        assert_eq!(complete(addr, "t5 t5").cached, 0);
        let warm = complete(addr, &extension);
        assert_eq!(warm.cached, SHARED_ROWS as u64);
        let owner_bytes = owned_trunk_bytes(addr, "alpha");
        assert!(
            owner_bytes >= (LAYERS * 2 * SHARED_ROWS * HD * 2) as u64,
            "{owner_bytes}"
        );
        assert_eq!(owned_trunk_bytes(addr, "beta"), 0);
        warm
    });

    run_router(trunk_router_models(Some(&dir)), |addr| {
        assert_eq!(complete(addr, seed).cached, 0);
    });
    let disk = disk_paths(&dir);
    assert_eq!(disk.len(), 1, "{disk:?}");
    let good = fs::read(&disk[0]).unwrap();
    let wire = layout(&good);
    assert_eq!(&good[wire.kind], b"prompt");
    run_router(trunk_router_models(Some(&dir)), |addr| {
        assert_eq!(owned_trunk_bytes(addr, "alpha"), 0);
        let warm = complete(addr, &extension);
        assert_eq!(warm, warm_reference);
        let owner_bytes = owned_trunk_bytes(addr, "alpha");
        assert!(
            owner_bytes >= (LAYERS * 2 * SHARED_ROWS * HD * 2) as u64,
            "{owner_bytes}"
        );
        assert_eq!(owned_trunk_bytes(addr, "beta"), 0);
    });

    let corruptions: [fn(&mut [u8]); 2] = [|bytes| change_version(bytes, 2), flip_checksum];
    for corrupt in corruptions {
        let bad_dir = TmpPath::dir("kv-persist-boundaries", "disk-corrupt");
        let mut bad = good.clone();
        corrupt(&mut bad);
        let broken = bad_dir.join("broken.rmxkv");
        fs::write(&broken, &bad).unwrap();

        let truncated = bad_dir.join("short.rmxkv");
        fs::write(&truncated, &good[..11]).unwrap();

        let mut foreign = good.clone();
        // The header is structurally valid but incompatible with this model identity.
        let last = wire.fingerprint.end - 1;
        foreign[last] = if foreign[last] == b'x' { b'y' } else { b'x' };
        let other = bad_dir.join("foreign.rmxkv");
        fs::write(&other, &foreign).unwrap();

        run_router(trunk_router_models(Some(&bad_dir)), |addr| {
            let fallback = complete(addr, &extension);
            assert_eq!(fallback.cached, 0);
            assert_eq!(
                fallback.text, warm_reference.text,
                "corrupt entry changed the completion"
            );
            assert!(
                !broken.exists(),
                "an indexed entry that failed decode should be discarded"
            );
            assert_eq!(fs::read(&truncated).unwrap(), &good[..11]);
            assert_eq!(fs::read(&other).unwrap(), foreign);
        });
    }
}

#[test]
fn disk_reload_accepts_v2_for_both_turboquant_modes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for quant in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let dir = TmpPath::dir("kv-persist-boundaries", "disk-v2");
        let model = || {
            entry(
                "alpha",
                KvCacheConfig {
                    quant: Some(quant),
                    tq4_protect_boundaries: false,
                    ..Default::default()
                },
                PersistConfig {
                    cache_disk: Some(dir.to_path_buf()),
                    cache_disk_min_tokens: 4,
                    ..Default::default()
                },
            )
        };
        let prompt = format!("{}t3", "t2 ".repeat(16));
        let cold = run_router(vec![model()], |addr| complete(addr, &prompt));
        assert_eq!(cold.cached, 0, "{quant:?}");
        let disk = disk_paths(&dir);
        assert_eq!(disk.len(), 1, "{quant:?}: {disk:?}");
        let file = fs::read(&disk[0]).unwrap();
        assert_eq!(&file[8..12], &2u32.to_le_bytes(), "{quant:?}");
        let warm = run_router(vec![model()], |addr| complete(addr, &prompt));
        assert_eq!(warm.cached, 16, "{quant:?}");
        assert_eq!(warm.text, cold.text, "{quant:?}");
    }
}
