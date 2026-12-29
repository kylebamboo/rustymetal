//! Physical SWA ring boundaries, transactional rewind, and persisted-state validation.

use super::persist_and_trunk_boundaries::{
    complete, field, read_u64, run_router, saved, slot, tokenizer,
};
use crate::swa_ring_fixture::write_gemma4_ring_fixture_window;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::Gguf;
use rustymetal::json::Json;
use rustymetal::kvcache::rewind::{
    RestoreRejectReason, TurnRewindRing, capture_turn_checkpoint, compute_arch_fingerprint,
    kv_quant_tag, restore_checkpoint_into_cache,
};
use rustymetal::kvcache::{KvCache, KvCacheConfig, swa_ring_rows};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{ModelEntryConfig, PersistConfig, PreloadedModel, ServeConfig};
use rustymetal::{Array, Device, Dtype, Error, ExecMode};
use std::fs;
use std::path::Path;
use std::sync::Arc;

const WINDOW: usize = 4;
const RING_CFG: KvCacheConfig = KvCacheConfig {
    prefill_chunk: Some(32),
    store_dtype: Some(Dtype::BF16),
    window: None,
    sinks: 0,
    quant: None,
    tq4_protect_boundaries: true,
    dyadic_sparse: None,
};

fn model(path: &Path, dev: Device) -> LlamaModel {
    let mut m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    m
}

fn fixture() -> TmpPath {
    let path = TmpPath::new("gemma4-ring-boundaries", "model.gguf");
    write_gemma4_ring_fixture_window(&path, false, WINDOW as u32);
    path
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + i / 33) % 29) as u32).collect()
}

fn flat_cfg() -> KvCacheConfig {
    KvCacheConfig {
        prefill_chunk: Some(4096),
        ..RING_CFG
    }
}

fn step(model: &LlamaModel, cache: &mut KvCache, tokens: &[u32]) -> Vec<u32> {
    model
        .forward(tokens, cache, true)
        .unwrap()
        .to_bits()
        .unwrap()
}

fn prefill(model: &LlamaModel, tokens: &[u32], cfg: KvCacheConfig) -> KvCache {
    let mut cache = model.new_cache_with(cfg).unwrap();
    step(model, &mut cache, tokens);
    cache
}

fn planes(cache: &KvCache) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..cache.num_layers())
        .map(|layer| {
            let (k, v) = cache.stores(layer).unwrap();
            (k.to_bits().unwrap(), v.to_bits().unwrap())
        })
        .collect()
}

fn chronological_retained(store: &Array, len: usize, ring: usize) -> Array {
    if len <= ring {
        store.try_slice(2, 0, len).unwrap()
    } else {
        let seam = len % ring;
        let hi = store.try_slice(2, seam, ring).unwrap();
        if seam == 0 {
            hi
        } else {
            let lo = store.try_slice(2, 0, seam).unwrap();
            Array::try_concatenate(&[&hi, &lo], 2).unwrap()
        }
    }
}

#[test]
fn swa_ring_keeps_exact_rows_at_window_and_physical_wrap_edges() {
    let _telemetry = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _serial = crate::serial();
    let path = fixture();
    let model = model(&path, Device::Gpu);
    let ring = swa_ring_rows(WINDOW, RING_CFG.prefill_chunk);
    assert_eq!(ring, 1088);
    let mut wrapped = model.new_cache_with(RING_CFG).unwrap();
    let mut flat = model.new_cache_with(flat_cfg()).unwrap();
    let tokens = tokens(2 * ring + 7);
    for len in [
        WINDOW - 1,
        WINDOW,
        WINDOW + 1,
        ring - 1,
        ring,
        ring + 1,
        2 * ring,
        tokens.len(),
    ] {
        let base = wrapped.len();
        let actual = step(&model, &mut wrapped, &tokens[base..len]);
        let expected = step(&model, &mut flat, &tokens[base..len]);
        assert_eq!(actual, expected, "decode parity at len={len}");
        assert_eq!((wrapped.len(), flat.len()), (len, len));
        for layer in [0, 2] {
            let (k, v) = wrapped.stores(layer).unwrap();
            let (fk, fv) = flat.stores(layer).unwrap();
            assert!(
                (len.min(ring)..=ring).contains(&k.shape()[2]),
                "len={len}, layer={layer}"
            );
            if len > ring {
                assert_eq!(k.shape()[2], ring);
                assert!(fk.shape()[2] >= len);
            }
            for (actual, expected) in [(k, fk), (v, fv)] {
                assert_eq!(
                    chronological_retained(actual, len, ring).to_bits().unwrap(),
                    expected
                        .try_slice(2, len.saturating_sub(ring), len)
                        .unwrap()
                        .to_bits()
                        .unwrap(),
                    "physical row order at len={len}, layer={layer}"
                );
            }
        }
        for layer in [1, 3] {
            assert!(wrapped.stores(layer).unwrap().0.shape()[2] >= len);
        }
    }
}

#[test]
fn wrapped_prefix_forks_keep_private_tails_and_rewind_to_exact_retention_floor() {
    let _telemetry = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _serial = crate::serial();
    let path = fixture();
    let model = model(&path, Device::Gpu);
    let ring = swa_ring_rows(WINDOW, RING_CFG.prefill_chunk);
    let len = ring + 13;
    let prompt = tokens(len);
    let mut source = model.new_cache_with(RING_CFG).unwrap();
    source.reserve(len + 93);
    step(&model, &mut source, &prompt);
    assert!(source.stores(1).unwrap().0.shape()[2] > len);
    let baseline = planes(&source);
    let floor = (len - ring) + WINDOW - 1;
    for result in [
        source.truncate_stateless(floor - 1),
        source
            .export_shared_stateless_at_for_test(floor - 1)
            .map(|_| ()),
    ] {
        assert!(
            matches!(result, Err(Error::Unsupported(msg)) if msg.contains("precedes retained SWA ring history"))
        );
    }
    assert_eq!(source.len(), len);
    assert_eq!(planes(&source), baseline);

    let early = source.export_shared_stateless_at_for_test(floor).unwrap();
    let mut fork_early = model.new_cache_with(RING_CFG).unwrap();
    fork_early.import_shared_prefix_for_test(&early).unwrap();
    assert_eq!(fork_early.len(), floor);
    let mut early_control = prefill(&model, &prompt[..floor], flat_cfg());
    assert_eq!(
        step(&model, &mut fork_early, &[7, 9]),
        step(&model, &mut early_control, &[7, 9])
    );

    let at_end = source.export_shared_prefix_for_test().unwrap();
    let mut wrong_geometry = model.new_cache_with(flat_cfg()).unwrap();
    assert!(
        matches!(wrong_geometry.import_shared_prefix_for_test(&at_end),
        Err(Error::InvalidArgument(msg)) if msg.contains("KvSharedPrefix layer count mismatch"))
    );
    assert!(wrong_geometry.is_empty());
    let mut fork = model.new_cache_with(RING_CFG).unwrap();
    fork.import_shared_prefix_for_test(&at_end).unwrap();
    assert_eq!(
        fork.shared_trunk_len(),
        0,
        "wrapped stores use Copy-on-Write array sharing"
    );
    for layer in [0, 2] {
        let (k, v) = fork.stores(layer).unwrap();
        assert_eq!((k.shape()[2], v.shape()[2]), (ring, ring), "layer={layer}");
        assert_eq!(
            &(k.to_bits().unwrap(), v.to_bits().unwrap()),
            &baseline[layer],
            "physical ring contents at layer={layer}"
        );
    }
    for layer in [1, 3] {
        let (k, v) = fork.stores(layer).unwrap();
        let (source_k, source_v) = source.stores(layer).unwrap();
        for (plane, actual, expected) in [("K", k, source_k), ("V", v, source_v)] {
            assert_eq!(actual.shape()[2], len, "layer={layer}, plane={plane}");
            assert_eq!(
                actual.to_bits().unwrap(),
                expected.try_slice(2, 0, len).unwrap().to_bits().unwrap(),
                "dense prefix contents at layer={layer}, plane={plane}"
            );
        }
    }
    fork.shrink_to_fit().unwrap();
    assert_eq!(fork.stores(0).unwrap().0.shape()[2], ring);
    assert_eq!(fork.stores(1).unwrap().0.shape()[2], len);
    fork.truncate_stateless(len - 2).unwrap();
    let mut control = prefill(&model, &prompt[..len - 2], flat_cfg());
    let fork_logits = step(&model, &mut fork, &[12, 11, 10]);
    assert_eq!(fork_logits, step(&model, &mut control, &[12, 11, 10]));
    assert_eq!(planes(&source), baseline);
    assert_eq!(source.len(), len);
    assert_eq!(source.stores(0).unwrap().0.shape()[2], ring);
}

#[test]
fn turn_checkpoint_restores_evicted_rows_and_rejects_partial_ring_blob_atomically() {
    let _telemetry = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _serial = crate::serial();
    let path = fixture();
    let model = model(&path, Device::Gpu);
    let ring = swa_ring_rows(WINDOW, RING_CFG.prefill_chunk);
    let n = ring + 9;
    let prompt = tokens(2 * ring + 7);
    let fingerprint = compute_arch_fingerprint(&model, &RING_CFG);
    let tag = kv_quant_tag(&RING_CFG);
    let mut source = prefill(&model, &prompt[..n], RING_CFG);
    let cp = capture_turn_checkpoint(&source, &prompt[..n], None, fingerprint, tag).unwrap();
    for layer in [0, 2] {
        let pair = cp.linear[layer].as_ref().unwrap();
        assert_eq!(pair.conv.shape[2], WINDOW);
        assert_eq!(pair.s.shape, pair.conv.shape);
    }
    assert!(cp.linear[1].is_none() && cp.linear[3].is_none());
    let cp = Arc::new(cp);
    let mut history = TurnRewindRing::new(1, cp.host_bytes);
    history.insert(Arc::clone(&cp), true);
    assert_eq!(history.anchor_tokens(), n);
    assert_eq!(history.live_host_bytes(), cp.host_bytes);
    step(&model, &mut source, &prompt[n..]);
    assert!(
        matches!(source.truncate_stateless(n), Err(Error::Unsupported(msg))
        if msg.contains("precedes retained SWA ring history"))
    );
    assert!(
        history
            .best_rewind_match(&prompt, &prompt, n - 1, source.len())
            .is_none()
    );
    let pinned = history
        .best_rewind_match(&prompt, &prompt, n, source.len())
        .unwrap();
    assert!(Arc::ptr_eq(&pinned, &cp));

    let before = planes(&source);
    let mut malformed = (*cp).clone();
    let bytes = &mut malformed.linear[2].as_mut().unwrap().s.bytes;
    *bytes = bytes[..bytes.len() - 1].into();
    let result =
        restore_checkpoint_into_cache(&mut source, &malformed, fingerprint, tag, Device::Gpu);
    assert!(matches!(
        result,
        Err(RestoreRejectReason::PartialLayerOrShapeMismatch)
    ));
    assert_eq!(source.len(), prompt.len());
    assert_eq!(planes(&source), before);

    assert!(
        restore_checkpoint_into_cache(&mut source, &pinned, fingerprint, tag, Device::Gpu)
            .unwrap()
            .is_none()
    );
    assert_eq!(source.len(), n);
    let mut control = prefill(&model, &prompt[..n], flat_cfg());
    assert_eq!(
        step(&model, &mut source, &[7, 21, 3]),
        step(&model, &mut control, &[7, 21, 3])
    );
    assert_eq!(source.stores(0).unwrap().0.shape()[2], ring);
}

#[test]
fn wrapped_ring_roundtrip_retains_rewind_highwater_and_rejects_bad_slot_files() {
    let _telemetry = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _serial = crate::serial();
    let path = fixture();
    let model = model(&path, Device::Cpu);
    let ring = swa_ring_rows(WINDOW, RING_CFG.prefill_chunk);
    let prompt = tokens(ring + 12);
    let mut original = prefill(&model, &prompt, RING_CFG);
    let kept = prompt.len() - 3;
    original.truncate_stateless(kept).unwrap();
    let mut decoded = original
        .persist_roundtrip_for_test(&model, Device::Cpu)
        .unwrap();
    assert_eq!(
        (decoded.len(), decoded.stores(0).unwrap().0.shape()[2]),
        (kept, ring)
    );
    assert_eq!(planes(&decoded)[0], planes(&original)[0]);
    let floor = (prompt.len() - ring) + WINDOW - 1;
    for cache in [&mut original, &mut decoded] {
        assert!(
            matches!(cache.truncate_stateless(floor - 1), Err(Error::Unsupported(msg))
            if msg.contains("precedes retained SWA ring history"))
        );
    }
    assert_eq!(
        step(&model, &mut decoded, &[5, 7, 11]),
        step(&model, &mut original, &[5, 7, 11])
    );

    let root = TmpPath::dir("gemma4-ring-state", "slots");
    let cfg = ServeConfig {
        slots: 1,
        ctx_size: ring + 128,
        prefill_chunk: 32,
        kv_config: RING_CFG,
        persist: PersistConfig {
            slot_save_path: Some(root.to_path_buf()),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut cfg = ModelEntryConfig::from_serve("alpha", None, cfg);
    cfg.device = Device::Cpu;
    cfg.exec_mode = ExecMode::Exact;
    run_router(
        vec![PreloadedModel {
            cfg,
            model,
            draft: None,
            tok: tokenizer(),
        }],
        |addr| {
            let prompt = prompt
                .iter()
                .map(|id| format!("t{id}"))
                .collect::<Vec<_>>()
                .join(" ");
            complete(addr, &prompt);
            let expected = (ring + 12) as u64;
            let good = saved(addr, &root, "good.bin", expected);
            assert_eq!(&good[..8], b"RMXKVST\0");
            assert_eq!(&good[8..12], &1u32.to_le_bytes());
            let mut offset = 12;
            let _kind = field(&good, &mut offset);
            let _fingerprint = field(&good, &mut offset);
            let saved_tokens = read_u64(&good, &mut offset);
            assert_eq!(saved_tokens as u64, expected);
            offset += 4 * saved_tokens;
            assert_eq!(read_u64(&good, &mut offset), 1);
            assert_eq!(&good[field(&good, &mut offset)], b"kv");
            assert_eq!(read_u64(&good, &mut offset), saved_tokens);
            assert_eq!(read_u64(&good, &mut offset), 4);
            assert_eq!(good[offset], 2);
            let tag_pos = offset;
            offset += 1;
            let ring_pos = offset;
            assert_eq!(read_u64(&good, &mut offset), ring);
            let cursor_pos = offset;
            assert_eq!(read_u64(&good, &mut offset), saved_tokens);

            complete(addr, "t1 t2 t3");
            let live = saved(addr, &root, "live.bin", 3);
            let mut missing = good.clone();
            missing[tag_pos] = 0;
            let mut wrong_ring = good.clone();
            wrong_ring[ring_pos..ring_pos + 8].copy_from_slice(&(ring as u64 + 1).to_le_bytes());
            let mut cursor_back = good.clone();
            cursor_back[cursor_pos..cursor_pos + 8].copy_from_slice(&(expected - 1).to_le_bytes());
            let mut cursor_ahead = good.clone();
            cursor_ahead[cursor_pos..cursor_pos + 8]
                .copy_from_slice(&(expected + ring as u64).to_le_bytes());
            let mut checksum = good.clone();
            *checksum.last_mut().unwrap() ^= 1;
            for (bad, code, diagnostic) in [
                (&missing[..], 400, "missing SWA ring plane"),
                (
                    &wrong_ring[..],
                    400,
                    "incompatible SWA ring geometry or cursor",
                ),
                (
                    &cursor_back[..],
                    400,
                    "incompatible SWA ring geometry or cursor",
                ),
                (
                    &cursor_ahead[..],
                    400,
                    "incompatible SWA ring geometry or cursor",
                ),
                (&checksum[..], 400, "checksum mismatch"),
                (&good[..good.len() - 1], 500, "truncated file"),
            ] {
                fs::write(root.join("bad.bin"), bad).unwrap();
                let (status, json) = slot(addr, "restore", "bad.bin");
                assert_eq!(status, code, "{json:?}");
                assert!(
                    json.get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(Json::as_str)
                        .is_some_and(|msg| msg.contains(diagnostic)),
                    "expected {diagnostic:?}: {json:?}"
                );
                assert_eq!(saved(addr, &root, "after.bin", 3), live);
            }
            let (status, reply) = slot(addr, "restore", "good.bin");
            assert_eq!(status, 200, "{reply:?}");
            assert_eq!(saved(addr, &root, "roundtrip.bin", expected), good);
        },
    );
}
