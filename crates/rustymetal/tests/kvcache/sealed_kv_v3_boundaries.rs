//! Sealed Block-H64 v3 restore across donor geometry, ring wrap, and the live tail.

use super::persist_and_trunk_boundaries::{
    complete, field, layout, read_u64, run_router, saved, sealed_arrays, skip_wire_array, slot,
    tokenizer, wire_version,
};
use crate::swa_ring_fixture::write_gemma4_ring_fixture_window;
use crate::tmp_path::TmpPath;
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
use rustymetal::gguf::Gguf;
use rustymetal::json::Json;
use rustymetal::kvcache::rewind::{
    capture_turn_checkpoint, compute_arch_fingerprint, kv_quant_tag, restore_checkpoint_into_cache,
};
use rustymetal::kvcache::{KvCache, KvCacheConfig, KvQuant, swa_ring_rows};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{ModelEntryConfig, PersistConfig, PreloadedModel, ServeConfig};
use rustymetal::{Device, Dtype, Error, ExecMode};
use std::fs;
use std::path::Path;

const WINDOW: usize = 4;
const KV: KvCacheConfig = KvCacheConfig {
    quant: Some(KvQuant::TqK4V2),
    prefill_chunk: Some(64),
    store_dtype: Some(Dtype::BF16),
    window: None,
    sinks: 0,
    tq4_protect_boundaries: true,
    dyadic_sparse: None,
};

fn gemma(path: &Path) -> LlamaModel {
    write_gemma4_ring_fixture_window(path, true, WINDOW as u32);
    let mut model = Gguf::open(path, Device::Cpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    model
}

fn prompt(n: usize) -> String {
    (0..n)
        .map(|i| format!("t{}", 2 + i % 23))
        .collect::<Vec<_>>()
        .join(" ")
}

fn put_u64(bytes: &mut [u8], at: usize, n: u64) {
    bytes[at..at + 8].copy_from_slice(&n.to_le_bytes());
}

#[test]
fn slot_v3_rejects_corrupt_donor_planes_and_reloads_a_partial_tail() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("sealed-v3", "slots");
    let gguf = TmpPath::new("sealed-v3", "model.gguf");
    let cfg = ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 64,
        kv_config: KV,
        persist: PersistConfig {
            slot_save_path: Some(dir.to_path_buf()),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut cfg = ModelEntryConfig::from_serve("alpha", None, cfg);
    cfg.device = Device::Cpu;
    cfg.exec_mode = ExecMode::Exact;
    let model = || PreloadedModel {
        cfg: cfg.clone(),
        model: gemma(&gguf),
        draft: None,
        tok: tokenizer(),
    };
    let prefix_len = SINK_ROWS + SEAL_ROWS + 3;
    let good = run_router(vec![model()], |addr| {
        complete(addr, &prompt(prefix_len));
        saved(addr, &dir, "good.bin", prefix_len as u64)
    });

    // Start with an empty radix on the receiving server so its reuse comes from slot restore.
    run_router(vec![model()], |addr| {
        assert_eq!(wire_version(&good), 3);
        let first = layout(&good).first_tag;
        assert_eq!(good[first], 2, "first donor is a lossless SWA ring");
        let swa_k = first + 1 + 2 * 8;
        let mut global = swa_k;
        skip_wire_array(&good, &mut global);
        skip_wire_array(&good, &mut global);
        let arrays = sealed_arrays(&good, global);
        let mut lengths = global + 1;
        assert_eq!(read_u64(&good, &mut lengths), SEAL_ROWS);
        assert_eq!(read_u64(&good, &mut lengths), 3);
        assert_eq!(&good[lengths..lengths + 2], &[4, 2]);
        let mut header = 12;
        field(&good, &mut header);
        let fingerprint = field(&good, &mut header);

        complete(addr, "t28 t29 t30");
        let live = saved(addr, &dir, "live.bin", 3);
        let rejects = |bytes: &[u8], expected, reason: &str| {
            fs::write(dir.join("bad.bin"), bytes).unwrap();
            let (status, reply) = slot(addr, "restore", "bad.bin");
            let message = reply
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Json::as_str);
            assert_eq!(status, expected, "{reason}: {reply:?}");
            assert!(
                message.is_some_and(|m| m.contains(reason)),
                "{reason}: {reply:?}"
            );
            assert!(
                saved(addr, &dir, "after.bin", 3) == live,
                "{reason} replaced live state"
            );
        };

        // A header cut, a truncated plane header, and a cut within packed V bytes.
        let packed_v_payload = arrays[6] + 3 + 4 * 8 + 9 + 8;
        for cut in [fingerprint.end - 1, global + 5, packed_v_payload + 1] {
            rejects(&good[..cut], 500, "truncated file");
        }
        for (at, value, reason) in [
            (
                first - 8,
                3,
                "KV state has 3 layers, this model's cache has 2",
            ),
            (global + 1, 32, "invalid sealed profile or plane geometry"),
            (global + 9, 4, "invalid sealed profile or plane geometry"),
            (
                arrays[4] + 3 + 4 * 8 + 1,
                2,
                "invalid K/V trim axis=2 kept=2 for len=3",
            ),
        ] {
            let mut bad = good.clone();
            put_u64(&mut bad, at, value);
            rejects(&bad, 400, reason);
        }

        // Preserve the SWA donor payload size while changing its head geometry.
        let mut bad = good.clone();
        put_u64(&mut bad, swa_k + 3 + 8, 1);
        put_u64(&mut bad, swa_k + 3 + 3 * 8, 128);
        rejects(&bad, 400, "plane geometry disagrees with model at layer 0");

        // F16 and BF16 have equal wire sizes. Internally consistent F16 sealed planes
        // must still be refused when the cache and donor require BF16.
        let mut bad = good.clone();
        for i in [0, 4, 5, 9] {
            assert_eq!(bad[arrays[i] + 1], 2);
            bad[arrays[i] + 1] = 1;
        }
        rejects(&bad, 400, "plane geometry disagrees with model at layer 1");

        let mut bad = good.clone();
        let fp = std::str::from_utf8(&good[fingerprint.clone()]).unwrap();
        let donor = fp.find(";kv_shared=2;").unwrap() + ";kv_shared=".len();
        bad[fingerprint.start + donor] = b'1';
        rejects(&bad, 400, "kv_shared: file \"1\" vs server \"2\"");

        let (status, reply) = slot(addr, "restore", "good.bin");
        assert_eq!(status, 200, "{reply:?}");
        assert_eq!(
            reply.get("n_restored").and_then(Json::as_u64),
            Some(prefix_len as u64)
        );
        assert!(saved(addr, &dir, "reloaded.bin", prefix_len as u64) == good);
        let extended_len = SINK_ROWS + 2 * SEAL_ROWS + 1;
        let extension = complete(addr, &prompt(extended_len));
        assert_eq!(extension.cached, prefix_len as u64);
        let extended = saved(addr, &dir, "extended.bin", extended_len as u64);
        let mut global = layout(&extended).first_tag + 1 + 2 * 8;
        skip_wire_array(&extended, &mut global);
        skip_wire_array(&extended, &mut global);
        assert_eq!(extended[global], 3);
        let mut lengths = global + 1;
        assert_eq!(read_u64(&extended, &mut lengths), 2 * SEAL_ROWS);
        assert_eq!(read_u64(&extended, &mut lengths), 1);
    });
}

fn step(model: &LlamaModel, cache: &mut KvCache, tokens: &[u32]) -> Vec<u32> {
    model
        .forward(tokens, cache, true)
        .unwrap()
        .to_bits()
        .unwrap()
}

#[test]
fn sealed_v3_restored_partial_prefix_scrubs_swa_and_replays_bit_exactly() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("sealed-v3-ring", "model.gguf");
    let model = gemma(&path);
    let ring = swa_ring_rows(WINDOW, KV.prefill_chunk);
    let keep = ring + 2;
    let tokens: Vec<_> = (0..keep)
        .map(|i| (2 + (i * 7 + i / 33) % 23) as u32)
        .collect();
    let mut clean = model.new_cache_with(KV).unwrap();
    step(&model, &mut clean, &tokens);

    let source = clean.export_shared_prefix_for_test().unwrap();
    let mut live = model.new_cache_with(KV).unwrap();
    live.import_shared_prefix_for_test(&source).unwrap();
    live.forward_speculative(&model, &[27; 8])
        .unwrap()
        .eval()
        .unwrap();
    live.truncate_speculative(keep + 2).unwrap();
    let prefix = live.export_shared_stateless_at_for_test(keep).unwrap();
    let mut partial = model.new_cache_with(KV).unwrap();
    partial.import_shared_prefix_for_test(&prefix).unwrap();
    let mut restored = partial
        .persist_roundtrip_for_test(&model, Device::Cpu)
        .unwrap();
    assert_eq!(restored.len(), keep);

    let (lk, lv) = live.stores(0).unwrap();
    let (rk, rv) = restored.stores(0).unwrap();
    for (before, after) in [(lk, rk), (lv, rv)] {
        let rejected = |a: &rustymetal::Array| a.slice(2, 2, 10).to_bits().unwrap();
        assert!(
            rejected(before).iter().any(|&b| b != 0),
            "fixture wrote the rejected span"
        );
        assert_eq!(
            rejected(after),
            vec![0; 2 * 8 * 64],
            "both SWA heads must be scrubbed"
        );
    }

    let fp = compute_arch_fingerprint(&model, &KV);
    let tag = kv_quant_tag(&KV);
    let checkpoint = capture_turn_checkpoint(&restored, &tokens, None, fp, tag).unwrap();
    let sealed_floor = SINK_ROWS + (keep - SINK_ROWS) / SEAL_ROWS * SEAL_ROWS;
    assert!(matches!(restored.truncate_stateless(sealed_floor - 1),
        Err(Error::Unsupported(msg)) if msg.contains("precedes the sealed KV tail")));
    assert_eq!(restored.len(), keep);
    step(&model, &mut restored, &[25, 26, 27]);
    restored.truncate_stateless(keep + 1).unwrap();
    restore_checkpoint_into_cache(&mut restored, &checkpoint, fp, tag, Device::Cpu).unwrap();
    assert_eq!(restored.len(), keep);

    // Compare exact logits with a clean forward both while the dense tail contributes
    // and when those same rows participate in the next block's mean and packed codes.
    let next_seal = sealed_floor + SEAL_ROWS;
    for pos in keep..=next_seal {
        let input = [2 + (pos % 23) as u32];
        assert_eq!(
            step(&model, &mut restored, &input),
            step(&model, &mut clean, &input),
            "continuation differs at logical position {pos}"
        );
    }
}

#[test]
fn architecture_refusal_precedes_sealed_generic_validation() {
    let path = TmpPath::new("sealed-v3-refusal", "model.gguf");
    let mut model = gemma(&path);
    model.gemma4.as_mut().unwrap().config.head_dim_global = 96;
    // The invalid head width, store dtype, and user window all compete with the
    // architecture-specific restriction. The model's refusal should win.
    let cfg = KvCacheConfig {
        window: Some(0),
        store_dtype: Some(Dtype::F32),
        ..KV
    };
    let err = model
        .new_cache_with(cfg)
        .err()
        .expect("Gemma 4 must refuse the override");
    assert!(
        matches!(err, Error::Unsupported(ref msg)
        if msg.starts_with("Gemma 4 heterogeneous SWA / global-512 attention does not support")),
        "{err:?}"
    );
}
