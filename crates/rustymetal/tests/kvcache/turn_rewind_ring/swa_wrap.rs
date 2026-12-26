use super::*;
use reference::check::{assert_max_diff_le, max_finite_f32};
use rustymetal::kvcache::{KvCache, swa_ring_rows};
use rustymetal::vision::{ImageEmbedding, media::MediaStore};
use rustymetal::Array;
use std::sync::Arc;

const CFG: KvCacheConfig = KvCacheConfig {
    prefill_chunk: Some(256),
    store_dtype: Some(Dtype::BF16),
    window: None,
    sinks: 0,
    quant: None,
    tq4_protect_boundaries: true,
    dyadic_sparse: None,
};

fn prefill(model: &LlamaModel, tokens: &[u32], cfg: KvCacheConfig) -> KvCache {
    let mut cache = model.new_cache_with(cfg).unwrap();
    for chunk in tokens.chunks(256) {
        model.forward(chunk, &mut cache, true).unwrap().eval().unwrap();
    }
    cache
}

fn flat() -> KvCacheConfig {
    KvCacheConfig { prefill_chunk: Some(4096), ..CFG }
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 17 + i / 67) % 29) as u32).collect()
}

fn close(got: &Array, flat: &Array, mode: ExecMode, tolerance: f32) {
    if mode == ExecMode::Exact {
        assert_eq!(got.to_bits().unwrap(), flat.to_bits().unwrap());
    } else {
        let flat = flat.to_vec().unwrap();
        let peak = max_finite_f32(flat.iter().map(|v| v.abs()));
        assert_max_diff_le(&got.to_vec().unwrap(), &flat, tolerance * peak, "wrapped vs flat cache");
    }
}

#[test]
fn gemma4_swa_wrapped_donor_image_and_batched_parity() {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ring = swa_ring_rows(4, CFG.prefill_chunk);
    for with_shared in [false, true] {
        let p = TmpPath::new("rmx-swa-wrap", "gemma4.gguf");
        write_gemma4_ring_fixture(&p, with_shared);
        let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
        let prefix = tokens(2 * ring - 2);
        let store = MediaStore::new(5, 1 << 20);
        let rows = Array::from_slice(&rand_f32(&mut Rng::new(117), 6 * 32, 0.3, 0.0), &[6, 32], Device::Gpu).unwrap();
        let image = store.get_or_encode([85; 32], || Ok(ImageEmbedding { embeds: rows, nx: 6, ny: 1 })).unwrap();
        model.media = Some(Arc::new(store));
        for mode in [ExecMode::Exact, ExecMode::Fast] {
            model.exec_mode = mode;
            let mut wrapped = prefill(&model, &prefix, CFG);
            let mut linear = prefill(&model, &prefix, flat());
            let a = model.forward(&image.token_ids(), &mut wrapped, false).unwrap();
            let b = model.forward(&image.token_ids(), &mut linear, false).unwrap();
            close(&a, &b, mode, 0.03);
            assert!(wrapped.len() > 2 * ring);
            assert_eq!(wrapped.stores(0).unwrap().0.shape()[2], ring);
            assert!(wrapped.stores(1).unwrap().0.shape()[2] >= wrapped.len());
            if mode == ExecMode::Exact {
                assert!(matches!(wrapped.truncate_stateless(1), Err(Error::Unsupported(msg))
                    if msg == "prefix rewind target precedes retained SWA ring history"));
                wrapped.truncate_stateless(wrapped.len()).unwrap();
            }
            if !with_shared {
                let mut second = prefill(&model, &prefix[..prefix.len() - 3], CFG);
                let mut second_flat = prefill(&model, &prefix[..prefix.len() - 3], flat());
                wrapped.set_mtp_capture(true);
                second.set_mtp_capture(true);
                let a = model.forward_batch_tokens(&[&[5; 15], &[7; 5]], &mut [&mut wrapped, &mut second], false).unwrap();
                let b = model.forward_batch_tokens(&[&[5; 15], &[7; 5]], &mut [&mut linear, &mut second_flat], false).unwrap();
                if mode == ExecMode::Fast {
                    assert!(rustymetal::graph_stats(&[&a]).iter().any(|(name, _)| name == "FastFlashDecodeBatch"));
                }
                close(&a, &b, mode, 0.03);
                assert_eq!(wrapped.take_mtp_hidden().unwrap().shape(), &[15, 32]);
                assert_eq!(second.take_mtp_hidden().unwrap().shape(), &[5, 32]);
            }
        }
    }
}

#[test]
fn inkling2_swa_wrapped_relative_attention_and_speculative_turn_rewind() {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-swa-wrap", "inkling2.gguf");
    write_inkling2_ring_fixture(&p, 64, false);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    let ring = swa_ring_rows(4, CFG.prefill_chunk);
    let prefix = tokens(2 * ring - 1);
    for mode in [ExecMode::Exact, ExecMode::Fast] {
        model.exec_mode = mode;
        let mut wrap = prefill(&model, &prefix, CFG);
        let mut dense = prefill(&model, &prefix, flat());
        for t in [1, 8, 16] {
            let a = model.forward(&[7; 16][..t], &mut wrap, false).unwrap();
            let b = model.forward(&[7; 16][..t], &mut dense, false).unwrap();
            close(&a, &b, mode, 0.03);
        }
        assert_eq!(wrap.stores(0).unwrap().0.shape()[2], ring);
        assert!(wrap.stores(1).unwrap().0.shape()[2] >= wrap.len());
    }

    model.exec_mode = ExecMode::Exact;
    let mut cache = model.new_cache();
    for chunk in prefix.chunks(256) {
        model.forward(chunk, &mut cache, true).unwrap().eval().unwrap();
    }
    assert_eq!(cache.stores(0).unwrap().0.shape()[2], ring);
    let mut branch = prefill(&model, &prefix, CFG);
    let expected = model.forward(&[11], &mut branch, true).unwrap().to_bits().unwrap();
    for rejected in 1..=16 {
        cache.forward_speculative(&model, &[6; 16][..rejected]).unwrap().eval().unwrap();
        cache.truncate_speculative(prefix.len()).unwrap();
        let actual = cache.forward_speculative(&model, &[11]).unwrap().to_bits().unwrap();
        assert_eq!(actual, expected, "after rejecting {rejected} tokens");
        cache.truncate_speculative(prefix.len()).unwrap();
    }

    let fingerprint = compute_arch_fingerprint(&model, cache.config());
    let tag = kv_quant_tag(cache.config());
    let checkpoint = capture_turn_checkpoint(&cache, &prefix, None, fingerprint, tag).unwrap();
    let kv_bytes: usize = checkpoint.linear.iter().flatten().map(|p| p.conv.bytes.len() + p.s.bytes.len()).sum();
    assert_eq!(kv_bytes, 3 * 4 * 2 * 64 * 2 * 2);
    let mut ring_entries = rustymetal::kvcache::rewind::TurnRewindRing::new(1, checkpoint.host_bytes);
    ring_entries.insert(Arc::new(checkpoint), true);
    let checkpoint = ring_entries.pinned_anchor().unwrap();
    model.forward(&vec![3; ring + 7], &mut cache, true).unwrap().eval().unwrap();
    restore_checkpoint_into_cache(&mut cache, checkpoint, fingerprint, tag, Device::Gpu).unwrap();
    assert_eq!(model.forward(&[11], &mut cache, true).unwrap().to_bits().unwrap(), expected);
}

#[test]
fn normalized_mtp_hidden_is_captured_for_gemma4_and_inkling2() {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let g4 = TmpPath::new("rmx-mtp-hidden", "gemma4.gguf");
    let ink = TmpPath::new("rmx-mtp-hidden", "inkling2.gguf");
    write_gemma4_ring_fixture(&g4, true);
    write_inkling2_ring_fixture(&ink, 8, false);
    for path in [&*g4, &*ink] {
        let mut model = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Exact;
        let toks = tokens(9);
        let cfg = KvCacheConfig { prefill_chunk: Some(3), store_dtype: Some(Dtype::F32), ..CFG };
        let mut cache = model.new_cache_with(cfg).unwrap();
        cache.set_mtp_capture(true);
        model.forward(&toks, &mut cache, true).unwrap().eval().unwrap();
        let captured = cache.take_mtp_hidden().unwrap();
        let want = model.norm.forward(&model.hidden_states(&toks).unwrap()).unwrap();
        assert_eq!(captured.to_bits().unwrap(), want.to_bits().unwrap());
    }
}


#[test]
fn inkling2_loop_wraps_40_swa_slots_with_eight_global_slots() {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-swa-wrap", "inkling2-loop.gguf");
    write_inkling2_ring_fixture(&p, 8, true);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    let ring = swa_ring_rows(4, CFG.prefill_chunk);
    let prefix = tokens(2 * ring + 3);
    let mut wrapped = prefill(&model, &prefix, CFG);
    let mut linear = prefill(&model, &prefix, flat());
    assert_eq!(wrapped.num_layers(), 48);
    let rows: Vec<_> = (0..48).map(|i| wrapped.stores(i).unwrap().0.shape()[2]).collect();
    assert_eq!(rows.iter().filter(|&&r| r == ring).count(), 40);
    assert_eq!(rows.iter().filter(|&&r| r >= prefix.len()).count(), 8);
    let a = model.forward(&[3, 5], &mut wrapped, false).unwrap();
    let b = model.forward(&[3, 5], &mut linear, false).unwrap();
    close(&a, &b, ExecMode::Exact, 0.0);
}

#[test]
fn gemma4_whole_preencoded_images_over_ring_chunk_cap_keep_donor_parity() {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = super::super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = TmpPath::new("rmx-long-image-swa", "gemma4.gguf");
    write_gemma4_ring_fixture_window(&p, true, 1024);
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    let store = Arc::new(MediaStore::new(5, 1 << 20));
    model.media = Some(store.clone());
    for (prefix_len, n) in [(2181, 1200), (1536, 2050)] {
        let embeds = Array::from_slice(&rand_f32(&mut Rng::new(n as u64), n * 32, 0.3, 0.0), &[n, 32], Device::Gpu).unwrap();
        let image = store.get_or_encode([(n % 251) as u8; 32], || Ok(ImageEmbedding { embeds, nx: n, ny: 1 })).unwrap();
        let prefix = tokens(prefix_len);
        let mut wrapped = prefill(&model, &prefix, CFG);
        let mut flat = prefill(&model, &prefix, flat());
        let a = model.forward(&image.token_ids(), &mut wrapped, false).unwrap();
        let b = model.forward(&image.token_ids(), &mut flat, false).unwrap();
        close(&a, &b, ExecMode::Exact, 0.0);
        assert_eq!(wrapped.len(), prefix_len + n);
        assert_eq!(wrapped.stores(0).unwrap().0.shape()[2], 2048);
        let a = model.forward(&[11, 7], &mut wrapped, false).unwrap();
        let b = model.forward(&[11, 7], &mut flat, false).unwrap();
        close(&a, &b, ExecMode::Exact, 0.0);
    }
}
