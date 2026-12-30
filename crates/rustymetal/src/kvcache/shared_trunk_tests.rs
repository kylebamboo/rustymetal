use super::*;
use crate::alloc::{self, fault};
use crate::nn::{Config, LlamaModel, Weights};
use crate::serve::radix::RadixPrefixCache;
use crate::{Device, Dtype, ExecMode};
use reference::rng::Rng;
use std::collections::{HashMap, HashSet};

fn tiny_gqa_model(layers: usize, head_dim: usize, h: usize, hkv: usize, dtype: Dtype, dev: Device) -> LlamaModel {
    let (v, d, f) = (64, h * head_dim, h * head_dim);
    let mut r = Rng::new(0x003a_0513);
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(dtype).unwrap());
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.25, 0.0);
    add("model.norm.weight".into(), &[d], 0.0, 1.0);
    for i in 0..layers {
        add(format!("model.layers.{i}.input_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.post_attention_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.self_attn.q_proj.weight"), &[h * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.k_proj.weight"), &[hkv * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.v_proj.weight"), &[hkv * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.o_proj.weight"), &[d, h * head_dim], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.gate_proj.weight"), &[f, d], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.up_proj.weight"), &[f, d], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.down_proj.weight"), &[d, f], 0.12, 0.0);
    }
    let cfg = Config {
        vocab_size: v,
        hidden_size: d,
        num_layers: layers,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim,
        intermediate_size: f,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        sliding_window: None,
        hybrid: None,
        moe: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
    };
    LlamaModel::from_weights(cfg, &Weights::from_arrays(w), dev).unwrap()
}

#[test]
fn radix_trimmed_dense_exports_and_shared_trunk_continue_bit_exact() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    check_trimmed_dense_exports(&[Device::Cpu, Device::Gpu]);
}

fn check_trimmed_dense_exports(devices: &[Device]) {
    let prefix: Vec<u32> = (0..140).map(|i| (i * 7 + 3) % 60).collect();
    let next = [11, 17, 23];
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let model_dt = if dt == Dtype::F16 { Dtype::F16 } else { Dtype::F32 };
        let mut cpu_bits = None;
        for &dev in devices {
            let mut model = tiny_gqa_model(1, 64, 4, 2, model_dt, dev);
            model.exec_mode = ExecMode::Exact;
            let config = super::super::KvCacheConfig { store_dtype: Some(dt), ..Default::default() };
            let mut source = model.new_cache_with(config).unwrap();
            source.reserve(4096);
            model.forward(&prefix, &mut source, true).unwrap().eval().unwrap();
            let (k, v) = source.stores(0).unwrap();
            assert_eq!(k.shape()[2], 4096);
            let bits = |a: &Array| a.try_slice(2, 0, prefix.len()).unwrap().to_bits().unwrap();
            let original = (bits(k), bits(v));
            let snap = source.snapshot_prefix().unwrap();
            let at_end = source.export_shared_prefix().unwrap();
            let want = model.forward(&next, &mut source, true).unwrap().to_bits().unwrap();
            for shared in [
                at_end,
                source.export_shared_from_snapshot(&snap).unwrap(),
                source.export_shared_stateless_at(prefix.len()).unwrap(),
            ] {
                let (KvPlane::Single(k), KvPlane::Single(v)) = shared.layers[0].as_ref().unwrap() else {
                    panic!("expected dense K/V");
                };
                assert_eq!(k.shape(), &[1, 2, prefix.len(), 64]);
                assert_eq!(v.shape(), k.shape());
                assert_eq!((k.to_bits().unwrap(), v.to_bits().unwrap()), original, "{dt:?} {dev:?}");

                let mut slot = model.new_cache_with(config).unwrap();
                slot.import_shared_prefix(&shared).unwrap();
                assert_eq!(slot.has_shared_trunk(), dt == Dtype::F16);
                let same = slot.export_shared_prefix().unwrap();
                let (same_k, _) = same.layers[0].as_ref().unwrap();
                assert!(Arc::ptr_eq(&k.storage().unwrap(), &same_k.as_single().unwrap().storage().unwrap()));
                if dt == Dtype::F16 {
                    let view = slot.shared_trunk_for_layer(0).unwrap();
                    assert!(Arc::ptr_eq(&k.storage().unwrap(), &view.k.storage().unwrap()));
                    assert!(Arc::ptr_eq(&v.storage().unwrap(), &view.v.storage().unwrap()));
                    // Re-export a strict subprefix of an imported trunk with no private tail.
                    let shorter = slot.export_shared_stateless_at(128).unwrap();
                    let (sk, sv) = shorter.layers[0].as_ref().unwrap();
                    for (short, full) in [(sk, k), (sv, v)] {
                        let short = short.as_single().unwrap();
                        assert_eq!(short.shape()[2], 128);
                        assert_eq!(short.to_bits().unwrap(), full.try_slice(2, 0, 128).unwrap().to_bits().unwrap());
                    }
                }
                let got = model.forward(&next, &mut slot, true).unwrap().to_bits().unwrap();
                assert_eq!(got, want, "{dt:?} {dev:?}");
            }
            if let Some(cpu) = &cpu_bits {
                assert_eq!(&want, cpu, "{dt:?} Exact GPU and CPU continuation");
            } else {
                cpu_bits = Some(want);
            }
        }
    }
}

#[test]
fn radix_trimmed_exports_release_oversized_allocator_buffers() {
    let mut source = KvCache::new(3, Default::default());
    let rows = |shape: &[usize]| {
        Array::from_slice(&vec![0.5; shape.iter().product()], shape, Device::Cpu).unwrap()
    };
    source.layers[0] = Some((
        KvPlane::Single(rows(&[1, 2, 4096, 64])),
        KvPlane::Single(rows(&[1, 2, 4096, 64])),
    ));
    source.mla_kv[1] = Some(rows(&[1, 1, 4096, 64]));
    source.qwen4_idx_k[2] = Some(rows(&[1, 4096, 64]));
    source.len = 256;
    let watched: Vec<_> = source.arrays().iter().map(|a| Arc::downgrade(&a.storage().unwrap())).collect();
    assert_eq!(watched.len(), 4);
    let live_source_bytes = || watched.iter().filter_map(Weak::upgrade).map(|s| s.buffer().len()).sum::<usize>();
    let source_bytes = live_source_bytes();
    assert_eq!(source_bytes, 4096 * (2 * 128 + 2 * 64) * Dtype::F32.size());
    let tokens = vec![1; source.len()];
    let compact_bytes = 2 * alloc::bucket(source.len() * 128 * Dtype::F32.size())
        + 2 * alloc::bucket(source.len() * 64 * Dtype::F32.size());
    let shared = source.export_shared_prefix().unwrap();
    assert_eq!(shared.add_unique_bytes(&mut HashSet::new()), compact_bytes);
    let mut radix = RadixPrefixCache::new_with_limits(1, Some(1), Some(compact_bytes));
    radix.insert(tokens.clone(), shared, None, 1, &Default::default());
    assert_eq!(live_source_bytes(), source_bytes);
    drop(source);
    assert_eq!(live_source_bytes(), 0, "the radix entry pinned a source allocation");
    let (_, kept, _) = radix.lookup(&tokens, tokens.len(), 2, &Default::default()).unwrap();
    assert_eq!(kept.prefix.add_unique_bytes(&mut HashSet::new()), compact_bytes);
    assert_eq!(kept.prefix.mla_kv[1].as_ref().unwrap().shape(), &[1, 1, 256, 64]);
    assert_eq!(kept.prefix.qwen4_idx_k[2].as_ref().unwrap().shape(), &[1, 256, 64]);
}

#[test]
fn radix_trimmed_mla_export_continues_bit_exact() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    check_trimmed_mla_export(&[Device::Cpu, Device::Gpu]);
}

fn check_trimmed_mla_export(devices: &[Device]) {
    let mut rng = Rng::new(741);
    let z = (0..17 * 64).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>();
    let q = (0..2 * 2 * 64).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>();
    let mut cpu_bits = None;
    for &dev in devices {
        let mut source = KvCache::new_mla_cache(1, Default::default());
        source.reserve(4096);
        let z = Array::from_slice(&z, &[1, 1, 17, 64], dev).unwrap();
        let q = Array::from_slice(&q, &[1, 2, 2, 64], dev).unwrap();
        let (_, store) = source.mla_append(0, &z.try_slice(2, 0, 15).unwrap()).unwrap();
        source.commit_mla(vec![Some(store)], 15).unwrap();
        let shared = source.export_shared_prefix().unwrap();
        let mut slot = KvCache::new_mla_cache(1, Default::default());
        slot.import_shared_prefix(&shared).unwrap();
        assert_eq!(slot.mla_store(0).unwrap().shape(), &[1, 1, 15, 64]);
        let stored_bits = |a: &Array| a.try_slice(2, 0, 15).unwrap().to_bits().unwrap();
        assert_eq!(stored_bits(slot.mla_store(0).unwrap()), stored_bits(source.mla_store(0).unwrap()));
        let next_z = z.try_slice(2, 15, 17).unwrap();
        let continuation = |cache: &KvCache| {
            let (out, buf) = cache.mla_attend(0, &q, &next_z, 32, 0.125).unwrap();
            (out.to_bits().unwrap(), buf.try_slice(2, 0, 17).unwrap().to_bits().unwrap())
        };
        let want = continuation(&source);
        assert_eq!(continuation(&slot), want, "{dev:?}");
        if let Some(cpu) = &cpu_bits {
            assert_eq!(&want, cpu, "Exact MLA GPU and CPU continuation");
        } else {
            cpu_bits = Some(want);
        }
    }
}

#[test]
fn radix_trimmed_qwen4_indexer_export_continues_bit_exact() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    check_trimmed_qwen4_indexer_export(&[Device::Cpu, Device::Gpu]);
}

fn check_trimmed_qwen4_indexer_export(devices: &[Device]) {
    use crate::nn::Linear;
    use crate::qwen4::{QsaIndexer, sparse_gqa_attention_gathered};
    let mut rng = Rng::new(921);
    let mut sample = |n| (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>();
    let (x, qw, kw, q, k, v) = (sample(11 * 16), sample(2 * 16 * 16), sample(16 * 16),
        sample(2 * 16), sample(10 * 16), sample(10 * 16));
    let mut cpu_bits = None;
    for &dev in devices {
        let arr = |data, shape: &[usize]| Array::from_slice(data, shape, dev).unwrap();
        let idx = QsaIndexer {
            q_proj: Linear::Dense { w: arr(&qw, &[32, 16]), bias: None },
            k_proj: Linear::Dense { w: arr(&kw, &[16, 16]), bias: None },
            qk_proj: None,
            q_norm: arr(&[1.0; 16], &[16]),
            k_norm: arr(&[1.0; 16], &[16]),
            num_heads: 2,
            head_dim: 16,
            top_k: 4,
            kpool: 2,
            eps: 1e-6,
        };
        let config = Default::default();
        let theta = 10_000.0;
        let scaling = crate::rope::Scaling::None;
        let mm = crate::MatmulImpl::Exact;
        let mut source = KvCache::new(1, config);
        let cur = arr(&x, &[1, 11, 16]);
        let (keys, pool) = idx.record_keys_only(
            &cur.try_slice(1, 0, 9).unwrap(), None, None, &config, 0, 8, theta, &scaling, 11, mm,
        ).unwrap();
        source.qwen4_idx_k[0] = keys;
        source.qwen4_idx_pool[0] = pool;
        source.len = 9;
        let snap = source.snapshot_prefix().unwrap();
        let shared = source.export_shared_from_snapshot(&snap).unwrap();
        let mut slot = KvCache::new(1, config);
        slot.import_shared_prefix(&shared).unwrap();
        let source_keys = source.qwen4_idx_k[0].as_ref().unwrap();
        let slot_keys = slot.qwen4_idx_k[0].as_ref().unwrap();
        assert!(source_keys.shape()[1] > 9);
        assert_eq!(slot_keys.shape(), &[1, 9, 16]);
        assert_eq!(slot_keys.to_bits().unwrap(), source_keys.try_slice(1, 0, 9).unwrap().to_bits().unwrap());
        let continuation = |cache: &KvCache| {
            let (cos, sin) = crate::rope::scaled_tables(9, 1, 8, theta, &scaling, 11, dev).unwrap();
            let (sel, keys, pool) = idx.select_keys_with(
                &cur.try_slice(1, 9, 10).unwrap(), cache.qwen4_idx_k[0].as_ref(),
                cache.qwen4_idx_pool[0].as_ref(), Some(&config), 9, &cos, &sin, 8, theta, &scaling, 11, mm,
            ).unwrap();
            let out = sparse_gqa_attention_gathered(
                &arr(&q, &[1, 2, 1, 16]), &arr(&k, &[1, 1, 10, 16]), &arr(&v, &[1, 1, 10, 16]),
                10, 0.25, &sel, 9,
            ).unwrap();
            (
                out.to_bits().unwrap(),
                keys.unwrap().try_slice(1, 0, 10).unwrap().to_bits().unwrap(),
                pool.unwrap().try_slice(2, 0, 5).unwrap().to_bits().unwrap(),
            )
        };
        let want = continuation(&source);
        assert_eq!(continuation(&slot), want, "{dev:?}");
        if let Some(cpu) = &cpu_bits {
            assert_eq!(&want, cpu, "Exact Qwen4 GPU and CPU continuation");
        } else {
            cpu_bits = Some(want);
        }
    }
}

#[test]
fn radix_trimmed_exports_continue_bit_exact_on_cpu() {
    check_trimmed_dense_exports(&[Device::Cpu]);
    check_trimmed_mla_export(&[Device::Cpu]);
    check_trimmed_qwen4_indexer_export(&[Device::Cpu]);
}

#[test]
fn radix_exports_keep_swa_ring_and_quantized_stores() {
    use super::super::KvQuant;
    let dev = Device::Cpu;
    let input = Array::from_slice(&vec![0.25; 4 * 64], &[1, 1, 4, 64], dev).unwrap();
    for quant in [None, Some(KvQuant::Q8), Some(KvQuant::Tq4), Some(KvQuant::SealedTq4)] {
        let mut source = KvCache::new(1, super::super::KvCacheConfig {
            quant, tq4_protect_boundaries: false, ..Default::default()
        });
        if quant.is_none() {
            source.layer_layouts[0] = LayerLayout::SwaRing { window: 8, ring: 16 };
        }
        source.commit(vec![Some(source.append_kv_layer(0, &input, &input).unwrap())], vec![None], 4);
        let prefix = source.export_shared_stateless_at(3).unwrap();
        let mut original = Vec::new();
        let mut exported = Vec::new();
        let (ok, ov) = source.layers[0].as_ref().unwrap();
        let (ek, ev) = prefix.layers[0].as_ref().unwrap();
        for (base, copy) in [(ok, ek), (ov, ev)] {
            assert_eq!(base.rows(), copy.rows(), "{quant:?}");
            base.push_arrays(&mut original);
            copy.push_arrays(&mut exported);
        }
        assert_eq!(original.len(), exported.len());
        for (base, copy) in original.iter().zip(exported) {
            assert!(Arc::ptr_eq(&base.storage().unwrap(), &copy.storage().unwrap()), "{quant:?}");
        }
    }
}

#[test]
fn shared_trunk_release_exclusive_skip_and_alloc_fault_rollback() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let mut model = tiny_gqa_model(2, 64, 4, 2, Dtype::F16, dev);
    model.exec_mode = ExecMode::Exact;
    let chunk_cfg = crate::kvcache::KvCacheConfig { prefill_chunk: Some(2), ..Default::default() };
    let prefix: Vec<u32> = (0..140u32).map(|i| (i * 7 + 3) % 60).collect();

    let mut base = model.new_cache();
    model.forward(&prefix, &mut base, true).unwrap().eval().unwrap();
    let shared = base.export_shared_prefix().unwrap();

    // 1. Insert into RadixPrefixCache, fork into slot cache, confirm release_exclusive skips shared trunk
    //    and trunk bits remain immutable across sibling appends.
    let mut radix = RadixPrefixCache::new_with_limits(8, Some(8), Some(256 * 1024 * 1024));
    radix.insert(prefix.clone(), shared.clone(), None, 1, &Default::default());
    let mut slot = model.new_cache();
    slot.import_shared_prefix(&shared).unwrap();
    assert!(slot.has_shared_trunk());
    assert_eq!(slot.shared_trunk_len(), prefix.len());
    let trunk_bits_before = slot.shared_trunk_layer_bits_for_test(0).unwrap().unwrap();
    assert!(
        !radix.release_exclusive_stateless_entry(&prefix, &slot, &Default::default()),
        "release_exclusive_stateless_entry MUST skip caches carrying SharedKvTrunk"
    );

    // Reference next logits (unshared contiguous).
    let next_toks = [11u32, 17, 23];
    let mut ref_cache = model.new_cache();
    model.forward(&prefix, &mut ref_cache, true).unwrap().eval().unwrap();
    let want_bits = model.forward(&next_toks, &mut ref_cache, true).unwrap().to_bits().unwrap();

    // 2. Inject alloc::fault during chunked forward on freshly imported shared-trunk slot ->
    //    rollback must restore (shared_trunk, trunk_len, len) cleanly so subsequent Exact forward is 0-ULP!
    struct ClearFault;
    impl Drop for ClearFault {
        fn drop(&mut self) {
            fault::clear();
        }
    }
    let mut hit_err = false;
    for n in 1..=80usize {
        let mut probe = model.new_cache_with(chunk_cfg).unwrap();
        probe.import_shared_prefix(&shared).unwrap();
        let res = {
            let _g = ClearFault;
            fault::fail_after(n);
            model.forward(&next_toks, &mut probe, true)
        };
        if res.is_err() {
            hit_err = true;
            assert!(probe.has_shared_trunk(), "fault #{n}: rollback must preserve shared_trunk");
            assert_eq!(probe.shared_trunk_len(), prefix.len(), "fault #{n}: rollback must preserve trunk_len");
            assert_eq!(probe.len(), prefix.len(), "fault #{n}: rollback must restore len");
            let after_bits = model.forward(&next_toks, &mut probe, true).unwrap().to_bits().unwrap();
            assert_eq!(after_bits, want_bits, "fault #{n}: post-rollback Exact forward must be 0-ULP");
            break;
        }
    }
    assert!(hit_err, "alloc::fault must trigger at least one rollback on shared-trunk forward");

    // 2b. Mid-update chunked alloc::fault sweep on an ALREADY-POPULATED private tail (prefix + 3
    //     tail tokens, then 5 tokens in chunks of 2 -> faults across chunk 1 / chunk 2 / chunk 3
    //     after layer-0 allocations/in-place tail mutations roll back cleanly with 0-ULP tail bits
    //     and 0-ULP Exact retry logits).
    let pre_len = prefix.len() + next_toks.len();
    let want_pre_kv: Vec<(Vec<u32>, Vec<u32>)> = (0..2)
        .map(|l| {
            let (k, v) = ref_cache.stores(l).unwrap();
            (
                k.try_slice(2, 0, pre_len).unwrap().to_bits().unwrap(),
                v.try_slice(2, 0, pre_len).unwrap().to_bits().unwrap(),
            )
        })
        .collect();
    let tail2_toks = [31u32, 37, 43, 47, 53];
    let want_tail2_bits = model.forward(&tail2_toks, &mut ref_cache, true).unwrap().to_bits().unwrap();
    // Measure total allocation count of the 3-chunk forward to sweep across early/mid/late chunks.
    let allocs = {
        let mut measure = model.new_cache_with(chunk_cfg).unwrap();
        measure.import_shared_prefix(&shared).unwrap();
        model.forward(&next_toks, &mut measure, true).unwrap().eval().unwrap();
        let n0 = fault::count();
        let y = model.forward(&tail2_toks, &mut measure, true).unwrap();
        assert_eq!(y.to_bits().unwrap(), want_tail2_bits);
        fault::count() - n0
    };
    assert!(allocs >= 6, "expected multi-chunk forward to allocate >= 6 buffers, got {allocs}");
    let step = (allocs / 8).max(1);
    let mut tail_fault_hits = 0usize;
    for n in (1..allocs).step_by(step) {
        let mut probe = model.new_cache_with(chunk_cfg).unwrap();
        probe.import_shared_prefix(&shared).unwrap();
        model.forward(&next_toks, &mut probe, true).unwrap().eval().unwrap();
        assert_eq!(probe.len(), pre_len);
        let res = {
            let _g = ClearFault;
            fault::fail_after(n);
            model.forward(&tail2_toks, &mut probe, true)
        };
        if res.is_err() {
            tail_fault_hits += 1;
            assert!(probe.has_shared_trunk(), "tail fault #{n}: rollback must preserve shared_trunk");
            assert_eq!(probe.shared_trunk_len(), prefix.len(), "tail fault #{n}: rollback must preserve trunk_len");
            assert_eq!(probe.len(), pre_len, "tail fault #{n}: rollback must restore pre-step len");
            for (l, (want_k, want_v)) in want_pre_kv.iter().enumerate() {
                let (pk, pv) = probe.stores(l).unwrap();
                assert_eq!(pk.to_bits().unwrap(), *want_k, "tail fault #{n} layer {l}: K tail bits altered");
                assert_eq!(pv.to_bits().unwrap(), *want_v, "tail fault #{n} layer {l}: V tail bits altered");
            }
            let after_bits = model.forward(&tail2_toks, &mut probe, true).unwrap().to_bits().unwrap();
            assert_eq!(after_bits, want_tail2_bits, "tail fault #{n}: post-rollback Exact forward must be 0-ULP");
        }
    }
    assert!(
        tail_fault_hits >= 4,
        "expected >=4 mid-update alloc::fault rollbacks across chunk boundaries (got {tail_fault_hits}, allocs={allocs})"
    );

    // 3. Sibling appends leave trunk bits 100% immutable, `deep_clone_for_tests` preserves `[trunk, tail]`,
    //    and unique bytes stay deduplicated.
    let got_bits = model.forward(&next_toks, &mut slot, true).unwrap().to_bits().unwrap();
    assert_eq!(got_bits, want_bits);
    assert_eq!(slot.shared_trunk_layer_bits_for_test(0).unwrap().unwrap(), trunk_bits_before);
    let mut cloned = slot.deep_clone_for_tests().unwrap();
    assert_eq!(cloned.len(), slot.len());
    let cloned_tail2_bits = model.forward(&tail2_toks, &mut cloned, true).unwrap().to_bits().unwrap();
    assert_eq!(cloned_tail2_bits, want_tail2_bits, "deep_clone_for_tests must preserve [trunk, tail]");
    drop(cloned);
    let mut seen = HashSet::new();
    let u1 = slot.add_unique_bytes(&mut seen);
    assert!(u1 > 0);
    drop(slot);
    drop(radix);
    drop(shared);
    drop(base);
    drop(ref_cache);
    alloc::clear_cache();
}
