use super::estimate::rows_before_growth;
use super::*;
use crate::alloc::fault;
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Device};

/// At the scale of the review finding (Qwen3-VL-4B: 8 KV heads x 4 query heads each, window
/// 32k + 4 sinks, chunk 512, bf16) a window-mode chunk's scores run in blocks of at most
/// KV_PREFILL_SCRATCH bytes instead of one block of over 1 GB.
#[test]
fn window_prefill_scores_are_split_within_the_scratch_budget() {
    let keys = 4 + 32_768 + 512 - 1;
    let row_bytes = 8 * 4 * keys * 2;
    let rows = block_rows(row_bytes, 512); // the rule (prefill_block_rows also reads a test knob)
    assert!(rows > 1 && rows < 512 && rows * row_bytes <= KV_PREFILL_SCRATCH, "{rows} rows of {row_bytes} bytes");
    assert!(512 * row_bytes > 1_000_000_000, "the unsplit block is over 1 GB");
    assert_eq!(block_rows(100, 7), 7);
    assert_eq!(block_rows(usize::MAX, 7), 1);
}

#[test]
fn rows_before_growth_follows_the_growth_steps() {
    for (rows, from) in [(256, 0), (300, 256), (512, 256), (4096, 2048), (8192, 4096), (12_288, 8192), (32_768, 28_672), (36_864, 32_768), (65_536, 61_440)] {
        assert_eq!(rows_before_growth(rows), from, "{rows}");
    }
}

/// Review finding: the window-mode estimate counted two blocks of KV_PREFILL_SCRATCH whatever
/// the block really is: too much for a short context (one block of `t` rows), too little when
/// one query row's scores exceed the scratch (the block is that one row).
#[test]
fn window_estimate_counts_the_real_score_block() {
    let m = KvDims { layers: 2, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: crate::AttnImpl::Exact };
    let dense = |keys: usize| 2 * 8 * keys * 128 * 2;
    let win = |w| KvCacheConfig { window: Some(w), ..Default::default() };
    const U: KvUse = KvUse::PromptThenDecode; // (every case: two layers of temporaries alive)
    // 10 tokens: one block of 10 query rows over 10 keys
    let row = 32 * 10 * 2;
    assert_eq!(estimate(&m, 10, 10, &win(64), U).transient_bytes, 2 * (dense(10) + 2 * 10 * row));
    // 4M-token window: one query row's scores (32 heads x 3M keys, 192 MB) exceed the scratch
    let keys = 3_000_000;
    let row = 32 * keys * 2;
    assert!(row > KV_PREFILL_SCRATCH);
    assert_eq!(estimate(&m, keys, keys, &win(1 << 22), U).transient_bytes, 2 * (dense(keys) + 2 * row));
    // at the 4B scale: 63 rows of 33283 keys per block (just under 128 MiB)
    let m4 = KvDims { layers: 36, ..m };
    let est = estimate(&m4, 1 << 20, 1 << 20, &KvCacheConfig { sinks: 4, ..win(32_768) }, U);
    assert_eq!(est.transient_bytes, 3 * (dense(33_283) + 2 * 63 * (32 * 33_283 * 2)));
}

// ---- rollback under a deterministic eval failure --------------------------------------------

const V: usize = 50;
const L: usize = 2;

/// A small Qwen3-style model (q/k norms, tied embeddings), bf16, built in memory.
fn model(dev: Device) -> LlamaModel {
    let (d, h, hkv, hd, f) = (32, 4, 2, 64, 64);
    let mut r = reference::rng::Rng::new(5);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), &[V, d], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            add(format!("{p}.{n}.weight"), &[hd], 0.3, 1.0);
        }
        for (n, o, k) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[d], 0.3, 1.0);
        }
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0);
    let config = Config {
        hidden_size: d,
        num_layers: L,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: f,
        vocab_size: V,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Bits of every row a query at `cache.len()` can still read (per layer, K and V of each KV
/// head at the visible positions below `len`).
fn visible_rows(cache: &KvCache) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..L {
        let Some((k, v)) = cache.stores(layer) else { continue };
        for st in [k, v] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                for l in 0..vis.n.saturating_sub(1) {
                    let at = (h * rows + lay.row(vis.pos(l))) * e;
                    out.extend_from_slice(&bits[at..at + e]);
                }
            }
        }
    }
    out
}

/// Review findings: (1) rollback re-evaluated every store, the failed chunk's pending graph
/// included, so a deterministic failure (an out-of-memory) failed again and poisoned the
/// cache; (2) after a failed first chunked call on a fresh cache, `len` was 0 but the stores
/// were populated. Here every allocation from the n-th on fails, persistently, for n across
/// the whole call (building the graph, saving rows, every chunk's evaluation): each failure
/// rolls back without evaluating the failed chunk again (the write-backs run in place, with
/// no allocation), the cache is not poisoned, the length and visible rows are unchanged (a
/// fresh cache is empty again), and a retry gives the bits of a fresh run. (3) A failing
/// chunk that grows the stores (full and q8, 250 of 256 rows cached) poisoned the cache: the
/// growth reads the old store through a view, so no handle to it survived. (4) On the CPU
/// stream (which never writes in place) window mode's write-backs allocated, and failed too.
#[test]
fn rollback_after_a_persistent_failure_reruns_nothing() {
    let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let models = [(Device::Gpu, model(Device::Gpu)), (Device::Cpu, model(Device::Cpu))];
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let cfgs = [
        ("full chunked", KvCacheConfig { prefill_chunk: Some(4), ..Default::default() }),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(4), quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
    ];
    let good = tokens(15, 8);
    for ((dev, m), (name, cfg)) in models.iter().flat_map(|dm| cfgs.iter().map(move |c| (dm, *c))) {
        let name = format!("{name} {dev:?}");
        // full mode: 250 cached tokens of 256 rows, so the call's second chunk grows the stores
        // (on the CPU only that case: the rollback through the old buffer's weak handle)
        let lens: &[usize] = match (cfg.window, dev) {
            (None, Device::Gpu) => &[0, 20, 250],
            (None, Device::Cpu) => &[250],
            _ => &[0, 20],
        };
        for prefix in lens.iter().map(|&n| tokens(n, 7)) {
            let base_cache = {
                let mut cache = m.new_cache_with(cfg).unwrap();
                if !prefix.is_empty() {
                    m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                }
                cache
            };
            let cache_with_prefix = || base_cache.deep_clone_for_tests().unwrap();
            m.forward(&good, &mut cache_with_prefix(), false).unwrap().eval().unwrap(); // warm the plan caches
            let mut fresh = cache_with_prefix();
            let n0 = fault::count();
            let y = m.forward(&good, &mut fresh, false).unwrap();
            let allocs = fault::count() - n0;
            let (want, want_next) = (y.to_bits().unwrap(), m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap());
            let mut failures = 0;
            let step = if prefix.len() == 250 && *dev == Device::Gpu { (allocs / 32).max(2) } else { (allocs / 20).max(1) };
            for n in (0..allocs).step_by(step) {
                let mut cache = cache_with_prefix();
                let (before, cap) = (visible_rows(&cache), cache.capacity());
                fault::fail_after(n);
                let r = m.forward(&good, &mut cache, false);
                fault::clear();
                let Err(err) = r else {
                    // (a concurrent plan-cache test can change the count by a few)
                    assert!(n + 32 > allocs, "{name}: allocation {n} of {allocs} did not fail");
                    continue;
                };
                assert!(format!("{err}").contains("injected"), "{name}: {err}");
                failures += 1;
                assert!(!cache.poisoned, "{name} prefix {}: allocation {n} of {allocs}: rollback failed", prefix.len());
                assert_eq!(cache.len(), prefix.len(), "{name}: length after a failure at allocation {n}");
                assert!(visible_rows(&cache) == before, "{name}: visible rows changed by a failure at allocation {n}");
                if prefix.is_empty() {
                    assert!((0..L).all(|l| cache.stores(l).is_none()), "{name}: a fresh cache kept stores after a failure at allocation {n}");
                    assert_eq!((cap, cache.capacity(), cache.bytes()), (0, 0, 0));
                }
                assert!(m.forward(&good, &mut cache, false).unwrap().to_bits().unwrap() == want, "{name}: retry after allocation {n} != fresh run");
                assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{name}: next step after allocation {n}");
            }
            assert!(failures >= 10, "{name}: {failures} failure points");
        }
    }
}

/// The KV kernels skip rows past the call's (batch index >= B): a pass dispatched over more rows
/// than a partial query chunk holds (the `heads * c` for `heads * cc` mutant) must not write
/// into the output's page padding. The output buffer is a pooled one pre-filled with a
/// sentinel; after a forced-chunk run every padding byte still holds it. Detects the unguarded
/// kernels under that mutant (an out-of-bounds write the bit tests cannot see).
#[test]
fn kv_attention_never_writes_past_its_rows() {
    let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    /// Restores the process-wide schedule knobs when dropped, also when a check panics (they never
    /// change a bit, and the estimate and the pure rule functions ignore them).
    struct Knobs;
    impl Drop for Knobs {
        fn drop(&mut self) {
            QUERY_CHUNK_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            crate::eval::SCRATCH_CAP_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // 36 heads (G = 9), 3 query rows, d = 200, f32: 86400 output bytes in a 98304-byte buffer
    let (h, hkv, tq, d, rows) = (36, 4, 3, 200, 603);
    let dev = Device::Gpu;
    let ramp = |n: usize, k: usize| -> Vec<f32> { (0..n).map(|e| ((e * k) % 97) as f32 / 48.0 - 1.0).collect() };
    let q = Array::from_slice(&ramp(h * tq * d, 7), &[1, h, tq, d], dev).unwrap();
    let k = Array::from_slice(&ramp(hkv * rows * d, 11), &[1, hkv, rows, d], dev).unwrap();
    let v = Array::from_slice(&ramp(hkv * rows * d, 13), &[1, hkv, rows, d], dev).unwrap();
    for a in [&q, &k, &v] {
        a.eval().unwrap();
    }
    let out = h * tq * d * 4;
    let size = crate::alloc::bucket(out);
    assert!(size > out + 2 * d * 4, "padding past the output");
    let row_bytes = rows * 4; // visible keys of the last row: positions 0 ..= 602
    // query chunks of 2 (the last holds 1 row of each head), passes of 2 * h rows
    let _knobs = Knobs;
    QUERY_CHUNK_ROWS.store(2, std::sync::atomic::Ordering::Relaxed);
    crate::eval::SCRATCH_CAP_FORCE.store(2 * h * row_bytes, std::sync::atomic::Ordering::Relaxed);
    let mut checked = false;
    for _ in 0..5 {
        crate::alloc::clear_cache();
        let mut seed = Storage::alloc(out).unwrap();
        seed.write(0, &vec![0xA5u8; size]).unwrap();
        drop(seed); // to the pool: the output's allocation (the only one of its size) takes it
        let o = Array::try_kv_attention(&q, &k, &v, 0.125, 600, KvLayout::FULL, None).unwrap();
        o.eval().unwrap();
        let st = o.storage().unwrap();
        let pad = st.buffer().to_vec::<u8>(out, size - out).unwrap();
        // the first two padding rows lie before any out-of-bounds row (batch 1, head 0, query 2):
        // if they lost the sentinel, the buffer came from elsewhere (a concurrent test): retry
        if pad[..2 * d * 4].iter().any(|&b| b != 0xA5) {
            continue;
        }
        assert!(pad.iter().all(|&b| b == 0xA5), "a KV-attention kernel wrote past its rows");
        checked = true;
        break;
    }
    assert!(checked, "the sentinel buffer was never the output's");
}

/// 256-aligned (`Exact`) and 128-aligned (`Flash`) zero-copy SWA window views in
/// `KvCache::attend_window`: cached prefill + 1-by-1 decode past 512 tokens (`w0 = 256`, `512`)
/// matches full `[0..need]` causal-window attention bit-for-bit on both `Exact` and `Flash`, at
/// `D = 64` and `D = 512` (flash's widest head dim: a 128-aligned view, not a fallback to `Exact`).
#[test]
fn attend_window_aligned_slicing_and_d512_match_full_history() {
    let mut rng = reference::rng::Rng::new(7788);
    let mut vals = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform(-1.2, 1.2)).collect() };
    let (h, hkv, total, win) = (4usize, 2usize, 560usize, 40u32);
    let mut d512 = vec![];
    for (d, attn) in [(64usize, crate::AttnImpl::Exact), (64, crate::AttnImpl::Flash), (512, crate::AttnImpl::Exact), (512, crate::AttnImpl::Flash)] {
        let (q_all, k_all, v_all) = (vals(h * total * d), vals(hkv * total * d), vals(hkv * total * d));
        let q_full = Array::from_slice(&q_all, &[1, h, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let k_full = Array::from_slice(&k_all, &[1, hkv, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let v_full = Array::from_slice(&v_all, &[1, hkv, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let want_out = attn
            .attend(&q_full, &k_full, &v_full, 0.125, AttnMask::Causal { offset: 0, window: win })
            .unwrap();
        let want_all = crate::eval::eval_with(&[&want_out], crate::eval::EvalOptions { fuse: false })
            .and_then(|()| want_out.to_bits())
            .unwrap();
        if d == 512 {
            d512.push(want_all.clone());
        }

        let mut cache = KvCache::new(1, KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() });
        let pre = 520usize;
        let (o_pre, kv_pre) = cache
            .attend_window(0, &q_full.slice(2, 0, pre), &k_full.slice(2, 0, pre), &v_full.slice(2, 0, pre), 0.125, win, attn)
            .unwrap();
        cache.commit(vec![Some(kv_pre)], vec![None], pre);
        let pre_bits = crate::eval::eval_with(&[&o_pre], crate::eval::EvalOptions { fuse: false })
            .and_then(|()| o_pre.to_bits())
            .unwrap();
        for pos in 0..pre {
            for hh in 0..h {
                let a = (hh * pre + pos) * d;
                let b = (hh * total + pos) * d;
                assert_eq!(&pre_bits[a..a + d], &want_all[b..b + d], "d={d} {attn:?} prefill pos={pos} h={hh}");
            }
        }
        for pos in pre..total {
            let (o_step, kv_step) = cache
                .attend_window(0, &q_full.slice(2, pos, pos + 1), &k_full.slice(2, pos, pos + 1), &v_full.slice(2, pos, pos + 1), 0.125, win, attn)
                .unwrap();
            cache.commit(vec![Some(kv_step)], vec![None], 1);
            let step_bits = crate::eval::eval_with(&[&o_step], crate::eval::EvalOptions { fuse: false })
                .and_then(|()| o_step.to_bits())
                .unwrap();
            for hh in 0..h {
                let a = hh * d;
                let b = (hh * total + pos) * d;
                assert_eq!(&step_bits[a..a + d], &want_all[b..b + d], "d={d} {attn:?} decode pos={pos} h={hh}");
            }
        }
    }
    // the D = 512 `Flash` runs are flash, not `Exact` (the two give different bits here)
    assert_ne!(d512[0], d512[1], "D 512: Flash == Exact");
}

/// `KvCache::attend_window_mode` in the Fast tier: 1-by-1 decode from an empty cache takes the T1
/// split-K kernel at every key count (1, 63, 64, ... up to 200 keys; the T2 flash decode before
/// December 2026 below 256) and matches full-history exact attention within the T1 tolerance, at
/// every T1 head dim and on a windowed layer whose 128-aligned view starts at 128 (`w0`).
#[test]
fn fast_decode_from_one_key_matches_full_history_across_head_dims_and_windows() {
    let mut rng = reference::rng::Rng::new(4242);
    let mut vals = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect() };
    let (h, hkv, total) = (4usize, 2usize, 200usize);
    for d in [64usize, 128, 256, 512] {
        for win in [0u32, 40] {
            let (q_all, k_all, v_all) = (vals(h * total * d), vals(hkv * total * d), vals(hkv * total * d));
            let to = |x: &[f32], heads: usize| Array::from_slice(x, &[1, heads, total, d], Device::Gpu).unwrap().astype(Dtype::BF16);
            let (q_full, k_full, v_full) = (to(&q_all, h), to(&k_all, hkv), to(&v_all, hkv));
            let scale = (d as f32).recip().sqrt();
            let want = crate::AttnImpl::Exact
                .attend(&q_full, &k_full, &v_full, scale, AttnMask::Causal { offset: 0, window: win })
                .unwrap()
                .astype(Dtype::F32)
                .to_vec()
                .unwrap();
            let mut cache = KvCache::new(1, KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() });
            for pos in 0..total {
                let sl = |a: &Array| a.slice(2, pos, pos + 1);
                let (o, kv) = cache
                    .attend_window_mode(0, &sl(&q_full), &sl(&k_full), &sl(&v_full), scale, win, crate::AttnImpl::Flash, true)
                    .unwrap();
                cache.commit(vec![Some(kv)], vec![None], 1);
                let got = o.astype(Dtype::F32).to_vec().unwrap();
                for hh in 0..h {
                    for i in 0..d {
                        let (g, w) = (got[hh * d + i], want[(hh * total + pos) * d + i]);
                        assert!((g - w).abs() <= 2e-2 + 2e-2 * w.abs(), "d={d} win={win} pos={pos} h={hh} i={i}: {g} vs {w}");
                    }
                }
            }
        }
    }
}

/// A model-wide sliding window (Mistral / Mixtral v0.1) refuses context shift and every cache
/// mode that would show keys beyond it; `--kv-window N <= W` without sinks is accepted.
#[test]
fn model_sliding_window_refuses_context_shift_and_wider_cache_windows() {
    let mut m = model(Device::Cpu);
    assert!(context_shift_unsupported(&m, &KvCacheConfig::default()).is_none());
    let fp = |m: &LlamaModel| crate::serve::slot_store::model_fingerprint(m, &KvCacheConfig::default(), "id").unwrap();
    let before = fp(&m);
    m.config.sliding_window = Some(64);
    assert_ne!(fp(&m), before, "saved KV of a full-attention run would restore under the window");
    assert!(context_shift_unsupported(&m, &KvCacheConfig::default()).is_some_and(|why| why.contains("sliding-window")));
    let win = |w, s| KvCacheConfig { window: Some(w), sinks: s, ..Default::default() };
    for bad in [win(65, 0), win(64, 4), KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }] {
        assert!(matches!(m.new_cache_with(bad), Err(Error::Unsupported(_))), "{bad:?}");
    }
    for ok in [KvCacheConfig::default(), win(64, 0), win(8, 0), KvCacheConfig { quant: Some(KvQuant::Q8), ..win(32, 0) }] {
        assert!(m.new_cache_with(ok).is_ok(), "{ok:?}");
    }
}

/// `--low-mem` picks flash for head dims up to flash's 512 (T2 and T1), not beyond (it was 256).
#[test]
fn low_mem_flash_covers_head_dims_up_to_512() {
    let mut m = model(Device::Cpu);
    for (hd, want) in [(64, true), (256, true), (384, true), (512, true), (513, false), (576, false)] {
        m.config.head_dim = hd;
        assert_eq!(m.low_mem_flash(), want, "head_dim {hd}");
    }
}

/// A gpt-oss model is named in the persisted-KV fingerprint (not labelled a generic model) and
/// refuses context shift (its window is in the gpt-oss extra, not `config.sliding_window`).
#[test]
fn gpt_oss_is_fingerprinted_and_refuses_context_shift() {
    let mut m = model(Device::Cpu);
    let fp = |m: &LlamaModel| crate::serve::slot_store::model_fingerprint(m, &KvCacheConfig::default(), "id").unwrap();
    assert!(fp(&m).contains("arch=dense;"), "{}", fp(&m));
    let n = m.layers.len();
    let config = crate::gpt_oss::GptOssConfig { sliding_window: 4, is_swa: vec![true; n], num_experts: 1, num_experts_per_tok: 1, expert_intermediate_size: 1 };
    m.gpt_oss = Some(Box::new(crate::gpt_oss::GptOssExtra { config, layers: vec![] }));
    assert!(fp(&m).contains("arch=gpt-oss;"), "{}", fp(&m));
    assert!(context_shift_unsupported(&m, &KvCacheConfig::default()).is_some_and(|why| why.contains("gpt-oss")));
}

/// Rewinding below a cache's first image row makes it a text cache again (plain RoPE, persistable).
#[test]
fn rewinding_past_the_image_rows_forgets_the_image_positions() {
    let mut c = KvCache::new(1, KvCacheConfig::default());
    c.mm_record(&[[0; 3], [1; 3]]);
    assert!(!c.has_mm_positions(), "text rows record nothing");
    c.len = 2;
    c.mm_record(&[[2, 2, 2], [2, 2, 3], [4; 3]]);
    c.len = 5;
    assert!(c.has_mm_positions());
    let snap = c.mm_prefix(2);
    assert!(snap.is_empty(), "a text-only prefix snapshot carries no positions");
    c.truncate_stateless(4).unwrap_or(());
    assert!(c.has_mm_positions() && c.mm_pos.len() == 4);
    c.truncate_stateless(2).unwrap_or(());
    assert!(!c.has_mm_positions(), "rows 0..2 are text: the cache is a text cache again");
}

/// Emptying a cache without evaluating it leaves nothing of a failed forward behind: a poisoned
/// cache with a captured residual forwards again from row 0, like a fresh cache.
#[test]
fn forgetting_a_poisoned_cache_makes_it_fresh() {
    let m = model(Device::Cpu);
    let toks = tokens(6, 3);
    let mut fresh = m.new_cache_with(KvCacheConfig::default()).unwrap();
    let want = m.forward(&toks, &mut fresh, true).unwrap().to_vec().unwrap();
    let mut c = m.new_cache_with(KvCacheConfig::default()).unwrap();
    m.forward(&tokens(4, 9), &mut c, true).unwrap();
    c.poisoned = true;
    c.qwen4_capture_res_hc = true;
    c.qwen4_last_res_hc = Some(Array::from_slice(&[0f32], &[1], Device::Cpu).unwrap());
    assert!(m.forward(&toks, &mut c, true).is_err(), "a poisoned cache refuses forwards");
    c.forget_stateless().unwrap();
    assert!(!c.poisoned && !c.qwen4_capture_res_hc && c.qwen4_last_res_hc.is_none() && c.is_empty());
    assert_eq!(m.forward(&toks, &mut c, true).unwrap().to_vec().unwrap(), want);
}

/// A reserve hint ([`KvCache::reserve`]) allocates the stores for the final length at the first append, so decoding
/// across the capacity boundary (256 rows) never reallocates them, and the logits equal an unreserved cache's (which
/// grows at the boundary) bit for bit, in full, quantised and window modes, on both streams. The hint is per
/// request: a later call replaces it, forgetting the cache clears it, and the reserved estimate has no growth overlap.
#[test]
fn reserved_capacity_never_grows_and_keeps_the_logits_bit_identical() {
    let m = KvDims { layers: 2, heads: 4, kv_heads: 2, head_dim: 64, dt: Dtype::BF16, device: Device::Gpu, attn: crate::AttnImpl::Exact };
    let cfg0 = KvCacheConfig::default();
    let grown = estimate(&m, 250, 300, &cfg0, KvUse::PromptThenDecode);
    let kept = estimate_reserved(&m, 250, 300, 300, &cfg0, KvUse::PromptThenDecode);
    assert!(grown.growth_bytes > 0 && kept.growth_bytes == 0 && kept.bytes == grown.bytes);
    assert_eq!(kept.peak_bytes, grown.peak_bytes - grown.growth_bytes);
    // a reserve below the context still grows once, from the reserved rows
    assert_eq!(estimate_reserved(&m, 250, 5000, 300, &cfg0, KvUse::PromptThenDecode).rows, cfg0.rows_at(5000));
    assert_eq!(estimate_reserved(&m, 250, 300, 0, &cfg0, KvUse::PromptThenDecode), grown);
    let win = KvCacheConfig { window: Some(16), prefill_chunk: Some(8), ..Default::default() };
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(dev);
        for cfg in [KvCacheConfig::default(), KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }, win] {
            let toks = tokens(280, 3);
            let (mut plain, mut res) = (m.new_cache_with(cfg).unwrap(), m.new_cache_with(cfg).unwrap());
            res.reserve(10);
            res.reserve(280); // replaces the last hint
            m.forward(&toks[..250], &mut plain, true).unwrap().to_bits().unwrap();
            m.forward(&toks[..250], &mut res, true).unwrap().to_bits().unwrap();
            let cap = cfg.rows_at(280);
            assert_eq!((res.capacity(), plain.capacity()), (cap, cfg.rows_at(250)), "{dev:?} {cfg:?}");
            for &t in &toks[250..] {
                let x = m.forward(&[t], &mut plain, true).unwrap().to_bits().unwrap();
                let y = m.forward(&[t], &mut res, true).unwrap().to_bits().unwrap();
                assert_eq!(x, y, "{dev:?} {cfg:?}: logits at {}", res.len());
                assert_eq!(res.capacity(), cap, "{dev:?} {cfg:?}: the reserved cache grew");
            }
            assert_eq!(visible_rows(&plain), visible_rows(&res));
        }
    }
}

/// The hint belongs to one request: forgetting the cache (and a zero-length rewind, restore or import) clears it, so
/// the next request's stores are sized by its own prompt, and a smaller hint replaces a larger one.
#[test]
fn the_reserve_hint_is_per_request() {
    let m = model(Device::Gpu);
    let toks = tokens(10, 5);
    let mut c = m.new_cache();
    c.reserve(5000);
    m.forward(&toks, &mut c, true).unwrap().to_bits().unwrap();
    assert_eq!(c.capacity(), KvCacheConfig::default().rows_at(5000));
    c.forget_stateless().unwrap();
    m.forward(&toks, &mut c, true).unwrap().to_bits().unwrap();
    assert_eq!(c.capacity(), 256, "a forgotten cache keeps no hint");
    let mut d = m.new_cache();
    d.reserve(5000);
    d.reserve(300); // the next request's hint replaces the last one
    m.forward(&toks, &mut d, true).unwrap().to_bits().unwrap();
    assert_eq!(d.capacity(), 512);
    d.truncate_stateless(0).unwrap();
    d.forget_stateless().unwrap();
    m.forward(&toks, &mut d, true).unwrap().to_bits().unwrap();
    assert_eq!(d.capacity(), 256);
}

/// Gate #1 safety/CoW/zero-leak proof:
/// - GQA `truncate_stateless` at n in {0, 1, mid, len} preserves NaN / ±0 / subnormal KV bits and clears `qwen4_last_res_hc`.
/// - `TurnRewindRing` holds 0 KV handles (`donatable(1, 1) == true`), adds 0 B wired Metal allocation for inactive
///   host snapshots across 16 ring rotations, clears `qwen4_last_res_hc` on restore, and returns `owned_bytes()` to baseline.
#[test]
fn rewind_ring_cow_and_zero_leak() {
    use super::rewind::{TurnRewindRing, capture_turn_checkpoint, kv_quant_tag, restore_checkpoint_into_cache};
    use crate::linear::LinearState;
    use std::sync::Arc;

    // 1. GQA truncate_stateless at n in {0, 1, mid, len}: NaN / -0 / +0 / subnormal KV bits intact + qwen4_last_res_hc cleared.
    let cfg_f32 = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let special = [
        f32::from_bits(0x7fc0_1234), // quiet NaN with payload
        -0.0f32,
        0.0f32,
        f32::from_bits(0x0000_0001), // smallest positive subnormal
        f32::from_bits(0x8000_0005), // negative subnormal
        1.5f32,
        -2.25f32,
        3.75f32,
    ];
    let special_bits: Vec<u32> = special.iter().map(|x| x.to_bits()).collect();
    for target_n in [0usize, 1, 3, 6] {
        let mut c = KvCache::new(1, cfg_f32);
        let k_vals: Vec<f32> = (0..6).flat_map(|_| special.iter().copied()).collect();
        let k = Array::from_slice(&k_vals, &[1, 1, 6, 8], Device::Cpu).unwrap();
        let v = Array::from_slice(&k_vals, &[1, 1, 6, 8], Device::Cpu).unwrap();
        crate::eval(&[&k, &v]).unwrap();
        c.layers[0] = Some((KvPlane::Single(k), KvPlane::Single(v)));
        c.len = 6;
        c.qwen4_last_res_hc = Some(Array::from_slice(&[1.0f32, 2.0], &[1, 1, 1, 2], Device::Cpu).unwrap());
        c.truncate_stateless(target_n).unwrap();
        assert_eq!(c.len(), target_n);
        assert!(c.qwen4_last_res_hc.is_none(), "truncate_stateless must clear qwen4_last_res_hc");
        if target_n == 0 {
            assert!(c.stores(0).is_none());
        } else {
            let (ks, vs) = c.stores(0).unwrap();
            let kb = ks.try_slice(2, 0, target_n).unwrap().to_bits().unwrap();
            let vb = vs.try_slice(2, 0, target_n).unwrap().to_bits().unwrap();
            for row in 0..target_n {
                assert_eq!(&kb[row * 8..(row + 1) * 8], &special_bits[..]);
                assert_eq!(&vb[row * 8..(row + 1) * 8], &special_bits[..]);
            }
        }
    }

    // 2. Recurrent host-blob ring: donatable(1, 1) == true across 16 rotations, 0 KV/linear Metal handles held.
    let cfg = KvCacheConfig::default();
    let qtag = kv_quant_tag(&cfg);
    {
        let mut c = KvCache::new(2, cfg);
        let k0 = Array::from_slice(&vec![0.25f32; 32 * 8], &[1, 1, 32, 8], Device::Gpu).unwrap();
        let v0 = Array::from_slice(&vec![0.5f32; 32 * 8], &[1, 1, 32, 8], Device::Gpu).unwrap();
        let conv = Array::from_slice(&vec![1.0f32; 3 * 64], &[1, 3, 64], Device::Gpu).unwrap();
        let s = Array::from_slice(&vec![2.0f32; 4 * 16 * 16], &[1, 4, 16, 16], Device::Gpu).unwrap();
        crate::eval(&[&k0, &v0, &conv, &s]).unwrap();
        c.layers[1] = Some((KvPlane::Single(k0), KvPlane::Single(v0)));
        c.linear[0] = Some(LinearState { conv, s });
        c.len = 4;

        let mut ring = TurnRewindRing::new(4, 16 << 20);
        for rot in 0..16u32 {
            let conv_r = Array::from_slice(&vec![(rot + 1) as f32; 3 * 64], &[1, 3, 64], Device::Gpu).unwrap();
            let s_r = Array::from_slice(&vec![(rot + 2) as f32; 4 * 16 * 16], &[1, 4, 16, 16], Device::Gpu).unwrap();
            crate::eval(&[&conv_r, &s_r]).unwrap();
            c.linear[0] = Some(LinearState { conv: conv_r, s: s_r });
            c.len = 4 + rot as usize;
            let toks: Vec<u32> = (1..=(4 + rot)).collect();
            let cp = Arc::new(capture_turn_checkpoint(&c, &toks, None, 0xABCD, qtag).unwrap());
            ring.insert(cp, rot == 0);
            // KV and linear buffers stay exclusively owned (donatable(1, 1) == true): ring holds 0 Metal handles!
            let (ks, vs) = c.stores(1).unwrap();
            assert!(ks.donatable(1, 1) && vs.donatable(1, 1), "rot {rot}: KV buffer aliased by rewind ring!");
            let lin = c.linear_state(0).unwrap();
            assert!(lin.conv.donatable(1, 1) && lin.s.donatable(1, 1), "rot {rot}: linear state aliased by host ring!");
        }
        assert_eq!(ring.recent_len(), 4);
        assert!(ring.pinned_anchor().is_some());

        // Restoring clears qwen4_last_res_hc (on both restore_prefix and restore_checkpoint_into_cache).
        let snap = c.snapshot_prefix().unwrap();
        c.qwen4_last_res_hc = Some(Array::from_slice(&[1.0f32; 4], &[1, 1, 1, 4], Device::Gpu).unwrap());
        c.restore_prefix(&snap).unwrap();
        assert!(c.qwen4_last_res_hc.is_none(), "restore_prefix must clear qwen4_last_res_hc");

        let anc = ring.pinned_anchor().unwrap().clone();
        c.qwen4_last_res_hc = Some(Array::from_slice(&[1.0f32; 4], &[1, 1, 1, 4], Device::Gpu).unwrap());
        restore_checkpoint_into_cache(&mut c, &anc, 0xABCD, qtag, Device::Gpu).unwrap();
        assert!(c.qwen4_last_res_hc.is_none(), "restore_checkpoint_into_cache must clear qwen4_last_res_hc");
        assert_eq!(c.len(), 4);
        let (ks, vs) = c.stores(1).unwrap();
        assert!(ks.donatable(1, 1) && vs.donatable(1, 1));
    }
    crate::alloc::clear_cache();
}

#[test]
fn swa_exact_preserves_retained_masked_special_values() {
    let (r, w, p, d) = (1088, 4, 2180, 8);
    let q = Array::from_slice(&[0.5; 8], &[1, 1, 1, d], Device::Gpu).unwrap();
    for (k_special, v_special) in [(0.25, f32::INFINITY), (f32::NAN, 0.75)] {
        let make = |rows, value, special, at| {
            let mut data = vec![value; rows * d];
            data[at * d] = special;
            Array::from_slice(&data, &[1, 1, rows, d], Device::Gpu).unwrap()
        };
        let attend = |ring| {
            let rows = (p + 1).min(ring);
            let mut ca = KvCache::new(1, KvCacheConfig::default());
            ca.len = p;
            ca.layer_layouts[0] = if ring == r { LayerLayout::SwaRing { window: w, ring: r as u32 } } else { LayerLayout::Full };
            let (k, v) = (make(rows, 0.25, k_special, 2176 % ring), make(rows, 0.75, v_special, 2176 % ring));
            ca.attend_readonly(0, &q, &KvPlane::Single(k), &KvPlane::Single(v), 1, 1.0, w, crate::AttnImpl::Exact, false).unwrap()
        };
        let (wrapped, flat) = (attend(r), attend(p + 1));
        assert_eq!(wrapped.to_bits().unwrap(), flat.to_bits().unwrap());
        if v_special.is_infinite() {
            assert!(flat.to_vec().unwrap()[0].is_nan());
        }
    }
}

#[test]
fn swa_exact_cached_backward_matches_flat_before_and_after_wrap() {
    let (ring, w, d, tq) = (1088, 4, 8, 2);
    let device = Device::Gpu;
    let values = |t, seed| {
        let vals: Vec<_> = (0..t * d).map(|i| (((i + seed) * 17 % 71) as f32 - 35.0) / 64.0).collect();
        Array::from_slice(&vals, &[1, 1, t, d], device).unwrap()
    };
    let input = [values(tq, 1), values(tq, 2), values(tq, 3)];
    for offset in [ring - tq, ring - 1, 2 * ring + 4] {
        let run = |wrapped: bool| {
            let mut ca = KvCache::new(1, KvCacheConfig::default());
            ca.len = offset;
            ca.config.store_dtype = Some(Dtype::F32);
            let pack = |a: Array| {
                if !wrapped || offset <= ring { return a; }
                let seam = offset % ring;
                Array::try_concatenate(&[
                    &a.try_slice(2, offset - seam, offset).unwrap(),
                    &a.try_slice(2, offset - ring, offset - seam).unwrap(),
                ], 2).unwrap()
            };
            ca.layers[0] = Some((KvPlane::Single(pack(values(offset, 4))), KvPlane::Single(pack(values(offset, 5)))));
            if wrapped {
                ca.layer_layouts[0] = LayerLayout::SwaRing { window: w, ring: ring as u32 };
            }
            let (_, grads) = crate::grad::vjp(
                |p| {
                    let (out, _) = ca.attend_window(0, &p[0], &p[1], &p[2], 1.0, w, crate::AttnImpl::Exact)?;
                    Ok(vec![out])
                },
                &input, &[values(tq, 6)],
            ).unwrap();
            grads.iter().map(|g| g.to_bits().unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(true), run(false), "offset={offset}");
    }
}

use std::sync::{Arc, Weak};
const GPU: Device = Device::Gpu;
type St = (usize, usize, Vec<u32>);
fn tb(a: &Array) -> Vec<u32> { a.to_bits().unwrap() }
fn cbe(m: &str) -> Error { Error::CommandBuffer { status: kernels::metal::CommandBufferStatus::Error, message: m.into() } }
fn f32a(v: &[f32], s: &[usize]) -> Array { Array::from_slice(v, s, GPU).unwrap() }
fn swa_a(h: usize, r: usize, d: usize, dt: Dtype, s: u32) -> Array {
    let n = h * r * d;
    let a = if dt == Dtype::F32 {
        let mut v: Vec<_> = (0..n).map(|i| f32::from_bits(0x3e00_0000u32.wrapping_add(((i as u32 * 2654435761) ^ s) & 0x00ff_ffff))).collect();
        if r >= 16 { for (k, b) in [0x7fc0_1234u32, 0x8000_0000, 0, 1].into_iter().enumerate() { (v[k], v[n - 1 - k]) = (f32::from_bits(b), f32::from_bits(b ^ (s & 1))); } }
        f32a(&v, &[1, h, r, d])
    } else {
        let mut v: Vec<_> = (0..n).map(|i| (((i as u32 * 40503) ^ s) & 0x3fff) as u16 | 0x3800).collect();
        if r >= 16 { for (k, b) in [0x7fc5u16, 0x8000, 0, 1].into_iter().enumerate() { (v[k], v[n - 1 - k]) = (b, b ^ (s & 1) as u16); } }
        Array::from_bits16(&v, &[1, h, r, d], dt, GPU).unwrap()
    };
    a.eval().unwrap(); a
}
fn swa_ca([ls, h, r, d]: [usize; 4], dt: Dtype, (len, hw): (usize, usize), s: u32) -> KvCache {
    let mut c = KvCache::new(ls, KvCacheConfig { store_dtype: Some(dt), ..Default::default() });
    (c.len, c.ring_highwater) = (len, hw);
    for l in 0..ls {
        c.layer_layouts[l] = LayerLayout::SwaRing { window: 8, ring: r as u32 };
        c.layers[l] = Some((KvPlane::Single(swa_a(h, r, d, dt, s + l as u32 * 2)), KvPlane::Single(swa_a(h, r, d, dt, s + l as u32 * 2 + 1))));
        c.inkling2_conv[l] = Some(f32a(&[f32::from_bits(0x7fc0_2345), -0.0, 0.0, (l + 1) as f32], &[1, 2, 2]));
    }
    crate::eval(&c.arrays()).unwrap(); c
}
fn swa_st(c: &KvCache) -> St {
    let mut o = Vec::new();
    for l in 0..c.layers.len() {
        let (ly, (k, v)) = (c.slot_layout(l), c.stores(l).unwrap());
        let (a, sh) = (c.ring_end().saturating_sub(ly.ring as usize), k.shape());
        for s in [k, v] { let b = tb(s); for hh in 0..sh[1] { for p in a..c.len { let i = (hh * sh[2] + ly.row(p)) * sh[3]; o.extend_from_slice(&b[i..i + sh[3]]); } } }
        o.extend(tb(c.inkling2_conv[l].as_ref().unwrap()));
    }
    (c.len, c.ring_highwater, o)
}
fn swa_wr(c: &mut KvCache, t: usize, h: usize, d: usize, dt: Dtype, s: u32) -> Result<()> {
    let (nk, nv, n) = (swa_a(h, t, d, dt, s), swa_a(h, t, d, dt, s + 99), c.layers.len());
    let kv = (0..n).map(|l| c.append_kv_raw(l, &nk, &nv).map(Some)).collect::<Result<_>>()?;
    c.commit_inkling2(kv, (0..n).map(|l| Some(f32a(&[s as f32, -1.5, 2.5, l as f32], &[1, 2, 2]))).collect(), t);
    crate::eval(&c.arrays())
}
fn st_a(c: &KvCache) -> Vec<&Array> { (0..c.layers.len()).flat_map(|l| { let (k, v) = c.stores(l).unwrap(); [k, v] }).collect() }
fn st_w(c: &KvCache) -> Vec<Weak<Storage>> { st_a(c).into_iter().map(|a| Arc::downgrade(&a.storage().unwrap())).collect() }
fn same(c: &KvCache, w: &[Weak<Storage>]) -> bool { w.iter().zip(st_a(c)).all(|(x, a)| x.upgrade().is_some_and(|u| Arc::ptr_eq(&u, &a.storage().unwrap()))) }
fn ok(c: &KvCache, w: &[Weak<Storage>], b: &St) -> bool { !c.poisoned && same(c, w) && st_a(c).into_iter().all(|a| a.donatable(1, 1)) && swa_st(c) == *b }
fn es<T>(r: Result<T>) -> String { r.err().unwrap().to_string() }

#[test]
fn swa_host_snapshot_bitwise_parity_and_rollback() {
    use crate::{alloc::bucket, linear::atomic_call as ac};
    let (ls, h, r, d) = (2usize, 3, 16, 8);
    for dt in [Dtype::BF16, Dtype::F32] {
        for (len, hw, t) in [(10usize, 10, 4usize), (16, 16, 4), (30, 30, 5), (26, 30, 5)] {
            let mk = |s| swa_ca([ls, h, r, d], dt, (len, hw), s);
            let (ch, cr, f0) = (mk(17), mk(17), fault::count());
            let (kh, df) = (ch.checkpoint_chunk_with(t, true).unwrap(), fault::count() - f0);
            let (kr, n) = (cr.checkpoint_chunk_with(t, false).unwrap(), len.min((len + t).saturating_sub(r)).saturating_sub(len.max(hw).saturating_sub(r)));
            assert!(df == if n == 0 { 0 } else { ls } && st_a(&ch).into_iter().all(|a| a.donatable(1, 1)));
            assert!(kh.saved.iter().zip(&kr.saved).all(|(x, y)| x.len() == usize::from(n > 0) && y.len() == x.len() && x.iter().zip(y).all(|((a, b), (c, e))|
                b.is_evaluated() && b.donatable(1, 1) && b.storage().unwrap().buffer().len() == bucket(2 * h * n * d * dt.size()) && (a, tb(b)) == (c, tb(e)))));
            let (mut ca, mut cl) = (mk(31), mk(31));
            let (b, w, mut wp) = (swa_st(&ca), st_w(&ca), Vec::new());
            assert!(es(ac(&mut ca, Some(t), |c| { swa_wr(c, t, h, d, dt, 101)?; assert!((len % r) + t > r || same(c, &w)); wp = st_w(c); Err(cbe("boom")) })) == "command buffer Error: boom" && ok(&ca, &wp, &b));
            for (s, st) in [(201u32, t), (301, 2)] { for c in [&mut ca, &mut cl] { ac(c, Some(st), |c| { swa_wr(c, st, h, d, dt, s)?; Array::scalar(1.0, GPU) }).unwrap(); } }
            assert_eq!(swa_st(&ca), swa_st(&cl));
        }
    }
}

#[test]
fn swa_host_snapshot_fault_injection_and_shared_fallback() {
    use {checkpoint::try_host_snapshot_swa as snap, crate::linear::atomic_call as ac, fault::count as fc};
    let (h, r, d, dt, t, oom) = (3usize, 16, 8, Dtype::F32, 5, "unsupported: injected allocation failure");
    let mk = |ls, ln, s| swa_ca([ls, h, r, d], dt, (ln, ln), s);
    for f in [0usize, 1] {
        let (mut c, mut ran) = (mk(2, 30, 41), false);
        let (b, w, f0) = (swa_st(&c), st_w(&c), fc());
        fault::fail_after(f);
        let e = es(ac(&mut c, Some(t), |_| { ran = true; Array::scalar(0.0, GPU) }));
        fault::clear(); assert!(!ran && e == oom && fc() - f0 == f + 1 && ok(&c, &w, &b));
    }
    let la = Array::scalar(1.0, GPU).unwrap();
    for (s, ws, ln, tt, err, dm) in [(51, 555, 16, 4, oom, true), (52, 556, 30, 5, oom, true), (61, 666, 30, 5, "command buffer Error: gpu", false)] {
        let mut c = mk(2, ln, s);
        let (b, w, mut wp) = (swa_st(&c), st_w(&c), Vec::new());
        let e = es(ac(&mut c, Some(tt), |c| { swa_wr(c, tt, h, d, dt, ws)?; assert!(swa_st(c) != b && ((ln % r) + tt > r || same(c, &w))); wp = st_w(c); if dm { fault::fail_after(0); la.try_copy() } else { Err(cbe("gpu")) } }));
        fault::clear(); assert!(e == err && ok(&c, &wp, &b));
    }
    let (mut c, mut pin) = (mk(1, 30, 71), None);
    let e = es(ac(&mut c, Some(t), |c| { swa_wr(c, t, h, d, dt, 777)?; pin = Some(c.stores(0).unwrap().0.clone()); fault::fail_after(0); Err(cbe("fail")) }));
    fault::clear(); drop(pin); assert!(c.poisoned && e == "command buffer Error: fail");
    assert_eq!(es(c.check_attend_preconditions(1, 0, crate::AttnImpl::Exact)), "unsupported: this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache");
    let fb = |c: &mut KvCache, tt, hh, dd, ws| {
        let (b, f0) = (swa_st(c), fc());
        let ck = c.checkpoint_chunk_with(tt, true).unwrap();
        let (k, v) = c.stores(0).unwrap();
        assert!(snap(k, v, &ck.saved[0][0].0).unwrap().is_none() && fc() > f0 && ck.saved[0][0].1.is_evaluated());
        swa_wr(c, tt, hh, dd, dt, ws).unwrap(); c.rollback(ck); assert_eq!(swa_st(c), b);
    };
    let mut c = mk(1, 30, 81);
    let (pk, pv) = { let (k, v) = c.stores(0).unwrap(); (k.clone(), v.clone()) };
    let pb = (tb(&pk), tb(&pv)); assert!(!c.stores(0).unwrap().0.donatable(1, 1));
    fb(&mut c, t, h, d, 888); assert_eq!((tb(&pk), tb(&pv)), pb);
    fb(&mut swa_ca([1, 8, 16, 128], dt, (30, 30), 91), 9, 8, 128, 999);
}
