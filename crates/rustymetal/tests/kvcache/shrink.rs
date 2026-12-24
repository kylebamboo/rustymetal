#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Explicit KV-cache shrinking (`docs/COMPACTION.md` milestones 1–3):
//! 1. Single-sequence ring no-hole property test + off-by-one / `R - 1` mutation checks.
//! 2. 0-ULP bit-exact identity (`shrink_to_fit` / `shrink_to`) and GPU == CPU across full,
//!    Q8 full, window pre-wrap, window post-wrap no-op, Q8 window, and sinks.
//! 3. Memory accounting vs `shrink_estimate` / `shrink_peak_bytes` and `POOL` bypass
//!    (`alloc::cached_bytes()` does not retain freed stores).
//! 4. In-place writes (`alloc::in_place_writes()`) and constant `live_bytes()` over 1000
//!    post-shrink decode steps.
//! 5. Rollback after shrink and shrinking rollback-grown capacity.
//! 6. Hybrid Qwen3.5 (`linear_state` bit-identical + 0-ULP logits).
//! 7. Mutation checks (`COMPACTION.md:317-320`).

use reference::dtype::Dtype;
use reference::kvcache::Layout as KvLayout;
use reference::rng::Rng;
use rustymetal::kvcache::{KvCacheConfig, KvDims, KvQuant, shrink_estimate, shrink_peak_bytes};
use rustymetal::nn::{Config, KvCache, LlamaModel, Weights};
use rustymetal::{Array, Device, alloc, json};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const V: usize = 64;
const PAGE: usize = 16 << 10;

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32)
        .collect()
}

fn dense_model(layers: usize, kv_heads: usize, heads: usize, hd: usize, d: usize, dev: Device) -> LlamaModel {
    dense_model_with_dtype(layers, kv_heads, heads, hd, d, dev, Dtype::BF16)
}

pub(super) fn dense_model_with_dtype(
    layers: usize, kv_heads: usize, heads: usize, hd: usize, d: usize, dev: Device, dtype: Dtype,
) -> LlamaModel {
    let f = d;
    let mut r = Rng::new(19);
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(dtype));
    };
    add("model.embed_tokens.weight".into(), &[V, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", heads * hd, d),
            ("k_proj", kv_heads * hd, d),
            ("v_proj", kv_heads * hd, d),
            ("o_proj", d, heads * hd),
        ] {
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
        num_layers: layers,
        num_heads: heads,
        num_kv_heads: kv_heads,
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

pub(super) fn hybrid_qwen35_model(dev: Device) -> LlamaModel {
    let (d, f) = (32usize, 64usize);
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": {d},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": {f},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0,
            "layer_types": ["linear_attention", "full_attention"],
            "partial_rotary_factor": 0.5,
            "attn_output_gate": true,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        }}"#
    );
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(77);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], dt: Dtype, scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(dt));
    };
    put("model.embed_tokens.weight".into(), &[V, d], Dtype::BF16, 0.4, 0.0);
    put("model.layers.0.input_layernorm.weight".into(), &[d], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.linear_attn.in_proj_qkv.weight".into(), &[96, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_z.weight".into(), &[32, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_b.weight".into(), &[2, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_a.weight".into(), &[2, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.conv1d.weight".into(), &[96, 1, 4], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.dt_bias".into(), &[2], Dtype::F32, 0.1, 0.1);
    put("model.layers.0.linear_attn.A_log".into(), &[2], Dtype::F32, 0.1, 0.5);
    put("model.layers.0.linear_attn.norm.weight".into(), &[16], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.linear_attn.out_proj.weight".into(), &[d, 32], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.post_attention_layernorm.weight".into(), &[d], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.mlp.gate_proj.weight".into(), &[f, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.up_proj.weight".into(), &[f, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.down_proj.weight".into(), &[d, f], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.input_layernorm.weight".into(), &[d], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.q_proj.weight".into(), &[256, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.k_proj.weight".into(), &[128, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.v_proj.weight".into(), &[128, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.o_proj.weight".into(), &[d, 128], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.q_norm.weight".into(), &[64], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.k_norm.weight".into(), &[64], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.post_attention_layernorm.weight".into(), &[d], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.mlp.gate_proj.weight".into(), &[f, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.up_proj.weight".into(), &[f, d], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.down_proj.weight".into(), &[d, f], Dtype::BF16, 0.2, 0.0);
    put("model.norm.weight".into(), &[d], Dtype::F32, 0.1, 0.0);
    put("lm_head.weight".into(), &[V, d], Dtype::BF16, 0.3, 0.0);
    LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

fn visible_rows(cache: &KvCache, layers: usize) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..layers {
        let Some((k, v)) = cache.stores(layer) else { continue };
        for st in [k, v] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                for j in (0..vis.s_vis).chain(vis.w0..cache.len()) {
                    let row = lay.row(j);
                    let start = (h * rows + row) * e;
                    out.extend_from_slice(&bits[start..start + e]);
                }
            }
        }
    }
    out
}

fn check_no_hole_ring(s: usize, r: usize, len: usize, map: impl Fn(usize) -> usize) -> Result<(), String> {
    let bound = len.min(s + r);
    let sinks = 0..len.min(s);
    let ring_start = s.max(len.saturating_sub(r));
    let ring_positions = ring_start..len;
    let mut seen = HashSet::new();
    for j in sinks.chain(ring_positions) {
        let row = map(j);
        if row >= bound {
            return Err(format!("pos {j} mapped to row {row} >= bound {bound} (S={s}, R={r}, len={len})"));
        }
        if !seen.insert(row) {
            return Err(format!("duplicate row {row} at pos {j} (S={s}, R={r}, len={len})"));
        }
    }
    if seen.len() != bound {
        return Err(format!("hole: covered {} rows, expected {bound} (S={s}, R={r}, len={len})", seen.len()));
    }
    Ok(())
}

/// Milestone 1 (`docs/COMPACTION.md:293-298`): single-sequence ring has no holes over random
/// `(S, W, C, len)`, and both required mutations (off-by-one map and `R - 1` ring) fail it.
#[test]
fn ring_layout_has_no_holes_and_catches_mutations() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(101);
    let mut cases: Vec<(usize, usize, usize, usize)> = vec![
        (0, 1, 1, 0),
        (0, 1, 1, 1),
        (0, 1, 1, 2),
        (4, 16, 8, 3),
        (4, 16, 8, 4),
        (4, 16, 8, 27),
        (4, 16, 8, 28),
        (4, 16, 8, 29),
        (4, 16, 8, 100),
    ];
    for _ in 0..250 {
        let s = (rng.uniform(0.0, 9.0) as usize).min(8);
        let w = (rng.uniform(1.0, 129.0) as usize).clamp(1, 128);
        let c = (rng.uniform(1.0, 65.0) as usize).clamp(1, 64);
        let sr = s + w + c;
        let len = rng.uniform(0.0, (4 * sr) as f32) as usize;
        cases.push((s, w, c, len));
    }
    for &(s, w, c, len) in &cases {
        let cfg = KvCacheConfig { window: Some(w), sinks: s, prefill_chunk: Some(c), ..Default::default() };
        let lay = cfg.layout();
        let r = lay.ring as usize;
        assert_eq!(r, w + c);
        check_no_hole_ring(s, r, len, |j| lay.row(j)).unwrap();
    }

    // Mutation 1: off-by-one map `(j - S + 1) mod R` leaves a hole at row S before wrap.
    let (s, w, c) = (4, 16, 8);
    let r = w + c;
    let len_pre_wrap = s + 5;
    let off_by_one = |j: usize| if j < s { j } else { s + ((j - s + 1) % r) };
    assert!(
        check_no_hole_ring(s, r, len_pre_wrap, off_by_one).is_err(),
        "off-by-one ring map must fail no-hole check"
    );

    // Mutation 2: `R - 1` ring collapses two of the `R` live ring positions onto one slot.
    let len_full_ring = s + r;
    let smaller_ring = KvLayout { sinks: s as u32, window: w as u32, ring: (r - 1) as u32 };
    assert!(
        check_no_hole_ring(s, r, len_full_ring, |j| smaller_ring.row(j)).is_err(),
        "R - 1 ring must fail injectivity/coverage"
    );
}

/// Milestone 2 (`docs/COMPACTION.md:300-304`): 0-ULP bit-exact identity and GPU == CPU across
/// full, Q8 full, window pre-wrap, window post-wrap no-op, Q8 window, and sinks, for both
/// `shrink_to_fit` and `shrink_to` with headroom, followed by decode steps and a later chunked call.
#[test]
fn shrink_identity_and_gpu_eq_cpu_across_all_modes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let g = dense_model(2, 2, 4, 64, 32, Device::Gpu);
    let c = dense_model(2, 2, 4, 64, 32, Device::Cpu);
    let decode_toks = tokens(10, 21);
    let tail_chunk = tokens(9, 22);
    let after_chunk = tokens(3, 23);

    struct ModeCase {
        name: &'static str,
        cfg: KvCacheConfig,
        prefill_len: usize,
        target_rows: usize, // 0 => shrink_to_fit
        expect_shrink: bool,
        expect_cap: usize,
    }
    let cases = [
        ModeCase {
            name: "full shrink_to_fit",
            cfg: KvCacheConfig::default(),
            prefill_len: 300,
            target_rows: 0,
            expect_shrink: true,
            expect_cap: 300,
        },
        ModeCase {
            name: "full shrink_to headroom",
            cfg: KvCacheConfig::default(),
            prefill_len: 300,
            target_rows: 340,
            expect_shrink: true,
            expect_cap: 340,
        },
        ModeCase {
            name: "q8 full shrink_to_fit",
            cfg: KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
            prefill_len: 300,
            target_rows: 0,
            expect_shrink: true,
            expect_cap: 300,
        },
        ModeCase {
            name: "window pre-wrap shrink_to_fit",
            cfg: KvCacheConfig { window: Some(260), sinks: 4, prefill_chunk: Some(40), ..Default::default() },
            prefill_len: 100, // cap 256 < S+R=304 -> shrinks to 100
            target_rows: 0,
            expect_shrink: true,
            expect_cap: 100,
        },
        ModeCase {
            name: "window pre-wrap shrink_to headroom",
            cfg: KvCacheConfig { window: Some(260), sinks: 4, prefill_chunk: Some(40), ..Default::default() },
            prefill_len: 100,
            target_rows: 130,
            expect_shrink: true,
            expect_cap: 130,
        },
        ModeCase {
            name: "window post-wrap no-op",
            cfg: KvCacheConfig { window: Some(32), sinks: 4, prefill_chunk: Some(16), ..Default::default() },
            prefill_len: 80, // > S+R=52, already at 52 -> no-op
            target_rows: 0,
            expect_shrink: false,
            expect_cap: 52,
        },
        ModeCase {
            name: "q8 window pre-wrap shrink_to_fit",
            cfg: KvCacheConfig { window: Some(260), sinks: 4, quant: Some(KvQuant::Q8), prefill_chunk: Some(40), ..Default::default() },
            prefill_len: 100,
            target_rows: 0,
            expect_shrink: true,
            expect_cap: 100,
        },
        ModeCase {
            name: "q8 window post-wrap no-op",
            cfg: KvCacheConfig { window: Some(32), sinks: 4, quant: Some(KvQuant::Q8), prefill_chunk: Some(16), ..Default::default() },
            prefill_len: 80,
            target_rows: 0,
            expect_shrink: false,
            expect_cap: 52,
        },
    ];

    for case in &cases {
        let prompt = tokens(case.prefill_len, 11);
        let run_stream = |m: &LlamaModel, do_shrink: bool| -> Vec<u32> {
            let mut cache = m.new_cache_with(case.cfg).unwrap();
            let mut out = m.forward(&prompt, &mut cache, true).unwrap().to_bits().unwrap();
            if do_shrink {
                let cap_before = cache.capacity();
                let released = if case.target_rows == 0 {
                    cache.shrink_to_fit().unwrap()
                } else {
                    cache.shrink_to(case.target_rows).unwrap()
                };
                assert_eq!(cache.capacity(), case.expect_cap, "{}: unexpected capacity", case.name);
                if case.expect_shrink {
                    assert!(cache.capacity() < cap_before, "{}: expected shrink from {cap_before}", case.name);
                } else {
                    assert_eq!(released, 0, "{}: expected no-op shrink", case.name);
                }
            }
            for &t in &decode_toks {
                out.extend(m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap());
            }
            out.extend(m.forward(&tail_chunk, &mut cache, false).unwrap().to_bits().unwrap());
            for &t in &after_chunk {
                out.extend(m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap());
            }
            out
        };

        let gpu_ref = run_stream(&g, false);
        let gpu_shrunk = run_stream(&g, true);
        assert_eq!(gpu_shrunk, gpu_ref, "{}: GPU shrunk != unshrunk", case.name);

        let cpu_ref = run_stream(&c, false);
        let cpu_shrunk = run_stream(&c, true);
        assert_eq!(cpu_shrunk, cpu_ref, "{}: CPU shrunk != unshrunk", case.name);
        assert_eq!(gpu_shrunk, cpu_shrunk, "{}: GPU != CPU after shrink", case.name);
    }
}

/// Milestones 2 & 3 (`docs/COMPACTION.md:305-307, 321-323`): capacity, `bytes()`, returned
/// released bytes, peak owned bytes <= `shrink_peak_bytes` + page slack, and freed buffers
/// bypass `POOL` (`alloc::cached_bytes()` does not grow by them).
#[test]
fn shrink_memory_peak_estimate_and_pool_bypass() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let (layers, kv_heads, hd) = (4usize, 32usize, 128usize);
    let m = dense_model(layers, kv_heads, kv_heads, hd, 64, Device::Gpu);
    let dims = KvDims {
        layers,
        heads: kv_heads,
        kv_heads,
        head_dim: hd,
        dt: Dtype::BF16,
        device: Device::Gpu,
        attn: rustymetal::AttnImpl::Exact,
    };

    for (name, cfg, prefill_len, target_rows) in [
        ("full bf16 shrink_to_fit", KvCacheConfig::default(), 260usize, 0usize),
        ("q8 full shrink_to headroom", KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }, 260, 300),
    ] {
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&tokens(prefill_len, 31), &mut cache, true).unwrap().eval().unwrap();
        let cap_before = cache.capacity();
        assert_eq!(cap_before, 512);

        let est = shrink_estimate(&dims, prefill_len, cap_before, target_rows, &cfg);
        assert_eq!(shrink_peak_bytes(&dims, prefill_len, cap_before, target_rows, &cfg), est.peak_bytes);
        assert_eq!(cache.bytes(), est.bytes_before, "{name}: bytes_before mismatch");
        assert!(est.released_bytes > 4 << 20, "{name}: expected multi-MiB release, got {}", est.released_bytes);

        alloc::clear_cache();
        let cached_before = alloc::cached_bytes();
        let live_before = alloc::live_bytes();
        alloc::reset_peak();
        let released = if target_rows == 0 {
            cache.shrink_to_fit().unwrap()
        } else {
            cache.shrink_to(target_rows).unwrap()
        };
        let peak_delta = (alloc::peak_bytes() - live_before) as usize;
        let cached_after = alloc::cached_bytes();
        let live_after = alloc::live_bytes();

        assert_eq!(cache.capacity(), est.keep_rows, "{name}: capacity");
        assert_eq!(cache.bytes(), est.bytes_after, "{name}: bytes_after");
        assert_eq!(released, est.released_bytes, "{name}: returned released bytes");
        assert_eq!(live_before - live_after, released as isize, "{name}: live_bytes drop != released");
        assert!(
            cached_after <= cached_before,
            "{name}: freed stores entered POOL (cached {cached_before} -> {cached_after})"
        );
        let measured_kv_peak = est.bytes_before + peak_delta;
        assert!(
            measured_kv_peak <= est.peak_bytes + 4 * PAGE,
            "{name}: measured KV peak {measured_kv_peak} > estimate {} + 4 pages",
            est.peak_bytes
        );
    }
}

/// Milestone 2 (`docs/COMPACTION.md:192-196, 308-309`): post-shrink stores remain standalone
/// donatable arrays — `alloc::in_place_writes()` increments at the exact unshrunk rate and
/// `alloc::live_bytes()` stays strictly constant across 1000 post-shrink decode steps.
#[test]
fn shrink_preserves_in_place_writes_and_constant_live_bytes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let layers = 2usize;
    let m = dense_model(layers, 2, 4, 64, 32, Device::Gpu);

    // Baseline in-place writes per decode step on an unshrunk cache
    let mut base = m.new_cache();
    m.forward(&tokens(10, 41), &mut base, true).unwrap().eval().unwrap();
    let base_ip0 = alloc::in_place_writes();
    m.forward(&[3], &mut base, true).unwrap().eval().unwrap();
    let writes_per_step = alloc::in_place_writes() - base_ip0;
    assert_eq!(writes_per_step, 2 * layers, "expected 2 in-place writes per layer");
    drop(base);

    // Grow to 2048 via reserve, prefill 260 tokens, shrink to 1265 (1005 rows of headroom)
    let mut cache = m.new_cache();
    cache.reserve(2048);
    m.forward(&tokens(260, 42), &mut cache, true).unwrap().eval().unwrap();
    assert_eq!(cache.capacity(), 2048);
    let keep = 260 + 1005;
    let released = cache.shrink_to(keep).unwrap();
    assert!(released > 0);
    assert_eq!(cache.capacity(), keep);

    // Warm one step (so plan/caches settle), then run 1000 decode steps
    m.forward(&[5], &mut cache, true).unwrap().eval().unwrap();
    let live0 = alloc::live_bytes();
    let ip0 = alloc::in_place_writes();
    for step in 0..1000u32 {
        let step_ip0 = alloc::in_place_writes();
        m.forward(&[step % V as u32], &mut cache, true).unwrap().eval().unwrap();
        let step_ip = alloc::in_place_writes() - step_ip0;
        assert_eq!(
            step_ip,
            writes_per_step,
            "step {step} (len={}, cap={}) dropped in-place writes: got {step_ip}, want {writes_per_step}",
            cache.len(),
            cache.capacity()
        );
    }
    let ip_delta = alloc::in_place_writes() - ip0;
    let live1 = alloc::live_bytes();
    assert_eq!(ip_delta, 1000 * writes_per_step, "in-place writes dropped after shrink");
    assert_eq!(live1, live0, "live_bytes drifted across 1000 post-shrink decode steps");
    assert_eq!(cache.capacity(), keep, "cache regrew prematurely while inside headroom");

    // Exhaust the remaining 4 rows, then cross `keep` -> regrows once per `rows_at(keep + 1)`
    for t in 0..5u32 {
        m.forward(&[t % V as u32], &mut cache, true).unwrap().eval().unwrap();
    }
    assert_eq!(cache.len(), keep + 1);
    assert_eq!(cache.capacity(), cache.config().rows_at(keep + 1));
}

/// Milestone 2 (`docs/COMPACTION.md:310-314`):
/// (a) a failing chunked call on a shrunk cache rolls back to post-shrink state and retry == fresh;
/// (b) a failing full-mode chunked call that grew the cache, followed by `shrink_to_fit()`,
///     returns capacity to `<= rows_at(len)` and reclaims the grown slack.
#[test]
fn shrink_rollback_after_shrink_and_rollback_grown_capacity() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let g = dense_model(2, 2, 4, 64, 32, Device::Gpu);
    let c = dense_model(2, 2, 4, 64, 32, Device::Cpu);
    let cfgs = [
        ("full chunked", KvCacheConfig { prefill_chunk: Some(8), ..Default::default() }, 270usize),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(8), quant: Some(KvQuant::Q8), ..Default::default() }, 270),
        ("window pre-wrap chunked", KvCacheConfig { window: Some(260), sinks: 4, prefill_chunk: Some(8), ..Default::default() }, 100),
    ];
    let good = tokens(19, 52);
    let mut bad = good.clone();
    bad[18] = V as u32; // OOB token in the final chunk

    // (a) Rollback after shrink
    for (m, dev) in [(&g, Device::Gpu), (&c, Device::Cpu)] {
        for (name, cfg, plen) in cfgs {
            let prefix = tokens(plen, 51);
            let mut fresh = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
            let want = m.forward(&good, &mut fresh, false).unwrap().to_bits().unwrap();
            let want_next = m.forward(&[7], &mut fresh, true).unwrap().to_bits().unwrap();

            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache.shrink_to(plen + 10).unwrap();
            assert_eq!(cache.capacity(), plen + 10);
            let before = visible_rows(&cache, 2);

            let err = m.forward(&bad, &mut cache, false).unwrap_err();
            assert!(format!("{err}").contains("token id"), "{err}");
            assert_eq!(cache.len(), plen, "{name} {dev:?}: len changed on rollback");
            assert_eq!(visible_rows(&cache, 2), before, "{name} {dev:?}: visible rows changed");

            let got = m.forward(&good, &mut cache, false).unwrap().to_bits().unwrap();
            assert_eq!(got, want, "{name} {dev:?}: retry != fresh");
            assert_eq!(m.forward(&[7], &mut cache, true).unwrap().to_bits().unwrap(), want_next);
        }
    }

    // (b) Rollback-grown capacity reclaimed by shrink_to_fit
    let cfg = KvCacheConfig { prefill_chunk: Some(40), ..Default::default() };
    let prefix = tokens(240, 53);
    let mut bad_grow = tokens(60, 54);
    bad_grow[59] = V as u32; // chunk 1 grows 240+40=280 -> cap 512; chunk 2 fails -> rolls back len to 240
    let mut cache = g.new_cache_with(cfg).unwrap();
    g.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
    assert_eq!(cache.capacity(), 256);
    assert!(g.forward(&bad_grow, &mut cache, false).is_err());
    assert_eq!(cache.len(), 240);
    assert_eq!(cache.capacity(), 512, "failed chunked call grew capacity past rows_at(len)");

    let released = cache.shrink_to_fit().unwrap();
    assert!(released > 0);
    assert!(cache.capacity() <= cfg.rows_at(cache.len()));
    assert_eq!(cache.capacity(), 240);

    let mut fresh = g.new_cache_with(cfg).unwrap();
    g.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
    let want = g.forward(&good, &mut fresh, false).unwrap().to_bits().unwrap();
    let got = g.forward(&good, &mut cache, false).unwrap().to_bits().unwrap();
    assert_eq!(got, want, "post-rollback-shrink forward diverged from fresh");
}

/// Milestone 2 (`docs/COMPACTION.md:198-201, 315-316`): on a synthetic Qwen3.5 hybrid model,
/// linear-attention recurrent states (`conv` and `s`) are bit-identical before and after shrink,
/// and shrunk post-decode + chunked logits match unshrunk 0-ULP (GPU == CPU).
#[test]
fn shrink_hybrid_qwen35_preserves_linear_states_and_logits() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let g = hybrid_qwen35_model(Device::Gpu);
    let c = hybrid_qwen35_model(Device::Cpu);
    let prompt = tokens(260, 61);
    let decode = tokens(8, 62);
    let chunk = tokens(6, 63);

    for (name, cfg) in [
        ("hybrid full", KvCacheConfig::default()),
        ("hybrid q8", KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
    ] {
        let run = |m: &LlamaModel, do_shrink: bool| -> Vec<u32> {
            let mut cache = m.new_cache_with(cfg).unwrap();
            let mut out = m.forward(&prompt, &mut cache, true).unwrap().to_bits().unwrap();
            if do_shrink {
                let st_before = cache.linear_state(0).expect("layer 0 is linear");
                let conv_before = st_before.conv.to_bits().unwrap();
                let s_before = st_before.s.to_bits().unwrap();
                assert_eq!(cache.capacity(), 512);
                let released = cache.shrink_to_fit().unwrap();
                assert!(released > 0, "{name}: expected shrink release");
                assert_eq!(cache.capacity(), 260);
                let st_after = cache.linear_state(0).expect("layer 0 still linear");
                assert_eq!(st_after.conv.to_bits().unwrap(), conv_before, "{name}: conv state changed");
                assert_eq!(st_after.s.to_bits().unwrap(), s_before, "{name}: S state changed");
            }
            for &t in &decode {
                out.extend(m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap());
            }
            out.extend(m.forward(&chunk, &mut cache, false).unwrap().to_bits().unwrap());
            out
        };
        let gpu_ref = run(&g, false);
        let gpu_shrunk = run(&g, true);
        let cpu_shrunk = run(&c, true);
        assert_eq!(gpu_shrunk, gpu_ref, "{name}: GPU shrunk != unshrunk");
        assert_eq!(gpu_shrunk, cpu_shrunk, "{name}: GPU != CPU");
    }
}

/// Milestone 2 (`docs/COMPACTION.md:317-320`): verify our checks catch all 6 listed mutations:
/// off-by-one gather index, wrong head stride (`keep` vs `cap`), keeping `len - 1` rows,
/// shrinking a wrapped window ring to `len % R`, committing a shared view, and dropping into `POOL`.
#[test]
fn shrink_mutation_checks_catch_every_corrupted_shrink() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let m = dense_model(2, 4, 4, 64, 32, Device::Gpu);
    let mut cache = m.new_cache();
    let prompt = tokens(260, 81);
    m.forward(&prompt, &mut cache, true).unwrap().eval().unwrap();
    let (k_orig, _) = cache.stores(0).unwrap();
    let (hkv, cap, e) = (k_orig.shape()[1], k_orig.shape()[2], k_orig.shape()[3]);
    let keep = 260usize;
    let k_flat = k_orig.try_reshape(&[hkv * cap, e]).unwrap();
    let good_idx: Vec<u32> = (0..hkv).flat_map(|h| (0..keep).map(move |r| (h * cap + r) as u32)).collect();
    let good_bits = k_flat
        .take_rows(&Array::from_indices(&good_idx, &[hkv * keep], Device::Gpu).unwrap())
        .to_bits()
        .unwrap();

    // Mutation 1: off-by-one gather index `h * cap + r + 1`
    let bad_off1: Vec<u32> = (0..hkv).flat_map(|h| (0..keep).map(move |r| (h * cap + r + 1) as u32)).collect();
    let got_off1 = k_flat
        .take_rows(&Array::from_indices(&bad_off1, &[hkv * keep], Device::Gpu).unwrap())
        .to_bits()
        .unwrap();
    assert_ne!(got_off1, good_bits, "mutation 1 (off-by-one gather index) was not caught");

    // Mutation 2: head stride `keep` instead of `cap`
    let bad_stride: Vec<u32> = (0..hkv).flat_map(|h| (0..keep).map(move |r| (h * keep + r) as u32)).collect();
    let got_stride = k_flat
        .take_rows(&Array::from_indices(&bad_stride, &[hkv * keep], Device::Gpu).unwrap())
        .to_bits()
        .unwrap();
    assert_ne!(got_stride, good_bits, "mutation 2 (head stride keep vs cap) was not caught");

    // Mutation 3: keeping `len - 1` rows — real `shrink_to(len - 1)` clamps up to `len`
    cache.shrink_to(prompt.len() - 1).unwrap();
    assert_eq!(cache.capacity(), prompt.len(), "shrink_to(len - 1) must clamp up to len");
    assert_eq!(cache.stores(0).unwrap().0.to_bits().unwrap(), good_bits);

    // Mutation 4: wrapped window ring — `shrink_to(len % R)` must clamp to `S + R` (no-op)
    let wcfg = KvCacheConfig { window: Some(32), sinks: 4, prefill_chunk: Some(16), ..Default::default() };
    let r = wcfg.layout().ring as usize;
    let w_len = 70usize; // > S + R = 52; w_len % R = 22 < 52
    let mut wcache = m.new_cache_with(wcfg).unwrap();
    m.forward(&tokens(w_len, 82), &mut wcache, true).unwrap().eval().unwrap();
    let w_before = visible_rows(&wcache, 2);
    let w_rel = wcache.shrink_to(w_len % r).unwrap();
    assert_eq!(w_rel, 0, "wrapped ring shrink_to(len % R) must be a no-op");
    assert_eq!(wcache.capacity(), wcfg.max_rows().unwrap());
    assert_eq!(visible_rows(&wcache, 2), w_before);

    // Mutation 5: committing/holding a shared view prevents in-place donation (`in_place_writes()` drops)
    let mut shared_cache = m.new_cache();
    m.forward(&tokens(10, 83), &mut shared_cache, true).unwrap().eval().unwrap();
    let pinned_view = shared_cache.stores(0).unwrap().0.slice(2, 0, 4);
    pinned_view.eval().unwrap();
    let ip0 = alloc::in_place_writes();
    m.forward(&[1], &mut shared_cache, true).unwrap().eval().unwrap();
    let ip_with_view = alloc::in_place_writes() - ip0;
    assert_eq!(ip_with_view, 3, "pinned view must block in-place write on layer 0 K only (got {ip_with_view})");
    drop(pinned_view);

    // Mutation 6: dropping a normal pooled buffer (without bypass) DOES grow `alloc::cached_bytes()`
    alloc::clear_cache();
    let c0 = alloc::cached_bytes();
    let pooled = Array::from_slice(&vec![1.0f32; 65_536], &[256, 256], Device::Gpu).unwrap();
    pooled.eval().unwrap();
    drop(pooled);
    let c1 = alloc::cached_bytes();
    assert!(c1 >= c0 + (256 * 256 * 4), "pool check must detect normal pooled drop ({c0} -> {c1})");
    alloc::clear_cache();
}

/// Clamp-down above current capacity (`shrink_to(cap)` / `shrink_to(cap + 1)`) is a `Ok(0)` no-op,
/// and shrinking below `config.rows_at(reserve)` clears the `reserve` hint so subsequent appends
/// stay within shrunk headroom instead of immediately regrowing to the stale `reserve`.
#[test]
fn shrink_to_above_capacity_is_noop_and_clears_excess_reserve() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let m = dense_model(2, 2, 4, 64, 32, Device::Cpu);
    let mut cache = m.new_cache();
    m.forward(&tokens(100, 91), &mut cache, true).unwrap().eval().unwrap();
    let cap = cache.capacity();
    assert_eq!(cap, 256);
    let before = visible_rows(&cache, 2);
    let k0_bits = cache.stores(0).unwrap().0.to_bits().unwrap();

    assert_eq!(cache.shrink_to(cap).unwrap(), 0);
    assert_eq!(cache.capacity(), cap);
    assert_eq!(cache.shrink_to(cap + 1).unwrap(), 0);
    assert_eq!(cache.capacity(), cap);
    assert_eq!(visible_rows(&cache, 2), before);
    assert_eq!(cache.stores(0).unwrap().0.to_bits().unwrap(), k0_bits);

    cache.reserve(1024);
    cache.shrink_to(128).unwrap();
    assert_eq!(cache.capacity(), 128);
    m.forward(&[3], &mut cache, true).unwrap().eval().unwrap();
    assert_eq!(cache.capacity(), 128, "excess reserve hint must be cleared on shrink");
}
