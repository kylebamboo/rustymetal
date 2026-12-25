#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Measured memory of a hybrid model's cache (KV rows of the attention layers plus the linear
//! layers' constant-size states) against `LlamaModel::kv_estimate`, on a synthetic model whose
//! recurrent states dominate (16 value heads of 128 x 128 f32: 1 MiB of S per linear layer).
//!
//! The tests read the process-wide live-byte counters, so they run one at a time.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustymetal::nn::{Config, KvCache, LlamaModel, Weights};
use rustymetal::{Array, Device, alloc};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const V: usize = 96;
const PAGE: usize = 16 << 10;
/// L L L F, twice (Qwen3.5's pattern).
const KINDS: [bool; 8] = [true, true, true, false, true, true, true, false];
const D: usize = 64;
const F: usize = 64;
/// attention: 8 heads (and KV heads) of 128
const H: usize = 8;
const HD: usize = 128;
/// linear: 4 key heads, 16 value heads, 128 x 128, kernel 4
const HK: usize = 4;
const HV: usize = 16;
const DK: usize = 128;
const DV: usize = 128;
const KC: usize = 4;

fn model_on(dev: Device) -> LlamaModel {
    let mut r = Rng::new(3);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, dt: Dtype| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    let bf = Dtype::BF16;
    let c = 2 * HK * DK + HV * DV;
    let s = 1.0 / (D as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, bf);
    for (i, &lin) in KINDS.iter().enumerate() {
        let p = format!("model.layers.{i}");
        if lin {
            let l = format!("{p}.linear_attn");
            for (n, o) in [("in_proj_qkv", c), ("in_proj_z", HV * DV), ("in_proj_b", HV), ("in_proj_a", HV)] {
                add(format!("{l}.{n}.weight"), &[o, D], s, bf);
            }
            add(format!("{l}.conv1d.weight"), &[c, 1, KC], 0.8, bf);
            add(format!("{l}.dt_bias"), &[HV], 1.0, bf);
            add(format!("{l}.A_log"), &[HV], 2.0, Dtype::F32);
            add(format!("{l}.norm.weight"), &[DV], 1.5, Dtype::F32);
            add(format!("{l}.out_proj.weight"), &[D, HV * DV], 0.05, bf);
        } else {
            for (n, o, k) in [("q_proj", 2 * H * HD, D), ("k_proj", H * HD, D), ("v_proj", H * HD, D), ("o_proj", D, H * HD)] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
            }
            for n in ["q_norm", "k_norm"] {
                add(format!("{p}.self_attn.{n}.weight"), &[HD], 0.3, bf);
            }
        }
        for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[D], 0.3, bf);
        }
    }
    add("model.norm.weight".into(), &[D], 0.3, bf);
    let kinds: Vec<&str> = KINDS.iter().map(|&l| if l { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    let json = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},"num_key_value_heads":{H},
        "head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":true,"attn_output_gate":true,
        "layer_types":[{}],"linear_conv_kernel_dim":{KC},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
        "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "rope_parameters":{{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25}}}}"#,
        KINDS.len(),
        kinds.join(",")
    );
    let config = Config::from_json(&rustymetal::json::parse_bytes(json.as_bytes()).unwrap()).unwrap();
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Live bytes allocated at the peak of `f`, beyond those live before it.
fn peak_of(f: impl FnOnce()) -> usize {
    let live = alloc::live_bytes();
    alloc::reset_peak();
    f();
    (alloc::peak_bytes() - live) as usize
}

/// Evaluate `y` and everything the cache holds (as a chunked call does after each chunk).
fn eval_with_cache(y: &Array, cache: &KvCache) {
    let mut roots = vec![y];
    let states: Vec<&Array> = (0..KINDS.len()).filter_map(|i| cache.linear_state(i)).flat_map(|s| [&s.conv, &s.s]).collect();
    roots.extend(states);
    roots.extend((0..KINDS.len()).filter_map(|i| cache.stores(i)).flat_map(|(k, v)| [k, v]));
    rustymetal::eval(&roots).unwrap();
}

/// The linear layers' states, page-rounded as allocated: per layer the conv window and S. After
/// a decode step S shares its buffer with that step's output row (`decoded`); after a multi-token
/// call it is a copy of its own.
fn state_bytes(decoded: bool) -> usize {
    let page = |b: usize| b.div_ceil(PAGE) * PAGE;
    let linear = KINDS.iter().filter(|&&l| l).count();
    let s = HV * DV * DK * 4 + if decoded { HV * DV * 4 } else { 0 };
    linear * (page((KC - 1) * (2 * HK * DK + HV * DV) * 2) + page(s))
}

fn modes() -> [(&'static str, KvCacheConfig); 3] {
    [
        ("full", KvCacheConfig { prefill_chunk: Some(16), ..Default::default() }),
        ("window 64 + 2 sinks", KvCacheConfig { window: Some(64), sinks: 2, prefill_chunk: Some(16), ..Default::default() }),
        ("q8", KvCacheConfig { quant: Some(KvQuant::Q8), prefill_chunk: Some(16), ..Default::default() }),
    ]
}

/// What a cache holds after a prompt and decode steps, measured as the live bytes it keeps
/// (allocated while it filled, still alive after the outputs are dropped), equals the estimate's
/// stored bytes, under either `KvUse`: the attention layers' KV rows plus the constant-size
/// linear states (6.3 MiB here; a cache built without them would be that much smaller).
#[test]
fn stored_kv_and_states_equal_the_estimate() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let m = model();
    for (name, cfg) in modes() {
        let (prompt, context) = (100, 110);
        m.forward(&tokens(prompt, 1), &mut m.new_cache_with(cfg).unwrap(), true).unwrap().eval().unwrap(); // warm up
        let live0 = alloc::live_bytes();
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&tokens(prompt, 1), &mut cache, true).unwrap().eval().unwrap();
        for t in tokens(context - prompt, 2) {
            m.forward(&[t], &mut cache, true).unwrap().eval().unwrap();
        }
        let held = (alloc::live_bytes() - live0) as usize;
        assert_eq!(held, cache.bytes(), "{name}: KvCache::bytes != the buffers the cache holds");
        let states = state_bytes(true);
        assert!(states >= 6 << 20, "the states dominate: {states}");
        for usage in [KvUse::PromptThenDecode, KvUse::MultiTurn] {
            let est = m.kv_estimate(prompt, context, &cfg, usage);
            eprintln!("{name} {usage:?}: held {held}, estimated stored {} (states {states}, KV {})", est.bytes, est.bytes - states);
            assert_eq!(held, est.bytes, "{name} {usage:?}: live bytes the cache holds != estimated stored bytes");
            assert!(est.peak_bytes >= held, "{name} {usage:?}: peak estimate below the stored bytes");
        }
        drop(cache);
    }
}

/// A chunked call holds the pre-call linear states until it ends (its rollback point). The same
/// tokens as one chunked call and as separate unchunked calls (no checkpoint; their outputs kept
/// alike, and every cache array evaluated after each part, as the chunked call does) differ at
/// their peaks by that hold (plus, in window mode, the saved ring rows), within the
/// `KvUse::MultiTurn` estimate's checkpoint bytes, which count the states; `PromptThenDecode`
/// (no later chunked call: the first call starts from no states) counts none of them. Measured
/// in full and Q8 modes: exactly the states, 6.2 MiB, and the separate calls with the pre-call
/// states held by hand peak at the chunked call's bytes.
#[test]
fn chunked_call_state_copies_are_in_the_estimate() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let m = model();
    for (name, cfg) in modes() {
        let (prefix, call) = (tokens(70, 1), tokens(48, 2));
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        m.forward(&call, &mut filled(), false).unwrap().eval().unwrap(); // warm the plan caches
        let mut cache = filled();
        let one = peak_of(|| m.forward(&call, &mut cache, false).unwrap().eval().unwrap());
        // the same tokens as separate unchunked calls, optionally holding the pre-call states
        // by hand (as the chunked call's checkpoint does)
        let separate = |hold: bool| {
            let mut split: KvCache = filled();
            let held: Vec<_> = if hold { (0..KINDS.len()).filter_map(|i| split.linear_state(i).cloned()).collect() } else { vec![] };
            let p = peak_of(|| {
                let mut outs = vec![];
                for part in call.chunks(16) {
                    let y = m.forward(part, &mut split, false).unwrap();
                    eval_with_cache(&y, &split);
                    outs.push(y);
                }
            });
            drop(held);
            p
        };
        let (parts, by_hand) = (separate(false), separate(true));
        let context = prefix.len() + call.len() + 1;
        let est = m.kv_estimate(prefix.len(), context, &cfg, KvUse::MultiTurn);
        let first = m.kv_estimate(prefix.len(), context, &cfg, KvUse::PromptThenDecode);
        let states = state_bytes(false);
        assert_eq!(first.checkpoint_bytes, 0, "{name}: PromptThenDecode holds no rollback copies");
        assert!(est.checkpoint_bytes >= state_bytes(true), "{name}: MultiTurn's checkpoint must count the states");
        eprintln!(
            "{name}: chunked call peak {one}; separate calls {parts}, holding the pre-call states {by_hand}; states {states}; chunked - separate {}; estimated checkpoint {}",
            one as isize - parts as isize,
            est.checkpoint_bytes
        );
        // held states add to every moment after the first part (before it they are the cache's
        // own): exactly the states when the peak comes later, less when the first part peaks
        assert!(by_hand - parts <= states, "{name}: holding the states added more than the states");
        if cfg.window.is_none() {
            assert_eq!((one, by_hand - parts), (by_hand, states), "{name}: the chunked call holds exactly the pre-call states");
        } else {
            // and the saved ring rows on top
            assert!(one >= by_hand, "{name}: chunked call {one} below the separate calls holding the states {by_hand}");
        }
        assert!(one <= parts + est.checkpoint_bytes, "{name}: chunked call peak {one} above separate calls {parts} + estimated checkpoint {}", est.checkpoint_bytes);
    }
}

/// Review finding: after an unchunked multi-token forward the new linear states (a copy of the
/// conv input's last rows, a copy of S) were not inputs of the logits, so `forward(..).eval()`
/// left them pending, pinning every linear layer's conv input [K-1+T, C] and `[S | y]` buffer
/// until the next call (GiBs at a 32k prompt on the 9B). `forward` now evaluates them with the
/// logits: after an unchunked prefill the live bytes are exactly the cache's buffers
/// (`KvCache::bytes`, page-rounded) plus the logits.
#[test]
fn unchunked_prefill_leaves_only_the_cache_and_the_logits() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let m = model();
    let prompt = tokens(300, 1);
    m.forward(&prompt, &mut m.new_cache(), true).unwrap().eval().unwrap(); // warm up
    let live0 = alloc::live_bytes();
    let mut cache = m.new_cache();
    let y = m.forward(&prompt, &mut cache, true).unwrap();
    y.eval().unwrap();
    let held = (alloc::live_bytes() - live0) as usize;
    let logits = (V * 2).div_ceil(PAGE) * PAGE;
    let states = state_bytes(false);
    eprintln!("unchunked prefill: held {held} = cache {} + logits {logits} (states {states})", cache.bytes());
    assert_eq!(held, cache.bytes() + logits, "pending state graphs pinned extra buffers");
    assert!(cache.bytes() >= states, "the states are in KvCache::bytes");
    assert!(m.kv_estimate(300, 300, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes >= cache.bytes());
}

fn model() -> LlamaModel {
    model_on(Device::Gpu)
}

/// Review findings (round 3): a chunked hybrid call took a second, nested checkpoint per chunk
/// (each chunk is a multi-token call), and the estimate did not count the checkpoint a later
/// UNCHUNKED multi-token hybrid call takes. A checkpoint holds the cache's pre-call linear states
/// and, on the CPU in window mode, its whole KV stores: those bytes, read from the cache before the
/// call (every array a page-rounded buffer), must be within the `MultiTurn` checkpoint estimate
/// and close to it, on the GPU and the CPU, full and window. Exactly one checkpoint is taken per
/// call, unchunked or chunked. And measured: a chunked call's peak above the same parts as
/// separate calls (each its own one-chunk call) is within the estimate.
#[test]
fn hybrid_call_checkpoints_are_single_and_within_the_estimate() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use rustymetal::kvcache::checkpoints_taken;
    let _g = serial();
    let window = KvCacheConfig { window: Some(64), sinks: 2, prefill_chunk: Some(16), ..Default::default() };
    let cases = [
        (Device::Gpu, "full", KvCacheConfig::default()),
        (Device::Cpu, "full", KvCacheConfig::default()),
        (Device::Gpu, "window 64 + 2 sinks", window),
        (Device::Cpu, "window 64 + 2 sinks", window),
    ];
    let page = |b: usize| b.div_ceil(PAGE) * PAGE;
    for (dev, name, cfg) in cases {
        let m = model_on(dev);
        let (prefix, call) = (tokens(70, 1), tokens(48, 2));
        let filled = || {
            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            cache
        };
        // an unchunked later call (shorter than a chunk), the last of the context: no later
        // chunked call in this estimate, so only the unchunked call's checkpoint is counted
        let short = &call[..8];
        let est_short = m.kv_estimate(prefix.len(), prefix.len() + short.len() + 1, &cfg, KvUse::MultiTurn);
        let mut cache = filled();
        let kv: usize = (0..KINDS.len()).filter_map(|i| cache.stores(i)).map(|(k, v)| page(k.size() * 2) + page(v.size() * 2)).sum();
        let states = cache.bytes() - kv;
        let held = states + if dev == Device::Cpu && cfg.window.is_some() { kv } else { 0 };
        let n0 = checkpoints_taken();
        m.forward(short, &mut cache, false).unwrap().eval().unwrap();
        assert_eq!(checkpoints_taken() - n0, 1, "{dev:?} {name}: checkpoints of an unchunked call");
        let mut decode = filled();
        let n0 = checkpoints_taken();
        m.forward(&short[..1], &mut decode, true).unwrap().eval().unwrap();
        assert_eq!(checkpoints_taken() - n0, 0, "{dev:?} {name}: a decode step takes no checkpoint");
        eprintln!("{dev:?} {name}: an unchunked call's checkpoint holds {held} (states {states}), estimated {}", est_short.checkpoint_bytes);
        assert!(held <= est_short.checkpoint_bytes, "{dev:?} {name}: {held} > estimate {}", est_short.checkpoint_bytes);
        assert!(held as f64 >= 0.9 * est_short.checkpoint_bytes as f64, "{dev:?} {name}: {held} far below the estimate {}", est_short.checkpoint_bytes);
        if cfg.window.is_none() {
            continue; // (full mode's chunked call: chunked_call_state_copies_are_in_the_estimate)
        }
        let est = m.kv_estimate(prefix.len(), prefix.len() + call.len() + 1, &cfg, KvUse::MultiTurn);
        let mut cache = filled();
        let n0 = checkpoints_taken();
        let one = peak_of(|| m.forward(&call, &mut cache, false).unwrap().eval().unwrap());
        assert_eq!(checkpoints_taken() - n0, 1, "{dev:?} {name}: checkpoints of a chunked call");
        let mut split = filled();
        let parts = peak_of(|| {
            let mut outs = vec![];
            for part in call.chunks(16) {
                let y = m.forward(part, &mut split, false).unwrap();
                eval_with_cache(&y, &split);
                outs.push(y);
            }
        });
        let extra = one as isize - parts as isize;
        eprintln!("{dev:?} {name}: chunked call {one}, the same parts as separate calls {parts}: {extra} more, estimated {}", est.checkpoint_bytes);
        assert!(extra <= est.checkpoint_bytes as isize, "{dev:?} {name}: chunked call holds {extra} > estimate {}", est.checkpoint_bytes);
    }
}

/// Inkling 2 GPU `MultiTurn` short wrapped one-chunk `KvEstimate::checkpoint_bytes`, live owned
/// byte return to baseline, and exclusive write donation across 1-run and 2-run seam wraps.
#[test]
fn inkling2_swa_short_wrapped_checkpoint_memory_donation_and_estimate() {
    use rustymetal::inkling2::{
        Inkling2AttnKind, Inkling2Config, Inkling2Extra, Inkling2Layer, Inkling2Moe, ShortConvWeight,
    };
    use rustymetal::kvcache::swa_ring_rows;
    use rustymetal::moe::Experts;
    use rustymetal::nn::{Linear, Projections};

    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();

    let dev = Device::Gpu;
    let (d, h, hkv, hd, e, k, im, v, swa_w, k_conv, n_layers) = (8usize, 2, 2, 4, 4, 2, 4, 16, 4, 4, 2);
    let mk_arr = |seed: u64, sh: &[usize]| -> Array {
        let mut r = Rng::new(seed);
        let vals: Vec<f32> = (0..sh.iter().product::<usize>()).map(|_| r.uniform(-0.2, 0.2)).collect();
        Array::from_slice(&vals, sh, dev).unwrap()
    };
    let mk_lin = |s: u64, o: usize, i: usize| Linear::Dense { w: mk_arr(s, &[o, i]), bias: None };
    let mk_exps = |s: u64, no: usize, ni: usize| Experts::Dense { w: mk_arr(s, &[e, no, ni]) };
    let base_cfg = Config {
        hidden_size: d, num_layers: 0, num_heads: h, num_kv_heads: hkv, head_dim: hd, intermediate_size: im,
        vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 10000.0, rope_scaling: rustymetal::rope::Scaling::None,
        tie_word_embeddings: Some(true), quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let map = std::collections::HashMap::from([
        ("model.embed_tokens.weight".into(), mk_arr(1, &[v, d])),
        ("model.norm.weight".into(), Array::from_slice(&vec![1.0; d], &[d], dev).unwrap()),
    ]);
    let mut m = LlamaModel::from_weights(base_cfg, &Weights::from_arrays(map), dev).unwrap();
    m.config.num_layers = n_layers;
    let mk_norm = || { let mut n = m.norm.clone(); n.weight = Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(); n };
    let sc_w = |seed: u64| ShortConvWeight::from_weight(&mk_arr(seed, &[d, k_conv])).unwrap();
    let layers: Vec<Inkling2Layer> = (0..n_layers).map(|l| {
        let s = 30 + (l as u64) * 20;
        Inkling2Layer {
            kind: Inkling2AttnKind::Swa { norm: mk_norm() },
            q_rel_sink_gate: Projections::new(vec![mk_lin(s, d, d), mk_lin(s + 1, 8, d), mk_lin(s + 2, 2, d), mk_lin(s + 3, d, d)]).unwrap(),
            k_proj: mk_lin(s + 4, d, d), v_proj: mk_lin(s + 5, d, d), o_proj: mk_lin(s + 6, d, d),
            q_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(), rel_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
            rel_bias_padded: mk_arr(s + 7, &[5, 4]), k_conv: sc_w(s + 8), v_conv: sc_w(s + 9), attn_post_conv: sc_w(s + 10), ffn_post_conv: sc_w(s + 11),
            attn_res_query: None, ffn_res_query: mk_arr(s + 12, &[1, d]), ffn_norm: mk_norm(),
            moe: Inkling2Moe { router: mk_lin(s + 13, e, d), exp_probs_b: None, gate_up: mk_exps(s + 14, 2 * im, d), down: mk_exps(s + 15, d, im), top_k: k, intermediate_size: im, situ_beta: 1.0, situ_linear_beta: 0.5, route_scale: 1.0 },
        }
    }).collect();
    m.inkling2 = Some(Box::new(Inkling2Extra {
        config: Inkling2Config {
            vocab_size_unpadded: v, is_swa: vec![true; n_layers], sliding_window: swa_w, relative_length: 4, relative_extent: 4,
            qk_clip: 8.0, relative_clip: 8.0, log_scale_floor: 4, log_scale_alpha: 0.1, shortconv_l_cache: k_conv,
            attn_res_block_size: 1, situ_beta: 1.0, situ_linear_beta: 0.5, route_scale: 1.0, final_logit_softcapping: 0.0,
            loop_cfg: None,
        },
        tok_norm: mk_norm(), unit_d: Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(),
        unit_hd: Array::from_slice(&vec![1.0; hd], &[hd], dev).unwrap(), output_res_query: mk_arr(90, &[1, d]),
        layers, loop_layers: Vec::new(),
    }));

    // 1. Corrected Inkling 2 GPU MultiTurn `KvEstimate::checkpoint_bytes` bound (including short wrapped 1-chunk & missing chunk).
    let page = |b: usize| b.max(1).div_ceil(PAGE) * PAGE;
    let conv_buf = page((k_conv - 1) * (4 * d) * 4);
    let conv_total = n_layers * conv_buf;
    let cfg_c = KvCacheConfig { prefill_chunk: Some(1024), ..Default::default() };
    let ring = swa_ring_rows(swa_w, cfg_c.prefill_chunk);
    let expected_5 = n_layers * page(2 * hkv * hd * 2 * 5);
    let est_short = m.kv_estimate(ring, ring + 5, &cfg_c, KvUse::MultiTurn);
    assert_eq!(est_short.checkpoint_bytes, conv_total + expected_5, "short wrapped 1-chunk MultiTurn");
    let est_no_chunk = m.kv_estimate(ring, ring + 5, &KvCacheConfig::default(), KvUse::MultiTurn);
    assert_eq!(est_no_chunk.checkpoint_bytes, conv_total + expected_5, "short wrapped MultiTurn without configured chunk");
    let est_prewrap = m.kv_estimate(64, ring, &cfg_c, KvUse::MultiTurn);
    assert_eq!(est_prewrap.checkpoint_bytes, conv_total, "pre-wrap has no SWA row save");
    let est_ptd_chunked = m.kv_estimate(ring, ring + 5, &cfg_c, KvUse::PromptThenDecode);
    assert_eq!(est_ptd_chunked.checkpoint_bytes, conv_total, "PromptThenDecode chunked prompt holds conv only (no SWA save)");
    let est_ptd = m.kv_estimate(ring, ring + 5, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert_eq!(est_ptd.checkpoint_bytes, 0, "PromptThenDecode unchunked holds no rollback copies");
    // 2. Real wrapped Inkling 2 GPU forward (serial under TELEMETRY_LOCK): exact owned_bytes delta,
    //    0 extra command buffers vs pre-wrap, exclusive write donation, and baseline return on Drop/abort.
    let toks = |n: usize, seed: usize| -> Vec<u32> { (0..n).map(|i| ((i * 7 + seed) % v) as u32).collect() };
    let bad_toks = [0u32, 0, 0, 0, v as u32];
    {
        let mut warm = m.new_cache_with(cfg_c).unwrap();
        m.forward(&toks(ring, 1), &mut warm, true).unwrap().eval().unwrap();
        m.forward(&toks(5, 2), &mut warm, true).unwrap().eval().unwrap();
    }
    let mut cache = m.new_cache_with(cfg_c).unwrap();
    m.forward(&toks(ring - 5, 3), &mut cache, true).unwrap().eval().unwrap();
    // Pre-wrap abort: 0 SWA rows saved -> 0 owned_bytes delta, 0 CBs, exact baseline return.
    let (own_pa, cb_pa) = (alloc::owned_bytes(), alloc::command_buffers());
    alloc::reset_peak();
    assert!(m.forward(&bad_toks, &mut cache, true).is_err());
    assert_eq!((alloc::peak_owned_bytes() - own_pa, alloc::owned_bytes(), alloc::command_buffers() - cb_pa), (0, own_pa, 0));
    assert_eq!(cache.len(), ring - 5);

    let (own_pre, ip0, cb0) = (alloc::owned_bytes(), alloc::in_place_writes(), alloc::command_buffers());
    alloc::reset_peak();
    let y_pre = m.forward(&toks(5, 4), &mut cache, true).unwrap();
    y_pre.eval().unwrap();
    let cb_pre = alloc::command_buffers() - cb0;
    let pre_peak = (alloc::peak_owned_bytes() - own_pre) as usize;
    assert!(alloc::in_place_writes() - ip0 >= 2 * n_layers, "pre-wrap forward must donate KV stores");
    drop(y_pre);
    assert_eq!(alloc::owned_bytes(), own_pre, "pre-wrap forward must return owned_bytes to baseline");
    assert_eq!(cache.len(), ring);

    // 1-run wrapped abort (len = ring, t = 5): host UMA snapshot allocates exact sum(bucket(...)) and returns to baseline.
    let (own_a1, ip_a1) = (alloc::owned_bytes(), alloc::in_place_writes());
    alloc::reset_peak();
    assert!(m.forward(&bad_toks, &mut cache, true).is_err());
    assert_eq!((alloc::peak_owned_bytes() - own_a1) as usize, expected_5, "wrapped 1-run snapshot peak must equal sum(bucket(...))");
    assert_eq!(alloc::owned_bytes(), own_a1, "wrapped 1-run abort must return owned_bytes to baseline");
    assert!(alloc::in_place_writes() - ip_a1 >= 2 * n_layers, "wrapped 1-run rollback must donate KV stores");
    assert_eq!(cache.len(), ring);

    // 1-run wrapped call (len = ring -> ring + 5): host UMA snapshot submits 0 extra CBs vs pre-wrap.
    let (own_w1, ip1, cb1) = (alloc::owned_bytes(), alloc::in_place_writes(), alloc::command_buffers());
    alloc::reset_peak();
    let y_w1 = m.forward(&toks(5, 5), &mut cache, true).unwrap();
    y_w1.eval().unwrap();
    let cb_w1 = alloc::command_buffers() - cb1;
    let w1_peak = (alloc::peak_owned_bytes() - own_w1) as usize;
    assert_eq!(cb_w1, cb_pre, "wrapped 1-run host-snapshot forward must submit 0 extra CBs vs pre-wrap");
    assert!(alloc::in_place_writes() - ip1 >= 2 * n_layers, "wrapped 1-run forward must keep exclusive write donation");
    drop(y_w1);
    assert_eq!(alloc::owned_bytes(), own_w1, "wrapped 1-run forward must return owned_bytes to baseline");
    assert!(w1_peak.saturating_sub(pre_peak) <= est_short.checkpoint_bytes, "wrapped delta {} > estimate {}", w1_peak.saturating_sub(pre_peak), est_short.checkpoint_bytes);

    // Advance to 2-run seam (len = 2 * ring - 2), then verify exact snapshot delta on abort and 0 extra CBs on forward.
    let rem = 2 * ring - 2 - cache.len();
    m.forward(&toks(rem, 6), &mut cache, true).unwrap().eval().unwrap();
    assert_eq!(cache.len(), 2 * ring - 2);
    let (own_a2, ip_a2) = (alloc::owned_bytes(), alloc::in_place_writes());
    alloc::reset_peak();
    assert!(m.forward(&bad_toks, &mut cache, true).is_err());
    assert_eq!((alloc::peak_owned_bytes() - own_a2) as usize, expected_5, "wrapped 2-run seam snapshot peak must equal sum(bucket(...))");
    assert_eq!(alloc::owned_bytes(), own_a2, "wrapped 2-run seam abort must return owned_bytes to baseline");
    assert!(alloc::in_place_writes() - ip_a2 >= 2 * n_layers, "wrapped 2-run seam rollback must donate KV stores");
    assert_eq!(cache.len(), 2 * ring - 2);

    let (own_w2, ip2, cb2) = (alloc::owned_bytes(), alloc::in_place_writes(), alloc::command_buffers());
    let y_w2 = m.forward(&toks(5, 7), &mut cache, true).unwrap();
    y_w2.eval().unwrap();
    assert_eq!(alloc::command_buffers() - cb2, cb_pre, "wrapped 2-run seam host-snapshot forward must submit 0 extra CBs vs pre-wrap");
    assert!(alloc::in_place_writes() - ip2 >= 2 * n_layers, "wrapped 2-run seam forward must keep exclusive write donation");
    drop(y_w2);
    assert_eq!(alloc::owned_bytes(), own_w2, "wrapped 2-run seam forward must return owned_bytes to baseline");

    // 3. Multi-page bucketing check at Inkling 2 Mini scale (40 SWA + 8 global, hkv=8, hd=128, W=2048, M=5 -> 20480 B -> 32 KiB/layer).
    m.config.num_kv_heads = 8;
    m.config.head_dim = 128;
    m.config.hidden_size = 2048;
    let ink = m.inkling2.as_mut().unwrap();
    ink.config.sliding_window = 2048;
    ink.config.is_swa = (0..48).map(|i| i < 40).collect();
    let mini_ring = swa_ring_rows(2048, cfg_c.prefill_chunk);
    let mini_conv = 48 * page((k_conv - 1) * ink.config.sconv_channels(&m.config) * 4);
    let mini_5 = 40 * page(2 * 8 * 128 * 2 * 5);
    assert_eq!(mini_5, 40 * 2 * PAGE);
    assert_eq!(m.kv_estimate(mini_ring, mini_ring + 5, &cfg_c, KvUse::MultiTurn).checkpoint_bytes, mini_conv + mini_5);
    assert_eq!(m.kv_estimate(mini_ring, mini_ring + 5, &KvCacheConfig::default(), KvUse::MultiTurn).checkpoint_bytes, mini_conv + mini_5);
    // Long multi-chunk call keeps max(existing SWA rollback term, one_chunk).
    let cfg_small = KvCacheConfig { prefill_chunk: Some(16), ..Default::default() };
    let mini_ring_s = swa_ring_rows(2048, cfg_small.prefill_chunk);
    let long_est = m.kv_estimate(mini_ring_s, mini_ring_s + 200, &cfg_small, KvUse::MultiTurn);
    let one_chunk_16 = 40 * page(2 * 8 * 128 * 2 * 16);
    assert!(long_est.checkpoint_bytes > mini_conv + one_chunk_16);
}
