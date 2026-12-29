#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Acceptance tests for Slice 3a `serve-radix-trunk-mma`:
//! - Split-K Radix-Trunk MMA (`t1_attn_radix_trunk_mm` + `seg` + `merge`, `D in {64, 128, 256}`,
//!   `Q in {F16, F32}`, native-`F16` KV) parity (`check_close`, `4e-3` abs/rel) vs Exact & unshared T1
//! - Production `nn::batch_decode` mixed-batch & unequal speculative span dispatch proof
//! - Raw-bit `0x7fc00000` / `0x7e00` NaN propagation, invisible future poison immunity, and
//!   independent `reference::ops` base-`e` merge oracle
//! - `ExecMode::Exact` `0-ULP` (`to_bits()`) at unaligned seam `trunk_len = 513` and fallback controls
//! - 8-slot deduplication, zero-leak `live_bytes` proof, trunk immutability, and full split-KV lifecycle

use reference::{math as ref_math, ops as ref_ops, rng::Rng};
use rustymetal::alloc;
use rustymetal::kvcache::{KvCache, KvCacheConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, AttnImpl, AttnMask, Device, Dtype, ExecMode, radix_trunk_stats_snapshot};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

mod edge_cases;

pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{label}: non-finite at {i}: got={g} want={w}");
        let diff = (g - w).abs();
        let lim = abs_tol.max(rel_tol * w.abs());
        if diff > worst.0 {
            worst = (diff, i, g, w);
        }
        assert!(diff <= lim, "{label}: elem {i} got={g} want={w} diff={diff} > lim={lim}");
    }
    let _ = worst;
}

pub(crate) fn synth_model(
    layers: usize,
    head_dim: usize,
    h: usize,
    hkv: usize,
    weight_dt: Dtype,
    sliding_window: Option<usize>,
    seed: u64,
) -> LlamaModel {
    let dev = Device::Gpu;
    let (v, d, f) = (64, h * head_dim, h * head_dim);
    let mut r = Rng::new(seed);
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        let arr = Array::from_slice(&vals, shape, dev).unwrap().try_astype(weight_dt).unwrap();
        arr.eval().unwrap();
        w.insert(name, arr);
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.22, 0.0);
    add("model.norm.weight".into(), &[d], 0.0, 1.0);
    for i in 0..layers {
        add(format!("model.layers.{i}.input_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.post_attention_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.self_attn.q_proj.weight"), &[h * head_dim, d], 0.11, 0.0);
        add(format!("model.layers.{i}.self_attn.k_proj.weight"), &[hkv * head_dim, d], 0.11, 0.0);
        add(format!("model.layers.{i}.self_attn.v_proj.weight"), &[hkv * head_dim, d], 0.11, 0.0);
        add(format!("model.layers.{i}.self_attn.o_proj.weight"), &[d, h * head_dim], 0.11, 0.0);
        add(format!("model.layers.{i}.mlp.gate_proj.weight"), &[f, d], 0.11, 0.0);
        add(format!("model.layers.{i}.mlp.up_proj.weight"), &[f, d], 0.11, 0.0);
        add(format!("model.layers.{i}.mlp.down_proj.weight"), &[d, f], 0.11, 0.0);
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
        sliding_window,
        hybrid: None,
        moe: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
    };
    LlamaModel::from_weights(cfg, &Weights::from_arrays(w), dev).unwrap()
}

pub(crate) fn rand_arr(rng: &mut Rng, shape: &[usize], scale: f32, dt: Dtype) -> Array {
    let v: Vec<f32> = (0..shape.iter().product()).map(|_| rng.uniform(-scale, scale)).collect();
    Array::from_slice(&v, shape, Device::Gpu).unwrap().try_astype(dt).unwrap()
}

/// Helper running one synthetic `FastRadixTrunkDecodeBatch` case and checking parity against BOTH
/// `Exact` (`try_attention`) and unshared `T1` (`try_fast_flash_attention`), plus repeat determinism.
#[allow(clippy::too_many_arguments)]
fn verify_radix_trunk_case(
    rng: &mut Rng,
    q_dt: Dtype,
    d: usize,
    h: usize,
    hkv: usize,
    trunk_len: usize,
    slot_specs: &[(usize, usize)], // (m_s, tail_len_s)
    use_mma: bool,
    label: &str,
) {
    let b = slot_specs.len();
    let m_tot: usize = slot_specs.iter().map(|&(m, _)| m).sum();
    let scale = (d as f32).recip().sqrt();
    let q = rand_arr(rng, &[1, h, m_tot, d], 0.6, q_dt);
    let trunk_k = rand_arr(rng, &[1, hkv, trunk_len + 7, d], 0.6, Dtype::F16); // retained extra rows past trunk_len
    let trunk_v = rand_arr(rng, &[1, hkv, trunk_len + 7, d], 0.6, Dtype::F16);
    rustymetal::eval(&[&q, &trunk_k, &trunk_v]).unwrap();

    let mut tail_ks = Vec::with_capacity(b);
    let mut tail_vs = Vec::with_capacity(b);
    let mut meta_u32 = Vec::with_capacity(m_tot * 4);
    let mut max_tail_vis = 0u32;

    for (s, &(m_s, tail_len)) in slot_specs.iter().enumerate() {
        let cap = if tail_len == 0 { 0 } else { tail_len + 3 };
        let (tk, tv) = if cap == 0 {
            let e = Array::from_slice(&[], &[1, hkv, 0, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
            (e.clone(), e)
        } else {
            let k = rand_arr(rng, &[1, hkv, cap, d], 0.6, Dtype::F16);
            let v = rand_arr(rng, &[1, hkv, cap, d], 0.6, Dtype::F16);
            rustymetal::eval(&[&k, &v]).unwrap();
            (k, v)
        };
        tail_ks.push(tk);
        tail_vs.push(tv);
        let base_tail = tail_len.saturating_sub(m_s);
        for ti in 0..m_s {
            let k_end = trunk_len + if tail_len == 0 { 0 } else { base_tail + ti + 1 };
            max_tail_vis = max_tail_vis.max((k_end - trunk_len) as u32);
            meta_u32.extend_from_slice(&[s as u32, 0u32, k_end as u32, trunk_len as u32]);
        }
    }
    let meta = Array::from_indices(&meta_u32, &[m_tot, 4], Device::Gpu).unwrap();

    let before = radix_trunk_stats_snapshot();
    let out1 = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &trunk_k, &trunk_v, &tail_ks, &tail_vs, scale, trunk_len, max_tail_vis, use_mma,
    )
    .unwrap();
    let bits1 = out1.to_bits().unwrap();
    let after = radix_trunk_stats_snapshot();
    if use_mma {
        assert_eq!(after.0, before.0 + 1, "{label}: expected +1 MMA dispatch");
        assert!(after.1 > before.1, "{label}: expected queries_batched increase");
        if b >= 2 {
            assert!(after.2 > before.2, "{label}: expected kv_bytes_saved increase");
        }
    } else {
        assert_eq!(after.0, before.0, "{label}: non-MMA fallback must not bump dispatch counter");
    }

    // 0-ULP repeat determinism at identical schedule.
    let out2 = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &trunk_k, &trunk_v, &tail_ks, &tail_vs, scale, trunk_len, max_tail_vis, use_mma,
    )
    .unwrap();
    assert_eq!(bits1, out2.to_bits().unwrap(), "{label}: repeat determinism violated");

    let got_f32 = out1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let tk_trim = trunk_k.try_slice(2, 0, trunk_len).unwrap();
    let tv_trim = trunk_v.try_slice(2, 0, trunk_len).unwrap();

    let mut cur = 0usize;
    for (s, &(m_s, tail_len)) in slot_specs.iter().enumerate() {
        let (full_k, full_v) = if tail_len == 0 {
            (tk_trim.clone(), tv_trim.clone())
        } else {
            let k_t = tail_ks[s].try_slice(2, 0, tail_len).unwrap();
            let v_t = tail_vs[s].try_slice(2, 0, tail_len).unwrap();
            (
                Array::try_concatenate(&[&tk_trim, &k_t], 2).unwrap(),
                Array::try_concatenate(&[&tv_trim, &v_t], 2).unwrap(),
            )
        };
        let q_s = q.try_slice(2, cur, cur + m_s).unwrap();
        for ti in 0..m_s {
            let k_end = meta_u32[(cur + ti) * 4 + 2] as usize;
            let q_i = q_s.try_slice(2, ti, ti + 1).unwrap();
            let mask = AttnMask::Causal { offset: (k_end - 1) as u32, window: 0 };
            let to_row = |a: Array| a.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, 1, h * d]).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = to_row(Array::try_attention(&q_i, &full_k, &full_v, scale, mask).unwrap());
            let t1_unshared = to_row(Array::try_fast_flash_attention(&q_i, &full_k, &full_v, scale, mask).unwrap());
            let row_off = (cur + ti) * h * d;
            let got_row = &got_f32[row_off..row_off + h * d];
            check_close(got_row, &exact, 4e-3, 4e-3, &format!("{label} slot={s} ti={ti} vs Exact"));
            check_close(got_row, &t1_unshared, 4e-3, 4e-3, &format!("{label} slot={s} ti={ti} vs unshared T1"));
        }
        cur += m_s;
    }
}

#[test]
fn radix_trunk_mma_parity_dims_gqa_ragged_and_dispatch_counter() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x03ac_0de1);
    // Cover B in {2, 4, 8, 16}, trunk_len in {128, 513, 2048}, tail_len in {0, 1, 17, 64},
    // D in {64, 128, 256}, GQA in {1, 4, 8}, G = 17 (non-multiple of 8) + unequal spec spans,
    // and both F16 and F32_KVF16 queries.
    type TrunkCase = (Dtype, usize, usize, usize, usize, &'static [(usize, usize)], &'static str);
    let cases: &[TrunkCase] = &[
        (Dtype::F16, 64, 8, 1, 128, &[(1, 0), (1, 1)], "B=2 D=64 GQA=8 trunk=128 tail=0/1 F16"),
        (Dtype::F16, 128, 8, 2, 513, &[(1, 17), (1, 0), (1, 64), (1, 1)], "B=4 D=128 GQA=4 trunk=513 F16"),
        (Dtype::F32, 128, 8, 2, 513, &[(1, 17), (1, 64), (1, 1), (1, 0)], "B=4 D=128 GQA=4 trunk=513 F32_KVF16"),
        (Dtype::F16, 256, 8, 2, 128, &[(1, 1), (1, 17), (1, 0), (1, 64)], "B=4 D=256 GQA=4 trunk=128 F16"),
        (Dtype::F32, 256, 8, 2, 513, &[(1, 17), (1, 1), (1, 64), (1, 0)], "B=4 D=256 GQA=4 trunk=513 F32_KVF16"),
        (
            Dtype::F16, 64, 2, 2, 128,
            &[(3, 5), (2, 17), (2, 2), (2, 0), (2, 64), (2, 4), (2, 9), (2, 3)],
            "B=8 D=64 GQA=1 G=17 ragged unequal spec spans",
        ),
        (
            Dtype::F16, 128, 4, 1, 2048,
            &[(1, 1), (1, 17), (1, 0), (1, 64), (1, 2), (1, 3), (1, 5), (1, 8)],
            "B=8 D=128 GQA=4 trunk=2048",
        ),
        (
            Dtype::F16, 64, 2, 2, 128,
            &[
                (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
                (1, 8), (1, 9), (1, 10), (1, 11), (1, 12), (1, 13), (1, 14), (1, 17),
            ],
            "B=16 D=64 GQA=1 G=16",
        ),
    ];
    for &(q_dt, d, h, hkv, trunk_len, specs, label) in cases {
        verify_radix_trunk_case(&mut rng, q_dt, d, h, hkv, trunk_len, specs, true, label);
    }
}

#[test]
fn radix_trunk_production_gqa_mixed_batch_and_unequal_spec_spans() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (weight_dt, kv_store_dt, label) in [
        (Dtype::F16, None, "native-F16 GQA"),
        (Dtype::F32, Some(Dtype::F16), "F32-act + F16-KV (Qwen3-8B-Q6_K dtype)"),
    ] {
        let mut model_fast = synth_model(2, 128, 8, 2, weight_dt, None, 0x003a_b47c);
        model_fast.exec_mode = ExecMode::Fast;
        let mut model_exact = synth_model(2, 128, 8, 2, weight_dt, None, 0x003a_b47c);
        model_exact.exec_mode = ExecMode::Exact;

        let kv_cfg = KvCacheConfig { store_dtype: kv_store_dt, ..Default::default() };
        let trunk_a_toks: Vec<u32> = (0..136u32).map(|i| (i * 5 + 1) % 60).collect();
        let trunk_b_toks: Vec<u32> = (0..144u32).map(|i| (i * 11 + 7) % 60).collect();
        let unshared_toks: Vec<u32> = (0..32u32).map(|i| (i * 3 + 2) % 60).collect();

        let mut base_a = model_fast.new_cache_with(kv_cfg).unwrap();
        model_fast.forward(&trunk_a_toks, &mut base_a, true).unwrap().eval().unwrap();
        let pfx_a = base_a.export_shared_prefix_for_test().unwrap();

        let mut base_b = model_fast.new_cache_with(kv_cfg).unwrap();
        model_fast.forward(&trunk_b_toks, &mut base_b, true).unwrap().eval().unwrap();
        let pfx_b = base_b.export_shared_prefix_for_test().unwrap();

        let mut caches: Vec<KvCache> = (0..9).map(|_| model_fast.new_cache_with(kv_cfg).unwrap()).collect();
        for s in [0usize, 2, 5, 7] {
            caches[s].import_shared_prefix_for_test(&pfx_a).unwrap();
            assert_eq!(caches[s].shared_trunk_len(), trunk_a_toks.len());
        }
        for s in [1usize, 3, 6, 8] {
            caches[s].import_shared_prefix_for_test(&pfx_b).unwrap();
            assert_eq!(caches[s].shared_trunk_len(), trunk_b_toks.len());
        }
        model_fast.forward(&unshared_toks, &mut caches[4], true).unwrap().eval().unwrap();
        assert_eq!(caches[4].shared_trunk_len(), 0);

        let step_toks: [&[u32]; 9] = [&[9], &[12, 13], &[14, 15, 16], &[18], &[20], &[22, 23], &[25, 26, 27], &[29], &[31]];
        let before = radix_trunk_stats_snapshot();
        let mut refs: Vec<&mut KvCache> = caches.iter_mut().collect();
        let batch_logits = model_fast.forward_batch_tokens(&step_toks, &mut refs, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let after = radix_trunk_stats_snapshot();
        assert_eq!(after.0 - before.0, 4, "{label}: mixed batch must dispatch 2 groups x 2 layers");
        assert!(after.2 > before.2, "{label}: kv_bytes_saved must increase");

        // Compare every slot against unshared batched `Fast` (same GEMM schedule -> isolates
        // Radix-Trunk MMA delta <= 4e-3) and single-slot `Exact`.
        let mut unshared_caches: Vec<KvCache> = (0..9)
            .map(|s| {
                let pfx: &[u32] = if [0, 2, 5, 7].contains(&s) { &trunk_a_toks } else if [1, 3, 6, 8].contains(&s) { &trunk_b_toks } else { &unshared_toks };
                let mut c = model_fast.new_cache_with(kv_cfg).unwrap();
                model_fast.forward(pfx, &mut c, true).unwrap().eval().unwrap();
                c
            })
            .collect();
        let mut urefs: Vec<&mut KvCache> = unshared_caches.iter_mut().collect();
        let unshared_fast = model_fast.forward_batch_tokens(&step_toks, &mut urefs, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        check_close(&batch_logits, &unshared_fast, 2e-2, 2e-2, &format!("{label} mixed batch vs unshared batched Fast"));

        let vocab = model_exact.config.vocab_size;
        let mut row = 0usize;
        for (s, &toks) in step_toks.iter().enumerate() {
            let pfx: &[u32] = if [0, 2, 5, 7].contains(&s) { &trunk_a_toks } else if [1, 3, 6, 8].contains(&s) { &trunk_b_toks } else { &unshared_toks };
            let mut ref_ex = model_exact.new_cache_with(kv_cfg).unwrap();
            model_exact.forward(pfx, &mut ref_ex, true).unwrap().eval().unwrap();
            let want_ex = model_exact.forward(toks, &mut ref_ex, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let nrows = toks.len();
            check_close(&batch_logits[row * vocab..(row + nrows) * vocab], &want_ex, 6e-2, 6e-2, &format!("{label} mixed batch slot={s} vs Exact"));
            row += nrows;
        }
    }
}

/// Independent hand-written base-`e` merge oracle using ONLY `reference::ops` + `reference::math`.
pub(crate) fn reference_ops_merge_oracle(
    q: &[f32],
    k_trunk: &[f32],
    v_trunk: &[f32],
    k_tail: &[f32],
    v_tail: &[f32],
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let seg_partial = |ks: &[f32], vs: &[f32]| -> (f32, f32, Vec<f32>) {
        let n = ks.len() / d;
        let mut scores = Vec::with_capacity(n);
        let mut m = f32::NEG_INFINITY;
        for t in 0..n {
            let mut dot = 0.0f32;
            for i in 0..d {
                dot = ref_ops::fma(q[i], ks[t * d + i], dot);
            }
            let sc = ref_ops::mul(dot, scale);
            scores.push(sc);
            if sc > m {
                m = sc;
            }
        }
        let mut l = 0.0f32;
        let mut o = vec![0.0f32; d];
        for (t, &sc) in scores.iter().enumerate() {
            let p = ref_math::exp_f32(ref_ops::sub(sc, m));
            l = ref_ops::add(l, p);
            for i in 0..d {
                o[i] = ref_ops::fma(p, vs[t * d + i], o[i]);
            }
        }
        (m, l, o)
    };
    let (m0, l0, o0) = seg_partial(k_trunk, v_trunk);
    let (m1, l1, o1) = seg_partial(k_tail, v_tail);
    let m_new = if m1 > m0 { m1 } else { m0 };
    let a = if m0 == m_new { 1.0 } else { ref_math::exp_f32(ref_ops::sub(m0, m_new)) };
    let b = if m1 == m_new { 1.0 } else { ref_math::exp_f32(ref_ops::sub(m1, m_new)) };
    let l_tot = ref_ops::fma(l0, a, ref_ops::mul(l1, b));
    (0..d)
        .map(|i| {
            let o_tot = ref_ops::fma(o0[i], a, ref_ops::mul(o1[i], b));
            ref_ops::div(o_tot, l_tot)
        })
        .collect()
}

#[test]
fn radix_trunk_poison_nan_invisible_future_range_and_reference_ops_oracle() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x00de_ad3a);
    let (d, h, hkv, trunk_len, tail_len) = (64usize, 8usize, 1usize, 128usize, 17usize);
    let scale = (d as f32).recip().sqrt();

    // 1. Invisible poisoned rows past `trunk_len` (trunk capacity) and past `k_end` (future tail row)
    //    MUST NOT affect output bits (0-ULP identical to clean control).
    let q = rand_arr(&mut rng, &[1, h, 2, d], 0.5, Dtype::F32);
    let mut tk_v: Vec<f32> = (0..hkv * (trunk_len + 4) * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let mut tv_v: Vec<f32> = (0..hkv * (trunk_len + 4) * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let mut sk_v: Vec<f32> = (0..hkv * (tail_len + 4) * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let mut sv_v: Vec<f32> = (0..hkv * (tail_len + 4) * d).map(|_| rng.uniform(-0.5, 0.5)).collect();

    let clean_tk = Array::from_slice(&tk_v, &[1, hkv, trunk_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let clean_tv = Array::from_slice(&tv_v, &[1, hkv, trunk_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let clean_sk = Array::from_slice(&sk_v, &[1, hkv, tail_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let clean_sv = Array::from_slice(&sv_v, &[1, hkv, tail_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let meta = Array::from_indices(
        &[0u32, 0, (trunk_len + tail_len) as u32, trunk_len as u32, 1, 0, (trunk_len + tail_len) as u32, trunk_len as u32],
        &[2, 4],
        Device::Gpu,
    )
    .unwrap();
    let clean_bits = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &clean_tk, &clean_tv, &[clean_sk.clone(), clean_sk.clone()], &[clean_sv.clone(), clean_sv.clone()],
        scale, trunk_len, tail_len as u32, true,
    )
    .unwrap()
    .to_bits()
    .unwrap();

    // Poison invisible rows: trunk row `trunk_len` and tail row `tail_len` (both strictly >= visible end).
    tk_v[trunk_len * d] = f32::NAN;
    tv_v[trunk_len * d + 3] = f32::NAN;
    sk_v[tail_len * d] = f32::NAN;
    sv_v[tail_len * d + 5] = f32::NAN;
    let inv_tk = Array::from_slice(&tk_v, &[1, hkv, trunk_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let inv_tv = Array::from_slice(&tv_v, &[1, hkv, trunk_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let inv_sk = Array::from_slice(&sk_v, &[1, hkv, tail_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let inv_sv = Array::from_slice(&sv_v, &[1, hkv, tail_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let inv_bits = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &inv_tk, &inv_tv, &[inv_sk.clone(), inv_sk], &[inv_sv.clone(), inv_sv],
        scale, trunk_len, tail_len as u32, true,
    )
    .unwrap()
    .to_bits()
    .unwrap();
    assert_eq!(inv_bits, clean_bits, "invisible poisoned future rows must not alter output bits");

    // 2. Visible trunk K NaN -> row-wide canonical qNaN (`0x7fc00000` F32 / `0x7e00` F16).
    let mut bad_tk_v = tk_v.clone();
    bad_tk_v[17 * d + 2] = f32::NAN;
    let bad_tk = Array::from_slice(&bad_tk_v, &[1, hkv, trunk_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let trunk_nan_f32 = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &bad_tk, &clean_tv, &[clean_sk.clone(), clean_sk.clone()], &[clean_sv.clone(), clean_sv.clone()],
        scale, trunk_len, tail_len as u32, true,
    )
    .unwrap()
    .to_bits()
    .unwrap();
    assert!(trunk_nan_f32.iter().all(|&b| b == 0x7fc0_0000), "visible trunk K NaN must emit row-wide 0x7fc00000");
    let q_f16 = q.try_astype(Dtype::F16).unwrap();
    let trunk_nan_f16 = Array::try_fast_radix_trunk_decode_batch(
        &q_f16, &meta, &bad_tk, &clean_tv, &[clean_sk.clone(), clean_sk.clone()], &[clean_sv.clone(), clean_sv.clone()],
        scale, trunk_len, tail_len as u32, true,
    )
    .unwrap()
    .to_bits()
    .unwrap();
    assert!(trunk_nan_f16.iter().all(|&b| b == 0x7e00), "visible trunk K NaN (F16) must emit row-wide 0x7e00");

    // 3. Visible tail K NaN on slot 0 only -> slot 0 is 0x7fc00000, sibling slot 1 stays 100% finite!
    let mut bad_sk_v = sk_v.clone();
    bad_sk_v[3 * d + 1] = f32::NAN;
    let bad_sk = Array::from_slice(&bad_sk_v, &[1, hkv, tail_len + 4, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let tail_nan = Array::try_fast_radix_trunk_decode_batch(
        &q, &meta, &clean_tk, &clean_tv, &[bad_sk, clean_sk.clone()], &[clean_sv.clone(), clean_sv.clone()],
        scale, trunk_len, tail_len as u32, true,
    )
    .unwrap()
    .to_bits()
    .unwrap();
    assert!(tail_nan[..h * d].iter().all(|&b| b == 0x7fc0_0000), "slot 0 visible tail K NaN must emit 0x7fc00000");
    assert!(tail_nan[h * d..].iter().all(|&b| (b & 0x7fff_ffff) < 0x7f80_0000), "slot 1 must stay finite");

    // 4. All-empty visible range (`k_start == k_end`) in 2-segment fallback emits canonical qNaN.
    let empty_meta = Array::from_indices(&[0u32, 10, 10, trunk_len as u32], &[1, 4], Device::Gpu).unwrap();
    let q1 = q.try_slice(2, 0, 1).unwrap();
    let empty_bits = Array::try_fast_radix_trunk_decode_batch(
        &q1, &empty_meta, &clean_tk, &clean_tv, std::slice::from_ref(&clean_sk), std::slice::from_ref(&clean_sv),
        scale, trunk_len, 0, false,
    )
    .unwrap()
    .to_bits()
    .unwrap();
    assert!(empty_bits.iter().all(|&b| b == 0x7fc0_0000), "empty range must emit 0x7fc00000");

    // 5. F32 query magnitude beyond half range (`100_000.0`) with small F16 K stays finite on `f32_kvf16`.
    let q_big = Array::from_slice(&vec![100_000.0f32; h * 2 * d], &[1, h, 2, d], Device::Gpu).unwrap();
    let k_tiny = Array::from_slice(&vec![1e-4f32; hkv * trunk_len * d], &[1, hkv, trunk_len, d], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let v_one = Array::from_slice(&vec![1.5f32; hkv * trunk_len * d], &[1, hkv, trunk_len, d], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let empty_tail = Array::from_slice(&[], &[1, hkv, 0, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let big_meta = Array::from_indices(
        &[0u32, 0, trunk_len as u32, trunk_len as u32, 1, 0, trunk_len as u32, trunk_len as u32],
        &[2, 4],
        Device::Gpu,
    )
    .unwrap();
    let big_out = Array::try_fast_radix_trunk_decode_batch(
        &q_big, &big_meta, &k_tiny, &v_one, &[empty_tail.clone(), empty_tail], &[v_one.clone(), v_one.clone()],
        scale, trunk_len, 0, true,
    )
    .unwrap()
    .to_vec()
    .unwrap();
    assert!(big_out.iter().all(|&x| x.is_finite() && (x - 1.5).abs() < 1e-3), "f32_kvf16 must preserve F32 Q range > 65504");

    // 6. Hand-computable independent `reference::ops` base-`e` merge oracle check.
    let q_h0 = q.try_slice(1, 0, 1).unwrap().try_slice(2, 0, 1).unwrap().to_vec().unwrap();
    let kt_f32 = clean_tk.try_slice(2, 0, trunk_len).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let vt_f32 = clean_tv.try_slice(2, 0, trunk_len).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let ks_f32 = clean_sk.try_slice(2, 0, tail_len).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let vs_f32 = clean_sv.try_slice(2, 0, tail_len).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let oracle_h0 = reference_ops_merge_oracle(&q_h0, &kt_f32, &vt_f32, &ks_f32, &vs_f32, d, scale);
    let gpu_h0: Vec<f32> = clean_bits[..d].iter().map(|&b| f32::from_bits(b)).collect();
    check_close(&gpu_h0, &oracle_h0, 1e-3, 1e-3, "independent reference::ops base-e merge oracle");
}

#[test]
fn radix_trunk_exact_t2_zero_ulp_at_seam_513_and_fallback_controls() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let prefix_513: Vec<u32> = (0..513u32).map(|i| (i * 13 + 5) % 60).collect();
    let decode_5 = [7u32, 19, 29, 41, 53];

    // 1. Exact (T2) strict 0-ULP (`to_bits()`) at unaligned seam `trunk_len = 513` (Exact & Flash).
    for attn_impl in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut m = synth_model(2, 64, 4, 2, Dtype::F16, None, 0x0513_e4ac);
        m.exec_mode = ExecMode::Exact;
        m.attn_impl = attn_impl;

        let mut unshared = m.new_cache();
        m.forward(&prefix_513, &mut unshared, true).unwrap().eval().unwrap();
        let want_single = m.forward(&decode_5, &mut unshared, false).unwrap().to_bits().unwrap();

        let mut base = m.new_cache();
        m.forward(&prefix_513, &mut base, true).unwrap().eval().unwrap();
        let pfx = base.export_shared_prefix_for_test().unwrap();

        let before = radix_trunk_stats_snapshot();
        let mut shared_slot = m.new_cache();
        shared_slot.import_shared_prefix_for_test(&pfx).unwrap();
        assert_eq!(shared_slot.shared_trunk_len(), 513);
        let got_single = m.forward(&decode_5, &mut shared_slot, false).unwrap().to_bits().unwrap();
        assert_eq!(got_single, want_single, "Exact {attn_impl:?} single-slot at seam 513 must be 0-ULP");

        let mut b_slots: Vec<KvCache> = (0..8).map(|_| { let mut c = m.new_cache(); c.import_shared_prefix_for_test(&pfx).unwrap(); c }).collect();
        let toks_ref: Vec<&[u32]> = vec![&decode_5[..1]; 8];
        let mut c_refs: Vec<&mut KvCache> = b_slots.iter_mut().collect();
        let batch_bits = m.forward_batch_tokens(&toks_ref, &mut c_refs, false).unwrap().to_bits().unwrap();
        assert_eq!(radix_trunk_stats_snapshot().0, before.0, "Exact mode must never increment radix_trunk_mma_dispatches_total");
        assert_eq!(&batch_bits[..m.config.vocab_size], &want_single[..m.config.vocab_size], "Exact {attn_impl:?} batch at seam 513 must be 0-ULP");
    }

    // 2. Fallback controls keeping `radix_trunk_mma_dispatches_total` delta == 0:
    //    (a) SWA `k_start > 0` (`layer_window = 512, trunk_len = 1024`), (b) `G < 16`, (c) `B = 1`, (d) `trunk_len < 128`, (e) `BF16` KV.
    {
        let mut m_swa = synth_model(1, 64, 8, 2, Dtype::F16, Some(512), 0x0051_a512);
        m_swa.exec_mode = ExecMode::Fast;
        let swa_pfx: Vec<u32> = (0..1024u32).map(|i| (i * 3 + 1) % 60).collect();
        let mut base = m_swa.new_cache();
        m_swa.forward(&swa_pfx, &mut base, true).unwrap().eval().unwrap();
        let pfx = base.export_shared_prefix_for_test().unwrap();
        let mut slots: Vec<KvCache> = (0..4).map(|_| { let mut c = m_swa.new_cache(); c.import_shared_prefix_for_test(&pfx).unwrap(); c }).collect();
        let before = radix_trunk_stats_snapshot();
        let mut refs: Vec<&mut KvCache> = slots.iter_mut().collect();
        let got = m_swa.forward_batch_tokens(&[&[5], &[6], &[7], &[8]], &mut refs, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(radix_trunk_stats_snapshot().0, before.0, "SWA (k_start > 0) must keep MMA dispatch counter at 0");
        assert!(got.iter().all(|x| x.is_finite()));
    }
    {
        let mut m_fast = synth_model(1, 64, 8, 2, Dtype::F16, None, 0x0f01_1bac);
        m_fast.exec_mode = ExecMode::Fast;
        let p130: Vec<u32> = (0..130u32).map(|i| (i * 7) % 60).collect();
        let mut base = m_fast.new_cache();
        m_fast.forward(&p130, &mut base, true).unwrap().eval().unwrap();
        let pfx130 = base.export_shared_prefix_for_test().unwrap();
        let pfx64 = base.export_shared_stateless_at_for_test(64).unwrap();
        let (mut c0, mut c1) = (m_fast.new_cache(), m_fast.new_cache());
        c0.import_shared_prefix_for_test(&pfx130).unwrap();
        c1.import_shared_prefix_for_test(&pfx130).unwrap();
        let trunk_bits = c0.shared_trunk_layer_bits_for_test(0).unwrap().unwrap();
        let before = radix_trunk_stats_snapshot();
        m_fast.forward_batch_tokens(&[&[4], &[5]], &mut [&mut c0, &mut c1], false).unwrap().eval().unwrap();
        m_fast.forward(&[6], &mut c0, true).unwrap().eval().unwrap();
        assert_eq!(c0.shared_trunk_layer_bits_for_test(0).unwrap().unwrap(), trunk_bits);
        let mut short_slots: Vec<KvCache> = (0..4).map(|_| {
            let mut c = m_fast.new_cache();
            c.import_shared_prefix_for_test(&pfx64).unwrap();
            assert_eq!(c.shared_trunk_len(), 0, "trunk_len < 128 must not adopt SharedKvTrunk");
            c
        }).collect();
        let mut srefs: Vec<&mut KvCache> = short_slots.iter_mut().collect();
        m_fast.forward_batch_tokens(&[&[1], &[2], &[3], &[4]], &mut srefs, false).unwrap().eval().unwrap();
        assert_eq!(radix_trunk_stats_snapshot().0, before.0, "G<16, B=1, and trunk_len<128 must keep MMA dispatches at 0");
    }
    {
        let mut m_bf16 = synth_model(1, 64, 8, 2, Dtype::BF16, None, 0x00bf_163a);
        m_bf16.exec_mode = ExecMode::Fast;
        let p130: Vec<u32> = (0..130u32).map(|i| (i * 5) % 60).collect();
        let mut base = m_bf16.new_cache();
        m_bf16.forward(&p130, &mut base, true).unwrap().eval().unwrap();
        let pfx = base.export_shared_prefix_for_test().unwrap();
        let mut slots: Vec<KvCache> = (0..4).map(|_| {
            let mut c = m_bf16.new_cache();
            c.import_shared_prefix_for_test(&pfx).unwrap();
            assert_eq!(c.shared_trunk_len(), 0, "BF16 KV must not adopt Slice 3a SharedKvTrunk");
            c
        }).collect();
        let before = radix_trunk_stats_snapshot();
        let mut refs: Vec<&mut KvCache> = slots.iter_mut().collect();
        m_bf16.forward_batch_tokens(&[&[1], &[2], &[3], &[4]], &mut refs, false).unwrap().eval().unwrap();
        assert_eq!(radix_trunk_stats_snapshot().0, before.0, "BF16 KV must keep MMA dispatches at 0");
    }

    // 3. Verbatim pinned error strings (CPU refusal, invalid inputs, host bounds, windowed import).
    {
        let q_cpu = Array::from_slice(&vec![0.1f32; 4 * 2 * 64], &[1, 4, 2, 64], Device::Cpu).unwrap().try_astype(Dtype::F16).unwrap();
        let meta_cpu = Array::from_indices(&[0u32, 0, 128, 128, 1, 0, 128, 128], &[2, 4], Device::Cpu).unwrap();
        let kv_cpu = Array::from_slice(&vec![0.1f32; 128 * 64], &[1, 1, 128, 64], Device::Cpu).unwrap().try_astype(Dtype::F16).unwrap();
        let err_cpu = Array::try_fast_radix_trunk_decode_batch(
            &q_cpu, &meta_cpu, &kv_cpu, &kv_cpu, &[kv_cpu.clone(), kv_cpu.clone()], &[kv_cpu.clone(), kv_cpu.clone()],
            0.125, 128, 0, true,
        )
        .unwrap()
        .eval()
        .unwrap_err()
        .to_string();
        assert_eq!(err_cpu, "unsupported: FastRadixTrunkDecodeBatch is GPU-only (use per-slot fallback on CPU)");

        let q_gpu = Array::from_slice(&vec![0.1f32; 4 * 2 * 64], &[1, 4, 2, 64], dev).unwrap().try_astype(Dtype::F16).unwrap();
        let meta_gpu = Array::from_indices(&[0u32, 0, 128, 128, 1, 0, 128, 128], &[2, 4], dev).unwrap();
        let kv_gpu = Array::from_slice(&vec![0.1f32; 128 * 64], &[1, 1, 128, 64], dev).unwrap().try_astype(Dtype::F16).unwrap();
        let err_inv = Array::try_fast_radix_trunk_decode_batch(&q_gpu, &meta_gpu, &kv_gpu, &kv_gpu, &[], &[], 0.125, 128, 0, true)
            .unwrap_err()
            .to_string();
        assert!(err_inv.contains("FastRadixTrunkDecodeBatch invalid slot/trunk inputs"), "got: {err_inv}");

        // Host bounds check: s_idx = 5 >= num_slots = 2
        let bad_meta = Array::from_indices(&[5u32, 0, 128, 128, 1, 0, 128, 128], &[2, 4], dev).unwrap();
        let err_oob = Array::try_fast_radix_trunk_decode_batch(
            &q_gpu, &bad_meta, &kv_gpu, &kv_gpu, &[kv_gpu.clone(), kv_gpu.clone()], &[kv_gpu.clone(), kv_gpu.clone()],
            0.125, 128, 0, true,
        )
        .unwrap()
        .eval()
        .unwrap_err()
        .to_string();
        assert!(err_oob.contains("RadixTrunkMma bounds/address check failed:"), "got: {err_oob}");

        // Windowed cache import refusal (unchanged verbatim string).
        let m = synth_model(1, 64, 4, 2, Dtype::F16, None, 0x000b_ad01);
        let mut full_c = m.new_cache();
        m.forward(&[1, 2, 3, 4], &mut full_c, true).unwrap().eval().unwrap();
        let pfx = full_c.export_shared_prefix_for_test().unwrap();
        let mut win_c = m.new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() }).unwrap();
        let err_win = win_c.import_shared_prefix_for_test(&pfx).unwrap_err().to_string();
        assert!(err_win.contains("shared prefix import is not supported on sliding-window KV caches"), "got: {err_win}");
    }
}

#[test]
fn radix_trunk_memory_dedup_leak_proof_and_split_kv_lifecycle() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let mut model = synth_model(2, 64, 8, 2, Dtype::F16, None, 0x1ea0_003a);
    model.exec_mode = ExecMode::Fast;
    let prefix: Vec<u32> = (0..513u32).map(|i| (i * 17 + 3) % 60).collect();

    // Establish clean baseline live_bytes.
    alloc::clear_cache();
    let baseline = alloc::live_bytes();

    // Scope all KV allocations so dropping them + clear_cache() must return live_bytes == baseline.
    {
        let mut base = model.new_cache();
        model.forward(&prefix, &mut base, true).unwrap().eval().unwrap();
        let shared = base.export_shared_prefix_for_test().unwrap();
        let plane_bytes = prefix.len() * model.config.num_kv_heads * model.config.head_dim * Dtype::F16.size();
        let page = kernels::metal::PAGE_SIZE;
        let trunk_bytes = 2 * model.config.num_layers * plane_bytes.next_multiple_of(page);
        assert!(base.bytes() > trunk_bytes, "exported trunk must be smaller than the producer buffers");
        drop(base);

        // 1. Fork 8 slots from shared prefix and decode 2 steps each via batched Radix-Trunk MMA.
        let mut slots: Vec<KvCache> = (0..8)
            .map(|_| {
                let mut c = model.new_cache();
                c.import_shared_prefix_for_test(&shared).unwrap();
                assert_eq!(c.shared_trunk_len(), 513);
                c
            })
            .collect();
        assert_eq!(slots[0].bytes(), trunk_bytes, "imported bytes must match the trimmed trunk");
        let trunk_bits_0 = slots[0].shared_trunk_layer_bits_for_test(0).unwrap().unwrap();
        let (_, _, _, res_bytes) = radix_trunk_stats_snapshot();
        assert!(res_bytes as usize >= trunk_bytes, "resident gauge {res_bytes} must cover trunk {trunk_bytes}");

        for step in 0..2u32 {
            let step_toks: Vec<[u32; 1]> = (0..8u32).map(|s| [(s * 5 + step + 1) % 60]).collect();
            let tok_slices: Vec<&[u32]> = step_toks.iter().map(|t| t.as_slice()).collect();
            let mut srefs: Vec<&mut KvCache> = slots.iter_mut().collect();
            model.forward_batch_tokens(&tok_slices, &mut srefs, false).unwrap().eval().unwrap();
        }
        assert_eq!(slots[0].len(), 515);
        assert_eq!(
            slots[0].shared_trunk_layer_bits_for_test(0).unwrap().unwrap(),
            trunk_bits_0,
            "shared trunk bits must remain 100% immutable across sibling WriteSlice appends"
        );

        // Deduplicated bytes across all 8 slots == 1 * trunk + sum(8 * private tails) (<= 1 page).
        let mut seen = HashSet::new();
        let total_unique = slots.iter().fold(0usize, |acc, c| acc + c.add_unique_bytes(&mut seen));
        let sum_tails: usize = slots.iter().map(|c| c.bytes().saturating_sub(trunk_bytes)).sum();
        let expected_unique = trunk_bytes + sum_tails;
        assert!(
            total_unique.abs_diff(expected_unique) <= 16_384,
            "8-slot add_unique_bytes={total_unique} vs expected 1*trunk+8*tails={expected_unique} (trunk={trunk_bytes}, tails={sum_tails})"
        );

        // 2. Drop 7 slots -> live_bytes stays >= baseline + trunk_bytes.
        slots.truncate(1);
        alloc::clear_cache();
        let after_drop_7 = alloc::live_bytes();
        assert!(
            after_drop_7 >= baseline + trunk_bytes as isize,
            "dropping 7/8 slots must keep shared trunk alive: live={after_drop_7}, baseline={baseline}, trunk={trunk_bytes}"
        );

        // 3. Full split-KV lifecycle on Exact (0-ULP checks):
        model.exec_mode = ExecMode::Exact;
        let mut s = slots.pop().unwrap(); // len = 515 (513 trunk + 2 tail)

        // 3a. Re-export past trunk_len (515) & within trunk_len (200) -> 0-ULP Exact forward.
        let re_past = s.export_shared_prefix_for_test().unwrap();
        let re_sub = s.export_shared_stateless_at_for_test(200).unwrap();
        let mut c_past = model.new_cache();
        c_past.import_shared_prefix_for_test(&re_past).unwrap();
        assert_eq!(c_past.shared_trunk_len(), 515);
        let want_515 = model.forward(&[33], &mut s, true).unwrap().to_bits().unwrap();
        let got_515 = model.forward(&[33], &mut c_past, true).unwrap().to_bits().unwrap();
        assert_eq!(got_515, want_515, "re-export past trunk_len must be 0-ULP Exact");

        // 3b. shrink_to_fit shrinks private tail only and preserves trunk bits + 0-ULP Exact.
        let _ = s.shrink_to_fit().unwrap();
        assert_eq!(s.shared_trunk_layer_bits_for_test(0).unwrap().unwrap(), trunk_bits_0);
        let want_after_shrink = model.forward(&[34], &mut c_past, true).unwrap().to_bits().unwrap();
        let got_after_shrink = model.forward(&[34], &mut s, true).unwrap().to_bits().unwrap();
        assert_eq!(got_after_shrink, want_after_shrink, "shrink_to_fit on shared trunk must be 0-ULP Exact");

        // 3c. persist roundtrip materializes [trunk, tail] -> 0-ULP Exact after reload.
        let mut reloaded = s.persist_roundtrip_for_test(&model, dev).unwrap();
        assert_eq!(reloaded.len(), s.len());
        assert_eq!(reloaded.shared_trunk_len(), 0);
        let want_p = model.forward(&[35], &mut s, true).unwrap().to_bits().unwrap();
        let got_p = model.forward(&[35], &mut reloaded, true).unwrap().to_bits().unwrap();
        assert_eq!(got_p, want_p, "persist roundtrip from shared-trunk cache must be 0-ULP Exact");

        // 3d. shift_context materializes [trunk, tail] and matches contiguous shifted cache.
        s.shift_context_for_test(&model, 8, 128).unwrap();
        reloaded.shift_context_for_test(&model, 8, 128).unwrap();
        assert_eq!(s.shared_trunk_len(), 0);
        assert_eq!(s.len(), reloaded.len());
        let got_sh = model.forward(&[36], &mut s, true).unwrap().to_bits().unwrap();
        let want_sh = model.forward(&[36], &mut reloaded, true).unwrap().to_bits().unwrap();
        assert_eq!(got_sh, want_sh, "shift_context from shared-trunk cache must be 0-ULP vs contiguous");

        // 3e. truncate_stateless(p < trunk_len) clamps logical trunk_len without mutating sibling;
        //     truncate_stateless(0) and forget_stateless drop shared trunk cleanly.
        let mut sib = model.new_cache();
        sib.import_shared_prefix_for_test(&shared).unwrap();
        let mut trunc = model.new_cache();
        trunc.import_shared_prefix_for_test(&shared).unwrap();
        trunc.truncate_stateless(200).unwrap();
        assert_eq!(trunc.shared_trunk_len(), 200);
        assert_eq!(trunc.len(), 200);
        assert_eq!(sib.shared_trunk_len(), 513, "clamping trunk_len must not mutate sibling Arc");
        let mut ref_200 = model.new_cache();
        ref_200.import_shared_prefix_for_test(&re_sub).unwrap();
        let want_200 = model.forward(&[40], &mut ref_200, true).unwrap().to_bits().unwrap();
        let got_200 = model.forward(&[40], &mut trunc, true).unwrap().to_bits().unwrap();
        assert_eq!(got_200, want_200, "truncate_stateless(p < trunk_len) must be 0-ULP Exact");

        trunc.truncate_stateless(0).unwrap();
        assert_eq!(trunc.shared_trunk_len(), 0);
        assert_eq!(trunc.len(), 0);

        sib.forget_stateless_for_test().unwrap();
        assert_eq!(sib.shared_trunk_len(), 0);
        assert_eq!(sib.len(), 0);
    }

    // 4. Drop 8th slot + shared prefix + clear_cache() -> live_bytes == baseline (0 leaks!).
    alloc::clear_cache();
    let final_live = alloc::live_bytes();
    assert_eq!(final_live, baseline, "0-leak proof failed: final_live={final_live} != baseline={baseline}");
    assert_eq!(radix_trunk_stats_snapshot().3, 0, "resident trunk gauge must return to 0 after drop");
}
