//! Model-level Fast-tier decode fusion contract tests for LFM2 / LFM2-MoE (`docs/FP_CONTRACT_LFM2.md` §5):
//! - `ExecMode::Exact` untouched (`0` `Prim::Fast*` nodes, `0-ULP` `GPU == CPU`);
//! - `ExecMode::Fast` `graph_stats` counts, profile labels, and real Metal dispatch/barrier drops
//!   (including the full 48-block 24-layer LFM2-8B-A1B topology);
//! - `force_no_fast_fusion(true)` deterministic fallback bit-equality (`to_bits()`);
//! - repeat-run GPU `to_bits()` determinism (`0-ULP`);
//! - 300-step teacher-forced decode KL band.

use super::synth::{TmpPath, f32_cache, write_synth, write_synth_with};
use super::*;
use reference::gguf::GgufFormat;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lfm2::ShortConv;
use rustymetal::moe::{Experts, SparseMoe, V3RoutingConfig, combine, route_v3};
use rustymetal::nn::Linear;
use rustymetal::{Array, BinaryOp, Dtype, ExecMode, MatmulImpl};
use std::path::Path;

pub(super) const FAST_PRIMS: [&str; 4] = [
    "FastLfm2ShortConv",
    "FastAddRmsNorm",
    "FastMoeRouteV3TopK",
    "FastMoeCombineSigmoid",
];

pub(super) struct NoFastFusionGuard;

impl NoFastFusionGuard {
    pub(super) fn enable() -> Self {
        rustymetal::force_no_fast_fusion(true);
        Self
    }
}

impl Drop for NoFastFusionGuard {
    fn drop(&mut self) {
        rustymetal::force_no_fast_fusion(false);
    }
}

pub(super) fn prim_count(roots: &[&Array], name: &str) -> usize {
    rustymetal::graph_stats(roots)
        .into_iter()
        .find(|(n, _)| n == name)
        .map_or(0, |(_, c)| c)
}

fn cache_only_arrays<'a>(m: &rustymetal::nn::LlamaModel, cache: &'a rustymetal::nn::KvCache) -> Vec<&'a Array> {
    let n = m.nemotron_h.as_ref().unwrap().layers.len();
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        if let Some((k, v)) = cache.stores(i) {
            out.push(k);
            out.push(v);
        }
        if let Some(st) = cache.linear_state(i) {
            out.push(&st.conv);
            out.push(&st.s);
        }
    }
    out
}

fn cache_roots<'a>(
    m: &rustymetal::nn::LlamaModel,
    cache: &'a rustymetal::nn::KvCache,
    step: &'a Array,
) -> Vec<&'a Array> {
    let mut roots = cache_only_arrays(m, cache);
    roots.push(step);
    roots
}

fn kl_divergence_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let log_probs = |v: &[f32]| -> Vec<f64> {
        let mut m = f64::NEG_INFINITY;
        for &x in v {
            assert!(x.is_finite(), "non-finite logit {x}");
            if f64::from(x) > m { m = f64::from(x); }
        }
        let z: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
        let lse = m + z.ln();
        v.iter().map(|&x| (x as f64) - lse).collect()
    };
    let lp = log_probs(p_logits);
    let lq = log_probs(q_logits);
    lp.iter()
        .zip(&lq)
        .map(|(&a, &b)| {
            let p = a.exp();
            if p > 0.0 { p * (a - b) } else { 0.0 }
        })
        .sum()
}

/// Write a 24-layer (`48`-block: `18` `ShortConv` + `6` GQA `Attention`; `2` dense + `22` `SparseMoe`
/// `E = 32, top_k = 4, K = 3, head_dim = 64, D = 256`, `Q4_K` GGUF weights) synthetic model matching
/// LFM2-8B-A1B's exact block/dispatch topology.
fn write_lfm2_8b_topology_gguf(path: &Path) {
    const PATTERN: &str = "CCCACCCACCCACCCACCCACCCA";
    const D8: usize = 256;
    const NH8: usize = 4;
    const NKV8: usize = 2;
    const HD8: usize = 64;
    const K8: usize = 3;
    const E8: usize = 32;
    const TOPK8: usize = 4;
    const FF8: usize = 256;
    const FE8: usize = 256;
    const V8: usize = 256;

    let kv: Vec<u32> = PATTERN.chars().map(|c| if c == 'A' { NKV8 as u32 } else { 0 }).collect();
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("lfm2moe".into())),
        ("lfm2moe.block_count".into(), Value::U32(PATTERN.len() as u32)),
        ("lfm2moe.context_length".into(), Value::U32(256)),
        ("lfm2moe.embedding_length".into(), Value::U32(D8 as u32)),
        ("lfm2moe.feed_forward_length".into(), Value::U32(FF8 as u32)),
        ("lfm2moe.attention.head_count".into(), Value::U32(NH8 as u32)),
        ("lfm2moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("lfm2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2moe.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("lfm2moe.shortconv.l_cache".into(), Value::U32(K8 as u32)),
        ("lfm2moe.vocab_size".into(), Value::U32(V8 as u32)),
        ("lfm2moe.expert_count".into(), Value::U32(E8 as u32)),
        ("lfm2moe.expert_used_count".into(), Value::U32(TOPK8 as u32)),
        ("lfm2moe.expert_feed_forward_length".into(), Value::U32(FE8 as u32)),
        ("lfm2moe.leading_dense_block_count".into(), Value::U32(2)),
        ("lfm2moe.expert_gating_func".into(), Value::U32(2)),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String((0..V8).map(|i| format!("t{i}")).collect())),
        ),
    ];

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 900u64;
    let mut push_f32 = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, shape: &[usize], scale: f32, off: f32| {
        seed += 1;
        let v: Vec<f32> = rand(shape.iter().product(), seed, -scale, scale)
            .into_iter()
            .map(|x| x + off)
            .collect();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        entries.push((
            TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() },
            bytes,
        ));
    };
    let q4k_2d = |rows: usize, cols: usize, s: u64| -> Vec<u8> {
        let w = rand(rows * cols, s, -0.3, 0.3);
        reference::gguf_quant::quantize(GgufFormat::Q4K, &w, None).unwrap()
    };
    let emb_q4k = q4k_2d(V8, D8, 9101);
    let in_proj_q4k = q4k_2d(3 * D8, D8, 9102);
    let dd_q4k = q4k_2d(D8, D8, 9103);
    let kv_q4k = q4k_2d(NKV8 * HD8, D8, 9104);
    let ffn_gu_q4k = q4k_2d(FF8, D8, 9105);
    let ffn_dn_q4k = q4k_2d(D8, FF8, 9106);
    let exp_gu_q4k = q4k_2d(E8 * FE8, D8, 9107);
    let exp_dn_q4k = q4k_2d(E8 * D8, FE8, 9108);

    entries.push((
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::Q4_K, dims: vec![D8, V8] },
        emb_q4k,
    ));
    push_f32(&mut entries, "token_embd_norm.weight".into(), &[D8], 0.1, 1.0);

    for (i, ch) in PATTERN.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut entries, p("attn_norm.weight"), &[D8], 0.1, 1.0);
        push_f32(&mut entries, p("ffn_norm.weight"), &[D8], 0.1, 1.0);
        if ch == 'C' {
            entries.push((
                TensorSpec { name: p("shortconv.in_proj.weight"), ty: GgmlType::Q4_K, dims: vec![D8, 3 * D8] },
                in_proj_q4k.clone(),
            ));
            push_f32(&mut entries, p("shortconv.conv.weight"), &[D8, K8], 0.4, 0.0);
            entries.push((
                TensorSpec { name: p("shortconv.out_proj.weight"), ty: GgmlType::Q4_K, dims: vec![D8, D8] },
                dd_q4k.clone(),
            ));
        } else {
            entries.push((
                TensorSpec { name: p("attn_q.weight"), ty: GgmlType::Q4_K, dims: vec![D8, NH8 * HD8] },
                dd_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("attn_k.weight"), ty: GgmlType::Q4_K, dims: vec![D8, NKV8 * HD8] },
                kv_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("attn_v.weight"), ty: GgmlType::Q4_K, dims: vec![D8, NKV8 * HD8] },
                kv_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("attn_output.weight"), ty: GgmlType::Q4_K, dims: vec![NH8 * HD8, D8] },
                dd_q4k.clone(),
            ));
            push_f32(&mut entries, p("attn_q_norm.weight"), &[HD8], 0.1, 1.0);
            push_f32(&mut entries, p("attn_k_norm.weight"), &[HD8], 0.1, 1.0);
        }
        if i < 2 {
            entries.push((
                TensorSpec { name: p("ffn_gate.weight"), ty: GgmlType::Q4_K, dims: vec![D8, FF8] },
                ffn_gu_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("ffn_up.weight"), ty: GgmlType::Q4_K, dims: vec![D8, FF8] },
                ffn_gu_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("ffn_down.weight"), ty: GgmlType::Q4_K, dims: vec![FF8, D8] },
                ffn_dn_q4k.clone(),
            ));
        } else {
            push_f32(&mut entries, p("ffn_gate_inp.weight"), &[E8, D8], 0.5, 0.0);
            push_f32(&mut entries, p("exp_probs_b.bias"), &[E8], 0.2, 0.0);
            entries.push((
                TensorSpec { name: p("ffn_gate_exps.weight"), ty: GgmlType::Q4_K, dims: vec![D8, FE8, E8] },
                exp_gu_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("ffn_up_exps.weight"), ty: GgmlType::Q4_K, dims: vec![D8, FE8, E8] },
                exp_gu_q4k.clone(),
            ));
            entries.push((
                TensorSpec { name: p("ffn_down_exps.weight"), ty: GgmlType::Q4_K, dims: vec![FE8, D8, E8] },
                exp_dn_q4k.clone(),
            ));
        }
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut writer = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, bytes) in &entries {
        writer.write_tensor(bytes).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn lfm2_exact_mode_emits_zero_fast_prims_and_preserves_0_ulp_gpu_cpu() {
    let _g = serial();
    for moe in [true, false] {
        let dir = TmpPath::new("lfm2_exact_untouched", "m.gguf");
        let path: &Path = dir.as_ref();
        write_synth(path, moe);

        let mut bits_per_dev = Vec::new();
        for dev in [Device::Cpu, Device::Gpu] {
            let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
            assert_eq!(m.exec_mode, ExecMode::Exact);
            let mut cache = f32_cache(&m, None);
            let pre = m.forward(&[1, 2, 3, 4], &mut cache, true).unwrap();
            for p in FAST_PRIMS {
                assert_eq!(prim_count(&[&pre], p), 0, "moe={moe} {dev:?} prefill must not emit {p}");
            }
            let mut out_bits = pre.to_bits().unwrap();
            let step = m.forward(&[5], &mut cache, true).unwrap();
            let roots = cache_roots(&m, &cache, &step);
            for p in FAST_PRIMS {
                assert_eq!(prim_count(&roots, p), 0, "moe={moe} {dev:?} decode must not emit {p}");
            }
            out_bits.extend(step.to_bits().unwrap());
            bits_per_dev.push(out_bits);
        }
        assert_eq!(bits_per_dev[0], bits_per_dev[1], "moe={moe}: Exact GPU != CPU");
    }
}

#[test]
fn lfm2_fast_decode_fuses_shortconv_add_norm_and_moe_and_drops_dispatches() {
    let _g = serial();
    for (moe, want_sc, want_an, want_moe) in [(true, 3usize, 9usize, 3usize), (false, 2, 7, 0)] {
        let dir = TmpPath::new("lfm2_fast_counts", "m.gguf");
        let path: &Path = dir.as_ref();
        write_synth(path, moe);
        let mut m = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
        m.exec_mode = ExecMode::Fast;
        let mut cache = m.new_cache();

        let pre = m.forward(&(0..20u32).collect::<Vec<_>>(), &mut cache, true).unwrap();
        let _ = pre.to_vec().unwrap();

        let step = m.forward(&[21], &mut cache, true).unwrap();
        let roots = cache_roots(&m, &cache, &step);
        assert_eq!(prim_count(&roots, "FastLfm2ShortConv"), want_sc, "moe={moe} ShortConv count");
        assert_eq!(prim_count(&roots, "FastAddRmsNorm"), want_an, "moe={moe} AddRmsNorm count");
        assert_eq!(prim_count(&roots, "FastMoeRouteV3TopK"), want_moe, "moe={moe} RouteV3TopK count");
        assert_eq!(prim_count(&roots, "FastMoeCombineSigmoid"), want_moe, "moe={moe} CombineSigmoid count");

        rustymetal::alloc::set_kernel_profile(true);
        rustymetal::eval(&roots).unwrap();
        rustymetal::alloc::set_kernel_profile(false);
        let prof = rustymetal::alloc::kernel_profile();
        let has_label = |lbl: &str| prof.iter().any(|(n, c, _)| n == lbl && *c > 0);
        assert!(has_label("t1_lfm2_shortconv"));
        assert!(has_label("t1_add_rms_norm"));
        if moe {
            assert!(has_label("t1_moe_route_v3_topk"));
            assert!(has_label("t1_moe_combine_sigmoid"));
        }
    }

    let dir8 = TmpPath::new("lfm2_8b_topo", "m.gguf");
    let path8: &Path = dir8.as_ref();
    write_lfm2_8b_topology_gguf(path8);
    let mut m8 = Gguf::open(path8, Device::Gpu).unwrap().load_model().unwrap();
    m8.exec_mode = ExecMode::Fast;
    m8.attn_impl = rustymetal::AttnImpl::Flash;

    let measure_step = |unfused: bool| -> (usize, usize) {
        let _guard = unfused.then(NoFastFusionGuard::enable);
        let mut cache = m8.new_cache();
        let pre = m8.forward(&(0..64u32).collect::<Vec<_>>(), &mut cache, true).unwrap();
        let _ = pre.to_vec().unwrap();
        let warm = m8.forward(&[64], &mut cache, true).unwrap();
        let wroots = cache_roots(&m8, &cache, &warm);
        rustymetal::eval(&wroots).unwrap();

        let d0 = rustymetal::alloc::dispatches();
        let b0 = rustymetal::alloc::barriers();
        let step = m8.forward(&[65], &mut cache, true).unwrap();
        let roots = cache_roots(&m8, &cache, &step);
        if !unfused {
            assert_eq!(prim_count(&roots, "FastLfm2ShortConv"), 18);
            assert_eq!(prim_count(&roots, "FastAddRmsNorm"), 47);
            assert_eq!(prim_count(&roots, "FastMoeRouteV3TopK"), 22);
            assert_eq!(prim_count(&roots, "FastMoeCombineSigmoid"), 22);
        }
        rustymetal::eval(&roots).unwrap();
        (rustymetal::alloc::dispatches() - d0, rustymetal::alloc::barriers() - b0)
    };

    let (d_unfused, b_unfused) = measure_step(true);
    let (d_fused, b_fused) = measure_step(false);
    // Exact 48-block LFM2-8B-A1B topology savings:
    // - Dispatches `437 -> 274` (`-163`: `-54` from 18 ShortConv `4 -> 1`, `-88` from 22 SparseMoe
    //   route+combine `6 -> 2`, and `-21` from the 21 un-prologued inter-block `Add + RmsNorm`
    //   boundaries while all 47 boundaries move to 1024-thread `FastAddRmsNorm`).
    // - Critical-path barriers `354 -> 251` (`-103`: `-36` ShortConv, `-44` SparseMoe where
    //   `GatherLast`/`Sum` previously overlapped `gate_up`/`down`, `-21` Add+RmsNorm, `-2` misc).
    assert!(
        d_fused <= 280 && d_fused + 160 <= d_unfused,
        "48-block LFM2-8B-A1B topology dispatches: unfused={d_unfused} -> fused={d_fused} (barriers: {b_unfused} -> {b_fused})"
    );
    assert!(
        b_fused <= 256 && b_fused + 100 <= b_unfused,
        "48-block LFM2-8B-A1B topology barriers: unfused={b_unfused} -> fused={b_fused} (dispatches: {d_unfused} -> {d_fused})"
    );

    // Prefill (T = 65 > 1) evaluates block-by-block inside `forward_hidden`, so inspect the real
    // GPU kernel profile: all 18 ShortConv layers fuse, drop dispatches cleanly, and keep O(1)
    // detached `LinearState::conv` storage (matching unfused `cache.bytes()`).
    let measure_prefill = |unfused: bool| -> (usize, usize, usize, usize) {
        let _guard = unfused.then(NoFastFusionGuard::enable);
        let mut cache = m8.new_cache();
        let toks: Vec<u32> = (0..65u32).collect();
        rustymetal::alloc::set_kernel_profile(true);
        let d0 = rustymetal::alloc::dispatches();
        let b0 = rustymetal::alloc::barriers();
        let pre = m8.forward(&toks, &mut cache, true).unwrap();
        let roots = cache_roots(&m8, &cache, &pre);
        rustymetal::eval(&roots).unwrap();
        let dispatches = rustymetal::alloc::dispatches() - d0;
        let barriers = rustymetal::alloc::barriers() - b0;
        rustymetal::alloc::set_kernel_profile(false);
        let sc_count = rustymetal::alloc::kernel_profile()
            .into_iter()
            .find(|(n, _, _)| n == "t1_lfm2_shortconv")
            .map_or(0, |(_, c, _)| c);
        (dispatches, barriers, sc_count, cache.bytes())
    };
    let (pd_unfused, pb_unfused, psc_unfused, pbytes_unfused) = measure_prefill(true);
    let (pd_fused, pb_fused, psc_fused, pbytes_fused) = measure_prefill(false);
    assert_eq!(psc_unfused, 0, "force_no_fast_fusion(true) must emit 0 t1_lfm2_shortconv prefill dispatches");
    assert_eq!(psc_fused, 18, "48-block LFM2-8B-A1B T=65 prefill must fuse all 18 ShortConv layers");
    assert_eq!(
        pbytes_fused, pbytes_unfused,
        "48-block LFM2-8B-A1B T=65 prefill cache.bytes() must stay O(1) detached (fused={pbytes_fused} vs unfused={pbytes_unfused})"
    );
    assert!(
        pd_fused + 35 <= pd_unfused,
        "48-block LFM2-8B-A1B T=65 prefill dispatches: unfused={pd_unfused} -> fused={pd_fused} (barriers: {pb_unfused} -> {pb_fused})"
    );
}

#[test]
fn lfm2_force_no_fast_fusion_falls_back_bit_identically() {
    let _g = serial();
    let mut rng = Rng::new(0x51ce_f011);

    {
        let _nofuse = NoFastFusionGuard::enable();
        for (dt, wdt) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::BF16, Dtype::F32),
            (Dtype::F16, Dtype::F16),
        ] {
            let xv: Vec<f32> = (0..128).map(|_| rng.uniform(-3.0, 3.0)).collect();
            let ov: Vec<f32> = (0..128).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let wv: Vec<f32> = (0..64).map(|_| rng.uniform(0.5, 1.5)).collect();
            let x = Array::from_slice(&xv, &[2, 64], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let out = Array::from_slice(&ov, &[2, 64], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let w = Array::from_slice(&wv, &[64], Device::Gpu).unwrap().try_astype(wdt).unwrap();
            let (s, h) = x.try_fast_add_rms_norm(&out, &w, 1e-5).unwrap();
            assert_eq!(prim_count(&[&s, &h], "FastAddRmsNorm"), 0);
            let s_ref = x.try_binary(&out, BinaryOp::Add).unwrap();
            let h_ref = if wdt == dt {
                s_ref.try_rms_norm(&w, 1e-5).unwrap()
            } else {
                s_ref.try_astype(wdt).unwrap().try_rms_norm(&w, 1e-5).unwrap().try_astype(dt).unwrap()
            };
            assert_eq!(s.to_bits().unwrap(), s_ref.to_bits().unwrap(), "{dt:?}/{wdt:?} s bits");
            assert_eq!(h.to_bits().unwrap(), h_ref.to_bits().unwrap(), "{dt:?}/{wdt:?} h bits");
        }
    }

    let d = 32usize;
    let k = 3usize;
    let mk_lin = |rows: usize, cols: usize, seed: u64| {
        let w = Array::from_slice(&rand(rows * cols, seed, -0.4, 0.4), &[rows, cols], Device::Gpu).unwrap();
        Linear::Dense { w, bias: None }
    };
    let conv_w = Array::from_slice(&rand(d * k, 41, -0.5, 0.5), &[d, k], Device::Gpu).unwrap();
    let sc = ShortConv::new(mk_lin(3 * d, d, 42), mk_lin(d, d, 43), &conv_w).unwrap();
    let h_in = Array::from_slice(&rand(d, 44, -1.5, 1.5), &[1, 1, d], Device::Gpu).unwrap();
    let mut st0 = sc.zero_state(1, Device::Gpu).unwrap();
    st0.conv = Array::from_slice(&rand((k - 1) * d, 45, -1.0, 1.0), &[1, k - 1, d], Device::Gpu).unwrap();

    let proj_ref = sc.in_proj.forward_with(&h_in, MatmulImpl::Fast).unwrap();
    let b_p = proj_ref.try_slice(-1, 0, d).unwrap();
    let c_p = proj_ref.try_slice(-1, d, 2 * d).unwrap();
    let x_p = proj_ref.try_slice(-1, 2 * d, 3 * d).unwrap();
    let bx_ref = b_p.try_binary(&x_p, BinaryOp::Mul).unwrap();
    let xp_ref = Array::try_concatenate(&[&st0.conv, &bx_ref], 1).unwrap();
    let next_ref = xp_ref.try_slice(1, 1, k).unwrap().try_copy().unwrap();
    let c_conv_ref = c_p
        .try_binary(&rustymetal::linear::causal_conv(&xp_ref, &sc.conv_w).unwrap(), BinaryOp::Mul)
        .unwrap();
    let out_ref = sc.out_proj.forward_with(&c_conv_ref, MatmulImpl::Fast).unwrap();
    {
        let _nofuse = NoFastFusionGuard::enable();
        let (out_fb, st_fb) = sc.forward(&h_in, Some(&st0), MatmulImpl::Fast).unwrap();
        assert_eq!(prim_count(&[&out_fb, &st_fb.conv], "FastLfm2ShortConv"), 0);
        assert_eq!(out_fb.to_bits().unwrap(), out_ref.to_bits().unwrap());
        assert_eq!(st_fb.conv.to_bits().unwrap(), next_ref.to_bits().unwrap());
    }

    let (e, top_k, fe) = (16usize, 4usize, 32usize);
    let mk_exp = |rows: usize, cols: usize, seed: u64| {
        let w = Array::from_slice(&rand(e * rows * cols, seed, -0.3, 0.3), &[e, rows, cols], Device::Gpu).unwrap();
        Experts::Dense { w }
    };
    let bias = Array::from_slice(&rand(e, 55, -0.2, 0.2), &[e], Device::Gpu).unwrap();
    let moe = SparseMoe {
        router: mk_lin(e, d, 51),
        gate: mk_exp(fe, d, 52),
        up: mk_exp(fe, d, 53),
        down: mk_exp(d, fe, 54),
        top_k,
        norm_topk_prob: true,
        sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig {
            sigmoid_routing: true,
            routed_scaling_factor: 1.0,
            n_group: 1,
            topk_group: 1,
        },
        exp_probs_b: Some(bias.clone()),
        shared: None,
    };
    let x_moe = Array::from_slice(&rand(d, 56, -1.0, 1.0), &[1, d], Device::Gpu).unwrap();
    let logits_ref = moe.router.forward_with(&x_moe, MatmulImpl::Fast).unwrap();
    let (idx_ref, w_ref) = route_v3(&logits_ref, top_k, true, &moe.v3_routing, Some(&bias), Dtype::F32).unwrap();
    let hb_ref = x_moe.try_reshape(&[1, 1, d]).unwrap().try_broadcast_to(&[1, top_k, d]).unwrap();
    let a_ref = Array::try_swiglu(
        &moe.gate.forward_with(&hb_ref, &idx_ref, MatmulImpl::Fast).unwrap(),
        &moe.up.forward_with(&hb_ref, &idx_ref, MatmulImpl::Fast).unwrap(),
    )
    .unwrap();
    let y_ref = moe.down.forward_with(&a_ref, &idx_ref, MatmulImpl::Fast).unwrap();
    let moe_out_ref = combine(&w_ref, &y_ref).unwrap();
    {
        let _nofuse = NoFastFusionGuard::enable();
        let moe_fb = moe.forward_with(&x_moe, MatmulImpl::Fast).unwrap();
        assert_eq!(prim_count(&[&moe_fb], "FastMoeRouteV3TopK"), 0);
        assert_eq!(prim_count(&[&moe_fb], "FastMoeCombineSigmoid"), 0);
        assert_eq!(moe_fb.to_bits().unwrap(), moe_out_ref.to_bits().unwrap());
    }

    let dir = TmpPath::new("lfm2_nofuse_model", "m.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path, true);
    let mut m = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
    m.exec_mode = ExecMode::Fast;
    {
        let _nofuse = NoFastFusionGuard::enable();
        let mut cache = m.new_cache();
        let _ = m.forward(&[1, 2, 3], &mut cache, true).unwrap().to_vec().unwrap();
        let step = m.forward(&[4], &mut cache, true).unwrap();
        let roots = cache_roots(&m, &cache, &step);
        for p in FAST_PRIMS {
            assert_eq!(prim_count(&roots, p), 0, "force_no_fast_fusion(true) must omit {p}");
        }
        let bits1 = step.to_bits().unwrap();
        let mut cache2 = m.new_cache();
        let _ = m.forward(&[1, 2, 3], &mut cache2, true).unwrap().to_vec().unwrap();
        let step2 = m.forward(&[4], &mut cache2, true).unwrap();
        assert_eq!(bits1, step2.to_bits().unwrap());
    }
}

#[test]
fn lfm2_fast_decode_repeat_run_gpu_bit_determinism() {
    let _g = serial();
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 40).collect();
    for moe in [true, false] {
        let dir = TmpPath::new("lfm2_fast_det", "m.gguf");
        let path: &Path = dir.as_ref();
        write_synth(path, moe);

        let run_once = || -> (Vec<u32>, Vec<Vec<u32>>) {
            let mut m = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
            m.exec_mode = ExecMode::Fast;
            let mut cache = m.new_cache();
            let mut all_bits = m.forward(&toks[..4], &mut cache, true).unwrap().to_bits().unwrap();
            for &tk in &toks[4..] {
                let y = m.forward(&[tk], &mut cache, true).unwrap();
                all_bits.extend(y.to_bits().unwrap());
            }
            let state_bits: Vec<Vec<u32>> = cache_only_arrays(&m, &cache)
                .into_iter()
                .map(|a| a.to_bits().unwrap())
                .collect();
            (all_bits, state_bits)
        };

        let (logits1, states1) = run_once();
        let (logits2, states2) = run_once();
        assert_eq!(logits1, logits2, "moe={moe}: Fast decode logits not 0-ULP repeat-run deterministic");
        assert_eq!(states1, states2, "moe={moe}: Fast decode states not 0-ULP repeat-run deterministic");
    }
}

#[test]
fn lfm2_fast_decode_300_step_teacher_forced_kl_band() {
    let _g = serial();
    let dir_big = TmpPath::new("lfm2_300_kl_ctx", "m.gguf");
    let path_big: &Path = dir_big.as_ref();
    write_synth_with(path_big, true, &[("context_length", Value::U32(512))]);
    let steps = 300usize;
    let seq: Vec<u32> = (0..steps + 4).map(|i| ((i * 13 + 7) % 200) as u32).collect();

    let run_300 = |mode: ExecMode, unfused: bool| -> Vec<Vec<f32>> {
        let _guard = unfused.then(NoFastFusionGuard::enable);
        let mut m = Gguf::open(path_big, Device::Gpu).unwrap().load_model().unwrap();
        m.exec_mode = mode;
        let mut cache = m.new_cache();
        let _ = m.forward(&seq[..4], &mut cache, true).unwrap().to_vec().unwrap();
        let mut out = Vec::with_capacity(steps);
        for &tk in &seq[4..] {
            out.push(m.forward(&[tk], &mut cache, true).unwrap().to_vec().unwrap());
        }
        out
    };

    let fused_300 = run_300(ExecMode::Fast, false);
    let unfused_300 = run_300(ExecMode::Fast, true);
    let exact_300 = run_300(ExecMode::Exact, false);

    let mut sum_kl_unfused = 0.0f64;
    let mut max_kl_unfused = 0.0f64;
    let mut sum_kl_exact = 0.0f64;
    for s in 0..steps {
        let kl_u = kl_divergence_logits(&unfused_300[s], &fused_300[s]);
        let kl_e = kl_divergence_logits(&exact_300[s], &fused_300[s]);
        sum_kl_unfused += kl_u;
        max_kl_unfused = max_kl_unfused.max(kl_u);
        sum_kl_exact += kl_e;
    }
    let mean_kl_unfused = sum_kl_unfused / (steps as f64);
    let mean_kl_exact = sum_kl_exact / (steps as f64);
    assert!(
        mean_kl_unfused < 1e-4 && max_kl_unfused < 1e-2,
        "300-step Fast fused vs unfused KL out of band: mean={mean_kl_unfused:e}, max={max_kl_unfused:e}"
    );
    assert!(
        mean_kl_exact < 1e-3,
        "300-step Fast fused vs Exact mean KL out of band: mean={mean_kl_exact:e}"
    );
}
