#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice T3 killer tests:
//! - `dpo_selective_mask_exact_schedule` & `lora_selective_mask_exact_schedule`: 0-ULP raw `to_bits()`
//!   parity across empty/singleton/partial/full `checkpoint_mask` vs legacy intervals `0`/`1`,
//!   CPU == GPU, tiny Global+SWA Gemma 4 (GGUF dense + routed MoE) and generic dense Qwen3,
//!   DPO/SimPO/ORPO & cached/online refs, deterministic layer ordering `(is_swa, Reverse(head_dim), physical_idx)`,
//!   and sequential backward selection.
//! - `train_s3_probe_actual_loss_and_peak` & `train_probe_guard_restores_state_on_fault`:
//!   read-only synthetic LoRA & DPO probes leave optimizer/adapter/dropout/refs untouched,
//!   post-probe `live_bytes == m_static_live`, `cached_bytes == 0`, and `ProbeGuard` restores
//!   `(checkpoint_every, checkpoint_mask)` and clears pool on injected `alloc::fault`.

use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferenceLossKind, PreferencePair,
    requires_sequential_backward,
};
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::{
    Config, LlamaModel, SelectiveLayerGeometry, TrainingCheckpointSchedule, Weights,
    deterministic_mask_from_geometries,
};
use rustymetal::lora::train_probe::ProbeGuard;
use rustymetal::{Array, Device, Dtype, alloc, json};
use std::collections::HashMap;
use std::path::Path;

fn encode_ggml_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let b = reference::fp::f32_to_bf16(v);
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported synth ggml type {other:?}"),
    }
}

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

fn write_tiny_gemma4_gguf(path: &Path, has_moe: bool) {
    let arch = "gemma4";
    let (n_layers, d, im, h, hd_glo, hd_swa, swa_w, vocab) = (3usize, 16usize, 32usize, 2usize, 16usize, 8usize, 4usize, 32usize);
    // Layer 0: SWA (hd=8), Layer 1: Global (hd=16), Layer 2: SWA (hd=8) -> deterministic order: [1, 0, 2]!
    let is_swa = vec![true, false, true];
    let hkv_per_layer: Vec<u32> = vec![2, 1, 2];
    let k = |s: &str| format!("{arch}.{s}");
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];

    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-g4-t3".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let (n_exp, top_k, eff) = (4usize, 2usize, 16usize);
    if has_moe {
        md.extend([
            (k("expert_count"), Value::U32(n_exp as u32)),
            (k("expert_used_count"), Value::U32(top_k as u32)),
            (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ]);
    }
    let w_ty = GgmlType::BF16;
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 701u64;
    let push = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, vals: Vec<f32>| {
        let bytes = encode_ggml_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    let mut add = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.contains("norm") {
            synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        push(entries, name, ty, dims, vals);
    };
    add(&mut entries, "token_embd.weight".into(), w_ty, vec![d, vocab], 0.35);
    add(&mut entries, "output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    let rf: Vec<f32> = (0..hd_glo / 2)
        .map(|j| if j < (hd_glo / 8).max(1) { 1.0 } else { f32::INFINITY })
        .collect();
    push(&mut entries, "rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], rf);

    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(&mut entries, p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("attn_q.weight"), w_ty, vec![d, h * hd], 0.3);
        add(&mut entries, p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.3);
        if swa {
            add(&mut entries, p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.3);
        }
        add(&mut entries, p("attn_output.weight"), w_ty, vec![h * hd, d], 0.3);
        add(&mut entries, p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_gate.weight"), w_ty, vec![d, im], 0.3);
        add(&mut entries, p("ffn_up.weight"), w_ty, vec![d, im], 0.3);
        add(&mut entries, p("ffn_down.weight"), w_ty, vec![im, d], 0.3);
        add(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
        if has_moe {
            add(&mut entries, p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.5);
            push(&mut entries, p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], synth_vals(d, 1500 + i as u64, 0.2).into_iter().map(|v| 1.1 + v).collect());
            add(&mut entries, p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * eff, n_exp], 0.25);
            add(&mut entries, p("ffn_down_exps.weight"), w_ty, vec![eff, d, n_exp], 0.25);
            add(&mut entries, p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

fn build_qwen3_3l(dev: Device, dropout: f64) -> LlamaModel {
    let (v, d, hd, layers) = (64usize, 32usize, 16usize, 3usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":64,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(881);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.4, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[64, d], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[64, d], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[d, 64], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    put("lm_head.weight".into(), &[v, d], 0.3, 0.0);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap();
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout, seed: 73, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    m
}

fn snapshot_bits(model: &LlamaModel, opt_state: &[&Array]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for p in model.adapter.as_ref().unwrap().params() {
        out.push(p.to_bits().unwrap());
    }
    for s in opt_state {
        out.push(s.to_bits().unwrap());
    }
    out
}

#[test]
fn dpo_selective_mask_exact_schedule() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Deterministic ordering with differing head dims and ties: (is_swa, Reverse(head_dim), physical_idx).
    let geoms = vec![
        SelectiveLayerGeometry { physical_idx: 0, is_swa: true, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 64, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 1, is_swa: false, head_dim: 64, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 2, is_swa: false, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 3, is_swa: false, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
    ];
    // Order must be: 2 (Global, 128), 3 (Global, 128), 1 (Global, 64), 0 (SWA, 128).
    assert_eq!(deterministic_mask_from_geometries(&geoms, 1).unwrap(), vec![false, false, true, false]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 2).unwrap(), vec![false, false, true, true]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 3).unwrap(), vec![false, true, true, true]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 4).unwrap(), vec![true, true, true, true]);

    // 2. Tiny Global+SWA Gemma 4 (dense and resident MoE) + asymmetric DPO pair + dropout on + frozen head.
    let tmp = TmpPath::dir("t3_gemma4_dpo", "gguf");
    for (has_moe, tag) in [(false, "g4_dense.gguf"), (true, "g4_moe.gguf")] {
        let gpath = tmp.join(tag);
        write_tiny_gemma4_gguf(&gpath, has_moe);

        let load_g4 = |dev: Device| {
            let g = rustymetal::gguf::Gguf::open(&gpath, dev).unwrap();
            let mut m = g.load_model().unwrap();
            assert!(m.supports_selective_checkpoint(), "{tag}: Gemma 4 must support selective checkpoint");
            // Layer 1 is Global (hd=16), layers 0 and 2 are SWA (hd=8) -> N=1 selects [false, true, false].
            assert_eq!(m.deterministic_checkpoint_mask(1).unwrap(), vec![false, true, false]);
            assert_eq!(m.deterministic_checkpoint_mask(2).unwrap(), vec![true, true, false]);
            let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 19, ..LoraConfig::default() };
            LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
            m
        };

        let pair = PreferencePair {
            chosen_tokens: vec![1, 2, 3, 4, 5, 6, 7],
            rejected_tokens: vec![1, 2, 8, 9, 10],
            prompt_len: 2,
        };
        let batch = PreferenceBatch::single(pair).unwrap();

        let schedules: Vec<(&str, TrainingCheckpointSchedule, bool)> = vec![
            ("interval_0", TrainingCheckpointSchedule::Interval(0), false),
            ("interval_1", TrainingCheckpointSchedule::Interval(1), true),
            ("mask_empty", TrainingCheckpointSchedule::Mask(vec![false, false, false]), false),
            ("mask_l0", TrainingCheckpointSchedule::Mask(vec![true, false, false]), true),
            ("mask_l1_global", TrainingCheckpointSchedule::Mask(vec![false, true, false]), true),
            ("mask_l2", TrainingCheckpointSchedule::Mask(vec![false, false, true]), true),
            ("mask_partial", TrainingCheckpointSchedule::Mask(vec![true, true, false]), true),
            ("mask_full", TrainingCheckpointSchedule::Mask(vec![true, true, true]), true),
        ];

        for kind in [PreferenceLossKind::Dpo, PreferenceLossKind::Simpo, PreferenceLossKind::Orpo] {
            let dcfg = match kind {
                PreferenceLossKind::Dpo => DpoConfig::dpo(0.1),
                PreferenceLossKind::Simpo => DpoConfig::simpo(2.0, 0.5),
                PreferenceLossKind::Orpo => DpoConfig::orpo(0.1),
            };
            let mut baseline_loss_bits: Option<u32> = None;
            let mut baseline_gn_bits: Option<u32> = None;
            let mut baseline_state: Option<Vec<Vec<u32>>> = None;

            for (label, sched, want_seq) in &schedules {
                let mut m = load_g4(Device::Cpu);
                m.apply_checkpoint_schedule(sched.clone()).unwrap();
                assert_eq!(requires_sequential_backward(&m), *want_seq, "{tag}/{kind:?}/{label}: seq mismatch");
                let mut tr = DpoTrainer::new(&m, dcfg, 1e-3, 0.0).unwrap();
                let st = tr.step_batch(&mut m, &batch).unwrap();
                let bits = snapshot_bits(&m, &tr.opt.state());
                match (baseline_loss_bits, baseline_gn_bits, &baseline_state) {
                    (None, None, None) => {
                        baseline_loss_bits = Some(st.loss.to_bits());
                        baseline_gn_bits = Some(st.grad_norm.to_bits());
                        baseline_state = Some(bits);
                    }
                    (Some(lb), Some(gb), Some(bs)) => {
                        assert_eq!(st.loss.to_bits(), lb, "{tag}/{kind:?}/{label}: 0-ULP loss mismatch");
                        assert_eq!(st.grad_norm.to_bits(), gb, "{tag}/{kind:?}/{label}: 0-ULP grad_norm mismatch");
                        assert_eq!(&bits, bs, "{tag}/{kind:?}/{label}: 0-ULP param/AdamW state mismatch");
                    }
                    _ => unreachable!(),
                }
            }

            // Also verify CPU == GPU 0-ULP on partial mask when Metal GPU is available.
            if !has_moe && kind == PreferenceLossKind::Dpo && kernels::metal::Device::system_default().is_ok() {
                let mut mg = load_g4(Device::Gpu);
                mg.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![false, true, false])).unwrap();
                let mut trg = DpoTrainer::new(&mg, dcfg, 1e-3, 0.0).unwrap();
                let stg = trg.step_batch(&mut mg, &batch).unwrap();
                let gbits = snapshot_bits(&mg, &trg.opt.state());
                assert_eq!(stg.loss.to_bits(), baseline_loss_bits.unwrap(), "GPU vs CPU 0-ULP loss");
                assert_eq!(stg.grad_norm.to_bits(), baseline_gn_bits.unwrap(), "GPU vs CPU 0-ULP grad_norm");
                assert_eq!(&gbits, baseline_state.as_ref().unwrap(), "GPU vs CPU 0-ULP weights/AdamW");
            }
        }
    }
}

#[test]
fn lora_selective_mask_exact_schedule() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let batch = Batch::new(
        vec![
            (vec![1, 2, 3, 4, 5, 6], vec![false, false, true, true, true, true]),
            (vec![7, 8, 9, 10], vec![false, true, true, true]),
        ],
        0,
    )
    .unwrap();

    let schedules = [
        TrainingCheckpointSchedule::Interval(0),
        TrainingCheckpointSchedule::Interval(1),
        TrainingCheckpointSchedule::Mask(vec![false, false, false]),
        TrainingCheckpointSchedule::Mask(vec![true, false, false]),
        TrainingCheckpointSchedule::Mask(vec![false, true, false]),
        TrainingCheckpointSchedule::Mask(vec![false, false, true]),
        TrainingCheckpointSchedule::Mask(vec![true, false, true]),
        TrainingCheckpointSchedule::Mask(vec![true, true, true]),
    ];

    let mut base_loss = None;
    let mut base_gn = None;
    let mut base_bits = None;
    for sched in &schedules {
        let mut m = build_qwen3_3l(Device::Cpu, 0.1);
        m.apply_checkpoint_schedule(sched.clone()).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        let st = tr.step_batch(&mut m, &batch).unwrap();
        let bits = snapshot_bits(&m, &tr.opt().state());
        match (base_loss, base_gn, &base_bits) {
            (None, None, None) => {
                base_loss = Some(st.loss.to_bits());
                base_gn = Some(st.grad_norm.to_bits());
                base_bits = Some(bits);
            }
            (Some(lb), Some(gb), Some(bb)) => {
                assert_eq!(st.loss.to_bits(), lb, "sched {sched:?}: 0-ULP loss");
                assert_eq!(st.grad_norm.to_bits(), gb, "sched {sched:?}: 0-ULP grad_norm");
                assert_eq!(&bits, bb, "sched {sched:?}: 0-ULP weights/AdamW");
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn train_s3_probe_actual_loss_and_peak() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = build_qwen3_3l(Device::Cpu, 0.1);
    let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    // Pre-probe lazy AdamW materialization + pool clear.
    let opt_state = tr.opt().state();
    rustymetal::eval(&opt_state).unwrap();
    alloc::clear_cache();
    let m_static_live = alloc::live_bytes();
    let before_bits = snapshot_bits(&m, &tr.opt().state());

    // LoRA mean & summed NLL probe steps under ProbeGuard.
    {
        let mut guard = ProbeGuard::enter(&mut m);
        for use_sum in [false, true] {
            guard
                .set_schedule(TrainingCheckpointSchedule::Mask(vec![true, false, true]))
                .unwrap();
            let stats = tr.probe_fwd_bwd_step(guard.model(), 2, 8, use_sum).unwrap();
            assert!(stats.loss.is_finite());
            assert_eq!(stats.forward_rows, 16);
            guard.clear_pool();
        }
        guard.finish_and_reset_peaks();
    }
    assert_eq!(m.checkpoint_every, 0);
    assert_eq!(m.checkpoint_mask(), None);
    assert_eq!(tr.opt().steps(), 0);
    assert_eq!(tr.dropout_step(), 0);
    assert_eq!(snapshot_bits(&m, &tr.opt().state()), before_bits);
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(alloc::live_bytes(), m_static_live);

    // DPO probe (cached synthetic refs, online detached ref, SimPO, ORPO) leaves state untouched.
    for (kind, use_ref_cache) in [
        (PreferenceLossKind::Dpo, true),
        (PreferenceLossKind::Dpo, false),
        (PreferenceLossKind::Simpo, false),
        (PreferenceLossKind::Orpo, false),
    ] {
        let dcfg = match kind {
            PreferenceLossKind::Dpo => DpoConfig::dpo(0.1),
            PreferenceLossKind::Simpo => DpoConfig::simpo(2.0, 0.5),
            PreferenceLossKind::Orpo => DpoConfig::orpo(0.1),
        };
        let dtr = DpoTrainer::new(&m, dcfg, 1e-3, 0.0).unwrap();
        let d_opt = dtr.opt.state();
        rustymetal::eval(&d_opt).unwrap();
        alloc::clear_cache();
        let d_static = alloc::live_bytes();
        let d_before = snapshot_bits(&m, &dtr.opt.state());
        {
            let mut guard = ProbeGuard::enter(&mut m);
            guard
                .set_schedule(TrainingCheckpointSchedule::Mask(vec![true, false, false]))
                .unwrap();
            let stats = dtr
                .probe_fwd_bwd_step(guard.model_mut(), 2, 6, 8, use_ref_cache)
                .unwrap();
            assert!(stats.loss_sum.is_finite());
            assert_eq!(stats.forward_rows, 2 * (6 + 8));
            guard.finish_and_reset_peaks();
        }
        assert_eq!(m.checkpoint_every, 0);
        assert_eq!(m.checkpoint_mask(), None);
        assert_eq!(dtr.opt.steps(), 0);
        assert_eq!(dtr.dropout_step(), 0);
        assert_eq!(snapshot_bits(&m, &dtr.opt.state()), d_before);
        assert_eq!(alloc::cached_bytes(), 0);
        assert_eq!(alloc::live_bytes(), d_static);
    }
}

#[test]
fn train_probe_guard_restores_state_on_fault() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = build_qwen3_3l(Device::Cpu, 0.0);
    m.checkpoint_every = 2;
    let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let opt_state = tr.opt().state();
    rustymetal::eval(&opt_state).unwrap();
    alloc::clear_cache();
    let m_static_live = alloc::live_bytes();

    // Trigger an error mid-probe (zero seq_width after mask mutation) and assert ProbeGuard Drop
    // restores `(checkpoint_every, checkpoint_mask)` and clears the pool cleanly.
    let res = {
        let mut guard = ProbeGuard::enter(&mut m);
        guard
            .set_schedule(TrainingCheckpointSchedule::Mask(vec![true, false, false]))
            .unwrap();
        let _ = tr.probe_fwd_bwd_step(guard.model(), 1, 6, false).unwrap();
        tr.probe_fwd_bwd_step(guard.model(), 1, 0, false)
    };
    assert!(res.is_err(), "invalid probe width must fail probe step");
    assert_eq!(m.checkpoint_every, 2, "ProbeGuard Drop must restore checkpoint_every");
    assert_eq!(m.checkpoint_mask(), None, "ProbeGuard Drop must restore checkpoint_mask");
    assert_eq!(alloc::cached_bytes(), 0, "ProbeGuard Drop must clear cached pool");
    assert_eq!(alloc::live_bytes(), m_static_live, "no live buffers leaked after fault");
}
