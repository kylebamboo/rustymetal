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
use rustymetal::extent::checkpoint_replay_count_for_test;
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferenceLossKind, PreferencePair, compute_ref_nlls,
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
    write_tiny_gemma4_gguf_with_context(path, has_moe, 128);
}

pub(super) fn write_tiny_gemma4_gguf_with_context(path: &Path, has_moe: bool, context: u32) {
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
        (k("context_length"), Value::U32(context)),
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

fn eval_bits(arrs: &[Array]) -> Vec<Vec<u32>> {
    let refs: Vec<&Array> = arrs.iter().collect();
    rustymetal::eval(&refs).unwrap();
    arrs.iter().map(|a| a.to_bits().unwrap()).collect()
}

type StepBitSnapshot = (u32, u32, u32, Vec<Vec<u32>>, Vec<Vec<u32>>);

struct DpoStepBitSnapshot {
    raw_loss: u32,
    step_loss: u32,
    grad_norm: u32,
    chosen_reward: u32,
    rejected_reward: u32,
    margin: u32,
    reward_acc: u32,
    pairs: usize,
    raw_grads: Vec<Vec<u32>>,
    state: Vec<Vec<u32>>,
}

fn verify_dpo_schedule_matrix(
    tag: &str,
    dev: Device,
    load_model: &impl Fn(Device) -> LlamaModel,
    schedules: &[(&str, TrainingCheckpointSchedule, bool, u64)],
    kinds: &[(PreferenceLossKind, bool)],
    pair: &PreferencePair,
    cpu_baselines: &mut HashMap<(String, bool), DpoStepBitSnapshot>,
) {
    let batch = PreferenceBatch::single(pair.clone()).unwrap();
    let pairs_slice = std::slice::from_ref(pair);
    for &(kind, use_ref_cache) in kinds {
        let key = (format!("{kind:?}"), use_ref_cache);
        let dcfg = match kind {
            PreferenceLossKind::Dpo => DpoConfig::dpo(0.1),
            PreferenceLossKind::Simpo => DpoConfig::simpo(2.0, 0.5),
            PreferenceLossKind::Orpo => DpoConfig::orpo(0.1),
        };
        let mut ref_cache_pair = None;
        if use_ref_cache {
            let mut m_ref = load_model(dev);
            ref_cache_pair = Some(compute_ref_nlls(&mut m_ref, pairs_slice, 0).unwrap());
        }
        for (label, sched, want_seq, want_replays) in schedules {
            let mut m = load_model(dev);
            m.apply_checkpoint_schedule(sched.clone()).unwrap();
            assert_eq!(requires_sequential_backward(&m), *want_seq, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: seq mismatch");
            let mut tr = DpoTrainer::new(&m, dcfg, 1e-3, 0.0).unwrap();
            if let Some((ref rw, ref rl)) = ref_cache_pair {
                tr = tr.with_ref_cache(rw.clone(), rl.clone()).unwrap();
            }
            let r_before = checkpoint_replay_count_for_test();
            if use_ref_cache {
                tr.accumulate_indexed(&mut m, &batch, &[0]).unwrap();
            } else {
                tr.accumulate(&mut m, &batch).unwrap();
            }
            let r_delta = checkpoint_replay_count_for_test() - r_before;
            assert_eq!(r_delta, *want_replays, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: replay delta mismatch");
            let (raw_grads, raw_loss, _) = tr.accumulated().unwrap();
            rustymetal::eval(&[&raw_loss]).unwrap();
            let raw_loss_bits = raw_loss.to_bits().unwrap()[0];
            let raw_grad_bits = eval_bits(&raw_grads);
            let st = tr.apply(&mut m).unwrap();
            let state_bits = snapshot_bits(&m, &tr.opt.state());
            let entry = DpoStepBitSnapshot {
                raw_loss: raw_loss_bits,
                step_loss: st.loss.to_bits(),
                grad_norm: st.grad_norm.to_bits(),
                chosen_reward: st.chosen_reward.to_bits(),
                rejected_reward: st.rejected_reward.to_bits(),
                margin: st.margin.to_bits(),
                reward_acc: st.reward_acc.to_bits(),
                pairs: st.pairs,
                raw_grads: raw_grad_bits,
                state: state_bits,
            };
            match cpu_baselines.get(&key) {
                None => {
                    cpu_baselines.insert(key.clone(), entry);
                }
                Some(base) => {
                    assert_eq!(entry.raw_loss, base.raw_loss, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP raw loss");
                    assert_eq!(entry.step_loss, base.step_loss, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP step loss");
                    assert_eq!(entry.grad_norm, base.grad_norm, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP grad_norm");
                    assert_eq!(entry.chosen_reward, base.chosen_reward, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP chosen_reward");
                    assert_eq!(entry.rejected_reward, base.rejected_reward, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP rejected_reward");
                    assert_eq!(entry.margin, base.margin, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP margin");
                    assert_eq!(entry.reward_acc, base.reward_acc, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP reward_acc");
                    assert_eq!(entry.pairs, base.pairs, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: pairs");
                    assert_eq!(entry.raw_grads, base.raw_grads, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP raw grads");
                    assert_eq!(entry.state, base.state, "{tag}/{dev:?}/{kind:?}/cache={use_ref_cache}/{label}: 0-ULP weights/AdamW");
                }
            }
        }
    }
}

#[test]
fn dpo_selective_mask_exact_schedule() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = kernels::metal::Device::system_default().is_ok();

    // 1. Deterministic ordering with differing head dims and ties: (is_swa, Reverse(head_dim), physical_idx).
    let geoms = vec![
        SelectiveLayerGeometry { physical_idx: 0, is_swa: true, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 64, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 1, is_swa: false, head_dim: 64, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 2, is_swa: false, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
        SelectiveLayerGeometry { physical_idx: 3, is_swa: false, head_dim: 128, num_heads: 4, num_kv_heads: 2, sliding_window: 0, dense_intermediate: 64, moe_intermediate: 0, moe_top_k: 0 },
    ];
    assert_eq!(deterministic_mask_from_geometries(&geoms, 1).unwrap(), vec![false, false, true, false]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 2).unwrap(), vec![false, false, true, true]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 3).unwrap(), vec![false, true, true, true]);
    assert_eq!(deterministic_mask_from_geometries(&geoms, 4).unwrap(), vec![true, true, true, true]);

    let pair = PreferencePair {
        chosen_tokens: vec![1, 2, 3, 4, 5, 6, 7],
        rejected_tokens: vec![1, 2, 8, 9, 10],
        prompt_len: 2,
    };
    let scheds_3l: Vec<(&str, TrainingCheckpointSchedule, bool, u64)> = vec![
        ("interval_0", TrainingCheckpointSchedule::Interval(0), false, 0),
        ("interval_1", TrainingCheckpointSchedule::Interval(1), true, 6),
        ("mask_empty", TrainingCheckpointSchedule::Mask(vec![false, false, false]), false, 0),
        ("mask_l0", TrainingCheckpointSchedule::Mask(vec![true, false, false]), true, 2),
        ("mask_l1_global", TrainingCheckpointSchedule::Mask(vec![false, true, false]), true, 2),
        ("mask_l2", TrainingCheckpointSchedule::Mask(vec![false, false, true]), true, 2),
        ("mask_partial", TrainingCheckpointSchedule::Mask(vec![true, true, false]), true, 4),
        ("mask_full", TrainingCheckpointSchedule::Mask(vec![true, true, true]), true, 6),
    ];
    let all_kinds = [
        (PreferenceLossKind::Dpo, false),
        (PreferenceLossKind::Dpo, true),
        (PreferenceLossKind::Simpo, false),
        (PreferenceLossKind::Orpo, false),
    ];

    // 2. Tiny Global+SWA Gemma 4 GGUF (dense and resident MoE): online DPO, cached indexed DPO,
    //    SimPO, ORPO across full schedule matrix with exact replay deltas & raw gradient bits on CPU + Metal!
    let tmp = TmpPath::dir("t3_gemma4_dpo", "gguf");
    for (has_moe, tag) in [(false, "g4_dense.gguf"), (true, "g4_moe.gguf")] {
        let gpath = tmp.join(tag);
        write_tiny_gemma4_gguf(&gpath, has_moe);
        let load_g4 = |dev: Device| {
            let g = rustymetal::gguf::Gguf::open(&gpath, dev).unwrap();
            let mut m = g.load_model().unwrap();
            assert!(m.supports_selective_checkpoint());
            assert_eq!(m.deterministic_checkpoint_mask(1).unwrap(), vec![false, true, false]);
            assert_eq!(m.deterministic_checkpoint_mask(2).unwrap(), vec![true, true, false]);
            let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 19, ..LoraConfig::default() };
            LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
            m
        };
        let mut baselines = HashMap::new();
        verify_dpo_schedule_matrix(tag, Device::Cpu, &load_g4, &scheds_3l, &all_kinds, &pair, &mut baselines);
        if has_gpu {
            verify_dpo_schedule_matrix(tag, Device::Gpu, &load_g4, &scheds_3l, &all_kinds, &pair, &mut baselines);
        }
    }

    // 3. Tiny Global+SWA Gemma 4 HF SafeTensors loader (2 layers: L0 SWA, L1 Global + parallel MoE):
    //    online DPO & cached indexed DPO across full schedule matrix on CPU + Metal!
    let hf_dir = tmp.join("g4_hf");
    crate::gemma4_safetensors::write_checkpoint(&hf_dir);
    let load_g4_hf = |dev: Device| {
        let mut m = LlamaModel::load(&hf_dir, dev).unwrap();
        assert!(m.supports_selective_checkpoint());
        assert_eq!(m.deterministic_checkpoint_mask(1).unwrap(), vec![false, true]);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 23, ..LoraConfig::default() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        m
    };
    let scheds_2l: Vec<(&str, TrainingCheckpointSchedule, bool, u64)> = vec![
        ("interval_0", TrainingCheckpointSchedule::Interval(0), false, 0),
        ("interval_1", TrainingCheckpointSchedule::Interval(1), true, 4),
        ("mask_empty", TrainingCheckpointSchedule::Mask(vec![false, false]), false, 0),
        ("mask_l0", TrainingCheckpointSchedule::Mask(vec![true, false]), true, 2),
        ("mask_l1_global", TrainingCheckpointSchedule::Mask(vec![false, true]), true, 2),
        ("mask_full", TrainingCheckpointSchedule::Mask(vec![true, true]), true, 4),
    ];
    let mut hf_baselines = HashMap::new();
    verify_dpo_schedule_matrix("g4_hf", Device::Cpu, &load_g4_hf, &scheds_2l, &all_kinds, &pair, &mut hf_baselines);
    if has_gpu {
        verify_dpo_schedule_matrix("g4_hf", Device::Gpu, &load_g4_hf, &scheds_2l, &all_kinds, &pair, &mut hf_baselines);
    }

    // 4. Generic dense Qwen3 fixture: online DPO, cached indexed DPO, SimPO, ORPO on CPU + Metal!
    let load_q3 = |dev: Device| build_qwen3_3l(dev, 0.1);
    let mut q3_baselines = HashMap::new();
    verify_dpo_schedule_matrix("qwen3_dpo", Device::Cpu, &load_q3, &scheds_3l, &all_kinds, &pair, &mut q3_baselines);
    if has_gpu {
        verify_dpo_schedule_matrix("qwen3_dpo", Device::Gpu, &load_q3, &scheds_3l, &all_kinds, &pair, &mut q3_baselines);
    }
}

#[test]
fn lora_selective_mask_exact_schedule() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = kernels::metal::Device::system_default().is_ok();
    let batch = Batch::new(
        vec![
            (vec![1, 2, 3, 4, 5, 6], vec![false, false, true, true, true, true]),
            (vec![7, 8, 9, 10], vec![false, true, true, true]),
        ],
        0,
    )
    .unwrap();

    let schedules = [
        (TrainingCheckpointSchedule::Interval(0), 0u64),
        (TrainingCheckpointSchedule::Interval(1), 3u64),
        (TrainingCheckpointSchedule::Mask(vec![false, false, false]), 0u64),
        (TrainingCheckpointSchedule::Mask(vec![true, false, false]), 1u64),
        (TrainingCheckpointSchedule::Mask(vec![false, true, false]), 1u64),
        (TrainingCheckpointSchedule::Mask(vec![false, false, true]), 1u64),
        (TrainingCheckpointSchedule::Mask(vec![true, false, true]), 2u64),
        (TrainingCheckpointSchedule::Mask(vec![true, true, true]), 3u64),
    ];

    let mut base: Option<StepBitSnapshot> = None;
    let devices: Vec<Device> = if has_gpu { vec![Device::Cpu, Device::Gpu] } else { vec![Device::Cpu] };
    for dev in devices {
        for (sched, want_replays) in &schedules {
            let mut m = build_qwen3_3l(dev, 0.1);
            m.apply_checkpoint_schedule(sched.clone()).unwrap();
            let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
            let r_before = checkpoint_replay_count_for_test();
            tr.accumulate(&m, &batch).unwrap();
            let r_delta = checkpoint_replay_count_for_test() - r_before;
            assert_eq!(r_delta, *want_replays, "LoRA {dev:?} {sched:?}: replay delta mismatch");
            let (raw_grads, raw_loss, _) = tr.accumulated().unwrap();
            rustymetal::eval(&[&raw_loss]).unwrap();
            let raw_loss_bits = raw_loss.to_bits().unwrap()[0];
            let raw_grad_bits = eval_bits(&raw_grads);
            let st = tr.apply(&mut m).unwrap();
            let state_bits = snapshot_bits(&m, &tr.opt().state());
            let cur = (raw_loss_bits, st.loss.to_bits(), st.grad_norm.to_bits(), raw_grad_bits, state_bits);
            match &base {
                None => base = Some(cur),
                Some(b) => {
                    assert_eq!(cur.0, b.0, "LoRA {dev:?} {sched:?}: 0-ULP raw loss");
                    assert_eq!(cur.1, b.1, "LoRA {dev:?} {sched:?}: 0-ULP step loss");
                    assert_eq!(cur.2, b.2, "LoRA {dev:?} {sched:?}: 0-ULP grad_norm");
                    assert_eq!(cur.3, b.3, "LoRA {dev:?} {sched:?}: 0-ULP raw grads");
                    assert_eq!(cur.4, b.4, "LoRA {dev:?} {sched:?}: 0-ULP weights/AdamW");
                }
            }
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
