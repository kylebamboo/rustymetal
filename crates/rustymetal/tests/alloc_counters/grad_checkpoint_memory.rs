#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-layer activation checkpointing on the generic (Qwen3) decoder
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1, §4), in its own test binary so the process-wide
//! `alloc::peak_bytes` counter is isolated:
//! - 0-ULP identity of `LoraTrainer::{step_batch, accumulate + apply}` between
//!   `checkpoint_every = 1` / `2` and `0` on an 8-layer model (`GPU == CPU`), and a strictly
//!   lower `alloc::peak_bytes` for `checkpoint_every = 1` than `0` on the same step on a model
//!   whose graph exceeds the 256 MiB eval batch window (deepest-layer-first eval root order);
//! - 0-ULP identity of `DpoTrainer::{step_batch, accumulate + apply}` for DPO, SimPO, and ORPO
//!   (dropout 0 and 0.1) between `checkpoint_every = 1` / `2` and `0`, and a strictly lower
//!   `alloc::peak_bytes` for `checkpoint_every = 1` (sequential chosen/rejected `vjp` with
//!   scalar cotangents).

use reference::rng::Rng;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferenceLossKind, PreferencePair};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, alloc, json};
use std::collections::HashMap;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const V: usize = 64;
const D: usize = 32;
const L: usize = 8;
const T: usize = 64;
/// Wide model for the LoRA peak measurement: at `D = 32, T = 64` the whole step's intermediates
/// fit inside the 256 MiB eval batch window, so no flush frees them and the replay's extra nodes
/// outweigh the saved activations. `PEAK_D = 1024, PEAK_T = 128` crosses the window (~370 MiB
/// unchunked vs ~316 MiB checkpointed).
const PEAK_D: usize = 1024;
const PEAK_T: usize = 128;
const HD: usize = 16;

fn build_qwen3_dims(dev: Device, d: usize) -> LlamaModel {
    let heads = d / HD;
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {d},
            "num_hidden_layers": {L},
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "head_dim": {HD},
            "intermediate_size": 64,
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(515);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, d], 0.5, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[HD], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[HD], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[64, d], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[64, d], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[d, 64], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    put("lm_head.weight".into(), &[V, d], 0.3, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn adapted_dims(dev: Device, dropout: f64, d: usize) -> LlamaModel {
    let mut m = build_qwen3_dims(dev, d);
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout, seed: 41, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    m
}

fn adapted(dev: Device, dropout: f64) -> LlamaModel {
    adapted_dims(dev, dropout, D)
}

fn lcg_seq(start: u32, n: usize) -> Vec<u32> {
    (0..n).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect()
}

fn adapter_bits(m: &LlamaModel) -> Vec<u32> {
    let mut b = vec![];
    for p in m.adapter.as_ref().unwrap().params() {
        b.extend(p.to_bits().unwrap());
    }
    b
}

fn lora_stats_bits(st: &rustymetal::lora::StepStats) -> Vec<u32> {
    vec![st.loss.to_bits(), st.grad_norm.to_bits(), st.targets as u32]
}

fn dpo_stats_bits(st: &rustymetal::dpo::DpoStepStats) -> Vec<u32> {
    vec![
        st.loss.to_bits(),
        st.grad_norm.to_bits(),
        st.chosen_reward.to_bits(),
        st.rejected_reward.to_bits(),
        st.margin.to_bits(),
        st.reward_acc.to_bits(),
        st.pairs as u32,
    ]
}

#[test]
fn lora_grad_checkpoint_multi_layer_zero_ulp_and_lower_peak() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let seq = lcg_seq(7, T);
    let mask = completion_mask(1, T);
    let batch = Batch::single(&seq, &mask).unwrap();

    // 0-ULP: `checkpoint_every` 1 and 2 vs 0, two steps (Philox step slots advance), dropout
    // 0.0 and 0.1, GPU == CPU. Also covers `accumulate` + `apply` (its reversed-grads eval).
    for &dropout in &[0.0f64, 0.1] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut step_snaps = vec![];
            let mut acc_snaps = vec![];
            for ck in [0usize, 1, 2] {
                let mut m = adapted(dev, dropout);
                m.checkpoint_every = ck;
                let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
                let s1 = tr.step_batch(&mut m, &batch).unwrap();
                let s2 = tr.step_batch(&mut m, &batch).unwrap();
                let mut snap = lora_stats_bits(&s1);
                snap.extend(lora_stats_bits(&s2));
                snap.extend(adapter_bits(&m));
                step_snaps.push(snap);

                let mut m2 = adapted(dev, dropout);
                m2.checkpoint_every = ck;
                let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
                tr2.accumulate(&m2, &batch).unwrap();
                tr2.accumulate(&m2, &batch).unwrap();
                let (g, l, n) = tr2.accumulated().unwrap();
                let mut acc = l.to_bits().unwrap();
                assert_eq!(n, 2 * batch.targets());
                for a in &g {
                    acc.extend(a.to_bits().unwrap());
                }
                let st = tr2.apply(&mut m2).unwrap();
                acc.extend(lora_stats_bits(&st));
                acc.extend(adapter_bits(&m2));
                acc_snaps.push(acc);
            }
            for i in 1..step_snaps.len() {
                assert_eq!(step_snaps[i], step_snaps[0], "{dev:?} dropout={dropout}: step_batch ck {i} != ck=0 (0-ULP)");
            }
            for i in 1..acc_snaps.len() {
                assert_eq!(acc_snaps[i], acc_snaps[0], "{dev:?} dropout={dropout}: accumulate/apply ck {i} != ck=0 (0-ULP)");
            }
            per_dev.push((step_snaps[0].clone(), acc_snaps[0].clone()));
        }
        assert_eq!(per_dev[0].0, per_dev[1].0, "dropout={dropout}: LoraTrainer step_batch GPU != CPU (0-ULP)");
        assert_eq!(per_dev[0].1, per_dev[1].1, "dropout={dropout}: LoraTrainer accumulate/apply GPU != CPU (0-ULP)");
    }

    // Peak: identical starting state on the wide model, one warm-up step (one-off allocations
    // excluded), then the measured step. `alloc` tracks Metal buffers only, so this runs on the
    // GPU (`PEAK_D`, `PEAK_T` crosses the 256 MiB eval batch window).
    let large = lcg_seq(7, PEAK_T);
    let large_mask = completion_mask(1, PEAK_T);
    let large_batch = Batch::single(&large, &large_mask).unwrap();
    let mut peaks = [0isize; 2];
    let mut measured = vec![];
    for (idx, ck) in [0usize, 1].into_iter().enumerate() {
        let mut m = adapted_dims(Device::Gpu, 0.0, PEAK_D);
        m.checkpoint_every = ck;
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        tr.step_batch(&mut m, &large_batch).unwrap();
        let base = alloc::live_bytes();
        alloc::reset_peak();
        let st = tr.step_batch(&mut m, &large_batch).unwrap();
        peaks[idx] = alloc::peak_bytes() - base;
        let mut snap = lora_stats_bits(&st);
        snap.extend(adapter_bits(&m));
        measured.push(snap);
    }
    assert_eq!(measured[0], measured[1], "measured step: checkpoint_every = 1 != 0 (0-ULP)");
    assert!(peaks[0] > 0 && peaks[1] > 0, "peaks not observed: {peaks:?}");
    assert!(
        peaks[1] < peaks[0],
        "LoraTrainer step_batch peak with checkpoint_every = 1 ({} B) >= checkpoint_every = 0 ({} B)",
        peaks[1],
        peaks[0]
    );
}

#[test]
fn dpo_grad_checkpoint_multi_layer_zero_ulp_and_lower_peak() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let chosen = lcg_seq(3, 40);
    // Chosen and rejected must share the exact 4-token prompt prefix.
    let mut rejected = chosen[..4].to_vec();
    rejected.extend(lcg_seq(11, 24));
    let pair = PreferencePair::new(4, chosen, rejected).unwrap();
    let batch = PreferenceBatch::new(vec![pair], 0).unwrap();
    let cfgs = [DpoConfig::dpo(0.2), DpoConfig::simpo(2.0, 0.5), DpoConfig::orpo(0.25)];

    // 0-ULP: `checkpoint_every` 1 and 2 vs 0 for DPO / SimPO / ORPO, dropout 0.0 and 0.1,
    // `GPU == CPU`; plus `accumulate` + `apply`.
    let mut gpu_snaps = vec![];
    for cfg in &cfgs {
        for (di, &dropout) in [0.0f64, 0.1].iter().enumerate() {
            let label = format!("{:?} dropout={dropout}", cfg.kind);
            let mut step_snaps = vec![];
            let mut acc_snaps = vec![];
            for ck in [0usize, 1, 2] {
                let mut m = adapted(Device::Gpu, dropout);
                m.checkpoint_every = ck;
                let refs = if cfg.kind == PreferenceLossKind::Dpo {
                    Some(rustymetal::dpo::ref_pair_nll_sums(&mut m, &batch).unwrap())
                } else {
                    None
                };
                let mut tr = DpoTrainer::new(&m, *cfg, 1e-2, 0.0).unwrap();
                if let Some((rw, rl)) = refs {
                    tr = tr.with_ref_cache(rw, rl).unwrap();
                }
                let idx: Vec<usize> = (0..batch.len()).collect();
                let st = tr.step_batch_indexed(&mut m, &batch, &idx).unwrap();
                let mut snap = dpo_stats_bits(&st);
                snap.extend(adapter_bits(&m));
                step_snaps.push(snap);

                // Unindexed `accumulate` (DPO computes its reference NLLs inside
                // `eval_batch_grad`), covering the non-ref-cache reference branch.
                let mut m2 = adapted(Device::Gpu, dropout);
                m2.checkpoint_every = ck;
                let mut tr2 = DpoTrainer::new(&m2, *cfg, 1e-2, 0.0).unwrap();
                tr2.accumulate(&mut m2, &batch).unwrap();
                let st2 = tr2.apply(&mut m2).unwrap();
                let mut acc = dpo_stats_bits(&st2);
                acc.extend(adapter_bits(&m2));
                acc_snaps.push(acc);
            }
            for i in 1..step_snaps.len() {
                assert_eq!(step_snaps[i], step_snaps[0], "{label}: step_batch ck {i} != ck=0 (0-ULP)");
            }
            for i in 1..acc_snaps.len() {
                assert_eq!(acc_snaps[i], acc_snaps[0], "{label}: accumulate/apply ck {i} != ck=0 (0-ULP)");
            }
            if di == 0 {
                gpu_snaps.push((label.clone(), step_snaps[0].clone(), acc_snaps[0].clone()));
            }
        }
    }

    // 0-ULP GPU == CPU on the checkpointed (ck = 1) schedule for each objective.
    for (label, gpu_step, gpu_acc) in &gpu_snaps {
        let cfg = cfgs.iter().find(|c| format!("{:?} dropout=0", c.kind) == *label).unwrap();
        let mut m = adapted(Device::Cpu, 0.0);
        m.checkpoint_every = 1;
        let refs = if cfg.kind == PreferenceLossKind::Dpo {
            Some(rustymetal::dpo::ref_pair_nll_sums(&mut m, &batch).unwrap())
        } else {
            None
        };
        let mut tr = DpoTrainer::new(&m, *cfg, 1e-2, 0.0).unwrap();
        if let Some((rw, rl)) = refs {
            tr = tr.with_ref_cache(rw, rl).unwrap();
        }
        let idx: Vec<usize> = (0..batch.len()).collect();
        let st = tr.step_batch_indexed(&mut m, &batch, &idx).unwrap();
        let mut snap = dpo_stats_bits(&st);
        snap.extend(adapter_bits(&m));
        assert_eq!(&snap, gpu_step, "{label}: checkpoint_every = 1 step_batch GPU != CPU (0-ULP)");

        let mut m2 = adapted(Device::Cpu, 0.0);
        m2.checkpoint_every = 1;
        let mut tr2 = DpoTrainer::new(&m2, *cfg, 1e-2, 0.0).unwrap();
        tr2.accumulate(&mut m2, &batch).unwrap();
        let st2 = tr2.apply(&mut m2).unwrap();
        let mut acc = dpo_stats_bits(&st2);
        acc.extend(adapter_bits(&m2));
        assert_eq!(&acc, gpu_acc, "{label}: checkpoint_every = 1 accumulate/apply GPU != CPU (0-ULP)");
    }

    // Peak: DPO with identical starting state, one warm-up step, then the measured step.
    let cfg = DpoConfig::dpo(0.2);
    let idx: Vec<usize> = (0..batch.len()).collect();
    let mut peaks = [0isize; 2];
    let mut measured = vec![];
    for (i, ck) in [0usize, 1].into_iter().enumerate() {
        let mut m = adapted(Device::Gpu, 0.0);
        m.checkpoint_every = ck;
        let (rw, rl) = rustymetal::dpo::ref_pair_nll_sums(&mut m, &batch).unwrap();
        let mut tr = DpoTrainer::new(&m, cfg, 1e-2, 0.0).unwrap().with_ref_cache(rw, rl).unwrap();
        tr.step_batch_indexed(&mut m, &batch, &idx).unwrap();
        let base = alloc::live_bytes();
        alloc::reset_peak();
        let st = tr.step_batch_indexed(&mut m, &batch, &idx).unwrap();
        peaks[i] = alloc::peak_bytes() - base;
        let mut snap = dpo_stats_bits(&st);
        snap.extend(adapter_bits(&m));
        measured.push(snap);
    }
    assert_eq!(measured[0], measured[1], "measured DPO step: checkpoint_every = 1 != 0 (0-ULP)");
    assert!(peaks[0] > 0 && peaks[1] > 0, "peaks not observed: {peaks:?}");
    assert!(
        peaks[1] < peaks[0],
        "DpoTrainer step_batch peak with checkpoint_every = 1 ({} B) >= checkpoint_every = 0 ({} B)",
        peaks[1],
        peaks[0]
    );
}
