//! Sequential chosen/rejected DPO backward proof (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §4):
//! the sequential `target_nlls` passes of [`pair_nll_sums`] and the pre-change joint
//! (concatenated chosen + rejected) `target_nlls` pass produce 0-ULP identical loss sums,
//! rewards, and parameter gradients for DPO, SimPO, and ORPO, with and without LoRA dropout,
//! and `GPU == CPU` 0-ULP.

use super::loss::*;
use super::*;
use crate::grad::value_and_grad;
use crate::lora::{LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, target_nlls};
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Device, Dtype, json};
use reference::rng::Rng;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

const V: usize = 64;
const D: usize = 32;

fn build_pref_model(dev: Device) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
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
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[D, D], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[64, D], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[64, D], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, 64], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    put("lm_head.weight".into(), &[V, D], 0.3, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

/// Pre-change joint `target_nlls` pass: one concatenated chosen+rejected batch.
fn joint_nll_sums(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<(Array, Array)> {
    let (x_w, mut ids_all) = {
        let _g = match (model.adapter.as_ref(), dropout_ctx) {
            (Some(ad), Some((step, mb))) => Some(ad.dropout_guard(step, mb.saturating_mul(2))?),
            _ => None,
        };
        gather_batch_hidden(model, &batch.chosen)?
    };
    let (x_l, ids_l) = {
        let _g = match (model.adapter.as_ref(), dropout_ctx) {
            (Some(ad), Some((step, mb))) => Some(ad.dropout_guard(step, mb.saturating_mul(2).saturating_add(1))?),
            _ => None,
        };
        gather_batch_hidden(model, &batch.rejected)?
    };
    let mw = ids_all.len();
    ids_all.extend_from_slice(&ids_l);
    let x_all = Array::try_concatenate(&[&x_w, &x_l], 0)?;
    let nlls = target_nlls(model, &x_all, &ids_all)?;
    let nll_w = sum_segments(&nlls, 0, &batch.chosen_counts)?;
    let nll_l = sum_segments(&nlls, mw, &batch.rejected_counts)?;
    Ok((nll_w, nll_l))
}

/// One `(objective, dropout, device)` snapshot of the sequential-vs-joint backward check: loss
/// sum, rewards, and every LoRA leaf gradient as bits; asserts the two schedules agree 0-ULP.
fn dpo_seq_vs_joint_snap(tag: &str, dev: Device, cfg: &DpoConfig, dropout: f64, seed_off: usize) -> (String, Vec<u32>) {
    let pair1 = PreferencePair::new(3, vec![1, 5, 9, 12, 18, 22], vec![1, 5, 9, 31, 44, 50, 55, 60]).unwrap();
    let pair2 = PreferencePair::new(2, vec![2, 8, 14, 19, 25, 27, 30], vec![2, 8, 41, 49]).unwrap();
    let batch = PreferenceBatch::new(vec![pair1, pair2], 0).unwrap();
    let label = format!("{tag} {dev:?} {:?} dropout={dropout}", cfg.kind);
    let mut m = build_pref_model(dev);
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout, seed: 41 + seed_off as u64, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    let refs = if cfg.kind == PreferenceLossKind::Dpo {
        Some(ref_pair_nll_sums(&mut m, &batch).unwrap())
    } else {
        None
    };
    let ref_nlls = refs.as_ref().map(|(w, l)| (w, l));
    // `None` (public `preference_batch_loss` path) and `Some((step, mb))` (trainer path, with a
    // non-zero step and micro-batch index so the chosen/rejected Philox keys `mb*2` / `mb*2 + 1`
    // are exercised).
    let dctx = if dropout == 0.0 { None } else { Some((5u32, 2u32)) };
    let leaves = m.adapter.as_ref().unwrap().params();

    let rw_seq = RefCell::new(None);
    let (l_seq, g_seq) = value_and_grad(
        |_| {
            let (lsum, rw, rl) = preference_loss_terms(&m, &batch, cfg, ref_nlls, dctx)?;
            *rw_seq.borrow_mut() = Some((rw, rl));
            Ok(lsum)
        },
        &leaves,
    )
    .unwrap();

    let rw_joint = RefCell::new(None);
    let (l_joint, g_joint) = value_and_grad(
        |_| {
            let (nll_w, nll_l) = joint_nll_sums(&m, &batch, dctx)?;
            let (lsum, rw, rl) = terms_from_nlls(&m, &batch, cfg, ref_nlls, &nll_w, &nll_l)?;
            *rw_joint.borrow_mut() = Some((rw, rl));
            Ok(lsum)
        },
        &leaves,
    )
    .unwrap();

    assert_eq!(l_seq.to_bits().unwrap(), l_joint.to_bits().unwrap(), "{label}: loss sum != joint");
    let (rw_s, rl_s) = rw_seq.into_inner().unwrap();
    let (rw_j, rl_j) = rw_joint.into_inner().unwrap();
    assert_eq!(rw_s.to_bits().unwrap(), rw_j.to_bits().unwrap(), "{label}: chosen rewards != joint");
    assert_eq!(rl_s.to_bits().unwrap(), rl_j.to_bits().unwrap(), "{label}: rejected rewards != joint");
    assert_eq!(g_seq.len(), g_joint.len(), "{label}: gradient leaf count");
    assert!(g_seq.len() >= 16, "{label}: expected all LoRA leaves, got {}", g_seq.len());
    assert!(
        g_seq.iter().any(|g| g.to_vec().unwrap().iter().any(|&v| v != 0.0)),
        "{label}: all gradients are zero"
    );
    let mut out: Vec<u32> = Vec::new();
    out.extend(l_seq.to_bits().unwrap());
    out.extend(rw_s.to_bits().unwrap());
    out.extend(rl_s.to_bits().unwrap());
    for (i, (a, b)) in g_seq.iter().zip(&g_joint).enumerate() {
        let (ga, gb) = (a.to_bits().unwrap(), b.to_bits().unwrap());
        assert_eq!(ga, gb, "{label}: gradient {i} != joint");
        out.extend(ga);
    }
    (label, out)
}

fn dpo_seq_vs_joint_gpu_cpu(tag: &str) {
    let cfgs = [DpoConfig::dpo(0.2), DpoConfig::simpo(2.0, 0.5), DpoConfig::orpo(0.25)];
    let mut per_device = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut snaps: Vec<(String, Vec<u32>)> = Vec::new();
        for (ci, cfg) in cfgs.iter().enumerate() {
            for dropout in [0.0f64, 0.1] {
                snaps.push(dpo_seq_vs_joint_snap(tag, dev, cfg, dropout, ci));
            }
        }
        per_device.push(snaps);
    }
    for ((la, ba), (lb, bb)) in per_device[0].iter().zip(&per_device[1]) {
        assert_eq!(ba, bb, "{la} vs {lb}: {tag} sequential DPO backward GPU != CPU");
    }
}

#[test]
fn dpo_sequential_pair_grad_zero_ulp_vs_joint() {
    dpo_seq_vs_joint_gpu_cpu("default");
}

struct ChunkForceGuard;

impl ChunkForceGuard {
    fn set(rows: usize) -> Self {
        LOSS_CHUNK_ROWS_FORCE.store(rows, Ordering::Relaxed);
        Self
    }
}

impl Drop for ChunkForceGuard {
    fn drop(&mut self) {
        LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    }
}

/// Forced small-chunk variant (`LOSS_CHUNK_ROWS_FORCE = 5`): the batch above has 8 chosen and 7
/// rejected target rows, all below the default `LOSS_CHUNK_ROWS = 128`, so the chunked
/// cross-entropy macro-node would otherwise never be built. With 5 rows per chunk the sequential
/// passes split chosen as `5 + 3` and rejected as `5 + 2` while the joint concatenation splits as
/// `5 + 5 + 5` (chunk boundaries misaligned across the two sequences); sequential and joint must
/// still agree 0-ULP on loss, rewards, and every gradient, `GPU == CPU`.
#[test]
fn dpo_sequential_pair_grad_forced_small_chunk_zero_ulp_vs_joint() {
    let _g = ChunkForceGuard::set(5);
    dpo_seq_vs_joint_gpu_cpu("chunk=5");
}
