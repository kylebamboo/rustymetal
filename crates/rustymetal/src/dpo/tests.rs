//! Sequential chosen/rejected DPO backward proof (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §4):
//! the sequential `target_nlls` passes of [`pair_nll_sums`] and the pre-change joint
//! (concatenated chosen + rejected) `target_nlls` pass produce 0-ULP identical loss sums,
//! rewards, and parameter gradients for DPO, SimPO, and ORPO, with and without LoRA dropout,
//! and `GPU == CPU` 0-ULP.

use super::loss::*;
use super::trainer::requires_sequential_backward;
use super::*;
use crate::grad::value_and_grad;
use crate::inkling2::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopConfig, Inkling2LoopLayer, Inkling2Moe, ShortConvWeight,
};
use crate::lora::{LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, Targets, target_nlls};
use crate::moe::Experts;
use crate::nanbeige::NanbeigeLoop;
use crate::nn::{Config, Linear, LlamaModel, Projections, RmsNorm, Weights};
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
            let terms = preference_loss_terms(&m, &batch, cfg, ref_nlls, dctx)?;
            *rw_seq.borrow_mut() = Some((terms.chosen, terms.rejected));
            Ok(terms.loss)
        },
        &leaves,
    )
    .unwrap();

    let rw_joint = RefCell::new(None);
    let (l_joint, g_joint) = value_and_grad(
        |_| {
            let (nll_w, nll_l) = joint_nll_sums(&m, &batch, dctx)?;
            let terms = terms_from_scores(&m, &batch, cfg, ref_nlls, &nll_w, &nll_l)?;
            *rw_joint.borrow_mut() = Some((terms.chosen, terms.rejected));
            Ok(terms.loss)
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

fn mk_rand_f32(seed: u64, shape: &[usize], scale: f32, dev: Device) -> Array {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
    Array::from_slice(&vals, shape, dev).unwrap()
}

fn build_inkling2_model(dev: Device, loop_cfg: Option<Inkling2LoopConfig>) -> LlamaModel {
    let (v, d, h, hkv, hd, im, e, k) = (16usize, 8usize, 2usize, 2usize, 4usize, 8usize, 2usize, 1usize);
    let mk_lin = |s: u64, o: usize, i: usize| Linear::Dense { w: mk_rand_f32(s, &[o, i], 0.2, dev), bias: None };
    let mk_exps = |s: u64, o: usize, i: usize| Experts::Dense { w: mk_rand_f32(s, &[e, o, i], 0.2, dev) };
    let mk_norm = |n: usize| RmsNorm::new(Array::from_slice(&vec![1.0; n], &[n], dev).unwrap(), 1e-6);
    let sc_w = |s: u64, ch: usize| ShortConvWeight::from_weight(&mk_rand_f32(s, &[ch, 4], 0.2, dev)).unwrap();
    let ctrl = |s: u64| Inkling2Controller {
        down: mk_lin(s, 2, 2 * d),
        gain_forget: Projections::new(vec![mk_lin(s + 1, d, 2), mk_lin(s + 2, d, 2)]).unwrap(),
    };
    let mk_layer = |s: u64| Inkling2Layer {
        kind: Inkling2AttnKind::Swa { norm: mk_norm(d) },
        q_rel_sink_gate: Projections::new(vec![mk_lin(s, d, d), mk_lin(s + 1, 8, d), mk_lin(s + 2, 2, d), mk_lin(s + 3, d, d)]).unwrap(),
        k_proj: mk_lin(s + 4, d, d),
        v_proj: mk_lin(s + 5, d, d),
        o_proj: mk_lin(s + 6, d, d),
        q_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
        rel_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
        rel_bias_padded: mk_rand_f32(s + 7, &[5, 4], 0.1, dev),
        k_conv: sc_w(s + 8, d),
        v_conv: sc_w(s + 9, d),
        attn_post_conv: sc_w(s + 10, d),
        ffn_post_conv: sc_w(s + 11, d),
        attn_res_query: None,
        ffn_res_query: mk_rand_f32(s + 12, &[1, d], 0.1, dev),
        ffn_norm: mk_norm(d),
        moe: Inkling2Moe {
            router: mk_lin(s + 13, e, d),
            exp_probs_b: None,
            gate_up: mk_exps(s + 14, 2 * im, d),
            down: mk_exps(s + 15, d, im),
            top_k: k,
            intermediate_size: im,
            situ_beta: 1.0,
            situ_linear_beta: 0.5,
            route_scale: 1.0,
        },
    };
    let shell_cfg = Config::from_json(
        &json::parse(&format!(
            r#"{{"model_type":"llama","hidden_size":{d},"num_hidden_layers":0,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{im},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ))
        .unwrap(),
    )
    .unwrap();
    let mut shell_arrs = HashMap::new();
    shell_arrs.insert("model.embed_tokens.weight".into(), mk_rand_f32(1, &[v, d], 0.2, dev));
    shell_arrs.insert("model.norm.weight".into(), Array::from_slice(&vec![1.0; d], &[d], dev).unwrap());
    let mut m = LlamaModel::from_weights(shell_cfg, &Weights::from_arrays(shell_arrs), dev).unwrap();
    m.config.num_layers = 3;
    let loop_layers = if loop_cfg.is_some() {
        vec![Inkling2LoopLayer {
            msg_query: mk_rand_f32(201, &[4, d], 0.1, dev),
            ctrls: [ctrl(210), ctrl(220), ctrl(230), ctrl(240)],
        }]
    } else {
        Vec::new()
    };
    m.inkling2 = Some(Box::new(Inkling2Extra {
        config: Inkling2Config {
            vocab_size_unpadded: v,
            is_swa: vec![true, true, true],
            sliding_window: 4,
            relative_length: 4,
            relative_extent: 4,
            qk_clip: 8.0,
            relative_clip: 8.0,
            log_scale_floor: 4,
            log_scale_alpha: 0.1,
            shortconv_l_cache: 4,
            attn_res_block_size: 1,
            situ_beta: 1.0,
            situ_linear_beta: 0.5,
            route_scale: 1.0,
            final_logit_softcapping: 0.0,
            loop_cfg,
        },
        tok_norm: mk_norm(d),
        unit_d: Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(),
        unit_hd: Array::from_slice(&vec![1.0; hd], &[hd], dev).unwrap(),
        output_res_query: mk_rand_f32(200, &[1, d], 0.1, dev),
        layers: vec![mk_layer(20), mk_layer(50), mk_layer(80)],
        loop_layers,
    }));
    m
}

#[test]
fn requires_sequential_backward_guard_matrix() {
    let mut std_m = build_pref_model(Device::Cpu);
    std_m.checkpoint_every = 0;
    assert!(!requires_sequential_backward(&std_m), "standard ck=0 should use joint path");
    std_m.checkpoint_every = 1;
    assert!(requires_sequential_backward(&std_m), "standard ck=1 should use sequential path");
    std_m.checkpoint_every = 2;
    assert!(requires_sequential_backward(&std_m), "standard ck=2 should use sequential path");

    std_m.checkpoint_every = 0;
    std_m.nanbeige = Some(NanbeigeLoop::new(2, 1, false).unwrap());
    assert!(!requires_sequential_backward(&std_m), "nanbeige loops=1 ck=0 should use joint path");
    std_m.nanbeige = Some(NanbeigeLoop::new(2, 2, false).unwrap());
    assert!(requires_sequential_backward(&std_m), "nanbeige loops=2 ck=0 should use sequential path");

    let mut ik_none = build_inkling2_model(Device::Cpu, None);
    ik_none.checkpoint_every = 0;
    assert!(!requires_sequential_backward(&ik_none), "inkling2 loop_cfg=None ck=0 should use joint path");
    ik_none.checkpoint_every = 1;
    assert!(requires_sequential_backward(&ik_none), "inkling2 loop_cfg=None ck=1 should use sequential path");

    let mut ik_one = build_inkling2_model(
        Device::Cpu,
        Some(Inkling2LoopConfig { core_start: 1, core_end: 2, num_passes: 1, gate_rank: 2 }),
    );
    ik_one.checkpoint_every = 0;
    assert!(!requires_sequential_backward(&ik_one), "inkling2 num_passes=1 ck=0 should use joint path");
    ik_one.checkpoint_every = 1;
    assert!(requires_sequential_backward(&ik_one), "inkling2 num_passes=1 ck=1 should use sequential path");

    let mut ik_zero = build_inkling2_model(
        Device::Cpu,
        Some(Inkling2LoopConfig { core_start: 1, core_end: 2, num_passes: 0, gate_rank: 2 }),
    );
    ik_zero.checkpoint_every = 0;
    assert!(!requires_sequential_backward(&ik_zero), "inkling2 num_passes=0 ck=0 should use joint path");

    for passes in [2usize, 3] {
        let mut ik_loop = build_inkling2_model(
            Device::Cpu,
            Some(Inkling2LoopConfig { core_start: 1, core_end: 2, num_passes: passes, gate_rank: 2 }),
        );
        for ck in [0usize, 1, 2] {
            ik_loop.checkpoint_every = ck;
            assert!(
                requires_sequential_backward(&ik_loop),
                "inkling2 num_passes={passes} ck={ck} must use sequential path"
            );
        }
    }
}

/// Looped `Inkling-2` (`num_passes = 3`) DPO training produces 0-ULP bit-identical loss,
/// rewards, grad_norm, and updated LoRA weights across `checkpoint_every in {0, 1, 2}` and
/// `GPU == CPU`.
#[test]
fn dpo_inkling2_loop_checkpoint_parity_zero_ulp() {
    let pair1 = PreferencePair::new(2, vec![1, 3, 5, 7, 9], vec![1, 3, 11, 13, 14, 15]).unwrap();
    let pair2 = PreferencePair::new(2, vec![2, 4, 6, 8, 10, 12], vec![2, 4, 14, 15]).unwrap();
    let batch = PreferenceBatch::new(vec![pair1, pair2], 0).unwrap();
    let loop_cfg = Some(Inkling2LoopConfig { core_start: 1, core_end: 2, num_passes: 3, gate_rank: 2 });
    let lcfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        dropout: 0.1,
        target_modules: Targets::Modules(vec!["q_proj".into(), "o_proj".into()]),
        seed: 77,
        ..LoraConfig::default()
    };

    let mut ref_snap: Option<Vec<u32>> = None;
    for dev in [Device::Gpu, Device::Cpu] {
        for ck in [0usize, 1, 2] {
            let mut m = build_inkling2_model(dev, loop_cfg.clone());
            m.checkpoint_every = ck;
            let mut ad = LoraAdapter::new(&m, lcfg.clone()).unwrap();
            let ps: Vec<Array> = ad
                .params()
                .into_iter()
                .enumerate()
                .map(|(k, p)| if k % 2 == 1 { mk_rand_f32(500 + k as u64, p.shape(), 0.2, dev) } else { p })
                .collect();
            ad.set_params(ps).unwrap();
            ad.install_into(&mut m).unwrap();

            let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.2), 1e-2, 0.01).unwrap();
            let stats = tr.step_batch(&mut m, &batch).unwrap();
            assert!(stats.grad_norm > 0.0, "{dev:?} ck={ck}: expected non-zero grad_norm");

            let mut snap = vec![
                stats.loss.to_bits(),
                stats.grad_norm.to_bits(),
                stats.chosen_reward.to_bits(),
                stats.rejected_reward.to_bits(),
            ];
            for p in m.adapter.as_ref().unwrap().params() {
                snap.extend(p.to_bits().unwrap());
            }
            match &ref_snap {
                None => ref_snap = Some(snap),
                Some(want) => assert_eq!(&snap, want, "{dev:?} ck={ck}: looped Inkling-2 DPO != reference 0-ULP"),
            }
        }
    }
}
