#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Preference optimization (`DPO`, `SimPO`, `ORPO`) verification suite (`docs/FP_CONTRACT_DPO.md`):
//! - `log_sigmoid_f32` (`z = ±0.0` VJP == `0.5` exact, overflow-free across `[-100, +100]`) and
//!   `log1mexp_neg_f32` (`a -> 0+` cancellation-free Taylor crossover, finite VJP, `f64` oracle);
//! - `GPU == CPU` 0-ULP training across DPO, SimPO, and ORPO (composed with DoRA, LoRA+, dropout,
//!   and `modules_to_save`);
//! - `DetachedRefGuard` 0-ULP reference invariance across in-place `modules_to_save` updates;
//! - non-equivalent length-normalization and completion-mask checks.

mod prefixflow;

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use reference::rng::Rng;
use rustymetal::dpo::chat::{ChatDelimiters, parse_preference_jsonl};
use rustymetal::dpo::ref_cache::{
    NONE_SHA256, RefCacheKey, compute_ref_nlls, load_ref_cache, save_ref_cache_atomic,
};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferenceLossKind, PreferencePair, log_sigmoid_f32,
    log1mexp_neg_f32, preference_batch_loss, ref_pair_nll_sums,
};
use rustymetal::grad::value_and_grad;
use rustymetal::lora::{LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, TrainingCheckpointSchedule, Weights};
use rustymetal::{Array, Device, Dtype, Error, alloc, json, live_nodes, quantize};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use tmp_path::TmpPath;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const V: usize = 64;
const D: usize = 32;

#[test]
fn dpo_prefixflow_llama_tied_single_token_completions() {
    prefixflow::check_prefixflow_parity(
        "llama",
        1,
        1,
        TrainingCheckpointSchedule::Interval(1),
        [0, 0],
    );
}

#[test]
fn dpo_prefixflow_qwen2_biased_asymmetric_completions() {
    prefixflow::check_prefixflow_parity(
        "qwen2",
        256,
        5,
        TrainingCheckpointSchedule::Mask(vec![true, false, true]),
        [0, prefixflow::LAYERS],
    );
}

pub(super) fn build_pref_model(mlx4: bool, dev: Device) -> LlamaModel {
    let q = if mlx4 { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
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
            "rope_theta": 10000.0{q}
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(515);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap();
        if mlx4 && shape.len() == 2 && !name.starts_with("lm_head") && !name.contains("embed_tokens") {
            let base = name.trim_end_matches(".weight").to_string();
            let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
            arrays.insert(name, wq);
            arrays.insert(format!("{base}.scales"), sc);
            arrays.insert(format!("{base}.biases"), bi);
        } else {
            arrays.insert(name, a.astype(Dtype::BF16));
        }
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

#[test]
fn log_sigmoid_and_log1mexp_boundary_exactness_and_vjp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let zs: Vec<f32> = vec![-100.0, -40.0, -3.5, -1e-7, -0.0, 0.0, 1e-7, 2.25, 40.0, 100.0];
    let z_gpu = Array::from_slice(&zs, &[zs.len()], Device::Gpu).unwrap();
    let z_cpu = Array::from_slice(&zs, &[zs.len()], Device::Cpu).unwrap();
    let (yg, gg) = value_and_grad(|p| log_sigmoid_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&z_gpu)).unwrap();
    let (yc, gc) = value_and_grad(|p| log_sigmoid_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&z_cpu)).unwrap();
    let ls_gpu = log_sigmoid_f32(&z_gpu).unwrap();
    let ls_cpu = log_sigmoid_f32(&z_cpu).unwrap();
    assert_eq!(ls_gpu.to_bits().unwrap(), ls_cpu.to_bits().unwrap(), "log_sigmoid_f32 GPU != CPU");
    assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap());
    assert_eq!(gg[0].to_bits().unwrap(), gc[0].to_bits().unwrap(), "log_sigmoid_f32 VJP GPU != CPU");

    let g_vals = gg[0].to_vec().unwrap();
    // Crucial boundary invariant: at z = -0.0 (idx 4) and z = +0.0 (idx 5), VJP must be 0.5_f32 bit-for-bit!
    assert_eq!(g_vals[4].to_bits(), 0.5f32.to_bits(), "VJP at -0.0 != 0.5");
    assert_eq!(g_vals[5].to_bits(), 0.5f32.to_bits(), "VJP at +0.0 != 0.5");
    for (&z, y) in zs.iter().zip(ls_gpu.to_vec().unwrap()) {
        assert!(y.is_finite(), "log_sigmoid({z}) not finite: {y}");
        let yd = if z < -50.0 { f64::from(z) } else { -(1.0 + (-f64::from(z)).exp()).ln() };
        assert!((f64::from(y) - yd).abs() <= 1e-5 * (1.0 + yd.abs()), "z={z}: {y} vs {yd}");
    }

    let as_: Vec<f32> = vec![0.0, 1e-35, 1e-20, 1e-10, 1e-5, 9.9e-3, 1.01e-2, 0.5, 5.0, 50.0];
    let a_gpu = Array::from_slice(&as_, &[as_.len()], Device::Gpu).unwrap();
    let a_cpu = Array::from_slice(&as_, &[as_.len()], Device::Cpu).unwrap();
    let l1_gpu = log1mexp_neg_f32(&a_gpu).unwrap();
    let l1_cpu = log1mexp_neg_f32(&a_cpu).unwrap();
    assert_eq!(l1_gpu.to_bits().unwrap(), l1_cpu.to_bits().unwrap(), "log1mexp_neg_f32 GPU != CPU");
    let (_, ga_g) = value_and_grad(|p| log1mexp_neg_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&a_gpu)).unwrap();
    let (_, ga_c) = value_and_grad(|p| log1mexp_neg_f32(&p[0])?.try_sum(-1), std::slice::from_ref(&a_cpu)).unwrap();
    assert_eq!(ga_g[0].to_bits().unwrap(), ga_c[0].to_bits().unwrap(), "log1mexp_neg_f32 VJP GPU != CPU");
    for (i, (&a, y)) in as_.iter().zip(l1_gpu.to_vec().unwrap()).enumerate() {
        assert!(y.is_finite() && ga_g[0].to_vec().unwrap()[i].is_finite(), "non-finite at a={a}");
        if a >= 1e-20 {
            let ad = f64::from(a);
            let oracle = if ad < 1e-4 { ad.ln() - 0.5 * ad + ad * ad / 24.0 } else { (1.0 - (-ad).exp()).ln() };
            assert!((f64::from(y) - oracle).abs() <= 2e-6 * (1.0 + oracle.abs()), "a={a}: {y} vs {oracle}");
        }
    }
}

#[test]
fn dpo_simpo_orpo_gpu_eq_cpu_margins_and_detached_ref_guard() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let pair1 = PreferencePair::new(3, vec![1, 5, 9, 12, 18, 22], vec![1, 5, 9, 31, 44, 50, 55, 60]).unwrap();
    let pair2 = PreferencePair::new(2, vec![2, 8, 14, 19, 25, 27, 30], vec![2, 8, 41, 49]).unwrap();
    let batch = PreferenceBatch::new(vec![pair1.clone(), pair2.clone()], 0).unwrap();

    // JSONL parser & fail-closed checks.
    assert!(PreferencePair::new(0, vec![1, 2], vec![1, 3]).is_err());
    assert!(PreferencePair::new(2, vec![1, 2, 3], vec![1, 9, 4]).is_err());
    let parsed = parse_preference_jsonl(
        "{\"prompt\":\"hi\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
        "test.jsonl",
    )
    .unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(parse_preference_jsonl("{\"prompt\":\"hi\",\"chosen\":\"only\"}\n", "bad.jsonl").is_err());

    // 1. DPO with QDoRA (MLX 4-bit) + LoRA+ (ratio=8) + dropout (0.1) + `modules_to_save` (`with_all_norms` + `with_lm_head`):
    //    verifies step-0 ln(2) loss, GPU == CPU 0-ULP, rising margin, AND `DetachedRefGuard` 0-ULP reference invariance!
    let mut dpo_snaps = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build_pref_model(true, dev);
        let lcfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, dropout: 0.1, seed: 41, ..LoraConfig::all_linear() }
            .with_all_norms(&m)
            .with_lm_head();
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();

        let (ref_w0, ref_l0) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        let ref_bits0 = (ref_w0.to_bits().unwrap(), ref_l0.to_bits().unwrap());

        // Step-0 without dropout equals ln(2) bit-for-bit!
        let step0_loss = preference_batch_loss(&m, &batch, &DpoConfig::dpo(0.2), Some((&ref_w0, &ref_l0))).unwrap();
        let ln2 = reference::math::log_f32(2.0);
        assert_eq!(step0_loss.to_vec().unwrap()[0].to_bits(), ln2.to_bits(), "{dev:?}: step-0 DPO loss != ln(2)");

        let mut tr = DpoTrainer::new(&m, DpoConfig { label_smoothing: 0.05, ..DpoConfig::dpo(0.2) }, 3e-3, 0.0)
            .unwrap()
            .with_loraplus(&m, 8.0)
            .unwrap();
        let mut curve = Vec::new();
        for _ in 0..6 {
            let st = tr.step_batch(&mut m, &batch).unwrap();
            curve.push((st.loss.to_bits(), st.grad_norm.to_bits(), st.margin.to_bits()));
        }
        let first_margin = f32::from_bits(curve[0].2);
        let last_margin = f32::from_bits(curve[5].2);
        assert!(last_margin > first_margin, "{dev:?}: DPO margin did not improve ({first_margin} -> {last_margin})");
        assert!(f32::from_bits(curve[5].0) < f32::from_bits(curve[0].0), "{dev:?}: DPO loss did not drop");

        // DetachedRefGuard MUST recover the exact initial base model NLLs even after `modules_to_save` updated norms & lm_head in-place!
        let (ref_w1, ref_l1) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        assert_eq!((ref_w1.to_bits().unwrap(), ref_l1.to_bits().unwrap()), ref_bits0, "{dev:?}: DetachedRefGuard leaked trained modules_to_save into pi_ref!");

        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        dpo_snaps.push((curve, pbits));
    }
    assert_eq!(dpo_snaps[0], dpo_snaps[1], "DPO + QDoRA + LoRA+ + modules_to_save GPU != CPU");

    // 2. SimPO and ORPO (reference-free) + gradient accumulation (`step_accum`) GPU == CPU 0-ULP + asymmetric length check.
    for dcfg in [
        DpoConfig::simpo(2.0, 0.5),
        DpoConfig::orpo(0.25),
    ] {
        let mut snaps = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build_pref_model(false, dev);
            let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 19, ..LoraConfig::all_linear() };
            LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
            let mut tr = DpoTrainer::new(&m, dcfg, 4e-3, 0.0).unwrap();
            let mbs = [PreferenceBatch::single(pair1.clone()).unwrap(), PreferenceBatch::single(pair2.clone()).unwrap()];
            let mut curve = Vec::new();
            for _ in 0..6 {
                let st = tr.step_accum(&mut m, &mbs).unwrap();
                curve.push((st.loss.to_bits(), st.grad_norm.to_bits(), st.margin.to_bits()));
            }
            assert!(
                f32::from_bits(curve[5].2) > f32::from_bits(curve[0].2),
                "{:?} {dev:?}: margin did not improve",
                dcfg.kind
            );
            assert!(
                f32::from_bits(curve[5].0) < f32::from_bits(curve[0].0),
                "{:?} {dev:?}: loss did not decrease",
                dcfg.kind
            );
            let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
            snaps.push((curve, pbits));
        }
        assert_eq!(snaps[0], snaps[1], "{:?}: GPU != CPU", dcfg.kind);
    }

    // 3. Asymmetric completion length test: SimPO normalizes by `(n_w = 3, n_l = 5)` on `pair1`, whereas DPO sums unnormalized NLLs.
    let mut m_check = build_pref_model(false, Device::Cpu);
    LoraAdapter::new(&m_check, LoraConfig::all_linear()).unwrap().install_into(&mut m_check).unwrap();
    let single = PreferenceBatch::single(pair1).unwrap();
    let simpo_0 = preference_batch_loss(&m_check, &single, &DpoConfig { kind: PreferenceLossKind::Simpo, beta: 1.0, gamma: 0.0, lambda: 0.0, label_smoothing: 0.0 }, None).unwrap();
    let (rw, rl) = ref_pair_nll_sums(&mut m_check, &single).unwrap();
    let dpo_0 = preference_batch_loss(&m_check, &single, &DpoConfig::dpo(1.0), Some((&rw, &rl))).unwrap();
    // At step 0, DPO subtracts pi_ref so u = 0 => loss = ln(2); SimPO compares mean(-NLL_w/3) vs mean(-NLL_l/5) != 0 => loss != ln(2)!
    assert_ne!(simpo_0.to_vec().unwrap()[0].to_bits(), dpo_0.to_vec().unwrap()[0].to_bits());
}

#[test]
fn dpo_config_validation_trainer_guards_and_exact_scalar_loss_oracles() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use reference::math::{exp_f32, log_f32};
    use reference::ops::{add, div, mul, sub};
    use rustymetal::Error;

    // 1. Every DpoConfig::validate() boundary guard
    for bad in [
        DpoConfig::dpo(0.0),
        DpoConfig::dpo(-0.1),
        DpoConfig::dpo(f32::NAN),
        DpoConfig { label_smoothing: -0.01, ..DpoConfig::dpo(0.1) },
        DpoConfig { label_smoothing: 0.5, ..DpoConfig::dpo(0.1) },
        DpoConfig { label_smoothing: f32::NAN, ..DpoConfig::dpo(0.1) },
        DpoConfig::simpo(1.0, -0.1),
        DpoConfig::simpo(1.0, f32::NAN),
        DpoConfig::orpo(-0.1),
        DpoConfig::orpo(f32::NAN),
        DpoConfig { label_smoothing: 0.1, ..DpoConfig::orpo(0.25) },
    ] {
        assert!(matches!(bad.validate(), Err(Error::InvalidArgument(_))), "bad config accepted: {bad:?}");
    }

    // 2. Build model, take 1 training step so pi != pi_ref (u != 0), then check DPO+label_smoothing,
    //    SimPO+gamma, and ORPO+lambda 0-ULP against scalar reference arithmetic, plus DpoTrainer guards.
    let mut m = build_pref_model(false, Device::Gpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 23, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    let pair1 = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29, 3, 7]).unwrap(); // n_w=3, n_l=5
    let pair2 = PreferencePair::new(2, vec![2, 6, 10, 14], vec![2, 6, 18, 22, 26]).unwrap(); // n_w=2, n_l=3
    let single = PreferenceBatch::single(pair1.clone()).unwrap();
    let batch2 = PreferenceBatch::new(vec![pair1.clone(), pair2.clone()], 0).unwrap();

    let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 5e-3, 0.0).unwrap();
    assert!(matches!(tr.step_accum(&mut m, &[]), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))));

    // Accumulate 1 micro-batch, then tamper with adapter -> accumulate & apply must reject!
    let mb1 = PreferenceBatch::single(pair1).unwrap();
    let mb2 = PreferenceBatch::single(pair2).unwrap();
    tr.accumulate(&mut m, &mb1).unwrap();
    assert!(matches!(tr.step_batch(&mut m, &batch2), Err(Error::InvalidArgument(_))), "pending accum must block step_batch");
    let saved_ad = m.adapter.clone().unwrap();
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 99, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    assert!(matches!(tr.accumulate(&mut m, &mb2), Err(Error::InvalidArgument(_))), "changed weights must fail accumulate");
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))), "changed weights must fail apply");
    saved_ad.install_into(&mut m).unwrap();

    // Fresh trainer: step once so u != 0, and verify DpoStepStats fields
    let mut tr_ok = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 5e-3, 0.0).unwrap();
    let st0 = tr_ok.step_batch(&mut m, &single).unwrap();
    assert_eq!(st0.pairs, 1);
    assert!(st0.chosen_reward.is_finite() && st0.rejected_reward.is_finite());

    // Measure exact NLL sums (nll_w, nll_l) on current policy and reference policy
    let (rw_arr, rl_arr) = ref_pair_nll_sums(&mut m, &single).unwrap();
    let (rw, rl) = (rw_arr.to_vec().unwrap()[0], rl_arr.to_vec().unwrap()[0]);
    // Current policy NLLs: with DPO beta=1, eps=0 and ref=(0, 0), dw = -nll_w, dl = -nll_l
    let zero_s = Array::from_slice(&[0.0f32], &[1], Device::Gpu).unwrap();
    // Compute exact current nll_w and nll_l via lora::loss + completion_mask(prompt_len=2, len)
    let nll_w = mul(rustymetal::lora::loss(&m, &[1, 5, 9, 13, 17], &rustymetal::lora::completion_mask(2, 5)).unwrap().to_vec().unwrap()[0], 3.0);
    let nll_l = mul(rustymetal::lora::loss(&m, &[1, 5, 21, 25, 29, 3, 7], &rustymetal::lora::completion_mask(2, 7)).unwrap().to_vec().unwrap()[0], 5.0);
    let _ = zero_s;

    let log_sig = |z: f32| -> f32 {
        let a = -z.abs();
        let m = if z < 0.0 { z } else { 0.0 };
        sub(m, log_f32(add(1.0, exp_f32(a))))
    };

    // Oracle A: DPO with non-zero label_smoothing = 0.15 (0-ULP bit-exact; kills deleting label_smoothing!)
    let cfg_dpo_ls = DpoConfig { label_smoothing: 0.15, ..DpoConfig::dpo(0.3) };
    let got_dpo_ls = preference_batch_loss(&m, &single, &cfg_dpo_ls, Some((&rw_arr, &rl_arr))).unwrap().to_vec().unwrap()[0];
    let got_dpo_no_ls = preference_batch_loss(&m, &single, &DpoConfig::dpo(0.3), Some((&rw_arr, &rl_arr))).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_dpo_ls.to_bits(), got_dpo_no_ls.to_bits(), "label_smoothing had no effect");
    let u_dpo = mul(0.3, sub(sub(rw, nll_w), sub(rl, nll_l)));
    let want_dpo_ls = -add(mul(log_sig(u_dpo), 1.0 - 0.15), mul(log_sig(-u_dpo), 0.15));
    assert_eq!(got_dpo_ls.to_bits(), want_dpo_ls.to_bits(), "DPO smoothed loss {got_dpo_ls} != {want_dpo_ls}");

    // Oracle B: SimPO with gamma = 0.7 vs gamma = 0.0 (0-ULP bit-exact; kills dropping or mis-scaling gamma!)
    let got_simpo_g = preference_batch_loss(&m, &single, &DpoConfig::simpo(2.0, 0.7), None).unwrap().to_vec().unwrap()[0];
    let got_simpo_0 = preference_batch_loss(&m, &single, &DpoConfig::simpo(2.0, 0.0), None).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_simpo_g.to_bits(), got_simpo_0.to_bits(), "SimPO gamma had no effect");
    let u_simpo = sub(mul(2.0, sub(-div(nll_w, 3.0), -div(nll_l, 5.0))), 0.7);
    let want_simpo = -log_sig(u_simpo);
    assert_eq!(got_simpo_g.to_bits(), want_simpo.to_bits(), "SimPO loss {got_simpo_g} != {want_simpo}");

    // Oracle C: ORPO with lambda = 0.35 vs lambda = 1.0 (0-ULP bit-exact; kills dropping lambda!)
    let got_orpo_35 = preference_batch_loss(&m, &single, &DpoConfig::orpo(0.35), None).unwrap().to_vec().unwrap()[0];
    let got_orpo_10 = preference_batch_loss(&m, &single, &DpoConfig::orpo(1.0), None).unwrap().to_vec().unwrap()[0];
    assert_ne!(got_orpo_35.to_bits(), got_orpo_10.to_bits(), "ORPO lambda had no effect");
    let (aw, al) = (div(nll_w, 3.0), div(nll_l, 5.0));
    let l1mexp = |a: f32| -> f32 {
        let ac = a.max(1e-30);
        if ac < 1e-2 {
            add(sub(log_f32(ac), mul(ac, 0.5)), mul(mul(ac, ac), 1.0 / 24.0))
        } else {
            log_f32(sub(1.0, exp_f32(-ac)))
        }
    };
    let log_odds = add(sub(al, aw), sub(l1mexp(al), l1mexp(aw)));
    let want_orpo = sub(aw, mul(log_sig(log_odds), 0.35));
    assert_eq!(got_orpo_35.to_bits(), want_orpo.to_bits(), "ORPO loss {got_orpo_35} != {want_orpo}");
}

/// LoRA (`LoraTrainer`) and preference (`DpoTrainer`) training refuse a model with residual
/// steering attached, at construction and at every step, like full fine-tuning and imatrix.
#[test]
fn lora_and_dpo_trainers_refuse_attached_steering() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use rustymetal::Error;
    use rustymetal::lora::{LoraTrainer, completion_mask};
    use rustymetal::steer::{PositionTarget, ResidualSteer};
    let mut m = build_pref_model(false, Device::Cpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 5, ..LoraConfig::all_linear() }).unwrap().install_into(&mut m).unwrap();
    let mut lt = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let mut dt = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 1e-3, 0.0).unwrap();
    let dir = Array::from_slice(&[0.25f32; D], &[D], Device::Cpu).unwrap();
    m.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5).unwrap());
    let steered = |e: Option<Error>| matches!(e, Some(Error::InvalidArgument(ref s)) if s.contains("residual steering"));
    assert!(steered(LoraTrainer::new(&m, 1e-3, 0.0).err()), "LoraTrainer::new accepted a steered model");
    assert!(steered(DpoTrainer::new(&m, DpoConfig::dpo(0.25), 1e-3, 0.0).err()), "DpoTrainer::new accepted a steered model");
    let toks = [1u32, 5, 9, 13, 17];
    assert!(steered(lt.step(&mut m, &toks, &completion_mask(2, toks.len())).err()), "LoraTrainer::step trained under steering");
    let pair = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29]).unwrap();
    assert!(steered(dt.step_pair(&mut m, pair).err()), "DpoTrainer::step_pair trained under steering");
}

fn edge_pairs() -> Vec<PreferencePair> {
    vec![
        // prompt_len = 1, asymmetric completion lengths (2 vs 5)
        PreferencePair::new(1, vec![3, 11, 19], vec![3, 21, 25, 29, 33, 37]).unwrap(),
        // prompt_len = 3, longer chosen than rejected
        PreferencePair::new(3, vec![1, 5, 9, 12, 18, 22, 26, 30], vec![1, 5, 9, 41, 45]).unwrap(),
        // prompt_len = 2, equal completion lengths
        PreferencePair::new(2, vec![2, 8, 14, 20, 28], vec![2, 8, 34, 40, 46]).unwrap(),
    ]
}

fn dummy_key(pairs: &[PreferencePair], pad_id: u32, init_sha: &str) -> RefCacheKey {
    RefCacheKey::from_parts(
        pairs,
        &ChatDelimiters::raw(),
        true,
        "a".repeat(64),
        "b".repeat(64),
        init_sha.to_string(),
        pad_id,
    )
    .unwrap()
}

/// 0-ULP round-trip (`live -> save -> load -> to_bits()`), cross-device hit (GPU <-> CPU),
/// 3-step training equivalence (loss, rewards, grad_norm, final adapter bits), and invariance
/// across shuffled orderings, batch sizes, `step_accum_indexed`, `pad_id`, and `LOSS_CHUNK_ROWS_FORCE`.
#[test]
fn dpo_ref_cache_zero_ulp_roundtrip_training_equivalence_and_invariance() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("dpo-ref-cache-eq", "root");
    let pairs = edge_pairs();

    // 1. Live -> save -> load 0-ULP + cross-device load (Gpu saved, Cpu loaded & vice versa)
    let mut m_gpu = build_pref_model(true, Device::Gpu);
    let mut m_cpu = build_pref_model(true, Device::Cpu);
    let lcfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, dropout: 0.1, seed: 41, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m_gpu, lcfg.clone()).unwrap().install_into(&mut m_gpu).unwrap();
    LoraAdapter::new(&m_cpu, lcfg.clone()).unwrap().install_into(&mut m_cpu).unwrap();

    let (rw_live_gpu, rl_live_gpu) = compute_ref_nlls(&mut m_gpu, &pairs, 0).unwrap();
    let (rw_live_cpu, rl_live_cpu) = compute_ref_nlls(&mut m_cpu, &pairs, 0).unwrap();
    assert_eq!(rw_live_gpu.to_bits().unwrap(), rw_live_cpu.to_bits().unwrap());
    assert_eq!(rl_live_gpu.to_bits().unwrap(), rl_live_cpu.to_bits().unwrap());

    // Compare against batched live `ref_pair_nll_sums` across different pad_ids & LOSS_CHUNK_ROWS_FORCE
    for pad_id in [0u32, 63u32] {
        let b_all = PreferenceBatch::new(pairs.clone(), pad_id).unwrap();
        LOSS_CHUNK_ROWS_FORCE.store(2, Ordering::Relaxed);
        let (bw, bl) = ref_pair_nll_sums(&mut m_gpu, &b_all).unwrap();
        LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
        assert_eq!(bw.to_bits().unwrap(), rw_live_gpu.to_bits().unwrap(), "pad_id={pad_id} rw mismatch");
        assert_eq!(bl.to_bits().unwrap(), rl_live_gpu.to_bits().unwrap(), "pad_id={pad_id} rl mismatch");
    }

    let key = dummy_key(&pairs, 0, NONE_SHA256);
    let cache_path = root.join("refs.safetensors");
    save_ref_cache_atomic(&cache_path, &rw_live_gpu, &rl_live_gpu, &key, Device::Gpu).unwrap();
    let (rw_ld_gpu, rl_ld_gpu) = load_ref_cache(&cache_path, &key, Device::Gpu).unwrap();
    let (rw_ld_cpu, rl_ld_cpu) = load_ref_cache(&cache_path, &key, Device::Cpu).unwrap();
    assert_eq!(rw_ld_gpu.to_bits().unwrap(), rw_live_gpu.to_bits().unwrap());
    assert_eq!(rl_ld_gpu.to_bits().unwrap(), rl_live_gpu.to_bits().unwrap());
    assert_eq!(rw_ld_cpu.to_bits().unwrap(), rw_live_gpu.to_bits().unwrap());
    assert_eq!(rl_ld_cpu.to_bits().unwrap(), rl_live_gpu.to_bits().unwrap());

    // 2. 3-step training equivalence (live vs cached) with shuffled order, mixed batch sizes,
    //    grad accumulation (`step_accum_indexed`), non-zero pad_id, and `LOSS_CHUNK_ROWS_FORCE = 2`.
    let schedules: &[(&[usize], &[usize])] = &[
        (&[2, 0], &[]),        // step 0: step_batch_indexed with shuffled batch=2
        (&[1], &[2, 0]),       // step 1: step_accum_indexed with 2 micro-batches (1 + 2)
        (&[0, 2, 1], &[]),     // step 2: step_batch_indexed with batch=3
    ];
    for dev in [Device::Gpu, Device::Cpu] {
        let run_seq = |use_cache: bool| {
            let mut m = build_pref_model(true, dev);
            let cfg = LoraConfig { r: 4, alpha: 8.0, use_dora: true, dropout: 0.1, seed: 77, ..LoraConfig::all_linear() }
                .with_all_norms(&m)
                .with_lm_head();
            LoraAdapter::new(&m, cfg).unwrap().install_into(&mut m).unwrap();
            let mut tr = DpoTrainer::new(&m, DpoConfig { label_smoothing: 0.05, ..DpoConfig::dpo(0.2) }, 3e-3, 0.0)
                .unwrap()
                .with_loraplus(&m, 8.0)
                .unwrap();
            if use_cache {
                let (rw, rl) = load_ref_cache(&cache_path, &key, dev).unwrap();
                tr = tr.with_ref_cache(rw, rl).unwrap();
            }
            let mut stats = Vec::new();
            for (s, &(a, b)) in schedules.iter().enumerate() {
                let pad_id = if s % 2 == 0 { 0 } else { 63 };
                LOSS_CHUNK_ROWS_FORCE.store(if s == 1 { 2 } else { 0 }, Ordering::Relaxed);
                let st = if b.is_empty() {
                    let sub: Vec<_> = a.iter().map(|&i| pairs[i].clone()).collect();
                    let batch = PreferenceBatch::new(sub, pad_id).unwrap();
                    if use_cache { tr.step_batch_indexed(&mut m, &batch, a).unwrap() } else { tr.step_batch(&mut m, &batch).unwrap() }
                } else {
                    let b1 = PreferenceBatch::new(a.iter().map(|&i| pairs[i].clone()).collect(), pad_id).unwrap();
                    let b2 = PreferenceBatch::new(b.iter().map(|&i| pairs[i].clone()).collect(), pad_id).unwrap();
                    if use_cache {
                        tr.step_accum_indexed(&mut m, &[(b1, a.to_vec()), (b2, b.to_vec())]).unwrap()
                    } else {
                        tr.step_accum(&mut m, &[b1, b2]).unwrap()
                    }
                };
                LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
                stats.push((
                    st.loss.to_bits(),
                    st.grad_norm.to_bits(),
                    st.chosen_reward.to_bits(),
                    st.rejected_reward.to_bits(),
                    st.margin.to_bits(),
                ));
            }
            let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
            (stats, pbits)
        };
        let live = run_seq(false);
        let cached = run_seq(true);
        assert_eq!(cached, live, "{dev:?}: cached DPO training diverged from live DetachedRefGuard");
    }

    // 3. An isolated 1-ULP tamper on either cached reference side must change step loss bits.
    let tamper_first = |nll: &Array| {
        let mut bits = nll.to_bits().unwrap();
        bits[0] = bits[0].wrapping_add(1);
        let values: Vec<_> = bits.into_iter().map(f32::from_bits).collect();
        Array::from_slice(&values, &[pairs.len()], Device::Cpu).unwrap()
    };
    let tampered_w_path = root.join("tampered_w_1ulp.safetensors");
    let tampered_l_path = root.join("tampered_l_1ulp.safetensors");
    save_ref_cache_atomic(&tampered_w_path, &tamper_first(&rw_live_cpu), &rl_live_cpu, &key, Device::Cpu).unwrap();
    save_ref_cache_atomic(&tampered_l_path, &rw_live_cpu, &tamper_first(&rl_live_cpu), &key, Device::Cpu).unwrap();

    let fresh_training = || {
        let mut model = build_pref_model(true, Device::Cpu);
        LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap().install_into(&mut model).unwrap();
        let trainer = DpoTrainer::new(&model, DpoConfig::dpo(0.2), 1e-3, 0.0).unwrap();
        (model, trainer)
    };
    let b0 = PreferenceBatch::single(pairs[0].clone()).unwrap();
    let run_cached = |path: &std::path::Path| {
        let (mut model, trainer) = fresh_training();
        let (rw, rl) = load_ref_cache(path, &key, Device::Cpu).unwrap();
        let mut trainer = trainer.with_ref_cache(rw, rl).unwrap();
        trainer.step_batch_indexed(&mut model, &b0, &[0]).unwrap()
    };
    let (mut model, mut trainer) = fresh_training();
    let st_live = trainer.step_batch(&mut model, &b0).unwrap();
    let st_clean = run_cached(&cache_path);
    let st_tamp_w = run_cached(&tampered_w_path);
    let st_tamp_l = run_cached(&tampered_l_path);

    assert_eq!(st_clean.loss.to_bits(), st_live.loss.to_bits(), "clean cached loss did not match live loss bits");
    assert_ne!(st_clean.loss.to_bits(), st_tamp_w.loss.to_bits(), "1-ULP ref_nll_w tamper did not affect loss bits");
    assert_ne!(st_clean.loss.to_bits(), st_tamp_l.loss.to_bits(), "1-ULP ref_nll_l tamper did not affect loss bits");
}

/// Fail-closed `DpoTrainer` guards, atomic overwrite with zero orphan `.tmp.*`, and `--init-adapter`
/// cache-key isolation while preserving `pi_ref = base` (Slice 1 Design Lock).
#[test]
fn dpo_ref_cache_trainer_guards_atomic_save_and_init_adapter_isolation() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("dpo-ref-cache-guards", "root");
    let pairs = edge_pairs();
    let mut m = build_pref_model(false, Device::Cpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 5, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();

    // 1. with_ref_cache validation guards
    let rw_ok = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    let rl_ok = Array::from_slice(&[1.5f32, 2.5, 3.5], &[3], Device::Cpu).unwrap();
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::simpo(2.0, 0.5), 1e-3, 0.0).unwrap().with_ref_cache(rw_ok.clone(), rl_ok.clone()), Err(Error::InvalidArgument(_))));
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::orpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_ok.clone(), rl_ok.clone()), Err(Error::InvalidArgument(_))));
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_ok.astype(Dtype::F16), rl_ok.clone()), Err(Error::InvalidArgument(_))));
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_ok.try_reshape(&[3, 1]).unwrap(), rl_ok.clone()), Err(Error::InvalidArgument(_))));
    let rw_short = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_short, rl_ok.clone()), Err(Error::InvalidArgument(_))));
    let rw_nan = Array::from_slice(&[1.0f32, f32::NAN, 3.0], &[3], Device::Cpu).unwrap();
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_nan, rl_ok.clone()), Err(Error::InvalidArgument(_))));
    let rw_gpu = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3], Device::Gpu).unwrap();
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_gpu.clone(), rl_ok.clone()), Err(Error::InvalidArgument(_))));
    assert!(matches!(DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_gpu.clone(), rw_gpu), Err(Error::InvalidArgument(_))));

    // 2. Legacy unindexed methods refused fail-closed when ref_cache is set + index bounds checks
    let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap().with_ref_cache(rw_ok.clone(), rl_ok.clone()).unwrap();
    let b1 = PreferenceBatch::single(pairs[0].clone()).unwrap();
    assert!(matches!(tr.step_pair(&mut m, pairs[0].clone()), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_batch(&mut m, &b1), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.accumulate(&mut m, &b1), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_accum(&mut m, std::slice::from_ref(&b1)), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_batch_indexed(&mut m, &b1, &[0, 1]), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_batch_indexed(&mut m, &b1, &[3]), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_accum_indexed(&mut m, &[]), Err(Error::InvalidArgument(_))));

    // 3. Atomic save, overwrite, failed save leaves original intact & zero orphan .tmp.*
    let key = dummy_key(&pairs, 0, NONE_SHA256);
    let cache_path = root.join("atomic.safetensors");
    save_ref_cache_atomic(&cache_path, &rw_ok, &rl_ok, &key, Device::Cpu).unwrap();
    let orig_bytes = std::fs::read(&cache_path).unwrap();
    let has_tmp = |dir: &std::path::Path| {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."))
    };
    assert!(!has_tmp(&root), "orphan .tmp.* left after save");

    // Failed save (NaN payload) must preserve original bytes and leave no .tmp.*
    let bad_rw = Array::from_slice(&[f32::NAN, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    assert!(save_ref_cache_atomic(&cache_path, &bad_rw, &rl_ok, &key, Device::Cpu).is_err());
    assert_eq!(std::fs::read(&cache_path).unwrap(), orig_bytes, "failed save corrupted existing cache");
    assert!(!has_tmp(&root), "orphan .tmp.* left after failed save");

    // Missing parent directory fails with Io (no create_dir_all)
    assert!(matches!(save_ref_cache_atomic(&root.join("no_such_dir/c.st"), &rw_ok, &rl_ok, &key, Device::Cpu), Err(Error::Io(_))));

    // Atomic replacement updates file cleanly with zero orphan .tmp.*
    let rw_new = Array::from_slice(&[4.0f32, 5.0, 6.0], &[3], Device::Cpu).unwrap();
    save_ref_cache_atomic(&cache_path, &rw_new, &rl_ok, &key, Device::Cpu).unwrap();
    assert_ne!(std::fs::read(&cache_path).unwrap(), orig_bytes);
    assert!(!has_tmp(&root), "orphan .tmp.* left after atomic replace");
    let (ld_w, _) = load_ref_cache(&cache_path, &key, Device::Cpu).unwrap();
    assert_eq!(ld_w.to_bits().unwrap(), rw_new.to_bits().unwrap());

    // 4. --init-adapter cache-key isolation while keeping pi_ref = base
    let (base_rw, base_rl) = compute_ref_nlls(&mut m, &pairs, 0).unwrap();
    let mut tr_warm = DpoTrainer::new(&m, DpoConfig::dpo(0.2), 5e-3, 0.0).unwrap();
    tr_warm.step_batch(&mut m, &b1).unwrap(); // makes adapter weights non-zero (SFT-like)
    let ad_dir = root.join("init_ad");
    m.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    // Even with a non-zero loaded adapter, Slice 1 locks pi_ref = base (0-ULP equal to base)
    let (init_rw, init_rl) = compute_ref_nlls(&mut m, &pairs, 0).unwrap();
    assert_eq!(init_rw.to_bits().unwrap(), base_rw.to_bits().unwrap(), "pi_ref must remain base with --init-adapter");
    assert_eq!(init_rl.to_bits().unwrap(), base_rl.to_bits().unwrap());
    // Cache keys with vs without --init-adapter must NOT be interchangeable
    let init_sha = rustymetal::dpo::ref_cache::init_adapter_sha256(Some(&ad_dir)).unwrap();
    let key_init = dummy_key(&pairs, 0, &init_sha);
    let key_none = dummy_key(&pairs, 0, NONE_SHA256);
    let init_cache = root.join("init_cache.safetensors");
    save_ref_cache_atomic(&init_cache, &init_rw, &init_rl, &key_init, Device::Cpu).unwrap();
    assert!(matches!(
        load_ref_cache(&init_cache, &key_none, Device::Cpu),
        Err(Error::InvalidArgument(s)) if s.contains("init_adapter_sha256")
    ));
}

/// Addendum #3: `DetachedRefGuard` `no_grad` reference pass allocates 0 extra weight bytes
/// (`alloc::owned_bytes()` weight delta == 0, peak delta matches bare base model with 0 extra
/// bytes for suspending adapter + `modules_to_save`) and retains zero backward tape
/// (`live_nodes()` delta == 2 while `(rw, rl)` live, 0 once dropped).
#[test]
fn detached_ref_guard_zero_extra_weight_bytes_and_no_retained_tape() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let pair = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29]).unwrap();
    let batch = PreferenceBatch::single(pair).unwrap();

    for dev in [Device::Gpu, Device::Cpu] {
        // 1. Measure bare base-model forward peak (no adapter installed).
        let mut m = build_pref_model(false, dev);
        drop(ref_pair_nll_sums(&mut m, &batch).unwrap());
        alloc::clear_cache();
        let bare_owned0 = alloc::owned_bytes();
        alloc::reset_peak();
        let (rw0, rl0) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        let bare_peak_delta = alloc::peak_owned_bytes() - bare_owned0;
        drop((rw0, rl0));
        assert_eq!(alloc::owned_bytes() - bare_owned0, 0);

        // 2. Install LoRA + `modules_to_save` (`with_all_norms` + `with_lm_head`) and verify
        //    `DetachedRefGuard` adds 0 extra owned bytes (live AND peak) and retains 0 tape nodes.
        let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 11, ..LoraConfig::all_linear() }
            .with_all_norms(&m)
            .with_lm_head();
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        alloc::clear_cache();

        let weight_bytes_before = m.weight_bytes();
        let owned_before = alloc::owned_bytes();
        let nodes_before = live_nodes();
        alloc::reset_peak();

        let (rw, rl) = ref_pair_nll_sums(&mut m, &batch).unwrap();
        assert_eq!(m.weight_bytes(), weight_bytes_before, "{dev:?}: model weight_bytes changed during ref pass");
        assert_eq!(
            live_nodes() - nodes_before,
            2,
            "{dev:?}: DetachedRefGuard retained extra graph/backward-tape nodes beyond (rw, rl)"
        );
        let guarded_peak_delta = alloc::peak_owned_bytes() - owned_before;
        assert_eq!(
            guarded_peak_delta,
            bare_peak_delta,
            "{dev:?}: DetachedRefGuard added {} extra peak bytes over bare base forward",
            guarded_peak_delta - bare_peak_delta
        );

        drop((rw, rl));
        assert_eq!(
            alloc::owned_bytes() - owned_before,
            0,
            "{dev:?}: DetachedRefGuard leaked owned bytes (expected 0 extra weight bytes)"
        );
        assert_eq!(
            live_nodes() - nodes_before,
            0,
            "{dev:?}: DetachedRefGuard leaked live graph nodes after dropping outputs"
        );
    }
}

#[path = "dpo/anchored_token.rs"]
mod anchored_token;

#[test]
fn anchored_token_exact_killer() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    anchored_token::run();
    check_bound_objective_probes();
}


fn check_bound_objective_probes() {
    use rustymetal::dpo::WeightedPreferencePair;

    let dev = Device::Cpu;
    let mut m = build_pref_model(false, dev);
    LoraAdapter::new(&m, LoraConfig::default()).unwrap().install_into(&mut m).unwrap();
    let p = PreferencePair::new(1, vec![0, 1, 2, 3], vec![0, 2, 3, 4, 5]).unwrap();
    let ordinary = PreferenceBatch::single(p.clone()).unwrap();
    let weighted = PreferenceBatch::new_weighted(
        vec![WeightedPreferencePair::new(p, vec![1.0; 3], vec![1.0; 4], 1).unwrap()], 0,
    ).unwrap();
    let live = ref_pair_nll_sums(&mut m, &ordinary).unwrap();
    let cached = (
        Array::from_slice(&[1.0], &[1], dev).unwrap(),
        Array::from_slice(&[1.25], &[1], dev).unwrap(),
    );
    for (cfg, cache, data, refs) in [
        (DpoConfig::apo_down(0.2), false, &ordinary, Some((&live.0, &live.1))),
        (DpoConfig::apo_down(0.2), true, &ordinary, Some((&cached.0, &cached.1))),
        (DpoConfig::token_weighted(1.5, 0.25), false, &weighted, None),
    ] {
        let tr = DpoTrainer::new(&m, cfg, 1e-3, 0.0).unwrap();
        let expected = preference_batch_loss(&m, data, &cfg, refs).unwrap().to_bits().unwrap()[0];
        let probed = tr.probe_fwd_bwd_step(&mut m, 1, 3, 4, cache).unwrap();
        assert_eq!(probed.loss_sum.to_bits(), expected);
        assert_eq!(probed.forward_rows, 7);
        assert_eq!(tr.optimizer().steps(), 0);
        assert_eq!(tr.dropout_step(), 0);
    }
}

mod vfdpo;

#[test]
fn vfdpo_exact_killer() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    vfdpo::run();
}
