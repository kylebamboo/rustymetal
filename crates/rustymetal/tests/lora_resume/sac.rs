#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Op-level SAC (`train-p2-4c-op-level-sac`) exact parity, checkpoint fork-resume, and DPO/ref
//! isolation contract tests (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6,
//! `docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::{L, ModelKind, TmpPath, V, alloc_guard, assert_zero_ulp, build_model, capture_result, make_examples, run_steps};
use reference::rng::Rng;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefPolicyMode,
    compute_ref_nlls_with_mode, policy_pair_nll_sums, requires_sequential_backward,
};
use rustymetal::extent::checkpoint_replay_count_for_test;
use rustymetal::grad::value_and_grad;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SaveReason, SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256,
    in_memory_model_sha256, peek_trainer_state, save_periodic_checkpoint, step_dir_name,
};
use rustymetal::lora::{
    Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, OPTIMIZER_STATE_FILE,
    TRAINER_STATE_FILE, loss_with_dropout, override_adapter,
};
use rustymetal::nn::{
    Config, ERR_SAC_UNSUPPORTED_MODEL, LlamaModel, Mixer, SacDecoderFamily,
    TrainingCheckpointSchedule, Weights,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Dtype, Error, json};
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
fn build_dense_custom(
    model_type: &str,
    with_qk_norm: bool,
    with_bias: bool,
    embed_dt: Dtype,
    weight_dt: Dtype,
    norm_dt: Dtype,
    dev: Device,
    seed: u64,
) -> LlamaModel {
    let (d, h, hkv, hd, f) = (64usize, 4usize, 2usize, 32usize, 128usize);
    let cfg_s = format!(
        r#"{{"model_type":"{model_type}","hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false,"attention_bias":{with_bias}}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
    let mut r = Rng::new(seed);
    let mut map = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap();
        let a = if dt == Dtype::F32 { a } else { a.astype(dt) };
        map.insert(name, a);
    };
    add("model.embed_tokens.weight".into(), &[V, d], 0.8, 0.0, embed_dt);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, kk], 0.5 / (kk as f32).sqrt(), 0.0, weight_dt);
            if with_bias && n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), &[o], 0.05, 0.0, weight_dt);
            }
        }
        if with_qk_norm {
            add(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0, norm_dt);
            add(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0, norm_dt);
        }
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.5 / (d as f32).sqrt(), 0.0, weight_dt);
        add(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.5 / (d as f32).sqrt(), 0.0, weight_dt);
        add(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.5 / (f as f32).sqrt(), 0.0, weight_dt);
        add(format!("{p}.input_layernorm.weight"), &[d], 0.2, 1.0, norm_dt);
        add(format!("{p}.post_attention_layernorm.weight"), &[d], 0.2, 1.0, norm_dt);
    }
    add("model.norm.weight".into(), &[d], 0.2, 1.0, norm_dt);
    add("lm_head.weight".into(), &[V, d], 0.5 / (d as f32).sqrt(), 0.0, weight_dt);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
        .unwrap()
        .with_sac_family(SacDecoderFamily::from_tag(model_type))
}

/// Seed non-zero `lora_B` (and all adapter params) deterministically so step-0 forward AND upstream
/// `dX` through `y_base + B @ A @ drop(h)` are both live in the very first `value_and_grad` call.
fn seed_nonzero_params(model: &mut LlamaModel, seed: u64) {
    let mut r = Rng::new(seed);
    let dev = model.device;
    let mut ad = model.adapter.take().unwrap();
    let seeded: Vec<Array> = ad
        .params()
        .iter()
        .map(|p| {
            let n = p.size();
            let vals: Vec<f32> = (0..n).map(|_| r.uniform(-0.08, 0.08)).collect();
            Array::from_slice(&vals, p.shape(), dev).unwrap()
        })
        .collect();
    ad.set_params_into(seeded, model).unwrap();
    model.adapter = Some(ad);
}

fn resolve_live_saved_leaf(model: &LlamaModel, name: &str) -> Option<Array> {
    if name == "model.norm.weight" {
        return Some(model.norm.weight.clone());
    }
    let rest = name.strip_prefix("model.layers.")?;
    let (idx_s, tail) = rest.split_once('.')?;
    let idx: usize = idx_s.parse().ok()?;
    let blk = &model.layers[idx];
    match tail {
        "input_layernorm.weight" => Some(blk.input_norm.weight.clone()),
        "post_attention_layernorm.weight" => Some(blk.post_attn_norm.weight.clone()),
        "self_attn.q_norm.weight" => match &blk.mixer {
            Mixer::Attention(a) => a.q_norm.as_ref().map(|n| n.weight.clone()),
            _ => None,
        },
        "self_attn.k_norm.weight" => match &blk.mixer {
            Mixer::Attention(a) => a.k_norm.as_ref().map(|n| n.weight.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn raw_loss_and_grad_bits(
    model: &LlamaModel,
    tokens: &[u32],
    mask: &[bool],
    step: u32,
    micro_batch: u32,
) -> (u32, Vec<Vec<u32>>) {
    let ad = model.adapter.as_ref().unwrap();
    let masters = ad.params();
    let names = ad.param_names();
    let leaves: Vec<Array> = masters
        .into_iter()
        .zip(names.iter())
        .map(|(m, name)| resolve_live_saved_leaf(model, name).unwrap_or(m))
        .collect();
    let (loss, grads) =
        value_and_grad(|_| loss_with_dropout(model, tokens, mask, step, micro_batch), &leaves).unwrap();
    let mut roots: Vec<&Array> = Vec::with_capacity(grads.len() + 1);
    roots.push(&loss);
    roots.extend(grads.iter());
    rustymetal::eval(&roots).unwrap();
    let l_bits = loss.to_bits().unwrap()[0];
    let g_bits = grads.iter().map(|g| g.to_bits().unwrap()).collect();
    (l_bits, g_bits)
}

#[allow(clippy::too_many_arguments)]
fn assert_sac_matches_baseline_grads(
    label: &str,
    mut m_base: LlamaModel,
    mut m_sac: LlamaModel,
    tokens: &[u32],
    mask: &[bool],
    step: u32,
    mb: u32,
    expect_nonzero_layer0: bool,
) {
    m_base.apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(0)).unwrap();
    m_sac.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
    assert!(!m_base.sac_enabled() && m_sac.sac_enabled(), "{label}: schedule flags");

    let rc0 = checkpoint_replay_count_for_test();
    let (l_base, g_base) = raw_loss_and_grad_bits(&m_base, tokens, mask, step, mb);
    let rc1 = checkpoint_replay_count_for_test();
    assert_eq!(rc1 - rc0, 0, "{label}: baseline interval 0 must not replay");

    let (l_sac, g_sac) = raw_loss_and_grad_bits(&m_sac, tokens, mask, step, mb);
    let rc2 = checkpoint_replay_count_for_test();
    assert_eq!(
        rc2 - rc1,
        m_sac.layers.len() as u64,
        "{label}: SAC must execute exactly L layer replays"
    );
    assert_eq!(l_sac, l_base, "{label}: raw loss bits differ ({} vs {})", f32::from_bits(l_sac), f32::from_bits(l_base));
    assert_eq!(g_sac.len(), g_base.len(), "{label}: grad count mismatch");
    for (idx, (gs, gb)) in g_sac.iter().zip(&g_base).enumerate() {
        assert_eq!(gs, gb, "{label}: pre-update grad[{idx}] differs (not 0-ULP)");
    }
    if expect_nonzero_layer0 {
        assert!(
            g_sac[0].iter().any(|&b| b != 0 && b != 0x8000_0000),
            "{label}: layer-0 pre-update grad must be non-zero (proving live dX)"
        );
        let names = m_sac.adapter.as_ref().unwrap().param_names();
        if let Some(idx) = names
            .iter()
            .position(|n| n == "model.layers.0.input_layernorm.weight")
        {
            let norm_g = &g_sac[idx];
            assert!(
                norm_g.iter().any(|&b| b != 0 && b != 0x8000_0000),
                "{label}: live layer-0 saved input_layernorm cotangent must be non-zero"
            );
        }
    }
}

#[test]
fn dense_sac_matches_uncheckpointed_gradients_and_loss() {
    let _g = alloc_guard();
    let tokens = [3u32, 9, 14, 22, 5, 18, 27, 41];
    let mask = [false, false, true, true, true, true, true, true];
    let lcfg_drop = |seed: u64, dora: bool| LoraConfig {
        r: 4,
        alpha: 8.0,
        dropout: 0.25,
        seed,
        use_dora: dora,
        ..LoraConfig::all_linear()
    };

    // 1. Dense Llama (no Q/K norm) and Qwen3 (with Q/K norm) on CPU & Metal GPU:
    //    nonzero B, nonzero dropout, trainable norms, distinct Philox slots, repeated-run check.
    for dev in [Device::Cpu, Device::Gpu] {
        for (family, qk_norm) in [("llama", false), ("qwen3", true)] {
            let make = |seed: u64| {
                let mut m = build_dense_custom(family, qk_norm, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 701);
                let cfg = lcfg_drop(seed, false).with_all_norms(&m);
                LoraAdapter::new(&m, cfg).unwrap().install_into(&mut m).unwrap();
                seed_nonzero_params(&mut m, 911);
                m
            };
            let m_base = make(17);
            let m_sac = make(17);
            let label = format!("{family}_{dev:?}_slot0");
            assert_sac_matches_baseline_grads(&label, m_base, m_sac, &tokens, &mask, 2, 1, true);

            // Distinct Philox slot (micro_batch 1 vs 3) and different seed must alter gradients,
            // proving dropout snapshot/restore is live during SAC replay.
            let mut m_slot_a = make(17);
            let mut m_slot_b = make(17);
            let mut m_seed_b = make(19);
            m_slot_a.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
            m_slot_b.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
            m_seed_b.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
            let (la, ga) = raw_loss_and_grad_bits(&m_slot_a, &tokens, &mask, 2, 1);
            let (la_rep, ga_rep) = raw_loss_and_grad_bits(&m_slot_a, &tokens, &mask, 2, 1);
            assert_eq!((la, &ga), (la_rep, &ga_rep), "{family}_{dev:?}: repeated SAC run diverged");
            let (_, gb) = raw_loss_and_grad_bits(&m_slot_b, &tokens, &mask, 2, 3);
            let (_, gc) = raw_loss_and_grad_bits(&m_seed_b, &tokens, &mask, 2, 1);
            assert_ne!(ga, gb, "{family}_{dev:?}: distinct Philox micro_batch slot must change SAC grads");
            assert_ne!(ga, gc, "{family}_{dev:?}: distinct dropout seed must change SAC grads");
        }
    }

    // 2. Whole-pipeline DoRA and IA3 adapter arms (with nonzero dropout on DoRA, FFN input scale on IA3).
    for dev in [Device::Cpu, Device::Gpu] {
        let make_dora = || {
            let mut m = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 709);
            let cfg = lcfg_drop(29, true).with_all_norms(&m);
            LoraAdapter::new(&m, cfg).unwrap().install_into(&mut m).unwrap();
            seed_nonzero_params(&mut m, 919);
            m
        };
        assert_sac_matches_baseline_grads(&format!("dora_{dev:?}"), make_dora(), make_dora(), &tokens, &mask, 1, 0, true);

        let make_ia3 = || {
            let mut m = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 713);
            let ic = Ia3Config {
                modules_to_save: vec!["input_layernorm".into(), "post_attention_layernorm".into()],
                ..Ia3Config::default()
            };
            LoraAdapter::new_ia3(&m, ic).unwrap().install_into(&mut m).unwrap();
            m
        };
        assert_sac_matches_baseline_grads(&format!("ia3_{dev:?}"), make_ia3(), make_ia3(), &tokens, &mask, 0, 0, true);
    }

    // 3. Projection-level biased Qwen2, mixed F32-input/16-bit-weight (BF16 & F16), MLX 4-bit
    //    quantized, and GGUF Q8_0 dense arms.
    for dev in [Device::Cpu, Device::Gpu] {
        let make_biased = || {
            let mut m = build_dense_custom("qwen2", false, true, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 721);
            LoraAdapter::new(&m, lcfg_drop(31, false)).unwrap().install_into(&mut m).unwrap();
            seed_nonzero_params(&mut m, 929);
            m
        };
        assert_sac_matches_baseline_grads(&format!("qwen2_biased_{dev:?}"), make_biased(), make_biased(), &tokens, &mask, 0, 2, true);

        for (tag, proj_dt) in [("mixed_f32_bf16", Dtype::BF16), ("mixed_f32_f16", Dtype::F16)] {
            let make_mixed = || {
                let mut m = build_dense_custom("qwen3", true, false, Dtype::F32, proj_dt, Dtype::F32, dev, 727);
                assert_eq!(m.activation_dtype(), Dtype::F32, "{tag}: mixed fixture must keep F32 activations");
                LoraAdapter::new(&m, lcfg_drop(37, false).with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
                seed_nonzero_params(&mut m, 937);
                m
            };
            assert_sac_matches_baseline_grads(&format!("{tag}_{dev:?}"), make_mixed(), make_mixed(), &tokens, &mask, 1, 1, true);
        }

        for (tag, kind) in [("mlx4", ModelKind::Mlx4), ("gguf_q8", ModelKind::GgufQ8)] {
            let make_q = || {
                let mut m = build_model(kind, dev, 733);
                LoraAdapter::new(&m, lcfg_drop(41, false)).unwrap().install_into(&mut m).unwrap();
                seed_nonzero_params(&mut m, 941);
                m
            };
            assert_sac_matches_baseline_grads(&format!("{tag}_{dev:?}"), make_q(), make_q(), &tokens, &mask, 0, 0, true);
        }
    }

    // 4. Multi-step AdamW parity (3 steps, accum=2, dropout > 0) vs Interval(0) on CPU & GPU.
    let examples = make_examples(6);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 1e-4, 1, 3).unwrap();
    for dev in [Device::Cpu, Device::Gpu] {
        let run_sched = |sc: TrainingCheckpointSchedule| {
            let mut m = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 743);
            LoraAdapter::new(&m, lcfg_drop(43, false).with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
            m.apply_checkpoint_schedule(sc).unwrap();
            let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
            let mut next = 0;
            let st = run_steps(&mut m, &mut tr, sched, &examples, 2, 2, 0, 0, 3, &mut next);
            capture_result(&m, &tr, st)
        };
        let base = run_sched(TrainingCheckpointSchedule::Interval(0));
        let sac = run_sched(TrainingCheckpointSchedule::Sac);
        assert_zero_ulp(&format!("multi_step_sac_vs_interval0_{dev:?}"), &base, &sac);
    }
}

fn sample_dpo_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair { chosen_tokens: vec![1, 2, 3, 4, 5, 6], rejected_tokens: vec![1, 2, 7, 8, 9], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![3, 4, 5, 6, 7, 8], rejected_tokens: vec![3, 4, 9, 10, 11, 12], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![5, 6, 7, 8, 9], rejected_tokens: vec![5, 6, 11, 12, 13], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![7, 8, 9, 10, 11], rejected_tokens: vec![7, 8, 13, 14, 15], prompt_len: 2 },
    ]
}

#[test]
fn sac_checkpoint_fork_restores_plan_and_bits() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("sac_ckpt_fork", "root");
    let examples = make_examples(6);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 1, 4).unwrap();
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout: 0.2, seed: 53, ..LoraConfig::all_linear() };

    let mk_meta = |bm: &str, tk: &str, next: usize, plan: Option<SavedTrainPlan>| TrainerCheckpointMeta {
        base_model_sha256: bm.to_string(),
        tokenizer_sha256: tk.to_string(),
        dataset_sha256: ds_sha.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 2,
        next_example_idx: next,
        dataset_len: examples.len(),
        schedule: sched,
        train_plan: plan,
    };

    // 1. Uninterrupted vs periodic, yield, and final SAC checkpoints (LoRA, 0-ULP).
    let (bm_sha, tok_sha, full_res) = {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
        m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
        let mut next = 0;
        let s0 = run_steps(&mut m, &mut tr, sched, &examples, 1, 2, 0, 0, 2, &mut next);
        // Periodic snapshot at step 2.
        let p_meta = mk_meta(&bm, &tk, next, Some(SavedTrainPlan::Sac));
        save_periodic_checkpoint(&tmp.join("out_per"), 2, 4, None, &[], |d| {
            tr.save_checkpoint_with_reason(d, &m, &p_meta, Some(SaveReason::PeriodicStep))
        })
        .unwrap();
        // Cooperative-yield snapshot at step 2.
        tr.save_checkpoint_with_reason(tmp.join("out_yield"), &m, &p_meta, Some(SaveReason::CooperativeYield)).unwrap();
        let s1 = run_steps(&mut m, &mut tr, sched, &examples, 1, 2, 0, 2, 4, &mut next);
        // Final snapshot at step 4.
        let f_meta = mk_meta(&bm, &tk, next, Some(SavedTrainPlan::Sac));
        tr.save_checkpoint_with_reason(tmp.join("out_final"), &m, &f_meta, Some(SaveReason::Completed)).unwrap();
        let mut all = s0;
        all.extend(s1);
        (bm, tk, capture_result(&m, &tr, all))
    };

    let periodic_dir = tmp.join("out_per").join("checkpoints").join(step_dir_name(2));
    for (tag, dir) in [("periodic", periodic_dir.as_path()), ("yield", tmp.join("out_yield").as_path())] {
        let peeked = peek_trainer_state(dir, false).unwrap();
        assert_eq!(peeked.train_plan, Some(SavedTrainPlan::Sac), "{tag}: peek must decode SavedTrainPlan::Sac");
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        assert!(!m.sac_enabled(), "{tag}: fresh model starts with SAC off");
        let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        expect.batch = Some(1);
        expect.accum = Some(2);
        expect.expected_checkpoint_id = Some(peeked.checkpoint_id.clone());
        let mut loaded = LoraTrainer::from_checkpoint(dir, &mut m, &expect).unwrap();
        assert!(m.sac_enabled(), "{tag}: from_checkpoint must atomically install SAC before Phase B");
        assert_eq!(loaded.state.train_plan, Some(SavedTrainPlan::Sac));
        let mut next = loaded.next_example_idx;
        let tail = run_steps(&mut m, &mut loaded.trainer, sched, &examples, 1, 2, 0, 2, 4, &mut next);
        let mut combined = full_res.stats[..2].to_vec();
        combined.extend(tail);
        let resumed = capture_result(&m, &loaded.trainer, combined);
        assert_zero_ulp(&format!("lora_sac_resume_{tag}"), &full_res, &resumed);
    }
    assert_eq!(peek_trainer_state(&tmp.join("out_final"), true).unwrap().train_plan, Some(SavedTrainPlan::Sac));

    // 2. Manifest tamper tests fail `checkpoint_id` / schema BEFORE opening `optimizer_state.safetensors`.
    let raw_sac = fs::read_to_string(tmp.join("out_yield").join(TRAINER_STATE_FILE)).unwrap();
    let plan_needle = "  \"train_plan\": {\"checkpoint_every\":null,\"ckpt_mask\":null,\"ckpt_mode\":\"sac\"},\n";
    assert!(raw_sac.contains(plan_needle), "unexpected SAC train_plan encoding: {raw_sac}");
    for (name, mutated, expect_ckpt_id) in [
        (
            "mutate_sac_to_interval",
            raw_sac.replace(
                "{\"checkpoint_every\":null,\"ckpt_mask\":null,\"ckpt_mode\":\"sac\"}",
                "{\"checkpoint_every\":0,\"ckpt_mask\":null,\"ckpt_mode\":\"interval\"}",
            ),
            true,
        ),
        ("remove_sac_plan", raw_sac.replacen(plan_needle, "", 1), true),
        ("invalid_sac_with_every", raw_sac.replace("\"checkpoint_every\":null", "\"checkpoint_every\":1"), false),
        ("invalid_sac_with_mask", raw_sac.replace("\"ckpt_mask\":null", "\"ckpt_mask\":[true]"), false),
    ] {
        let d = tmp.join(name);
        fs::create_dir_all(&d).unwrap();
        fs::copy(tmp.join("out_yield").join("adapter_config.json"), d.join("adapter_config.json")).unwrap();
        fs::copy(tmp.join("out_yield").join("adapter_model.safetensors"), d.join("adapter_model.safetensors")).unwrap();
        // Corrupt optimizer payload so any attempt to open/parse it would NOT produce checkpoint_id/schema error.
        fs::write(d.join(OPTIMIZER_STATE_FILE), b"CORRUPT_OPTIMIZER").unwrap();
        fs::write(d.join(TRAINER_STATE_FILE), mutated).unwrap();
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let err = LoraTrainer::from_checkpoint(&d, &mut m, &expect).err().unwrap();
        assert!(
            matches!(err, Error::Format(_)),
            "{name}: expected Format tamper/schema refusal before optimizer open, got {err:?}"
        );
        if expect_ckpt_id {
            assert!(err.to_string().contains("checkpoint_id mismatch"), "{name}: expected checkpoint_id mismatch, got {err}");
        }
        assert!(!err.to_string().contains(OPTIMIZER_STATE_FILE), "{name}: must fail before opening optimizer_state: {err}");
    }

    // Injecting `train_plan: Sac` into a legacy checkpoint must fail `checkpoint_id` before optimizer open.
    {
        let leg = tmp.join("legacy_base");
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
        let tr = LoraTrainer::new(&m, sched.max_lr, 0.0).unwrap();
        tr.save_checkpoint(&leg, &m, &mk_meta(&bm_sha, &tok_sha, 0, None)).unwrap();
        let leg_json = fs::read_to_string(leg.join(TRAINER_STATE_FILE)).unwrap();
        assert!(!leg_json.contains("\"train_plan\""), "legacy checkpoint must omit train_plan (0 extra bytes)");
        let inj_dir = tmp.join("inject_sac_into_legacy");
        fs::create_dir_all(&inj_dir).unwrap();
        fs::copy(leg.join("adapter_config.json"), inj_dir.join("adapter_config.json")).unwrap();
        fs::copy(leg.join("adapter_model.safetensors"), inj_dir.join("adapter_model.safetensors")).unwrap();
        fs::write(inj_dir.join(OPTIMIZER_STATE_FILE), b"CORRUPT_OPTIMIZER").unwrap();
        let injected = leg_json.replace("  \"uses_external_data\":", &format!("{plan_needle}  \"uses_external_data\":"));
        fs::write(inj_dir.join(TRAINER_STATE_FILE), injected).unwrap();
        let mut m2 = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let err = LoraTrainer::from_checkpoint(&inj_dir, &mut m2, &expect).err().unwrap();
        assert!(
            matches!(err, Error::Format(ref s) if s.contains("checkpoint_id mismatch")),
            "inject must fail checkpoint_id before optimizer open, got {err:?}"
        );
    }

    // 3. Valid manifest replacement after peek (`expected_checkpoint_id` TOCTOU guard).
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        expect.expected_checkpoint_id = Some("0".repeat(64));
        let err = LoraTrainer::from_checkpoint(tmp.join("out_yield"), &mut m, &expect).err().unwrap();
        assert!(matches!(err, Error::Format(_)), "expected_checkpoint_id mismatch must fail closed: {err:?}");
    }

    // 4. Unsupported loaded topology (`MoeBf16`) refuses `SavedTrainPlan::Sac` fail-closed.
    {
        let mut m_moe = build_model(ModelKind::MoeBf16, Device::Cpu, 811);
        assert!(!m_moe.supports_sac());
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let err = LoraTrainer::from_checkpoint(tmp.join("out_yield"), &mut m_moe, &expect).err().unwrap();
        assert!(!m_moe.sac_enabled(), "unsupported topology must not enable SAC: {err}");
    }

    // 4b. Missing provenance (`sac_family == None`) and non-admitted family (`mistral` -> `Other`)
    //     on otherwise identical dense Standard stacks fail closed on BOTH direct install AND
    //     saved-plan restore, leaving prior schedules and adapters untouched.
    {
        let make_raw_dense = || {
            let cfg_s = format!(
                r#"{{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
            );
            let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
            let mut r = Rng::new(811);
            let mut map = HashMap::new();
            let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
                map.insert(name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16));
            };
            add("model.embed_tokens.weight".into(), &[V, 64], 0.8, 0.0);
            for i in 0..L {
                let p = format!("model.layers.{i}");
                for (n, o, kk) in [("q_proj", 128, 64), ("k_proj", 64, 64), ("v_proj", 64, 64), ("o_proj", 64, 128)] {
                    add(format!("{p}.self_attn.{n}.weight"), &[o, kk], 0.5 / (kk as f32).sqrt(), 0.0);
                }
                add(format!("{p}.self_attn.q_norm.weight"), &[32], 0.2, 1.0);
                add(format!("{p}.self_attn.k_norm.weight"), &[32], 0.2, 1.0);
                add(format!("{p}.mlp.gate_proj.weight"), &[128, 64], 0.5 / 8.0, 0.0);
                add(format!("{p}.mlp.up_proj.weight"), &[128, 64], 0.5 / 8.0, 0.0);
                add(format!("{p}.mlp.down_proj.weight"), &[64, 128], 0.5 / 128.0_f32.sqrt(), 0.0);
                add(format!("{p}.input_layernorm.weight"), &[64], 0.2, 1.0);
                add(format!("{p}.post_attention_layernorm.weight"), &[64], 0.2, 1.0);
            }
            add("model.norm.weight".into(), &[64], 0.2, 1.0);
            add("lm_head.weight".into(), &[V, 64], 0.5 / 8.0, 0.0);
            LlamaModel::from_weights(cfg, &Weights::from_arrays(map), Device::Cpu).unwrap()
        };
        for prior in [
            TrainingCheckpointSchedule::Interval(0),
            TrainingCheckpointSchedule::Interval(1),
            TrainingCheckpointSchedule::Mask(vec![true, false]),
        ] {
            for (tag, fam) in [
                ("unknown_none", None),
                ("mistral_other", Some(SacDecoderFamily::from_tag("mistral"))),
            ] {
                let mut m = make_raw_dense();
                if let Some(f) = fam {
                    m = m.with_sac_family(f);
                }
                assert!(!m.supports_sac(), "{tag}: must fail closed");
                m.apply_checkpoint_schedule(prior.clone()).unwrap();
                let err = m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap_err();
                assert!(
                    matches!(err, Error::Unsupported(ref s) if s.contains(ERR_SAC_UNSUPPORTED_MODEL)),
                    "{tag} direct apply: unexpected error {err:?}"
                );
                assert_eq!(m.training_checkpoint_schedule(), prior, "{tag}: prior schedule must survive direct refusal");

                // Saved-plan restore refusal must also preserve prior schedule and adapter.
                LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
                seed_nonzero_params(&mut m, 977);
                let before_params: Vec<Vec<u32>> =
                    m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
                let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
                let r_err = LoraTrainer::from_checkpoint(tmp.join("out_yield"), &mut m, &expect).err().unwrap();
                assert!(
                    matches!(r_err, Error::Unsupported(ref s) if s.contains(ERR_SAC_UNSUPPORTED_MODEL)),
                    "{tag} restore: unexpected error {r_err:?}"
                );
                assert_eq!(m.training_checkpoint_schedule(), prior, "{tag}: prior schedule must survive restore refusal");
                let after_params: Vec<Vec<u32>> =
                    m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
                assert_eq!(after_params, before_params, "{tag}: prior adapter must survive restore refusal");
            }
            let mut m_ok = make_raw_dense().with_sac_family(SacDecoderFamily::Qwen3);
            assert!(m_ok.supports_sac(), "admitted Qwen3 must pass");
            m_ok.apply_checkpoint_schedule(prior).unwrap();
            m_ok.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
            assert!(m_ok.sac_enabled());
        }
    }

    // 5. Injected restore failure preserves prior adapter, saved norm tensors, and prior schedule!
    for prior_sched in [
        TrainingCheckpointSchedule::Interval(1),
        TrainingCheckpointSchedule::Mask(vec![true, false]),
        TrainingCheckpointSchedule::Sac,
    ] {
        let corrupt = tmp.join(format!("corrupt_opt_{:?}", prior_sched));
        fs::create_dir_all(&corrupt).unwrap();
        for f in ["adapter_config.json", "adapter_model.safetensors", TRAINER_STATE_FILE] {
            fs::copy(tmp.join("out_yield").join(f), corrupt.join(f)).unwrap();
        }
        fs::write(corrupt.join(OPTIMIZER_STATE_FILE), b"not-a-valid-safetensors-file").unwrap();

        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 811);
        LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
        seed_nonzero_params(&mut m, 999);
        m.apply_checkpoint_schedule(prior_sched.clone()).unwrap();
        let before_params: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        let before_norm = m.layers[0].input_norm.weight.to_bits().unwrap();
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        assert!(LoraTrainer::from_checkpoint(&corrupt, &mut m, &expect).is_err());
        assert_eq!(m.training_checkpoint_schedule(), prior_sched, "prior schedule must survive failed restore");
        let after_params: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        assert_eq!(after_params, before_params, "prior adapter params must survive failed restore");
        assert_eq!(m.layers[0].input_norm.weight.to_bits().unwrap(), before_norm, "saved norm tensor must survive failed restore");
    }

    // 6. DPO fork-resume with `SavedTrainPlan::Sac` (0-ULP uninterrupted vs resumed: loss,
    //    grad_norm, adapter params, AdamW m/v moments, step count t, data cursor, and dropout_step).
    let pairs = sample_dpo_pairs();
    let dpo_ds_sha = dataset_sha256(
        &pairs.iter().map(|p| (p.chosen_tokens.clone(), vec![true; p.chosen_tokens.len()])).collect::<Vec<_>>(),
        true,
        false,
        0,
        ChatDelimiters::raw(),
    );
    let dpo_cfg = DpoConfig::default();
    let (saved_dropout_step, dpo_full_loss, dpo_full_gn, dpo_full_t, dpo_full_drop, dpo_full_params, dpo_full_m, dpo_full_v) = {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 823);
        LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
        m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
        let mut tr = DpoTrainer::new(&m, dpo_cfg, 1e-3, 0.0).unwrap();
        let mut cur = 0usize;
        let b0 = PreferenceBatch::new(pairs[cur..cur + 2].to_vec(), 0).unwrap();
        cur += 2;
        let _s0 = tr.step_batch(&mut m, &b0).unwrap();
        let saved_drop = tr.dropout_step();
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm,
            tokenizer_sha256: tk,
            dataset_sha256: dpo_ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 2,
            accum: 1,
            next_example_idx: cur,
            dataset_len: pairs.len(),
            schedule: sched,
            train_plan: Some(SavedTrainPlan::Sac),
        };
        tr.save_checkpoint(tmp.join("dpo_ckpt"), &m, &meta).unwrap();
        let b1 = PreferenceBatch::new(pairs[cur..cur + 2].to_vec(), 0).unwrap();
        let s1 = tr.step_batch(&mut m, &b1).unwrap();
        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        let (ms, vs) = tr.opt.moments();
        let mbits: Vec<Vec<u32>> = ms.iter().map(|a| a.to_bits().unwrap()).collect();
        let vbits: Vec<Vec<u32>> = vs.iter().map(|a| a.to_bits().unwrap()).collect();
        (
            saved_drop,
            s1.loss.to_bits(),
            s1.grad_norm.to_bits(),
            tr.opt.steps(),
            tr.dropout_step(),
            pbits,
            mbits,
            vbits,
        )
    };
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 823);
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let mut expect = ResumeExpectations::new(bm, tk, dpo_ds_sha, pairs.len());
        expect.batch = Some(2);
        expect.accum = Some(1);
        let mut loaded = DpoTrainer::from_checkpoint(tmp.join("dpo_ckpt"), &mut m, dpo_cfg, &expect).unwrap();
        assert!(m.sac_enabled(), "DPO from_checkpoint must restore SAC before ref setup & training");
        assert_eq!(loaded.completed_steps, 1, "DPO SAC fork must restore completed_steps");
        assert_eq!(loaded.next_example_idx, 2, "DPO SAC fork must restore next_example_idx cursor");
        assert_eq!(loaded.trainer.dropout_step(), saved_dropout_step, "DPO SAC fork must restore dropout_step");
        assert_eq!(loaded.trainer.opt.steps(), 1, "DPO SAC fork must restore AdamW step counter");
        let cur = loaded.next_example_idx;
        let b1 = PreferenceBatch::new(pairs[cur..cur + 2].to_vec(), 0).unwrap();
        let s1 = loaded.trainer.step_batch(&mut m, &b1).unwrap();
        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        let (ms, vs) = loaded.trainer.opt.moments();
        let mbits: Vec<Vec<u32>> = ms.iter().map(|a| a.to_bits().unwrap()).collect();
        let vbits: Vec<Vec<u32>> = vs.iter().map(|a| a.to_bits().unwrap()).collect();
        assert_eq!(s1.loss.to_bits(), dpo_full_loss, "DPO SAC resumed step-2 loss must match 0-ULP");
        assert_eq!(s1.grad_norm.to_bits(), dpo_full_gn, "DPO SAC resumed step-2 grad_norm must match 0-ULP");
        assert_eq!(loaded.trainer.opt.steps(), dpo_full_t, "DPO SAC resumed AdamW step t must match");
        assert_eq!(loaded.trainer.dropout_step(), dpo_full_drop, "DPO SAC resumed dropout_step must match");
        assert_eq!(pbits, dpo_full_params, "DPO SAC resumed params must match 0-ULP");
        assert_eq!(mbits, dpo_full_m, "DPO SAC resumed AdamW m moments must match 0-ULP");
        assert_eq!(vbits, dpo_full_v, "DPO SAC resumed AdamW v moments must match 0-ULP");
    }
}

#[test]
fn sac_dpo_sequential_and_attached_ref_isolation() {
    let _g = alloc_guard();
    let pairs = sample_dpo_pairs();
    let dpo_cfg = DpoConfig::default();
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout: 0.25, seed: 67, ..LoraConfig::all_linear() };

    for dev in [Device::Cpu, Device::Gpu] {
        // 1. SAC forces sequential backward in DPO and matches uncheckpointed DPO at 0-ULP
        //    with dropout > 0 across both chosen and rejected slots.
        let batch = PreferenceBatch::new(pairs[0..2].to_vec(), 0).unwrap();
        let run_dpo = |sc: TrainingCheckpointSchedule| {
            let mut m = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 853);
            LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
            seed_nonzero_params(&mut m, 953);
            m.apply_checkpoint_schedule(sc.clone()).unwrap();
            assert_eq!(
                requires_sequential_backward(&m),
                matches!(sc, TrainingCheckpointSchedule::Sac),
                "requires_sequential_backward mismatch for {sc:?}"
            );
            let mut tr = DpoTrainer::new(&m, dpo_cfg, 1e-3, 0.0).unwrap();
            let s0 = tr.step_batch(&mut m, &batch).unwrap();
            let s1 = tr.step_batch(&mut m, &batch).unwrap();
            let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
            let (ms, vs) = tr.opt.moments();
            let mbits: Vec<Vec<u32>> = ms.iter().map(|a| a.to_bits().unwrap()).collect();
            let vbits: Vec<Vec<u32>> = vs.iter().map(|a| a.to_bits().unwrap()).collect();
            ((s0.loss.to_bits(), s1.loss.to_bits(), s0.grad_norm.to_bits(), s1.grad_norm.to_bits()), pbits, mbits, vbits)
        };
        let base = run_dpo(TrainingCheckpointSchedule::Interval(0));
        let sac = run_dpo(TrainingCheckpointSchedule::Sac);
        assert_eq!(sac, base, "DPO SAC vs Interval(0) ({dev:?}) must be 0-ULP identical");

        // 2. AttachedRefGuard & DetachedRefGuard isolation: exact 0-ULP ref NLLs, 0 SAC replays,
        //    adapter preserved, and `sac_enabled` restored on BOTH success and error!
        let mut m_ref_off = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 859);
        LoraAdapter::new(&m_ref_off, lcfg.clone()).unwrap().install_into(&mut m_ref_off).unwrap();
        seed_nonzero_params(&mut m_ref_off, 967);
        let (att_off_w, att_off_l) = policy_pair_nll_sums(&mut m_ref_off, &batch, RefPolicyMode::AttachedInitAdapter).unwrap();
        let (det_off_w, det_off_l) = policy_pair_nll_sums(&mut m_ref_off, &batch, RefPolicyMode::BaseDetached).unwrap();

        let mut m_ref_sac = build_dense_custom("qwen3", true, false, Dtype::BF16, Dtype::BF16, Dtype::BF16, dev, 859);
        LoraAdapter::new(&m_ref_sac, lcfg.clone()).unwrap().install_into(&mut m_ref_sac).unwrap();
        seed_nonzero_params(&mut m_ref_sac, 967);
        m_ref_sac.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();

        let rc0 = checkpoint_replay_count_for_test();
        let (att_sac_w, att_sac_l) = policy_pair_nll_sums(&mut m_ref_sac, &batch, RefPolicyMode::AttachedInitAdapter).unwrap();
        let rc1 = checkpoint_replay_count_for_test();
        assert_eq!(rc1 - rc0, 0, "{dev:?}: AttachedRefGuard must emit 0 SAC replays");
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: AttachedRefGuard must restore sac_enabled on success");
        assert!(m_ref_sac.adapter.is_some(), "{dev:?}: AttachedRefGuard must keep adapter attached");
        assert_eq!(att_sac_w.to_bits().unwrap(), att_off_w.to_bits().unwrap(), "{dev:?}: attached ref_w mismatch");
        assert_eq!(att_sac_l.to_bits().unwrap(), att_off_l.to_bits().unwrap(), "{dev:?}: attached ref_l mismatch");

        let (det_sac_w, det_sac_l) = policy_pair_nll_sums(&mut m_ref_sac, &batch, RefPolicyMode::BaseDetached).unwrap();
        let rc2 = checkpoint_replay_count_for_test();
        assert_eq!(rc2 - rc1, 0, "{dev:?}: DetachedRefGuard must emit 0 SAC replays");
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: DetachedRefGuard must restore sac_enabled on success");
        assert!(m_ref_sac.adapter.is_some(), "{dev:?}: DetachedRefGuard must re-attach adapter");
        assert_eq!(det_sac_w.to_bits().unwrap(), det_off_w.to_bits().unwrap(), "{dev:?}: detached ref_w mismatch");
        assert_eq!(det_sac_l.to_bits().unwrap(), det_off_l.to_bits().unwrap(), "{dev:?}: detached ref_l mismatch");

        // Cached ref path (`compute_ref_nlls_with_mode` + `with_ref_cache` + `step_batch_indexed`).
        let (cw, cl) = compute_ref_nlls_with_mode(&mut m_ref_sac, &pairs[0..2], 0, RefPolicyMode::AttachedInitAdapter).unwrap();
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: compute_ref_nlls_with_mode must preserve sac_enabled");
        let mut tr_cached = DpoTrainer::new(&m_ref_sac, dpo_cfg, 1e-3, 0.0).unwrap().with_ref_cache(cw, cl).unwrap();
        let _ = tr_cached.step_batch_indexed(&mut m_ref_sac, &batch, &[0, 1]).unwrap();
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: step_batch_indexed must preserve sac_enabled");

        // Injected error inside AttachedRefGuard (out-of-vocab token triggers forward error):
        // `sac_enabled` and attached adapter must BOTH survive Drop!
        let bad_pair = PreferencePair {
            chosen_tokens: vec![1, 2, (V as u32) + 9, 4],
            rejected_tokens: vec![1, 2, 3, 4],
            prompt_len: 2,
        };
        let bad_batch = PreferenceBatch::new(vec![bad_pair], 0).unwrap();
        assert!(policy_pair_nll_sums(&mut m_ref_sac, &bad_batch, RefPolicyMode::AttachedInitAdapter).is_err());
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: AttachedRefGuard must restore sac_enabled on error");
        assert!(m_ref_sac.adapter.is_some(), "{dev:?}: adapter must stay attached on error");
        assert!(policy_pair_nll_sums(&mut m_ref_sac, &bad_batch, RefPolicyMode::BaseDetached).is_err());
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: DetachedRefGuard must restore sac_enabled on error");
        assert!(m_ref_sac.adapter.is_some(), "{dev:?}: DetachedRefGuard must re-attach adapter on error");

        // Untraced forward & `ActiveAdapter::Shared` override emit 0 SAC replays and keep `sac_enabled`.
        let shared = Arc::new(LoraAdapter::new(&m_ref_sac, lcfg.clone()).unwrap());
        let rc3 = checkpoint_replay_count_for_test();
        {
            let _ov = override_adapter(Some(Arc::clone(&shared)));
            let h = m_ref_sac.hidden_states(&[1, 2, 3, 4]).unwrap();
            rustymetal::eval(&[&h]).unwrap();
        }
        let rc4 = checkpoint_replay_count_for_test();
        assert_eq!(rc4 - rc3, 0, "{dev:?}: untraced/override forward must emit 0 SAC replays");
        assert!(m_ref_sac.sac_enabled(), "{dev:?}: untraced/override forward must keep sac_enabled");
    }
}
