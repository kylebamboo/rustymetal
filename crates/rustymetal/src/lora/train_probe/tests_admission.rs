#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::budget::{ProbeBudget, ProbeLiveTelemetry};
use super::cli::detached_resume_need;
use super::headers::{
    MAX_TRAIN_HEADER_LAYERS, hash_model_header_and_samples_sha256, inspect_train_header,
};
use super::profile::{TrainProfileV1, read_train_profile, write_train_profile_atomic};
use super::selection::{PhaseCFinalist, TrialStepObservation, run_phase_c_trials};
use super::tests_fixtures::{
    base_key_inputs, facts_with_wired, fresh_tmp_dir, gib, mib, tiny_qwen3_model,
    write_gemma4_gguf_array_meta, write_header_only_gguf, write_tiny_f32_qwen3_gguf,
    write_tiny_hf_gemma4_dir,
};
use super::{TrainAutotuneRequest, resolve_or_calibrate_train_plan_with_refresh};
use crate::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair};
use crate::lora::checkpoint::{SavedTrainPlan, TrainerState};
use crate::lora::{
    DpoMemoryMode, LoraConfig, ScheduleTrainShape, TrainingMemorySpec, estimate_memory_for_schedule,
};
use crate::nn::{LlamaModel, TrainingCheckpointSchedule};
use crate::preflight::{Level, Need};
use crate::{Array, Device, Error, safetensors};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn headers_symlink_and_gemma4_topology_parity() {
    let root = fresh_tmp_dir("hdrs");

    // 1. F32 GGUF detached header == loaded TrainingMemorySpec (activation_dtype_bytes == 4!).
    let f32_gguf = root.join("qwen3_f32.gguf");
    write_tiny_f32_qwen3_gguf(&f32_gguf);
    let topo_f32 = inspect_train_header(&f32_gguf, false).unwrap();
    assert!(topo_f32.selective_supported);
    let spec_f32 = topo_f32.memory_spec.as_ref().unwrap();
    assert_eq!(spec_f32.activation_dtype_bytes, 4);
    let loaded_f32 = crate::gguf::Gguf::open(&f32_gguf, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(*spec_f32, TrainingMemorySpec::from_model(&loaded_f32).unwrap());

    // 2. GGUF Gemma 4 with scalar SWA period 3 + array FFN / uniform expert FFN / U64 head_count_kv
    //    matches loaded model's TrainingMemorySpec bit-for-bit!
    let g4_gguf = root.join("gemma4_arr.gguf");
    write_gemma4_gguf_array_meta(&g4_gguf);
    let topo_g4 = inspect_train_header(&g4_gguf, false).unwrap();
    assert!(topo_g4.selective_supported);
    let spec_g4 = topo_g4.memory_spec.as_ref().unwrap();
    let loaded_g4 = crate::gguf::Gguf::open(&g4_gguf, Device::Cpu).unwrap().load_model().unwrap();
    let loaded_g4_spec = TrainingMemorySpec::from_model(&loaded_g4).unwrap();
    assert_eq!(*spec_g4, loaded_g4_spec);

    // Cross-check detached_resume_need activation_bytes == loaded estimate_memory_for_schedule!
    let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::default() };
    let sched = TrainingCheckpointSchedule::Mask(vec![false, false, true, false]);
    let loaded_est = estimate_memory_for_schedule(
        &loaded_g4,
        &lcfg,
        &sched,
        ScheduleTrainShape { seq_len: 32, batch: 2, dpo: DpoMemoryMode::None },
    )
    .unwrap();
    let dummy_state = TrainerState {
        preference_objective: None,
        rl_objective: None,
        checkpoint_id: "0".repeat(64), base_model_sha256: "0".repeat(64),
        tokenizer_sha256: "0".repeat(64), model_arch_fingerprint: "v1".into(), peft_type: "LORA".into(),
        peft_experts: false, seed: 0, dropout_bits: 0, completed_steps: 0, dropout_step: 0,
        next_example_idx: 0, epoch: 0, dataset_len: 1, dataset_sha256: "0".repeat(64),
        uses_external_data: false, raw_mode: true, no_append_eos: false, batch: 2, accum: 1,
        optimizer_kind: "adamw".into(), save_reason: None,
        lr_schedule: crate::lora::checkpoint::LrScheduleState {
            kind: crate::optim::LrScheduleKind::Constant, max_lr_bits: 1e-3f32.to_bits(),
            min_lr_bits: 0, warmup_steps: 0, total_steps: 4,
        },
        adamw: Some(crate::lora::checkpoint::AdamWState {
            b1_bits: 0.9f32.to_bits(), b2_bits: 0.999f32.to_bits(), eps_bits: 1e-8f32.to_bits(),
            weight_decay_bits: 0, loraplus_lr_ratio_bits: 1.0f32.to_bits(),
            lr_mults_bits: vec![], wd_mults_bits: vec![],
        }),
        riemannion: None,
        adapter_model_sha256: "0".repeat(64), adapter_config_sha256: "0".repeat(64),
        optimizer_state_sha256: "0".repeat(64), wsp_patch_digest: None,
        train_plan: Some(SavedTrainPlan::Mask { ckpt_mask: vec![false, false, true, false] }),
        nb_lora: None,
        ema: None,
        params: vec![],
    };
    let det_need = detached_resume_need(&g4_gguf, false, &dummy_state, 0, false, false, (32, 32)).unwrap();
    assert_eq!(det_need.activation_bytes, loaded_est.activation_bytes + loaded_est.logit_bytes);

    // 3. HF Gemma 4 defaults: omitted global_head_dim -> 512, omitted sliding_window -> 512,
    //    and final layer forced Global even when layer_types is omitted (5 layers) or explicitly sliding!
    let hf_omit = root.join("hf_g4_omit");
    std::fs::create_dir_all(&hf_omit).unwrap();
    std::fs::write(
        hf_omit.join("config.json"),
        r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":5,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64}}"#,
    )
    .unwrap();
    let topo_omit = inspect_train_header(&hf_omit, false).unwrap();
    let spec_omit = topo_omit.memory_spec.unwrap();
    assert_eq!(spec_omit.layers.len(), 5);
    assert!(spec_omit.layers[..4].iter().all(|l| l.is_swa && l.sliding_window == 512 && l.head_dim == 16));
    assert!(!spec_omit.layers[4].is_swa && spec_omit.layers[4].sliding_window == 0 && spec_omit.layers[4].head_dim == 512);

    let hf_forced = root.join("hf_g4_forced");
    std::fs::create_dir_all(&hf_forced).unwrap();
    std::fs::write(
        hf_forced.join("config.json"),
        r#"{"model_type":"gemma4","global_head_dim":64,"text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64,"layer_types":["sliding_attention","sliding_attention"]}}"#,
    )
    .unwrap();
    let topo_forced = inspect_train_header(&hf_forced, false).unwrap();
    let spec_forced = topo_forced.memory_spec.unwrap();
    assert!(spec_forced.layers[0].is_swa && spec_forced.layers[0].sliding_window == 512);
    assert!(!spec_forced.layers[1].is_swa && spec_forced.layers[1].head_dim == 64);

    // 3b. Loaded HF Gemma 4 SafeTensors directory (layer 0 SWA, layer 1 forced-Global k_eq_v + MoE)
    //     matches detached `inspect_train_header` full `TrainingMemorySpec` bit-for-bit!
    let hf_loaded_dir = root.join("hf_g4_loaded");
    write_tiny_hf_gemma4_dir(&hf_loaded_dir);
    let topo_hf_loaded = inspect_train_header(&hf_loaded_dir, false).unwrap();
    assert!(topo_hf_loaded.selective_supported);
    let loaded_hf_g4 = LlamaModel::load(&hf_loaded_dir, Device::Cpu).unwrap();
    assert_eq!(
        topo_hf_loaded.memory_spec.unwrap(),
        TrainingMemorySpec::from_model(&loaded_hf_g4).unwrap(),
        "HF Gemma 4 detached TrainingMemorySpec must match loaded model"
    );

    // 4. Symlinked GGUF & HF Hub SafeTensors blob shards hash identically to their target files!
    #[cfg(unix)]
    {
        let real_hash = hash_model_header_and_samples_sha256(&f32_gguf).unwrap();
        let sym_gguf = root.join("link_qwen3_f32.gguf");
        std::os::unix::fs::symlink(&f32_gguf, &sym_gguf).unwrap();
        assert_eq!(hash_model_header_and_samples_sha256(&sym_gguf).unwrap(), real_hash);

        let blobs = root.join("blobs");
        let snap = root.join("snapshots").join("rev1");
        let direct = root.join("direct_hf");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(&direct).unwrap();
        let cfg = r#"{"model_type":"qwen3","hidden_size":16,"num_hidden_layers":1,"vocab_size":32}"#;
        let w = Array::from_slice(&[1.0f32; 16], &[4, 4], Device::Cpu).unwrap();
        let blob_shard = blobs.join("sha256_blob_01");
        safetensors::save(&blob_shard, &[("w", &w)], &[]).unwrap();
        std::fs::write(snap.join("config.json"), cfg).unwrap();
        std::os::unix::fs::symlink(&blob_shard, snap.join("model.safetensors")).unwrap();
        std::fs::write(direct.join("config.json"), cfg).unwrap();
        std::fs::copy(&blob_shard, direct.join("model.safetensors")).unwrap();
        assert_eq!(
            hash_model_header_and_samples_sha256(&snap).unwrap(),
            hash_model_header_and_samples_sha256(&direct).unwrap()
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn phase_b_anchor_admission_and_phase_c_shrink() {
    let root = fresh_tmp_dir("phase_bc_adm");
    let cache_dir = root.join("profiles");
    let budget_bytes = mib(1000); // 94% = 940 MiB, 95% = 950 MiB
    let facts_big = facts_with_wired(gib(10));
    let base_snap = ProbeLiveTelemetry {
        alloc_live_bytes: mib(900),
        alloc_step_peak_bytes: mib(900),
        metal_allocated_bytes: mib(900),
        self_phys_footprint_bytes: Some(mib(900)),
        swap_used_bytes: Some(0),
    };

    // 1. Oversized 1st Phase B anchor (static 900 + transient 100 = 1000 > 940 MiB):
    //    0 step calls, Err(no plan), no profile file written.
    let mut m = tiny_qwen3_model(2, false);
    let step_calls = AtomicUsize::new(0);
    let req = TrainAutotuneRequest {
        cmd: "lora-train",
        recalibrate: true,
        explicit_mem_budget: Some(budget_bytes),
        pinned_batch: Some(1),
        max_data_width: 64,
        profile_dir: Some(cache_dir.clone()),
        key_inputs_base: base_key_inputs(None, 64),
        opt_state_to_materialize: &[],
        nonresident_update_reserve: 0,
    };
    let err = resolve_or_calibrate_train_plan_with_refresh(
        &mut m,
        req,
        || (facts_big.clone(), base_snap),
        || base_snap,
        |_| true,
        |_, _, _, _| {
            let transient = mib(100);
            Ok((Need { base_weight_bytes: mib(900), trainable_state_bytes: 0, activation_bytes: transient, pool_bytes: 0 }, transient))
        },
        |_, _, _| Ok((Level::Pass, 0)),
        |_, _, _, _| {
            step_calls.fetch_add(1, Ordering::Relaxed);
            Ok(64)
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err}");
    assert_eq!(step_calls.load(Ordering::Relaxed), 0, "oversized 1st anchor must never dispatch");
    assert!(!cache_dir.exists(), "no profile may be written on oversized 1st anchor");

    // 2. Oversized 2nd Phase B anchor (anchor 1 N=2 has transient 40 MiB -> 940 == 94% exact admitted;
    //    anchor 2 N=1 has transient 41 MiB -> 941 > 94% refused):
    //    anchor 1 runs once, anchor 2 gets 0 calls, Err(no plan), no profile written.
    let step_calls2 = AtomicUsize::new(0);
    let req2 = TrainAutotuneRequest {
        cmd: "lora-train",
        recalibrate: true,
        explicit_mem_budget: Some(budget_bytes),
        pinned_batch: Some(1),
        max_data_width: 64,
        profile_dir: Some(cache_dir.clone()),
        key_inputs_base: base_key_inputs(None, 64),
        opt_state_to_materialize: &[],
        nonresident_update_reserve: 0,
    };
    let err2 = resolve_or_calibrate_train_plan_with_refresh(
        &mut m,
        req2,
        || (facts_big.clone(), base_snap),
        || ProbeLiveTelemetry { alloc_step_peak_bytes: mib(940), ..base_snap },
        |_| true,
        |_, _, _, mask| {
            let ck = mask.iter().filter(|&&b| b).count();
            let transient = if ck == 2 { mib(40) } else { mib(41) };
            Ok((Need { base_weight_bytes: mib(900), trainable_state_bytes: 0, activation_bytes: transient, pool_bytes: 0 }, transient))
        },
        |_, _, _| Ok((Level::Pass, 0)),
        |_, _, _, _| {
            step_calls2.fetch_add(1, Ordering::Relaxed);
            Ok(64)
        },
    )
    .unwrap_err();
    assert!(matches!(err2, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err2}");
    assert_eq!(step_calls2.load(Ordering::Relaxed), 1, "anchor 1 (exact 94%) admitted; anchor 2 (>94%) must never dispatch");
    assert!(!cache_dir.exists(), "no profile may be written on oversized 2nd anchor");

    // 3. Phase C headroom shrink BEFORE 1st finalist (predicted 900 MiB under initial 1000 MiB budget;
    //    live facts shrink to 800 MiB with idle 600 MiB -> 94% of 800 = 752 MiB < 900 MiB):
    //    0 calls for excluded candidate, returns Err(no plan).
    let idle_600 = ProbeLiveTelemetry {
        alloc_live_bytes: mib(600),
        alloc_step_peak_bytes: mib(600),
        metal_allocated_bytes: mib(600),
        self_phys_footprint_bytes: Some(mib(600)),
        swap_used_bytes: Some(0),
    };
    let mut b_shrink = ProbeBudget::initialize("lora-train", &facts_big, idle_600, Some(mib(1000))).unwrap();
    let cands_1 = vec![PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(900) }];
    // Wired limit such that 90% wired = 800 MiB -> wired = 889 MiB -> live budget = 800 MiB.
    let facts_800 = facts_with_wired(889 * mib(1));
    let c_calls = AtomicUsize::new(0);
    let err_c = run_phase_c_trials(
        "lora-train",
        2,
        &cands_1,
        &mut b_shrink,
        Some(mib(1000)),
        || (facts_800.clone(), idle_600),
        |_, _, _| {
            c_calls.fetch_add(1, Ordering::Relaxed);
            unreachable!("excluded finalist must not execute");
        },
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err_c, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err_c}");
    assert_eq!(c_calls.load(Ordering::Relaxed), 0);

    // 4. Exact 94% equality after shrink admitted (predicted 752 MiB on refreshed 800 MiB budget):
    let mut b_eq = ProbeBudget::initialize("lora-train", &facts_big, idle_600, Some(mib(1000))).unwrap();
    // Use exact 1000 MiB explicit budget with wired ceiling giving 800 MiB exact: 90% of 889 MiB = 800.1 -> use wired 1000 MiB * 0.90 = 900 MiB exact, 94% of 900 = 846 MiB exact!
    let facts_900 = facts_with_wired(mib(1000)); // 90% = 900 MiB exact; 94% of 900 = 846 MiB exact.
    let cands_eq = vec![PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(846) }];
    let eq_calls = AtomicUsize::new(0);
    let out_eq = run_phase_c_trials(
        "lora-train",
        2,
        &cands_eq,
        &mut b_eq,
        Some(mib(1000)),
        || (facts_900.clone(), idle_600),
        |_, _, _| {
            eq_calls.fetch_add(1, Ordering::Relaxed);
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(846), ..idle_600 },
            })
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(eq_calls.load(Ordering::Relaxed), 3, "exact 94% equality finalist must run 1 warmup + 2 timed");
    assert_eq!(out_eq.winner.predicted_peak_bytes, mib(846));

    // 5. Shrink BEFORE 2nd finalist: (a) 1st winner still safe -> retained, 2nd gets 0 calls;
    //    (b) 1st winner now unsafe -> NOT retained, Err(no plan), 2nd gets 0 calls.
    let cands_2 = vec![
        PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(400) },
        PhaseCFinalist { batch: 2, ckpt_layers: 0, predicted_peak_bytes: mib(850) },
    ];
    let idle_200 = ProbeLiveTelemetry {
        alloc_live_bytes: mib(200),
        alloc_step_peak_bytes: mib(200),
        metal_allocated_bytes: mib(200),
        self_phys_footprint_bytes: Some(mib(200)),
        swap_used_bytes: Some(0),
    };
    let mut b_keep = ProbeBudget::initialize("lora-train", &facts_big, idle_200, Some(mib(1000))).unwrap();
    let refresh_idx = AtomicUsize::new(0);
    let b2_calls = AtomicUsize::new(0);
    let mut warns = Vec::new();
    let kept = run_phase_c_trials(
        "lora-train",
        2,
        &cands_2,
        &mut b_keep,
        Some(mib(1000)),
        || {
            let i = refresh_idx.fetch_add(1, Ordering::Relaxed);
            // Refresh 0: full 1000 MiB; Refresh 1: shrinks to 600 MiB (94%=564 >= 400, 95%=570 >= 420; 850 > 564).
            let f = if i == 0 { facts_big.clone() } else { facts_with_wired(mib(667)) };
            (f, idle_200)
        },
        |b, _, _| {
            if b == 2 {
                b2_calls.fetch_add(1, Ordering::Relaxed);
            }
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(420), ..idle_200 },
            })
        },
        |msg| warns.push(msg.to_string()),
    )
    .unwrap();
    assert_eq!(kept.winner.batch, 1);
    assert_eq!(b2_calls.load(Ordering::Relaxed), 0, "unsafe 2nd finalist must get 0 calls");
    assert_eq!(warns.len(), 1);

    // (b) Shrink to 400 MiB (94% = 376 MiB < 400, 95% = 380 MiB < 420): prior winner invalidated!
    let mut b_drop = ProbeBudget::initialize("lora-train", &facts_big, idle_200, Some(mib(1000))).unwrap();
    let refresh_idx2 = AtomicUsize::new(0);
    let b2_calls2 = AtomicUsize::new(0);
    let err_drop = run_phase_c_trials(
        "lora-train",
        2,
        &cands_2,
        &mut b_drop,
        Some(mib(1000)),
        || {
            let i = refresh_idx2.fetch_add(1, Ordering::Relaxed);
            let f = if i == 0 { facts_big.clone() } else { facts_with_wired(mib(445)) };
            (f, idle_200)
        },
        |b, _, _| {
            if b == 2 {
                b2_calls2.fetch_add(1, Ordering::Relaxed);
            }
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(420), ..idle_200 },
            })
        },
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err_drop, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err_drop}");
    assert_eq!(b2_calls2.load(Ordering::Relaxed), 0);

    // (c) 3-finalist Phase C shrink: A and faster B both complete; headroom then shrinks before C
    //     so B becomes unsafe and C is skipped (0 calls), while earlier finalist A still fits and
    //     MUST be returned instead of failing with "found no plan within the memory budget"!
    let cands_3 = vec![
        PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(400) },
        PhaseCFinalist { batch: 2, ckpt_layers: 1, predicted_peak_bytes: mib(700) },
        PhaseCFinalist { batch: 4, ckpt_layers: 0, predicted_peak_bytes: mib(900) },
    ];
    let mut b_fallback = ProbeBudget::initialize("lora-train", &facts_big, idle_200, Some(mib(1000))).unwrap();
    let refresh_idx3 = AtomicUsize::new(0);
    let c3_calls = AtomicUsize::new(0);
    let mut warns3 = Vec::new();
    let fallback_out = run_phase_c_trials(
        "lora-train",
        2,
        &cands_3,
        &mut b_fallback,
        Some(mib(1000)),
        || {
            let i = refresh_idx3.fetch_add(1, Ordering::Relaxed);
            // Refresh 0 (A) & 1 (B): full 1000 MiB; Refresh 2 (before C): shrinks to ~600 MiB
            // (94% = 564 MiB, 95% = 570 MiB -> A safe, faster B unsafe, C skipped).
            let f = if i < 2 { facts_big.clone() } else { facts_with_wired(mib(667)) };
            (f, idle_200)
        },
        |b, _, _| {
            match b {
                1 => Ok(TrialStepObservation {
                    elapsed_ms: 2.0,
                    forward_rows: 64,
                    telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(420), ..idle_200 },
                }),
                2 => Ok(TrialStepObservation {
                    elapsed_ms: 1.0,
                    forward_rows: 128,
                    telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(720), ..idle_200 },
                }),
                _ => {
                    c3_calls.fetch_add(1, Ordering::Relaxed);
                    unreachable!("skipped 3rd finalist C must never be invoked");
                }
            }
        },
        |msg| warns3.push(msg.to_string()),
    )
    .unwrap();
    assert_eq!(fallback_out.winner.batch, 1, "must fall back to still-safe completed finalist A");
    assert_eq!(fallback_out.winner.ckpt_layers, 2);
    assert_eq!(fallback_out.candidates_tried, 2, "only A and B should have run");
    assert_eq!(c3_calls.load(Ordering::Relaxed), 0, "finalist C must get 0 calls");
    assert!(fallback_out.stopped_climb_reason.is_some());
    assert_eq!(warns3.len(), 1);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn headers_layer_count_upper_bound_and_boundary() {
    let root = fresh_tmp_dir("hdr_layer_cap");
    let max_l = MAX_TRAIN_HEADER_LAYERS;

    // 1. HF oversized layer-count refusals (4097 and u32::MAX) for both Gemma 4 and dense Llama/Qwen.
    for (tag, model_type, layers) in [
        ("hf_g4_over1", "gemma4_text", (max_l + 1) as u64),
        ("hf_g4_umax", "gemma4_text", u32::MAX as u64),
        ("hf_dense_over1", "llama", (max_l + 1) as u64),
        ("hf_dense_umax", "qwen3", u32::MAX as u64),
    ] {
        let dir = root.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"model_type":"{model_type}","hidden_size":32,"num_hidden_layers":{layers},"num_attention_heads":2,"vocab_size":64}}"#
            ),
        )
        .unwrap();
        let err = inspect_train_header(&dir, false).unwrap_err();
        assert!(
            matches!(err, Error::Format(ref s) if s.contains("num_hidden_layers") && s.contains("exceeds")),
            "{tag}: expected Error::Format refusal, got {err:?}"
        );
    }

    // 2. GGUF oversized layer-count refusals (4097 and u32::MAX) without feed_forward_length.
    for (tag, arch, layers, sw) in [
        ("gguf_g4_over1.gguf", "gemma4", (max_l + 1) as u32, Some(512)),
        ("gguf_g4_umax.gguf", "gemma4", u32::MAX, Some(512)),
        ("gguf_dense_over1.gguf", "llama", (max_l + 1) as u32, None),
        ("gguf_dense_umax.gguf", "qwen3", u32::MAX, None),
    ] {
        let p = root.join(tag);
        write_header_only_gguf(&p, arch, layers, sw);
        let err = inspect_train_header(&p, false).unwrap_err();
        assert!(
            matches!(err, Error::Format(ref s) if s.contains("block_count") && s.contains("exceeds")),
            "{tag}: expected Error::Format refusal, got {err:?}"
        );
    }

    // 3. Valid boundary case (exact MAX_TRAIN_HEADER_LAYERS = 4096) succeeds for HF and GGUF.
    for (tag, model_type) in [("hf_g4_boundary", "gemma4_text"), ("hf_dense_boundary", "llama")] {
        let dir = root.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"model_type":"{model_type}","hidden_size":32,"num_hidden_layers":{max_l},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64}}"#
            ),
        )
        .unwrap();
        let topo = inspect_train_header(&dir, false).unwrap();
        assert_eq!(topo.num_layers, max_l);
        assert!(topo.selective_supported);
        assert_eq!(topo.memory_spec.as_ref().unwrap().layers.len(), max_l);
    }
    for (tag, arch, sw) in [
        ("gguf_g4_boundary.gguf", "gemma4", Some(512)),
        ("gguf_dense_boundary.gguf", "llama", None),
    ] {
        let p = root.join(tag);
        write_header_only_gguf(&p, arch, max_l as u32, sw);
        let topo = inspect_train_header(&p, false).unwrap();
        assert_eq!(topo.num_layers, max_l);
        assert!(topo.selective_supported);
        assert_eq!(topo.memory_spec.as_ref().unwrap().layers.len(), max_l);
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dpo_profile_key_binds_both_ordered_widths() {
    let root = fresh_tmp_dir("dpo_widths");
    let cache_dir = root.join("profiles");

    let k_1024_32 = base_key_inputs(Some((1024, 32)), 1024).compute_hex();
    let k_32_1024 = base_key_inputs(Some((32, 1024)), 1024).compute_hex();
    let k_1024_1024 = base_key_inputs(Some((1024, 1024)), 1024).compute_hex();
    assert_ne!(k_1024_32, k_1024_1024);
    assert_ne!(k_1024_32, k_32_1024);
    assert_ne!(k_32_1024, k_1024_1024);

    // Writing a fixed-budget (1024, 32) profile cannot satisfy a (1024, 1024) lookup.
    let prof = TrainProfileV1 {
        profile_key: k_1024_32.clone(),
        num_layers: 2,
        batch: 2,
        ckpt_mask: vec![false, false],
        measured_static_bytes: mib(100),
        measured_step_peak_bytes: mib(400),
        forward_rows_per_ms: 50.0,
        calibrated_ms: 10,
    };
    write_train_profile_atomic(&cache_dir, &prof).unwrap();
    assert!(read_train_profile(&cache_dir, &k_1024_32).unwrap().is_some());
    assert!(
        read_train_profile(&cache_dir, &k_1024_1024).unwrap().is_none(),
        "(1024, 1024) must not reuse a (1024, 32) cached profile"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn profile_key_validation_and_trailing_slash_dir() {
    let root = fresh_tmp_dir("key_val");
    let cache_dir = root.join("never_created");
    let bad_keys = [
        "".to_string(),
        "abc".to_string(),
        "é".repeat(32),
        "🦀".repeat(16),
        "A".repeat(64),
        format!("../{}", "a".repeat(61)),
        format!("{}/x", "a".repeat(62)),
    ];
    for key in &bad_keys {
        assert!(read_train_profile(&cache_dir, key).is_err(), "read must reject bad key {key:?}");
        let prof = TrainProfileV1 {
            profile_key: key.clone(),
            num_layers: 2,
            batch: 1,
            ckpt_mask: vec![true, false],
            measured_static_bytes: 1,
            measured_step_peak_bytes: 2,
            forward_rows_per_ms: 1.0,
            calibrated_ms: 1,
        };
        assert!(write_train_profile_atomic(&cache_dir, &prof).is_err(), "write must reject bad key {key:?}");
        assert!(!cache_dir.exists(), "invalid key {key:?} must not create cache dir");
    }

    #[cfg(unix)]
    {
        let real_dir = root.join("real_dir");
        std::fs::create_dir_all(&real_dir).unwrap();
        let sym_dir = root.join("sym_dir");
        std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();
        let trailing = PathBuf::from(format!("{}/", sym_dir.display()));
        let ok_key = "a".repeat(64);
        let prof = TrainProfileV1 {
            profile_key: ok_key.clone(),
            num_layers: 2,
            batch: 1,
            ckpt_mask: vec![true, false],
            measured_static_bytes: 1,
            measured_step_peak_bytes: 2,
            forward_rows_per_ms: 1.0,
            calibrated_ms: 1,
        };
        assert!(read_train_profile(&trailing, &ok_key).is_err(), "trailing-slash symlink dir must be refused on read");
        assert!(write_train_profile_atomic(&trailing, &prof).is_err(), "trailing-slash symlink dir must be refused on write");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dpo_eval_batch_grad_refuses_selective_trainable_lm_head() {
    let mut m = tiny_qwen3_model(2, true);
    m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false])).unwrap();
    let mut dtr = DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap();
    let pair = PreferencePair {
        chosen_tokens: vec![1, 2, 3, 4],
        rejected_tokens: vec![1, 2, 5, 6],
        prompt_len: 2,
    };
    let batch = PreferenceBatch::single(pair).unwrap();
    let err = dtr.step_batch(&mut m, &batch).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == crate::nn::ERR_SELECTIVE_FROZEN_LM_HEAD),
        "got: {err}"
    );
    let err_p = dtr.probe_fwd_bwd_step(&mut m, 1, 4, 4, true).unwrap_err();
    assert!(
        matches!(err_p, Error::InvalidArgument(ref s) if s == crate::nn::ERR_SELECTIVE_FROZEN_LM_HEAD),
        "got: {err_p}"
    );
}

#[test]
fn riemannion_profile_key_binds_optimizer_workspace_and_ema() {
    use crate::lora::{EmaMemoryFootprint, RiemannionMemory};
    let mut key = super::tests_fixtures::base_key_inputs(None, 512);
    let adamw = key.compute_hex();
    key.riemannion = Some(RiemannionMemory::from_shapes([&[2, 128][..], &[32, 2][..]], false).unwrap());
    let plain = key.compute_hex();
    assert_ne!(plain, adamw);
    key.riemannion = Some(RiemannionMemory::from_shapes([&[2, 128][..], &[32, 2][..]], true).unwrap());
    let clipped = key.compute_hex();
    assert_ne!(clipped, plain);
    key.ema_footprint = Some(EmaMemoryFootprint::from_param_specs(&[(1024, false)], false));
    assert_ne!(key.compute_hex(), clipped);
}
