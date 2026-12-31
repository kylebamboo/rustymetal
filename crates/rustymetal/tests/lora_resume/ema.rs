#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! T11a: In-RAM FP32 Tail-EMA 0-ULP live invariance, independent scalar Exact recurrence oracle
//! (FMA-distinguishing & `-0.0` seed preservation), periodic/yield/final fork-resume parity across
//! `LoraTrainer` and `DpoTrainer`, `--init-adapter <ckpt>/ema`, live-only `--save-merged`, and
//! exact steady allocator `live_bytes` delta `== 4 * n` with zero mmap shadow bytes.

use crate::{ModelKind, TmpPath, alloc_guard, build_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::NONE_SHA256;
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefCacheKey, compute_ref_nlls,
};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SaveReason, SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256,
    in_memory_model_sha256, save_periodic_checkpoint, step_dir_name,
};
use rustymetal::lora::{
    Batch, DeltaNormClamp, DeltaNormMode, EMA_EXPORT_DIR, EMA_STATE_FILE, EmaConfig, EmaState,
    LoraAdapter, LoraConfig, LoraTrainer, WEIGHTS_FILE, ema_recurrence_exact_f32,
    save_merged_checkpoint,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::fs;
use std::path::Path;

fn sample_lora_examples() -> Vec<(Vec<u32>, Vec<bool>)> {
    vec![
        (vec![1, 2, 3, 4, 5, 6], vec![false, false, true, true, true, true]),
        (vec![7, 8, 9, 10, 11], vec![false, true, true, true, true]),
        (vec![12, 13, 14, 15, 16, 17], vec![false, false, true, true, true, true]),
        (vec![18, 19, 20, 21, 22], vec![false, true, true, true, true]),
    ]
}

fn sample_dpo_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair { chosen_tokens: vec![1, 2, 3, 4, 5, 6], rejected_tokens: vec![1, 2, 7, 8], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![3, 4, 5, 6, 7], rejected_tokens: vec![3, 4, 9, 10, 11, 12], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![5, 6, 7, 8, 9], rejected_tokens: vec![5, 6, 11, 12], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![7, 8, 9, 10, 11], rejected_tokens: vec![7, 8, 13, 14, 15], prompt_len: 2 },
    ]
}

fn params_bits(ad: &LoraAdapter) -> Vec<Vec<u32>> {
    ad.params().iter().map(|a| a.to_bits().unwrap()).collect()
}

fn arrays_bits(arrs: &[Array]) -> Vec<Vec<u32>> {
    arrs.iter().map(|a| a.to_bits().unwrap()).collect()
}

fn safetensors_bits(path: &Path) -> Vec<(String, Vec<u32>)> {
    let st = safetensors::SafeTensors::open(path, Device::Cpu).unwrap();
    let mut keys: Vec<String> = st.names().map(str::to_string).collect();
    keys.sort();
    keys.into_iter()
        .map(|k| (k.clone(), st.get(&k).unwrap().to_bits().unwrap()))
        .collect()
}

fn independent_daz_f32(x: f32) -> f32 {
    if x.is_subnormal() {
        f32::from_bits(x.to_bits() & 0x8000_0000)
    } else {
        x
    }
}

fn independent_ftz_mul(a: f32, b: f32) -> f32 {
    let a = std::hint::black_box(independent_daz_f32(a));
    let b = std::hint::black_box(independent_daz_f32(b));
    let exact = f64::from(a) * f64::from(b);
    if exact != 0.0 && exact.abs() < f64::from(f32::MIN_POSITIVE) {
        return f32::from_bits((a.to_bits() ^ b.to_bits()) & 0x8000_0000);
    }
    independent_daz_f32(exact as f32)
}

fn independent_ftz_add(a: f32, b: f32) -> f32 {
    let a = std::hint::black_box(independent_daz_f32(a));
    let b = std::hint::black_box(independent_daz_f32(b));
    let exact = f64::from(a) + f64::from(b);
    if exact != 0.0 && exact.abs() < f64::from(f32::MIN_POSITIVE) {
        return if exact.is_sign_negative() { -0.0_f32 } else { 0.0_f32 };
    }
    independent_daz_f32(exact as f32)
}

fn independent_exact_ema_step(decay: f32, shadow: f32, master: f32) -> f32 {
    let d = std::hint::black_box(independent_daz_f32(decay));
    let one_minus = independent_ftz_add(1.0_f32, -d);
    let lhs = independent_ftz_mul(d, shadow);
    let rhs = independent_ftz_mul(one_minus, master);
    independent_ftz_add(lhs, rhs)
}

fn verify_production_ema_edges_and_roundtrip(dev: Device, label: &str) {
    let decay = 0.9_f32;
    let one_minus = std::hint::black_box(1.0_f32 - decay);
    let mut fma_pair = None;
    for k in 1u32..512 {
        let s = f32::from_bits(0x3f80_0000 + k * 13);
        let m = f32::from_bits(0xbf80_0000 + k * 29);
        let exact = independent_exact_ema_step(decay, s, m);
        let rhs = std::hint::black_box(one_minus * m);
        let fma = decay.mul_add(s, rhs);
        if exact.to_bits() != fma.to_bits() {
            assert_eq!(exact.to_bits(), ema_recurrence_exact_f32(decay, s, m).to_bits());
            fma_pair = Some((s, m, fma.to_bits()));
            break;
        }
    }
    let (s_fma, m_fma, fma_bits) = fma_pair.expect("must find FMA-distinguishing F32 pair");

    let mut m = build_model(ModelKind::UntiedBf16, dev, 701);
    let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    let masters = m.adapter.as_ref().unwrap().params();
    let ema_cfg = EmaConfig::new(decay, 2).unwrap();
    let mut ema = EmaState::new_for_params(ema_cfg, &masters).unwrap();

    // Step 1 (< start_step): production prepare_update retains +0.0 shadows and updates == 0.
    ema.step_from_masters_for_test(1, &masters, &[]).unwrap();
    assert_eq!(ema.updates(), 0);
    assert!(ema.shadows()[0].to_bits().unwrap().iter().all(|&b| b == 0));

    // Step 2 (== start_step): seed controlled `-0.0`, finite subnormals, and FMA discriminator
    // directly through production `EmaState::prepare_update`.
    let mut seed_vals = masters[0].to_vec().unwrap();
    seed_vals[0] = -0.0_f32;
    seed_vals[1] = f32::from_bits(0x0000_0001);
    seed_vals[2] = f32::from_bits(0x8000_0001);
    seed_vals[3] = f32::from_bits(0x0040_0000);
    seed_vals[4] = s_fma;
    seed_vals[5] = f32::from_bits(0x007f_ffff);
    let mut seed_masters = masters.clone();
    seed_masters[0] = Array::from_slice(&seed_vals, masters[0].shape(), dev).unwrap();
    ema.step_from_masters_for_test(2, &seed_masters, &[]).unwrap();
    assert_eq!(ema.updates(), 1);
    let got_seed_bits = ema.shadows()[0].to_bits().unwrap();
    assert_eq!(got_seed_bits[0], 0x8000_0000, "{label}: -0.0 seed bit must survive prepare_update");
    assert_eq!(got_seed_bits[1], 0x0000_0001, "{label}: +subnormal seed bit must survive prepare_update");
    assert_eq!(got_seed_bits[2], 0x8000_0001, "{label}: -subnormal seed bit must survive prepare_update");
    assert_eq!(got_seed_bits[3], 0x0040_0000, "{label}: mid-subnormal seed bit must survive");
    assert_eq!(got_seed_bits[4], s_fma.to_bits());
    assert_eq!(got_seed_bits[5], 0x007f_ffff);

    // Round-trip the controlled `-0.0` + subnormal shadow bits through real `ema_state.safetensors`
    // and `<dir>/ema/` checkpoint save -> load!
    let tmp = TmpPath::dir("t11_ema_edge_rt", label);
    let examples = sample_lora_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 4).unwrap();
    let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    tr.step_batch(&mut m, &Batch::new(vec![examples[0].clone()], 0).unwrap()).unwrap();
    tr.step_batch(&mut m, &Batch::new(vec![examples[1].clone()], 0).unwrap()).unwrap();
    tr.set_ema_for_test(ema.clone());
    let meta = TrainerCheckpointMeta {
        base_model_sha256: bm_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        dataset_sha256: ds_sha.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: 2,
        dataset_len: examples.len(),
        schedule: sched,
        train_plan: None,
    };
    tr.save_checkpoint(&tmp, &m, &meta).unwrap();
    let mut m_rt = build_model(ModelKind::UntiedBf16, dev, 701);
    let expect = ResumeExpectations::new(bm_sha, tok_sha, ds_sha, examples.len());
    let loaded = LoraTrainer::from_checkpoint(&tmp, &mut m_rt, &expect).unwrap();
    let rt_bits = loaded.trainer.ema().unwrap().shadows()[0].to_bits().unwrap();
    assert_eq!(rt_bits[..6], got_seed_bits[..6], "{label}: sidecar round-trip must preserve -0.0 & subnormals");
    let peft_st = safetensors::SafeTensors::open(tmp.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE), Device::Cpu).unwrap();
    let first_name = m.adapter.as_ref().unwrap().param_names()[0].clone();
    let peft_bits = peft_st.get(&first_name).unwrap().to_bits().unwrap();
    assert_eq!(peft_bits[..6], got_seed_bits[..6], "{label}: <dir>/ema PEFT export must preserve -0.0 & subnormals");

    // Step 3 (> start_step): drive production separately-rounded RNE + DAZ/FTZ recurrence against
    // the independent stage-by-stage oracle.
    let mut step3_vals = masters[0].to_vec().unwrap();
    step3_vals[0] = 0.0_f32;
    step3_vals[1] = f32::from_bits(0x0000_0001);
    step3_vals[2] = f32::from_bits(0x8000_0001);
    step3_vals[3] = 1.0_f32;
    step3_vals[4] = m_fma;
    step3_vals[5] = f32::from_bits(0x0000_0001);
    let mut step3_masters = masters.clone();
    step3_masters[0] = Array::from_slice(&step3_vals, masters[0].shape(), dev).unwrap();
    ema.step_from_masters_for_test(3, &step3_masters, &[]).unwrap();
    assert_eq!(ema.updates(), 2);
    let got_step3_bits = ema.shadows()[0].to_bits().unwrap();
    for j in 0..step3_vals.len() {
        let want = independent_exact_ema_step(decay, seed_vals[j], step3_vals[j]).to_bits();
        assert_eq!(got_step3_bits[j], want, "{label}: step 3 elem {j} diverged from independent Exact oracle");
    }
    assert_ne!(got_step3_bits[4], fma_bits, "{label}: production prepare_update must not fuse FMA");
    assert_eq!(
        got_step3_bits[3],
        independent_exact_ema_step(decay, 0.0, 1.0).to_bits(),
        "{label}: DAZ must flush subnormal shadow input before multiply"
    );

    // Tininess-before-rounding FTZ discriminator through production `EmaState::prepare_update`:
    // decay = 0x3f7fffff (1 - 2^-24), shadow = f32::MIN_POSITIVE (2^-126), master = +0.0.
    // IEEE post-round RNE yields f32::MIN_POSITIVE (0x0080_0000), while Exact FTZ-before-rounding
    // flushes the tiny product to +0.0 (0x0000_0000) on both CPU and GPU.
    let tiny_decay = f32::from_bits(0x3f7f_ffff);
    assert_eq!(
        (std::hint::black_box(tiny_decay) * std::hint::black_box(f32::MIN_POSITIVE)).to_bits(),
        f32::MIN_POSITIVE.to_bits(),
        "sanity: IEEE RNE post-round must yield MIN_POSITIVE"
    );
    assert_eq!(independent_exact_ema_step(tiny_decay, f32::MIN_POSITIVE, 0.0).to_bits(), 0);
    let mut ema_tiny = EmaState::new_for_params(EmaConfig::new(tiny_decay, 1).unwrap(), &masters).unwrap();
    let mut tiny_seed = masters.clone();
    let mut ts0 = vec![0.0_f32; masters[0].size()];
    ts0[0] = f32::MIN_POSITIVE;
    tiny_seed[0] = Array::from_slice(&ts0, masters[0].shape(), dev).unwrap();
    ema_tiny.step_from_masters_for_test(1, &tiny_seed, &[]).unwrap();
    let mut tiny_step2 = masters.clone();
    tiny_step2[0] = Array::from_slice(&vec![0.0_f32; masters[0].size()], masters[0].shape(), dev).unwrap();
    ema_tiny.step_from_masters_for_test(2, &tiny_step2, &[]).unwrap();
    let tiny_got = ema_tiny.shadows()[0].to_bits().unwrap()[0];
    assert_eq!(
        tiny_got, 0x0000_0000,
        "{label}: tininess-before-rounding FTZ must flush 0x3f7fffff * MIN_POSITIVE to +0.0"
    );
}

fn verify_scalar_exact_recurrence_and_signed_zero() {
    verify_production_ema_edges_and_roundtrip(Device::Cpu, "cpu");
    if kernels::metal::Device::system_default().is_ok() {
        verify_production_ema_edges_and_roundtrip(Device::Gpu, "gpu");
    }
}

fn run_lora_ema_suite(dev: Device, label: &str) {
    let tmp = TmpPath::dir("t11_ema_lora", label);
    let examples = sample_lora_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let total_steps = 6usize;
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 1e-4, 1, total_steps).unwrap();
    let decay = 0.9_f32;
    let start_step = 2u64;
    let ema_cfg = EmaConfig::new(decay, start_step).unwrap();
    let clamp = Some(DeltaNormClamp::new(0.05, DeltaNormMode::Abs).unwrap());

    // Build model with DoRA + modules_to_save (BF16 lm_head) + fixed seed + dropout!
    let make_model_and_adapter = || {
        let mut m = build_model(ModelKind::UntiedBf16, dev, 711);
        let lcfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            use_dora: true,
            dropout: 0.1,
            seed: 37,
            ..LoraConfig::all_linear()
        }
        .with_lm_head();
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        m
    };

    // 1. Allocator steady live_bytes delta == 4*n (page-rounded per Metal 16 KiB buffer) with
    //    exact 1:1 buffer count, zero retained scratch, and zero mmap shadow bytes!
    {
        let mut m_alloc = make_model_and_adapter();
        let masters = m_alloc.adapter.as_ref().unwrap().params();
        let n_elems: usize = masters.iter().map(|p| p.size()).sum();
        let expected_page_bytes: usize = masters
            .iter()
            .map(|p| (p.size() * 4).max(1).div_ceil(16384) * 16384)
            .sum();
        let mut tr_alloc = LoraTrainer::new(&m_alloc, 2e-3, 0.0).unwrap();
        rustymetal::eval(&tr_alloc.adamw().unwrap().state()).unwrap();
        rustymetal::alloc::clear_cache();
        let live_before = rustymetal::alloc::live_bytes();
        let bufs_before = rustymetal::alloc::live_buffers();
        let mapped_before = rustymetal::alloc::mapped_bytes();
        let mapped_views_before = rustymetal::alloc::mapped_view_bytes();
        tr_alloc.enable_ema(&m_alloc, ema_cfg).unwrap();
        rustymetal::alloc::clear_cache();
        let live_after = rustymetal::alloc::live_bytes();
        let bufs_after = rustymetal::alloc::live_buffers();
        let mapped_after = rustymetal::alloc::mapped_bytes();
        let mapped_views_after = rustymetal::alloc::mapped_view_bytes();
        let exact_shadow_bytes: usize = tr_alloc
            .ema()
            .unwrap()
            .shadows()
            .iter()
            .map(|a| a.size() * a.dtype().size())
            .sum();
        assert_eq!(exact_shadow_bytes, n_elems * 4, "{label}: exact shadow nbytes == 4*n");
        assert_eq!(
            bufs_after - bufs_before,
            masters.len() as isize,
            "{label}: steady live_buffers delta must equal trainable param count (zero leaked scratch)"
        );
        assert_eq!(
            live_after - live_before,
            expected_page_bytes as isize,
            "{label}: steady allocator live_bytes delta must match exact page-rounded 4*n buffers"
        );
        assert_eq!(mapped_after - mapped_before, 0, "{label}: EMA shadows must have zero mapped_bytes");
        assert_eq!(
            mapped_views_after - mapped_views_before,
            0,
            "{label}: EMA shadows must have zero mapped_view_bytes"
        );
        drop(tr_alloc);
        rustymetal::alloc::clear_cache();
        let _ = LoraAdapter::detach_from(&mut m_alloc);

        // Also verify literal `live_bytes delta == 4 * n` on a page-multiple (16 KiB = 4096 F32) master!
        let page_masters = [Array::from_slice(&vec![1.0_f32; 4096], &[64, 64], dev).unwrap()];
        rustymetal::eval(&[&page_masters[0]]).unwrap();
        rustymetal::alloc::clear_cache();
        let lb0 = rustymetal::alloc::live_bytes();
        let mb0 = rustymetal::alloc::mapped_bytes();
        let ema_exact = rustymetal::lora::EmaState::new_for_params(ema_cfg, &page_masters).unwrap();
        rustymetal::alloc::clear_cache();
        assert_eq!(
            rustymetal::alloc::live_bytes() - lb0,
            (4096 * 4) as isize,
            "{label}: page-multiple master live_bytes delta must be literally 4*n"
        );
        assert_eq!(rustymetal::alloc::mapped_bytes() - mb0, 0);
        drop(ema_exact);
        drop(page_masters);
        rustymetal::alloc::clear_cache();
    }

    // 2. EMA-OFF baseline (accum = 2 on even steps, fused on odd steps -> wait: fixed accum=2 for
    //    exact cursor invariance!).
    let accum = 2usize;
    let mut m_off = make_model_and_adapter();
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m_off).unwrap();
    let mut tr_off = LoraTrainer::new(&m_off, 2e-3, 0.0)
        .unwrap()
        .with_delta_norm_clamp(clamp);
    let mut off_stats = Vec::new();
    for step in 0..total_steps {
        tr_off.set_lr(sched.lr_at(step));
        let b0 = Batch::new(vec![examples[(step * 2) % examples.len()].clone()], 0).unwrap();
        let b1 = Batch::new(vec![examples[(step * 2 + 1) % examples.len()].clone()], 0).unwrap();
        let st = tr_off.step_accum(&mut m_off, &[b0, b1]).unwrap();
        off_stats.push((
            st.loss.to_bits(),
            st.loss_main.to_bits(),
            st.grad_norm.to_bits(),
            st.max_lora_frob.to_bits(),
            st.max_lora_rms_frob.to_bits(),
            st.clamped_lora_modules,
            st.targets,
        ));
    }

    // 3. EMA-ON uninterrupted run with step-1 (pre-start), step-2 (seed periodic), step-4 (periodic),
    //    step-5 (yield), and step-6 (final) saves + independent scalar oracle tracking!
    let mut m_on = make_model_and_adapter();
    let mut tr_on = LoraTrainer::new(&m_on, 2e-3, 0.0)
        .unwrap()
        .with_delta_norm_clamp(clamp)
        .with_ema(&m_on, ema_cfg)
        .unwrap();
    let periodic_root = tmp.join("periodic_root");
    let prestart_dir = tmp.join("step1_prestart");
    let yield_dir = tmp.join("step5_yield");
    let final_dir = tmp.join("step6_final");

    let mut oracle_shadows: Vec<Vec<f32>> = m_on
        .adapter
        .as_ref()
        .unwrap()
        .params()
        .iter()
        .map(|p| vec![0.0_f32; p.size()])
        .collect();
    let mut on_stats = Vec::new();

    let make_meta = |completed: usize| TrainerCheckpointMeta {
        base_model_sha256: bm_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        dataset_sha256: ds_sha.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum,
        next_example_idx: completed * accum,
        dataset_len: examples.len(),
        schedule: sched,
        train_plan: Some(SavedTrainPlan::Interval { checkpoint_every: 0 }),
    };

    for step in 0..total_steps {
        tr_on.set_lr(sched.lr_at(step));
        let b0 = Batch::new(vec![examples[(step * 2) % examples.len()].clone()], 0).unwrap();
        let b1 = Batch::new(vec![examples[(step * 2 + 1) % examples.len()].clone()], 0).unwrap();
        let st = tr_on.step_accum(&mut m_on, &[b0, b1]).unwrap();
        on_stats.push((
            st.loss.to_bits(),
            st.loss_main.to_bits(),
            st.grad_norm.to_bits(),
            st.max_lora_frob.to_bits(),
            st.max_lora_rms_frob.to_bits(),
            st.clamped_lora_modules,
            st.targets,
        ));

        let completed = step + 1;
        let live_now = m_on.adapter.as_ref().unwrap().params();
        if (completed as u64) < start_step {
            assert_eq!(tr_on.ema().unwrap().updates(), 0);
        } else if (completed as u64) == start_step {
            assert_eq!(tr_on.ema().unwrap().updates(), 1);
            for (os, lp) in oracle_shadows.iter_mut().zip(&live_now) {
                *os = lp.to_vec().unwrap();
            }
        } else {
            assert_eq!(tr_on.ema().unwrap().updates(), (completed as u64) - start_step + 1);
            for (os, lp) in oracle_shadows.iter_mut().zip(&live_now) {
                let lv = lp.to_vec().unwrap();
                for (sv, mv) in os.iter_mut().zip(lv) {
                    *sv = ema_recurrence_exact_f32(decay, *sv, mv);
                }
            }
        }
        // Assert shadow bits match independent scalar oracle at every step!
        for (k, (actual, expected)) in tr_on.ema().unwrap().shadows().iter().zip(&oracle_shadows).enumerate() {
            let act_bits = actual.to_bits().unwrap();
            let exp_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
            assert_eq!(act_bits, exp_bits, "{label}: step {completed} tensor {k} EMA oracle mismatch");
        }

        if completed == 1 {
            // Before start_step: persist ema_state.safetensors with updates=0, NO <dir>/ema/!
            tr_on.save_checkpoint(&prestart_dir, &m_on, &make_meta(1)).unwrap();
            assert!(prestart_dir.join(EMA_STATE_FILE).is_file());
            assert!(!prestart_dir.join(EMA_EXPORT_DIR).exists(), "no <dir>/ema/ before start_step");
        } else if completed == 2 || completed == 4 {
            let meta = make_meta(completed);
            save_periodic_checkpoint(&periodic_root, completed as u64, total_steps as u64, None, &[EMA_STATE_FILE], |staged| {
                tr_on.save_checkpoint_with_reason(staged, &m_on, &meta, Some(SaveReason::PeriodicStep))
            })
            .unwrap();
        } else if completed == 5 {
            tr_on
                .save_checkpoint_with_reason(&yield_dir, &m_on, &make_meta(5), Some(SaveReason::CooperativeYield))
                .unwrap();
        }
    }
    tr_on.save_checkpoint_with_reason(&final_dir, &m_on, &make_meta(total_steps), Some(SaveReason::Completed)).unwrap();

    // Verify 0-ULP live invariance between EMA-OFF and EMA-ON!
    assert_eq!(off_stats, on_stats, "{label}: live step stats must be 0-ULP invariant");
    assert_eq!(
        params_bits(m_off.adapter.as_ref().unwrap()),
        params_bits(m_on.adapter.as_ref().unwrap()),
        "{label}: live adapter weights must be 0-ULP invariant"
    );
    assert_eq!(
        arrays_bits(&tr_off.adamw().unwrap().state().into_iter().cloned().collect::<Vec<_>>()),
        arrays_bits(&tr_on.adamw().unwrap().state().into_iter().cloned().collect::<Vec<_>>()),
        "{label}: AdamW moments must be 0-ULP invariant"
    );

    // 4. Fork-resume from pre-start (step 1), periodic seed (step 2), periodic mid (step 4), and
    //    cooperative yield (step 5) -> finish to step 6 -> 0-ULP live & EMA PEFT parity!
    let final_live_bits = params_bits(m_on.adapter.as_ref().unwrap());
    let final_ema_bits = arrays_bits(tr_on.ema().unwrap().shadows());
    let final_ema_peft_bits = safetensors_bits(&final_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE));
    let final_live_peft_bits = safetensors_bits(&final_dir.join(WEIGHTS_FILE));
    assert_ne!(final_ema_peft_bits, final_live_peft_bits, "EMA PEFT weights must differ from live PEFT weights");

    let step2_dir = periodic_root.join("checkpoints").join(step_dir_name(2));
    let step4_dir = periodic_root.join("checkpoints").join(step_dir_name(4));
    assert!(step2_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());
    assert!(step4_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE).is_file());

    for (tag, fork_src) in [
        ("prestart1", prestart_dir.as_path()),
        ("periodic2", step2_dir.as_path()),
        ("periodic4", step4_dir.as_path()),
        ("yield5", yield_dir.as_path()),
    ] {
        let mut m_f = build_model(ModelKind::UntiedBf16, dev, 711);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let mut loaded = LoraTrainer::from_checkpoint(fork_src, &mut m_f, &expect).unwrap();
        loaded.trainer = loaded.trainer.with_delta_norm_clamp(clamp);
        for step in loaded.completed_steps..total_steps {
            loaded.trainer.set_lr(loaded.schedule.lr_at(step));
            let b0 = Batch::new(vec![examples[(step * 2) % examples.len()].clone()], 0).unwrap();
            let b1 = Batch::new(vec![examples[(step * 2 + 1) % examples.len()].clone()], 0).unwrap();
            let st = loaded.trainer.step_accum(&mut m_f, &[b0, b1]).unwrap();
            let got = (
                st.loss.to_bits(),
                st.loss_main.to_bits(),
                st.grad_norm.to_bits(),
                st.max_lora_frob.to_bits(),
                st.max_lora_rms_frob.to_bits(),
                st.clamped_lora_modules,
                st.targets,
            );
            assert_eq!(got, on_stats[step], "{label}/{tag}: step {} returned StepStats bits diverged", step + 1);
        }
        let fork_out = tmp.join(format!("fork_out_{tag}"));
        loaded.trainer.save_checkpoint(&fork_out, &m_f, &make_meta(total_steps)).unwrap();
        assert_eq!(params_bits(m_f.adapter.as_ref().unwrap()), final_live_bits, "{label}/{tag}: live 0-ULP");
        assert_eq!(arrays_bits(loaded.trainer.ema().unwrap().shadows()), final_ema_bits, "{label}/{tag}: ema 0-ULP");
        assert_eq!(
            safetensors_bits(&fork_out.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)),
            final_ema_peft_bits,
            "{label}/{tag}: <dir>/ema/ PEFT 0-ULP"
        );
    }

    // 5. Load `<final>/ema/` via normal PEFT `LoraAdapter::load_into` (`--init-adapter <ckpt>/ema`)
    //    and verify exact EMA shadow weights + fresh AdamW cursor (t = 0).
    {
        let mut m_init = build_model(ModelKind::UntiedBf16, dev, 711);
        LoraAdapter::load_into(final_dir.join(EMA_EXPORT_DIR), &mut m_init).unwrap();
        assert_eq!(
            params_bits(m_init.adapter.as_ref().unwrap()),
            final_ema_bits,
            "{label}: --init-adapter <ckpt>/ema must load exact EMA shadows"
        );
        let fresh_tr = LoraTrainer::new(&m_init, 1e-3, 0.0).unwrap();
        assert_eq!(fresh_tr.adamw().unwrap().steps(), 0);
        assert!(fresh_tr.ema().is_none());
    }

    // 6. Same-directory save overwrite (`--resume DIR --out DIR`) preserves 0-ULP & updates `<dir>/ema/`.
    {
        let same_dir = tmp.join("same_dir_overwrite");
        let mut m_s = build_model(ModelKind::UntiedBf16, dev, 711);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let loaded = LoraTrainer::from_checkpoint(&step4_dir, &mut m_s, &expect).unwrap();
        loaded.trainer.save_checkpoint(&same_dir, &m_s, &make_meta(4)).unwrap();
        // Resume from same_dir and overwrite same_dir at step 6!
        let mut m_s2 = build_model(ModelKind::UntiedBf16, dev, 711);
        let mut loaded2 = LoraTrainer::from_checkpoint(&same_dir, &mut m_s2, &expect).unwrap();
        loaded2.trainer = loaded2.trainer.with_delta_norm_clamp(clamp);
        for step in loaded2.completed_steps..total_steps {
            loaded2.trainer.set_lr(loaded2.schedule.lr_at(step));
            let b0 = Batch::new(vec![examples[(step * 2) % examples.len()].clone()], 0).unwrap();
            let b1 = Batch::new(vec![examples[(step * 2 + 1) % examples.len()].clone()], 0).unwrap();
            let st = loaded2.trainer.step_accum(&mut m_s2, &[b0, b1]).unwrap();
            let got = (
                st.loss.to_bits(),
                st.loss_main.to_bits(),
                st.grad_norm.to_bits(),
                st.max_lora_frob.to_bits(),
                st.max_lora_rms_frob.to_bits(),
                st.clamped_lora_modules,
                st.targets,
            );
            assert_eq!(got, on_stats[step], "{label}/same_dir: step {} returned StepStats bits diverged", step + 1);
        }
        loaded2.trainer.save_checkpoint(&same_dir, &m_s2, &make_meta(total_steps)).unwrap();
        assert_eq!(
            safetensors_bits(&same_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)),
            final_ema_peft_bits,
            "{label}: same-dir overwrite <dir>/ema/ 0-ULP"
        );
    }

    // 7. Live-only `--save-merged`: verify merged export uses live adapter weights, NOT EMA shadows.
    if dev == Device::Cpu {
        let base_hf = tmp.join("base_hf");
        fs::create_dir_all(&base_hf).unwrap();
        let merged_out = tmp.join("merged_live");
        let base_cfg_json = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}"#;
        fs::write(base_hf.join("config.json"), base_cfg_json).unwrap();
        let mut m_live_merge = build_model(ModelKind::UntiedBf16, Device::Cpu, 711);
        LoraAdapter::load_into(&final_dir, &mut m_live_merge).unwrap();
        let live_ad = LoraAdapter::detach_from(&mut m_live_merge).unwrap().unwrap();
        // Verify save_merged_checkpoint produces the exact live merged weights (differing from merging EMA).
        let mut m_ema_merge = build_model(ModelKind::UntiedBf16, Device::Cpu, 711);
        LoraAdapter::load_into(final_dir.join(EMA_EXPORT_DIR), &mut m_ema_merge).unwrap();
        let ema_ad = LoraAdapter::detach_from(&mut m_ema_merge).unwrap().unwrap();
        let merged_ema = tmp.join("merged_ema");
        save_merged_checkpoint(&mut m_live_merge, &live_ad, &base_hf, &merged_out, Some(Dtype::F32)).unwrap();
        save_merged_checkpoint(&mut m_ema_merge, &ema_ad, &base_hf, &merged_ema, Some(Dtype::F32)).unwrap();
        assert_ne!(
            safetensors_bits(&merged_out.join("model.safetensors")),
            safetensors_bits(&merged_ema.join("model.safetensors")),
            "live-only --save-merged must export live weights, distinct from EMA weights"
        );
    }
}

fn run_dpo_ema_suite(dev: Device, label: &str) {
    let tmp = TmpPath::dir("t11_ema_dpo", label);
    let pairs = sample_dpo_pairs();
    let dcfg = DpoConfig::dpo(0.1);
    let total_steps = 5usize;
    let sched = LrSchedule::new(LrScheduleKind::Constant, 5e-4, 0.0, 0, total_steps).unwrap();
    let ema_cfg = EmaConfig::new(0.85, 2).unwrap();

    let make_model = || {
        let mut m = build_model(ModelKind::UntiedBf16, dev, 811);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.05, seed: 19, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        m
    };

    let mut m_off = make_model();
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m_off).unwrap();
    let ds_sha = RefCacheKey::from_parts(
        &pairs,
        &ChatDelimiters::raw(),
        true,
        tok_sha.clone(),
        bm_sha.clone(),
        NONE_SHA256.into(),
        0,
    )
    .unwrap()
    .dataset_sha256;
    let (rw, rl) = compute_ref_nlls(&mut m_off, &pairs, 0).unwrap();

    let mut tr_off = DpoTrainer::new(&m_off, dcfg, 5e-4, 0.0)
        .unwrap()
        .with_ref_cache(rw.clone(), rl.clone())
        .unwrap();
    let mut off_losses = Vec::new();
    for step in 0..total_steps {
        let idx = step % pairs.len();
        let pb = PreferenceBatch::single(pairs[idx].clone()).unwrap();
        let st = tr_off.step_batch_indexed(&mut m_off, &pb, &[idx]).unwrap();
        off_losses.push((
            st.loss.to_bits(),
            st.grad_norm.to_bits(),
            st.chosen_reward.to_bits(),
            st.rejected_reward.to_bits(),
            st.margin.to_bits(),
            st.reward_acc.to_bits(),
            st.max_lora_frob.to_bits(),
            st.max_lora_rms_frob.to_bits(),
            st.clamped_lora_modules,
            st.pairs,
        ));
    }

    let mut m_on = make_model();
    let mut tr_on = DpoTrainer::new(&m_on, dcfg, 5e-4, 0.0)
        .unwrap()
        .with_ref_cache(rw.clone(), rl.clone())
        .unwrap()
        .with_ema(&m_on, ema_cfg)
        .unwrap();
    let periodic_root = tmp.join("dpo_periodic");
    let yield_dir = tmp.join("dpo_yield");
    let final_dir = tmp.join("dpo_final");
    let make_meta = |completed: usize| TrainerCheckpointMeta {
        base_model_sha256: bm_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        dataset_sha256: ds_sha.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: completed,
        dataset_len: pairs.len(),
        schedule: sched,
        train_plan: Some(SavedTrainPlan::Interval { checkpoint_every: 0 }),
    };

    let mut on_losses = Vec::new();
    for step in 0..total_steps {
        let idx = step % pairs.len();
        let pb = PreferenceBatch::single(pairs[idx].clone()).unwrap();
        let st = tr_on.step_batch_indexed(&mut m_on, &pb, &[idx]).unwrap();
        on_losses.push((
            st.loss.to_bits(),
            st.grad_norm.to_bits(),
            st.chosen_reward.to_bits(),
            st.rejected_reward.to_bits(),
            st.margin.to_bits(),
            st.reward_acc.to_bits(),
            st.max_lora_frob.to_bits(),
            st.max_lora_rms_frob.to_bits(),
            st.clamped_lora_modules,
            st.pairs,
        ));
        let completed = step + 1;
        if completed == 2 {
            let meta = make_meta(2);
            save_periodic_checkpoint(&periodic_root, 2, total_steps as u64, None, &[EMA_STATE_FILE], |staged| {
                tr_on.save_checkpoint_with_reason(staged, &m_on, &meta, Some(SaveReason::PeriodicStep))
            })
            .unwrap();
        } else if completed == 3 {
            tr_on
                .save_checkpoint_with_reason(&yield_dir, &m_on, &make_meta(3), Some(SaveReason::CooperativeYield))
                .unwrap();
        }
    }
    tr_on.save_checkpoint_with_reason(&final_dir, &m_on, &make_meta(total_steps), Some(SaveReason::Completed)).unwrap();

    assert_eq!(off_losses, on_losses, "{label}: DPO live loss/grad_norm 0-ULP invariant");
    assert_eq!(
        params_bits(m_off.adapter.as_ref().unwrap()),
        params_bits(m_on.adapter.as_ref().unwrap()),
        "{label}: DPO live params 0-ULP invariant"
    );

    let want_ema_peft = safetensors_bits(&final_dir.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE));
    let step2_dir = periodic_root.join("checkpoints").join(step_dir_name(2));
    for (tag, src) in [("periodic2", step2_dir.as_path()), ("yield3", yield_dir.as_path())] {
        let mut mf = build_model(ModelKind::UntiedBf16, dev, 811);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), pairs.len());
        let mut loaded = DpoTrainer::from_checkpoint(src, &mut mf, dcfg, &expect).unwrap();
        loaded.trainer = loaded.trainer.with_ref_cache(rw.clone(), rl.clone()).unwrap();
        for (step, &want) in on_losses.iter().enumerate().take(total_steps).skip(loaded.completed_steps) {
            let idx = step % pairs.len();
            let pb = PreferenceBatch::single(pairs[idx].clone()).unwrap();
            let st = loaded.trainer.step_batch_indexed(&mut mf, &pb, &[idx]).unwrap();
            let got = (
                st.loss.to_bits(),
                st.grad_norm.to_bits(),
                st.chosen_reward.to_bits(),
                st.rejected_reward.to_bits(),
                st.margin.to_bits(),
                st.reward_acc.to_bits(),
                st.max_lora_frob.to_bits(),
                st.max_lora_rms_frob.to_bits(),
                st.clamped_lora_modules,
                st.pairs,
            );
            assert_eq!(got, want, "{label}/DPO/{tag}: step {} returned DpoStepStats bits diverged", step + 1);
        }
        let fout = tmp.join(format!("dpo_fork_{tag}"));
        loaded.trainer.save_checkpoint(&fout, &mf, &make_meta(total_steps)).unwrap();
        assert_eq!(
            safetensors_bits(&fout.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)),
            want_ema_peft,
            "{label}/DPO/{tag}: <dir>/ema/ PEFT 0-ULP fork parity"
        );
    }
}

#[test]
fn ema_periodic_yield_resume() {
    let _g = alloc_guard();
    verify_scalar_exact_recurrence_and_signed_zero();
    run_lora_ema_suite(Device::Cpu, "cpu");
    run_dpo_ema_suite(Device::Cpu, "cpu");
    if kernels::metal::Device::system_default().is_ok() {
        run_lora_ema_suite(Device::Gpu, "gpu");
        run_dpo_ema_suite(Device::Gpu, "gpu");
    }
}
