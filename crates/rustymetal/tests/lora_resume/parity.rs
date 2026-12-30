//! T1 (0-ULP `1x6 == 3x2` across full adapter matrix + sequential cursor wrap) and
//! T3 (`save -> load -> save` byte identity + zero-leak + peak owned `<= 1.05x`).

use crate::{
    ModelKind, TmpPath, alloc_guard, assert_zero_ulp, base_lora_cfg, build_model, capture_result, make_examples,
    run_split_vs_contiguous, run_steps,
};
use rustymetal::alloc;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
};
use rustymetal::lora::{
    Ia3Config, LoraAdapter, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, Targets,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::Device;

#[test]
fn t1_split_equals_contiguous_lora_dora_ia3_m2s_rslora_peft_experts_gpu_and_cpu() {
    let _g = alloc_guard();
    let examples = make_examples(3); // len=3 -> wraps under batch=2, accum=2, 6 steps
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 6).unwrap();

    for dev in [Device::Cpu, Device::Gpu] {
        // 1. LoRA + dropout=0.05 + seed=42 + checkpoint_every in {0, 1}
        for ckpt_every in [0usize, 1] {
            let lbl = format!("lora_{dev:?}_ce{ckpt_every}");
            run_split_vs_contiguous(
                &lbl,
                ModelKind::DenseBf16,
                dev,
                ckpt_every,
                false,
                1.0,
                0.01,
                sched,
                &examples,
                2,
                2,
                &[2, 4, 6],
                |m| {
                    LoraAdapter::new(m, base_lora_cfg(42, 0.05)).unwrap().install_into(m).unwrap();
                },
            );
        }

        // 2. DoRA + loraplus=8.0 + dropout=0.3 + seed=42
        run_split_vs_contiguous(
            &format!("dora_{dev:?}"),
            ModelKind::DenseBf16,
            dev,
            0,
            false,
            8.0,
            0.01,
            sched,
            &examples,
            2,
            2,
            &[2, 4, 6],
            |m| {
                let mut cfg = base_lora_cfg(42, 0.3);
                cfg.use_dora = true;
                LoraAdapter::new(m, cfg).unwrap().install_into(m).unwrap();
            },
        );

        // 3. IA3
        run_split_vs_contiguous(
            &format!("ia3_{dev:?}"),
            ModelKind::DenseBf16,
            dev,
            0,
            false,
            1.0,
            0.01,
            sched,
            &examples,
            2,
            2,
            &[2, 4, 6],
            |m| {
                let ic = Ia3Config::for_model(&m.config);
                LoraAdapter::new_ia3(m, ic).unwrap().install_into(m).unwrap();
            },
        );

        // 4. modules_to_save (norms + untied lm_head) + rslora
        run_split_vs_contiguous(
            &format!("m2s_rslora_{dev:?}"),
            ModelKind::UntiedBf16,
            dev,
            1,
            false,
            2.0,
            0.01,
            sched,
            &examples,
            2,
            2,
            &[2, 4, 6],
            |m| {
                let mut cfg = base_lora_cfg(42, 0.05).with_all_norms(m).with_lm_head();
                cfg.use_rslora = true;
                LoraAdapter::new(m, cfg).unwrap().install_into(m).unwrap();
            },
        );

        // 5. MoE with --peft-experts (2-D mlp.experts.* in adapter_model, canonical 3-D switch_mlp in optimizer_state)
        run_split_vs_contiguous(
            &format!("moe_peft_experts_{dev:?}"),
            ModelKind::MoeBf16,
            dev,
            0,
            true,
            4.0,
            0.0,
            sched,
            &examples,
            2,
            2,
            &[2, 4, 6],
            |m| {
                let mut cfg = base_lora_cfg(42, 0.05);
                cfg.target_modules = Targets::AllLinear;
                LoraAdapter::new(m, cfg).unwrap().install_into(m).unwrap();
            },
        );
    }
}

#[test]
fn t1_sequential_cursor_crosses_epoch_and_differs_from_restart_at_zero() {
    let _g = alloc_guard();
    let examples = make_examples(7);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 9).unwrap();

    for dev in [Device::Cpu, Device::Gpu] {
        let (cont, split) = run_split_vs_contiguous(
            &format!("cursor_epoch_{dev:?}"),
            ModelKind::DenseBf16,
            dev,
            0,
            false,
            1.0,
            0.0,
            sched,
            &examples,
            1,
            1,
            &[3, 6, 9],
            |m| {
                LoraAdapter::new(m, base_lora_cfg(42, 0.05)).unwrap().install_into(m).unwrap();
            },
        );

        // Now verify restarting cursor at 0 on slices 2 & 3 produces strictly DIFFERENT weights.
        let mut m_rst = build_model(ModelKind::DenseBf16, dev, 101);
        LoraAdapter::new(&m_rst, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m_rst).unwrap();
        let mut tr_rst = LoraTrainer::new(&m_rst, sched.max_lr, 0.0).unwrap();
        let mut stats_rst = Vec::new();
        for &(lo, hi) in &[(0usize, 3usize), (3, 6), (6, 9)] {
            let mut next = 0usize; // buggy cursor reset!
            stats_rst.extend(run_steps(&mut m_rst, &mut tr_rst, sched, &examples, 1, 1, 0, lo, hi, &mut next));
        }
        let rst = capture_result(&m_rst, &tr_rst, stats_rst);
        assert_ne!(cont.param_bits, rst.param_bits, "{dev:?}: restarting cursor at 0 must diverge from sequential cursor");
        assert_eq!(cont.param_bits, split.param_bits);
    }
}

#[test]
fn t3_save_load_save_byte_identical_zero_leak_and_bounded_peak() {
    let _g = alloc_guard();
    let examples = make_examples(3);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 6).unwrap();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());

    for dev in [Device::Cpu, Device::Gpu] {
        alloc::clear_cache();
        assert_eq!(
            (alloc::live_bytes(), alloc::owned_bytes(), alloc::mapped_view_bytes()),
            (0, 0, 0),
            "{dev:?}: dirty allocator state before T3"
        );

        let tmp = TmpPath::dir("lora-resume-t3", &format!("{dev:?}"));
        let dir1 = tmp.join("ckpt1");
        let dir2 = tmp.join("ckpt2");

        // Fresh baseline peak owned bytes over 2 steps -> save
        alloc::reset_peak();
        let fresh_peak = {
            let mut m = build_model(ModelKind::DenseBf16, dev, 101);
            let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
            LoraAdapter::new(&m, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m).unwrap();
            let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
            let mut next = 0usize;
            run_steps(&mut m, &mut tr, sched, &examples, 2, 1, 0, 0, 2, &mut next);
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha,
                tokenizer_sha256: tok_sha,
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: true,
                no_append_eos: false,
                peft_experts: false,
                batch: 2,
                accum: 1,
                next_example_idx: next,
                dataset_len: examples.len(),
                schedule: sched,
                train_plan: None,
            };
            tr.save_checkpoint(&dir1, &m, &meta).unwrap();
            alloc::peak_owned_bytes()
        };
        alloc::clear_cache();
        assert_eq!(
            (alloc::live_bytes(), alloc::owned_bytes(), alloc::mapped_view_bytes()),
            (0, 0, 0),
            "{dev:?}: leaked after fresh save + drop"
        );

        // Save -> load -> save (0 steps between): optimizer_state.safetensors & trainer_state.json byte-identical
        {
            let mut m = build_model(ModelKind::DenseBf16, dev, 101);
            let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
            let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
            let loaded = LoraTrainer::from_checkpoint(&dir1, &mut m, &expect).unwrap();
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha,
                tokenizer_sha256: tok_sha,
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: loaded.raw_mode,
                no_append_eos: loaded.no_append_eos,
                peft_experts: loaded.peft_experts,
                batch: loaded.batch,
                accum: loaded.accum,
                next_example_idx: loaded.next_example_idx,
                dataset_len: loaded.dataset_len,
                schedule: loaded.schedule,
                train_plan: None,
            };
            loaded.trainer.save_checkpoint(&dir2, &m, &meta).unwrap();
        }
        assert_eq!(
            std::fs::read(dir1.join(OPTIMIZER_STATE_FILE)).unwrap(),
            std::fs::read(dir2.join(OPTIMIZER_STATE_FILE)).unwrap(),
            "{dev:?}: save->load->save optimizer_state.safetensors bytes differed"
        );
        assert_eq!(
            std::fs::read(dir1.join(TRAINER_STATE_FILE)).unwrap(),
            std::fs::read(dir2.join(TRAINER_STATE_FILE)).unwrap(),
            "{dev:?}: save->load->save trainer_state.json bytes differed"
        );
        alloc::clear_cache();
        assert_eq!(
            (alloc::live_bytes(), alloc::owned_bytes(), alloc::mapped_view_bytes()),
            (0, 0, 0),
            "{dev:?}: leaked after save->load->save + drop"
        );

        // Resume DIR == --out DIR: load -> step -> save -> drop -> 0 bytes live/owned/mapped_view & peak <= 1.05x
        alloc::reset_peak();
        let resume_peak = {
            let mut m = build_model(ModelKind::DenseBf16, dev, 101);
            let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
            let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
            let mut loaded = LoraTrainer::from_checkpoint(&dir1, &mut m, &expect).unwrap();
            let mut next = loaded.next_example_idx;
            run_steps(&mut m, &mut loaded.trainer, loaded.schedule, &examples, loaded.batch, loaded.accum, 0, 2, 4, &mut next);
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha,
                tokenizer_sha256: tok_sha,
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: loaded.raw_mode,
                no_append_eos: loaded.no_append_eos,
                peft_experts: loaded.peft_experts,
                batch: loaded.batch,
                accum: loaded.accum,
                next_example_idx: next,
                dataset_len: loaded.dataset_len,
                schedule: loaded.schedule,
                train_plan: None,
            };
            loaded.trainer.save_checkpoint(&dir1, &m, &meta).unwrap();
            alloc::peak_owned_bytes()
        };
        alloc::clear_cache();
        assert_eq!(
            (alloc::live_bytes(), alloc::owned_bytes(), alloc::mapped_view_bytes()),
            (0, 0, 0),
            "{dev:?}: leaked after --resume DIR==--out step + save + drop"
        );
        assert!(
            (resume_peak as f64) <= (fresh_peak as f64) * 1.05,
            "{dev:?}: resume peak_owned_bytes {resume_peak} exceeded 1.05x fresh peak {fresh_peak}"
        );

        // Confirm resumed DIR==--out checkpoint is still valid and loads cleanly
        {
            let mut m = build_model(ModelKind::DenseBf16, dev, 101);
            let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
            let expect = ResumeExpectations::new(bm_sha, tok_sha, ds_sha.clone(), examples.len());
            let loaded = LoraTrainer::from_checkpoint(&dir1, &mut m, &expect).unwrap();
            assert_eq!(loaded.completed_steps, 4);
            assert_eq!(loaded.next_example_idx, 8);
        }
        alloc::clear_cache();
        assert_eq!(
            (alloc::live_bytes(), alloc::owned_bytes(), alloc::mapped_view_bytes()),
            (0, 0, 0),
            "{dev:?}: leaked after post-resume verify"
        );
    }
    let _ = assert_zero_ulp;
}
