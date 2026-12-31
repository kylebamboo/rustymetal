#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! T11d: Pre-commit live `<out>/ema/` TOCTOU swap & in-place rewrite refusal (both seeded
//! `InPlace` replacement and managed retirement) plus explicit-EMA-flag generation-drift pinning.

use crate::{ModelKind, TmpPath, alloc_guard, build_model};
use kernels::metal::sys::fs::{FileId, path_file_id_nofollow};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
    peek_trainer_state, save_trainer_checkpoint_with_precommit_hook,
};
use rustymetal::lora::{
    Batch, CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, EmaConfig, LoraAdapter, LoraConfig,
    LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE, err_resume_invalid_ema,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::Device;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

fn sample_examples() -> Vec<(Vec<u32>, Vec<bool>)> {
    vec![
        (vec![1, 2, 3, 4, 5, 6], vec![false, false, true, true, true, true]),
        (vec![7, 8, 9, 10, 11], vec![false, true, true, true, true]),
    ]
}

fn copy_dir_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for ent in fs::read_dir(src).unwrap() {
        let ent = ent.unwrap();
        let src_p = ent.path();
        let dst_p = dst.join(ent.file_name());
        if ent.file_type().unwrap().is_dir() {
            copy_dir_tree(&src_p, &dst_p);
        } else {
            fs::copy(&src_p, &dst_p).unwrap();
        }
    }
}

fn snapshot_top_level(dir: &Path) -> Vec<(String, FileId, Vec<u8>)> {
    let mut out = Vec::new();
    for name in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, EMA_STATE_FILE] {
        let p = dir.join(name);
        if p.is_file() {
            let id = path_file_id_nofollow(&p).unwrap();
            out.push((name.to_string(), id, fs::read(&p).unwrap()));
        }
    }
    out
}

/// Flip a single bit in the last payload byte of a valid safetensors file in-place (preserving inode
/// and keeping the safetensors header structurally valid).
fn flip_last_payload_bit_in_place(path: &Path) -> Vec<u8> {
    let mut f = fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let len = f.metadata().unwrap().len();
    assert!(len > 16);
    f.seek(SeekFrom::Start(len - 1)).unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    b[0] ^= 0x01;
    f.seek(SeekFrom::Start(len - 1)).unwrap();
    f.write_all(&b).unwrap();
    f.sync_all().unwrap();
    drop(f);
    fs::read(path).unwrap()
}

#[test]
fn ema_live_export_toctou_and_explicit_pin_drift() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("t11_ema_toctou", "cpu");
    let examples = sample_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 4).unwrap();

    // Build checkpoints at `steps` completed steps (`total_steps = 4`).
    let make_ckpt = |dir: &Path, ema_cfg: Option<EmaConfig>, steps: usize| {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 921);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        if let Some(cfg) = ema_cfg {
            tr = tr.with_ema(&m, cfg).unwrap();
        }
        for s in 0..steps {
            tr.step_batch(&mut m, &Batch::new(vec![examples[s % examples.len()].clone()], 0).unwrap())
                .unwrap();
        }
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
            next_example_idx: steps,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(dir, &m, &meta).unwrap();
        (m, tr, meta, bm_sha, tok_sha)
    };

    let ema_gen1 = tmp.join("ema_gen1");
    let (_, _, _, bm_sha, tok_sha) = make_ckpt(&ema_gen1, Some(EmaConfig::new(0.9, 1).unwrap()), 1);
    // Distinct step-2 seeded EMA generation so top-level renames can never look identical to gen 1.
    let ema_gen1_step2 = tmp.join("ema_gen1_step2");
    let (m_ema2, tr_ema2, meta2, _, _) = make_ckpt(&ema_gen1_step2, Some(EmaConfig::new(0.9, 1).unwrap()), 2);
    let leg_gen2 = tmp.join("leg_gen2");
    let (m_leg2, tr_leg2, meta_leg2, _, _) = make_ckpt(&leg_gen2, None, 1);
    let ema_gen2_diff = tmp.join("ema_gen2_diff");
    let _ = make_ckpt(&ema_gen2_diff, Some(EmaConfig::new(0.95, 1).unwrap()), 1);
    // Valid completed gen-2 checkpoints (`completed_steps == total_steps == 4`): same EMA & EMA-off.
    let ema_gen2_completed_same = tmp.join("ema_gen2_completed_same");
    let _ = make_ckpt(&ema_gen2_completed_same, Some(EmaConfig::new(0.9, 1).unwrap()), 4);
    let leg_gen2_completed = tmp.join("leg_gen2_completed");
    let _ = make_ckpt(&leg_gen2_completed, None, 4);

    let replacement_weights = b"USER_REPLACEMENT_PEFT_WEIGHTS_PAYLOAD".to_vec();
    let replacement_cfg = b"{\"peft_type\":\"LORA\",\"r\":99}\n".to_vec();

    // 1a. Seeded `InPlace` publication (distinct step-2 generation): pre-commit hook performs a
    //     byte-identical inode swap of `<out>/ema/adapter_model.safetensors` (isolating identity
    //     pinning). Must refuse, preserve swapped inode/bytes, and leave all prior top-level bytes
    //     and file identities completely unchanged.
    {
        let d = tmp.join("inplace_swap_inode");
        copy_dir_tree(&ema_gen1, &d);
        let top_before = snapshot_top_level(&d);
        let live_w = d.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE);
        let orig_w_bytes = fs::read(&live_w).unwrap();
        let swapped_id = std::cell::Cell::new(None);
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d,
            &m_ema2,
            &tr_ema2,
            &meta2,
            |_| {
                fs::remove_file(&live_w).unwrap();
                fs::write(&live_w, &orig_w_bytes).unwrap();
                swapped_id.set(Some(path_file_id_nofollow(&live_w).unwrap()));
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed pre-commit"), "unexpected err: {err}");
        assert_eq!(path_file_id_nofollow(&live_w).unwrap(), swapped_id.get().unwrap());
        assert_eq!(fs::read(&live_w).unwrap(), orig_w_bytes);
        assert_eq!(snapshot_top_level(&d), top_before, "top-level checkpoint must be unchanged");
    }

    // 1b. Seeded `InPlace` publication (distinct step-2 generation): pre-commit hook flips 1 bit
    //     in-place inside the valid safetensors payload (same inode, isolating content check).
    {
        let d = tmp.join("inplace_rewrite_same_inode");
        copy_dir_tree(&ema_gen1, &d);
        let top_before = snapshot_top_level(&d);
        let live_w = d.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE);
        let expected_mutated = std::cell::RefCell::new(Vec::new());
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d,
            &m_ema2,
            &tr_ema2,
            &meta2,
            |_| {
                *expected_mutated.borrow_mut() = flip_last_payload_bit_in_place(&live_w);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed pre-commit"), "unexpected err: {err}");
        assert_eq!(fs::read(&live_w).unwrap(), *expected_mutated.borrow());
        assert_eq!(snapshot_top_level(&d), top_before);
    }

    // 2a. Managed retirement (EMA-off overwrite): pre-commit hook SWAPS live `<out>/ema/` children
    //     with an unrelated exact 2-file PEFT pair (new inodes). Must refuse, preserve replacement
    //     pair intact, and leave ALL prior top-level checkpoint bytes & identities unchanged!
    {
        let d = tmp.join("retire_swap_inode");
        copy_dir_tree(&ema_gen1, &d);
        let top_before = snapshot_top_level(&d);
        let live_w = d.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE);
        let live_c = d.join(EMA_EXPORT_DIR).join(CONFIG_FILE);
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d,
            &m_leg2,
            &tr_leg2,
            &meta_leg2,
            |_| {
                fs::remove_file(&live_w).unwrap();
                fs::write(&live_w, &replacement_weights).unwrap();
                fs::remove_file(&live_c).unwrap();
                fs::write(&live_c, &replacement_cfg).unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed pre-commit"), "unexpected err: {err}");
        assert_eq!(fs::read(&live_w).unwrap(), replacement_weights, "retirement must NOT delete swapped weights");
        assert_eq!(fs::read(&live_c).unwrap(), replacement_cfg, "retirement must NOT delete swapped config");
        assert_eq!(snapshot_top_level(&d), top_before, "top-level checkpoint must be unchanged");
    }

    // 2b. Managed retirement (EMA-off overwrite): pre-commit hook flips 1 bit IN-PLACE (same inode).
    {
        let d = tmp.join("retire_rewrite_same_inode");
        copy_dir_tree(&ema_gen1, &d);
        let top_before = snapshot_top_level(&d);
        let live_w = d.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE);
        let expected_mutated = std::cell::RefCell::new(Vec::new());
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d,
            &m_leg2,
            &tr_leg2,
            &meta_leg2,
            |_| {
                *expected_mutated.borrow_mut() = flip_last_payload_bit_in_place(&live_w);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed pre-commit"), "unexpected err: {err}");
        assert_eq!(fs::read(&live_w).unwrap(), *expected_mutated.borrow());
        assert_eq!(snapshot_top_level(&d), top_before);
    }

    // 2c. Managed retirement (EMA-off overwrite): pre-commit hook MOVES the entire pinned
    //     `<out>/ema/` directory away. Must refuse fail-closed (never treat pinned disappearance
    //     as a harmless no-op), leave ALL top-level files (including `ema_state.safetensors`)
    //     unchanged, and keep the moved PEFT pair intact!
    {
        let d = tmp.join("retire_move_dir_away");
        copy_dir_tree(&ema_gen1, &d);
        let top_before = snapshot_top_level(&d);
        let ema_dir = d.join(EMA_EXPORT_DIR);
        let orig_w = fs::read(ema_dir.join(WEIGHTS_FILE)).unwrap();
        let orig_c = fs::read(ema_dir.join(CONFIG_FILE)).unwrap();
        let moved_dir = tmp.join("retire_moved_ema_backup");
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d,
            &m_leg2,
            &tr_leg2,
            &meta_leg2,
            |_| {
                fs::rename(&ema_dir, &moved_dir).unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed pre-commit"), "unexpected err: {err}");
        assert!(!ema_dir.exists(), "moved ema/ dir must remain absent");
        assert_eq!(fs::read(moved_dir.join(WEIGHTS_FILE)).unwrap(), orig_w, "moved weights must stay intact");
        assert_eq!(fs::read(moved_dir.join(CONFIG_FILE)).unwrap(), orig_c, "moved config must stay intact");
        assert!(d.join(EMA_STATE_FILE).is_file(), "prior ema_state.safetensors must NOT be deleted");
        assert_eq!(snapshot_top_level(&d), top_before, "top-level checkpoint snapshot must be unchanged");
    }

    // 3. Explicit CLI EMA flags matching gen 1 (`0.9`, start `1`) while gen 2 switches EMA settings
    //    (`0.95`, start `1`), drops EMA (`None`), OR is a valid completed checkpoint (both same-EMA
    //    and EMA-off): pinned generation check runs FIRST and returns exact
    //    `<cmd>: --resume: invalid EMA state in <dir>` on BOTH `lora-train` and `dpo-train`!
    let peeked_gen1 = peek_trainer_state(&ema_gen1, false).unwrap();
    for cmd in ["lora-train", "dpo-train"] {
        for gen2_dir in [
            &ema_gen2_diff,
            &leg_gen2,
            &ema_gen2_completed_same,
            &leg_gen2_completed,
        ] {
            let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 921);
            let mut ex = ResumeExpectations::new(
                bm_sha.clone(),
                tok_sha.clone(),
                ds_sha.clone(),
                examples.len(),
            );
            ex.cli_cmd = Some(cmd);
            ex.ema_decay_bits = Some(0.9_f32.to_bits());
            ex.ema_start_step = Some(1);
            ex.expected_checkpoint_id = Some(peeked_gen1.checkpoint_id.clone());
            ex.expected_ema = Some(Some((0.9_f32.to_bits(), 1)));
            let err = LoraTrainer::from_checkpoint(gen2_dir, &mut m, &ex).err().unwrap();
            assert_eq!(
                err.to_string(),
                format!("invalid argument: {cmd}: {}", err_resume_invalid_ema(gen2_dir)),
                "explicit flags or completed gen 2 must not mask pinned generation drift on {cmd} ({})",
                gen2_dir.display()
            );
            assert!(m.adapter.is_none(), "model must remain untouched on pinned generation drift");
        }
    }

    // 4. Unpinned direct restore of a completed checkpoint still enforces `"already completed"`.
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 921);
        let ex = ResumeExpectations::new(bm_sha, tok_sha, ds_sha, examples.len());
        let err = LoraTrainer::from_checkpoint(&ema_gen2_completed_same, &mut m, &ex).err().unwrap();
        assert!(err.to_string().contains("already completed"), "unexpected err: {err}");
        assert!(m.adapter.is_none());
    }
}
