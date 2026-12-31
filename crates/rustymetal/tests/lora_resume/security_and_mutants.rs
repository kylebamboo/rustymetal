//! T5: 7 non-equivalent mutant proofs + comprehensive security, tamper, and fail-closed matrix
//! verifying every pinned error string and untouched `--out` on refusal.

use crate::{
    ModelKind, TmpPath, alloc_guard, base_lora_cfg, build_model, capture_result, make_examples, run_steps,
    write_disk_model,
};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::lora::checkpoint::{
    MAX_JSON_BYTES, ResumeExpectations, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
    save_trainer_checkpoint_with_precommit_hook,
};
use rustymetal::lora::{
    Batch, CONFIG_FILE, LoraAdapter, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{AdamW, LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Error};
use std::path::Path;
use std::process::Command;

#[test]
fn t5_seven_non_equivalent_mutants_diverge_from_contiguous() {
    let _g = alloc_guard();
    let dev = Device::Cpu;
    let examples = make_examples(5);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 6).unwrap();
    let loraplus = 8.0f32;
    let wd = 0.05f32;

    // Contiguous reference: 6 steps, batch=2, accum=2, dropout=0.2, seed=42
    let mut m_ref = build_model(ModelKind::DenseBf16, dev, 101);
    LoraAdapter::new(&m_ref, base_lora_cfg(42, 0.2)).unwrap().install_into(&mut m_ref).unwrap();
    let mut tr_ref = LoraTrainer::new(&m_ref, sched.max_lr, wd).unwrap().with_loraplus(&m_ref, loraplus).unwrap();
    let mut next_ref = 0usize;
    let stats_ref = run_steps(&mut m_ref, &mut tr_ref, sched, &examples, 2, 2, 0, 0, 6, &mut next_ref);
    let gold = capture_result(&m_ref, &tr_ref, stats_ref);

    // Save clean checkpoint at step 3
    let tmp = TmpPath::dir("lora-resume-mutants", "work");
    let ckpt = tmp.join("ckpt");
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    {
        let mut m = build_model(ModelKind::DenseBf16, dev, 101);
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        LoraAdapter::new(&m, base_lora_cfg(42, 0.2)).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, sched.max_lr, wd).unwrap().with_loraplus(&m, loraplus).unwrap();
        let mut next = 0usize;
        run_steps(&mut m, &mut tr, sched, &examples, 2, 2, 0, 0, 3, &mut next);
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm,
            tokenizer_sha256: tk,
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 2,
            accum: 2,
            next_example_idx: next,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(&ckpt, &m, &meta).unwrap();
    }

    let load_clean = || {
        let mut m = build_model(ModelKind::DenseBf16, dev, 101);
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let expect = ResumeExpectations::new(bm, tk, ds_sha.clone(), examples.len());
        let loaded = LoraTrainer::from_checkpoint(&ckpt, &mut m, &expect).unwrap();
        (m, loaded)
    };

    // Mutant (a): reset seed to 0 (simulating LoraConfig::from_json seed=0 trap -> dropout masks diverge)
    {
        let (mut m, mut l) = load_clean();
        m.adapter.as_mut().unwrap().set_seed(0);
        let mut next = l.next_example_idx;
        run_steps(&mut m, &mut l.trainer, l.schedule, &examples, 2, 2, 0, 3, 6, &mut next);
        assert_ne!(capture_result(&m, &l.trainer, vec![]).param_bits, gold.param_bits, "mutant (a) seed=0 must diverge");
    }

    // Mutant (b): reset AdamW t=0
    {
        let (mut m, l) = load_clean();
        let (ms, vs) = l.trainer.adamw().unwrap().moments();
        let opt = AdamW::from_state(
            0,
            ms.to_vec(),
            vs.to_vec(),
            sched.max_lr,
            l.trainer.adamw().unwrap().b1,
            l.trainer.adamw().unwrap().b2,
            l.trainer.adamw().unwrap().eps,
            l.trainer.adamw().unwrap().weight_decay,
            l.trainer.adamw().unwrap().lr_mults().map(|s| s.to_vec()),
            l.trainer.adamw().unwrap().wd_mults().map(|s| s.to_vec()),
        )
        .unwrap();
        let mut tr = l.trainer;
        *tr.adamw_mut().unwrap() = opt;
        let mut next = l.next_example_idx;
        run_steps(&mut m, &mut tr, l.schedule, &examples, 2, 2, 0, 3, 6, &mut next);
        assert_ne!(capture_result(&m, &tr, vec![]).param_bits, gold.param_bits, "mutant (b) t=0 must diverge");
    }

    // Mutant (c): lr_at(local) with per-slice total_steps=3
    {
        let (mut m, mut l) = load_clean();
        let local_sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 2, 3).unwrap();
        let mut next = l.next_example_idx;
        run_steps(&mut m, &mut l.trainer, local_sched, &examples, 2, 2, 0, 0, 3, &mut next);
        assert_ne!(capture_result(&m, &l.trainer, vec![]).param_bits, gold.param_bits, "mutant (c) local schedule must diverge");
    }

    // Mutant (d): reset cursor next=0
    {
        let (mut m, mut l) = load_clean();
        let mut next = 0usize;
        run_steps(&mut m, &mut l.trainer, l.schedule, &examples, 2, 2, 0, 3, 6, &mut next);
        assert_ne!(capture_result(&m, &l.trainer, vec![]).param_bits, gold.param_bits, "mutant (d) next=0 must diverge");
    }

    // Mutant (e): zero m/v moments
    {
        let (mut m, l) = load_clean();
        let (ms, vs) = l.trainer.adamw().unwrap().moments();
        let z = |a: &Array| Array::from_slice(&vec![0.0f32; a.size()], a.shape(), dev).unwrap();
        let opt = AdamW::from_state(
            l.trainer.adamw().unwrap().steps(),
            ms.iter().map(z).collect(),
            vs.iter().map(z).collect(),
            sched.max_lr,
            l.trainer.adamw().unwrap().b1,
            l.trainer.adamw().unwrap().b2,
            l.trainer.adamw().unwrap().eps,
            l.trainer.adamw().unwrap().weight_decay,
            l.trainer.adamw().unwrap().lr_mults().map(|s| s.to_vec()),
            l.trainer.adamw().unwrap().wd_mults().map(|s| s.to_vec()),
        )
        .unwrap();
        let mut tr = l.trainer;
        *tr.adamw_mut().unwrap() = opt;
        let mut next = l.next_example_idx;
        run_steps(&mut m, &mut tr, l.schedule, &examples, 2, 2, 0, 3, 6, &mut next);
        assert_ne!(capture_result(&m, &tr, vec![]).param_bits, gold.param_bits, "mutant (e) zero m/v must diverge");
    }

    // Mutant (f): drop lr_mults/wd_mults
    {
        let (mut m, mut l) = load_clean();
        l.trainer.adamw_mut().unwrap().clear_lr_mults();
        l.trainer.adamw_mut().unwrap().clear_wd_mults();
        let mut next = l.next_example_idx;
        run_steps(&mut m, &mut l.trainer, l.schedule, &examples, 2, 2, 0, 3, 6, &mut next);
        assert_ne!(capture_result(&m, &l.trainer, vec![]).param_bits, gold.param_bits, "mutant (f) drop mults must diverge");
    }

    // Mutant (g): reorder accum micro-batches
    {
        let (mut m, mut l) = load_clean();
        let mut next = l.next_example_idx;
        for s in 3..6 {
            let mut mbs = Vec::new();
            for _ in 0..2 {
                let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..2).map(|i| examples[(next + i) % examples.len()].clone()).collect();
                next += 2;
                mbs.push(Batch::new(seqs, 0).unwrap());
            }
            mbs.reverse();
            l.trainer.set_lr(l.schedule.lr_at(s));
            l.trainer.step_accum(&mut m, &mbs).unwrap();
        }
        assert_ne!(capture_result(&m, &l.trainer, vec![]).param_bits, gold.param_bits, "mutant (g) reorder accum must diverge");
    }
}

fn copy_dir_files(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE] {
        std::fs::copy(src.join(f), dst.join(f)).unwrap();
    }
}

fn assert_err_contains(res: Result<impl std::any::Any, Error>, want: &str) {
    let err = match res {
        Ok(_) => panic!("expected error containing {want:?}, got Ok"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains(want), "expected error containing {want:?}, got: {err}");
}

#[test]
fn t5_security_tamper_and_fail_closed_matrix() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-sec", "matrix");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 77);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&model_dir).unwrap();

    let examples = make_examples(3);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();

    let good_dir = tmp.join("good");
    let mut m_save = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    LoraAdapter::new(&m_save, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m_save).unwrap();
    let mut tr_save = LoraTrainer::new(&m_save, sched.max_lr, 0.01).unwrap().with_loraplus(&m_save, 4.0).unwrap();
    let mut next = 0usize;
    run_steps(&mut m_save, &mut tr_save, sched, &examples, 1, 2, 0, 0, 2, &mut next);
    let meta = TrainerCheckpointMeta {
        base_model_sha256: bm_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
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
        train_plan: None,
    };
    tr_save.save_checkpoint(&good_dir, &m_save, &meta).unwrap();

    let fresh_expect = || ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
    let fresh_model = || LlamaModel::load(&model_dir, Device::Cpu).unwrap();

    // 1. Symlink directory refused on load & save
    let sym_dir = tmp.join("sym_dir");
    std::os::unix::fs::symlink(&good_dir, &sym_dir).unwrap();
    assert_err_contains(
        LoraTrainer::from_checkpoint(&sym_dir, &mut fresh_model(), &fresh_expect()),
        "lora checkpoint: REFUSED: unsafe directory or symlink at",
    );
    assert_err_contains(
        tr_save.save_checkpoint(&sym_dir, &m_save, &meta),
        "lora checkpoint: REFUSED: unsafe directory or symlink at",
    );

    // 2. Symlink file inside checkpoint dir refused
    for f in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE] {
        let d = tmp.join(format!("sym_file_{f}"));
        copy_dir_files(&good_dir, &d);
        std::fs::remove_file(d.join(f)).unwrap();
        std::os::unix::fs::symlink(good_dir.join(f), d.join(f)).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            "lora checkpoint: REFUSED: unsafe file or symlink at",
        );
    }

    // 3. FIFO refused immediately without blocking
    {
        let d = tmp.join("fifo_dir");
        copy_dir_files(&good_dir, &d);
        std::fs::remove_file(d.join(TRAINER_STATE_FILE)).unwrap();
        let st = Command::new("mkfifo").arg(d.join(TRAINER_STATE_FILE)).status().unwrap();
        assert!(st.success(), "mkfifo failed");
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            "lora checkpoint: REFUSED: unsafe file or symlink at",
        );
    }

    // 4. > 16 MiB trainer_state.json refused
    {
        let d = tmp.join("oversize_json");
        copy_dir_files(&good_dir, &d);
        std::fs::write(d.join(TRAINER_STATE_FILE), vec![b' '; MAX_JSON_BYTES + 1]).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            "exceeds maximum 16777216 bytes",
        );
    }

    // 5. Missing / unknown JSON field refused with exact format
    {
        let d = tmp.join("unknown_field");
        copy_dir_files(&good_dir, &d);
        let text = std::fs::read_to_string(d.join(TRAINER_STATE_FILE)).unwrap();
        let patched = text.replacen("{\n", "{\n  \"rogue\": 1,\n", 1);
        std::fs::write(d.join(TRAINER_STATE_FILE), patched).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            "trainer_state.json: unknown field 'rogue'",
        );

        let d2 = tmp.join("missing_field");
        copy_dir_files(&good_dir, &d2);
        let patched2: String = text.lines().filter(|l| !l.contains("\"seed\":")).collect::<Vec<_>>().join("\n");
        std::fs::write(d2.join(TRAINER_STATE_FILE), patched2).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d2, &mut fresh_model(), &fresh_expect()),
            "trainer_state.json: missing field 'seed'",
        );
    }

    // 6. Missing sidecar refused with pinned Io string
    for f in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE] {
        let d = tmp.join(format!("missing_{f}"));
        copy_dir_files(&good_dir, &d);
        std::fs::remove_file(d.join(f)).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            &format!("--resume: missing {f} in {} (use --init-adapter {} for fresh AdamW)", d.display(), d.display()),
        );
    }

    // 7. 1-byte flip in each sibling file -> torn checkpoint sha256 mismatch
    for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE] {
        let d = tmp.join(format!("flip_{f}"));
        copy_dir_files(&good_dir, &d);
        let mut bytes = std::fs::read(d.join(f)).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(d.join(f), bytes).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            &format!("lora checkpoint: torn at '{}': '{f}' sha256 mismatch", d.display()),
        );
    }

    // 8. Already completed (4/4) & corrupt step_done > total_steps (5 > 4)
    {
        let d_done = tmp.join("done_dir");
        let text = std::fs::read_to_string(good_dir.join(TRAINER_STATE_FILE)).unwrap();
        copy_dir_files(&good_dir, &d_done);
        std::fs::write(d_done.join(TRAINER_STATE_FILE), text.replace("\"completed_steps\": 2", "\"completed_steps\": 4")).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d_done, &mut fresh_model(), &fresh_expect()),
            &format!("--resume: {} already completed 4/4 steps (use --init-adapter {})", d_done.display(), d_done.display()),
        );

        let d_corrupt = tmp.join("corrupt_steps");
        copy_dir_files(&good_dir, &d_corrupt);
        std::fs::write(d_corrupt.join(TRAINER_STATE_FILE), text.replace("\"completed_steps\": 2", "\"completed_steps\": 5")).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d_corrupt, &mut fresh_model(), &fresh_expect()),
            &format!("--resume: corrupt trainer_state.json in {}: step_done (5) > total_steps (4)", d_corrupt.display()),
        );
    }

    // 9. 1-bit base model edit refused on --resume & allowed on --init-adapter
    {
        let edited_model = tmp.join("model_edited");
        std::fs::create_dir_all(&edited_model).unwrap();
        for f in ["config.json", "tokenizer.json", "model.safetensors"] {
            std::fs::copy(model_dir.join(f), edited_model.join(f)).unwrap();
        }
        let mut st_bytes = std::fs::read(edited_model.join("model.safetensors")).unwrap();
        let idx = st_bytes.len() - 1;
        st_bytes[idx] ^= 0x01;
        std::fs::write(edited_model.join("model.safetensors"), st_bytes).unwrap();
        let (bm2, tk2) = model_and_tokenizer_sha256(&edited_model).unwrap();
        assert_ne!(bm_sha, bm2);
        let mut m2 = LlamaModel::load(&edited_model, Device::Cpu).unwrap();
        let expect2 = ResumeExpectations::new(bm2, tk2, ds_sha.clone(), examples.len());
        assert_err_contains(
            LoraTrainer::from_checkpoint(&good_dir, &mut m2, &expect2),
            "lora resume: base model mismatch (",
        );
        // --init-adapter path (LoraAdapter::load_into) succeeds on the edited base!
        LoraAdapter::load_into(&good_dir, &mut m2).unwrap();
    }

    // 10. Dataset, schedule, lr_mults, seed drift
    {
        let mut ex = fresh_expect();
        ex.dataset_sha256 = "0".repeat(64);
        assert_err_contains(
            LoraTrainer::from_checkpoint(&good_dir, &mut fresh_model(), &ex),
            "lora resume: dataset_sha256 mismatch (ckpt ",
        );

        let mut ex = fresh_expect();
        ex.lr_schedule_kind = Some(LrScheduleKind::Linear);
        assert_err_contains(
            LoraTrainer::from_checkpoint(&good_dir, &mut fresh_model(), &ex),
            "lora resume: lr_schedule.kind mismatch (ckpt cosine, cur linear)",
        );

        let mut ex = fresh_expect();
        ex.seed = Some(99);
        assert_err_contains(
            LoraTrainer::from_checkpoint(&good_dir, &mut fresh_model(), &ex),
            "lora resume: seed mismatch (ckpt 42, cur 99)",
        );

        // Tamper lr_mults_bits in trainer_state.json -> param/lr_mults mismatch
        let d_lm = tmp.join("drift_lrmults");
        copy_dir_files(&good_dir, &d_lm);
        let text = std::fs::read_to_string(d_lm.join(TRAINER_STATE_FILE)).unwrap();
        let patched = text.replacen("1065353216", "1073741824", 1); // 1.0 -> 2.0 in lr_mults_bits
        std::fs::write(d_lm.join(TRAINER_STATE_FILE), patched).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d_lm, &mut fresh_model(), &fresh_expect()),
            "lora resume: lr_mults mismatch at 0 (",
        );
    }

    // 11. NaN and -1.0 in v.* inside optimizer_state.safetensors (with updated sha256) refused
    for (tag, bad_bits, needle) in [
        ("nan", f32::NAN.to_bits(), "invalid NaN at"),
        ("neg", (-1.0f32).to_bits(), "invalid -1 at"),
    ] {
        let d = tmp.join(format!("bad_v_{tag}"));
        copy_dir_files(&good_dir, &d);
        let opt_path = d.join(OPTIMIZER_STATE_FILE);
        let mut bytes = std::fs::read(&opt_path).unwrap();
        // Last 4 bytes of optimizer_state.safetensors belong to the last v.* tensor!
        let n = bytes.len();
        bytes[n - 4..n].copy_from_slice(&bad_bits.to_le_bytes());
        std::fs::write(&opt_path, &bytes).unwrap();
        let new_sha = rustymetal::sha256::sha256_hex(&bytes);
        let ts = std::fs::read_to_string(d.join(TRAINER_STATE_FILE)).unwrap();
        let old_sha = rustymetal::sha256::sha256_hex(&std::fs::read(good_dir.join(OPTIMIZER_STATE_FILE)).unwrap());
        std::fs::write(d.join(TRAINER_STATE_FILE), ts.replace(&old_sha, &new_sha)).unwrap();
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            "optimizer_state.safetensors: 'v.",
        );
        assert_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut fresh_model(), &fresh_expect()),
            needle,
        );
    }

    // 12. Pending accum refused on save
    {
        let mut tr_pend = LoraTrainer::new(&m_save, sched.max_lr, 0.0).unwrap();
        let b = Batch::new(vec![examples[0].clone()], 0).unwrap();
        tr_pend.accumulate(&m_save, &b).unwrap();
        assert_err_contains(
            tr_pend.save_checkpoint(tmp.join("pending_out"), &m_save, &meta),
            "1 accumulated micro-batches are pending: apply or discard them first",
        );
    }

    // 13. Pre-commit staged file swap refused; existing checkpoint untouched
    {
        let d_swap = tmp.join("swap_dir");
        copy_dir_files(&good_dir, &d_swap);
        let before_state = std::fs::read(d_swap.join(TRAINER_STATE_FILE)).unwrap();
        let before_opt = std::fs::read(d_swap.join(OPTIMIZER_STATE_FILE)).unwrap();
        let res = save_trainer_checkpoint_with_precommit_hook(&d_swap, &m_save, &tr_save, &meta, |partials| {
            let victim = partials[2];
            std::fs::remove_file(victim).unwrap();
            std::fs::write(victim, b"planted").unwrap();
            Ok(())
        });
        assert_err_contains(res, "lora checkpoint: staged '");
        assert_eq!(std::fs::read(d_swap.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(std::fs::read(d_swap.join(OPTIMIZER_STATE_FILE)).unwrap(), before_opt);
    }
}
