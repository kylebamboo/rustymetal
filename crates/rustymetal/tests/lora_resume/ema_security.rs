#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! T11b: EMA checkpoint binding, byte-identical legacy EMA-off round-trip, tamper/security refusal
//! matrix, pre-commit rollback & stale EMA retirement, and atomic failed-step rollback across
//! `LoraTrainer` and `DpoTrainer` (CPU + GPU).

use crate::{ModelKind, TmpPath, alloc_guard, build_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, compute_ref_nlls};
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SavedTrainPlan, TrainerCheckpointMeta, TrainerState, dataset_sha256,
    in_memory_model_sha256, peek_trainer_state, save_trainer_checkpoint_with_precommit_hook,
    unlink_stale_sidecars,
};
use rustymetal::lora::{
    Batch, CONFIG_FILE, EMA_EXPORT_DIR, EMA_STATE_FILE, EmaConfig, LoraAdapter, LoraConfig,
    LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, UpdateFaultForTest, WEIGHTS_FILE,
    err_resume_invalid_ema,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::fs;
use std::path::Path;

fn sample_examples() -> Vec<(Vec<u32>, Vec<bool>)> {
    vec![
        (vec![1, 2, 3, 4, 5], vec![false, false, true, true, true]),
        (vec![6, 7, 8, 9, 10], vec![false, true, true, true, true]),
    ]
}

fn copy_dir_files(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for ent in fs::read_dir(src).unwrap() {
        let ent = ent.unwrap();
        let p = ent.path();
        if p.is_file() {
            fs::copy(&p, dst.join(ent.file_name())).unwrap();
        }
    }
}

#[test]
fn ema_checkpoint_binding_and_legacy_bytes() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("t11_ema_binding", "root");
    let examples = sample_examples();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 4).unwrap();

    // 1. EMA-off legacy v1 `save -> load -> save`: byte-identical across ALL 4 files (0 extra bytes).
    let leg1 = tmp.join("leg1");
    let leg2 = tmp.join("leg2");
    let (bm_sha, tok_sha) = {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 7, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        let b = Batch::new(vec![examples[0].clone()], 0).unwrap();
        tr.step_batch(&mut m, &b).unwrap();
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm.clone(),
            tokenizer_sha256: tk.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 1,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(&leg1, &m, &meta).unwrap();
        (bm, tk)
    };
    let leg1_json = fs::read_to_string(leg1.join(TRAINER_STATE_FILE)).unwrap();
    assert!(!leg1_json.contains("\"ema\""));
    assert!(!leg1.join(EMA_STATE_FILE).exists());
    assert!(!leg1.join(EMA_EXPORT_DIR).exists());
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let loaded = LoraTrainer::from_checkpoint(&leg1, &mut m, &expect).unwrap();
        assert!(loaded.trainer.ema().is_none());
        let meta2 = TrainerCheckpointMeta {
            base_model_sha256: bm_sha.clone(),
            tokenizer_sha256: tok_sha.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 1,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        loaded.trainer.save_checkpoint(&leg2, &m, &meta2).unwrap();
    }
    for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE] {
        assert_eq!(
            fs::read(leg1.join(f)).unwrap(),
            fs::read(leg2.join(f)).unwrap(),
            "EMA-off legacy file {f} must be byte-identical across save -> load -> save"
        );
    }

    // 2. EMA-on reproducible `save -> load -> save` + `"ema"` sorts before `"epoch"`.
    let ema1 = tmp.join("ema1");
    let ema2 = tmp.join("ema2");
    let ema_cfg = EmaConfig::new(0.9, 1).unwrap();
    let meta_step1 = TrainerCheckpointMeta {
        base_model_sha256: bm_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        dataset_sha256: ds_sha.clone(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: 1,
        dataset_len: examples.len(),
        schedule: sched,
        train_plan: Some(SavedTrainPlan::Interval { checkpoint_every: 0 }),
    };
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 7, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap().with_ema(&m, ema_cfg).unwrap();
        let b = Batch::new(vec![examples[0].clone()], 0).unwrap();
        tr.step_batch(&mut m, &b).unwrap();
        tr.save_checkpoint(&ema1, &m, &meta_step1).unwrap();
    }
    let ema1_json = fs::read_to_string(ema1.join(TRAINER_STATE_FILE)).unwrap();
    let idx_ema = ema1_json.find("\"ema\"").expect("missing ema key");
    let idx_epoch = ema1_json.find("\"epoch\"").expect("missing epoch key");
    assert!(idx_ema < idx_epoch, "\"ema\" must sort before \"epoch\" in trainer_state.json");
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        let loaded = LoraTrainer::from_checkpoint(&ema1, &mut m, &expect).unwrap();
        assert_eq!(loaded.trainer.ema().unwrap().updates(), 1);
        loaded.trainer.save_checkpoint(&ema2, &m, &meta_step1).unwrap();
    }
    for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, EMA_STATE_FILE, TRAINER_STATE_FILE] {
        assert_eq!(
            fs::read(ema1.join(f)).unwrap(),
            fs::read(ema2.join(f)).unwrap(),
            "EMA-on file {f} must be byte-identical across save -> load -> save"
        );
    }
    for f in [WEIGHTS_FILE, CONFIG_FILE] {
        assert_eq!(
            fs::read(ema1.join(EMA_EXPORT_DIR).join(f)).unwrap(),
            fs::read(ema2.join(EMA_EXPORT_DIR).join(f)).unwrap(),
            "EMA PEFT export {f} must be byte-identical across save -> load -> save"
        );
    }

    // 3. Full tamper & security refusal matrix: every mutation MUST refuse and leave model untouched!
    let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
    let assert_refused = |dir: &Path, case: &str| {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let res = LoraTrainer::from_checkpoint(dir, &mut m, &expect);
        assert!(res.is_err(), "{case}: expected refusal, got Ok");
        assert!(m.adapter.is_none(), "{case}: model must remain untouched on refusal");
    };

    // 3a. Missing sidecar
    let d_miss = tmp.join("m_missing");
    copy_dir_files(&ema1, &d_miss);
    fs::remove_file(d_miss.join(EMA_STATE_FILE)).unwrap();
    assert_refused(&d_miss, "missing ema_state.safetensors");

    // 3b. Symlink and FIFO sidecars (Unix: O_NOFOLLOW | O_NONBLOCK refusal without hanging)
    #[cfg(unix)]
    {
        let d_sym = tmp.join("m_symlink");
        copy_dir_files(&ema1, &d_sym);
        let ext = tmp.join("outside_ema.safetensors");
        fs::rename(d_sym.join(EMA_STATE_FILE), &ext).unwrap();
        std::os::unix::fs::symlink(&ext, d_sym.join(EMA_STATE_FILE)).unwrap();
        assert_refused(&d_sym, "symlink ema_state.safetensors");

        let d_fifo = tmp.join("m_fifo");
        copy_dir_files(&ema1, &d_fifo);
        fs::remove_file(d_fifo.join(EMA_STATE_FILE)).unwrap();
        let st_fifo = std::process::Command::new("mkfifo")
            .arg(d_fifo.join(EMA_STATE_FILE))
            .status()
            .unwrap();
        assert!(st_fifo.success(), "mkfifo failed");
        assert_refused(&d_fifo, "FIFO ema_state.safetensors");
    }

    // 3c. Truncated & trailing-byte sidecar
    let d_trunc = tmp.join("m_trunc");
    copy_dir_files(&ema1, &d_trunc);
    let orig_ema_bytes = fs::read(d_trunc.join(EMA_STATE_FILE)).unwrap();
    fs::write(d_trunc.join(EMA_STATE_FILE), &orig_ema_bytes[..orig_ema_bytes.len() - 4]).unwrap();
    assert_refused(&d_trunc, "truncated ema_state.safetensors");

    let d_extra = tmp.join("m_extra");
    copy_dir_files(&ema1, &d_extra);
    let mut with_extra = orig_ema_bytes.clone();
    with_extra.extend_from_slice(&[0u8; 4]);
    fs::write(d_extra.join(EMA_STATE_FILE), &with_extra).unwrap();
    assert_refused(&d_extra, "trailing bytes in ema_state.safetensors");

    // 3d. Signed-zero payload bit flip (`+0.0` -> `-0.0`, still finite, must trip ema_payload_sha256!)
    let d_sign = tmp.join("m_sign_flip");
    copy_dir_files(&ema1, &d_sign);
    let mut flipped = orig_ema_bytes.clone();
    let last_idx = flipped.len() - 1;
    flipped[last_idx] ^= 0x80; // flip sign bit of last F32 element
    fs::write(d_sign.join(EMA_STATE_FILE), &flipped).unwrap();
    assert_refused(&d_sign, "payload bit flip in ema_state.safetensors");

    // 3e. Non-finite payload (NaN) & wrong dtype (F16) & wrong metadata
    let parsed_ema_state = TrainerState::from_json(&json::parse(&ema1_json).unwrap()).unwrap();
    let ckpt_id = parsed_ema_state.checkpoint_id.clone();
    let p_count = parsed_ema_state.params.len().to_string();
    let good_meta = [
        ("format", "rustymetal.lora-ema"),
        ("version", "1"),
        ("checkpoint_id", ckpt_id.as_str()),
        ("completed_steps", "1"),
        ("ema_updates", "1"),
        ("param_count", p_count.as_str()),
    ];
    let st_orig = safetensors::SafeTensors::open(ema1.join(EMA_STATE_FILE), Device::Cpu).unwrap();
    let orig_tensors: Vec<(String, Array)> = parsed_ema_state
        .params
        .iter()
        .map(|p| {
            let k = format!("e.{}", p.name);
            (k.clone(), st_orig.get(&k).unwrap())
        })
        .collect();

    // Wrong dtype (F16 on first tensor)
    let d_f16 = tmp.join("m_f16");
    copy_dir_files(&ema1, &d_f16);
    let mut t_f16 = orig_tensors.clone();
    t_f16[0].1 = t_f16[0].1.try_astype(Dtype::F16).unwrap();
    let refs_f16: Vec<(&str, &Array)> = t_f16.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(d_f16.join(EMA_STATE_FILE), &refs_f16, &good_meta).unwrap();
    assert_refused(&d_f16, "F16 dtype in ema_state.safetensors");

    // Non-finite NaN element
    let d_nan = tmp.join("m_nan");
    copy_dir_files(&ema1, &d_nan);
    let mut t_nan = orig_tensors.clone();
    let mut v0 = t_nan[0].1.to_vec().unwrap();
    v0[0] = f32::NAN;
    t_nan[0].1 = Array::from_slice(&v0, t_nan[0].1.shape(), Device::Cpu).unwrap();
    let refs_nan: Vec<(&str, &Array)> = t_nan.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(d_nan.join(EMA_STATE_FILE), &refs_nan, &good_meta).unwrap();
    assert_refused(&d_nan, "NaN payload in ema_state.safetensors");

    // Wrong tensor order (swap first two)
    let d_order = tmp.join("m_order");
    copy_dir_files(&ema1, &d_order);
    let mut t_ord = orig_tensors.clone();
    t_ord.swap(0, 1);
    let refs_ord: Vec<(&str, &Array)> = t_ord.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(d_order.join(EMA_STATE_FILE), &refs_ord, &good_meta).unwrap();
    assert_refused(&d_order, "reordered tensors in ema_state.safetensors");

    // Extra __metadata__ key & wrong ema_updates
    for (name, bad_meta) in [
        (
            "extra_meta",
            vec![
                ("format", "rustymetal.lora-ema"),
                ("version", "1"),
                ("checkpoint_id", ckpt_id.as_str()),
                ("completed_steps", "1"),
                ("ema_updates", "1"),
                ("param_count", p_count.as_str()),
                ("extra", "1"),
            ],
        ),
        (
            "wrong_updates_meta",
            vec![
                ("format", "rustymetal.lora-ema"),
                ("version", "1"),
                ("checkpoint_id", ckpt_id.as_str()),
                ("completed_steps", "1"),
                ("ema_updates", "2"),
                ("param_count", p_count.as_str()),
            ],
        ),
    ] {
        let dm = tmp.join(format!("m_{name}"));
        copy_dir_files(&ema1, &dm);
        let refs_orig: Vec<(&str, &Array)> = orig_tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
        safetensors::save(dm.join(EMA_STATE_FILE), &refs_orig, &bad_meta).unwrap();
        assert_refused(&dm, name);
    }

    // 3f. JSON `"ema"` drop, inject into legacy, and mutate field -> checkpoint_id mismatch!
    let d_drop = tmp.join("m_json_drop");
    copy_dir_files(&ema1, &d_drop);
    let dropped: String = ema1_json.lines().filter(|l| !l.contains("\"ema\":")).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(d_drop.join(TRAINER_STATE_FILE), &dropped).unwrap();
    assert_refused(&d_drop, "dropped ema field in trainer_state.json");

    let d_inj = tmp.join("m_json_inject");
    copy_dir_files(&leg1, &d_inj);
    let injected = leg1_json.replace(
        "  \"epoch\":",
        &format!(
            "  \"ema\": {{\"decay_bits\":{},\"ema_payload_sha256\":\"{}\",\"start_step\":1,\"updates\":1}},\n  \"epoch\":",
            0.9_f32.to_bits(),
            "0".repeat(64)
        ),
    );
    fs::write(d_inj.join(TRAINER_STATE_FILE), &injected).unwrap();
    assert_refused(&d_inj, "injected ema field into legacy trainer_state.json");

    // 4. Pre-commit hook failure preserves previous checkpoint + `<dir>/ema/` with zero leaked partials.
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let loaded = LoraTrainer::from_checkpoint(&ema1, &mut m, &expect).unwrap();
        let before_state = fs::read(ema1.join(TRAINER_STATE_FILE)).unwrap();
        let before_ema_peft = fs::read(ema1.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap();
        let err = save_trainer_checkpoint_with_precommit_hook(
            &ema1,
            &m,
            &loaded.trainer,
            &meta_step1,
            |_| Err(Error::Io("injected pre-commit failure".into())),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected pre-commit failure"));
        assert_eq!(fs::read(ema1.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(fs::read(ema1.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), before_ema_peft);
        // No leaked .partial or .rmx-ema-stage-* entries.
        for ent in fs::read_dir(&ema1).unwrap() {
            let name = ent.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.starts_with(".rmx-"), "leaked staged artifact: {name}");
        }
    }

    // 5. Stale EMA retirement: managed exact PEFT pair retired by unlink_stale_sidecars, while a
    //    user-owned `<dir>/ema/` with an extra file is preserved!
    let d_retire = tmp.join("retire_managed");
    copy_dir_files(&ema1, &d_retire);
    copy_dir_files(&ema1.join(EMA_EXPORT_DIR), &d_retire.join(EMA_EXPORT_DIR));
    unlink_stale_sidecars(&d_retire).unwrap();
    assert!(!d_retire.join(EMA_STATE_FILE).exists());
    assert!(!d_retire.join(EMA_EXPORT_DIR).exists(), "managed exact EMA PEFT pair must be retired");

    let d_preserve = tmp.join("preserve_user_ema");
    copy_dir_files(&ema1, &d_preserve);
    copy_dir_files(&ema1.join(EMA_EXPORT_DIR), &d_preserve.join(EMA_EXPORT_DIR));
    fs::write(d_preserve.join(EMA_EXPORT_DIR).join("user_notes.txt"), b"keep me").unwrap();
    unlink_stale_sidecars(&d_preserve).unwrap();
    assert!(!d_preserve.join(EMA_STATE_FILE).exists());
    assert!(
        d_preserve.join(EMA_EXPORT_DIR).join("user_notes.txt").is_file(),
        "user-owned <dir>/ema/ with unrelated files must be preserved"
    );

    // 6. Unowned exact 2-file `<out>/ema/` pair (NO extra marker file):
    //    (a) two consecutive pre-start saves preserve bytes verbatim;
    //    (b) first seeded save refuses before overwriting `<out>/ema/` or live checkpoint files;
    //    (c) seeded overwrite when `<out>/ema/` was replaced by an unrelated exact pair also refuses.
    let d_unowned = tmp.join("unowned_exact_pair");
    fs::create_dir_all(d_unowned.join(EMA_EXPORT_DIR)).unwrap();
    let user_w = b"user-owned-weights-payload".to_vec();
    let user_c = b"{\"user_owned\":true}\n".to_vec();
    fs::write(d_unowned.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE), &user_w).unwrap();
    fs::write(d_unowned.join(EMA_EXPORT_DIR).join(CONFIG_FILE), &user_c).unwrap();
    {
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0)
            .unwrap()
            .with_ema(&m, EmaConfig::new(0.9, 3).unwrap())
            .unwrap();
        let (bm, tk) = in_memory_model_sha256(&m).unwrap();
        let meta0 = TrainerCheckpointMeta {
            base_model_sha256: bm.clone(),
            tokenizer_sha256: tk.clone(),
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 0,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(&d_unowned, &m, &meta0).unwrap();
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), user_w);
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(CONFIG_FILE)).unwrap(), user_c);
        // Second pre-start save (step 1 < start_step 5, updates == 0): must STILL preserve user pair!
        tr.step_batch(&mut m, &Batch::new(vec![examples[0].clone()], 0).unwrap()).unwrap();
        let meta1 = TrainerCheckpointMeta { next_example_idx: 1, ..meta0 };
        tr.save_checkpoint(&d_unowned, &m, &meta1).unwrap();
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), user_w);
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(CONFIG_FILE)).unwrap(), user_c);

        // First seeded save onto `<d_unowned>` must refuse WITHOUT mutating prior live files or `<out>/ema/`.
        let before_state = fs::read(d_unowned.join(TRAINER_STATE_FILE)).unwrap();
        let before_live_w = fs::read(d_unowned.join(WEIGHTS_FILE)).unwrap();
        let mut m_seed = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let loaded_s = LoraTrainer::from_checkpoint(&ema1, &mut m_seed, &expect).unwrap();
        let err = loaded_s.trainer.save_checkpoint(&d_unowned, &m_seed, &meta_step1).unwrap_err();
        assert!(err.to_string().contains("unowned"), "unexpected error: {err}");
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), user_w);
        assert_eq!(fs::read(d_unowned.join(EMA_EXPORT_DIR).join(CONFIG_FILE)).unwrap(), user_c);
        assert_eq!(fs::read(d_unowned.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(fs::read(d_unowned.join(WEIGHTS_FILE)).unwrap(), before_live_w);

        // Prior seeded checkpoint whose `<dir>/ema/` was replaced by an unrelated exact pair: also refused!
        let d_swapped_ema = tmp.join("seeded_swapped_unowned_ema");
        copy_dir_files(&ema1, &d_swapped_ema);
        fs::create_dir_all(d_swapped_ema.join(EMA_EXPORT_DIR)).unwrap();
        fs::write(d_swapped_ema.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE), &user_w).unwrap();
        fs::write(d_swapped_ema.join(EMA_EXPORT_DIR).join(CONFIG_FILE), &user_c).unwrap();
        let sw_state = fs::read(d_swapped_ema.join(TRAINER_STATE_FILE)).unwrap();
        let err = loaded_s.trainer.save_checkpoint(&d_swapped_ema, &m_seed, &meta_step1).unwrap_err();
        assert!(err.to_string().contains("unowned"), "unexpected swapped-pair error: {err}");
        assert_eq!(fs::read(d_swapped_ema.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), user_w);
        assert_eq!(fs::read(d_swapped_ema.join(TRAINER_STATE_FILE)).unwrap(), sw_state);
    }

    // 7. Pre-commit hook child tampering (`NewDir` & `InPlace`) + unsafe stale retirement target:
    //    prior live checkpoint bytes MUST remain untouched on every refusal!
    {
        // 7a. `NewDir` pre-commit hook deletes staged `adapter_config.json` inside `.rmx-ema-stage-*`.
        let d_new = tmp.join("hook_newdir_tamper");
        copy_dir_files(&leg1, &d_new);
        let before_state = fs::read(d_new.join(TRAINER_STATE_FILE)).unwrap();
        let before_w = fs::read(d_new.join(WEIGHTS_FILE)).unwrap();
        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let loaded = LoraTrainer::from_checkpoint(&ema1, &mut m, &expect).unwrap();
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d_new,
            &m,
            &loaded.trainer,
            &meta_step1,
            |paths| {
                let staged_cfg = paths
                    .iter()
                    .find(|p| p.file_name().and_then(|s| s.to_str()) == Some(CONFIG_FILE))
                    .expect("NewDir staged adapter_config.json path");
                fs::remove_file(staged_cfg).unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("EMA export"), "unexpected NewDir tamper err: {err}");
        assert_eq!(fs::read(d_new.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(fs::read(d_new.join(WEIGHTS_FILE)).unwrap(), before_w);
        assert!(!d_new.join(EMA_EXPORT_DIR).exists());

        // 7b. `InPlace` pre-commit hook replaces staged partial inside `<dir>/ema/` with new inode.
        let d_inp = tmp.join("hook_inplace_tamper");
        copy_dir_files(&ema1, &d_inp);
        copy_dir_files(&ema1.join(EMA_EXPORT_DIR), &d_inp.join(EMA_EXPORT_DIR));
        let before_state = fs::read(d_inp.join(TRAINER_STATE_FILE)).unwrap();
        let before_w = fs::read(d_inp.join(WEIGHTS_FILE)).unwrap();
        let before_ema_w = fs::read(d_inp.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap();
        let err = save_trainer_checkpoint_with_precommit_hook(
            &d_inp,
            &m,
            &loaded.trainer,
            &meta_step1,
            |paths| {
                let ema_partial = paths
                    .iter()
                    .find(|p| p.parent().is_some_and(|par| par.ends_with(EMA_EXPORT_DIR)))
                    .expect("InPlace staged EMA partial path");
                fs::remove_file(ema_partial).unwrap();
                fs::write(ema_partial, b"hijacked").unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("replaced pre-commit"), "unexpected InPlace tamper err: {err}");
        assert_eq!(fs::read(d_inp.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(fs::read(d_inp.join(WEIGHTS_FILE)).unwrap(), before_w);
        assert_eq!(fs::read(d_inp.join(EMA_EXPORT_DIR).join(WEIGHTS_FILE)).unwrap(), before_ema_w);

        // 7c. Unsafe stale retirement target: directory at `<out>/ema_state.safetensors` with EMA off.
        let d_stale = tmp.join("unsafe_stale_sidecar_dir");
        copy_dir_files(&ema1, &d_stale);
        copy_dir_files(&ema1.join(EMA_EXPORT_DIR), &d_stale.join(EMA_EXPORT_DIR));
        fs::remove_file(d_stale.join(EMA_STATE_FILE)).unwrap();
        fs::create_dir(d_stale.join(EMA_STATE_FILE)).unwrap();
        let before_state = fs::read(d_stale.join(TRAINER_STATE_FILE)).unwrap();
        let before_w = fs::read(d_stale.join(WEIGHTS_FILE)).unwrap();
        let mut m_leg = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let loaded_leg = LoraTrainer::from_checkpoint(&leg1, &mut m_leg, &expect).unwrap();
        let err = loaded_leg.trainer.save_checkpoint(&d_stale, &m_leg, &meta_step1).unwrap_err();
        assert!(err.to_string().contains("REFUSED: unsafe file"), "unexpected stale target err: {err}");
        assert_eq!(fs::read(d_stale.join(TRAINER_STATE_FILE)).unwrap(), before_state);
        assert_eq!(fs::read(d_stale.join(WEIGHTS_FILE)).unwrap(), before_w);
        assert!(d_stale.join(OPTIMIZER_STATE_FILE).is_file());
    }

    // 8. Two-generation resume pinning (omitted flags & matching flags with swapped payload) +
    //    `enable_ema` mismatched model refusal.
    {
        let peeked_ema = peek_trainer_state(&ema1, false).unwrap();
        let peeked_leg = peek_trainer_state(&leg1, false).unwrap();

        let mut m = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        let mut ex_pin = expect.clone();
        ex_pin.cli_cmd = Some("lora-train");
        ex_pin.expected_checkpoint_id = Some(peeked_ema.checkpoint_id.clone());
        ex_pin.expected_ema = Some(Some((0.9_f32.to_bits(), 1)));
        let err = LoraTrainer::from_checkpoint(&leg1, &mut m, &ex_pin).err().unwrap();
        assert_eq!(
            err.to_string(),
            format!("invalid argument: lora-train: {}", err_resume_invalid_ema(&leg1))
        );
        assert!(m.adapter.is_none());

        let mut ex_pin_off = expect.clone();
        ex_pin_off.cli_cmd = Some("lora-train");
        ex_pin_off.expected_checkpoint_id = Some(peeked_leg.checkpoint_id.clone());
        ex_pin_off.expected_ema = Some(None);
        let err = LoraTrainer::from_checkpoint(&ema1, &mut m, &ex_pin_off).err().unwrap();
        assert_eq!(
            err.to_string(),
            format!("invalid argument: lora-train: {}", err_resume_invalid_ema(&ema1))
        );

        let ema1_alt = tmp.join("ema_step1_alt");
        {
            let mut m2 = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
            let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
            LoraAdapter::new(&m2, lcfg).unwrap().install_into(&mut m2).unwrap();
            let mut tr2 = LoraTrainer::new(&m2, 2e-3, 0.0)
                .unwrap()
                .with_ema(&m2, EmaConfig::new(0.9, 1).unwrap())
                .unwrap();
            tr2.step_batch(&mut m2, &Batch::new(vec![examples[0].clone()], 0).unwrap()).unwrap();
            let meta_alt = TrainerCheckpointMeta {
                schedule: LrSchedule::new(LrScheduleKind::Constant, 2e-3, 0.0, 0, 4).unwrap(),
                ..meta_step1.clone()
            };
            tr2.save_checkpoint(&ema1_alt, &m2, &meta_alt).unwrap();
        }
        let mut ex_pin_match = expect.clone();
        ex_pin_match.cli_cmd = Some("lora-train");
        ex_pin_match.ema_decay_bits = Some(0.9_f32.to_bits());
        ex_pin_match.ema_start_step = Some(1);
        ex_pin_match.expected_checkpoint_id = Some(peeked_ema.checkpoint_id.clone());
        ex_pin_match.expected_ema = Some(Some((0.9_f32.to_bits(), 1)));
        let err = LoraTrainer::from_checkpoint(&ema1_alt, &mut m, &ex_pin_match).err().unwrap();
        assert_eq!(
            err.to_string(),
            format!("invalid argument: lora-train: {}", err_resume_invalid_ema(&ema1_alt))
        );

        let mut m_r2 = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        LoraAdapter::new(&m_r2, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() })
            .unwrap()
            .install_into(&mut m_r2)
            .unwrap();
        let mut m_r4 = build_model(ModelKind::UntiedBf16, Device::Cpu, 901);
        LoraAdapter::new(&m_r4, LoraConfig { r: 4, alpha: 8.0, ..LoraConfig::all_linear() })
            .unwrap()
            .install_into(&mut m_r4)
            .unwrap();
        let mut tr_r2 = LoraTrainer::new(&m_r2, 1e-3, 0.0).unwrap();
        let err = tr_r2.enable_ema(&m_r4, EmaConfig::new(0.9, 1).unwrap()).unwrap_err();
        assert!(err.to_string().contains("optimizer moment"), "unexpected mismatch err: {err}");
    }
}

fn run_atomic_failed_step_suite(dev: Device, label: &str) {
    let examples = sample_examples();
    let ema_cfg = EmaConfig::new(0.9, 1).unwrap();

    // --- Part A: LoraTrainer accumulated step with dropout ---
    let make_lora = || {
        let mut m = build_model(ModelKind::UntiedBf16, dev, 951);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 23, ..LoraConfig::all_linear() }.with_lm_head();
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap().with_ema(&m, ema_cfg).unwrap();
        (m, tr)
    };
    let (mut m_ref, mut tr_ref) = make_lora();
    let (mut m_try, mut tr_try) = make_lora();
    let b0 = Batch::new(vec![examples[0].clone()], 0).unwrap();
    let b1 = Batch::new(vec![examples[1].clone()], 0).unwrap();

    // Complete step 1 cleanly so shadows are seeded before step 2.
    tr_ref.step_accum(&mut m_ref, &[b0.clone(), b1.clone()]).unwrap();
    tr_try.step_accum(&mut m_try, &[b0.clone(), b1.clone()]).unwrap();

    // Reference step 2:
    tr_ref.accumulate(&m_ref, &b0).unwrap();
    tr_ref.accumulate(&m_ref, &b1).unwrap();
    let ref_stats = tr_ref.apply(&mut m_ref).unwrap();

    // Retryable step 2 with BOTH injected faults before succeeding on retry:
    tr_try.accumulate(&m_try, &b0).unwrap();
    tr_try.accumulate(&m_try, &b1).unwrap();
    let snap_live = m_try.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>();
    let snap_opt = tr_try.adamw().unwrap().state().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>();
    let snap_ema = tr_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>();
    let snap_updates = tr_try.ema().unwrap().updates();
    let snap_step = tr_try.dropout_step();
    let snap_pending = tr_try.pending();

    for fault in [UpdateFaultForTest::FailEmaCandidate, UpdateFaultForTest::FailBeforeLiveInstall] {
        tr_try.inject_update_fault_for_test(fault);
        assert!(tr_try.apply(&mut m_try).is_err(), "{label}/LoRA {fault:?} must fail");
        assert_eq!(
            m_try.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
            snap_live,
            "{label}/LoRA {fault:?}: live weights must be bit-identical"
        );
        assert_eq!(
            tr_try.adamw().unwrap().state().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
            snap_opt,
            "{label}/LoRA {fault:?}: AdamW moments must be bit-identical"
        );
        assert_eq!(
            tr_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
            snap_ema,
            "{label}/LoRA {fault:?}: EMA shadows must be bit-identical"
        );
        assert_eq!(tr_try.ema().unwrap().updates(), snap_updates);
        assert_eq!(tr_try.dropout_step(), snap_step);
        assert_eq!(tr_try.pending(), snap_pending, "{label}/LoRA {fault:?}: pending accum must remain retryable");
    }

    // Retry the exact pending accumulation -> must match uninterrupted ref step 2 at 0-ULP!
    let retry_stats = tr_try.apply(&mut m_try).unwrap();
    assert_eq!(retry_stats.loss.to_bits(), ref_stats.loss.to_bits());
    assert_eq!(retry_stats.grad_norm.to_bits(), ref_stats.grad_norm.to_bits());
    assert_eq!(
        m_try.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        m_ref.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        "{label}/LoRA retry live weights must be 0-ULP identical"
    );
    assert_eq!(
        tr_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        tr_ref.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        "{label}/LoRA retry EMA shadows must be 0-ULP identical"
    );

    // --- Part B: DpoTrainer accumulated indexed step ---
    let pairs = vec![
        PreferencePair { chosen_tokens: vec![1, 2, 3, 4, 5], rejected_tokens: vec![1, 2, 6, 7], prompt_len: 2 },
        PreferencePair { chosen_tokens: vec![3, 4, 5, 6, 7], rejected_tokens: vec![3, 4, 8, 9], prompt_len: 2 },
    ];
    let dcfg = DpoConfig::dpo(0.1);
    let make_dpo = || {
        let mut m = build_model(ModelKind::UntiedBf16, dev, 961);
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.05, seed: 31, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        let (rw, rl) = compute_ref_nlls(&mut m, &pairs, 0).unwrap();
        let tr = DpoTrainer::new(&m, dcfg, 5e-4, 0.0)
            .unwrap()
            .with_ref_cache(rw, rl)
            .unwrap()
            .with_ema(&m, ema_cfg)
            .unwrap();
        (m, tr)
    };
    let (mut md_ref, mut trd_ref) = make_dpo();
    let (mut md_try, mut trd_try) = make_dpo();
    let pb0 = PreferenceBatch::single(pairs[0].clone()).unwrap();
    let pb1 = PreferenceBatch::single(pairs[1].clone()).unwrap();

    trd_ref.step_batch_indexed(&mut md_ref, &pb0, &[0]).unwrap();
    trd_try.step_batch_indexed(&mut md_try, &pb0, &[0]).unwrap();

    trd_ref.accumulate_indexed(&mut md_ref, &pb0, &[0]).unwrap();
    trd_ref.accumulate_indexed(&mut md_ref, &pb1, &[1]).unwrap();
    let dref_stats = trd_ref.apply(&mut md_ref).unwrap();

    trd_try.accumulate_indexed(&mut md_try, &pb0, &[0]).unwrap();
    trd_try.accumulate_indexed(&mut md_try, &pb1, &[1]).unwrap();
    let dsnap_live = md_try.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>();
    let dsnap_ema = trd_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>();
    for fault in [UpdateFaultForTest::FailEmaCandidate, UpdateFaultForTest::FailBeforeLiveInstall] {
        trd_try.inject_update_fault_for_test(fault);
        assert!(trd_try.apply(&mut md_try).is_err());
        assert_eq!(
            md_try.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
            dsnap_live
        );
        assert_eq!(
            trd_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
            dsnap_ema
        );
        assert_eq!(trd_try.ema().unwrap().updates(), 1);
    }
    let dretry_stats = trd_try.apply(&mut md_try).unwrap();
    assert_eq!(dretry_stats.loss.to_bits(), dref_stats.loss.to_bits());
    assert_eq!(
        trd_try.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        trd_ref.ema().unwrap().shadows().iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>(),
        "{label}/DPO retry EMA shadows must be 0-ULP identical"
    );
}

#[test]
fn ema_failed_step_is_atomic() {
    let _g = alloc_guard();
    run_atomic_failed_step_suite(Device::Cpu, "cpu");
    if kernels::metal::Device::system_default().is_ok() {
        run_atomic_failed_step_suite(Device::Gpu, "gpu");
    }
}
