//! T6: WSP overlay provenance (`wsp_patch_digest`) 0-ULP parity, fail-closed refusal matrix,
//! stacked/failed-rollback provenance guards, tamper checks, and strict schema validation
//! (`docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::{
    TmpPath, alloc_guard, assert_zero_ulp, base_lora_cfg, capture_result, make_examples, run_steps,
    write_disk_model,
};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TrainerCheckpointMeta, dataset_sha256,
};
use rustymetal::lora::{
    CONFIG_FILE, LoraAdapter, LoraTrainer, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::sha256::format_hex;
use rustymetal::wsp::ops::{ColumnTarget, EditOp};
use rustymetal::wsp::{
    WeightEditSession, apply_wsp_patch_file, apply_wsp_patch_str, set_write_slice_test_hook_for_test,
};
use rustymetal::{Device, Error, json};
use std::path::Path;

fn down_proj_bits(model: &LlamaModel, layer: usize) -> Vec<u32> {
    match &model.layers[layer].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.to_bits().unwrap(),
            _ => panic!("expected dense down_proj at layer {layer}"),
        },
        _ => panic!("expected dense MLP at layer {layer}"),
    }
}

fn copy_ckpt_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for f in [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE] {
        std::fs::copy(src.join(f), dst.join(f)).unwrap();
    }
}

fn read_ckpt_snapshot(dir: &Path) -> Vec<(&'static str, Vec<u8>)> {
    [WEIGHTS_FILE, CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE]
        .into_iter()
        .map(|f| (f, std::fs::read(dir.join(f)).unwrap()))
        .collect()
}

fn assert_no_partial_files(dir: &Path) {
    if !dir.exists() {
        return;
    }
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".partial"), "unexpected staged partial file in {}: {name}", dir.display());
    }
}

fn strip_wsp_patch_digest_key(text: &str) -> String {
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| !l.contains("\"wsp_patch_digest\":"))
        .collect();
    let mut out = String::new();
    for (i, line) in kept.iter().enumerate() {
        if i + 2 == kept.len() && kept[i + 1] == "}" {
            out.push_str(line.trim_end_matches(','));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

fn short16(hex: &str) -> &str {
    &hex[..hex.len().min(16)]
}

fn assert_invalid_arg(res: Result<impl std::any::Any, Error>, exact: &str) {
    match res {
        Ok(_) => panic!("expected Error::InvalidArgument({exact:?}), got Ok"),
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, exact),
        Err(other) => panic!("expected Error::InvalidArgument({exact:?}), got {other:?}"),
    }
}

fn assert_format_err_exact(res: Result<impl std::any::Any, Error>, exact: &str) {
    match res {
        Ok(_) => panic!("expected Error::Format({exact:?}), got Ok"),
        Err(Error::Format(msg)) => assert_eq!(msg, exact),
        Err(other) => panic!("expected Error::Format({exact:?}), got {other:?}"),
    }
}

fn assert_format_err_contains(res: Result<impl std::any::Any, Error>, needle: &str) {
    match res {
        Ok(_) => panic!("expected Error::Format containing {needle:?}, got Ok"),
        Err(Error::Format(msg)) => {
            assert!(msg.contains(needle), "expected Error::Format containing {needle:?}, got {msg:?}");
        }
        Err(other) => panic!("expected Error::Format containing {needle:?}, got {other:?}"),
    }
}

fn make_meta(
    bm_sha: &str,
    tok_sha: &str,
    ds_sha: &str,
    next_example_idx: usize,
    dataset_len: usize,
    schedule: LrSchedule,
) -> TrainerCheckpointMeta {
    TrainerCheckpointMeta {
        base_model_sha256: bm_sha.to_string(),
        tokenizer_sha256: tok_sha.to_string(),
        dataset_sha256: ds_sha.to_string(),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 2,
        accum: 1,
        next_example_idx,
        dataset_len,
        schedule,
    }
}

fn write_edits_and_session(
    model_dir: &Path,
    edits_path: &Path,
    session_path: &Path,
    op: &EditOp,
    collinearity_floor: Option<f64>,
) -> [u8; 32] {
    let mut m = LlamaModel::load(model_dir, Device::Cpu).unwrap();
    let before = down_proj_bits(&m, 0);
    let mut sess = match collinearity_floor {
        Some(f) => WeightEditSession::with_collinearity_floor(&m, f).unwrap(),
        None => WeightEditSession::new(&m).unwrap(),
    };
    sess.apply(&mut m, op).unwrap();
    assert_ne!(down_proj_bits(&m, 0), before, "WSP edit must mutate base model weights");
    std::fs::write(edits_path, sess.edits_json()).unwrap();
    sess.save_state(&m, session_path).unwrap();
    m.wsp_patch_digest().unwrap()
}

#[test]
fn t6_wsp_patch_split_equals_contiguous_zero_ulp_and_save_load_save_identity() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-wsp-parity", "work");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 77);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&model_dir).unwrap();

    let examples = make_examples(5);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 3e-3, 3e-4, 1, 4).unwrap();

    let op = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: vec![0, 1, 2, 3, 4, 5, 6, 7],
        scale: 0.25,
    };
    let edits_a = tmp.join("edits_a.json");
    let session_a = tmp.join("session_a.json");
    let expected_digest = write_edits_and_session(&model_dir, &edits_a, &session_a, &op, None);
    let expected_hex = format_hex(&expected_digest);

    // Reformatted copies at alternate paths (whitespace/pretty-print changed -> identical canonical digest).
    let alt_dir = tmp.join("reformatted");
    std::fs::create_dir_all(&alt_dir).unwrap();
    let edits_reformatted = alt_dir.join("renamed_edits.json");
    let session_reformatted = alt_dir.join("renamed_session.json");
    let compact_edits = json::parse(&std::fs::read_to_string(&edits_a).unwrap()).unwrap().to_json();
    std::fs::write(&edits_reformatted, format!("\n  {compact_edits}  \n")).unwrap();
    let compact_session = json::parse(&std::fs::read_to_string(&session_a).unwrap()).unwrap().to_json();
    std::fs::write(&session_reformatted, format!("  \n{compact_session}\n  ")).unwrap();

    // Unpatched reference baseline (proves WSP overlay changes trained adapter weights).
    let unpatched_cont = {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        LoraAdapter::new(&m, base_lora_cfg(42, 0.1)).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap().with_loraplus(&m, 4.0).unwrap();
        let mut next = 0usize;
        let stats = run_steps(&mut m, &mut tr, sched, &examples, 2, 1, 0, 0, 4, &mut next);
        capture_result(&m, &tr, stats)
    };

    for dev in [Device::Cpu, Device::Gpu] {
        for (tag, patch_slice1, patch_slice2) in [
            ("edits", edits_a.as_path(), edits_reformatted.as_path()),
            ("session", session_a.as_path(), session_reformatted.as_path()),
        ] {
            let label = format!("{tag}_{dev:?}");
            // 1. Contiguous 1x4 on patched model
            let mut m_cont = LlamaModel::load(&model_dir, dev).unwrap();
            let unpatched_bits = down_proj_bits(&m_cont, 0);
            let rep_cont = apply_wsp_patch_file(&mut m_cont, &model_dir, patch_slice1).unwrap();
            assert_eq!(rep_cont.digest, Some(expected_digest));
            assert_ne!(down_proj_bits(&m_cont, 0), unpatched_bits, "{label}: WSP patch must alter weights");
            LoraAdapter::new(&m_cont, base_lora_cfg(42, 0.1)).unwrap().install_into(&mut m_cont).unwrap();
            let mut tr_cont = LoraTrainer::new(&m_cont, sched.max_lr, 0.01).unwrap().with_loraplus(&m_cont, 4.0).unwrap();
            let mut next_cont = 0usize;
            let stats_cont = run_steps(&mut m_cont, &mut tr_cont, sched, &examples, 2, 1, 0, 0, 4, &mut next_cont);
            let cont = capture_result(&m_cont, &tr_cont, stats_cont);
            if dev == Device::Cpu {
                assert_ne!(cont.param_bits, unpatched_cont.param_bits, "{label}: WSP patch must affect training trajectory");
            }

            // 2. Split 2x2 using alternate reformatted patch path on slice 2
            let ckpt_dir = tmp.join(format!("split_{label}"));
            let roundtrip_dir = tmp.join(format!("roundtrip_{label}"));
            let mut split_stats = Vec::new();
            {
                let mut m1 = LlamaModel::load(&model_dir, dev).unwrap();
                apply_wsp_patch_file(&mut m1, &model_dir, patch_slice1).unwrap();
                LoraAdapter::new(&m1, base_lora_cfg(42, 0.1)).unwrap().install_into(&mut m1).unwrap();
                let mut tr1 = LoraTrainer::new(&m1, sched.max_lr, 0.01).unwrap().with_loraplus(&m1, 4.0).unwrap();
                let mut next = 0usize;
                split_stats.extend(run_steps(&mut m1, &mut tr1, sched, &examples, 2, 1, 0, 0, 2, &mut next));
                let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, next, examples.len(), sched);
                tr1.save_checkpoint(&ckpt_dir, &m1, &meta).unwrap();
            }

            // Verify `"wsp_patch_digest"` is serialized immediately after `"version": 1`.
            let ts_text = std::fs::read_to_string(ckpt_dir.join(TRAINER_STATE_FILE)).unwrap();
            assert!(
                ts_text.contains(&format!("  \"version\": 1,\n  \"wsp_patch_digest\": \"{expected_hex}\"\n}}")),
                "{label}: unexpected wsp_patch_digest serialization:\n{ts_text}"
            );

            // Verify byte-identical save -> load -> save (0 steps between) using reformatted patch!
            {
                let mut m_rt = LlamaModel::load(&model_dir, dev).unwrap();
                apply_wsp_patch_file(&mut m_rt, &model_dir, patch_slice2).unwrap();
                let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
                let loaded = LoraTrainer::from_checkpoint(&ckpt_dir, &mut m_rt, &expect).unwrap();
                assert_eq!(loaded.state.wsp_patch_digest.as_deref(), Some(expected_hex.as_str()));
                let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, loaded.next_example_idx, examples.len(), loaded.schedule);
                loaded.trainer.save_checkpoint(&roundtrip_dir, &m_rt, &meta).unwrap();
            }
            assert_eq!(
                std::fs::read(ckpt_dir.join(TRAINER_STATE_FILE)).unwrap(),
                std::fs::read(roundtrip_dir.join(TRAINER_STATE_FILE)).unwrap(),
                "{label}: save->load->save trainer_state.json bytes differed"
            );
            assert_eq!(
                std::fs::read(ckpt_dir.join(OPTIMIZER_STATE_FILE)).unwrap(),
                std::fs::read(roundtrip_dir.join(OPTIMIZER_STATE_FILE)).unwrap(),
                "{label}: save->load->save optimizer_state.safetensors bytes differed"
            );

            // Slice 2 (steps 2..4) with reformatted patch file at different path
            let split = {
                let mut m2 = LlamaModel::load(&model_dir, dev).unwrap();
                apply_wsp_patch_file(&mut m2, &model_dir, patch_slice2).unwrap();
                let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
                let mut loaded = LoraTrainer::from_checkpoint(&ckpt_dir, &mut m2, &expect).unwrap();
                let mut next = loaded.next_example_idx;
                split_stats.extend(run_steps(&mut m2, &mut loaded.trainer, loaded.schedule, &examples, 2, 1, 0, 2, 4, &mut next));
                let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, next, examples.len(), loaded.schedule);
                loaded.trainer.save_checkpoint(&ckpt_dir, &m2, &meta).unwrap();
                capture_result(&m2, &loaded.trainer, split_stats)
            };
            assert_zero_ulp(&label, &cont, &split);
        }
    }
}

#[test]
fn t6_wsp_patch_refusals_legacy_provenance_tamper_and_schema() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-wsp-matrix", "work");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 91);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&model_dir).unwrap();

    let examples = make_examples(4);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();

    // Build patch A (scale 0.5), patch B (scale 0.25), and same-op sessions with floor 0.15 vs 0.90.
    let op_a = EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 };
    let op_b = EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.25 };
    let edits_a = tmp.join("edits_a.json");
    let session_a = tmp.join("session_a.json");
    let d_a = format_hex(&write_edits_and_session(&model_dir, &edits_a, &session_a, &op_a, None));

    let edits_b = tmp.join("edits_b.json");
    let session_b = tmp.join("session_b.json");
    let d_b = format_hex(&write_edits_and_session(&model_dir, &edits_b, &session_b, &op_b, None));
    assert_ne!(d_a, d_b);

    // Same ops, different collinearity_floor (0.15 vs 0.90)
    let mut dir_f32 = vec![0.0f32; 64];
    dir_f32[0] = 1.0;
    let op_proj = EditOp::ProjectColumns {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: vec![0],
        dir_f32,
        alpha: 1.0,
        norm_preserving: true,
    };
    let session_015 = tmp.join("session_015.json");
    let session_090 = tmp.join("session_090.json");
    let d_015 = format_hex(&write_edits_and_session(&model_dir, &tmp.join("e015.json"), &session_015, &op_proj, Some(0.15)));
    let d_090 = format_hex(&write_edits_and_session(&model_dir, &tmp.join("e090.json"), &session_090, &op_proj, Some(0.90)));
    assert_ne!(d_015, d_090);

    let save_ckpt = |dir: &Path, patch: Option<&Path>| {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        if let Some(p) = patch {
            apply_wsp_patch_file(&mut m, &model_dir, p).unwrap();
        }
        LoraAdapter::new(&m, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
        let mut next = 0usize;
        run_steps(&mut m, &mut tr, sched, &examples, 2, 1, 0, 0, 2, &mut next);
        let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, next, examples.len(), sched);
        tr.save_checkpoint(dir, &m, &meta).unwrap();
    };

    let unpatched_ckpt = tmp.join("ckpt_unpatched");
    let patched_a_ckpt = tmp.join("ckpt_patched_a");
    let patched_015_ckpt = tmp.join("ckpt_patched_015");
    save_ckpt(&unpatched_ckpt, None);
    save_ckpt(&patched_a_ckpt, Some(&edits_a));
    save_ckpt(&patched_015_ckpt, Some(&session_015));

    // Modern unpatched manifest explicitly emits `"wsp_patch_digest": null` after `"version": 1`.
    let unpatched_ts = std::fs::read_to_string(unpatched_ckpt.join(TRAINER_STATE_FILE)).unwrap();
    assert!(
        unpatched_ts.contains("  \"version\": 1,\n  \"wsp_patch_digest\": null\n}"),
        "unpatched trainer_state.json missing explicit null:\n{unpatched_ts}"
    );

    let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());

    // 1. Patched -> unpatched refused; model.adapter remains None
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&patched_a_ckpt, &mut m, &expect),
            &format!(
                "lora resume: wsp_patch_digest mismatch (ckpt {}, cur none); pass the matching --wsp-patch or use --init-adapter",
                short16(&d_a)
            ),
        );
        assert!(m.adapter.is_none());
    }

    // 2. Unpatched (modern null) -> patched refused; model.adapter remains None
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m, &model_dir, &edits_a).unwrap();
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&unpatched_ckpt, &mut m, &expect),
            &format!(
                "lora resume: wsp_patch_digest mismatch (ckpt none, cur {}); omit --wsp-patch or use --init-adapter",
                short16(&d_a)
            ),
        );
        assert!(m.adapter.is_none());
    }

    // 3. Patch A -> Patch B refused
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m, &model_dir, &edits_b).unwrap();
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&patched_a_ckpt, &mut m, &expect),
            &format!(
                "lora resume: wsp_patch_digest mismatch (ckpt {} != cur {}); pass the matching --wsp-patch or use --init-adapter",
                short16(&d_a),
                short16(&d_b)
            ),
        );
        assert!(m.adapter.is_none());
    }

    // 4. Same ops with different collinearity_floor (0.15 vs 0.90) refused
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m, &model_dir, &session_090).unwrap();
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&patched_015_ckpt, &mut m, &expect),
            &format!(
                "lora resume: wsp_patch_digest mismatch (ckpt {} != cur {}); pass the matching --wsp-patch or use --init-adapter",
                short16(&d_015),
                short16(&d_090)
            ),
        );
        assert!(m.adapter.is_none());
    }

    // 5. Legacy v1 (missing key): pristine succeeds; patched refused
    let legacy_ckpt = tmp.join("ckpt_legacy_v1");
    copy_ckpt_dir(&unpatched_ckpt, &legacy_ckpt);
    let legacy_text = strip_wsp_patch_digest_key(&unpatched_ts);
    assert!(!legacy_text.contains("wsp_patch_digest"));
    std::fs::write(legacy_ckpt.join(TRAINER_STATE_FILE), &legacy_text).unwrap();
    {
        let mut m_clean = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let loaded = LoraTrainer::from_checkpoint(&legacy_ckpt, &mut m_clean, &expect).unwrap();
        assert_eq!(loaded.state.wsp_patch_digest, None);
        assert_eq!(loaded.completed_steps, 2);
        assert!(m_clean.adapter.is_some());

        let mut m_patched = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m_patched, &model_dir, &edits_a).unwrap();
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&legacy_ckpt, &mut m_patched, &expect),
            "lora resume: legacy checkpoint has no wsp_patch_digest; use --init-adapter with --wsp-patch",
        );
        assert!(m_patched.adapter.is_none());
    }

    // 6. Unverified `(wsp_mutated = true, wsp_patch_digest = None)` via:
    //    (a) Failed rollback inside `apply_wsp_patch_str` on GPU
    //    (b) Stacked `WeightEditSession` onto an already-mutated model (incl. partial & full rollback)
    //    (c) Stacked `apply_wsp_patch_str` onto an already-mutated model (plus 0-op preservation)
    let check_unverified_refusals = |m: &mut LlamaModel, tag: &str| {
        assert!(m.wsp_mutated(), "{tag}: expected wsp_mutated=true");
        assert_eq!(m.wsp_patch_digest(), None, "{tag}: expected wsp_patch_digest=None");

        // Resume takes precedence over unpatched, patched, AND legacy checkpoints; adapter stays None.
        for ckpt in [&unpatched_ckpt, &patched_a_ckpt, &legacy_ckpt] {
            assert_invalid_arg(
                LoraTrainer::from_checkpoint(ckpt, m, &expect),
                "lora resume: refusing to resume onto a WSP-mutated model without a canonical wsp_patch_digest",
            );
            assert!(m.adapter.is_none(), "{tag}: model.adapter must stay untouched on resume refusal");
        }

        // Save refused BEFORE touching existing dir (bytes untouched, zero .partial) or nonexistent dir.
        LoraAdapter::new(m, base_lora_cfg(42, 0.05)).unwrap().install_into(m).unwrap();
        let tr = LoraTrainer::new(m, sched.max_lr, 0.01).unwrap();
        let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, 0, examples.len(), sched);

        let existing_dir = tmp.join(format!("untouched_existing_{tag}"));
        copy_ckpt_dir(&unpatched_ckpt, &existing_dir);
        let before = read_ckpt_snapshot(&existing_dir);
        assert_invalid_arg(
            tr.save_checkpoint(&existing_dir, m, &meta),
            "lora checkpoint: refusing to save from a WSP-mutated model without a canonical wsp_patch_digest",
        );
        assert_eq!(read_ckpt_snapshot(&existing_dir), before, "{tag}: existing dir modified on save refusal");
        assert_no_partial_files(&existing_dir);

        let missing_dir = tmp.join(format!("untouched_missing_{tag}"));
        assert_invalid_arg(
            tr.save_checkpoint(&missing_dir, m, &meta),
            "lora checkpoint: refusing to save from a WSP-mutated model without a canonical wsp_patch_digest",
        );
        assert!(!missing_dir.exists(), "{tag}: nonexistent output dir must not be created on save refusal");

        let _ = LoraAdapter::detach_from(m).unwrap();
    };

    // 6a. Failed rollback -> (true, None): apply AddLowRank cleanly, inject a mid-chunk rollback
    //     failure -> `(true, None)`; a subsequent `apply()` on the same session MUST NOT re-certify
    //     a digest (even across an inner snapshot rollback); clean recovery of the failed frame
    //     restores exact `W0` weights and clean `(false, None)` provenance.
    {
        let mut m_fail = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
        let orig_l0 = down_proj_bits(&m_fail, 0);
        let orig_l1 = down_proj_bits(&m_fail, 1);
        let mut s_fail = WeightEditSession::new(&m_fail).unwrap();
        let op_lr = EditOp::AddLowRank {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: None,
            rank: 1,
            u_f64: vec![0.01; 64],
            v_f64: vec![0.01; 128],
        };
        let op_l1 = EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 };
        s_fail.snapshot();
        s_fail.apply(&mut m_fail, &op_lr).unwrap();
        assert!(m_fail.wsp_mutated());
        assert!(m_fail.wsp_patch_digest().is_some());

        set_write_slice_test_hook_for_test(Some(64), Some(1), true);
        let err = s_fail.rollback(&mut m_fail).unwrap_err();
        set_write_slice_test_hook_for_test(None, None, false);
        assert!(err.to_string().contains("injected failure on chunk 1"), "unexpected error: {err}");
        check_unverified_refusals(&mut m_fail, "failed_rollback");

        // Subsequent apply on the same session must NOT re-certify a fresh digest over partially unwound frame.
        s_fail.apply(&mut m_fail, &op_l1).unwrap();
        assert_ne!(down_proj_bits(&m_fail, 1), orig_l1);
        check_unverified_refusals(&mut m_fail, "post_failed_rollback_apply");

        // Rolling back a newly pushed inner frame still leaves the outer failed frame unrecovered.
        s_fail.snapshot();
        s_fail.apply(&mut m_fail, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![2], scale: 0.25 }).unwrap();
        assert!(s_fail.rollback(&mut m_fail).unwrap());
        check_unverified_refusals(&mut m_fail, "post_inner_rollback_only");

        // Clean recovery rollback of the failed outer frame restores exact W0 bits and clean provenance!
        assert!(s_fail.rollback(&mut m_fail).unwrap());
        assert_eq!(down_proj_bits(&m_fail, 0), orig_l0, "clean recovery must restore layer 0 0-ULP");
        assert_eq!(down_proj_bits(&m_fail, 1), orig_l1, "clean recovery must restore layer 1 0-ULP");
        assert!(!m_fail.wsp_mutated(), "clean recovery must clear wsp_mutated");
        assert_eq!(m_fail.wsp_patch_digest(), None);
        let loaded = LoraTrainer::from_checkpoint(&unpatched_ckpt, &mut m_fail, &expect).unwrap();
        assert_eq!(loaded.completed_steps, 2);
    }

    // 6b. Stacked WeightEditSession -> (true, None), partial rollback stays (true, None), full rollback restores Some(dA)
    {
        let mut m_stack = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let rep = apply_wsp_patch_file(&mut m_stack, &model_dir, &edits_a).unwrap();
        let d_a_bytes = rep.digest.unwrap();

        let mut s2 = WeightEditSession::new(&m_stack).unwrap();
        s2.snapshot();
        s2.apply(&mut m_stack, &op_b).unwrap();
        assert!(m_stack.wsp_mutated());
        assert_eq!(m_stack.wsp_patch_digest(), None);

        // Nested op + partial rollback leaves s2.applied_ops non-empty -> still (true, None)
        s2.snapshot();
        s2.apply(&mut m_stack, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.75 }).unwrap();
        assert!(s2.rollback(&mut m_stack).unwrap());
        check_unverified_refusals(&mut m_stack, "stacked_session");

        // Full rollback empties s2 -> restores original (true, Some(d_a))
        assert!(s2.rollback(&mut m_stack).unwrap());
        assert!(m_stack.wsp_mutated());
        assert_eq!(m_stack.wsp_patch_digest(), Some(d_a_bytes));
        let loaded = LoraTrainer::from_checkpoint(&patched_a_ckpt, &mut m_stack, &expect).unwrap();
        assert_eq!(loaded.completed_steps, 2);
    }

    // 6c. Stacked apply_wsp_patch_str -> 0-op preserves (true, Some(dA)); >0-op clears digest to (true, None)
    {
        let mut m_replay = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let rep1 = apply_wsp_patch_file(&mut m_replay, &model_dir, &edits_a).unwrap();
        let d_a_bytes = rep1.digest.unwrap();

        // 0-op edits.json preserves prior provenance
        let empty_edits = WeightEditSession::new(&LlamaModel::load(&model_dir, Device::Cpu).unwrap()).unwrap().edits_json();
        let rep0 = apply_wsp_patch_str(&mut m_replay, Some(&model_dir), &empty_edits).unwrap();
        assert_eq!(rep0.ops_applied, 0);
        assert_eq!(rep0.digest, None);
        assert!(m_replay.wsp_mutated());
        assert_eq!(m_replay.wsp_patch_digest(), Some(d_a_bytes));

        // Second non-empty patch replay onto already-mutated model clears digest -> fail-closed
        let rep2 = apply_wsp_patch_file(&mut m_replay, &model_dir, &edits_b).unwrap();
        assert_eq!(rep2.ops_applied, 1);
        assert_eq!(rep2.digest, None);
        check_unverified_refusals(&mut m_replay, "stacked_replay");
    }

    // 7. Tamper tests: delete key, set null, substitute valid hex, inject valid hex -> checkpoint_id mismatch
    let patched_ts = std::fs::read_to_string(patched_a_ckpt.join(TRAINER_STATE_FILE)).unwrap();
    {
        // 7a. Delete "wsp_patch_digest" from patched checkpoint, resume onto pristine model
        let d = tmp.join("tamper_delete_key");
        copy_ckpt_dir(&patched_a_ckpt, &d);
        std::fs::write(d.join(TRAINER_STATE_FILE), strip_wsp_patch_digest_key(&patched_ts)).unwrap();
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        assert_format_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut m, &expect),
            "trainer_state.json: checkpoint_id mismatch (",
        );
        assert!(m.adapter.is_none());

        // 7b. Set "wsp_patch_digest": null in patched checkpoint, resume onto pristine model
        let d = tmp.join("tamper_set_null");
        copy_ckpt_dir(&patched_a_ckpt, &d);
        std::fs::write(
            d.join(TRAINER_STATE_FILE),
            patched_ts.replace(&format!("\"{d_a}\""), "null"),
        )
        .unwrap();
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        assert_format_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut m, &expect),
            "trainer_state.json: checkpoint_id mismatch (",
        );
        assert!(m.adapter.is_none());

        // 7c. Substitute another valid 64-hex (d_b) in patched checkpoint, resume onto patch-B model
        let d = tmp.join("tamper_sub_hex");
        copy_ckpt_dir(&patched_a_ckpt, &d);
        std::fs::write(d.join(TRAINER_STATE_FILE), patched_ts.replace(&d_a, &d_b)).unwrap();
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m, &model_dir, &edits_b).unwrap();
        assert_format_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut m, &expect),
            "trainer_state.json: checkpoint_id mismatch (",
        );
        assert!(m.adapter.is_none());

        // 7d. Inject valid 64-hex (d_a) into unpatched checkpoint, resume onto patch-A model
        let d = tmp.join("tamper_inject_hex");
        copy_ckpt_dir(&unpatched_ckpt, &d);
        std::fs::write(
            d.join(TRAINER_STATE_FILE),
            unpatched_ts.replace("\"wsp_patch_digest\": null", &format!("\"wsp_patch_digest\": \"{d_a}\"")),
        )
        .unwrap();
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        apply_wsp_patch_file(&mut m, &model_dir, &edits_a).unwrap();
        assert_format_err_contains(
            LoraTrainer::from_checkpoint(&d, &mut m, &expect),
            "trainer_state.json: checkpoint_id mismatch (",
        );
        assert!(m.adapter.is_none());
    }

    // 8. Malformed JSON values for wsp_patch_digest -> exact Error::Format
    let fmt_err = "trainer_state.json: field 'wsp_patch_digest' must be null or 64 lowercase hex characters";
    let bad_vals = [
        ("empty_str", "\"\"".to_string()),
        ("upper_hex", format!("\"{}\"", "A".repeat(64))),
        ("len_63", format!("\"{}\"", "a".repeat(63))),
        ("len_65", format!("\"{}\"", "a".repeat(65))),
        ("non_hex", format!("\"{}\"", "g".repeat(64))),
        ("integer", "123".to_string()),
        ("bool_true", "true".to_string()),
        ("array", "[]".to_string()),
    ];
    for (tag, bad_json) in bad_vals {
        let d = tmp.join(format!("malformed_{tag}"));
        copy_ckpt_dir(&unpatched_ckpt, &d);
        let mutated = unpatched_ts.replace(
            "\"wsp_patch_digest\": null",
            &format!("\"wsp_patch_digest\": {bad_json}"),
        );
        std::fs::write(d.join(TRAINER_STATE_FILE), mutated).unwrap();
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        assert_format_err_exact(LoraTrainer::from_checkpoint(&d, &mut m, &expect), fmt_err);
        assert!(m.adapter.is_none());
    }
}

#[test]
fn t6_wsp_overlapping_sessions_epoch_and_lineage_isolation() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-wsp-overlap", "work");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 113);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&model_dir).unwrap();

    let examples = make_examples(4);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();
    let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());

    // Save baseline unpatched checkpoint for resume refusal probes.
    let unpatched_ckpt = tmp.join("ckpt_unpatched");
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        LoraAdapter::new(&m, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m).unwrap();
        let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
        let mut next = 0usize;
        run_steps(&mut m, &mut tr, sched, &examples, 2, 1, 0, 0, 2, &mut next);
        let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, next, examples.len(), sched);
        tr.save_checkpoint(&unpatched_ckpt, &m, &meta).unwrap();
    }

    let op_l0 = EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 };
    let op_l1 = EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.25 };
    let edits_l0 = tmp.join("edits_l0.json");
    let _ = write_edits_and_session(&model_dir, &edits_l0, &tmp.join("sess_l0.json"), &op_l0, None);

    let assert_unknown_refused = |m: &mut LlamaModel, tag: &str| {
        assert!(m.wsp_mutated(), "{tag}: wsp_mutated must remain true");
        assert_eq!(m.wsp_patch_digest(), None, "{tag}: wsp_patch_digest must be None");
        assert_invalid_arg(
            LoraTrainer::from_checkpoint(&unpatched_ckpt, m, &expect),
            "lora resume: refusing to resume onto a WSP-mutated model without a canonical wsp_patch_digest",
        );
        assert!(m.adapter.is_none());
        LoraAdapter::new(m, base_lora_cfg(42, 0.05)).unwrap().install_into(m).unwrap();
        let tr = LoraTrainer::new(m, sched.max_lr, 0.01).unwrap();
        let meta = make_meta(&bm_sha, &tok_sha, &ds_sha, 0, examples.len(), sched);
        let out_dir = tmp.join(format!("refused_save_{tag}"));
        assert_invalid_arg(
            tr.save_checkpoint(&out_dir, m, &meta),
            "lora checkpoint: refusing to save from a WSP-mutated model without a canonical wsp_patch_digest",
        );
        assert!(!out_dir.exists());
        let _ = LoraAdapter::detach_from(m).unwrap();
    };

    // Case 1: Two overlapping sessions created on clean W0 editing disjoint layers (layer 0 vs layer 1).
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let orig_l1 = down_proj_bits(&m, 1);

        let mut s1 = WeightEditSession::new(&m).unwrap();
        let mut s2 = WeightEditSession::new(&m).unwrap();

        // s1 edits layer 0 cleanly -> valid digest
        s1.snapshot();
        s1.apply(&mut m, &op_l0).unwrap();
        assert!(m.wsp_mutated());
        assert!(m.wsp_patch_digest().is_some());
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        assert_eq!(down_proj_bits(&m, 1), orig_l1);

        // s2 edits disjoint layer 1 -> epoch mismatch marks s2 lineage unowned -> (true, None)
        s2.snapshot();
        s2.apply(&mut m, &op_l1).unwrap();
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        assert_ne!(down_proj_bits(&m, 1), orig_l1);
        assert_unknown_refused(&mut m, "s2_intervening_apply");

        // s1 rolls back layer 0 -> layer 1 edit STILL in model -> s1 MUST NOT restore (false, None)!
        assert!(s1.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 0), orig_l0, "s1 rollback unwinds layer 0");
        assert_ne!(down_proj_bits(&m, 1), orig_l1, "s2 layer 1 edit must still be present");
        assert_unknown_refused(&mut m, "s1_rollback_while_s2_live");

        // s1 applying again after losing lineage must stay (true, None) (never re-certify)
        s1.apply(&mut m, &op_l0).unwrap();
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        assert_unknown_refused(&mut m, "s1_reapply_after_lost_lineage");

        // s2 rolls back layer 1 -> layer 0 edit from s1 STILL in model -> stays (true, None)
        assert!(s2.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 1), orig_l1);
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        assert_unknown_refused(&mut m, "s2_rollback_while_s1_live");
    }

    // Case 2: Intervening apply_wsp_patch_file between session creation and session apply/rollback.
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let orig_l1 = down_proj_bits(&m, 1);

        let mut s_pre = WeightEditSession::new(&m).unwrap();
        let rep = apply_wsp_patch_file(&mut m, &model_dir, &edits_l0).unwrap();
        assert!(rep.digest.is_some());
        assert_ne!(down_proj_bits(&m, 0), orig_l0);

        s_pre.snapshot();
        s_pre.apply(&mut m, &op_l1).unwrap();
        assert_ne!(down_proj_bits(&m, 1), orig_l1);
        assert_unknown_refused(&mut m, "intervening_patch_then_apply");

        assert!(s_pre.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 1), orig_l1);
        assert_ne!(down_proj_bits(&m, 0), orig_l0, "intervening patch on layer 0 remains in model");
        assert_unknown_refused(&mut m, "intervening_patch_then_rollback");
    }
}
