//! T6 provenance isolation tests: overlapping `WeightEditSession` epoch tracking, bookkeeping-only
//! no-op rollbacks, and direct `apply()` dirty-write invalidation + clean recovery
//! (`docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::wsp_patch::{assert_invalid_arg, down_proj_bits, make_meta, write_edits_and_session};
use crate::{TmpPath, alloc_guard, base_lora_cfg, make_examples, run_steps, write_disk_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::lora::checkpoint::{ResumeExpectations, dataset_sha256};
use rustymetal::lora::{LoraAdapter, LoraTrainer};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::wsp::ops::{ColumnTarget, EditOp};
use rustymetal::wsp::{
    WeightEditSession, apply_wsp_patch_file, set_write_slice_test_hook_for_test,
};
use rustymetal::Device;
use std::path::Path;

fn save_unpatched_baseline(
    model_dir: &Path,
    ckpt_dir: &Path,
    bm_sha: &str,
    tok_sha: &str,
    ds_sha: &str,
    examples: &[(Vec<u32>, Vec<bool>)],
    sched: LrSchedule,
) {
    let mut m = LlamaModel::load(model_dir, Device::Cpu).unwrap();
    LoraAdapter::new(&m, base_lora_cfg(42, 0.05)).unwrap().install_into(&mut m).unwrap();
    let mut tr = LoraTrainer::new(&m, sched.max_lr, 0.01).unwrap();
    let mut next = 0usize;
    run_steps(&mut m, &mut tr, sched, examples, 2, 1, 0, 0, 2, &mut next);
    let meta = make_meta(bm_sha, tok_sha, ds_sha, next, examples.len(), sched);
    tr.save_checkpoint(ckpt_dir, &m, &meta).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn assert_unknown_refused(
    m: &mut LlamaModel,
    unpatched_ckpt: &Path,
    expect: &ResumeExpectations,
    tmp: &Path,
    bm_sha: &str,
    tok_sha: &str,
    ds_sha: &str,
    examples_len: usize,
    sched: LrSchedule,
    tag: &str,
) {
    assert!(m.wsp_mutated(), "{tag}: wsp_mutated must remain true");
    assert_eq!(m.wsp_patch_digest(), None, "{tag}: wsp_patch_digest must be None");
    assert_invalid_arg(
        LoraTrainer::from_checkpoint(unpatched_ckpt, m, expect),
        "lora resume: refusing to resume onto a WSP-mutated model without a canonical wsp_patch_digest",
    );
    assert!(m.adapter.is_none());
    LoraAdapter::new(m, base_lora_cfg(42, 0.05)).unwrap().install_into(m).unwrap();
    let tr = LoraTrainer::new(m, sched.max_lr, 0.01).unwrap();
    let meta = make_meta(bm_sha, tok_sha, ds_sha, 0, examples_len, sched);
    let out_dir = tmp.join(format!("refused_save_{tag}"));
    assert_invalid_arg(
        tr.save_checkpoint(&out_dir, m, &meta),
        "lora checkpoint: refusing to save from a WSP-mutated model without a canonical wsp_patch_digest",
    );
    assert!(!out_dir.exists());
    let _ = LoraAdapter::detach_from(m).unwrap();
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

    let unpatched_ckpt = tmp.join("ckpt_unpatched");
    save_unpatched_baseline(&model_dir, &unpatched_ckpt, &bm_sha, &tok_sha, &ds_sha, &examples, sched);

    let op_l0 = EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 };
    let op_l1 = EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.25 };
    let edits_l0 = tmp.join("edits_l0.json");
    let _ = write_edits_and_session(&model_dir, &edits_l0, &tmp.join("sess_l0.json"), &op_l0, None);

    let check_refused = |m: &mut LlamaModel, tag: &str| {
        assert_unknown_refused(m, &unpatched_ckpt, &expect, &tmp, &bm_sha, &tok_sha, &ds_sha, examples.len(), sched, tag);
    };

    // Case 1: Two overlapping sessions created on clean W0 editing disjoint layers (layer 0 vs layer 1).
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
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
        check_refused(&mut m, "s2_intervening_apply");

        // s1 rolls back layer 0 -> layer 1 edit STILL in model -> s1 MUST NOT restore (false, None)!
        assert!(s1.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 0), orig_l0, "s1 rollback unwinds layer 0");
        assert_ne!(down_proj_bits(&m, 1), orig_l1, "s2 layer 1 edit must still be present");
        check_refused(&mut m, "s1_rollback_while_s2_live");

        // s1 applying again after losing lineage must stay (true, None) (never re-certify)
        s1.apply(&mut m, &op_l0).unwrap();
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        check_refused(&mut m, "s1_reapply_after_lost_lineage");

        // s2 rolls back layer 1 -> layer 0 edit from s1 STILL in model -> stays (true, None)
        assert!(s2.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 1), orig_l1);
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        check_refused(&mut m, "s2_rollback_while_s1_live");
    }

    // Case 2: Intervening apply_wsp_patch_file between session creation and session apply/rollback.
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let orig_l1 = down_proj_bits(&m, 1);

        let mut s_pre = WeightEditSession::new(&m).unwrap();
        let rep = apply_wsp_patch_file(&mut m, &model_dir, &edits_l0).unwrap();
        assert!(rep.digest.is_some());
        assert_ne!(down_proj_bits(&m, 0), orig_l0);

        s_pre.snapshot();
        s_pre.apply(&mut m, &op_l1).unwrap();
        assert_ne!(down_proj_bits(&m, 1), orig_l1);
        check_refused(&mut m, "intervening_patch_then_apply");

        assert!(s_pre.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 1), orig_l1);
        assert_ne!(down_proj_bits(&m, 0), orig_l0, "intervening patch on layer 0 remains in model");
        check_refused(&mut m, "intervening_patch_then_rollback");
    }

    // Case 3: Bookkeeping-only no-op rollback must NOT bump epoch or disturb another session's digest.
    {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let mut s_book = WeightEditSession::new(&m).unwrap();
        let mut s_edit = WeightEditSession::new(&m).unwrap();

        s_book.snapshot();
        s_edit.snapshot();
        s_edit.apply(&mut m, &op_l0).unwrap();
        let d0 = m.wsp_patch_digest().unwrap();

        // Bookkeeping-only empty frame rollback in s_book leaves model provenance & s_edit lineage intact.
        assert!(s_book.rollback(&mut m).unwrap());
        assert!(m.wsp_mutated());
        assert_eq!(m.wsp_patch_digest(), Some(d0));

        // s_edit continues uninterrupted and can cleanly save & roll back to pristine W0.
        s_edit.apply(&mut m, &op_l1).unwrap();
        assert!(m.wsp_patch_digest().is_some());
        assert!(s_edit.rollback(&mut m).unwrap());
        assert!(!m.wsp_mutated());
        assert_eq!(m.wsp_patch_digest(), None);
        let loaded = LoraTrainer::from_checkpoint(&unpatched_ckpt, &mut m, &expect).unwrap();
        assert_eq!(loaded.completed_steps, 2);
    }
}

#[test]
fn t6_wsp_direct_apply_dirty_write_refusals_and_clean_recovery() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-wsp-dirty-apply", "work");
    let model_dir = tmp.join("model");
    write_disk_model(&model_dir, 127);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&model_dir).unwrap();

    let examples = make_examples(4);
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();
    let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());

    let unpatched_ckpt = tmp.join("ckpt_unpatched");
    save_unpatched_baseline(&model_dir, &unpatched_ckpt, &bm_sha, &tok_sha, &ds_sha, &examples, sched);

    let op_lr = EditOp::AddLowRank {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: None,
        rank: 1,
        u_f64: vec![0.01; 64],
        v_f64: vec![0.01; 128],
    };
    let op_l1 = EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 };

    let check_refused = |m: &mut LlamaModel, tag: &str| {
        assert_unknown_refused(m, &unpatched_ckpt, &expect, &tmp, &bm_sha, &tok_sha, &ds_sha, examples.len(), sched, tag);
    };

    // Case A: Mid-chunk apply failure WITH clean immediate restore (`fail_restore = false`) preserves
    // pristine `(false, None)` provenance and exact W0 bits.
    {
        let mut m = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let mut s = WeightEditSession::new(&m).unwrap();
        s.snapshot();
        set_write_slice_test_hook_for_test(Some(64), Some(1), false);
        let err = s.apply(&mut m, &op_lr).unwrap_err();
        set_write_slice_test_hook_for_test(None, None, false);
        assert!(err.to_string().contains("injected failure on chunk 1"), "unexpected err: {err}");
        assert_eq!(down_proj_bits(&m, 0), orig_l0);
        assert!(!m.wsp_mutated(), "clean immediate restore must keep pristine provenance");
        assert_eq!(m.wsp_patch_digest(), None);
        let loaded = LoraTrainer::from_checkpoint(&unpatched_ckpt, &mut m, &expect).unwrap();
        assert_eq!(loaded.completed_steps, 2);
    }

    // Case B: Mid-chunk apply failure WITH failed immediate restore (`fail_restore = true`) inside an
    // enclosing snapshot frame -> immediate `(true, None)` refusal, continued refusal after later
    // `apply()` and inner-frame rollback, and 0-ULP + provenance recovery after clean `rollback()`.
    {
        let mut m = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let orig_l1 = down_proj_bits(&m, 1);
        let mut s = WeightEditSession::new(&m).unwrap();
        s.snapshot();
        set_write_slice_test_hook_for_test(Some(64), Some(1), true);
        let err = s.apply(&mut m, &op_lr).unwrap_err();
        set_write_slice_test_hook_for_test(None, None, false);
        assert!(err.to_string().contains("injected failure on chunk 1"), "unexpected err: {err}");
        assert_ne!(down_proj_bits(&m, 0), orig_l0, "chunk 0 must remain dirty after failed immediate restore");
        check_refused(&mut m, "dirty_apply_immediate");

        // Subsequent apply on the same session must NOT publish a digest omitting the dirty bytes.
        s.apply(&mut m, &op_l1).unwrap();
        assert_ne!(down_proj_bits(&m, 1), orig_l1);
        check_refused(&mut m, "dirty_apply_then_reapply");

        // Inner snapshot rollback does not unwind the enclosing dirty frame.
        s.snapshot();
        s.apply(&mut m, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![2], scale: 0.25 }).unwrap();
        assert!(s.rollback(&mut m).unwrap());
        check_refused(&mut m, "dirty_apply_inner_rollback_only");

        // Clean rollback of the enclosing frame restores exact 0-ULP W0 bits & clean provenance.
        assert!(s.rollback(&mut m).unwrap());
        assert_eq!(down_proj_bits(&m, 0), orig_l0, "clean rollback must restore dirty layer 0 0-ULP");
        assert_eq!(down_proj_bits(&m, 1), orig_l1, "clean rollback must restore layer 1 0-ULP");
        assert!(!m.wsp_mutated());
        assert_eq!(m.wsp_patch_digest(), None);
        let loaded = LoraTrainer::from_checkpoint(&unpatched_ckpt, &mut m, &expect).unwrap();
        assert_eq!(loaded.completed_steps, 2);
    }

    // Case C: Dirty apply failure WITHOUT an enclosing snapshot frame -> permanent `(true, None)`
    // even after a later snapshot + apply + rollback (no backup existed for the dirty write).
    {
        let mut m = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
        let orig_l0 = down_proj_bits(&m, 0);
        let mut s = WeightEditSession::new(&m).unwrap();
        set_write_slice_test_hook_for_test(Some(64), Some(1), true);
        let err = s.apply(&mut m, &op_lr).unwrap_err();
        set_write_slice_test_hook_for_test(None, None, false);
        assert!(err.to_string().contains("injected failure on chunk 1"));
        assert_ne!(down_proj_bits(&m, 0), orig_l0);
        check_refused(&mut m, "dirty_apply_unframed_immediate");

        s.snapshot();
        s.apply(&mut m, &op_l1).unwrap();
        check_refused(&mut m, "dirty_apply_unframed_reapply");
        assert!(s.rollback(&mut m).unwrap());
        assert_ne!(down_proj_bits(&m, 0), orig_l0, "unframed dirty bytes remain in layer 0");
        check_refused(&mut m, "dirty_apply_unframed_after_later_rollback");
    }
}
