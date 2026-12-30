//! Verification for Safeguards 1, 2, 4 & 5:
//! - 0-ULP yield-resume bit-identity across 2 synthetic yields (`0->4->8->12`) for `lora-train`
//!   (`w = 0.0` and `w = 0.05` on synthetic looped Inkling-2) and `dpo-train` (`0` recomputed ref
//!   forwards from auto content-addressed `ref_nlls_<data>_<ref>.safetensors`).
//! - End-to-end CLI `exit 75` + `[yield] step={s}/{total} yielded cleanly on {path}` across
//!   `lora-train`, `dpo-train`, and `full-train`.
//! - Fail-closed `exit 2` preflight matrix (`dpo-train --init-adapter` anchor guard,
//!   `--loop-aux-exit-weight`, `--loop-passes` on `run`/`serve`).
//! - Early abort + last-passing checkpoint preservation on loop-depth trajectory violation.

use crate::inkling2_and_quant::write_synth_inkling2_loop_gguf;
use crate::{TmpPath, alloc_guard, write_disk_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::{NONE_SHA256, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefCacheKey, RefPolicyMode,
    auto_ref_cache_path, compute_ref_nlls_with_mode, load_ref_cache, save_ref_cache_atomic,
};
use rustymetal::gguf::Gguf;
use rustymetal::lora::checkpoint::{ResumeExpectations, TrainerCheckpointMeta, dataset_sha256};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::Device;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn run_cmd(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(bin()).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Spawn a training CLI, create `yield_file` once `trigger_line` appears on stderr, and return
/// `(exit_code, stderr_text)`.
fn run_until_yield(args: &[&str], yield_file: &Path, trigger_substr: Option<&str>) -> (Option<i32>, String) {
    let mut child = Command::new(bin())
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    let reader = BufReader::new(stderr);
    let mut log = String::new();
    let mut triggered = false;
    for line in reader.lines() {
        let line = line.unwrap();
        log.push_str(&line);
        log.push('\n');
        if !triggered
            && let Some(pat) = trigger_substr
            && line.contains(pat)
        {
            std::fs::write(yield_file, b"yield").unwrap();
            triggered = true;
        }
    }
    let status = child.wait().unwrap();
    (status.code(), log)
}

#[test]
fn yield_resume_0_4_8_12_zero_ulp_for_lora_w0_w005_and_dpo_auto_ref_cache() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("rustymetal_yield_resume", "0-4-8-12");

    // 1. Exact `0->4->8->12` yield-resume for `LoraTrainer` on synthetic looped Inkling-2
    //    with BOTH `w = 0.0` (0-ULP vs un-flagged) and `w = 0.05`.
    let gguf_path = tmp.join("inkling2_loop.gguf");
    write_synth_inkling2_loop_gguf(&gguf_path);
    let examples: Vec<(Vec<u32>, Vec<bool>)> = (0..50)
        .map(|i| {
            let len = 6 + (i % 3);
            let toks: Vec<u32> = (0..len).map(|j| ((i * 11 + j * 5 + 1) % 45) as u32).collect();
            let mask: Vec<bool> = (0..len).map(|j| j >= 2).collect();
            (toks, mask)
        })
        .collect();
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&gguf_path).unwrap();
    let delim = ChatDelimiters::raw();
    let ds_sha = dataset_sha256(&examples, true, true, 0, delim);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 1e-4, 2, 12).unwrap();
    let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.05, seed: 77, ..LoraConfig::all_linear() };

    for &aux_w in &[0.0_f32, 0.05_f32] {
        // Uninterrupted 0->12
        let mut m_cont = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
        LoraAdapter::new(&m_cont, lcfg.clone()).unwrap().install_into(&mut m_cont).unwrap();
        let mut tr_cont = LoraTrainer::new(&m_cont, 2e-3, 0.0).unwrap().with_loop_aux_exit_weight(&m_cont, aux_w).unwrap();
        let mut cont_last = None;
        for s in 0..12 {
            let b = Batch::new(vec![examples[s % examples.len()].clone()], 0).unwrap();
            tr_cont.set_lr(sched.lr_at(s));
            cont_last = Some(tr_cont.step_batch(&mut m_cont, &b).unwrap());
        }

        // Split 0->4->8->12 driven by `&mut dyn FnMut(usize) -> bool` yield callback!
        let ckpt_dir = tmp.join(format!("lora_ckpt_{}", (aux_w * 100.0) as u32));
        let mut resume_from: Option<&Path> = None;
        let mut split_last = None;
        for target_yield in [Some(4usize), Some(8usize), None] {
            let mut m = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
            let (mut tr, start, mut cur_next) = if let Some(rdir) = resume_from {
                let expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
                let loaded = LoraTrainer::from_checkpoint(rdir, &mut m, &expect).unwrap();
                let mut tr = loaded.trainer;
                tr.set_loop_aux_exit_weight(&m, aux_w).unwrap();
                (tr, loaded.completed_steps, loaded.next_example_idx)
            } else {
                LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
                let tr = LoraTrainer::new(&m, 2e-3, 0.0).unwrap().with_loop_aux_exit_weight(&m, aux_w).unwrap();
                (tr, 0usize, 0usize)
            };
            let mut cb_impl = |completed: usize| target_yield == Some(completed);
            let cb: &mut dyn FnMut(usize) -> bool = &mut cb_impl;
            let mut done = start;
            for s in start..12 {
                let b = Batch::new(vec![examples[cur_next % examples.len()].clone()], 0).unwrap();
                cur_next += 1;
                tr.set_lr(sched.lr_at(s));
                split_last = Some(tr.step_batch(&mut m, &b).unwrap());
                done = s + 1;
                if cb(done) {
                    break;
                }
            }
            if let Some(y) = target_yield {
                assert_eq!(done, y);
            } else {
                assert_eq!(done, 12);
            }
            let meta = TrainerCheckpointMeta {
                base_model_sha256: bm_sha.clone(),
                tokenizer_sha256: tok_sha.clone(),
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: true,
                no_append_eos: true,
                peft_experts: false,
                batch: 1,
                accum: 1,
                next_example_idx: cur_next,
                dataset_len: examples.len(),
                schedule: sched,
                train_plan: None,
            };
            tr.save_checkpoint(&ckpt_dir, &m, &meta).unwrap();
            resume_from = Some(ckpt_dir.as_path());
        }

        let mut m_final = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
        let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
        expect.allow_completed = true;
        let _ = LoraTrainer::from_checkpoint(&ckpt_dir, &mut m_final, &expect).unwrap();

        let cl = cont_last.unwrap();
        let sl = split_last.unwrap();
        assert_eq!(cl.loss.to_bits(), sl.loss.to_bits(), "w={aux_w}: step-12 loss mismatch");
        assert_eq!(cl.loss_main.to_bits(), sl.loss_main.to_bits(), "w={aux_w}: step-12 loss_main mismatch");
        assert_eq!(
            cl.loss_aux.map(f32::to_bits),
            sl.loss_aux.map(f32::to_bits),
            "w={aux_w}: step-12 loss_aux mismatch"
        );
        for (p0, p1) in m_cont.adapter.as_ref().unwrap().params().iter().zip(m_final.adapter.as_ref().unwrap().params()) {
            assert_eq!(p0.to_bits().unwrap(), p1.to_bits().unwrap(), "w={aux_w}: final adapter tensor mismatch");
        }
    }

    // 2. Exact `0->4->8->12` yield-resume for `DpoTrainer` + auto content-addressed ref_nlls cache
    //    verifying `0` recomputed ref forwards on resumes and `0-ULP` final tensors + step-12 loss!
    let model_dir = tmp.join("dense_model");
    write_disk_model(&model_dir, 42);
    let pairs = vec![
        PreferencePair::new(2, vec![1, 2, 3, 4, 5], vec![1, 2, 6, 7, 8]).unwrap(),
        PreferencePair::new(2, vec![3, 4, 5, 6, 7], vec![3, 4, 8, 9, 10]).unwrap(),
        PreferencePair::new(2, vec![2, 5, 1, 3, 9], vec![2, 5, 7, 4, 6]).unwrap(),
    ];
    let (dpo_bm, dpo_tok) = model_and_tokenizer_sha256(&model_dir).unwrap();
    let dpo_key = RefCacheKey::from_parts(
        &pairs, &delim, true, dpo_tok.clone(), dpo_bm.clone(), NONE_SHA256.into(), 0,
    )
    .unwrap()
    .with_ref_mode(RefPolicyMode::BaseDetached)
    .unwrap();
    let dpo_cfg = DpoConfig::dpo(0.1);
    let dpo_lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.05, seed: 31, ..LoraConfig::all_linear() };
    let dpo_sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-3, 1e-4, 2, 12).unwrap();

    // Uninterrupted 0->12 DPO
    let mut dm_cont = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    LoraAdapter::new(&dm_cont, dpo_lcfg.clone()).unwrap().install_into(&mut dm_cont).unwrap();
    let (rw0, rl0) = compute_ref_nlls_with_mode(&mut dm_cont, &pairs, 0, RefPolicyMode::BaseDetached).unwrap();
    let mut dtr_cont = DpoTrainer::new(&dm_cont, dpo_cfg, 1e-3, 0.0).unwrap().with_ref_cache(rw0, rl0).unwrap();
    let mut dpo_cont_last = None;
    for s in 0..12 {
        let idx = s % pairs.len();
        let pb = PreferenceBatch::new(vec![pairs[idx].clone()], 0).unwrap();
        dtr_cont.set_lr(dpo_sched.lr_at(s));
        dpo_cont_last = Some(dtr_cont.step_batch_indexed(&mut dm_cont, &pb, &[idx]).unwrap());
    }

    // Split 0->4->8->12 DPO with auto content-addressed cache (`0` recomputed ref forwards on resumes!)
    let dpo_out = tmp.join("dpo_out");
    std::fs::create_dir_all(&dpo_out).unwrap();
    let auto_cache = auto_ref_cache_path(&dpo_out, &dpo_key);
    assert!(
        auto_cache.file_name().unwrap().to_str().unwrap().starts_with("ref_nlls_")
            && auto_cache.file_name().unwrap().to_str().unwrap().ends_with(".safetensors")
    );
    let mut ref_compute_count = 0usize;
    let mut dpo_resume: Option<&Path> = None;
    let mut dpo_split_last = None;
    for target_yield in [Some(4usize), Some(8usize), None] {
        let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let (mut tr, start, mut cur_next) = if let Some(rdir) = dpo_resume {
            let expect = ResumeExpectations::new(dpo_bm.clone(), dpo_tok.clone(), dpo_key.dataset_sha256.clone(), pairs.len());
            let loaded = DpoTrainer::from_checkpoint(rdir, &mut m, dpo_cfg, &expect).unwrap();
            (loaded.trainer, loaded.completed_steps, loaded.next_example_idx)
        } else {
            LoraAdapter::new(&m, dpo_lcfg.clone()).unwrap().install_into(&mut m).unwrap();
            (DpoTrainer::new(&m, dpo_cfg, 1e-3, 0.0).unwrap(), 0usize, 0usize)
        };
        let (rw, rl) = if auto_cache.exists() {
            load_ref_cache(&auto_cache, &dpo_key, Device::Cpu).unwrap()
        } else {
            ref_compute_count += 1;
            let (rw, rl) = compute_ref_nlls_with_mode(&mut m, &pairs, 0, RefPolicyMode::BaseDetached).unwrap();
            save_ref_cache_atomic(&auto_cache, &rw, &rl, &dpo_key, Device::Cpu).unwrap();
            (rw, rl)
        };
        tr = tr.with_ref_cache(rw, rl).unwrap();
        let mut cb_impl = |completed: usize| target_yield == Some(completed);
        let cb: &mut dyn FnMut(usize) -> bool = &mut cb_impl;
        for s in start..12 {
            let idx = cur_next % pairs.len();
            cur_next += 1;
            let pb = PreferenceBatch::new(vec![pairs[idx].clone()], 0).unwrap();
            tr.set_lr(dpo_sched.lr_at(s));
            dpo_split_last = Some(tr.step_batch_indexed(&mut m, &pb, &[idx]).unwrap());
            if cb(s + 1) {
                break;
            }
        }
        let meta = TrainerCheckpointMeta {
            base_model_sha256: dpo_bm.clone(),
            tokenizer_sha256: dpo_tok.clone(),
            dataset_sha256: dpo_key.dataset_sha256.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: cur_next,
            dataset_len: pairs.len(),
            schedule: dpo_sched,
            train_plan: None,
        };
        tr.save_checkpoint(&dpo_out, &m, &meta).unwrap();
        dpo_resume = Some(dpo_out.as_path());
    }
    assert_eq!(ref_compute_count, 1, "expected 0 recomputed ref forwards across both resumes");

    let mut dm_final = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let mut expect = ResumeExpectations::new(dpo_bm, dpo_tok, dpo_key.dataset_sha256, pairs.len());
    expect.allow_completed = true;
    let _ = DpoTrainer::from_checkpoint(&dpo_out, &mut dm_final, dpo_cfg, &expect).unwrap();
    assert_eq!(dpo_cont_last.unwrap().loss.to_bits(), dpo_split_last.unwrap().loss.to_bits());
    for (p0, p1) in dm_cont.adapter.as_ref().unwrap().params().iter().zip(dm_final.adapter.as_ref().unwrap().params()) {
        assert_eq!(p0.to_bits().unwrap(), p1.to_bits().unwrap(), "DPO yield-resume final tensor mismatch");
    }
}

#[test]
fn cli_yield_exit_75_preflight_exit_2_and_loop_depth_guard_abort_preservation() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("rustymetal_yield_cli", "e2e");
    let loop_gguf = tmp.join("loop.gguf");
    write_synth_inkling2_loop_gguf(&loop_gguf);
    let dense_dir = tmp.join("dense");
    write_disk_model(&dense_dir, 42);
    let full_dir = tmp.join("full_chatml");
    write_disk_model(&full_dir, 42);
    {
        let mut vocab = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string(), r#""\u010a":2"#.to_string()];
        for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456".chars().enumerate() {
            vocab.push(format!("\"{ch}\":{}", idx + 3));
        }
        vocab.push(r#""<|im_start|>":62"#.to_string());
        vocab.push(r#""<|im_end|>":63"#.to_string());
        let tok_json = format!(
            r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[{{"id":62,"content":"<|im_start|>","special":true}},{{"id":63,"content":"<|im_end|>","special":true}}]}}"#,
            vocab.join(",")
        );
        std::fs::write(full_dir.join("tokenizer.json"), tok_json).unwrap();
    }
    let data_sft = tmp.join("sft.jsonl");
    std::fs::write(
        &data_sft,
        "{\"prompt\":\"<|message_user|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n{\"prompt\":\"<|message_system|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n",
    )
    .unwrap();
    let data_full = tmp.join("full.jsonl");
    std::fs::write(
        &data_full,
        "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n",
    )
    .unwrap();
    let data_dpo = tmp.join("dpo.jsonl");
    std::fs::write(
        &data_dpo,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"ef\"}\n{\"prompt\":\"de\",\"chosen\":\"ac\",\"rejected\":\"bf\"}\n",
    )
    .unwrap();

    // 1. CLI `lora-train` with `--loop-aux-exit-weight 0.05` + 2 real `exit 75` yields -> `--resume` -> `0-ULP`!
    let out_cont = tmp.join("lora_cont");
    let out_split = tmp.join("lora_split");
    let want = tmp.join("gate.want");
    let (code, _, cont_log) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "6", "--rank", "2", "--alpha", "4",
        "--lr", "1e-3", "--seed", "19", "--loop-aux-exit-weight", "0.05",
        "--data", data_sft.to_str().unwrap(), "--out", out_cont.to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(0), "cont lora-train failed: {cont_log}");
    assert!(cont_log.contains("loss_main ") && cont_log.contains("loss_aux "), "missing separate loss_main/loss_aux: {cont_log}");

    // Yield 1 (file present immediately -> yields cleanly after step 1, exit 75)
    std::fs::write(&want, b"1").unwrap();
    let (c1, log1) = run_until_yield(
        &[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "6", "--rank", "2", "--alpha", "4",
            "--lr", "1e-3", "--seed", "19", "--loop-aux-exit-weight", "0.05",
            "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
            "--data", data_sft.to_str().unwrap(), "--out", out_split.to_str().unwrap(), loop_gguf.to_str().unwrap(),
        ],
        &want,
        None,
    );
    assert_eq!(c1, Some(75), "expected exit 75 on yield 1: {log1}");
    assert!(
        log1.contains(&format!("[yield] step=1/6 yielded cleanly on {}", want.display())),
        "missing pinned yield log: {log1}"
    );

    // Yield 2 (resume with file still present -> yields cleanly after step 2, exit 75)
    let (c2, log2) = run_until_yield(
        &[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", out_split.to_str().unwrap(),
            "--loop-aux-exit-weight", "0.05",
            "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
            "--data", data_sft.to_str().unwrap(), "--out", out_split.to_str().unwrap(), loop_gguf.to_str().unwrap(),
        ],
        &want,
        None,
    );
    assert_eq!(c2, Some(75), "expected exit 75 on yield 2: {log2}");
    assert!(
        log2.contains(&format!("[yield] step=2/6 yielded cleanly on {}", want.display())),
        "missing pinned yield log 2: {log2}"
    );

    // Resume to completion (remove yield file -> completes step 6, exit 0, 0-ULP byte-identical!)
    std::fs::remove_file(&want).unwrap();
    let (c3, _, log3) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", out_split.to_str().unwrap(),
        "--loop-aux-exit-weight", "0.05",
        "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
        "--data", data_sft.to_str().unwrap(), "--out", out_split.to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(c3, Some(0), "final lora-train resume failed: {log3}");
    assert_eq!(
        std::fs::read(out_cont.join("adapter_model.safetensors")).unwrap(),
        std::fs::read(out_split.join("adapter_model.safetensors")).unwrap(),
        "CLI lora-train yield-resume adapter_model.safetensors not 0-ULP identical!"
    );

    // 2. CLI `dpo-train` auto content-addressed ref cache + `exit 75` yield + `--resume` cache hit (`0` recomputed ref forwards) -> `0-ULP`!
    let dpo_cont = tmp.join("dpo_cont");
    let dpo_split = tmp.join("dpo_split");
    let (dc, _, dcont_log) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--steps", "4", "--rank", "2", "--alpha", "4",
        "--lr", "1e-3", "--seed", "7",
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_cont.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(dc, Some(0), "cont dpo-train failed: {dcont_log}");
    assert!(dcont_log.contains("ref_nlls_") && dcont_log.contains("ref logprobs: computed"), "{dcont_log}");

    std::fs::write(&want, b"1").unwrap();
    let (d1, dlog1) = run_until_yield(
        &[
            "dpo-train", "--cpu", "--raw", "--skip-preflight", "--steps", "4", "--rank", "2", "--alpha", "4",
            "--lr", "1e-3", "--seed", "7",
            "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
            "--data", data_dpo.to_str().unwrap(), "--out", dpo_split.to_str().unwrap(), dense_dir.to_str().unwrap(),
        ],
        &want,
        None,
    );
    assert_eq!(d1, Some(75), "expected exit 75 on dpo yield: {dlog1}");
    assert!(dlog1.contains(&format!("[yield] step=1/4 yielded cleanly on {}", want.display())), "{dlog1}");

    std::fs::remove_file(&want).unwrap();
    let (d2, _, dlog2) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", dpo_split.to_str().unwrap(),
        "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_split.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(d2, Some(0), "dpo resume failed: {dlog2}");
    assert!(dlog2.contains("ref logprobs: cache hit") && !dlog2.contains("ref logprobs: computed"), "{dlog2}");
    assert_eq!(
        std::fs::read(dpo_cont.join("adapter_model.safetensors")).unwrap(),
        std::fs::read(dpo_split.join("adapter_model.safetensors")).unwrap(),
        "CLI dpo-train yield-resume adapter_model.safetensors not 0-ULP identical!"
    );

    // 3. CLI `full-train` cooperative yield (`exit 75`).
    let ft_out = tmp.join("full_out");
    std::fs::write(&want, b"1").unwrap();
    let (fc, flog) = run_until_yield(
        &[
            "full-train", "--cpu", "--steps", "3", "--lr", "1e-4",
            "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs", "0",
            "--data", data_full.to_str().unwrap(),
            "--out", ft_out.to_str().unwrap(), full_dir.to_str().unwrap(),
        ],
        &want,
        None,
    );
    assert_eq!(fc, Some(75), "expected exit 75 on full-train yield: {flog}");
    assert!(flog.contains(&format!("[yield] step=1/3 yielded cleanly on {}", want.display())), "{flog}");
    assert!(ft_out.join("config.json").is_file());
    std::fs::remove_file(&want).unwrap();

    // 4. Preflight `exit 2` refusals matrix.
    let (ec, _, err) = run_cmd(&[
        "dpo-train", "--loss", "dpo", "--init-adapter", dpo_cont.to_str().unwrap(),
        "--out", tmp.join("bad_anchor").to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "dpo anchor guard should exit 2: {err}");
    assert!(err.contains("--ref-from-init-adapter") && err.contains("--allow-base-ref"), "{err}");

    let (ec, _, err) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "1",
        "--loop-aux-exit-weight", "0.05",
        "--data", data_full.to_str().unwrap(), "--out", tmp.join("bad_aux").to_str().unwrap(),
        dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "aux weight on non-looped model should exit 2: {err}");

    let (ec, _, err) = run_cmd(&[
        "lora-train", "--loop-aux-exit-weight", "0.6",
        "--out", tmp.join("bad_aux2").to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "aux weight > 0.5 should exit 2: {err}");

    for sub in ["generate", "serve"] {
        let args_oor = if sub == "generate" {
            vec![sub, "--cpu", "--raw", "--loop-passes", "99", loop_gguf.to_str().unwrap(), "<|message_user|>", "1"]
        } else {
            vec![sub, "--cpu", "--port", "0", "--loop-passes", "99", loop_gguf.to_str().unwrap()]
        };
        let (ec, _, err) = run_cmd(&args_oor);
        assert_eq!(ec, Some(2), "{sub} --loop-passes 99 should exit 2: {err}");

        let args_nonloop = if sub == "generate" {
            vec![sub, "--cpu", "--raw", "--loop-passes", "2", dense_dir.to_str().unwrap(), "ab", "1"]
        } else {
            vec![sub, "--cpu", "--port", "0", "--loop-passes", "2", dense_dir.to_str().unwrap()]
        };
        let (ec, _, err) = run_cmd(&args_nonloop);
        assert_eq!(ec, Some(2), "{sub} --loop-passes on non-looped should exit 2: {err}");
    }

    // 5. Loop-depth trajectory guard early abort + last-good checkpoint preservation.
    let gd_out = tmp.join("guard_abort");
    let (gc, _, glog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "6", "--rank", "2", "--alpha", "4",
        "--lr", "0.5", "--seed", "5",
        "--loop-depth-eval-jsonl", data_sft.to_str().unwrap(),
        "--loop-depth-eval-every", "2",
        "--loop-depth-max-drift", "0.0001",
        "--loop-depth-min-final-gain", "-100.0",
        "--data", data_sft.to_str().unwrap(),
        "--out", gd_out.to_str().unwrap(),
        loop_gguf.to_str().unwrap(),
    ]);
    assert_ne!(gc, Some(0), "expected loop-depth guard to abort non-zero: {glog}");
    assert!(glog.contains("loop-depth guard aborted at step 2"), "{glog}");
    let hist = std::fs::read_to_string(gd_out.join("loop_depth_history.jsonl")).unwrap();
    let lines: Vec<&str> = hist.lines().collect();
    assert_eq!(lines.len(), 2, "expected step 0 and step 2 in history: {hist}");
    assert!(lines[0].contains("\"step\":0") && lines[0].contains("\"passed\":true"), "{hist}");
    assert!(lines[1].contains("\"step\":2") && lines[1].contains("\"passed\":false"), "{hist}");
    let abort_json = std::fs::read_to_string(gd_out.join("loop_depth_abort.json")).unwrap();
    assert!(abort_json.contains("\"step\":2") && abort_json.contains("\"passed\":false"), "{abort_json}");
    // Last passing checkpoint (step 0) is preserved on disk and uncorrupted!
    assert!(gd_out.join("adapter_model.safetensors").is_file());
    let mut m_check = Gguf::open(&loop_gguf, Device::Cpu).unwrap().load_model().unwrap();
    let restored = LoraAdapter::load(&gd_out, &m_check).unwrap();
    // Step 0 saved freshly initialized adapter (`lora_B == 0`), proving step 2's corrupted weights were NOT saved!
    let b_norm_sq: f32 = restored
        .params()
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 1)
        .flat_map(|(_, p)| p.to_vec().unwrap())
        .map(|v| v * v)
        .sum();
    assert_eq!(b_norm_sq, 0.0, "step 2 weights overwrote preserved step-0 passing checkpoint!");
    restored.install_into(&mut m_check).unwrap();
}

#[test]
fn dpo_init_adapter_yield_resume_fail_closed_and_cli_preload_matrix() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("rustymetal_yield_cli", "fix-packet");
    let dense_dir = tmp.join("dense");
    write_disk_model(&dense_dir, 42);
    let full_dir = tmp.join("full_chatml");
    write_disk_model(&full_dir, 42);
    {
        let mut vocab = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string(), r#""\u010a":2"#.to_string()];
        for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456".chars().enumerate() {
            vocab.push(format!("\"{ch}\":{}", idx + 3));
        }
        vocab.push(r#""<|im_start|>":62"#.to_string());
        vocab.push(r#""<|im_end|>":63"#.to_string());
        let tok_json = format!(
            r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[{{"id":62,"content":"<|im_start|>","special":true}},{{"id":63,"content":"<|im_end|>","special":true}}]}}"#,
            vocab.join(",")
        );
        std::fs::write(full_dir.join("tokenizer.json"), tok_json).unwrap();
    }
    let data_sft = tmp.join("sft.jsonl");
    std::fs::write(&data_sft, "{\"prompt\":\"ab\",\"response\":\"cd\"}\n{\"prompt\":\"ef\",\"response\":\"gh\"}\n").unwrap();
    let data_dpo = tmp.join("dpo.jsonl");
    std::fs::write(
        &data_dpo,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"ef\"}\n{\"prompt\":\"de\",\"chosen\":\"ac\",\"rejected\":\"bf\"}\n",
    )
    .unwrap();

    // 1. DPO `--init-adapter --ref-from-init-adapter` yield (`exit 75`) -> `--resume` 0-ULP parity
    //    (including `--out != --resume` probing `resume_dir`) + fail-closed `exit 2` matrix.
    let sft_init = tmp.join("sft_init");
    let (sc, _, slog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=2", "--rank=2", "--alpha=4",
        "--lr=5e-3", "--seed=11", "--data", data_sft.to_str().unwrap(),
        "--out", sft_init.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(sc, Some(0), "SFT init adapter failed: {slog}");

    let dpo_cont = tmp.join("dpo_init_cont");
    let (dc, _, dclog) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--loss=dpo", "--steps=4", "--lr=1e-3",
        "--init-adapter", sft_init.to_str().unwrap(), "--ref-from-init-adapter",
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_cont.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(dc, Some(0), "cont dpo init-adapter failed: {dclog}");

    let dpo_split = tmp.join("dpo_init_split");
    let want = tmp.join("dpo_init.want");
    std::fs::write(&want, b"1").unwrap();
    let (dy, dylog) = run_until_yield(
        &[
            "dpo-train", "--cpu", "--raw", "--skip-preflight", "--loss=dpo", "--steps=4", "--lr=1e-3",
            "--init-adapter", sft_init.to_str().unwrap(), "--ref-from-init-adapter",
            "--yield-on-file", want.to_str().unwrap(), "--min-hold-secs=0",
            "--data", data_dpo.to_str().unwrap(), "--out", dpo_split.to_str().unwrap(), dense_dir.to_str().unwrap(),
        ],
        &want,
        None,
    );
    assert_eq!(dy, Some(75), "expected exit 75 on dpo init-adapter yield: {dylog}");
    std::fs::remove_file(&want).unwrap();

    // Fail-closed: `--resume` + `--no-ref-cache` on `pi_ref = init_adapter` -> `exit 2`.
    let (ec, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", dpo_split.to_str().unwrap(),
        "--no-ref-cache", "--data", data_dpo.to_str().unwrap(),
        "--out", dpo_split.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "resume + --no-ref-cache must exit 2: {err}");
    assert!(err.contains("--no-ref-cache") && err.contains("init_adapter"), "{err}");

    // Fail-closed: `--resume` + `--rewrite-ref-logprobs` on `pi_ref = init_adapter` -> `exit 2`.
    let dummy_cache = tmp.join("dummy_ref.safetensors");
    let (ec, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", dpo_split.to_str().unwrap(),
        "--cache-ref-logprobs", dummy_cache.to_str().unwrap(), "--rewrite-ref-logprobs",
        "--data", data_dpo.to_str().unwrap(),
        "--out", dpo_split.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "resume + --rewrite-ref-logprobs must exit 2: {err}");
    assert!(err.contains("--rewrite-ref-logprobs") && err.contains("init_adapter"), "{err}");

    // Fail-closed: `--resume` with missing auto-cache on `pi_ref = init_adapter` -> `exit 2` (never recomputes step-k!).
    let split_nocache = tmp.join("dpo_init_nocache");
    std::fs::create_dir_all(&split_nocache).unwrap();
    for entry in std::fs::read_dir(&dpo_split).unwrap() {
        let p = entry.unwrap().path();
        let name = p.file_name().unwrap().to_str().unwrap();
        if !name.starts_with("ref_nlls_") {
            std::fs::copy(&p, split_nocache.join(name)).unwrap();
        }
    }
    let (ec, _, err) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", split_nocache.to_str().unwrap(),
        "--data", data_dpo.to_str().unwrap(),
        "--out", split_nocache.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "resume with missing init_adapter cache must exit 2: {err}");
    assert!(err.contains("cannot recompute"), "{err}");

    // Fail-closed: corrupt / unknown-pi_ref `dpo_ref_meta.json` -> `exit 2`.
    let split_corrupt = tmp.join("dpo_init_corrupt");
    std::fs::create_dir_all(&split_corrupt).unwrap();
    for entry in std::fs::read_dir(&dpo_split).unwrap() {
        let p = entry.unwrap().path();
        std::fs::copy(&p, split_corrupt.join(p.file_name().unwrap())).unwrap();
    }
    for bad_meta in ["{not-json", r#"{"pi_ref":"bogus","init_adapter_sha256":"abc"}"#] {
        std::fs::write(split_corrupt.join("dpo_ref_meta.json"), bad_meta).unwrap();
        let (ec, _, err) = run_cmd(&[
            "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", split_corrupt.to_str().unwrap(),
            "--data", data_dpo.to_str().unwrap(),
            "--out", split_corrupt.to_str().unwrap(), dense_dir.to_str().unwrap(),
        ]);
        assert_eq!(ec, Some(2), "corrupt dpo_ref_meta ({bad_meta}) must exit 2: {err}");
    }

    // Resume into a DIFFERENT `--out` dir: probes `resume_dir` auto-cache -> `0` recomputed forwards + `0-ULP` parity!
    let dpo_out2 = tmp.join("dpo_init_out2");
    let (dr, _, drlog) = run_cmd(&[
        "dpo-train", "--cpu", "--raw", "--skip-preflight", "--resume", dpo_split.to_str().unwrap(),
        "--data", data_dpo.to_str().unwrap(), "--out", dpo_out2.to_str().unwrap(), dense_dir.to_str().unwrap(),
    ]);
    assert_eq!(dr, Some(0), "dpo init-adapter resume into new --out failed: {drlog}");
    assert!(drlog.contains("ref logprobs: cache hit") && !drlog.contains("ref logprobs: computed"), "{drlog}");
    assert_eq!(
        std::fs::read(dpo_cont.join("adapter_model.safetensors")).unwrap(),
        std::fs::read(dpo_out2.join("adapter_model.safetensors")).unwrap(),
        "dpo --ref-from-init-adapter yield-resume not 0-ULP identical!"
    );

    // 2. Zero-weight CLI refusals: orphan `--min-hold-secs`, unknown `-x`, boolean `=value`, and header-only pre-load `exit 2`!
    let zero_nonloop = tmp.join("zero_nonloop");
    let zero_encoder = tmp.join("zero_encoder");
    let zero_glm5 = tmp.join("zero_glm5");
    let zero_ink3 = tmp.join("zero_ink3");
    for d in [&zero_nonloop, &zero_encoder, &zero_glm5, &zero_ink3] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(zero_nonloop.join("config.json"), r#"{"model_type":"llama","num_hidden_layers":4,"hidden_size":64}"#).unwrap();
    std::fs::write(zero_encoder.join("config.json"), r#"{"model_type":"bert","num_hidden_layers":4,"hidden_size":64}"#).unwrap();
    std::fs::write(zero_glm5.join("config.json"), r#"{"model_type":"glm_loop","num_hidden_layers":78,"hidden_size":64}"#).unwrap();
    std::fs::write(
        zero_ink3.join("config.json"),
        r#"{"model_type":"inkling2_loop","num_hidden_layers":24,"loop_config":{"core_start":6,"core_end":18,"num_passes":3}}"#,
    )
    .unwrap();

    for cmd in ["lora-train", "dpo-train", "full-train"] {
        let (ec, _, err) = run_cmd(&[cmd, "--min-hold-secs=0", "--out", tmp.join("o").to_str().unwrap(), zero_nonloop.to_str().unwrap()]);
        assert_eq!(ec, Some(2), "{cmd} orphan --min-hold-secs must exit 2: {err}");
        assert!(err.contains("--min-hold-secs requires --yield-on-file"), "{cmd}: {err}");
    }
    let (ec, _, _) = run_cmd(&["full-train", "-x", "--out", tmp.join("o").to_str().unwrap(), zero_nonloop.to_str().unwrap()]);
    assert_eq!(ec, Some(2), "full-train unknown -x must exit 2");
    let (ec, _, _) = run_cmd(&["lora-train", "--cpu=1", "--out", tmp.join("o").to_str().unwrap(), zero_nonloop.to_str().unwrap()]);
    assert_eq!(ec, Some(2), "lora-train boolean --cpu=1 must exit 2");

    // Zero-weight header-only pre-load `exit 2` for generate, serve (single + router + encoder), and lora-train!
    let (ec, _, _) = run_cmd(&["generate", "--loop-passes=2", zero_nonloop.to_str().unwrap(), "hi", "1"]);
    assert_eq!(ec, Some(2), "generate zero-weight non-looped --loop-passes must exit 2");
    let (ec, _, _) = run_cmd(&["serve", "--port", "0", "--loop-passes=2", zero_nonloop.to_str().unwrap()]);
    assert_eq!(ec, Some(2), "serve zero-weight non-looped --loop-passes must exit 2");
    let (ec, _, err) = run_cmd(&["serve", "--port", "0", "--loop-passes=2", zero_encoder.to_str().unwrap()]);
    assert_eq!(ec, Some(2), "serve zero-weight encoder --loop-passes must exit 2: {err}");
    assert!(err.contains("bidirectional encoder"), "{err}");

    let router_cfg = tmp.join("bad_router.json");
    std::fs::write(
        &router_cfg,
        format!(r#"{{"models":[{{"alias":"e","path":{:?},"loop_passes":2}}]}}"#, zero_encoder.to_str().unwrap()),
    )
    .unwrap();
    let (ec, _, err) = run_cmd(&["serve", "--models-config", router_cfg.to_str().unwrap()]);
    assert_eq!(ec, Some(2), "serve --models-config encoder loop_passes must exit 2: {err}");
    assert!(err.contains("bidirectional encoder"), "{err}");

    for bad_args in [
        vec!["lora-train", "--loop-aux-exit-weight=0.05", "--out", "o", zero_nonloop.to_str().unwrap()],
        vec!["lora-train", "--loop-aux-exit-weight=0.05", "--out", "o", zero_glm5.to_str().unwrap()],
        vec!["lora-train", "--loop-depth-eval-jsonl", data_sft.to_str().unwrap(), "--loop-depth-eval-every=1", "--out", "o", zero_nonloop.to_str().unwrap()],
        vec!["lora-train", "--loop-depth-eval-jsonl", "/nonexistent/probe.jsonl", "--loop-depth-eval-every=1", "--out", "o", zero_ink3.to_str().unwrap()],
        vec!["lora-train", "--loop-depth-eval-jsonl", data_sft.to_str().unwrap(), "--loop-depth-eval-every=1", "--loop-depth-ref=1.0,2.0", "--out", "o", zero_ink3.to_str().unwrap()],
    ] {
        let (ec, _, err) = run_cmd(&bad_args);
        assert_eq!(ec, Some(2), "expected pre-load exit 2 for {bad_args:?}: {err}");
    }

    // `--flag=value` smoke check on `full-train` (`lora-train` and `dpo-train` already exercised above).
    let (fc, _, flog) = run_cmd(&[
        "full-train", "--cpu", "--steps=1", "--lr=1e-4",
        &format!("--data={}", data_sft.display()),
        &format!("--out={}", tmp.join("full_eq").display()),
        full_dir.to_str().unwrap(),
    ]);
    assert_eq!(fc, Some(0), "full-train --flag=value failed: {flog}");

    // 3. `LoopDepthGuard` fails closed on corrupt `loop_depth_history.jsonl` during `--resume`.
    let loop_gguf = tmp.join("ink_hist.gguf");
    write_synth_inkling2_loop_gguf(&loop_gguf);
    let data_ink = tmp.join("ink_sft.jsonl");
    std::fs::write(
        &data_ink,
        "{\"prompt\":\"<|message_user|><|content_text|>\",\"response\":\"<|message_model|><|content_text|><|content_model_end_sampling|>\"}\n",
    )
    .unwrap();
    let hist_dir = tmp.join("hist_resume");
    let (hc, _, hlog) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps=4", "--max-steps-this-run=1",
        "--rank=2", "--alpha=4", "--lr=1e-3",
        "--data", data_ink.to_str().unwrap(), "--out", hist_dir.to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(hc, Some(0), "seed ckpt failed: {hlog}");
    std::fs::write(hist_dir.join("loop_depth_history.jsonl"), "{corrupt-json\n").unwrap();
    let (ec, _, err) = run_cmd(&[
        "lora-train", "--cpu", "--raw", "--skip-preflight", "--resume", hist_dir.to_str().unwrap(),
        "--loop-depth-eval-jsonl", data_ink.to_str().unwrap(), "--loop-depth-eval-every=1",
        "--data", data_ink.to_str().unwrap(), "--out", hist_dir.to_str().unwrap(), loop_gguf.to_str().unwrap(),
    ]);
    assert_eq!(ec, Some(2), "corrupt loop_depth_history.jsonl on --resume must exit 2: {err}");
    assert!(err.contains("malformed"), "{err}");
}
