#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Zero-weight Slice T3 CLI contract (`approved-spec.md` §§1, 3, 4, 5):
//! - Both `lora-train` and `dpo-train`: space and `=` value forms, integer/byte-size bounds,
//!   every pinned `exit 2` conflict and unknown deferred flag, unsupported model refusal
//!   (including `--checkpoint-layers 0`), layer-count overflow, DPO trainable `lm_head` refusal,
//!   pre-mapping modern & legacy `--resume` validation beating missing weights, detached
//!   `--preflight-only --resume`, zero training-cache syscalls in static/`--no-autotune`/`--resume`,
//!   and `--help` coverage.

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
};
use rustymetal::lora::{LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::{Config, LlamaModel, TrainingCheckpointSchedule, Weights};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Dtype, json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

fn run_with_cache_env(xdg_cache: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args)
        .env("XDG_CACHE_HOME", xdg_cache)
        .output()
        .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_tiny_hf_header(dir: &Path, model_type: &str, layers: usize, extra_fields: &str) {
    fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{"model_type":"{model_type}","hidden_size":32,"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64{extra_fields}}}"#
    );
    fs::write(dir.join("config.json"), cfg).unwrap();
}

fn build_tiny_ckpt(dir: &Path, layers: usize, plan: Option<SavedTrainPlan>, with_lm_head: bool) {
    let dev = Device::Cpu;
    let (v, d, inter) = (64usize, 32usize, 64usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(
            name,
            Array::from_slice(&vec![val; n], shape, dev)
                .unwrap()
                .try_astype(Dtype::BF16)
                .unwrap(),
        );
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.1);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.1);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap();
    let mut lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    if with_lm_head {
        lcfg = lcfg.with_lm_head();
    }
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    if let Some(ref p) = plan {
        m.apply_checkpoint_schedule(p.to_schedule()).unwrap();
    }
    let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
    let examples = vec![(vec![1u32, 2, 3, 4], vec![false, false, true, true])];
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let meta = TrainerCheckpointMeta {
        base_model_sha256: bm_sha,
        tokenizer_sha256: tok_sha,
        dataset_sha256: ds_sha,
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 2,
        accum: 3,
        next_example_idx: 0,
        dataset_len: 1,
        schedule: LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 5).unwrap(),
        train_plan: plan,
    };
    tr.save_checkpoint(dir, &m, &meta).unwrap();
}

pub(super) fn run_contract() {
    let work = TmpPath::dir("cli_train_s3", "root");
    let out_dir = work.join("out");
    let out_s = out_dir.to_str().unwrap();

    // 1. `--help` documents all new long flags on both trainers.
    for cmd in ["lora-train", "dpo-train"] {
        let (ok, stdout, stderr) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {stderr}");
        for flag in [
            "--checkpoint-layers",
            "--autotune",
            "--mem-budget",
            "--recalibrate",
            "--no-autotune",
            "--no-tune-profile",
        ] {
            assert!(stdout.contains(flag), "{cmd} --help missing {flag}");
        }
    }

    // 2. Both trainers: every pinned syntax/conflict/deferred-flag exit-2 diagnostic (space & =).
    for cmd in ["lora-train", "dpo-train"] {
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (vec![cmd, "--checkpoint-layers", "-1", "--out", out_s, MISSING], "--checkpoint-layers expects a non-negative integer"),
            (vec![cmd, "--checkpoint-layers=abc", "--out", out_s, MISSING], "--checkpoint-layers expects a non-negative integer"),
            (vec![cmd, "--checkpoint-layers=999999999999999999999999", "--out", out_s, MISSING], "--checkpoint-layers expects a non-negative integer"),
            (vec![cmd, "--checkpoint-layers", "1", "--checkpoint-every", "0", "--out", out_s, MISSING], "--checkpoint-layers cannot be combined with --checkpoint-every or --grad-checkpoint"),
            (vec![cmd, "--checkpoint-layers=1", "--grad-checkpoint", "--out", out_s, MISSING], "--checkpoint-layers cannot be combined with --checkpoint-every or --grad-checkpoint"),
            (vec![cmd, "--checkpoint-layers", "1", "--preflight-only", MISSING], "--checkpoint-layers cannot be combined with --preflight-only"),
            (vec![cmd, "--autotune", "--no-autotune", "--out", out_s, MISSING], "--autotune cannot be combined with --no-autotune"),
            (vec![cmd, "--autotune", "--no-tune-profile", "--out", out_s, MISSING], "--autotune cannot be combined with --no-autotune"),
            (vec![cmd, "--recalibrate", "--no-autotune", "--out", out_s, MISSING], "--recalibrate cannot be combined with --no-autotune"),
            (vec![cmd, "--recalibrate", "--no-tune-profile", "--out", out_s, MISSING], "--recalibrate cannot be combined with --no-autotune"),
            (vec![cmd, "--mem-budget", "512K", "--autotune", "--out", out_s, MISSING], "--mem-budget expects a byte size >= 1M (e.g. 512M, 48G)"),
            (vec![cmd, "--mem-budget=0", "--autotune", "--out", out_s, MISSING], "--mem-budget expects a byte size >= 1M (e.g. 512M, 48G)"),
            (vec![cmd, "--mem-budget=999999999999999999999T", "--autotune", "--out", out_s, MISSING], "--mem-budget expects a byte size >= 1M (e.g. 512M, 48G)"),
            (vec![cmd, "--mem-budget", "2G", "--out", out_s, MISSING], "--mem-budget requires --autotune or --recalibrate"),
            (vec![cmd, "--mem-budget=2G", "--out", out_s, MISSING], "--mem-budget requires --autotune or --recalibrate"),
            (vec![cmd, "--autotune", "--checkpoint-every", "0", "--out", out_s, MISSING], "training autotune cannot be combined with --checkpoint-every, --checkpoint-layers or --grad-checkpoint"),
            (vec![cmd, "--recalibrate", "--grad-checkpoint", "--out", out_s, MISSING], "training autotune cannot be combined with --checkpoint-every, --checkpoint-layers or --grad-checkpoint"),
            (vec![cmd, "--autotune", "--checkpoint-layers", "1", "--out", out_s, MISSING], "training autotune cannot be combined with --checkpoint-every, --checkpoint-layers or --grad-checkpoint"),
            (vec![cmd, "--autotune", "--cpu", "--out", out_s, MISSING], "training autotune requires the Metal GPU backend"),
            (vec![cmd, "--recalibrate", "--cpu", "--out", out_s, MISSING], "training autotune requires the Metal GPU backend"),
            (vec![cmd, "--autotune", "--resume", out_s, "--out", out_s, MISSING], "training autotune cannot be combined with --resume"),
            (vec![cmd, "--autotune", "--preflight-only", MISSING], "training autotune cannot be combined with --preflight-only"),
            (vec![cmd, "--autotune", "--skip-preflight", "--out", out_s, MISSING], "training autotune cannot be combined with --skip-preflight"),
            (vec![cmd, "--autotune", "--batch", "5", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch=0", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch", "-1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch=-1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--recalibrate", "--batch", "-1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--recalibrate", "--batch=-1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            // Repeated --batch: earlier negative/out-of-range Mode-A occurrence is never masked by a later valid --batch.
            (vec![cmd, "--autotune", "--batch", "-1", "--batch", "1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch=-1", "--batch=1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch=-1", "--batch", "1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--recalibrate", "--batch", "-1", "--batch=2", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch", "5", "--batch", "1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            (vec![cmd, "--autotune", "--batch=0", "--batch=1", "--out", out_s, MISSING], "training autotune requires --batch in 1..=4"),
            // Deferred flags -> exact unknown flag exit 2
            (vec![cmd, "--seq-width", "512", "--out", out_s, MISSING], "unknown flag --seq-width"),
            (vec![cmd, "--max-seq-width=512", "--out", out_s, MISSING], "unknown flag --max-seq-width"),
            (vec![cmd, "--tokens-per-step", "1024", "--out", out_s, MISSING], "unknown flag --tokens-per-step"),
            (vec![cmd, "--auto-tune-train", "--out", out_s, MISSING], "unknown flag --auto-tune-train"),
            (vec![cmd, "--memory-budget-gib", "16", "--out", out_s, MISSING], "unknown flag --memory-budget-gib"),
            (vec![cmd, "--verify-recompute-norms", "--out", out_s, MISSING], "unknown flag --verify-recompute-norms"),
        ];
        for (args, suffix) in cases {
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
            assert_eq!(
                err,
                format!("{cmd}: {suffix}\n"),
                "{args:?}: exact stderr mismatch"
            );
        }
        // Repeated --batch with an earlier malformed or zero value must still fail even when a valid --batch follows.
        for bad_batch_args in [
            vec![cmd, "--batch", "oops", "--batch", "1", "--out", out_s, MISSING],
            vec![cmd, "--batch=oops", "--batch=1", "--out", out_s, MISSING],
            vec![cmd, "--batch=oops", "--batch", "1", "--out", out_s, MISSING],
            vec![cmd, "--autotune", "--batch", "oops", "--batch", "1", "--out", out_s, MISSING],
            vec![cmd, "--autotune", "--batch=oops", "--batch=1", "--out", out_s, MISSING],
        ] {
            let (code, _, err) = run_code(&bad_batch_args);
            assert_eq!(code, Some(2), "{bad_batch_args:?}: expected exit 2, got {code:?}: {err}");
            assert!(
                err.contains("expected a non-negative integer, got \"oops\""),
                "{bad_batch_args:?}: missing numeric diagnostic: {err}"
            );
        }
        for zero_batch_args in [
            vec![cmd, "--batch", "0", "--batch", "1", "--out", out_s, MISSING],
            vec![cmd, "--batch=0", "--batch=1", "--out", out_s, MISSING],
        ] {
            let (code, _, err) = run_code(&zero_batch_args);
            assert_eq!(code, Some(2), "{zero_batch_args:?}: zero --batch before valid --batch must fail: {err}");
        }
    }

    // 3. DPO frozen lm_head refusal (new run, positive --checkpoint-layers or --autotune).
    for args in [
        vec!["dpo-train", "--checkpoint-layers", "1", "--train-lm-head", "--out", out_s, MISSING],
        vec!["dpo-train", "--checkpoint-layers=1", "--modules-to-save", "lm_head", "--out", out_s, MISSING],
        vec!["dpo-train", "--autotune", "--train-lm-head", "--out", out_s, MISSING],
    ] {
        let (code, _, err) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert_eq!(err, "dpo-train: selective activation checkpointing requires a frozen lm_head\n");
    }

    // 4. Header-only pre-mapping topology checks: unsupported model (including N=0), PLE/shared-KV
    //    Gemma 4 refusal, and --checkpoint-layers exceeding layer count.
    let qwen3_2l = work.join("qwen3_2l");
    write_tiny_hf_header(&qwen3_2l, "qwen3", 2, "");
    let qwen3_s = qwen3_2l.to_str().unwrap();

    let unsup_moe = work.join("unsup_moe");
    write_tiny_hf_header(&unsup_moe, "qwen3", 2, r#","num_experts":4"#);
    let unsup_s = unsup_moe.to_str().unwrap();

    let g4_ple = work.join("g4_ple");
    write_tiny_hf_header(
        &g4_ple,
        "gemma4_text",
        4,
        r#","hidden_size_per_layer_input":64,"num_kv_shared_layers":0"#,
    );
    let g4_ple_s = g4_ple.to_str().unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        // Unsupported model refuses even --checkpoint-layers 0 pre-mapping.
        for bad_model in [unsup_s, g4_ple_s] {
            let (code, _, err) = run_code(&[cmd, "--checkpoint-layers", "0", "--out", out_s, bad_model]);
            assert_eq!(code, Some(2), "{cmd} on {bad_model}: {err}");
            assert_eq!(err, format!("{cmd}: selective activation checkpointing is unsupported for this model\n"));
        }
        // --checkpoint-layers exceeding L (3 > 2) refuses pre-mapping.
        let (code, _, err) = run_code(&[cmd, "--checkpoint-layers", "3", "--out", out_s, qwen3_s]);
        assert_eq!(code, Some(2), "{cmd}: {err}");
        assert_eq!(err, format!("{cmd}: --checkpoint-layers exceeds the model layer count\n"));
    }

    // 5. Pre-mapping --resume validation beats missing model weights (legacy vs modern, DPO head).
    let legacy_ckpt = work.join("legacy_ckpt");
    build_tiny_ckpt(&legacy_ckpt, 2, None, false);
    let legacy_s = legacy_ckpt.to_str().unwrap();

    let modern_mask_ckpt = work.join("modern_mask_ckpt");
    build_tiny_ckpt(
        &modern_mask_ckpt,
        2,
        Some(SavedTrainPlan::Mask { ckpt_mask: vec![true, false] }),
        false,
    );
    let modern_mask_s = modern_mask_ckpt.to_str().unwrap();

    let modern_mask_1l_ckpt = work.join("modern_mask_1l_ckpt");
    build_tiny_ckpt(
        &modern_mask_1l_ckpt,
        1,
        Some(SavedTrainPlan::Mask { ckpt_mask: vec![true] }),
        false,
    );
    let modern_mask_1l_s = modern_mask_1l_ckpt.to_str().unwrap();

    let modern_dpo_head_ckpt = work.join("modern_dpo_head_ckpt");
    build_tiny_ckpt(
        &modern_dpo_head_ckpt,
        2,
        Some(SavedTrainPlan::Mask { ckpt_mask: vec![true, false] }),
        true,
    );
    let modern_dpo_head_s = modern_dpo_head_ckpt.to_str().unwrap();

    let modern_int0_ckpt = work.join("modern_int0_ckpt");
    build_tiny_ckpt(
        &modern_int0_ckpt,
        1,
        Some(SavedTrainPlan::Interval { checkpoint_every: 0 }),
        false,
    );
    let modern_int0_s = modern_int0_ckpt.to_str().unwrap();

    let modern_int1_ckpt = work.join("modern_int1_ckpt");
    build_tiny_ckpt(
        &modern_int1_ckpt,
        1,
        Some(SavedTrainPlan::Interval { checkpoint_every: 1 }),
        false,
    );
    let modern_int1_s = modern_int1_ckpt.to_str().unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        // Legacy checkpoint + --checkpoint-layers -> refuses pre-mapping before touching MISSING model!
        let (code, _, err) = run_code(&[cmd, "--resume", legacy_s, "--checkpoint-layers", "1", "--out", out_s, MISSING]);
        assert_eq!(code, Some(2), "{cmd} legacy resume: {err}");
        assert_eq!(err, format!("{cmd}: --checkpoint-layers requires a saved training plan on --resume\n"));

        // Simultaneous --checkpoint-every=0 --grad-checkpoint on Interval(0) checkpoint must fail
        // because --grad-checkpoint asserts Interval(1) independently!
        for extra in [
            vec!["--checkpoint-every", "0", "--grad-checkpoint"],
            vec!["--checkpoint-every=0", "--grad-checkpoint"],
        ] {
            let mut args = vec![cmd, "--resume", modern_int0_s, "--out", out_s, MISSING];
            args.extend(extra);
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {err}");
            assert_eq!(err, format!("{cmd}: CLI training settings do not match the saved training plan\n"));
        }

        // Modern checkpoint + mismatched --batch / --accum / --checkpoint-every / --grad-checkpoint / --checkpoint-layers
        for bad_flags in [
            vec!["--batch", "1"],
            vec!["--accum", "2"],
            vec!["--checkpoint-every", "1"],
            vec!["--grad-checkpoint"],
            vec!["--checkpoint-layers", "2"],
        ] {
            let mut args = vec![cmd, "--resume", modern_mask_s, "--out", out_s, MISSING];
            args.extend(bad_flags);
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {err}");
            assert_eq!(err, format!("{cmd}: CLI training settings do not match the saved training plan\n"));
        }
    }

    // DPO modern positive-mask resume with trainable lm_head refuses pre-mapping!
    let (code, _, err) = run_code(&["dpo-train", "--resume", modern_dpo_head_s, "--out", out_s, MISSING]);
    assert_eq!(code, Some(2), "dpo resume head: {err}");
    assert_eq!(err, "dpo-train: selective activation checkpointing requires a frozen lm_head\n");

    // 6. Detached --preflight-only --resume runs cleanly from metadata alone (zero weight mapping,
    //    zero training-cache syscalls even when XDG_CACHE_HOME points to a non-directory trap!).
    let tiny_model_dir = work.join("tiny_model_for_preflight");
    crate::write_tiny_model(&tiny_model_dir);
    let tiny_model_s = tiny_model_dir.to_str().unwrap();
    let poison_cache = work.join("poison_cache_file");
    fs::write(&poison_cache, b"not a directory").unwrap();
    let short_lora_data = work.join("short_lora.jsonl");
    let short_dpo_data = work.join("short_dpo.jsonl");
    fs::write(&short_lora_data, "{\"prompt\":\"hello\",\"response\":\"world\"}\n").unwrap();
    fs::write(&short_dpo_data, "{\"prompt\":\"ab\",\"chosen\":\"cdef\",\"rejected\":\"gh\"}\n").unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        let data_s = if cmd == "lora-train" {
            short_lora_data.to_str().unwrap()
        } else {
            short_dpo_data.to_str().unwrap()
        };
        // 1-layer model with 2-layer saved mask fails pre-mapping with exit 2.
        let (bad_code, _, bad_err) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_s, "--data", data_s, tiny_model_s],
        );
        assert_eq!(bad_code, Some(2), "{cmd} mismatched mask length must fail: {bad_err}");
        assert!(bad_err.contains("does not match model layer count"), "{cmd}: {bad_err}");

        // 1-layer model with matching 1-layer saved mask succeeds with detached preflight.
        let (code, _, err) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_1l_s, "--low-mem", "--data", data_s, tiny_model_s],
        );
        assert_eq!(code, Some(0), "{cmd} detached --preflight-only --resume failed: {err}");
        assert!(err.contains("preflight: estimated peak"), "{cmd} missing preflight report: {err}");
        // Static / --no-autotune / --no-tune-profile with poison_cache never touches cache!
        let (code2, _, err2) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--no-autotune", "--preflight-only", tiny_model_s],
        );
        assert_eq!(code2, Some(0), "{cmd} --no-autotune preflight failed: {err2}");
        assert!(!err2.contains("autotune:"), "static/--no-autotune must never touch autotune cache: {err2}");
        let (code3, _, err3) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--no-tune-profile", "--preflight-only", tiny_model_s],
        );
        assert_eq!(code3, Some(0), "{cmd} --no-tune-profile preflight failed: {err3}");
        assert!(!err3.contains("autotune:"), "--no-tune-profile must never touch autotune cache: {err3}");

        // Simultaneous matching --checkpoint-every 1 --grad-checkpoint on Interval(1) checkpoint succeeds.
        let (code4, _, err4) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_int1_s, "--checkpoint-every=1", "--grad-checkpoint", "--data", data_s, tiny_model_s],
        );
        assert_eq!(code4, Some(0), "{cmd} matching Interval(1) --checkpoint-every=1 --grad-checkpoint failed: {err4}");

        // Valid repeated --batch preserves the last occurrence (saved batch=2: 1 then 2 succeeds, 2 then 1 mismatches).
        let (code_b_ok, _, err_b_ok) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_1l_s, "--batch", "1", "--batch=2", "--data", data_s, tiny_model_s],
        );
        assert_eq!(code_b_ok, Some(0), "{cmd} valid repeated --batch preserving last value failed: {err_b_ok}");
        let (code_b_mis, _, err_b_mis) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_1l_s, "--batch=2", "--batch", "1", "--data", data_s, tiny_model_s],
        );
        assert_eq!(code_b_mis, Some(2), "{cmd} valid repeated --batch last=1 must mismatch saved batch=2: {err_b_mis}");
        assert_eq!(err_b_mis, format!("{cmd}: CLI training settings do not match the saved training plan\n"));
    }

    // 7. Detached --preflight-only --resume edge cases:
    //    (a) Legacy GGUF LoRA runs detached Phase B WITHOUT mapping weights & honors >512 external rows!
    //    (b) Non-selective modern interval bills non-zero activations (and refuses missing geometry).
    //    (c) Malformed dataset propagates error instead of falling back to 512.
    //    (d) Detached DPO never reads dpo_ref_meta.json (corrupt/unreadable sidecar still exits 0).
    let parse_peak_mib = |stderr: &str| -> f64 {
        // Format: `preflight: estimated peak X.XX GiB ...` or `activations Y.YY GiB`
        for tok in stderr.split_whitespace() {
            if let Ok(v) = tok.parse::<f64>()
                && stderr.contains(&format!("estimated peak {tok} GiB"))
            {
                return v * 1024.0;
            }
        }
        panic!("could not parse estimated peak from stderr: {stderr}");
    };

    // Build a header-valid GGUF with a real GPT-2 byte-level BPE tokenizer and intentionally tiny
    // dummy tensor bytes so `Gguf::open`/`load_model` would fail, proving detached preflight never
    // maps or loads weights!
    let gguf_path = work.join("detached_header_only.gguf");
    {
        use rustymetal::gguf::{ArrayValue, GgmlType, Value};
        use rustymetal::gguf_write::{GgufWriter, TensorSpec};
        let mut tok_strs = vec!["<unk>".to_string(), "Ġ".to_string()];
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!? ".chars() {
            tok_strs.push(if ch == ' ' { " ".to_string() } else { ch.to_string() });
        }
        let vocab = tok_strs.len();
        let md = vec![
            ("general.architecture".into(), Value::String("qwen3".into())),
            ("qwen3.block_count".into(), Value::U32(2)),
            ("qwen3.context_length".into(), Value::U32(4096)),
            ("qwen3.embedding_length".into(), Value::U32(256)),
            ("qwen3.feed_forward_length".into(), Value::U32(512)),
            ("qwen3.attention.head_count".into(), Value::U32(4)),
            ("qwen3.attention.head_count_kv".into(), Value::U32(4)),
            ("qwen3.attention.key_length".into(), Value::U32(64)),
            ("qwen3.vocab_size".into(), Value::U32(vocab as u32)),
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ];
        // Only token_embd.weight present (missing blk.0.* -> Gguf::load_model would immediately fail!).
        let spec = TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![256, vocab] };
        let f = fs::File::create(&gguf_path).unwrap();
        let mut w = GgufWriter::new(f, &md, vec![spec]).unwrap();
        w.write_tensor(&vec![0u8; 256 * vocab * 4]).unwrap();
        w.finish().unwrap();
    }
    let gguf_s = gguf_path.to_str().unwrap();

    let long_lora_data = work.join("long_lora.jsonl");
    let bad_lora_data = work.join("bad_lora.jsonl");
    let long_text = "a".repeat(2048);
    fs::write(&long_lora_data, format!("{{\"prompt\":\"{long_text}\",\"response\":\"{long_text}\"}}\n")).unwrap();
    fs::write(&bad_lora_data, "{not valid json\n").unwrap();

    let (code_g_short, _, err_g_short) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", legacy_s, "--data", short_lora_data.to_str().unwrap(), gguf_s],
    );
    assert_eq!(code_g_short, Some(0), "legacy GGUF LoRA detached resume failed: {err_g_short}");
    assert!(err_g_short.contains("preflight: estimated peak"), "missing preflight output: {err_g_short}");

    // Detached legacy LoRA GGUF resume with --save-merged must refuse with the pinned exit-2 diagnostic!
    let merged_dir = work.join("merged_refused");
    let (code_g_merged, _, err_g_merged) = run_with_cache_env(
        &poison_cache,
        &[
            "lora-train", "--cpu", "--preflight-only", "--resume", legacy_s,
            "--save-merged", merged_dir.to_str().unwrap(),
            "--data", short_lora_data.to_str().unwrap(), gguf_s,
        ],
    );
    assert_eq!(code_g_merged, Some(2), "legacy GGUF --preflight-only --resume --save-merged must exit 2: {err_g_merged}");
    assert_eq!(
        err_g_merged,
        "--save-merged requires a dense safetensors model directory (not a .gguf file)\n"
    );

    let (code_g_long, _, err_g_long) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", legacy_s, "--data", long_lora_data.to_str().unwrap(), gguf_s],
    );
    assert_eq!(code_g_long, Some(0), "legacy GGUF LoRA long-row detached resume failed: {err_g_long}");
    assert!(
        parse_peak_mib(&err_g_long) > parse_peak_mib(&err_g_short),
        "GGUF detached preflight must scale with >512 rows (short={err_g_short}, long={err_g_long})"
    );

    // Malformed dataset propagates error on both HF and GGUF detached preflight.
    for model_arg in [tiny_model_s, gguf_s] {
        let (code_bad, _, _) = run_with_cache_env(
            &poison_cache,
            &["lora-train", "--cpu", "--preflight-only", "--resume", modern_int0_s, "--data", bad_lora_data.to_str().unwrap(), model_arg],
        );
        assert_ne!(code_bad, Some(0), "malformed dataset must fail detached preflight on {model_arg}");
    }

    // HF external rows > 512 scale detached preflight peak above short rows.
    let (code_hf_short, _, err_hf_short) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", modern_int0_s, "--data", short_lora_data.to_str().unwrap(), tiny_model_s],
    );
    let (code_hf_long, _, err_hf_long) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", modern_int0_s, "--data", long_lora_data.to_str().unwrap(), tiny_model_s],
    );
    assert_eq!(code_hf_short, Some(0), "{err_hf_short}");
    assert_eq!(code_hf_long, Some(0), "{err_hf_long}");
    assert!(
        parse_peak_mib(&err_hf_long) > parse_peak_mib(&err_hf_short),
        "HF detached preflight must scale with >512 rows"
    );

    // Non-selective model (MoE) modern Interval(0) detached resume without mapping weights:
    // valid geometry bills non-zero conservative activations; missing intermediate_size refuses!
    let nonsel_dir = work.join("nonsel_moe_hf");
    fs::create_dir_all(&nonsel_dir).unwrap();
    fs::copy(tiny_model_dir.join("tokenizer.json"), nonsel_dir.join("tokenizer.json")).unwrap();
    fs::write(
        nonsel_dir.join("config.json"),
        r#"{"model_type":"qwen3","hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"intermediate_size":512,"vocab_size":64,"num_experts":4}"#,
    )
    .unwrap();
    // Bogus non-loadable safetensors bytes: weight_bytes works from file size, load_model would fail!
    fs::write(nonsel_dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();
    let (code_ns, _, err_ns) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", modern_int0_s, "--data", long_lora_data.to_str().unwrap(), nonsel_dir.to_str().unwrap()],
    );
    assert_eq!(code_ns, Some(0), "non-selective modern interval detached resume failed: {err_ns}");
    assert!(parse_peak_mib(&err_ns) > 10.0, "non-selective detached resume must bill non-zero activations: {err_ns}");

    let missing_geom_dir = work.join("missing_geom_hf");
    fs::create_dir_all(&missing_geom_dir).unwrap();
    fs::copy(tiny_model_dir.join("tokenizer.json"), missing_geom_dir.join("tokenizer.json")).unwrap();
    fs::write(missing_geom_dir.join("config.json"), r#"{"model_type":"unknown_arch","hidden_size":32,"num_hidden_layers":2,"vocab_size":64}"#).unwrap();
    fs::write(missing_geom_dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();
    let (code_mg, _, err_mg) = run_with_cache_env(
        &poison_cache,
        &["lora-train", "--cpu", "--preflight-only", "--resume", modern_int0_s, "--data", short_lora_data.to_str().unwrap(), missing_geom_dir.to_str().unwrap()],
    );
    assert_ne!(code_mg, Some(0), "missing geometry must refuse detached preflight instead of billing 0: {err_mg}");

    // Detached DPO must NOT touch dpo_ref_meta.json (even if it is corrupt or a directory!).
    let dpo_corrupt_ref = work.join("dpo_corrupt_ref_ckpt");
    build_tiny_ckpt(&dpo_corrupt_ref, 1, Some(SavedTrainPlan::Mask { ckpt_mask: vec![true] }), false);
    fs::create_dir_all(dpo_corrupt_ref.join("dpo_ref_meta.json")).unwrap();
    let (code_dpo_det, _, err_dpo_det) = run_with_cache_env(
        &poison_cache,
        &["dpo-train", "--cpu", "--preflight-only", "--resume", dpo_corrupt_ref.to_str().unwrap(), "--data", short_dpo_data.to_str().unwrap(), tiny_model_s],
    );
    assert_eq!(code_dpo_det, Some(0), "detached DPO must ignore unreadable dpo_ref_meta.json: {err_dpo_det}");
    let _ = TrainingCheckpointSchedule::Interval(0);
}
