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

    for cmd in ["lora-train", "dpo-train"] {
        // Legacy checkpoint + --checkpoint-layers -> refuses pre-mapping before touching MISSING model!
        let (code, _, err) = run_code(&[cmd, "--resume", legacy_s, "--checkpoint-layers", "1", "--out", out_s, MISSING]);
        assert_eq!(code, Some(2), "{cmd} legacy resume: {err}");
        assert_eq!(err, format!("{cmd}: --checkpoint-layers requires a saved training plan on --resume\n"));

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

    for cmd in ["lora-train", "dpo-train"] {
        // 1-layer model with 2-layer saved mask fails pre-mapping with exit 2.
        let (bad_code, _, bad_err) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_s, tiny_model_s],
        );
        assert_eq!(bad_code, Some(2), "{cmd} mismatched mask length must fail: {bad_err}");
        assert!(bad_err.contains("does not match model layer count"), "{cmd}: {bad_err}");

        // 1-layer model with matching 1-layer saved mask succeeds with detached preflight.
        let (code, _, err) = run_with_cache_env(
            &poison_cache,
            &[cmd, "--cpu", "--preflight-only", "--resume", modern_mask_1l_s, "--low-mem", tiny_model_s],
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
    }
    let _ = TrainingCheckpointSchedule::Interval(0);
}
