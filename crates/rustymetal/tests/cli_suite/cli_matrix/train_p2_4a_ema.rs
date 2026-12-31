#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Zero-weight CLI contract for `train-p2-4a-tail-ema` (`approved-spec.md` §1):
//! - `lora-train`, `dpo-train`, their binary aliases, and `--help` parity.
//! - Exact full `stderr` (`<command>: <suffix>\n`) and `exit 2` in space and `=` forms for all 7
//!   pinned EMA diagnostics (decay bounds/DAZ/rounds-to-1, start-step bounds/global-steps,
//!   start-step-requires-decay, legacy resume with decay/start, modern resume mismatches,
//!   bidirectional `--save-merged` overlap over `<out>/ema`, `<out>/step-NNNNNN/ema`, and
//!   `<out>/checkpoints/step-NNNNNN/ema` independent of `--save-every`, and invalid EMA state).
//! - Warm-start `--init-adapter`, metadata-only legacy & EMA `--preflight-only --resume`,
//!   CPU Exact, `--skip-preflight` invariant preservation, and zero training-cache syscalls.

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
};
use rustymetal::lora::{
    EMA_STATE_FILE, ERR_EMA_DECAY_RANGE, ERR_EMA_MERGE_OVERLAP, ERR_EMA_RESUME_MISMATCH,
    ERR_EMA_RESUME_WITHOUT_EMA, ERR_EMA_START_STEP_RANGE, ERR_EMA_START_STEP_REQUIRES_DECAY,
    EmaConfig, LoraAdapter, LoraConfig, LoraTrainer, TRAINER_STATE_FILE, err_resume_invalid_ema,
};
use rustymetal::nn::{Config, LlamaModel, Weights};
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

fn assert_exact_exit2(args: &[&str], expected_cmd: &str, expected_suffix: &str) {
    let (code, _, stderr) = run_code(args);
    let want = format!("{expected_cmd}: {expected_suffix}\n");
    assert_eq!(
        code,
        Some(2),
        "args={args:?}: expected exit 2, got {code:?}; stderr={stderr:?}"
    );
    assert_eq!(
        stderr, want,
        "args={args:?}: exact stderr mismatch\ngot:  {stderr:?}\nwant: {want:?}"
    );
}

fn assert_reaches_missing_model(args: &[&str], expected_cmd: &str) {
    let (code, _, stderr) = run_code(args);
    assert_ne!(code, Some(0), "args={args:?} unexpectedly succeeded");
    assert!(
        !stderr.contains(ERR_EMA_DECAY_RANGE)
            && !stderr.contains(ERR_EMA_START_STEP_RANGE)
            && !stderr.contains(ERR_EMA_START_STEP_REQUIRES_DECAY)
            && !stderr.contains(ERR_EMA_RESUME_WITHOUT_EMA)
            && !stderr.contains(ERR_EMA_RESUME_MISMATCH)
            && !stderr.contains(ERR_EMA_MERGE_OVERLAP)
            && !stderr.contains("--resume: invalid EMA state in"),
        "args={args:?} ({expected_cmd}) unexpectedly failed an EMA check: {stderr:?}"
    );
}

pub(super) fn build_tiny_ckpt(dir: &Path, total_steps: usize, ema: Option<EmaConfig>) {
    build_tiny_optimizer_ckpt(dir, total_steps, ema, false);
}

pub(super) fn build_tiny_optimizer_ckpt(dir: &Path, total_steps: usize, ema: Option<EmaConfig>, riemannion: bool) {
    let dev = Device::Cpu;
    let (v, d, inter, layers) = (64usize, 32usize, 64usize, 2usize);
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
    let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    let mut ad = LoraAdapter::new(&m, lcfg).unwrap();
    if riemannion {
        let params = ad.params().iter().map(|p| {
            let cols = p.shape()[1];
            let mut vals = vec![0.0; p.size()];
            for i in 0..p.shape()[0].min(cols) {
                vals[i * (cols + 1)] = 1.0;
            }
            Array::from_slice(&vals, p.shape(), dev).unwrap()
        }).collect();
        ad.set_params(params).unwrap();
    }
    ad.install_into(&mut m).unwrap();
    let mut tr = if riemannion {
        LoraTrainer::new_riemannion(&m, 1e-3, Default::default()).unwrap()
    } else {
        LoraTrainer::new(&m, 1e-3, 0.0).unwrap()
    };
    if let Some(ec) = ema {
        tr.enable_ema(&m, ec).unwrap();
    }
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
        batch: 1,
        accum: 1,
        next_example_idx: 0,
        dataset_len: 1,
        schedule: LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, total_steps).unwrap(),
        train_plan: Some(SavedTrainPlan::Interval { checkpoint_every: 0 }),
    };
    tr.save_checkpoint(dir, &m, &meta).unwrap();
}

pub(super) fn write_tiny_hf_header_model(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":256,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}"#;
    fs::write(dir.join("config.json"), cfg).unwrap();
    // Complete 256-byte GPT-2 ByteLevel vocab so built-in prompts (including spaces/punctuation/newlines) encode cleanly.
    let mut vocab_entries = Vec::with_capacity(256);
    let mut next_extra = 256u32;
    for b in 0u8..=255u8 {
        let ch = if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae {
            char::from(b)
        } else {
            let c = char::from_u32(next_extra).unwrap();
            next_extra += 1;
            c
        };
        let esc = match ch {
            '"' => r#"\""#.to_string(),
            '\\' => r#"\\"#.to_string(),
            other => other.to_string(),
        };
        vocab_entries.push(format!("\"{esc}\":{b}"));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    // Minimal 16-byte dummy file so estimate_weight_bytes succeeds without any tensor weight mapping.
    fs::write(dir.join("model.safetensors"), [0u8; 16]).unwrap();
}

pub(super) fn run_contract() {
    let work = TmpPath::dir("cli_p2_4a_ema", "root");
    let out_dir = work.join("out");
    let out_s = out_dir.to_str().unwrap();

    // 1. Help documents both flags on both trainers & aliases.
    for cmd in ["lora-train", "lora_train", "lora", "dpo-train", "dpo_train", "dpo"] {
        let (ok, stdout, stderr) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {stderr}");
        assert!(stdout.contains("--ema-decay"), "{cmd} --help missing --ema-decay");
        assert!(stdout.contains("--ema-start-step"), "{cmd} --help missing --ema-start-step");
    }

    // 2. Decay bounds (space & '=' forms, aliases, DAZ subnormal, rounds-to-1, endpoints, NaN/Inf/neg).
    let bad_decays = [
        "", "abc", "NaN", "inf", "-inf", "-0.5", "-0.0", "0", "0.0", "1", "1.0", "1.5",
        "1e-40",      // positive subnormal -> flushes to 0 under Exact DAZ
        "1e-45",      // smallest positive subnormal
        "0.99999999", // rounds to 1.0_f32
    ];
    for (alias, canon) in [
        ("lora-train", "lora-train"),
        ("lora_train", "lora-train"),
        ("lora", "lora-train"),
        ("dpo-train", "dpo-train"),
        ("dpo_train", "dpo-train"),
        ("dpo", "dpo-train"),
    ] {
        // Missing value at end of args and before another flag.
        assert_exact_exit2(&[alias, "--ema-decay"], canon, ERR_EMA_DECAY_RANGE);
        assert_exact_exit2(&[alias, "--ema-decay", "--out", out_s, MISSING], canon, ERR_EMA_DECAY_RANGE);
        assert_exact_exit2(&[alias, "--ema-start-step"], canon, ERR_EMA_START_STEP_RANGE);
        assert_exact_exit2(&[alias, "--ema-start-step", "--out", out_s, MISSING], canon, ERR_EMA_START_STEP_RANGE);
        for bad in bad_decays {
            assert_exact_exit2(
                &[alias, "--ema-decay", bad, "--out", out_s, MISSING],
                canon,
                ERR_EMA_DECAY_RANGE,
            );
            let eq = format!("--ema-decay={bad}");
            assert_exact_exit2(&[alias, &eq, "--out", out_s, MISSING], canon, ERR_EMA_DECAY_RANGE);
        }
    }

    // Valid extreme normal F32 boundaries: smallest normal & largest < 1.0 pass EMA validation.
    for cmd in ["lora-train", "dpo-train"] {
        for good in ["1.17549435e-38", "0.99999994", "0.999"] {
            assert_reaches_missing_model(&[cmd, "--ema-decay", good, "--cpu", "--out", out_s, MISSING], cmd);
            let eq = format!("--ema-decay={good}");
            assert_reaches_missing_model(&[cmd, &eq, "--cpu", "--out", out_s, MISSING], cmd);
        }
    }

    // 3. --ema-start-step bounds, global --steps vs --max-steps-this-run, and requires --ema-decay.
    for cmd in ["lora-train", "dpo-train"] {
        for bad_step in ["", "abc", "-1", "0", "1.5", "99999999999999999999999999"] {
            assert_exact_exit2(
                &[cmd, "--ema-decay", "0.99", "--ema-start-step", bad_step, "--out", out_s, MISSING],
                cmd,
                ERR_EMA_START_STEP_RANGE,
            );
            let eq = format!("--ema-start-step={bad_step}");
            assert_exact_exit2(
                &[cmd, "--ema-decay=0.99", &eq, "--out", out_s, MISSING],
                cmd,
                ERR_EMA_START_STEP_RANGE,
            );
        }
        // N > global --steps (including late --steps)
        assert_exact_exit2(
            &[cmd, "--ema-decay", "0.99", "--ema-start-step", "11", "--steps", "10", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_START_STEP_RANGE,
        );
        // N == global --steps despite smaller --max-steps-this-run -> allowed!
        assert_reaches_missing_model(
            &[cmd, "--ema-decay", "0.99", "--ema-start-step", "10", "--steps", "10", "--max-steps-this-run", "2", "--out", out_s, MISSING],
            cmd,
        );
        // --ema-start-step without --ema-decay on fresh run
        assert_exact_exit2(
            &[cmd, "--ema-start-step", "2", "--steps", "10", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_START_STEP_REQUIRES_DECAY,
        );
        assert_exact_exit2(
            &[cmd, "--ema-start-step=2", "--steps", "10", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_START_STEP_REQUIRES_DECAY,
        );
    }

    // 4. Resume fixtures: legacy (no EMA) and modern (EMA decay=0.99, start_step=3, total_steps=10).
    let legacy_ckpt = work.join("ckpt_legacy");
    let ema_ckpt = work.join("ckpt_ema");
    build_tiny_ckpt(&legacy_ckpt, 10, None);
    build_tiny_ckpt(&ema_ckpt, 10, Some(EmaConfig::new(0.99, 3).unwrap()));
    let legacy_s = legacy_ckpt.to_str().unwrap();
    let ema_s = ema_ckpt.to_str().unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        // Legacy resume with explicit --ema-decay -> dedicated error (before missing model)
        assert_exact_exit2(
            &[cmd, "--resume", legacy_s, "--ema-decay", "0.99", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_RESUME_WITHOUT_EMA,
        );
        // Legacy resume with explicit --ema-start-step alone -> requires --ema-decay
        assert_exact_exit2(
            &[cmd, "--resume", legacy_s, "--ema-start-step", "3", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_START_STEP_REQUIRES_DECAY,
        );
        // Modern EMA resume: omitted flags inherit cleanly (reaches missing model)
        assert_reaches_missing_model(&[cmd, "--resume", ema_s, "--out", out_s, MISSING], cmd);
        // Modern EMA resume: matching explicit decay alone, start alone, or both -> pass
        assert_reaches_missing_model(&[cmd, "--resume", ema_s, "--ema-decay=0.99", "--out", out_s, MISSING], cmd);
        assert_reaches_missing_model(&[cmd, "--resume", ema_s, "--ema-start-step=3", "--out", out_s, MISSING], cmd);
        assert_reaches_missing_model(&[cmd, "--resume", ema_s, "--ema-decay", "0.99", "--ema-start-step", "3", "--out", out_s, MISSING], cmd);
        // Modern EMA resume: mismatched decay or mismatched start_step -> mismatch error
        assert_exact_exit2(
            &[cmd, "--resume", ema_s, "--ema-decay", "0.95", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_RESUME_MISMATCH,
        );
        assert_exact_exit2(
            &[cmd, "--resume", ema_s, "--ema-start-step", "4", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_RESUME_MISMATCH,
        );
        // Modern EMA resume: start_step > inherited total_steps (10) -> range error
        assert_exact_exit2(
            &[cmd, "--resume", ema_s, "--ema-start-step", "11", "--out", out_s, MISSING],
            cmd,
            ERR_EMA_START_STEP_RANGE,
        );
        // Warm-start (--init-adapter) ignores EMA sidecar and uses fresh settings
        let warm_flags: Vec<&str> = if cmd == "dpo-train" {
            vec![cmd, "--init-adapter", ema_s, "--allow-base-ref", "--ema-decay", "0.95", "--ema-start-step", "5", "--steps", "10", "--out", out_s, MISSING]
        } else {
            vec![cmd, "--init-adapter", ema_s, "--ema-decay", "0.95", "--ema-start-step", "5", "--steps", "10", "--out", out_s, MISSING]
        };
        assert_reaches_missing_model(&warm_flags, cmd);
    }

    // 5. Corrupt / missing / malformed EMA state on --resume fails pre-mapping with exact string.
    let copy_ckpt = |src: &Path, dst: &Path| {
        fs::create_dir_all(dst).unwrap();
        for ent in fs::read_dir(src).unwrap() {
            let ent = ent.unwrap();
            if ent.file_type().unwrap().is_file() {
                fs::copy(ent.path(), dst.join(ent.file_name())).unwrap();
            }
        }
    };
    let bad_missing = work.join("bad_ema_missing");
    copy_ckpt(&ema_ckpt, &bad_missing);
    fs::remove_file(bad_missing.join(EMA_STATE_FILE)).unwrap();

    let bad_corrupt = work.join("bad_ema_corrupt");
    copy_ckpt(&ema_ckpt, &bad_corrupt);
    let mut raw = fs::read(bad_corrupt.join(EMA_STATE_FILE)).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xff;
    fs::write(bad_corrupt.join(EMA_STATE_FILE), &raw).unwrap();

    let bad_json = work.join("bad_ema_json");
    copy_ckpt(&ema_ckpt, &bad_json);
    let state_txt = fs::read_to_string(bad_json.join(TRAINER_STATE_FILE)).unwrap();
    let mut_txt = state_txt.replace("\"updates\":0", "\"updates\":99");
    assert_ne!(mut_txt, state_txt);
    fs::write(bad_json.join(TRAINER_STATE_FILE), &mut_txt).unwrap();

    let bad_stripped = work.join("bad_ema_stripped");
    copy_ckpt(&ema_ckpt, &bad_stripped);
    let stripped_txt: String = state_txt
        .lines()
        .filter(|l| !l.contains("\"ema\":"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(bad_stripped.join(TRAINER_STATE_FILE), &stripped_txt).unwrap();

    for bad_dir in [&bad_missing, &bad_corrupt, &bad_json, &bad_stripped] {
        let bs = bad_dir.to_str().unwrap();
        let want_suffix = err_resume_invalid_ema(bad_dir);
        for cmd in ["lora-train", "dpo-train"] {
            assert_exact_exit2(&[cmd, "--resume", bs, "--out", out_s, MISSING], cmd, &want_suffix);
            assert_exact_exit2(
                &[cmd, "--resume", bs, "--preflight-only", MISSING],
                cmd,
                &want_suffix,
            );
        }
    }

    // 6. --save-merged overlap checks (direct, parent/child, symlink, both periodic layouts,
    //    retained step-000006/ema independent of --save-every, --skip-preflight, ema-other control).
    let ov_out = work.join("overlap_out");
    let ov_ret_flat = ov_out.join("step-000006/ema");
    let ov_ret_ckpt = ov_out.join("checkpoints/step-000006/ema");
    fs::create_dir_all(&ov_ret_flat).unwrap();
    fs::create_dir_all(&ov_ret_ckpt).unwrap();
    let ov_s = ov_out.to_str().unwrap();

    #[cfg(unix)]
    let sym_to_ema = {
        let s = work.join("sym_ema");
        std::os::unix::fs::symlink(ov_out.join("ema"), &s).unwrap();
        s
    };

    let overlap_targets = [
        ov_out.clone(),
        work.to_path_buf(),
        ov_out.join("ema"),
        ov_out.join("ema/sub"),
        ov_out.join("checkpoints"),
        ov_out.join("checkpoints/step-000006"),
        ov_out.join("checkpoints/step-000006/ema"),
        ov_out.join("checkpoints/step-000006/ema/nested"),
        ov_out.join("step-000006"),
        ov_out.join("step-000006/ema"),
        ov_out.join("step-000006/ema/nested"),
    ];
    for cmd in ["lora-train", "dpo-train"] {
        for target in &overlap_targets {
            let ts = target.to_str().unwrap();
            // Fresh EMA run with --skip-preflight (no --save-every)
            assert_exact_exit2(
                &[cmd, "--ema-decay", "0.99", "--skip-preflight", "--out", ov_s, "--save-merged", ts, MISSING],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
            // Resumed EMA run with retained step-000006/ema, WITHOUT --save-every
            assert_exact_exit2(
                &[cmd, "--resume", ema_s, "--skip-preflight", "--out", ov_s, "--save-merged", ts, MISSING],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
            // Resumed EMA run with retained step-000006/ema, WITH changed --save-every 5
            assert_exact_exit2(
                &[cmd, "--resume", ema_s, "--save-every", "5", "--skip-preflight", "--out", ov_s, "--save-merged", ts, MISSING],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
        }
        #[cfg(unix)]
        {
            let sym_s = sym_to_ema.to_str().unwrap();
            let sym_sub = sym_to_ema.join("sub");
            assert_exact_exit2(
                &[cmd, "--ema-decay", "0.99", "--out", ov_s, "--save-merged", sym_s, MISSING],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
            assert_exact_exit2(
                &[cmd, "--ema-decay", "0.99", "--out", ov_s, "--save-merged", sym_sub.to_str().unwrap(), MISSING],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
        }
        // Non-overlap controls (`ema-other` siblings) MUST reach missing-model failure.
        for ok_target in [
            ov_out.join("ema-other"),
            ov_out.join("step-000006/ema-other"),
            ov_out.join("checkpoints/step-000006/ema-other"),
        ] {
            let ts = ok_target.to_str().unwrap();
            assert_reaches_missing_model(
                &[cmd, "--resume", ema_s, "--skip-preflight", "--out", ov_s, "--save-merged", ts, MISSING],
                cmd,
            );
            assert_reaches_missing_model(
                &[cmd, "--resume", ema_s, "--save-every", "5", "--skip-preflight", "--out", ov_s, "--save-merged", ts, MISSING],
                cmd,
            );
        }
    }

    // 7. Preflight-only admission (metadata-only legacy & manifest+sidecar EMA) creates no output
    //    and performs zero training-cache syscalls.
    let hf_model = work.join("hf_header_model");
    write_tiny_hf_header_model(&hf_model);
    let hf_s = hf_model.to_str().unwrap();

    // Manifest-only legacy fixture (only trainer_state.json)
    let legacy_meta_only = work.join("legacy_meta_only");
    fs::create_dir_all(&legacy_meta_only).unwrap();
    fs::copy(
        legacy_ckpt.join(TRAINER_STATE_FILE),
        legacy_meta_only.join(TRAINER_STATE_FILE),
    )
    .unwrap();
    // Manifest + EMA sidecar fixture (no live adapter or optimizer tensors)
    let ema_meta_sidecar = work.join("ema_meta_sidecar");
    fs::create_dir_all(&ema_meta_sidecar).unwrap();
    fs::copy(
        ema_ckpt.join(TRAINER_STATE_FILE),
        ema_meta_sidecar.join(TRAINER_STATE_FILE),
    )
    .unwrap();
    fs::copy(
        ema_ckpt.join(EMA_STATE_FILE),
        ema_meta_sidecar.join(EMA_STATE_FILE),
    )
    .unwrap();

    let xdg_cache = work.join("xdg_cache");
    let no_out = work.join("never_created_out");
    let no_out_s = no_out.to_str().unwrap();
    for cmd in ["lora-train", "dpo-train"] {
        for rdir in [&legacy_meta_only, &ema_meta_sidecar] {
            let (code, _, stderr) = run_with_cache_env(
                &xdg_cache,
                &[cmd, "--preflight-only", "--cpu", "--out", no_out_s, "--resume", rdir.to_str().unwrap(), hf_s],
            );
            assert_eq!(code, Some(0), "{cmd} preflight-only resume {} failed: {stderr}", rdir.display());
        }
        let (code, _, stderr) = run_with_cache_env(
            &xdg_cache,
            &[cmd, "--preflight-only", "--cpu", "--raw", "--out", no_out_s, "--ema-decay", "0.99", hf_s],
        );
        assert_eq!(code, Some(0), "{cmd} fresh preflight-only EMA failed: {stderr}");
        // Out-of-range `--layers` must fail closed during detached EMA preflight.
        let (bad_code, _, bad_err) = run_with_cache_env(
            &xdg_cache,
            &[cmd, "--preflight-only", "--cpu", "--raw", "--ema-decay", "0.99", "--layers", "99", hf_s],
        );
        assert_eq!(bad_code, Some(2), "{cmd} out-of-range --layers preflight must exit 2: {bad_err}");
    }

    // 8. 257+ canonical retained step directories must NOT cause a false `--save-merged` overlap
    //    refusal on a disjoint merge target (while symlinked step-000260/ema -> target IS refused).
    let many_out = work.join("many_steps_out");
    let many_ckpts = many_out.join("checkpoints");
    fs::create_dir_all(&many_ckpts).unwrap();
    for step in 1..=260usize {
        fs::create_dir_all(many_ckpts.join(format!("step-{step:06}")).join("ema")).unwrap();
    }
    let disjoint_merge = work.join("disjoint_merged_target");
    for cmd in ["lora-train", "dpo-train"] {
        assert_reaches_missing_model(
            &[
                cmd,
                "--ema-decay",
                "0.99",
                "--out",
                many_out.to_str().unwrap(),
                "--save-merged",
                disjoint_merge.to_str().unwrap(),
                MISSING,
            ],
            cmd,
        );
    }
    #[cfg(unix)]
    {
        let ext_target = work.join("external_step260_ema");
        fs::create_dir_all(&ext_target).unwrap();
        let step261_ema = many_ckpts.join("step-000261").join("ema");
        fs::create_dir_all(step261_ema.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&ext_target, &step261_ema).unwrap();
        for cmd in ["lora-train", "dpo-train"] {
            assert_exact_exit2(
                &[
                    cmd,
                    "--ema-decay",
                    "0.99",
                    "--out",
                    many_out.to_str().unwrap(),
                    "--save-merged",
                    ext_target.to_str().unwrap(),
                    MISSING,
                ],
                cmd,
                ERR_EMA_MERGE_OVERLAP,
            );
        }

        // Redirected `<out>/checkpoints` symlink container holding an ordinary retained
        // `step-000002/ema` dir (neither step nor ema is a symlink) must still be protected on
        // BOTH trainers (including with periodic saving off), while `ema-other` stays allowed.
        let redir_out = work.join("redir_ckpts_out");
        let ext_ckpts = work.join("external_ckpts_container");
        fs::create_dir_all(&redir_out).unwrap();
        fs::create_dir_all(ext_ckpts.join("step-000002/ema")).unwrap();
        std::os::unix::fs::symlink(&ext_ckpts, redir_out.join("checkpoints")).unwrap();
        let redir_out_s = redir_out.to_str().unwrap();
        for cmd in ["lora-train", "dpo-train"] {
            for bad in [
                ext_ckpts.clone(),
                ext_ckpts.join("step-000002"),
                ext_ckpts.join("step-000002/ema"),
                ext_ckpts.join("step-000002/ema/nested"),
            ] {
                assert_exact_exit2(
                    &[
                        cmd,
                        "--ema-decay",
                        "0.99",
                        "--skip-preflight",
                        "--out",
                        redir_out_s,
                        "--save-merged",
                        bad.to_str().unwrap(),
                        MISSING,
                    ],
                    cmd,
                    ERR_EMA_MERGE_OVERLAP,
                );
            }
            assert_reaches_missing_model(
                &[
                    cmd,
                    "--ema-decay",
                    "0.99",
                    "--skip-preflight",
                    "--out",
                    redir_out_s,
                    "--save-merged",
                    ext_ckpts.join("step-000002/ema-other").to_str().unwrap(),
                    MISSING,
                ],
                cmd,
            );
        }
    }

    // 9. Fresh & warm-start GGUF EMA `--preflight-only` runs detached Phase B without loading
    //    or mapping weights (header-only GGUF missing blk.0.* would fail Gguf::load_model!).
    let gguf_hdr_only = work.join("detached_ema_header_only.gguf");
    {
        use rustymetal::gguf::{ArrayValue, GgmlType, Value};
        use rustymetal::gguf_write::{GgufWriter, TensorSpec};
        let mut tok_strs = vec!["<unk>".to_string(), "Ġ".to_string()];
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-:'\n ".chars() {
            let s = match ch {
                ' ' => "Ġ".to_string(),
                '\n' => "Ċ".to_string(),
                _ => ch.to_string(),
            };
            if !tok_strs.contains(&s) {
                tok_strs.push(s);
            }
        }
        let vocab = tok_strs.len();
        let md = vec![
            ("general.architecture".into(), Value::String("qwen3".into())),
            ("qwen3.block_count".into(), Value::U32(2)),
            ("qwen3.context_length".into(), Value::U32(1024)),
            ("qwen3.embedding_length".into(), Value::U32(32)),
            ("qwen3.feed_forward_length".into(), Value::U32(64)),
            ("qwen3.attention.head_count".into(), Value::U32(2)),
            ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
            ("qwen3.attention.key_length".into(), Value::U32(16)),
            ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("qwen3.vocab_size".into(), Value::U32(vocab as u32)),
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs.clone()))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ];
        let spec = TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![32, vocab] };
        let f = fs::File::create(&gguf_hdr_only).unwrap();
        let mut w = GgufWriter::new(f, &md, vec![spec]).unwrap();
        w.write_tensor(&vec![0u8; 32 * vocab * 4]).unwrap();
        w.finish().unwrap();

        // 9b. Whole-path LoRA GGUF + `--wsp-patch` detached EMA preflight performs zero mappings
        //     (synthetic header-only Qwen4 GGUF + JSON patch: CLI exits 0 & in-process maps == 0).
        let q4_wsp_gguf = work.join("qwen4_wsp_detached.gguf");
        let q4_md = vec![
            ("general.architecture".into(), Value::String("qwen4exp".into())),
            ("qwen4exp.block_count".into(), Value::U32(1)),
            ("qwen4exp.embedding_length".into(), Value::U32(32)),
            ("qwen4exp.vocab_size".into(), Value::U32(vocab as u32)),
            ("qwen4exp.attention.head_count".into(), Value::U32(2)),
            ("qwen4exp.attention.head_count_kv".into(), Value::U32(2)),
            ("qwen4exp.attention.key_length".into(), Value::U32(16)),
            ("qwen4exp.attention.value_length".into(), Value::U32(16)),
            ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("qwen4exp.rope.dimension_count".into(), Value::U32(16)),
            ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
            ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true]))),
            ("qwen4exp.ssm.conv_kernel".into(), Value::U32(4)),
            ("qwen4exp.ssm.state_size".into(), Value::U32(16)),
            ("qwen4exp.ssm.group_count".into(), Value::U32(2)),
            ("qwen4exp.ssm.time_step_rank".into(), Value::U32(2)),
            ("qwen4exp.ssm.inner_size".into(), Value::U32(32)),
            ("qwen4exp.expert_count".into(), Value::U32(2)),
            ("qwen4exp.expert_used_count".into(), Value::U32(1)),
            ("qwen4exp.expert_feed_forward_length".into(), Value::U32(64)),
            ("qwen4exp.expert_shared_feed_forward_length".into(), Value::U32(64)),
            ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
            ("qwen4exp.hyper_connection.count".into(), Value::U32(2)),
            ("qwen4exp.hyper_connection.low_rank".into(), Value::U32(8)),
            ("qwen4exp.attention.indexer.head_count".into(), Value::U32(2)),
            ("qwen4exp.attention.indexer.key_length".into(), Value::U32(16)),
            ("qwen4exp.attention.indexer.top_k".into(), Value::U32(4)),
            ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0]))),
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ];
        let q4_specs = vec![
            TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![32, vocab] },
            TensorSpec { name: "blk.0.ssm_a".into(), ty: GgmlType::F32, dims: vec![2] },
        ];
        let fq = fs::File::create(&q4_wsp_gguf).unwrap();
        let mut wq = GgufWriter::new(fq, &q4_md, q4_specs).unwrap();
        wq.write_tensor(&vec![0u8; 32 * vocab * 4]).unwrap();
        wq.write_tensor(&[0u8; 2 * 4]).unwrap();
        wq.finish().unwrap();

        let patch_json = work.join("dummy_wsp_patch.json");
        fs::write(&patch_json, "{}\n").unwrap();

        let maps_before = rustymetal::weight_file_mappings_created();
        crate::checkpoint_cli::lora_train::run_cli(vec![
            "--preflight-only".into(), "--cpu".into(), "--raw".into(),
            "--targets".into(), "in_proj_qkv".into(),
            "--ema-decay".into(), "0.99".into(), "--grad-checkpoint".into(),
            "--wsp-patch".into(), patch_json.to_str().unwrap().into(),
            "--out".into(), no_out_s.into(), q4_wsp_gguf.to_str().unwrap().into(),
        ])
        .expect("lora-train GGUF + --wsp-patch detached EMA preflight entry point failed");
        assert_eq!(
            rustymetal::weight_file_mappings_created(),
            maps_before,
            "lora-train GGUF + --wsp-patch full preflight entry point MUST create 0 mappings"
        );
        let (code_q4, _, stderr_q4) = run_with_cache_env(
            &xdg_cache,
            &[
                "lora-train", "--preflight-only", "--cpu", "--raw",
                "--targets", "in_proj_qkv",
                "--ema-decay", "0.99", "--grad-checkpoint",
                "--wsp-patch", patch_json.to_str().unwrap(),
                "--out", no_out_s, q4_wsp_gguf.to_str().unwrap(),
            ],
        );
        assert_eq!(code_q4, Some(0), "lora-train GGUF + --wsp-patch subprocess failed:\n{stderr_q4}");

        // 9c. Non-EMA `lora-train --preflight-only --cpu --skip-preflight` on a structurally valid
        //     GGUF missing a required decoder key (`qwen3.attention.head_count`) must refuse.
        let bad_cfg_gguf = work.join("qwen3_missing_head_count.gguf");
        let bad_md: Vec<_> = md
            .iter()
            .filter(|(k, _)| k != "qwen3.attention.head_count")
            .cloned()
            .collect();
        let bad_spec = TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![32, vocab] };
        let mut wb = GgufWriter::new(fs::File::create(&bad_cfg_gguf).unwrap(), &bad_md, vec![bad_spec]).unwrap();
        wb.write_tensor(&vec![0u8; 32 * vocab * 4]).unwrap();
        wb.finish().unwrap();
        let (code_bad, _, stderr_bad) = run_with_cache_env(
            &xdg_cache,
            &["lora-train", "--preflight-only", "--cpu", "--skip-preflight", bad_cfg_gguf.to_str().unwrap()],
        );
        assert_ne!(code_bad, Some(0), "missing decoder metadata key must fail non-EMA preflight");
        assert!(
            stderr_bad.contains("qwen3.attention.head_count"),
            "expected missing decoder key diagnostic, got:\n{stderr_bad}"
        );
    }
    let gguf_s = gguf_hdr_only.to_str().unwrap();
    for cmd in ["lora-train", "dpo-train"] {
        let (code, _, stderr) = run_with_cache_env(
            &xdg_cache,
            &[cmd, "--preflight-only", "--cpu", "--raw", "--ema-decay", "0.99", "--out", no_out_s, gguf_s],
        );
        assert_eq!(code, Some(0), "{cmd} detached GGUF fresh EMA preflight failed: {stderr}");
        let warm_args: Vec<&str> = if cmd == "dpo-train" {
            vec![
                cmd, "--preflight-only", "--cpu", "--raw", "--ema-decay", "0.99",
                "--init-adapter", legacy_ckpt.to_str().unwrap(), "--allow-base-ref",
                "--out", no_out_s, gguf_s,
            ]
        } else {
            vec![
                cmd, "--preflight-only", "--cpu", "--raw", "--ema-decay", "0.99",
                "--init-adapter", legacy_ckpt.to_str().unwrap(),
                "--out", no_out_s, gguf_s,
            ]
        };
        let (code_w, _, stderr_w) = run_with_cache_env(&xdg_cache, &warm_args);
        assert_eq!(code_w, Some(0), "{cmd} detached GGUF warm EMA preflight failed: {stderr_w}");
    }

    assert!(!no_out.exists(), "preflight-only must not create output dirs");
    assert!(
        !xdg_cache.exists(),
        "preflight-only/resume must perform zero training-cache syscalls"
    );
}
