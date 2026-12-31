#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Zero-weight CLI contract for `train-p2-4c-op-level-sac` (`approved-spec.md` §1 & §3):
//! - Both `lora-train` and `dpo-train`: `--help` coverage, exact `exit 2` and full `stderr`
//!   (`<cmd>: <suffix>\n`) for all 5 pinned diagnostics across both argument orders.
//! - `--sac=false`/`true`/empty and `--sac false`/`true`, repeated `--sac --sac`, `--low-mem`,
//!   `--no-autotune`, `--no-tune-profile`, `--mem-budget 1G` probe dependency.
//! - Bounded manifest-only `--resume` (legacy, Interval, Mask, Sac): inheritance, mismatch
//!   precedence over inherited-SAC probe conflict, explicit `--sac` on legacy refusal.
//! - Pre-mapping HF/GGUF header eligibility (dense Llama/Qwen2/Qwen3 admit; MoE/Gemma 4/Inkling 2/
//!   Qwen4/LinearAttn/output-gate/Mistral/offload refusal), loaded topology mismatch,
//!   `--skip-preflight` invariant preservation, and zero-mmap/zero-probe/zero-output/zero-cache
//!   `--preflight-only` billing on both HF and GGUF fixtures.

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::checkpoint::{
    SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
    peek_trainer_state,
};
use rustymetal::lora::train_probe::{
    ERR_SAC_CONFLICT, ERR_SAC_NO_VALUE, detached_resume_need, headers::inspect_train_header,
    resolve_detached_checkpoint_schedule, run_detached_fresh_plan_preflight,
};
use rustymetal::lora::{
    LoraAdapter, LoraConfig, LoraTrainer, estimate_ema_footprint_from_headers_with_plan,
};
use rustymetal::nn::{
    Config, ERR_SAC_UNSUPPORTED_MODEL, LlamaModel, SacDecoderFamily, TrainingCheckpointSchedule,
    Weights,
};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::preflight::probe_cpu;
use rustymetal::{Array, Device, Dtype, json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

const ERR_SAC_LEGACY_RESUME: &str = "--sac requires a saved SAC training plan on --resume";
const ERR_PLAN_MISMATCH: &str = "CLI training settings do not match the saved training plan";

fn assert_exact_exit2(args: &[&str], cmd: &str, suffix: &str) {
    let (code, _, stderr) = run_code(args);
    let want = format!("{cmd}: {suffix}\n");
    assert_eq!(code, Some(2), "args={args:?}: expected exit 2, got {code:?}; stderr={stderr:?}");
    assert_eq!(stderr, want, "args={args:?}: exact stderr mismatch\ngot:  {stderr:?}\nwant: {want:?}");
}

fn assert_reaches_past_sac_checks(args: &[&str], cmd: &str) {
    let (code, _, stderr) = run_code(args);
    assert_ne!(code, Some(0), "args={args:?} unexpectedly succeeded");
    for forbidden in [
        ERR_SAC_NO_VALUE,
        ERR_SAC_CONFLICT,
        ERR_SAC_LEGACY_RESUME,
        ERR_PLAN_MISMATCH,
        ERR_SAC_UNSUPPORTED_MODEL,
    ] {
        assert!(
            !stderr.contains(forbidden),
            "args={args:?} ({cmd}) unexpectedly failed SAC check {forbidden:?}: {stderr:?}"
        );
    }
}

fn run_with_poison_cache(poison_cache: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args)
        .env("XDG_CACHE_HOME", poison_cache)
        .output()
        .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_bytelevel_tokenizer(dir: &Path) {
    let mut vocab = Vec::with_capacity(256);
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
        vocab.push(format!("\"{esc}\":{b}"));
    }
    let tok = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok).unwrap();
}

fn write_hf_header(dir: &Path, model_type: &str, extra_fields: &str) {
    fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{"model_type":"{model_type}","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":256,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0{extra_fields}}}"#
    );
    fs::write(dir.join("config.json"), cfg).unwrap();
    write_bytelevel_tokenizer(dir);
    // Bogus 16-byte safetensors stub: fails immediately if anything tries to mmap/load weights!
    fs::write(dir.join("model.safetensors"), b"NOT_SAFETENSORS!").unwrap();
}

fn write_gguf_header(path: &Path, arch: &str, extra_md: Vec<(String, Value)>, extra_tensors: Vec<&str>) {
    let mut toks = Vec::with_capacity(256);
    let mut next_extra = 256u32;
    for b in 0u8..=255u8 {
        let ch = if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae {
            char::from(b)
        } else {
            let c = char::from_u32(next_extra).unwrap();
            next_extra += 1;
            c
        };
        toks.push(ch.to_string());
    }
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(2)),
        (format!("{arch}.context_length"), Value::U32(1024)),
        (format!("{arch}.embedding_length"), Value::U32(32)),
        (format!("{arch}.feed_forward_length"), Value::U32(64)),
        (format!("{arch}.attention.head_count"), Value::U32(2)),
        (format!("{arch}.attention.head_count_kv"), Value::U32(2)),
        (format!("{arch}.attention.key_length"), Value::U32(16)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{arch}.vocab_size"), Value::U32(256)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    md.extend(extra_md);
    let mut specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![32, 32] }];
    let extra_count = extra_tensors.len();
    for name in extra_tensors {
        specs.push(TensorSpec { name: name.into(), ty: GgmlType::F32, dims: vec![32] });
    }
    let f = fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    w.write_tensor(&vec![0u8; 32 * 32 * 4]).unwrap();
    for _ in 0..extra_count {
        w.write_tensor(&[0u8; 32 * 4]).unwrap();
    }
    w.finish().unwrap();
}

fn build_ckpt(dir: &Path, plan: Option<SavedTrainPlan>) {
    let dev = Device::Cpu;
    let (v, d, inter, layers) = (64usize, 32usize, 64usize, 2usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(name, Array::from_slice(&vec![val; n], shape, dev).unwrap().astype(Dtype::BF16));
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
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev)
        .unwrap()
        .with_sac_family(SacDecoderFamily::Qwen3);
    LoraAdapter::new(&m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    if let Some(ref p) = plan {
        m.apply_checkpoint_schedule(p.to_schedule()).unwrap();
    }
    let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let (bm, tk) = in_memory_model_sha256(&m).unwrap();
    let ex = vec![(vec![1u32, 2, 3, 4], vec![false, false, true, true])];
    let ds = dataset_sha256(&ex, true, false, 0, ChatDelimiters::raw());
    let meta = TrainerCheckpointMeta {
        base_model_sha256: bm,
        tokenizer_sha256: tk,
        dataset_sha256: ds,
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 1,
        next_example_idx: 0,
        dataset_len: 1,
        schedule: LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 5).unwrap(),
        train_plan: plan,
    };
    tr.save_checkpoint(dir, &m, &meta).unwrap();
}

pub(super) fn run_contract() {
    let work = TmpPath::dir("cli_p2_4c_sac", "root");
    let out_dir = work.join("canary_out");
    let out_s = out_dir.to_str().unwrap();
    let poison_cache = work.join("poison_cache_file");
    fs::write(&poison_cache, b"not-a-directory").unwrap();

    // 1. Both trainers document `--sac` in `--help`.
    for cmd in ["lora-train", "dpo-train"] {
        let (ok, stdout, stderr) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {stderr}");
        assert!(stdout.contains("--sac"), "{cmd} --help missing --sac");
    }

    // 2. Value-taking forms (`--sac=false`, `--sac=true`, `--sac=`, `--sac false`, `--sac true`)
    //    and all 5 explicit conflicts (including explicit `0`s) in BOTH argument orders.
    for cmd in ["lora-train", "dpo-train"] {
        for bad in [
            vec![cmd, "--sac=false", "--out", out_s, MISSING],
            vec![cmd, "--sac=true", "--out", out_s, MISSING],
            vec![cmd, "--sac=", "--out", out_s, MISSING],
            vec![cmd, "--sac", "false", "--out", out_s, MISSING],
            vec![cmd, "--sac", "true", "--out", out_s, MISSING],
            vec![cmd, "--sac", "FALSE", "--out", out_s, MISSING],
            vec![cmd, "--sac", "True", "--out", out_s, MISSING],
        ] {
            assert_exact_exit2(&bad, cmd, ERR_SAC_NO_VALUE);
        }

        let conflicts: &[&[&str]] = &[
            &["--checkpoint-every", "0"],
            &["--checkpoint-every", "1"],
            &["--checkpoint-layers", "0"],
            &["--checkpoint-layers", "1"],
            &["--grad-checkpoint"],
            &["--autotune"],
            &["--recalibrate"],
        ];
        for flag in conflicts {
            let mut a = vec![cmd, "--sac"];
            a.extend_from_slice(flag);
            a.extend_from_slice(&["--out", out_s, MISSING]);
            assert_exact_exit2(&a, cmd, ERR_SAC_CONFLICT);

            let mut b = vec![cmd];
            b.extend_from_slice(flag);
            b.extend_from_slice(&["--sac", "--out", out_s, MISSING]);
            assert_exact_exit2(&b, cmd, ERR_SAC_CONFLICT);
        }

        // Allowed spellings: repeated `--sac --sac`, `--low-mem`, `--no-autotune`, `--no-tune-profile`.
        assert_reaches_past_sac_checks(&[cmd, "--sac", "--sac", "--low-mem", "--no-autotune", "--out", out_s, MISSING], cmd);
        assert_reaches_past_sac_checks(&[cmd, "--sac", "--no-tune-profile", "--out", out_s, MISSING], cmd);
        // `--mem-budget 1G` still requires `--autotune`/`--recalibrate` even with `--sac`.
        assert_exact_exit2(
            &[cmd, "--sac", "--mem-budget", "1G", "--out", out_s, MISSING],
            cmd,
            "--mem-budget requires --autotune or --recalibrate",
        );
    }

    // 3. Manifest-only `--resume` checkpoints (Legacy, Interval, Mask, Sac): inheritance,
    //    mismatch precedence over inherited-SAC probe conflict, and legacy explicit refusal.
    let ckpt_legacy = work.join("ckpt_legacy");
    let ckpt_interval = work.join("ckpt_interval");
    let ckpt_mask = work.join("ckpt_mask");
    let ckpt_sac = work.join("ckpt_sac");
    build_ckpt(&ckpt_legacy, None);
    build_ckpt(&ckpt_interval, Some(SavedTrainPlan::Interval { checkpoint_every: 1 }));
    build_ckpt(&ckpt_mask, Some(SavedTrainPlan::Mask { ckpt_mask: vec![true, false] }));
    build_ckpt(&ckpt_sac, Some(SavedTrainPlan::Sac));
    // Use unparseable stubs for safetensors sidecars to prove pre-mapping peek only parses manifest!
    let ckpt_sac_manifest_only = work.join("ckpt_sac_manifest_only");
    fs::create_dir_all(&ckpt_sac_manifest_only).unwrap();
    fs::copy(ckpt_sac.join("trainer_state.json"), ckpt_sac_manifest_only.join("trainer_state.json")).unwrap();
    fs::copy(ckpt_sac.join("adapter_config.json"), ckpt_sac_manifest_only.join("adapter_config.json")).unwrap();
    fs::write(ckpt_sac_manifest_only.join("adapter_model.safetensors"), b"UNREADABLE_STUB").unwrap();
    fs::write(ckpt_sac_manifest_only.join("optimizer_state.safetensors"), b"UNREADABLE_STUB").unwrap();

    for cmd in ["lora-train", "dpo-train"] {
        // Explicit `--sac` on legacy checkpoint -> pinned legacy refusal.
        assert_exact_exit2(
            &[cmd, "--resume", ckpt_legacy.to_str().unwrap(), "--sac", "--out", out_s, MISSING],
            cmd,
            ERR_SAC_LEGACY_RESUME,
        );
        // Explicit `--sac` on saved Interval or Mask -> mismatch refusal.
        for saved in [&ckpt_interval, &ckpt_mask] {
            assert_exact_exit2(
                &[cmd, "--resume", saved.to_str().unwrap(), "--sac", "--out", out_s, MISSING],
                cmd,
                ERR_PLAN_MISMATCH,
            );
        }
        // Saved Sac + explicit interval/mask/grad (even at `0`) -> mismatch refusal.
        for flag in [
            &["--checkpoint-every", "0"][..],
            &["--checkpoint-every", "1"],
            &["--checkpoint-layers", "0"],
            &["--checkpoint-layers", "1"],
            &["--grad-checkpoint"],
        ] {
            let mut args = vec![cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap()];
            args.extend_from_slice(flag);
            args.extend_from_slice(&["--out", out_s, MISSING]);
            assert_exact_exit2(&args, cmd, ERR_PLAN_MISMATCH);
        }
        // Precedence: saved Sac + explicit `--checkpoint-every 0` + `--autotune` -> mismatch BEFORE probe conflict!
        assert_exact_exit2(
            &[
                cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(),
                "--checkpoint-every", "0", "--autotune", "--out", out_s, MISSING,
            ],
            cmd,
            ERR_PLAN_MISMATCH,
        );
        // Saved Sac + `--preflight-only` + `--checkpoint-layers 0` -> pinned plan mismatch AHEAD
        // of `--checkpoint-layers cannot be combined with --preflight-only`!
        assert_exact_exit2(
            &[
                cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(),
                "--preflight-only", "--checkpoint-layers", "0", MISSING,
            ],
            cmd,
            ERR_PLAN_MISMATCH,
        );
        // Non-SAC checkpoints keep established `--checkpoint-layers cannot be combined with --preflight-only`
        // AND established `training autotune cannot be combined with --resume` BEFORE model access!
        for non_sac in [&ckpt_legacy, &ckpt_interval, &ckpt_mask] {
            assert_exact_exit2(
                &[
                    cmd, "--resume", non_sac.to_str().unwrap(),
                    "--preflight-only", "--checkpoint-layers", "0", MISSING,
                ],
                cmd,
                "--checkpoint-layers cannot be combined with --preflight-only",
            );
            assert_exact_exit2(
                &[cmd, "--resume", non_sac.to_str().unwrap(), "--autotune", "--out", out_s, MISSING],
                cmd,
                "training autotune cannot be combined with --resume",
            );
            assert_exact_exit2(
                &[cmd, "--resume", non_sac.to_str().unwrap(), "--recalibrate", "--out", out_s, MISSING],
                cmd,
                "training autotune cannot be combined with --resume",
            );
        }
        // Inherited saved Sac + `--autotune` or `--recalibrate` -> SAC conflict refusal!
        assert_exact_exit2(
            &[cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(), "--autotune", "--out", out_s, MISSING],
            cmd,
            ERR_SAC_CONFLICT,
        );
        assert_exact_exit2(
            &[cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(), "--recalibrate", "--out", out_s, MISSING],
            cmd,
            ERR_SAC_CONFLICT,
        );
        // Omitted `--sac` or matching `--sac` on saved Sac passes resume checks cleanly.
        assert_reaches_past_sac_checks(
            &[cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(), "--out", out_s, MISSING],
            cmd,
        );
        assert_reaches_past_sac_checks(
            &[cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(), "--sac", "--out", out_s, MISSING],
            cmd,
        );
    }

    // 4. Pre-mapping HF/GGUF header eligibility: admit dense Llama/Qwen2/Qwen3;
    //    refuse MoE, Gemma 4, Inkling 2, Qwen4, LinearAttn, output-gate, Mistral, and offload.
    let hf_llama = work.join("hf_llama");
    let hf_qwen2 = work.join("hf_qwen2");
    let hf_qwen3 = work.join("hf_qwen3");
    write_hf_header(&hf_llama, "llama", "");
    write_hf_header(&hf_qwen2, "qwen2", "");
    write_hf_header(&hf_qwen3, "qwen3", "");

    let hf_moe = work.join("hf_moe");
    let hf_gemma4 = work.join("hf_gemma4");
    let hf_inkling2 = work.join("hf_inkling2");
    let hf_qwen4 = work.join("hf_qwen4");
    let hf_qwen35 = work.join("hf_qwen35");
    let hf_outgate = work.join("hf_outgate");
    let hf_mistral = work.join("hf_mistral");
    write_hf_header(&hf_moe, "qwen3_moe", r#","num_experts":4,"num_experts_per_tok":2"#);
    write_hf_header(&hf_gemma4, "gemma4", "");
    write_hf_header(&hf_inkling2, "inkling2", "");
    write_hf_header(&hf_qwen4, "qwen4exp", "");
    write_hf_header(&hf_qwen35, "qwen3_5", r#","layer_types":["linear_attention","full_attention"]"#);
    write_hf_header(&hf_outgate, "qwen3", r#","attn_output_gate":true"#);
    write_hf_header(&hf_mistral, "mistral", "");

    let gguf_llama = work.join("dense_llama.gguf");
    let gguf_qwen2 = work.join("dense_qwen2.gguf");
    let gguf_qwen3 = work.join("dense_qwen3.gguf");
    let gguf_moe = work.join("moe_qwen3.gguf");
    let gguf_outgate = work.join("outgate_qwen3.gguf");
    let gguf_gemma4 = work.join("gemma4.gguf");
    let gguf_ple = work.join("dummy_ple.gguf");
    write_gguf_header(&gguf_llama, "llama", vec![], vec![]);
    write_gguf_header(&gguf_qwen2, "qwen2", vec![], vec![]);
    write_gguf_header(&gguf_qwen3, "qwen3", vec![], vec![]);
    write_gguf_header(&gguf_moe, "qwen3", vec![("qwen3.expert_count".into(), Value::U32(4))], vec![]);
    write_gguf_header(&gguf_outgate, "qwen3", vec![], vec!["blk.0.attn_gate.weight"]);
    write_gguf_header(
        &gguf_gemma4,
        "gemma4",
        vec![("gemma4.attention.sliding_window".into(), Value::U32(128))],
        vec![],
    );
    fs::write(&gguf_ple, b"stub").unwrap();

    for unsupported in [
        &hf_moe, &hf_gemma4, &hf_inkling2, &hf_qwen4, &hf_qwen35, &hf_outgate, &hf_mistral,
        &gguf_moe, &gguf_outgate, &gguf_gemma4,
    ] {
        for cmd in ["lora-train", "dpo-train"] {
            assert_exact_exit2(
                &[cmd, "--sac", "--preflight-only", "--cpu", unsupported.to_str().unwrap()],
                cmd,
                ERR_SAC_UNSUPPORTED_MODEL,
            );
            // `--skip-preflight` preserves eligibility checks!
            assert_exact_exit2(
                &[cmd, "--sac", "--skip-preflight", "--cpu", "--out", out_s, unsupported.to_str().unwrap()],
                cmd,
                ERR_SAC_UNSUPPORTED_MODEL,
            );
        }
    }
    // Offload flags refused with `--sac` on dense GGUF (`--offload engram`, `--ple`).
    for extra in [
        &["--offload", "engram"][..],
        &["--ple", gguf_ple.to_str().unwrap()],
    ] {
        let mut args = vec!["lora-train", "--sac", "--preflight-only"];
        args.extend_from_slice(extra);
        args.push(gguf_qwen3.to_str().unwrap());
        assert_exact_exit2(&args, "lora-train", ERR_SAC_UNSUPPORTED_MODEL);
    }

    // 5. `--preflight-only` on admitted dense HF & GGUF models (fresh + `--resume` manifest-only)
    //    succeeds with ZERO weight mapping (bogus safetensors!), ZERO probe, ZERO output creation,
    //    and ZERO cache creation (`XDG_CACHE_HOME` poisoned to a regular file).
    for admitted in [&hf_llama, &hf_qwen2, &hf_qwen3, &gguf_llama, &gguf_qwen2, &gguf_qwen3] {
        for cmd in ["lora-train", "dpo-train"] {
            let (code, _, err) = run_with_poison_cache(
                &poison_cache,
                &[cmd, "--sac", "--raw", "--preflight-only", "--cpu", "--out", out_s, admitted.to_str().unwrap()],
            );
            assert_eq!(code, Some(0), "{cmd} --sac --preflight-only on {}: stderr={err}", admitted.display());
            assert!(!out_dir.exists(), "{cmd} --sac --preflight-only must NOT create --out canary dir");
        }
    }
    // Detached `--preflight-only --resume` with manifest-only SAC checkpoint on HF & GGUF.
    for admitted in [&hf_qwen3, &gguf_qwen3] {
        for cmd in ["lora-train", "dpo-train"] {
            let (code, _, err) = run_with_poison_cache(
                &poison_cache,
                &[
                    cmd, "--resume", ckpt_sac_manifest_only.to_str().unwrap(),
                    "--raw", "--preflight-only", "--cpu", "--out", out_s, admitted.to_str().unwrap(),
                ],
            );
            assert_eq!(code, Some(0), "{cmd} --resume SAC --preflight-only on {}: stderr={err}", admitted.display());
            assert!(!out_dir.exists(), "{cmd} --resume SAC --preflight-only must NOT create --out");
        }
    }

    // 6. In-process zero-mmap seam proof: header inspection + detached SAC Phase B bill create 0 mappings.
    let maps_before = rustymetal::weight_file_mappings_created();
    for admitted in [&hf_qwen3, &gguf_qwen3] {
        let topo = inspect_train_header(admitted, false).unwrap();
        assert!(topo.sac_supported, "{} must be sac_supported", admitted.display());
        let sched = resolve_detached_checkpoint_schedule(true, None, 0, Some(&topo)).unwrap();
        assert_eq!(sched, TrainingCheckpointSchedule::Sac);
        let fp = estimate_ema_footprint_from_headers_with_plan(
            admitted, None, None, &LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() },
            None, false, None, false, false,
        )
        .unwrap();
        let facts = probe_cpu();
        run_detached_fresh_plan_preflight(
            admitted, Device::Cpu, None, false, fp.total_elements, None, &sched, 1, false, false, (16, 16), &facts, false,
        )
        .unwrap();
        let peeked = peek_trainer_state(&ckpt_sac_manifest_only, false).unwrap();
        let need = detached_resume_need(admitted, false, &peeked, 0, false, false, (16, 16)).unwrap();
        assert!(need.activation_bytes > 0, "detached SAC resume Phase B must bill positive activation bytes");
    }
    assert_eq!(
        rustymetal::weight_file_mappings_created(),
        maps_before,
        "detached SAC header + Phase B preflight MUST create 0 weight file mappings"
    );

    // 7. Loaded topology mismatch: `output_gate: true` on a loaded attention layer AND a loaded HF
    //    `mistral` directory are both refused by `check_sac_supported`.
    {
        let cfg = Config::from_json(&json::parse(
            r#"{"model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}"#
        ).unwrap()).unwrap();
        let mut arrays = HashMap::new();
        let mut put = |name: String, shape: &[usize]| {
            let n: usize = shape.iter().product();
            arrays.insert(name, Array::from_slice(&vec![0.1f32; n], shape, Device::Cpu).unwrap().astype(Dtype::BF16));
        };
        put("model.embed_tokens.weight".into(), &[64, 32]);
        for i in 0..2 {
            let p = format!("model.layers.{i}");
            put(format!("{p}.self_attn.q_proj.weight"), &[32, 32]);
            put(format!("{p}.self_attn.k_proj.weight"), &[32, 32]);
            put(format!("{p}.self_attn.v_proj.weight"), &[32, 32]);
            put(format!("{p}.self_attn.o_proj.weight"), &[32, 32]);
            put(format!("{p}.self_attn.q_norm.weight"), &[16]);
            put(format!("{p}.self_attn.k_norm.weight"), &[16]);
            put(format!("{p}.input_layernorm.weight"), &[32]);
            put(format!("{p}.post_attention_layernorm.weight"), &[32]);
            put(format!("{p}.mlp.gate_proj.weight"), &[64, 32]);
            put(format!("{p}.mlp.up_proj.weight"), &[64, 32]);
            put(format!("{p}.mlp.down_proj.weight"), &[32, 64]);
        }
        put("model.norm.weight".into(), &[32]);
        put("lm_head.weight".into(), &[64, 32]);
        let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), Device::Cpu).unwrap();
        // Untagged `from_weights` (`sac_family == None`) fails closed!
        let err_none = m.check_sac_supported(Some("lora-train")).err().unwrap();
        assert_eq!(err_none.to_string(), format!("unsupported: lora-train: {ERR_SAC_UNSUPPORTED_MODEL}"));
        // Mistral (`SacDecoderFamily::Other`) fails closed!
        m = m.with_sac_family(SacDecoderFamily::from_tag("mistral"));
        let err_other = m.check_sac_supported(Some("lora-train")).err().unwrap();
        assert_eq!(err_other.to_string(), format!("unsupported: lora-train: {ERR_SAC_UNSUPPORTED_MODEL}"));
        // Admitted Qwen3 passes until `output_gate = true` breaks topology!
        m = m.with_sac_family(SacDecoderFamily::Qwen3);
        assert!(m.supports_sac(), "clean dense qwen3 must be admitted");
        if let rustymetal::nn::Mixer::Attention(ref mut a) = m.layers[0].mixer {
            a.output_gate = true;
        }
        let err = m.check_sac_supported(Some("lora-train")).err().unwrap();
        assert_eq!(err.to_string(), format!("unsupported: lora-train: {ERR_SAC_UNSUPPORTED_MODEL}"));
    }
}
