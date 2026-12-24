#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verification tests for the WSP edit-bundle Spec Update Addendum:
//! 1. Default safe-target allowlist & fail-closed refusals (recurrent decay/conv gates, MLA/DSA
//!    compression bottlenecks, `mHC` Sinkhorn biases, non-allowlisted targets).
//! 2. `--dirty-shards-only` overlay + `patch_manifest.json` + `wsp_patch_digest` (and refusal on `.gguf`).
//! 3. Header-only, zero-GPU `rustymetal wsp export` (`peft`, `gguf-lora`, `edit-safetensors`) from
//!    `edits.json` (`AddLowRank` + `ProjectColumns` + `ScaleColumns`), `session_state.json`, and
//!    `edit.safetensors`, across both HF safetensors dirs and `.gguf` files, `--dtype f32|bf16`,
//!    `--scale`/`--loop-scale`/`--coda-scale`/`--mtp-scale`, `--include-mtp`, AND live functional
//!    reload verification via `LoraAdapter::load_into` and `LoraAdapter::load_gguf`.
//! 4. Runtime `--wsp-patch` alignment with `.safetensors` edit bundles (`apply_wsp_patch_file`).
//! 5. Unified `rustymetal wsp apply-edits` with `session_state.json` v1 and `edit.safetensors`.

#[path = "support/gemma4_safetensors.rs"]
mod g4st;
#[path = "wsp_export_and_guards/atomic_publish.rs"]
mod atomic_publish;
#[path = "wsp_export_and_guards/contrastive_text_pairs.rs"]
mod contrastive_text_pairs;
#[path = "wsp_export_and_guards/kv_axioms_w0_guards.rs"]
mod kv_axioms_w0_guards;
#[path = "wsp_export_and_guards/round1_fixes.rs"]
mod round1_fixes;
#[path = "wsp_export_and_guards/round2_fixes.rs"]
mod round2_fixes;

use reference::dtype::Dtype;
use reference::fp::f32_to_bf16;
use reference::rng::Rng;
use rustymetal::gguf::{Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::LoraAdapter;
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::{SafeTensors, encode_raw_safetensors};
use rustymetal::wsp::{
    ColumnTarget, EditBundleEntry, EditModule, EditOp, EditRegionScale, ExportDtype,
    ExportEditsOpts, ExportFormat, SafeTargetClass, WeightEditSession, apply_wsp_patch_file,
    check_safe_edit_target, classify_edit_target, detach_mapped_float_wsp_targets,
    export_edits_to_adapter, parse_edit_bundle_safetensors, save_edit_bundle_safetensors,
};
use rustymetal::{Array, Device, Error, json, safetensors};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-wsp-exp-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_synth_dense_model(dir: &Path, seed: u64, num_layers: usize) {
    let (v, d, h, hkv, hd, inter) = (32, 16, 4, 2, 4, 24);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{inter},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap()));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.4, 0.0);
    for i in 0..num_layers {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", h * hd, d),
            ("k_proj", hkv * hd, d),
            ("v_proj", hkv * hd, d),
            ("o_proj", d, h * hd),
        ] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 0.25, 0.0);
        }
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.15, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.15, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[inter, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[inter, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, inter], 0.25, 0.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter()
        .flat_map(|&x| f32_to_bf16(x).to_le_bytes())
        .collect()
}

#[test]
fn safe_target_allowlist_and_fail_closed_denylist() {
    // Allowlisted spine targets across dense, MoE shared expert, and hybrid SSM/KDA/GDN.
    for (name, want) in [
        ("self_attn.o_proj", EditModule::AttnOut),
        ("attn_output", EditModule::AttnOut),
        ("o_proj", EditModule::AttnOut),
        ("model.layers.0.self_attn.o_proj.weight", EditModule::AttnOut),
        ("mlp.down_proj", EditModule::DenseMlp),
        ("ffn_down", EditModule::DenseMlp),
        ("mlp.shared_experts.down_proj", EditModule::SharedExpert),
        ("mlp.shared_expert.down_proj", EditModule::SharedExpert),
        ("ffn_down_shexp", EditModule::SharedExpert),
        ("ssm_out", EditModule::SsmOut),
        ("linear_attn.out_proj", EditModule::SsmOut),
        ("kda_out", EditModule::KdaOut),
        ("linear_attn.o_proj", EditModule::KdaOut),
    ] {
        assert_eq!(classify_edit_target(name), SafeTargetClass::Allowed(want), "{name}");
        assert_eq!(check_safe_edit_target(name, false).unwrap(), Some(want), "{name}");
    }

    // Recurrent decay / conv gates refused fail-closed.
    for denied in [
        "linear_attn.a_log",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.beta_proj",
        "linear_attn.conv_weight",
        "ssm_conv1d",
    ] {
        assert_eq!(
            classify_edit_target(denied),
            SafeTargetClass::RefusedRecurrentDecayOrConv,
            "{denied}"
        );
        let err = check_safe_edit_target(denied, false).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s.contains("recurrent decay/conv gate")),
            "{denied} -> {err:?}"
        );
        assert_eq!(check_safe_edit_target(denied, true).unwrap(), None);
    }

    // MLA / DSA compression bottlenecks refused fail-closed.
    for denied in [
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_a",
        "self_attn.q_a_proj",
        "self_attn.q_a",
        "self_attn.w_uk",
        "self_attn.indexer.wk",
        "model.layers.3.self_attn.indexer.weights_proj.weight",
    ] {
        assert_eq!(
            classify_edit_target(denied),
            SafeTargetClass::RefusedMlaOrDsaBottleneck,
            "{denied}"
        );
        let err = check_safe_edit_target(denied, false).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s.contains("MLA/DSA compression bottleneck")),
            "{denied} -> {err:?}"
        );
    }

    // mHC Sinkhorn biases refused fail-closed.
    for denied in ["mhc.b_pre", "b_post", "mhc.b_res", "model.layers.1.b_pre.weight"] {
        assert_eq!(
            classify_edit_target(denied),
            SafeTargetClass::RefusedMhcSinkhornBias,
            "{denied}"
        );
        let err = check_safe_edit_target(denied, false).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s.contains("mHC Sinkhorn bias")),
            "{denied} -> {err:?}"
        );
    }

    // Non-allowlisted targets fail closed (including inside edit.safetensors parser).
    assert_eq!(
        classify_edit_target("mlp.gate"),
        SafeTargetClass::RefusedNotAllowlisted
    );
    let tmp = TmpDir::new("denied-bundle");
    for (tag, bad_key_prefix, expect_substr) in [
        ("alog", "layer0.linear_attn.a_log", "recurrent decay/conv gate"),
        ("kva", "layer0.self_attn.kv_a", "MLA/DSA compression bottleneck"),
        ("mhc", "layer0.mhc.b_pre", "mHC Sinkhorn bias"),
        ("gate", "layer0.mlp.gate", "not in default safe-target allowlist"),
    ] {
        let p = tmp.0.join(format!("{tag}.safetensors"));
        let p_b = f32_bytes(&[0.1; 4]);
        let q_b = f32_bytes(&[0.2; 4]);
        let k_p = format!("{bad_key_prefix}.P");
        let k_q = format!("{bad_key_prefix}.Q");
        let raw = encode_raw_safetensors(
            &[
                (k_p.as_str(), "F32", &[4, 1], &p_b),
                (k_q.as_str(), "F32", &[4, 1], &q_b),
            ],
            &[],
        )
        .unwrap();
        std::fs::write(&p, raw).unwrap();
        let err = parse_edit_bundle_safetensors(&p).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s.contains(expect_substr)),
            "{tag}: got {err:?}"
        );
    }

    // Allowed alias bundle keys (`attn_output`, `ssm_out`, `kda_out`) parse cleanly!
    let ok_p = tmp.0.join("hybrid_allowed.safetensors");
    let p_b = f32_bytes(&[0.1; 8]);
    let q_b = f32_bytes(&[0.2; 8]);
    let raw = encode_raw_safetensors(
        &[
            ("layer0.attn_output.P", "F32", &[4, 2], &p_b),
            ("layer0.attn_output.Q", "F32", &[4, 2], &q_b),
            ("layer1.ssm_out.P", "F32", &[4, 2], &p_b),
            ("layer1.ssm_out.Q", "F32", &[4, 2], &q_b),
            ("layer2.kda_out.P", "F32", &[4, 2], &p_b),
            ("layer2.kda_out.Q", "F32", &[4, 2], &q_b),
        ],
        &[("factor_layout", "dim_by_r")],
    )
    .unwrap();
    std::fs::write(&ok_p, raw).unwrap();
    let parsed = parse_edit_bundle_safetensors(&ok_p).unwrap();
    assert_eq!(
        parsed.entries.iter().map(|e| (e.layer, e.module)).collect::<Vec<_>>(),
        vec![
            (0, EditModule::AttnOut),
            (1, EditModule::SsmOut),
            (2, EditModule::KdaOut),
        ]
    );
}

#[test]
fn dirty_shards_only_writes_only_modified_shards_and_manifest() {
    let tmp = TmpDir::new("dirty-only");
    let src = tmp.0.join("base");
    std::fs::create_dir_all(&src).unwrap();

    let w0 = bf16_bytes(&[0.5; 16]);
    let w1 = bf16_bytes(&[0.25; 16]);
    let s1 = encode_raw_safetensors(
        &[("model.layers.0.self_attn.o_proj.weight", "BF16", &[4, 4], &w0)],
        &[],
    )
    .unwrap();
    let s2 = encode_raw_safetensors(
        &[("model.layers.1.mlp.down_proj.weight", "BF16", &[4, 4], &w1)],
        &[],
    )
    .unwrap();
    std::fs::write(src.join("model-00001-of-00002.safetensors"), &s1).unwrap();
    std::fs::write(src.join("model-00002-of-00002.safetensors"), &s2).unwrap();
    std::fs::write(
        src.join("config.json"),
        r#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":4,"num_attention_heads":1,"head_dim":4}"#,
    )
    .unwrap();
    std::fs::write(
        src.join("model.safetensors.index.json"),
        r#"{"metadata":{},"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model-00001-of-00002.safetensors","model.layers.1.mlp.down_proj.weight":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();

    let edit_path = tmp.0.join("edit.safetensors");
    save_edit_bundle_safetensors(
        &edit_path,
        &[EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![0.25, -0.25, 0.5, -0.5],
            q_f64: vec![1.0, 0.0, 0.0, 1.0],
        }],
        &[],
    )
    .unwrap();

    let out_dir = tmp.0.join("overlay");
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let res = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            src.to_str().unwrap(),
            "--edits",
            edit_path.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--dirty-shards-only",
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "dirty-shards-only failed: stdout={} stderr={}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    // Only dirty shard 1 + wsp_patch_report.json + patch_manifest.json exist; untouched shard 2 skipped!
    assert!(out_dir.join("model-00001-of-00002.safetensors").is_file());
    assert!(!out_dir.join("model-00002-of-00002.safetensors").exists());
    assert!(!out_dir.join("config.json").exists());
    assert!(out_dir.join("wsp_patch_report.json").is_file());
    assert!(out_dir.join("patch_manifest.json").is_file());

    let manifest = json::parse(&std::fs::read_to_string(out_dir.join("patch_manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest.get("format").and_then(json::Json::as_str),
        Some("rustymetal.wsp.dirty_shard_overlay/1")
    );
    let dirty = manifest.get("dirty_shards").and_then(json::Json::as_array).unwrap();
    let untouched = manifest.get("untouched_shards").and_then(json::Json::as_array).unwrap();
    assert_eq!(dirty.len(), 1);
    assert_eq!(dirty[0].as_str(), Some("model-00001-of-00002.safetensors"));
    assert_eq!(untouched.len(), 1);
    assert_eq!(untouched[0].as_str(), Some("model-00002-of-00002.safetensors"));

    let report = json::parse(&std::fs::read_to_string(out_dir.join("wsp_patch_report.json")).unwrap()).unwrap();
    assert_eq!(report.get("dirty_shards_only").and_then(json::Json::as_bool), Some(true));
    assert_eq!(report.get("shards_patched").and_then(json::Json::as_u64), Some(1));
    assert_eq!(report.get("shards_cloned").and_then(json::Json::as_u64), Some(0));
    assert_eq!(
        report.get("wsp_patch_digest").and_then(json::Json::as_str),
        manifest.get("wsp_patch_digest").and_then(json::Json::as_str)
    );

    // `--dirty-shards-only` on `.gguf` fails closed with exit 2.
    let bad_gguf = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            tmp.0.join("fake.gguf").to_str().unwrap(),
            "--edits",
            edit_path.to_str().unwrap(),
            "--out",
            tmp.0.join("out.gguf").to_str().unwrap(),
            "--dirty-shards-only",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_gguf.status.code(), Some(2));
}

#[test]
fn wsp_export_peft_gguf_lora_and_edit_safetensors_end_to_end() {
    let tmp = TmpDir::new("export-e2e");
    let model_dir = tmp.0.join("base_model");
    write_synth_dense_model(&model_dir, 0xCAFE_1234, 2);

    // Load base model on CPU, apply an AddLowRank on layer 0 AttnOut (rank 2) + ScaleColumns on
    // layer 1 DenseMlp (3 cols), save edits.json and session_state.json, and record edited logits.
    let mut edited_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut edited_model).unwrap();
    let mut session = WeightEditSession::new(&edited_model).unwrap();

    let mut r = Rng::new(0xBEEF_0042);
    let u0: Vec<f64> = (0..16 * 2).map(|_| (r.uniform(-1.0, 1.0) as f64) * 0.05).collect();
    let v0: Vec<f64> = (0..16 * 2).map(|_| r.uniform(-1.0, 1.0) as f64).collect();
    session
        .apply(
            &mut edited_model,
            &EditOp::AddLowRank {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: None,
                rank: 2,
                u_f64: u0,
                v_f64: v0,
            },
        )
        .unwrap();
    session
        .apply(
            &mut edited_model,
            &EditOp::ScaleColumns {
                layer: 1,
                target: ColumnTarget::DenseMlp,
                cols: vec![1, 5, 9],
                scale: 0.75,
            },
        )
        .unwrap();

    let edits_json_path = tmp.0.join("edits.json");
    std::fs::write(&edits_json_path, session.edits_json()).unwrap();
    let session_json_path = tmp.0.join("session_state.json");
    session.save_state(&edited_model, &session_json_path).unwrap();

    let prompt = [1u32, 4, 7, 11];
    let run_logits = |m: &LlamaModel| -> Vec<f32> {
        let mut c = m.new_cache();
        m.forward(&prompt, &mut c, false)
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap()
            .to_vec()
            .unwrap()
    };
    let want_logits = run_logits(&edited_model);

    // 1. Export `edits.json` -> PEFT (`--format peft --dtype f32`) via CLI (header-only, zero GPU).
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let peft_dir = tmp.0.join("out_peft");
    let r_peft = Command::new(bin)
        .args([
            "wsp",
            "export",
            "--edits",
            edits_json_path.to_str().unwrap(),
            "--model",
            model_dir.to_str().unwrap(),
            "--format",
            "peft",
            "--dtype",
            "f32",
            "--out",
            peft_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_peft.status.success(),
        "wsp export peft failed: stderr={}",
        String::from_utf8_lossy(&r_peft.stderr)
    );
    assert!(peft_dir.join("adapter_model.safetensors").is_file());
    assert!(peft_dir.join("adapter_config.json").is_file());

    // Verify PEFT reloads cleanly via `LoraAdapter::load_into` and matches edited model logits!
    let mut base_for_peft = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    LoraAdapter::load_into(&peft_dir, &mut base_for_peft).unwrap();
    let peft_logits = run_logits(&base_for_peft);
    let max_peft_diff = reference::check::max_abs_diff(&want_logits, &peft_logits);
    assert!(max_peft_diff < 1e-4, "PEFT exported adapter logit diff {max_peft_diff} >= 1e-4");

    // 2. Export `session_state.json` -> GGUF LoRA (`--format gguf-lora --dtype f32`) via CLI!
    let gguf_lora_path = tmp.0.join("out_lora.gguf");
    let r_gguf = Command::new(bin)
        .args([
            "wsp",
            "export",
            "--edits",
            session_json_path.to_str().unwrap(),
            "--model",
            model_dir.to_str().unwrap(),
            "--format",
            "gguf-lora",
            "--dtype",
            "f32",
            "--out",
            gguf_lora_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_gguf.status.success(),
        "wsp export gguf-lora failed: stderr={}",
        String::from_utf8_lossy(&r_gguf.stderr)
    );

    // Verify GGUF LoRA reloads cleanly via `LoraAdapter::load_gguf` and matches edited model logits!
    let mut base_for_gguf = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let gguf_adapter = LoraAdapter::load_gguf(&gguf_lora_path, &base_for_gguf).unwrap();
    gguf_adapter.install_into(&mut base_for_gguf).unwrap();
    let gguf_logits = run_logits(&base_for_gguf);
    let max_gguf_diff = reference::check::max_abs_diff(&want_logits, &gguf_logits);
    assert!(max_gguf_diff < 1e-4, "GGUF LoRA exported adapter logit diff {max_gguf_diff} >= 1e-4");

    // 3. Export `edits.json` -> `edit.safetensors` (`--dtype bf16` and `--dtype f32`) & round-trip!
    let exp_st_f32 = tmp.0.join("exported_f32.safetensors");
    let exp_st_bf16 = tmp.0.join("exported_bf16.safetensors");
    for (dt_str, path) in [("f32", &exp_st_f32), ("bf16", &exp_st_bf16)] {
        let out = Command::new(bin)
            .args([
                "wsp",
                "export",
                "--edits",
                edits_json_path.to_str().unwrap(),
                "--model",
                model_dir.to_str().unwrap(),
                "--format",
                "edit-safetensors",
                "--dtype",
                dt_str,
                "--out",
                path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "export edit-safetensors {dt_str} failed");
    }
    let st_bf16_file = SafeTensors::open(&exp_st_bf16, Device::Cpu).unwrap();
    assert_eq!(st_bf16_file.info("layer0.self_attn.o_proj.P").unwrap().dtype, "BF16");

    // 4. Runtime `--wsp-patch` hot-load alignment: apply exported `edit.safetensors` via `apply_wsp_patch_file`!
    let mut patched_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let patch_rep = apply_wsp_patch_file(&mut patched_model, &model_dir, &exp_st_f32).unwrap();
    assert_eq!(patch_rep.ops_applied, 2);
    assert!(patch_rep.digest.is_some());
    assert!(patched_model.wsp_mutated());
    assert_eq!(patched_model.wsp_patch_digest(), patch_rep.digest);
    let hot_logits = run_logits(&patched_model);
    let max_hot_diff = reference::check::max_abs_diff(&want_logits, &hot_logits);
    assert!(max_hot_diff < 1e-4, "--wsp-patch .safetensors logit diff {max_hot_diff} >= 1e-4");

    // 5. Unified `wsp apply-edits` with `session_state.json` v1 reproduces edited model 0-ULP!
    let sess_out = tmp.0.join("from_session_state");
    let r_sess = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            model_dir.to_str().unwrap(),
            "--edits",
            session_json_path.to_str().unwrap(),
            "--out",
            sess_out.to_str().unwrap(),
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        r_sess.status.success(),
        "apply-edits session_state.json failed: stderr={}",
        String::from_utf8_lossy(&r_sess.stderr)
    );
    let reloaded_sess = LlamaModel::load(&sess_out, Device::Cpu).unwrap();
    let sess_bits: Vec<u32> = run_logits(&reloaded_sess).iter().map(|x| x.to_bits()).collect();
    let want_bits: Vec<u32> = want_logits.iter().map(|x| x.to_bits()).collect();
    assert_eq!(sess_bits, want_bits, "apply-edits session_state.json must match 0-ULP");

    // 6. Export `--include-mtp` filtering & `--model base.gguf` header-only (zero GPU) support.
    let gguf_base = tmp.0.join("base.gguf");
    {
        let md = vec![
            ("general.architecture".to_string(), Value::String("qwen3".into())),
            ("qwen3.block_count".to_string(), Value::U32(2)),
            ("qwen3.embedding_length".to_string(), Value::U32(16)),
            ("qwen3.attention.head_count".to_string(), Value::U32(4)),
            ("qwen3.attention.key_length".to_string(), Value::U32(4)),
        ];
        let specs = vec![
            TensorSpec { name: "blk.0.attn_output.weight".into(), ty: rustymetal::gguf::GgmlType::F32, dims: vec![16, 16] },
            TensorSpec { name: "blk.1.ffn_down.weight".into(), ty: rustymetal::gguf::GgmlType::F32, dims: vec![24, 16] },
        ];
        let mut w = GgufWriter::new(std::fs::File::create(&gguf_base).unwrap(), &md, specs).unwrap();
        w.write_tensor(&f32_bytes(&[0.25; 16 * 16])).unwrap();
        w.write_tensor(&f32_bytes(&[0.5; 24 * 16])).unwrap();
        w.finish().unwrap();
    }
    let mtp_bundle = tmp.0.join("with_mtp.safetensors");
    save_edit_bundle_safetensors(
        &mtp_bundle,
        &[
            EditBundleEntry {
                layer: 0,
                module: EditModule::AttnOut,
                out_features: 16,
                in_features: 16,
                rank: 1,
                p_f64: vec![0.1; 16],
                q_f64: vec![1.0; 16],
            },
            EditBundleEntry {
                layer: 2,
                module: EditModule::DenseMlp,
                out_features: 16,
                in_features: 24,
                rank: 1,
                p_f64: vec![0.2; 16],
                q_f64: vec![1.0; 24],
            },
        ],
        &[],
    )
    .unwrap();

    let out_no_mtp = tmp.0.join("no_mtp.gguf");
    let sum_no_mtp = export_edits_to_adapter(
        &gguf_base,
        &mtp_bundle,
        &out_no_mtp,
        &ExportEditsOpts {
            format: ExportFormat::GgufLora,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap();
    assert_eq!(sum_no_mtp.tensors_exported, 1);
    let g_no_mtp = Gguf::open_header_only(&out_no_mtp, Device::Cpu).unwrap();
    assert!(g_no_mtp.info("blk.0.attn_output.weight.lora_a").is_some());
    assert!(g_no_mtp.info("blk.2.ffn_down.weight.lora_a").is_none());

    let out_with_mtp = tmp.0.join("with_mtp.gguf");
    let sum_with_mtp = export_edits_to_adapter(
        &gguf_base,
        &mtp_bundle,
        &out_with_mtp,
        &ExportEditsOpts {
            format: ExportFormat::GgufLora,
            dtype: ExportDtype::Bf16,
            region_scale: EditRegionScale {
                default_scale: 1.0,
                loop_layers: None,
                loop_scale: 1.0,
                coda_scale: 1.0,
                mtp_scale: 1.5,
            },
            include_mtp: true,
        },
    )
    .unwrap();
    assert_eq!(sum_with_mtp.tensors_exported, 2);
    let g_with_mtp = Gguf::open_header_only(&out_with_mtp, Device::Cpu).unwrap();
    assert!(g_with_mtp.info("blk.2.ffn_down.weight.lora_b").is_some());

    // 7. Export CLI usage refusals exit 2.
    for bad in [
        vec!["wsp", "export"],
        vec!["wsp", "export", "--edits", "a", "--model", "b", "--format", "bogus", "--out", "c"],
        vec!["wsp", "export", "--edits", "a", "--model", "b", "--format", "peft", "--dtype", "fp8", "--out", "c"],
    ] {
        let out = Command::new(bin).args(&bad).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{bad:?}");
    }
}

#[test]
fn orphan_allow_routed_experts_cli_refused_without_wsp_patch() {
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    for args in [
        vec!["generate", "--allow-routed-experts", "/nonexistent/model", "hi"],
        vec!["lora-train", "--allow-routed-experts", "--out", "/tmp/rx-out", "/nonexistent/model"],
        vec!["serve", "--allow-routed-experts", "/nonexistent/model"],
        vec!["wsp", "probe-depth", "--model", "/nonexistent/model", "--spans", "/nonexistent/s", "--allow-routed-experts"],
    ] {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert!(!out.status.success(), "expected refusal for {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--allow-routed-experts requires --wsp-patch"),
            "unexpected stderr for {args:?}: {stderr}"
        );
    }
}
