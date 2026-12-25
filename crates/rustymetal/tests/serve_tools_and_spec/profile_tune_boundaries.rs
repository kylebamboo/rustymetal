//! Precedence and refusal checks at the persisted profile and serve startup boundaries.

use super::spec::{build_chatml_tokenizer, build_tiny_model};
use crate::tmp_path::TmpPath;
use rustymetal::json::Json;
use rustymetal::kvcache::KvQuant;
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::mtp::PrunedDraftHeadMode;
use rustymetal::preflight::autotune::{
    ModelByteInventory, TuneProfileEntryOutcome, TuneProfileKey, current_tune_profile_key, resolve_tune_profile_entry,
};
use rustymetal::serve::profile::{
    ExplicitServeFlags, ServeModelCapabilities, apply_serve_tune_profile_for_model,
    apply_tuned_serve_knobs,
};
use rustymetal::serve::{LoraSpec, ServeConfig, ServeProfile, serve_with_listener_spec};
use rustymetal::{Device, Error, ExecMode, T1Thresholds, active_t1_thresholds};
use std::fs;
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;

fn write_cache(path: &Path, key: &TuneProfileKey, thresholds: &str, knobs: &str) {
    let identity = Json::Object(key.json_fields()).to_json();
    let identity = identity.trim_end_matches('}');
    fs::write(
        path,
        format!(r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{thresholds},"serve_knobs":{knobs}}}]}}"#),
    ).unwrap();
}

#[test]
fn cached_knobs_distinguish_unset_from_explicit_default_values() {
    let path = TmpPath::new("serve-knobs", "tune_profile.json");
    let key = TuneProfileKey { topology_key: "qwen3".into(), ..Default::default() };
    write_cache(
        &path,
        &key,
        "{}",
        r#"{"spec_k":4,"kv_quant":"tq4","slots":4,"prefill_chunk":64,
            "profile":"code","pruned_draft_head":"256"}"#,
    );
    let TuneProfileEntryOutcome::Applied(entry) =
        resolve_tune_profile_entry(Some(&path), &key, ExecMode::Fast, false, false)
    else {
        panic!("the matching entry at the inclusive knob bounds must load");
    };
    let knobs = entry.serve_knobs.unwrap();
    let caps = ServeModelCapabilities {
        has_mtp: true,
        has_rmvf_table: true,
        supports_tq4_kv: true,
        ..Default::default()
    };

    let mut unset = ServeConfig::default();
    assert_eq!(
        apply_tuned_serve_knobs(&mut unset, &knobs, ExplicitServeFlags::default(), caps),
        [
            "spec_k=4",
            "slots=4",
            "prefill_chunk=64",
            "profile=code",
            "pruned_draft_head=256"
        ]
    );
    assert_eq!(unset.mtp_draft_k, Some(4));
    assert_eq!(unset.kv_config.quant, None);
    assert_eq!(unset.slots, 4);
    assert_eq!(
        (unset.prefill_chunk, unset.kv_config.prefill_chunk),
        (64, Some(64))
    );
    assert_eq!(unset.profile, ServeProfile::Code);
    assert_eq!(unset.pruned_draft_head, PrunedDraftHeadMode::Blocks256);

    // Programmatic callers pass the same presence bits as the CLI. Values alone cannot convey
    // that a caller explicitly selected Auto, unquantized KV, or the normal slot/chunk defaults.
    let explicit = ExplicitServeFlags {
        mtp: true,
        kv_quant: true,
        slots: true,
        prefill_chunk: true,
        profile: true,
        pruned_draft_head: true,
        ..Default::default()
    };
    let mut pinned = ServeConfig {
        mtp_draft_k: Some(0),
        ..Default::default()
    };
    pinned.kv_config.prefill_chunk = Some(pinned.prefill_chunk);
    assert!(apply_tuned_serve_knobs(&mut pinned, &knobs, explicit, caps).is_empty());
    assert_eq!(pinned.mtp_draft_k, Some(0));
    assert_eq!(pinned.kv_config.quant, None);
    assert_eq!(pinned.slots, 2);
    assert_eq!(
        (pinned.prefill_chunk, pinned.kv_config.prefill_chunk),
        (2048, Some(2048))
    );
    assert_eq!(pinned.profile, ServeProfile::Auto);
    assert_eq!(pinned.pruned_draft_head, PrunedDraftHeadMode::Off);

    let mut mtp_disabled = ServeConfig {
        mtp_draft_k: Some(0),
        ..Default::default()
    };
    assert_eq!(
        apply_tuned_serve_knobs(
            &mut mtp_disabled,
            &knobs,
            ExplicitServeFlags {
                mtp: true,
                ..Default::default()
            },
            caps,
        ),
        [
            "kv_quant=tq4",
            "slots=4",
            "prefill_chunk=64",
            "profile=code"
        ]
    );
    assert_eq!(mtp_disabled.mtp_draft_k, Some(0));
    assert_eq!(mtp_disabled.kv_config.quant, Some(KvQuant::Tq4));

    let mut head_disabled = ServeConfig::default();
    assert_eq!(
        apply_tuned_serve_knobs(
            &mut head_disabled,
            &knobs,
            ExplicitServeFlags {
                pruned_draft_head: true,
                ..Default::default()
            },
            caps,
        ),
        ["spec_k=4", "slots=4", "prefill_chunk=64", "profile=code"]
    );
    assert_eq!(head_disabled.pruned_draft_head, PrunedDraftHeadMode::Off);

    let mut desktop = ServeConfig {
        profile: ServeProfile::Desktop,
        mtp_draft_k: Some(0),
        ..Default::default()
    };
    assert_eq!(
        apply_tuned_serve_knobs(
            &mut desktop,
            &knobs,
            ExplicitServeFlags {
                profile: true,
                draft_model: true,
                ..Default::default()
            },
            caps,
        ),
        ["slots=4", "prefill_chunk=64"]
    );
    assert_eq!(desktop.profile, ServeProfile::Desktop);
    assert_eq!(desktop.mtp_draft_k, Some(0));
    assert_eq!(desktop.kv_config.quant, None);
    assert_eq!(desktop.pruned_draft_head, PrunedDraftHeadMode::Off);
}

#[test]
fn a_bad_cached_field_rejects_the_whole_entry_before_serve_config_changes() {
    let dir = TmpPath::dir("serve-knobs", "model");
    fs::write(dir.join("config.json"), r#"{
        "model_type":"qwen3", "num_hidden_layers":2, "hidden_size":64, "num_attention_heads":2
    }"#).unwrap();
    let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(header.as_bytes());
    weights.extend_from_slice(&[0; 4]);
    fs::write(dir.join("model.safetensors"), weights).unwrap();
    let path = dir.join("tune_profile.json");
    let key = current_tune_profile_key(&ModelByteInventory::from_path(&dir).unwrap(), ServeProfile::Desktop);
    let model = build_tiny_model(Device::Cpu, 42, 264);
    let mut cfg = ServeConfig {
        slots: 3,
        prefill_chunk: 512,
        profile: ServeProfile::Desktop,
        mtp_draft_k: Some(0),
        ..Default::default()
    };
    cfg.kv_config.quant = Some(KvQuant::Q8);
    cfg.kv_config.prefill_chunk = Some(512);
    let before = format!("{cfg:?}");
    for (knobs, why) in [
        (r#"[]"#, "invalid serve_knobs object"),
        (
            r#"{"slots":0,"profile":"team"}"#,
            "invalid serve_knobs.slots",
        ),
        (
            r#"{"slots":5,"profile":"team"}"#,
            "invalid serve_knobs.slots",
        ),
        (r#"{"slots":4,"spec_k":5}"#, "invalid serve_knobs.spec_k"),
        (r#"{"slots":4,"spec_k":-1}"#, "invalid serve_knobs.spec_k"),
        (
            r#"{"slots":4,"prefill_chunk":1025}"#,
            "invalid serve_knobs.prefill_chunk",
        ),
        (
            r#"{"slots":4,"prefill_chunk":512.0}"#,
            "invalid serve_knobs.prefill_chunk",
        ),
        (
            r#"{"slots":4,"prefill_chunk":18446744073709551616}"#,
            "invalid serve_knobs.prefill_chunk",
        ),
        (
            r#"{"slots":4,"kv_quant":"q8"}"#,
            "invalid serve_knobs.kv_quant",
        ),
        (
            r#"{"slots":4,"profile":true}"#,
            "invalid serve_knobs.profile",
        ),
        (
            r#"{"slots":4,"pruned_draft_head":256}"#,
            "invalid serve_knobs.pruned_draft_head",
        ),
    ] {
        write_cache(&path, &key, r#"{"t1_gemm_min_m":12}"#, knobs);
        let notice = apply_serve_tune_profile_for_model(
            Some(&path),
            &dir,
            &model,
            &mut cfg,
            ExplicitServeFlags::default(),
            ExecMode::Fast,
            false,
        );
        assert_eq!(
            notice.unwrap(),
            format!("serve: ignoring tune_profile.json entry ({why}); using default static T1"),
            "knobs={knobs}"
        );
        assert_eq!(format!("{cfg:?}"), before, "knobs={knobs}");
        assert_eq!(
            active_t1_thresholds(),
            T1Thresholds::DEFAULT,
            "knobs={knobs}"
        );
    }

    // Prove the same key and model reach the apply path. Null leaves KV and MTP unset in the cache.
    write_cache(
        &path,
        &key,
        "{}",
        r#"{"slots":4,"prefill_chunk":64,"profile":"team","kv_quant":null,"spec_k":null}"#,
    );
    let notice = apply_serve_tune_profile_for_model(
        Some(&path),
        &dir,
        &model,
        &mut cfg,
        ExplicitServeFlags::default(),
        ExecMode::Fast,
        false,
    );
    assert_eq!(
        notice.as_deref(),
        Some(
            "serve: applied tune_profile.json (arch=qwen3; t1=default; serve_knobs: slots=4, prefill_chunk=64, profile=team)"
        )
    );
    assert_eq!((cfg.slots, cfg.profile), (4, ServeProfile::Team));
    assert_eq!(
        (cfg.prefill_chunk, cfg.kv_config.prefill_chunk),
        (64, Some(64))
    );
    assert_eq!(cfg.kv_config.quant, Some(KvQuant::Q8));
    assert_eq!(cfg.mtp_draft_k, Some(0));
}

#[test]
fn desktop_keeps_explicit_draft_and_adapter_choices_at_startup() {
    let mut model = build_tiny_model(Device::Cpu, 42, 264);
    model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default()).unwrap());
    let tok = build_chatml_tokenizer();
    let adapter_dir = TmpPath::new("serve-knobs", "missing-adapter");
    let start = |mtp_draft_k| {
        let cfg = ServeConfig {
            profile: ServeProfile::Desktop,
            mtp_draft_k,
            lora: vec![LoraSpec {
                path: adapter_dir.display().to_string(),
                scale: 0.25,
            }],
            ..Default::default()
        };
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        serve_with_listener_spec(listener, &model, Some(&model), &tok, cfg, None)
    };
    for (mtp, expected) in [
        (
            Some(1),
            "--mtp cannot be combined with --draft-model (choose one speculative decoder)",
        ),
        (
            Some(0),
            "serve: use either model.adapter or ServeConfig::lora (--lora), not both",
        ),
        (
            None,
            "serve: use either model.adapter or ServeConfig::lora (--lora), not both",
        ),
    ] {
        let result = start(mtp);
        assert!(
            matches!(&result, Err(Error::InvalidArgument(msg)) if msg == expected),
            "mtp={mtp:?}: expected {expected:?}, got {:?}",
            result.err()
        );
    }
}

#[test]
fn serve_cli_checks_budget_bounds_and_conflicts_with_other_overrides_present() {
    let model = TmpPath::new("serve-knobs", "missing-target.gguf");
    let draft = model.with_file_name("missing-draft.gguf");
    let adapter = model.with_file_name("missing-adapter.safetensors");
    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args([
                "serve",
                "--cpu",
                "--host=127.0.0.1",
                "--port=0",
                "--profile=code",
            ])
            .arg("--draft-model")
            .arg(&draft)
            .arg("--adapter")
            .arg(&adapter)
            .args(extra)
            .arg(&*model)
            .output()
            .unwrap();
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };

    for (args, expected) in [
        (
            &["--mtp=0", "--mem-budget=1048575"][..],
            "--mem-budget: expected a byte size >= 1M",
        ),
        (
            &["--mtp=0", "--mem-budget=16777216T"][..],
            "--mem-budget: expected a byte size >= 1M",
        ),
        (
            &["--mtp=0", "--memory-budget=2M", "--mem-budget=1048576"][..],
            "--mem-budget / --mem-budget-mib cannot be combined with --memory-budget",
        ),
        (
            &["--mtp=1", "--mem-budget=1048576"][..],
            "--mtp cannot be combined with --draft-model (choose one speculative decoder)",
        ),
    ] {
        let (code, stderr) = run(args);
        assert_eq!(code, Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains(expected),
            "{args:?}: expected {expected:?} in {stderr}"
        );
    }

    let (code, stderr) = run(&["--mtp=0", "--mem-budget=1048576"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("missing-target.gguf"), "{stderr}");
}

#[test]
fn models_config_default_valued_fields_override_tuned_knobs() {
    use rustymetal::serve::config::ExplicitServeOverrides as Explicit;
    use rustymetal::preflight::autotune::{KvChoice, TunedServeKnobs};
    let loaded = rustymetal::serve::parse_router_config_json(r#"{
        "defaults":{"slots":2,"profile":"auto","kv_quant":"none","attn":"exact"},
        "models":[{"alias":"a","path":"a.gguf","mtp_draft_k":0,"pruned_draft_head":"off"},
                  {"alias":"b","path":"b.gguf","prefill_chunk":128}]
    }"#).unwrap();
    let knobs = TunedServeKnobs {
        attn: None,
        slots: Some(4), prefill_chunk: Some(512), kv_quant: Some(KvChoice::Tq4),
        profile: Some(ServeProfile::Code), spec_k: Some(3), pruned_draft_head: Some("256"),
    };
    let caps = ServeModelCapabilities {
        has_mtp: true, has_rmvf_table: true, supports_tq4_kv: true, ..Default::default()
    };
    let mut models = loaded.models.into_iter();
    let mut a = models.next().unwrap().serve;
    assert!(a.explicit_tune_overrides.contains(Explicit::ATTN));
    assert!(!a.explicit_tune_overrides.contains(Explicit::SPEC_MAX_CTX));
    assert_eq!(apply_tuned_serve_knobs(&mut a, &knobs, ExplicitServeFlags::default(), caps), ["prefill_chunk=512"]);
    assert_eq!((a.slots, a.mtp_draft_k, a.profile, a.kv_config.quant), (2, Some(0), ServeProfile::Auto, None));
    assert_eq!(a.pruned_draft_head, PrunedDraftHeadMode::Off);
    let mut b = models.next().unwrap().serve;
    assert_eq!(apply_tuned_serve_knobs(&mut b, &knobs, ExplicitServeFlags::default(), caps), ["spec_k=3", "pruned_draft_head=256"]);
    assert_eq!(b.prefill_chunk, 128);
}
