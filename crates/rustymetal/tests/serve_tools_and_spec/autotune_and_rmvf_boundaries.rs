use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::Json;
use rustymetal::mtp::pruned_head::{RMVF_HEADER_BYTES, RMVF_MAX_FILE_BYTES, encode_rmvf, read_rmvf_file};
use rustymetal::preflight::Facts;
use rustymetal::preflight::autotune::{
    KnobSolveRequest, KvChoice, KvQuantCap, ModelByteInventory, TuneProfileBypassReason,
    TuneProfileEntryOutcome, TuneProfileKey, detect_model_arch, resolve_tune_profile_entry, solve_knobs,
};
use rustymetal::{Error, ExecMode, Result, T1Thresholds};
use std::fs::{self, File};
use std::process::Command;

#[path = "../support/swa_ring_fixture.rs"]
mod swa_ring_fixture;

const SEALED_TQ4: KvQuantCap = KvQuantCap::SealedTq4 {
    supports_spec_verify: true,
};

fn assert_format<T: std::fmt::Debug>(result: Result<T>, diagnostic: &str) {
    let err = result.expect_err("malformed fixture was accepted");
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains(diagnostic)),
        "expected {diagnostic:?}, got {err:?}"
    );
}

fn llama_metadata() -> Vec<(&'static str, Value)> {
    vec![
        ("general.architecture", Value::String("llama".into())),
        ("llama.block_count", Value::U32(2)),
        ("llama.embedding_length", Value::U32(64)),
        ("llama.attention.head_count", Value::U32(2)),
        ("llama.attention.head_count_kv", Value::U32(1)),
    ]
}

fn gguf_fixture(metadata: &[(&str, Value)], name: Option<&str>) -> Vec<u8> {
    let metadata: Vec<_> = metadata
        .iter()
        .map(|(key, value)| ((*key).into(), value.clone()))
        .collect();
    let tensors = name
        .into_iter()
        .map(|name| TensorSpec {
            name: name.into(),
            ty: GgmlType::F32,
            dims: vec![1],
        })
        .collect();
    let mut writer = GgufWriter::new(Vec::new(), &metadata, tensors).unwrap();
    if name.is_some() {
        writer.write_tensor(&1.25_f32.to_le_bytes()).unwrap();
    }
    writer.finish().unwrap()
}

#[test]
fn gguf_inventory_requires_complete_headers_and_tensor_extents() {
    let path = TmpPath::new("rmx_autotune_bounds", "model.gguf");
    let mut metadata = llama_metadata();
    // Force a second bounded header read without a large tensor payload.
    metadata.push(("general.description", Value::String("x".repeat(1 << 20))));
    let mut valid = gguf_fixture(&metadata, Some("token_embd.weight"));
    // Drop the writer's padding following the four-byte payload.
    valid.truncate(valid.len() - (32 - 4));
    for (bytes, diagnostic) in [
        (&valid[..23], "metadata count: needs 8 bytes"),
        (&valid[..1 << 20], "value of \"general.description\""),
        (&valid[..valid.len() - 1], "outside the data section"),
    ] {
        fs::write(&path, bytes).unwrap();
        assert_format(ModelByteInventory::from_path(&path), diagnostic);
        assert_eq!(detect_model_arch(&path), None);
    }
    let mut bad_version = valid[..24].to_vec();
    bad_version[4..8].copy_from_slice(&4_u32.to_le_bytes());
    fs::write(&path, bad_version).unwrap();
    assert_format(ModelByteInventory::from_path(&path), "GGUF version 4 is not supported");

    fs::write(&path, valid).unwrap();
    assert_eq!(detect_model_arch(&path).as_deref(), Some("llama"));
    let inventory = ModelByteInventory::from_path(&path).unwrap();
    assert_eq!(inventory.num_layers, 2);
    assert_eq!(inventory.f16_kv_bytes_per_token, 256);
    assert_eq!(inventory.resident_weight_bytes, 4);
    assert_eq!(inventory.embed_bytes, 4);
}

#[test]
fn gguf_inventory_bounds_split_metadata_before_opening_siblings() {
    let first = TmpPath::new("rmx_autotune_bounds", "model-00001-of-00002.gguf");
    let second = first.with_file_name("model-00002-of-00002.gguf");
    for (key, value, diagnostic) in [
        (
            "split.no",
            Value::U64(u64::MAX),
            "GGUF split shard 18446744073709551616 (split.no=18446744073709551615): open shard 1 instead",
        ),
        ("split.no", Value::I64(-1), "split.no must be a non-negative integer"),
        ("split.count", Value::U64(0), "split.count must be positive"),
        (
            "split.count",
            Value::U64(1),
            "split.count (1) mismatches filename shard total (2)",
        ),
        (
            "split.count",
            Value::U64(1025),
            "split.count 1025 exceeds 1024 shard limit",
        ),
    ] {
        let mut metadata = llama_metadata();
        metadata.push((key, value));
        fs::write(&first, gguf_fixture(&metadata, None)).unwrap();
        assert_format(ModelByteInventory::from_path(&first), diagnostic);
    }
    let over_cap = first.with_file_name("model-00001-of-01025.gguf");
    fs::write(&over_cap, gguf_fixture(&llama_metadata(), None)).unwrap();
    assert_format(
        ModelByteInventory::from_path(&over_cap),
        "split filename total 1025 exceeds 1024 shard limit",
    );
    let at_cap = first.with_file_name("model-00001-of-01024.gguf");
    let mut capped_metadata = llama_metadata();
    capped_metadata.push(("split.count", Value::U64(1024)));
    fs::write(&at_cap, gguf_fixture(&capped_metadata, None)).unwrap();
    let err = ModelByteInventory::from_path(&at_cap).expect_err("declared sibling is missing");
    assert!(matches!(err, Error::Io(msg) if msg.contains("model-00002-of-01024.gguf")));

    let mut metadata = llama_metadata();
    metadata.push(("split.count", Value::U64(2)));
    fs::write(&first, gguf_fixture(&metadata, None)).unwrap();
    let err = ModelByteInventory::from_path(&first).expect_err("declared sibling is missing");
    assert!(matches!(err, Error::Io(msg) if msg.contains("model-00002-of-00002.gguf")));
    fs::write(&second, b"GGUF").unwrap();
    assert_format(ModelByteInventory::from_path(&first), "version: needs 4 bytes");

    let sibling_metadata = [("split.no", Value::U64(1)), ("split.count", Value::U64(2))];
    fs::write(&second, gguf_fixture(&sibling_metadata, Some("output.weight"))).unwrap();
    let inventory = ModelByteInventory::from_path(&first).unwrap();
    assert_eq!((inventory.resident_weight_bytes, inventory.lm_head_read_bytes), (4, 4));
}

#[test]
fn hf_inventory_requires_valid_config_and_complete_safetensors_header() {
    let dir = TmpPath::dir("rmx_autotune_bounds", "model");
    let config = dir.join("config.json");
    let tensor = dir.join("model.safetensors");
    assert_format(ModelByteInventory::from_path(&dir), "missing config.json");
    assert_eq!(detect_model_arch(&dir), None);
    fs::write(&config, b"{").unwrap();
    assert_format(ModelByteInventory::from_path(&dir), "invalid JSON");
    assert_eq!(detect_model_arch(&dir), None);
    fs::write(
        &config,
        br#"{"model_type":"qwen3","num_hidden_layers":2,
        "hidden_size":64,"num_attention_heads":2,"num_key_value_heads":1}"#,
    )
    .unwrap();

    let header = br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut valid = (header.len() as u64).to_le_bytes().to_vec();
    valid.extend_from_slice(header);
    valid.extend_from_slice(&1.25_f32.to_le_bytes());
    let malformed_json = [6_u64.to_le_bytes().as_slice(), b"{\"w\":}"].concat();
    for (bytes, diagnostic) in [
        (&valid[..7], "shorter than the 8-byte header length"),
        (
            &valid[..8 + header.len() - 1],
            "header extends past the end of the file",
        ),
        (&valid[..valid.len() - 1], "outside the data section"),
        (malformed_json.as_slice(), "JSON error"),
    ] {
        fs::write(&tensor, bytes).unwrap();
        assert_format(ModelByteInventory::from_path(&dir), diagnostic);
        assert_format(ModelByteInventory::from_path(&tensor), diagnostic);
    }
    fs::write(&tensor, valid).unwrap();
    for path in [dir.as_ref(), tensor.as_path()] {
        assert_eq!(detect_model_arch(path).as_deref(), Some("qwen3"));
        let inventory = ModelByteInventory::from_path(path).unwrap();
        assert_eq!(inventory.num_layers, 2);
        assert_eq!(inventory.f16_kv_bytes_per_token, 256);
        assert_eq!((inventory.embed_bytes, inventory.resident_weight_bytes), (4, 4));
    }
}

fn tune_profile(key: &TuneProfileKey, thresholds: &str) -> String {
    let identity = Json::Object(key.json_fields()).to_json();
    let identity = identity.trim_end_matches('}');
    format!(r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{thresholds},"serve_knobs":{{"slots":4}}}}]}}"#)
}

#[test]
fn persisted_t1_thresholds_preserve_endpoints_and_reject_invalid_fields() {
    let profile = TmpPath::new("rmx_autotune_bounds", "tune_profile.json");
    let key = TuneProfileKey { topology_key: "llama".into(), ..Default::default() };
    let resolve = || resolve_tune_profile_entry(Some(&profile), &key, ExecMode::Fast, false, false);
    for (gemm, mm64, rows, splitk) in [(5, 24, 24, 128), (16, 64, 64, 512)] {
        let thresholds = format!(
            r#"{{"t1_gemm_min_m":{gemm},"t1_gemm_mm64_min_m":{mm64},
            "t1_gguf_act_mm64_min_rows":{rows},"flash_decode_splitk_target_tgs":{splitk},
            "slc_strip_budget_mib":0}}"#
        );
        fs::write(&profile, tune_profile(&key, &thresholds)).unwrap();
        let TuneProfileEntryOutcome::Applied(entry) = resolve() else {
            panic!("inclusive threshold endpoints were refused");
        };
        assert_eq!(
            entry.t1_thresholds,
            T1Thresholds {
                t1_gemm_min_m: gemm,
                t1_gemm_mm64_min_m: mm64,
                t1_gguf_act_mm64_min_rows: rows,
                flash_decode_splitk_target_tgs: splitk,
                slc_strip_budget_mib: 0,
                ..T1Thresholds::DEFAULT
            }
        );
        assert_eq!(entry.serve_knobs.unwrap().slots, Some(4));
    }

    for (thresholds, diagnostic) in [
        (r#"{"t1_gemm_min_m":4294967296}"#, "invalid t1_gemm_min_m"),
        (
            r#"{"t1_gemm_mm64_min_m":23}"#,
            "t1_gemm_mm64_min_m=23 outside tested bounds [24..=64]",
        ),
        (
            r#"{"t1_gguf_act_mm64_min_rows":65}"#,
            "t1_gguf_act_mm64_min_rows=65 outside tested bounds [24..=64]",
        ),
        (
            r#"{"flash_decode_splitk_target_tgs":513}"#,
            "flash_decode_splitk_target_tgs=513 outside tested bounds [128..=512]",
        ),
        (
            r#"{"slc_strip_budget_mib":1}"#,
            "slc_strip_budget_mib=1 outside tested bounds [0..=0]",
        ),
        (
            r#"{"flash_decode_splitk_target_tgs":128.0}"#,
            "invalid flash_decode_splitk_target_tgs",
        ),
    ] {
        fs::write(&profile, tune_profile(&key, thresholds)).unwrap();
        let outcome = resolve();
        assert!(
            matches!(&outcome, TuneProfileEntryOutcome::Ignored { warning } if warning.contains(diagnostic)),
            "expected {diagnostic:?}, got {outcome:?}"
        );
    }
}

#[test]
fn no_tune_profile_bypasses_even_a_matching_cache_and_cli_leaves_it_intact() {
    let root = TmpPath::dir("rmx_autotune_bounds", "isolated");
    let cache = root.join("cache");
    let profile = cache.join("rustymetal/tune_profile.json");
    fs::create_dir_all(profile.parent().unwrap()).unwrap();
    let key = TuneProfileKey { topology_key: "llama".into(), ..Default::default() };
    let matching = tune_profile(&key, r#"{"t1_gemm_min_m":5}"#);
    fs::write(&profile, &matching).unwrap();
    let resolve = |no_profile| resolve_tune_profile_entry(Some(&profile), &key, ExecMode::Fast, false, no_profile);
    let TuneProfileEntryOutcome::Applied(entry) = resolve(false) else {
        panic!("matching profile must be eligible before bypass");
    };
    assert_eq!(entry.t1_thresholds.t1_gemm_min_m, 5);
    assert_eq!(entry.serve_knobs.unwrap().slots, Some(4));
    let bypass = TuneProfileEntryOutcome::Bypassed {
        reason: TuneProfileBypassReason::NoTuneProfile,
    };
    assert_eq!(resolve(true), bypass);

    let model = root.join("model.gguf");
    fs::write(&model, gguf_fixture(&llama_metadata(), Some("token_embd.weight"))).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["tune", "--dry-run", "--no-tune-profile", "--model"])
        .arg(&model)
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_CACHE_HOME", &cache)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(
        stderr.contains("ignoring existing tune_profile.json; seeding from static T1 defaults"),
        "{stderr}"
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("tune (dry-run): arch=llama"));
    assert_eq!(fs::read_to_string(&profile).unwrap(), matching);

    fs::write(&profile, b"{").unwrap();
    assert!(matches!(resolve(false), TuneProfileEntryOutcome::Ignored { .. }));
    assert_eq!(resolve(true), bypass);
}

#[test]
fn rmvf_open_checks_byte_limit_before_header_and_exact_payload_afterward() {
    let path = TmpPath::new("rmx_autotune_bounds", "mtp_vocab_freq.bin");
    let sha = [0x5a; 32];
    let vocab = 17_u32;
    let read = || read_rmvf_file(&path, vocab as usize, &sha);
    let valid = encode_rmvf(vocab, sha, &[vocab - 1, 0]);
    fs::write(&path, &valid).unwrap();
    let table = read().unwrap();
    assert_eq!(table.vocab_size, vocab);
    assert_eq!(table.tokenizer_sha256, sha);
    assert_eq!(table.token_ids, [16, 0]);

    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 1;
    let mut bad_version = valid.clone();
    bad_version[7] = 2;
    let mut bad_count = valid.clone();
    bad_count[RMVF_HEADER_BYTES - 4..RMVF_HEADER_BYTES].copy_from_slice(&u32::MAX.to_le_bytes());
    for (bytes, diagnostic) in [
        (
            valid[..RMVF_HEADER_BYTES - 1].to_vec(),
            "header truncated (47 < 48 bytes)",
        ),
        (
            valid[..valid.len() - 1].to_vec(),
            "byte length 55 != expected 56 for count 2",
        ),
        (bad_magic, "invalid magic or unsupported version"),
        (bad_version, "invalid magic or unsupported version"),
        (bad_count, "count 4294967295 exceeds vocab_size 17"),
        (
            encode_rmvf(vocab, [0xa5; 32], &[0]),
            "tokenizer_sha256 does not match loaded tokenizer",
        ),
        (encode_rmvf(vocab, sha, &[vocab]), "token_id 17 >= vocab_size 17"),
    ] {
        fs::write(&path, bytes).unwrap();
        assert_format(read(), diagnostic);
    }

    fs::write(&path, valid).unwrap();
    let file = File::options().write(true).open(&path).unwrap();
    file.set_len(RMVF_MAX_FILE_BYTES as u64).unwrap();
    assert_format(read(), "byte length 16777216 != expected 56 for count 2");
    file.set_len(RMVF_MAX_FILE_BYTES as u64 + 1).unwrap();
    assert_format(read(), "file size 16777217 exceeds 16777216 byte limit");
}

fn arch_inventory(arch: &str, fields: &[(&str, Value)], tensors: &[(&str, GgmlType)]) -> ModelByteInventory {
    let path = TmpPath::new("autotune_arch", "model.gguf");
    let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
    metadata.extend(fields.iter().map(|(name, v)| (format!("{arch}.{name}"), v.clone())));
    let specs = tensors.iter().map(|(name, ty)| TensorSpec {
        name: (*name).into(), ty: *ty, dims: vec![ty.block_size()],
    }).collect();
    let mut writer = GgufWriter::new(Vec::new(), &metadata, specs).unwrap();
    for &(_, ty) in tensors {
        writer.write_tensor(&vec![0; ty.type_size()]).unwrap();
    }
    fs::write(&path, writer.finish().unwrap()).unwrap();
    ModelByteInventory::from_path(&path).unwrap()
}

#[test]
fn raw_tq4_estimate_is_independent_of_solver_legality() {
    let facts = Facts { physical_memory: Some(8 << 30), ..Default::default() };
    let request = KnobSolveRequest::default();
    for (head_dim, raw_bytes, cap, choice) in [
        (16, 34, KvQuantCap::None, KvChoice::F16),
        (64, 136, SEALED_TQ4, KvChoice::Tq4),
    ] {
        let inv = arch_inventory("llama", &[
            ("block_count", Value::U32(2)),
            ("embedding_length", Value::U32(head_dim * 2)),
            ("attention.head_count", Value::U32(2)),
            ("attention.head_count_kv", Value::U32(1)),
            ("attention.key_length", Value::U32(head_dim)),
        ], &[("blk.0.attn_q.weight", GgmlType::F32)]);
        assert_eq!(inv.tq4_kv_bytes_per_token, Some(raw_bytes));
        assert_eq!(inv.arch_caps.kv_quant_cap, cap);
        assert_eq!(solve_knobs(&inv, &facts, &request).unwrap().kv_choice, choice);
    }
}

#[test]
fn gemma4_donor_kv_geometry_and_weight_class() {
    for (layers, hidden, shared, moe, ty, tag) in [
        (60, 5376, 0, false, GgmlType::BF16, "gemma4:dense-swa5to1:60L-5376d-4kv-512hd:bf16"),
        (30, 2816, 0, true, GgmlType::Q4_0, "gemma4:parmoe128x8-swa5to1:30L-2816d-4kv-512hd:q4_0"),
        (42, 2560, 18, false, GgmlType::Q4_K, "gemma4:ple-kvshare:42L-2560d-2kv-256hd:q4_k"),
    ] {
        let donors = layers - shared;
        let heads = if shared > 0 { 2 } else { 4 };
        let global_dim = if shared > 0 { 256 } else { 512 };
        let mut per_layer = vec![heads; donors as usize];
        per_layer.resize(layers as usize, 0);
        let inv = arch_inventory("gemma4", &[
            ("block_count", Value::U32(layers)),
            ("embedding_length", Value::U32(hidden)),
            ("embedding_length_per_layer_input", Value::U32(u32::from(shared > 0) * 256)),
            ("attention.head_count_kv", Value::Array(ArrayValue::U32(per_layer))),
            ("attention.shared_kv_layers", Value::U32(shared)),
            ("attention.key_length", Value::U32(global_dim)),
            ("attention.key_length_swa", Value::U32(256)),
            ("attention.sliding_window", Value::U32(1024)),
            ("attention.sliding_window_pattern", Value::U32(6)),
            ("expert_count", Value::U32(u32::from(moe) * 128)),
            ("expert_used_count", Value::U32(u32::from(moe) * 8)),
        ], &[("blk.0.attn_q.weight", ty)]);
        let global = donors / 6;
        let swa = donors - global;
        assert_eq!(inv.arch_caps.topology_key, tag);
        assert_eq!(inv.arch_caps.global_layer_count, global as usize);
        assert_eq!(inv.arch_caps.swa_layer_count, swa as usize);
        assert_eq!(inv.f16_kv_bytes_per_token, u64::from((global * global_dim + swa * 256) * heads * 4));
        assert_eq!(inv.num_hybrid_layers, 0);
        assert_eq!(inv.hybrid_state_bytes_per_slot_snapshot, 0);
        assert_eq!(inv.arch_caps.supports_batched_decode, shared == 0);
        assert_eq!(inv.arch_caps.kv_quant_cap, SEALED_TQ4);
        assert!(inv.arch_caps.swa_storage_is_ring);
    }
}

#[test]
fn gemma4_shared_global_donor_supports_sealed_kv_verification() -> Result<()> {
    use rustymetal::gguf::Gguf;
    use rustymetal::kvcache::{KvCacheConfig, KvPlane, KvQuant};
    use rustymetal::{Device, Dtype};

    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("autotune-gemma4-sealed-donor", "model.gguf");
    swa_ring_fixture::write_gemma4_ring_fixture_window(&path, true, 4);
    let inv = ModelByteInventory::from_path(&path)?;
    assert_eq!(inv.arch_caps.kv_quant_cap, SEALED_TQ4);
    let mut model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    use rustymetal::offload::cli::resolve_kv_at_load;
    use rustymetal::serve::{ServeConfig, profile::ServeModelCapabilities};
    let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() };
    assert!(ServeModelCapabilities::for_model(&model, &path, &ServeConfig::default()).supports_tq4_kv);
    let load = |cfg, explicit| resolve_kv_at_load("test", &model, cfg, Some(&path), 128, 1, explicit);
    assert_eq!(load(cfg, false)?.quant, Some(KvQuant::SealedTq4));
    for protect in [false, true] {
        assert!(matches!(load(KvCacheConfig { tq4_protect_boundaries: protect, ..cfg }, true),
            Err(rustymetal::Error::InvalidArgument(s))
            if s == "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4; sealed KV protects its 16 sinks and 80-row live tail in BF16/F16"));
    }
    use rustymetal::serve::config::{ExplicitServeOverrides, parse_router_config_json};
    let parsed = parse_router_config_json(r#"{"defaults":{"kv_quant":"tq4","kv_tq4_protect_boundaries":false},
        "models":[{"path":"model.gguf"}]}"#)?;
    let cfg = &parsed.models[0].serve;
    let explicit = cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::TQ4_BOUNDARIES);
    assert!(explicit && !cfg.kv_config.tq4_protect_boundaries);
    assert!(matches!(load(cfg.kv_config, explicit), Err(rustymetal::Error::InvalidArgument(s))
        if s.starts_with("--[no-]kv-tq4-protect-boundaries applies only to legacy")));
    model.exec_mode = ExecMode::Exact;
    let mut cache = model.new_cache_with(KvCacheConfig {
        quant: Some(KvQuant::TqK4V2),
        store_dtype: Some(Dtype::BF16),
        ..Default::default()
    })?;
    assert_eq!(cache.num_layers(), 2);
    model.forward(&[3; 79], &mut cache, true)?.eval()?;
    cache.forward_speculative(&model, &[7; 16])?.eval()?;
    assert_eq!(cache.len(), 95);
    cache.truncate_speculative(83)?;
    let logits = model.forward(&[11], &mut cache, true)?.to_vec()?;
    assert!(logits.iter().all(|x| x.is_finite()));
    assert_eq!(cache.len(), 84);
    let (local_k, local_v) = cache.planes(0).unwrap();
    assert_eq!(local_k.as_single().unwrap().dtype(), Dtype::BF16);
    assert_eq!(local_v.as_single().unwrap().dtype(), Dtype::BF16);
    assert!(matches!(cache.planes(1), Some((KvPlane::Sealed(_), KvPlane::Sealed(_)))));
    let gemma = model.gemma4.as_mut().unwrap();
    gemma.config.is_swa.fill(true);
    let default_cfg = ServeConfig::default();
    assert!(!ServeModelCapabilities::for_model(&model, &path, &default_cfg).supports_tq4_kv);
    let compact = KvCacheConfig { quant: Some(KvQuant::TqK3V2), ..Default::default() };
    assert!(model.new_cache_with(compact).is_err());
    Ok(())
}

#[test]
fn muse_and_gemma4_zero_period_use_global_kv_geometry() {
    for (period, global, swa, topology) in [
        (0, 52, 0, "muse:dense:52L-6656d-2kv-128hd:q6_k"),
        (1, 52, 0, "muse:dense:52L-6656d-2kv-128hd:q6_k"),
        (4, 13, 39, "muse:dense-swa3to1:52L-6656d-2kv-128hd:q6_k"),
    ] {
        for kv_heads in [Value::U32(2), Value::Array(ArrayValue::U32(vec![2; 52]))] {
            let muse = arch_inventory("muse-glimmer", &[
                ("block_count", Value::U32(52)), ("embedding_length", Value::U32(6656)),
                ("attention.head_count_kv", kv_heads), ("attention.key_length", Value::U32(128)),
                ("attention.sliding_window", Value::U32(2048)), ("attention.sliding_window_pattern", Value::U32(period)),
            ], &[("blk.0.attn_q.weight", GgmlType::Q6_K)]);
            let caps = &muse.arch_caps;
            assert_eq!(caps.topology_key, topology);
            assert_eq!((caps.global_layer_count, caps.swa_layer_count), (global as usize, swa as usize));
            assert_eq!(caps.swa_window, (swa > 0).then_some(2048));
            assert!(caps.swa_storage_is_ring);
            assert_eq!(caps.kv_quant_cap, SEALED_TQ4);
            assert_eq!(muse.f16_kv_bytes_per_token, 53_248);
            assert!(!caps.supports_batched_decode);
        }
    }

    for kv_heads in [Value::U32(2), Value::Array(ArrayValue::U32(vec![2, 2, 2, 2, 0, 0]))] {
        let gemma = arch_inventory("gemma4", &[
            ("block_count", Value::U32(6)), ("embedding_length", Value::U32(2560)),
            ("attention.head_count_kv", kv_heads), ("attention.key_length", Value::U32(512)),
            ("attention.key_length_swa", Value::U32(256)), ("attention.shared_kv_layers", Value::U32(2)),
            ("attention.sliding_window", Value::U32(1024)), ("attention.sliding_window_pattern", Value::U32(0)),
        ], &[("blk.0.attn_q.weight", GgmlType::BF16)]);
        let caps = &gemma.arch_caps;
        assert_eq!((caps.global_layer_count, caps.swa_layer_count, caps.swa_window), (4, 0, None));
        assert_eq!(caps.max_head_dim, 512);
        assert_eq!(caps.kv_quant_cap, SEALED_TQ4);
        assert_eq!(gemma.f16_kv_bytes_per_token, 16_384);
    }
}

#[test]
fn nemochonk_nano_bills_f32_index_keys_at_header_width() {
    let mut schedule = vec![0; 41];
    for i in [4, 9, 14, 19, 24, 29, 34, 39, 40] { schedule[i] = 1; }
    let mut expert_counts = vec![10; 40];
    expert_counts[0] = 0;
    let mut fields = vec![
        ("block_count", Value::U32(41)), ("nextn_predict_layers", Value::U32(1)),
        ("embedding_length", Value::U32(3072)), ("attention.key_length", Value::U32(256)),
        ("attention.head_count_kv", Value::Array(ArrayValue::U32(schedule))),
        ("expert_count", Value::U32(512)),
        ("expert_used_count", Value::Array(ArrayValue::U32(expert_counts))),
        ("ssm.group_count", Value::U32(24)), ("ssm.time_step_rank", Value::U32(24)),
        ("ssm.inner_size", Value::U32(1536)), ("ssm.state_size", Value::U32(128)),
    ];
    let tensors = [("blk.0.ffn_up_exps.weight", GgmlType::MXFP4), ("blk.0.ffn_down_exps.weight", GgmlType::MXFP4),
        ("blk.40.attn_q.weight", GgmlType::F32)];
    let nemo = arch_inventory("nemochonk", &fields, &tensors);
    assert_eq!(nemo.arch_caps.topology_key, "nemochonk:gdp3-moe512x10:40L-3072d-1kv-256hd:mxfp4");
    assert_eq!(nemo.num_hybrid_layers, 32);
    assert_eq!(nemo.arch_caps.global_layer_count, 8);
    assert_eq!(nemo.hybrid_state_bytes_per_slot_snapshot, 32 * (24 * 64 * 128 * 4 + 3 * 24 * (128 + 3 * (128 + 64)) * 2));
    assert_eq!(nemo.f16_kv_bytes_per_token, 12_288);
    assert_eq!(nemo.mtp_region.unwrap().dense_bytes, 4);
    // Each 17-byte file block expands to an 18-byte resident split-plane block.
    assert_eq!(nemo.regions[0].routed_expert_pool_bytes, 2 * 18);
    assert!(nemo.arch_caps.is_moe && nemo.arch_caps.pre_attn_moe);
    assert!(!nemo.arch_caps.supports_batched_decode);
    assert_eq!(nemo.arch_caps.kv_quant_cap, KvQuantCap::None);
    fields.push(("attention.indexer.key_length", Value::U32(64)));
    assert_eq!(arch_inventory("nemochonk", &fields, &tensors).f16_kv_bytes_per_token, 10_240);
}

#[test]
fn glm5_default_interval_header_caps() {
    let glm = arch_inventory("glm5next", &[
        ("block_count", Value::U32(46)), ("nextn_predict_layers", Value::U32(1)),
        ("embedding_length", Value::U32(4096)), ("attention.kv_lora_rank", Value::U32(512)),
        ("rope.dimension_count", Value::U32(64)), ("full_attention_interval", Value::U32(4)),
        ("attention.index_kpool", Value::U32(4)), ("attention.indexer.top_k", Value::U32(2048)),
        ("hc_mult", Value::U32(4)), ("expert_count", Value::U32(288)), ("expert_used_count", Value::U32(8)),
    ], &[("blk.0.ffn_up_exps.weight", GgmlType::Q4_K)]);
    assert_eq!(glm.arch_caps.topology_key, "glm5:kda-mla-mhc4-moe288x8:45L-4096d-1kv-576hd:q4_k");
    assert_eq!(glm.num_hybrid_layers, 34);
    assert_eq!(glm.arch_caps.full_attention_interval, Some(4));
    assert_eq!(glm.arch_caps.index_kpool, Some(4));
    assert_eq!(glm.arch_caps.index_topk, Some(2048));
    assert_eq!(glm.arch_caps.default_mtp_k, 3);
    assert!(glm.arch_caps.supports_batched_decode);
    assert_eq!(glm.arch_caps.kv_quant_cap, KvQuantCap::None);
}

#[test]
fn glm5_gguf_explicit_schedule_and_loop_defaults_count_logical_dsa_rows() {
    for schedule in [
        ArrayValue::String(["dsa", "kda", "full_attention", "deepseek_sparse_attention"].map(String::from).to_vec()),
        ArrayValue::U32(vec![1, 0, 1, 1]),
    ] {
        let explicit = arch_inventory("glm5next", &[
            ("block_count", Value::U32(5)), ("nextn_predict_layers", Value::U32(1)),
            ("embedding_length", Value::U32(4096)), ("attention.head_count_kv", Value::U32(1)),
            ("mhc.stream_count", Value::U32(2)), ("layer_types", Value::Array(schedule)),
        ], &[("blk.0.attn_q.weight", GgmlType::Q4_K)]);
        assert_eq!((explicit.num_hybrid_layers, explicit.arch_caps.global_layer_count), (1, 3));
        assert_eq!(explicit.f16_kv_bytes_per_token, 3 * 576 * 2);
        assert_eq!(explicit.arch_caps.hc_mult, Some(2));
    }
    for arch in ["glm_loop", "glm_loop_text"] {
        let looped = arch_inventory(arch, &[
            ("block_count", Value::U32(4)), ("embedding_length", Value::U32(4096)),
            ("loop_start", Value::U32(1)), ("loop_end", Value::U32(3)), ("loop_cycles", Value::U32(2)),
            ("attention.head_count_kv", Value::U32(1)),
        ], &[("blk.0.attn_q.weight", GgmlType::Q4_K)]);
        assert_eq!((looped.num_hybrid_layers, looped.arch_caps.global_layer_count), (0, 4));
        assert_eq!(looped.arch_caps.swa_layer_count, 2);
        assert_eq!(looped.f16_kv_bytes_per_token, 6 * 576 * 2);
        assert_eq!(looped.arch_caps.hc_mult, Some(1));
        assert_eq!(looped.arch_caps.index_kpool, Some(1));
        assert_eq!(looped.arch_caps.topology_key, format!("{arch}:mla-mhc1-dense:6L-4096d-1kv-576hd:q4_k"));
    }
}

#[test]
fn glm5_gguf_rejects_malformed_explicit_schedules() {
    let model = TmpPath::new("autotune_arch", "glm5_invalid_schedule.gguf");
    for (schedule, message) in [
        (Value::U32(0), "glm5next.layer_types must be a string or u32 array"),
        (Value::Array(ArrayValue::U32(vec![0])), "glm5next.layer_types length 1 != block_count 2"),
        (Value::Array(ArrayValue::String(vec!["kda".into(), "unknown".into()])),
         "unknown glm5 layer_type \"unknown\""),
    ] {
        let metadata = [
            ("general.architecture", Value::String("glm5next".into())),
            ("glm5next.block_count", Value::U32(2)),
            ("glm5next.layer_types", schedule),
        ];
        fs::write(&model, gguf_fixture(&metadata, Some("token_embd.weight"))).unwrap();
        assert_format(ModelByteInventory::from_path(&model), message);
    }
}

#[test]
fn glm_loop_hf_headers_default_to_all_dsa() {
    let root = TmpPath::dir("autotune_arch", "glm_loop_hf");
    let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0; 2]);
    fs::write(root.join("model.safetensors"), bytes).unwrap();
    for arch in ["glm_loop", "glm_loop_text"] {
        fs::write(root.join("config.json"), format!(r#"{{"model_type":"{arch}","num_hidden_layers":4,
            "hidden_size":4096,"loop_start_layer":1,"loop_end_layer":3,"loop_cycles":2}}"#)).unwrap();
        let inv = ModelByteInventory::from_path(&root).unwrap();
        assert_eq!((inv.num_hybrid_layers, inv.arch_caps.global_layer_count), (0, 4));
        assert_eq!(inv.arch_caps.swa_layer_count, 2);
        assert_eq!(inv.f16_kv_bytes_per_token, 6 * 576 * 2);
        assert_eq!(inv.arch_caps.hc_mult, Some(1));
        assert_eq!(inv.arch_caps.index_kpool, Some(1));
        assert_eq!(inv.arch_caps.topology_key, format!("{arch}:mla-mhc1-dense:6L-4096d-1kv-576hd:bf16"));
    }
    let config = root.join("config.json");
    let write = |types| fs::write(&config, format!(r#"{{"model_type":"glm5next","num_hidden_layers":4,
        "hidden_size":4096,"loop_start_layer":1,"loop_end_layer":3,"loop_cycles":2,"layer_types":{types}}}"#)).unwrap();
    write(r#"["dsa","kda","full_attention","indexed_attention"]"#);
    let mixed = ModelByteInventory::from_path(&root).unwrap();
    assert_eq!((mixed.num_hybrid_layers, mixed.arch_caps.global_layer_count), (2, 3));
    assert_eq!(mixed.arch_caps.swa_layer_count, 1);
    assert_eq!(mixed.f16_kv_bytes_per_token, 4 * 576 * 2);
    for (types, message) in [
        (r#"["kda"]"#, "glm5next.layer_types length 1 != num_hidden_layers 4"),
        (r#"["dsa",1,"kda","dsa"]"#, "glm5next.layer_types must be a string array"),
    ] {
        write(types);
        assert_format(ModelByteInventory::from_path(&root), message);
    }
}

#[test]
fn hf_gemma4_and_sidecar_headers_charge_only_private_weights() {
    let root = TmpPath::dir("autotune_arch", "target");
    fs::write(root.join("config.json"), r#"{"model_type":"gemma4","text_config":{
        "num_hidden_layers":6,"hidden_size":2560,"num_attention_heads":8,
        "num_key_value_heads":2,"head_dim":256,"num_global_key_value_heads":4,"attention_k_eq_v":true,
        "sliding_window":512,"num_kv_shared_layers":1,"hidden_size_per_layer_input":256,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention",
            "sliding_attention","full_attention","sliding_attention"]}}"#).unwrap();
    let weights = |file: &std::path::Path| {
        let header = r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
        "model.layers.0.draft.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0; 4]);
        fs::write(file, bytes).unwrap();
    };
    weights(&root.join("model.safetensors"));
    let mut inv = ModelByteInventory::from_path(&root).unwrap();
    assert_eq!(inv.num_hybrid_layers, 0);
    assert_eq!(inv.f16_kv_bytes_per_token, 4 * (4 * 2 * 256 + 4 * 512));
    assert_eq!(inv.tq4_kv_bytes_per_token, Some(2 * (4 * 2 * 256 + 4 * 512) * 34 / 64));
    assert_eq!(inv.arch_caps.kv_quant_cap, SEALED_TQ4);
    assert_eq!(inv.arch_caps.swa_window, Some(512));
    assert!(!inv.arch_caps.supports_batched_decode);
    assert_eq!(inv.draft_key(), "none");

    let draft = root.join("draft_head");
    fs::create_dir(&draft).unwrap();
    let config = draft.join("config.json");
    fs::write(&config, r#"{"shortlist_k":512,"num_hidden_layers":2,"num_key_value_heads":2,"head_dim":128}"#).unwrap();
    weights(&draft.join("model.safetensors"));
    inv.attach_draft_head_header(&draft).unwrap();
    assert_eq!(inv.draft_key(), "sidecar:512");
    assert_eq!(inv.draft_swa_kv_bytes_per_slot, 2 * 2 * 128 * 4 * 1024);
    assert_eq!(inv.draft_head_region.as_ref().unwrap().resident_bytes(), 2);
    assert_eq!(inv.embed_bytes, 2);
    fs::write(&config, r#"{"shortlist_k":512,"num_hidden_layers":8,"num_key_value_heads":2,"head_dim":128}"#).unwrap();
    assert_format(inv.attach_draft_head_header(&draft), "draft head 1024-token KV ring must be smaller than 8 MiB");
    assert_eq!(inv.draft_swa_kv_bytes_per_slot, 2 * 2 * 128 * 4 * 1024);
}

#[test]
fn v2_profile_isolation_and_v1_warning() {
    use rustymetal::preflight::autotune::{apply_serve_tune_profile, wired_ram_bucket_gib};
    let path = TmpPath::new("autotune_v2", "tune_profile.json");
    let key = TuneProfileKey {
        gpu_cores: 60, wired_ram_bucket_gib: wired_ram_bucket_gib(96 << 30),
        topology_key: "gemma4:dense-swa5to1:60L-5376d-4kv-512hd:bf16".into(),
        draft_key: "none".into(), serve_profile: "team".into(), ..Default::default()
    };
    fs::write(&path, tune_profile(&key, r#"{"t1_gemm_min_m":12}"#)).unwrap();
    let resolve = |key: &TuneProfileKey| resolve_tune_profile_entry(Some(&path), key, ExecMode::Fast, false, false);
    assert!(matches!(resolve(&key), TuneProfileEntryOutcome::Applied(_)));
    for other in [
        TuneProfileKey { gpu_cores: 80, ..key.clone() },
        TuneProfileKey { wired_ram_bucket_gib: wired_ram_bucket_gib(512 << 30), ..key.clone() },
    ] {
        assert!(matches!(resolve(&other), TuneProfileEntryOutcome::Ignored { .. }));
    }
    for other in [
        TuneProfileKey { topology_key: key.topology_key.replace("bf16", "q4_k"), ..key.clone() },
        TuneProfileKey { topology_key: "gemma4:ple-kvshare:42L-2560d-2kv-256hd:q4_k".into(), ..key.clone() },
        TuneProfileKey { draft_key: "inline_mtp".into(), ..key.clone() },
        TuneProfileKey { draft_key: "sidecar:512".into(), ..key.clone() },
        TuneProfileKey { serve_profile: "batch".into(), ..key.clone() },
    ] {
        assert_eq!(resolve(&other), TuneProfileEntryOutcome::Missing);
    }
    fs::write(&path, r#"{"schema_version":1,"entries":[{}]}"#).unwrap();
    let (thresholds, notice) = apply_serve_tune_profile(Some(&path), &key, ExecMode::Fast, false, false);
    assert_eq!(thresholds, T1Thresholds::DEFAULT);
    assert_eq!(notice.as_deref(), Some("serve: ignoring tune_profile.json entry (schema_version mismatch (expected 2, found 1)); using default static T1"));
}

#[test]
fn sealed_header_eligibility_uses_global_donor_width() {
    let hf = TmpPath::dir("sealed_mixed_dims", "target");
    let header = r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0; 2]);
    fs::write(hf.join("model.safetensors"), bytes).unwrap();
    for (global, swa, shared, expected) in [
        (128, 192, 0, SEALED_TQ4),
        (192, 256, 0, KvQuantCap::None),
        (128, 128, 1, KvQuantCap::None),
    ] {
        let gguf = arch_inventory("gemma4", &[
            ("block_count", Value::U32(2)),
            ("embedding_length", Value::U32(768)),
            ("attention.head_count_kv", Value::Array(ArrayValue::U32(vec![1, 1 - shared]))),
            ("attention.shared_kv_layers", Value::U32(shared)),
            ("attention.key_length", Value::U32(global)),
            ("attention.key_length_swa", Value::U32(swa)),
            ("attention.sliding_window", Value::U32(16)),
            ("attention.sliding_window_pattern", Value::U32(2)),
        ], &[("blk.0.attn_q.weight", GgmlType::BF16)]);
        fs::write(hf.join("config.json"), format!(r#"{{"model_type":"gemma4","text_config":{{
            "num_hidden_layers":2,"hidden_size":768,"num_attention_heads":4,
            "num_key_value_heads":1,"head_dim":{swa},"global_head_dim":{global},
            "sliding_window":16,"num_kv_shared_layers":{shared},
            "layer_types":["sliding_attention","full_attention"]}}}}"#)).unwrap();
        let hf_inv = ModelByteInventory::from_path(&hf).unwrap();
        for inv in [gguf, hf_inv] {
            assert_eq!(inv.arch_caps.max_head_dim, swa as usize);
            assert_eq!(inv.arch_caps.kv_quant_cap, expected, "{global}/{swa}, shared={shared}");
        }
    }
}

#[test]
fn sealed_autotune_cap_controls_speculative_kv_choice() {
    let facts = Facts { physical_memory: Some(8 << 30), ..Default::default() };
    let mut inv = arch_inventory("llama", &[
        ("block_count", Value::U32(2)),
        ("embedding_length", Value::U32(128)),
        ("attention.head_count", Value::U32(2)),
        ("attention.head_count_kv", Value::U32(1)),
    ], &[("blk.0.attn_q.weight", GgmlType::F32)]);
    assert_eq!(inv.arch_caps.kv_quant_cap, SEALED_TQ4);
    for (cap, draft, supported, expected) in [
        (SEALED_TQ4, true, true, KvChoice::Tq4),
        (SEALED_TQ4, true, false, KvChoice::F16),
        (KvQuantCap::SealedTq4 { supports_spec_verify: false }, true, true, KvChoice::F16),
        (KvQuantCap::LegacyTq4, true, true, KvChoice::F16),
        (KvQuantCap::LegacyTq4, false, true, KvChoice::Tq4),
        (KvQuantCap::Q8Only, false, true, KvChoice::F16),
    ] {
        inv.arch_caps.kv_quant_cap = cap;
        let req = KnobSolveRequest {
            spec_k: if draft { 4 } else { 0 }, uses_mtp_or_draft: draft,
            tq4_supported: supported, ..Default::default()
        };
        let solved = solve_knobs(&inv, &facts, &req).unwrap();
        assert_eq!((solved.slots, solved.ctx_size), (req.target_slots, req.target_ctx));
        assert_eq!(solved.kv_choice, expected, "{cap:?}, draft={draft}, supported={supported}");
    }
}
