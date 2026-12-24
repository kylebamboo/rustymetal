use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::Json;
use rustymetal::mtp::pruned_head::{RMVF_HEADER_BYTES, RMVF_MAX_FILE_BYTES, encode_rmvf, read_rmvf_file};
use rustymetal::preflight::autotune::{
    ModelByteInventory, TuneProfileBypassReason, TuneProfileEntryOutcome, TuneProfileKey, current_tune_profile_key,
    detect_model_arch, resolve_tune_profile_entry,
};
use rustymetal::{Error, ExecMode, Result, T1Thresholds};
use std::fs::{self, File};
use std::process::Command;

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
    let quoted = |s: &str| Json::String(s.into()).to_json();
    format!(
        r#"{{"schema_version":1,"entries":[{{"chip_name":{},"macos_build":{},
        "rustymetal_git_sha":{},"model_arch":{},"t1_thresholds":{thresholds},
        "serve_knobs":{{"slots":4}}}}]}}"#,
        quoted(&key.chip_name),
        quoted(&key.macos_build),
        quoted(&key.rustymetal_git_sha),
        quoted(&key.model_arch),
    )
}

#[test]
fn persisted_t1_thresholds_preserve_endpoints_and_reject_invalid_fields() {
    let profile = TmpPath::new("rmx_autotune_bounds", "tune_profile.json");
    let key = current_tune_profile_key("llama");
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
    let key = current_tune_profile_key("llama");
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
