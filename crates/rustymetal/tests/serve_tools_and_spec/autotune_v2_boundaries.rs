//! V2 cache identity, persistence, and header-only inventory boundaries.

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::{self, Json};
use rustymetal::preflight::Facts;
use rustymetal::preflight::autotune::{
    KnobSolveRequest, KvChoice, KvQuantCap, ModelByteInventory, TUNE_PROFILE_MAX_BYTES,
    TuneProfileEntryOutcome, TuneProfileKey, format_ignore_warning, resolve_tune_profile_entry,
    solve_knobs,
};
use rustymetal::{Error, ExecMode, T1Thresholds};
use std::fs::{self, File};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;

// Exercise the CLI's writer directly without invoking a live tuning session.
#[allow(dead_code)]
#[path = "../../src/bin/cli/tune/profile_io.rs"]
mod profile_io;
use profile_io::{ServeKnobs, TuneProfileEntry, validate_output_paths, write_tune_profile_atomic};

fn key() -> TuneProfileKey {
    TuneProfileKey {
        chip_name: "fixture chip".into(),
        gpu_cores: 32,
        wired_ram_bucket_gib: 48,
        macos_build: "fixture build".into(),
        rustymetal_git_sha: "fixture revision".into(),
        topology_key: "llama:dense:2L-128d-1kv-64hd:f32".into(),
        draft_key: "none".into(),
        serve_profile: "team".into(),
    }
}

fn entry(key: TuneProfileKey, min_m: u32) -> TuneProfileEntry {
    TuneProfileEntry {
        key,
        t1_thresholds: T1Thresholds {
            t1_gemm_min_m: min_m,
            ..T1Thresholds::DEFAULT
        },
        serve_knobs: ServeKnobs {
            slots: 4,
            ..Default::default()
        },
        updated_unix_secs: 1,
    }
}

fn write_document(path: &Path, entries: &[TuneProfileEntry]) {
    let entries = entries.iter().map(TuneProfileEntry::to_json).collect();
    let doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(2)),
        ("entries".into(), Json::Array(entries)),
    ]);
    fs::write(path, doc.to_json()).unwrap();
}

fn resolve(path: &Path, key: &TuneProfileKey) -> TuneProfileEntryOutcome {
    resolve_tune_profile_entry(Some(path), key, ExecMode::Fast, false, false)
}

fn assert_ignored(path: &Path, key: &TuneProfileKey, diagnostic: &str) {
    let outcome = resolve(path, key);
    assert!(
        matches!(&outcome, TuneProfileEntryOutcome::Ignored { warning }
            if warning.contains(diagnostic) && warning.ends_with("using default static T1")),
        "expected {diagnostic:?}, got {outcome:?}",
    );
}

fn assert_applied(path: &Path, key: &TuneProfileKey, min_m: u32) {
    let outcome = resolve(path, key);
    let TuneProfileEntryOutcome::Applied(entry) = outcome else {
        panic!("expected a matching entry, got {outcome:?}");
    };
    assert_eq!(entry.t1_thresholds.t1_gemm_min_m, min_m);
    assert_eq!(entry.serve_knobs.unwrap().slots, Some(4));
}

#[test]
fn malformed_v2_documents_cannot_supply_thresholds_or_knobs() {
    let path = TmpPath::new("autotune-v2", "tune_profile.json");
    let key = key();
    write_document(&path, &[entry(key.clone(), 12)]);
    assert_applied(&path, &key, 12);
    let good = fs::read_to_string(&path).unwrap();

    for (doc, diagnostic) in [
        (good[..good.len() - 1].to_string(), "invalid JSON"),
        (format!("{good}{{}}"), "invalid JSON"),
        (
            good.replace(r#""schema_version":2"#, r#""schema_version":3"#),
            "unsupported schema_version 3",
        ),
        (
            good.replace(r#""schema_version":2"#, r#""schema_version":2.0"#),
            "missing schema_version",
        ),
        (
            r#"{"schema_version":2,"entries":{}}"#.into(),
            "missing entries array",
        ),
        (
            good.replace(
                r#""schema_version":2"#,
                r#""schema_version":1,"schema_version":2"#,
            ),
            "duplicate key",
        ),
        (
            good.replace(r#""gpu_cores":32"#, r#""gpu_cores":16,"gpu_cores":32"#),
            "duplicate key",
        ),
        (
            good.replace(r#""slots":4"#, r#""slots":4,"slots":1"#),
            "duplicate key",
        ),
    ] {
        fs::write(&path, &doc).unwrap();
        assert_ignored(&path, &key, diagnostic);
    }

    for (value, diagnostic) in [
        ("NaN", "invalid JSON"),
        ("Infinity", "invalid JSON"),
        ("1e309", "invalid t1_gemm_min_m"),
        ("-1", "invalid t1_gemm_min_m"),
        ("0", "t1_gemm_min_m=0 outside tested bounds"),
        ("17", "t1_gemm_min_m=17 outside tested bounds"),
    ] {
        let doc = good.replace(
            r#""t1_gemm_min_m":12"#,
            &format!(r#""t1_gemm_min_m":{value}"#),
        );
        fs::write(&path, doc).unwrap();
        assert_ignored(&path, &key, diagnostic);
    }
    for (valid, invalid, diagnostic) in [
        (r#""slots":4"#, r#""slots":0"#, "serve_knobs.slots"),
        (r#""spec_k":0"#, r#""spec_k":5"#, "serve_knobs.spec_k"),
        (
            r#""prefill_chunk":512"#,
            r#""prefill_chunk":513"#,
            "serve_knobs.prefill_chunk",
        ),
        (
            r#""kv_quant":"none""#,
            r#""kv_quant":"q8""#,
            "serve_knobs.kv_quant",
        ),
        (
            r#""profile":"auto""#,
            r#""profile":"unknown""#,
            "serve_knobs.profile",
        ),
        (
            r#""pruned_draft_head":"off""#,
            r#""pruned_draft_head":"128""#,
            "serve_knobs.pruned_draft_head",
        ),
    ] {
        fs::write(&path, good.replace(valid, invalid)).unwrap();
        assert_ignored(&path, &key, diagnostic);
    }
}

#[test]
fn v2_upsert_collapses_exact_conflicts_and_keeps_other_keys() {
    let path = TmpPath::new("autotune-v2-upsert", "tune_profile.json");
    let key = key();
    let stale = TuneProfileKey {
        rustymetal_git_sha: "previous revision".into(),
        ..key.clone()
    };
    let other = TuneProfileKey {
        draft_key: "sidecar:512".into(),
        ..key.clone()
    };

    // A stale record in front of an exact match must neither shadow it nor contribute knobs.
    write_document(
        &path,
        &[
            entry(stale.clone(), 5),
            entry(key.clone(), 8),
            entry(key.clone(), 16),
            entry(other.clone(), 5),
        ],
    );
    assert_applied(&path, &key, 8);
    for (changed, field) in [
        (
            TuneProfileKey {
                chip_name: "other chip".into(),
                ..key.clone()
            },
            "chip_name",
        ),
        (
            TuneProfileKey {
                macos_build: "other build".into(),
                ..key.clone()
            },
            "macos_build",
        ),
        (
            TuneProfileKey {
                rustymetal_git_sha: "other revision".into(),
                ..key.clone()
            },
            "rustymetal_git_sha",
        ),
    ] {
        assert_eq!(
            resolve(&path, &changed),
            TuneProfileEntryOutcome::Ignored {
                warning: format_ignore_warning(&format!("{field} mismatch"))
            },
        );
    }
    write_tune_profile_atomic(&path, &entry(key.clone(), 12)).unwrap();
    let doc = json::parse(&fs::read_to_string(&path).unwrap()).unwrap();
    let entries = doc.get("entries").unwrap().as_array().unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(
        entries
            .iter()
            .filter(|item| key.matches_entry(item))
            .count(),
        1
    );
    assert_applied(&path, &key, 12);
    assert_applied(&path, &stale, 5);
    assert_applied(&path, &other, 5);

    fs::write(&path, r#"{"schema_version":3,"entries":[{}]}"#).unwrap();
    write_tune_profile_atomic(&path, &entry(key.clone(), 16)).unwrap();
    assert_applied(&path, &key, 16);
    assert_eq!(resolve(&path, &other), TuneProfileEntryOutcome::Missing);
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn profile_io_bounds_reads_and_refuses_non_regular_targets() {
    let root = TmpPath::dir("autotune-v2-io", "root");
    let key = key();
    let path = root.join("tune_profile.json");
    write_document(&path, &[entry(key.clone(), 12)]);
    let good = fs::read(&path).unwrap();
    let link = root.join("profile-link");
    symlink(&path, &link).unwrap();
    let directory = root.join("directory");
    fs::create_dir(&directory).unwrap();
    let directory_link = root.join("directory-link");
    symlink(&directory, &directory_link).unwrap();
    let dangling = root.join("dangling");
    symlink(root.join("absent.json"), &dangling).unwrap();
    assert_eq!(resolve(&dangling, &key), TuneProfileEntryOutcome::Missing);
    for input in [&directory, &directory_link] {
        assert_ignored(input, &key, "expected a regular file");
    }
    let ledger = root.join("ledger.jsonl");
    for target in [&link, &directory] {
        let diagnostic = "refusing symlink or non-regular target path";
        assert!(
            validate_output_paths(target, &ledger)
                .unwrap_err()
                .contains(diagnostic)
        );
        assert!(
            validate_output_paths(&path, target)
                .unwrap_err()
                .contains(diagnostic)
        );
        assert!(
            write_tune_profile_atomic(target, &entry(key.clone(), 16))
                .unwrap_err()
                .contains(diagnostic)
        );
    }
    assert_eq!(fs::read(&path).unwrap(), good);
    assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
    assert!(directory.is_dir());
    assert!(!ledger.exists());

    let mut at_limit = good;
    at_limit.resize(TUNE_PROFILE_MAX_BYTES, b' ');
    fs::write(&path, at_limit).unwrap();
    assert_applied(&path, &key, 12);
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(TUNE_PROFILE_MAX_BYTES as u64 + 1)
        .unwrap();
    assert_ignored(&path, &key, "exceeds 4194304 byte limit");
    write_tune_profile_atomic(&path, &entry(key.clone(), 16)).unwrap();
    assert_applied(&path, &key, 16);
}

fn write_gguf(path: &Path, arch: &str, fields: &[(&str, Value)]) {
    let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
    metadata.extend(
        fields
            .iter()
            .map(|(name, v)| (format!("{arch}.{name}"), v.clone())),
    );
    let tensors = vec![TensorSpec {
        name: "blk.0.attn_q.weight".into(),
        ty: GgmlType::F32,
        dims: vec![1],
    }];
    let mut writer = GgufWriter::new(Vec::new(), &metadata, tensors).unwrap();
    writer.write_tensor(&1_f32.to_le_bytes()).unwrap();
    fs::write(path, writer.finish().unwrap()).unwrap();
}

fn assert_inventory_error(path: &Path, diagnostic: &str) {
    let err = ModelByteInventory::from_path(path).unwrap_err();
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains(diagnostic)),
        "expected {diagnostic:?}, got {err:?}",
    );
}

#[test]
fn gguf_inventory_rejects_unaccountable_head_and_swa_geometry() {
    let path = TmpPath::new("autotune-gguf-geometry", "model.gguf");
    for (fields, diagnostic) in [
        (
            vec![("embedding_length", Value::U32(128))],
            "missing layer count",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                ("attention.head_count", Value::U32(2)),
            ],
            "missing KV cache geometry",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                ("loop_cycles", Value::U64(u64::MAX)),
            ],
            "logical layer count overflow",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                ("attention.head_count_kv", Value::U64(u64::MAX)),
            ],
            "head_count_kv * layers overflow",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                (
                    "attention.head_count_kv",
                    Value::Array(ArrayValue::U64(vec![u64::MAX, 1])),
                ),
            ],
            "head_count_kv sum overflow",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                (
                    "attention.head_count_kv",
                    Value::Array(ArrayValue::U32(vec![1])),
                ),
            ],
            "invalid GGUF attention.head_count_kv array",
        ),
        (
            vec![
                ("block_count", Value::U32(2)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(ArrayValue::Bool(vec![true])),
                ),
            ],
            "invalid GGUF attention.sliding_window_pattern array",
        ),
    ] {
        write_gguf(&path, "llama", &fields);
        assert_inventory_error(&path, diagnostic);
    }
}

#[test]
fn gguf_inventory_rejects_bad_tensor_dimensions_before_accounting() {
    let path = TmpPath::new("autotune-gguf-dims", "model.gguf");
    write_gguf(
        &path,
        "llama",
        &[
            ("block_count", Value::U32(2)),
            ("embedding_length", Value::U32(128)),
            ("attention.head_count", Value::U32(2)),
            ("attention.head_count_kv", Value::U32(1)),
        ],
    );
    let valid = fs::read(&path).unwrap();
    let name = b"blk.0.attn_q.weight";
    // The tensor record encodes dimension count and extents immediately after its name.
    let rank = valid
        .windows(name.len())
        .position(|bytes| bytes == name)
        .unwrap()
        + name.len();
    let extent = rank + size_of::<u32>();
    assert_eq!(&valid[rank..extent], &1_u32.to_le_bytes());
    assert_eq!(
        ModelByteInventory::from_path(&path)
            .unwrap()
            .resident_weight_bytes,
        4
    );
    for (offset, value, diagnostic) in [
        (rank, 0_u32.to_le_bytes().to_vec(), "0 dimensions"),
        (rank, 5_u32.to_le_bytes().to_vec(), "5 dimensions"),
        (extent, u64::MAX.to_le_bytes().to_vec(), "out of range"),
        (
            extent,
            (i64::MAX as u64).to_le_bytes().to_vec(),
            "size overflows",
        ),
    ] {
        let mut bad = valid.clone();
        bad[offset..offset + value.len()].copy_from_slice(&value);
        fs::write(&path, bad).unwrap();
        assert_inventory_error(&path, diagnostic);
    }
}

fn write_safetensors(path: &Path, header: &str) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&1_f32.to_le_bytes());
    fs::write(path, bytes).unwrap();
}

const ONE_WEIGHT: &str =
    r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;

#[test]
fn safetensors_inventory_requires_integer_dimensions_and_checked_sizes() {
    let dir = TmpPath::dir("autotune-hf-geometry", "model");
    let model = dir.join("model.safetensors");
    let config = dir.join("config.json");
    write_safetensors(&model, ONE_WEIGHT);
    for (config_json, diagnostic) in [
        (
            r#"{"model_type":"qwen3","num_hidden_layers":-2}"#,
            "missing layer count",
        ),
        (
            r#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":128,"num_attention_heads":2.5}"#,
            "missing KV cache geometry",
        ),
        (
            r#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":128,"num_attention_heads":2,"num_key_value_heads":0}"#,
            "missing KV cache geometry",
        ),
        (
            r#"{"model_type":"qwen3","num_hidden_layers":2,"num_loops":18446744073709551615}"#,
            "logical layer count overflow",
        ),
    ] {
        fs::write(&config, config_json).unwrap();
        assert_inventory_error(&dir, diagnostic);
        assert_inventory_error(&model, diagnostic);
    }

    fs::write(&config, r#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":128,"num_attention_heads":2,"num_key_value_heads":1}"#).unwrap();
    write_safetensors(&model, &ONE_WEIGHT.replace(r#""shape":[1],"#, ""));
    assert_inventory_error(&model, "missing shape");
    for (shape, diagnostic) in [
        (r#""dims":[1]"#, "unknown field"),
        (
            r#""shape":[-1]"#,
            "shape entries must be non-negative integers",
        ),
        (r#""shape":[18446744073709551615,2]"#, "size overflows"),
    ] {
        write_safetensors(&model, &ONE_WEIGHT.replace(r#""shape":[1]"#, shape));
        assert_inventory_error(&dir, diagnostic);
        assert_inventory_error(&model, diagnostic);
    }
    write_safetensors(&model, ONE_WEIGHT);
    let inv = ModelByteInventory::from_path(&dir).unwrap();
    assert_eq!(inv.resident_weight_bytes, 4);
    assert_eq!(inv.f16_kv_bytes_per_token, 2 * 64 * 2 * 2);
    assert_eq!(inv.arch_caps.min_kv_heads, 1);
}

#[test]
fn uniform_swa_at_context_boundary_changes_legality_without_changing_raw_bytes() {
    let root = TmpPath::dir("autotune-swa", "model");
    let gguf = root.join("model.gguf");
    let hf = root.join("model.safetensors");
    write_safetensors(&hf, ONE_WEIGHT);
    let facts = Facts {
        physical_memory: Some(8 << 30),
        ..Default::default()
    };

    let sealed = KvQuantCap::SealedTq4 { supports_spec_verify: true };
    for (window, global, local, cap, choice) in [
        (0, 2, 0, sealed, KvChoice::Tq4),
        (127, 0, 2, KvQuantCap::None, KvChoice::F16),
        (128, 2, 0, sealed, KvChoice::Tq4),
    ] {
        write_gguf(
            &gguf,
            "llama",
            &[
                ("block_count", Value::U32(2)),
                ("context_length", Value::U32(128)),
                ("embedding_length", Value::U32(128)),
                ("attention.head_count", Value::U32(2)),
                ("attention.head_count_kv", Value::U32(1)),
                ("attention.sliding_window", Value::U32(window)),
            ],
        );
        fs::write(root.join("config.json"), format!(
            r#"{{"model_type":"mistral","num_hidden_layers":2,"hidden_size":128,"num_attention_heads":2,
                 "num_key_value_heads":1,"max_position_embeddings":128,"sliding_window":{window}}}"#
        )).unwrap();
        for path in [&gguf, &hf] {
            let inv = ModelByteInventory::from_path(path).unwrap();
            let caps = &inv.arch_caps;
            assert_eq!(
                (caps.global_layer_count, caps.swa_layer_count),
                (global, local),
                "{path:?} window={window}"
            );
            assert_eq!(caps.swa_window, (local > 0).then_some(window as usize));
            assert_eq!(inv.f16_kv_bytes_per_token, 512);
            assert_eq!(inv.tq4_kv_bytes_per_token, Some(136));
            assert_eq!(caps.kv_quant_cap, cap);
            assert_eq!(
                solve_knobs(&inv, &facts, &KnobSolveRequest::default())
                    .unwrap()
                    .kv_choice,
                choice
            );
        }
    }
}

#[test]
fn nemochonk_index_width_bills_only_attention_layers_and_leaves_tq4_illegal() {
    let path = TmpPath::new("autotune-index-width", "model.gguf");
    let facts = Facts {
        physical_memory: Some(8 << 30),
        ..Default::default()
    };
    for width in [None, Some(32), Some(256)] {
        let mut fields = vec![
            ("block_count", Value::U32(3)),
            ("embedding_length", Value::U32(128)),
            ("attention.key_length", Value::U32(64)),
            (
                "attention.head_count_kv",
                Value::Array(ArrayValue::U32(vec![1, 0, 2])),
            ),
        ];
        if let Some(width) = width {
            fields.push(("attention.indexer.key_length", Value::U32(width)));
        }
        write_gguf(&path, "nemochonk", &fields);
        let inv = ModelByteInventory::from_path(&path).unwrap();
        assert_eq!(inv.num_hybrid_layers, 1);
        assert_eq!(inv.arch_caps.global_layer_count, 2);
        assert_eq!(
            inv.f16_kv_bytes_per_token,
            3 * 2 * 64 * 2 + 2 * u64::from(width.unwrap_or(128)) * 4
        );
        assert_eq!(inv.tq4_kv_bytes_per_token, Some(204));
        assert_eq!(inv.arch_caps.kv_quant_cap, KvQuantCap::None);
        assert_eq!(
            solve_knobs(&inv, &facts, &KnobSolveRequest::default())
                .unwrap()
                .kv_choice,
            KvChoice::F16
        );
    }
}
