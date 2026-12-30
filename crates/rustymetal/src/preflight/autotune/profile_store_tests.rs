use super::*;
use crate::preflight::autotune::compute_checkpoint_fingerprint;
use crate::tmp_path::TmpPath;
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::process::Command;

fn identity() -> CheckpointProfileIdentity {
    CheckpointProfileIdentity {
        gpu_device_signature: "test-device".into(),
        rustymetal_git_sha: "test-build".into(),
    }
}

fn safetensors(dir: &Path) -> (PathBuf, u64, u64) {
    let path = dir.join("model.safetensors");
    let weight = [0; 8192];
    let bytes = crate::safetensors::encode_raw_safetensors(
        &[
            ("first.bias", "U8", &[1], &[3]),
            ("first.weight", "U8", &[8192], &weight),
            ("last.weight", "U8", &[8192], &weight),
            ("last.bias", "U8", &[1], &[0]),
        ],
        &[],
    )
    .unwrap_or_else(|e| panic!("encode checkpoint: {e}"));
    let (offset, _, _) = crate::safetensors::parse_header(&bytes, bytes.len())
        .unwrap_or_else(|e| panic!("parse header: {e}"));
    fs::write(&path, bytes).unwrap_or_else(|e| panic!("write weights: {e}"));
    fs::write(dir.join("config.json"), b"{}").unwrap_or_else(|e| panic!("write config: {e}"));
    (path, offset as u64 + 1, offset as u64 + 8193)
}

fn assert_sensitive(path: &Path, file: &Path, first: u64, last: u64) {
    let identity = identity();
    let compute = || {
        compute_checkpoint_fingerprint(path, &identity)
            .unwrap_or_else(|e| panic!("fingerprint: {e}"))
    };
    let original = compute();
    assert_eq!(original, compute());
    let display = original.to_string();
    assert_eq!(display.len(), 64);
    assert!(
        display
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    let file = OpenOptions::new()
        .write(true)
        .open(file)
        .unwrap_or_else(|e| panic!("open tensor: {e}"));
    for offset in [first + 4095, last + 4095] {
        file.write_all_at(&[1], offset)
            .unwrap_or_else(|e| panic!("mutate tensor: {e}"));
        assert_ne!(compute(), original);
        file.write_all_at(&[0], offset)
            .unwrap_or_else(|e| panic!("restore tensor: {e}"));
        assert_eq!(compute(), original);
    }
    file.write_all_at(&[1], first + 4096)
        .unwrap_or_else(|e| panic!("mutate outside sample: {e}"));
    assert_eq!(compute(), original);
}

#[test]
fn safetensors_fingerprint_samples_each_end_and_binds_config_device_and_build() {
    let dir = TmpPath::dir("unified-profile", "safetensors");
    let (path, first, last) = safetensors(&dir);
    assert_sensitive(&dir, &path, first, last);
    let compute = |identity| {
        compute_checkpoint_fingerprint(&dir, &identity)
            .unwrap_or_else(|e| panic!("fingerprint: {e}"))
    };
    let original = compute(identity());
    assert_ne!(
        compute(CheckpointProfileIdentity {
            gpu_device_signature: "other".into(),
            ..identity()
        }),
        original
    );
    assert_ne!(
        compute(CheckpointProfileIdentity {
            rustymetal_git_sha: "other".into(),
            ..identity()
        }),
        original
    );
    fs::write(dir.join("config.json"), b"{ }").unwrap_or_else(|e| panic!("edit config: {e}"));
    assert_ne!(compute(identity()), original);
}

#[test]
fn gguf_fingerprint_samples_first_and_last_weight_windows() {
    use crate::gguf::GgmlType;
    use crate::gguf_write::{TensorSpec, header_bytes};
    let tmp = TmpPath::new("unified-profile", "sample.gguf");
    let tensors = ["first.weight", "last.weight"].map(|name| TensorSpec {
        name: name.into(),
        ty: GgmlType::F16,
        dims: vec![4096],
    });
    let (mut bytes, layout) =
        header_bytes(&[], &tensors).unwrap_or_else(|e| panic!("GGUF header: {e}"));
    let data = bytes.len();
    bytes.resize(data + 2 * 8192, 0);
    fs::write(&*tmp, bytes).unwrap_or_else(|e| panic!("write GGUF: {e}"));
    assert_sensitive(
        &tmp,
        &tmp,
        (data + layout[0].0) as u64,
        (data + layout[1].0) as u64,
    );
}

fn store(dir: &Path) -> UnifiedProfileStore {
    safetensors(dir);
    let id = identity();
    UnifiedProfileStore::new(
        dir.join("profiles"),
        compute_checkpoint_fingerprint(dir, &id).unwrap_or_else(|e| panic!("fingerprint: {e}")),
        id,
    )
}

fn mode() -> UnifiedProfileMode {
    UnifiedProfileMode {
        exec_mode: ExecMode::Fast,
        device: Device::Gpu,
        no_tune_profile: false,
        recalibrate: false,
    }
}

fn rich_profile() -> UnifiedProfile {
    UnifiedProfile {
        t1_thresholds: T1Thresholds {
            t1_moe_mm_min_rows: 16,
            ..T1Thresholds::DEFAULT
        },
        moe_crossover: Some(16),
        serve_knobs: TunedServeKnobs {
            kv_quant: Some(KvChoice::Tq4),
            attn: Some(AttnImpl::Flash),
            slots: Some(2),
            ..Default::default()
        },
        kv_sparse_top_k: Some(1),
        kv_sparse_delta: Some("phase-smooth"),
        kv_probe_mean_kl: Some(0.007),
        calibrated_ms: 18,
    }
}

#[test]
fn profile_miss_hit_and_recalibrate_replace_the_inode_atomically() {
    let dir = TmpPath::dir("unified-profile", "atomic");
    let store = store(&dir);
    let open = || {
        Ok(UnifiedProfileStore::new(
            store.dir.clone(),
            store.fingerprint,
            store.identity.clone(),
        ))
    };
    let profile = rich_profile();
    let (initial, summary) = UnifiedProfileStore::resolve(mode(), open, || Ok(profile.clone()))
        .unwrap_or_else(|e| panic!("initial probe: {e}"))
        .unwrap_or_else(|| panic!("missing profile"));
    assert_eq!(initial, profile);
    assert_eq!(
        summary.format(&initial),
        format!(
            "profile: calibrated in 18 ms -> saved {}",
            store.path().display()
        )
    );
    let old = File::open(store.path()).unwrap_or_else(|e| panic!("old inode: {e}"));
    let (cached, summary) = UnifiedProfileStore::resolve(mode(), open, || panic!("hit probed"))
        .unwrap_or_else(|e| panic!("cache hit: {e}"))
        .unwrap_or_else(|| panic!("missing profile"));
    assert_eq!(cached, profile);
    assert_eq!(
        summary.format(&cached),
        format!(
            "profile: hit {} (kv=tq4, calibrated in 18 ms)",
            store.path().display()
        )
    );
    let forced = UnifiedProfileMode {
        recalibrate: true,
        ..mode()
    };
    assert!(
        UnifiedProfileStore::resolve(forced, open, || Err(Error::Format("probe failed".into())))
            .is_err()
    );
    assert_eq!(
        store
            .read()
            .unwrap_or_else(|e| panic!("read after failed probe: {e}")),
        Some(profile.clone())
    );
    let replacement = UnifiedProfile {
        calibrated_ms: 24,
        ..profile
    };
    let (_, summary) = UnifiedProfileStore::resolve(forced, open, || Ok(replacement.clone()))
        .unwrap_or_else(|e| panic!("recalibrate: {e}"))
        .unwrap_or_else(|| panic!("missing profile"));
    assert_eq!(
        summary.format(&replacement),
        format!(
            "profile: calibrated in 24 ms -> saved {}",
            store.path().display()
        )
    );
    let meta = fs::metadata(store.path()).unwrap_or_else(|e| panic!("new inode: {e}"));
    assert_ne!(
        old.metadata()
            .unwrap_or_else(|e| panic!("old metadata: {e}"))
            .ino(),
        meta.ino()
    );
    assert!(
        read_profile_document(old)
            .unwrap_or_else(|e| panic!("old complete document: {e}"))
            .get("calibrated_ms")
            .is_some_and(|n| n.as_u64() == Some(18))
    );
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    assert_eq!(
        fs::read_dir(&store.dir)
            .unwrap_or_else(|e| panic!("list profiles: {e}"))
            .count(),
        1
    );
    assert_eq!(
        store
            .read()
            .unwrap_or_else(|e| panic!("read new profile: {e}")),
        Some(replacement)
    );
}

#[test]
fn profile_refuses_fifo_directory_and_symlink_targets() {
    let dir = TmpPath::dir("unified-profile", "special");
    let store = store(&dir);
    fs::create_dir(&store.dir).unwrap_or_else(|e| panic!("create profiles: {e}"));
    let path = store.path();
    let assert_refused = || {
        assert!(store.read().is_err());
        assert!(store.write(&rich_profile()).is_err());
    };
    fs::create_dir(&path).unwrap_or_else(|e| panic!("directory target: {e}"));
    assert_refused();
    fs::remove_dir(&path).unwrap_or_else(|e| panic!("remove directory: {e}"));
    assert!(
        Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap_or_else(|e| panic!("mkfifo: {e}"))
            .success()
    );
    assert_refused();
    let fifo = store.dir.join("fifo");
    fs::rename(&path, &fifo).unwrap_or_else(|e| panic!("move fifo: {e}"));
    std::os::unix::fs::symlink(&fifo, &path).unwrap_or_else(|e| panic!("symlink to FIFO: {e}"));
    assert_refused();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap_or_else(|e| panic!("symlink metadata: {e}"))
            .is_symlink()
    );
    fs::remove_file(&path).unwrap_or_else(|e| panic!("remove symlink: {e}"));
    fs::write(fifo.with_extension("json"), b"keep")
        .unwrap_or_else(|e| panic!("regular file: {e}"));
    let ordinary = fifo.with_extension("json");
    std::os::unix::fs::symlink(&ordinary, &path)
        .unwrap_or_else(|e| panic!("symlink to regular file: {e}"));
    assert_refused();
    assert_eq!(
        fs::read(&ordinary).unwrap_or_else(|e| panic!("read target: {e}")),
        b"keep"
    );
}

#[test]
fn profile_refuses_missing_directories_under_a_symlinked_parent() -> crate::Result<()> {
    let dir = TmpPath::dir("unified-profile", "symlink-parent");
    let target = dir.join("target");
    let link = dir.join("link");
    fs::create_dir(&target).map_err(|e| io(&target, e))?;
    std::os::unix::fs::symlink(&target, &link).map_err(|e| io(&link, e))?;
    let mut store = store(&dir);
    store.dir = link.join("rustymetal/profiles");
    let error = store
        .write(&rich_profile())
        .err()
        .unwrap_or_else(|| panic!("symlinked parent accepted"));
    assert_eq!(
        error.to_string(),
        format!("I/O error: {}: expected a profile directory", link.display())
    );
    assert!(!target.join("rustymetal").exists());
    Ok(())
}

#[test]
fn profile_rejects_oversized_stale_and_out_of_bounds_values() {
    let dir = TmpPath::dir("unified-profile", "validation");
    let store = store(&dir);
    let profile = rich_profile();
    store
        .write(&profile)
        .unwrap_or_else(|e| panic!("write valid: {e}"));
    let path = store.path();
    let good = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read valid: {e}"));
    for (want, changed, reason) in [
        (
            "\"schema_version\":1",
            "\"schema_version\":2",
            "schema_version mismatch",
        ),
        (
            "test-device",
            "stale-device",
            "gpu_device_signature mismatch",
        ),
        ("test-build", "stale-build", "rustymetal_git_sha mismatch"),
        (
            "\"t1_moe_mm_min_rows\":16",
            "\"t1_moe_mm_min_rows\":33",
            "outside tested bounds",
        ),
        (
            "\"moe_crossover\":16",
            "\"moe_crossover\":3",
            "moe_crossover must match",
        ),
        (
            "\"kv_quant\":\"tq4\"",
            "\"kv_quant\":\"q8\"",
            "invalid serve_knobs.kv_quant",
        ),
        (
            "\"kv_sparse_delta\":\"phase-smooth\"",
            "\"kv_sparse_delta\":\"unknown\"",
            "invalid kv_sparse_delta",
        ),
        (
            "\"kv_sparse_top_k\":1",
            "\"kv_sparse_top_k\":0",
            "invalid kv_sparse_top_k",
        ),
        (
            "\"kv_probe_mean_kl\":0.007",
            "\"kv_probe_mean_kl\":-0.007",
            "invalid kv_probe_mean_kl",
        ),
        (
            "\"calibrated_ms\":18",
            "\"calibrated_ms\":-1",
            "invalid calibrated_ms",
        ),
    ] {
        assert!(good.contains(want), "fixture is missing {want}: {good}");
        fs::write(&path, good.replace(want, changed))
            .unwrap_or_else(|e| panic!("mutate profile: {e}"));
        assert!(
            store
                .read()
                .err()
                .unwrap_or_else(|| panic!("invalid profile accepted"))
                .to_string()
                .contains(reason)
        );
    }
    let file = File::create(&path).unwrap_or_else(|e| panic!("oversized file: {e}"));
    file.set_len(super::super::TUNE_PROFILE_MAX_BYTES as u64 + 1)
        .unwrap_or_else(|e| panic!("resize: {e}"));
    assert!(
        store
            .read()
            .err()
            .unwrap_or_else(|| panic!("oversized accepted"))
            .to_string()
            .contains("exceeds 4194304 byte limit")
    );
    let invalid = UnifiedProfile {
        kv_probe_mean_kl: Some(f64::NAN),
        ..profile
    };
    assert!(store.write(&invalid).is_err());
}

#[test]
fn sparse_delta_round_trips_without_turning_on_sparse_routing() -> crate::Result<()> {
    let dir = TmpPath::dir("unified-profile", "sparse-delta");
    let store = store(&dir);
    let mut profile = UnifiedProfile {
        kv_sparse_top_k: None,
        ..rich_profile()
    };
    store.write(&profile)?;
    assert_eq!(store.read()?, Some(profile.clone()));
    let defaults = apply_unified_profile_overrides(&profile, UnifiedProfileKnobs::default());
    assert_eq!(defaults.kv_sparse_top_k, None);
    assert_eq!(defaults.kv_sparse_delta, None);
    for (kv_quant, kv_sparse_top_k, delta) in [
        (None, Some(Some(8)), Some("phase-smooth")),
        (None, Some(None), None),
        (Some(None), Some(Some(8)), None),
    ] {
        let merged = apply_unified_profile_overrides(
            &profile,
            UnifiedProfileKnobs {
                kv_quant,
                kv_sparse_top_k,
                ..Default::default()
            },
        );
        assert_eq!(merged.kv_sparse_top_k, kv_sparse_top_k);
        assert_eq!(merged.kv_sparse_delta, delta);
    }
    profile.serve_knobs.kv_quant = Some(KvChoice::F16);
    for (top_k, delta) in [(None, Some("phase-smooth")), (Some(8), None)] {
        profile.kv_sparse_top_k = top_k;
        profile.kv_sparse_delta = delta;
        let err = store
            .write(&profile)
            .err()
            .unwrap_or_else(|| panic!("sparse F16 profile accepted"));
        assert_eq!(
            err.to_string(),
            "malformed input: sparse settings require sealed TQ4"
        );
    }
    Ok(())
}

#[test]
fn profile_resolve_bypasses_before_fingerprint_store_or_probe() {
    for mode in [
        UnifiedProfileMode {
            no_tune_profile: true,
            ..mode()
        },
        UnifiedProfileMode {
            device: Device::Cpu,
            ..mode()
        },
        UnifiedProfileMode {
            exec_mode: ExecMode::Exact,
            ..mode()
        },
    ] {
        let forced = UnifiedProfileMode {
            recalibrate: true,
            ..mode
        };
        assert!(
            UnifiedProfileStore::resolve(forced, || panic!("touched storage"), || panic!("probed"))
                .unwrap_or_else(|e| panic!("bypass: {e}"))
                .is_none()
        );
    }
}

#[test]
fn explicit_kv_quant_sparse_attention_and_slots_override_cached_values() {
    let profile = rich_profile();
    let defaults = apply_unified_profile_overrides(&profile, UnifiedProfileKnobs::default());
    assert_eq!(defaults.kv_quant, Some(Some(KvQuant::SealedTq4)));
    assert_eq!(defaults.kv_sparse_top_k, Some(Some(1)));
    assert_eq!(defaults.kv_sparse_delta, Some("phase-smooth"));
    let explicit = UnifiedProfileKnobs {
        kv_quant: Some(None),
        kv_sparse_top_k: Some(None),
        kv_sparse_delta: Some("off"),
        attn: Some(AttnImpl::Exact),
        slots: Some(3),
    };
    assert_eq!(
        apply_unified_profile_overrides(&profile, explicit),
        explicit
    );
    for explicit in [
        UnifiedProfileKnobs {
            kv_quant: Some(None),
            ..Default::default()
        },
        UnifiedProfileKnobs {
            kv_sparse_top_k: Some(None),
            ..Default::default()
        },
    ] {
        let merged = apply_unified_profile_overrides(&profile, explicit);
        assert!(merged.kv_sparse_top_k.flatten().is_none());
        assert_eq!(merged.kv_sparse_delta, None);
    }
}

#[test]
fn fingerprint_covers_split_gguf_and_safetensors_shards() -> crate::Result<()> {
    use crate::gguf::{GgmlType, Value};
    use crate::gguf_write::{TensorSpec, header_bytes};

    let dir = TmpPath::dir("unified-profile", "split");
    let gguf = [
        dir.join("shard-00001-of-00002.gguf"),
        dir.join("shard-00002-of-00002.gguf"),
    ];
    let mut offsets = Vec::new();
    for (i, path) in gguf.iter().enumerate() {
        let spec = TensorSpec {
            name: format!("layer.{i}.weight"),
            ty: GgmlType::F16,
            dims: vec![4096],
        };
        let metadata = [
            ("split.count".into(), Value::U16(2)),
            ("split.no".into(), Value::U16(i as u16)),
        ];
        let (mut bytes, _) = header_bytes(&metadata, &[spec])?;
        offsets.push(bytes.len() as u64);
        bytes.resize(bytes.len() + 8192, 0);
        fs::write(path, bytes).unwrap_or_else(|e| panic!("write shard: {e}"));
    }
    let id = identity();
    let gguf_before = compute_checkpoint_fingerprint(&gguf[0], &id)?;
    let last = OpenOptions::new()
        .write(true)
        .open(&gguf[1])
        .unwrap_or_else(|e| panic!("open shard: {e}"));
    last.write_all_at(&[1], offsets[1] + 4095)
        .unwrap_or_else(|e| panic!("edit shard: {e}"));
    assert_ne!(compute_checkpoint_fingerprint(&gguf[0], &id)?, gguf_before);

    fs::write(dir.join("config.json"), b"{}").unwrap_or_else(|e| panic!("write config: {e}"));
    let st = [
        dir.join("model-00001-of-00002.safetensors"),
        dir.join("model-00002-of-00002.safetensors"),
    ];
    let mut header_end = 0;
    for (i, path) in st.iter().enumerate() {
        let name = format!("layer.{i}.weight");
        let image =
            crate::safetensors::encode_raw_safetensors(&[(&name, "U8", &[8192], &[0; 8192])], &[])?;
        header_end = image.len() - 8192;
        fs::write(path, image).unwrap_or_else(|e| panic!("write shard: {e}"));
    }
    fs::write(dir.join("model.safetensors.index.json"), br#"{"weight_map":{"layer.0.weight":"model-00001-of-00002.safetensors","layer.1.weight":"model-00002-of-00002.safetensors"}}"#)
        .unwrap_or_else(|e| panic!("write shard index: {e}"));
    let st_before = compute_checkpoint_fingerprint(&dir, &id)?;
    let last = OpenOptions::new()
        .write(true)
        .open(&st[1])
        .unwrap_or_else(|e| panic!("open shard: {e}"));
    last.write_all_at(&[1], header_end as u64 + 4095)
        .unwrap_or_else(|e| panic!("edit shard: {e}"));
    assert_ne!(compute_checkpoint_fingerprint(&dir, &id)?, st_before);
    Ok(())
}
