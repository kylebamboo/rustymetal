use crate::finetune::{DenseKind, TOKENS, build_dense, cfg_json, logits, tmp_dir};
use rustymetal::dpo::chat::{ChatDelimiters, parse_preference_jsonl};
use rustymetal::dpo::ref_cache::{NONE_SHA256, init_adapter_sha256, model_and_tokenizer_sha256};
use rustymetal::dpo::{
    DpoConfig, PreferenceBatch, PreferencePair, RefCacheKey, load_ref_cache, preference_batch_loss,
    ref_pair_nll_sums, save_ref_cache_atomic,
};
use rustymetal::finetune::{
    PatchOpts, PatchSource, PatchTensor, save_patched_safetensors, save_safetensors,
    save_safetensors_sharded,
};
use rustymetal::lora::{LoraAdapter, LoraConfig, save_merged_checkpoint};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

fn write_fake_model_dir(dir: &Path, sharded: bool) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), b"{\"model_type\":\"qwen3\"}").unwrap();
    fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();
    if sharded {
        fs::write(dir.join("model-00001-of-00002.safetensors"), b"shard-one-bytes").unwrap();
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"shard-two-bytes").unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
    } else {
        fs::write(dir.join("model.safetensors"), b"single-model-bytes").unwrap();
    }
}

#[test]
fn model_hashing_is_content_only_and_covers_shards_gguf_and_init_adapter() {
    let root = tmp_dir("ref-cache-hash");
    let dir_a = root.join("dir_a");
    let dir_b = root.join("moved_dir_b");
    write_fake_model_dir(&dir_a, true);
    write_fake_model_dir(&dir_b, true);
    let (bm_a, tk_a) = model_and_tokenizer_sha256(&dir_a).unwrap();
    let (bm_b, tk_b) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_eq!(bm_a, bm_b, "moving a model dir must not change base_model_sha256");
    assert_eq!(tk_a, tk_b, "moving a model dir must not change tokenizer_sha256");

    // Mutating one shard byte changes base_model_sha256 but keeps tokenizer_sha256
    fs::write(dir_b.join("model-00002-of-00002.safetensors"), b"shard-two-BYTEx").unwrap();
    let (bm_b2, tk_b2) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_ne!(bm_a, bm_b2);
    assert_eq!(tk_a, tk_b2);

    // Mutating tokenizer.json changes both
    fs::write(dir_b.join("tokenizer.json"), b"{\"version\":\"1.1\"}").unwrap();
    let (bm_b3, tk_b3) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_ne!(bm_b2, bm_b3);
    assert_ne!(tk_b2, tk_b3);

    // GGUF single-file content-only hashing
    let g1 = root.join("first.gguf");
    let g2 = root.join("renamed.gguf");
    fs::write(&g1, b"GGUF-fake-payload-12345").unwrap();
    fs::write(&g2, b"GGUF-fake-payload-12345").unwrap();
    assert_eq!(model_and_tokenizer_sha256(&g1).unwrap(), model_and_tokenizer_sha256(&g2).unwrap());
    fs::write(&g2, b"GGUF-fake-payload-12346").unwrap();
    assert_ne!(model_and_tokenizer_sha256(&g1).unwrap(), model_and_tokenizer_sha256(&g2).unwrap());

    // --init-adapter hashing: None -> "none", Some -> 64-hex sensitive to both files
    assert_eq!(init_adapter_sha256(None).unwrap(), NONE_SHA256);
    let ad1 = root.join("ad1");
    fs::create_dir_all(&ad1).unwrap();
    fs::write(ad1.join("adapter_config.json"), b"{\"r\":4}").unwrap();
    fs::write(ad1.join("adapter_model.safetensors"), b"weights-v1").unwrap();
    let h1 = init_adapter_sha256(Some(&ad1)).unwrap();
    assert_eq!(h1.len(), 64);
    assert_ne!(h1, NONE_SHA256);
    fs::write(ad1.join("adapter_model.safetensors"), b"weights-v2").unwrap();
    assert_ne!(h1, init_adapter_sha256(Some(&ad1)).unwrap());
}

fn cache_key() -> RefCacheKey {
    let pairs = [
        PreferencePair::new(1, vec![1, 2], vec![1, 3]).unwrap(),
        PreferencePair::new(2, vec![4, 5, 6, 7], vec![4, 5, 8]).unwrap(),
    ];
    RefCacheKey::from_parts(
        &pairs,
        &ChatDelimiters::raw(),
        true,
        "1".repeat(64),
        "2".repeat(64),
        "none".into(),
        0,
    )
    .unwrap()
}

fn write_cache(path: &Path, key: &RefCacheKey) {
    let chosen = Array::from_slice(&[1.25, 2.5], &[2], Device::Cpu).unwrap();
    let rejected = Array::from_slice(&[2.75, 3.25], &[2], Device::Cpu).unwrap();
    save_ref_cache_atomic(path, &chosen, &rejected, key, Device::Cpu).unwrap();
}

fn cache_error(path: &Path, key: &RefCacheKey) -> Error {
    match load_ref_cache(path, key, Device::Cpu) {
        Ok(_) => panic!("accepted invalid reference cache at {}", path.display()),
        Err(err) => {
            assert!(err.to_string().contains("--cache-ref-logprobs"), "{err}");
            err
        }
    }
}

fn data_start(bytes: &[u8]) -> usize {
    8 + usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap()
}

#[test]
fn cache_rejects_short_header_invalid_json_and_truncated_payload() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = tmp_dir("dpo-cache-truncation");
    let path = dir.join("ref.safetensors");
    let key = cache_key();
    write_cache(&path, &key);
    let good = fs::read(&path).unwrap();
    let start = data_start(&good);
    let mut invalid_json = good.clone();
    invalid_json[9] = b'@';
    for (bytes, diagnostic) in [
        (&good[..7], "8-byte header length"),
        (&good[..start - 1], "header extends past the end"),
        (&invalid_json, "JSON error"),
        (&good[..good.len() - 1], "outside the data section"),
    ] {
        fs::write(&path, bytes).unwrap();
        let err = cache_error(&path, &key);
        assert!(
            matches!(&err, Error::Format(msg) if msg.contains(diagnostic)),
            "{err}"
        );
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
}

#[test]
fn cache_rejects_version_row_count_key_and_tensor_shape_mismatches() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = tmp_dir("dpo-cache-mismatch");
    let original = dir.join("good.safetensors");
    let bad = dir.join("bad.safetensors");
    let key = cache_key();
    write_cache(&original, &key);
    let cache = safetensors::SafeTensors::open(&original, Device::Cpu).unwrap();
    let chosen = cache.get("ref_nll_w").unwrap();
    let rejected = cache.get("ref_nll_l").unwrap();
    let digest = cache.get("pair_sha256").unwrap();
    let tensors = [
        ("ref_nll_w", &chosen),
        ("ref_nll_l", &rejected),
        ("pair_sha256", &digest),
    ];
    for (field, value) in [
        ("version", "2"),
        ("num_pairs", "1"),
        ("dataset_sha256", "different-dataset"),
    ] {
        let metadata: Vec<_> = cache
            .metadata()
            .iter()
            .map(|(k, v)| (k.as_str(), if k == field { value } else { v.as_str() }))
            .collect();
        safetensors::save(&bad, &tensors, &metadata).unwrap();
        let err = cache_error(&bad, &key);
        match field {
            "version" => assert!(
                matches!(&err, Error::Unsupported(msg) if msg.contains("schema version \"2\"")),
                "{err}"
            ),
            "num_pairs" => assert!(
                matches!(&err, Error::InvalidArgument(msg) if msg.contains("cache has 1 pair(s) but the dataset has 2")),
                "{err}"
            ),
            _ => assert!(
                matches!(&err, Error::InvalidArgument(msg) if msg.contains("cache key mismatch on dataset_sha256")),
                "{err}"
            ),
        }
    }

    let metadata: Vec<_> = cache
        .metadata()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let reshaped = rejected.try_reshape(&[2, 1]).unwrap();
    safetensors::save(
        &bad,
        &[
            ("ref_nll_w", &chosen),
            ("ref_nll_l", &reshaped),
            ("pair_sha256", &digest),
        ],
        &metadata,
    )
    .unwrap();
    let err = cache_error(&bad, &key);
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains("tensor \"ref_nll_l\" has shape [2, 1] (expected [2])")),
        "{err}"
    );
}

#[test]
fn cache_rejects_corrupted_second_pair_and_non_finite_nlls() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = tmp_dir("dpo-cache-payload");
    let original = dir.join("good.safetensors");
    let bad = dir.join("bad.safetensors");
    let key = cache_key();
    write_cache(&original, &key);
    let cache = safetensors::SafeTensors::open(&original, Device::Cpu).unwrap();
    let good = fs::read(&original).unwrap();
    let start = data_start(&good);
    let mut corrupted = good.clone();
    corrupted[start + cache.info("pair_sha256").unwrap().begin + 8 * 4] ^= 1;
    fs::write(&bad, &corrupted).unwrap();
    let err = cache_error(&bad, &key);
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("pair_sha256[1]")),
        "{err}"
    );

    for (name, value) in [
        ("ref_nll_w", f32::NAN),
        ("ref_nll_l", f32::INFINITY),
        ("ref_nll_l", f32::NEG_INFINITY),
    ] {
        let mut corrupted = good.clone();
        let offset = start + cache.info(name).unwrap().begin + 4;
        corrupted[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        fs::write(&bad, &corrupted).unwrap();
        let err = cache_error(&bad, &key);
        assert!(
            matches!(&err, Error::Format(msg) if msg.contains(name) && msg.contains("non-finite") && msg.contains("at index 1")),
            "{err}"
        );
    }

    let (chosen, _) = load_ref_cache(&original, &key, Device::Cpu).unwrap();
    assert_eq!(
        chosen.to_bits().unwrap(),
        [1.25_f32.to_bits(), 2.5_f32.to_bits()]
    );
    let infinite = Array::from_slice(&[1.25, f32::INFINITY], &[2], Device::Cpu).unwrap();
    let err = save_ref_cache_atomic(&original, &chosen, &infinite, &key, Device::Cpu).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("ref_nll_l") && msg.contains("at index 1")),
        "{err}"
    );
    assert_eq!(fs::read(&original).unwrap(), good);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
}

#[test]
fn preference_rows_report_line_numbers_and_reject_empty_targets_and_prefix_merges() {
    assert_eq!(
        parse_preference_jsonl("\n \t\n", "pairs.jsonl").unwrap_err(),
        Error::Format("pairs.jsonl: no preference pairs found".into())
    );
    let row = r#"{"prompt":"a","chosen":"x","rejected":"y"}"#;
    let text = format!("{row}\n\n{{\"prompt\":\"a\",\"chosen\":\"x\",\"rejected\":null}}");
    assert_eq!(
        parse_preference_jsonl(&text, "pairs.jsonl").unwrap_err(),
        Error::Format("pairs.jsonl:3: missing string \"rejected\"".into())
    );
    let tok = Tokenizer::from_json(
        &json::parse(
            r#"{
                "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
                "decoder":{"type":"ByteLevel"},
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"x":3,"y":4},"merges":["a b"]}
            }"#,
        )
        .unwrap(),
    )
    .unwrap();
    let raw = ChatDelimiters::raw();
    let rows = parse_preference_jsonl(row, "pairs.jsonl").unwrap();
    let (prompt, chosen, rejected) = &rows[0];
    let pair = raw.encode_pair(&tok, prompt, chosen, rejected).unwrap();
    assert_eq!(pair.prompt_len, 1);
    assert_eq!(pair.chosen_tokens, [0, 3]);
    assert_eq!(pair.rejected_tokens, [0, 4]);
    for (prompt, chosen, rejected, diagnostic) in [
        ("", "x", "y", "prompt_len must be >= 1"),
        ("a", "", "y", "both exceed prompt_len"),
        ("a", "x", "", "both exceed prompt_len"),
        ("a", "x", "b", "prompt tokens are not a clean prefix"),
    ] {
        let err = raw.encode_pair(&tok, prompt, chosen, rejected).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidArgument(msg) | Error::Format(msg) if msg.contains(diagnostic)),
            "{err}"
        );
    }
    assert!(
        matches!(PreferenceBatch::new(vec![], 0), Err(Error::InvalidArgument(msg)) if msg == "empty preference batch")
    );
}

#[test]
fn identical_completions_have_zero_preference_margin() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut model = build_dense(DenseKind::TiedF32, Device::Cpu);
    let pair = PreferencePair::new(2, vec![3, 5, 7], vec![3, 5, 7]).unwrap();
    let batch = PreferenceBatch::single(pair).unwrap();
    let (chosen, rejected) = ref_pair_nll_sums(&mut model, &batch).unwrap();
    assert_eq!(chosen.to_bits().unwrap(), rejected.to_bits().unwrap());
    let loss = preference_batch_loss(
        &model,
        &batch,
        &DpoConfig::dpo(0.5),
        Some((&chosen, &rejected)),
    )
    .unwrap();
    assert_eq!(
        loss.to_bits().unwrap(),
        [reference::math::log_f32(2.0).to_bits()]
    );
}

fn snapshot(dir: &Path) -> BTreeMap<OsString, Vec<u8>> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name(), fs::read(entry.path()).unwrap())
        })
        .collect()
}

#[test]
fn patched_and_merged_exports_preserve_destination_on_truncated_source() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("checkpoint-truncated-source");
    let src = root.join("src");
    let out = root.join("out");
    let kind = DenseKind::TiedF32;
    let mut model = build_dense(kind, Device::Cpu);
    save_safetensors_sharded(&model, &src, 4096).unwrap();
    save_safetensors(&model, &out).unwrap();
    fs::write(src.join("config.json"), cfg_json(kind)).unwrap();
    fs::write(out.join("config.json"), cfg_json(kind)).unwrap();
    let before = snapshot(&out);
    let baseline_logits = logits(&model, &TOKENS);

    let index =
        json::parse_bytes(&fs::read(src.join("model.safetensors.index.json")).unwrap()).unwrap();
    let name = "model.embed_tokens.weight";
    let shard = src.join(
        index
            .get("weight_map")
            .unwrap()
            .get(name)
            .unwrap()
            .as_str()
            .unwrap(),
    );
    let weights = safetensors::SafeTensors::open(&shard, Device::Cpu).unwrap();
    let shape = weights.info(name).unwrap().shape.clone();
    drop(weights);
    let patch = PatchTensor {
        name: name.into(),
        source: PatchSource::Whole(
            Array::from_slice(&vec![0.25; shape.iter().product()], &shape, Device::Cpu).unwrap(),
        ),
    };
    let mut bytes = fs::read(&shard).unwrap();
    bytes.pop().unwrap();
    fs::write(&shard, bytes).unwrap();
    let err = save_patched_safetensors(&src, &out, &[patch], &PatchOpts::default()).unwrap_err();
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains("data_offsets") && msg.contains("outside")),
        "{err}"
    );
    assert_eq!(snapshot(&out), before);

    let adapter = LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap();
    let err =
        save_merged_checkpoint(&mut model, &adapter, &src, &out, Some(Dtype::BF16)).unwrap_err();
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains("data_offsets") && msg.contains("outside")),
        "{err}"
    );
    assert_eq!(snapshot(&out), before);
    assert_eq!(logits(&model, &TOKENS), baseline_logits);
}

#[test]
fn merged_export_preflight_preserves_source_alias_and_non_directory_output() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("checkpoint-output-path");
    let src = root.join("src");
    let alias = root.join("src-alias");
    let occupied = root.join("occupied");
    let kind = DenseKind::TiedF32;
    let mut model = build_dense(kind, Device::Cpu);
    save_safetensors(&model, &src).unwrap();
    fs::write(src.join("config.json"), cfg_json(kind)).unwrap();
    std::os::unix::fs::symlink("src", &alias).unwrap();
    fs::write(&occupied, b"previous output").unwrap();

    let before = snapshot(&src);
    let baseline_logits = logits(&model, &TOKENS);
    let adapter = LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap();
    let err =
        save_merged_checkpoint(&mut model, &adapter, &src, &alias, Some(Dtype::F32)).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("refusing in-place checkpoint overwrite")),
        "{err}"
    );
    assert_eq!(fs::read_link(&alias).unwrap(), Path::new("src"));
    assert_eq!(snapshot(&src), before);
    assert_eq!(logits(&model, &TOKENS), baseline_logits);

    for dtype in [Dtype::F32, Dtype::BF16] {
        let err =
            save_merged_checkpoint(&mut model, &adapter, &src, &occupied, Some(dtype)).unwrap_err();
        assert!(
            matches!(&err, Error::Io(msg) if msg.contains("occupied")),
            "{err}"
        );
        assert_eq!(fs::read(&occupied).unwrap(), b"previous output");
        assert_eq!(snapshot(&src), before);
        assert_eq!(logits(&model, &TOKENS), baseline_logits);
    }
}

#[test]
fn dpo_cli_ref_from_init_adapter_rejects_invalid_flag_combinations() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["dpo-train", "--ref-from-init-adapter"])
            .args(args)
            .args(["--out", "/nonexistent/out", "/nonexistent/model.gguf"])
            .output()
            .unwrap()
    };
    for (args, expected) in [
        (&["--loss", "simpo"][..], "--ref-from-init-adapter is only valid with --loss dpo"),
        (&["--loss", "orpo"][..], "--ref-from-init-adapter is only valid with --loss dpo"),
        (&["--cache-ref-logprobs", "/nonexistent/refs"][..], "--ref-from-init-adapter requires --init-adapter <dir>"),
        (&["--init-adapter", "/nonexistent/adapter", "--no-ref-cache"][..], "--ref-from-init-adapter cannot be combined with --no-ref-cache"),
    ] {
        let result = run(args);
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && error.contains(expected), "{args:?}: {error}");
    }
    let help = run(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--ref-from-init-adapter"));
}

#[test]
fn dpo_cli_attached_cache_checks_step0_before_training_or_export() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = tmp_dir("dpo-cli-init-ref");
    let model_dir = root.join("model");
    let init_dir = root.join("init");
    let out_dir = root.join("out");
    let cache_path = root.join("refs.safetensors");
    let data_path = root.join("prefs.jsonl");

    let kind = DenseKind::TiedBf16;
    let model = build_dense(kind, Device::Cpu);
    save_safetensors(&model, &model_dir).unwrap();
    fs::write(model_dir.join("config.json"), cfg_json(kind)).unwrap();
    write_dpo_cli_tokenizer(&model_dir);
    fs::write(&data_path, concat!(
        "{\"prompt\":\"ab\",\"chosen\":\"c\",\"rejected\":\"de\"}\n",
        "{\"prompt\":\"de\",\"chosen\":\"f\",\"rejected\":\"ac\"}\n",
    )).unwrap();
    LoraAdapter::new(&model, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() })
        .unwrap().save(&init_dir).unwrap();

    let run = |extra: &[&str]| {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args([
                "dpo-train", "--cpu", "--raw", "--steps", "1", "--batch", "3", "--accum", "2",
                "--grad-checkpoint", "--skip-preflight", "--ref-from-init-adapter",
                "--init-adapter", init_dir.to_str().unwrap(),
                "--cache-ref-logprobs", cache_path.to_str().unwrap(), "--data", data_path.to_str().unwrap(),
                "--out", out_dir.to_str().unwrap(), model_dir.to_str().unwrap(),
            ])
            .args(extra)
            .output()
            .unwrap();
        (result.status.success(), String::from_utf8(result.stderr).unwrap())
    };

    let (ok, log) = run(&[]);
    assert!(ok && log.contains("ref logprobs: computed 2 pair(s) with pi_ref = init_adapter"), "{log}");
    assert!(out_dir.join("adapter_model.safetensors").is_file());
    fs::remove_dir_all(&out_dir).unwrap();

    // Keep valid provenance and finite tensors so the cache hit reaches the pre-update loss check.
    let replace_nlls = || {
        let cache = safetensors::SafeTensors::open(&cache_path, Device::Cpu).unwrap();
        let rejected = cache.get("ref_nll_l").unwrap();
        let digest = cache.get("pair_sha256").unwrap();
        let wrong = Array::from_slice(&[1000.0, 1000.0], &[2], Device::Cpu).unwrap();
        let meta: Vec<_> = cache.metadata().iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let altered = root.join("altered.safetensors");
        safetensors::save(&altered, &[("ref_nll_w", &wrong), ("ref_nll_l", &rejected), ("pair_sha256", &digest)], &meta).unwrap();
        drop(cache);
        fs::rename(altered, &cache_path).unwrap();
        fs::read(&cache_path).unwrap()
    };
    let corrupt_refs = replace_nlls();

    let (ok, log) = run(&[]);
    assert!(!ok && log.contains("ref logprobs: cache hit") && log.contains("pi_ref = init_adapter"), "{log}");
    assert!(log.contains("--ref-from-init-adapter Step-0 loss") && log.contains("(tolerance 5e-3)"), "{log}");
    assert!(!log.lines().any(|line| line.starts_with("step ")), "{log}");
    assert!(!out_dir.exists());
    assert_eq!(fs::read(&cache_path).unwrap(), corrupt_refs);

    for skip_guard in [["--label-smoothing", "0.1"], ["--steps", "0"]] {
        let (ok, log) = run(&skip_guard);
        assert!(ok && log.contains("ref logprobs: cache hit"), "{skip_guard:?}: {log}");
    }
    let (ok, log) = run(&["--rewrite-ref-logprobs"]);
    assert!(ok && log.contains("ref logprobs: recomputed 2 pair(s), replaced") && log.contains("pi_ref = init_adapter"), "{log}");
    assert_ne!(fs::read(&cache_path).unwrap(), corrupt_refs);

    LoraAdapter::new(&model, LoraConfig { r: 2, alpha: 4.0, dropout: 0.25, ..LoraConfig::all_linear() })
        .unwrap().save(&init_dir).unwrap();
    let (ok, log) = run(&["--rewrite-ref-logprobs"]);
    assert!(ok && log.contains("pi_ref = init_adapter"), "{log}");
    replace_nlls();
    let (ok, log) = run(&[]);
    assert!(ok && log.contains("ref logprobs: cache hit"), "{log}");
}

pub(super) fn write_dpo_cli_tokenizer(model_dir: &Path) {
    fs::write(
        model_dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6},"merges":[]},
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"added_tokens":[]}"#,
    ).unwrap();
}

#[test]
fn dpo_cli_checks_dynamic_ntk_schedule_before_accessing_cache() {
    let root = tmp_dir("dpo-cli-dynamic-ntk");
    let model_dir = root.join("model");
    let init_dir = root.join("init");
    let cache = root.join("refs.safetensors");
    let data = root.join("prefs.jsonl");
    let out = root.join("out");
    let kind = DenseKind::TiedBf16;
    let model = build_dense(kind, Device::Cpu);
    save_safetensors(&model, &model_dir).unwrap();
    let config = cfg_json(kind);
    let config = format!(
        r#"{},"max_position_embeddings":3,"rope_scaling":{{"rope_type":"dynamic","factor":2.0}}}}"#,
        config.trim_end_matches('}'),
    );
    fs::write(model_dir.join("config.json"), config).unwrap();
    write_dpo_cli_tokenizer(&model_dir);
    LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap().save(&init_dir).unwrap();

    let write_data = |chosen_a, chosen_b| {
        fs::write(&data, format!(
            "{{\"prompt\":\"ab\",\"chosen\":\"{chosen_a}\",\"rejected\":\"de\"}}\n\
             {{\"prompt\":\"de\",\"chosen\":\"{chosen_b}\",\"rejected\":\"ac\"}}\n",
        )).unwrap();
    };
    let run = |batch, extra: &[&str]| {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["dpo-train", "--cpu", "--raw", "--steps", "1", "--batch", batch, "--skip-preflight"])
            .arg("--init-adapter").arg(&init_dir)
            .arg("--cache-ref-logprobs").arg(&cache)
            .arg("--data").arg(&data)
            .arg("--out").arg(&out)
            .arg(&model_dir).args(extra).output().unwrap();
        (result.status.success(), String::from_utf8(result.stderr).unwrap())
    };
    let refusal = "--cache-ref-logprobs with Dynamic NTK: step 0, micro-batch 0, chosen widths \
                   2..=4 exceed max_position_embeddings=3 in a ragged batch. Use --batch 1";
    write_data("c", "abc");
    let (ok, log) = run("2", &["--ref-from-init-adapter"]);
    assert!(!ok && log.contains(refusal), "{log}");
    assert!(!cache.exists());
    assert!(!out.exists());

    fs::write(&cache, b"invalid existing cache").unwrap();
    let (ok, log) = run("2", &["--allow-base-ref"]);
    assert!(!ok && log.contains(refusal), "{log}");
    assert_eq!(fs::read(&cache).unwrap(), b"invalid existing cache");
    fs::remove_file(&cache).unwrap();

    for (batch, chosen_a, chosen_b) in [("1", "c", "abc"), ("2", "cde", "abc"), ("2", "c", "ab")] {
        write_data(chosen_a, chosen_b);
        let (ok, log) = run(batch, &["--ref-from-init-adapter"]);
        assert!(ok && log.contains("pi_ref = init_adapter"), "{log}");
        assert!(cache.is_file());
        assert!(out.join("adapter_model.safetensors").is_file());
        fs::remove_file(&cache).unwrap();
        fs::remove_dir_all(&out).unwrap();
    }
}
