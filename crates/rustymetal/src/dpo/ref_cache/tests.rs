#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::tmp_path::TmpPath;

fn sample_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(1, vec![1, 5, 9], vec![1, 2, 3, 4]).unwrap(),
        PreferencePair::new(2, vec![7, 8, 10, 11], vec![7, 8, 12]).unwrap(),
    ]
}

fn write_fake_model_dir(dir: &Path, sharded: bool) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), b"{\"model_type\":\"qwen3\"}").unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();
    if sharded {
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), b"shard-one-bytes").unwrap();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), b"shard-two-bytes").unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
    } else {
        std::fs::write(dir.join("model.safetensors"), b"single-model-bytes").unwrap();
    }
}

#[test]
fn model_hashing_is_content_only_and_covers_shards_gguf_and_init_adapter() {
    let root = TmpPath::dir("ref-cache-hash", "root");
    let dir_a = root.join("dir_a");
    let dir_b = root.join("moved_dir_b");
    write_fake_model_dir(&dir_a, true);
    write_fake_model_dir(&dir_b, true);
    let (bm_a, tk_a) = model_and_tokenizer_sha256(&dir_a).unwrap();
    let (bm_b, tk_b) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_eq!(bm_a, bm_b, "moving a model dir must not change base_model_sha256");
    assert_eq!(tk_a, tk_b, "moving a model dir must not change tokenizer_sha256");

    // Mutating one shard byte changes base_model_sha256 but keeps tokenizer_sha256
    std::fs::write(dir_b.join("model-00002-of-00002.safetensors"), b"shard-two-BYTEx").unwrap();
    let (bm_b2, tk_b2) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_ne!(bm_a, bm_b2);
    assert_eq!(tk_a, tk_b2);

    // Mutating tokenizer.json changes both
    std::fs::write(dir_b.join("tokenizer.json"), b"{\"version\":\"1.1\"}").unwrap();
    let (bm_b3, tk_b3) = model_and_tokenizer_sha256(&dir_b).unwrap();
    assert_ne!(bm_b2, bm_b3);
    assert_ne!(tk_b2, tk_b3);

    // GGUF single-file content-only hashing
    let g1 = root.join("first.gguf");
    let g2 = root.join("renamed.gguf");
    std::fs::write(&g1, b"GGUF-fake-payload-12345").unwrap();
    std::fs::write(&g2, b"GGUF-fake-payload-12345").unwrap();
    assert_eq!(model_and_tokenizer_sha256(&g1).unwrap(), model_and_tokenizer_sha256(&g2).unwrap());
    std::fs::write(&g2, b"GGUF-fake-payload-12346").unwrap();
    assert_ne!(model_and_tokenizer_sha256(&g1).unwrap(), model_and_tokenizer_sha256(&g2).unwrap());

    // --init-adapter hashing: None -> "none", Some -> 64-hex sensitive to both files
    assert_eq!(init_adapter_sha256(None).unwrap(), NONE_SHA256);
    let ad1 = root.join("ad1");
    std::fs::create_dir_all(&ad1).unwrap();
    std::fs::write(ad1.join("adapter_config.json"), b"{\"r\":4}").unwrap();
    std::fs::write(ad1.join("adapter_model.safetensors"), b"weights-v1").unwrap();
    let h1 = init_adapter_sha256(Some(&ad1)).unwrap();
    assert_eq!(h1.len(), 64);
    assert_ne!(h1, NONE_SHA256);
    std::fs::write(ad1.join("adapter_model.safetensors"), b"weights-v2").unwrap();
    assert_ne!(h1, init_adapter_sha256(Some(&ad1)).unwrap());
}

#[test]
fn sync_failure_preserves_existing_cache_and_removes_temp_file() {
    let root = TmpPath::dir("ref-cache-sync-fail", "root");
    let path = root.join("cache.safetensors");
    let key = RefCacheKey::from_parts(
        &sample_pairs(),
        &ChatDelimiters::raw(),
        true,
        "1".repeat(64),
        "2".repeat(64),
        NONE_SHA256.to_string(),
        0,
    )
    .unwrap();
    let rw = Array::from_slice(&[1.25f32, 2.5], &[2], Device::Cpu).unwrap();
    let rl = Array::from_slice(&[3.75f32, 4.125], &[2], Device::Cpu).unwrap();
    save_ref_cache_atomic(&path, &rw, &rl, &key, Device::Cpu).unwrap();
    let original = std::fs::read(&path).unwrap();
    let tmp_path = root.join(format!("cache.safetensors.tmp.{}", std::process::id()));

    let err = save_ref_cache_atomic_with_sync(&path, &rl, &rw, &key, Device::Cpu, |tmp| {
        assert_eq!(tmp, tmp_path);
        assert!(tmp.is_file());
        Err(Error::Io(format!("{}: injected sync failure", tmp.display())))
    })
    .unwrap_err();

    assert!(matches!(err, Error::Io(msg) if msg == format!("{}: injected sync failure", tmp_path.display())));
    assert_eq!(std::fs::read(&path).unwrap(), original);
    let remaining: Vec<_> = std::fs::read_dir(&*root).unwrap().map(|entry| entry.unwrap().path()).collect();
    assert_eq!(remaining, [path]);
}

#[test]
fn fail_closed_on_every_metadata_schema_dtype_shape_nan_and_pair_digest_mismatch() {
    let root = TmpPath::dir("ref-cache-fail", "root");
    let pairs = sample_pairs();
    let key = RefCacheKey::from_parts(
        &pairs,
        &ChatDelimiters::raw(),
        true,
        "1".repeat(64),
        "2".repeat(64),
        NONE_SHA256.to_string(),
        0,
    )
    .unwrap();
    let rw = Array::from_slice(&[1.25f32, 2.5f32], &[2], Device::Cpu).unwrap();
    let rl = Array::from_slice(&[3.75f32, 4.125f32], &[2], Device::Cpu).unwrap();
    let pair_arr = Array::from_indices(&key.pair_words, &[2, 8], Device::Cpu).unwrap();
    let good_path = root.join("good.safetensors");
    save_ref_cache_atomic(&good_path, &rw, &rl, &key, Device::Cpu).unwrap();

    let base_meta = || -> Vec<(String, String)> {
        vec![
            ("format".into(), FORMAT.into()),
            ("version".into(), VERSION.into()),
            ("num_pairs".into(), "2".into()),
            ("dataset_sha256".into(), key.dataset_sha256.clone()),
            ("pairs_sha256".into(), key.pairs_sha256.clone()),
            ("delimiters_sha256".into(), key.delimiters_sha256.clone()),
            ("tokenizer_sha256".into(), key.tokenizer_sha256.clone()),
            ("base_model_sha256".into(), key.base_model_sha256.clone()),
            ("init_adapter_sha256".into(), key.init_adapter_sha256.clone()),
            ("pad_id".into(), "0".into()),
            ("pi_ref".into(), PI_REF_BASE.into()),
            ("compute_device".into(), "Cpu".into()),
        ]
    };
    let save_custom = |name: &str, tensors: &[(&str, &Array)], meta: &[(String, String)]| -> PathBuf {
        let p = root.join(name);
        let mref: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        safetensors::save(&p, tensors, &mref).unwrap();
        p
    };

    // 1. Unknown version -> Unsupported
    let mut m = base_meta();
    m[1].1 = "2".into();
    let p = save_custom("ver2.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Unsupported(s)) if s.contains("version")));

    // 2. pi_ref != "base" -> Unsupported naming pi_ref
    let mut m = base_meta();
    m[10].1 = "pi_SFT".into();
    let p = save_custom("pisft.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Unsupported(s)) if s.contains("pi_ref")));

    // 3. Wrong format / missing metadata / extra metadata -> Format
    let mut m = base_meta();
    m[0].1 = "other.format".into();
    let p = save_custom("badfmt.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("format")));

    let mut m = base_meta();
    m.retain(|(k, _)| k != "tokenizer_sha256");
    let p = save_custom("missmeta.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("tokenizer_sha256")));

    let mut m = base_meta();
    m.push(("unexpected_key".into(), "1".into()));
    let p = save_custom("extrameta.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("unexpected_key")));

    // 4. Every keyed hash field mismatch -> InvalidArgument naming field + 16-hex prefix
    for field in ["base_model_sha256", "init_adapter_sha256", "tokenizer_sha256", "delimiters_sha256", "dataset_sha256", "pairs_sha256"] {
        let mut m = base_meta();
        let tampered = "deadbeefcafebabe".repeat(4);
        m.iter_mut().find(|(k, _)| k == field).unwrap().1 = tampered;
        let p = save_custom(&format!("bad_{field}.st"), &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
        let err = load_ref_cache(&p, &key, Device::Cpu).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref s) if s.contains(field) && s.contains("deadbeefcafebabe")),
            "field={field}: got {err:?}"
        );
    }

    // 5. num_pairs and pad_id mismatch -> InvalidArgument naming field
    let mut m = base_meta();
    m[2].1 = "3".into();
    let p = save_custom("badn.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::InvalidArgument(s)) if s.contains("num_pairs")));

    let mut m = base_meta();
    m[9].1 = "99".into();
    let p = save_custom("badpad.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::InvalidArgument(s)) if s.contains("pad_id")));

    // 6. Missing / extra tensor, wrong dtype (F16), wrong shape, NaN/Inf -> Format
    let m = base_meta();
    let p = save_custom("misst.st", &[("ref_nll_w", &rw), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("ref_nll_l")));

    let p = save_custom("extrat.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr), ("extra_t", &rw)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("extra_t")));

    let rw_f16 = rw.astype(Dtype::F16);
    let p = save_custom("f16.st", &[("ref_nll_w", &rw_f16), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("F16")));

    let rw_2d = rw.try_reshape(&[2, 1]).unwrap();
    let p = save_custom("shape2d.st", &[("ref_nll_w", &rw_2d), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("shape")));

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let rw_bad = Array::from_slice(&[1.0f32, bad_val], &[2], Device::Cpu).unwrap();
        let p = save_custom("nonfinite.st", &[("ref_nll_w", &rw_bad), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
        assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("non-finite")));
    }

    // 7. Tampered pair_sha256 row (metadata matches, tensor row 1 flipped) -> InvalidArgument
    let mut bad_words = key.pair_words.clone();
    bad_words[8] ^= 1;
    let bad_pair_arr = Array::from_indices(&bad_words, &[2, 8], Device::Cpu).unwrap();
    let p = save_custom("badrow.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &bad_pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::InvalidArgument(s)) if s.contains("pair_sha256[1]")));

    // 8. Nonexistent file -> Io; corrupt file -> Format
    assert!(matches!(load_ref_cache(&root.join("missing.st"), &key, Device::Cpu), Err(Error::Io(_))));
    let corrupt = root.join("corrupt.st");
    std::fs::write(&corrupt, b"not-safetensors").unwrap();
    assert!(matches!(load_ref_cache(&corrupt, &key, Device::Cpu), Err(Error::Format(_))));

    // 9. --raw vs chat delimiters key mismatch
    let chat_delim = ChatDelimiters {
        user_open: "<|im_start|>user\n",
        assistant_open: "<|im_end|>\n<|im_start|>assistant\n",
        turn_close: "<|im_end|>",
    };
    let key_chat = RefCacheKey::from_parts(&pairs, &chat_delim, false, "1".repeat(64), "2".repeat(64), NONE_SHA256.to_string(), 0).unwrap();
    assert!(matches!(load_ref_cache(&good_path, &key_chat, Device::Cpu), Err(Error::InvalidArgument(s)) if s.contains("delimiters_sha256")));

    // 10. Non-ASCII / multi-byte UTF-8 cached metadata must return InvalidArgument (never panic on char boundary)
    for utf8_val in ["€€€€€€".to_string(), "€".repeat(20)] {
        let mut m = base_meta();
        m.iter_mut().find(|(k, _)| k == "dataset_sha256").unwrap().1 = utf8_val;
        let p = save_custom("utf8_meta.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
        let err = load_ref_cache(&p, &key, Device::Cpu).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref s) if s.contains("dataset_sha256") && s.contains(&key.dataset_sha256[..16])),
            "non-ASCII dataset_sha256 should return InvalidArgument without panic, got: {err:?}"
        );
    }

    // 11. Inconsistent caller-constructed RefCacheKey.pair_words length fails closed with InvalidArgument (never panics)
    let mut bad_key = key.clone();
    bad_key.pair_words.pop();
    assert!(matches!(
        load_ref_cache(&good_path, &bad_key, Device::Cpu),
        Err(Error::InvalidArgument(s)) if s.contains("pair_sha256 words length")
    ));
}
