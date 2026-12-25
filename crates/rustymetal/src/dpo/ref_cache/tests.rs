#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::dpo::chat::ChatDelimiters;
use crate::dpo::{DpoConfig, preference_batch_loss};
use crate::lora::{LoraAdapter, LoraConfig, override_adapter};
use crate::nn::{Config, Weights};
use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use std::path::PathBuf;
use std::sync::Arc;

fn sample_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(1, vec![1, 5, 9], vec![1, 2, 3, 4]).unwrap(),
        PreferencePair::new(2, vec![7, 8, 10, 11], vec![7, 8, 12]).unwrap(),
    ]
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
            ("wsp_patch_sha256".into(), NONE_SHA256.into()),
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

    // 2. Unknown pi_ref -> Unsupported naming pi_ref
    let mut m = base_meta();
    m[10].1 = "pi_SFT".into();
    let p = save_custom("pisft.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Unsupported(s)) if s.contains("pi_ref")));

    // 3. Wrong format / missing metadata / extra metadata -> Format
    let mut m = base_meta();
    m[0].1 = "other.format".into();
    let p = save_custom("badfmt.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
    assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains("format")));

    for field in ["tokenizer_sha256", "wsp_patch_sha256"] {
        let mut m = base_meta();
        m.retain(|(k, _)| k != field);
        let p = save_custom("missmeta.st", &[("ref_nll_w", &rw), ("ref_nll_l", &rl), ("pair_sha256", &pair_arr)], &m);
        assert!(matches!(load_ref_cache(&p, &key, Device::Cpu), Err(Error::Format(s)) if s.contains(field)));
    }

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

fn init_adapter_key(pairs: &[PreferencePair], adapter_hash: String) -> RefCacheKey {
    RefCacheKey::from_parts(
        pairs,
        &ChatDelimiters::raw(),
        true,
        "1".repeat(64),
        "2".repeat(64),
        adapter_hash,
        0,
    )
    .unwrap()
}

#[test]
fn reference_cache_isolates_policy_mode_and_wsp_patch() {
    let pairs = sample_pairs();
    let empty = init_adapter_key(&pairs, NONE_SHA256.into());
    assert!(matches!(
        empty.with_ref_mode(RefPolicyMode::AttachedInitAdapter),
        Err(Error::InvalidArgument(msg)) if msg == "pi_ref init_adapter requires an init_adapter_sha256 digest"
    ));
    let base = init_adapter_key(&pairs, "3".repeat(64));
    let attached = base.clone().with_ref_mode(RefPolicyMode::AttachedInitAdapter).unwrap();
    let patched = attached.clone().with_wsp_patch_sha256("4".repeat(64));
    assert_eq!(base.pi_ref, PI_REF_BASE);
    assert_eq!(attached.pi_ref, PI_REF_INIT_ADAPTER);
    assert_eq!(attached.wsp_patch_sha256, NONE_SHA256);
    assert_ne!(base.short_id(), attached.short_id());
    assert_ne!(attached.short_id(), patched.short_id());

    let root = TmpPath::dir("dpo-ref-mode", "root");
    let path = root.join("refs.safetensors");
    let refs = Array::from_slice(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
    assert!(matches!(
        init_adapter_key(&pairs, String::new()).with_ref_mode(RefPolicyMode::AttachedInitAdapter),
        Err(Error::InvalidArgument(msg)) if msg == "pi_ref init_adapter requires an init_adapter_sha256 digest"
    ));
    let empty_patch = attached.clone().with_wsp_patch_sha256(String::new());
    assert!(matches!(
        save_ref_cache_atomic(&path, &refs, &refs, &empty_patch, Device::Cpu),
        Err(Error::InvalidArgument(msg)) if msg == "wsp_patch_sha256 must be a digest or \"none\""
    ));
    assert!(!path.exists());
    for (key, wrong) in [(&base, &attached), (&attached, &base)] {
        save_ref_cache_atomic(&path, &refs, &refs, key, Device::Cpu).unwrap();
        assert_eq!(load_ref_cache(&path, key, Device::Cpu).unwrap().0.to_bits().unwrap(), refs.to_bits().unwrap());
        assert!(matches!(
            load_ref_cache(&path, wrong, Device::Cpu),
            Err(Error::InvalidArgument(msg)) if msg.contains("cache key mismatch on pi_ref")
        ));
    }
    assert!(matches!(
        load_ref_cache(&path, &patched, Device::Cpu),
        Err(Error::InvalidArgument(msg)) if msg.contains("cache key mismatch on wsp_patch_sha256")
    ));
    save_ref_cache_atomic(&path, &refs, &refs, &patched, Device::Cpu).unwrap();
    load_ref_cache(&path, &patched, Device::Cpu).unwrap();
}

fn tiny_reference_model() -> LlamaModel {
    let cfg = Config::from_json(&crate::json::parse(r#"{
        "model_type":"llama","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":1,
        "num_key_value_heads":1,"intermediate_size":32,"vocab_size":16,"rms_norm_eps":1e-6,
        "tie_word_embeddings":true,"rope_theta":10000.0
    }"#).unwrap()).unwrap();
    let mut rng = Rng::new(515);
    let arrays = [
        ("model.embed_tokens.weight", [16, 16]),
        ("model.layers.0.self_attn.q_proj.weight", [16, 16]),
        ("model.layers.0.self_attn.k_proj.weight", [16, 16]),
        ("model.layers.0.self_attn.v_proj.weight", [16, 16]),
        ("model.layers.0.self_attn.o_proj.weight", [16, 16]),
        ("model.layers.0.mlp.gate_proj.weight", [32, 16]),
        ("model.layers.0.mlp.up_proj.weight", [32, 16]),
        ("model.layers.0.mlp.down_proj.weight", [16, 32]),
    ].into_iter().map(|(name, shape)| {
        let vals: Vec<f32> = (0..shape[0] * shape[1]).map(|_| rng.uniform(-0.4, 0.4)).collect();
        (name.into(), Array::from_slice(&vals, &shape, Device::Cpu).unwrap())
    }).chain([
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
    ].into_iter().map(|name| (name.into(), Array::from_slice(&[1.0; 16], &[16], Device::Cpu).unwrap()))).collect();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), Device::Cpu).unwrap()
}

fn nonzero_adapter(model: &LlamaModel, dropout: f64, seed: u64) -> LoraAdapter {
    let cfg = LoraConfig { r: 2, alpha: 8.0, dropout, seed, ..LoraConfig::all_linear() };
    let mut adapter = LoraAdapter::new(model, cfg).unwrap();
    let mut rng = Rng::new(seed);
    let params = adapter.params().iter().map(|p| {
        let vals: Vec<f32> = (0..p.shape().iter().product()).map(|_| rng.uniform(-1.0, 1.0)).collect();
        Array::from_slice(&vals, p.shape(), Device::Cpu).unwrap()
    }).collect();
    adapter.set_params(params).unwrap();
    adapter
}

fn reference_bits((w, l): &(Array, Array)) -> (Vec<u32>, Vec<u32>) {
    (w.to_bits().unwrap(), l.to_bits().unwrap())
}

#[test]
fn attached_init_adapter_ref_has_step0_parity_and_disables_dropout() {
    let mut model = tiny_reference_model();
    let pair = sample_pairs().remove(0);
    let batch = PreferenceBatch::single(pair.clone()).unwrap();
    let pairs = &[pair];
    let mode = RefPolicyMode::AttachedInitAdapter;
    model.checkpoint_every = 1;
    assert!(matches!(
        compute_ref_nlls_with_mode(&mut model, pairs, 0, mode),
        Err(Error::InvalidArgument(msg)) if msg == "attached init-adapter reference requires an installed adapter"
    ));
    assert_eq!(model.checkpoint_every, 1);

    nonzero_adapter(&model, 0.0, 42).install_into(&mut model).unwrap();
    let attached = compute_ref_nlls_with_mode(&mut model, pairs, 0, mode).unwrap();
    assert_eq!(model.checkpoint_every, 1);
    let base = compute_ref_nlls(&mut model, pairs, 0).unwrap();
    let distance = |(rw, rl): &(Array, Array)| {
        let loss = preference_batch_loss(&model, &batch, &DpoConfig::dpo(0.5), Some((rw, rl))).unwrap();
        (loss.to_vec().unwrap()[0] - std::f32::consts::LN_2).abs()
    };
    assert!(distance(&attached) < 1e-4);
    assert!(distance(&base) > 0.05, "base-mode distance was {}", distance(&base));

    model.adapter.as_mut().unwrap().config.dropout = 0.75;
    let dropout_configured = compute_ref_nlls_with_mode(&mut model, pairs, 0, mode).unwrap();
    assert_eq!(reference_bits(&attached), reference_bits(&dropout_configured));
    let dropout_active = super::super::loss::pair_nll_sums(&model, &batch, Some((7, 0))).unwrap();
    assert_ne!(reference_bits(&dropout_active), reference_bits(&attached));

    let invalid_batch = PreferenceBatch::single(PreferencePair::new(1, vec![1, 16], vec![1, 3]).unwrap()).unwrap();
    assert!(matches!(
        policy_pair_nll_sums(&mut model, &invalid_batch, mode),
        Err(Error::InvalidArgument(msg)) if msg.contains("target token id 16")
    ));
    assert_eq!(model.checkpoint_every, 1);
    assert!(model.adapter.is_some());
}

#[test]
fn attached_cache_keeps_the_initial_adapter_anchor_after_replacement() {
    let root = TmpPath::dir("dpo-ref-anchor", "root");
    let init_dir = root.join("init");
    let later_dir = root.join("later");
    let path = root.join("refs.safetensors");
    let mut model = tiny_reference_model();
    let pairs = sample_pairs();
    let mode = RefPolicyMode::AttachedInitAdapter;

    nonzero_adapter(&model, 0.0, 42).save(&init_dir).unwrap();
    nonzero_adapter(&model, 0.0, 43).save(&later_dir).unwrap();
    LoraAdapter::load_into(&init_dir, &mut model).unwrap();
    let refs = compute_ref_nlls_with_mode(&mut model, &pairs, 0, mode).unwrap();
    let init_bits = reference_bits(&refs);
    let key_for = |digest| init_adapter_key(&pairs, digest).with_ref_mode(mode).unwrap();
    let init_sha = init_adapter_sha256(Some(&init_dir)).unwrap();
    let snapshot = InitAdapterSnapshot::capture(&init_dir).unwrap();
    let snap_path = snapshot.path().to_owned();
    assert_eq!(snapshot.sha256(), init_sha);
    std::fs::rename(&init_dir, root.join("previous")).unwrap();
    std::fs::rename(&later_dir, &init_dir).unwrap();

    LoraAdapter::detach_from(&mut model).unwrap();
    LoraAdapter::load_into(snapshot.path(), &mut model).unwrap();
    let refs = compute_ref_nlls_with_mode(&mut model, &pairs, 0, mode).unwrap();
    assert_eq!(reference_bits(&refs), init_bits);
    let key = key_for(snapshot.sha256().to_string());

    LoraAdapter::detach_from(&mut model).unwrap();
    LoraAdapter::load_into(&init_dir, &mut model).unwrap();
    assert_ne!(reference_bits(&compute_ref_nlls_with_mode(&mut model, &pairs, 0, mode).unwrap()), init_bits);
    assert_eq!(reference_bits(&refs), init_bits);
    save_ref_cache_atomic(&path, &refs.0, &refs.1, &key, Device::Cpu).unwrap();
    assert_eq!(reference_bits(&load_ref_cache(&path, &key, Device::Cpu).unwrap()), init_bits);
    assert!(matches!(
        load_ref_cache(&path, &key_for(init_adapter_sha256(Some(&init_dir)).unwrap()), Device::Cpu),
        Err(Error::InvalidArgument(msg)) if msg.contains("cache key mismatch on init_adapter_sha256")
    ));
    drop(snapshot);
    assert!(!snap_path.exists());
}

#[test]
fn init_adapter_snapshot_refuses_mid_capture_replacement_and_cleans_up() {
    let root = TmpPath::dir("dpo-ref-torn", "root");
    let dir = root.join("init");
    let later = root.join("later");
    let model = tiny_reference_model();
    let weights = "adapter_model.safetensors";
    nonzero_adapter(&model, 0.0, 42).save(&dir).unwrap();
    nonzero_adapter(&model, 0.0, 43).save(&later).unwrap();
    let mut snap_path = PathBuf::new();
    let result = InitAdapterSnapshot::capture_inner(&dir, |path| {
        snap_path = path.to_owned();
        assert!(path.join("adapter_config.json").is_file());
        assert!(!path.join(weights).exists());
        std::fs::rename(later.join(weights), dir.join(weights)).unwrap();
    });
    assert!(matches!(result, Err(Error::Io(msg)) if msg.ends_with("init adapter changed during snapshot capture")));
    assert!(!snap_path.exists());
}

#[test]
fn reference_modes_ignore_outer_adapter_override_and_restore_it_on_error() {
    use super::super::loss::pair_nll_sums;

    let mut model = tiny_reference_model();
    nonzero_adapter(&model, 0.0, 42).install_into(&mut model).unwrap();
    let other = Arc::new(nonzero_adapter(&model, 0.75, 43));
    let batch = PreferenceBatch::single(sample_pairs().remove(0)).unwrap();
    let invalid = PreferenceBatch::single(PreferencePair::new(1, vec![1, 16], vec![1, 3]).unwrap()).unwrap();
    let check_override = |model: &LlamaModel| {
        let active = model.active_adapter();
        assert!(std::ptr::eq(active.adapter().unwrap(), other.as_ref()));
    };
    for mode in [RefPolicyMode::BaseDetached, RefPolicyMode::AttachedInitAdapter] {
        let expected = reference_bits(&policy_pair_nll_sums(&mut model, &batch, mode).unwrap());
        let _override = override_adapter(Some(Arc::clone(&other)));
        let undropped = reference_bits(&pair_nll_sums(&model, &batch, None).unwrap());
        other.with_active_dropout(7, 0, || {
            let dropped = reference_bits(&pair_nll_sums(&model, &batch, None)?);
            assert_ne!(dropped, undropped);
            assert_ne!(dropped, expected);
            assert_eq!(reference_bits(&policy_pair_nll_sums(&mut model, &batch, mode)?), expected);
            check_override(&model);
            assert!(matches!(policy_pair_nll_sums(&mut model, &invalid, mode),
                Err(Error::InvalidArgument(msg)) if msg.contains("target token id 16")));
            check_override(&model);
            assert_eq!(reference_bits(&pair_nll_sums(&model, &batch, None)?), dropped);
            Ok(())
        }).unwrap();
    }
}

#[test]
fn cached_dynamic_ntk_schedule_checks_wrapped_micro_batches_on_both_sides() {
    let mut model = tiny_reference_model();
    model.config.rope_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 2.0 };
    let pairs = sample_pairs();
    assert!(matches!(check_cached_dynamic_ntk_schedule(&model, &pairs, 5, 1, 1),
        Err(Error::Unsupported(msg)) if msg.contains("step 0, micro-batch 0, chosen widths 2..=3")));

    let mut rejected = vec![pairs[0].clone(), pairs[0].clone(), pairs[1].clone()];
    rejected[2].chosen_tokens.pop();
    assert!(check_cached_dynamic_ntk_schedule(&model, &rejected, 2, 1, 1).is_ok());
    for (accum, step_and_micro) in [(1, "step 1, micro-batch 0"), (2, "step 0, micro-batch 1")] {
        assert!(matches!(check_cached_dynamic_ntk_schedule(&model, &rejected, 2, accum, 2),
            Err(Error::Unsupported(msg)) if msg.contains(step_and_micro) && msg.contains("rejected widths 2..=3")));
    }
    assert!(check_cached_dynamic_ntk_schedule(&model, &rejected, 1, 2, 10).is_ok());
    assert!(check_cached_dynamic_ntk_schedule(&model, &rejected, 2, 2, 0).is_ok());
    assert!(check_cached_dynamic_ntk_schedule(&model, &rejected[..2], 2, 2, usize::MAX).is_ok());

    model.config.rope_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 3.0 };
    assert!(check_cached_dynamic_ntk_schedule(&model, &rejected, 2, 2, 10).is_ok());
}
