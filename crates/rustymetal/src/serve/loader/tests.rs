use super::*;

/// A split mmproj is charged all its shards, a missing one is an error (not a silent 0), and
/// the media store budget is the only other term.
#[test]
fn vision_bytes_sums_split_projectors_and_refuses_missing_ones() {
    let dir = std::env::temp_dir().join(format!("rustymetal-vision-bytes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
    let shard = |i: usize, n: usize| dir.join(format!("mm-{i:05}-of-{n:05}.gguf"));
    std::fs::write(shard(1, 2), vec![0u8; 1000]).unwrap_or_else(|e| panic!("{e}"));
    std::fs::write(shard(2, 2), vec![0u8; 500]).unwrap_or_else(|e| panic!("{e}"));
    let budget = crate::vision::DEFAULT_MEDIA_BUDGET as u64;
    assert_eq!(mmproj_bytes_budget(true, &[shard(1, 2)]).ok(), Some(1500 + budget));
    assert_eq!(mmproj_bytes_budget(true, &[]).ok(), Some(budget));
    assert_eq!(mmproj_bytes_budget(false, &[shard(1, 2)]).ok(), Some(0));
    assert!(mmproj_bytes_budget(true, &[dir.join("absent.gguf")]).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// Kimi-Linear caches latent K/V on its MLA layers only: the tiny fixture has 2 of 8
/// (`kv_lora_rank` 12 + 4 rope dimensions each).
#[test]
fn mla_kv_budget_counts_only_the_layers_that_cache() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny/model.gguf");
    assert_eq!(gguf_kv_elems_per_token(&path), Some(2 * (12 + 4)));
}

/// Nanbeige runs its 3 blocks twice with 6 KV slots (2 KV heads, key + value 16 + 16): the header estimate and
/// the loaded model's estimate both count 6 layers.
#[test]
fn looped_model_kv_budget_counts_every_loop() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
    assert_eq!(gguf_kv_elems_per_token(&path), Some(6 * 2 * 32));
    let m = crate::gguf::Gguf::open(&path, crate::Device::Cpu).and_then(|g| g.load_model()).unwrap_or_else(|e| panic!("{e}"));
    let est = m.kv_estimate(8, 64, &KvCacheConfig::default(), crate::kvcache::KvUse::PromptThenDecode);
    assert_eq!(est.bytes_per_token, 6 * 2 * 32 * 2);
}

#[cfg(target_os = "macos")]
#[test]
fn router_load_keeps_slots_kv_t1_and_attention_from_admission_snapshot() -> Result<()> {
    use crate::gguf::{ArrayValue, Value, parse_header_from_file};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use crate::json::Json;
    use crate::kvcache::KvQuant;
    use crate::preflight::autotune::{ModelByteInventory, current_tune_profile_key};
    use crate::serve::ServeConfig;

    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
    let mut header = parse_header_from_file(&source)?;
    let vocab = header.tensors.iter().find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| Error::Format("missing fixture embeddings".into()))?.dims[1];
    let tokens = (0..vocab).map(|i| format!("t{i}")).collect();
    header.metadata.extend([
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
    ]);
    let specs = header.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut writer = GgufWriter::new(Vec::new(), &header.metadata, specs)?;
    let bytes = std::fs::read(source).map_err(|e| Error::Io(e.to_string()))?;
    for t in &header.tensors {
        let start = header.data_start + t.offset;
        writer.write_tensor(&bytes[start..start + t.nbytes])?;
    }
    let temp = crate::tmp_path::TmpPath::dir("router-tune-snapshot", "model");
    let model = temp.join("model.gguf");
    std::fs::write(&model, writer.finish()?).map_err(|e| Error::Io(e.to_string()))?;
    let mut cfg = ModelEntryConfig::from_serve("snapshot", Some(model.clone()), ServeConfig {
        slots: 1, ctx_size: 64, prefill_chunk: 16,
        kv_config: KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
        ..Default::default()
    });
    cfg.draft_path = Some(model.clone());
    let inv = ModelByteInventory::from_path(&model)?;
    let key = Json::Object(current_tune_profile_key(&inv, cfg.serve.profile).json_fields()).to_json();
    let identity = key.trim_end_matches('}');
    let profile = temp.join("tune_profile.json");
    let write = |slots, threshold, knobs| std::fs::write(&profile, format!(
        r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{{"t1_gemm_min_m":{threshold}}},"serve_knobs":{{"slots":{slots}{knobs}}}}}]}}"#
    )).map_err(|e| Error::Io(e.to_string()));
    write(2, 12, r#","attn":"flash""#)?;
    let (reserved, snapshot) = estimate_model_bytes(&cfg, Some(&profile))?;
    let weights = estimate_path_weight_bytes(&model)?;
    let estimate_pair = |slots, kv: KvCacheConfig| {
        2 * weights + estimate_path_kv_bytes(&model, 64, slots, &kv)
            + estimate_path_kv_bytes(&model, 64, slots, &kv.for_draft())
    };
    assert_eq!(reserved, estimate_pair(2, cfg.serve.kv_config));

    write(4, 16, r#","kv_quant":"none""#)?;
    let (new_reservation, new_snapshot) = estimate_model_bytes(&cfg, Some(&profile))?;
    let f16 = KvCacheConfig { quant: None, ..cfg.serve.kv_config };
    assert_eq!(new_reservation, estimate_pair(4, f16));
    assert_eq!(new_snapshot.serve_knobs.and_then(|knobs| knobs.kv_quant), Some(crate::preflight::autotune::KvChoice::F16));
    // The fixture's 16-wide heads cannot build a Q8 draft cache (minimum group width is 32).
    let mut target_only = cfg.clone();
    target_only.draft_path = None;
    let loaded = load_model_bundle(&target_only, snapshot.clone(), None, false, Arc::new(|| {}), None)?;
    assert!(loaded.sched.watcher().is_none());
    assert_eq!(loaded.sched.slot_snapshots().len(), 2);
    assert_eq!(loaded.kv_config.quant, Some(KvQuant::Q8));
    assert_eq!(loaded.serve_config.t1_thresholds.t1_gemm_min_m, 12);
    assert_eq!(loaded.model.attn_impl, crate::AttnImpl::Flash);

    let watcher = DisconnectWatcher::new().ok_or_else(|| Error::Io("missing test disconnect watcher".into()))?;
    let watched = load_model_bundle(
        &target_only, snapshot.clone(), None, false, Arc::new(|| {}), Some(Arc::clone(&watcher)),
    )?;
    assert!(watched.sched.watcher().is_some_and(|actual| Arc::ptr_eq(&watcher, &actual)));

    cfg.serve.kv_config = f16;
    let loaded = load_model_bundle(&cfg, snapshot, None, false, Arc::new(|| {}), None)?;
    assert_eq!(loaded.draft.as_ref().map(|draft| draft.attn_impl), Some(crate::AttnImpl::Flash));
    Ok(())
}

#[test]
fn tq4_path_kv_accounting_and_mla_bypass() {
    use crate::kvcache::KvQuant;
    let tq4_unprot = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() };
    let tq4_prot = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() };
    let k8v4_prot = KvCacheConfig { quant: Some(KvQuant::TqK8V4), tq4_protect_boundaries: true, ..Default::default() };
    assert_eq!(uniform_gqa_kv_bytes_per_token(36, 8, 128, &tq4_unprot), 39_168);
    assert_eq!(uniform_gqa_kv_bytes_per_token(36, 8, 128, &tq4_prot), 41_344);
    assert_eq!(uniform_gqa_kv_bytes_per_token(36, 8, 128, &k8v4_prot), 59_840);
    let elems = 36u64 * 8 * 128 * 2;
    assert_eq!(kv_bytes_per_token_for_elems(elems, false, &tq4_unprot), 39_168);
    assert_eq!(kv_bytes_per_token_for_elems(elems, false, &k8v4_prot), 58_752);
    assert_eq!(kv_bytes_per_token_for_elems(576, true, &tq4_prot), 576 * 2);
    let mla_f32 = KvCacheConfig { quant: Some(KvQuant::Tq4), store_dtype: Some(crate::Dtype::F32), ..Default::default() };
    assert_eq!(kv_bytes_per_token_for_elems(576, true, &mla_f32), 576 * 4);
}

#[test]
fn lowrank_lora_mutex_and_persist_cache_key_folding() -> Result<()> {
    use crate::serve::{AdapterSetKey, LoraSpec, ServeConfig};
    use crate::wsp::{
        DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
        LowRankEditTarget, LowRankEditV1, WSP_ALLOW_ROUTED_LOWRANK_ERR, WSP_LOWRANK_LORA_MUTEX_ERR,
        WspScaleArgs, format_lowrank_cache_tag, save_lowrank_edit_v1_atomic,
    };
    use std::collections::BTreeMap;

    let tmp = crate::tmp_path::TmpPath::dir("loader-lowrank-mutex", "case");
    let patch = tmp.join("edit.safetensors");
    let mut map = BTreeMap::new();
    map.insert("layer0.self_attn.o_proj".into(), DiscoverRegion::Loop);
    let edit = LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: "a".repeat(64),
            rank: 2,
            targets: map,
            model_arch: "glm_loop".into(),
            exec_mode: "exact".into(),
            harmful_sha256: "b".repeat(64),
            benign_sha256: "c".repeat(64),
            tokenizer_sha256: "d".repeat(64),
        },
        targets: vec![LowRankEditTarget {
            name: "layer0.self_attn.o_proj".into(),
            layer: 0,
            module: EditModule::AttnOut,
            region: DiscoverRegion::Loop,
            out_features: 4,
            in_features: 4,
            rank: 2,
            p_f32: vec![0.25; 8],
            q_f32: vec![-0.5; 8],
        }],
    };
    save_lowrank_edit_v1_atomic(&patch, &edit, &[])?;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
    let err_lora = crate::serve::wsp_mount::precheck_serve_wsp_patch(
        &fixture,
        &patch,
        &WspScaleArgs::default(),
        false,
        true,
    )
    .unwrap_err();
    assert!(
        matches!(&err_lora, Error::InvalidArgument(m) if m == WSP_LOWRANK_LORA_MUTEX_ERR),
        "{err_lora:?}"
    );
    let err_routed = crate::serve::wsp_mount::precheck_serve_wsp_patch(
        &fixture,
        &patch,
        &WspScaleArgs::default(),
        true,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(&err_routed, Error::InvalidArgument(m) if m == WSP_ALLOW_ROUTED_LOWRANK_ERR),
        "{err_routed:?}"
    );

    // `persist_for` and `AdapterSetKey` fold `;lowrank=<sha256>@<loop>,<coda>,<mtp>` with -0.0 -> +0.0.
    let sha_a = [0x11u8; 32];
    let sha_b = [0x22u8; 32];
    let bits_neg0 = WspScaleArgs { scale: Some(-0.0), ..Default::default() }
        .resolve()?
        .normalized_f32_bits()?;
    let bits_pos0 = WspScaleArgs { scale: Some(0.0), ..Default::default() }
        .resolve()?
        .normalized_f32_bits()?;
    assert_eq!(bits_neg0, bits_pos0);
    let bits_half = WspScaleArgs { scale: Some(0.5), ..Default::default() }
        .resolve()?
        .normalized_f32_bits()?;
    let tag_0 = format_lowrank_cache_tag(&sha_a, bits_pos0);
    let tag_half = format_lowrank_cache_tag(&sha_a, bits_half);
    let tag_b = format_lowrank_cache_tag(&sha_b, bits_half);

    let entry = ModelEntryConfig::from_serve("glm5", None, ServeConfig {
        lora: vec![LoraSpec { path: "/tmp/ignored".into(), scale: 1.0 }],
        ..Default::default()
    });
    let p0 = persist_for(&entry, None, None, Some(&tag_0));
    let ph = persist_for(&entry, None, None, Some(&tag_half));
    let pb = persist_for(&entry, None, None, Some(&tag_b));
    assert!(p0.model_id.ends_with(&tag_0), "{}", p0.model_id);
    assert_ne!(p0.model_id, ph.model_id);
    assert_ne!(ph.model_id, pb.model_id);
    assert_eq!(
        AdapterSetKey::from_lowrank(sha_a, bits_neg0),
        AdapterSetKey::from_lowrank(sha_a, bits_pos0)
    );
    assert_ne!(
        AdapterSetKey::from_lowrank(sha_a, bits_pos0),
        AdapterSetKey::from_lowrank(sha_a, bits_half)
    );
    Ok(())
}

#[test]
fn mtp_model_estimate_and_persist_identity() -> Result<()> {
    use crate::serve::ServeConfig;
    let dir = crate::tmp_path::TmpPath::dir("loader-mtp-est", "root");
    let trunk = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
    let sidecar = dir.join("mtp_sidecar.gguf");
    std::fs::write(&sidecar, vec![0u8; 4096]).map_err(|e| Error::Io(e.to_string()))?;

    let base_cfg = ModelEntryConfig::from_serve("nc", Some(trunk.clone()), ServeConfig {
        slots: 2,
        ctx_size: 128,
        no_tune_profile: true,
        ..Default::default()
    });
    let mut mtp_cfg = base_cfg.clone();
    mtp_cfg.serve.mtp_model = Some(sidecar.clone());

    let (base_bytes, _) = estimate_model_bytes(&base_cfg, None)?;
    let (mtp_bytes, _) = estimate_model_bytes(&mtp_cfg, None)?;
    let expected_delta = estimate_path_weight_bytes(&sidecar)?
        + crate::nemochonk::mtp_sidecar::NEMO_MTP_KV_BYTES_PER_TOKEN * 128 * 2;
    assert_eq!(mtp_bytes - base_bytes, expected_delta);

    let p_base = persist_for(&base_cfg, None, None, None);
    let p_mtp = persist_for(&mtp_cfg, None, None, None);
    let expected_suffix = format!("+mtp:{}", super::super::slot_store::file_identity(&sidecar));
    assert_eq!(p_mtp.model_id, format!("{}{expected_suffix}", p_base.model_id));
    Ok(())
}

#[test]
fn persist_for_includes_loop_passes_without_duplication() {
    use crate::serve::ServeConfig;
    let trunk = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
    let base_cfg = ModelEntryConfig::from_serve("nb", Some(trunk.clone()), ServeConfig::default());
    let loop_cfg = ModelEntryConfig::from_serve(
        "nb",
        Some(trunk),
        ServeConfig { loop_passes: Some(2), ..ServeConfig::default() },
    );
    let p_base = persist_for(&base_cfg, None, None, None);
    let p_loop = persist_for(&loop_cfg, None, None, None);
    assert_eq!(p_loop.model_id, format!("{};loop_passes=2", p_base.model_id));
    let mut pretagged = loop_cfg.clone();
    pretagged.serve.persist.model_id = p_loop.model_id.clone();
    assert_eq!(persist_for(&pretagged, None, None, None).model_id, p_loop.model_id);
}
