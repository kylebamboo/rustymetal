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
    let loaded = load_model_bundle(&target_only, snapshot.clone(), None, false, Arc::new(|| {}), None, None, None, None)?;
    assert!(loaded.sched.watcher().is_none());
    assert_eq!(loaded.sched.slot_snapshots().len(), 2);
    assert_eq!(loaded.kv_config.quant, Some(KvQuant::Q8));
    assert_eq!(loaded.serve_config.t1_thresholds.t1_gemm_min_m, 12);
    assert_eq!(loaded.model.attn_impl, crate::AttnImpl::Flash);

    let watcher = DisconnectWatcher::new().ok_or_else(|| Error::Io("missing test disconnect watcher".into()))?;
    let watched = load_model_bundle(
        &target_only, snapshot.clone(), None, false, Arc::new(|| {}), Some(Arc::clone(&watcher)), None, None, None)?;
    assert!(watched.sched.watcher().is_some_and(|actual| Arc::ptr_eq(&watcher, &actual)));

    cfg.serve.kv_config = f16;
    let loaded = load_model_bundle(&cfg, snapshot, None, false, Arc::new(|| {}), None, None, None, None)?;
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

/// Loader/router accounting regression when ONLY `ServeConfig.prefill_chunk` is set
/// (`kv_config.prefill_chunk == None`) for both `512` and `2048`: asserts exact byte and row
/// equality across pre-load `estimate_path_paged_kv_bytes`, loaded bundle `paged_raw_bytes` /
/// `memory_bytes`, and runtime `PagedPoolGeometry` ring rows.
#[test]
fn gemma4_paged_router_accounts_effective_prefill_chunk() -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use crate::kvcache::{PagedKvPool, PagedPoolGeometry, paged_swa_ring_rows};
    use crate::serve::ServeConfig;
    use crate::serve::paged::{estimate_path_paged_kv_bytes, paged_raw_bytes, paged_slot_geometry};

    let tmp = crate::tmp_path::TmpPath::dir("loader-g4-prefill-chunk", "case");
    let p_g4 = tmp.join("gemma4.gguf");
    let (d, im, h, hd_swa, hd_glo, win, vocab) = (32usize, 32, 2, 64, 128, 512, 32);
    let is_swa = vec![true, true, true, true, true, false];
    let hkv = vec![2u32, 2, 2, 2, 2, 1];
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(6)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::U32(im as u32)),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(win as u32)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut add = |name: String, dims: &[usize]| {
        blobs.push(vec![0u8; dims.iter().product::<usize>() * 4]);
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: dims.to_vec() });
    };
    add("token_embd.weight".into(), &[d, vocab]);
    add("output_norm.weight".into(), &[d]);
    for i in 0..6 {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (hd, hk) = (if is_swa[i] { hd_swa } else { hd_glo }, hkv[i] as usize);
        for (nm, dims) in [
            ("attn_norm.weight", &[d][..]), ("attn_q.weight", &[d, h * hd][..]),
            ("attn_k.weight", &[d, hk * hd][..]), ("attn_output.weight", &[h * hd, d][..]),
            ("attn_q_norm.weight", &[hd][..]), ("attn_k_norm.weight", &[hd][..]),
            ("post_attention_norm.weight", &[d][..]), ("ffn_norm.weight", &[d][..]),
            ("ffn_gate.weight", &[d, im][..]), ("ffn_up.weight", &[d, im][..]),
            ("ffn_down.weight", &[im, d][..]), ("post_ffw_norm.weight", &[d][..]),
        ] {
            add(p(nm), dims);
        }
        if is_swa[i] { add(p("attn_v.weight"), &[d, hk * hd]); }
    }
    let mut w = GgufWriter::new(std::fs::File::create(&p_g4).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs { w.write_tensor(b)?; }
    w.finish()?;

    let (slots, ctx) = (2usize, 1024usize);
    let (per_slot, block_size) = paged_slot_geometry(ctx, None);
    let nb = slots * per_slot;
    for (chunk, want_ring) in [(512usize, 1024usize), (2048usize, 2560usize)] {
        assert_eq!(paged_swa_ring_rows(win, Some(chunk)), want_ring);
        let mut entry = ModelEntryConfig::from_serve("g4", Some(p_g4.clone()), ServeConfig {
            paged_kv: true,
            slots,
            ctx_size: ctx,
            prefill_chunk: chunk,
            no_tune_profile: true,
            kv_config: KvCacheConfig::default(), // prefill_chunk == None!
            ..Default::default()
        });
        entry.device = crate::Device::Cpu;
        entry.exec_mode = crate::ExecMode::Exact;
        assert_eq!(entry.serve.kv_config.prefill_chunk, None);

        let (est_total, tune) = estimate_model_bytes(&entry, None)?;
        let est_weights = estimate_path_weight_bytes(&p_g4)?;
        let kv_norm = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
        let pre_kv = estimate_path_paged_kv_bytes(&p_g4, ctx, slots, &kv_norm, false)
            .ok_or_else(|| Error::Internal("missing Gemma4 paged estimate".into()))?;
        assert_eq!(est_total, est_weights.saturating_add(pre_kv), "estimate_model_bytes KV mismatch (chunk={chunk})");

        let bundle = load_model_bundle(&entry, tune, None, false, Arc::new(|| {}), None, None, None, None)?;
        assert_eq!(bundle.kv_config.prefill_chunk, Some(chunk));
        let loaded_kv = bundle.memory_bytes.saturating_sub(bundle.model.weight_bytes() as u64);
        let want_loaded_kv = (PagedKvPool::estimate_bucketed_bytes_for_model(&bundle.model, nb, block_size, &bundle.kv_config) as u64)
            .saturating_add(paged_raw_bytes(&bundle.model, &bundle.kv_config, slots, None) as u64);
        assert_eq!(loaded_kv, want_loaded_kv, "loaded bundle KV mismatch (chunk={chunk})");
        assert_eq!(loaded_kv, pre_kv, "pre-load estimate must equal loaded bundle reservation (chunk={chunk})");

        let geom = PagedPoolGeometry::from_model(&bundle.model, &bundle.kv_config)?;
        assert_eq!(geom.swa_specs.len(), 5);
        assert!(geom.swa_specs.iter().all(|s| s.ring == want_ring), "runtime SWA ring rows mismatch (chunk={chunk})");

        // Programmatic `KvQuant::Auto` on an F32 Gemma 4 GGUF must normalize to dense BF16 before
        // choosing store dtype (matching loaded `precheck_loaded_paged_kv_model` instead of F32).
        let mut entry_auto = entry.clone();
        entry_auto.serve.kv_config.quant = Some(crate::kvcache::KvQuant::Auto);
        let (est_auto_total, tune_auto) = estimate_model_bytes(&entry_auto, None)?;
        assert_eq!(
            est_auto_total,
            est_weights.saturating_add(pre_kv),
            "programmatic KvQuant::Auto on F32 Gemma4 must reserve BF16 dense, not F32 (chunk={chunk})"
        );
        let bundle_auto = load_model_bundle(&entry_auto, tune_auto, None, false, Arc::new(|| {}), None, None, None, None)?;
        assert_eq!(bundle_auto.kv_config.quant, None, "loaded Gemma4 paged Auto must resolve to dense None");
        let loaded_auto_kv = bundle_auto.memory_bytes.saturating_sub(bundle_auto.model.weight_bytes() as u64);
        assert_eq!(loaded_auto_kv, pre_kv, "Auto pre-load estimate must equal loaded bundle KV bytes (chunk={chunk})");
    }

    #[cfg(target_os = "macos")]
    {
        use crate::json::Json;
        use crate::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

        let mut entry = ModelEntryConfig::from_serve("g4", Some(p_g4.clone()), ServeConfig {
            paged_kv: true,
            slots,
            ctx_size: ctx,
            prefill_chunk: 512,
            ..Default::default()
        });
        entry.device = crate::Device::Gpu;
        entry.exec_mode = crate::ExecMode::Fast;
        let inventory = ModelByteInventory::from_path(&p_g4)?;
        let key = Json::Object(current_tune_profile_key(&inventory, entry.serve.profile).json_fields()).to_json();
        let identity = key.trim_end_matches('}');
        let profile = tmp.join("tune_profile.json");
        std::fs::write(&profile, format!(
            r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{{}},"serve_knobs":{{"prefill_chunk":2048}}}}]}}"#,
        )).map_err(|e| Error::Io(e.to_string()))?;
        let (untuned, _) = estimate_model_bytes(&entry, None)?;
        let (reserved, tune) = estimate_model_bytes(&entry, Some(&profile))?;
        assert_eq!(tune.serve_knobs.and_then(|knobs| knobs.prefill_chunk), Some(2048));
        assert_eq!(reserved, untuned, "paged admission must ignore tuned prefill chunk");
    }
    Ok(())
}

/// Loader-level regression for malformed oversized Gemma 4 GGUFs (`block_count = 1e9`, truncated
/// `head_count_kv` array, scalar or omitted SWA pattern): paged admission fails closed with a
/// bounded `Error::Format` instead of falling through, and contiguous `gguf_kv_geometry` /
/// `estimate_model_bytes` stay bounded with zero `block_count`-sized allocation.
#[test]
fn gemma4_malformed_oversized_gguf_rejected_bounded() -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use crate::serve::ServeConfig;

    let tmp = crate::tmp_path::TmpPath::dir("loader-g4-malformed", "case");
    for (tag, include_pat) in [("scalar-pat", true), ("omitted-pat", false)] {
        let p = tmp.join(format!("g4_bad_{tag}.gguf"));
        let mut md = vec![
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U64(1_000_000_000)),
            ("gemma4.embedding_length".into(), Value::U32(64)),
            ("gemma4.attention.head_count".into(), Value::U32(4)),
            ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![2, 2]))),
            ("gemma4.attention.key_length".into(), Value::U32(512)),
            ("gemma4.attention.key_length_swa".into(), Value::U32(256)),
            ("gemma4.attention.sliding_window".into(), Value::U32(512)),
        ];
        if include_pat {
            md.push(("gemma4.attention.sliding_window_pattern".into(), Value::U32(6)));
        }
        let mut w = GgufWriter::new(
            std::fs::File::create(&p).map_err(|e| Error::Io(e.to_string()))?,
            &md,
            vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![64, 16] }],
        )?;
        w.write_tensor(&vec![0u8; 64 * 16 * 2])?;
        w.finish()?;

        let mut paged_entry = ModelEntryConfig::from_serve("g4-bad", Some(p.clone()), ServeConfig {
            paged_kv: true,
            slots: 2,
            ctx_size: 512,
            no_tune_profile: true,
            ..Default::default()
        });
        paged_entry.device = crate::Device::Cpu;
        paged_entry.exec_mode = crate::ExecMode::Exact;
        let err = estimate_model_bytes(&paged_entry, None)
            .expect_err("malformed Gemma4 paged GGUF must fail admission");
        assert!(matches!(err, Error::Format(_)), "{tag}: expected Error::Format, got {err:?}");

        assert!(gguf_kv_geometry(&p).is_none(), "{tag}: truncated head_count_kv must decline in O(1)");
        let mut contig_entry = paged_entry;
        contig_entry.serve.paged_kv = false;
        let (bytes, _) = estimate_model_bytes(&contig_entry, None)?;
        assert!(bytes > 0, "{tag}: contiguous fallback estimate must stay bounded without OOM");
    }
    Ok(())
}

#[path = "../../../tests/support/paged_nemotron_h.rs"]
mod paged_nemotron_h_fixture;

#[test]
fn nemotron_h_paged_reservation_matches_loaded_chunk_and_detached_state() -> Result<()> {
    use crate::alloc::bucket;
    use crate::kvcache::{PagedKvPool, PagedPoolGeometry};
    use crate::serve::paged::{estimate_path_paged_kv_bytes_checked, paged_raw_bytes, paged_slot_geometry};
    use crate::{Device, Dtype, ExecMode};

    let path = crate::tmp_path::TmpPath::new("loader-nh-prefill-chunk", "nemotron.gguf");
    paged_nemotron_h_fixture::write_paged_nemotron_fixture(&path, false, Dtype::F32)?;
    let slots = 2;
    let ctx = 512;
    let (per_slot, block_size) = paged_slot_geometry(ctx, None);
    let kv = KvCacheConfig { prefill_chunk: Some(1), ..Default::default() };
    let mut previous = 0;
    for chunk in [128, 512] {
        let mut entry = ModelEntryConfig::from_serve("nh", Some(path.to_path_buf()), crate::serve::ServeConfig {
            paged_kv: true,
            slots,
            ctx_size: ctx,
            prefill_chunk: chunk,
            no_tune_profile: true,
            kv_config: kv,
            ..Default::default()
        });
        entry.device = Device::Cpu;
        entry.exec_mode = ExecMode::Exact;
        let (reserved, tune) = estimate_model_bytes(&entry, None)?;
        let pre_load = estimate_path_paged_kv_bytes_checked(&path, ctx, slots, &kv, false, chunk, None)?
            .ok_or_else(|| Error::Internal("missing Nemotron-H paged estimate".into()))?;
        assert_eq!(reserved, estimate_path_weight_bytes(&path)? + pre_load);
        assert!(pre_load > previous);
        previous = pre_load;

        let bundle = load_model_bundle(&entry, tune, None, false, Arc::new(|| {}), None, None, None, None)?;
        assert_eq!(bundle.kv_config.prefill_chunk, Some(chunk));
        let model = &bundle.model;
        let loaded_kv = bundle.memory_bytes - model.weight_bytes() as u64;
        let mut pool = PagedKvPool::for_model(model, slots * per_slot, block_size, &bundle.kv_config)?;
        assert_eq!(loaded_kv, (pool.bucketed_bytes() + paged_raw_bytes(model, &bundle.kv_config, slots, None)) as u64);
        assert_eq!(loaded_kv, pre_load);
        let conv_bytes = bucket(4 * 3 * 96);
        let scan_bytes = bucket(4 * 4 * 8 * 16);
        assert_eq!(PagedPoolGeometry::recurrent_slot_bytes(model), 2 * (conv_bytes + scan_bytes));

        if chunk == 128 {
            let mut seq = pool.new_seq();
            model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[10; 128]], &[false])?;
            // At this span, the packed scan output is larger than the detached state bucket.
            assert!(bucket(4 * (4 * 8 * 16 + 128 * 4 * 8)) > scan_bytes);
            for i in [0, 3] {
                let state = seq.linear_state(i).unwrap_or_else(|| panic!("missing recurrent state at block {i}"));
                let backing = |a: &crate::Array| a.storage().unwrap_or_else(|| panic!("state not evaluated")).buffer().len();
                assert_eq!(backing(&state.conv), conv_bytes);
                assert_eq!(backing(&state.s), scan_bytes);
            }
        }
    }
    // `--profile code` (`radix_cap = 32`) must align pre-load and loaded bundle accounting.
    let mut code_entry = ModelEntryConfig::from_serve("nh-code", Some(path.to_path_buf()), crate::serve::ServeConfig {
        paged_kv: true,
        ctx_size: ctx,
        slots,
        prefill_chunk: 64,
        no_tune_profile: true,
        profile: crate::serve::profile::ServeProfile::Code,
        kv_config: KvCacheConfig { prefill_chunk: Some(64), ..Default::default() },
        ..Default::default()
    });
    code_entry.device = Device::Cpu;
    code_entry.exec_mode = ExecMode::Exact;
    let (code_reserved, code_tune) = estimate_model_bytes(&code_entry, None)?;
    let code_pre = estimate_path_paged_kv_bytes_checked(&path, ctx, slots, &kv, false, 64, Some(32))?
        .ok_or_else(|| Error::Internal("missing Nemotron-H code profile estimate".into()))?;
    assert_eq!(code_reserved, estimate_path_weight_bytes(&path)? + code_pre);
    let code_bundle = load_model_bundle(&code_entry, code_tune, None, false, Arc::new(|| {}), None, None, None, None)?;
    assert_eq!(code_bundle.memory_bytes - code_bundle.model.weight_bytes() as u64, code_pre);
    assert!(estimate_path_paged_kv_bytes_checked(&path, usize::MAX, slots, &kv, false, ctx, None).is_err());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_disabled_mtp_open_admission_agree() -> Result<()> {
    use crate::gguf::{GgmlType, Gguf, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use crate::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

    let dir = crate::tmp_path::TmpPath::dir("router-mtp-fence", "split");
    let first = dir.join("decoder-00001-of-00002.gguf");
    let last = dir.join("decoder-00002-of-00002.gguf");
    let names = [
        ("token_embd.weight", vec![32, 32]),
        ("output.weight", vec![32, 32]),
    ];
    let tags = [
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.embedding_length".into(), Value::U32(32)),
        ("qwen3.feed_forward_length".into(), Value::U32(32)),
        ("qwen3.block_count".into(), Value::U32(2)),
        ("qwen3.nextn_predict_layers".into(), Value::U32(1)),
        ("qwen3.attention.head_count".into(), Value::U32(1)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("split.no".into(), Value::U32(0)),
        ("split.count".into(), Value::U32(2)),
        ("split.tensors.count".into(), Value::U32(3)),
    ];
    let io = |e: std::io::Error| Error::Io(e.to_string());
    let mut writer = GgufWriter::new(std::fs::File::create(&first).map_err(io)?, &tags, names.into_iter()
        .map(|(name, dims)| TensorSpec { name: name.into(), ty: GgmlType::F32, dims }).collect())?;
    writer.write_tensor(&[0; 4096])?;
    writer.write_tensor(&[0; 4096])?;
    writer.finish()?;
    let tags = [("split.no".into(), Value::U32(1)), ("split.count".into(), Value::U32(2))];
    let mut writer = GgufWriter::new(std::fs::File::create(&last).map_err(io)?, &tags, vec![
        TensorSpec { name: "blk.1.norm.weight".into(), ty: GgmlType::F32, dims: vec![32] },
    ])?;
    writer.write_tensor(&[0; 128])?;
    writer.finish()?;
    let inv = ModelByteInventory::from_path(&first)?;
    let mut cfg = ModelEntryConfig::from_serve("mtp-fence", Some(first), crate::serve::ServeConfig {
        ctx_size: 64, slots: 1, ..Default::default()
    });
    let key = crate::json::Json::Object(current_tune_profile_key(&inv, cfg.serve.profile).json_fields()).to_json();
    let identity = key.trim_end_matches('}');
    let profile = dir.join("tune_profile.json");
    for (cached, explicit, skip) in [(0, None, true), (2, None, false), (2, Some(0), true), (0, Some(2), false)] {
        cfg.serve.mtp_draft_k = explicit;
        std::fs::write(&profile, format!(
            r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{{"t1_gemm_min_m":12}},"serve_knobs":{{"spec_k":{cached}}}}}]}}"#,
        )).map_err(io)?;
        let n = crate::weight_file_mappings_created();
        let admission = estimate_model_bytes_for_budget(&cfg, Some(&profile), Some(64 << 20))?;
        assert_eq!(crate::weight_file_mappings_created(), n);
        let prepared = admission.gguf.ok_or_else(|| Error::Internal("missing GGUF admission plan".into()))?;
        let bytes = inv.effective_resident_bytes(false, skip);
        assert_eq!(prepared.placement.metal_weight_bytes, bytes);
        assert_eq!(prepared.placement.load.skip_mtp, skip);
        let g = Gguf::open_planned(&prepared.header, cfg.device, &prepared.placement)?;
        match g.raw_bytes("blk.1.norm.weight") {
            Err(Error::Unsupported(s)) if skip => assert!(s.starts_with("cannot read skipped byte range [")),
            Ok(bytes) if !skip => assert_eq!(bytes, [0; 128]),
            other => panic!("unexpected MTP read: {other:?}"),
        }
    }
    Ok(())
}
