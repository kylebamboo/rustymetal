//! Router admission boundaries for pre-open GGUF placement and owned fallback.

use super::*;
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::kvcache::KvQuant;
#[cfg(target_os = "macos")]
use crate::serve::ModelState;
use crate::serve::{Router, RouterConfig, ServeConfig};
use crate::tmp_path::TmpPath;
#[cfg(target_os = "macos")]
use crate::ExecMode;
use crate::Device;

fn write_decoder(path: &Path, mtp: bool, moe: bool) -> Result<()> {
    let d = 64;
    let vocab = 4096;
    let arch = if moe { "qwen3moe" } else { "qwen3" };
    let key = |field| format!("{arch}.{field}");
    let mut tags = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::U32(d as u32)),
        (key("block_count"), Value::U32(if mtp { 2 } else { 1 })),
        (key("attention.head_count"), Value::U32(1)),
        (key("attention.head_count_kv"), Value::U32(1)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..vocab).map(|i| format!("t{i}")).collect()))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut dims = vec![
        ("token_embd.weight", vec![d, vocab]),
        ("output.weight", vec![d, vocab]),
        ("output_norm.weight", vec![d]),
        ("blk.0.attn_norm.weight", vec![d]),
        ("blk.0.ffn_norm.weight", vec![d]),
        ("blk.0.attn_q_norm.weight", vec![d]),
        ("blk.0.attn_k_norm.weight", vec![d]),
    ];
    for name in ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight"] {
        dims.push((name, vec![d, d]));
    }
    if moe {
        tags.extend([
            (key("expert_count"), Value::U32(4)),
            (key("expert_used_count"), Value::U32(2)),
            (key("expert_feed_forward_length"), Value::U32(d as u32)),
        ]);
        dims.push(("blk.0.ffn_gate_inp.weight", vec![d, 4]));
        for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"] {
            dims.push((name, vec![d, d, 4]));
        }
    } else {
        for name in ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"] {
            dims.push((name, vec![d, d]));
        }
    }
    if mtp {
        tags.push((key("nextn_predict_layers"), Value::U32(1)));
        dims.push(("blk.1.nextn.eh_proj.weight", vec![d, 8192]));
    }
    let specs = dims.iter().map(|(name, dims)| TensorSpec { name: (*name).into(), dims: dims.clone(), ty: GgmlType::BF16 }).collect();
    let mut writer = GgufWriter::new(Vec::new(), &tags, specs)?;
    for (_, dims) in dims {
        writer.write_tensor(&vec![0_u8; dims.into_iter().product::<usize>() * 2])?;
    }
    std::fs::write(path, writer.finish()?).map_err(|e| Error::Io(e.to_string()))
}

#[cfg(target_os = "macos")]
fn gguf_entry(path: &Path) -> ModelEntryConfig {
    let mut entry = ModelEntryConfig::from_serve("host", Some(path.to_owned()), ServeConfig {
        ctx_size: 2048, slots: 1, no_tune_profile: true, mtp_draft_k: Some(0), ..Default::default()
    });
    entry.exec_mode = ExecMode::Exact;
    entry.offload.offload_embed = true;
    entry
}

#[cfg(target_os = "macos")]
#[test]
fn router_auto_kv_uses_fenced_weights_and_loads_admitted_quant() -> Result<()> {
    let td = TmpPath::dir("router-auto-fenced-kv", "model");
    let path = td.join("model.gguf");
    write_decoder(&path, true, false)?;
    let mut entry = gguf_entry(&path);
    entry.serve.kv_config.quant = Some(KvQuant::Auto);
    let inv = crate::preflight::autotune::ModelByteInventory::from_path(&path)?;
    let dense = inv.auto_kv_candidates(entry.serve.ctx_size, entry.serve.prefill_chunk)[0];
    let cap = inv.effective_resident_bytes(true, true) + dense * 2;
    assert!(inv.resident_weight_bytes > cap);
    let plan = estimate_model_bytes_for_budget(&entry, None, Some(cap))?;
    assert!(plan.fits(cap));
    let quant = plan.auto_kv.ok_or_else(|| Error::Internal("missing Auto KV decision".into()))?;
    let reservation = plan.total_bytes;
    let router = Router::new(RouterConfig::default(), vec![entry.clone()]);
    let bundle = load_admitted_model_bundle(&entry, plan, &router)?;
    assert_eq!(bundle.kv_config.quant, quant.quant);
    assert_eq!(bundle.memory_bytes, reservation);
    assert!(bundle.model.embed.is_host_offloaded());
    assert!(bundle.model.mtp_head().is_none());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn router_auto_moe_retries_sealed_kv_after_dense_double_buffer_refusal() -> Result<()> {
    use crate::gguf::{GgufHeaderPlan, GgufLoadOptions};
    use crate::moe_store::gguf_load::{MoePlanningError, planning_facts};
    use crate::offload::{OffloadMode, OffloadPlanError, OffloadRung};
    use crate::preflight::autotune::ModelByteInventory;

    let td = TmpPath::dir("router-moe-auto-kv", "model");
    let path = td.join("model.gguf");
    write_decoder(&path, true, true)?;
    let mut entry = gguf_entry(&path);
    assert_eq!(entry.device, Device::Gpu);
    assert_eq!(entry.offload.mode, OffloadMode::Auto);
    entry.offload.offload_embed = false;
    entry.serve.ctx_size = 16_384;
    entry.serve.kv_config.quant = Some(KvQuant::Auto);
    entry.serve.explicit_tune_overrides.insert(crate::serve::config::ExplicitServeOverrides::KV_QUANT);
    let header = GgufHeaderPlan::read(&path, &entry.offload)?;
    assert!(header.has_bundled_mtp());
    let inv = ModelByteInventory::from_gguf_plan(&header)?;
    let (ctx, chunk) = (entry.serve.ctx_size, entry.serve.prefill_chunk);
    let dense = inv.auto_kv_candidates(ctx, chunk)[0];
    let sealed = inv.sealed_kv_residency_bytes(ctx, chunk, 8);
    let weights = inv.effective_resident_bytes(false, true);
    let cap = weights + sealed;
    assert!(cap < weights + dense);
    let disabled = GgufLoadOptions { skip_mtp: true, ..Default::default() };
    assert!(matches!(header.placement_with_mtp_for_facts(
        Device::Gpu, disabled, &entry.offload, Some(dense), None, Some(cap), false, &planning_facts(Device::Gpu),
    ), Err(MoePlanningError::AutoPlan(OffloadPlanError::BudgetTooSmallForDoubleBuffer { required, budget }))
        if required > cap && budget == cap));

    let plan = estimate_model_bytes_for_router_budget(&entry, None, Some(cap), 0, Some(cap))?;
    assert_eq!(plan.total_bytes, cap);
    let reserve = plan.load_reserve.ok_or_else(|| Error::Internal("missing GGUF reserve".into()))?;
    assert_eq!((reserve.planned_weight_bytes, reserve.kv_bytes), (weights, sealed));
    assert!(plan.auto_kv.is_some_and(|kv| kv.quant == Some(KvQuant::SealedTq4) && kv.bytes == sealed));
    assert!(plan.gguf.as_ref().and_then(|g| g.placement.moe.as_ref())
        .is_some_and(|moe| moe.total_moe_layers == 1 && moe.rung == OffloadRung::AllResident));
    let router = Router::new(RouterConfig::default(), vec![entry.clone()]);
    let bundle = load_admitted_model_bundle(&entry, plan, &router)?;
    assert_eq!(bundle.kv_config.quant, Some(KvQuant::SealedTq4));
    assert_eq!(bundle.memory_bytes, cap);
    assert!(bundle.model.mtp_head().is_none());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn router_owned_mmap_fallback_at_cap_and_reservation_rollback() -> Result<()> {
    let td = TmpPath::dir("router-owned-fallback", "model");
    let path = td.join("model.gguf");
    write_decoder(&path, false, false)?;
    let mut entry = gguf_entry(&path);
    entry.serve.embeddings_only = true;
    entry.preload = false;
    assert!(crate::filemap::map_weight_files());
    let plan = estimate_model_bytes_for_budget(&entry, None, Some(4 << 20))?;
    assert_eq!(plan.load_reserve.map(|r| r.planned_embed_host_bytes), Some(0));
    let host_bytes = 4096 * 64 * 2;
    let fit = plan.total_bytes + host_bytes;
    crate::filemap::FORCE_PREPARED_MMAP_FALLBACK.set(true);
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) { crate::filemap::FORCE_PREPARED_MMAP_FALLBACK.set(false); }
    }
    let _restore = Restore;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let (ready, rx) = std::sync::mpsc::channel();
    let cfg = RouterConfig { memory_budget_bytes: Some(fit), ..Default::default() };
    let accepted = entry.clone();
    let server = std::thread::spawn(move || {
        crate::serve::serve_router_with_listener(listener, cfg, vec![accepted], Some(ready))
    });
    let handle = rx.recv_timeout(std::time::Duration::from_secs(10)).map_err(|e| Error::Internal(e.to_string()))?;
    let loaded = handle.router().load_model("host");
    assert_eq!(handle.router().memory_used_bytes(), fit);
    handle.shutdown();
    server.join().map_err(|_| Error::Internal("router test thread panicked".into()))??.1?;
    assert_eq!(loaded, Ok(fit));

    let router = Router::new(RouterConfig { memory_budget_bytes: Some(fit - 1), ..Default::default() }, vec![entry.clone()]);
    let (status, kind, message) = router.load_model("host").err().ok_or_else(|| Error::Internal("owned fallback exceeded the cap without refusal".into()))?;
    assert_eq!((status, kind), (507, "insufficient_memory"));
    assert!(message.contains("with owned host embedding"), "{message}");
    assert_eq!(router.memory_used_bytes(), 0);
    assert!(router.get_handle("host").is_some_and(|h| matches!(h.state(), ModelState::Unhealthy { .. })));

    entry.preload = true;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let cfg = RouterConfig { memory_budget_bytes: Some(fit - 1), ..Default::default() };
    assert!(matches!(crate::serve::serve_router_with_listener(listener, cfg, vec![entry], None),
        Err(Error::InvalidArgument(message)) if message.contains("with owned host embedding")));
    Ok(())
}

#[test]
fn in_memory_lora_identity_and_wsp_session_refuse_host_embeddings() -> Result<()> {
    let td = TmpPath::dir("host-embedding-mutation-guards", "model");
    let path = td.join("model.gguf");
    write_decoder(&path, false, false)?;
    let offload = crate::offload::OffloadOptions { offload_embed: true, ..Default::default() };
    let load = crate::gguf::GgufLoadOptions::default();
    let model = crate::gguf::Gguf::open_with_options(&path, Device::Cpu, load, &offload, None, None)?
        .load_model_with_offload(load, &offload)?;
    assert!(matches!(crate::lora::checkpoint::in_memory_model_sha256(&model),
        Err(Error::Unsupported(message)) if message == "LoRA base-model identity does not support host-offloaded token embeddings"));
    assert!(matches!(crate::wsp::WeightEditSession::new(&model),
        Err(Error::Unsupported(message)) if message == "WSP weight editing is not supported with host-offloaded token embeddings"));
    Ok(())
}

#[test]
fn router_calibration_veto_does_not_attach_an_unadmitted_kv_mode() -> Result<()> {
    let mut cfg = ServeConfig { slots: 4, prefill_chunk: 512, ..Default::default() };
    cfg.explicit_tune_overrides.insert(crate::serve::config::ExplicitServeOverrides::KV_QUANT);
    assert!(matches!(cfg.bind_admitted_auto_kv(Some(KvQuant::SealedTq4), 1, 256),
        Err(Error::Unsupported(message))
            if message == "serve: calibration rejected the admitted sealed KV mode; reload to admit dense KV"));
    cfg.bind_admitted_auto_kv(None, 1, 256)?;
    assert_eq!((cfg.kv_config.quant, cfg.slots, cfg.prefill_chunk), (None, 1, 256));
    Ok(())
}

#[test]
fn router_safetensors_mem_budget_refuses_from_header() -> Result<()> {
    let td = TmpPath::dir("router-safetensors-cap", "model");
    let path = td.join("model.safetensors");
    let header = br#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[2048,1024],"data_offsets":[0,4194304]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    std::fs::write(&path, bytes).map_err(|e| Error::Io(e.to_string()))?;
    let models = crate::serve::config::parse_router_config_json(&format!(
        r#"{{"defaults":{{"mem_budget":"2M"}},"models":[
            {{"alias":"inherited","path":"{}","embeddings":true}},
            {{"alias":"override","path":"{}","mem_budget":"3M","embeddings":true}}
        ]}}"#, td.display(), td.display(),
    ))?.models;
    let mappings = crate::weight_file_mappings_created();
    for (i, entry) in models.iter().enumerate() {
        let cap = (2 + i as u64) << 20;
        let plan = estimate_model_bytes_for_router_budget(entry, None, Some(12 << 20), 0, Some(8 << 20))?;
        assert_eq!((plan.total_bytes, plan.effective_limit(u64::MAX)), (4 << 20, cap));
        assert!(!plan.fits(u64::MAX));
        let router = Router::new(RouterConfig { memory_budget_bytes: Some(12 << 20), ..Default::default() }, vec![entry.clone()]);
        assert!(matches!(router.load_model(&entry.alias), Err((507, "insufficient_memory", _))));
        assert_eq!(router.memory_used_bytes(), 0);
        let near = estimate_model_bytes_for_router_budget(entry, None, Some(5 << 20), 4 << 20, Some(9 << 20))?;
        assert_eq!(near.effective_limit(u64::MAX), 1 << 20);
    }
    assert_eq!(crate::weight_file_mappings_created(), mappings);
    Ok(())
}

#[test]
fn standalone_gguf_reserve_accounts_for_window_swa_quant_and_embeddings() -> Result<()> {
    use crate::preflight::autotune::{KvChoice, ModelByteInventory};
    let td = TmpPath::dir("contiguous-gguf-reserve", "model");
    let path = td.join("model.gguf");
    write_decoder(&path, false, false)?;
    let header = crate::gguf::GgufHeaderPlan::read(&path, &Default::default())?;
    let inventory = ModelByteInventory::from_gguf_plan(&header)?;
    let mut cfg = ServeConfig { ctx_size: 4096, prefill_chunk: 64, slots: 2, ..Default::default() };
    let reserve = crate::serve::admission::gguf_contiguous_kv_reserve;
    assert_eq!(reserve(&header, &inventory, &cfg), Some(inventory.kv_residency_bytes(4096, 2, KvChoice::F16, 64)));
    cfg.kv_config.quant = Some(KvQuant::Q8);
    cfg.kv_config.window = Some(256);
    cfg.kv_config.sinks = 16;
    let (k, v) = cfg.kv_config.kv_row_bytes(64, crate::Dtype::BF16);
    assert_eq!(reserve(&header, &inventory, &cfg), Some((k + v) as u64 * 272 * 2));
    cfg.kv_config = KvCacheConfig::default();
    let mut swa = inventory.clone();
    swa.arch_caps.swa_window = Some(128);
    swa.arch_caps.swa_storage_is_ring = true;
    swa.global_f16_kv_bpt = 0;
    swa.swa_f16_kv_bpt = swa.f16_kv_bytes_per_token;
    assert_eq!(reserve(&header, &swa, &cfg), Some(swa.f16_kv_bytes_per_token * 1152 * 2));

    let nemo = ModelByteInventory { model_arch: "nemochonk".into(), ..inventory };
    assert_eq!(reserve(&header, &nemo, &cfg), None);
    cfg.embeddings_only = true;
    assert_eq!(reserve(&header, &nemo, &cfg), Some(0));
    Ok(())
}

#[path = "../../../tests/serve/qwen4_mtp_fixture.rs"]
mod qwen4_mtp_fixture;

#[test]
fn forced_ssd_fences_default_mtp_before_pinned_layer_budget() -> Result<()> {
    use crate::gguf::{GgufHeaderPlan, GgufLoadOptions};
    use crate::offload::{OffloadMode, OffloadOptions, OffloadRung};
    let td = TmpPath::dir("forced-ssd-mtp-cap", "model");
    let path = td.join("qwen4.gguf");
    qwen4_mtp_fixture::write_qwen4_mtp_gguf(&path)?;
    let offload = OffloadOptions { mode: OffloadMode::Moe, pin_moe_layers: vec![0], ..Default::default() };
    let header = GgufHeaderPlan::read(&path, &offload)?;
    let disabled = GgufLoadOptions { skip_mtp: true, ..Default::default() };
    let fits = |cap| header.placement(Device::Gpu, disabled, &offload, Some(0), Some(cap));
    let mut lo = 0;
    let mut hi = 256 << 20;
    fits(hi)?;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if fits(mid).is_ok() { hi = mid } else { lo = mid + 1 }
    }
    let zero = fits(lo)?;
    let default = header.placement_with_mtp(Device::Gpu, Default::default(), &offload, Some(0), Some(lo), true)?;
    assert!(default.load.skip_mtp);
    assert_eq!(default.metal_weight_bytes, zero.metal_weight_bytes);
    assert!(default.moe.as_ref().is_some_and(|p| p.rung == OffloadRung::HybridMoePool
        && p.partition.as_ref().is_some_and(|p| p.resident_layers.contains(&0))));
    assert!(matches!(header.placement(Device::Gpu, Default::default(), &offload, Some(0), Some(lo)),
        Err(Error::Unsupported(message)) if message.starts_with("offload: insufficient memory budget for HybridMoePool")));
    Ok(())
}

fn write_sparse_gguf(path: &Path, metadata: &[(String, Value)], specs: &[TensorSpec]) -> Result<()> {
    let (header, layout) = crate::gguf_write::header_bytes(metadata, specs)?;
    let len = layout.last().map_or(header.len(), |(offset, bytes)| header.len() + offset + bytes);
    let io = |e: std::io::Error| Error::Io(e.to_string());
    std::fs::write(path, header).map_err(io)?;
    std::fs::OpenOptions::new().write(true).open(path).and_then(|f| f.set_len(len as u64)).map_err(io)
}

fn write_nemochonk_moe_header(path: &Path) -> Result<()> {
    let mut metadata = vec![("general.architecture".into(), Value::String("nemochonk".into()))];
    for (field, value) in [
        ("block_count", 5), ("nextn_predict_layers", 1), ("context_length", 128),
        ("embedding_length", 64), ("attention.head_count", 2), ("attention.head_count_kv", 1),
        ("attention.indexer.head_count", 2), ("attention.indexer.key_length", 32), ("attention.indexer.top_k", 8),
        ("expert_feed_forward_length", 32), ("moe_latent_size", 32),
        ("expert_count", 64), ("expert_used_count", 2),
    ] {
        metadata.push((format!("nemochonk.{field}"), Value::U32(value)));
    }
    let tensor = |name: &str, dims, ty| TensorSpec { name: name.into(), dims, ty };
    let mut specs = vec![
        tensor("token_embd.weight", vec![64, 32], GgmlType::BF16),
        tensor("output.weight", vec![64, 32], GgmlType::BF16),
        tensor("blk.4.nextn.eh_proj.weight", vec![128, 64], GgmlType::BF16),
    ];
    for i in 0..4 {
        for component in ["up", "down"] {
            specs.push(tensor(&format!("blk.{i}.ffn_{component}_exps.weight"), vec![32, 32, 64], GgmlType::Q8_0));
        }
    }
    write_sparse_gguf(path, &metadata, &specs)
}

#[test]
fn auto_rung3_retries_mtp_off_between_double_buffer_minimums() -> Result<()> {
    use crate::gguf::{GgufHeaderPlan, GgufLoadOptions};
    use crate::moe_store::gguf_load::{MoePlanningError, planning_facts};
    use crate::offload::{OffloadOptions, OffloadPlanError, OffloadRung};

    let td = TmpPath::dir("auto-rung3-mtp", "model");
    let path = td.join("model.gguf");
    write_nemochonk_moe_header(&path)?;
    let options = OffloadOptions::default();
    let header = GgufHeaderPlan::read(&path, &options)?;
    assert!(header.has_bundled_mtp());
    let facts = planning_facts(Device::Cpu);
    let on = GgufLoadOptions::default();
    let off = GgufLoadOptions { skip_mtp: true, ..on };
    let minimum = |load| match header.placement_with_mtp_for_facts(
        Device::Gpu, load, &options, None, None, Some(0), false, &facts,
    ) {
        Err(MoePlanningError::AutoPlan(OffloadPlanError::BudgetTooSmallForDoubleBuffer { required, budget: 0 })) => Ok(required),
        Err(error) => Err(Error::from(error)),
        Ok(_) => Err(Error::Internal("zero cap unexpectedly admitted a MoE plan".into())),
    };
    let off_min = minimum(off)?;
    let on_min = minimum(on)?;
    let cap = off_min + 1;
    assert!(off_min < cap && cap < on_min);
    let default = header.placement_with_mtp(Device::Gpu, on, &options, None, Some(cap), true)?;
    let disabled = header.placement(Device::Gpu, off, &options, None, Some(cap))?;
    assert!(default.load.skip_mtp);
    assert_eq!(default.metal_weight_bytes, disabled.metal_weight_bytes);
    assert!(default.moe.as_ref().is_some_and(|moe| moe.rung == OffloadRung::SequentialLayerDoubleBuffer));
    assert_eq!(default.moe.as_ref().and_then(|moe| moe.partition.as_ref()),
        disabled.moe.as_ref().and_then(|moe| moe.partition.as_ref()));
    let expected = format!("offload: insufficient memory budget for SequentialLayerDoubleBuffer (required={on_min}, budget={cap})");
    assert!(matches!(header.placement_with_mtp(Device::Gpu, on, &options, None, Some(cap), false),
        Err(Error::Unsupported(message)) if message == expected));
    assert!(matches!(header.placement_with_mtp(Device::Gpu, on, &options, Some(u64::MAX), Some(cap), true),
        Err(Error::InvalidArgument(message)) if message.starts_with("offload: invalid layer geometry (max_layer_bytes=")));
    Ok(())
}

#[test]
fn router_nemochonk_mtp_fence_reserves_same_bytes_as_explicit_zero() -> Result<()> {
    use crate::offload::{OffloadMode, OffloadRung};
    use crate::preflight::autotune::ModelByteInventory;
    use crate::serve::admission::NemoChonkAdmission;

    let td = TmpPath::dir("router-nemochonk-mtp-cap", "model");
    let path = td.join("model.gguf");
    write_nemochonk_moe_header(&path)?;
    let mut entry = ModelEntryConfig::from_serve("pinned", Some(path), ServeConfig {
        ctx_size: 4096, prefill_chunk: 64, slots: 2, no_tune_profile: true, ..Default::default()
    });
    entry.offload.mode = OffloadMode::Moe;
    entry.offload.pin_moe_layers = vec![0];
    entry.serve.mtp_draft_k = Some(0);
    let admit = |entry: &ModelEntryConfig, cap| estimate_model_bytes_for_router_budget(entry, None, Some(cap), 0, Some(cap));
    let roomy = 64 << 20;
    let cap = admit(&entry, roomy)?.total_bytes;
    let zero = admit(&entry, cap)?;
    assert!(zero.fits(cap));
    let reserve = zero.load_reserve.ok_or_else(|| Error::Internal("missing NemoChonk reserve".into()))?;
    let gguf = zero.gguf.ok_or_else(|| Error::Internal("missing NemoChonk placement".into()))?;
    let inv = ModelByteInventory::from_gguf_plan(&gguf.header)?;
    let runtime = |load| {
        NemoChonkAdmission::from_plan(&gguf.header, &inv, entry.device, &entry.serve, load)?
            .map(|plan| plan.runtime_bytes(entry.serve.slots))
            .ok_or_else(|| Error::Internal("missing NemoChonk runtime reserve".into()))
    };
    let on_bytes = runtime(Default::default())?;
    assert_eq!(reserve.kv_bytes, runtime(gguf.placement.load)?);
    assert!(cap < reserve.planned_weight_bytes + on_bytes);
    let planned_moe = gguf.placement.moe.as_ref().ok_or_else(|| Error::Internal("missing NemoChonk MoE plan".into()))?;
    assert_eq!(planned_moe.rung, OffloadRung::HybridMoePool);
    assert!(planned_moe.partition.as_ref().is_some_and(|p|
        p.resident_layers.iter().copied().eq([0]) && p.offloaded_layers == [1, 2, 3]));

    entry.serve.mtp_draft_k = None;
    let default = admit(&entry, cap)?;
    let placement = default.gguf.ok_or_else(|| Error::Internal("missing default MTP placement".into()))?.placement;
    assert!(placement.load.skip_mtp);
    assert_eq!(placement.kv_reserve_bytes, Some(reserve.kv_bytes));
    assert_eq!(default.load_reserve, Some(reserve));
    assert_eq!(default.total_bytes, zero.total_bytes);
    assert_eq!(placement.moe.as_ref().and_then(|p| p.partition.as_ref()), planned_moe.partition.as_ref());

    entry.serve.mtp_draft_k = Some(1);
    assert!(!admit(&entry, cap).is_ok_and(|plan| plan.fits(cap)));
    let positive = admit(&entry, roomy)?;
    assert!(positive.gguf.is_some_and(|g| !g.placement.load.skip_mtp));
    assert!(positive.load_reserve.is_some_and(|r| r.kv_bytes == on_bytes));
    Ok(())
}

#[test]
fn gguf_oversized_inline_and_external_ple_share_ssd_placement() -> Result<()> {
    use crate::gguf::{GgufHeaderPlan, GgufLoadOptions};
    use crate::offload::{OffloadOptions, OffloadRung};
    let td = TmpPath::dir("ssd-ple-inline-and-external", "model");
    let source = td.join("template.gguf");
    qwen4_mtp_fixture::write_qwen4_mtp_gguf(&source)?;
    let mut source = crate::gguf::parse_header_from_file(&source)?;
    for (name, value) in &mut source.metadata {
        match name.as_str() {
            "qwen4exp.expert_count" => *value = Value::U32(2048),
            "qwen4exp.expert_feed_forward_length" => *value = Value::U32(256),
            _ => {}
        }
    }
    let mut specs = Vec::new();
    for tensor in source.tensors {
        if tensor.name == "per_layer_token_embd.weight" {
            continue;
        }
        let mut dims = tensor.dims;
        if tensor.name.contains("_exps.weight") {
            dims[2] = 2048;
            if tensor.name.contains("down_exps") { dims[0] = 256 } else { dims[1] = 256 }
        }
        specs.push(TensorSpec { name: tensor.name, ty: tensor.ty, dims });
    }
    let ple = TensorSpec {
        name: "per_layer_token_embd.weight".into(), ty: GgmlType::BF16,
        dims: vec![32, (crate::ple_store::MAX_RESIDENT_PLE_BYTES as usize >> 6) + 1],
    };
    let backbone = td.join("backbone.gguf");
    let external = td.join("external.gguf");
    let inline = td.join("inline.gguf");
    write_sparse_gguf(&backbone, &source.metadata, &specs)?;
    write_sparse_gguf(&external, &[], std::slice::from_ref(&ple))?;
    specs.push(ple);
    write_sparse_gguf(&inline, &source.metadata, &specs)?;
    let external_opts = OffloadOptions { ple_shard: Some(external), ..Default::default() };
    let load = GgufLoadOptions { skip_mtp: true, ..Default::default() };
    let cap = 384 << 20;
    let plan = |path, opts| -> Result<_> {
        let header = GgufHeaderPlan::read(path, opts)?;
        assert!(header.ple_table_bytes() > crate::ple_store::MAX_RESIDENT_PLE_BYTES);
        let placement = header.placement(Device::Gpu, load, opts, Some(0), Some(cap))?;
        let moe = placement.moe.ok_or_else(|| Error::Internal("missing MoE placement".into()))?;
        assert!(moe.total_moe_bytes > cap);
        assert_eq!(moe.rung, OffloadRung::HybridMoePool);
        Ok((placement.metal_weight_bytes, moe))
    };
    let (external_bytes, external) = plan(&backbone, &external_opts)?;
    let (inline_bytes, inline) = plan(&inline, &OffloadOptions::default())?;
    assert_eq!(external_bytes, inline_bytes);
    assert_eq!(external.engram_cache_bytes, inline.engram_cache_bytes);
    let parts = |p: &crate::moe_store::gguf_load::PlannedMoeOffload| p.partition.as_ref().map(|p| {
        (p.resident_layers.clone(), p.total_pool_bytes, p.prefill_mode)
    });
    assert_eq!(parts(&external), parts(&inline));
    Ok(())
}
