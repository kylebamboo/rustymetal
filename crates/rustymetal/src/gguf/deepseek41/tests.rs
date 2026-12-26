use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
use crate::gguf_write::TensorSpec;
use crate::nn::{ArchId, KvCacheConfig, Linear};
use crate::{Array, Device, Dtype, Error, GgufFormat, Result};

#[path = "../../../tests/support/deepseek41.rs"]
mod fixture;
use fixture::{fixture, fixture_parts, write_fixture};

#[test]
fn deepseek41_gguf_exact_device_chunk_batch_and_cache_refusals() -> Result<()> {
    let path = fixture("deepseek41-exact", None, |_| {})?;
    let cpu = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let gpu = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    let ids = [1, 2, 3, 5, 4];
    let expected = cpu.forward(&ids, &mut cpu.new_cache(), false)?.to_bits()?;
    assert!(expected.iter().all(|&x| f32::from_bits(x).is_finite()));
    assert_eq!(
        gpu.forward(&ids, &mut gpu.new_cache(), false)?.to_bits()?,
        expected
    );
    assert_eq!(cpu.arch_id(), ArchId::DeepSeek41);
    assert_eq!(cpu.cache_layers(), 40);
    assert!(cpu.mtp_head().is_none());

    let mut cache = gpu.new_cache();
    let mut chunked = gpu.forward(&ids[..3], &mut cache, false)?.to_bits()?;
    chunked.extend(gpu.forward(&ids[3..], &mut cache, false)?.to_bits()?);
    assert_eq!(chunked, expected);
    assert_eq!(
        gpu.forward(&ids, &mut gpu.new_cache(), true)?.to_bits()?,
        expected[4 * 8..]
    );
    let batched = gpu.hidden_states_batch(&[1, 2, 3, 3, 2, 1], 2)?.to_bits()?;
    let mut separate = gpu.hidden_states(&[1, 2, 3])?.to_bits()?;
    separate.extend(gpu.hidden_states(&[3, 2, 1])?.to_bits()?);
    assert_eq!(batched, separate);

    let mut left = gpu.new_cache();
    let mut right = gpu.new_cache();
    let mut expected_batched = gpu.forward(&[1], &mut gpu.new_cache(), true)?.to_bits()?;
    expected_batched.extend(gpu.forward(&[2], &mut gpu.new_cache(), true)?.to_bits()?);
    assert_eq!(
        gpu.forward_batch_decode(&[1, 2], &mut [&mut left, &mut right])?
            .to_bits()?,
        expected_batched
    );

    assert!(cache.has_recurrent_state() && cache.bytes() > 0);
    let prefix = cache.export_shared_prefix()?;
    assert!(prefix.has_recurrent_state());
    assert!(prefix.slice_stateless(3).is_none());
    assert!(
        matches!(crate::kvcache::PagedKvPool::check_eligible(&gpu, cache.config()),
        Err(Error::Unsupported(ref m)) if m == "paged_kv: model has recurrent state; paged KV is not supported")
    );
    assert!(cache.truncate_stateless(3).is_err());
    assert!(
        matches!(cache.shrink_to_fit(), Err(Error::Unsupported(ref m)) if m == "deepseek41: KV shrink unsupported")
    );
    assert!(
        matches!(gpu.new_cache_with(KvCacheConfig { window: Some(4), ..Default::default() }),
        Err(Error::Unsupported(ref m)) if m == "deepseek41: CSA2 refuses --kv-window or --kv-quant cache overrides")
    );
    assert!(matches!(gpu.forward(&[7], &mut cache, true),
        Err(Error::Unsupported(ref m)) if m == "deepseek41: image_token_id 7 encountered in text-only mode (multimodal input is not supported)"));
    assert_eq!(cache.len(), ids.len());
    Ok(())
}

#[test]
fn deepseek41_refuses_sparse_kv_at_load_and_cache_creation() -> Result<()> {
    let path = fixture("deepseek41-sparse-refusal", None, |_| {})?;
    let model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let cfg = KvCacheConfig {
        dyadic_sparse: Some(crate::kvcache::DyadicSparseConfig::new(8)),
        ..Default::default()
    };
    let want = Error::Unsupported("deepseek41: CSA2 refuses --kv-sparse-top-k".into());
    let resolved = crate::offload::cli::resolve_kv_at_load("test", &model, cfg, None, 256, 1, false);
    assert_eq!(resolved.err(), Some(want.clone()));
    assert_eq!(model.new_cache_with(cfg).err(), Some(want));
    Ok(())
}

#[test]
fn deepseek41_gguf_surgery_shift_and_persist_guards() -> Result<()> {
    use crate::abliterate::{ExciseConfig, check_excise_supported};
    use crate::kvcache::{
        KvQuant,
        persist::{StateReader, StateWriter},
    };
    use crate::steer::{PositionTarget, ResidualSteer};
    let path = fixture("deepseek41-guards", None, |_| {})?;
    let mut model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let mut cache = model.new_cache();
    assert!(matches!(
        model.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
        Err(Error::Unsupported(ref m)) if m == "deepseek41: CSA2 refuses --kv-window or --kv-quant cache overrides"
    ));
    let msg = "deepseek41: KV persistence (write_state/read_state) unsupported (Slice 1)";
    let mut sink = Vec::new();
    assert!(
        matches!(cache.write_state(&mut StateWriter::new(&mut sink)), Err(Error::Unsupported(ref m)) if m == msg)
    );
    assert!(sink.is_empty());
    assert!(
        matches!(cache.read_state(&mut StateReader::new(&[][..]), Device::Cpu), Err(Error::Unsupported(ref m)) if m == msg)
    );
    assert!(matches!(cache.shift_context_for_test(&model, 0, 1),
        Err(Error::Unsupported(ref m)) if m == "context shift: deepseek41 cannot be shifted"));
    assert!(
        matches!(model.check_adapters_supported(), Err(Error::Unsupported(ref m))
        if m == "LoRA / IA3 adapters, merging and full fine-tuning are not yet supported on DeepSeek-V4.1 models")
    );
    assert!(
        matches!(crate::wsp::check_wsp_supported(&model), Err(Error::Unsupported(ref m))
        if m == "WSP weight editing is not supported on DeepSeek-V4.1 models")
    );
    assert!(
        matches!(model.hidden_states_at(&[1], &[0]), Err(Error::Unsupported(ref m))
        if m == "residual-stream tapping and steering are not supported on DeepSeek-V4.1 multi-stream hyper-connection models")
    );
    assert!(
        matches!(cache.forward_speculative(&model, &[1]), Err(Error::Unsupported(ref m))
        if m == "--draft-model needs an attention-only target: hybrid/recurrent models (Qwen3.5/Qwen4, Inkling-2, GLM-5, DeepSeek-V4.1) cannot rewind rejected drafts")
    );
    assert_eq!(
        check_excise_supported(&model, &ExciseConfig::dense_default(40)),
        Err(Error::Unsupported(
            "excise_model is not supported on DeepSeek-V4.1 models".into()
        ))
    );
    model.steer = Some(ResidualSteer::add_direction(
        0,
        PositionTarget::All,
        Array::from_slice(&[1.0f32, 0.0, 0.0, 0.0], &[4], Device::Cpu)?,
        1.0,
    )?);
    assert!(
        matches!(model.forward(&[1], &mut cache, true), Err(Error::Unsupported(ref m))
        if m == "residual-stream tapping and steering are not supported on DeepSeek-V4.1 multi-stream hyper-connection models")
    );
    model.steer = None;
    cache.poisoned = true;
    assert!(
        matches!(model.forward(&[1], &mut cache, true), Err(Error::Unsupported(ref m))
        if m == "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache")
    );
    assert_eq!(cache.len(), 0);
    Ok(())
}

#[test]
fn deepseek41_gguf_required_tensors_and_bad_engram_pad_are_refused() -> Result<()> {
    for name in [
        "blk.0.attn_sinks.weight",
        "blk.0.attn_output_a.weight",
        "blk.1.engram_gate.weight",
        "blk.0.hc_attn_scale.weight",
    ] {
        let path = fixture("deepseek41-required", Some(name), |_| {})?;
        let result = Gguf::open(&*path, Device::Cpu)?.load_model();
        assert!(matches!(result, Err(Error::Format(ref m)) if m.contains(name)));
    }
    let path = fixture("deepseek41-pad", None, |meta| {
        for (key, value) in meta {
            if key == "deepseek41.engram.pad_token_id" {
                *value = Value::U32(2);
            }
        }
    })?;
    let result = Gguf::open(&*path, Device::Cpu)?.load_model();
    assert!(
        matches!(result, Err(Error::Format(ref m)) if m == "GGUF metadata: deepseek41.engram.pad_token_id 2 out of range or maps to dead token")
    );
    Ok(())
}

#[test]
fn deepseek41_gguf_chunk_allocation_fault_restores_pending_and_engram_history() -> Result<()> {
    use crate::alloc::fault;
    let path = fixture("deepseek41-rollback", None, |_| {})?;
    let model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let cfg = KvCacheConfig {
        prefill_chunk: Some(1),
        ..Default::default()
    };
    let mut cache = model.new_cache_with(cfg)?;
    model.forward(&[1], &mut cache, true)?;
    let before = fault::count();
    let expected = model.forward(&[2], &mut cache, true)?.to_bits()?;
    let used = fault::count() - before;
    let mut cache = model.new_cache_with(cfg)?;
    model.forward(&[1], &mut cache, true)?;
    fault::fail_after(used + 10);
    let result = model.forward(&[2, 3], &mut cache, true);
    fault::clear();
    assert!(result.is_err());
    assert_eq!(cache.len(), 1);
    assert_eq!(model.forward(&[2], &mut cache, true)?.to_bits()?, expected);
    Ok(())
}

#[test]
fn deepseek41_gguf_pinned_metadata_refusals() -> Result<()> {
    for (key, value, expected) in [
        (
            "block_count",
            Value::U32(39),
            "unsupported: deepseek41: unsupported layer count 39 (expected 40)",
        ),
        (
            "expert_gating_func",
            Value::U32(2),
            "malformed input: GGUF expert_gating_func 2 on deepseek41 (expected sqrtsoftplus=4)",
        ),
        (
            "attention.compress_ratios",
            Value::Array(ArrayValue::U32(vec![3; 40])),
            "unsupported: deepseek41: unsupported CSA2 compression ratio 3 on layer 0 (expected 0, 1, or 2)",
        ),
        (
            "attention.indexer.candidate_source_layer",
            Value::U32(0),
            "malformed input: GGUF metadata: deepseek41.attention.indexer.candidate_source_layer 0 invalid or ratio mismatch",
        ),
    ] {
        let path = fixture("deepseek41-metadata", None, |meta| {
            let qualified = format!("deepseek41.{key}");
            if let Some((_, field)) = meta.iter_mut().find(|(name, _)| name == &qualified) {
                *field = value;
            }
        })?;
        let result = Gguf::open(&*path, Device::Cpu)?.load_model();
        match result {
            Err(e) => assert_eq!(e.to_string(), expected),
            Ok(_) => panic!("accepted invalid {key}"),
        }
    }
    Ok(())
}

#[test]
fn deepseek41_turn_checkpoint_arch_fingerprint_distinguishes_deepseek41() -> Result<()> {
    use crate::kvcache::rewind::compute_arch_fingerprint;

    let path = fixture("deepseek41-fingerprint", None, |_| {})?;
    let mut model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let kv = KvCacheConfig::default();
    // Isolate the architecture flag by equalizing the number of cache layers in both cases.
    model.config.num_layers = 0;
    let with = compute_arch_fingerprint(&model, &kv);
    model.deepseek41 = None;
    assert_ne!(with, compute_arch_fingerprint(&model, &kv));
    Ok(())
}

#[test]
fn deepseek41_weight_bytes_counts_all_layers_and_owned_engram_table() -> Result<()> {
    let path = fixture("deepseek41-weight-bytes", None, |_| {})?;
    let gguf = Gguf::open(&*path, Device::Cpu)?;
    let mut model = gguf.load_model()?;
    let (table, file, offset) = gguf.tensor_file_offset("per_layer_token_embd.weight")?;
    let array_bytes: usize = gguf
        .tensors()
        .iter()
        .filter(|t| t.name != table.name)
        .map(|t| crate::alloc::bucket(t.nbytes))
        .sum();
    assert_eq!(model.cache_layers(), 40);
    assert_eq!(model.host_only_ple_owned_bytes(), 0);
    assert_eq!(model.weight_bytes_split(), (array_bytes, 0));

    let (owned, _) =
        crate::ple::PleTable::open_forced_mmap_fallback(file, offset, 12, 2, table.ty, None)?;
    let engram = model
        .deepseek41
        .as_mut()
        .and_then(|ds| ds.engram.as_mut())
        .ok_or_else(|| Error::Internal("fixture missing Engram".into()))?;
    engram.table = owned;
    assert_eq!(model.host_only_ple_owned_bytes(), table.nbytes);
    assert_eq!(model.weight_bytes(), array_bytes + table.nbytes);
    Ok(())
}

fn spec(name: &str, ty: GgmlType, dims: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        ty,
        dims: dims.to_vec(),
    }
}

fn flatten_output_groups(tensors: &mut [TensorSpec]) {
    for t in tensors
        .iter_mut()
        .filter(|t| t.name.ends_with(".attn_output_a.weight"))
    {
        t.dims = vec![t.dims[0], t.dims[1] * t.dims[2]];
    }
}

fn logits(model: &crate::nn::LlamaModel) -> Result<Vec<u32>> {
    let bits = model
        .forward(&[1, 2, 3], &mut model.new_cache(), false)?
        .to_bits()?;
    assert!(bits.iter().all(|&b| f32::from_bits(b).is_finite()));
    assert!(bits.iter().any(|&b| f32::from_bits(b) != 0.0));
    Ok(bits)
}

#[test]
fn deepseek41_gguf_dense_output_groups_match_flat_and_explicit_layouts() -> Result<()> {
    let (meta, mut tensors) = fixture_parts(GgmlType::F32, 4, 4, 2, None);
    let explicit = write_fixture("deepseek41-dense-3d", &meta, tensors.clone(), |_| None)?;
    flatten_output_groups(&mut tensors);
    let flat = write_fixture("deepseek41-dense-2d", &meta, tensors, |_| None)?;
    let expected = logits(&Gguf::open(&*explicit, Device::Cpu)?.load_model()?)?;
    for path in [&explicit, &flat] {
        for dev in [Device::Cpu, Device::Gpu] {
            assert_eq!(logits(&Gguf::open(&**path, dev)?.load_model()?)?, expected);
        }
    }
    Ok(())
}

#[test]
fn deepseek41_gguf_output_groups_refuse_bad_shape_and_overflow() -> Result<()> {
    use std::{cell::RefCell, collections::HashSet};

    use super::{TensorLoader, Tensors};

    let name = "blk.0.attn_output_a.weight";
    let path = write_fixture(
        "deepseek41-output-shape",
        &[],
        vec![spec(name, GgmlType::F32, &[4, 3])],
        |_| None,
    )?;
    let gguf = Gguf::open(&*path, Device::Cpu)?;
    let tl = Tensors {
        loader: TensorLoader { gguf: &gguf, act: Dtype::F32, eps: 1e-5, moe_store: None },
        used: RefCell::new(HashSet::new()),
    };
    assert_eq!(
        tl.groups(name, 4, 2, 2).err(),
        Some(Error::Format(format!("deepseek41: tensor {name:?} has ggml dims [4, 3], expected [4, 2, 2] or [4, 4]")))
    );
    assert_eq!(
        tl.groups(name, 4, usize::MAX, 2).err(),
        Some(Error::Format(format!("deepseek41: tensor {name:?} group row count overflows")))
    );
    assert!(tl.used.borrow().is_empty());
    Ok(())
}

#[test]
fn deepseek41_gguf_quantized_groups_experts_and_engram_are_exact() -> Result<()> {
    use crate::moe::Experts;
    use GgmlType::{F8_E4M3, F32, IQ4_NL, NVFP4, Q4_K, Q8_0};

    for table_ty in [IQ4_NL, F8_E4M3] {
        let (meta, mut tensors) = fixture_parts(F32, 64, 256, 32, None);
        for t in &mut tensors {
            t.ty = match t.name.as_str() {
                "blk.0.attn_output_a.weight" => NVFP4,
                "blk.1.attn_output_a.weight"
                | "blk.0.ffn_gate_exps.weight"
                | "blk.1.engram_gate.weight" => Q8_0,
                "blk.0.ffn_up_exps.weight" => IQ4_NL,
                "blk.0.ffn_down_exps.weight" => Q4_K,
                "per_layer_token_embd.weight" => table_ty,
                _ => t.ty,
            };
        }
        tensors.push(spec("blk.0.attn_output_a.scale", F32, &[2]));
        tensors.push(spec("blk.0.attn_output_a.input_scale", F32, &[1]));
        let overrides = |t: &TensorSpec| match t.name.as_str() {
            "blk.0.attn_output_a.scale" => {
                Some([0.5_f32.to_le_bytes(), 2.0_f32.to_le_bytes()].concat())
            }
            "blk.0.attn_output_a.input_scale" => Some(1.5_f32.to_le_bytes().to_vec()),
            _ => None,
        };
        let explicit = write_fixture("deepseek41-quant-3d", &meta, tensors.clone(), overrides)?;
        flatten_output_groups(&mut tensors);
        let flat = write_fixture("deepseek41-quant-2d", &meta, tensors, overrides)?;

        let gguf = Gguf::open(&*explicit, Device::Cpu)?;
        let cpu = gguf.load_model()?;
        let ds = cpu
            .deepseek41
            .as_ref()
            .ok_or_else(|| Error::Internal("fixture missing DeepSeek41".into()))?;
        for (layer, format) in [(0, GgufFormat::NVFP4), (1, GgufFormat::Q8_0)] {
            assert_eq!(ds.layers[layer].attn.out_a.len(), 2);
            for g in &ds.layers[layer].attn.out_a {
                assert!(
                    matches!(g, Linear::Gguf { w, .. } if w.format() == format && w.shape() == [2, 64])
                );
            }
        }
        let f = &ds.layers[0].ffn;
        for (e, format, shape) in [
            (&f.gate, GgufFormat::Q8_0, [2, 256, 64]),
            (&f.up, GgufFormat::IQ4NL, [2, 256, 64]),
            (&f.down, GgufFormat::Q4K, [2, 64, 256]),
        ] {
            assert!(matches!(e, Experts::Gguf { w } if w.format() == format && w.shape() == shape));
        }
        let (_, e) = ds.layers[1]
            .engram
            .as_ref()
            .ok_or_else(|| Error::Internal("fixture missing Engram gate".into()))?;
        let raw = gguf.raw_bytes("blk.1.engram_gate.weight")?;
        let planes =
            reference::gguf::repack(GgufFormat::Q8_0, &raw, 2, 64).map_err(Error::Format)?;
        let expected_gate: Vec<_> = (0..128)
            .map(|i| {
                reference::gguf::dequant_f32(GgufFormat::Q8_0, &planes, 64, i / 64, i % 64)
                    .to_bits()
            })
            .collect();
        assert_eq!(e.gate.dtype(), Dtype::F32);
        assert_eq!(e.gate.to_bits()?, expected_gate);

        let expected = logits(&cpu)?;
        for (path, dev) in [
            (&explicit, Device::Gpu),
            (&flat, Device::Cpu),
            (&flat, Device::Gpu),
        ] {
            assert_eq!(
                logits(&Gguf::open(&**path, dev)?.load_model()?)?,
                expected,
                "{table_ty:?} on {dev:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn deepseek41_gguf_f32_router_weights_survive_half_activations() -> Result<()> {
    let (meta, mut tensors) = fixture_parts(GgmlType::F16, 4, 4, 2, None);
    let name = "blk.0.ffn_gate_inp.weight";
    for t in tensors.iter_mut().filter(|t| t.name == name) {
        t.ty = GgmlType::F32;
    }
    let original = [0.125_01f32; 8];
    let path = write_fixture("deepseek41-f32-router", &meta, tensors, |t| {
        (t.name == name).then(|| original.iter().flat_map(|v| v.to_le_bytes()).collect())
    })?;
    let model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let ds = model
        .deepseek41
        .as_ref()
        .ok_or_else(|| Error::Internal("fixture missing DeepSeek41".into()))?;
    assert_eq!(model.activation_dtype(), Dtype::F16);
    let Linear::Dense { w, .. } = &ds.layers[0].ffn.router else {
        panic!("expected a dense router")
    };
    assert_eq!(w.dtype(), Dtype::F32);
    assert_eq!(w.to_bits()?, original.map(f32::to_bits));
    Ok(())
}

#[test]
fn deepseek41_gguf_dormant_image_bias_is_validated_and_ignored() -> Result<()> {
    let (meta, tensors) = fixture_parts(GgmlType::F32, 4, 4, 2, None);
    let plain = write_fixture("deepseek41-no-image-bias", &meta, tensors.clone(), |_| None)?;
    let expected = logits(&Gguf::open(&*plain, Device::Cpu)?.load_model()?)?;
    let name = "blk.0.exp_probs_b_vl.bias";
    for (ty, values) in [
        (GgmlType::F32, [f32::MAX, -f32::MAX]),
        (GgmlType::F32, [f32::NAN, 0.0]),
        (GgmlType::F16, [0.0, 1.0]),
    ] {
        let mut tensors = tensors.clone();
        tensors.push(spec(name, ty, &[2]));
        let path = write_fixture("deepseek41-image-bias", &meta, tensors, |t| {
            (t.name == name && ty == GgmlType::F32)
                .then(|| values.iter().flat_map(|v| v.to_le_bytes()).collect())
        })?;
        let loaded = Gguf::open(&*path, Device::Cpu)?.load_model();
        if ty == GgmlType::F32 && values.iter().all(|v| v.is_finite()) {
            assert_eq!(logits(&loaded?)?, expected);
        } else {
            assert!(
                matches!(loaded, Err(Error::Format(ref m)) if m == "deepseek41: invalid exp_probs_b on layer 0")
            );
        }
    }
    Ok(())
}

#[test]
fn deepseek41_gguf_tensor_allowlist_refuses_unknown_multimodal_and_stray_engram() -> Result<()> {
    let (mut meta, tensors) = fixture_parts(GgmlType::F32, 4, 4, 2, None);
    for (name, expected) in [
        ("blk.0.unrecognized.weight", Error::Unsupported("deepseek41: unknown GGUF tensor \"blk.0.unrecognized.weight\"".into())),
        ("blk.0.vis_attn.weight", Error::Unsupported("deepseek41: multimodal tensor \"blk.0.vis_attn.weight\" unsupported (Slice 1 is text-only)".into())),
        ("v.patch_embd.weight", Error::Unsupported("deepseek41: multimodal tensor \"v.patch_embd.weight\" unsupported (Slice 1 is text-only)".into())),
        ("blk.0.engram_gate.weight", Error::Format("unexpected engram tensor \"blk.0.engram_gate.weight\" on non-engram layer 0".into())),
    ] {
        let mut tensors = tensors.clone();
        tensors.push(spec(name, GgmlType::F32, &[4, 2]));
        let path = write_fixture("deepseek41-tensor-allowlist", &meta, tensors, |_| None)?;
        assert_eq!(Gguf::open(&*path, Device::Cpu)?.load_model().err(), Some(expected));
    }
    meta.push(("clip.has_vision_encoder".into(), Value::Bool(true)));
    let path = write_fixture("deepseek41-vision-metadata", &meta, tensors, |_| None)?;
    assert!(matches!(
        Gguf::open(&*path, Device::Cpu)?.load_model(),
        Err(Error::Unsupported(ref m)) if m == "deepseek41: multimodal input unsupported (Slice 1 is text-only)"
    ));
    Ok(())
}
