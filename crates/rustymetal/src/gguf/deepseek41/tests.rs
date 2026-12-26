use crate::gguf::{ArrayValue, Gguf, Value};
use crate::nn::{ArchId, KvCacheConfig};
use crate::{Device, Error, Result};

#[path = "../../../tests/support/deepseek41.rs"]
mod fixture;
use fixture::fixture;

#[test]
fn deepseek41_gguf_exact_device_chunk_batch_and_cache_refusals() -> Result<()> {
    let path = fixture("deepseek41-exact", None, |_| {})?;
    let cpu = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let gpu = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    let ids = [1, 2, 3, 5, 4];
    let expected = cpu.forward(&ids, &mut cpu.new_cache(), false)?.to_bits()?;
    assert!(expected.iter().all(|&x| f32::from_bits(x).is_finite()));
    assert_eq!(gpu.forward(&ids, &mut gpu.new_cache(), false)?.to_bits()?, expected);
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
fn deepseek41_gguf_surgery_shift_and_persist_guards() -> Result<()> {
    use crate::kvcache::{
        KvQuant,
        persist::{StateReader, StateWriter},
    };
    let path = fixture("deepseek41-guards", None, |_| {})?;
    let model = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let mut cache = model.new_cache();
    assert!(matches!(
        model.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
        Err(Error::Unsupported(ref m)) if m == "deepseek41: CSA2 refuses --kv-window or --kv-quant cache overrides"
    ));
    let msg = "deepseek41: KV persistence (write_state/read_state) unsupported (Slice 1)";
    let mut sink = Vec::new();
    assert!(matches!(cache.write_state(&mut StateWriter::new(&mut sink)), Err(Error::Unsupported(ref m)) if m == msg));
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
    Ok(())
}

#[test]
fn deepseek41_gguf_required_tensors_and_bad_engram_pad_are_refused() -> Result<()> {
    for name in [
        "blk.0.attn_sinks.weight",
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
