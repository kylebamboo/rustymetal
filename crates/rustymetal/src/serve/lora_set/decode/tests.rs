use super::*;
use crate::eval::fast_quant::FastGgufActSchedule;
use crate::lora::{LoraLayer, feed_forward_batch, has_batch_adapter};
use crate::nn::{Config, Linear, Projections, Weights};
use crate::serve::radix::{RewindRingConfig, SlotRewindRing};
use crate::{GgufFormat, GgufWeight, MatmulImpl};
use std::collections::HashMap;

fn model() -> Result<LlamaModel> {
    let config = Config::from_json(&json::parse(r#"{
        "model_type":"llama","hidden_size":32,"num_hidden_layers":1,
        "num_attention_heads":2,"num_key_value_heads":2,
        "intermediate_size":32,"vocab_size":32,"rms_norm_eps":1e-6,
        "rope_theta":10000.0,"tie_word_embeddings":false
    }"#)?)?;
    let mut weights = HashMap::new();
    for name in [
        "model.embed_tokens", "lm_head",
        "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj",
    ] {
        let mut data = [0.0; 32 * 32];
        for i in 0..32 {
            data[i * 33] = 1.0;
        }
        weights.insert(format!("{name}.weight"), Array::from_slice(&data, &[32, 32], Device::Gpu)?);
    }
    for name in ["model.norm", "model.layers.0.input_layernorm", "model.layers.0.post_attention_layernorm"] {
        weights.insert(format!("{name}.weight"), Array::from_slice(&[1.0; 32], &[32], Device::Gpu)?);
    }
    let mut model = LlamaModel::from_weights(config, &Weights::from_arrays(weights), Device::Gpu)?;
    model.exec_mode = ExecMode::Fast;
    Ok(model)
}

fn slot(model: &LlamaModel, id: usize, lora: SlotLora) -> EngineSlot {
    EngineSlot {
        id, cache: model.new_cache().into(), mtp_state: None, mtp_last_hc: None, draft: None,
        cached_tokens: Vec::new(), system_anchor: None, shared_anchor: None,
        body_anchor: None, prompt_anchor: None, last_used: 0, active: None,
        shifted_keep: None, lora, cache_gen: 0,
        rewind_ring: SlotRewindRing::new(id, RewindRingConfig::default()),
    }
}

fn adapter(model: &LlamaModel, module: Module, projection: LoraLayer) -> Arc<LoraAdapter> {
    let mut layer: [Option<LoraLayer>; Module::COUNT] = Default::default();
    layer[module.index()] = Some(projection);
    Arc::new(LoraAdapter::from_lowrank_layers(model, vec![layer]))
}

fn gguf_gate_up(model: &mut LlamaModel, width: usize) -> Result<()> {
    let mut blocks = vec![0u8; 2 * width * 34];
    for (row, value) in [(0, -81i8), (width, 1)] {
        blocks[row * 34..row * 34 + 3].copy_from_slice(&[0, 0x3c, value as u8]);
    }
    let w = GgufWeight::from_blocks(&blocks, GgufFormat::Q8_0, &[2 * width, 32], Device::Gpu)?;
    let FeedForward::Dense(mlp) = &mut model.layers[0].mlp else {
        panic!("fixture must have a dense FFN");
    };
    mlp.gate_up = Projections::Fused { layer: Linear::Gguf { w, bias: None }, sizes: vec![width; 2] };
    let mut down = vec![0.0; 32 * width];
    for i in 0..32 {
        down[i * (width + 1)] = 1.0;
    }
    let w = Array::from_slice(&down, &[32, width], Device::Gpu)?;
    mlp.down = Linear::Dense { w, bias: None };
    Ok(())
}

#[test]
fn serving_bank_preserves_f32_weight_range_and_cancellation() -> Result<()> {
    let model = model()?;
    for (a, x, b, base, expected) in [
        (&[f32::MAX][..], &[f32::MIN_POSITIVE][..], 1.0, 0.0, 4.0),
        (&[1.0, 1.001][..], &[1.0, -1.0][..], 1024.0, 0.5, -0.524),
    ] {
        let layer = LoraLayer::new(
            Array::from_slice(a, &[1, a.len()], Device::Gpu)?,
            Array::from_slice(&[b], &[1, 1], Device::Gpu)?,
            1.0,
        );
        let bank = LoraBank::default();
        bank.install(vec![LoadedLora::new("test".into(), adapter(&model, Module::Q, layer.clone()))], vec![1.0])?;
        let base = Array::from_slice(&[base], &[1, 1], Device::Gpu)?;
        let x = Array::from_slice(x, &[1, a.len()], Device::Gpu)?;
        let mut control = StepControlBlock::new(1, 0)?;
        control.slots[0].set_lora_heads(&[(0, 1.0)])?;
        control.head_modality_mask[0] = MODALITY_TEXT;
        let step = LoraBankStep::new(bank.decode_bank(Device::Gpu)?, control, Device::Gpu)?;
        let legacy = layer.apply(&x, &base)?.to_vec()?;
        let packed = step.adapt(0, Module::Q, &x, base)?.to_vec()?;
        let error = reference::check::max_abs_diff(&packed, &legacy);
        assert!(error <= 1e-5 && error / legacy[0].abs() <= 1e-5);
        reference::check::assert_max_diff_le(&packed, &[expected], 1e-4, "fixture result");
    }
    Ok(())
}

#[test]
fn serving_bank_retains_native_bf16_only_when_both_weights_are_bf16() -> Result<()> {
    let model = model()?;
    let x = Array::from_slice(&[1.0], &[1, 1], Device::Gpu)?;
    let mut control = StepControlBlock::new(1, 0)?;
    control.slots[0].set_lora_heads(&[(0, 1.0)])?;
    control.head_modality_mask[0] = MODALITY_TEXT;
    for (a_dtype, b_dtype, expected) in [
        (Dtype::BF16, Dtype::BF16, Dtype::BF16),
        (Dtype::BF16, Dtype::F32, Dtype::F32),
        (Dtype::F32, Dtype::BF16, Dtype::F32),
    ] {
        let layer = LoraLayer::new(x.try_astype(a_dtype)?, x.try_astype(b_dtype)?, 1.0);
        let bank = LoraBank::default();
        bank.install(vec![LoadedLora::new("test".into(), adapter(&model, Module::Q, layer))], vec![1.0])?;
        let step = LoraBankStep::new(bank.decode_bank(Device::Gpu)?, control, Device::Gpu)?;
        let output = step.adapt(0, Module::Q, &x, x.clone())?;
        let Some((crate::array::Prim::LoraMoeBankAdd, inputs)) = output.pending() else {
            panic!("fixture must schedule the bank projection");
        };
        assert_eq!((inputs[2].dtype(), inputs[3].dtype()), (expected, expected));
    }
    Ok(())
}

#[test]
fn serving_bank_skips_homogeneous_masked_and_unused_gguf_gate_heads() -> Result<()> {
    let mut model = model()?;
    gguf_gate_up(&mut model, 32)?;
    let bank = LoraBank::default();
    let projection = || -> Result<LoraLayer> {
        let weights = Array::from_slice(&[0.125; 32], &[1, 32], Device::Gpu)?;
        Ok(LoraLayer::new(weights.clone(), weights.try_t()?, 1.0))
    };
    bank.install_with_modalities(
        vec![
            LoadedLora::new("vision gate".into(), adapter(&model, Module::Gate, projection()?)),
            LoadedLora::new("value".into(), adapter(&model, Module::V, projection()?)),
        ],
        vec![1.0, 0.0],
        vec![LoraModality::VisionOnly, LoraModality::All],
    )?;
    let vision_gate = bank.request_key(&json::parse("{}")?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    let masked = bank.resolve_slot(&vision_gate.clone().with_turn_modality(false, false))?;
    let value_key = bank.request_key(&json::parse(r#"{"lora":[{"id":1,"scale":1}]}"#)?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    let value = bank.resolve_slot(&value_key)?;
    let masked_slot = slot(&model, 0, masked.clone());
    let second_masked = slot(&model, 1, masked);
    let value_slot = slot(&model, 1, value);
    let base_slot = slot(&model, 0, SlotLora::default());
    let tokens: [&[u32]; 2] = [&[0], &[1]];
    assert!(!bank.can_pack_decode(&model, &[&masked_slot, &second_masked], &tokens)?);
    assert_ne!(base_slot.lora.key, masked_slot.lora.key);
    assert!(same_slot_lora(&base_slot.lora, &masked_slot.lora));
    assert!(!bank.can_pack_decode(&model, &[&base_slot, &masked_slot], &tokens)?);
    assert!(bank.packed.get().is_none());
    let mixed = [&masked_slot, &value_slot];
    assert!(bank.can_pack_decode(&model, &mixed, &tokens)?);

    let mut data = [0.0; 64];
    data[0] = 1.0;
    data[32] = 1.0;
    let x = Array::from_slice(&data, &[2, 32], Device::Gpu)?;
    let FeedForward::Dense(mlp) = &model.layers[0].mlp else {
        panic!("fixture must have a dense FFN");
    };
    let five_slots = [&masked_slot, &masked_slot, &masked_slot, &masked_slot, &value_slot];
    let five_tokens: [&[u32]; 5] = [&[0]; 5];
    let schedule = |rows| mlp.gate_up.fast_gguf_act_schedule(rows, MatmulImpl::Fast, Device::Gpu);
    assert_eq!(schedule(4)?, Some(FastGgufActSchedule::Qmv));
    let five_row_schedule = if crate::context()?.caps.simdgroup_f16_f32 {
        Some(FastGgufActSchedule::Mm16)
    } else {
        None
    };
    assert_eq!(schedule(5)?, five_row_schedule);
    assert!(!bank.can_pack_decode(&model, &five_slots, &five_tokens)?);
    let fused = mlp.gate_up.try_fast_gguf_act(&x, false, MatmulImpl::Fast)?
        .ok_or_else(|| Error::Internal("fixture must use fused GGUF activation".into()))?;
    let separate = mlp.gate_up.forward_with(&x, MatmulImpl::Fast)?;
    let [gate, up] = separate.as_slice() else { panic!("fixture must have Gate and Up") };
    let separate = Array::try_swiglu(gate, up)?;
    assert_ne!(fused.to_bits()?, separate.to_bits()?);
    {
        let _bank = bank.packed_decode_guard(&model, &mixed, &tokens, None)?;
        assert!(has_batch_adapter(&model, 0, Module::V));
        assert!(!has_batch_adapter(&model, 0, Module::Gate));
        let actual = feed_forward_batch(&model, 0, &model.layers[0], &x)?;
        assert_eq!(actual.to_bits()?, mlp.down.forward_with(&fused, MatmulImpl::Fast)?.to_bits()?);
    }

    let adapted = bank.resolve_slot(&vision_gate.with_turn_modality(true, false))?;
    let adapted_slot = slot(&model, 1, adapted.clone());
    assert!(!bank.can_pack_decode(&model, &[&masked_slot, &adapted_slot], &tokens)?);
    assert!(!bank.can_pack_decode(&model, &[&base_slot, &adapted_slot], &tokens)?);
    let mut caches = [model.new_cache(), model.new_cache()];
    let partitioned = forward_batch_by_adapter(
        &model, &[masked_slot.lora, adapted], &tokens,
        &mut caches.iter_mut().collect::<Vec<_>>(), false, &[false; 2],
    )?;
    let base = model.forward_batch_tokens_selected(&tokens[..1], &mut [&mut model.new_cache()], false, &[false])?;
    assert_eq!(partitioned.try_slice(0, 0, 1)?.to_bits()?, base.to_bits()?);
    Ok(())
}

#[test]
fn serving_bank_partitions_wide_gguf_when_base_and_value_slots_lose_qmv_activation() -> Result<()> {
    let mut model = model()?;
    gguf_gate_up(&mut model, 2080)?;
    let bank = LoraBank::default();
    let weights = Array::from_slice(&[0.125; 32], &[1, 32], Device::Gpu)?;
    let v = LoraLayer::new(weights.clone(), weights.try_t()?, 1.0);
    bank.install(vec![LoadedLora::new("value".into(), adapter(&model, Module::V, v))], vec![1.0])?;
    let value_key = bank.request_key(&json::parse("{}")?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    let base_slot = slot(&model, 0, SlotLora::default());
    let value_slot = slot(&model, 1, bank.resolve_slot(&value_key)?);
    let tokens: [&[u32]; 2] = [&[0], &[1]];
    let FeedForward::Dense(mlp) = &model.layers[0].mlp else {
        panic!("fixture must have a dense FFN");
    };
    let mm = model.effective_matmul();
    let schedule = |rows| mlp.gate_up.fast_gguf_act_schedule(rows, mm, model.device);
    assert_eq!(schedule(1)?, Some(FastGgufActSchedule::Qmv));
    assert_eq!(schedule(2)?, None);
    assert!(!bank.can_pack_decode(&model, &[&base_slot, &value_slot], &tokens)?);
    assert!(bank.packed.get().is_none());

    let mut data = [0.0; 64];
    data[0] = 1.0;
    data[32] = 1.0;
    let x = Array::from_slice(&data, &[2, 32], Device::Gpu)?;
    let x_single = x.try_slice(0, 0, 1)?;
    let fused = mlp.gate_up.try_fast_gguf_act(&x_single, false, mm)?
        .ok_or_else(|| Error::Internal("fixture must use singleton QMV activation".into()))?;
    assert_eq!(fused.to_bits()?[0], 0);
    let [gate, up]: [Array; 2] = mlp.gate_up.forward_with(&x, mm)?.try_into()
        .map_err(|_| Error::Internal("fixture must have Gate and Up".into()))?;
    let separate = Array::try_swiglu(&gate, &up)?.to_vec()?[0];
    assert!(separate.is_normal() && separate.is_sign_negative());
    let base_ffn = {
        let _partition = base_slot.lora.override_guard();
        feed_forward_batch(&model, 0, &model.layers[0], &x_single)?
    };
    assert_eq!(base_ffn.to_bits()?, mlp.down.forward_with(&fused, mm)?.to_bits()?);

    let mut caches = [model.new_cache(), model.new_cache()];
    let partitioned = forward_batch_by_adapter(
        &model, &[base_slot.lora, value_slot.lora], &tokens,
        &mut caches.iter_mut().collect::<Vec<_>>(), false, &[false; 2],
    )?;
    let singleton = model.forward_batch_tokens_selected(&tokens[..1], &mut [&mut model.new_cache()], false, &[false])?;
    assert_eq!(partitioned.try_slice(0, 0, 1)?.to_bits()?, singleton.to_bits()?);
    Ok(())
}
