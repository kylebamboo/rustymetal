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
        shifted_keep: None, lora, ns: Default::default(), cache_gen: 0,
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

#[test]
fn paged_reclamation_regroups_wide_gguf_bank_survivors() -> Result<()> {
    use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig};
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::tick::{EngineCtx, EngineState, run_admit_phase};
    use crate::serve::engine::{JobEvent, SharedScheduler};
    use crate::serve::paged::batch::step_ready_decode_batch_paged;
    use crate::serve::profile::ServeProfile;
    use crate::serve::radix::reuse::tests::dummy_job;
    use crate::tokenizer::Tokenizer;
    use std::sync::mpsc;
    use std::time::Instant;

    let mut model = model()?;
    gguf_gate_up(&mut model, 2080)?;
    let tok = Tokenizer::from_json(&json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},"model":{"type":"WordPiece",
        "unk_token":"[UNK]","continuing_subword_prefix":"##","vocab":{"[UNK]":0,"a":1,"b":2,"c":3}}
    }"###)?)?;
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
    let sched = SharedScheduler::new("paged-regroup".into(), 2 * KV_BLOCK_SIZE, 4, 8, false, None, false, ExecMode::Fast, render);
    sched.set_paged_kv(true);
    // Four full prompt blocks leave space for exactly three decode appends.
    sched.set_paged_kv_test_blocks(Some(7));
    let bank = &sched.lora;
    let weights = Array::from_slice(&[0.125; 32], &[1, 32], Device::Gpu)?;
    let v = LoraLayer::new(weights.clone(), weights.try_t()?, 1.0);
    bank.install(vec![LoadedLora::new("value".into(), adapter(&model, Module::V, v))], vec![1.0])?;
    let value = bank.request_key(&json::parse("{}")?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    let ctx = EngineCtx::new(&model, &tok, &sched, KvCacheConfig::default(), KV_BLOCK_SIZE, ServeProfile::Auto, None, 0, 0.0, 0.0)?;
    let mut state = EngineState::new(&ctx)?;
    let prompt = vec![1; KV_BLOCK_SIZE];
    let started = Instant::now();
    let mut receivers = Vec::new();
    let jobs = (0..4).map(|idx| {
        let mut job = dummy_job(prompt.clone());
        job.req_id = idx + 1;
        job.cache_prompt = false;
        if idx == 1 || idx == 2 {
            job.lora = value.clone();
        }
        let (tx, rx) = mpsc::channel();
        job.tx = tx;
        receivers.push(rx);
        (job, started)
    }).collect();
    run_admit_phase(&ctx, &mut state, Vec::new(), jobs);
    let paged = state.paged.as_mut().ok_or_else(|| Error::Internal("fixture requires a paged pool".into()))?;
    let tokens: [&[u32]; 4] = [&[0], &[1], &[2], &[3]];
    for (slot, token) in state.slots.iter_mut().zip(tokens) {
        // Prime exactly one block per slot. The scheduler's prefill step also decodes a token.
        let _adapter = slot.lora.override_guard();
        let seq = slot.cache.require_paged_mut()?;
        model.forward_batch_tokens_paged(&mut paged.pool, &mut [seq], &[&prompt], &[false])?;
        slot.cached_tokens.extend_from_slice(&prompt);
        let act = slot.active.as_mut().ok_or_else(|| Error::Internal("fixture requires an active slot".into()))?;
        act.prefill_pos = prompt.len();
        // Equal start times make the highest slot index the deterministic victim.
        act.started_at = started;
        act.pending_token = Some(token[0]);
        assert_eq!(slot.cache.len(), KV_BLOCK_SIZE);
    }
    let slots: Vec<_> = state.slots.iter().collect();
    assert!(slots[0].lora.adapter.is_none() && slots[3].lora.adapter.is_none());
    assert!(slots[1].lora.adapter.is_some() && same_slot_lora(&slots[1].lora, &slots[2].lora));
    assert!(bank.can_pack_decode(&model, &slots, &tokens)?);
    assert!(!bank.can_pack_decode(&model, &slots[..3], &tokens[..3])?);
    assert!(bank.packed.get().is_none());

    assert_eq!(step_ready_decode_batch_paged(&ctx, &mut state, false), (Vec::new(), false));
    assert!(state.slots[3].active.is_none());
    assert!(receivers[3].try_iter().any(|event| matches!(event,
        JobEvent::Error { code: 503, message } if message == "PagedKvPool exhausted (need 4 blocks, 3 free)"
    )));
    assert!(bank.packed.get().is_none());

    let mut oracle = crate::kvcache::PagedKvPool::for_model(&model, 6, KV_BLOCK_SIZE, &ctx.kv_cfg)?;
    // Compare both resulting groups to execution with their legacy adapter and row count.
    for group in [0..1, 1..3] {
        let _adapter = state.slots[group.start].lora.override_guard();
        let mut seqs: Vec<_> = group.clone().map(|_| oracle.new_seq()).collect();
        for seq in &mut seqs {
            model.forward_batch_tokens_paged(&mut oracle, &mut [seq], &[&prompt], &[false])?;
        }
        let mut seqs: Vec<_> = seqs.iter_mut().collect();
        let expected = model.forward_batch_tokens_paged(
            &mut oracle, &mut seqs, &tokens[group.clone()], &vec![false; group.len()],
        )?;
        for (idx, want) in group.zip(expected) {
            let slot = &state.slots[idx];
            assert_eq!(slot.cache.len(), KV_BLOCK_SIZE + 1);
            let got = slot.active.as_ref().and_then(|act| act.next_logits.as_ref())
                .ok_or_else(|| Error::Internal("surviving slot is missing decode logits".into()))?;
            assert_eq!(got.to_bits()?, want.to_bits()?, "slot {idx}");
        }
    }
    Ok(())
}

fn overflow_tokenizer() -> Result<crate::tokenizer::Tokenizer> {
    crate::tokenizer::Tokenizer::from_json(&json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},"model":{"type":"WordPiece",
        "unk_token":"[UNK]","continuing_subword_prefix":"##","vocab":{"[UNK]":0,"a":1,"b":2,"c":3}}
    }"###)?)
}

fn install_overflow_bank(bank: &LoraBank, model: &LlamaModel) -> Result<[AdapterSetKey; 3]> {
    let proj = |val: f32| -> Result<LoraLayer> {
        let weights = Array::from_slice(&[val; 32], &[1, 32], Device::Gpu)?;
        Ok(LoraLayer::new(weights.clone(), weights.try_t()?, 1.0))
    };
    bank.install(
        vec![
            LoadedLora::new("head-q".into(), adapter(model, Module::Q, proj(0.125)?)),
            LoadedLora::new("head-v".into(), adapter(model, Module::V, proj(-0.25)?)),
        ],
        vec![0.0, 0.0],
    )?;
    let key_q = bank.request_key(&json::parse(r#"{"lora":[{"id":0,"scale":1}]}"#)?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    let key_v = bank.request_key(&json::parse(r#"{"lora":[{"id":1,"scale":1}]}"#)?)
        .map_err(|(_, _, message)| Error::Internal(message))?;
    Ok([AdapterSetKey::default(), key_q, key_v])
}

type AdmittedJob = (crate::serve::engine::GenerationJob, std::time::Instant);
type JobRx = std::sync::mpsc::Receiver<crate::serve::engine::JobEvent>;

fn overflow_jobs(
    count: usize,
    prompt: &[u32],
    keys: &[AdapterSetKey; 3],
    started: std::time::Instant,
) -> (Vec<AdmittedJob>, Vec<JobRx>) {
    use crate::serve::radix::reuse::tests::dummy_job;
    use std::sync::mpsc;
    let mut receivers = Vec::with_capacity(count);
    let jobs = (0..count).map(|idx| {
        let mut job = dummy_job(prompt.to_vec());
        job.req_id = (idx + 1) as u64;
        job.cache_prompt = false;
        job.lora = keys[idx % 3].clone();
        let (tx, rx) = mpsc::channel();
        job.tx = tx;
        receivers.push(rx);
        (job, started)
    }).collect();
    (jobs, receivers)
}

fn assert_no_job_errors(receivers: &[JobRx]) {
    use crate::serve::engine::JobEvent;
    for (idx, rx) in receivers.iter().enumerate() {
        for event in rx.try_iter() {
            if let JobEvent::Error { code, message } = event {
                panic!("slot {idx} unexpectedly failed with HTTP {code}: {message}");
            }
        }
    }
}

#[test]
fn contiguous_decode_falls_back_above_max_graph_slots() -> Result<()> {
    use crate::kvcache::KvCacheConfig;
    use crate::serve::batch_profile::BatchStepClock;
    use crate::serve::batch_step::{ReadySlot, run_decode_chunk, step_ready_decode_batch};
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::SharedScheduler;
    use crate::serve::engine::tick::{EngineCtx, EngineState, run_admit_phase};
    use crate::serve::profile::ServeProfile;
    use std::time::Instant;

    const N: usize = MAX_GRAPH_SLOTS + 1;
    let model = model()?;
    let tok = overflow_tokenizer()?;
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
    let prompt = vec![1u32, 2u32];
    let decode_toks: Vec<[u32; 1]> = (0..N).map(|i| [((i % 3) + 1) as u32]).collect();
    let tok_slices: Vec<&[u32]> = decode_toks.iter().map(|t| t.as_slice()).collect();

    // Fixture A: boundary/guard checks + direct 17-slot run_decode_chunk hitting batch_step.rs:269.
    let sched_a = SharedScheduler::new("contig-17-chunk".into(), 64, N, N, false, None, false, ExecMode::Fast, render.clone());
    let keys_a = install_overflow_bank(&sched_a.lora, &model)?;
    let ctx_a = EngineCtx::new(&model, &tok, &sched_a, KvCacheConfig::default(), 64, ServeProfile::Auto, None, 0, 0.0, 0.0)?;
    let mut state_a = EngineState::new(&ctx_a)?;
    let started = Instant::now();
    let (jobs_a, receivers_a) = overflow_jobs(N, &prompt, &keys_a, started);
    run_admit_phase(&ctx_a, &mut state_a, Vec::new(), jobs_a);
    for (idx, slot) in state_a.slots.iter_mut().enumerate() {
        let _adapter = slot.lora.override_guard();
        let cache = slot.cache.require_contiguous_mut()?;
        model.forward(&prompt, cache, false)?;
        slot.cached_tokens.extend_from_slice(&prompt);
        let act = slot.active.as_mut().ok_or_else(|| Error::Internal("fixture requires active slot".into()))?;
        act.prefill_pos = prompt.len();
        act.pending_token = Some(decode_toks[idx][0]);
    }
    let slot_refs: Vec<_> = state_a.slots.iter().collect();
    assert!(sched_a.lora.can_pack_decode(&model, &slot_refs[..MAX_GRAPH_SLOTS], &tok_slices[..MAX_GRAPH_SLOTS])?);
    assert!(!sched_a.lora.can_pack_decode(&model, &slot_refs, &tok_slices)?);
    assert!(sched_a.lora.packed.get().is_none());
    match sched_a.lora.packed_decode_guard(&model, &slot_refs, &tok_slices, None) {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, "step control: batch size must be in 1..=16"),
        other => panic!("expected 1..=16 InvalidArgument, got {:?}", other.err()),
    }

    let ready: Vec<ReadySlot> = (0..N)
        .map(|idx| ReadySlot { idx, sampled: decode_toks[idx][0], forced_run: Vec::new() })
        .collect();
    let mut prof = BatchStepClock::start();
    run_decode_chunk(
        &ctx_a, state_a.vocab_trie.as_ref(), None, false, 0, N,
        &mut state_a.radix, &mut state_a.clock, &mut state_a.slots, &mut state_a.graph_exec,
        &ready, None, &mut prof,
    )?;
    assert!(sched_a.lora.packed.get().is_none(), "17-slot contiguous fallback must keep bank cold");
    assert_no_job_errors(&receivers_a);
    for group_id in 0..3 {
        let members: Vec<usize> = (0..N).filter(|&i| i % 3 == group_id).collect();
        let _adapter = state_a.slots[members[0]].lora.override_guard();
        let mut caches: Vec<_> = (0..members.len()).map(|_| model.new_cache()).collect();
        for c in &mut caches {
            model.forward(&prompt, c, false)?;
        }
        let mut cache_refs: Vec<_> = caches.iter_mut().collect();
        let group_toks: Vec<&[u32]> = members.iter().map(|&i| tok_slices[i]).collect();
        let expected = model.forward_batch_tokens_selected(
            &group_toks, &mut cache_refs, false, &vec![false; members.len()],
        )?;
        for (row, &idx) in members.iter().enumerate() {
            let slot = &state_a.slots[idx];
            assert_eq!(slot.cache.len(), prompt.len() + 1, "slot {idx}");
            let got = slot.active.as_ref().and_then(|act| act.next_logits.as_ref())
                .ok_or_else(|| Error::Internal("contiguous slot missing decode logits".into()))?;
            let want = expected.try_slice(0, row, row + 1)?;
            assert_eq!(got.to_bits()?, want.to_bits()?, "contiguous slot {idx}");
        }
    }

    // Fixture B: end-to-end step_ready_decode_batch with 17 ready mixed slots (16+1 split).
    let sched_b = SharedScheduler::new("contig-17-sched".into(), 64, N, N, false, None, false, ExecMode::Fast, render);
    let keys_b = install_overflow_bank(&sched_b.lora, &model)?;
    let ctx_b = EngineCtx::new(&model, &tok, &sched_b, KvCacheConfig::default(), 64, ServeProfile::Auto, None, 0, 0.0, 0.0)?;
    let mut state_b = EngineState::new(&ctx_b)?;
    let (jobs_b, receivers_b) = overflow_jobs(N, &prompt, &keys_b, started);
    run_admit_phase(&ctx_b, &mut state_b, Vec::new(), jobs_b);
    for (idx, slot) in state_b.slots.iter_mut().enumerate() {
        let _adapter = slot.lora.override_guard();
        let cache = slot.cache.require_contiguous_mut()?;
        model.forward(&prompt, cache, false)?;
        slot.cached_tokens.extend_from_slice(&prompt);
        let act = slot.active.as_mut().ok_or_else(|| Error::Internal("fixture requires active slot".into()))?;
        act.prefill_pos = prompt.len();
        act.pending_token = Some(decode_toks[idx][0]);
    }
    let (fallback, prefill_stepped) = step_ready_decode_batch(
        &ctx_b, state_b.vocab_trie.as_ref(), 0, false,
        &mut state_b.radix, &mut state_b.clock, &mut state_b.slots, &mut state_b.graph_exec,
    );
    assert_eq!((fallback, prefill_stepped), (vec![MAX_GRAPH_SLOTS], false));
    assert_no_job_errors(&receivers_b);
    for idx in 0..MAX_GRAPH_SLOTS {
        assert_eq!(state_b.slots[idx].cache.len(), prompt.len() + 1, "chunk slot {idx}");
        assert!(state_b.slots[idx].active.as_ref().and_then(|a| a.next_logits.as_ref()).is_some());
    }
    assert_eq!(state_b.slots[MAX_GRAPH_SLOTS].cache.len(), prompt.len());
    assert_eq!(
        state_b.slots[MAX_GRAPH_SLOTS].active.as_ref().and_then(|a| a.pending_token),
        Some(decode_toks[MAX_GRAPH_SLOTS][0]),
    );
    Ok(())
}

#[test]
fn paged_decode_falls_back_to_partitioned_adapters_above_max_graph_slots() -> Result<()> {
    use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig};
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::SharedScheduler;
    use crate::serve::engine::tick::{EngineCtx, EngineState, run_admit_phase};
    use crate::serve::paged::batch::{PagedReadySlot, run_paged_decode_chunk, step_ready_decode_batch_paged};
    use crate::serve::profile::ServeProfile;
    use std::time::Instant;

    const N: usize = MAX_GRAPH_SLOTS + 1;
    let model = model()?;
    let tok = overflow_tokenizer()?;
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
    let prompt = vec![1u32; KV_BLOCK_SIZE];
    let decode_toks: Vec<[u32; 1]> = (0..N).map(|i| [((i % 3) + 1) as u32]).collect();
    let tok_slices: Vec<&[u32]> = decode_toks.iter().map(|t| t.as_slice()).collect();
    let started = Instant::now();

    // Fixture A: direct 17-slot run_paged_decode_chunk hitting paged/batch.rs:293.
    let sched_a = SharedScheduler::new("paged-17-chunk".into(), 2 * KV_BLOCK_SIZE, N, N, false, None, false, ExecMode::Fast, render.clone());
    sched_a.set_paged_kv(true);
    sched_a.set_paged_kv_test_blocks(Some(2 * N));
    let keys_a = install_overflow_bank(&sched_a.lora, &model)?;
    let ctx_a = EngineCtx::new(&model, &tok, &sched_a, KvCacheConfig::default(), KV_BLOCK_SIZE, ServeProfile::Auto, None, 0, 0.0, 0.0)?;
    let mut state_a = EngineState::new(&ctx_a)?;
    let (jobs_a, receivers_a) = overflow_jobs(N, &prompt, &keys_a, started);
    run_admit_phase(&ctx_a, &mut state_a, Vec::new(), jobs_a);
    {
        let paged = state_a.paged.as_mut().ok_or_else(|| Error::Internal("fixture requires paged pool".into()))?;
        for (idx, slot) in state_a.slots.iter_mut().enumerate() {
            let _adapter = slot.lora.override_guard();
            let seq = slot.cache.require_paged_mut()?;
            model.forward_batch_tokens_paged(&mut paged.pool, &mut [seq], &[&prompt], &[false])?;
            slot.cached_tokens.extend_from_slice(&prompt);
            let act = slot.active.as_mut().ok_or_else(|| Error::Internal("fixture requires active slot".into()))?;
            act.prefill_pos = prompt.len();
            act.started_at = started;
            act.pending_token = Some(decode_toks[idx][0]);
            assert_eq!(slot.cache.len(), KV_BLOCK_SIZE);
        }
    }
    let slot_refs: Vec<_> = state_a.slots.iter().collect();
    assert!(sched_a.lora.can_pack_decode(&model, &slot_refs[..MAX_GRAPH_SLOTS], &tok_slices[..MAX_GRAPH_SLOTS])?);
    assert!(!sched_a.lora.can_pack_decode(&model, &slot_refs, &tok_slices)?);
    assert!(sched_a.lora.packed.get().is_none());

    let ready: Vec<PagedReadySlot> = (0..N)
        .map(|idx| PagedReadySlot { idx, sampled: decode_toks[idx][0], forced_run: Vec::new() })
        .collect();
    let paged = state_a.paged.as_mut().ok_or_else(|| Error::Internal("fixture requires paged pool".into()))?;
    run_paged_decode_chunk(
        &ctx_a, state_a.vocab_trie.as_ref(), paged, &mut state_a.clock,
        &mut state_a.slots, &mut state_a.graph_exec, &ready, None,
    );
    assert!(sched_a.lora.packed.get().is_none(), "17-slot paged fallback must keep bank cold");
    assert_no_job_errors(&receivers_a);

    let mut oracle = crate::kvcache::PagedKvPool::for_model(&model, 2 * N, KV_BLOCK_SIZE, &ctx_a.kv_cfg)?;
    for group_id in 0..3 {
        let members: Vec<usize> = (0..N).filter(|&i| i % 3 == group_id).collect();
        let _adapter = state_a.slots[members[0]].lora.override_guard();
        let mut seqs: Vec<_> = (0..members.len()).map(|_| oracle.new_seq()).collect();
        for seq in &mut seqs {
            model.forward_batch_tokens_paged(&mut oracle, &mut [seq], &[&prompt], &[false])?;
        }
        let mut seq_refs: Vec<_> = seqs.iter_mut().collect();
        let group_toks: Vec<&[u32]> = members.iter().map(|&i| tok_slices[i]).collect();
        let expected = model.forward_batch_tokens_paged(
            &mut oracle, &mut seq_refs, &group_toks, &vec![false; members.len()],
        )?;
        for (&idx, want) in members.iter().zip(expected) {
            let slot = &state_a.slots[idx];
            assert_eq!(slot.cache.len(), KV_BLOCK_SIZE + 1, "paged slot {idx}");
            let got = slot.active.as_ref().and_then(|act| act.next_logits.as_ref())
                .ok_or_else(|| Error::Internal("paged slot missing decode logits".into()))?;
            assert_eq!(got.to_bits()?, want.to_bits()?, "paged slot {idx}");
        }
    }

    // Fixture B: end-to-end step_ready_decode_batch_paged with 17 ready mixed slots (16+1 split).
    let sched_b = SharedScheduler::new("paged-17-sched".into(), 2 * KV_BLOCK_SIZE, N, N, false, None, false, ExecMode::Fast, render);
    sched_b.set_paged_kv(true);
    sched_b.set_paged_kv_test_blocks(Some(2 * N));
    let keys_b = install_overflow_bank(&sched_b.lora, &model)?;
    let ctx_b = EngineCtx::new(&model, &tok, &sched_b, KvCacheConfig::default(), KV_BLOCK_SIZE, ServeProfile::Auto, None, 0, 0.0, 0.0)?;
    let mut state_b = EngineState::new(&ctx_b)?;
    let (jobs_b, receivers_b) = overflow_jobs(N, &prompt, &keys_b, started);
    run_admit_phase(&ctx_b, &mut state_b, Vec::new(), jobs_b);
    {
        let paged = state_b.paged.as_mut().ok_or_else(|| Error::Internal("fixture requires paged pool".into()))?;
        for (idx, slot) in state_b.slots.iter_mut().enumerate() {
            let _adapter = slot.lora.override_guard();
            let seq = slot.cache.require_paged_mut()?;
            model.forward_batch_tokens_paged(&mut paged.pool, &mut [seq], &[&prompt], &[false])?;
            slot.cached_tokens.extend_from_slice(&prompt);
            let act = slot.active.as_mut().ok_or_else(|| Error::Internal("fixture requires active slot".into()))?;
            act.prefill_pos = prompt.len();
            act.started_at = started;
            act.pending_token = Some(decode_toks[idx][0]);
            assert_eq!(slot.cache.len(), KV_BLOCK_SIZE);
        }
    }
    assert_eq!(step_ready_decode_batch_paged(&ctx_b, &mut state_b, false), (vec![MAX_GRAPH_SLOTS], false));
    assert_no_job_errors(&receivers_b);
    for idx in 0..MAX_GRAPH_SLOTS {
        assert_eq!(state_b.slots[idx].cache.len(), KV_BLOCK_SIZE + 1, "paged chunk slot {idx}");
        assert!(state_b.slots[idx].active.as_ref().and_then(|a| a.next_logits.as_ref()).is_some());
    }
    assert_eq!(state_b.slots[MAX_GRAPH_SLOTS].cache.len(), KV_BLOCK_SIZE);
    assert_eq!(
        state_b.slots[MAX_GRAPH_SLOTS].active.as_ref().and_then(|a| a.pending_token),
        Some(decode_toks[MAX_GRAPH_SLOTS][0]),
    );
    Ok(())
}
