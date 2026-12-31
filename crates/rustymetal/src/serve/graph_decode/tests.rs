//! CPU/GPU unit tests for `serve::graph_decode` live boundary derivation (`H5` growth, `H8`
//! 64-token dyadic seal, `H10` paged CoW), `kv_address_changed` epoch bump, `sync_bank_gen`
//! retirement, legacy-adapter & non-power-of-two packed-LoRA bypasses, and `B=1` `LoopGuard`
//! policy alignment.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::eval::cuda_graph::{
    CaptureDecision, DecodeGraphExecutor, GraphBoundaryReason, KvMode,
};
use crate::json;
use crate::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant, PagedKvPool};
use crate::lora::{LoraAdapter, LoraLayer, Module};
use crate::nn::{Config, Weights};
use crate::serve::chat::ChatRenderConfig;
use crate::serve::lora_set::{LoadedLora, SlotLora};
use crate::serve::paged::SlotKv;
use crate::serve::radix::{RewindRingConfig, SlotRewindRing};
use std::collections::HashMap;
use std::sync::Arc;

fn tiny_fast_model() -> LlamaModel {
    let config = Config::from_json(
        &json::parse(
            r#"{
        "model_type":"llama","hidden_size":64,"num_hidden_layers":1,
        "num_attention_heads":1,"num_key_value_heads":1,
        "intermediate_size":64,"vocab_size":32,"rms_norm_eps":1e-6,
        "rope_theta":10000.0,"tie_word_embeddings":false
    }"#,
        )
        .unwrap(),
    )
    .unwrap();
    let mut weights = HashMap::new();
    for name in [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    ] {
        let mut data = vec![0.0f32; 64 * 64];
        for i in 0..64 {
            data[i * 65] = 1.0;
        }
        weights.insert(format!("{name}.weight"), Array::from_slice(&data, &[64, 64], Device::Gpu).unwrap());
    }
    let mut emb = vec![0.0f32; 32 * 64];
    for i in 0..32 {
        emb[i * 64 + i] = 1.0;
    }
    weights.insert("model.embed_tokens.weight".into(), Array::from_slice(&emb, &[32, 64], Device::Gpu).unwrap());
    weights.insert("lm_head.weight".into(), Array::from_slice(&emb, &[32, 64], Device::Gpu).unwrap());
    for name in ["model.norm", "model.layers.0.input_layernorm", "model.layers.0.post_attention_layernorm"] {
        weights.insert(format!("{name}.weight"), Array::from_slice(&[1.0f32; 64], &[64], Device::Gpu).unwrap());
    }
    let mut model = LlamaModel::from_weights(config, &Weights::from_arrays(weights), Device::Gpu).unwrap();
    model.exec_mode = ExecMode::Fast;
    model
}

fn make_sched() -> Arc<SharedScheduler> {
    let tok = crate::serve::loop_guard::tests::build_test_tokenizer(&["</s>"], &["a"]).unwrap();
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None).unwrap());
    SharedScheduler::new(
        "test".into(),
        512,
        4,
        64,
        false,
        None,
        false,
        ExecMode::Fast,
        render,
    )
}

fn make_active_job_with_loop_depth(req_id: u64, loop_depth: Option<usize>) -> ActiveJob {
    use crate::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
    use crate::serve::engine::{GenerationCache, GenerationJob};
    use crate::serve::tools::{ToolFamily, ToolStreamParser};
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    let (tx, _rx) = std::sync::mpsc::channel();
    let mut cache = GenerationCache::default();
    cache.loop_depth = loop_depth;
    ActiveJob {
        job: GenerationJob {
            cache,
            req_id,
            prompt_tokens: vec![1; 4],
            system_prefix_len: 0,
            history_calls: 0,
            explicit_prefix_len: None,
            cache_prompt: false,
            stream: false,
            protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
            split_reasoning: false,
            max_new: 16,
            loop_guard: None,
            params: Default::default(),
            custom_dry_breakers: false,
            seed: 0,
            stop_strings: Vec::new(),
            grammar: None,
            tools: None,
            ext: Default::default(),
            lora: Default::default(),
            media: Vec::new(),
            audio: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
            tx,
        },
        reused_tokens: 0,
        prefill_pos: 4,
        sys_anchor_at: None,
        shared_anchor_at: None,
        body_anchor_at: None,
        prompt_anchor_at: None,
        next_logits: None,
        pending_token: None,
        sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
        completion_tokens: 0,
        decoder: TokenStreamDecoder::new(
            ThoughtProtocol::XmlThink { prefilled_open: false },
            false,
            Vec::new(),
        ),
        loop_guard: None,
        emitted_answer: String::new(),
        grammar_session: None,
        tool_parser: ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), 1),
        call_opener: None,
        enqueued_at: Instant::now(),
        started_at: Instant::now(),
        prefill_done_at: None,
        first_token_at: None,
        last_token_at: None,
        pld_miss: false,
        mtp_stats: Default::default(),
        spec_stats: Default::default(),
    }
}

fn make_slot(id: usize, cache: SlotKv, lora: SlotLora) -> EngineSlot {
    EngineSlot {
        id,
        cache,
        mtp_state: None,
        mtp_last_hc: None,
        draft: None,
        cached_tokens: Vec::new(),
        system_anchor: None,
        shared_anchor: None,
        body_anchor: None,
        prompt_anchor: None,
        last_used: 0,
        active: None,
        shifted_keep: None,
        lora,
        ns: Default::default(),
        cache_gen: 0,
        rewind_ring: SlotRewindRing::new(id, RewindRingConfig::default()),
    }
}

fn make_lora_adapter(model: &LlamaModel) -> Arc<LoraAdapter> {
    let mut layer: [Option<LoraLayer>; Module::COUNT] = Default::default();
    layer[Module::Q.index()] = Some(LoraLayer::new(
        Array::from_slice(&[0.5f32; 64], &[1, 64], Device::Gpu).unwrap(),
        Array::from_slice(&[0.25f32; 64], &[64, 1], Device::Gpu).unwrap(),
        1.0,
    ));
    Arc::new(LoraAdapter::from_lowrank_layers(model, vec![layer]))
}

#[test]
fn contiguous_live_h5_growth_h8_seal_kv_epoch_and_b1_loop_guard_align() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let model = tiny_fast_model();
    let sched = make_sched();
    let mut exec = DecodeGraphExecutor::new(1);

    // 1. Fresh empty cache (capacity == 0) triggers H5 growth and blocks B=1 LoopGuard capture.
    let mut c0 = model.new_cache();
    let slot_empty = make_slot(0, c0.into(), SlotLora::default());
    assert!(
        !contiguous_loop_guard_capture_eligible_with(&model, &slot_empty, false, 4, false, false, true),
        "empty cache needing allocation must not select capture LoopGuard policy"
    );
    let out = plan_contiguous_graph_step(
        &model, &sched, &mut exec, &[slot_empty], &[0], &[&[1u32]], false, false, None, false,
    )
    .unwrap();
    assert!(matches!(
        out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H5KvGrowth,
            bump_kv_epoch: true,
        })
    ));

    // 2. Primed cache at len=4, cap=256 is steady and capture-eligible (`StaticEncoderReady`),
    //    and B=1 LoopGuard agrees (`true` for <=8 close, `false` for >8 close).
    c0 = model.new_cache();
    let p = model.forward(&[1, 2, 3, 4], &mut c0, false).unwrap();
    let mut roots = c0.arrays();
    roots.push(&p);
    crate::eval(&roots).unwrap();
    let cap = c0.capacity();
    assert!(cap >= 256);

    let slot_steady = make_slot(0, c0.into(), SlotLora::default());
    assert!(contiguous_loop_guard_capture_eligible_with(&model, &slot_steady, false, 4, false, false, true));
    assert!(!contiguous_loop_guard_capture_eligible_with(&model, &slot_steady, false, 9, false, false, true));
    let epoch_before = exec.kv_epoch();
    let res = plan_contiguous_graph_step(
        &model, &sched, &mut exec, &[slot_steady], &[0], &[&[5u32]], false, false, None, false,
    )
    .unwrap();
    assert!(matches!(
        res,
        LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 1 && key.kv_mode == KvMode::Contiguous
    ));

    // 3. Changing KV storage backing (fresh primed cache at different Storage address) sets
    //    `kv_address_changed == true` and bumps `kv_epoch` automatically!
    let mut c_new = model.new_cache();
    let p2 = model.forward(&[1, 2, 3, 4], &mut c_new, false).unwrap();
    let mut roots2 = c_new.arrays();
    roots2.push(&p2);
    crate::eval(&roots2).unwrap();
    let slot_moved = make_slot(0, c_new.into(), SlotLora::default());
    let _ = plan_contiguous_graph_step(
        &model, &sched, &mut exec, &[slot_moved], &[0], &[&[5u32]], false, false, None, false,
    )
    .unwrap();
    assert!(exec.kv_epoch() > epoch_before, "KV storage address change must bump kv_epoch");

    // 4. Cache right at capacity (`len == cap`) triggers live H5 growth on next 1-token decode!
    let mut c_full = model.new_cache();
    let fill: Vec<u32> = (0..cap).map(|i| ((i % 30) + 1) as u32).collect();
    let pf = model.forward(&fill, &mut c_full, false).unwrap();
    let mut rf = c_full.arrays();
    rf.push(&pf);
    crate::eval(&rf).unwrap();
    assert_eq!(c_full.len(), c_full.capacity());
    let slot_full = make_slot(0, c_full.into(), SlotLora::default());
    assert!(contiguous_kv_needs_growth(slot_full.cache.as_contiguous().unwrap(), 1));
    assert!(!contiguous_loop_guard_capture_eligible_with(&model, &slot_full, false, 4, false, false, true));

    // 5. Sealed/dyadic cache at offset = SINK_ROWS + 63 triggers live H8 dyadic seal!
    let sealed_cfg = KvCacheConfig {
        quant: Some(KvQuant::TqK4V2),
        dyadic_sparse: Some(DyadicSparseConfig::new(4)),
        ..Default::default()
    };
    let mut c_seal = model.new_cache_with(sealed_cfg).unwrap();
    let pre_seal: Vec<u32> = (0..(SINK_ROWS + SEAL_ROWS - 1)).map(|i| ((i % 30) + 1) as u32).collect();
    let ps = model.forward(&pre_seal, &mut c_seal, false).unwrap();
    let mut rs = c_seal.arrays();
    rs.push(&ps);
    crate::eval(&rs).unwrap();
    assert!(contiguous_kv_needs_dyadic_seal(&c_seal, 1));
    let slot_seal = make_slot(0, c_seal.into(), SlotLora::default());
    assert!(!contiguous_loop_guard_capture_eligible_with(&model, &slot_seal, false, 4, false, false, true));
    let seal_out = plan_contiguous_graph_step(
        &model, &sched, &mut exec, &[slot_seal], &[0], &[&[9u32]], false, false, None, false,
    )
    .unwrap();
    assert!(matches!(
        seal_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H8DyadicSeal,
            ..
        })
    ));
}

#[test]
fn paged_live_h5_tail_block_h10_cow_sync_bank_gen_and_adapter_bypasses() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let model = tiny_fast_model();
    let sched = make_sched();
    let mut exec = DecodeGraphExecutor::new(2);

    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default()).unwrap();
    let mut seq0 = pool.new_seq();
    let mut seq1 = pool.new_seq();
    // Prime 3 tokens in block_size=4 -> 1 block, len=3 (1 free slot left in block -> steady!).
    let _ = model
        .forward_batch_tokens_paged(&mut pool, &mut [&mut seq0, &mut seq1], &[&[1, 2, 3], &[1, 2, 3]], &[false, false])
        .unwrap();
    assert!(!paged_kv_needs_growth(&pool, &seq0, 1));
    assert!(!paged_kv_needs_cow_prologue(&pool, &seq0, 1));

    // CoW detection: fork seq0 -> last block refcount becomes 2 -> live H10 CoW prologue!
    let seq_cow = seq0.fork().unwrap();
    assert!(paged_kv_needs_cow_prologue(&pool, &seq_cow, 1));
    let cow_slot = make_slot(0, SlotKv::Paged(seq_cow), SlotLora::default());
    assert!(!paged_loop_guard_capture_eligible_with(&model, &pool, &cow_slot, false, 4, false, true));
    let cow_out = plan_paged_graph_step(
        &model, &sched, &mut exec, &pool, &[cow_slot], &[0], &[&[4u32]], false, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(
        cow_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H10CowPrologue,
            ..
        })
    ));

    // Tail-block boundary (`seq.len() % block_size == 0`) triggers live H5 growth!
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq0], &[&[4]], &[false]).unwrap();
    assert_eq!(seq0.len(), 4);
    assert!(paged_kv_needs_growth(&pool, &seq0, 1));
    let grow_slot = make_slot(0, SlotKv::Paged(seq0), SlotLora::default());
    assert!(!paged_loop_guard_capture_eligible_with(&model, &pool, &grow_slot, false, 4, false, true));
    let grow_out = plan_paged_graph_step(
        &model, &sched, &mut exec, &pool, &[grow_slot], &[0], &[&[5u32]], false, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(
        grow_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H5KvGrowth,
            bump_kv_epoch: true,
        })
    ));

    // Legacy non-bank adapter bypasses capture (prevents adapter collision under one CaptureKey)
    // AND disables B=1 LoopGuard capture policy.
    let ad = make_lora_adapter(&model);
    let legacy_lora = SlotLora { adapter: Some(Arc::clone(&ad)), ..Default::default() };
    let legacy_slot = make_slot(0, SlotKv::Paged(seq1), legacy_lora);
    assert!(!paged_loop_guard_capture_eligible_with(&model, &pool, &legacy_slot, false, 4, false, true));
    let legacy_out = plan_paged_graph_step(
        &model, &sched, &mut exec, &pool, &[legacy_slot], &[0], &[&[5u32]], false, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(
        legacy_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            ..
        })
    ));

    // `sync_bank_gen` tracks `LoraBank::bank_generation()` and non-power-of-two packed LoRA
    // (`B=3, bucket=4`) cleanly bypasses capture instead of failing row-count validation!
    assert_eq!(exec.bank_gen(), 0);
    sched.lora.install(vec![LoadedLora::new("a".into(), ad)], vec![1.0]).unwrap();
    let mut s_a = pool.new_seq();
    let mut s_b = pool.new_seq();
    let mut s_c = pool.new_seq();
    let _ = model
        .forward_batch_tokens_paged(
            &mut pool,
            &mut [&mut s_a, &mut s_b, &mut s_c],
            &[&[1, 2], &[1, 2], &[1, 2]],
            &[false, false, false],
        )
        .unwrap();
    let mut three_slots = [
        make_slot(0, SlotKv::Paged(s_a), SlotLora::default()),
        make_slot(1, SlotKv::Paged(s_b), SlotLora::default()),
        make_slot(2, SlotKv::Paged(s_c), SlotLora::default()),
    ];
    let non_pow2 = plan_paged_graph_step(
        &model,
        &sched,
        &mut exec,
        &pool,
        &three_slots,
        &[0, 1, 2],
        &[&[3u32], &[3u32], &[3u32]],
        true,
        false,
        8,
        None,
        false,
    )
    .unwrap();
    assert!(exec.bank_gen() >= 1, "sync_bank_gen must observe updated LoraBank generation");
    assert!(matches!(
        non_pow2,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            ..
        })
    ));

    // Power-of-two (`B=2, bucket=2`) with `dyadic_top_k=8` succeeds with populated CaptureKey!
    let pow2 = plan_paged_graph_step(
        &model,
        &sched,
        &mut exec,
        &pool,
        &three_slots,
        &[0, 1],
        &[&[3u32], &[3u32]],
        false,
        false,
        8,
        None,
        false,
    )
    .unwrap();
    assert!(matches!(
        pow2,
        LiveGraphPlanOutcome::StaticEncoderReady { key, arena_cfg }
            if key.bucket == 2
                && key.loop_depth == 0
                && key.dyadic_cap == 8
                && key.paged_cap == pool.num_blocks()
                && arena_cfg.bucket == 2
                && arena_cfg.total_kv_blocks == pool.num_blocks()
    ));

    // Uniform nonzero `loop_depth` propagates into paged `CaptureKey`, while mixed `loop_depth`
    // across active paged lanes bypasses capture cleanly (`H11RaggedOrUnsupported`).
    three_slots[0].active = Some(make_active_job_with_loop_depth(10, Some(3)));
    three_slots[1].active = Some(make_active_job_with_loop_depth(11, Some(3)));
    let uniform_loop = plan_paged_graph_step(
        &model,
        &sched,
        &mut exec,
        &pool,
        &three_slots,
        &[0, 1],
        &[&[3u32], &[3u32]],
        false,
        false,
        8,
        None,
        false,
    )
    .unwrap();
    assert!(matches!(
        uniform_loop,
        LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 2 && key.loop_depth == 3
    ));

    three_slots[1].active = Some(make_active_job_with_loop_depth(12, Some(5)));
    let mixed_loop = plan_paged_graph_step(
        &model,
        &sched,
        &mut exec,
        &pool,
        &three_slots,
        &[0, 1],
        &[&[3u32], &[3u32]],
        false,
        false,
        8,
        None,
        false,
    )
    .unwrap();
    assert!(matches!(
        mixed_loop,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        })
    ));
}

#[test]
fn loop_guard_stays_eager_when_kernels_present_without_static_encoder_and_paged_loop_depth() {
    use crate::eval::cuda_graph::{
        ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE, cuda_static_scb_decode_encoder_available,
        require_cuda_static_scb_decode_encoder,
    };
    use crate::serve::chat::ThoughtProtocol;
    use crate::serve::loop_guard::{
        LoopGuardConfig, LoopGuardState, ProtocolCloseTokens, graph_capture_decode_ready,
    };

    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(!cuda_static_scb_decode_encoder_available());
    assert_eq!(
        require_cuda_static_scb_decode_encoder().unwrap_err(),
        Error::Unsupported(ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE.into())
    );
    // Even if all 7 CUDA kernel symbols are landed (`kernels_available == true`), absence of the
    // static SCB decode encoder MUST keep `LoopGuard` capture policy disabled (`false`).
    let capture_active =
        graph_capture_decode_ready(true, cuda_static_scb_decode_encoder_available());
    assert!(!capture_active, "LoopGuard must stay eager when static SCB encoder is absent");
    assert!(graph_capture_decode_ready(true, true));

    let model = tiny_fast_model();
    let mut c0 = model.new_cache();
    let p = model.forward(&[1, 2, 3, 4], &mut c0, false).unwrap();
    let mut roots = c0.arrays();
    roots.push(&p);
    crate::eval(&roots).unwrap();
    let slot_contig = make_slot(0, c0.into(), SlotLora::default());
    assert!(
        !contiguous_loop_guard_capture_eligible_with(
            &model,
            &slot_contig,
            false,
            4,
            false,
            false,
            capture_active,
        ),
        "B=1 contiguous LoopGuard must stay eager while static SCB encoder is absent"
    );

    let mut pool = PagedKvPool::for_model(&model, 8, 4, &KvCacheConfig::default()).unwrap();
    let mut s0 = pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[1, 2]], &[false]).unwrap();
    let slot_paged = make_slot(0, SlotKv::Paged(s0), SlotLora::default());
    assert!(
        !paged_loop_guard_capture_eligible_with(
            &model,
            &pool,
            &slot_paged,
            false,
            4,
            false,
            capture_active,
        ),
        "B=1 paged LoopGuard must stay eager while static SCB encoder is absent"
    );

    // Exercise a real B=1 4-token LoopGuard forced close under `capture_active == false`:
    // MUST bulk-drain all 4 tokens eagerly instead of deferring 1-per-step!
    let tok = crate::serve::loop_guard::tests::build_test_tokenizer(
        &["<think>", "</think>", "</s>"],
        &["a", "b", "c", "d", "e", "f", "g", "h"],
    )
    .unwrap();
    let mut guard = LoopGuardState::new(
        LoopGuardConfig { close_ratio: 0.50, ..Default::default() },
        ThoughtProtocol::XmlThink { prefilled_open: true },
        &tok,
        &[2],
        64,
        None,
        None,
    )
    .unwrap();
    guard.set_protocol_tokens_for_test(ProtocolCloseTokens {
        close_seq: vec![4, 5, 6, 7],
        ban_open_ids: vec![3],
        hard_stop_id: Some(2),
    });
    for step in 0..32 {
        let _ = guard.observe_token(5 + (step % 5) as u32, true, true, false);
    }
    assert_eq!(guard.pending_forced_close_len(), 4);
    let drained = guard.close_run_for_decode(32, 32, capture_active);
    assert_eq!(drained, vec![4, 5, 6, 7], "short B=1 close must bulk-drain eagerly when static encoder is absent");
    for &t in &drained {
        assert!(!guard.accept_close(t));
    }
    assert_eq!(guard.pending_forced_close_len(), 0);
}

#[test]
fn graph_planners_fall_back_eagerly_above_max_graph_slots_without_mutating_state() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = MAX_GRAPH_SLOTS + 1;
    let model = tiny_fast_model();
    let sched = make_sched();
    let ad = make_lora_adapter(&model);
    sched.lora.install(vec![LoadedLora::new("a".into(), ad)], vec![1.0]).unwrap();
    let indices: Vec<usize> = (0..N).collect();
    let tok_arrs: Vec<[u32; 1]> = (0..N).map(|i| [((i % 3) + 1) as u32]).collect();
    let tok_slices: Vec<&[u32]> = tok_arrs.iter().map(|t| t.as_slice()).collect();

    // 1. Contiguous planner: establish baseline KV fingerprint + synced bank_gen with 1 steady slot,
    //    then call `plan_contiguous_graph_step` directly with 17 primed slots (`require_live_kernels = false`).
    let mut exec_c = DecodeGraphExecutor::new(1);
    let mut base_c = model.new_cache();
    let bp = model.forward(&[1, 2, 3, 4], &mut base_c, false).unwrap();
    let mut broots = base_c.arrays();
    broots.push(&bp);
    crate::eval(&broots).unwrap();
    let base_slot = make_slot(0, base_c.into(), SlotLora::default());
    let base_out = plan_contiguous_graph_step(
        &model, &sched, &mut exec_c, std::slice::from_ref(&base_slot), &[0], &[&[5u32]], false, false, None, false,
    )
    .unwrap();
    assert!(matches!(base_out, LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 1));
    let c_epoch_before = exec_c.kv_epoch();
    let c_bank_gen_before = exec_c.bank_gen();
    let sched_gen_before = sched.lora.bank_generation();

    let contig_slots: Vec<EngineSlot> = (0..N)
        .map(|i| {
            let mut c = model.new_cache();
            let p = model.forward(&[1, 2, 3, 4], &mut c, false).unwrap();
            let mut roots = c.arrays();
            roots.push(&p);
            crate::eval(&roots).unwrap();
            make_slot(i, c.into(), SlotLora::default())
        })
        .collect();
    let contig_out = plan_contiguous_graph_step(
        &model, &sched, &mut exec_c, &contig_slots, &indices, &tok_slices, false, false, None, false,
    )
    .unwrap();
    assert!(matches!(
        contig_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        })
    ));
    assert_eq!(exec_c.kv_epoch(), c_epoch_before, "17-slot contiguous fallback must not bump kv_epoch");
    assert_eq!(exec_c.bank_gen(), c_bank_gen_before, "17-slot contiguous fallback must not bump bank_gen");
    assert_eq!(sched.lora.bank_generation(), sched_gen_before, "17-slot contiguous fallback must keep bank cold");
    // Re-running the baseline steady slot must observe unchanged KV fingerprint (no epoch bump).
    let base_again = plan_contiguous_graph_step(
        &model, &sched, &mut exec_c, &[base_slot], &[0], &[&[5u32]], false, false, None, false,
    )
    .unwrap();
    assert!(matches!(base_again, LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 1));
    assert_eq!(exec_c.kv_epoch(), c_epoch_before, "17-slot contiguous fallback must not overwrite KV fingerprint");

    // 2. Paged planner: establish baseline fingerprint on a 2-slot pool, then call
    //    `plan_paged_graph_step` directly on an unsplit 17-slot group from a distinct pool
    //    (`group_uses_bank = true`, `require_live_kernels = false`).
    let mut exec_p = DecodeGraphExecutor::new(2);
    let mut base_pool = PagedKvPool::for_model(&model, 8, 4, &KvCacheConfig::default()).unwrap();
    let mut base_seq = base_pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut base_pool, &mut [&mut base_seq], &[&[1, 2]], &[false]).unwrap();
    let base_paged_slot = make_slot(0, SlotKv::Paged(base_seq), SlotLora::default());
    let paged_base_out = plan_paged_graph_step(
        &model, &sched, &mut exec_p, &base_pool, std::slice::from_ref(&base_paged_slot),
        &[0], &[&[3u32]], false, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(paged_base_out, LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 1));
    let p_epoch_before = exec_p.kv_epoch();
    let p_bank_gen_before = exec_p.bank_gen();

    let mut big_pool = PagedKvPool::for_model(&model, 2 * N, 4, &KvCacheConfig::default()).unwrap();
    let paged_slots: Vec<EngineSlot> = (0..N)
        .map(|i| {
            let mut seq = big_pool.new_seq();
            let _ = model.forward_batch_tokens_paged(&mut big_pool, &mut [&mut seq], &[&[1, 2]], &[false]).unwrap();
            make_slot(i, SlotKv::Paged(seq), SlotLora::default())
        })
        .collect();
    let paged_out = plan_paged_graph_step(
        &model, &sched, &mut exec_p, &big_pool, &paged_slots, &indices, &tok_slices,
        true, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(
        paged_out,
        LiveGraphPlanOutcome::Eager(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: false,
        })
    ));
    assert_eq!(exec_p.kv_epoch(), p_epoch_before, "17-slot paged fallback must not bump kv_epoch");
    assert_eq!(exec_p.bank_gen(), p_bank_gen_before, "17-slot paged fallback must not bump bank_gen");
    assert_eq!(sched.lora.bank_generation(), sched_gen_before, "17-slot paged fallback must keep bank cold");
    // Re-running the baseline pool slot must observe unchanged KV fingerprint (no epoch bump).
    let paged_again = plan_paged_graph_step(
        &model, &sched, &mut exec_p, &base_pool, &[base_paged_slot],
        &[0], &[&[3u32]], false, false, 0, None, false,
    )
    .unwrap();
    assert!(matches!(paged_again, LiveGraphPlanOutcome::StaticEncoderReady { key, .. } if key.bucket == 1));
    assert_eq!(exec_p.kv_epoch(), p_epoch_before, "17-slot paged fallback must not overwrite KV fingerprint");

    // 3. Lower-level classifier stays strictly fail-closed at 17 slots.
    let strict_input = DecodeEligibilityInput {
        active_slots: N,
        tokens_per_slot: vec![1; N],
        has_prefill: false,
        has_speculative: false,
        is_dynamic_ntk: false,
        has_dora_or_ia3: false,
        needs_kv_growth: false,
        needs_dyadic_seal: false,
        needs_cow_prologue: false,
        kv_address_changed: false,
        loop_guard_eager_latched: false,
        loop_guard_close_len: 0,
    };
    assert_eq!(
        classify_decode_step(&strict_input).unwrap_err(),
        Error::InvalidArgument("step control: batch size must be in 1..=16".into())
    );
}
