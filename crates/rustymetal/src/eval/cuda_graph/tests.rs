//! CPU killer tests for `CAPTURE_NO_ALLOC`, `DecodeArena`, `CaptureKey` LRU cache & epoch
//! invalidation, `H5`–`H11` boundary classification, dynamic NTK RoPE refusal, non-recyclable
//! backing exclusion from both `POOL` and `PREFILL_SCRATCH`, `DecodeArena::stage_step_control`
//! device-byte staging & quarantine, `LoraBankStep::with_control_array` fixed topology, and
//! `DecodeGraphExecutor` indirect-KV drain-before-retire.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{
    CaptureDecision, CaptureKey, DECODE_GRAPH_CACHE_CAP, DecodeEligibilityInput, DecodeGraphCache,
    DecodeGraphExecutor, GraphBoundaryReason, KvMode, MAX_CAPTURE_FORCED_CLOSE_LEN,
    classify_decode_step, cuda_graph_decode_enabled, forbid_in_capture,
    require_cuda_fast_graph_kernels, validate_rope_for_capture,
};
use crate::alloc::{self, Storage};
use crate::eval::decode_arena::{DecodeArena, DecodeArenaConfig, SCB_WIRE_BYTES};
use crate::lora::{LoraAdapter, LoraBankStep, LoraLayer, LoraMoeBank, Module};
use crate::{Array, Device, Dtype, Error};
use kernels::metal::cuda::{ERR_CAPTURE_DYNAMIC_NTK, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC};
use kernels::metal::{HostMem, ResourceOptions, enter_capture_no_alloc};
use kernels::step_control::{MODALITY_ALL, SLOT_ACTIVE, StepControlBlock};
use reference::rope::Scaling;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn sample_key(bucket: usize, kv_epoch: u64, bank_gen: u64, loop_depth: u32) -> CaptureKey {
    CaptureKey {
        model_id: 42,
        bucket,
        loop_depth,
        kv_mode: KvMode::Paged,
        bank_gen,
        lora_topology_hash: 0x1234,
        kv_epoch,
        paged_cap: 256,
        dyadic_cap: 64,
    }
}

fn small_arena_cfg(bucket: usize, total_kv_blocks: usize) -> DecodeArenaConfig {
    DecodeArenaConfig {
        bucket,
        hidden_size: 32,
        vocab_size: 64,
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 16,
        max_blocks_per_slot: 4,
        total_kv_blocks,
        split_k_max: 2,
        dyadic_cap: 8,
        lora_scratch_bytes: 256,
    }
}

#[test]
fn capture_no_alloc_refuses_every_entry_before_side_effects() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut pre_storage = Storage::alloc(64).unwrap();
    let host_mem = HostMem::zeroed(64).unwrap();
    let host_mem_2 = HostMem::zeroed(64).unwrap();
    let mut shared_mem = HostMem::zeroed(64).unwrap();
    shared_mem.protect_read_only().unwrap();
    let shared_arc = Arc::new(shared_mem);
    let dev = &crate::context().unwrap().device;

    let alloc_calls_before = alloc::local_alloc_calls();
    let from_calls_before = Array::local_from_calls();

    {
        let _guard = enter_capture_no_alloc();
        let expected = Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into());

        assert_eq!(Storage::alloc(64).unwrap_err(), expected);
        assert_eq!(Storage::alloc_unpooled(64).unwrap_err(), expected);
        assert_eq!(Storage::alloc_prefill_scratch(64).unwrap_err(), expected);
        assert_eq!(Storage::from_host_mem(host_mem).unwrap_err(), expected);
        assert_eq!(Storage::from_shared_host_mem(Arc::clone(&shared_arc)).unwrap_err(), expected);
        assert_eq!(Array::from_slice(&[1.0f32], &[1], Device::Gpu).unwrap_err(), expected);
        assert_eq!(
            Array::from_bits16(&[0x3c00u16], &[1], Dtype::F16, Device::Gpu).unwrap_err(),
            expected
        );
        assert_eq!(Array::from_indices(&[0u32], &[1], Device::Gpu).unwrap_err(), expected);
        assert_eq!(Array::from_host_mem(host_mem_2, &[1], Device::Gpu).unwrap_err(), expected);
        assert_eq!(dev.new_buffer(64, ResourceOptions::SHARED).unwrap_err(), expected);
        assert_eq!(pre_storage.read_bytes(0, 4).unwrap_err(), expected);
        assert_eq!(pre_storage.write(0, &[1u8; 4]).unwrap_err(), expected);
        assert_eq!(forbid_in_capture().unwrap_err(), expected);
    }

    assert_eq!(alloc::local_alloc_calls(), alloc_calls_before);
    assert_eq!(Array::local_from_calls(), from_calls_before);
    assert!(pre_storage.write(0, &[7u8; 4]).is_ok());
    assert_eq!(pre_storage.read_bytes(0, 4).unwrap(), [7u8; 4]);
}

#[test]
fn invalid_batch_and_arena_extent_overflow_refuse_before_capture() {
    let expected = Error::InvalidArgument("step control: batch size must be in 1..=16".into());
    for bad in [0usize, 17, 32] {
        let cfg = small_arena_cfg(bad, 0);
        assert_eq!(cfg.validate().unwrap_err(), expected);
        let input = DecodeEligibilityInput {
            active_slots: bad,
            tokens_per_slot: vec![1; bad],
            ..Default::default()
        };
        assert_eq!(classify_decode_step(&input).unwrap_err(), expected);
    }

    // Checked extent arithmetic rejects overflowing configs BEFORE any allocation.
    let overflow_cases = [
        DecodeArenaConfig { max_blocks_per_slot: usize::MAX, ..small_arena_cfg(2, 0) },
        DecodeArenaConfig { head_dim: usize::MAX, ..small_arena_cfg(2, 0) },
        DecodeArenaConfig { dyadic_cap: usize::MAX, ..small_arena_cfg(2, 0) },
        DecodeArenaConfig { num_layers: usize::MAX, ..small_arena_cfg(2, 0) },
        DecodeArenaConfig { lora_scratch_bytes: usize::MAX, ..small_arena_cfg(2, 0) },
    ];
    for cfg in overflow_cases {
        assert!(matches!(cfg.validate(), Err(Error::Allocation { .. })));
    }
}

#[test]
fn dynamic_ntk_refuses_capture_and_uses_eager_decode() {
    let dyn_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 8192.0 };
    assert_eq!(
        validate_rope_for_capture(&dyn_scaling).unwrap_err(),
        Error::Unsupported(ERR_CAPTURE_DYNAMIC_NTK.into())
    );
    assert!(validate_rope_for_capture(&Scaling::None).is_ok());
    assert!(validate_rope_for_capture(&Scaling::Linear { factor: 2.0 }).is_ok());

    let input = DecodeEligibilityInput {
        active_slots: 2,
        tokens_per_slot: vec![1, 1],
        is_dynamic_ntk: true,
        ..Default::default()
    };
    assert_eq!(
        classify_decode_step(&input).unwrap(),
        CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::DynamicNtkRope,
            bump_kv_epoch: false,
        }
    );
}

#[test]
fn captured_backing_is_never_reissued_by_pool_or_prefill_cache() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0);

    let pooled = Storage::alloc(16 * 1024).unwrap();
    pooled.mark_non_recyclable();
    assert!(pooled.is_non_recyclable());
    drop(pooled);
    assert_eq!(alloc::cached_bytes(), 0, "non-recyclable pooled backing must NEVER return to POOL");

    let scratch = Storage::alloc_prefill_scratch(32 * 1024).unwrap();
    scratch.mark_non_recyclable();
    drop(scratch);
    assert_eq!(
        alloc::cached_bytes(),
        0,
        "non-recyclable prefill scratch must NEVER return to PREFILL_SCRATCH"
    );

    let mut arena = DecodeArena::new(small_arena_cfg(2, 16), Device::Gpu).unwrap();
    let kv_target = Arc::new(Storage::alloc(16 * 1024).unwrap());
    let _fp1 = arena.enroll_kv_targets(vec![Arc::clone(&kv_target)]).unwrap();
    assert!(kv_target.is_non_recyclable());
    arena.seal_non_recyclable();
    assert!(arena.d_scb.is_non_recyclable());
    assert!(arena.lora_scratch.as_ref().unwrap().is_non_recyclable());
    drop(kv_target);
    drop(arena);
    assert_eq!(
        alloc::cached_bytes(),
        0,
        "sealed arena and enrolled indirect KV targets must NEVER enter pool on drop"
    );
}

#[test]
fn capture_key_lru_eviction_drains_and_epochs_only_change_on_address_change() {
    let retired = Arc::new(AtomicUsize::new(0));
    let mut cache: DecodeGraphCache<u64> = DecodeGraphCache::new();
    assert_eq!(DECODE_GRAPH_CACHE_CAP, 8);

    for i in 0..8u64 {
        let key = sample_key(2, i, 0, 0);
        assert!(cache.get_or_retire_stale(key, 1000 + i, |_| {}).is_none());
        cache.insert(key, 1000 + i, i, |_| {
            retired.fetch_add(1, Ordering::SeqCst);
        });
    }
    assert_eq!(cache.len(), 8);
    assert_eq!(cache.stats().misses, 8);
    assert_eq!(cache.stats().evictions, 0);

    assert_eq!(cache.get_or_retire_stale(sample_key(2, 0, 0, 0), 1000, |_| {}), Some(&0));
    assert_eq!(cache.stats().hits, 1);

    let mut evicted_ids = Vec::new();
    cache.insert(sample_key(4, 0, 0, 0), 2000, 99, |id| evicted_ids.push(id));
    assert_eq!(evicted_ids, [1]);
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.len(), 8);

    let mut recaptured_ids = Vec::new();
    assert!(cache.get_or_retire_stale(sample_key(2, 0, 0, 0), 9999, |id| recaptured_ids.push(id)).is_none());
    assert_eq!(recaptured_ids, [0]);
    assert_eq!(cache.stats().recaptures, 1);

    let stable_seal = DecodeEligibilityInput {
        active_slots: 2,
        tokens_per_slot: vec![1, 1],
        needs_dyadic_seal: true,
        kv_address_changed: false,
        ..Default::default()
    };
    assert_eq!(
        classify_decode_step(&stable_seal).unwrap(),
        CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H8DyadicSeal,
            bump_kv_epoch: false,
        }
    );
    let growing_cow = DecodeEligibilityInput {
        active_slots: 2,
        tokens_per_slot: vec![1, 1],
        needs_cow_prologue: true,
        kv_address_changed: true,
        ..Default::default()
    };
    assert_eq!(
        classify_decode_step(&growing_cow).unwrap(),
        CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H10CowPrologue,
            bump_kv_epoch: true,
        }
    );

    let mut retired_epoch = Vec::new();
    let removed = cache.retire_stale_kv_epoch(42, 7, |id| retired_epoch.push(id));
    assert!(removed >= 6);
    assert_eq!(retired_epoch.len(), removed);
}

#[test]
fn capture_boundaries_and_canonical_padding_validation() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MAX_CAPTURE_FORCED_CLOSE_LEN, 8);
    let cases = [
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], needs_kv_growth: true, ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H5KvGrowth, bump_kv_epoch: true },
        ),
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], needs_dyadic_seal: true, ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H8DyadicSeal, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], needs_cow_prologue: true, ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H10CowPrologue, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 3], ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H11RaggedOrUnsupported, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], has_dora_or_ia3: true, ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H11RaggedOrUnsupported, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], loop_guard_close_len: 9, ..Default::default() },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::LoopGuardLongClose, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput { active_slots: 3, tokens_per_slot: vec![1, 1, 1], ..Default::default() },
            CaptureDecision::Captured { bucket: 4 },
        ),
    ];
    for (input, expected) in cases {
        assert_eq!(classify_decode_step(&input).unwrap(), expected);
    }

    // Padded lane validation rejects ANY non-zero slot_flags bit AND out-of-range sink block.
    let mut arena = DecodeArena::new(small_arena_cfg(4, 100), Device::Gpu).unwrap();
    let mut scb = StepControlBlock::new(3, 99).unwrap();
    assert!(arena.stage_step_control(&scb, 99).is_ok());

    // Out-of-capacity sink block rejected against `total_kv_blocks = 100`.
    assert!(arena.validate_step_control(&scb, 100).is_err());

    // Non-active bit set in padded lane slot_flags must be rejected (canonical 0 required).
    scb.slots[3].slot_flags = 1 << 4;
    assert!(arena.validate_step_control(&scb, 99).is_err());
    scb.slots[3].slot_flags = SLOT_ACTIVE;
    assert!(arena.validate_step_control(&scb, 99).is_err());

    scb.slots[3].slot_flags = 0;
    scb.slots[3].paged_write_block = 7;
    assert!(arena.validate_step_control(&scb, 99).is_err());
}

#[test]
fn stage_step_control_updates_device_bytes_reuses_slots_and_quarantines_failures() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut arena = DecodeArena::new(small_arena_cfg(2, 64), Device::Gpu).unwrap();

    let mut waits = Vec::new();
    let mut records = Vec::new();
    for step in 0..3u32 {
        let mut scb = StepControlBlock::new(2, 63).unwrap();
        scb.slots[0].token_id = 100 + step;
        scb.slots[1].position = 200 + step;
        let (slot_idx, wire) = arena
            .stage_step_control_with_hooks(
                &scb,
                63,
                |s| {
                    waits.push((step, s));
                    Ok(())
                },
                |s| {
                    records.push((step, s));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(slot_idx, (step as usize) % 2);
        // Verify actual device `d_scb` storage reflects the newly staged control bytes!
        let dev_bytes = arena.d_scb.read_bytes(0, SCB_WIRE_BYTES).unwrap();
        assert_eq!(dev_bytes.as_slice(), wire.as_slice());
        let decoded = StepControlBlock::from_bytes(&dev_bytes.try_into().unwrap());
        assert_eq!(decoded.slots[0].token_id, 100 + step);
        assert_eq!(decoded.slots[1].position, 200 + step);
    }
    // 3rd tick (step=2) waited on slot 0 before reusing it!
    assert_eq!(waits, [(2, 0)]);
    assert_eq!(records, [(0, 0), (1, 1), (2, 0)]);

    // Inject H2D copy failure on next slot (slot 1) -> quarantines slot 1; slot 0 stays usable!
    let scb_ok = StepControlBlock::new(2, 63).unwrap();
    let copy_err = arena.stage_step_control_with_full_hooks(
        &scb_ok,
        63,
        &mut |_| Ok(()),
        &mut |_| Err(Error::Internal("injected H2D copy failure".into())),
        &mut |_| Ok(()),
    );
    assert!(copy_err.is_err());
    assert!(arena.scb_two_slot_state().slot(1).quarantined);
    assert!(!arena.scb_two_slot_state().slot(0).quarantined);

    // Next step routes around quarantined slot 1 onto slot 0, then record failure quarantines slot 0!
    let rec_err = arena.stage_step_control_with_full_hooks(
        &scb_ok,
        63,
        &mut |_| Ok(()),
        &mut |_| Ok(()),
        &mut |_| Err(Error::Internal("injected event record failure".into())),
    );
    assert!(rec_err.is_err());
    assert!(arena.scb_two_slot_state().slot(0).quarantined);
    assert!(arena.stage_step_control(&scb_ok, 63).is_err());
}

#[test]
fn lora_with_control_array_validates_shape_and_preserves_fixed_bucket_topology() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut arena = DecodeArena::new(small_arena_cfg(2, 0), Device::Cpu).unwrap();

    // Build a 1-layer 1-head bank.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nanbeige_tiny/model.gguf");
    let model = crate::gguf::Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let mut layers: Vec<[Option<LoraLayer>; Module::COUNT]> =
        (0..model.layers.len()).map(|_| Default::default()).collect();
    layers[0][Module::Q.index()] = Some(LoraLayer::new(
        Array::from_slice(&[0.5, -0.25], &[1, 2], Device::Cpu).unwrap(),
        Array::from_slice(&[0.25, 0.5], &[2, 1], Device::Cpu).unwrap(),
        1.0,
    ));
    let head = LoraAdapter::from_lowrank_layers(&model, layers);
    let bank = Arc::new(LoraMoeBank::pack_slots(&[Some(&head)], Dtype::F32, Device::Cpu).unwrap());
    assert_ne!(bank.topology_hash(), 0);

    // Wrong dtype or shape on control array is rejected.
    let bad_dtype = Array::from_slice(&vec![0.0; SCB_WIRE_BYTES / 4], &[SCB_WIRE_BYTES / 4], Device::Cpu).unwrap();
    let bad_shape = Array::from_indices(&[0u32; 8], &[8], Device::Cpu).unwrap();
    let scb_zero = StepControlBlock::new(1, 0).unwrap(); // 1 active slot in bucket=1 (or test bucket=2 below)
    assert!(LoraBankStep::with_control_array(Arc::clone(&bank), scb_zero, bad_dtype).is_err());
    assert!(LoraBankStep::with_control_array(Arc::clone(&bank), scb_zero, bad_shape).is_err());

    // Fixed bucket topology (`bucket_slots=2`, `active_slots=1`, zero route gain!) STILL keeps
    // `has(0, Module::Q) == true` (no per-tick elision), while SCB masking preserves base bits.
    let mut scb = StepControlBlock::new(2, 0).unwrap();
    scb.active_slots = 1;
    scb.slots[1].slot_flags = 0;
    scb.head_modality_mask[0] = MODALITY_ALL;
    scb.slots[0].set_lora_heads(&[(0, 0.0)]).unwrap();
    arena.stage_step_control(&scb, 0).unwrap();
    let step = LoraBankStep::with_control_array(
        Arc::clone(&bank),
        scb,
        arena.d_scb_array.clone(),
    )
    .unwrap();
    assert!(step.has(0, Module::Q), "captured fixed topology must not elide on zero route gain");
    let x = Array::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    let base = Array::from_slice(&[0.5, -0.5, 0.25, -0.25], &[2, 2], Device::Cpu).unwrap();
    let out = step.adapt(0, Module::Q, &x, base.clone()).unwrap();
    assert_eq!(out.to_bits().unwrap(), base.to_bits().unwrap());

    // Production executor returns CaptureDisabled when Fast CUDA kernels are absent,
    // and forced executor fails closed with Error::Unsupported.
    {
        let _guard = crate::eval::decode_arena::ArenaLoraScratchGuard::enter_opt(
            arena.lora_scratch.clone(),
        );
        assert!(crate::eval::decode_arena::active_lora_scratch(128).is_some());
    }
    assert!(crate::eval::decode_arena::active_lora_scratch(128).is_none());

    let mut prod_exec = DecodeGraphExecutor::new(7);
    assert!(!cuda_graph_decode_enabled());
    assert!(matches!(require_cuda_fast_graph_kernels(), Err(Error::Unsupported(_))));
    let elig = DecodeEligibilityInput { active_slots: 2, tokens_per_slot: vec![1, 1], ..Default::default() };
    assert_eq!(
        prod_exec.plan_tick(&elig).unwrap(),
        CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::CaptureDisabled,
            bump_kv_epoch: false,
        }
    );
    let mut forced_exec = DecodeGraphExecutor::new_forced(7);
    assert!(matches!(forced_exec.plan_tick(&elig), Err(Error::Unsupported(_))));
}

#[test]
fn stage_step_control_real_three_steps_updates_device_bytes_and_reuses_slot_zero() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut arena = DecodeArena::new(small_arena_cfg(2, 64), Device::Gpu).unwrap();
    let d_scb_ptr = Arc::as_ptr(&arena.d_scb);

    for step in 0..3u32 {
        let mut scb = StepControlBlock::new(2, 63).unwrap();
        scb.slots[0].token_id = 300 + step;
        scb.slots[1].position = 400 + step;
        let (slot_idx, wire) = arena.stage_step_control(&scb, 63).unwrap();
        assert_eq!(slot_idx, (step as usize) % 2, "step {step} must alternate slots 0, 1, 0");
        assert_eq!(Arc::as_ptr(&arena.d_scb), d_scb_ptr, "d_scb must stay at fixed address");

        let dev_bytes = arena.d_scb.read_bytes(0, SCB_WIRE_BYTES).unwrap();
        assert_eq!(dev_bytes.as_slice(), wire.as_slice());
        let decoded = StepControlBlock::from_bytes(&dev_bytes.try_into().unwrap());
        assert_eq!(decoded.slots[0].token_id, 300 + step);
        assert_eq!(decoded.slots[1].position, 400 + step);

        // `d_scb_array` view must remain bound to the same updated `d_scb` backing!
        let arr_words = arena.d_scb_array.to_bits().unwrap();
        let arr_bytes: Vec<u8> = arr_words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(arr_bytes.as_slice(), wire.as_slice());
    }
    assert!(arena.scb_two_slot_state().slot(0).in_flight);
    assert!(arena.scb_two_slot_state().slot(1).in_flight);
}

#[test]
fn prepared_capture_ops_phase_a_refuses_unsupported_and_phase_b_encodes_zero_alloc_bit_exact() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = crate::context().unwrap();
    let arena = DecodeArena::new(small_arena_cfg(2, 0), Device::Gpu).unwrap();

    // 1. Phase A explicitly refuses unsupported primitives (zero silent `_ => {}` wildcard).
    let lhs = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], Device::Gpu).unwrap();
    let rhs = Array::from_slice(&[0.5f32, -0.5, 1.0, 2.0], &[2, 2], Device::Gpu).unwrap();
    let matmul_node = lhs.try_matmul(&rhs).unwrap();
    let err = crate::eval::graph_capture_ops::prepare_capture_plan(ctx, &[&matmul_node], &arena)
        .err()
        .expect("unsupported Prim::Matmul must fail closed in Phase A");
    assert!(
        matches!(err, Error::Unsupported(ref msg) if msg.contains("unsupported for zero-alloc graph capture")),
        "unexpected Phase A error: {err:?}"
    );

    // 2. Build a multi-op graph exercising supported zero-alloc capture primitives:
    //    Cast (F16->F32) -> Binary -> Unary -> Copy (transposed contiguous) -> SwiGlu -> RmsNorm -> Softmax -> Compare -> Where -> Reduce.
    let x_f16 = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let bias = Array::from_slice(&[0.25f32, -0.5, 0.75, 1.0, -0.25, 0.5, -0.75, 0.25], &[2, 4], Device::Gpu).unwrap();
    let bias_t = bias.try_t().unwrap().try_contiguous().unwrap();
    let w_norm = Array::from_slice(&[1.0f32, 1.25], &[2], Device::Gpu).unwrap();
    let thresh = Array::from_slice(&[0.4f32; 8], &[4, 2], Device::Gpu).unwrap();
    let alt = Array::from_slice(&[0.125f32; 8], &[4, 2], Device::Gpu).unwrap();
    crate::eval(&[&x_f16, &bias, &bias_t, &w_norm, &thresh, &alt]).unwrap();

    let build_graph = || -> Array {
        let xf = x_f16.try_astype(Dtype::F32).unwrap();
        let added = (&xf + &bias).try_neg().unwrap();
        let copied = added.try_t().unwrap().try_contiguous().unwrap();
        let gate = Array::try_swiglu(&copied, &bias_t).unwrap();
        let normed = gate.try_rms_norm(&w_norm, 1e-5).unwrap();
        let probs = normed.try_softmax(-1).unwrap();
        let mask = probs.try_compare(&thresh, reference::elementwise::CompareOp::Gt).unwrap();
        let sel = Array::try_where(&mask, &probs, &alt).unwrap();
        sel.try_sum(-1).unwrap()
    };

    // Compute eager reference FIRST.
    let eager_root = build_graph();
    let eager_bits = eager_root.to_bits().unwrap();

    // Phase A (outside CAPTURE_NO_ALLOC): pre-resolve all pipelines, params, and outputs.
    let cap_root = build_graph();
    let (prepared_ops, output_storages) =
        crate::eval::graph_capture_ops::prepare_capture_plan(ctx, &[&cap_root], &arena).unwrap();
    assert_eq!(prepared_ops.len(), 10, "expected 10 prepared ops across all 10 primitives");

    // Phase B (inside CAPTURE_NO_ALLOC): zero Rust heap allocations (`test_alloc::requested_bytes`),
    // zero Storage allocs, zero Array::from_* calls, and zero Context::pipeline lookups!
    let alloc_before = alloc::local_alloc_calls();
    let from_before = Array::local_from_calls();
    let open = crate::eval::schedule::OpenBatch::new_for_capture(ctx).unwrap();
    let (total_encoded, requested) = kernels::metal::test_alloc::requested_bytes(|| {
        let _no_alloc = enter_capture_no_alloc();
        let mut total_encoded = 0usize;
        for op in &prepared_ops {
            let enc = open.node_encoder_for_capture().unwrap();
            let claimed = op.encode_phase_b(&enc);
            assert_eq!(enc.dispatch_count(), claimed);
            total_encoded += claimed;
        }
        total_encoded
    });
    assert_eq!(total_encoded, 10);
    assert_eq!(requested, 0, "Phase B must perform 0 bytes of Rust heap allocation");
    assert_eq!(alloc::local_alloc_calls(), alloc_before, "Phase B must perform 0 Storage allocs");
    assert_eq!(Array::local_from_calls(), from_before, "Phase B must perform 0 Array::from_* calls");

    // Commit & wait on Metal/GPU and verify 0-ULP bit-exact parity against eager `eval`!
    open.finish_capture_and_wait_for_test().unwrap();
    let cap_bytes = output_storages[0].read_bytes(0, eager_bits.len() * size_of::<u32>()).unwrap();
    let cap_bits: Vec<u32> = cap_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(cap_bits, eager_bits, "Phase A/B PreparedCaptureOp output must match eager 0-ULP");
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires 1-GPU Linux CUDA runner"]
fn cuda_stage_step_control_on_queue_three_steps_and_fault_quarantine() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = crate::context().unwrap();
    let mut arena = DecodeArena::new(small_arena_cfg(2, 64), Device::Gpu).unwrap();

    // 3 real steps on `ctx.queue` exercising real H2D DMA + copy_done event wait/record + slot-0 reuse.
    for step in 0..3u32 {
        let mut scb = StepControlBlock::new(2, 63).unwrap();
        scb.slots[0].token_id = 700 + step;
        scb.slots[1].position = 800 + step;
        let (slot_idx, wire) = arena.stage_step_control_on_queue(&scb, 63, &ctx.queue).unwrap();
        assert_eq!(slot_idx, (step as usize) % 2);
        ctx.queue.synchronize().unwrap();
        let dev_bytes = arena.d_scb.read_bytes(0, SCB_WIRE_BYTES).unwrap();
        assert_eq!(dev_bytes.as_slice(), wire.as_slice());
    }

    // Fault quarantine around the exact same `stage_step_control_on_queue_inner` submission body.
    let scb = StepControlBlock::new(2, 63).unwrap();
    assert!(arena.stage_step_control_on_queue_inner(&scb, 63, &ctx.queue, true, false).is_err());
    assert!(arena.scb_two_slot_state().slot(1).quarantined);
    assert!(!arena.scb_two_slot_state().slot(0).quarantined);

    assert!(arena.stage_step_control_on_queue_inner(&scb, 63, &ctx.queue, false, true).is_err());
    assert!(arena.scb_two_slot_state().slot(0).quarantined);
    assert!(arena.stage_step_control_on_queue(&scb, 63, &ctx.queue).is_err());
}
