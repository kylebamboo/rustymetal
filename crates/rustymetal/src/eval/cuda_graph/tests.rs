//! CPU killer tests for `CAPTURE_NO_ALLOC`, `DecodeArena`, `CaptureKey` LRU cache & epoch
//! invalidation, `H5`–`H11` boundary classification, dynamic NTK RoPE refusal, and non-recyclable
//! backing exclusion from both `POOL` and `PREFILL_SCRATCH`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{
    CaptureDecision, CaptureKey, DECODE_GRAPH_CACHE_CAP, DecodeEligibilityInput, DecodeGraphCache,
    GraphBoundaryReason, KvMode, classify_decode_step, forbid_in_capture,
    validate_rope_for_capture,
};
use crate::alloc::{self, Storage};
use crate::eval::decode_arena::{DecodeArena, DecodeArenaConfig};
use crate::{Array, Device, Dtype, Error};
use kernels::metal::cuda::{ERR_CAPTURE_DYNAMIC_NTK, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC};
use kernels::metal::{HostMem, ResourceOptions, enter_capture_no_alloc};
use kernels::step_control::{SLOT_ACTIVE, StepControlBlock};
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
        kv_epoch,
        paged_cap: 256,
        dyadic_cap: 64,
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

    let live_before = alloc::live_buffers();
    let live_bytes_before = alloc::live_bytes();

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

    assert_eq!(alloc::live_buffers(), live_before);
    assert_eq!(alloc::live_bytes(), live_bytes_before);
    // Normal operations succeed again once guard drops.
    assert!(pre_storage.write(0, &[7u8; 4]).is_ok());
    assert_eq!(pre_storage.read_bytes(0, 4).unwrap(), [7u8; 4]);
}

#[test]
fn invalid_batch_refuses_before_capture() {
    let expected = Error::InvalidArgument("step control: batch size must be in 1..=16".into());
    for bad in [0usize, 17, 32] {
        let cfg = DecodeArenaConfig {
            bucket: bad,
            hidden_size: 64,
            vocab_size: 128,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            max_blocks_per_slot: 4,
            split_k_max: 2,
            dyadic_cap: 16,
            lora_scratch_bytes: 0,
        };
        assert_eq!(cfg.validate().unwrap_err(), expected);
        let input = DecodeEligibilityInput {
            active_slots: bad,
            tokens_per_slot: vec![1; bad],
            ..Default::default()
        };
        assert_eq!(classify_decode_step(&input).unwrap_err(), expected);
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

    // 1. Pooled storage marked non-recyclable (as when bound into a captured graph) skips POOL.put.
    let pooled = Storage::alloc(16 * 1024).unwrap();
    pooled.mark_non_recyclable();
    assert!(pooled.is_non_recyclable());
    drop(pooled);
    assert_eq!(
        alloc::cached_bytes(),
        0,
        "non-recyclable pooled backing must NEVER return to POOL"
    );

    // 2. Prefill-scratch storage marked non-recyclable skips PREFILL_SCRATCH cache.
    let scratch = Storage::alloc_prefill_scratch(32 * 1024).unwrap();
    scratch.mark_non_recyclable();
    drop(scratch);
    assert_eq!(
        alloc::cached_bytes(),
        0,
        "non-recyclable prefill scratch must NEVER return to PREFILL_SCRATCH"
    );

    // 3. Indirect KV targets enrolled via DecodeArena are permanently marked non-recyclable.
    let cfg = DecodeArenaConfig {
        bucket: 2,
        hidden_size: 32,
        vocab_size: 64,
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 16,
        max_blocks_per_slot: 4,
        split_k_max: 2,
        dyadic_cap: 8,
        lora_scratch_bytes: 256,
    };
    let mut arena = DecodeArena::new(cfg, Device::Gpu).unwrap();
    let kv_target = Arc::new(Storage::alloc(16 * 1024).unwrap());
    let fp1 = arena.enroll_kv_targets(vec![Arc::clone(&kv_target)]).unwrap();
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
    let _ = fp1;
}

#[test]
fn capture_key_lru_eviction_drains_and_epochs_only_change_on_address_change() {
    let retired = Arc::new(AtomicUsize::new(0));
    let mut cache: DecodeGraphCache<u64> = DecodeGraphCache::new();
    assert_eq!(DECODE_GRAPH_CACHE_CAP, 8);

    // Fill all 8 LRU slots.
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

    // Hit key 0 so key 1 becomes the LRU victim.
    assert_eq!(cache.get_or_retire_stale(sample_key(2, 0, 0, 0), 1000, |_| {}), Some(&0));
    assert_eq!(cache.stats().hits, 1);

    // Insert 9th entry -> evicts key 1 via drain/retire hook.
    let mut evicted_ids = Vec::new();
    let k9 = sample_key(4, 0, 0, 0);
    cache.insert(k9, 2000, 99, |id| evicted_ids.push(id));
    assert_eq!(evicted_ids, [1]);
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.len(), 8);

    // Address-identity change on matching key triggers recapture + retirement of old exec.
    let mut recaptured_ids = Vec::new();
    assert!(cache.get_or_retire_stale(sample_key(2, 0, 0, 0), 9999, |id| recaptured_ids.push(id)).is_none());
    assert_eq!(recaptured_ids, [0]);
    assert_eq!(cache.stats().recaptures, 1);

    // Stable seal / stable-base CoW keep `bump_kv_epoch == false`; capacity/address change sets `true`.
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

    // Retiring stale kv_epoch drains all entries for older epochs.
    let mut retired_epoch = Vec::new();
    let removed = cache.retire_stale_kv_epoch(42, 7, |id| retired_epoch.push(id));
    assert!(removed >= 6);
    assert_eq!(retired_epoch.len(), removed);
}

#[test]
fn capture_boundaries_use_uncaptured_decode() {
    let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let cases = [
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 1],
                needs_kv_growth: true,
                ..Default::default()
            },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H5KvGrowth, bump_kv_epoch: true },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 1],
                needs_dyadic_seal: true,
                ..Default::default()
            },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H8DyadicSeal, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 1],
                needs_cow_prologue: true,
                ..Default::default()
            },
            CaptureDecision::Uncaptured { reason: GraphBoundaryReason::H10CowPrologue, bump_kv_epoch: false },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 3],
                ..Default::default()
            },
            CaptureDecision::Uncaptured {
                reason: GraphBoundaryReason::H11RaggedOrUnsupported,
                bump_kv_epoch: false,
            },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 1],
                has_dora_or_ia3: true,
                ..Default::default()
            },
            CaptureDecision::Uncaptured {
                reason: GraphBoundaryReason::H11RaggedOrUnsupported,
                bump_kv_epoch: false,
            },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 2,
                tokens_per_slot: vec![1, 1],
                loop_guard_close_len: 9,
                ..Default::default()
            },
            CaptureDecision::Uncaptured {
                reason: GraphBoundaryReason::LoopGuardLongClose,
                bump_kv_epoch: false,
            },
        ),
        (
            DecodeEligibilityInput {
                active_slots: 3,
                tokens_per_slot: vec![1, 1, 1],
                ..Default::default()
            },
            CaptureDecision::Captured { bucket: 4 },
        ),
    ];
    for (input, expected) in cases {
        assert_eq!(classify_decode_step(&input).unwrap(), expected);
    }

    // Padded lane validation rejects active padded lanes or wrong sink block.
    let cfg = DecodeArenaConfig {
        bucket: 4,
        hidden_size: 16,
        vocab_size: 32,
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 16,
        max_blocks_per_slot: 4,
        split_k_max: 2,
        dyadic_cap: 8,
        lora_scratch_bytes: 0,
    };
    let mut arena = DecodeArena::new(cfg, Device::Gpu).unwrap();
    let mut scb = StepControlBlock::new(3, 99).unwrap();
    assert!(arena.stage_step_control(&scb, 99).is_ok());

    scb.slots[3].slot_flags = SLOT_ACTIVE;
    assert!(arena.validate_step_control(&scb, 99).is_err());

    scb.slots[3].slot_flags = 0;
    scb.slots[3].paged_write_block = 7;
    assert!(arena.validate_step_control(&scb, 99).is_err());
}
