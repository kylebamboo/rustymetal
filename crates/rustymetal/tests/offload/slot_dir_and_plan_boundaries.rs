//! MoE slot transactions, checked planner budgets, and GGUF file-backed extent validation.

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, Gguf, Value, parse_header};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::moe_store::{
    ComponentRole, ComponentSource, ComponentSpec, HostSharedComponentPlanes, LookaheadTarget,
    METAL_BUFFER_OFFSET_ALIGN, MoeStoreError, MoeTopologyKind, PhysicalMoeLayerDesc,
    PoolHardwareCaps, SharedComponentPlanes, build_logical_schedule, carve_and_load_misses_lba,
    partition_moe_layers, resolve_lookahead_target,
};
use rustymetal::offload::cli::{
    parse_offload_flag, validate_cli_combinations, validate_serve_budget_flags,
};
use rustymetal::offload::{
    APPLE_VM_PAGE_BYTES, ExpertKey, ModelMemoryFootprint, MoeSlotDirectory, OffloadOptions,
    OffloadPlan, OffloadPlanError, OffloadWeightFormat, PreflightMemoryLimits, SlotPoolError,
    plan_auto_offload,
};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::preflight::OffloadMemory;
use rustymetal::{Device, Dtype, Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::sync::Arc;

fn limits(budget: u64, margin: u64) -> PreflightMemoryLimits {
    PreflightMemoryLimits {
        metal_working_set_budget_bytes: budget,
        system_free_ram_bytes: u64::MAX,
        safety_margin_bytes: margin,
    }
}

fn footprint() -> ModelMemoryFootprint {
    ModelMemoryFootprint {
        fixed_backbone_bytes: 10_000,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 1024,
        engram_table_bytes: 0,
        moe_layers: 0,
        experts_per_layer: 0,
        top_k_per_token: 0,
        bytes_per_expert: 0,
        max_layer_bytes: 2048,
    }
}

#[test]
fn planner_checks_exact_budget_floors_and_page_rounded_stride() {
    let dense = footprint();
    let margin = 200;
    for budget in [0, margin - 1, margin, margin + 5120 - 1] {
        assert_eq!(
            plan_auto_offload(&dense, &limits(budget, margin)),
            Err(OffloadPlanError::BudgetTooSmallForDoubleBuffer {
                required: 5120,
                budget: budget.saturating_sub(margin),
            })
        );
    }
    assert_eq!(
        plan_auto_offload(&dense, &limits(margin + 5120, margin)),
        Ok(OffloadPlan::SequentialLayerDoubleBuffer {
            staging_buffer_bytes: 4096
        })
    );
    assert_eq!(
        plan_auto_offload(&dense, &limits(margin + 11_024, margin)),
        Ok(OffloadPlan::AllResident)
    );

    let engram = ModelMemoryFootprint {
        engram_table_bytes: 3 * APPLE_VM_PAGE_BYTES,
        ..dense
    };
    assert_eq!(
        plan_auto_offload(&engram, &limits(11_024 + APPLE_VM_PAGE_BYTES - 1, 0)),
        Ok(OffloadPlan::SequentialLayerDoubleBuffer {
            staging_buffer_bytes: 4096
        })
    );
    assert_eq!(
        plan_auto_offload(&engram, &limits(11_024 + APPLE_VM_PAGE_BYTES, 0)),
        Ok(OffloadPlan::StreamEngramOnly {
            engram_row_cache_bytes: APPLE_VM_PAGE_BYTES
        })
    );

    let moe = ModelMemoryFootprint {
        moe_layers: 2,
        experts_per_layer: 36,
        top_k_per_token: 2,
        bytes_per_expert: APPLE_VM_PAGE_BYTES + 1,
        ..dense
    };
    let pool_floor = 11_024 + 32 * 2 * APPLE_VM_PAGE_BYTES;
    let total_moe = 72 * (APPLE_VM_PAGE_BYTES + 1);
    assert_eq!(
        plan_auto_offload(&moe, &limits(pool_floor - 1, 0)),
        Ok(OffloadPlan::SequentialLayerDoubleBuffer {
            staging_buffer_bytes: 4096
        })
    );
    for (free_ram, f_nocache) in [(total_moe * 5 / 6, false), (total_moe * 5 / 6 - 1, true)] {
        let mem = PreflightMemoryLimits {
            system_free_ram_bytes: free_ram,
            ..limits(pool_floor, 0)
        };
        assert_eq!(
            plan_auto_offload(&moe, &mem),
            Ok(OffloadPlan::HybridMoePool {
                engram_row_cache_bytes: 0,
                resident_moe_layers: 0,
                pool_slots: 32,
                slot_stride_bytes: 2 * APPLE_VM_PAGE_BYTES,
                enable_f_nocache: f_nocache,
            })
        );
    }
    assert_eq!(
        plan_auto_offload(&moe, &limits(11_024 + total_moe, 0)),
        Ok(OffloadPlan::AllResident)
    );
}

#[test]
fn planner_rejects_overflow_and_bad_geometry_before_resident_selection() {
    let base = footprint();
    let many = ModelMemoryFootprint {
        moe_layers: 2,
        experts_per_layer: 32,
        top_k_per_token: 4,
        bytes_per_expert: 8192,
        ..base
    };
    for m in [
        ModelMemoryFootprint {
            experts_per_layer: 1,
            ..base
        },
        ModelMemoryFootprint {
            experts_per_layer: 0,
            ..many
        },
        ModelMemoryFootprint {
            top_k_per_token: 33,
            ..many
        },
        ModelMemoryFootprint {
            experts_per_layer: usize::MAX,
            ..many
        },
        ModelMemoryFootprint {
            moe_layers: usize::MAX,
            ..many
        },
    ] {
        assert_eq!(
            plan_auto_offload(&m, &limits(u64::MAX, 0)),
            Err(OffloadPlanError::InvalidExpertGeometry {
                moe_layers: m.moe_layers,
                bytes_per_expert: m.bytes_per_expert,
                top_k_per_token: m.top_k_per_token,
            })
        );
    }
    let stride = ModelMemoryFootprint {
        bytes_per_expert: u64::MAX,
        ..many
    };
    assert_eq!(
        plan_auto_offload(&stride, &limits(u64::MAX, 0)),
        Err(OffloadPlanError::SlotStrideOverflow {
            bytes_per_expert: u64::MAX
        })
    );
    for m in [
        ModelMemoryFootprint {
            max_layer_bytes: 0,
            ..base
        },
        ModelMemoryFootprint {
            fixed_backbone_bytes: u64::MAX,
            ..base
        },
        ModelMemoryFootprint {
            engram_table_bytes: u64::MAX,
            ..base
        },
        ModelMemoryFootprint {
            max_layer_bytes: u64::MAX,
            ..base
        },
    ] {
        assert_eq!(
            plan_auto_offload(&m, &limits(0, 0)),
            Err(OffloadPlanError::InvalidLayerGeometry {
                max_layer_bytes: m.max_layer_bytes
            })
        );
    }
}

#[test]
fn offload_cli_bounds_preserve_flags_and_route_limits_to_checked_math() {
    let mut opts = OffloadOptions::default();
    assert!(parse_offload_flag("--offload", "layer", &mut opts).unwrap());
    assert!(parse_offload_flag("--pin-moe-layers", "0,65535,0", &mut opts).unwrap());
    assert_eq!(opts.pin_moe_layers, [0, u16::MAX]);
    let before = opts.clone();
    for (flag, input) in [
        ("--pin-moe-layers", "65536"),
        ("--pin-moe-layers", ""),
        ("--mem-budget", "1023K"),
        ("--mem-budget", "18446744073709551615G"),
        ("--mem-budget-mib", "0"),
        ("--moe-cache-mib", "65537"),
    ] {
        assert!(
            parse_offload_flag(flag, input, &mut opts).is_err(),
            "{flag} {input}"
        );
        assert_eq!(opts, before);
    }
    assert_eq!(
        validate_cli_combinations(&opts, true, false).unwrap_err(),
        "--no-mmap cannot be combined with --offload layer"
    );
    assert_eq!(
        validate_cli_combinations(&opts, false, true).unwrap_err(),
        "--cpu cannot be combined with --offload layer"
    );

    let mem = OffloadMemory::default();
    assert!(matches!(
        PreflightMemoryLimits::from_preflight(&mem, None, 7),
        Err(Error::Unsupported(_))
    ));
    assert!(parse_offload_flag("--mem-budget-mib", &u64::MAX.to_string(), &mut opts).unwrap());
    assert!(matches!(
        PreflightMemoryLimits::from_preflight(&mem, opts.mem_budget_mib, 7),
        Err(Error::InvalidArgument(msg)) if msg.contains("overflows bytes")
    ));
    assert!(
        validate_serve_budget_flags(&opts, true)
            .unwrap_err()
            .contains("cannot be combined")
    );
    assert!(parse_offload_flag("--mem-budget", "1536K", &mut opts).unwrap());
    assert_eq!(
        PreflightMemoryLimits::from_preflight(&mem, opts.mem_budget_mib, 7).unwrap(),
        limits(1 << 20, 7)
    );
}

fn key(layer: u16, expert: u16) -> ExpertKey {
    ExpertKey { layer, expert }
}

fn assert_slot_bijection(dir: &MoeSlotDirectory) {
    let state = dir.snapshot();
    let mut occupied = 0;
    let mut protected = 0;
    for (slot, &(key, tier, tick, _)) in state.slots.iter().enumerate() {
        if let Some(key) = key {
            assert!([1, 2].contains(&tier));
            assert_eq!(state.index.get(&key), Some(&slot));
            occupied += 1;
            protected += usize::from(tier == 2);
        } else {
            assert_eq!((tier, tick), (0, 0));
        }
    }
    assert_eq!(state.index.len(), occupied);
    assert_eq!(state.protected_count, protected);
}

#[test]
fn duplicate_prefill_layer_keeps_one_warm_entry_after_new_expert() {
    let repeated = ExpertKey {
        layer: 3,
        expert: 0,
    };
    let new = ExpertKey {
        layer: 5,
        expert: 0,
    };
    let mut dir = MoeSlotDirectory::new(2);
    dir.seed_prefill_banks(Some((3, 0)), Some((3, 1)), 1);
    assert!(
        dir.slot_of(repeated).is_some(),
        "prefill did not seed the repeated layer"
    );

    dir.acquire_layer_batch(&[new]).unwrap();

    assert_eq!(
        dir.resident_count(),
        2,
        "inserting a second distinct expert dropped the seeded expert's lookup: {:?}",
        dir.snapshot(),
    );
    assert!(
        dir.acquire_layer_batch(&[repeated, new])
            .unwrap()
            .misses_to_load
            .is_empty()
    );
}

#[test]
fn disjoint_duplicate_prefill_banks_free_superseded_slots() {
    for experts in [1, 3] {
        let n = usize::from(experts);
        let mut dir = MoeSlotDirectory::new(2 * n);
        dir.seed_prefill_banks(Some((3, 0)), Some((3, n)), n);
        assert_slot_bijection(&dir);
        assert_eq!(dir.snapshot().slots[..n], vec![(None, 0, 0, 0); n]);

        let warm: Vec<_> = (0..experts).map(|e| key(3, e)).collect();
        let fill: Vec<_> = (0..experts).map(|e| key(5, e)).collect();
        assert_eq!(
            dir.acquire_layer_batch(&fill).unwrap().slot_ids,
            (0..n).collect::<Vec<_>>()
        );
        let mut request = warm;
        request.push(key(6, 0));
        let batch = dir.acquire_layer_batch(&request).unwrap();
        assert_eq!(batch.slot_ids, (n..2 * n).chain([0]).collect::<Vec<_>>());
        assert_eq!(batch.misses_to_load, [(key(6, 0), 0)]);
        assert_slot_bijection(&dir);
    }
}

#[test]
fn overlapping_prefill_banks_preserve_bijection_through_slot_transitions() {
    for (layer, first, second) in [(3, 0, 1), (3, 1, 0), (4, 0, 1), (4, 1, 0)] {
        let mut dir = MoeSlotDirectory::new(3);
        dir.seed_prefill_banks(Some((3, first)), Some((layer, second)), 2);
        let warm = [key(layer, 0), key(layer, 1)];
        let mut expected = BTreeMap::from([(warm[0], second), (warm[1], second + 1)]);
        if layer != 3 {
            let survivor = u16::from(first > second);
            expected.insert(key(3, survivor), first + usize::from(survivor));
        }
        assert_eq!(dir.snapshot().index, expected);
        assert_slot_bijection(&dir);

        assert!(
            dir.acquire_layer_batch(&warm)
                .unwrap()
                .misses_to_load
                .is_empty()
        );
        assert_eq!(dir.snapshot().protected_count, 2);
        assert_slot_bijection(&dir);
        dir.invalidate_keys(&warm[..1]);
        assert_eq!(dir.snapshot().protected_count, 1);
        assert_slot_bijection(&dir);

        let miss = key(5, 0);
        let pending = dir.reserve_layer_batch(&[miss, warm[1]]).unwrap();
        let victim = if layer == 3 { 0 } else { second };
        assert_eq!(pending.misses_to_load, [(miss, victim)]);
        assert_slot_bijection(&dir);
        dir.rollback_misses(pending);
        assert_eq!(dir.snapshot().slots[victim], (None, 0, 0, 0));
        assert_eq!(dir.slot_of(warm[1]), Some(second + 1));
        assert_slot_bijection(&dir);
    }
}

#[test]
fn commit_retires_displaced_protected_slots() {
    let repeated = key(3, 0);
    let other = key(4, 0);
    let mut dir = MoeSlotDirectory::new(3);
    let pending = dir.reserve_layer_batch(&[repeated]).unwrap();
    dir.seed_prefill_banks(Some((4, 0)), Some((3, 1)), 1);
    dir.acquire_layer_batch(&[repeated, other]).unwrap();
    assert_eq!(dir.snapshot().protected_count, 2);

    dir.commit_loaded_slots(pending);
    let state = dir.snapshot();
    assert_eq!(state.index, BTreeMap::from([(repeated, 0)]));
    assert_eq!(state.slots[1], (None, 0, 0, 0));
    assert_eq!(state.protected_count, 0);
    assert_slot_bijection(&dir);
}

#[test]
fn rollback_preserves_an_index_entry_owned_by_another_slot() {
    let repeated = key(3, 0);
    let mut dir = MoeSlotDirectory::new(2);
    let pending = dir.reserve_layer_batch(&[repeated]).unwrap();
    dir.seed_prefill_banks(None, Some((3, 1)), 1);

    dir.rollback_misses(pending);
    assert_eq!(dir.slot_of(repeated), Some(1));
    assert_slot_bijection(&dir);
}

#[test]
fn slot_seeding_and_empty_reservations_preserve_index_consistency() {
    let hit = key(3, 0);
    let miss = key(5, 0);
    let mut dir = MoeSlotDirectory::new(3);
    dir.seed_prefill_banks(Some((3, 1)), Some((4, usize::MAX)), 2);
    assert_eq!(
        dir.snapshot().index,
        BTreeMap::from([(hit, 1), (key(3, 1), 2)])
    );
    let before = dir.snapshot();
    assert_eq!(dir.acquire_layer_batch(&[]).unwrap().slot_ids, []);
    assert_eq!(dir.snapshot(), before);
    let pending = dir.reserve_layer_batch(&[miss, hit, miss, hit]).unwrap();
    assert_eq!(pending.resolution().slot_ids, [0, 1, 0, 1]);
    assert_eq!(pending.resolution().misses_to_load, [(miss, 0)]);
    assert_eq!(dir.slot_of(miss), None);
    dir.rollback_misses(pending);
    assert_eq!(dir.slot_of(hit), Some(1));
    assert_eq!(dir.slot_of(miss), None);
    assert_eq!(dir.acquire_layer_batch(&[miss]).unwrap().slot_ids, [0]);
    dir.invalidate_keys(&[hit, hit, key(8, 0)]);
    assert_eq!(
        dir.snapshot().index,
        BTreeMap::from([(miss, 0), (key(3, 1), 2)])
    );
    assert_eq!(dir.snapshot().protected_count, 0);
    dir.seed_prefill_banks(Some((3, 0)), None, usize::from(u16::MAX) + 1);
    assert_eq!(dir.resident_count(), 0);

    let mut zero = MoeSlotDirectory::new(0);
    assert!(zero.acquire_layer_batch(&[]).unwrap().slot_ids.is_empty());
    assert_eq!(
        zero.reserve_layer_batch(&[hit, hit]).err(),
        Some(SlotPoolError::PoolExhaustedByActiveStep {
            requested_unique: 1,
            capacity: 0,
        })
    );
}

fn layer(blob: Arc<dyn RandomAccessBlob>, spec: ComponentSpec) -> PhysicalMoeLayerDesc {
    let component = |role, offset, source_id| ComponentSource {
        role,
        blob: Arc::clone(&blob),
        source_id,
        tensor_data_offset: offset,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        nvfp4_scales: None,
        raw_dense_dtype: None,
        extent_segments: Vec::new(),
    };
    PhysicalMoeLayerDesc {
        phys_layer: 3,
        visit_count_per_forward: 1,
        num_experts: 2,
        top_k: 1,
        topology: MoeTopologyKind::UpDownOnly,
        components: vec![
            component(ComponentRole::Up, 0, 0),
            component(ComponentRole::Down, 32, 1),
        ],
    }
}

#[test]
fn disk_miss_loader_validates_all_slots_and_preserves_warm_bytes_on_refusal() {
    let path = TmpPath::new("offload-miss", "experts.bin");
    let raw: Vec<u8> = (1..=64).collect();
    fs::write(&path, &raw).unwrap();
    let blob = Arc::new(PreadFile::open(&path, 0, 0).unwrap());
    let spec =
        ComponentSpec::from_format("expert", OffloadWeightFormat::Dense(Dtype::F32), 1, 4).unwrap();
    let layer = layer(blob, spec);
    let mut layers = BTreeMap::from([(3, layer.clone())]);
    let mut arenas = [
        HostSharedComponentPlanes::new_zeroed(2, spec).unwrap(),
        HostSharedComponentPlanes::new_zeroed(2, spec).unwrap(),
    ];
    for (i, arena) in arenas.iter_mut().enumerate() {
        arena.write_slot(0, &[0xD0 + i as u8; 16], &[]).unwrap();
        arena.write_slot(1, &[0xE0 + i as u8; 16], &[]).unwrap();
    }
    let bits = |a: &[HostSharedComponentPlanes]| {
        a.iter()
            .map(|p| p.planes_ref().0.to_vec())
            .collect::<Vec<_>>()
    };
    let before = bits(&arenas);
    let a = key(3, 0);
    let b = key(3, 1);
    for (requests, expected) in [
        (
            vec![(a, 0), (b, 0)],
            MoeStoreError::DuplicateTargetSlot { slot: 0 },
        ),
        (
            vec![(a, 0), (key(7, 0), 1)],
            MoeStoreError::UnknownLayer { layer: 7 },
        ),
        (
            vec![(a, 0), (key(3, 2), 1)],
            MoeStoreError::ExpertOutOfBounds {
                layer: 3,
                expert: 2,
                num_experts: 2,
            },
        ),
        (
            vec![(a, 0), (b, 2)],
            MoeStoreError::SlotOutOfBounds {
                slot: 2,
                total_slots: 2,
            },
        ),
    ] {
        assert_eq!(
            carve_and_load_misses_lba(&mut arenas, &layers, &requests, 2),
            Err(expected)
        );
        assert_eq!(bits(&arenas), before);
    }

    layers.get_mut(&3).unwrap().components[1].tensor_data_offset = u64::MAX - 15;
    assert_eq!(
        carve_and_load_misses_lba(&mut arenas, &layers, &[(b, 0)], 2),
        Err(MoeStoreError::ArithmeticOverflow)
    );
    assert_eq!(bits(&arenas), before);
    layers.insert(3, layer);

    let file = fs::File::options().write(true).open(&path).unwrap();
    file.set_len(63).unwrap();
    let err = carve_and_load_misses_lba(&mut arenas, &layers, &[(a, 0), (b, 1)], 2).unwrap_err();
    assert!(
        err.to_string().contains("truncated read at offset 48"),
        "{err}"
    );
    assert_eq!(bits(&arenas), before);
    fs::write(&path, &raw).unwrap();
    carve_and_load_misses_lba(&mut arenas, &layers, &[(b, 0), (a, 1)], 2).unwrap();
    assert_eq!(
        arenas[0].planes_ref().0,
        [&raw[16..32], &raw[..16]].concat()
    );
    assert_eq!(
        arenas[1].planes_ref().0,
        [&raw[48..64], &raw[32..48]].concat()
    );
}

#[test]
fn partition_checks_duplicate_layers_hardware_caps_and_aligned_bank_extents() {
    let path = TmpPath::new("offload-partition", "unused.bin");
    fs::write(&path, []).unwrap();
    let blob = Arc::new(PreadFile::open(&path, 0, 0).unwrap());
    let f32_format = OffloadWeightFormat::Dense(Dtype::F32);
    let small = ComponentSpec::from_format("odd", f32_format, 3, 5).unwrap();
    let desc = layer(blob.clone(), small);
    assert_eq!(desc.layer_arena_bytes(), Some(240));
    assert_eq!(
        desc.aligned_bank_bytes(),
        Some(METAL_BUFFER_OFFSET_ALIGN as u64 + 120)
    );
    let mut overflow = desc.clone();
    overflow.num_experts = usize::MAX;
    assert_eq!(overflow.layer_arena_bytes(), None);
    assert_eq!(overflow.aligned_bank_bytes(), None);
    assert_eq!(
        ComponentSpec::from_format("oversized", f32_format, usize::MAX, 2).err(),
        Some(MoeStoreError::ArithmeticOverflow)
    );

    let spec = ComponentSpec::from_format("pool", f32_format, 32, 32).unwrap();
    let mut desc = layer(blob, spec);
    desc.num_experts = 16;
    desc.top_k = 2;
    let caps = PoolHardwareCaps::default();
    let plan = |layers: &[PhysicalMoeLayerDesc], pins: &[u16], budget, hw| {
        partition_moe_layers(layers, 0, pins, budget, hw)
    };
    assert_eq!(
        plan(&[desc.clone(), desc.clone()], &[], u64::MAX, caps),
        Err(MoeStoreError::DuplicateLayerId { phys_layer: 3 })
    );
    assert_eq!(
        plan(std::slice::from_ref(&desc), &[2], u64::MAX, caps),
        Err(MoeStoreError::UnknownPinnedLayer {
            phys_layer: 2,
            valid: vec![3]
        })
    );
    let floor = 4 * 4096 + APPLE_VM_PAGE_BYTES;
    assert_eq!(
        plan(std::slice::from_ref(&desc), &[], floor - 1, caps),
        Err(MoeStoreError::InsufficientPoolBudget {
            required_min_bytes: floor,
            budget_bytes: floor - 1,
        })
    );
    let narrow = PoolHardwareCaps {
        max_buffer_length: 4 * 4096 - 1,
        ..caps
    };
    assert_eq!(
        plan(std::slice::from_ref(&desc), &[], floor, narrow),
        Err(MoeStoreError::PoolCapExceeded { need: 4 })
    );
    let exact = plan(&[desc], &[], floor, caps).unwrap();
    assert_eq!(exact.offloaded_layers, [3]);
    assert_eq!(exact.component_pools[&spec.pool_key()].pool_slots, 4);
    assert_eq!(exact.total_pool_bytes, 4 * 4096);
}

#[test]
fn lookahead_window_counts_logical_hops_and_never_wraps_at_end() {
    let schedule = build_logical_schedule(6, &BTreeSet::from([1, 3, 5]), Some((1, 4, 2)));
    assert_eq!(
        schedule.iter().map(|s| s.phys_layer).collect::<Vec<_>>(),
        [0, 1, 2, 3, 1, 2, 3, 4, 5]
    );
    let pinned = BTreeSet::from([1, 3]);
    let target = LookaheadTarget {
        target_logical_step: 8,
        target_phys_layer: 5,
        hop_distance: 5,
    };
    assert_eq!(resolve_lookahead_target(&schedule, 3, &pinned, 4), None);
    assert_eq!(
        resolve_lookahead_target(&schedule, 3, &pinned, 5),
        Some(target)
    );
    assert_eq!(
        resolve_lookahead_target(&schedule, 3, &pinned, usize::MAX),
        Some(target)
    );
    assert_eq!(
        resolve_lookahead_target(&schedule, 8, &pinned, usize::MAX),
        None
    );
    assert_eq!(
        resolve_lookahead_target(&schedule, usize::MAX, &pinned, 1),
        None
    );
    assert_eq!(resolve_lookahead_target(&[], 0, &pinned, 1), None);
}

fn split(path: &Path, no: u32, count: u32, total: u32, tensor: &str, val: f32) {
    let md = [
        ("split.no".into(), Value::U32(no)),
        ("split.count".into(), Value::U32(count)),
        ("split.tensors.count".into(), Value::U32(total)),
    ];
    let spec = TensorSpec {
        name: tensor.into(),
        dims: vec![1],
        ty: GgmlType::F32,
    };
    let mut writer = GgufWriter::new(Vec::new(), &md, vec![spec]).unwrap();
    writer.write_tensor(&val.to_le_bytes()).unwrap();
    fs::write(path, writer.finish().unwrap()).unwrap();
}

fn gguf_refusal(result: Result<Gguf>, diagnostic: &str) {
    let err = result.err().expect("invalid GGUF was accepted");
    assert!(
        matches!(
            &err,
            Error::Format(_) | Error::Io(_) | Error::InvalidArgument(_)
        ) && err.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {err:?}"
    );
}

#[test]
fn split_weight_headers_refuse_bad_manifest_and_missing_nonregular_siblings() {
    let root = TmpPath::dir("offload-split-bounds", "model");
    let first = root.join("fixture-00001-of-00002.gguf");
    let second = root.join("fixture-00002-of-00002.gguf");
    split(&first, 0, 2, 2, "blk.0.ffn_up_exps.weight", 1.25);
    let load = || Gguf::open_with_buffer_limit(&first, Device::Cpu, 0);
    gguf_refusal(load(), "missing GGUF split shard 2 of 2");
    fs::create_dir(&second).unwrap();
    gguf_refusal(load(), "missing GGUF split shard 2 of 2");
    fs::remove_dir(&second).unwrap();
    symlink(root.join("absent.gguf"), &second).unwrap();
    gguf_refusal(load(), "missing GGUF split shard 2 of 2");
    fs::remove_file(&second).unwrap();

    let b = "blk.0.ffn_down_exps.weight";
    for (no, count, total, tensor, diagnostic) in [
        (0, 2, 2, b, "split.no 0 (expected 1)"),
        (1, 3, 2, b, "split.count 3 (expected 2)"),
        (1, 2, 3, b, "split.tensors.count 3 (expected 2)"),
        (1, 2, 2, "blk.0.ffn_up_exps.weight", "duplicate tensor"),
    ] {
        split(&second, no, count, total, tensor, -2.5);
        gguf_refusal(load(), diagnostic);
    }
    split(&second, 1, 2, 2, b, -2.5);
    let gd = load().unwrap();
    assert_eq!(gd.shard_count(), 2);
    drop(gd);
    let bytes = fs::read(&second).unwrap();
    let offset = parse_header(&bytes).unwrap().data_start;
    for (cut, diagnostic) in [
        (5, "version: needs 4 bytes"),
        (offset + 3, "outside the data section"),
    ] {
        fs::write(&second, &bytes[..cut]).unwrap();
        gguf_refusal(load(), diagnostic);
    }
    let regular = root.join("weights.gguf");
    fs::write(&regular, bytes).unwrap();
    fs::remove_file(&second).unwrap();
    symlink(&regular, &second).unwrap();
    let g = load().unwrap();
    assert_eq!(
        g.array(b).unwrap().to_bits().unwrap(),
        [(-2.5_f32).to_bits()]
    );

    let bad_first_name = root.join("fixture-00001-of-00003.gguf");
    fs::copy(first, &bad_first_name).unwrap();
    gguf_refusal(
        Gguf::open_with_buffer_limit(&bad_first_name, Device::Cpu, 0),
        "expected shard 1 filename",
    );
}
