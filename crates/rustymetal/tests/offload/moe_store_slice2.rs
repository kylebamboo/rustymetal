#![allow(clippy::unwrap_used, clippy::expect_used)]
#![deny(unsafe_code)]
//! Slice 2 (`ssd-offload-moe-pool`) contract tests: planner, 2Q slot directory, 3-way
//! `OffloadWeightFormat` repacking, `ComponentPoolKey` partitioning, `--pin-moe-layers`,
//! Opt A / Opt B multi-turn prefill ring, `IoFailure` rollback + RAII join, `Arc::get_mut`
//! live-Array guard, LBA-sorted loader, and power-of-2 token chunking.

use reference::gguf::repack_into_slices;
use rustymetal::kvcache::{KvCacheConfig, KvDims, KvUse, estimate as estimate_kv};
use rustymetal::moe_store::repack::{load_expert_into_slices, load_split_gate_up_pair};
use rustymetal::moe_store::{
    ComponentPoolKey, ComponentRole, ComponentSource, ComponentSpec, DirectoryLifecycle,
    GpuFenceTicket, GpuStreamSync, HostSharedComponentPlanes, MAX_MOE_BUCKET_SLOTS,
    MetalComponentPlanes, MoeArchKind, MoeStoreError, MoeTopologyKind, PhysicalMoeLayerDesc,
    PoolHardwareCaps, PrefillStagingMode, PrefillStagingRing, SharedComponentPlanes,
    carve_and_load_misses_lba, partition_moe_layers, partition_tokens_by_slot_cap,
    repack_expert_bytes, use_fused_gate_up_arena,
};
use rustymetal::offload::{
    APPLE_VM_PAGE_BYTES, ExpertKey, ModelMemoryFootprint, MoeSlotDirectory, OffloadPlan,
    OffloadPlanError, OffloadReport, OffloadRung, OffloadWeightFormat, PreflightMemoryLimits,
    SlotPoolError, effective_mtp_draft_k, plan_auto_offload,
};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::{AttnImpl, Device, Dtype, GgufFormat};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

mod verbatim;
pub(super) use verbatim::single_component_decode_store;

struct TmpFile(PathBuf);
impl TmpFile {
    fn write(tag: &str, bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-slice2-{tag}-{}-{id}.bin",
            std::process::id()
        ));
        std::fs::write(&p, bytes).unwrap();
        Self(p)
    }
}
impl Drop for TmpFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fill_pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 3)) as u8)).collect()
}

fn ref_repack(gfmt: GgufFormat, raw: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let spec = ComponentSpec::from_format("ref", OffloadWeightFormat::Gguf(gfmt), rows, cols).unwrap();
    let mut qs_u32 = vec![0u32; spec.arena_qs_expert_bytes / 4];
    let mut meta_bytes = vec![0u8; spec.arena_meta_expert_bytes];
    if spec.arena_meta_expert_bytes == 0 {
        repack_into_slices(gfmt, raw, rows, cols, &mut qs_u32, None, None).unwrap();
    } else if gfmt.meta_dtype() == Dtype::F16 {
        let mut m16 = vec![0u16; spec.arena_meta_expert_bytes / 2];
        repack_into_slices(gfmt, raw, rows, cols, &mut qs_u32, None, Some(&mut m16)).unwrap();
        for (dst, &v) in meta_bytes.as_chunks_mut::<2>().0.iter_mut().zip(&m16) {
            *dst = v.to_le_bytes();
        }
    } else {
        let mut m32 = vec![0u32; spec.arena_meta_expert_bytes / 4];
        repack_into_slices(gfmt, raw, rows, cols, &mut qs_u32, Some(&mut m32), None).unwrap();
        for (dst, &v) in meta_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&m32) {
            *dst = v.to_le_bytes();
        }
    }
    let mut qs_bytes = vec![0u8; spec.arena_qs_expert_bytes];
    for (dst, &v) in qs_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&qs_u32) {
        *dst = v.to_le_bytes();
    }
    (qs_bytes, meta_bytes)
}

type CompInit = (ComponentRole, ComponentSpec, Arc<dyn RandomAccessBlob>, u64, usize);

fn make_layer_desc(
    phys_layer: u16,
    topology: MoeTopologyKind,
    num_experts: usize,
    top_k: usize,
    comps: Vec<CompInit>,
) -> PhysicalMoeLayerDesc {
    let mut out = Vec::with_capacity(comps.len());
    for (idx, (role, spec, blob, data_off, inner_off)) in comps.into_iter().enumerate() {
        out.push(ComponentSource {
            role,
            spec,
            blob,
            source_id: usize::from(phys_layer) * 8 + idx,
            tensor_data_offset: data_off,
            expert_file_stride_bytes: spec.raw_expert_bytes,
            expert_inner_offset_bytes: inner_off,
            nvfp4_scales: None,
            raw_dense_dtype: None,
            extent_segments: Vec::new(),
        });
    }
    PhysicalMoeLayerDesc {
        phys_layer,
        topology,
        visit_count_per_forward: 1,
        num_experts,
        top_k,
        components: out,
    }
}

// ============================================================================
// 1–5. All 5 planner & directory regression tests (reference-planner-and-directory.rs)
// ============================================================================

#[test]
fn same_step_duplicate_miss_does_not_promote_to_protected() {
    let mut dir = MoeSlotDirectory::new(8);
    let k = ExpertKey { layer: 0, expert: 3 };
    let r = dir.acquire_layer_batch(&[k, k, k]).unwrap();
    assert_eq!(r.misses_to_load.len(), 1, "duplicate expert in same step loads once");
    assert_eq!(r.slot_ids[0], r.slot_ids[1]);
    assert_eq!(r.slot_ids[1], r.slot_ids[2]);
    assert!(!dir.is_protected(k), "same-step duplicate must stay Probation");

    let r2 = dir.acquire_layer_batch(&[k]).unwrap();
    assert!(r2.misses_to_load.is_empty());
    assert!(dir.is_protected(k), "next-step re-hit promotes Probation -> Protected");
}

#[test]
fn exhausted_pool_reports_deduplicated_unique_count_atomically() {
    let mut dir = MoeSlotDirectory::new(2);
    let a = ExpertKey { layer: 0, expert: 0 };
    let b = ExpertKey { layer: 0, expert: 1 };
    let c = ExpertKey { layer: 0, expert: 2 };
    let _ = dir.acquire_layer_batch(&[a, b]).unwrap();
    let before_a = dir.slot_of(a);
    let before_b = dir.slot_of(b);

    let err = dir.acquire_layer_batch(&[a, a, b, c, c]).unwrap_err();
    assert_eq!(
        err,
        SlotPoolError::PoolExhaustedByActiveStep { requested_unique: 3, capacity: 2 }
    );
    assert_eq!(dir.slot_of(a), before_a, "failed batch must leave state untouched");
    assert_eq!(dir.slot_of(b), before_b);
    assert_eq!(dir.slot_of(c), None);
}

#[test]
fn step_id_wrap_skips_zero_sentinel() {
    let mut dir = MoeSlotDirectory::with_initial_step_id(4, u64::MAX - 1);
    let k0 = ExpertKey { layer: 0, expert: 0 };
    let k1 = ExpertKey { layer: 0, expert: 1 };
    let _ = dir.acquire_layer_batch(&[k0]).unwrap();
    assert_eq!(dir.step_id(), u64::MAX);
    let _ = dir.acquire_layer_batch(&[k1]).unwrap();
    assert_eq!(dir.step_id(), 1, "wrap must skip 0 sentinel");
    assert!(!dir.is_protected(k1));
    let _ = dir.acquire_layer_batch(&[k1]).unwrap();
    assert!(dir.is_protected(k1));
}

#[test]
fn miss_before_warm_hit_in_same_batch_does_not_evict_the_hit() {
    let mut dir = MoeSlotDirectory::new(2);
    let e0 = ExpertKey { layer: 0, expert: 0 };
    let e1 = ExpertKey { layer: 0, expert: 1 };
    let e2 = ExpertKey { layer: 0, expert: 2 };
    let r0 = dir.acquire_layer_batch(&[e0, e1]).unwrap();
    let s0 = r0.slot_ids[0];
    // Batch has miss e2 BEFORE warm hit e0 (oldest Probation slot):
    // 2-pass pinning pins e0 first so e1 (not e0) is evicted!
    let r1 = dir.acquire_layer_batch(&[e2, e0]).unwrap();
    assert_eq!(r1.misses_to_load.len(), 1);
    assert_eq!(r1.misses_to_load[0].0, e2);
    assert_eq!(r1.slot_ids[1], s0, "warm hit e0 must keep its slot");
    assert_eq!(dir.slot_of(e0), Some(s0));
    assert_eq!(dir.slot_of(e1), None, "unreferenced e1 is evicted");
    assert!(dir.is_protected(e0));
}

#[test]
fn small_engram_cache_cap_checked_alignment_and_zero_geometry_guards() {
    let limits = PreflightMemoryLimits {
        metal_working_set_budget_bytes: 8 << 30,
        system_free_ram_bytes: 20 << 30,
        safety_margin_bytes: 0,
    };
    let stream_engram = ModelMemoryFootprint {
        fixed_backbone_bytes: (7 << 30),
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: (1 << 30) - (140 << 20),
        engram_table_bytes: 200 << 20,
        moe_layers: 0,
        experts_per_layer: 0,
        top_k_per_token: 0,
        bytes_per_expert: 0,
        max_layer_bytes: 64 << 20,
    };
    match plan_auto_offload(&stream_engram, &limits).unwrap() {
        OffloadPlan::StreamEngramOnly { engram_row_cache_bytes } => {
            assert_eq!(engram_row_cache_bytes, 128 << 20);
        }
        other => panic!("expected StreamEngramOnly, got {other:?}"),
    }
    let small_engram_moe = ModelMemoryFootprint {
        fixed_backbone_bytes: 4 << 30,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 1 << 30,
        engram_table_bytes: 4 << 20,
        moe_layers: 8,
        experts_per_layer: 64,
        top_k_per_token: 2,
        bytes_per_expert: 16 << 20,
        max_layer_bytes: 1 << 30,
    };
    match plan_auto_offload(&small_engram_moe, &limits).unwrap() {
        OffloadPlan::HybridMoePool { engram_row_cache_bytes, .. } => {
            assert_eq!(engram_row_cache_bytes, 4 << 20, "small engram table must not inflate to 128 MiB");
        }
        other => panic!("expected HybridMoePool, got {other:?}"),
    }

    let zero_moe = ModelMemoryFootprint {
        fixed_backbone_bytes: 1 << 30,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 1 << 30,
        engram_table_bytes: 0,
        moe_layers: 4,
        experts_per_layer: 8,
        top_k_per_token: 0,
        bytes_per_expert: 1 << 20,
        max_layer_bytes: 8 << 20,
    };
    assert!(matches!(
        plan_auto_offload(&zero_moe, &limits),
        Err(OffloadPlanError::InvalidExpertGeometry { .. })
    ));

    let ovf_moe = ModelMemoryFootprint {
        fixed_backbone_bytes: 0,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 0,
        engram_table_bytes: 0,
        moe_layers: 1,
        experts_per_layer: 2,
        top_k_per_token: 1,
        bytes_per_expert: u64::MAX - 7,
        max_layer_bytes: 1 << 20,
    };
    assert_eq!(
        plan_auto_offload(&ovf_moe, &limits),
        Err(OffloadPlanError::SlotStrideOverflow { bytes_per_expert: u64::MAX - 7 })
    );

    let zero_layer = ModelMemoryFootprint {
        fixed_backbone_bytes: 0,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 0,
        engram_table_bytes: 0,
        moe_layers: 0,
        experts_per_layer: 0,
        top_k_per_token: 0,
        bytes_per_expert: 0,
        max_layer_bytes: 0,
    };
    assert_eq!(
        plan_auto_offload(&zero_layer, &limits),
        Err(OffloadPlanError::InvalidLayerGeometry { max_layer_bytes: 0 })
    );

    let tiny_limits = PreflightMemoryLimits { metal_working_set_budget_bytes: 64 << 20, ..limits };
    let huge_layer = ModelMemoryFootprint {
        fixed_backbone_bytes: 10 << 20,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 10 << 20,
        engram_table_bytes: 0,
        moe_layers: 2,
        experts_per_layer: 8,
        top_k_per_token: 2,
        bytes_per_expert: 16 << 20,
        max_layer_bytes: 128 << 20,
    };
    assert!(matches!(
        plan_auto_offload(&huge_layer, &tiny_limits),
        Err(OffloadPlanError::BudgetTooSmallForDoubleBuffer { .. })
    ));
}

// ============================================================================
// 6–9. Directory tick wrap, two-phase rollback, hybrid KV + auto-MTP, RX_STATS
// ============================================================================

#[test]
fn slot_dir_tick_wrap_at_u64_max_preserves_lru_order() {
    // Start 3 ticks before u64::MAX so 3 inserts fill slots at u64::MAX-2, u64::MAX-1, u64::MAX,
    // and the 4th acquire triggers renumbering at u64::MAX preserving e0 < e1 < e2!
    let mut dir = MoeSlotDirectory::with_initial_tick(3, u64::MAX - 3);
    let e0 = ExpertKey { layer: 0, expert: 0 };
    let e1 = ExpertKey { layer: 0, expert: 1 };
    let e2 = ExpertKey { layer: 0, expert: 2 };
    let e3 = ExpertKey { layer: 0, expert: 3 };
    let _ = dir.acquire_layer_batch(&[e0]).unwrap();
    let _ = dir.acquire_layer_batch(&[e1]).unwrap();
    let _ = dir.acquire_layer_batch(&[e2]).unwrap();
    assert_eq!(dir.tick(), u64::MAX);
    let _ = dir.acquire_layer_batch(&[e3]).unwrap();
    assert!(dir.tick() < 16, "tick must renumber after u64::MAX, got {}", dir.tick());
    assert_eq!(dir.slot_of(e0), None, "oldest slot e0 must be evicted after tick renumber");
    assert!(dir.slot_of(e1).is_some());
    assert!(dir.slot_of(e2).is_some());
    assert!(dir.slot_of(e3).is_some());
}

#[test]
fn slot_dir_two_phase_rollback_reverts_victims_on_io_failure() {
    let mut dir = MoeSlotDirectory::new(2);
    let e0 = ExpertKey { layer: 0, expert: 0 };
    let e1 = ExpertKey { layer: 0, expert: 1 };
    let e2 = ExpertKey { layer: 0, expert: 2 };
    let _ = dir.acquire_layer_batch(&[e0, e1]).unwrap();
    let pending = dir.reserve_layer_batch(&[e2, e0]).unwrap();
    assert_eq!(pending.misses_to_load.len(), 1);
    assert_eq!(pending.misses_to_load[0].0, e2);
    dir.rollback_misses(pending);
    assert_eq!(dir.slot_of(e2), None, "failed miss must not be indexed");
    assert!(dir.slot_of(e0).is_some(), "warm hit e0 stays valid");
    assert_eq!(dir.slot_of(e1), None, "evicted victim reverted to Free, not stale hit");
    let r2 = dir.acquire_layer_batch(&[e2]).unwrap();
    assert_eq!(r2.misses_to_load.len(), 1);
    assert_eq!(r2.misses_to_load[0].0, e2);
}

#[test]
fn planner_uses_hybrid_kv_estimate_and_auto_disables_mtp_on_rung2() {
    let kv_est = estimate_kv(
        &KvDims {
            layers: 16,
            heads: 32,
            kv_heads: 4,
            head_dim: 256,
            dt: Dtype::BF16,
            device: Device::Gpu,
            attn: AttnImpl::Flash,
        },
        1,
        4096,
        &KvCacheConfig::default(),
        KvUse::PromptThenDecode,
    );
    let fp = ModelMemoryFootprint {
        fixed_backbone_bytes: 16 << 30,
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: 0,
        engram_table_bytes: 8 << 30,
        moe_layers: 32,
        experts_per_layer: 64,
        top_k_per_token: 4,
        bytes_per_expert: 8 << 20,
        max_layer_bytes: 512 << 20,
    }
    .with_kv_estimate(&kv_est);
    assert_eq!(fp.kv_and_scratch_bytes, kv_est.peak_bytes as u64);

    let limits = PreflightMemoryLimits {
        metal_working_set_budget_bytes: 24 << 30,
        system_free_ram_bytes: 24 << 30,
        safety_margin_bytes: 0,
    };
    let plan = plan_auto_offload(&fp, &limits).unwrap();
    assert_eq!(plan.rung(), OffloadRung::HybridMoePool);
    let offloaded = plan.offloaded_moe_layers(fp.moe_layers);
    assert!(offloaded > 0);
    assert_eq!(effective_mtp_draft_k(None, 3, OffloadRung::HybridMoePool, offloaded), 0);
    assert_eq!(effective_mtp_draft_k(Some(2), 3, OffloadRung::HybridMoePool, offloaded), 2);
    assert_eq!(effective_mtp_draft_k(None, 3, OffloadRung::AllResident, 0), 3);
    assert_eq!(effective_mtp_draft_k(None, 3, OffloadRung::StreamEngramOnly, 0), 3);
}

#[test]
fn rx_stats_report_formats_verbatim_plan_line() {
    let rep = OffloadReport {
        rung: OffloadRung::HybridMoePool,
        budget_mib: 49152,
        resident_moe_layers: 12,
        total_moe_layers: 48,
        moe_cache_mib: 8192,
        engram_cache_mib: 128,
    };
    assert_eq!(
        rep.format_stats_line(),
        "offload: plan HybridMoePool budget_mib 49152 resident_moe_layers 12/48 moe_cache_mib 8192 engram_cache_mib 128"
    );
}

// ============================================================================
// 10–13. Catch regression tests 1–4 (reference-moe-store-slice2.rs)
// ============================================================================

#[test]
fn gguf_offload_preads_verbatim_into_the_qs_arena() {
    for (gfmt, cols, bytes) in [(GgufFormat::Q1_0, 128, 54), (GgufFormat::Q2K, 256, 252), (GgufFormat::Q3K, 256, 330)] {
        let fmt = OffloadWeightFormat::Gguf(gfmt);
        let spec = ComponentSpec::from_format("w", fmt, 3, cols).unwrap();
        assert!(fmt.is_verbatim_single_plane(), "{gfmt:?}");
        assert_eq!((spec.raw_expert_bytes, spec.arena_qs_expert_bytes, spec.arena_meta_expert_bytes), (bytes, bytes, 0));
        let raw = fill_pattern(3 * bytes, 0x61);
        let file = TmpFile::write(gfmt.name(), &raw);
        let blob = Arc::new(PreadFile::open(&file.0, 0, 0).unwrap());
        let layer = make_layer_desc(0, MoeTopologyKind::SplitGateUpDown, 3, 1, vec![
            (ComponentRole::Down, spec, blob, 0, 0),
        ]);
        let mut qs = vec![0; bytes];
        let mut scratch = Vec::new();
        load_expert_into_slices(0, 1, 0, &layer.components[0], &mut scratch, &mut qs, &mut []).unwrap();
        assert_eq!(qs, raw[bytes..2 * bytes], "{gfmt:?}");
        assert!(scratch.is_empty(), "{gfmt:?} must pread straight into the arena");
    }
    for arch in [MoeArchKind::Gemma4, MoeArchKind::DeepSeek2] {
        assert!(use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q2K), 1, 256));
        assert!(use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q3K), 2, 256));
        assert!(!use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q3K), 1, 256));
    }
}

#[test]
fn gguf_verbatim_short_pread_leaves_reused_slot_unready_until_retry() {
    verbatim::check_short_pread_and_retry();
}

#[test]
fn catch_1_dense_qs_meta_planes_and_repack_into_slices() {
    let (rows, cols) = (8usize, 256usize);
    // Verbatim single-plane
    for fmt in [
        OffloadWeightFormat::Dense(Dtype::BF16),
        OffloadWeightFormat::Gguf(GgufFormat::Q4_0),
        OffloadWeightFormat::Gguf(GgufFormat::Q8_0),
        OffloadWeightFormat::Gguf(GgufFormat::Q2K),
        OffloadWeightFormat::Gguf(GgufFormat::Q3K),
        OffloadWeightFormat::Gguf(GgufFormat::Q4K),
        OffloadWeightFormat::Gguf(GgufFormat::Q5K),
        OffloadWeightFormat::Gguf(GgufFormat::Q6K),
        OffloadWeightFormat::Gguf(GgufFormat::Q1_0),
    ] {
        assert!(fmt.is_verbatim_single_plane(), "{fmt:?}");
        let spec = ComponentSpec::from_format("w", fmt, rows, cols).unwrap();
        assert_eq!(spec.arena_meta_expert_bytes, 0);
        assert_eq!(spec.arena_qs_expert_bytes, spec.raw_expert_bytes);
        // No 16 KiB per-slot stride padding!
        assert!(spec.arena_qs_expert_bytes < APPLE_VM_PAGE_BYTES as usize);
        let raw = fill_pattern(spec.raw_expert_bytes, 0x11);
        let mut qs = vec![0_u8; spec.arena_qs_expert_bytes];
        let mut meta = Vec::new();
        repack_expert_bytes(spec, &raw, 0, None, &mut qs, &mut meta).unwrap();
        assert_eq!(qs, raw, "verbatim format {fmt:?} must copy identically");
    }

    // Repacked split-plane (IQ1S, IQ1M, IQ2XXS, IQ4NL, MXFP4)
    for gfmt in [
        GgufFormat::IQ1S,
        GgufFormat::IQ1M,
        GgufFormat::IQ2XXS,
        GgufFormat::IQ4NL,
        GgufFormat::MXFP4,
    ] {
        let fmt = OffloadWeightFormat::Gguf(gfmt);
        assert!(fmt.is_repacked_split_plane(), "{gfmt:?}");
        let spec = ComponentSpec::from_format("w", fmt, rows, cols).unwrap();
        assert!(spec.arena_meta_expert_bytes > 0, "{gfmt:?} needs meta plane");
        let raw = fill_pattern(spec.raw_expert_bytes, 0x5A);
        let mut qs = vec![0_u8; spec.arena_qs_expert_bytes];
        let mut meta = vec![0_u8; spec.arena_meta_expert_bytes];
        repack_expert_bytes(spec, &raw, 0, None, &mut qs, &mut meta).unwrap();
        let (ref_qs, ref_meta) = ref_repack(gfmt, &raw, rows, cols);
        assert_eq!(qs, ref_qs, "planar qs mismatch for {gfmt:?}");
        assert_eq!(meta, ref_meta, "planar meta mismatch for {gfmt:?}");
    }
}

#[test]
fn catch_2_component_pool_key_mixed_quant_and_topology_split() {
    assert!(use_fused_gate_up_arena(MoeArchKind::Inkling2, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 128, 256));
    assert!(use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Dense(Dtype::BF16), 128, 256));
    assert!(use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Gguf(GgufFormat::Q4K), 128, 256));
    assert!(use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 128, 256));
    assert!(use_fused_gate_up_arena(MoeArchKind::DeepSeek2, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 128, 256));
    for arch in [MoeArchKind::Gemma4, MoeArchKind::DeepSeek2] {
        let q4_0 = OffloadWeightFormat::Gguf(GgufFormat::Q4_0);
        assert!(!use_fused_gate_up_arena(arch, q4_0, 3, 32));
        assert!(use_fused_gate_up_arena(arch, q4_0, 3, 64));
        assert!(use_fused_gate_up_arena(arch, q4_0, 2, 32));
    }
    assert!(!use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 3, 32));
    assert!(!use_fused_gate_up_arena(MoeArchKind::DeepSeek2, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 3, 32));
    assert!(!use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Gguf(GgufFormat::IQ4NL), 128, 256));
    assert!(!use_fused_gate_up_arena(MoeArchKind::Gemma4, OffloadWeightFormat::Gguf(GgufFormat::Q6K), 3, 256));

    let dummy = TmpFile::write("dummy-part", &vec![0u8; 4096]);
    let f: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&dummy.0, 0, 0).unwrap());
    let s_gu = ComponentSpec::from_format("gu", OffloadWeightFormat::Gguf(GgufFormat::IQ1M), 256, 512).unwrap();
    let s_dn = ComponentSpec::from_format("dn", OffloadWeightFormat::Gguf(GgufFormat::IQ2XXS), 512, 256).unwrap();
    let layers: Vec<PhysicalMoeLayerDesc> = (0..4u16)
        .map(|l| {
            make_layer_desc(
                l,
                MoeTopologyKind::SplitGateUpDown,
                64,
                4,
                vec![
                    (ComponentRole::Gate, s_gu, Arc::clone(&f), 0, 0),
                    (ComponentRole::Up, s_gu, Arc::clone(&f), 0, 0),
                    (ComponentRole::Down, s_dn, Arc::clone(&f), 0, 0),
                ],
            )
        })
        .collect();
    let total_all: u64 = layers.iter().map(|l| l.layer_arena_bytes().unwrap()).sum();
    let budget = total_all / 2;
    let plan = partition_moe_layers(&layers, 1, &[], budget, PoolHardwareCaps::default()).unwrap();
    assert_eq!(plan.component_pools.len(), 2, "gate & up share 1 key; down gets 1 key");
    let gu_key = ComponentPoolKey { format: OffloadWeightFormat::Gguf(GgufFormat::IQ1M), rows: 256, cols: 512 };
    let dn_key = ComponentPoolKey { format: OffloadWeightFormat::Gguf(GgufFormat::IQ2XXS), rows: 512, cols: 256 };
    assert!(plan.component_pools.contains_key(&gu_key));
    assert!(plan.component_pools.contains_key(&dn_key));
    for alloc in plan.component_pools.values() {
        assert!(alloc.pool_slots <= MAX_MOE_BUCKET_SLOTS);
        assert!(alloc.pool_slots >= alloc.max_top_k);
    }
    assert!(plan.max_layer_arena_bytes > 0);
}

struct MockSync {
    waited: Vec<u64>,
    next_id: u64,
}
impl MockSync {
    fn new() -> Self {
        Self { waited: Vec::new(), next_id: 1 }
    }
}
impl GpuStreamSync for MockSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket {
        let id = self.next_id;
        self.next_id += 1;
        GpuFenceTicket(id)
    }
    fn wait_ticket(&mut self, ticket: GpuFenceTicket) -> rustymetal::Result<()> {
        self.waited.push(ticket.0);
        Ok(())
    }
}
type BankSeedPair = (Option<(u16, usize)>, Option<(u16, usize)>);
struct MockDirs {
    clears: usize,
    seeded: Vec<BankSeedPair>,
}
impl DirectoryLifecycle for MockDirs {
    fn clear_all(&mut self) {
        self.clears += 1;
    }
    fn seed_prefill_banks(&mut self, b0: Option<(u16, usize)>, b1: Option<(u16, usize)>, _n: usize) {
        self.seeded.push((b0, b1));
    }
}

#[test]
fn catch_3_multiturn_decode_to_prefill_opt_a_and_opt_b_and_io_failure_raii() {
    let s_q8 = ComponentSpec::from_format("q8", OffloadWeightFormat::Gguf(GgufFormat::Q8_0), 4, 256).unwrap();
    let s_q6 = ComponentSpec::from_format("q6", OffloadWeightFormat::Gguf(GgufFormat::Q6K), 3, 256).unwrap();
    let num_experts = 5usize; // odd E
    let raw_q8 = fill_pattern(s_q8.raw_expert_bytes * num_experts, 0x21);
    let raw_q6 = fill_pattern(s_q6.raw_expert_bytes * num_experts, 0x42);
    let fq8 = TmpFile::write("ring-q8", &raw_q8);
    let fq6 = TmpFile::write("ring-q6", &raw_q6);
    let pq8: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&fq8.0, 0, 0).unwrap());
    let pq6: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&fq6.0, 0, 0).unwrap());

    let mut layers = BTreeMap::new();
    for l in 0..3u16 {
        layers.insert(
            l,
            make_layer_desc(
                l,
                MoeTopologyKind::SplitGateUpDown,
                num_experts,
                2,
                vec![
                    (ComponentRole::Gate, s_q8, Arc::clone(&pq8), 0, 0),
                    (ComponentRole::Up, s_q8, Arc::clone(&pq8), 0, 0),
                    (ComponentRole::Down, s_q6, Arc::clone(&pq6), 0, 0),
                ],
            ),
        );
    }
    let bank_bytes = layers[&0].aligned_bank_bytes().unwrap();

    for mode in [
        PrefillStagingMode::OptATwoGpuBanks { bank_bytes },
        PrefillStagingMode::OptBOneBankHostBounce { bank_bytes },
    ] {
        let mut ring = PrefillStagingRing::new(mode, Device::Cpu).unwrap();
        let mut dirs = MockDirs { clears: 0, seeded: Vec::new() };
        let mut sync = MockSync::new();

        // Turn 1: Decode -> Prefill -> Decode
        ring.enter_prefill(&mut dirs, &mut sync, Some(0), &layers).unwrap();
        assert_eq!(dirs.clears, 1, "enter_prefill must clear decode directories");
        for step in 0..3usize {
            let b = ring.prepare_step_bank(step, step as u16, &layers, &mut dirs, &mut sync).unwrap();
            assert_eq!(b.phys_layer, step as u16);
            assert_eq!(b.plane_offsets.len(), 3);
            let t = sync.commit_async_with_ticket();
            let next_l = if step + 1 < 3 { Some((step + 1) as u16) } else { None };
            ring.record_bank_dispatch_and_prefetch_next(b.bank_idx, t, next_l, &layers).unwrap();
        }
        ring.finish_prefill_into_decode(&mut dirs, &mut sync).unwrap();
        assert_eq!(dirs.seeded.len(), 1);
        assert!(dirs.seeded[0].0.is_some());

        // Turn 2: mid-prefill IoFailure (truncated file) -> rollback & RAII Drop join
        let tiny = TmpFile::write("ring-trunc", &[0u8; 4]);
        let ptiny: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&tiny.0, 0, 0).unwrap());
        let mut bad_layers = layers.clone();
        bad_layers.get_mut(&1).unwrap().components[0].blob = ptiny;
        ring.enter_prefill(&mut dirs, &mut sync, Some(0), &bad_layers).unwrap();
        let b0 = ring.prepare_step_bank(0, 0, &bad_layers, &mut dirs, &mut sync).unwrap();
        let t = sync.commit_async_with_ticket();
        ring.record_bank_dispatch_and_prefetch_next(b0.bank_idx, t, Some(1), &bad_layers).unwrap();
        let err = ring.prepare_step_bank(1, 1, &bad_layers, &mut dirs, &mut sync).unwrap_err();
        assert!(
            matches!(err, rustymetal::Error::Io(_) | rustymetal::Error::Format(_)),
            "expected IoFailure on truncated layer 1, got {err:?}"
        );
        assert!(dirs.clears >= 3);
        drop(ring);
    }
}

#[test]
fn catch_4_pin_moe_layers_validates_ids_and_deducts_pinned_bytes() {
    let dummy = TmpFile::write("dummy-pin", &vec![0u8; 4096]);
    let f: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&dummy.0, 0, 0).unwrap());
    let spec = ComponentSpec::from_format("w", OffloadWeightFormat::Gguf(GgufFormat::Q4K), 32, 256).unwrap();
    let layers: Vec<PhysicalMoeLayerDesc> = [0u16, 2, 4, 6]
        .into_iter()
        .map(|l| {
            make_layer_desc(
                l,
                MoeTopologyKind::SplitGateUpDown,
                16,
                2,
                vec![
                    (ComponentRole::Gate, spec, Arc::clone(&f), 0, 0),
                    (ComponentRole::Up, spec, Arc::clone(&f), 0, 0),
                    (ComponentRole::Down, spec, Arc::clone(&f), 0, 0),
                ],
            )
        })
        .collect();
    let one_layer = layers[0].layer_arena_bytes().unwrap();

    let err = partition_moe_layers(&layers, 0, &[99], one_layer * 3, PoolHardwareCaps::default()).unwrap_err();
    assert_eq!(err.to_string(), "offload: unknown pinned MoE layer 99 (valid: [0, 2, 4, 6])");

    let err2 = partition_moe_layers(&layers, 0, &[0, 2], one_layer, PoolHardwareCaps::default()).unwrap_err();
    assert!(matches!(err2, MoeStoreError::PinnedLayersExceedBudget { .. }));

    let plan = partition_moe_layers(&layers, 0, &[4], one_layer * 3, PoolHardwareCaps::default()).unwrap();
    assert!(plan.resident_layers.contains(&4));
    assert_eq!(plan.resident_bytes, one_layer);
    assert!(!plan.offloaded_layers.contains(&4));
    assert!(plan.total_pool_bytes <= one_layer * 2);
}

// ============================================================================
// 14–16. Live-Array Arc::get_mut guard, power-of-2 chunking, LBA-sorted loader
// ============================================================================

#[test]
fn arena_live_array_arc_get_mut_fails_closed() {
    let spec = ComponentSpec::from_format("w", OffloadWeightFormat::Dense(Dtype::BF16), 4, 16).unwrap();
    let mut arena = MetalComponentPlanes::new_zeroed(4, spec, Device::Cpu).unwrap();
    let live_view = arena.as_experts_view(4).unwrap();
    let zeros = vec![0_u8; spec.arena_qs_expert_bytes];
    let err = arena.write_slot(0, &zeros, &[]).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.starts_with("offload: slot arena referenced by live Array or in-flight GPU batch (strong_count="),
        "unexpected message: {msg}"
    );
    drop(live_view);
    arena.write_slot(0, &zeros, &[]).unwrap();
}

#[test]
fn partition_tokens_by_slot_cap_power_of_two_and_pool_slots_lt_topk() {
    let tok: [&[u32]; 16] = [
        &[0, 1], &[2, 3], &[4, 5], &[6, 7],
        &[8, 9], &[10, 11], &[12, 13], &[14, 15],
        &[16, 17], &[18, 19], &[20, 21], &[22, 23],
        &[24, 25], &[26, 27], &[28, 29], &[30, 31],
    ];
    let err = partition_tokens_by_slot_cap(&tok, 32, 2, 1).unwrap_err();
    assert!(matches!(err, MoeStoreError::PoolExhaustedByActiveStep { requested_unique: 2, capacity: 1 }));

    let spans = partition_tokens_by_slot_cap(&tok, 32, 2, 6).unwrap();
    assert!(spans.len() >= 2);
    let mut covered = 0usize;
    for (i, r) in spans.iter().enumerate() {
        assert_eq!(r.start, covered);
        assert!(!r.is_empty());
        if i + 1 < spans.len() {
            assert!(r.len().is_power_of_two(), "non-final chunk {} must be power of 2", r.len());
        }
        covered = r.end;
    }
    assert_eq!(covered, 16);
}

#[test]
fn lba_sorted_loader_handles_out_of_order_misses_and_coalesced_split_gate_up() {
    let spec = ComponentSpec::from_format("iq4nl", OffloadWeightFormat::Gguf(GgufFormat::IQ4NL), 4, 256).unwrap();
    let e_bytes = spec.raw_expert_bytes;
    let num_experts = 6usize;
    let file_data = fill_pattern(e_bytes * num_experts, 0x73);
    let tf = TmpFile::write("lba-iq4nl", &file_data);
    let pf: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&tf.0, 0, 0).unwrap());

    let mut layers = BTreeMap::new();
    layers.insert(
        0,
        make_layer_desc(0, MoeTopologyKind::UpDownOnly, num_experts, 2, vec![
            (ComponentRole::Up, spec, Arc::clone(&pf), 0, 0),
        ]),
    );
    let mut arenas = [HostSharedComponentPlanes::new_zeroed(4, spec).unwrap()];
    let misses = [
        (ExpertKey { layer: 0, expert: 5 }, 2usize),
        (ExpertKey { layer: 0, expert: 1 }, 0usize),
        (ExpertKey { layer: 0, expert: 3 }, 3usize),
    ];
    carve_and_load_misses_lba(&mut arenas, &layers, &misses, 2).unwrap();
    let (qs_plane, meta_plane) = arenas[0].planes_ref();
    for &(ek, slot) in &misses {
        let exp = usize::from(ek.expert);
        let raw = &file_data[exp * e_bytes..(exp + 1) * e_bytes];
        let (ref_qs, ref_meta) = ref_repack(GgufFormat::IQ4NL, raw, spec.rows, spec.cols);
        let q0 = slot * spec.arena_qs_expert_bytes;
        let m0 = slot * spec.arena_meta_expert_bytes;
        assert_eq!(&qs_plane[q0..q0 + ref_qs.len()], &ref_qs[..]);
        assert_eq!(&meta_plane[m0..m0 + ref_meta.len()], &ref_meta[..]);
    }

    // Coalesced 1-pread split gate_up pair (2*I rows in file -> gate [0..I] and up [I..2I])
    let fused_stride = e_bytes * 2;
    let fused_data = fill_pattern(fused_stride * 3, 0x91);
    let tf2 = TmpFile::write("split-gu", &fused_data);
    let pf2: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&tf2.0, 0, 0).unwrap());
    let gate_src = ComponentSource {
        role: ComponentRole::Gate,
        spec,
        blob: Arc::clone(&pf2),
        source_id: 2,
        tensor_data_offset: 0,
        expert_file_stride_bytes: fused_stride,
        expert_inner_offset_bytes: 0,
        nvfp4_scales: None,
        raw_dense_dtype: None,
        extent_segments: Vec::new(),
    };
    let up_src = ComponentSource {
        role: ComponentRole::Up,
        spec,
        blob: Arc::clone(&pf2),
        source_id: 2,
        tensor_data_offset: 0,
        expert_file_stride_bytes: fused_stride,
        expert_inner_offset_bytes: e_bytes,
        nvfp4_scales: None,
        raw_dense_dtype: None,
        extent_segments: Vec::new(),
    };
    let (mut raw_buf, mut gq, mut gm, mut uq, mut um) = (
        Vec::new(),
        vec![0u8; spec.arena_qs_expert_bytes],
        vec![0u8; spec.arena_meta_expert_bytes],
        vec![0u8; spec.arena_qs_expert_bytes],
        vec![0u8; spec.arena_meta_expert_bytes],
    );
    load_split_gate_up_pair(0, 2, &gate_src, &up_src, &mut raw_buf, &mut gq, &mut gm, &mut uq, &mut um).unwrap();
    let off = 2 * fused_stride;
    let (rgq, rgm) = ref_repack(GgufFormat::IQ4NL, &fused_data[off..off + e_bytes], spec.rows, spec.cols);
    let (ruq, rum) = ref_repack(GgufFormat::IQ4NL, &fused_data[off + e_bytes..off + fused_stride], spec.rows, spec.cols);
    assert_eq!((gq, gm, uq, um), (rgq, rgm, ruq, rum));
}
