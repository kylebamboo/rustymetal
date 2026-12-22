//! GGUF offload planner and `MoeOffloadStore` builder (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6).

#![deny(unsafe_code)]

use super::eval_node::MoeOffloadStore;
use super::gguf_scan::scan_moe_layers;
use super::layout::{
    PartitionedMoePlan, PhysicalMoeLayerDesc, PoolHardwareCaps, PrefillStagingMode,
    partition_moe_layers,
};
use super::partition::partition_moe_layers_forced;
use super::MoeStoreError;
use crate::gguf::{Gguf, ModelConfig};
use crate::offload::{
    ModelMemoryFootprint, OffloadMode, OffloadOptions, OffloadPlan, OffloadReport, OffloadRung,
    PreflightMemoryLimits, plan_auto_offload,
};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Resolved offload runtime objects produced before tensor loading in `Gguf::load_model_with_offload`.
pub(crate) struct ResolvedGgufOffload {
    pub report: OffloadReport,
    pub moe_store: Option<Arc<MoeOffloadStore>>,
    pub free_ram_bytes: u64,
}

pub(crate) fn plan_and_build_gguf_offload(
    g: &Gguf,
    mc: &ModelConfig,
    offload: &OffloadOptions,
    ple_table_bytes: u64,
    has_ple_or_engram: bool,
) -> Result<ResolvedGgufOffload> {
    let facts = if g.device() == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
    let mem_probe = crate::preflight::offload_memory(&facts);
    let free_ram_bytes = mem_probe.free_ram_bytes.unwrap_or(u64::MAX);
    let layers0 = scan_moe_layers(g, mc, false)?;
    let valid_ids: Vec<u16> = layers0.iter().map(|l| l.phys_layer).collect();
    for &pin_id in &offload.pin_moe_layers {
        if !valid_ids.contains(&pin_id) {
            return Err(MoeStoreError::UnknownPinnedLayer { phys_layer: pin_id, valid: valid_ids }.into());
        }
    }
    let total_moe_layers = layers0.len();
    let total_moe_bytes: u64 = layers0.iter().filter_map(PhysicalMoeLayerDesc::layer_arena_bytes).sum();
    let max_layer_bytes: u64 = layers0.iter().filter_map(PhysicalMoeLayerDesc::aligned_bank_bytes).max().unwrap_or(0);
    let non_ple_bytes: u64 = g.tensors().iter()
        .filter(|t| !crate::ple_store::is_ple_table_tensor_name(&t.name) && !g.is_nvfp4_scale_of(&t.name))
        .fold(0_u64, |a, t| a.saturating_add(crate::preflight::tensor_repacked_bytes(t)));
    let fixed_backbone_bytes = non_ple_bytes.saturating_sub(total_moe_bytes);
    let budget_bytes = offload.mem_budget_mib.map(|m| m.saturating_mul(1 << 20))
        .or(mem_probe.usable_budget_bytes).unwrap_or(0);
    let budget_mib = budget_bytes >> 20;
    let kv_est = estimate_load_kv(mc, g.device());
    let footprint = ModelMemoryFootprint {
        fixed_backbone_bytes,
        kv_and_scratch_bytes: 0,
        engram_table_bytes: ple_table_bytes,
        moe_layers: total_moe_layers,
        experts_per_layer: layers0.first().map_or(0, |l| l.num_experts),
        top_k_per_token: layers0.first().map_or(0, |l| l.top_k),
        bytes_per_expert: layers0.first().and_then(|l| l.total_arena_expert_bytes()).unwrap_or(0) as u64,
        max_layer_bytes: max_layer_bytes.max(fixed_backbone_bytes.min(1 << 20)),
    }
    .with_kv_estimate(&kv_est);
    let def_engram = if has_ple_or_engram { (crate::ple_store::DEFAULT_PLE_CACHE_BYTES >> 20) as u64 } else { 0 };
    let (rung, enable_nocache, auto_res, engram_mib) = match offload.mode {
        OffloadMode::None => (OffloadRung::AllResident, false, total_moe_layers, 0),
        OffloadMode::Engram => (OffloadRung::StreamEngramOnly, false, total_moe_layers, def_engram),
        OffloadMode::Auto if g.device() == crate::Device::Cpu || (!has_ple_or_engram && total_moe_layers == 0) => {
            (OffloadRung::AllResident, false, total_moe_layers, 0)
        }
        OffloadMode::Auto => {
            let limits = PreflightMemoryLimits::from_preflight(&mem_probe, offload.mem_budget_mib, 0)?;
            match plan_auto_offload(&footprint, &limits)? {
                OffloadPlan::AllResident => (OffloadRung::AllResident, false, total_moe_layers, 0),
                OffloadPlan::StreamEngramOnly { engram_row_cache_bytes } => {
                    (OffloadRung::StreamEngramOnly, false, total_moe_layers, engram_row_cache_bytes >> 20)
                }
                OffloadPlan::HybridMoePool { engram_row_cache_bytes, resident_moe_layers, enable_f_nocache, .. } => {
                    (OffloadRung::HybridMoePool, enable_f_nocache, resident_moe_layers, engram_row_cache_bytes >> 20)
                }
                OffloadPlan::SequentialLayerDoubleBuffer { .. } => (OffloadRung::SequentialLayerDoubleBuffer, true, 0, def_engram),
            }
        }
        OffloadMode::Moe => {
            let en = (total_moe_bytes as u128) * 5 > (free_ram_bytes as u128) * 6;
            (OffloadRung::HybridMoePool, en, offload.pin_moe_layers.len(), def_engram)
        }
        OffloadMode::Layer => (OffloadRung::SequentialLayerDoubleBuffer, true, 0, def_engram),
    };
    if !matches!(rung, OffloadRung::HybridMoePool | OffloadRung::SequentialLayerDoubleBuffer) || total_moe_layers == 0 {
        return Ok(ResolvedGgufOffload {
            report: OffloadReport { rung, budget_mib, resident_moe_layers: total_moe_layers, total_moe_layers, moe_cache_mib: 0, engram_cache_mib: engram_mib },
            moe_store: None, free_ram_bytes,
        });
    }
    let layers = if enable_nocache { scan_moe_layers(g, mc, true)? } else { layers0 };
    let caps = PoolHardwareCaps {
        max_buffer_length: crate::context().map_or(usize::MAX / 2, |c| c.device.max_buffer_length()),
        ..PoolHardwareCaps::default()
    };
    let moe_budget = if offload.moe_cache_mib > 0 {
        offload.moe_cache_mib.saturating_mul(1 << 20)
    } else if offload.mode == OffloadMode::Moe || offload.mode == OffloadMode::Layer {
        budget_bytes.saturating_sub(fixed_backbone_bytes).max(total_moe_bytes)
    } else {
        budget_bytes.saturating_sub(fixed_backbone_bytes).max(1)
    };
    let plan = if rung == OffloadRung::SequentialLayerDoubleBuffer {
        if max_layer_bytes == 0 {
            return Err(Error::InvalidArgument("offload: invalid layer geometry (max_layer_bytes=0)".into()));
        }
        let off: Vec<u16> = layers.iter().map(|l| l.phys_layer).collect();
        PartitionedMoePlan {
            resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: off,
            component_pools: BTreeMap::new(), max_layer_arena_bytes: max_layer_bytes,
            prefill_mode: if budget_bytes >= max_layer_bytes.saturating_mul(2) {
                PrefillStagingMode::OptATwoGpuBanks { bank_bytes: max_layer_bytes }
            } else {
                PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: max_layer_bytes }
            },
            total_pool_bytes: 0,
        }
    } else if offload.mode == OffloadMode::Moe {
        partition_moe_layers_forced(&layers, &offload.pin_moe_layers, moe_budget, caps)?
    } else {
        partition_moe_layers(&layers, auto_res, &offload.pin_moe_layers, moe_budget, caps)?
    };
    if offload.mode == OffloadMode::Moe && plan.offloaded_layers.is_empty() && total_moe_layers > 0 {
        return Err(Error::InvalidArgument("offload: --offload moe requires at least one unpinned MoE layer".into()));
    }
    let store = MoeOffloadStore::new(rung, layers, &plan, g.device())?;
    let res_n = plan.resident_layers.len();
    let cache_mib = if rung == OffloadRung::HybridMoePool { plan.total_pool_bytes >> 20 } else { plan.max_layer_arena_bytes >> 20 };
    Ok(ResolvedGgufOffload {
        report: OffloadReport { rung, budget_mib, resident_moe_layers: res_n, total_moe_layers, moe_cache_mib: cache_mib, engram_cache_mib: engram_mib },
        moe_store: Some(store), free_ram_bytes,
    })
}

fn estimate_load_kv(mc: &ModelConfig, device: crate::Device) -> crate::kvcache::KvEstimate {
    let c = &mc.config;
    let attn_layers = match &c.hybrid {
        Some(h) => h.layer_types.iter().filter(|k| **k == crate::nn::LayerKind::Full).count(),
        None => c.num_layers,
    };
    let dims = crate::kvcache::KvDims {
        layers: attn_layers,
        heads: c.num_heads,
        kv_heads: c.num_kv_heads,
        head_dim: c.head_dim,
        dt: crate::Dtype::BF16,
        device,
        attn: crate::AttnImpl::Flash,
    };
    let ctx = c.sliding_window.unwrap_or(2048).clamp(1, 2048);
    crate::kvcache::estimate(&dims, 1, ctx, &crate::kvcache::KvCacheConfig::default(), crate::kvcache::KvUse::PromptThenDecode)
}
