//! GGUF offload planner and `MoeOffloadStore` builder (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6).

#![deny(unsafe_code)]

use super::eval_node::MoeOffloadStore;
use super::gguf_scan::scan_moe_layers;
use super::layout::{
    MoeLayerMetaDesc, PartitionedMoePlan, PhysicalMoeLayerDesc, PoolHardwareCaps,
    PrefillStagingMode,
};
use super::partition::{partition_meta_layers, partition_meta_layers_forced};
use super::MoeStoreError;
use crate::gguf::{Arch, Gguf, ModelConfig};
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub plan: Option<PartitionedMoePlan>,
}

/// Pure metadata offload plan decision shared identically between pre-load admission
/// (`serve/admission.rs`) and [`plan_and_build_gguf_offload`].
#[derive(Debug, Clone)]
pub(crate) struct PlannedMoeOffload {
    pub rung: OffloadRung,
    pub enable_nocache: bool,
    pub budget_mib: u64,
    pub engram_mib: u64,
    pub total_moe_layers: usize,
    pub total_moe_bytes: u64,
    pub partition: Option<PartitionedMoePlan>,
}

fn mib_to_bytes(mib: u64) -> Result<u64> {
    mib.checked_mul(1 << 20).ok_or_else(|| MoeStoreError::ArithmeticOverflow.into())
}

/// Shared metadata-only GGUF MoE offload planner and partitioner.
///
/// When `budget_override_bytes` is `Some(cap)`, `cap` drives BOTH `PreflightMemoryLimits`
/// (`metal_working_set_budget_bytes = cap`, `safety_margin_bytes = 0`) and `remaining`
/// so pre-load admission and GGUF offload allocation always select the exact same rung,
/// resident layer set, pool sizes, and prefill staging mode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_gguf_moe_offload_meta(
    layers: &[MoeLayerMetaDesc],
    device: crate::Device,
    offload: &OffloadOptions,
    fixed_backbone_bytes: u64,
    kv_and_scratch_bytes: u64,
    spec_steps_bytes: u64,
    ple_table_bytes: u64,
    has_ple_or_engram: bool,
    is_nemochonk: bool,
    mem_probe: &crate::preflight::OffloadMemory,
    budget_override_bytes: Option<u64>,
    caps: PoolHardwareCaps,
) -> Result<PlannedMoeOffload> {
    let free_ram_bytes = mem_probe.free_ram_bytes.unwrap_or(u64::MAX);
    let valid_ids: Vec<u16> = layers.iter().map(|l| l.phys_layer).collect();
    for &pin_id in &offload.pin_moe_layers {
        if !valid_ids.contains(&pin_id) {
            return Err(MoeStoreError::UnknownPinnedLayer { phys_layer: pin_id, valid: valid_ids }.into());
        }
    }
    let total_moe_layers = layers.len();
    if matches!(offload.mode, OffloadMode::Moe | OffloadMode::Layer) && total_moe_layers == 0 {
        return Err(Error::Unsupported(format!(
            "offload: --offload {} requires packed 3-D MoE expert tensors (ffn_*_exps.weight); this model has none",
            offload.mode.as_str()
        )));
    }
    let total_moe_bytes: u64 = layers.iter().filter_map(MoeLayerMetaDesc::layer_arena_bytes).sum();
    let max_layer_bytes: u64 = layers.iter().filter_map(MoeLayerMetaDesc::aligned_bank_bytes).max().unwrap_or(0);
    let budget_bytes = match budget_override_bytes {
        Some(cap) => cap,
        None => match offload.mem_budget_mib {
            Some(m) => mib_to_bytes(m)?,
            None => mem_probe.usable_budget_bytes.unwrap_or(0),
        },
    };
    let budget_mib = budget_bytes >> 20;
    let max_experts = layers.iter().map(|l| l.num_experts).max().unwrap_or(0);
    let max_top_k = layers.iter().map(|l| l.top_k).max().unwrap_or(0);
    let max_bpe = layers.iter().filter_map(MoeLayerMetaDesc::total_arena_expert_bytes).max().unwrap_or(0) as u64;
    let footprint = ModelMemoryFootprint {
        fixed_backbone_bytes,
        kv_and_scratch_bytes: kv_and_scratch_bytes.saturating_add(spec_steps_bytes),
        engram_table_bytes: ple_table_bytes,
        moe_layers: total_moe_layers,
        experts_per_layer: max_experts,
        top_k_per_token: max_top_k,
        bytes_per_expert: max_bpe,
        max_layer_bytes: max_layer_bytes.max(fixed_backbone_bytes.min(1 << 20)),
    };
    let def_engram = if has_ple_or_engram { (crate::ple_store::DEFAULT_PLE_CACHE_BYTES >> 20) as u64 } else { 0 };
    let (rung, enable_nocache, auto_res, engram_mib) = match offload.mode {
        OffloadMode::None => (OffloadRung::AllResident, false, total_moe_layers, 0),
        OffloadMode::Engram => (OffloadRung::StreamEngramOnly, false, total_moe_layers, def_engram),
        OffloadMode::Auto if device == crate::Device::Cpu || (!has_ple_or_engram && total_moe_layers == 0) => {
            (OffloadRung::AllResident, false, total_moe_layers, 0)
        }
        OffloadMode::Auto => {
            let limits = match budget_override_bytes {
                Some(cap) => PreflightMemoryLimits {
                    metal_working_set_budget_bytes: cap,
                    system_free_ram_bytes: free_ram_bytes,
                    safety_margin_bytes: 0,
                },
                None => PreflightMemoryLimits::from_preflight(mem_probe, offload.mem_budget_mib, 0)?,
            };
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
    if !matches!(rung, OffloadRung::HybridMoePool | OffloadRung::SequentialLayerDoubleBuffer) {
        return Ok(PlannedMoeOffload {
            rung,
            enable_nocache,
            budget_mib,
            engram_mib,
            total_moe_layers,
            total_moe_bytes,
            partition: None,
        });
    }
    if total_moe_layers == 0 {
        return Err(Error::Unsupported(format!(
            "offload: planned {rung} requires packed 3-D MoE expert tensors (ffn_*_exps.weight); this model has none"
        )));
    }
    let engram_bytes = mib_to_bytes(engram_mib)?;
    // NemoChonk deducts resident trunk + inline `blk.40` MTP (`fixed_backbone_bytes`) + true
    // `kv_est.peak_bytes` (12-13.5 KiB/tok + Tq<=64 DSA scratch + GDP-3 state) + `T=4`
    // `KvSpecSteps` + `PrefillStagingRing` bounce reserve BEFORE sizing `pool_budget`.
    let prefill_staging_reserve = if is_nemochonk && rung == OffloadRung::HybridMoePool {
        max_layer_bytes
    } else {
        0
    };
    let remaining = budget_bytes
        .saturating_sub(fixed_backbone_bytes)
        .saturating_sub(kv_and_scratch_bytes)
        .saturating_sub(engram_bytes)
        .saturating_sub(spec_steps_bytes)
        .saturating_sub(prefill_staging_reserve);
    let moe_budget = if offload.moe_cache_mib > 0 {
        let req = mib_to_bytes(offload.moe_cache_mib)?;
        if offload.mem_budget_mib.is_some() || budget_override_bytes.is_some() {
            req.min(remaining)
        } else {
            req
        }
    } else {
        remaining
    };
    let plan = if rung == OffloadRung::SequentialLayerDoubleBuffer {
        if max_layer_bytes == 0 {
            return Err(Error::InvalidArgument("offload: invalid layer geometry (max_layer_bytes=0)".into()));
        }
        let off: Vec<u16> = layers.iter().map(|l| l.phys_layer).collect();
        PartitionedMoePlan {
            resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: off,
            component_pools: BTreeMap::new(), max_layer_arena_bytes: max_layer_bytes,
            prefill_mode: if remaining >= max_layer_bytes.saturating_mul(3) {
                PrefillStagingMode::OptATwoGpuBanks { bank_bytes: max_layer_bytes }
            } else {
                PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: max_layer_bytes }
            },
            total_pool_bytes: 0,
        }
    } else if offload.mode == OffloadMode::Moe {
        partition_meta_layers_forced(layers, &offload.pin_moe_layers, moe_budget, caps)?
    } else {
        partition_meta_layers(layers, auto_res, &offload.pin_moe_layers, moe_budget, caps)?
    };
    if offload.mode == OffloadMode::Moe && plan.offloaded_layers.is_empty() && total_moe_layers > 0 {
        return Err(Error::InvalidArgument("offload: --offload moe requires at least one unpinned MoE layer".into()));
    }
    Ok(PlannedMoeOffload {
        rung,
        enable_nocache,
        budget_mib,
        engram_mib,
        total_moe_layers,
        total_moe_bytes,
        partition: Some(plan),
    })
}

fn is_scanned_moe_expert_tensor(name: &str, scanned_layers: &BTreeSet<u16>) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else { return false };
    let Some((num, tail)) = rest.split_once('.') else { return false };
    matches!(
        tail,
        "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_gate_up_exps.weight"
    ) && num.parse::<u16>().ok().is_some_and(|id| scanned_layers.contains(&id))
}

pub(crate) fn compute_fixed_backbone_bytes(
    g: &Gguf,
    mc: &ModelConfig,
    metas: &[MoeLayerMetaDesc],
    skip_mtp: bool,
    is_paged_llama4: bool,
) -> u64 {
    let mtp_prefix = format!("blk.{}.", mc.config.num_layers);
    if is_paged_llama4 {
        let scanned_layers: BTreeSet<u16> = metas.iter().map(|l| l.phys_layer).collect();
        g.tensors()
            .iter()
            .filter(|t| {
                !crate::ple_store::is_ple_table_tensor_name(&t.name)
                    && !g.is_nvfp4_scale_of(&t.name)
                    && !is_scanned_moe_expert_tensor(&t.name, &scanned_layers)
                    && !(skip_mtp && mc.mtp_layers > 0 && t.name.starts_with(&mtp_prefix))
            })
            .fold(0_u64, |a, t| a.saturating_add(crate::preflight::tensor_repacked_bytes(t)))
    } else {
        let total_moe_bytes: u64 = metas.iter().filter_map(MoeLayerMetaDesc::layer_arena_bytes).sum();
        let non_ple_bytes: u64 = g
            .tensors()
            .iter()
            .filter(|t| {
                !crate::ple_store::is_ple_table_tensor_name(&t.name)
                    && !g.is_nvfp4_scale_of(&t.name)
                    && !(mc.nemochonk.is_some() && skip_mtp && mc.mtp_layers > 0 && t.name.starts_with(&mtp_prefix))
            })
            .fold(0_u64, |a, t| a.saturating_add(crate::preflight::tensor_repacked_bytes(t)));
        non_ple_bytes.saturating_sub(total_moe_bytes)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_and_build_gguf_offload(
    g: &Gguf,
    mc: &ModelConfig,
    f32_residual: bool,
    skip_mtp: bool,
    offload: &OffloadOptions,
    ple_table_bytes: u64,
    has_ple_or_engram: bool,
    arch_kv_override: Option<(crate::kvcache::KvEstimate, u64)>,
    kv_reserve_bytes: Option<u64>,
    budget_override_bytes: Option<u64>,
) -> Result<ResolvedGgufOffload> {
    let facts = if g.device() == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
    let mem_probe = crate::preflight::offload_memory(&facts);
    let free_ram_bytes = mem_probe.free_ram_bytes.unwrap_or(u64::MAX);
    let layers0 = scan_moe_layers(g, mc, f32_residual, false)?;
    let metas: Vec<MoeLayerMetaDesc> = layers0.iter().map(PhysicalMoeLayerDesc::meta_desc).collect();
    let is_paged_llama4 = kv_reserve_bytes.is_some() && mc.arch == Arch::Llama4;
    let fixed_backbone_bytes = compute_fixed_backbone_bytes(g, mc, &metas, skip_mtp, is_paged_llama4);
    let (kv_and_scratch_bytes, spec_steps_bytes) = match kv_reserve_bytes {
        Some(kv_bytes) => (kv_bytes, 0u64),
        None => {
            let (kv_est, spec_b) = arch_kv_override.unwrap_or_else(|| (estimate_load_kv(mc, g.device()), 0));
            (kv_est.peak_bytes as u64, spec_b)
        }
    };
    let caps = PoolHardwareCaps {
        max_buffer_length: crate::context().map_or(usize::MAX / 2, |c| c.device.max_buffer_length()),
        ..PoolHardwareCaps::default()
    };
    let planned = plan_gguf_moe_offload_meta(
        &metas,
        g.device(),
        offload,
        fixed_backbone_bytes,
        kv_and_scratch_bytes,
        spec_steps_bytes,
        ple_table_bytes,
        has_ple_or_engram,
        mc.nemochonk.is_some(),
        &mem_probe,
        budget_override_bytes,
        caps,
    )?;
    let Some(plan) = planned.partition else {
        return Ok(ResolvedGgufOffload {
            report: OffloadReport {
                rung: planned.rung,
                budget_mib: planned.budget_mib,
                resident_moe_layers: planned.total_moe_layers,
                total_moe_layers: planned.total_moe_layers,
                moe_cache_mib: 0,
                engram_cache_mib: planned.engram_mib,
            },
            moe_store: None,
            free_ram_bytes,
            plan: None,
        });
    };
    let layers = if planned.enable_nocache { scan_moe_layers(g, mc, f32_residual, true)? } else { layers0 };
    let store = MoeOffloadStore::new(planned.rung, layers, &plan, g.device())?;
    let res_n = plan.resident_layers.len();
    let cache_mib = if planned.rung == OffloadRung::HybridMoePool {
        plan.total_pool_bytes >> 20
    } else {
        plan.max_layer_arena_bytes >> 20
    };
    Ok(ResolvedGgufOffload {
        report: OffloadReport {
            rung: planned.rung,
            budget_mib: planned.budget_mib,
            resident_moe_layers: res_n,
            total_moe_layers: planned.total_moe_layers,
            moe_cache_mib: cache_mib,
            engram_cache_mib: planned.engram_mib,
        },
        moe_store: Some(store),
        free_ram_bytes,
        plan: Some(plan),
    })
}

fn estimate_load_kv(mc: &ModelConfig, device: crate::Device) -> crate::kvcache::KvEstimate {
    let c = &mc.config;
    let attn_layers = match &c.hybrid {
        Some(h) => h.layer_types.iter().filter(|k| **k == crate::nn::LayerKind::Full).count(),
        None => c.num_layers,
    };
    let dims = crate::kvcache::KvDims {
        layers: attn_layers, heads: c.num_heads, kv_heads: c.num_kv_heads, head_dim: c.head_dim,
        dt: crate::Dtype::BF16, device, attn: crate::AttnImpl::Flash,
    };
    let ctx = c.sliding_window.unwrap_or(2048).clamp(1, 2048);
    crate::kvcache::estimate(&dims, 1, ctx, &crate::kvcache::KvCacheConfig::default(), crate::kvcache::KvUse::PromptThenDecode)
}
