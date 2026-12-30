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
use crate::gguf::{Arch, Gguf, GgufLoadOptions, GgufPlacement, ModelConfig};
use crate::offload::{
    ModelMemoryFootprint, OffloadMode, OffloadOptions, OffloadPlan, OffloadPlanError, OffloadReport, OffloadRung,
    PreflightMemoryLimits, plan_auto_offload,
};
use crate::{Device, Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Resolved offload runtime objects produced before tensor loading in `Gguf::load_model_with_offload`.
pub(crate) struct ResolvedGgufOffload {
    pub report: OffloadReport,
    pub moe_store: Option<Arc<MoeOffloadStore>>,
    pub free_ram_bytes: u64,
    pub engram_cache_bytes: u64,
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
    pub engram_cache_bytes: u64,
    pub total_moe_layers: usize,
    pub total_moe_bytes: u64,
    pub partition: Option<PartitionedMoePlan>,
    pub ple_table_bytes: u64,
    free_ram_bytes: u64,
}

pub(crate) enum MoePlanningError {
    Model(Error),
    Partition(MoeStoreError),
    AutoPlan(OffloadPlanError),
}

impl MoePlanningError {
    pub(crate) fn is_partition_budget_failure(&self) -> bool {
        matches!(self, Self::Partition(
            MoeStoreError::PinnedLayersExceedBudget { .. } | MoeStoreError::InsufficientPoolBudget { .. }
        ) | Self::AutoPlan(OffloadPlanError::BudgetTooSmallForDoubleBuffer { .. }))
    }
}

impl From<Error> for MoePlanningError {
    fn from(error: Error) -> Self { Self::Model(error) }
}

impl From<MoeStoreError> for MoePlanningError {
    fn from(error: MoeStoreError) -> Self { Self::Partition(error) }
}

impl From<MoePlanningError> for Error {
    fn from(error: MoePlanningError) -> Self {
        match error {
            MoePlanningError::Model(error) => error,
            MoePlanningError::Partition(error) => error.into(),
            MoePlanningError::AutoPlan(error) => error.into(),
        }
    }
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
) -> std::result::Result<PlannedMoeOffload, MoePlanningError> {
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
        )).into());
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
        untied_embed_bytes: 0,
        kv_and_scratch_bytes: kv_and_scratch_bytes.saturating_add(spec_steps_bytes),
        engram_table_bytes: ple_table_bytes,
        moe_layers: total_moe_layers,
        experts_per_layer: max_experts,
        top_k_per_token: max_top_k,
        bytes_per_expert: max_bpe,
        max_layer_bytes: max_layer_bytes.max(fixed_backbone_bytes.min(1 << 20)),
    };
    let def_engram = if has_ple_or_engram { crate::ple_store::DEFAULT_PLE_CACHE_BYTES as u64 } else { 0 };
    let (rung, enable_nocache, auto_res, engram_cache_bytes) = match offload.mode {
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
            match plan_auto_offload(&footprint, &limits).map_err(MoePlanningError::AutoPlan)? {
                OffloadPlan::AllResident | OffloadPlan::HostEmbedTable
                    if has_ple_or_engram && ple_table_bytes > crate::ple_store::MAX_RESIDENT_PLE_BYTES =>
                {
                    (OffloadRung::StreamEngramOnly, false, total_moe_layers, def_engram)
                }
                OffloadPlan::AllResident | OffloadPlan::HostEmbedTable => (OffloadRung::AllResident, false, total_moe_layers, 0),
                OffloadPlan::StreamEngramOnly { engram_row_cache_bytes } => {
                    (OffloadRung::StreamEngramOnly, false, total_moe_layers, engram_row_cache_bytes)
                }
                OffloadPlan::HybridMoePool { engram_row_cache_bytes, resident_moe_layers, enable_f_nocache, .. } => {
                    (OffloadRung::HybridMoePool, enable_f_nocache, resident_moe_layers, engram_row_cache_bytes)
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
            engram_cache_bytes,
            total_moe_layers,
            total_moe_bytes,
            partition: None,
            ple_table_bytes,
            free_ram_bytes,
        });
    }
    if total_moe_layers == 0 {
        return Err(Error::Unsupported(format!(
            "offload: planned {rung} requires packed 3-D MoE expert tensors (ffn_*_exps.weight); this model has none"
        )).into());
    }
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
        .saturating_sub(engram_cache_bytes)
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
            return Err(Error::InvalidArgument("offload: invalid layer geometry (max_layer_bytes=0)".into()).into());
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
        return Err(Error::InvalidArgument("offload: --offload moe requires at least one unpinned MoE layer".into()).into());
    }
    Ok(PlannedMoeOffload {
        rung,
        enable_nocache,
        budget_mib,
        engram_cache_bytes,
        total_moe_layers,
        total_moe_bytes,
        partition: Some(plan),
        ple_table_bytes,
        free_ram_bytes,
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
    let layers = mc.config.num_layers;
    let end = layers.saturating_add(mc.mtp_layers);
    let scanned_layers: BTreeSet<u16> = metas.iter().map(|l| l.phys_layer).collect();
    let total_moe_bytes: u64 = metas.iter().filter_map(MoeLayerMetaDesc::layer_arena_bytes).sum();
    let fixed = g.tensors().iter().filter(|t| {
        !crate::ple_store::is_ple_table_tensor_name(&t.name)
            && !g.is_nvfp4_scale_of(&t.name)
            && !(skip_mtp && crate::gguf::is_mtp_tensor(&t.name, layers, end))
            && !(g.embed_barrier_active() && t.name == "token_embd.weight")
            && !(is_paged_llama4 && is_scanned_moe_expert_tensor(&t.name, &scanned_layers))
    }).fold(0u64, |a, t| a.saturating_add(crate::preflight::tensor_repacked_bytes(t)));
    if is_paged_llama4 { fixed } else { fixed.saturating_sub(total_moe_bytes) }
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
    kv_reserve_bytes: Option<u64>,
    budget_override_bytes: Option<u64>,
    admitted: Option<&PlannedMoeOffload>,
) -> Result<ResolvedGgufOffload> {
    let layers0 = scan_moe_layers(g, mc, f32_residual, false)?;
    let local_plan;
    let planned = if let Some(plan) = admitted {
        plan
    } else {
        let facts = planning_facts(g.device());
        let mem_probe = crate::preflight::offload_memory(&facts);
        let metas: Vec<_> = layers0.iter().map(PhysicalMoeLayerDesc::meta_desc).collect();
        let is_paged_llama4 = kv_reserve_bytes.is_some() && mc.arch == Arch::Llama4;
        let fixed_backbone_bytes = compute_fixed_backbone_bytes(g, mc, &metas, skip_mtp, is_paged_llama4);
        let (kv_and_scratch_bytes, spec_steps_bytes) = gguf_runtime_reserve(g, mc, skip_mtp, kv_reserve_bytes);
        local_plan = plan_gguf_moe_offload_meta(
            &metas, g.device(), offload, fixed_backbone_bytes, kv_and_scratch_bytes, spec_steps_bytes,
            ple_table_bytes, has_ple_or_engram, mc.nemochonk.is_some(), &mem_probe, budget_override_bytes,
            pool_hardware_caps(g.device()),
        )?;
        &local_plan
    };
    let free_ram_bytes = planned.free_ram_bytes;
    let Some(plan) = &planned.partition else {
        return Ok(ResolvedGgufOffload {
            report: OffloadReport {
                rung: planned.rung,
                budget_mib: planned.budget_mib,
                resident_moe_layers: planned.total_moe_layers,
                total_moe_layers: planned.total_moe_layers,
                moe_cache_mib: 0,
                engram_cache_mib: planned.engram_cache_bytes >> 20,
            },
            moe_store: None,
            free_ram_bytes,
            engram_cache_bytes: planned.engram_cache_bytes,
            plan: None,
        });
    };
    let layers = if planned.enable_nocache { scan_moe_layers(g, mc, f32_residual, true)? } else { layers0 };
    let store = MoeOffloadStore::new(planned.rung, layers, plan, g.device())?;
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
            engram_cache_mib: planned.engram_cache_bytes >> 20,
        },
        moe_store: Some(store),
        free_ram_bytes,
        engram_cache_bytes: planned.engram_cache_bytes,
        plan: Some(plan.clone()),
    })
}

pub(crate) type PlanningFacts = crate::preflight::Facts;

pub(crate) fn planning_facts(device: crate::Device) -> PlanningFacts {
    if device == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() }
}

pub(crate) fn pool_hardware_caps(device: Device) -> PoolHardwareCaps {
    let mut caps = PoolHardwareCaps::default();
    if device == Device::Gpu && let Ok(gpu) = kernels::metal::Device::system_default() {
        caps.max_buffer_length = gpu.max_buffer_length();
    }
    caps
}

pub(crate) use crate::preflight::tensor_repacked_bytes as resident_tensor_bytes;

#[allow(clippy::too_many_arguments)]
pub(crate) fn gguf_open_placement(
    directory: &crate::gguf::GgufHeaderPlan, device: Device, load: GgufLoadOptions, offload: &OffloadOptions,
    kv_reserve_bytes: Option<u64>, budget_override_bytes: Option<u64>, facts: &crate::preflight::Facts,
) -> std::result::Result<(GgufPlacement, OffloadRung), MoePlanningError> {
    let mut placement = GgufPlacement {
        load, offload_embed: offload.offload_embed, metal_weight_bytes: 0,
        kv_reserve_bytes, budget_override_bytes, moe: None,
    };
    let embed_bytes = directory.untied_embed_bytes();
    let g = directory.metadata_view(device);
    let mc = match g.model_config() {
        Ok(mc) => mc,
        Err(e) if offload.offload_embed || directory.has_bundled_mtp() => return Err(e.into()),
        Err(_) => {
            // Some callers inspect a GGUF before checking its decoder architecture.
            placement.metal_weight_bytes = directory.header().tensors.iter().fold(0u64, |a, t| a.saturating_add(t.nbytes as u64));
            return Ok((placement, OffloadRung::AllResident));
        }
    };
    if offload.mode == OffloadMode::Moe && !mc.has_moe_layers() {
        return Err(Error::InvalidArgument("offload: --offload moe requires a MoE model; this model has no MoE layers".into()).into());
    }
    let metas = crate::moe_store::gguf_scan::scan_header_moe_meta(&g, &mc, load.f32_residual)?;
    let mem = crate::preflight::offload_memory(facts);
    let (kv, spec_steps) = gguf_runtime_reserve(&g, &mc, load.skip_mtp, kv_reserve_bytes);
    let ple_bytes = directory.ple_table_bytes();
    let has_ple = mc.qwen4.as_ref().is_some_and(|q| q.ple.is_some());
    crate::gguf::check_ple_placement(device, offload, has_ple, ple_bytes)?;
    let paged_llama = kv_reserve_bytes.is_some() && mc.arch == Arch::Llama4;
    let mut fixed = compute_fixed_backbone_bytes(&g, &mc, &metas, load.skip_mtp, paged_llama);
    if placement.offload_embed { fixed = fixed.saturating_sub(embed_bytes); }
    let moe_bytes = metas.iter().filter_map(|m| m.layer_arena_bytes()).fold(0u64, u64::saturating_add);
    let cap = budget_override_bytes.or_else(|| offload.mem_budget_mib.and_then(|m| m.checked_mul(1 << 20)))
        .or(mem.usable_budget_bytes);
    if !placement.offload_embed && device == Device::Gpu && offload.mode == OffloadMode::Auto
        && cap.is_some_and(|cap| crate::offload::plan::should_auto_offload_embed(
            fixed.saturating_add(moe_bytes).saturating_add(ple_bytes.min(crate::offload::MAX_ENGRAM_ROW_CACHE_BYTES)),
            kv.saturating_add(spec_steps), embed_bytes, cap,
        ))
    {
        placement.offload_embed = true;
        fixed = fixed.saturating_sub(embed_bytes);
    }
    let plan = plan_gguf_moe_offload_meta(
        &metas, device, offload, fixed, kv, spec_steps, ple_bytes, has_ple,
        mc.nemochonk.is_some(), &mem, budget_override_bytes, pool_hardware_caps(device),
    )?;
    placement.metal_weight_bytes = fixed.saturating_add(match &plan.partition {
        None => moe_bytes,
        Some(p) => {
            let staging = match p.prefill_mode {
                PrefillStagingMode::OptATwoGpuBanks { bank_bytes } => bank_bytes.saturating_mul(3),
                PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } => bank_bytes.saturating_mul(2),
            };
            p.resident_bytes.saturating_add(p.total_pool_bytes.max(staging))
        }
    });
    placement.metal_weight_bytes = placement.metal_weight_bytes.saturating_add(plan.engram_cache_bytes);
    let rung = plan.rung;
    placement.moe = Some(Arc::new(plan));
    Ok((placement, rung))
}

pub(crate) fn gguf_runtime_reserve(g: &Gguf, mc: &ModelConfig, skip_mtp: bool, kv_reserve_bytes: Option<u64>) -> (u64, u64) {
    if let Some(kv_bytes) = kv_reserve_bytes {
        return (kv_bytes, 0);
    }
    let arch_kv_override = g.nemochonk_runtime_reserve(mc, skip_mtp);
    let (estimate, spec_bytes) = arch_kv_override.unwrap_or_else(|| (estimate_load_kv(mc, g.device()), 0));
    (estimate.peak_bytes as u64, spec_bytes)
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
