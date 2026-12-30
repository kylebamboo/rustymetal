//! Header-only memory checks for standalone serving.

use crate::gguf::GgufLoadOptions;
use crate::kvcache::KvQuant;
use crate::preflight::autotune::ModelByteInventory;
use crate::{Device, Error, Result};
use std::fmt;
use std::path::Path;

/// Memory needed for the trunk, inline MTP when enabled, and contiguous cache slots.
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkAdmission {
    pub weights: u64,
    pub kv_per_slot: u64,
    pub workspace: u64,
}

impl NemoChonkAdmission {
    /// Estimate memory from the GGUF directory without loading weight payloads.
    pub fn from_path(
        path: &Path, device: Device, cfg: &super::ServeConfig, load: GgufLoadOptions,
    ) -> Result<Option<Self>> {
        if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
            return Ok(None);
        }
        // Inspect shard 1 only before opening sibling shards, so non-NemoChonk split models
        // (e.g. external `--ple` checkpoints) are untouched.
        let primary = crate::gguf::parse_header_from_file(path)?;
        let arch = primary.metadata.iter().find(|(k, _)| k == "general.architecture").and_then(|(_, v)| v.as_str());
        if arch != Some("nemochonk") {
            return Ok(None);
        }
        let directory = crate::gguf::GgufHeaderPlan::read(path, &crate::offload::OffloadOptions::default())?;
        let inventory = ModelByteInventory::from_gguf_plan(&directory)?;
        Self::from_plan(&directory, &inventory, device, cfg, load)
    }

    pub(crate) fn from_plan(
        directory: &crate::gguf::GgufHeaderPlan,
        inventory: &ModelByteInventory,
        device: Device, cfg: &super::ServeConfig, load: GgufLoadOptions,
    ) -> Result<Option<Self>> {
        if inventory.model_arch != "nemochonk" {
            return Ok(None);
        }
        let header = directory.metadata_view(device);
        let has_mtp = !load.skip_mtp && inventory.mtp_region.is_some();
        let weights = inventory.effective_resident_bytes(false, load.skip_mtp);
        if cfg.embeddings_only {
            return Ok(Some(Self { weights, kv_per_slot: 0, workspace: 0 }));
        }
        let mut kv = cfg.kv_config;
        if cfg.paged_kv || kv.window.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
            return Err(Error::Unsupported("NemoChonk admission requires contiguous, unquantized KV".into()));
        }
        kv.quant = None;
        kv.prefill_chunk = kv.prefill_chunk.or(Some(cfg.prefill_chunk));
        let prompt = cfg.prefill_chunk.min(cfg.ctx_size);
        let est = header.nemochonk_kv_estimate(device, prompt, cfg.ctx_size, &kv, has_mtp, load.f32_residual)?;
        Ok(Some(Self {
            weights, kv_per_slot: est.bytes as u64,
            workspace: est.peak_bytes.saturating_sub(est.bytes) as u64,
        }))
    }

    pub fn runtime_bytes(self, slots: usize) -> u64 {
        self.kv_per_slot.saturating_mul(slots as u64).saturating_add(self.workspace)
    }

    pub fn check(self, slots: usize, limit: u64) -> Result<()> {
        let planned = self
            .kv_per_slot
            .checked_mul(slots as u64)
            .and_then(|kv| kv.checked_add(self.workspace))
            .and_then(|rt| self.weights.checked_add(rt))
            .ok_or_else(|| Error::InvalidArgument("NemoChonk planned working-set size overflows".into()))?;
        if planned > limit {
            return Err(Error::InvalidArgument(format!(
                "{} exceeds admission budget {:.2} GiB", self.ledger(slots), limit as f64 / (1u64 << 30) as f64,
            )));
        }
        Ok(())
    }

    pub fn ledger(self, slots: usize) -> impl fmt::Display {
        let gib = |bytes| bytes as f64 / (1u64 << 30) as f64;
        let kv = self.kv_per_slot.saturating_mul(slots as u64);
        format!(
            "NemoChonk planned {:.2} GiB (weights {:.2} + raw KV and recurrent state {:.2} + workspace {:.2} GiB)",
            gib(self.weights.saturating_add(self.runtime_bytes(slots))), gib(self.weights), gib(kv), gib(self.workspace),
        )
    }
}

/// Reserve contiguous GGUF KV from the header, using the router's sizing rules.
#[doc(hidden)]
pub fn gguf_contiguous_kv_reserve(
    header: &crate::gguf::GgufHeaderPlan, inventory: &ModelByteInventory, cfg: &super::ServeConfig,
) -> Option<u64> {
    if cfg.embeddings_only {
        return Some(0);
    }
    // Keep NemoChonk's model-aware scratch and speculative-step reserve in the GGUF planner.
    if inventory.model_arch == "nemochonk" {
        return None;
    }
    Some(super::loader::contiguous_kv_bytes(
        header.path(), Some(header), Some(inventory), cfg, cfg.slots.max(1), &cfg.kv_config,
    ))
}

/// Check the standalone Nemotron-H paged working set before opening model weight mappings.
#[doc(hidden)]
pub fn precheck_nemotron_paged(
    path: &Path,
    device: Device,
    cfg: &super::ServeConfig,
    offload: &crate::offload::OffloadOptions,
    slots_auto: bool,
) -> Result<()> {
    if !cfg.paged_kv || !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
        return Ok(());
    }
    let Ok(header) = crate::gguf::parse_header_from_file(path) else {
        return Ok(()); // The loader reports malformed or unavailable model files.
    };
    let arch = header.metadata.iter().find(|(key, _)| key == "general.architecture")
        .and_then(|(_, value)| value.as_str());
    let Some(arch @ ("nemotron_h" | "nemotron_h_moe")) = arch else {
        return Ok(());
    };
    // Auto slots are selected again with the loaded model and the actual resident weights.
    let slots = if slots_auto { 1 } else { cfg.slots };
    let radix_cap = super::profile::effective_radix_cap(cfg.profile);
    let cache = super::paged::estimate_path_paged_kv_bytes_checked(
        path, cfg.ctx_size, slots, &cfg.kv_config, false, cfg.prefill_chunk, radix_cap,
    )?.ok_or_else(|| Error::Format("cannot estimate Nemotron-H paged KV working set".into()))?;
    let inventory = ModelByteInventory::from_path(path)?;
    use crate::offload::OffloadMode;
    // With MoE streaming, only charge weights that must stay resident. Non-MoE offload modes
    // (such as `--offload engram`, which has no tables on Nemotron-H) keep all experts resident.
    let streams_experts = arch == "nemotron_h_moe"
        && device == Device::Gpu
        && matches!(offload.mode, OffloadMode::Moe | OffloadMode::Layer | OffloadMode::Auto);
    let resident_only = !streams_experts;
    let weights = if resident_only { inventory.resident_weight_bytes } else { inventory.spine_resident_bytes() };
    let mtp = inventory.mtp_region.as_ref().filter(|region| resident_only || region.cycles > 0)
        .map_or(0, |region| region.resident_bytes());
    let weights = weights.saturating_sub(mtp);
    let total = weights.checked_add(cache)
        .ok_or_else(|| Error::InvalidArgument("Nemotron-H paged working-set size overflows".into()))?;
    let facts = if device == Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
    let host_limit = super::slots::usable_memory(facts.physical_memory, facts.effective_wired_limit());
    let user_limit = offload.mem_budget_mib.map(|mib| mib.saturating_mul(1 << 20));
    if let Some(limit) = host_limit.into_iter().chain(user_limit).min()
        && total > limit
    {
        return Err(Error::InvalidArgument(format!(
            "Nemotron-H paged working set requires {total} bytes (weights {weights} + KV and Mamba2 state/workspace {cache}), exceeding admission budget {limit} bytes"
        )));
    }
    Ok(())
}

/// Check the standalone Muse-Glimmer paged working set before opening model weight mappings.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn precheck_muse_paged(
    path: &Path,
    device: Device,
    cfg: &super::ServeConfig,
    exec_mode: crate::ExecMode,
    explicit_attn: Option<crate::AttnImpl>,
    f32_residual: bool,
    offload: &crate::offload::OffloadOptions,
    slots_auto: bool,
) -> Result<()> {
    if !cfg.paged_kv || cfg.embeddings_only || path.is_dir() {
        return Ok(());
    }
    let Ok(header) = crate::gguf::parse_header_from_file(path) else {
        return Ok(());
    };
    let arch = header
        .metadata
        .iter()
        .find(|(key, _)| key == "general.architecture")
        .and_then(|(_, value)| value.as_str());
    if arch != Some("muse-glimmer") {
        return Ok(());
    }
    let slots = if slots_auto { 1 } else { cfg.slots };
    let radix_cap = super::profile::effective_radix_cap(cfg.profile);
    let cache = super::paged::estimate_path_paged_kv_bytes_muse_checked(
        path,
        cfg.ctx_size,
        slots,
        &cfg.kv_config,
        f32_residual,
        exec_mode,
        explicit_attn,
        cfg.prefill_chunk,
        radix_cap,
    )?
    .ok_or_else(|| Error::Format("Muse-Glimmer paged KV geometry: missing geometry".into()))?;
    let weights = crate::preflight::estimate_weight_bytes_with(path, crate::filemap::map_weight_files())?;
    let total = weights
        .checked_add(cache)
        .ok_or_else(|| Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into()))?;
    let facts = if device == Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
    let host_limit = super::slots::usable_memory(facts.physical_memory, facts.effective_wired_limit());
    let user_limit = offload.mem_budget_mib.map(|mib| mib.saturating_mul(1 << 20));
    if let Some(limit) = host_limit.into_iter().chain(user_limit).min()
        && total > limit
    {
        return Err(Error::InvalidArgument(format!(
            "--paged-kv: working set requires {total} bytes, exceeding admission budget {limit} bytes"
        )));
    }
    Ok(())
}

/// Pre-bind router preload budget check for preloaded Muse-Glimmer `--paged-kv` entries.
/// Tracks cumulative preload usage against `cfg.resolved_memory_budget()` while leaving lazy
/// (`preload == false`) router HTTP admission unchanged.
#[doc(hidden)]
pub fn precheck_router_muse_paged_preload(
    cfg: &super::RouterConfig,
    models: &[super::ModelEntryConfig],
) -> Result<()> {
    let any_muse_preload = models.iter().any(|m| {
        m.preload
            && m.serve.paged_kv
            && !m.serve.embeddings_only
            && m.path.as_deref().is_some_and(super::paged::is_muse_paged_header)
    });
    if !any_muse_preload {
        return Ok(());
    }
    let limit = cfg.resolved_memory_budget();
    let profile_path = crate::preflight::autotune::default_tune_profile_path();
    let mut used = 0u64;
    for m in models {
        if !m.preload {
            continue;
        }
        let is_muse = m.serve.paged_kv
            && !m.serve.embeddings_only
            && m.path.as_deref().is_some_and(super::paged::is_muse_paged_header);
        let est = match super::loader::estimate_model_bytes_for_router_budget(
            m, profile_path.as_deref(), Some(limit), used, None,
        ) {
            Ok(plan) => plan.total_bytes,
            Err(err) if is_muse => return Err(err),
            Err(_) => continue,
        };
        let total = used.checked_add(est).ok_or_else(|| {
            Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
        })?;
        if is_muse && total > limit {
            return Err(Error::InvalidArgument(format!(
                "--paged-kv: working set requires {total} bytes, exceeding admission budget {limit} bytes"
            )));
        }
        used = total;
    }
    Ok(())
}

/// Shared KV + effective memory-cap reservation handed from pre-load Llama 4 paged admission
/// to the GGUF offload planner (`Gguf::load_model_with_offload_and_kv_reserve`).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedLoadReserve {
    pub kv_bytes: u64,
    pub budget_bytes: Option<u64>,
}

/// Planned Llama 4 GPU/CPU weight + streamed-arena bytes and shared metadata offload plan for
/// standalone `--paged-kv` admission. Shares the exact metadata-only expert descriptors,
/// effective memory cap, `plan_auto_offload` rung, `partition_meta_layers*`, and OptA/OptB
/// staging selection with `moe_store::gguf_load::plan_and_build_gguf_offload`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_llama4_paged_offload(
    path: &Path,
    header: &crate::gguf::Header,
    device: Device,
    f32_residual: bool,
    offload: &crate::offload::OffloadOptions,
    cache: u64,
    facts: &crate::preflight::Facts,
    effective_limit: Option<u64>,
) -> Result<(u64, Option<crate::moe_store::gguf_load::PlannedMoeOffload>)> {
    use crate::moe_store::gguf_load::plan_gguf_moe_offload_meta;
    use crate::moe_store::gguf_scan::scan_llama4_header_moe_meta;
    use crate::moe_store::{PoolHardwareCaps, PrefillStagingMode};
    use crate::offload::OffloadMode;

    let inventory = ModelByteInventory::from_path(path)?;
    let mtp_all = inventory.mtp_region.as_ref().map_or(0, |r| r.resident_bytes());
    let resident_total = inventory.resident_weight_bytes.saturating_sub(mtp_all);
    let mtp_spine = inventory
        .mtp_region
        .as_ref()
        .filter(|r| r.cycles > 0)
        .map_or(0, |r| r.resident_bytes());
    let spine = inventory.spine_resident_bytes().saturating_sub(mtp_spine);

    let metas = scan_llama4_header_moe_meta(path, header, f32_residual)?;
    if metas.is_empty() {
        return Ok((resident_total, None));
    }
    let total_moe_bytes: u64 = metas.iter().filter_map(|m| m.layer_arena_bytes()).sum();
    let cast_resident_total = spine.saturating_add(total_moe_bytes);

    if device != Device::Gpu
        || !matches!(offload.mode, OffloadMode::Auto | OffloadMode::Moe | OffloadMode::Layer)
    {
        return Ok((cast_resident_total, None));
    }

    let mem_probe = crate::preflight::offload_memory(facts);
    if offload.mode == OffloadMode::Auto
        && effective_limit.is_none()
        && offload.mem_budget_mib.is_none()
        && mem_probe.usable_budget_bytes.is_none()
    {
        return Ok((cast_resident_total, None));
    }
    let caps = PoolHardwareCaps {
        max_buffer_length: crate::context().map_or(usize::MAX / 2, |c| c.device.max_buffer_length()),
        ..PoolHardwareCaps::default()
    };
    let planned = plan_gguf_moe_offload_meta(
        &metas,
        device,
        offload,
        spine,
        cache,
        0,
        0,
        false,
        false,
        &mem_probe,
        effective_limit,
        caps,
    )?;
    let bytes = match &planned.partition {
        None => spine.saturating_add(planned.total_moe_bytes),
        Some(plan) => {
            let staging_bytes = match plan.prefill_mode {
                PrefillStagingMode::OptATwoGpuBanks { bank_bytes } => bank_bytes.saturating_mul(3),
                PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } => bank_bytes.saturating_mul(2),
            };
            spine
                .saturating_add(plan.resident_bytes)
                .saturating_add(plan.total_pool_bytes.max(staging_bytes))
        }
    };
    Ok((bytes, Some(planned)))
}

/// Planned Llama 4 GPU/CPU weight + streamed-arena bytes for standalone `--paged-kv` admission.
#[allow(clippy::too_many_arguments)]
pub(crate) fn llama4_paged_planned_weight_bytes(
    path: &Path,
    header: &crate::gguf::Header,
    device: Device,
    f32_residual: bool,
    offload: &crate::offload::OffloadOptions,
    cache: u64,
    facts: &crate::preflight::Facts,
    effective_limit: Option<u64>,
) -> Result<u64> {
    Ok(plan_llama4_paged_offload(
        path,
        header,
        device,
        f32_residual,
        offload,
        cache,
        facts,
        effective_limit,
    )?
    .0)
}

/// Check the standalone Llama 4 paged working set before opening model weight mappings,
/// returning `Ok(Some(PagedLoadReserve { kv_bytes, budget_bytes }))` when Llama 4 paged KV is
/// active so the GGUF offload planner shares the exact same KV reservation and effective cap.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn precheck_llama4_paged(
    path: &Path,
    device: Device,
    exec_mode: crate::ExecMode,
    attn: Option<crate::AttnImpl>,
    f32_residual: bool,
    cfg: &super::ServeConfig,
    offload: &crate::offload::OffloadOptions,
    slots_auto: bool,
) -> Result<Option<PagedLoadReserve>> {
    if !cfg.paged_kv || !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
        return Ok(None);
    }
    let Ok(header) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    let arch = header
        .metadata
        .iter()
        .find(|(key, _)| key == "general.architecture")
        .and_then(|(_, value)| value.as_str());
    if arch != Some("llama4") {
        return Ok(None);
    }
    let slots = if slots_auto { 1 } else { cfg.slots };
    let radix_cap = super::profile::effective_radix_cap(cfg.profile);
    let cache = super::paged::estimate_path_paged_kv_bytes_with_mode(
        path,
        cfg.ctx_size,
        slots,
        &cfg.kv_config,
        exec_mode,
        device,
        attn,
        f32_residual,
        cfg.prefill_chunk,
        radix_cap,
    )?
    .ok_or_else(|| Error::Format("Llama 4 paged KV geometry: cannot estimate paged KV working set".into()))?;
    let facts = if device == Device::Cpu {
        crate::preflight::probe_cpu()
    } else {
        crate::preflight::probe()
    };
    let host_limit = super::slots::usable_memory(facts.physical_memory, facts.effective_wired_limit());
    let user_limit = offload.mem_budget_mib.map(|mib| mib.saturating_mul(1 << 20));
    let effective_limit = host_limit.into_iter().chain(user_limit).min();
    let weights = llama4_paged_planned_weight_bytes(
        path,
        &header,
        device,
        f32_residual,
        offload,
        cache,
        &facts,
        effective_limit,
    )?;
    let total = weights
        .checked_add(cache)
        .ok_or_else(|| Error::Format(crate::kvcache::pool::ERR_LOCAL_KV_BUDGET_OVERFLOW.into()))?;
    if let Some(limit) = effective_limit
        && total > limit
    {
        return Err(Error::InvalidArgument(format!(
            "--paged-kv: working set requires {total} bytes, exceeding admission budget {limit} bytes"
        )));
    }
    Ok(Some(PagedLoadReserve { kv_bytes: cache, budget_bytes: effective_limit }))
}
