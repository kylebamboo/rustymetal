//! Header-only reservation for router admission.

use super::{estimate_path_kv_bytes, estimate_path_kv_bytes_with_header, estimate_path_weight_bytes, mmproj_bytes_budget};
use crate::kvcache::KvCacheConfig;
use crate::preflight::autotune::{AppliedServeTuneEntry, KvChoice, ModelByteInventory, resolve_checkpoint_tune_profile_with_inventory, solve_auto_kv};
use crate::serve::router::ModelEntryConfig;
use crate::{Error, Result};
use std::path::Path;

/// Per-entry Llama 4 paged KV + effective-cap offload reservation handed from router admission
/// to `load_model_bundle` -> `Gguf::load_model_with_offload_and_kv_reserve`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct RouterPagedLoadReserve {
    pub(crate) kv_bytes: u64,
    pub(crate) budget_bytes: Option<u64>,
    pub(crate) planned_weight_bytes: u64,
}

/// Header-only router admission plan for a model entry against an optional available budget.
#[derive(Clone, Debug)]
pub(crate) struct RouterAdmissionPlan {
    pub(crate) total_bytes: u64,
    pub(crate) tune: AppliedServeTuneEntry,
    pub(crate) load_reserve: Option<RouterPagedLoadReserve>,
    pub(crate) gguf: Option<RouterGgufLoad>,
}

#[derive(Clone, Debug)]
pub(crate) struct RouterGgufLoad {
    pub(crate) header: crate::gguf::GgufHeaderPlan,
    pub(crate) placement: crate::gguf::GgufPlacement,
}

impl RouterAdmissionPlan {
    /// Effective per-entry headroom cap: the tighter of router headroom `avail` and any
    /// host-bounded Llama 4 paged allocation cap (`load_reserve.budget_bytes`).
    pub(crate) fn effective_limit(&self, avail: u64) -> u64 {
        self.load_reserve
            .and_then(|r| r.budget_bytes)
            .map_or(avail, |cap| cap.min(avail))
    }

    /// Whether `self.total_bytes` fits within the effective per-entry headroom cap.
    pub(crate) fn fits(&self, avail: u64) -> bool {
        self.total_bytes <= self.effective_limit(avail)
    }
}

/// Estimate total resident unified memory (`weights + slots * kv`) **without** mapping or
/// allocating model weights, so loads that exceed `memory_budget_bytes` are refused before
/// macOS starts swapping. Return the validated tune entry used for the reservation so the
/// loader applies the same settings even if the cache file changes during admission.
#[cfg(test)]
pub(crate) fn estimate_model_bytes(
    cfg: &ModelEntryConfig,
    profile_path: Option<&Path>,
) -> Result<(u64, AppliedServeTuneEntry)> {
    let plan = estimate_model_bytes_for_budget(cfg, profile_path, None)?;
    Ok((plan.total_bytes, plan.tune))
}

/// Like [`estimate_model_bytes`], additionally planning Llama 4 paged GGUF offload against
/// `min(available_budget_bytes, host_usable_budget)` with `used_bytes = 0`.
#[cfg(test)]
pub(crate) fn estimate_model_bytes_for_budget(
    cfg: &ModelEntryConfig,
    profile_path: Option<&Path>,
    available_budget_bytes: Option<u64>,
) -> Result<RouterAdmissionPlan> {
    estimate_model_bytes_for_router_budget(cfg, profile_path, available_budget_bytes, 0, None)
}

/// Like [`estimate_model_bytes`], additionally planning Llama 4 paged GGUF offload against
/// `min(router_budget_bytes, host_usable_budget).saturating_sub(used_bytes)` so router preload,
/// dynamic load, eviction projection, and GGUF weight allocation share the exact same KV
/// reservation, effective cap, and planned weights.
pub(crate) fn estimate_model_bytes_for_router_budget(
    cfg: &ModelEntryConfig,
    profile_path: Option<&Path>,
    router_budget_bytes: Option<u64>,
    used_bytes: u64,
    host_limit_override: Option<u64>,
) -> Result<RouterAdmissionPlan> {
    prepare_model_admission(cfg, profile_path)?.for_budget(router_budget_bytes, used_bytes, host_limit_override)
}

/// Budget-independent inputs reused for each potential router eviction.
pub(crate) struct PreparedRouterAdmission<'a> {
    cfg: &'a ModelEntryConfig,
    tune: AppliedServeTuneEntry,
    gguf: Option<crate::gguf::GgufHeaderPlan>,
    load: crate::gguf::GgufLoadOptions,
    default_mtp: bool,
    weight_bytes: u64,
    kv_bytes: u64,
    checked_total: bool,
}

pub(crate) fn prepare_model_admission<'a>(
    cfg: &'a ModelEntryConfig,
    profile_path: Option<&Path>,
) -> Result<PreparedRouterAdmission<'a>> {
    let Some(path) = cfg.path.as_deref() else {
        return Err(Error::InvalidArgument(format!(
            "model {:?} has no path configured for dynamic loading",
            cfg.alias
        )));
    };
    crate::serve::fuse_adapter::precheck_entry_fuse(cfg, path)?;
    cfg.validate_paged_kv_startup()?;
    let gguf = if crate::gguf::is_gguf(path) && (cfg.estimated_bytes_override.is_none() || cfg.offload.offload_embed) {
        Some(crate::gguf::GgufHeaderPlan::read(path, &cfg.offload)?)
    } else if cfg.offload.offload_embed {
        return Err(Error::InvalidArgument(crate::gguf::EMBED_REQUIRES_GGUF.into()));
    } else {
        None
    };
    let inventory = gguf.as_ref().and_then(|header| ModelByteInventory::from_gguf_plan(header).ok());
    let mut tune = resolve_checkpoint_tune_profile_with_inventory(
        profile_path, path, cfg.serve.profile, cfg.exec_mode,
        cfg.device == crate::Device::Cpu, cfg.serve.no_tune_profile, inventory.as_ref(),
    );
    if let Some(ov) = cfg.estimated_bytes_override {
        return Ok(PreparedRouterAdmission {
            cfg, tune, gguf: None, load: crate::gguf::GgufLoadOptions::default(), default_mtp: false,
            weight_bytes: ov, kv_bytes: 0, checked_total: false,
        });
    }
    if cfg.serve.mtp_draft_k.is_none() && !cfg.serve.paged_kv && !cfg.serve.embeddings_only {
        crate::serve::profile::unified::apply_preopen_gguf_profile(
            gguf.as_ref(), crate::preflight::autotune::UnifiedProfileMode {
                exec_mode: cfg.exec_mode, device: cfg.device,
                no_tune_profile: cfg.serve.no_tune_profile, recalibrate: cfg.serve.recalibrate || cfg.serve.autotune,
            }, &mut tune,
        );
    }
    let depth = crate::serve::profile::preopen_mtp_depth(&cfg.serve, &tune, cfg.draft_path.is_some(), false);
    let load = crate::gguf::GgufLoadOptions { f32_residual: cfg.f32_residual, skip_mtp: depth == Some(0) };
    let mut planned = cfg.serve.clone();
    if !planned.explicit_tune_overrides.contains(crate::serve::config::ExplicitServeOverrides::PREFILL_CHUNK)
        && let Some(chunk) = tune.serve_knobs.as_ref().and_then(|k| k.prefill_chunk)
    {
        planned.prefill_chunk = planned.prefill_chunk.max(chunk);
        planned.kv_config.prefill_chunk = planned.kv_config.prefill_chunk.map(|n| n.max(chunk));
    }
    use crate::mtp::sidecar::SidecarDraftHead;
    let mut sidecar = cfg.serve.draft_head.as_deref();
    let mut draft = cfg.draft_path.as_deref();
    if let Some(p) = draft && SidecarDraftHead::recognizes(p)? {
        sidecar = draft.take();
    }
    let mut extra_weight_bytes = 0u64;
    if let Some(path) = sidecar {
        extra_weight_bytes = extra_weight_bytes.saturating_add(SidecarDraftHead::artifact_bytes(path)?);
    }
    if let Some(draft) = draft {
        extra_weight_bytes = extra_weight_bytes.saturating_add(estimate_path_weight_bytes(draft)?);
    }
    if let Some(mp) = cfg.serve.mtp_model.as_deref() {
        extra_weight_bytes = extra_weight_bytes.saturating_add(estimate_path_weight_bytes(mp)?);
    }
    extra_weight_bytes = extra_weight_bytes.saturating_add(mmproj_bytes_budget(!cfg.mmproj.is_empty(), &cfg.mmproj)?);

    let nemo = match (&gguf, &inventory) {
        (Some(header), Some(inv)) => crate::serve::admission::NemoChonkAdmission::from_plan(header, inv, cfg.device, &planned, load)?,
        _ => None,
    };
    let kv_bytes = if cfg.serve.embeddings_only || crate::encoder::is_encoder_path(path) {
        0
    } else if cfg.serve.paged_kv {
        estimate_router_paged_kv_bytes(cfg, path)?
    } else {
        // Reserve for either the requested defaults or an applicable cached increase.
        // Keep the larger estimate when a tuned reduction depends on load-time capabilities.
        let (slots, kv_config) = tune_reservation(cfg, &tune);
        let mut total = if let Some(plan) = nemo {
            eprintln!("{}", plan.ledger(slots));
            plan.runtime_bytes(slots)
        } else if kv_config.quant == Some(crate::kvcache::KvQuant::Auto) {
            let inv = inventory.clone().map_or_else(|| ModelByteInventory::from_path(path), Ok)?;
            let facts = if cfg.device == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
            let candidates = inv.auto_kv_candidates(cfg.serve.ctx_size, cfg.serve.prefill_chunk);
            if kv_config.store_dtype == Some(crate::Dtype::F32) {
                candidates[0].saturating_mul(2).saturating_mul(slots as u64)
            } else if kv_config.window.is_some() {
                candidates[0].saturating_mul(slots as u64)
            } else {
                solve_auto_kv(&inv, &facts, cfg.serve.ctx_size, slots, candidates, crate::alloc::max_cached_bytes() as u64)?.1
            }
        } else if let Some((k, v)) = kv_config.quant.and_then(crate::kvcache::KvQuant::sealed_widths) {
            inventory.clone().map_or_else(|| ModelByteInventory::from_path(path), Ok)?
                .sealed_kv_residency_bytes(cfg.serve.ctx_size, cfg.serve.prefill_chunk, k as u64 + v as u64)
                .saturating_mul(slots as u64)
        } else {
            estimate_path_kv_bytes_with_header(path, cfg.serve.ctx_size, slots, &kv_config, gguf.as_ref().map(|h| h.header()))
        };
        if sidecar.is_some() {
            total = total.saturating_add((4 << 20) * slots as u64);
        }
        if let Some(draft) = draft {
            total = total.saturating_add(estimate_path_kv_bytes(draft, cfg.serve.ctx_size, slots, &kv_config.for_draft()));
        }
        total = total.saturating_add(crate::serve::spec_sidecar::mtp_model_kv_bytes(cfg, slots));
        total
    };
    let weight_bytes = if gguf.is_some() { 0 } else { estimate_path_weight_bytes(path)? };
    let checked_total = cfg.serve.paged_kv && if let Some(header) = &gguf {
        header.header().get("general.architecture").and_then(crate::gguf::Value::as_str) == Some("muse-glimmer")
    } else {
        crate::serve::paged::is_muse_paged_header(path)
    };
    Ok(PreparedRouterAdmission {
        cfg, tune, gguf, load, default_mtp: depth.is_none(), kv_bytes, checked_total,
        weight_bytes: weight_bytes.saturating_add(extra_weight_bytes),
    })
}

impl PreparedRouterAdmission<'_> {
    pub(crate) fn for_budget(
        &self, router_budget_bytes: Option<u64>, used_bytes: u64, host_limit_override: Option<u64>,
    ) -> Result<RouterAdmissionPlan> {
        let cfg = self.cfg;
        let kv_bytes = self.kv_bytes;
        let (weight_bytes, load_reserve, gguf) = if let Some(header) = &self.gguf {
            let facts = if cfg.device == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
            let host = host_limit_override
                .or_else(|| crate::serve::slots::usable_memory(facts.physical_memory, facts.effective_wired_limit()));
            let cap = router_budget_bytes.into_iter().chain(host).min()
                .map(|n| n.saturating_sub(used_bytes))
                .into_iter().chain(cfg.offload.mem_budget_mib.and_then(|m| m.checked_mul(1 << 20))).min();
            let placement = header.placement_with_mtp(cfg.device, self.load, &cfg.offload, Some(kv_bytes), cap, self.default_mtp)?;
            let (metal, host) = crate::preflight::planned_gguf_weight_split(header, placement, crate::filemap::map_weight_files());
            let weights = metal.saturating_add(host);
            let reserve = RouterPagedLoadReserve { kv_bytes, budget_bytes: cap, planned_weight_bytes: weights };
            (weights, Some(reserve), Some(RouterGgufLoad { header: header.clone(), placement }))
        } else {
            (0, None, None)
        };
        let weight_bytes = weight_bytes.saturating_add(self.weight_bytes);
        let total_bytes = if self.checked_total {
            weight_bytes.checked_add(kv_bytes).ok_or_else(|| {
                Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
            })?
        } else {
            weight_bytes.saturating_add(kv_bytes)
        };
        Ok(RouterAdmissionPlan { total_bytes, tune: self.tune.clone(), load_reserve, gguf })
    }
}

/// Paged KV + workspace reservation for router admission and GGUF offload planning.
pub(super) fn estimate_router_paged_kv_bytes(cfg: &ModelEntryConfig, path: &Path) -> Result<u64> {
    // Paged serving ignores cached serve knobs, including the tuned prefill chunk.
    let mut kv_est = cfg.serve.kv_config;
    kv_est.prefill_chunk = kv_est.prefill_chunk.or(Some(cfg.serve.prefill_chunk.max(1)));
    let explicit_attn = cfg
        .serve
        .explicit_tune_overrides
        .contains(crate::serve::config::ExplicitServeOverrides::ATTN)
        .then_some(cfg.attn_impl);
    match crate::serve::paged::estimate_path_paged_kv_bytes_with_mode(
        path,
        cfg.serve.ctx_size,
        cfg.serve.slots,
        &kv_est,
        cfg.exec_mode,
        cfg.device,
        explicit_attn,
        cfg.f32_residual,
        cfg.serve.prefill_chunk,
        crate::serve::profile::effective_radix_cap(cfg.serve.profile),
    )? {
        Some(bytes) => Ok(bytes),
        None => {
            let block = crate::kvcache::KV_BLOCK_SIZE;
            let rounded_ctx = cfg
                .serve
                .ctx_size
                .div_ceil(block)
                .max(1)
                .checked_mul(block)
                .ok_or_else(|| Error::InvalidArgument("paged KV context overflows block capacity".into()))?;
            Ok(estimate_path_kv_bytes(path, rounded_ctx, cfg.serve.slots, &kv_est))
        }
    }
}

fn tune_reservation(cfg: &ModelEntryConfig, entry: &AppliedServeTuneEntry) -> (usize, KvCacheConfig) {
    use crate::serve::config::ExplicitServeOverrides as Explicit;

    let mut kv = cfg.serve.kv_config;
    let mut slots = cfg.serve.slots;
    if let Some(knobs) = &entry.serve_knobs {
        let mask = cfg.serve.explicit_tune_overrides;
        if let Some(tuned) = knobs.slots && !mask.contains(Explicit::SLOTS) {
            slots = slots.max(tuned);
        }
        if knobs.kv_quant == Some(KvChoice::F16) && !mask.contains(Explicit::KV_QUANT) {
            kv.quant = None;
        }
    }
    (slots, kv)
}
