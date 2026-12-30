//! Header-only reservation for router admission.

use super::{estimate_path_kv_bytes, estimate_path_weight_bytes, mmproj_bytes_budget};
use crate::kvcache::KvCacheConfig;
use crate::preflight::autotune::{AppliedServeTuneEntry, KvChoice, ModelByteInventory, resolve_checkpoint_tune_profile, solve_auto_kv};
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

fn try_llama4_gguf_header(path: &Path) -> Option<crate::gguf::Header> {
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }
    let h = crate::gguf::parse_header_from_file(path).ok()?;
    let arch = h
        .metadata
        .iter()
        .find(|(k, _)| k == "general.architecture")
        .and_then(|(_, v)| v.as_str());
    (arch == Some("llama4")).then_some(h)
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
    let Some(path) = cfg.path.as_deref() else {
        return Err(Error::InvalidArgument(format!(
            "model {:?} has no path configured for dynamic loading",
            cfg.alias
        )));
    };
    crate::serve::fuse_adapter::precheck_entry_fuse(cfg, path)?;
    cfg.validate_paged_kv_startup()?;
    let tune = resolve_checkpoint_tune_profile(
        profile_path, path, cfg.serve.profile, cfg.exec_mode,
        cfg.device == crate::Device::Cpu, cfg.serve.no_tune_profile,
    );
    if let Some(ov) = cfg.estimated_bytes_override {
        return Ok(RouterAdmissionPlan { total_bytes: ov, tune, load_reserve: None });
    }
    let skip_mtp = cfg.serve.mtp_draft_k == Some(0) || cfg.draft_path.is_some()
        || cfg.serve.draft_head.is_some() || cfg.serve.fuse_adapter.is_some();
    let load = crate::gguf::GgufLoadOptions { f32_residual: cfg.f32_residual, skip_mtp };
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

    if cfg.serve.paged_kv
        && !cfg.serve.embeddings_only
        && !crate::encoder::is_encoder_path(path)
        && let Some(header) = try_llama4_gguf_header(path)
    {
        let kv_bytes = estimate_router_paged_kv_bytes(cfg, path)?;
        let facts = if cfg.device == crate::Device::Cpu {
            crate::preflight::probe_cpu()
        } else {
            crate::preflight::probe()
        };
        let host_limit = host_limit_override
            .or_else(|| crate::serve::slots::usable_memory(facts.physical_memory, facts.effective_wired_limit()));
        let effective_total = router_budget_bytes.into_iter().chain(host_limit).min();
        let cap = effective_total.map(|limit| limit.saturating_sub(used_bytes));
        let (planned_weight_bytes, _) = crate::serve::admission::plan_llama4_paged_offload(
            path,
            &header,
            cfg.device,
            cfg.f32_residual,
            &crate::offload::OffloadOptions::default(),
            kv_bytes,
            &facts,
            cap,
        )?;
        let total_bytes = planned_weight_bytes
            .saturating_add(extra_weight_bytes)
            .saturating_add(kv_bytes);
        return Ok(RouterAdmissionPlan {
            total_bytes,
            tune,
            load_reserve: Some(RouterPagedLoadReserve {
                kv_bytes,
                budget_bytes: cap,
                planned_weight_bytes,
            }),
        });
    }

    let nemo = crate::serve::admission::NemoChonkAdmission::from_path(path, cfg.device, &planned, load)?;
    let weight_bytes = match nemo { Some(plan) => plan.weights, None => estimate_path_weight_bytes(path)? }
        .saturating_add(extra_weight_bytes);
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
            let inv = ModelByteInventory::from_path(path)?;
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
            crate::preflight::autotune::ModelByteInventory::from_path(path)?
                .sealed_kv_residency_bytes(cfg.serve.ctx_size, cfg.serve.prefill_chunk, k as u64 + v as u64)
                .saturating_mul(slots as u64)
        } else {
            estimate_path_kv_bytes(path, cfg.serve.ctx_size, slots, &kv_config)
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
    if cfg.serve.paged_kv && crate::serve::paged::is_muse_paged_header(path) {
        let total_bytes = weight_bytes.checked_add(kv_bytes).ok_or_else(|| {
            Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
        })?;
        return Ok(RouterAdmissionPlan { total_bytes, tune, load_reserve: None });
    }
    Ok(RouterAdmissionPlan {
        total_bytes: weight_bytes.saturating_add(kv_bytes),
        tune,
        load_reserve: None,
    })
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
