//! Header-only reservation for router admission.

use super::{estimate_path_kv_bytes, estimate_path_weight_bytes, mmproj_bytes_budget};
use crate::kvcache::KvCacheConfig;
use crate::preflight::autotune::{AppliedServeTuneEntry, KvChoice, ModelByteInventory, resolve_checkpoint_tune_profile, solve_auto_kv};
use crate::serve::router::ModelEntryConfig;
use crate::{Error, Result};
use std::path::Path;

/// Estimate total resident unified memory (`weights + slots * kv`) **without** mapping or
/// allocating model weights, so loads that exceed `memory_budget_bytes` are refused before
/// macOS starts swapping. Return the validated tune entry used for the reservation so the
/// loader applies the same settings even if the cache file changes during admission.
pub(crate) fn estimate_model_bytes(
    cfg: &ModelEntryConfig,
    profile_path: Option<&Path>,
) -> Result<(u64, AppliedServeTuneEntry)> {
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
        return Ok((ov, tune));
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
    let nemo = crate::serve::admission::NemoChonkAdmission::from_path(path, cfg.device, &planned, load)?;
    let mut weight_bytes = match nemo { Some(plan) => plan.weights, None => estimate_path_weight_bytes(path)? };
    use crate::mtp::sidecar::SidecarDraftHead;
    let mut sidecar = cfg.serve.draft_head.as_deref();
    let mut draft = cfg.draft_path.as_deref();
    if let Some(p) = draft && SidecarDraftHead::recognizes(p)? {
        sidecar = draft.take();
    }
    if let Some(path) = sidecar {
        weight_bytes = weight_bytes.saturating_add(SidecarDraftHead::artifact_bytes(path)?);
    }
    if let Some(draft) = draft {
        weight_bytes = weight_bytes.saturating_add(estimate_path_weight_bytes(draft)?);
    }
    if let Some(mp) = cfg.serve.mtp_model.as_deref() {
        weight_bytes = weight_bytes.saturating_add(estimate_path_weight_bytes(mp)?);
    }
    weight_bytes = weight_bytes.saturating_add(mmproj_bytes_budget(!cfg.mmproj.is_empty(), &cfg.mmproj)?);
    let kv_bytes = if cfg.serve.embeddings_only || crate::encoder::is_encoder_path(path) {
        0
    } else if cfg.serve.paged_kv {
        // Paged serving ignores cached serve knobs, including the tuned prefill chunk.
        let mut kv_est = cfg.serve.kv_config;
        kv_est.prefill_chunk = kv_est.prefill_chunk.or(Some(cfg.serve.prefill_chunk.max(1)));
        let radix_cap = crate::serve::profile::effective_radix_cap(cfg.serve.profile);
        let explicit_attn = cfg
            .serve
            .explicit_tune_overrides
            .contains(crate::serve::config::ExplicitServeOverrides::ATTN)
            .then_some(cfg.attn_impl);
        let muse_est = crate::serve::paged::estimate_path_paged_kv_bytes_muse_checked(
            path,
            cfg.serve.ctx_size,
            cfg.serve.slots,
            &kv_est,
            cfg.f32_residual,
            cfg.exec_mode,
            explicit_attn,
            cfg.serve.prefill_chunk,
            radix_cap,
        )?;
        match match muse_est {
            Some(bytes) => Some(bytes),
            None => crate::serve::paged::estimate_path_paged_kv_bytes_checked(
                path,
                cfg.serve.ctx_size,
                cfg.serve.slots,
                &kv_est,
                cfg.exec_mode == crate::ExecMode::Fast && cfg.device == crate::Device::Gpu,
                cfg.serve.prefill_chunk,
                radix_cap,
            )?,
        } {
            Some(bytes) => bytes,
            None => {
                let block = crate::kvcache::KV_BLOCK_SIZE;
                let rounded_ctx = cfg.serve.ctx_size.div_ceil(block).max(1).checked_mul(block)
                    .ok_or_else(|| Error::InvalidArgument("paged KV context overflows block capacity".into()))?;
                estimate_path_kv_bytes(path, rounded_ctx, cfg.serve.slots, &kv_est)
            }
        }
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
        let total = weight_bytes.checked_add(kv_bytes).ok_or_else(|| {
            Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
        })?;
        return Ok((total, tune));
    }
    Ok((weight_bytes.saturating_add(kv_bytes), tune))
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
