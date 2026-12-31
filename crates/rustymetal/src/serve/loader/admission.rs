//! Header-only reservation for router admission.

use super::{estimate_path_kv_bytes, estimate_path_weight_bytes, mmproj_bytes_budget};
use crate::kvcache::{KvCacheConfig, KvQuant};
use crate::preflight::autotune::{AppliedServeTuneEntry, KvChoice, ModelByteInventory, auto_kv_prefers_dense, resolve_checkpoint_tune_profile_with_inventory};
use crate::serve::router::ModelEntryConfig;
use crate::{Error, Result};
use std::path::Path;

/// GGUF weight and KV reservation from header placement, including planned owned embedding bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct RouterPagedLoadReserve {
    pub(crate) kv_bytes: u64,
    pub(crate) budget_bytes: Option<u64>,
    pub(crate) planned_weight_bytes: u64,
    pub(crate) planned_embed_host_bytes: u64,
}

impl RouterPagedLoadReserve {
    pub(super) fn owned_embed_delta(&self, model: &crate::nn::LlamaModel) -> u64 {
        (model.host_only_embed_owned_bytes() as u64).saturating_sub(self.planned_embed_host_bytes)
    }
}

/// Header-only router admission plan for a model entry against an optional available budget.
#[derive(Clone, Debug)]
pub(crate) struct RouterAdmissionPlan {
    pub(crate) total_bytes: u64,
    pub(crate) tune: AppliedServeTuneEntry,
    pub(crate) load_reserve: Option<RouterPagedLoadReserve>,
    pub(crate) cap: Option<u64>,
    pub(crate) shared_limit: Option<u64>,
    pub(super) auto_kv: Option<AdmittedAutoKv>,
    pub(crate) gguf: Option<RouterGgufLoad>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AdmittedAutoKv {
    pub(super) quant: Option<KvQuant>,
    pub(super) bytes: u64,
    pub(super) slots: usize,
    pub(super) chunk: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct RouterGgufLoad {
    pub(crate) header: crate::gguf::GgufHeaderPlan,
    pub(crate) placement: crate::gguf::GgufPlacement,
}

impl RouterAdmissionPlan {
    /// Limit this entry by its per-model cap and the remaining router and usable host budgets.
    pub(crate) fn effective_limit(&self, avail: u64) -> u64 {
        self.cap.map_or(avail, |cap| cap.min(avail))
    }

    /// Whether `self.total_bytes` fits within the effective per-entry headroom cap.
    pub(crate) fn fits(&self, avail: u64) -> bool {
        self.total_bytes <= self.effective_limit(avail)
    }
}

/// Emit one fail-open supplementary diagnostic line after a final routed model-load refusal
/// (invoked strictly outside the router admission mutex; preserves original HTTP status/body).
pub(crate) fn emit_router_load_refusal(cfg: &ModelEntryConfig) {
    let Some(path) = cfg.path.as_deref() else {
        return;
    };
    crate::preflight::check::hook::emit_on_load_refusal(
        &crate::preflight::check::hook::ModelLoadHookContext {
            path,
            device: cfg.device,
            exec_mode: cfg.exec_mode,
            ctx_tokens: Some(cfg.serve.ctx_size),
            kv_quant: cfg.serve.kv_config.quant,
            slots: cfg.serve.slots.max(1),
        },
    );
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
    facts: crate::moe_store::gguf_load::PlanningFacts,
    tune: AppliedServeTuneEntry,
    gguf: Option<crate::gguf::GgufHeaderPlan>,
    load: crate::gguf::GgufLoadOptions,
    default_mtp: bool,
    weight_bytes: u64,
    kv_bytes: u64,
    kv_bytes_skip_mtp: Option<u64>,
    auto_kv: Option<AutoKvReservation>,
    checked_total: bool,
}

pub(crate) fn prepare_model_admission<'a>(
    cfg: &'a ModelEntryConfig,
    profile_path: Option<&Path>,
) -> Result<PreparedRouterAdmission<'a>> {
    prepare_model_admission_with_header(cfg, profile_path, None)
}

pub(crate) fn prepare_model_admission_with_header<'a>(
    cfg: &'a ModelEntryConfig,
    profile_path: Option<&Path>,
    checked: Option<crate::gguf::GgufHeaderPlan>,
) -> Result<PreparedRouterAdmission<'a>> {
    let Some(path) = cfg.path.as_deref() else {
        return Err(Error::InvalidArgument(format!(
            "model {:?} has no path configured for dynamic loading",
            cfg.alias
        )));
    };
    crate::serve::fuse_adapter::precheck_entry_fuse(cfg, path)?;
    cfg.validate_paged_kv_startup()?;
    let gguf = if checked.is_some() {
        checked
    } else if crate::gguf::is_gguf(path) && (cfg.estimated_bytes_override.is_none() || cfg.offload.offload_embed) {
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
    let facts = crate::moe_store::gguf_load::planning_facts(cfg.device);
    if let Some(ov) = cfg.estimated_bytes_override {
        return Ok(PreparedRouterAdmission {
            cfg, facts, tune, gguf: None, load: crate::gguf::GgufLoadOptions::default(), default_mtp: false,
            weight_bytes: ov, kv_bytes: 0, kv_bytes_skip_mtp: None, auto_kv: None, checked_total: false,
        });
    }
    let contiguous = !cfg.serve.paged_kv && !cfg.serve.embeddings_only;
    let cached_mtp = contiguous && cfg.serve.mtp_draft_k.is_none() && gguf.as_ref().is_some_and(|h| h.has_bundled_mtp());
    let cached_auto_kv = contiguous && cfg.serve.kv_config.quant == Some(KvQuant::Auto);
    let unified = if cached_mtp || cached_auto_kv {
        crate::serve::profile::unified::read_preopen_profile(
            path, gguf.as_ref(), crate::preflight::autotune::UnifiedProfileMode {
                exec_mode: cfg.exec_mode, device: cfg.device,
                no_tune_profile: cfg.serve.no_tune_profile, recalibrate: cfg.serve.recalibrate || cfg.serve.autotune,
            }, &facts,
        )
    } else {
        None
    };
    if cached_mtp && let Some(k) = unified.as_ref().and_then(|p| p.serve_knobs.spec_k) {
        tune.serve_knobs.get_or_insert_with(Default::default).spec_k = Some(k);
    }
    let depth = crate::serve::profile::preopen_mtp_depth(&cfg.serve, &tune, cfg.draft_path.is_some(), false);
    let load = crate::gguf::GgufLoadOptions { f32_residual: cfg.f32_residual, skip_mtp: depth == Some(0) };
    let mut planned = cfg.serve.clone();
    if !planned.explicit_tune_overrides.contains(crate::serve::config::ExplicitServeOverrides::PREFILL_CHUNK)
        && let Some(chunk) = unified.as_ref().and_then(|p| p.serve_knobs.prefill_chunk)
            .or_else(|| tune.serve_knobs.as_ref().and_then(|k| k.prefill_chunk))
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
    let mut auto_kv = None;
    let (kv_bytes, kv_bytes_skip_mtp) = if cfg.serve.embeddings_only || crate::encoder::is_encoder_path(path) {
        (0, None)
    } else if cfg.serve.paged_kv {
        (estimate_router_paged_kv_bytes(cfg, path)?, None)
    } else {
        // Reserve for either the requested defaults or an applicable cached increase.
        // Keep the larger estimate when a tuned reduction depends on load-time capabilities.
        let (mut slots, kv_config) = tune_reservation(cfg, &tune);
        if !cfg.serve.explicit_tune_overrides.contains(crate::serve::config::ExplicitServeOverrides::SLOTS)
            && let Some(tuned) = unified.as_ref().and_then(|p| p.serve_knobs.slots)
        {
            slots = slots.max(tuned);
        }
        let kv_bytes_skip_mtp = match (&gguf, &inventory) {
            (Some(header), Some(inv)) if nemo.is_some() && depth.is_none() && !load.skip_mtp && header.has_bundled_mtp() => {
                let disabled = crate::gguf::GgufLoadOptions { skip_mtp: true, ..load };
                crate::serve::admission::NemoChonkAdmission::from_plan(header, inv, cfg.device, &planned, disabled)?
                    .map(|plan| plan.runtime_bytes(slots))
            }
            _ => None,
        };
        let total = if let Some(plan) = nemo {
            eprintln!("{}", plan.ledger(slots));
            plan.runtime_bytes(slots)
        } else if kv_config.quant == Some(KvQuant::Auto) {
            let inv = inventory.clone().map_or_else(|| ModelByteInventory::from_path(path), Ok)?;
            let mut auto = AutoKvReservation::new(inv, slots, &planned, kv_config, path, gguf.as_ref());
            if unified.as_ref().is_some_and(|p| p.rejects_sealed_kv()) {
                auto.sealed = None;
            }
            auto_kv = Some(auto);
            0
        } else if inventory.is_none() && kv_config.quant.is_some_and(KvQuant::is_sealed) {
            let inv = ModelByteInventory::from_path(path)?;
            super::contiguous_kv_bytes(path, gguf.as_ref(), Some(&inv), &planned, slots, &kv_config)
        } else {
            super::contiguous_kv_bytes(path, gguf.as_ref(), inventory.as_ref(), &planned, slots, &kv_config)
        };
        let mut extra = if sidecar.is_some() { (4 << 20) * slots as u64 } else { 0 };
        if let Some(draft) = draft {
            extra = extra.saturating_add(estimate_path_kv_bytes(draft, cfg.serve.ctx_size, slots, &kv_config.for_draft()));
        }
        extra = extra.saturating_add(crate::serve::spec_sidecar::mtp_model_kv_bytes(cfg, slots));
        (total.saturating_add(extra), kv_bytes_skip_mtp.map(|bytes| bytes.saturating_add(extra)))
    };
    let weight_bytes = if gguf.is_some() { 0 } else { estimate_path_weight_bytes(path)? };
    let checked_total = cfg.serve.paged_kv && if let Some(header) = &gguf {
        header.header().get("general.architecture").and_then(crate::gguf::Value::as_str) == Some("muse-glimmer")
    } else {
        crate::serve::paged::is_muse_paged_header(path)
    };
    Ok(PreparedRouterAdmission {
        cfg, facts, tune, gguf, load, default_mtp: depth.is_none(), kv_bytes, kv_bytes_skip_mtp, auto_kv, checked_total,
        weight_bytes: weight_bytes.saturating_add(extra_weight_bytes),
    })
}

struct AutoKvReservation {
    inventory: ModelByteInventory,
    slots: usize,
    chunk: usize,
    dense: u64,
    sealed: Option<[(KvQuant, u64); 2]>,
}

impl AutoKvReservation {
    fn new(
        inventory: ModelByteInventory, slots: usize, cfg: &crate::serve::ServeConfig,
        kv: KvCacheConfig, path: &Path, gguf: Option<&crate::gguf::GgufHeaderPlan>,
    ) -> Self {
        use crate::preflight::autotune::KvQuantCap;
        let chunk = kv.prefill_chunk.unwrap_or(cfg.prefill_chunk);
        let dense = if kv.window.is_some() {
            super::contiguous_kv_bytes(path, gguf, Some(&inventory), cfg, slots, &KvCacheConfig { quant: None, ..kv })
        } else {
            let [dense, ..] = inventory.auto_kv_candidates(cfg.ctx_size, chunk);
            let element_multiplier = if kv.store_dtype == Some(crate::Dtype::F32) { 2 } else { 1 };
            dense.saturating_mul(element_multiplier).saturating_mul(slots as u64)
        };
        let caps = &inventory.arch_caps;
        let sealed = (matches!(caps.kv_quant_cap, KvQuantCap::SealedTq4 { .. })
            && !inventory.is_mla && kv.window.is_none()
            && kv.store_dtype != Some(crate::Dtype::F32)
            && (caps.swa_window.is_none() || caps.swa_layer_count != 0))
            .then(|| {
                let topology = crate::kvcache::topology::GlobalKvBudget {
                    global_kv_layers: caps.global_layer_count,
                    global_kv_heads: caps.global_layer_count.saturating_mul(caps.min_kv_heads),
                    global_kv_dims: caps.global_layer_count.saturating_mul(caps.min_kv_heads).saturating_mul(caps.max_head_dim),
                };
                if topology.is_narrow_bottleneck() || caps.swa_layer_count != 0 {
                    let bytes = inventory.sealed_kv_residency_bytes(cfg.ctx_size, chunk, 8).saturating_mul(slots as u64);
                    [(KvQuant::SealedTq4, bytes); 2]
                } else {
                    let [_, medium, small] = inventory.auto_kv_candidates(cfg.ctx_size, chunk);
                    [(KvQuant::TqK4V2, medium.saturating_mul(slots as u64)), (KvQuant::TqK3V2, small.saturating_mul(slots as u64))]
                }
            });
        Self { inventory, slots, chunk, dense, sealed }
    }
}

impl PreparedRouterAdmission<'_> {
    pub(crate) fn for_budget(
        &self, router_budget_bytes: Option<u64>, used_bytes: u64, host_limit_override: Option<u64>,
    ) -> Result<RouterAdmissionPlan> {
        let cfg = self.cfg;
        let host = host_limit_override.or_else(|| {
            crate::serve::slots::usable_memory(self.facts.physical_memory, self.facts.effective_wired_limit())
        });
        let shared_limit = router_budget_bytes.into_iter().chain(host).min();
        let cap = shared_limit.map(|n| n.saturating_sub(used_bytes))
            .into_iter().chain(cfg.offload.mem_budget_mib.and_then(|m| m.checked_mul(1 << 20))).min();
        let place = |kv_bytes, auto_kv| {
            self.place(kv_bytes, cap, auto_kv).map(|mut plan| {
                plan.shared_limit = shared_limit;
                plan
            })
        };
        let Some(auto) = &self.auto_kv else {
            return Ok(place(self.kv_bytes, None)?);
        };
        let dense_kv = self.kv_bytes.saturating_add(auto.dense);
        let dense = place(dense_kv, Some(AdmittedAutoKv { quant: None, bytes: auto.dense, slots: auto.slots, chunk: auto.chunk }));
        let Some(sealed) = auto.sealed else {
            return Ok(dense?);
        };
        let avail = cap.unwrap_or(u64::MAX);
        if let Ok(plan) = &dense {
            let weights_and_extra = plan.total_bytes.saturating_sub(auto.dense);
            let pool = avail.saturating_sub(weights_and_extra);
            if plan.fits(avail) && auto_kv_prefers_dense(&auto.inventory, cfg.serve.ctx_size, auto.slots, auto.dense, pool) {
                return Ok(dense?);
            }
        } else if dense.as_ref().is_err_and(|e| !e.is_partition_budget_failure()) {
            return Ok(dense?);
        }
        for (quant, bytes) in sealed {
            let selected = AdmittedAutoKv { quant: Some(quant), bytes, slots: auto.slots, chunk: auto.chunk };
            match place(self.kv_bytes.saturating_add(bytes), Some(selected)) {
                Ok(plan) if plan.fits(avail) => return Ok(plan),
                Err(e) if !e.is_partition_budget_failure() => return Err(e.into()),
                _ => {}
            }
        }
        Ok(dense?)
    }

    fn place(
        &self, kv_bytes: u64, cap: Option<u64>, auto_kv: Option<AdmittedAutoKv>,
    ) -> std::result::Result<RouterAdmissionPlan, crate::moe_store::gguf_load::MoePlanningError> {
        let cfg = self.cfg;
        let (weight_bytes, kv_bytes, load_reserve, gguf) = if let Some(header) = &self.gguf {
            let map = crate::filemap::map_weight_files();
            let placement = header.placement_with_mtp_for_facts(
                cfg.device, self.load, &cfg.offload, Some(kv_bytes), self.kv_bytes_skip_mtp,
                cap.map(|n| n.saturating_sub(self.weight_bytes)), self.default_mtp, &self.facts,
            )?;
            let (metal, host) = crate::preflight::planned_gguf_weight_split(header, &placement, map);
            let weights = metal.saturating_add(host);
            let planned_embed_host_bytes = if !map && placement.offload_embed { header.embed_file_bytes() } else { 0 };
            let kv_bytes = placement.kv_reserve_bytes.unwrap_or(kv_bytes);
            let reserve = RouterPagedLoadReserve { kv_bytes, budget_bytes: cap, planned_weight_bytes: weights, planned_embed_host_bytes };
            (weights, kv_bytes, Some(reserve), Some(RouterGgufLoad { header: header.clone(), placement }))
        } else {
            (0, kv_bytes, None, None)
        };
        let weight_bytes = weight_bytes.saturating_add(self.weight_bytes);
        let total_bytes = if self.checked_total {
            weight_bytes.checked_add(kv_bytes).ok_or_else(|| {
                Error::InvalidArgument(crate::kvcache::pool::geom::ERR_LOCAL_KV_BUDGET_OVERFLOW.into())
            })?
        } else {
            weight_bytes.saturating_add(kv_bytes)
        };
        Ok(RouterAdmissionPlan { total_bytes, tune: self.tune.clone(), load_reserve, gguf, cap, shared_limit: None, auto_kv })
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
