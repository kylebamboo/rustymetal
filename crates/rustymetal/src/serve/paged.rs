//! Block-paged KV scheduler state, validation, memory sizing, 2-tier LRU reclamation, and
//! prefix-reuse helpers for `rustymetal serve --paged-kv`.

pub(crate) mod batch;
mod estimate;
mod muse;
mod estimate_llama4;
pub(crate) mod radix;
pub(crate) mod spill;
pub(crate) mod step;

#[cfg(test)]
pub(crate) use self::estimate::estimate_path_paged_kv_bytes;
pub(crate) use self::estimate::{estimate_path_paged_kv_bytes_checked, estimate_path_paged_kv_bytes_with_mode};
pub(crate) use self::muse::{estimate_path_paged_kv_bytes_muse_checked, is_muse_paged_header};
pub use self::estimate::{resolve_path_paged_kv_auto, validate_and_resolve_path_paged_kv_gemma4, validate_path_paged_kv_gemma4, validate_path_paged_kv_nemotron_h};
pub use self::estimate_llama4::{validate_and_resolve_path_paged_kv_llama4, validate_path_paged_kv_llama4};
pub use self::muse::{validate_and_resolve_path_paged_kv_muse, validate_path_paged_kv_muse, validate_path_paged_kv_muse_with};
use self::radix::PagedRadixCache;
use super::ServeConfig;
use super::engine::SharedScheduler;
use super::radix::{ActiveJob, EngineSlot, ReusePlan};
use crate::kvcache::{KV_BLOCK_SIZE, KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq};
use crate::kvcache::tq4::paged_sealed;
use crate::nn::LlamaModel;
use crate::{AttnImpl, Device, Error, ExecMode, Result};

/// Pinned HTTP 400 error message for `/v1/rerank` when `--paged-kv` is active.
pub(crate) const ERR_PAGED_RERANK: &str = "paged_kv: /v1/rerank is not supported with --paged-kv";

/// Per-slot KV backing store: strictly contiguous OR strictly paged (zero silent fallback).
pub(in crate::serve) enum SlotKv {
    Contiguous(Box<KvCache>),
    Paged(PagedSeq),
}

impl From<KvCache> for SlotKv {
    fn from(c: KvCache) -> Self {
        Self::Contiguous(Box::new(c))
    }
}

impl SlotKv {
    pub(in crate::serve) fn is_paged(&self) -> bool { matches!(self, Self::Paged(_)) }
    pub(in crate::serve) fn len(&self) -> usize { match self { Self::Contiguous(c) => c.len(), Self::Paged(s) => s.len() } }
    pub(in crate::serve) fn is_empty(&self) -> bool { self.len() == 0 }
    pub(in crate::serve) fn has_recurrent_state(&self) -> bool { match self { Self::Contiguous(c) => c.has_recurrent_state(), Self::Paged(s) => s.has_recurrent_state() } }
    pub(in crate::serve) fn as_contiguous(&self) -> Option<&KvCache> { match self { Self::Contiguous(c) => Some(c), Self::Paged(_) => None } }
    pub(in crate::serve) fn as_contiguous_mut(&mut self) -> Option<&mut KvCache> { match self { Self::Contiguous(c) => Some(c), Self::Paged(_) => None } }
    pub(in crate::serve) fn as_paged(&self) -> Option<&PagedSeq> { match self { Self::Paged(s) => Some(s), Self::Contiguous(_) => None } }
    pub(in crate::serve) fn reusable_prefix(&self, len: usize) -> usize { self.as_paged().map_or(len, |seq| seq.reusable_prefix(len)) }
    pub(in crate::serve) fn as_paged_mut(&mut self) -> Option<&mut PagedSeq> { match self { Self::Paged(s) => Some(s), Self::Contiguous(_) => None } }
    pub(in crate::serve) fn require_contiguous(&self) -> Result<&KvCache> { self.as_contiguous().ok_or_else(|| Error::Internal("expected contiguous KvCache on paged slot".into())) }
    pub(in crate::serve) fn require_contiguous_mut(&mut self) -> Result<&mut KvCache> { self.as_contiguous_mut().ok_or_else(|| Error::Internal("expected contiguous KvCache on paged slot".into())) }
    pub(in crate::serve) fn require_paged_mut(&mut self) -> Result<&mut PagedSeq> { self.as_paged_mut().ok_or_else(|| Error::Internal("expected PagedSeq on contiguous slot".into())) }
    pub(in crate::serve) fn config_chunk(&self) -> Option<usize> { match self { Self::Contiguous(c) => c.config().chunk(), Self::Paged(_) => None } }
    pub(in crate::serve) fn is_windowed(&self) -> bool { match self { Self::Contiguous(c) => c.config().window.is_some(), Self::Paged(_) => false } }
    pub(in crate::serve) fn is_quantised(&self) -> bool { match self { Self::Contiguous(c) => c.config().quant.is_some(), Self::Paged(_) => false } }
}

/// Mutable paged KV pool + CoW [`PagedRadixCache`] owned by `EngineState` when `--paged-kv` is on.
pub struct PagedEngineState {
    pub(crate) pool: PagedKvPool,
    pub(crate) radix: PagedRadixCache,
    pub(crate) num_blocks: usize,
    pub(crate) spill: Option<super::spill_arena::PagedSpillRuntime>,
}

impl PagedEngineState {
    /// Test-only hook to override pool block capacity for deterministic overcommit / HTTP 503
    /// slot-isolation tests without adding any CLI or JSON flag.
    #[doc(hidden)]
    pub fn set_test_block_cap(cfg: &mut ServeConfig, num_blocks: usize) {
        cfg.paged_kv_test_blocks = Some(num_blocks.max(1));
    }

    /// Construct the paged engine state for `model` after validating eligibility and usable memory.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &LlamaModel,
        kv_cfg: KvCacheConfig,
        num_slots: usize,
        ctx_size: usize,
        test_blocks_override: Option<usize>,
        radix_cap_override: Option<usize>,
        kv_spill: &super::spill_arena::KvSpillConfig,
        usable_override: Option<u64>,
    ) -> Result<Self> {
        let sealed = kv_cfg.quant.is_some_and(KvQuant::is_sealed);
        let block = if sealed { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
        let num_blocks = test_blocks_override
            .unwrap_or_else(|| configured_pool_blocks(num_slots, ctx_size, sealed))
            .max(1);
        let geom = PagedPoolGeometry::from_model(model, &kv_cfg)?;
        kv_cfg.validate(PagedKvPool::validation_dim(geom.head_dim, kv_cfg.quant))?;
        kv_cfg.check_activation(model.activation_dtype())?;
        kv_spill.validate(true, sealed && model.exec_mode == ExecMode::Fast && model.device == Device::Gpu)?;
        let raw = muse::muse_paged_raw_bytes_checked(model, &kv_cfg, ctx_size, num_slots, radix_cap_override)?
            .unwrap_or_else(|| paged_raw_bytes_for_ctx(model, &kv_cfg, ctx_size, num_slots, radix_cap_override));
        let resident = paged_resident_weight_bytes(model, model.weight_bytes() as u64);
        check_paged_pool_budget(model, &kv_cfg, num_blocks, resident.saturating_add(raw as u64), usable_override)?;
        let pool = PagedKvPool::for_model(model, num_blocks, block, &kv_cfg)?;
        let spill = if kv_spill.enabled() {
            let rt = super::spill_arena::PagedSpillRuntime::new(num_slots, pool.layers(), kv_spill.clone())?;
            pool.set_on_block_free(rt.arena.invalidation_hook());
            Some(rt)
        } else {
            None
        };
        eprintln!(
            "rustymetal serve: paged_kv=true (blocks={num_blocks}, block_size={block}{})",
            if spill.is_some() { ", kv_spill=true" } else { "" }
        );
        if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
            eprintln!("--paged-kv: prefix reuse disabled for dynamic RoPE scaling");
        }
        let radix = PagedRadixCache::new(num_slots, radix_cap_override);
        Ok(Self { pool, radix, num_blocks, spill })
    }

    pub(crate) fn num_blocks(&self) -> usize {
        self.num_blocks
    }
}

/// Deadlock-free default pool capacity: `slots * ceil(ctx_size / KV_BLOCK_SIZE)`.
pub(crate) fn default_pool_blocks(slots: usize, ctx_size: usize) -> usize {
    slots
        .max(1)
        .saturating_mul(ctx_size.div_ceil(KV_BLOCK_SIZE).max(1))
}

fn configured_pool_blocks(slots: usize, ctx: usize, sealed: bool) -> usize {
    if sealed { slots.max(1).saturating_mul(paged_sealed::pages(ctx).max(1)) }
    else { default_pool_blocks(slots, ctx) }
}

/// Physical page count and page size for one serving slot after KV mode resolution.
pub fn paged_slot_geometry(ctx: usize, quant: Option<KvQuant>) -> (usize, usize) {
    let sealed = quant.is_some_and(KvQuant::is_sealed);
    let size = if sealed { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
    (configured_pool_blocks(1, ctx, sealed), size)
}

/// Resident weight bytes for paged pool budgeting, including streamed GPU expert arenas
/// allocated outside `model.weight_bytes()` on Nemotron-H and Llama 4 MoE models.
#[doc(hidden)]
pub fn paged_resident_weight_bytes(model: &LlamaModel, weight_bytes: u64) -> u64 {
    if matches!(model.arch_id(), crate::nn::ArchId::NemotronH | crate::nn::ArchId::Llama4)
        && model.device == crate::Device::Gpu
    {
        let owned = crate::alloc::owned_bytes().max(0) as u64;
        let mapped = crate::alloc::mapped_view_bytes().max(0) as u64;
        weight_bytes.max(owned.saturating_add(mapped))
    } else {
        weight_bytes
    }
}

/// Raw sinks, active tails, sparse forests, per-slot/radix recurrent states, SWA rings, and
/// open Llama 4 iRoPE chunks reserved outside the paged KV block pool (uncapped).
pub fn paged_raw_bytes(model: &LlamaModel, kv: &KvCacheConfig, slots: usize, radix_cap: Option<usize>) -> usize {
    paged_raw_bytes_inner(model, kv, None, slots, radix_cap)
}

/// Like [`paged_raw_bytes`], sizing Muse exact global scratch and capping Llama 4 local iRoPE
/// chunks/workspace for the configured `ctx_size`.
pub fn paged_raw_bytes_for_ctx(model: &LlamaModel, kv: &KvCacheConfig, ctx_size: usize, slots: usize, radix_cap: Option<usize>) -> usize {
    paged_raw_bytes_inner(model, kv, (ctx_size > 0).then_some(ctx_size), slots, radix_cap)
}

fn paged_raw_bytes_inner(model: &LlamaModel, kv: &KvCacheConfig, ctx_size: Option<usize>, slots: usize, radix_cap: Option<usize>) -> usize {
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let (layers, hkv, head_dim) = PagedPoolGeometry::estimate_dims(model);
    let sealed_raw = if kv.quant.is_some_and(KvQuant::is_sealed) {
        paged_sealed::seal_tx::raw_estimate(layers, hkv, head_dim, kv.dyadic_sparse.is_some(), slots.saturating_mul(2).saturating_add(radix))
    } else { 0 };
    if let Some(nh) = &model.nemotron_h && nh.is_mamba_stack() {
        return nh.paged_mamba_bytes(kv.prefill_chunk.unwrap_or_default().max(1)).and_then(|m| m.budget(slots, radix)).unwrap_or(usize::MAX);
    }
    if model.muse.is_some() {
        let muse_ctx = ctx_size.unwrap_or_else(|| model.max_position_embeddings.unwrap_or(0));
        return muse::muse_paged_raw_bytes_checked(model, kv, muse_ctx, slots, radix_cap).ok().flatten().unwrap_or(usize::MAX);
    }
    let per_slot_extra = PagedPoolGeometry::recurrent_slot_bytes(model)
        .saturating_add(PagedPoolGeometry::swa_slot_bytes(model, kv))
        .saturating_add(PagedPoolGeometry::irope_slot_bytes_for_ctx(model, kv, ctx_size));
    let extra = per_slot_extra.saturating_mul(slots.saturating_add(radix));
    let local_scratch = PagedPoolGeometry::llama4_local_scratch_bytes_for_ctx(model, kv, slots, ctx_size);
    sealed_raw.saturating_add(extra).saturating_add(local_scratch)
}

/// Validate `--paged-kv` CLI / `models.json` flag interactions (pre-load, exit `2` in CLI).
pub fn validate_paged_kv_config(
    cfg: &ServeConfig,
    _attn: AttnImpl,
    exec_mode: ExecMode,
    device: Device,
    has_draft: bool,
    low_mem: bool,
    has_mmproj: bool,
) -> Result<()> {
    let fast_gpu = exec_mode == ExecMode::Fast && device == Device::Gpu;
    let sealed_fast_gpu = fast_gpu && paged_sealed::effective_sealed(cfg.kv_config.quant, fast_gpu);
    cfg.persist.kv_spill.validate(cfg.paged_kv, sealed_fast_gpu)?;
    if !cfg.paged_kv {
        return Ok(());
    }
    validate_paged_kv_embeddings(cfg)?;
    paged_sealed::validate_mode(&cfg.kv_config, fast_gpu)?;
    if paged_sealed::effective_sealed(cfg.kv_config.quant, fast_gpu)
        && cfg.kv_config.dyadic_sparse.is_none()
        && cfg.explicit_tune_overrides.contains(super::config::ExplicitServeOverrides::TQ4_BOUNDARIES)
    {
        return Err(Error::InvalidArgument("--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4".into()));
    }
    validate_paged_kv_global_flags(cfg, has_draft, low_mem, has_mmproj)
}

fn validate_paged_kv_embeddings(cfg: &ServeConfig) -> Result<()> {
    if cfg.embeddings_only {
        return Err(Error::InvalidArgument("--embeddings cannot be combined with --paged-kv".into()));
    }
    Ok(())
}

fn validate_paged_kv_global_flags(
    cfg: &ServeConfig, has_draft: bool, low_mem: bool, has_mmproj: bool,
) -> Result<()> {
    if cfg.kv_config.window.is_some() || cfg.kv_config.sinks > 0 {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --kv-window or --kv-sinks".into(),
        ));
    }
    if low_mem {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --low-mem".into(),
        ));
    }
    if cfg.persist.context_shift {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --context-shift".into(),
        ));
    }
    if cfg.persist.slot_save_path.is_some() || cfg.persist.cache_disk.is_some() {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --slot-save-path or --cache-disk".into(),
        ));
    }
    if has_draft
        || cfg.draft_head.is_some()
        || cfg.spec.ngram == Some(true)
        || cfg.mtp_draft_k.is_some_and(|k| k > 0)
        || cfg.mtp_model.is_some()
    {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0".into(),
        ));
    }
    if has_mmproj {
        return Err(Error::InvalidArgument(
            "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)".into(),
        ));
    }
    Ok(())
}

/// Model-aware Muse-Glimmer / Llama 4 / Gemma 4 paged-KV precheck that runs BEFORE contiguous
/// `SingleSlotOnly` and BEFORE generic [`validate_paged_kv_config`] / `paged_sealed::validate_mode`,
/// matching pre-load precedence (including `--kv-quant auto -> dense` normalization).
pub(crate) fn precheck_loaded_paged_kv_model(model: &LlamaModel, cfg: &ServeConfig) -> Result<KvCacheConfig> {
    if !cfg.paged_kv { return Ok(cfg.kv_config); }
    if let Some(kv) = muse::precheck_loaded_muse_paged_kv(model, cfg)? { return Ok(kv); }
    if let Some(kv) = estimate_llama4::precheck_loaded_llama4(model, cfg)? { return Ok(kv); }
    let Some(g4) = &model.gemma4 else { return Ok(cfg.kv_config); };
    let shared_k_eq_v = crate::kvcache::KvModelTopology::from_model(model).has_shared_k_eq_v_global();
    estimate::check_gemma4_paged_kv_rules(g4.config.has_ple_or_kv_sharing(), shared_k_eq_v, &cfg.kv_config)?;
    let mut kv = cfg.kv_config;
    if kv.quant == Some(KvQuant::Auto) { kv.quant = None; }
    Ok(kv)
}

/// Unified loaded-model KV validation and resolution shared by single-model `serve` and the
/// multi-model router loader: runs model-aware Gemma 4 precedence first, then generic paged
/// config checks, load-time KV resolution, effective `prefill_chunk` normalization, and
/// `validate_paged_kv_model`.
pub(crate) fn resolve_and_validate_loaded_kv(
    model: &LlamaModel,
    cfg: &ServeConfig,
    path: Option<&std::path::Path>,
    effective_slots: usize,
    has_draft: bool,
    has_mmproj: bool,
) -> Result<KvCacheConfig> {
    let pre_kv = precheck_loaded_paged_kv_model(model, cfg)?;
    let paged_nemotron = cfg.paged_kv && model.nemotron_h.as_ref().is_some_and(|nh| nh.is_mamba_stack());
    if paged_nemotron && let Some(nh) = &model.nemotron_h {
        validate_paged_kv_embeddings(cfg)?;
        validate_paged_kv_global_flags(cfg, has_draft, false, has_mmproj || model.media.is_some())?;
        crate::kvcache::pool::check_nemotron_h_paged_mode(
            nh.layers.iter().any(|b| b.attn_ref().is_some()), model.exec_mode, &cfg.kv_config,
        )?;
    }
    let cfg_check = (pre_kv.quant != cfg.kv_config.quant).then(|| {
        let mut c = cfg.clone();
        c.kv_config = pre_kv;
        c
    });
    validate_paged_kv_config(
        cfg_check.as_ref().unwrap_or(cfg),
        model.attn_impl,
        model.exec_mode,
        model.device,
        has_draft,
        false,
        has_mmproj,
    )?;
    let mut resolved_kv = crate::offload::cli::resolve_kv_at_load_for_paged(
        "serve",
        model,
        pre_kv,
        path,
        cfg.ctx_size,
        effective_slots,
        cfg.explicit_tune_overrides.contains(super::config::ExplicitServeOverrides::TQ4_BOUNDARIES),
        cfg.paged_kv,
    )?;
    let serve_chunk = cfg.prefill_chunk.max(1);
    resolved_kv.prefill_chunk = if paged_nemotron {
        Some(serve_chunk.max(resolved_kv.prefill_chunk.unwrap_or(0)))
    } else {
        resolved_kv.prefill_chunk.or(Some(serve_chunk))
    };
    validate_paged_kv_model(model, cfg, &resolved_kv)?;
    Ok(resolved_kv)
}

/// Validate load-time model constraints for `--paged-kv` (exit `1` in CLI; zero contiguous fallback).
pub fn validate_paged_kv_model(
    model: &LlamaModel,
    cfg: &ServeConfig,
    kv_cfg: &KvCacheConfig,
) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    if model.media.is_some() {
        return Err(Error::Unsupported(
            "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)".into(),
        ));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(
            "--paged-kv cannot be combined with residual steering".into(),
        ));
    }
    let geom = PagedPoolGeometry::from_model(model, kv_cfg)?;
    if model.attn_impl == AttnImpl::Flash && geom.head_dim > crate::flash::MAX_D {
        return Err(Error::Unsupported(format!(
            "paged_kv: --attn flash requires head_dim <= 512 (got {})",
            geom.head_dim
        )));
    }
    kv_cfg.validate(PagedKvPool::validation_dim(geom.head_dim, kv_cfg.quant))?;
    kv_cfg.check_activation(model.activation_dtype())?;
    Ok(())
}

/// Check that the upfront bucketed `PagedKvPool` allocation fits in usable unified memory after
/// `weight_bytes`. Returns the bucketed pool byte size on success, or the pinned refusal error.
pub fn check_paged_pool_budget(
    model: &LlamaModel,
    kv_cfg: &KvCacheConfig,
    num_blocks: usize,
    weight_bytes: u64,
    usable_override: Option<u64>,
) -> Result<usize> {
    let block = if kv_cfg.quant.is_some_and(KvQuant::is_sealed) { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
    let pool_bytes = PagedKvPool::estimate_bucketed_bytes_for_model(model, num_blocks, block, kv_cfg);
    let usable = usable_override.or_else(|| {
        let info = crate::device_info().ok();
        let working_set = info
            .as_ref()
            .filter(|_| model.device == Device::Gpu)
            .map(|i| i.recommended_working_set);
        let physical = info
            .as_ref()
            .and_then(|i| i.physical_memory)
            .or_else(kernels::metal::sys::physical_memory);
        super::slots::usable_memory(physical, working_set)
    });
    if let Some(budget) = usable {
        let avail = budget.saturating_sub(weight_bytes);
        if (pool_bytes as u64) > avail {
            let pool_mib = pool_bytes as f64 / (1024.0 * 1024.0);
            let blk_kib = (pool_bytes as f64 / num_blocks.max(1) as f64) / 1024.0;
            let avail_mib = avail as f64 / (1024.0 * 1024.0);
            return Err(Error::Unsupported(format!(
                "--paged-kv: pool requires {pool_mib:.1} MiB ({num_blocks} blocks x {blk_kib:.1} KiB), exceeding usable memory budget {avail_mib:.1} MiB"
            )));
        }
    }
    Ok(pool_bytes)
}

/// Reset a paged slot to an empty `PagedSeq` (releasing all its physical blocks back to the pool).
pub(in crate::serve) fn reset_paged_slot(
    slot: &mut EngineSlot,
    sched: Option<&SharedScheduler>,
    spill: Option<&mut super::spill_arena::PagedSpillRuntime>,
) {
    if let Some(sp) = spill {
        sp.reset_slot(slot.id);
    }
    if let Some(seq) = slot.cache.as_paged_mut() {
        let _ = seq.release();
    }
    slot.cached_tokens.clear();
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.shifted_keep = None;
    slot.lora = sched.map_or_else(Default::default, |s| s.lora.static_slot_lora());
    slot.ns = super::radix::PrefixNamespace::static_model(slot.lora.key.clone());
    slot.invalidate_rewind_ring(sched);
    if let Some(s) = sched {
        s.update_slot(slot.id, false, None, 0, 0);
    }
}

/// 2-tier LRU reclamation before `begin_batch_append`:
/// - Tier 1: evict `PagedRadixCache` entries in `(last_used, entry_id)` order.
/// - Tier 2: evict idle slots holding blocks in `(last_used, slot.id)` order via `seq.release()`.
///
/// Returns `Ok(())` once `blocks_needed_for_append <= pool.num_free()`, or
/// `Err((need, free))` if active slots hold all remaining blocks.
pub(in crate::serve) fn ensure_free_blocks_for_step(
    paged: &mut PagedEngineState,
    slots: &mut [EngineSlot],
    step_indices: &[usize],
    counts: &[usize],
    sched: &SharedScheduler,
) -> std::result::Result<(), (usize, usize)> {
    loop {
        let mut seq_refs: Vec<&PagedSeq> = Vec::with_capacity(step_indices.len());
        for &idx in step_indices {
            if let Some(seq) = slots[idx].cache.as_paged() {
                seq_refs.push(seq);
            }
        }
        let need = paged.pool.blocks_needed_for_append(&seq_refs, counts);
        let free = paged.pool.num_free();
        if need <= free {
            return Ok(());
        }
        // Tier 1: evict LRU radix entry.
        if paged.radix.evict_lru() {
            continue;
        }
        // Tier 2: evict LRU idle slot holding blocks (never touch active slots or `step_indices`).
        let victim = slots
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                s.active.is_none()
                    && !step_indices.contains(i)
                    && s.cache.as_paged().is_some_and(|p| !p.blocks().is_empty())
            })
            .min_by_key(|(_, s)| (s.last_used, s.id))
            .map(|(i, _)| i);
        if let Some(vi) = victim {
            reset_paged_slot(&mut slots[vi], Some(sched), paged.spill.as_mut());
            continue;
        }
        return Err((need, free));
    }
}

/// Check if an incoming prompt fits in pool capacity (returns HTTP 400 string if `need > cap`).
pub(crate) fn check_prompt_fits_pool(paged: &PagedEngineState, prompt_len: usize) -> std::result::Result<(), String> {
    let need = paged.pool.blocks_for_tokens(prompt_len);
    let cap = paged.num_blocks();
    if need > cap {
        return Err(format!(
            "paged_kv: prompt requires {need} blocks, exceeding pool capacity ({cap} blocks)"
        ));
    }
    Ok(())
}

/// Restore the best reusable prefix onto a paged `slot` (either a zero-copy `PagedRadixCache`
/// fork if longer than the slot's own prefix, or `seq.truncate(n)` / `seq.release()`).
#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn restore_paged_prefix(
    paged: &mut PagedEngineState,
    clock: u64,
    slot: &mut EngineSlot,
    prompt_tokens: &[u32],
    max_reuse: usize,
    ns: &super::radix::PrefixNamespace,
    allow_prefix_reuse: bool,
    cache_prompt: bool,
    plan: ReusePlan,
    sched: Option<&SharedScheduler>,
) -> Result<usize> {
    let radix_hit = if allow_prefix_reuse && cache_prompt && max_reuse > 0 {
        paged.radix.lookup_fork(prompt_tokens, max_reuse, clock, ns)
    } else {
        None
    };
    let slot_reusable = slot.cache.reusable_prefix(plan.tokens());
    if let Some((rn, forked_seq)) = radix_hit.filter(|(rn, _)| *rn > slot_reusable) {
        if let Some(sp) = paged.spill.as_mut() {
            sp.reset_slot(slot.id);
        }
        slot.cache = SlotKv::Paged(forked_seq);
        slot.cached_tokens.clear();
        slot.cached_tokens.extend_from_slice(&prompt_tokens[..rn]);
        slot.system_anchor = None;
        slot.shared_anchor = None;
        slot.body_anchor = None;
        slot.prompt_anchor = None;
        slot.invalidate_rewind_ring(sched);
        return Ok(rn);
    }
    let seq = slot.cache.require_paged_mut()?;
    let reused = match plan {
        ReusePlan::Continue(_) => {
            if let Some(sp) = paged.spill.as_mut() {
                sp.cancel_slot_prefetch(slot.id);
            }
            let n = slot_reusable;
            if seq.len() == n {
                n
            } else if n < seq.len() && seq.truncate(n).is_ok() {
                slot.cached_tokens.truncate(n);
                if let Some(sp) = paged.spill.as_mut()
                    && let Some(sl) = sp.slots.get_mut(slot.id)
                {
                    let live = paged_sealed::complete(seq.len());
                    sl.retain_pages(&seq.blocks()[..live.min(seq.blocks().len())]);
                }
                n
            } else {
                if let Some(sp) = paged.spill.as_mut() {
                    sp.reset_slot(slot.id);
                }
                let _ = seq.release();
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::TruncateStateless(_) => {
            let n = slot_reusable;
            if seq.truncate(n).is_ok() {
                slot.cached_tokens.truncate(n);
                if let Some(sp) = paged.spill.as_mut() {
                    let live = crate::kvcache::tq4::paged_sealed::complete(seq.len());
                    sp.truncate_stateless(slot.id, &seq.blocks()[..live.min(seq.blocks().len())]);
                }
                n
            } else {
                if let Some(sp) = paged.spill.as_mut() {
                    sp.reset_slot(slot.id);
                }
                let _ = seq.release();
                slot.cached_tokens.clear();
                0
            }
        }
        ReusePlan::Fresh | ReusePlan::RestoreAnchor(_, _) | ReusePlan::RestoreRing { .. } => {
            if !slot.cached_tokens.is_empty() || !seq.is_empty() {
                if let Some(sp) = paged.spill.as_mut() {
                    sp.reset_slot(slot.id);
                }
                let _ = seq.release();
                slot.cached_tokens.clear();
                slot.invalidate_rewind_ring(sched);
            }
            0
        }
    };
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    Ok(reused)
}

/// Late-bind a shared prefix published into `PagedRadixCache` by a sibling slot before `slot`
/// runs its first prefill chunk (`act.prefill_pos == 0`).
pub(in crate::serve) fn late_bind_paged_radix_prefix(
    paged: &mut PagedEngineState,
    clock: u64,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    allow_prefix_reuse: bool,
    sched: Option<&SharedScheduler>,
) -> Option<usize> {
    let prompt_len = act.job.prompt_tokens.len();
    if act.prefill_pos != 0
        || act.reused_tokens != 0
        || !allow_prefix_reuse
        || !act.job.cache_prompt
        || prompt_len <= 1
    {
        return None;
    }
    let ns = act.job.prefix_namespace();
    if slot.ns != ns {
        return None;
    }
    let max_reuse = act.job.max_prefix_reuse();
    let (rn, forked_seq) =
        paged
            .radix
            .lookup_fork(&act.job.prompt_tokens, max_reuse, clock, &ns)?;
    if rn == 0 {
        return None;
    }
    if let Some(sp) = paged.spill.as_mut() {
        sp.reset_slot(slot.id);
    }
    slot.cache = SlotKv::Paged(forked_seq);
    slot.cached_tokens.clear();
    slot.cached_tokens
        .extend_from_slice(&act.job.prompt_tokens[..rn]);
    slot.invalidate_rewind_ring(sched);
    act.reused_tokens = rn;
    act.prefill_pos = rn;
    for anch in [
        &mut act.sys_anchor_at,
        &mut act.shared_anchor_at,
        &mut act.body_anchor_at,
        &mut act.prompt_anchor_at,
    ] {
        if anch.is_some_and(|n| n <= rn) {
            *anch = None;
        }
    }
    eprintln!(
        "[slot {}] req #{}: late-bound paged radix prefix ({rn} tokens)",
        slot.id, act.job.req_id
    );
    Some(rn)
}

#[cfg(test)]
mod nemotron_fast_tests {
    use super::*;
    use crate::gguf::{ArrayValue, Value};

    #[test]
    fn nemotron_h_fast_vs_exact_budget_parity_and_refusals() -> Result<()> {
        let path = crate::tmp_path::TmpPath::new("rmx-paged-nh-fast-unit", "model.gguf");
        let u = |k: &str, v: u32| (format!("nemotron_h_moe.{k}"), Value::U32(v));
        let md = vec![
            ("general.architecture".into(), Value::String("nemotron_h_moe".into())),
            u("block_count", 2), u("embedding_length", 32), u("attention.head_count", 4),
            ("nemotron_h_moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![0, 2]))),
            u("attention.key_length", 8), u("attention.value_length", 8),
            ("nemotron_h_moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("nemotron_h_moe.feed_forward_length".into(), Value::Array(ArrayValue::U32(vec![0, 0]))),
            u("ssm.inner_size", 32), u("ssm.time_step_rank", 4), u("ssm.state_size", 16),
            u("ssm.group_count", 2), u("ssm.conv_kernel", 4), u("vocab_size", 128),
        ];
        crate::gguf_write::GgufWriter::new(std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?, &md, vec![])?.finish()?;
        let kv = KvCacheConfig { prefill_chunk: Some(32), ..Default::default() };
        let exact = estimate_path_paged_kv_bytes_checked(&path, 512, 2, &kv, false, 32, None)?;
        let fast = estimate_path_paged_kv_bytes_checked(&path, 512, 2, &kv, true, 32, None)?;
        assert_eq!(fast, exact);
        assert!(fast.is_some());
        for bad in [KvCacheConfig { quant: Some(KvQuant::Tq4), ..kv }, KvCacheConfig { dyadic_sparse: Some(crate::kvcache::DyadicSparseConfig::new(4)), ..kv }] {
            assert!(matches!(estimate_path_paged_kv_bytes_checked(&path, 512, 2, &bad, true, 32, None),
                Err(Error::Unsupported(m)) if m == "--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV"));
        }
        Ok(())
    }
}
