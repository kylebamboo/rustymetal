//! Block-paged KV scheduler state, validation, memory sizing, 2-tier LRU reclamation, and
//! prefix-reuse helpers for `rustymetal serve --paged-kv`.

pub(crate) mod batch;
pub(crate) mod radix;
pub(crate) mod spill;
pub(crate) mod step;

use self::radix::PagedRadixCache;
use super::ServeConfig;
use super::engine::SharedScheduler;
use super::radix::{ActiveJob, EngineSlot, ReusePlan};
use crate::kvcache::pool::{gdn_recurrent_bytes, shortconv_recurrent_bytes};
use crate::kvcache::{KV_BLOCK_SIZE, KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq};
use crate::kvcache::tq4::paged_sealed;
use crate::nn::{Config, LlamaModel};
use crate::{AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;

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
    pub(in crate::serve) fn is_paged(&self) -> bool {
        matches!(self, Self::Paged(_))
    }

    pub(in crate::serve) fn len(&self) -> usize {
        match self {
            Self::Contiguous(c) => c.len(),
            Self::Paged(s) => s.len(),
        }
    }

    pub(in crate::serve) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::serve) fn has_recurrent_state(&self) -> bool {
        match self {
            Self::Contiguous(c) => c.has_recurrent_state(),
            Self::Paged(s) => s.has_recurrent_state(),
        }
    }

    pub(in crate::serve) fn as_contiguous(&self) -> Option<&KvCache> {
        match self {
            Self::Contiguous(c) => Some(c),
            Self::Paged(_) => None,
        }
    }

    pub(in crate::serve) fn as_contiguous_mut(&mut self) -> Option<&mut KvCache> {
        match self {
            Self::Contiguous(c) => Some(c),
            Self::Paged(_) => None,
        }
    }

    pub(in crate::serve) fn as_paged(&self) -> Option<&PagedSeq> {
        match self {
            Self::Paged(s) => Some(s),
            Self::Contiguous(_) => None,
        }
    }

    pub(in crate::serve) fn reusable_prefix(&self, len: usize) -> usize {
        self.as_paged().map_or(len, |seq| seq.reusable_prefix(len))
    }

    pub(in crate::serve) fn as_paged_mut(&mut self) -> Option<&mut PagedSeq> {
        match self {
            Self::Paged(s) => Some(s),
            Self::Contiguous(_) => None,
        }
    }

    pub(in crate::serve) fn require_contiguous(&self) -> Result<&KvCache> {
        self.as_contiguous()
            .ok_or_else(|| Error::Internal("expected contiguous KvCache on paged slot".into()))
    }

    pub(in crate::serve) fn require_contiguous_mut(&mut self) -> Result<&mut KvCache> {
        self.as_contiguous_mut()
            .ok_or_else(|| Error::Internal("expected contiguous KvCache on paged slot".into()))
    }

    pub(in crate::serve) fn require_paged_mut(&mut self) -> Result<&mut PagedSeq> {
        self.as_paged_mut()
            .ok_or_else(|| Error::Internal("expected PagedSeq on contiguous slot".into()))
    }

    pub(in crate::serve) fn config_chunk(&self) -> Option<usize> {
        match self {
            Self::Contiguous(c) => c.config().chunk(),
            Self::Paged(_) => None,
        }
    }

    pub(in crate::serve) fn is_windowed(&self) -> bool {
        match self {
            Self::Contiguous(c) => c.config().window.is_some(),
            Self::Paged(_) => false,
        }
    }

    pub(in crate::serve) fn is_quantised(&self) -> bool {
        match self {
            Self::Contiguous(c) => c.config().quant.is_some(),
            Self::Paged(_) => false,
        }
    }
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model: &LlamaModel,
        kv_cfg: KvCacheConfig,
        num_slots: usize,
        ctx_size: usize,
        test_blocks_override: Option<usize>,
        radix_cap_override: Option<usize>,
        kv_spill: &super::spill_arena::KvSpillConfig,
    ) -> Result<Self> {
        let sealed = kv_cfg.quant.is_some_and(KvQuant::is_sealed);
        let block = if sealed { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
        let num_blocks = test_blocks_override
            .unwrap_or_else(|| configured_pool_blocks(num_slots, ctx_size, sealed))
            .max(1);
        let geom = PagedPoolGeometry::from_model(model, &kv_cfg)?;
        kv_cfg.validate(PagedKvPool::validation_dim(geom.head_dim, kv_cfg.quant))?;
        kv_cfg.check_activation(model.activation_dtype())?;
        let raw = paged_raw_bytes(model, &kv_cfg, num_slots, radix_cap_override);
        check_paged_pool_budget(model, &kv_cfg, num_blocks, (model.weight_bytes() as u64).saturating_add(raw as u64), None)?;
        let pool = PagedKvPool::for_model(model, num_blocks, block, &kv_cfg)?;
        let spill = if kv_spill.enabled() {
            kv_spill.validate(true, sealed && model.exec_mode == ExecMode::Fast && model.device == Device::Gpu)?;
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

/// Raw sinks, active tails, sparse forests, and per-slot/radix recurrent states reserved outside
/// the paged KV block pool.
pub fn paged_raw_bytes(model: &LlamaModel, kv: &KvCacheConfig, slots: usize, radix_cap: Option<usize>) -> usize {
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let (layers, hkv, head_dim) = PagedPoolGeometry::estimate_dims(model);
    let sealed_raw = if kv.quant.is_some_and(KvQuant::is_sealed) {
        let raw = slots.saturating_mul(2).saturating_add(radix);
        paged_sealed::seal_tx::raw_estimate(layers, hkv, head_dim, kv.dyadic_sparse.is_some(), raw)
    } else {
        0
    };
    let recurrent = PagedPoolGeometry::recurrent_slot_bytes(model)
        .saturating_mul(slots.saturating_add(radix));
    sealed_raw.saturating_add(recurrent)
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
    if cfg.embeddings_only {
        return Err(Error::InvalidArgument(
            "--embeddings cannot be combined with --paged-kv".into(),
        ));
    }
    paged_sealed::validate_mode(&cfg.kv_config, fast_gpu)?;
    if paged_sealed::effective_sealed(cfg.kv_config.quant, fast_gpu)
        && cfg.kv_config.dyadic_sparse.is_none()
        && cfg.explicit_tune_overrides.contains(super::config::ExplicitServeOverrides::TQ4_BOUNDARIES)
    {
        return Err(Error::InvalidArgument("--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4".into()));
    }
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

/// Pre-load bucketed byte estimate for a paged pool from a safetensors directory or GGUF header
/// (zero weight allocation), rounding context rows to `ceil(ctx_size / 256) * 256`.
pub(crate) fn estimate_path_paged_kv_bytes(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    fast_gpu: bool,
) -> Option<u64> {
    let quant = if fast_gpu && kv_cfg.quant == Some(KvQuant::Tq4) { Some(KvQuant::SealedTq4) } else { kv_cfg.quant };
    let sealed = quant.is_some_and(KvQuant::is_sealed);
    let num_blocks = configured_pool_blocks(slots, ctx_size, sealed);
    let block = if sealed { paged_sealed::PAGE_TOKENS } else { KV_BLOCK_SIZE };
    let radix = slots.saturating_mul(6).clamp(6, 16);
    let estimate = |layers, heads, dim, dtype, per_slot_rec: usize| {
        let rec = per_slot_rec.saturating_mul(slots.saturating_add(radix));
        if layers == 0 {
            return rec as u64;
        }
        let bytes = PagedKvPool::estimate_bucketed_bytes(layers, num_blocks, heads, block, dim, dtype,
            quant, kv_cfg.tq4_protect_boundaries);
        let sparse = kv_cfg.dyadic_sparse.is_some();
        let total = if sealed {
            let raw = slots.saturating_mul(2).saturating_add(radix);
            let bytes = bytes.saturating_add(paged_sealed::seal_tx::raw_estimate(layers, heads, dim, sparse, raw));
            if sparse {
                bytes.saturating_add(paged_sealed::seal_tx::sparse_pool_estimate(layers, num_blocks, heads, dim))
            } else {
                bytes
            }
        } else {
            bytes
        };
        total.saturating_add(rec) as u64
    };
    if path.is_dir()
        && let Ok(bytes) = std::fs::read(path.join("config.json"))
        && let Ok(j) = crate::json::parse_bytes(&bytes)
        && let Ok(c) = Config::from_json(&j)
    {
        let act_dt = match j.get("torch_dtype").and_then(crate::json::Json::as_str) {
            Some("float16") => Dtype::F16,
            Some("float32") => Dtype::F32,
            _ => Dtype::BF16,
        };
        let dt = kv_cfg.store_dt(act_dt);
        let (attn_layers, rec_per_slot) = match &c.hybrid {
            Some(h) => {
                let attn = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Full).count();
                let lin = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Linear).count();
                let la = &h.linear;
                let rec = gdn_recurrent_bytes(lin, la.num_k_heads, la.num_v_heads, la.k_head_dim, la.v_head_dim, la.conv_kernel, act_dt);
                (attn, rec)
            }
            None => (c.num_layers, 0),
        };
        return Some(estimate(attn_layers, c.num_kv_heads, c.head_dim, dt, rec_per_slot));
    }
    let g = crate::gguf::Gguf::open_header_only(path, Device::Cpu).ok()?;
    let emb_dt = || match g.tensors().iter().find(|t| t.name == "token_embd.weight").map(|t| t.ty) {
        Some(crate::gguf::GgmlType::F16) => Dtype::F16,
        Some(crate::gguf::GgmlType::BF16) => Dtype::BF16,
        _ => Dtype::F32,
    };
    if let Ok(mc) = g.model_config() {
        let act_dt = if mc.arch.is_lfm2() { Dtype::F32 } else { emb_dt() };
        let (attn_layers, rec_per_slot) = if let Some(nh) = &mc.nemotron_h
            && let Some(lfm2) = &nh.lfm2
        {
            (nh.attn_layer_count(), shortconv_recurrent_bytes(nh.conv_layer_count(), lfm2.conv_kernel, mc.config.hidden_size))
        } else if let Some(h) = &mc.config.hybrid {
            let attn = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Full).count();
            let lin = h.layer_types.iter().filter(|&&k| k == crate::nn::LayerKind::Linear).count();
            let la = &h.linear;
            let rec = gdn_recurrent_bytes(lin, la.num_k_heads, la.num_v_heads, la.k_head_dim, la.v_head_dim, la.conv_kernel, act_dt);
            (attn, rec)
        } else {
            (mc.config.num_layers, 0)
        };
        return Some(estimate(attn_layers, mc.config.num_kv_heads, mc.config.head_dim, kv_cfg.store_dt(act_dt), rec_per_slot));
    }
    let arch = g.get("general.architecture")?.as_str()?;
    let get = |k: &str| g.get(&format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    let mtp = int("nextn_predict_layers").and_then(|x| usize::try_from(x).ok()).unwrap_or(0);
    let layers = usize::try_from(int("block_count")?).ok()?.checked_sub(mtp).filter(|&l| l > 0)?;
    enum PerLayer { Scalar(usize), Array(Vec<usize>) }
    impl PerLayer {
        fn get(&self, i: usize) -> usize {
            match self { Self::Scalar(x) => *x, Self::Array(v) => v[i] }
        }
    }
    let parse_per = |k: &str| -> Option<PerLayer> {
        let v = get(k)?;
        if let Some(x) = v.as_u64() {
            return Some(PerLayer::Scalar(usize::try_from(x).ok()?));
        }
        let vals = v.as_array()?.to_u64s()?;
        let out: Option<Vec<usize>> = (vals.len() >= layers)
            .then(|| vals[..layers].iter().map(|&x| usize::try_from(x).ok()).collect())?;
        Some(PerLayer::Array(out?))
    };
    let heads_meta = parse_per("attention.head_count")?;
    let kv_meta = match get("attention.head_count_kv") {
        Some(_) => Some(parse_per("attention.head_count_kv")?),
        None => None,
    };
    let kv_ref = kv_meta.as_ref().unwrap_or(&heads_meta);
    let first_attn = match kv_ref {
        PerLayer::Scalar(kh) => (*kh > 0).then_some(0),
        PerLayer::Array(v) => v.iter().position(|&kh| kh > 0),
    };
    let heads = first_attn.map(|i| heads_meta.get(i)).unwrap_or_else(|| heads_meta.get(0));
    let kv_heads = first_attn.map(|i| kv_ref.get(i)).unwrap_or(heads);
    let attn_layers = if matches!(arch, "qwen35" | "qwen35moe") {
        match get("attention.recurrent_layers").and_then(crate::gguf::Value::as_array) {
            Some(crate::gguf::ArrayValue::Bool(b)) if b.len() >= layers => b[..layers].iter().filter(|&&r| !r).count(),
            _ => {
                let interval = int("full_attention_interval").and_then(|x| usize::try_from(x).ok()).unwrap_or(4).max(1);
                layers / interval
            }
        }
    } else if let PerLayer::Array(v) = kv_ref {
        v.iter().filter(|&&kh| kh > 0).count()
    } else {
        layers
    };
    let emb_dim = int("embedding_length").and_then(|x| usize::try_from(x).ok());
    let head_dim = usize::try_from(
        int("attention.key_length")
            .or_else(|| int("embedding_length").map(|d| d / heads.max(1) as u64))?,
    )
    .ok()?;
    let act_dt = if matches!(arch, "lfm2" | "lfm2moe") { Dtype::F32 } else { emb_dt() };
    let rec_per_slot = if matches!(arch, "lfm2" | "lfm2moe") {
        let convs = layers.saturating_sub(attn_layers);
        let k = int("shortconv.l_cache").and_then(|x| usize::try_from(x).ok()).unwrap_or(3);
        shortconv_recurrent_bytes(convs, k, emb_dim.unwrap_or(heads.saturating_mul(head_dim)))
    } else if matches!(arch, "qwen35" | "qwen35moe") {
        let lin = layers.saturating_sub(attn_layers);
        let u = |k: &str| int(k).and_then(|x| usize::try_from(x).ok());
        match (u("ssm.conv_kernel"), u("ssm.state_size"), u("ssm.group_count"), u("ssm.time_step_rank"), u("ssm.inner_size")) {
            (Some(k), Some(dk), Some(hk), Some(hv), Some(inner)) if hv > 0 => {
                gdn_recurrent_bytes(lin, hk, hv, dk, inner / hv, k, act_dt)
            }
            _ => 0,
        }
    } else {
        0
    };
    Some(estimate(attn_layers, kv_heads, head_dim, kv_cfg.store_dt(act_dt), rec_per_slot))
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
    lora: &super::lora_set::AdapterSetKey,
    allow_prefix_reuse: bool,
    cache_prompt: bool,
    plan: ReusePlan,
    sched: Option<&SharedScheduler>,
) -> Result<usize> {
    let radix_hit = if allow_prefix_reuse && cache_prompt && max_reuse > 0 {
        paged.radix.lookup_fork(prompt_tokens, max_reuse, clock, lora)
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
    let max_reuse = act.job.max_prefix_reuse();
    let (rn, forked_seq) =
        paged
            .radix
            .lookup_fork(&act.job.prompt_tokens, max_reuse, clock, &act.job.lora)?;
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
