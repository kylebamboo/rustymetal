//! Structural geometry and eligibility for [`super::PagedKvPool`], derived from
//! [`KvModelTopology::from_model`] so hybrid recurrent models compact the pool strictly to
//! their full-causal attention layers (`num_attn_layers`) and non-PLE `Gemma4` models compact
//! the pool strictly to their dense global layers (`N_glo`) while keeping 5:1 SWA layers in
//! per-slot bounded dense rings.

use super::super::topology::{KvModelTopology, KvPlaneCoupling, KvSpanKind};
use super::super::tq4::{self, paged_sealed};
use super::super::{KvCacheConfig, KvQuant};
use super::irope::IropeLayerSpec;
use crate::nn::{LlamaModel, Mixer};
use crate::{AttnImpl, Device, Dtype, Error, ExecMode, Result};

/// Pinned refusal string for non-eligible recurrent architectures (e.g. pure-Mamba Nemotron-H, Qwen4).
pub(crate) const ERR_RECURRENT_UNSUPPORTED: &str =
    "paged_kv: model has recurrent state; paged KV is not supported";
/// Pinned refusal string for non-dense Nemotron-H Mamba2 paged KV modes.
pub(crate) const ERR_NEMOTRON_H_DENSE_ONLY: &str =
    "--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV";

pub(crate) fn check_nemotron_h_paged_mode(has_attention: bool, _mode: ExecMode, kv: &KvCacheConfig) -> Result<()> {
    if !has_attention {
        return Err(Error::Unsupported(ERR_RECURRENT_UNSUPPORTED.into()));
    }
    if kv.quant.is_some() || kv.dyadic_sparse.is_some() {
        return Err(Error::Unsupported(ERR_NEMOTRON_H_DENSE_ONLY.into()));
    }
    Ok(())
}

/// Pinned refusal string for Gemma 4 PLE / KV-sharing models (`E2B` / `E4B`).
pub(crate) const ERR_GEMMA4_PLE_OR_KV_SHARING: &str =
    "--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet";
/// Pinned refusal string for quantised or sealed Gemma 4 paged global KV.
pub(crate) const ERR_GEMMA4_DENSE_ONLY: &str =
    "--paged-kv: Gemma 4 paged KV supports dense unquantised global KV only";
/// Pinned refusal string for quantised, sealed, or sparse Muse-Glimmer paged global KV.
pub(crate) const ERR_MUSE_DENSE_ONLY: &str =
    "--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only";
/// Pinned refusal string for dynamic RoPE scaling on Muse-Glimmer or Llama 4 paged KV.
pub(crate) const ERR_MUSE_LLAMA4_DYNAMIC_ROPE: &str =
    "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4";
/// Pinned refusal string for all-SWA Muse-Glimmer models with no global NoPE layer.
pub(crate) const ERR_MUSE_NO_GLOBAL_NOPE: &str =
    "--paged-kv: Muse-Glimmer requires at least one global NoPE layer";
/// Pinned refusal string when local KV memory budget arithmetic overflows.
pub(crate) const ERR_LOCAL_KV_BUDGET_OVERFLOW: &str =
    "--paged-kv: local KV memory budget overflows";

/// Validate a loaded Muse-Glimmer model and resolve `KvQuant::Auto -> None` for paged KV.
pub(crate) fn check_and_resolve_muse_paged_kv(model: &LlamaModel, cfg: KvCacheConfig) -> Result<KvCacheConfig> {
    let Some(mu) = &model.muse else {
        return Ok(cfg);
    };
    if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
        return Err(Error::Unsupported(ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
    }
    if !mu.config.is_swa.iter().any(|&s| !s) {
        return Err(Error::Unsupported(ERR_MUSE_NO_GLOBAL_NOPE.into()));
    }
    if cfg.dyadic_sparse.is_some() || cfg.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_MUSE_DENSE_ONLY.into()));
    }
    if cfg.quant == Some(KvQuant::Auto) {
        Ok(KvCacheConfig { quant: None, ..cfg })
    } else {
        Ok(cfg)
    }
}

pub(crate) use super::geom_llama4::{
    ERR_LLAMA4_DENSE_ONLY, ERR_LLAMA4_FLASH_IROPE, ERR_LLAMA4_NO_GLOBAL_NOPE,
    check_llama4_paged_kv_model, irope_chunk_layer_bytes_checked, irope_effective_rows,
    llama4_uses_exact_global_gather, llama4_workspace_bytes_checked,
};
pub(crate) use ERR_MUSE_LLAMA4_DYNAMIC_ROPE as ERR_DYNAMIC_ROPE_MUSE_LLAMA4;

/// Physical rows of a paged-serve per-slot SWA ring: `W + prefill_chunk` rounded up to a
/// 64-row multiple, defaulting `prefill_chunk` to `1024` when unset or `0` (independent of
/// contiguous [`crate::kvcache::swa_ring_rows`]'s `1024`-row minimum floor).
pub fn paged_swa_ring_rows(window: usize, prefill_chunk: Option<usize>) -> usize {
    window
        .saturating_add(prefill_chunk.filter(|&c| c > 0).unwrap_or(1024))
        .saturating_add(63)
        & !63
}

/// Per-layer sliding-window attention descriptor (populated for non-PLE `Gemma4` 5:1 SWA layers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwaLayerSpec {
    pub model_layer: usize,
    pub window: usize,
    pub ring: usize,
    pub hkv: usize,
    pub head_dim: usize,
}

/// Compacted paged KV pool geometry derived from [`KvModelTopology::from_model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedPoolGeometry {
    pub paged_layers: usize,
    pub hkv: usize,
    pub head_dim: usize,
    pub layer_to_pool: Vec<Option<usize>>,
    pub has_recurrent: bool,
    /// Model-layer indices that own recurrent [`crate::linear::LinearState`] (`Mixer::Linear` or
    /// `NhMixer::Conv` or `NhMixer::Mamba`). Used by `PagedBatchWriteTx::commit_with_roots` to require fresh staging.
    pub recurrent_layers: Vec<usize>,
    pub swa_specs: Vec<SwaLayerSpec>,
    /// Model-layer index -> index into [`Self::swa_specs`], or `None` for non-SWA layers.
    pub layer_to_swa: Vec<Option<usize>>,
    /// Per-layer disjoint chunked iRoPE specs (`Llama4`).
    pub irope_specs: Vec<IropeLayerSpec>,
    /// Model-layer index -> index into [`Self::irope_specs`], or `None` for non-iRoPE layers.
    pub layer_to_irope: Vec<Option<usize>>,
}

impl PagedPoolGeometry {
    /// Identity geometry for a uniform `layers`-layer stateless pool (`PagedKvPool::new*`).
    pub fn uniform(layers: usize, hkv: usize, head_dim: usize) -> Self {
        Self {
            paged_layers: layers,
            hkv,
            head_dim,
            layer_to_pool: (0..layers).map(Some).collect(),
            has_recurrent: false,
            recurrent_layers: Vec::new(),
            swa_specs: Vec::new(),
            layer_to_swa: vec![None; layers],
            irope_specs: Vec::new(),
            layer_to_irope: vec![None; layers],
        }
    }

    /// Total model/block layers mapped by [`Self::layer_to_pool`].
    pub fn total_layers(&self) -> usize {
        self.layer_to_pool.len()
    }

    /// True when this geometry carries per-slot bounded dense SWA rings (`Gemma4`).
    pub fn has_swa(&self) -> bool {
        !self.swa_specs.is_empty()
    }

    /// True when this geometry carries per-slot disjoint chunked iRoPE storage (`Llama4`).
    pub fn has_irope(&self) -> bool {
        !self.irope_specs.is_empty()
    }

    /// Maximum query/append tokens a single forward step may pass without exceeding any SWA
    /// layer's physical ring retention (`ring - window + 1`), or `None` for non-SWA pools.
    pub fn max_swa_append_tokens(&self) -> Option<usize> {
        self.swa_specs
            .iter()
            .map(|s| s.ring.saturating_sub(s.window).saturating_add(1).max(1))
            .min()
    }

    /// Validate that `model` and `cfg` are eligible for [`super::PagedKvPool`] and return the
    /// compacted [`PagedPoolGeometry`] (`num_attn_layers` / `N_glo`). Fails closed with pinned diagnostics.
    pub fn from_model(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<Self> {
        let unsupported_recurrent = model.qwen4.is_some()
            || model.inkling2.is_some()
            || model.glm5.is_some()
            || model.nemochonk.is_some()
            || model.deepseek41.is_some()
            || model.layers.iter().any(|l| !matches!(l.mixer, Mixer::Attention(_) | Mixer::Linear(_)));
        if unsupported_recurrent {
            return Err(Error::Unsupported(ERR_RECURRENT_UNSUPPORTED.into()));
        }
        if let Some(l4) = &model.llama4 {
            if cfg.quant.is_some() || cfg.dyadic_sparse.is_some() {
                return Err(Error::Unsupported(ERR_LLAMA4_DENSE_ONLY.into()));
            }
            if l4.config.attn_chunk_size > 0 && model.attn_impl == AttnImpl::Flash {
                return Err(Error::Unsupported(ERR_LLAMA4_FLASH_IROPE.into()));
            }
            if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
                return Err(Error::Unsupported(ERR_DYNAMIC_ROPE_MUSE_LLAMA4.into()));
            }
            if cfg.window.is_some() || cfg.sinks > 0 || model.config.sliding_window.is_some() {
                return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
            }
            if l4.config.attn_chunk_size > 0
                && (l4.config.no_rope_layer_step == 0 || model.layers.len() < l4.config.no_rope_layer_step)
            {
                return Err(Error::Unsupported(ERR_LLAMA4_NO_GLOBAL_NOPE.into()));
            }
        }
        if let Some(g4) = &model.gemma4 {
            if g4.config.has_ple_or_kv_sharing() {
                return Err(Error::Unsupported(ERR_GEMMA4_PLE_OR_KV_SHARING.into()));
            }
            if cfg.quant.is_some() || cfg.dyadic_sparse.is_some() {
                return Err(Error::Unsupported(ERR_GEMMA4_DENSE_ONLY.into()));
            }
            if cfg.window.is_some() || cfg.sinks > 0 || model.config.sliding_window.is_some() {
                return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
            }
        }
        if let Some(mu) = &model.muse {
            if matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
                return Err(Error::Unsupported(ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
            }
            if !mu.config.is_swa.iter().any(|&s| !s) {
                return Err(Error::Unsupported(ERR_MUSE_NO_GLOBAL_NOPE.into()));
            }
            if cfg.quant.is_some() || cfg.dyadic_sparse.is_some() {
                return Err(Error::Unsupported(ERR_MUSE_DENSE_ONLY.into()));
            }
            if cfg.window.is_some() || cfg.sinks > 0 || model.config.sliding_window.is_some() {
                return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
            }
        }
        if let Some(nh) = &model.nemotron_h
            && nh.is_mamba_stack()
        {
            check_nemotron_h_paged_mode(nh.layers.iter().any(|b| b.attn_ref().is_some()), model.exec_mode, cfg)?;
        }
        let is_gemma4 = model.gemma4.is_some();
        let is_muse = model.muse.is_some();
        let non_full_model = !(is_gemma4 || is_muse)
            && (model.config.sliding_window.is_some()
                || model.config.layer_attn.is_some()
                || model.gpt_oss.is_some()
                || model.deepseek2.is_some()
                || model.nanbeige.is_some());
        if cfg.dyadic_sparse.is_some()
            && matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. })
        {
            return Err(Error::Unsupported("paged sparse KV does not support dynamic RoPE scaling".into()));
        }
        let is_tq4 = cfg.quant.is_some_and(|q| q.is_tq4() || q.is_sealed());
        if cfg.quant.is_some_and(KvQuant::is_sealed)
            && (model.exec_mode != ExecMode::Fast || model.device != Device::Gpu)
        {
            return Err(Error::Unsupported(paged_sealed::ERR_MODE.into()));
        }
        if is_tq4 && (cfg.window.is_some() || model.config.sliding_window.is_some()) {
            return Err(Error::Unsupported(tq4::ERR_SWA_WINDOW_SHIFT.into()));
        }
        if non_full_model || cfg.window.is_some() || cfg.sinks > 0 || (cfg.quant.is_some() && !is_tq4) {
            return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
        }

        let topo = KvModelTopology::from_model(model);
        let mut layer_to_pool = Vec::with_capacity(topo.layers.len());
        let mut layer_to_swa = Vec::with_capacity(topo.layers.len());
        let mut layer_to_irope = Vec::with_capacity(topo.layers.len());
        let mut paged_layers = 0usize;
        let (mut hkv, mut head_dim) = (None, None);
        let mut swa_specs = Vec::new();
        let mut irope_specs = Vec::new();
        for (idx, l) in topo.layers.iter().enumerate() {
            match l.span {
                KvSpanKind::FullGlobal => {
                    let coupling_ok = l.coupling == KvPlaneCoupling::IndependentKV
                        || (is_gemma4 && l.coupling == KvPlaneCoupling::SharedKeQV);
                    if !coupling_ok
                        || l.has_trained_indexer
                        || hkv.is_some_and(|h| h != l.h_kv)
                        || head_dim.is_some_and(|d| d != l.head_dim)
                    {
                        return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
                    }
                    hkv = Some(l.h_kv);
                    head_dim = Some(l.head_dim);
                    layer_to_pool.push(Some(paged_layers));
                    layer_to_swa.push(None);
                    layer_to_irope.push(None);
                    paged_layers += 1;
                }
                KvSpanKind::RecurrentState | KvSpanKind::Stateless => {
                    layer_to_pool.push(None);
                    layer_to_swa.push(None);
                    layer_to_irope.push(None);
                }
                KvSpanKind::SlidingWindow(window) => {
                    if !(is_gemma4 || is_muse) {
                        return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
                    }
                    let ring = paged_swa_ring_rows(window, cfg.prefill_chunk);
                    if u32::try_from(window).is_err() || u32::try_from(ring).is_err() {
                        return Err(Error::Unsupported("SWA ring exceeds 2^32-1 rows".into()));
                    }
                    layer_to_swa.push(Some(swa_specs.len()));
                    swa_specs.push(SwaLayerSpec { model_layer: idx, window, ring, hkv: l.h_kv, head_dim: l.head_dim });
                    layer_to_pool.push(None);
                    layer_to_irope.push(None);
                }
                KvSpanKind::ChunkedIrope(chunk_size) => {
                    if model.llama4.is_none() {
                        return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
                    }
                    if u32::try_from(chunk_size).is_err() {
                        return Err(Error::Unsupported("iRoPE chunk exceeds 2^32-1 rows".into()));
                    }
                    layer_to_irope.push(Some(irope_specs.len()));
                    irope_specs.push(IropeLayerSpec { model_layer: idx, chunk_size, hkv: l.h_kv, head_dim: l.head_dim });
                    layer_to_pool.push(None);
                    layer_to_swa.push(None);
                }
            }
        }
        let recurrent_layers: Vec<usize> = if let Some(nh) = &model.nemotron_h {
            nh.recurrent_layer_indices()
        } else {
            model
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| matches!(l.mixer, Mixer::Linear(_)).then_some(i))
                .collect()
        };
        let has_recurrent = !recurrent_layers.is_empty();
        if paged_layers == 0 {
            let msg = if is_muse {
                ERR_MUSE_NO_GLOBAL_NOPE
            } else if model.llama4.is_some() {
                ERR_LLAMA4_NO_GLOBAL_NOPE
            } else if is_gemma4 {
                "paged_kv: only full-mode non-quantised KV is supported"
            } else {
                ERR_RECURRENT_UNSUPPORTED
            };
            return Err(Error::Unsupported(msg.into()));
        }
        let hkv = hkv.unwrap_or(model.config.num_kv_heads);
        let head_dim = head_dim.unwrap_or(model.config.head_dim);
        if cfg.quant.is_some_and(|q| q.is_tq4()) {
            reference::tq4::check_head_dim(head_dim).map_err(Error::Unsupported)?;
        }
        Ok(Self {
            paged_layers,
            hkv,
            head_dim,
            layer_to_pool,
            has_recurrent,
            recurrent_layers,
            swa_specs,
            layer_to_swa,
            irope_specs,
            layer_to_irope,
        })
    }

    /// Derive `(paged_layers, hkv, head_dim)` for byte estimation without rejecting ineligible
    /// models (falls back to `model.config` if `FullGlobal` layer count is 0).
    pub fn estimate_dims(model: &LlamaModel) -> (usize, usize, usize) {
        let topo = KvModelTopology::from_model(model);
        let mut paged_layers = 0usize;
        let (mut hkv, mut head_dim) = (None, None);
        for l in &topo.layers {
            if l.span == KvSpanKind::FullGlobal {
                paged_layers += 1;
                hkv.get_or_insert(l.h_kv);
                head_dim.get_or_insert(l.head_dim);
            }
        }
        if paged_layers == 0 {
            (model.config.num_layers, model.config.num_kv_heads, model.config.head_dim)
        } else {
            (paged_layers, hkv.unwrap_or(model.config.num_kv_heads), head_dim.unwrap_or(model.config.head_dim))
        }
    }

    /// Stored per-slot recurrent [`crate::linear::LinearState`] bytes for `model` (`0` for
    /// stateless models). Mirrors `linear::state_estimate` and `nemotron_h::state_estimate`.
    pub fn recurrent_slot_bytes(model: &LlamaModel) -> usize {
        if let Some(nh) = &model.nemotron_h {
            return if nh.is_mamba_stack() {
                nh.paged_mamba_bytes(1).map_or(usize::MAX, |b| b.state_bytes())
            } else {
                nh.lfm2_recurrent_slot_bytes(model.config.hidden_size)
            };
        }
        let dt = model.activation_dtype();
        model.layers.iter().fold(0usize, |acc, l| match &l.mixer {
            Mixer::Linear(la) => {
                let c = &la.cfg;
                acc.saturating_add(gdn_recurrent_bytes(1, c.num_k_heads, c.num_v_heads, c.k_head_dim, c.v_head_dim, c.conv_kernel, dt))
            }
            _ => acc,
        })
    }

    /// Stored per-slot bounded dense SWA ring bytes for `model` (`0` for non-SWA models).
    /// Counts `2 * bucket(hkv * ring * head_dim * dt.size())` per SWA donor layer.
    pub fn swa_slot_bytes(model: &LlamaModel, kv: &KvCacheConfig) -> usize {
        if let Some(mu) = &model.muse {
            if mu.config.sliding_window == 0 {
                return 0;
            }
            let n_swa = mu.config.is_swa.iter().filter(|&&s| s).count();
            if n_swa == 0 {
                return 0;
            }
            let dt = kv.store_dt(model.activation_dtype());
            let ring = paged_swa_ring_rows(mu.config.sliding_window, kv.prefill_chunk);
            return swa_ring_layer_bytes_checked(
                n_swa, model.config.num_kv_heads, ring, model.config.head_dim, dt,
            )
            .unwrap_or(usize::MAX);
        }
        let Some(g4) = &model.gemma4 else {
            return 0;
        };
        if g4.config.sliding_window == 0 {
            return 0;
        }
        let dt = kv.store_dt(model.activation_dtype());
        let ring = paged_swa_ring_rows(g4.config.sliding_window, kv.prefill_chunk);
        g4.config
            .is_swa
            .iter()
            .take(g4.topology.cache_layers)
            .enumerate()
            .filter(|&(_, &swa)| swa)
            .fold(0usize, |acc, (i, _)| {
                let l = &g4.layers[i];
                acc.saturating_add(swa_ring_layer_bytes(1, l.num_kv_heads, ring, l.head_dim, dt))
            })
    }

    /// Stored per-slot disjoint chunked iRoPE open-chunk bytes for `model` (`0` for non-Llama 4
    /// or `attn_chunk_size == 0`), uncapped (full `C` rows). Counts
    /// `sum_local(2 * bucket(hkv * C * head_dim * store_dt.size()))` with checked arithmetic
    /// (returns `usize::MAX` on overflow).
    pub fn irope_slot_bytes(model: &LlamaModel, kv: &KvCacheConfig) -> usize {
        Self::irope_slot_bytes_for_ctx(model, kv, None)
    }

    /// Stored per-slot disjoint chunked iRoPE open-chunk bytes for `model`, capped at the
    /// effective context capacity `irope_rows_at(ctx.min(C), C)` when `ctx_size` is `Some(n > 0)`.
    pub fn irope_slot_bytes_for_ctx(
        model: &LlamaModel,
        kv: &KvCacheConfig,
        ctx_size: Option<usize>,
    ) -> usize {
        let Some(l4) = &model.llama4 else {
            return 0;
        };
        let eff_c = irope_effective_rows(l4.config.attn_chunk_size, ctx_size);
        if eff_c == 0 {
            return 0;
        }
        let n_layers = model.layers.len();
        let step = l4.config.no_rope_layer_step;
        let n_glo = n_layers.checked_div(step).unwrap_or(0);
        let n_irope = n_layers.saturating_sub(n_glo);
        let store_dt = kv.store_dt(model.activation_dtype());
        irope_chunk_layer_bytes_checked(n_irope, model.config.num_kv_heads, eff_c, model.config.head_dim, store_dt)
            .unwrap_or(usize::MAX)
    }

    /// One-time Llama 4 iRoPE widening + active Exact attention scratch + multi-slot Exact global
    /// gather workspace bytes (`0` for non-Llama 4), matching `serve/paged/estimate_llama4.rs`.
    pub(crate) fn llama4_local_scratch_bytes_for_ctx(
        model: &LlamaModel,
        kv: &KvCacheConfig,
        slots: usize,
        ctx_size: Option<usize>,
    ) -> usize {
        let Some(l4) = &model.llama4 else {
            return 0;
        };
        let c = l4.config.attn_chunk_size;
        let act_dt = model.activation_dtype();
        let store_dt = kv.store_dt(act_dt);
        let n_layers = model.layers.len();
        let n_glo = if c == 0 {
            n_layers
        } else {
            n_layers.checked_div(l4.config.no_rope_layer_step).unwrap_or(0)
        };
        let exact_global_gather = llama4_uses_exact_global_gather(model.exec_mode, Some(model.attn_impl));
        llama4_workspace_bytes_checked(
            n_glo,
            model.config.num_heads,
            model.config.num_kv_heads,
            c,
            model.config.head_dim,
            slots,
            kv.prefill_chunk,
            act_dt,
            store_dt,
            ctx_size,
            exact_global_gather,
        )
        .unwrap_or(usize::MAX)
    }
}

/// Stored per-slot Gated DeltaNet recurrent bytes for `linear_layers` layers.
pub(crate) fn gdn_recurrent_bytes(
    linear_layers: usize, hk: usize, hv: usize, dk: usize, dv: usize, conv_kernel: usize, act_dt: Dtype,
) -> usize {
    if linear_layers == 0 {
        return 0;
    }
    let conv_dim = 2usize.saturating_mul(hk).saturating_mul(dk).saturating_add(hv.saturating_mul(dv));
    let conv = conv_kernel.saturating_sub(1).saturating_mul(conv_dim).saturating_mul(act_dt.size());
    let s = hv.saturating_mul(dv).saturating_mul(dk).saturating_mul(4);
    let y_row = hv.saturating_mul(dv).saturating_mul(4);
    let per_layer = crate::alloc::bucket(conv).saturating_add(crate::alloc::bucket(s.saturating_add(y_row)));
    linear_layers.saturating_mul(per_layer)
}

/// Stored per-slot LFM2 ShortConv recurrent bytes for `conv_layers` layers.
/// Each ShortConv layer retains its own `(K - 1) * hidden_size` f32 conv window plus its
/// 1-element f32 scan placeholder (`ShortConv::zero_state`).
pub(crate) fn shortconv_recurrent_bytes(conv_layers: usize, conv_kernel: usize, hidden_size: usize) -> usize {
    if conv_layers == 0 {
        return 0;
    }
    let conv = crate::alloc::bucket(conv_kernel.saturating_sub(1).saturating_mul(hidden_size).saturating_mul(4));
    let placeholder = crate::alloc::bucket(4);
    conv_layers.saturating_mul(conv.saturating_add(placeholder))
}

/// Stored per-slot bounded dense SWA ring bytes for `swa_layers` layers (`K` and `V` buffers,
/// each `alloc::bucket`-rounded `[1, hkv, ring, head_dim]` in `store_dt`).
pub(crate) fn swa_ring_layer_bytes(
    swa_layers: usize, hkv: usize, ring: usize, head_dim: usize, store_dt: Dtype,
) -> usize {
    if swa_layers == 0 || ring == 0 {
        return 0;
    }
    let side = crate::alloc::bucket(
        hkv.saturating_mul(ring).saturating_mul(head_dim).saturating_mul(store_dt.size()),
    );
    swa_layers.saturating_mul(side.saturating_mul(2))
}

/// Checked per-slot bounded dense SWA ring bytes for `swa_layers` layers (`K` and `V` buffers,
/// each `alloc::bucket`-rounded `[1, hkv, ring, head_dim]` in `store_dt`).
pub(crate) fn swa_ring_layer_bytes_checked(
    swa_layers: usize, hkv: usize, ring: usize, head_dim: usize, store_dt: Dtype,
) -> Result<usize> {
    if swa_layers == 0 || ring == 0 {
        return Ok(0);
    }
    let ov = || Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into());
    let raw_side = hkv
        .checked_mul(ring)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(store_dt.size()))
        .ok_or_else(ov)?;
    let side = crate::alloc::bucket(raw_side);
    if side < raw_side || side == usize::MAX {
        return Err(ov());
    }
    side.checked_mul(2)
        .and_then(|layer| swa_layers.checked_mul(layer))
        .ok_or_else(ov)
}

/// Checked Muse-Glimmer local KV + active Exact staging/scratch byte budget, shared verbatim by
/// header-only pre-load estimation (`serve/paged/muse.rs`) and live serving (`serve/paged.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn muse_paged_local_bytes_checked(
    n_swa: usize,
    heads: usize,
    hkv: usize,
    head_dim: usize,
    window: usize,
    prefill_chunk: Option<usize>,
    store_dt: Dtype,
    act_dt: Dtype,
    slots: usize,
    radix: usize,
) -> Result<usize> {
    if n_swa == 0 || window == 0 {
        return Ok(0);
    }
    let ov = || Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into());
    let eff_chunk = prefill_chunk.filter(|&c| c > 0).unwrap_or(1024);
    let ring = window
        .checked_add(eff_chunk)
        .and_then(|v| v.checked_add(63))
        .map(|v| v & !63)
        .ok_or_else(ov)?;
    if u32::try_from(window).is_err() || u32::try_from(ring).is_err() {
        return Err(ov());
    }
    let gather_tk = window
        .saturating_sub(1)
        .checked_add(255)
        .and_then(|v| v.checked_add(eff_chunk))
        .map(|v| v.max(ring))
        .ok_or_else(ov)?;
    if u32::try_from(gather_tk).is_err() {
        return Err(ov());
    }
    let per_slot = swa_ring_layer_bytes_checked(n_swa, hkv, ring, head_dim, store_dt)?;
    let total_slots = slots.checked_add(radix).ok_or_else(ov)?;
    let persistent = per_slot.checked_mul(total_slots).ok_or_else(ov)?;
    if slots == 0 {
        return Ok(persistent);
    }
    let staging_store = swa_ring_layer_bytes_checked(1, hkv, gather_tk, head_dim, store_dt)?;
    let staging_act = if store_dt != act_dt {
        swa_ring_layer_bytes_checked(1, hkv, gather_tk, head_dim, act_dt)?
    } else {
        0
    };
    let _row_check = heads
        .checked_mul(gather_tk)
        .and_then(|v| v.checked_mul(act_dt.size()))
        .ok_or_else(ov)?;
    let attn_scratch = crate::eval::attention_scratch_bound(
        heads, eff_chunk.max(1), gather_tk.max(1), act_dt.size(), usize::MAX,
    );
    persistent
        .checked_add(staging_store)
        .and_then(|v| v.checked_add(staging_act))
        .and_then(|v| v.checked_add(attn_scratch))
        .ok_or_else(ov)
}

/// Checked transient workspace for Muse-Glimmer global NoPE multi-row Exact full-causal prefill
/// (`attend_dense_exact_causal_slot`), shared verbatim by header-only and loaded-model admission
/// whenever `ExecMode::Exact && AttnImpl::Exact` is active (`Ok(0)` if `n_glo == 0 || slots == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn muse_paged_exact_global_workspace_bytes_checked(
    n_glo: usize,
    heads: usize,
    hkv: usize,
    head_dim: usize,
    ctx_size: usize,
    prefill_chunk: Option<usize>,
    store_dt: Dtype,
    act_dt: Dtype,
    slots: usize,
) -> Result<usize> {
    if n_glo == 0 || slots == 0 {
        return Ok(0);
    }
    let ov = || Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into());
    let eff_chunk = prefill_chunk.filter(|&c| c > 0).unwrap_or(1024);
    let tk_blocks = ctx_size
        .div_ceil(super::KV_BLOCK_SIZE)
        .max(1)
        .checked_mul(super::KV_BLOCK_SIZE)
        .ok_or_else(ov)?;
    let tk_logical = ctx_size.max(1);
    let tq = eff_chunk.max(1).min(tk_logical);
    let store_staging = swa_ring_layer_bytes_checked(1, hkv, tk_blocks, head_dim, store_dt)?
        .checked_mul(2)
        .ok_or_else(ov)?;
    let cast_staging = if store_dt != act_dt {
        swa_ring_layer_bytes_checked(1, hkv, tk_logical, head_dim, act_dt)?
    } else {
        0
    };
    let _row_check = heads
        .checked_mul(tk_logical)
        .and_then(|v| v.checked_mul(act_dt.size()))
        .ok_or_else(ov)?;
    let attn_scratch = crate::eval::attention_scratch_bound(
        heads, tq, tk_logical, act_dt.size(), usize::MAX,
    );
    store_staging
        .checked_add(cast_staging)
        .and_then(|v| v.checked_add(attn_scratch))
        .ok_or_else(ov)
}
