//! Structural geometry and eligibility for [`super::PagedKvPool`], derived from
//! [`KvModelTopology::from_model`] so hybrid recurrent models compact the pool strictly to
//! their full-causal attention layers (`num_attn_layers`).

use super::super::topology::{KvModelTopology, KvPlaneCoupling, KvSpanKind};
use super::super::tq4::{self, paged_sealed};
use super::super::{KvCacheConfig, KvQuant};
use crate::nn::{LlamaModel, Mixer};
use crate::{Device, Dtype, Error, ExecMode, Result};

/// Pinned refusal string for non-eligible recurrent architectures (e.g. Nemotron-H Mamba2, Qwen4).
pub(crate) const ERR_RECURRENT_UNSUPPORTED: &str =
    "paged_kv: model has recurrent state; paged KV is not supported";

/// Per-layer sliding-window attention descriptor (always empty in Slice 2a; prepares Slice 2b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwaLayerSpec {
    pub model_layer: usize,
    pub window: usize,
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
    /// `NhMixer::Conv`). Used by `PagedBatchWriteTx::commit_with_roots` to require fresh staging.
    pub recurrent_layers: Vec<usize>,
    pub swa_specs: Vec<SwaLayerSpec>,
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
        }
    }

    /// Total model/block layers mapped by [`Self::layer_to_pool`].
    pub fn total_layers(&self) -> usize {
        self.layer_to_pool.len()
    }

    /// Validate that `model` and `cfg` are eligible for [`super::PagedKvPool`] and return the
    /// compacted [`PagedPoolGeometry`] (`num_attn_layers`). Fails closed with pinned diagnostics.
    pub fn from_model(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<Self> {
        let unsupported_recurrent = model.qwen4.is_some()
            || model.inkling2.is_some()
            || model.glm5.is_some()
            || model.nemochonk.is_some()
            || model.deepseek41.is_some()
            || model.nemotron_h.as_ref().is_some_and(|nh| nh.is_mamba_stack())
            || model.layers.iter().any(|l| !matches!(l.mixer, Mixer::Attention(_) | Mixer::Linear(_)));
        if unsupported_recurrent {
            return Err(Error::Unsupported(ERR_RECURRENT_UNSUPPORTED.into()));
        }
        if model.llama4.is_some() {
            return Err(Error::Unsupported("--paged-kv: Llama 4 decoder is not supported in paged serve yet".into()));
        }
        let non_full_model = model.config.sliding_window.is_some()
            || model.config.layer_attn.is_some()
            || model.gpt_oss.is_some()
            || model.gemma4.is_some()
            || model.muse.is_some()
            || model.deepseek2.is_some()
            || model.nanbeige.is_some();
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
        let mut paged_layers = 0usize;
        let (mut hkv, mut head_dim) = (None, None);
        let mut swa_specs = Vec::new();
        for (idx, l) in topo.layers.iter().enumerate() {
            match l.span {
                KvSpanKind::FullGlobal => {
                    if l.coupling != KvPlaneCoupling::IndependentKV
                        || l.has_trained_indexer
                        || hkv.is_some_and(|h| h != l.h_kv)
                        || head_dim.is_some_and(|d| d != l.head_dim)
                    {
                        return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
                    }
                    hkv = Some(l.h_kv);
                    head_dim = Some(l.head_dim);
                    layer_to_pool.push(Some(paged_layers));
                    paged_layers += 1;
                }
                KvSpanKind::RecurrentState => layer_to_pool.push(None),
                KvSpanKind::SlidingWindow(window) => {
                    swa_specs.push(SwaLayerSpec { model_layer: idx, window, hkv: l.h_kv, head_dim: l.head_dim });
                    layer_to_pool.push(None);
                }
            }
        }
        if !swa_specs.is_empty() {
            return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
        }
        let recurrent_layers: Vec<usize> = if let Some(nh) = &model.nemotron_h {
            nh.conv_layer_indices()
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
            return Err(Error::Unsupported(ERR_RECURRENT_UNSUPPORTED.into()));
        }
        let hkv = hkv.unwrap_or(model.config.num_kv_heads);
        let head_dim = head_dim.unwrap_or(model.config.head_dim);
        if cfg.quant.is_some_and(|q| q.is_tq4()) {
            reference::tq4::check_head_dim(head_dim).map_err(Error::Unsupported)?;
        }
        Ok(Self { paged_layers, hkv, head_dim, layer_to_pool, has_recurrent, recurrent_layers, swa_specs })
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
            return nh.lfm2_recurrent_slot_bytes(model.config.hidden_size);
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
