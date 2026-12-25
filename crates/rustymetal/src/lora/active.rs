//! Per-call adapter selection for multi-adapter serving (llama.cpp `--lora` parity).
//!
//! A [`LlamaModel`] is shared immutably by the serving engine, so per-request adapter sets
//! cannot live in `model.adapter`. Instead the engine installs a thread-local override with
//! [`override_adapter`] around each forward; every forward path reads the effective adapter
//! through [`LlamaModel::active_adapter`] (the override if one is set, else `model.adapter`).
//! Without an override behaviour is exactly that of `model.adapter`.
//!
//! [`LoraAdapter::scaled_sum`] builds the adapter of one request's adapter set: one adapter at
//! scale `u` is a copy with every layer scale multiplied by `u` (bit-identical to the original at
//! `u = 1`); several plain LoRA adapters are concatenated along the rank axis with their scales
//! folded into `B`, which computes `Σ_k u_k·s_k·(x·A_kᵀ)·B_kᵀ` in one matmul pair. DoRA and IA³
//! are not additive and are only accepted alone at scale 1.

use super::{LoraAdapter, LoraLayer, Module};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, Result};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    /// The adapter override of the current thread (`None`: use `model.adapter`).
    static OVERRIDE: RefCell<Option<Arc<LoraAdapter>>> = const { RefCell::new(None) };
}

/// Restores the previous thread-local adapter override on drop.
pub struct AdapterOverrideGuard {
    prev: Option<Arc<LoraAdapter>>,
}

impl Drop for AdapterOverrideGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        OVERRIDE.with(|o| *o.borrow_mut() = prev);
    }
}

/// Make `adapter` the adapter of every forward on this thread until the guard drops (`None`
/// keeps whatever is active: an outer override or `model.adapter`). The adapter must have no
/// `modules_to_save` (it is never installed into the model).
pub fn override_adapter(adapter: Option<Arc<LoraAdapter>>) -> AdapterOverrideGuard {
    let Some(ad) = adapter else {
        let prev = OVERRIDE.with(|o| o.borrow().clone());
        return AdapterOverrideGuard { prev };
    };
    let prev = OVERRIDE.with(|o| o.borrow_mut().replace(ad));
    AdapterOverrideGuard { prev }
}

/// Clear this thread's adapter override until the guard drops, so every forward runs with its
/// own `model.adapter` (unlike `override_adapter(None)`, which keeps an outer override). Used
/// for forwards of a second model, such as a draft model, inside a slot's adapter scope.
pub fn clear_adapter_override() -> AdapterOverrideGuard {
    let prev = OVERRIDE.with(|o| o.borrow_mut().take());
    AdapterOverrideGuard { prev }
}

/// The adapter a forward runs with: the thread's override, `model.adapter`, or none.
pub enum ActiveAdapter<'a> {
    None,
    Model(&'a LoraAdapter),
    Shared(Arc<LoraAdapter>),
}

impl ActiveAdapter<'_> {
    /// The effective adapter, if any.
    pub fn adapter(&self) -> Option<&LoraAdapter> {
        match self {
            ActiveAdapter::None => None,
            ActiveAdapter::Model(a) => Some(a),
            ActiveAdapter::Shared(a) => Some(a),
        }
    }

    /// The adapter of `module` in block `layer`, if any (wraps logical `layer % phys` on looped
    /// weight-tied Nanbeige models).
    pub fn get(&self, layer: usize, module: Module) -> Option<&LoraLayer> {
        self.adapter().and_then(|a| {
            let idx = a.looped_phys.filter(|&p| p > 0).map_or(layer, |p| layer % p);
            a.get(idx, module)
        })
    }

    pub fn is_some(&self) -> bool {
        !matches!(self, ActiveAdapter::None)
    }

    pub fn is_none(&self) -> bool {
        matches!(self, ActiveAdapter::None)
    }
}

impl LlamaModel {
    /// The adapter of a forward on this thread: an [`override_adapter`] override, else
    /// `self.adapter`.
    pub fn active_adapter(&self) -> ActiveAdapter<'_> {
        if let Some(a) = OVERRIDE.with(|o| o.borrow().clone()) {
            return ActiveAdapter::Shared(a);
        }
        self.adapter.as_ref().map_or(ActiveAdapter::None, ActiveAdapter::Model)
    }

    /// Refuse the active adapter when this architecture does not apply adapters, or when it
    /// does not fit this model (every forward entry point, single-slot and batched, calls this).
    pub(crate) fn check_active_adapter(&self) -> Result<()> {
        if let Some(ad) = self.active_adapter().adapter() {
            if let Some(arch) = self.adapter_unsupported_arch() {
                return Err(Error::Unsupported(format!("LoRA adapters are not yet supported on {arch} models")));
            }
            ad.check_model(self)?;
        }
        Ok(())
    }

    /// Effective decoder [`crate::nn::Config`] for adapter layer indexing: uses physical
    /// `nb.phys_layers` on looped Nanbeige models (whose `self.config.num_layers` is the logical
    /// KV slot count), and borrows `&self.config` unchanged for every other architecture.
    pub(crate) fn adapter_config(&self) -> std::borrow::Cow<'_, crate::nn::Config> {
        if let Some(nb) = self.nanbeige
            && self.config.num_layers != nb.phys_layers
        {
            let mut c = self.config.clone();
            c.num_layers = nb.phys_layers;
            return std::borrow::Cow::Owned(c);
        }
        std::borrow::Cow::Borrowed(&self.config)
    }

    /// `Unsupported` naming the architecture where an adapter cannot even be built, loaded, installed or
    /// merged (Nemotron-H: its blocks are not in `layers`); checked before the `--f32-residual` refusal
    /// so the message names the architecture. The other architectures that skip adapters in their
    /// forward refuse at the first forward or trainer (`adapter_unsupported_arch`).
    pub(crate) fn check_adapters_supported(&self) -> Result<()> {
        use crate::nn::ArchId;
        let _arch = (&self.nemotron_h, &self.nemochonk, &self.nanbeige, &self.qwen4, &self.llama4, &self.inkling2, &self.muse, &self.gemma4, &self.deepseek2, &self.gpt_oss, &self.glm5);
        match self.arch_id() {
            ArchId::NemotronH | ArchId::Lfm2 => Err(Error::Unsupported(format!("LoRA / IA3 adapters, merging and full fine-tuning are not yet supported on {} models", self.nh_label()))),
            ArchId::NemoChonk => Err(Error::Unsupported("LoRA / IA3 adapters, merging and full fine-tuning are not yet supported on NemoChonk models".into())),
            ArchId::Standard | ArchId::Qwen35Hybrid | ArchId::MiniCpm5 | ArchId::Qwen4 | ArchId::Llama4
            | ArchId::Inkling2 | ArchId::MuseGlimmer | ArchId::Gemma4 | ArchId::Nanbeige
            | ArchId::DeepSeek2 | ArchId::Glm5 | ArchId::GptOss => Ok(()),
        }
    }

    /// The architecture name when this model's forward does not apply LoRA adapters (an
    /// active adapter must be refused, not silently ignored), else `None`.
    pub fn adapter_unsupported_arch(&self) -> Option<&'static str> {
        use crate::nn::ArchId;
        match self.arch_id() {
            ArchId::DeepSeek2 => Some("DeepSeek2/GLM-4.7"),
            ArchId::Glm5 => Some(self.hybrid_arch_label()),
            ArchId::NemotronH | ArchId::Lfm2 => Some(self.nh_label()),
            ArchId::NemoChonk => Some("NemoChonk"),
            ArchId::Standard | ArchId::Qwen35Hybrid | ArchId::MiniCpm5 | ArchId::Qwen4 | ArchId::Llama4
            | ArchId::Inkling2 | ArchId::MuseGlimmer | ArchId::Gemma4 | ArchId::GptOss | ArchId::Nanbeige => None,
        }
    }
}

impl LoraAdapter {
    /// Whether this adapter is plain additive LoRA (no DoRA, no IA³, no `modules_to_save`), the
    /// only kind that can be mixed with other adapters or scaled per request.
    pub fn is_additive(&self) -> bool {
        self.saved.is_empty() && self.layers.iter().flatten().flatten().all(|l| l.dora.is_none() && l.ia3.is_none())
    }

    /// The adapter computing `Σ_k scale_k · adapter_k` (see the module docs). Entries with scale 0
    /// are skipped; an empty set is an error. A single entry at scale 1 is an exact copy (any
    /// kind without `modules_to_save`); otherwise every entry must be [`Self::is_additive`].
    pub fn scaled_sum(parts: &[(&LoraAdapter, f32)]) -> Result<LoraAdapter> {
        let parts: Vec<(&LoraAdapter, f32)> = parts.iter().copied().filter(|(_, s)| *s != 0.0).collect();
        let Some(&(first, _)) = parts.first() else {
            return Err(Error::InvalidArgument("empty adapter set".into()));
        };
        if parts.iter().any(|(a, _)| !a.saved.is_empty()) {
            return Err(Error::Unsupported("adapters with modules_to_save cannot be selected per request".into()));
        }
        if parts.iter().any(|(_, s)| !s.is_finite()) {
            return Err(Error::InvalidArgument("adapter scales must be finite".into()));
        }
        if parts.len() == 1 && parts[0].1 == 1.0 {
            return Ok(first.clone());
        }
        if parts.iter().any(|(a, _)| !a.is_additive()) {
            return Err(Error::Unsupported(
                "DoRA / IA3 adapters are not additive: they can only be used alone at scale 1".into(),
            ));
        }
        let n = first.layers.len();
        if parts.iter().any(|(a, _)| a.layers.len() != n) {
            return Err(Error::InvalidArgument("adapters cover different layer counts".into()));
        }
        let mut out = first.clone();
        for (i, slots) in out.layers.iter_mut().enumerate() {
            for m in Module::ALL {
                let contrib: Vec<(&LoraLayer, f32)> =
                    parts.iter().filter_map(|(a, s)| a.get(i, m).map(|l| (l, *s))).collect();
                slots[m.index()] = combine_layer(&contrib)?;
            }
        }
        Ok(out)
    }
}

/// One module's combined layer: a single contributor keeps its arrays with `scale·u`; several
/// are concatenated on the rank axis (`A` rows, `B` columns) with `scale·u` folded into `B`.
fn combine_layer(contrib: &[(&LoraLayer, f32)]) -> Result<Option<LoraLayer>> {
    match contrib {
        [] => Ok(None),
        [(l, u)] => Ok(Some(LoraLayer::new(l.a.clone(), l.b.clone(), l.scale * u))),
        _ => {
            let nd = contrib[0].0.a.ndim();
            if nd < 2 || contrib.iter().any(|(l, _)| l.a.ndim() != nd || l.b.ndim() != nd) {
                return Err(Error::InvalidArgument("adapters disagree on a module's layout (dense vs MoE experts)".into()));
            }
            let a_parts: Vec<&Array> = contrib.iter().map(|(l, _)| &l.a).collect();
            let b_parts: Vec<Array> = contrib
                .iter()
                .map(|(l, u)| l.b.try_binary(&Array::scalar(l.scale * u, l.b.device())?, BinaryOp::Mul))
                .collect::<Result<_>>()?;
            let b_refs: Vec<&Array> = b_parts.iter().collect();
            let a = Array::try_concatenate(&a_parts, nd as isize - 2)?.try_contiguous()?;
            let b = Array::try_concatenate(&b_refs, nd as isize - 1)?.try_contiguous()?;
            crate::eval(&[&a, &b])?;
            Ok(Some(LoraLayer::new(a, b, 1.0)))
        }
    }
}
