//! The adapted layer, the adapters of a model, and PEFT-layout save/load (docs/FP_CONTRACT.md
//! "LoRA").

mod install;
mod layer;

pub use layer::LoraLayer;
pub(crate) use install::SuspendedRef;
pub(crate) use layer::{adapt_all, adapt_gathered_all, dropout_eval_guard, dropout_pass_guard, DropoutCtx};
pub(super) use install::{attached_has_installed, is_installed};
pub(super) use layer::DropoutSlot;

use super::dora::{self, DoraBase, DoraState};
use super::ia3::Ia3Config;
use super::io::peft_prefix;
use super::null_basis::NullBasisSpec;
use super::saved::{self, SavedKind, SavedModule};
use super::{LoraConfig, Module, PEFT_PREFIX};
use crate::nn::LlamaModel;
use crate::random::Key;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic per-adapter identity (never reused across live or cloned adapters).
static NEXT_ADAPTER_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_adapter_id() -> u64 {
    NEXT_ADAPTER_ID.fetch_add(1, Ordering::Relaxed)
}

/// The adapters of a whole model: per block, one optional [`LoraLayer`] per [`Module`], plus
/// any full-rank `modules_to_save` master weights (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub struct LoraAdapter {
    pub config: LoraConfig,
    pub(super) ia3_cfg: Option<Ia3Config>,
    pub(super) layers: Vec<[Option<LoraLayer>; Module::COUNT]>,
    pub(super) saved: Vec<SavedModule>,
    /// The model's decoder prefix (`model.`, or `model.language_model.` for Qwen3.5): the
    /// saved tensor names and full paths use it, as PEFT names that model's modules.
    pub(super) prefix: String,
    /// Unique per-adapter identity used to scope thread-local training dropout.
    pub(super) id: u64,
    /// Physical block count for looped weight-tied architectures (Nanbeige), so `ActiveAdapter::get`
    /// wraps logical layer indices `i % phys` across passes.
    pub(super) looped_phys: Option<usize>,
    pub(super) nb_basis_sha256: Option<String>,
}

/// A clone is a new adapter (its own dropout scope) that is installed nowhere: its
/// `modules_to_save` weights must be installed with [`LoraAdapter::install_into`] before it runs
/// on, trains on, or sets parameters into a model, even the one the original is installed in.
/// Installing it over its source's trained weights keeps the source's recorded base weights.
impl Clone for LoraAdapter {
    fn clone(&self) -> Self {
        let id = next_adapter_id();
        let layers = self
            .layers
            .iter()
            .map(|slots| {
                slots.clone().map(|opt| {
                    opt.map(|mut l| {
                        if let Some(s) = &mut l.slot {
                            s.adapter_id = id;
                        }
                        l
                    })
                })
            })
            .collect();
        let saved = self.saved.iter().map(|s| SavedModule { installed: None, inherited: s.installed.clone().or_else(|| s.inherited.clone()), ..s.clone() }).collect();
        LoraAdapter { config: self.config.clone(), ia3_cfg: self.ia3_cfg.clone(), layers, saved, prefix: self.prefix.clone(), id, looped_phys: self.looped_phys, nb_basis_sha256: self.nb_basis_sha256.clone() }
    }
}

impl LoraAdapter {
    /// Whether this adapter is an IA³ (`peft_type = "IA3"`) adapter.
    pub fn is_ia3(&self) -> bool {
        self.ia3_cfg.is_some()
    }

    /// Whether this adapter trains `lm_head` full-rank via `modules_to_save`.
    pub fn has_trainable_lm_head(&self) -> bool {
        self.saved.iter().any(|s| matches!(s.kind, SavedKind::LmHead))
    }

    /// Drop any lazily memoized inference `-B` buffers (used by `ProbeGuard` so untraced DPO
    /// probe forwards never leave cached `-B` allocations live after probe exit).
    pub(crate) fn clear_neg_b_caches(&self) {
        for slots in &self.layers {
            for layer in slots.iter().flatten() {
                layer.clear_neg_b_cache();
            }
        }
    }

    /// IA³ configuration if this adapter was created or loaded with `peft_type = "IA3"`.
    pub fn ia3_config(&self) -> Option<&Ia3Config> {
        self.ia3_cfg.as_ref()
    }

    /// Update the Philox dropout seed on `self.config` (restored on `--resume`, since PEFT
    /// `adapter_config.json` does not store `seed`).
    pub fn set_seed(&mut self, seed: u64) {
        self.config.seed = seed;
    }

    /// Fresh adapters for `model` (docs/FP_CONTRACT.md "LoRA", initialisation): B = +0, A
    /// uniform in (-1/sqrt(in), 1/sqrt(in)) from `Key::new(seed).fold_in(layer).fold_in(m)`.
    /// The model's logits are unchanged until B moves. Evaluated on the model's device.
    pub fn new(model: &LlamaModel, config: LoraConfig) -> Result<LoraAdapter> {
        Self::new_with_basis(model, config, None)
    }

    /// Initialize a residual-input adapter in the supplied frozen basis.
    pub fn new_null_basis(model: &LlamaModel, config: LoraConfig, basis: &NullBasisSpec) -> Result<Self> {
        Self::new_with_basis(model, config, Some(basis))
    }

    /// Canonical identity of a live NB-LoRA basis.
    pub fn nb_basis_sha256(&self) -> Option<&str> {
        self.nb_basis_sha256.as_deref()
    }

    fn new_with_basis(model: &LlamaModel, config: LoraConfig, basis: Option<&NullBasisSpec>) -> Result<Self> {
        let bases = basis.map(|spec| spec.materialize(model, &config)).transpose()?;
        model.check_adapters_supported()?;
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA is not supported on --f32-residual models (inference-only; reload without --f32-residual)".into()));
        }
        if model.glm5.is_some() && config.use_dora {
            return Err(Error::Unsupported(format!(
                "DoRA is not yet supported on {} models",
                model.hybrid_arch_label()
            )));
        }
        let c = model.adapter_config();
        let c = &*c;
        super::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
        config.validate(c)?;
        super::routed::check_training_mode(model, &config)?;
        let mask = super::routed::validate_and_mask(model, &config)?;
        let dev = model.device;
        let key = Key::new(config.seed);
        let id = next_adapter_id();
        let mut layers = vec![];
        for i in 0..c.num_layers {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut slots: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for m in Module::ALL {
                if !config.targets_at(c, i, m) {
                    continue;
                }
                if model.glm5.is_some() && !m.exists_for_model(model, i) {
                    if m.exists(c, i) {
                        return Err(Error::Unsupported(format!(
                            "LoRA module {} is not yet supported on {} models",
                            m.path_at(c, i),
                            model.hybrid_arch_label()
                        )));
                    }
                    continue;
                }
                if !m.exists_for_model(model, i) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha_at(c, i, m);
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                let (fin, fout) = m.dims_for_model(model, i);
                let ns = bases.as_ref().and_then(|bases| bases.get(&i));
                let a_width = ns.map_or(fin, |ns| ns.shape()[1]);
                let bound = (1.0 / (a_width as f64).sqrt()) as f32;
                let s = |v: f32| Array::scalar(v, dev);
                let (a_shape, b_shape): (Vec<usize>, Vec<usize>) = if m.is_moe_expert(c, i) {
                    let e = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
                    (vec![e, r, fin], vec![e, fout, r])
                } else {
                    (vec![r, a_width], vec![fout, r])
                };
                let u = crate::random::uniform(key.fold_in(li).fold_in(m.index() as u32), &a_shape, dev)?;
                let a = u.try_binary(&s(2.0)?, BinaryOp::Mul)?.try_binary(&s(1.0)?, BinaryOp::Sub)?.try_binary(&s(bound)?, BinaryOp::Mul)?;
                let a = super::routed::mask_array(mask.as_ref(), &a)?;
                let b = s(0.0)?.try_broadcast_to(&b_shape)?.try_contiguous()?;
                let slot = Some(DropoutSlot { adapter_id: id, layer: li, module: m.index() as u32 });
                let mut layer = LoraLayer::build(a, b, scale, slot, None, None);
                layer.null_basis = ns.cloned();
                slots[m.index()] = Some(layer);
            }
            layers.push(slots);
        }
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        if !saved_kinds.is_empty() && attached_has_installed(model) {
            return Err(Error::InvalidArgument(
                "model.adapter has installed modules_to_save weights, which would be captured as the new adapter's base weights: detach it first with LoraAdapter::detach_from".into(),
            ));
        }
        let mut saved = Vec::with_capacity(saved_kinds.len());
        for kind in saved_kinds {
            let w = kind.model_weight(model)?;
            let master = w.try_astype(Dtype::F32)?.try_contiguous()?;
            saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: Some(w.clone()), inherited: None });
        }
        super::routed::check_slots(c, &config, &layers, saved.is_empty())?;
        let all_eval: Vec<&Array> = layers.iter().flatten().flatten().flat_map(|l| [&l.a, &l.b]).chain(saved.iter().map(|s| &s.master)).collect();
        crate::eval(&all_eval)?;
        if config.use_dora {
            if let Some(warn) = dora::dora_normed_warning(model, &config) {
                eprintln!("{warn}");
            } else if config.dora_skip_normed {
                let skipped = dora::dora_rmsnorm_followed_targets(model, &config);
                if !skipped.is_empty() {
                    eprintln!(
                        "info: --dora-skip-normed keeping additive LoRA (skipping DoRA magnitude vector) on RMSNorm-followed projections ({})",
                        skipped.join(", ")
                    );
                }
            }
            for (i, slots) in layers.iter_mut().enumerate() {
                for m in Module::ALL {
                    if let Some(l) = &mut slots[m.index()] {
                        if config.dora_skip_normed && dora::is_rmsnorm_followed(model, i, m) {
                            continue;
                        }
                        let (base, bias) = DoraBase::extract(model, i, m)?;
                        let (raw_m, norm) = dora::compute_dora_raw_and_denom(&base, &l.a, &l.b, l.scale)?;
                        l.dora = Some(DoraState { m: raw_m, norm, base, bias });
                    }
                }
            }
        }
        Ok(LoraAdapter { config, ia3_cfg: None, layers, saved, prefix: peft_prefix(model), id, looped_phys: model.nanbeige.map(|nb| nb.phys_layers), nb_basis_sha256: basis.map(|s| s.digest().to_owned()) })
    }

    /// Build a read-only additive [`LoraAdapter`] from pre-validated trunk `(A, B, scale)` slots
    /// (zero `modules_to_save`, no DoRA/IA³; used by `wsp::lowrank_mount`).
    pub fn from_lowrank_layers(
        model: &LlamaModel,
        layers: Vec<[Option<LoraLayer>; Module::COUNT]>,
    ) -> LoraAdapter {
        let r = layers
            .iter()
            .flatten()
            .flatten()
            .map(LoraLayer::rank)
            .max()
            .unwrap_or(1);
        let config = LoraConfig {
            r,
            alpha: r as f64,
            target_modules: super::Targets::Modules(Vec::new()),
            ..LoraConfig::default()
        };
        LoraAdapter {
            config,
            ia3_cfg: None,
            layers,
            saved: Vec::new(),
            prefix: peft_prefix(model),
            id: next_adapter_id(),
            looped_phys: model.nanbeige.map(|nb| nb.phys_layers),
            nb_basis_sha256: None,
        }
    }

    /// The adapter of `module` in block `layer`, if any.
    pub fn get(&self, layer: usize, module: Module) -> Option<&LoraLayer> {
        self.layers.get(layer).and_then(|l| l[module.index()].as_ref())
    }

    /// Blocks covered.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Whether this adapter includes any packed 3-D MoE expert LoRA layers
    /// (`mlp.switch_mlp.{gate,up,down}_proj`; rustymetal-only layout, not loadable by HF PEFT).
    pub fn has_moe_experts(&self) -> bool {
        self.layers.iter().flatten().flatten().any(|l| l.num_experts().is_some())
    }

    /// Saved full-rank module kinds (`modules_to_save`), in fixed parameter order.
    pub fn saved_kinds(&self) -> Vec<SavedKind> {
        self.saved.iter().map(|s| s.kind).collect()
    }

    /// Number of LoRA/DoRA/IA³ parameter tensors preceding any `modules_to_save` master weights
    /// in [`LoraAdapter::params`].
    pub(crate) fn lora_param_count(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .flatten()
            .map(|l| if l.ia3.is_some() { 1 } else if l.dora.is_some() { 3 } else { 2 })
            .sum()
    }

    /// Every trainable array in the fixed order: per adapted `(layer, Module::index)`, `ia3_l`
    /// (for IA³) or `A`, `B` (and DoRA `m` when `use_dora`), then `modules_to_save` f32 masters.
    pub fn params(&self) -> Vec<Array> {
        let mut out = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for l in self.layers.iter().flatten().flatten() {
            if let Some(ia3_st) = &l.ia3 {
                out.push(ia3_st.l.clone());
            } else {
                out.push(l.a.clone());
                out.push(l.b.clone());
                if let Some(d) = &l.dora {
                    out.push(d.m.clone());
                }
            }
        }
        out.extend(self.saved.iter().map(|s| s.master.clone()));
        out
    }

    /// Canonical parameter names in the exact order of [`LoraAdapter::params`]: packed 3-D
    /// `mlp.switch_mlp.*` keys for MoE experts (even when saved with `--peft-experts`), followed by
    /// `modules_to_save` PEFT names.
    pub fn param_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for (i, slots) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(l) = &slots[m.index()] {
                    let path = if l.num_experts().is_some() {
                        format!("{}layers.{i}.mlp.switch_mlp.{}", self.prefix, m.name())
                    } else {
                        m.path_in(&self.prefix, i)
                    };
                    if l.ia3.is_some() {
                        out.push(format!("{PEFT_PREFIX}{path}.ia3_l"));
                    } else {
                        out.push(format!("{PEFT_PREFIX}{path}.lora_A.weight"));
                        out.push(format!("{PEFT_PREFIX}{path}.lora_B.weight"));
                        if l.dora.is_some() {
                            out.push(format!("{PEFT_PREFIX}{path}.lora_magnitude_vector"));
                        }
                    }
                }
            }
        }
        out.extend(self.saved.iter().map(|s| s.kind.peft_name(&self.prefix)));
        out
    }

    /// Per-parameter storage dtype (`None` for LoRA/DoRA/IA³ tensors, `Some(dt)` for
    /// `modules_to_save` entries), matching [`LoraAdapter::params`] order.
    pub(crate) fn param_saved_storage_dtypes(&self) -> Vec<Option<Dtype>> {
        let n_lora = self.lora_param_count();
        let mut out = vec![None; n_lora];
        out.extend(self.saved.iter().map(|s| Some(s.target_dtype)));
        out
    }

    /// The trainable leaf arrays used inside decoder layers `[lo, hi)`, matching the leaf order
    /// of [`LoraAdapter::params`] (per block, `Module::index` order: `ia3_l` or `a`, `b`[,
    /// `dora.m`]) followed by the layer-indexed `modules_to_save` model weights. These are the
    /// custom-VJP inputs of a checkpointed chunk (docs/FP_CONTRACT_GRAD_CHECKPOINT.md §1).
    pub(crate) fn chunk_leaves(&self, model: &LlamaModel, lo: usize, hi: usize) -> Result<Vec<Array>> {
        let mut out = Vec::new();
        for slots in self.layers.get(lo..hi.min(self.layers.len())).unwrap_or(&[]) {
            for l in slots.iter().flatten() {
                if let Some(ia3_st) = &l.ia3 {
                    out.push(ia3_st.l.clone());
                } else {
                    out.push(l.a.clone());
                    out.push(l.b.clone());
                    if let Some(d) = &l.dora {
                        out.push(d.m.clone());
                    }
                }
            }
        }
        for s in &self.saved {
            let layer = match s.kind {
                SavedKind::InputNorm(i) | SavedKind::PostAttnNorm(i) | SavedKind::QNorm(i) | SavedKind::KNorm(i) => i,
                SavedKind::FinalNorm | SavedKind::LmHead => continue,
            };
            if layer >= lo && layer < hi {
                out.push(s.kind.model_weight(model)?.clone());
            }
        }
        Ok(out)
    }

    /// Trainable leaf arrays for one Inkling 2 physical layer's attention (`is_ffn == false`:
    /// `Q/K/V/O/AttnGate`) or FFN (`is_ffn == true`: `Gate/Up/Down`, including MoE expert
    /// LoRA/DoRA/IA³ parameters) sub-layer checkpoint chunk
    /// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.1). `model.layers` is empty on Inkling 2, so
    /// `modules_to_save` (`FinalNorm`, `LmHead`) remain outer leaves outside `forward_hidden`.
    pub(crate) fn inkling2_sublayer_leaves(&self, ip: usize, is_ffn: bool) -> Vec<Array> {
        let Some(slots) = self.layers.get(ip) else {
            return Vec::new();
        };
        let mods: &[Module] = if is_ffn {
            &[Module::Gate, Module::Up, Module::Down]
        } else {
            &[Module::Q, Module::K, Module::V, Module::O, Module::AttnGate]
        };
        let mut out = Vec::new();
        for &m in mods {
            if let Some(l) = &slots[m.index()] {
                if let Some(ia3_st) = &l.ia3 {
                    out.push(ia3_st.l.clone());
                } else {
                    out.push(l.a.clone());
                    out.push(l.b.clone());
                    if let Some(d) = &l.dora {
                        out.push(d.m.clone());
                    }
                }
            }
        }
        out
    }

    /// A detached replica of this adapter for activation-checkpoint recompute: same adapter id,
    /// dropout slots, parameters, scales, and saved records, with fresh `-B` caches. Unlike
    /// [`Clone`] it is not a new adapter identity and changes no installation state
    /// (docs/FP_CONTRACT_GRAD_CHECKPOINT.md §1).
    pub(crate) fn replay_snapshot(&self) -> LoraAdapter {
        let layers = self
            .layers
            .iter()
            .map(|slots| {
                slots.clone().map(|opt| {
                    opt.map(|l| {
                        let mut snapshot = LoraLayer::build(l.a, l.b, l.scale, l.slot, l.dora, l.ia3);
                        snapshot.null_basis = l.null_basis;
                        snapshot
                    })
                })
            })
            .collect();
        LoraAdapter {
            config: self.config.clone(),
            ia3_cfg: self.ia3_cfg.clone(),
            layers,
            saved: self.saved.clone(),
            prefix: self.prefix.clone(),
            id: self.id,
            looped_phys: self.looped_phys,
            nb_basis_sha256: self.nb_basis_sha256.clone(),
        }
    }

    /// All resident arrays owned by this adapter (trainable parameters, detached DoRA norms,
    /// `modules_to_save` original/installed/inherited backups, and cached `-B` copies).
    pub(crate) fn resident_arrays(&self) -> Vec<Array> {
        let mut out = self.params();
        for l in self.layers.iter().flatten().flatten() {
            if let Some(d) = &l.dora {
                out.push(d.norm.clone());
            }
            out.extend(l.null_basis.iter().cloned());
            if let Some(nb) = l.cached_neg_b() {
                out.push(nb);
            }
        }
        for s in &self.saved {
            out.push(s.original.clone());
            if let Some(inst) = &s.installed {
                out.push(inst.clone());
            }
            if let Some(inh) = &s.inherited {
                out.push(inh.clone());
            }
        }
        out
    }

    /// `(installed.ptr_id(), original)` pairs for installed `modules_to_save` entries so
    /// [`LlamaModel::base_weight_bytes`] measures the base model's original tensors rather than
    /// adapter-allocated replacements.
    pub(crate) fn saved_installed_originals(&self) -> Vec<(usize, Array)> {
        self.saved
            .iter()
            .filter_map(|s| s.installed.as_ref().map(|inst| (inst.ptr_id() as usize, s.original.clone())))
            .collect()
    }

    /// Per-parameter LoRA+ learning-rate multipliers matching [`LoraAdapter::params`] order
    /// (`docs/FP_CONTRACT_DORA.md` §1): `loraplus_lr_ratio` on every `lora_B`, `1.0` on `lora_A`,
    /// DoRA `lora_magnitude_vector` (`m`) and `modules_to_save` masters. An IA³ adapter has no
    /// `lora_B`, so a ratio other than `1.0` is refused rather than ignored.
    pub fn param_lr_mults(&self, loraplus_lr_ratio: f32) -> Result<Vec<f32>> {
        if !(loraplus_lr_ratio.is_normal() && loraplus_lr_ratio > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "loraplus_lr_ratio {loraplus_lr_ratio} must be a positive normal f32"
            )));
        }
        if self.is_ia3() && loraplus_lr_ratio != 1.0 {
            return Err(Error::InvalidArgument(format!(
                "LoRA+ (loraplus_lr_ratio {loraplus_lr_ratio}) needs lora_B matrices: it does not apply to an IA3 adapter"
            )));
        }
        let mut mults = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for l in self.layers.iter().flatten().flatten() {
            if l.ia3.is_some() {
                mults.push(1.0);
            } else {
                mults.push(1.0);
                mults.push(loraplus_lr_ratio);
                if l.dora.is_some() {
                    mults.push(1.0);
                }
            }
        }
        mults.resize(mults.len() + self.saved.len(), 1.0);
        Ok(mults)
    }

    /// Per-parameter learning-rate multipliers for `model` matching [`LoraAdapter::params`] order,
    /// composing LoRA+ (`loraplus_lr_ratio` on `lora_B`) with weight-tied loop scaling
    /// `1.0 / (passes as f32)` on reused layers (`docs/FP_CONTRACT_DORA.md` §1):
    /// - Inkling 2 Loop (`num_passes > 1`): physical layers `core_start..core_end` and their saved
    ///   per-layer norms;
    /// - Looped Nanbeige (`loops > 1`): all physical layers `0..self.layers.len()`, their saved
    ///   per-layer norms, and `SavedKind::FinalNorm` when `!skip_loop_final_norm` (runs `loops`
    ///   times; `1.0` when `skip_loop_final_norm`); `SavedKind::LmHead` always stays `1.0`.
    pub fn param_lr_mults_for_model(&self, model: &LlamaModel, loraplus_lr_ratio: f32) -> Result<Vec<f32>> {
        let mut mults = self.param_lr_mults(loraplus_lr_ratio)?;
        let (passes, core, scale_final_norm) = if let Some(lp) = model.inkling2.as_ref().and_then(|ink| ink.config.loop_cfg.as_ref()) {
            (lp.num_passes, lp.core_start..lp.core_end, false)
        } else if let Some(nb) = model.nanbeige {
            (nb.loops, 0..self.layers.len(), !nb.skip_loop_final_norm)
        } else {
            return Ok(mults);
        };
        if passes <= 1 {
            return Ok(mults);
        }
        let pass_scale = reference::ops::div(1.0, passes as f32);
        let mut idx = 0usize;
        for (ip, slots) in self.layers.iter().enumerate() {
            let in_core = core.contains(&ip);
            for l in slots.iter().flatten() {
                let count = if l.ia3.is_some() { 1 } else if l.dora.is_some() { 3 } else { 2 };
                if in_core {
                    for c in &mut mults[idx..idx + count] {
                        *c = reference::ops::mul(*c, pass_scale);
                    }
                }
                idx += count;
            }
        }
        for (s, c) in self.saved.iter().zip(&mut mults[idx..]) {
            let scale = match s.kind {
                SavedKind::InputNorm(i) | SavedKind::PostAttnNorm(i) | SavedKind::QNorm(i) | SavedKind::KNorm(i) => core.contains(&i),
                SavedKind::FinalNorm => scale_final_norm,
                SavedKind::LmHead => false,
            };
            if scale {
                *c = reference::ops::mul(*c, pass_scale);
            }
        }
        Ok(mults)
    }

    /// Per-parameter weight-decay multipliers matching [`LoraAdapter::params`] order
    /// (`docs/FP_CONTRACT_DORA.md` §1): `1.0` on LoRA `lora_A` / `lora_B` and 2-D
    /// `modules_to_save` (`lm_head`); `0.0` on DoRA `lora_magnitude_vector` (`m`), IA³ `ia3_l`,
    /// and 1-D `modules_to_save` norms.
    pub fn param_wd_mults(&self) -> Vec<f32> {
        let mut mults = Vec::with_capacity(self.lora_param_count() + self.saved.len());
        for l in self.layers.iter().flatten().flatten() {
            if l.ia3.is_some() {
                mults.push(0.0);
            } else {
                mults.push(1.0);
                mults.push(1.0);
                if l.dora.is_some() {
                    mults.push(0.0);
                }
            }
        }
        for s in &self.saved {
            mults.push(if s.kind.is_norm() { 0.0 } else { 1.0 });
        }
        mults
    }

    /// The corresponding `model` weight arrays for `modules_to_save` (in their storage dtype,
    /// same order as the tail of [`LoraAdapter::params`]), used as differentiation leaves.
    pub(crate) fn saved_model_weights(&self, model: &LlamaModel) -> Result<Vec<Array>> {
        self.saved.iter().map(|s| Ok(s.kind.model_weight(model)?.clone())).collect()
    }

    /// Target storage dtypes of each saved module (same order as [`LoraAdapter::saved_kinds`]).
    pub(crate) fn saved_dtypes(&self) -> Vec<Dtype> {
        self.saved.iter().map(|s| s.target_dtype).collect()
    }

    /// Replace the LoRA parameters (same order, shapes, f32 and device as [`LoraAdapter::params`]).
    /// Refuses adapters with `modules_to_save`: use [`LoraAdapter::set_params_into`] so the model's
    /// weights stay in sync with the f32 master weights.
    pub fn set_params(&mut self, params: Vec<Array>) -> Result<()> {
        if !self.saved.is_empty() {
            return Err(Error::InvalidArgument("adapter has modules_to_save: use set_params_into(params, &mut model) so model weights stay in sync".into()));
        }
        self.set_lora_slice(params)
    }

    /// Replace all trainable parameters (LoRA A/B + `modules_to_save` f32 master weights) and
    /// install `R_dt(master)` into `model` (all evaluated together). The adapter must already be
    /// installed in `model` ([`Self::check_model`]; typically taken out of `model.adapter` for the
    /// call and put back). Validates adapter and model compatibility before evaluating or mutating
    /// `model`.
    pub fn set_params_into(&mut self, params: Vec<Array>, model: &mut LlamaModel) -> Result<()> {
        self.check_model(model)?;
        let old = self.params();
        if params.len() != old.len() || params.iter().zip(&old).any(|(p, o)| p.shape() != o.shape() || p.dtype() != Dtype::F32 || p.device() != o.device()) {
            return Err(Error::InvalidArgument("LoRA parameters do not match the adapter".into()));
        }
        for s in &self.saved {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || cur.dtype() != s.target_dtype || cur.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
        }
        let n_lora = self.lora_param_count();
        let mut rest = params;
        let saved_masters = rest.split_off(n_lora);
        let cast_ws: Vec<Array> = saved_masters
            .iter()
            .zip(&self.saved)
            .map(|(m, s)| if s.target_dtype == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(s.target_dtype)?.try_contiguous() })
            .collect::<Result<_>>()?;
        let refs: Vec<&Array> = rest.iter().chain(&saved_masters).chain(&cast_ws).collect();
        crate::eval(&refs)?;
        self.apply_updated_params(rest, saved_masters, cast_ws, model)
    }

    /// Atomically install already-evaluated updated LoRA params, f32 master weights, and cast
    /// model weights into `self` and `model`. Validates everything before mutating either.
    pub(crate) fn apply_updated_params(&mut self, lora_params: Vec<Array>, saved_masters: Vec<Array>, model_ws: Vec<Array>, model: &mut LlamaModel) -> Result<()> {
        self.check_lora_layers(model)?;
        if saved_masters.len() != self.saved.len() || model_ws.len() != self.saved.len() {
            return Err(Error::InvalidArgument("saved module parameter count mismatch".into()));
        }
        for ((s, m), w) in self.saved.iter().zip(&saved_masters).zip(&model_ws) {
            let cur = s.kind.model_weight(model)?;
            if cur.shape() != s.master.shape() || cur.dtype() != s.target_dtype || cur.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} does not fit model", s.kind.path())));
            }
            if m.shape() != s.master.shape() || m.dtype() != Dtype::F32 || m.device() != s.master.device() {
                return Err(Error::InvalidArgument(format!("saved module {} master does not match", s.kind.path())));
            }
            if w.shape() != cur.shape() || w.dtype() != s.target_dtype || w.device() != model.device {
                return Err(Error::InvalidArgument(format!("saved module {} weight does not match model", s.kind.path())));
            }
        }
        self.set_lora_slice(lora_params)?;
        for ((s, m), w) in self.saved.iter_mut().zip(saved_masters).zip(model_ws) {
            let handle = w.clone();
            s.kind.set_model_weight(model, w)?;
            s.master = m;
            s.installed = Some(handle);
        }
        Ok(())
    }

    fn set_lora_slice(&mut self, params: Vec<Array>) -> Result<()> {
        let mut old = Vec::with_capacity(self.lora_param_count());
        for l in self.layers.iter().flatten().flatten() {
            if let Some(ia3_st) = &l.ia3 {
                old.push(ia3_st.l.clone());
            } else {
                old.push(l.a.clone());
                old.push(l.b.clone());
                if let Some(d) = &l.dora {
                    old.push(d.m.clone());
                }
            }
        }
        if params.len() != old.len() || params.iter().zip(&old).any(|(p, o)| p.shape() != o.shape() || p.dtype() != Dtype::F32 || p.device() != o.device()) {
            return Err(Error::InvalidArgument("LoRA parameters do not match the adapter".into()));
        }
        enum StagedUpdate {
            Ia3(Array),
            Lora { a: Array, b: Array, dora: Option<(Array, Array)> },
        }
        let mut it = params.into_iter();
        let mut staged: Vec<StagedUpdate> = Vec::new();
        for l in self.layers.iter().flatten().flatten() {
            if l.ia3.is_some() {
                let lv = it.next().ok_or_else(|| Error::Internal("missing IA3 parameter".into()))?;
                staged.push(StagedUpdate::Ia3(lv));
            } else {
                let a = it.next().ok_or_else(|| Error::Internal("missing LoRA A parameter".into()))?;
                let b = it.next().ok_or_else(|| Error::Internal("missing LoRA B parameter".into()))?;
                let dora_up = match &l.dora {
                    Some(d) => {
                        let m = it.next().ok_or_else(|| Error::Internal("missing DoRA magnitude parameter".into()))?;
                        let norm = dora::compute_dora_norm(&d.base, &a, &b, l.scale)?;
                        Some((m, norm))
                    }
                    None => None,
                };
                staged.push(StagedUpdate::Lora { a, b, dora: dora_up });
            }
        }
        for (l, upd) in self.layers.iter_mut().flatten().flatten().zip(staged) {
            match upd {
                StagedUpdate::Ia3(lv) => {
                    if let Some(ia3_st) = &mut l.ia3 {
                        ia3_st.l = lv;
                    }
                }
                StagedUpdate::Lora { a, b, dora: dora_up } => {
                    l.a = a;
                    l.b = b;
                    if let (Some(d), Some((m, norm))) = (&mut l.dora, dora_up) {
                        d.m = m;
                        d.norm = norm;
                    }
                }
            }
        }
        Ok(())
    }
}
