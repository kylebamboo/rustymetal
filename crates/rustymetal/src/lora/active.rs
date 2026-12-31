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
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

/// GLM-5 MTP block linear projections supported by non-mutating low-rank overlays.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MtpModule {
    /// MTP DSA attention output projection (`self_attn.o_proj`).
    O = 0,
    /// MTP sparse-MoE shared-expert down projection (`mlp.shared_experts.down_proj`).
    SharedDown = 1,
}

impl MtpModule {
    pub const COUNT: usize = 2;
    pub const ALL: [MtpModule; Self::COUNT] = [MtpModule::O, MtpModule::SharedDown];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn path_suffix(self) -> &'static str {
        match self {
            MtpModule::O => "self_attn.o_proj",
            MtpModule::SharedDown => "mlp.shared_experts.down_proj",
        }
    }
}

/// Non-mutating additive low-rank overlays for GLM-5 MTP blocks (`blocks[m]`: `[O, SharedDown]`),
/// managed alongside [`LoraAdapter`] in thread-local overrides so MTP overlays never leak into
/// PEFT `save`/`load`/`train`/`merge`/`dora` and `lora/{io,gguf,ia3}.rs` remain untouched.
#[derive(Clone)]
pub struct MtpLoraOverlay {
    blocks: Vec<[Option<LoraLayer>; MtpModule::COUNT]>,
}

impl MtpLoraOverlay {
    pub fn new(blocks: Vec<[Option<LoraLayer>; MtpModule::COUNT]>) -> Self {
        Self { blocks }
    }

    pub fn get(&self, mtp_idx: usize, module: MtpModule) -> Option<&LoraLayer> {
        self.blocks.get(mtp_idx).and_then(|slots| slots[module.index()].as_ref())
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.iter().flatten().all(Option::is_none)
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Validate every installed MTP overlay slot against `model`'s live GLM-5 MTP blocks.
    pub fn check_model(&self, model: &LlamaModel) -> Result<()> {
        let Some((trunk_layers, mtp_blocks)) = crate::nn::adapt::glm5_layer_counts(model) else {
            return Err(Error::Unsupported(
                "wsp lowrank-edit: non-mutating low-rank edit mount is only supported on GLM-5 models".into(),
            ));
        };
        if self.blocks.len() != mtp_blocks {
            return Err(Error::InvalidArgument(format!(
                "MTP overlay has {} blocks, model has {mtp_blocks}",
                self.blocks.len()
            )));
        }
        for (m, slots) in self.blocks.iter().enumerate() {
            let layer_num = trunk_layers + m;
            for module in MtpModule::ALL {
                let Some(l) = &slots[module.index()] else {
                    continue;
                };
                if l.ia3.is_some() || l.dora.is_some() || l.null_basis.is_some() {
                    return Err(Error::Unsupported(format!(
                        "model.layers.{layer_num}.{}: only plain additive low-rank overlays are supported on GLM-5 MTP blocks",
                        module.path_suffix()
                    )));
                }
                let Some((fin, fout)) = crate::nn::adapt::glm5_mtp_dims(model, m, module) else {
                    return Err(Error::InvalidArgument(format!(
                        "model.layers.{layer_num}.{}: GLM-5 MTP block {m} does not carry this projection",
                        module.path_suffix()
                    )));
                };
                let r = l.rank();
                let want_a = [r, fin];
                let want_b = [fout, r];
                if l.a.shape() != want_a
                    || l.b.shape() != want_b
                    || l.a.device() != model.device
                    || l.b.device() != model.device
                {
                    return Err(Error::InvalidArgument(format!(
                        "model.layers.{layer_num}.{}: MTP overlay A {:?}, B {:?} do not fit A {want_a:?}, B {want_b:?} on {:?}",
                        module.path_suffix(),
                        l.a.shape(),
                        l.b.shape(),
                        model.device
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Paired trunk [`LoraAdapter`] and optional GLM-5 [`MtpLoraOverlay`] installed atomically via
/// [`override_lowrank_overlay`].
#[derive(Clone)]
pub struct LowRankOverlay {
    pub adapter: Arc<LoraAdapter>,
    pub mtp: Option<Arc<MtpLoraOverlay>>,
}

thread_local! {
    /// The adapter override of the current thread (`None`: use `model.adapter`).
    static OVERRIDE: RefCell<Option<Arc<LoraAdapter>>> = const { RefCell::new(None) };
    /// The optional GLM-5 MTP overlay paired with [`OVERRIDE`] on the current thread.
    static OVERRIDE_MTP: RefCell<Option<Arc<MtpLoraOverlay>>> = const { RefCell::new(None) };
}

/// Restores the previous thread-local adapter and MTP overlay overrides on drop (panic-safe).
/// Thread-bound (`!Send` / `!Sync`) so a guard cannot be dropped on another thread.
pub struct AdapterOverrideGuard {
    prev: Option<Arc<LoraAdapter>>,
    prev_mtp: Option<Arc<MtpLoraOverlay>>,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for AdapterOverrideGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        let prev_mtp = self.prev_mtp.take();
        OVERRIDE.with(|o| *o.borrow_mut() = prev);
        OVERRIDE_MTP.with(|o| *o.borrow_mut() = prev_mtp);
    }
}

/// Make `adapter` the adapter of every forward on this thread until the guard drops (`None`
/// keeps whatever is active: an outer override or `model.adapter`). The adapter must have no
/// `modules_to_save` (it is never installed into the model).
pub fn override_adapter(adapter: Option<Arc<LoraAdapter>>) -> AdapterOverrideGuard {
    let Some(ad) = adapter else {
        let prev = OVERRIDE.with(|o| o.borrow().clone());
        let prev_mtp = OVERRIDE_MTP.with(|o| o.borrow().clone());
        return AdapterOverrideGuard { prev, prev_mtp, _not_send: PhantomData };
    };
    let prev = OVERRIDE.with(|o| o.borrow_mut().replace(ad));
    let prev_mtp = OVERRIDE_MTP.with(|o| o.borrow_mut().take());
    AdapterOverrideGuard { prev, prev_mtp, _not_send: PhantomData }
}

/// Atomically install a paired trunk + optional GLM-5 MTP [`LowRankOverlay`] on this thread until
/// the returned guard drops (`None` keeps whatever override is currently active).
pub fn override_lowrank_overlay(overlay: Option<&LowRankOverlay>) -> AdapterOverrideGuard {
    let Some(ov) = overlay else {
        let prev = OVERRIDE.with(|o| o.borrow().clone());
        let prev_mtp = OVERRIDE_MTP.with(|o| o.borrow().clone());
        return AdapterOverrideGuard { prev, prev_mtp, _not_send: PhantomData };
    };
    let prev = OVERRIDE.with(|o| o.borrow_mut().replace(Arc::clone(&ov.adapter)));
    let prev_mtp = OVERRIDE_MTP.with(|o| std::mem::replace(&mut *o.borrow_mut(), ov.mtp.clone()));
    AdapterOverrideGuard { prev, prev_mtp, _not_send: PhantomData }
}

/// Clear this thread's adapter override (and any paired MTP overlay) until the guard drops, so
/// every forward runs with its own `model.adapter` (unlike `override_adapter(None)`, which keeps
/// an outer override). Used for forwards of a second model, such as a draft model, inside a slot's
/// adapter scope.
pub fn clear_adapter_override() -> AdapterOverrideGuard {
    let prev = OVERRIDE.with(|o| o.borrow_mut().take());
    let prev_mtp = OVERRIDE_MTP.with(|o| o.borrow_mut().take());
    AdapterOverrideGuard { prev, prev_mtp, _not_send: PhantomData }
}

thread_local! {
    static ACTIVE_BANK: RefCell<Option<ActiveLoraBank>> = const { RefCell::new(None) };
}

#[derive(Clone)]
struct ActiveLoraBank {
    model: *const LlamaModel,
    step: Rc<super::LoraBankStep>,
}

/// Restores the nested bank scope on the thread that built the decode graph.
#[doc(hidden)]
pub struct LoraBankGuard<'model> {
    previous: Option<ActiveLoraBank>,
    _model: PhantomData<&'model LlamaModel>,
}

impl Drop for LoraBankGuard<'_> {
    fn drop(&mut self) {
        ACTIVE_BANK.with(|active| active.replace(self.previous.take()));
    }
}

#[doc(hidden)]
pub fn override_lora_bank(model: &LlamaModel, step: super::LoraBankStep) -> LoraBankGuard<'_> {
    let current = ActiveLoraBank { model, step: Rc::new(step) };
    let previous = ACTIVE_BANK.with(|active| active.replace(Some(current)));
    LoraBankGuard { previous, _model: PhantomData }
}

pub(super) fn active_lora_bank(model: &LlamaModel) -> Option<Rc<super::LoraBankStep>> {
    ACTIVE_BANK.with(|active| {
        let active = active.borrow();
        let bank = active.as_ref().filter(|bank| std::ptr::eq(bank.model, model))?;
        Some(Rc::clone(&bank.step))
    })
}

/// The adapter a forward runs with: the thread's override (plus optional MTP overlay),
/// `model.adapter`, or none.
pub enum ActiveAdapter<'a> {
    None,
    Model(&'a LoraAdapter),
    Shared(Arc<LoraAdapter>, Option<Arc<MtpLoraOverlay>>),
}

impl ActiveAdapter<'_> {
    /// The effective adapter, if any.
    pub fn adapter(&self) -> Option<&LoraAdapter> {
        match self {
            ActiveAdapter::None => None,
            ActiveAdapter::Model(a) => Some(a),
            ActiveAdapter::Shared(a, _) => Some(a),
        }
    }

    /// The effective GLM-5 MTP overlay, if any.
    pub fn mtp_overlay(&self) -> Option<&MtpLoraOverlay> {
        match self {
            ActiveAdapter::Shared(_, Some(m)) => Some(m),
            _ => None,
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

    /// The adapter of GLM-5 MTP projection `module` in MTP block `mtp_idx`, if any.
    pub fn get_mtp(&self, mtp_idx: usize, module: MtpModule) -> Option<&LoraLayer> {
        self.mtp_overlay().and_then(|m| m.get(mtp_idx, module))
    }

    pub fn is_some(&self) -> bool {
        !matches!(self, ActiveAdapter::None)
    }

    pub fn is_none(&self) -> bool {
        matches!(self, ActiveAdapter::None)
    }
}

impl LlamaModel {
    /// The adapter of a forward on this thread: an [`override_adapter`] /
    /// [`override_lowrank_overlay`] override, else `self.adapter`.
    pub fn active_adapter(&self) -> ActiveAdapter<'_> {
        if let Some(a) = OVERRIDE.with(|o| o.borrow().clone()) {
            let mtp = OVERRIDE_MTP.with(|o| o.borrow().clone());
            return ActiveAdapter::Shared(a, mtp);
        }
        self.adapter.as_ref().map_or(ActiveAdapter::None, ActiveAdapter::Model)
    }

    /// Refuse the active adapter (and any paired MTP overlay) when this architecture does not apply
    /// adapters, or when it does not fit this model (every forward entry point, single-slot and
    /// batched, calls this).
    pub(crate) fn check_active_adapter(&self) -> Result<()> {
        let active = self.active_adapter();
        if let Some(ad) = active.adapter() {
            if let Some(arch) = self.adapter_unsupported_arch() {
                return Err(Error::Unsupported(format!("LoRA adapters are not yet supported on {arch} models")));
            }
            ad.check_model(self)?;
        }
        if let Some(mtp) = active.mtp_overlay() {
            mtp.check_model(self)?;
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
        let _arch = (&self.nemotron_h, &self.nemochonk, &self.nanbeige, &self.qwen4, &self.llama4, &self.inkling2, &self.muse, &self.gemma4, &self.deepseek2, &self.deepseek41, &self.gpt_oss, &self.glm5);
        match self.arch_id() {
            ArchId::NemotronH | ArchId::Lfm2 => Err(Error::Unsupported(format!("LoRA / IA3 adapters, merging and full fine-tuning are not yet supported on {} models", self.nh_label()))),
            ArchId::DeepSeek41 => Err(Error::Unsupported("LoRA / IA3 adapters, merging and full fine-tuning are not yet supported on DeepSeek-V4.1 models".into())),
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
            ArchId::NemotronH | ArchId::Lfm2 => Some(self.nh_label()),
            ArchId::DeepSeek41 => Some("DeepSeek-V4.1"),
            ArchId::NemoChonk => Some("NemoChonk"),
            ArchId::Standard | ArchId::Qwen35Hybrid | ArchId::MiniCpm5 | ArchId::Qwen4 | ArchId::Llama4
            | ArchId::Inkling2 | ArchId::MuseGlimmer | ArchId::Gemma4 | ArchId::GptOss | ArchId::Nanbeige
            | ArchId::Glm5 => None,
        }
    }
}

impl LoraAdapter {
    /// Whether this adapter is plain additive LoRA (no DoRA, no IA³, no `modules_to_save`), the
    /// only kind that can be mixed with other adapters or scaled per request.
    pub fn is_additive(&self) -> bool {
        self.saved.is_empty()
            && self.layers.iter().flatten().flatten().all(|l| {
                l.dora.is_none() && l.ia3.is_none() && l.null_basis.is_none()
            })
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

impl LlamaModel {
    /// Suppress a per-request adapter override for computations using the model's base
    /// embedding and output head. The target's installed saved weights remain attached.
    pub(crate) fn without_adapter_override<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        let _scope = clear_adapter_override();
        run()
    }

    /// Provenance digest of the active adapter or its saved vocabulary projection.
pub(crate) fn sidecar_adapter_digest(&self, saved_only: bool) -> Result<Option<String>> {
    let active = self.active_adapter();
    let Some(ad) = active.adapter() else { return Ok(None) };
    let params = ad.params();
    let kinds = ad.saved_kinds();
    let mut hash = crate::sha256::Sha256::new();
    if saved_only {
        if !kinds.contains(&super::SavedKind::LmHead) {
            return Ok(None);
        }
        for (kind, param) in kinds.iter().zip(&params[ad.lora_param_count()..]) {
            if *kind == super::SavedKind::LmHead {
                hash.update_len_prefixed(kind.path().as_bytes());
                hash_param(&mut hash, param)?;
            }
        }
    } else {
        hash.update_len_prefixed(format!("{:?}", ad.config).as_bytes());
        for param in &params {
            hash_param(&mut hash, param)?;
        }
        if let Some(basis) = ad.nb_basis_sha256() {
            hash.update_len_prefixed(b"nb_lora_basis_sha256");
            hash.update_len_prefixed(basis.as_bytes());
        }
    }
    Ok(Some(hash.finalize_hex()))
}
}

fn hash_param(hash: &mut crate::sha256::Sha256, param: &Array) -> Result<()> {
    hash.update_u64_le(param.ndim() as u64);
    for &axis in param.shape() {
        hash.update_u64_le(axis as u64);
    }
    // Keep host staging bounded even for a saved vocabulary projection.
    if let Some(&rows) = param.shape().first() {
        for lo in (0..rows).step_by(128) {
            for x in param.try_slice(0, lo, (lo + 128).min(rows))?.to_vec()? {
                hash.update_u32_le(x.to_bits());
            }
        }
    } else {
        hash.update_u32_le(param.to_vec()?[0].to_bits());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tls_snapshot() -> (Option<Arc<LoraAdapter>>, Option<Arc<MtpLoraOverlay>>) {
        (
            OVERRIDE.with(|o| o.borrow().clone()),
            OVERRIDE_MTP.with(|o| o.borrow().clone()),
        )
    }

    #[test]
    fn nested_lora_bank_guards_restore_model_scope_on_unwind() -> Result<()> {
        use crate::eval::step_control::StepControlBlock;
        use crate::lora::{LoraBankStep, LoraMoeBank};
        use crate::{Device, Dtype};

        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let gguf = crate::gguf::Gguf::open(&fixture, Device::Cpu)?;
        let model = gguf.load_model()?;
        let other = gguf.load_model()?;
        let bank = Arc::new(LoraMoeBank::pack(&[], Dtype::F32, Device::Cpu)?);
        let block = StepControlBlock::new(1, 0)?;
        let outer = LoraBankStep::new(Arc::clone(&bank), block, Device::Cpu)?;
        let inner = LoraBankStep::new(bank, block, Device::Cpu)?;
        assert!(active_lora_bank(&model).is_none());
        {
            let _outer = override_lora_bank(&model, outer);
            let original = active_lora_bank(&model)
                .ok_or_else(|| Error::Internal("outer LoRA bank scope missing".into()))?;
            assert!(active_lora_bank(&other).is_none());
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _inner = override_lora_bank(&other, inner);
                assert!(active_lora_bank(&model).is_none());
                assert!(active_lora_bank(&other).is_some());
                panic!("simulated forward panic");
            }));
            assert!(result.is_err());
            assert!(active_lora_bank(&model).is_some_and(|step| Rc::ptr_eq(&original, &step)));
            assert!(active_lora_bank(&other).is_none());
        }
        assert!(active_lora_bank(&model).is_none());
        Ok(())
    }

    #[test]
    fn nested_override_guards_restore_trunk_and_mtp_on_unwind() -> Result<()> {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)?.load_model()?;
        let empty_slots = || (0..model.config.num_layers).map(|_| Default::default()).collect();
        let a1 = Arc::new(LoraAdapter::from_lowrank_layers(&model, empty_slots()));
        let a2 = Arc::new(LoraAdapter::from_lowrank_layers(&model, empty_slots()));
        let m1 = Arc::new(MtpLoraOverlay::new(vec![Default::default()]));
        let ov1 = LowRankOverlay { adapter: Arc::clone(&a1), mtp: Some(Arc::clone(&m1)) };

        assert!(tls_snapshot().0.is_none() && tls_snapshot().1.is_none());
        {
            let _g_outer = override_lowrank_overlay(Some(&ov1));
            let (cur_a, cur_m) = tls_snapshot();
            assert!(cur_a.as_ref().is_some_and(|a| Arc::ptr_eq(a, &a1)));
            assert!(cur_m.as_ref().is_some_and(|m| Arc::ptr_eq(m, &m1)));

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g_clear = clear_adapter_override();
                assert!(tls_snapshot().0.is_none() && tls_snapshot().1.is_none());
                let _g_inner = override_adapter(Some(Arc::clone(&a2)));
                let (ia, im) = tls_snapshot();
                assert!(ia.as_ref().is_some_and(|a| Arc::ptr_eq(a, &a2)));
                assert!(im.is_none(), "override_adapter must clear OVERRIDE_MTP");
                panic!("simulated forward panic");
            }));
            assert!(res.is_err());

            let (restored_a, restored_m) = tls_snapshot();
            assert!(restored_a.as_ref().is_some_and(|a| Arc::ptr_eq(a, &a1)));
            assert!(restored_m.as_ref().is_some_and(|m| Arc::ptr_eq(m, &m1)));
        }
        assert!(tls_snapshot().0.is_none() && tls_snapshot().1.is_none());
        Ok(())
    }
}
