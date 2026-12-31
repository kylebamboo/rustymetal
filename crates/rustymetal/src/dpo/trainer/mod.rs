//! `DpoTrainer`: deterministic AdamW (with optional LoRA+) over LoRA / QLoRA / DoRA / QDoRA / IA³
//! adapters for Exact preference optimization (`docs/FP_CONTRACT_DPO.md`).

mod accumulation;
mod ema;
mod prefixflow;
mod probe;
mod sequential;
mod update;
mod vfdpo_step;
#[cfg(test)]
mod tests;

pub use prefixflow::{DpoPrefixFlowEvent, DpoPrefixFlowMode};
pub use probe::{DpoProbeStepMetrics, build_synthetic_dpo_batch};

use super::loss::{check_batch_objective, preference_loss_terms, ref_pair_nll_sums};
use super::objective::TOKEN_REF_ERROR;
use super::{DpoConfig, DpoStepStats, PreferenceBatch, PreferenceLossKind, PreferencePair, VfdpoRolloutSpec};
use crate::grad::value_and_grad;
use crate::lora::{
    DeltaNormClamp, EmaState, Trainable, UpdateFaultForTest, leaf_ids, trainable, widen_saved_grads,
};
use crate::lora::checkpoint::{ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceReferenceKind};
use crate::nn::LlamaModel;
use crate::lora::riemannion_elig::{create_trainer_optimizer, riemannion_refusal};
use crate::optim::{AdamW, OptimizerKind, Riemannion, RiemannionConfig, TrainerOptimizer};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use prefixflow::PrefixFlowProbe;
use std::cell::RefCell;

struct EvalHooks<'a, 'p> {
    boundary: &'a mut dyn FnMut() -> Result<()>,
    prefixflow: Option<&'a mut PrefixFlowProbe<'p>>,
    pair_indices: Option<&'a [usize]>,
}

/// Per-micro-batch host-evaluated preference reward summary delivered by
/// [`DpoTrainer::step_accum_with_observer`] and [`DpoTrainer::step_accum_indexed_with_observer`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpoMicroBatchMetrics {
    pub chosen_logp_delta: f32,
    pub rejected_logp_delta: f32,
    pub margin: f32,
}

/// Boundaries of the evaluated preference micro-batches and optimizer update in an accumulated step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum DpoAccumulationEvent {
    MicroBatchStart(usize),
    MicroBatchEnd(usize, DpoMicroBatchMetrics),
    OptimizerStart,
    OptimizerEnd,
}

struct RewardStats {
    rw_mean: f32,
    rl_mean: f32,
    reward_acc: f32,
    pairs: usize,
}

#[derive(Clone)]
struct DpoAccum {
    grads: Vec<Array>,
    loss_sum: Array,
    rw_sum: f64,
    rl_sum: f64,
    wins: usize,
    pairs: usize,
    micro_batches: usize,
    params: crate::array::NodeIds,
    prompts: Vec<Vec<u32>>,
}

/// Whether `DpoTrainer` must take the sequential chosen-then-rejected backward path so
/// activation-checkpointed and looped shared-leaf models share one leaf reduction tree (`0-ULP`).
pub fn requires_sequential_backward(model: &LlamaModel) -> bool {
    requires_sequential_backward_for_active(model, model.checkpoint_schedule_active())
}

/// Pure predicate matching [`requires_sequential_backward`] for a candidate active-schedule flag
/// (passed as facts into Phase B memory accounting without introducing an M5 -> M6 module edge).
pub fn requires_sequential_backward_for_active(model: &LlamaModel, schedule_active: bool) -> bool {
    schedule_active
        || model.nanbeige.is_some_and(|nb| nb.loops > 1)
        || model
            .inkling2
            .as_ref()
            .is_some_and(|ik| ik.config.loop_cfg.as_ref().is_some_and(|lc| lc.num_passes > 1))
}

/// Sequence widths and reference mode for a synthetic DPO training probe.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct DpoProbeShape {
    pub chosen_width: usize,
    pub rejected_width: usize,
    pub needs_online_ref: bool,
}

impl DpoProbeShape {
    #[doc(hidden)]
    pub fn memory_mode(self, model: &LlamaModel, width: usize, mask: &[bool]) -> crate::lora::DpoMemoryMode {
        use crate::lora::DpoMemoryMode;
        let chosen_seq_len = self.chosen_width.min(width).max(1);
        let rejected_seq_len = self.rejected_width.min(width).max(1);
        if requires_sequential_backward_for_active(model, mask.iter().any(|&active| active)) {
            DpoMemoryMode::Sequential {
                chosen_seq_len,
                rejected_seq_len,
                retained_grad_bytes: 0,
                needs_online_ref: self.needs_online_ref,
            }
        } else {
            DpoMemoryMode::Joint { chosen_seq_len, rejected_seq_len }
        }
    }
}

/// AdamW preference trainer supporting single-pair (`step_pair`), batched (`step_batch`), and
/// gradient-accumulated (`accumulate` + `apply`, or `step_accum`) updates across DPO, SimPO, and ORPO.
pub struct DpoTrainer {
    opt: TrainerOptimizer,
    pub config: DpoConfig,
    loraplus_lr_ratio: f32,
    delta_norm_clamp: Option<DeltaNormClamp>,
    accum: Option<DpoAccum>,
    dropout_step: u32,
    ref_cache: Option<(Array, Array)>,
    ema: Option<EmaState>,
    fault_for_test: Option<UpdateFaultForTest>,
    pub(in crate::dpo) vfdpo_spec: Option<VfdpoRolloutSpec>,
    pub(in crate::dpo) restored_ref_route: Option<PreferenceReferenceKind>,
}

pub(super) fn check_nb_adapter(model: &LlamaModel) -> Result<()> {
    if model.adapter.as_ref().is_some_and(|a| a.nb_basis_sha256().is_some()) {
        return Err(Error::Unsupported("DPO training does not support NB-LoRA adapters; use folded PEFT".into()));
    }
    Ok(())
}

fn trainable(model: &LlamaModel) -> Result<crate::lora::Trainable> {
    check_nb_adapter(model)?;
    crate::lora::trainable(model)
}

impl DpoTrainer {
    /// Create a preference trainer for `model`'s installed adapter (`model.adapter`).
    pub fn new(model: &LlamaModel, config: DpoConfig, lr: f32, weight_decay: f32) -> Result<Self> {
        Self::new_with_optimizer(model, config, lr, weight_decay, None)
    }

    pub fn new_riemannion(model: &LlamaModel, config: DpoConfig, lr: f32, riemannion: RiemannionConfig) -> Result<Self> {
        Self::new_with_optimizer(model, config, lr, riemannion.weight_decay, Some(riemannion))
    }

    fn new_with_optimizer(
        model: &LlamaModel, config: DpoConfig, lr: f32, weight_decay: f32, riemannion: Option<RiemannionConfig>,
    ) -> Result<Self> {
        config.validate()?;
        if model.adapter.as_ref().is_some_and(|ad| ad.config.routed_experts.is_some()) {
            return Err(Error::Unsupported("DPO training does not support routed-experts adapters".into()));
        }
        let t = trainable(model)?;
        let opt = create_trainer_optimizer(model, &t.masters, lr, weight_decay, riemannion)?;
        Ok(DpoTrainer { opt, config, loraplus_lr_ratio: 1.0, delta_norm_clamp: None, accum: None, dropout_step: 0, ref_cache: None, ema: None, fault_for_test: None, vfdpo_spec: None, restored_ref_route: None })
    }

    /// Attach precomputed reference NLL sums `(ref_w, ref_l)` (`F32 [N]` each) for the reference-based objectives.
    /// Once attached, stepping MUST use [`Self::step_batch_indexed`], [`Self::accumulate_indexed`],
    /// or [`Self::step_accum_indexed`]; legacy unindexed methods fail closed with `InvalidArgument`.
    pub fn with_ref_cache(mut self, ref_w: Array, ref_l: Array) -> Result<Self> {
        self.no_pending()?;
        if self.restored_ref_route == Some(PreferenceReferenceKind::BaseLive) {
            return Err(Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()));
        }
        if self.config.kind == PreferenceLossKind::TokenWeighted {
            return Err(Error::InvalidArgument(TOKEN_REF_ERROR.into()));
        }
        if !self.config.kind.uses_reference_nlls() {
            return Err(Error::InvalidArgument("ref_cache is only valid with a reference-based preference objective".into()));
        }
        if ref_w.dtype() != Dtype::F32 || ref_l.dtype() != Dtype::F32 {
            return Err(Error::InvalidArgument(format!(
                "ref_cache tensors must be F32, got ({:?}, {:?})",
                ref_w.dtype(),
                ref_l.dtype()
            )));
        }
        if ref_w.ndim() != 1 || ref_l.ndim() != 1 {
            return Err(Error::InvalidArgument(format!(
                "ref_cache tensors must be 1-D [N], got ({:?}, {:?})",
                ref_w.shape(),
                ref_l.shape()
            )));
        }
        if ref_w.shape() != ref_l.shape() || ref_w.shape()[0] == 0 {
            return Err(Error::InvalidArgument(format!(
                "ref_cache tensors must have equal non-zero length, got ({:?}, {:?})",
                ref_w.shape(),
                ref_l.shape()
            )));
        }
        if ref_w.device() != ref_l.device() {
            return Err(Error::InvalidArgument(format!(
                "ref_cache tensors must be on the same device, got ({:?}, {:?})",
                ref_w.device(),
                ref_l.device()
            )));
        }
        if let Some(st) = self.optimizer().state().first()
            && ref_w.device() != st.device()
        {
            return Err(Error::InvalidArgument(format!(
                "ref_cache device {:?} does not match trainer device {:?}",
                ref_w.device(),
                st.device()
            )));
        }
        crate::eval(&[&ref_w, &ref_l])?;
        for (name, arr) in [("ref_nll_w", &ref_w), ("ref_nll_l", &ref_l)] {
            let vals = arr.to_vec()?;
            if let Some((i, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(Error::InvalidArgument(format!(
                    "ref_cache tensor {name:?} contains non-finite value {v} at index {i}"
                )));
            }
        }
        self.ref_cache = Some((ref_w, ref_l));
        Ok(self)
    }

    pub(super) fn has_ref_cache(&self) -> bool {
        self.ref_cache.is_some()
    }

    fn require_unindexed(&self) -> Result<()> {
        if self.ref_cache.is_some() {
            return Err(Error::InvalidArgument(
                "DpoTrainer has a ref_cache installed; use step_batch_indexed / accumulate_indexed / step_accum_indexed".into(),
            ));
        }
        Ok(())
    }

    pub fn optimizer(&self) -> &TrainerOptimizer { &self.opt }
    pub fn optimizer_mut(&mut self) -> &mut TrainerOptimizer { &mut self.opt }
    pub fn optimizer_kind(&self) -> OptimizerKind { self.opt.kind() }
    pub fn adamw(&self) -> Option<&AdamW> { self.opt.adamw() }
    pub fn adamw_mut(&mut self) -> Option<&mut AdamW> { self.opt.adamw_mut() }
    pub fn riemannion(&self) -> Option<&Riemannion> { self.opt.riemannion() }
    pub fn riemannion_mut(&mut self) -> Option<&mut Riemannion> { self.opt.riemannion_mut() }

    pub fn lr(&self) -> f32 {
        self.opt.lr()
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.opt.set_lr(lr);
    }

    /// Configure an optional symmetric low-rank delta clamp.
    pub fn with_delta_norm_clamp(mut self, clamp: Option<DeltaNormClamp>) -> Self {
        self.set_delta_norm_clamp(clamp);
        self
    }

    /// Set the clamp used on subsequent optimizer updates.
    pub fn set_delta_norm_clamp(&mut self, clamp: Option<DeltaNormClamp>) {
        self.delta_norm_clamp = clamp;
    }

    /// Return the current clamp, or `None` for telemetry only.
    pub fn delta_norm_clamp(&self) -> Option<DeltaNormClamp> {
        self.delta_norm_clamp
    }

    pub fn loraplus_lr_ratio(&self) -> f32 {
        self.loraplus_lr_ratio
    }

    pub fn set_loraplus_lr_ratio(&mut self, model: &LlamaModel, ratio: f32) -> Result<()> {
        let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let Some(opt) = self.opt.adamw_mut() else {
            return if ratio.to_bits() == 1.0f32.to_bits() {
                Ok(())
            } else {
                Err(riemannion_refusal("--loraplus-lr-ratio must equal 1"))
            };
        };
        let mults = ad.param_lr_mults_for_model(model, ratio)?;
        if mults.iter().all(|&c| c == 1.0) {
            opt.clear_lr_mults();
        } else {
            opt.set_lr_mults(mults)?;
        }
        self.loraplus_lr_ratio = ratio;
        Ok(())
    }

    pub fn with_loraplus(mut self, model: &LlamaModel, ratio: f32) -> Result<Self> {
        self.set_loraplus_lr_ratio(model, ratio)?;
        Ok(self)
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!(
                "{} accumulated preference micro-batches are pending: apply or discard them first",
                a.micro_batches
            ))),
            None => Ok(()),
        }
    }

    pub fn dropout_step(&self) -> u32 { self.dropout_step }
    pub(super) fn ensure_no_pending(&self) -> Result<()> { self.no_pending() }
    pub(super) fn from_restored(
        opt: TrainerOptimizer, config: DpoConfig, loraplus_lr_ratio: f32, dropout_step: u32,
        ema: Option<EmaState>, restored_ref_route: Option<PreferenceReferenceKind>,
    ) -> Self {
        DpoTrainer {
            opt, config, loraplus_lr_ratio, delta_norm_clamp: None, accum: None, dropout_step,
            ref_cache: None, ema, fault_for_test: None, vfdpo_spec: None, restored_ref_route,
        }
    }

    pub fn discard(&mut self) {
        self.accum = None;
    }

    pub(in crate::dpo) fn gather_cached_refs(
        ref_w: &Array,
        ref_l: &Array,
        pair_indices: &[usize],
        batch_len: usize,
        device: crate::Device,
    ) -> Result<(Array, Array)> {
        if pair_indices.len() != batch_len {
            return Err(Error::InvalidArgument(format!(
                "pair_indices length {} does not match preference batch length {batch_len}",
                pair_indices.len()
            )));
        }
        if ref_w.device() != device || ref_l.device() != device {
            return Err(Error::InvalidArgument(format!(
                "ref_cache device ({:?}, {:?}) does not match model device {device:?}",
                ref_w.device(),
                ref_l.device()
            )));
        }
        let [n] = *ref_w.shape() else {
            return Err(Error::InvalidArgument("ref_cache tensors must be 1-D [N]".into()));
        };
        let mut idx_u32 = Vec::with_capacity(batch_len);
        for &idx in pair_indices {
            if idx >= n {
                return Err(Error::InvalidArgument(format!(
                    "pair index {idx} out of bounds for ref_cache of length {n}"
                )));
            }
            let u = u32::try_from(idx).map_err(|_| Error::InvalidArgument(format!("pair index {idx} overflows u32")))?;
            idx_u32.push(u);
        }
        let idx_arr = Array::from_indices(&idx_u32, &[batch_len], device)?;
        let rw = ref_w.try_reshape(&[n, 1])?.try_take_rows(&idx_arr)?.try_reshape(&[batch_len])?;
        let rl = ref_l.try_reshape(&[n, 1])?.try_take_rows(&idx_arr)?.try_reshape(&[batch_len])?;
        crate::eval(&[&rw, &rl])?;
        Ok((rw, rl))
    }

    fn eval_batch_grad(
        &self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        t: &Trainable,
        mb_idx: u32,
        pair_indices: Option<&[usize]>,
        prefixflow: Option<&mut PrefixFlowProbe<'_>>,
    ) -> Result<(Array, Vec<Array>, Array, Array)> {
        self.config.validate()?;
        check_batch_objective(batch, self.config.kind, self.ref_cache.is_some())?;
        if self.ref_cache.is_none() && self.config.kind.requires_ref_cache() {
            return Err(Error::InvalidArgument(super::ref_eligibility::VFDPO_CACHE_REQUIRED.into()));
        }
        if self.config.kind.requires_ref_cache() && self.vfdpo_spec.is_none() {
            return Err(Error::InvalidArgument(format!(
                "dpo-train: {}", crate::dpo::vfdpo::UNSUPPORTED
            )));
        }
        if self.ref_cache.is_none()
            && self.restored_ref_route.is_some_and(PreferenceReferenceKind::uses_cache)
        {
            return Err(Error::InvalidArgument(
                format!("restored {} reference route requires an installed ref_cache",
                    if self.config.kind == PreferenceLossKind::ApoDown { "APO-Down" } else { self.config.kind.as_str() }),
            ));
        }
        let refs = if let Some((ref_w, ref_l)) = &self.ref_cache {
            if !self.config.kind.uses_reference_nlls() {
                return Err(Error::InvalidArgument("ref_cache is only valid with a reference-based preference objective".into()));
            }
            let indices = pair_indices.ok_or_else(|| {
                Error::InvalidArgument(
                    "DpoTrainer has a ref_cache installed; use step_batch_indexed / accumulate_indexed / step_accum_indexed".into(),
                )
            })?;
            Some(Self::gather_cached_refs(ref_w, ref_l, indices, batch.len(), model.device)?)
        } else {
            if let Some(indices) = pair_indices
                && indices.len() != batch.len()
            {
                return Err(Error::InvalidArgument(format!(
                    "pair_indices length {} does not match preference batch length {}",
                    indices.len(),
                    batch.len()
                )));
            }
            if self.config.kind.uses_reference_nlls() {
                Some(ref_pair_nll_sums(model, batch)?)
            } else {
                None
            }
        };
        self.eval_batch_grad_with_refs(model, batch, t, mb_idx, refs, EvalHooks {
            boundary: &mut || Ok(()), prefixflow, pair_indices,
        })
    }

    fn eval_batch_grad_with_refs(
        &self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        t: &Trainable,
        mb_idx: u32,
        refs: Option<(Array, Array)>,
        hooks: EvalHooks<'_, '_>,
    ) -> Result<(Array, Vec<Array>, Array, Array)> {
        if model.checkpoint_mask().is_some_and(|m| m.iter().any(|&b| b))
            && model
                .adapter
                .as_ref()
                .is_some_and(crate::lora::LoraAdapter::has_trainable_lm_head)
        {
            return Err(Error::InvalidArgument(
                crate::nn::ERR_SELECTIVE_FROZEN_LM_HEAD.into(),
            ));
        }
        if self.config.kind == PreferenceLossKind::Vfdpo || requires_sequential_backward(model) {
            return self.eval_sequential(model, batch, t, mb_idx, refs, hooks);
        }
        let terms_slot = RefCell::new(None);
        let cfg = self.config;
        let step = self.dropout_step;
        let (loss_sum, grads) = value_and_grad(
            |_| {
                let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
                let terms = preference_loss_terms(model, batch, &cfg, ref_pair, Some((step, mb_idx)))?;
                let loss = terms.loss.clone();
                *terms_slot.borrow_mut() = Some(terms);
                Ok(loss)
            },
            &t.leaves,
        )?;
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let terms = terms_slot
            .into_inner()
            .ok_or_else(|| Error::Internal("preference_loss_terms did not record rewards".into()))?;
        terms.check_operands(batch, hooks.pair_indices)?;
        Ok((loss_sum, grads, terms.chosen, terms.rejected))
    }

    fn step_batch_inner(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
        prefixflow: Option<&mut PrefixFlowProbe<'_>>,
    ) -> Result<DpoStepStats> {
        self.step_batch_with_rollout(model, batch, pair_indices, prefixflow, &mut |_, _| false)
    }

    fn step_batch_with_rollout(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
        mut prefixflow: Option<&mut PrefixFlowProbe<'_>>,
        should_cancel: &mut dyn FnMut(u32, u32) -> bool,
    ) -> Result<DpoStepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let (loss_sum, grads, rw, rl) =
            self.eval_batch_grad(model, batch, &t, 0, pair_indices, prefixflow.as_deref_mut())?;
        #[cfg(test)]
        if let Some(probe) = prefixflow.as_deref_mut() {
            probe.grads = grads.iter().map(Array::to_bits).collect::<Result<_>>()?;
        }
        crate::eval(&[&rw, &rl])?;
        let (rw_v, rl_v) = (rw.to_vec()?, rl.to_vec()?);
        let b = batch.len();
        let inv = Array::scalar(reference::ops::div(1.0, b as f32), model.device)?;
        let loss = loss_sum.try_binary(&inv, BinaryOp::Mul)?;
        let scaled_grads: Vec<Array> = grads.iter().map(|g| g.try_binary(&inv, BinaryOp::Mul)).collect::<Result<_>>()?;
        let rw_mean = (rw_v.iter().map(|&x| f64::from(x)).sum::<f64>() / b as f64) as f32;
        let rl_mean = (rl_v.iter().map(|&x| f64::from(x)).sum::<f64>() / b as f64) as f32;
        let wins = rw_v.iter().zip(&rl_v).filter(|(w, l)| **w > **l).count();
        let rs = RewardStats { rw_mean, rl_mean, reward_acc: wins as f32 / b as f32, pairs: b };
        let prompts = self.rollout_prompts(batch, 0);
        let stats = self.update_with_rollout(model, &t, loss, scaled_grads, rs, &prompts, should_cancel)?;
        if let Some(probe) = prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::UpdateDone);
        }
        Ok(stats)
    }

    /// One optimizer update on a single [`PreferencePair`].
    pub fn step_pair(&mut self, model: &mut LlamaModel, pair: PreferencePair) -> Result<DpoStepStats> {
        self.require_unindexed()?;
        self.step_batch(model, &PreferenceBatch::single(pair)?)
    }

    /// One optimizer update on `batch`.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<DpoStepStats> {
        self.require_unindexed()?;
        self.step_batch_inner(model, batch, None, None)
    }

    /// One optimizer update on `batch`, indexing precomputed reference NLLs by `pair_indices`.
    pub fn step_batch_indexed(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: &[usize],
    ) -> Result<DpoStepStats> {
        self.step_batch_inner(model, batch, Some(pair_indices), None)
    }

}
