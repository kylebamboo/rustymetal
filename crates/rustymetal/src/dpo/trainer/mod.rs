//! `DpoTrainer`: deterministic AdamW (with optional LoRA+) over LoRA / QLoRA / DoRA / QDoRA / IA³
//! adapters for Exact preference optimization (`docs/FP_CONTRACT_DPO.md`).

mod ema;
mod prefixflow;
mod probe;
mod sequential;
#[cfg(test)]
mod tests;

pub use prefixflow::{DpoPrefixFlowEvent, DpoPrefixFlowMode};
pub use probe::{DpoProbeStepMetrics, build_synthetic_dpo_batch};

use super::loss::{check_batch_objective, preference_loss_terms, ref_pair_nll_sums};
use super::objective::TOKEN_REF_ERROR;
use super::{DpoConfig, DpoStepStats, PreferenceBatch, PreferenceLossKind, PreferencePair};
use crate::grad::value_and_grad;
use crate::lora::{
    DeltaNormClamp, DeltaNormSummary, EmaState, Trainable, UpdateFaultForTest, leaf_ids,
    scalar_value, widen_saved_grads,
};
use crate::lora::checkpoint::{ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceReferenceKind};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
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

/// AdamW preference trainer supporting single-pair (`step_pair`), batched (`step_batch`), and
/// gradient-accumulated (`accumulate` + `apply`, or `step_accum`) updates across DPO, SimPO, and ORPO.
pub struct DpoTrainer {
    pub opt: AdamW,
    pub config: DpoConfig,
    loraplus_lr_ratio: f32,
    delta_norm_clamp: Option<DeltaNormClamp>,
    accum: Option<DpoAccum>,
    dropout_step: u32,
    ref_cache: Option<(Array, Array)>,
    ema: Option<EmaState>,
    fault_for_test: Option<UpdateFaultForTest>,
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
        config.validate()?;
        if model.adapter.as_ref().is_some_and(|ad| ad.config.routed_experts.is_some()) {
            return Err(Error::Unsupported("DPO training does not support routed-experts adapters".into()));
        }
        let t = trainable(model)?;
        let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let mut opt = AdamW::new(&t.masters, lr, weight_decay)?.with_wd_mults(ad.param_wd_mults())?;
        let lr_mults = ad.param_lr_mults_for_model(model, 1.0)?;
        if lr_mults.iter().any(|&c| c != 1.0) {
            opt.set_lr_mults(lr_mults)?;
        }
        Ok(DpoTrainer { opt, config, loraplus_lr_ratio: 1.0, delta_norm_clamp: None, accum: None, dropout_step: 0, ref_cache: None, ema: None, fault_for_test: None, restored_ref_route: None })
    }

    /// Attach precomputed reference NLL sums `(ref_w, ref_l)` (`F32 [N]` each) for DPO or APO-Down.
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
            return Err(Error::InvalidArgument("ref_cache is only valid with PreferenceLossKind::Dpo or PreferenceLossKind::ApoDown".into()));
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
        if let Some(st) = self.opt.state().first()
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

    pub fn lr(&self) -> f32 {
        self.opt.lr
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.opt.lr = lr;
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
        let mults = ad.param_lr_mults_for_model(model, ratio)?;
        if mults.iter().all(|&c| c == 1.0) {
            self.opt.clear_lr_mults();
        } else {
            self.opt.set_lr_mults(mults)?;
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
        opt: AdamW, config: DpoConfig, loraplus_lr_ratio: f32, dropout_step: u32,
        ema: Option<EmaState>, restored_ref_route: Option<PreferenceReferenceKind>,
    ) -> Self {
        DpoTrainer {
            opt, config, loraplus_lr_ratio, delta_norm_clamp: None, accum: None, dropout_step,
            ref_cache: None, ema, fault_for_test: None, restored_ref_route,
        }
    }

    pub fn discard(&mut self) {
        self.accum = None;
    }

    fn update(
        &mut self,
        model: &mut LlamaModel,
        t: &Trainable,
        loss: &Array,
        grads: &[Array],
        rs: RewardStats,
    ) -> Result<DpoStepStats> {
        let next_step = self.dropout_step.checked_add(1).ok_or_else(|| Error::Unsupported("more than 2^32 optimizer steps".into()))?;
        let norm = crate::optim::grad_norm(grads)?;
        let mut opt = self.opt.clone();
        let mut new_masters = opt.step(&t.masters, grads)?;
        let new_saved_masters = new_masters.split_off(t.n_lora);
        let mut new_lora = new_masters;
        let delta = DeltaNormSummary::build(
            model.adapter.as_ref(), &mut new_lora, model.device, self.delta_norm_clamp,
        )?;
        let new_model_ws: Vec<Array> = new_saved_masters
            .iter()
            .zip(&t.saved_dtypes)
            .map(|(m, &dt)| if dt == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(dt)?.try_contiguous() })
            .collect::<Result<_>>()?;
        // Reverse (deepest-layer-first) root order: `eval::order::depth_first` pops `roots[0]`
        // first, so each layer's checkpoint replay is evaluated and freed before the next
        // (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
        let mut all: Vec<&Array> = new_lora
            .iter()
            .rev()
            .chain(new_saved_masters.iter().rev())
            .chain(new_model_ws.iter().rev())
            .collect();
        all.extend([loss, &norm]);
        all.extend(opt.state());
        all.extend(delta.roots());
        crate::eval(&all)?;
        let loss = scalar_value(loss)?;
        let grad_norm = scalar_value(&norm)?;
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Err(Error::Internal(format!(
                "dpo_train: non-finite loss or grad_norm (loss={}, grad_norm={})",
                loss, grad_norm
            )));
        }
        let (max_lora_frob, max_lora_rms_frob, clamped_lora_modules) = delta.resolve(&mut new_lora)?;
        let fault = self.fault_for_test.take();
        if fault == Some(UpdateFaultForTest::FailEmaCandidate) {
            return Err(Error::Internal("ema: injected candidate preparation failure".into()));
        }
        let prepared_ema = self
            .ema
            .as_ref()
            .map(|ema| ema.prepare_update(u64::from(next_step), &new_lora, &new_saved_masters))
            .transpose()?;
        if fault == Some(UpdateFaultForTest::FailBeforeLiveInstall) {
            return Err(Error::Internal("ema: injected live-install rejection".into()));
        }
        let stats = DpoStepStats {
            loss,
            grad_norm,
            chosen_reward: rs.rw_mean,
            rejected_reward: rs.rl_mean,
            margin: rs.rw_mean - rs.rl_mean,
            reward_acc: rs.reward_acc,
            pairs: rs.pairs,
            max_lora_frob,
            max_lora_rms_frob,
            clamped_lora_modules,
        };
        let mut ad = model.adapter.take().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
        let res = ad.apply_updated_params(new_lora, new_saved_masters, new_model_ws, model);
        model.adapter = Some(ad);
        res?;
        self.opt = opt;
        self.dropout_step = next_step;
        if let (Some(ema), Some(prepared)) = (&mut self.ema, prepared_ema) {
            ema.commit(prepared);
        }
        Ok(stats)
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
        if self.ref_cache.is_none()
            && self.restored_ref_route.is_some_and(PreferenceReferenceKind::uses_cache)
        {
            return Err(Error::InvalidArgument(
                "restored APO-Down reference route requires an installed ref_cache".into(),
            ));
        }
        let refs = if let Some((ref_w, ref_l)) = &self.ref_cache {
            if !self.config.kind.uses_reference_nlls() {
                return Err(Error::InvalidArgument("ref_cache is only valid with PreferenceLossKind::Dpo or PreferenceLossKind::ApoDown".into()));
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
        if requires_sequential_backward(model) {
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
        mut prefixflow: Option<&mut PrefixFlowProbe<'_>>,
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
        let stats = self.update(model, &t, &loss, &scaled_grads, rs)?;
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

    fn accumulate_inner(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
    ) -> Result<DpoMicroBatchMetrics> {
        let t = trainable(model)?;
        let ids = leaf_ids(&t);
        if let Some(a) = &self.accum
            && a.params != ids
        {
            return Err(Error::InvalidArgument(
                "adapter parameters changed during preference gradient accumulation".into(),
            ));
        }
        let new_pairs = self
            .accum
            .as_ref()
            .map_or(Some(batch.len()), |a| a.pairs.checked_add(batch.len()))
            .filter(|&p| p < (1 << 24))
            .ok_or_else(|| Error::Unsupported("more than 2^24 preference pairs".into()))?;
        let mb_idx = self.accum.as_ref().map_or(0, |a| a.micro_batches);
        let mb_u32 = u32::try_from(mb_idx).map_err(|_| Error::Unsupported("more than 2^32 micro-batches".into()))?;
        let (loss_sum, grads, rw, rl) = self.eval_batch_grad(model, batch, &t, mb_u32, pair_indices, None)?;
        let next = match &self.accum {
            None => DpoAccum {
                grads,
                loss_sum,
                rw_sum: 0.0,
                rl_sum: 0.0,
                wins: 0,
                pairs: new_pairs,
                micro_batches: 1,
                params: ids,
            },
            Some(a) => DpoAccum {
                grads: a.grads.iter().zip(&grads).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<_>>()?,
                loss_sum: a.loss_sum.try_binary(&loss_sum, BinaryOp::Add)?,
                rw_sum: a.rw_sum,
                rl_sum: a.rl_sum,
                wins: a.wins,
                pairs: new_pairs,
                micro_batches: a.micro_batches + 1,
                params: a.params.clone(),
            },
        };
        // Reverse (deepest-layer-first) root order so each layer's checkpoint replay is
        // evaluated and freed before the next (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
        let mut to_eval: Vec<&Array> = next.grads.iter().rev().collect();
        to_eval.extend([&next.loss_sum, &rw, &rl]);
        crate::eval(&to_eval)?;
        let (rw_v, rl_v) = (rw.to_vec()?, rl.to_vec()?);
        let rw_sum_mb: f64 = rw_v.iter().map(|&x| f64::from(x)).sum();
        let rl_sum_mb: f64 = rl_v.iter().map(|&x| f64::from(x)).sum();
        let mut next = next;
        next.rw_sum += rw_sum_mb;
        next.rl_sum += rl_sum_mb;
        next.wins += rw_v.iter().zip(&rl_v).filter(|(w, l)| **w > **l).count();
        self.accum = Some(next);
        let b_f64 = batch.len() as f64;
        let rw_mean = (rw_sum_mb / b_f64) as f32;
        let rl_mean = (rl_sum_mb / b_f64) as f32;
        Ok(DpoMicroBatchMetrics {
            chosen_logp_delta: rw_mean,
            rejected_logp_delta: rl_mean,
            margin: rw_mean - rl_mean,
        })
    }

    /// Accumulate one preference micro-batch (`docs/FP_CONTRACT_DPO.md` §3).
    pub fn accumulate(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<()> {
        self.require_unindexed()?;
        let _ = self.accumulate_inner(model, batch, None)?;
        Ok(())
    }

    /// Accumulate one preference micro-batch, indexing precomputed reference NLLs by `pair_indices`.
    pub fn accumulate_indexed(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: &[usize],
    ) -> Result<()> {
        let _ = self.accumulate_inner(model, batch, Some(pair_indices))?;
        Ok(())
    }

    /// The pending accumulation's final scaled gradients and loss (lazy graphs, in parameter order),
    /// matching [`crate::lora::LoraTrainer::accumulated`] and what [`DpoTrainer::apply`] steps with.
    pub fn accumulated(&self) -> Result<(Vec<Array>, Array, usize)> {
        let a = self
            .accum
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("no accumulated preference micro-batches".into()))?;
        let dev = a.loss_sum.device();
        let inv = Array::scalar(reference::ops::div(1.0, a.pairs as f32), dev)?;
        let grads: Vec<Array> = a
            .grads
            .iter()
            .map(|g| g.try_binary(&inv, BinaryOp::Mul))
            .collect::<Result<_>>()?;
        Ok((grads, a.loss_sum.try_binary(&inv, BinaryOp::Mul)?, a.pairs))
    }

    /// Apply accumulated preference micro-batches as one AdamW update.
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<DpoStepStats> {
        let Some(a) = self.accum.as_ref() else {
            return Err(Error::InvalidArgument("no accumulated preference micro-batches to apply".into()));
        };
        let t = trainable(model)?;
        if a.params != leaf_ids(&t) {
            return Err(Error::InvalidArgument(
                "adapter parameters changed since preference gradients were accumulated".into(),
            ));
        }
        let pairs = a.pairs;
        let inv = Array::scalar(reference::ops::div(1.0, pairs as f32), model.device)?;
        let loss = a.loss_sum.try_binary(&inv, BinaryOp::Mul)?;
        let grads: Vec<Array> = a.grads.iter().map(|g| g.try_binary(&inv, BinaryOp::Mul)).collect::<Result<_>>()?;
        let rw_mean = (a.rw_sum / pairs as f64) as f32;
        let rl_mean = (a.rl_sum / pairs as f64) as f32;
        let reward_acc = a.wins as f32 / pairs as f32;
        let rs = RewardStats { rw_mean, rl_mean, reward_acc, pairs };
        let stats = self.update(model, &t, &loss, &grads, rs)?;
        self.accum = None;
        Ok(stats)
    }

    /// Accumulate `batches` in order and apply one AdamW update (discarding partial state on error).
    pub fn step_accum(&mut self, model: &mut LlamaModel, batches: &[PreferenceBatch]) -> Result<DpoStepStats> {
        self.step_accum_with_observer(model, batches, |_| {})
    }

    /// Run [`Self::step_accum`] with a per-micro-batch observer (zero extra `eval` calls; End
    /// events fire strictly after successful evaluation; partial state is discarded on error).
    pub fn step_accum_with_observer(
        &mut self,
        model: &mut LlamaModel,
        batches: &[PreferenceBatch],
        mut observe: impl FnMut(DpoAccumulationEvent),
    ) -> Result<DpoStepStats> {
        self.require_unindexed()?;
        self.no_pending()?;
        if batches.is_empty() {
            return Err(Error::InvalidArgument("step_accum of no preference micro-batches".into()));
        }
        let res = (|| {
            for (idx, b) in batches.iter().enumerate() {
                observe(DpoAccumulationEvent::MicroBatchStart(idx));
                let metrics = self.accumulate_inner(model, b, None)?;
                observe(DpoAccumulationEvent::MicroBatchEnd(idx, metrics));
            }
            observe(DpoAccumulationEvent::OptimizerStart);
            let stats = self.apply(model)?;
            observe(DpoAccumulationEvent::OptimizerEnd);
            Ok(stats)
        })();
        if res.is_err() {
            self.accum = None;
        }
        res
    }

    /// Accumulate `(batch, pair_indices)` micro-batches in order and apply one AdamW update
    /// (discarding partial state on error).
    pub fn step_accum_indexed(
        &mut self,
        model: &mut LlamaModel,
        items: &[(PreferenceBatch, Vec<usize>)],
    ) -> Result<DpoStepStats> {
        self.step_accum_indexed_with_observer(model, items, |_| {})
    }

    /// Run [`Self::step_accum_indexed`] with a per-micro-batch observer (zero extra `eval` calls;
    /// End events fire strictly after successful evaluation; partial state is discarded on error).
    pub fn step_accum_indexed_with_observer(
        &mut self,
        model: &mut LlamaModel,
        items: &[(PreferenceBatch, Vec<usize>)],
        mut observe: impl FnMut(DpoAccumulationEvent),
    ) -> Result<DpoStepStats> {
        self.no_pending()?;
        if items.is_empty() {
            return Err(Error::InvalidArgument("step_accum_indexed of no preference micro-batches".into()));
        }
        let res = (|| {
            for (idx, (b, idxs)) in items.iter().enumerate() {
                observe(DpoAccumulationEvent::MicroBatchStart(idx));
                let metrics = self.accumulate_inner(model, b, Some(idxs))?;
                observe(DpoAccumulationEvent::MicroBatchEnd(idx, metrics));
            }
            observe(DpoAccumulationEvent::OptimizerStart);
            let stats = self.apply(model)?;
            observe(DpoAccumulationEvent::OptimizerEnd);
            Ok(stats)
        })();
        if res.is_err() {
            self.accum = None;
        }
        res
    }
}
