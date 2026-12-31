//! AdamW updates and gradient accumulation for adapter training.

use super::{DeltaNormClamp, DeltaNormSummary, EmaConfig, EmaState, UpdateFaultForTest};
pub(super) use super::batch::LOSS_CHUNK_ROWS;
use super::batch::{
    Batch, batch_loss, batch_loss_with_aux, batch_nll_sum, batch_nll_sum_with_aux, loss,
    sample_aux_exit_pass, validate_loop_aux_exit_weight,
};
use crate::array::NodeIds;
use crate::grad::value_and_grad;
use crate::nn::LlamaModel;
use crate::lora::riemannion_elig::{create_trainer_optimizer, riemannion_refusal, validate_riemannion_adapter};
use crate::optim::{AdamW, OptimizerKind, Riemannion, RiemannionConfig, TrainerOptimizer, RIEMANNION_NONFINITE};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::cell::RefCell;

/// What one training step measured (both evaluated with the update).
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepStats {
    /// The total optimized loss before the update (`L_P` when auxiliary exit is off, else `L_P + w * L_k`).
    pub loss: f32,
    /// The final-pass main CE loss `L_P` before the update (equal to `loss` when `w == 0.0`).
    pub loss_main: f32,
    /// The sampled early-pass auxiliary CE loss `L_k` (`Some` when `--loop-aux-exit-weight > 0`).
    pub loss_aux: Option<f32>,
    /// [`crate::optim::grad_norm`] of the adapter gradients the update used, in parameter order
    /// (with accumulation: of the accumulated, scaled gradient).
    pub grad_norm: f32,
    /// Target tokens of the step (over all micro-batches).
    pub targets: usize,
    /// Largest proposed absolute low-rank delta norm, before clamping.
    pub max_lora_frob: f32,
    /// Largest proposed row-normalized low-rank delta norm, before clamping.
    pub max_lora_rms_frob: f32,
    /// Number of clamped matrices or individual expert slices.
    pub clamped_lora_modules: usize,
}

/// Gradient accumulation in progress (docs/FP_CONTRACT.md "LoRA", gradient accumulation).
#[derive(Clone)]
struct Accum {
    /// `acc_k`: the running sum of the micro-batches' NLL-sum gradients, in parameter order.
    grads: Vec<Array>,
    /// `S_1 + ... + S_k`.
    nll_sum: Array,
    /// Running `(main_nll_sum, aux_nll_sum)` when `--loop-aux-exit-weight > 0`.
    aux_sums: Option<(Array, Array)>,
    targets: usize,
    micro_batches: usize,
    /// Identities of the trainable parameters and installed weights the gradients were taken at:
    /// every micro-batch of one accumulation must use the same weights (checked in `accumulate`
    /// and `apply`).
    params: NodeIds,
}

/// AdamW over the adapter parameters (and any `modules_to_save` f32 masters), with one sequence ([`LoraTrainer::step`]), one
/// padded batch ([`LoraTrainer::step_batch`]) or several accumulated micro-batches
/// ([`LoraTrainer::accumulate`] then [`LoraTrainer::apply`], or [`LoraTrainer::step_accum`])
/// per update. All state lives in the trainer.
pub struct LoraTrainer {
    opt: TrainerOptimizer,
    loraplus_lr_ratio: f32,
    delta_norm_clamp: Option<DeltaNormClamp>,
    loop_aux_exit_weight: f32,
    accum: Option<Accum>,
    /// Completed optimizer steps (key component for deterministic LoRA dropout).
    dropout_step: u32,
    /// Optional detached in-RAM FP32 Tail-EMA shadow parameters.
    ema: Option<EmaState>,
    /// One-shot fault injection hook for atomic failed-step tests (`#[doc(hidden)]`).
    fault_for_test: Option<UpdateFaultForTest>,
}

pub(crate) struct Trainable {
    /// f32 master parameters (LoRA A/B[/m] then saved f32 masters) — updated by AdamW.
    pub(crate) masters: Vec<Array>,
    /// Differentiation leaves in `LlamaModel` (LoRA A/B[/m] then saved model weights in their storage dtype).
    pub(crate) leaves: Vec<Array>,
    /// Number of LoRA/DoRA tensors preceding any `modules_to_save` tensors.
    pub(crate) n_lora: usize,
    /// Storage dtypes of the saved modules (`leaves[n_lora..]`).
    pub(crate) saved_dtypes: Vec<Dtype>,
}

pub(crate) fn trainable(model: &LlamaModel) -> Result<Trainable> {
    if let Some(arch) = model.adapter_unsupported_arch() {
        return Err(Error::Unsupported(format!("LoRA / IA3 / DPO training is not supported on {arch} models (their forward does not apply adapters)")));
    }
    if model.glm5.is_some() {
        return Err(Error::Unsupported(format!("LoRA / IA3 / DPO training is not yet supported on {} models (inference overlays only)", model.hybrid_arch_label())));
    }
    if model.is_f32_residual() {
        return Err(Error::Unsupported("LoRA training is not supported on --f32-residual models (inference-only)".into()));
    }
    if model.exec_mode != crate::ExecMode::Exact || model.matmul_impl != crate::MatmulImpl::Exact {
        return Err(Error::Unsupported("LoRA training requires ExecMode::Exact and MatmulImpl::Exact (T2)".into()));
    }
    if model.steer.is_some() {
        return Err(Error::InvalidArgument("model has residual steering attached: detach it for LoRA / DPO training".into()));
    }
    let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
    ad.check_model(model)?;
    let masters = ad.params();
    let n_lora = ad.lora_param_count();
    let mut leaves = masters[..n_lora].to_vec();
    leaves.extend(ad.saved_model_weights(model)?);
    Ok(Trainable { masters, leaves, n_lora, saved_dtypes: ad.saved_dtypes() })
}

pub(crate) fn leaf_ids(t: &Trainable) -> NodeIds {
    NodeIds::of(t.masters.iter().chain(&t.leaves[t.n_lora..]))
}

/// Exact widening of `modules_to_save` gradients from their storage dtype `dt` to f32: bit-identical
/// to the VJP of `Cast(F32 -> dt)` (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub(crate) fn widen_saved_grads(mut grads: Vec<Array>, n_lora: usize) -> Result<Vec<Array>> {
    for g in &mut grads[n_lora..] {
        if g.dtype() != Dtype::F32 {
            *g = g.try_astype(Dtype::F32)?;
        }
    }
    Ok(grads)
}

pub(crate) fn scalar_value(a: &Array) -> Result<f32> {
    a.to_vec()?.first().copied().ok_or_else(|| Error::Internal("empty scalar".into()))
}

/// Release checkpoint replay graphs before allocating Riemannion QR/NS workspace.
pub(crate) fn eval_riemannion_gradients(grads: &[Array], loss: &Array, norm: &Array) -> Result<()> {
    let mut roots: Vec<&Array> = grads.iter().rev().collect();
    roots.extend([loss, norm]);
    crate::eval(&roots)?;
    if !scalar_value(loss)?.is_finite() || !scalar_value(norm)?.is_finite() {
        return Err(Error::Internal(RIEMANNION_NONFINITE.into()));
    }
    Ok(())
}

/// Boundaries of the evaluated micro-batches and optimizer update in an accumulated step.
pub enum AccumulationEvent {
    MicroBatchStart(usize),
    MicroBatchEnd(usize),
    OptimizerStart,
    OptimizerEnd,
}

impl LoraTrainer {
    /// AdamW state for `model`'s adapter (including any `modules_to_save` f32 masters).
    pub fn new(model: &LlamaModel, lr: f32, weight_decay: f32) -> Result<LoraTrainer> {
        Self::new_with_optimizer(model, lr, weight_decay, None)
    }

    pub fn new_riemannion(model: &LlamaModel, lr: f32, riemannion: RiemannionConfig) -> Result<Self> {
        Self::new_with_optimizer(model, lr, riemannion.weight_decay, Some(riemannion))
    }

    pub fn new_with_optimizer(
        model: &LlamaModel, lr: f32, weight_decay: f32, riemannion: Option<RiemannionConfig>,
    ) -> Result<Self> {
        if let Some(ad) = &model.adapter {
            super::routed::check_training_mode(model, &ad.config)?;
        }
        let t = trainable(model)?;
        let opt = create_trainer_optimizer(model, &t.masters, lr, weight_decay, riemannion)?;
        Ok(LoraTrainer { opt, loraplus_lr_ratio: 1.0, delta_norm_clamp: None, loop_aux_exit_weight: 0.0, accum: None, dropout_step: 0, ema: None, fault_for_test: None })
    }

    /// Configure stochastic early-pass auxiliary loss weight (`0.0..=0.5`; `0.0` = disabled, 0 extra ops).
    pub fn set_loop_aux_exit_weight(&mut self, model: &LlamaModel, weight: f32) -> Result<()> {
        self.no_pending()?;
        let _ = validate_loop_aux_exit_weight(model, weight)?;
        self.loop_aux_exit_weight = weight;
        Ok(())
    }

    /// Builder form of [`LoraTrainer::set_loop_aux_exit_weight`].
    pub fn with_loop_aux_exit_weight(mut self, model: &LlamaModel, weight: f32) -> Result<Self> {
        self.set_loop_aux_exit_weight(model, weight)?;
        Ok(self)
    }

    /// Current auxiliary early-pass exit weight (`0.0` = disabled).
    pub fn loop_aux_exit_weight(&self) -> f32 {
        self.loop_aux_exit_weight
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

    /// Current LoRA+ `lora_B / lora_A` learning-rate ratio (`1.0` = standard uniform LR).
    pub fn loraplus_lr_ratio(&self) -> f32 {
        self.loraplus_lr_ratio
    }

    /// Configure LoRA+ (`eta_B = ratio * eta_A`, `1.0` on `lora_A`, DoRA `m`, and `modules_to_save`
    /// masters; `docs/FP_CONTRACT_DORA.md` §1).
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

    /// Builder form of [`LoraTrainer::set_loraplus_lr_ratio`].
    pub fn with_loraplus(mut self, model: &LlamaModel, ratio: f32) -> Result<Self> {
        self.set_loraplus_lr_ratio(model, ratio)?;
        Ok(self)
    }

    pub fn optimizer(&self) -> &TrainerOptimizer { &self.opt }
    pub fn optimizer_mut(&mut self) -> &mut TrainerOptimizer { &mut self.opt }
    pub fn optimizer_kind(&self) -> OptimizerKind { self.opt.kind() }
    pub fn adamw(&self) -> Option<&AdamW> { self.opt.adamw() }
    pub fn adamw_mut(&mut self) -> Option<&mut AdamW> { self.opt.adamw_mut() }
    pub fn riemannion(&self) -> Option<&Riemannion> { self.opt.riemannion() }
    pub fn riemannion_mut(&mut self) -> Option<&mut Riemannion> { self.opt.riemannion_mut() }

    /// Current optimizer learning rate.
    pub fn lr(&self) -> f32 {
        self.opt.lr()
    }

    /// Set the learning rate for subsequent optimiser updates (e.g. from [`crate::optim::LrSchedule`]).
    pub fn set_lr(&mut self, lr: f32) {
        self.opt.set_lr(lr);
    }

    /// Completed optimiser steps used as the Philox dropout step counter.
    pub fn dropout_step(&self) -> u32 {
        self.dropout_step
    }

    /// Enable detached in-RAM FP32 Tail-EMA shadow parameters on a freshly constructed trainer
    /// (`completed_steps == 0`), eagerly allocating and evaluating `+0.0_f32` shadows.
    pub fn enable_ema(&mut self, model: &LlamaModel, config: EmaConfig) -> Result<()> {
        self.no_pending()?;
        if model.adapter.as_ref().is_some_and(|a| a.nb_basis_sha256().is_some()) {
            return Err(Error::InvalidArgument("NB-LoRA cannot be combined with Tail-EMA".into()));
        }
        if self.dropout_step != 0 || self.opt.steps() != 0 {
            return Err(Error::InvalidArgument("ema: cannot enable EMA after optimizer steps have completed".into()));
        }
        if self.ema.is_some() {
            return Err(Error::InvalidArgument("ema: already enabled on this trainer".into()));
        }
        let t = trainable(model)?;
        self.ema = Some(EmaState::new_for_optimizer_params(config, &t.masters, self.opt.momentum())?);
        Ok(())
    }

    /// Builder form of [`LoraTrainer::enable_ema`].
    pub fn with_ema(mut self, model: &LlamaModel, config: EmaConfig) -> Result<Self> {
        self.enable_ema(model, config)?;
        Ok(self)
    }

    /// Read-only reference to the detached EMA shadow state, if enabled.
    pub fn ema(&self) -> Option<&EmaState> {
        self.ema.as_ref()
    }

    #[doc(hidden)]
    pub fn set_ema_for_test(&mut self, ema: EmaState) {
        self.ema = Some(ema);
    }

    #[doc(hidden)]
    pub fn inject_update_fault_for_test(&mut self, fault: UpdateFaultForTest) {
        self.fault_for_test = Some(fault);
    }

    pub(super) fn ensure_no_pending(&self) -> Result<()> {
        self.no_pending()
    }

    pub(crate) fn from_restored(opt: TrainerOptimizer, loraplus_lr_ratio: f32, dropout_step: u32, ema: Option<EmaState>) -> Self {
        LoraTrainer { opt, loraplus_lr_ratio, delta_norm_clamp: None, loop_aux_exit_weight: 0.0, accum: None, dropout_step, ema, fault_for_test: None }
    }

    pub(crate) fn into_parts(self) -> (TrainerOptimizer, f32, u32, Option<EmaState>) {
        (self.opt, self.loraplus_lr_ratio, self.dropout_step, self.ema)
    }

    fn no_pending(&self) -> Result<()> {
        match &self.accum {
            Some(a) => Err(Error::InvalidArgument(format!("{} accumulated micro-batches are pending: apply or discard them first", a.micro_batches))),
            None => Ok(()),
        }
    }

    /// The gradient norm and one AdamW update, evaluated together with `loss` (fused,
    /// plan-cached `eval`). The optimizer advances on a copy that replaces the trainer's only
    /// after the evaluation succeeded, so a failed step leaves no trace; then the model's
    /// adapter parameters (and any `modules_to_save` weights) are replaced atomically.
    fn update(
        &mut self,
        model: &mut LlamaModel,
        t: &Trainable,
        loss: &Array,
        aux_pair: Option<(&Array, &Array)>,
        grads: &[Array],
        targets: usize,
    ) -> Result<StepStats> {
        if self.delta_norm_clamp.is_some() && model.adapter.as_ref().is_some_and(|ad| ad.nb_basis_sha256().is_some()) {
            return Err(Error::Unsupported("--null-basis cannot be combined with --max-lora-frob".into()));
        }
        let _optimizer = crate::array::train_trace::phase(crate::array::train_trace::Phase::Optimizer);
        let next_step = self.dropout_step.checked_add(1).ok_or_else(|| Error::Unsupported("more than 2^32 optimizer steps".into()))?;
        let mask = if let Some(ad) = &model.adapter {
            super::routed::validate_and_mask(model, &ad.config)?
        } else {
            None
        };
        let masked;
        let grads = if let Some(mask) = &mask {
            masked = grads.iter().map(|g| super::routed::mask_array(Some(mask), g)).collect::<Result<Vec<_>>>()?;
            &masked
        } else {
            grads
        };
        let norm = crate::optim::grad_norm(grads)?;
        if self.optimizer_kind() == OptimizerKind::Riemannion {
            let ad = model.adapter.as_ref().ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
            validate_riemannion_adapter(model, ad, self.loraplus_lr_ratio, self.delta_norm_clamp.is_some())?;
            eval_riemannion_gradients(grads, loss, &norm)?;
        }
        let (opt, mut new_masters) = self.opt.stage_step(&t.masters, grads)?;
        let new_saved_masters = new_masters.split_off(t.n_lora);
        let mut new_lora = new_masters;
        if let Some(mask) = &mask {
            for param in &mut new_lora {
                *param = super::routed::mask_array(Some(mask), param)?;
            }
        }
        let delta = DeltaNormSummary::build(
            model.adapter.as_ref(), &mut new_lora, model.device, self.delta_norm_clamp,
        )?;
        let new_model_ws: Vec<Array> = new_saved_masters.iter().zip(&t.saved_dtypes)
            .map(|(m, &dt)| if dt == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(dt)?.try_contiguous() })
            .collect::<Result<_>>()?;
        // Reverse (deepest-layer-first) root order: `eval::order::depth_first` pops `roots[0]`
        // first, so evaluating layer `L-1`'s update first lets each checkpoint replay be freed
        // before the next layer's replay is traced (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
        let mut all: Vec<&Array> = new_lora.iter().rev()
            .chain(new_saved_masters.iter().rev()).chain(new_model_ws.iter().rev()).collect();
        all.extend([loss, &norm]);
        if let Some((lm, la)) = aux_pair {
            all.extend([lm, la]);
        }
        all.extend(opt.state());
        all.extend(delta.roots());
        crate::eval(&all)?;
        let loss = scalar_value(loss)?;
        let grad_norm = scalar_value(&norm)?;
        let (loss_main, loss_aux) = match aux_pair {
            Some((lm, la)) => (scalar_value(lm)?, Some(scalar_value(la)?)),
            None => (loss, None),
        };
        if !loss.is_finite() || !grad_norm.is_finite() || !loss_main.is_finite() || loss_aux.is_some_and(|v| !v.is_finite()) {
            return Err(Error::Internal(format!(
                "lora_train: non-finite loss or grad_norm (loss={}, grad_norm={})",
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
        let stats = StepStats {
            loss,
            loss_main,
            loss_aux,
            grad_norm,
            targets,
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

    /// One step on `tokens` with target `mask`: forward without a KV cache, the loss, the
    /// adapter (and `modules_to_save`) gradients and their norm, an AdamW update; all evaluated
    /// together (fused, plan-cached `eval`). Replaces the model's trainable parameters.
    pub fn step(&mut self, model: &mut LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<StepStats> {
        if self.loop_aux_exit_weight > 0.0 {
            return self.step_batch(model, &Batch::single(tokens, mask)?);
        }
        self.no_pending()?;
        let t = trainable(model)?;
        let (l, grads) = {
            let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, 0)).transpose()?;
            value_and_grad(|_| loss(model, tokens, mask), &t.leaves)?
        };
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let n = mask.iter().skip(1).filter(|&&b| b).count();
        self.update(model, &t, &l, None, &grads, n)
    }

    /// One step on a padded batch: the gradient of [`batch_loss`] (the mean over all of the
    /// batch's targets), its norm and one AdamW update, evaluated together. A batch of one
    /// sequence gives exactly [`LoraTrainer::step`]'s losses, norms and parameters.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &Batch) -> Result<StepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let aux_w = self.loop_aux_exit_weight;
        if aux_w == 0.0 {
            let (l, grads) = {
                let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, 0)).transpose()?;
                value_and_grad(|_| batch_loss(model, batch), &t.leaves)?
            };
            let grads = widen_saved_grads(grads, t.n_lora)?;
            return self.update(model, &t, &l, None, &grads, batch.targets());
        }
        let num_passes = validate_loop_aux_exit_weight(model, aux_w)?
            .ok_or_else(|| Error::Internal("nonzero aux weight missing num_passes".into()))?;
        let seed = model.adapter.as_ref().map_or(0, |a| a.config.seed);
        let aux_k = sample_aux_exit_pass(seed, self.dropout_step, 0, num_passes)?;
        let aux_slot: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let (l, grads) = {
            let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, 0)).transpose()?;
            value_and_grad(
                |_| {
                    let (tot, main_l, aux_l) = batch_loss_with_aux(model, batch, aux_k, aux_w)?;
                    *aux_slot.borrow_mut() = Some((main_l, aux_l));
                    Ok(tot)
                },
                &t.leaves,
            )?
        };
        let (main_l, aux_l) = aux_slot.into_inner().ok_or_else(|| Error::Internal("missing aux loss terms".into()))?;
        let grads = widen_saved_grads(grads, t.n_lora)?;
        self.update(model, &t, &l, Some((&main_l, &aux_l)), &grads, batch.targets())
    }

    /// Add one micro-batch to the pending accumulation: the gradient of its NLL sum (no
    /// division) is added to the running sum, in call order, and evaluated now (only the
    /// running sum stays in memory). The model is not changed. On error nothing is added.
    pub fn accumulate(&mut self, model: &LlamaModel, batch: &Batch) -> Result<()> {
        let t = trainable(model)?;
        let ids = leaf_ids(&t);
        if let Some(a) = &self.accum {
            if a.params != ids {
                return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
            }
            if a.targets + batch.targets() >= 1 << 24 {
                return Err(Error::Unsupported("more than 2^24 accumulated target tokens".into()));
            }
        }
        let mb = u32::try_from(self.accum.as_ref().map_or(0, |a| a.micro_batches)).map_err(|_| Error::Unsupported("more than 2^32 accumulated micro-batches".into()))?;
        let aux_w = self.loop_aux_exit_weight;
        let (s, aux_mb, g) = if aux_w == 0.0 {
            let (s, g) = {
                let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, mb)).transpose()?;
                value_and_grad(|_| batch_nll_sum(model, batch), &t.leaves)?
            };
            (s, None, g)
        } else {
            let num_passes = validate_loop_aux_exit_weight(model, aux_w)?
                .ok_or_else(|| Error::Internal("nonzero aux weight missing num_passes".into()))?;
            let seed = model.adapter.as_ref().map_or(0, |a| a.config.seed);
            let aux_k = sample_aux_exit_pass(seed, self.dropout_step, mb, num_passes)?;
            let aux_slot: RefCell<Option<(Array, Array)>> = RefCell::new(None);
            let (s, g) = {
                let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(self.dropout_step, mb)).transpose()?;
                value_and_grad(
                    |_| {
                        let (tot, ms, as_) = batch_nll_sum_with_aux(model, batch, aux_k, aux_w)?;
                        *aux_slot.borrow_mut() = Some((ms, as_));
                        Ok(tot)
                    },
                    &t.leaves,
                )?
            };
            let pair = aux_slot.into_inner().ok_or_else(|| Error::Internal("missing aux nll sums".into()))?;
            (s, Some(pair), g)
        };
        let g = widen_saved_grads(g, t.n_lora)?;
        let next = match &self.accum {
            None => Accum { grads: g, nll_sum: s, aux_sums: aux_mb, targets: batch.targets(), micro_batches: 1, params: ids },
            Some(a) => {
                if a.grads.len() != g.len() || a.grads.iter().zip(&g).any(|(x, y)| x.shape() != y.shape() || x.device() != y.device()) {
                    return Err(Error::InvalidArgument("the adapter changed during accumulation".into()));
                }
                let grads = a.grads.iter().zip(&g).map(|(x, y)| x.try_binary(y, BinaryOp::Add)).collect::<Result<Vec<_>>>()?;
                let aux_sums = match (&a.aux_sums, aux_mb) {
                    (Some((pm, pa)), Some((cm, ca))) => Some((pm.try_binary(&cm, BinaryOp::Add)?, pa.try_binary(&ca, BinaryOp::Add)?)),
                    (None, None) => None,
                    _ => return Err(Error::InvalidArgument("loop_aux_exit_weight changed during accumulation".into())),
                };
                Accum { grads, nll_sum: a.nll_sum.try_binary(&s, BinaryOp::Add)?, aux_sums, targets: a.targets + batch.targets(), micro_batches: a.micro_batches + 1, params: a.params.clone() }
            }
        };
        // Reverse (deepest-layer-first) root order so each layer's checkpoint replay is
        // evaluated and freed before the next (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
        let mut all: Vec<&Array> = next.grads.iter().rev().collect();
        all.push(&next.nll_sum);
        if let Some((ms, as_)) = &next.aux_sums {
            all.extend([ms, as_]);
        }
        crate::eval(&all)?;
        self.accum = Some(next);
        Ok(())
    }

    /// (micro-batches, targets) accumulated and not yet applied.
    pub fn pending(&self) -> (usize, usize) {
        self.accum.as_ref().map_or((0, 0), |a| (a.micro_batches, a.targets))
    }

    /// Drop the pending accumulation.
    pub fn discard(&mut self) {
        self.accum = None;
    }

    /// Finish an accumulation over n targets: with `c = div(1, f32(n))`, `g = acc * c` and
    /// `loss = S * c` (the scale applied once), the norm of `g`, one AdamW step on `g`. On
    /// success the accumulation is cleared; on error the optimizer and adapter are unchanged
    /// and the accumulation stays pending (retry, or [`LoraTrainer::discard`]).
    pub fn apply(&mut self, model: &mut LlamaModel) -> Result<StepStats> {
        let t = trainable(model)?;
        if self.accum.as_ref().is_some_and(|a| a.params != leaf_ids(&t)) {
            return Err(Error::InvalidArgument("the adapter's weights changed during accumulation (accumulate all micro-batches, then apply)".into()));
        }
        let (grads, l, targets) = self.accumulated()?;
        let aux_scaled = if let Some(a) = &self.accum
            && let Some((ms, as_)) = &a.aux_sums
        {
            let dev = ms.device();
            let c = Array::scalar(1.0, dev)?.try_binary(&Array::scalar(targets as f32, dev)?, BinaryOp::Div)?;
            Some((ms.try_binary(&c, BinaryOp::Mul)?, as_.try_binary(&c, BinaryOp::Mul)?))
        } else {
            None
        };
        let aux_ref = aux_scaled.as_ref().map(|(m, a)| (m, a));
        let stats = self.update(model, &t, &l, aux_ref, &grads, targets)?;
        self.accum = None;
        Ok(stats)
    }

    /// The pending accumulation's final gradients `acc * c` and loss `S * c` (lazy graphs, in
    /// parameter order) with `c = div(1, f32(n))`, and n: exactly what [`LoraTrainer::apply`]
    /// steps with. `Err` if nothing is pending.
    pub fn accumulated(&self) -> Result<(Vec<Array>, Array, usize)> {
        let a = self.accum.as_ref().ok_or_else(|| Error::InvalidArgument("nothing accumulated".into()))?;
        let dev = a.nll_sum.device();
        let c = Array::scalar(1.0, dev)?.try_binary(&Array::scalar(a.targets as f32, dev)?, BinaryOp::Div)?;
        let grads = a.grads.iter().map(|g| g.try_binary(&c, BinaryOp::Mul)).collect::<Result<Vec<_>>>()?;
        Ok((grads, a.nll_sum.try_binary(&c, BinaryOp::Mul)?, a.targets))
    }

    /// One update over several micro-batches: [`LoraTrainer::accumulate`] each in order, then
    /// [`LoraTrainer::apply`]. On any error the accumulation is discarded and the optimizer
    /// and adapter are unchanged.
    pub fn step_accum(&mut self, model: &mut LlamaModel, batches: &[Batch]) -> Result<StepStats> {
        self.step_accum_with_observer(model, batches, |_| {})
    }

    /// Run [`Self::step_accum`] with an observer. End events follow successful evaluation.
    pub fn step_accum_with_observer(
        &mut self,
        model: &mut LlamaModel,
        batches: &[Batch],
        mut observe: impl FnMut(AccumulationEvent),
    ) -> Result<StepStats> {
        self.no_pending()?;
        if batches.is_empty() { return Err(Error::InvalidArgument("no micro-batches".into())); }
        let r = (|| {
            for (idx, batch) in batches.iter().enumerate() {
                observe(AccumulationEvent::MicroBatchStart(idx));
                self.accumulate(model, batch)?;
                observe(AccumulationEvent::MicroBatchEnd(idx));
            }
            observe(AccumulationEvent::OptimizerStart);
            let stats = self.apply(model)?;
            observe(AccumulationEvent::OptimizerEnd);
            Ok(stats)
        })();
        if r.is_err() { self.accum = None; }
        r
    }
}
