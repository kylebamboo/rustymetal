//! `DpoTrainer`: deterministic AdamW (with optional LoRA+) over LoRA / QLoRA / DoRA / QDoRA / IA³
//! adapters for DPO, SimPO, and ORPO preference optimization (`docs/FP_CONTRACT_DPO.md`).

use super::loss::{pair_nll_sums, preference_loss_terms, ref_pair_nll_sums, side_nll_sums, terms_from_nlls};
use super::{DpoConfig, DpoStepStats, PreferenceBatch, PreferenceLossKind, PreferencePair};
use crate::grad::{value_and_grad, vjp};
use crate::lora::{DeltaNormClamp, DeltaNormSummary, Trainable, leaf_ids, scalar_value, trainable, widen_saved_grads};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::cell::RefCell;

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
pub(super) fn requires_sequential_backward(model: &LlamaModel) -> bool {
    model.checkpoint_every > 0
        || model.nanbeige.is_some_and(|nb| nb.loops > 1)
        || model.inkling2.as_ref().is_some_and(|ik| ik.config.loop_cfg.as_ref().is_some_and(|lc| lc.num_passes > 1))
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
        Ok(DpoTrainer { opt, config, loraplus_lr_ratio: 1.0, delta_norm_clamp: None, accum: None, dropout_step: 0, ref_cache: None })
    }

    /// Attach precomputed base-model reference NLL sums `(ref_w, ref_l)` (`F32 [N]` each) for DPO.
    /// Once attached, stepping MUST use [`Self::step_batch_indexed`], [`Self::accumulate_indexed`],
    /// or [`Self::step_accum_indexed`]; legacy unindexed methods fail closed with `InvalidArgument`.
    pub fn with_ref_cache(mut self, ref_w: Array, ref_l: Array) -> Result<Self> {
        self.no_pending()?;
        if self.config.kind != PreferenceLossKind::Dpo {
            return Err(Error::InvalidArgument("ref_cache is only valid with PreferenceLossKind::Dpo".into()));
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
    pub(super) fn from_restored(opt: AdamW, config: DpoConfig, loraplus_lr_ratio: f32, dropout_step: u32) -> Self {
        DpoTrainer { opt, config, loraplus_lr_ratio, delta_norm_clamp: None, accum: None, dropout_step, ref_cache: None }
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
        Ok(stats)
    }

    fn gather_cached_refs(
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
        let n = ref_w.shape()[0];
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
    ) -> Result<(Array, Vec<Array>, Array, Array)> {
        self.config.validate()?;
        let refs = if let Some((ref_w, ref_l)) = &self.ref_cache {
            if self.config.kind != PreferenceLossKind::Dpo {
                return Err(Error::InvalidArgument("ref_cache is only valid with PreferenceLossKind::Dpo".into()));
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
            if self.config.kind == PreferenceLossKind::Dpo {
                Some(ref_pair_nll_sums(model, batch)?)
            } else {
                None
            }
        };
        let rewards_slot: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let cfg = self.config;
        let step = self.dropout_step;
        if requires_sequential_backward(model) {
            // Sequential chosen-then-rejected backward (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §4):
            // (a) forward-only NLL sums (no boundaries saved), (b) scalar-only objective backward
            // for `(g_w, g_l)` (`F32 [B]` each), (c) chosen `vjp` with `g_w` evaluated deepest-layer
            // first (drops the chosen boundaries), (d) rejected `vjp` with `g_l`, summing in the
            // same leaf add order as `grad.rs::backward` (0-ULP vs the joint path). Looped
            // shared-leaf models (`nanbeige.loops > 1`, `inkling2.loop_cfg.num_passes > 1`) always
            // take this path so `ck = 0, 1, 2` share the exact same leaf reduction tree
            // (`(g_{l,1}+g_{l,0})+(g_{w,1}+g_{w,0})`).
            let (nll_w, nll_l) = pair_nll_sums(model, batch, Some((step, mb_idx)))?;
            crate::eval(&[&nll_w, &nll_l])?;
            let (loss_sum, d_nlls) = value_and_grad(
                |p| {
                    let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
                    let (lsum, rw, rl) = terms_from_nlls(model, batch, &cfg, ref_pair, &p[0], &p[1])?;
                    *rewards_slot.borrow_mut() = Some((rw, rl));
                    Ok(lsum)
                },
                &[nll_w.clone(), nll_l.clone()],
            )?;
            let (rw, rl) = rewards_slot
                .into_inner()
                .ok_or_else(|| Error::Internal("preference_loss_terms did not record rewards".into()))?;
            crate::eval(&[&loss_sum, &d_nlls[0], &d_nlls[1], &rw, &rl])?;
            let (_, grads_w) = vjp(
                |_| Ok(vec![side_nll_sums(model, batch, true, Some((step, mb_idx)))?]),
                &t.leaves,
                std::slice::from_ref(&d_nlls[0]),
            )?;
            {
                let roots: Vec<&Array> = grads_w.iter().rev().collect();
                crate::eval(&roots)?;
            }
            let (_, grads_l) = vjp(
                |_| Ok(vec![side_nll_sums(model, batch, false, Some((step, mb_idx)))?]),
                &t.leaves,
                std::slice::from_ref(&d_nlls[1]),
            )?;
            let grads = grads_l
                .iter()
                .zip(&grads_w)
                .map(|(l, w)| l.try_binary(w, BinaryOp::Add))
                .collect::<Result<Vec<_>>>()?;
            {
                let roots: Vec<&Array> = grads.iter().rev().collect();
                crate::eval(&roots)?;
            }
            let grads = widen_saved_grads(grads, t.n_lora)?;
            return Ok((loss_sum, grads, rw, rl));
        }
        let (loss_sum, grads) = value_and_grad(
            |_| {
                let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
                let (lsum, rw, rl) = preference_loss_terms(model, batch, &cfg, ref_pair, Some((step, mb_idx)))?;
                *rewards_slot.borrow_mut() = Some((rw, rl));
                Ok(lsum)
            },
            &t.leaves,
        )?;
        let grads = widen_saved_grads(grads, t.n_lora)?;
        let (rw, rl) = rewards_slot
            .into_inner()
            .ok_or_else(|| Error::Internal("preference_loss_terms did not record rewards".into()))?;
        Ok((loss_sum, grads, rw, rl))
    }

    fn step_batch_inner(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
    ) -> Result<DpoStepStats> {
        self.no_pending()?;
        let t = trainable(model)?;
        let (loss_sum, grads, rw, rl) = self.eval_batch_grad(model, batch, &t, 0, pair_indices)?;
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
        self.update(model, &t, &loss, &scaled_grads, rs)
    }

    /// One optimizer update on a single [`PreferencePair`].
    pub fn step_pair(&mut self, model: &mut LlamaModel, pair: PreferencePair) -> Result<DpoStepStats> {
        self.require_unindexed()?;
        self.step_batch(model, &PreferenceBatch::single(pair)?)
    }

    /// One optimizer update on `batch`.
    pub fn step_batch(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<DpoStepStats> {
        self.require_unindexed()?;
        self.step_batch_inner(model, batch, None)
    }

    /// One optimizer update on `batch`, indexing precomputed reference NLLs by `pair_indices`.
    pub fn step_batch_indexed(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: &[usize],
    ) -> Result<DpoStepStats> {
        self.step_batch_inner(model, batch, Some(pair_indices))
    }

    fn accumulate_inner(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: Option<&[usize]>,
    ) -> Result<()> {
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
        let (loss_sum, grads, rw, rl) = self.eval_batch_grad(model, batch, &t, mb_u32, pair_indices)?;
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
        let mut next = next;
        next.rw_sum += rw_v.iter().map(|&x| f64::from(x)).sum::<f64>();
        next.rl_sum += rl_v.iter().map(|&x| f64::from(x)).sum::<f64>();
        next.wins += rw_v.iter().zip(&rl_v).filter(|(w, l)| **w > **l).count();
        self.accum = Some(next);
        Ok(())
    }

    /// Accumulate one preference micro-batch (`docs/FP_CONTRACT_DPO.md` §3).
    pub fn accumulate(&mut self, model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<()> {
        self.require_unindexed()?;
        self.accumulate_inner(model, batch, None)
    }

    /// Accumulate one preference micro-batch, indexing precomputed reference NLLs by `pair_indices`.
    pub fn accumulate_indexed(
        &mut self,
        model: &mut LlamaModel,
        batch: &PreferenceBatch,
        pair_indices: &[usize],
    ) -> Result<()> {
        self.accumulate_inner(model, batch, Some(pair_indices))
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
        self.require_unindexed()?;
        self.no_pending()?;
        if batches.is_empty() {
            return Err(Error::InvalidArgument("step_accum of no preference micro-batches".into()));
        }
        let res = (|| {
            for b in batches {
                self.accumulate(model, b)?;
            }
            self.apply(model)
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
        self.no_pending()?;
        if items.is_empty() {
            return Err(Error::InvalidArgument("step_accum_indexed of no preference micro-batches".into()));
        }
        let res = (|| {
            for (b, idxs) in items {
                self.accumulate_indexed(model, b, idxs)?;
            }
            self.apply(model)
        })();
        if res.is_err() {
            self.accum = None;
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LoraAdapter, LoraConfig};
    use crate::nn::{Config, Weights};
    use crate::{Device, json};
    use std::collections::HashMap;

    fn tiny_model(dev: Device) -> Result<LlamaModel> {
        let (v, d, h, hd, f) = (32, 16, 2, 8, 32);
        let cfg_str = format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},
            "num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{h},"head_dim":{hd},
            "intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,
            "rope_theta":10000.0}}"#
        );
        let cfg = Config::from_json(&json::parse(&cfg_str)?)?;
        let mut s = 12345u64;
        let mut arrays = HashMap::new();
        let mut put = |name: &str, shape: &[usize], scale: f32, center: f32| -> Result<()> {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    center + (((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32) * scale
                })
                .collect();
            arrays.insert(name.into(), Array::from_slice(&vals, shape, dev)?);
            Ok(())
        };
        put("model.embed_tokens.weight", &[v, d], 0.4, 0.0)?;
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(&format!("model.layers.0.self_attn.{n}.weight"), &[d, d], 0.2, 0.0)?;
        }
        put("model.layers.0.self_attn.q_norm.weight", &[hd], 0.1, 1.0)?;
        put("model.layers.0.self_attn.k_norm.weight", &[hd], 0.1, 1.0)?;
        put("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0)?;
        put("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0)?;
        put("model.layers.0.mlp.gate_proj.weight", &[f, d], 0.2, 0.0)?;
        put("model.layers.0.mlp.up_proj.weight", &[f, d], 0.2, 0.0)?;
        put("model.layers.0.mlp.down_proj.weight", &[d, f], 0.2, 0.0)?;
        put("model.norm.weight", &[d], 0.1, 1.0)?;
        put("lm_head.weight", &[v, d], 0.3, 0.0)?;
        LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev)
    }

    type Snap = (Vec<Vec<u32>>, Vec<u32>, Vec<Vec<u32>>, Vec<Vec<u32>>, u32, u32);

    fn snapshot(m: &LlamaModel, tr: &DpoTrainer) -> Result<Snap> {
        let ad = m.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?;
        let ad_bits: Vec<Vec<u32>> = ad.params().iter().map(Array::to_bits).collect::<Result<_>>()?;
        let saved_bits = m.layers[0].input_norm.weight.to_bits()?;
        let (ms, vs) = tr.opt.moments();
        let m_bits: Vec<Vec<u32>> = ms.iter().map(Array::to_bits).collect::<Result<_>>()?;
        let v_bits: Vec<Vec<u32>> = vs.iter().map(Array::to_bits).collect::<Result<_>>()?;
        Ok((ad_bits, saved_bits, m_bits, v_bits, tr.opt.steps(), tr.dropout_step))
    }

    fn assert_dpo_refusal(res: Result<DpoStepStats>, label: &str) {
        match res {
            Err(Error::Internal(msg)) => assert!(
                msg.starts_with("dpo_train: non-finite loss or grad_norm (loss="),
                "{label}: unexpected message: {msg}"
            ),
            other => panic!("{label}: expected Error::Internal, got {other:?}"),
        }
    }

    #[test]
    fn dpo_trainer_refuses_nonfinite_proposed_lora_norm_with_rollback() -> Result<()> {
        let mut model = tiny_model(Device::Cpu)?;
        model.adapter = Some(LoraAdapter::new(&model, LoraConfig { r: 2, ..Default::default() })?);
        let mut trainer = DpoTrainer::new(&model, DpoConfig::default(), 1e20, 0.0)?;
        let before = snapshot(&model, &trainer)?;
        let t = trainable(&model)?;
        let loss = Array::scalar(1.5, model.device)?;
        let grad = Array::scalar(0.1, model.device)?;
        let grads = t.masters.iter().map(|p| grad.try_broadcast_to(p.shape())).collect::<Result<Vec<_>>>()?;
        let rewards = RewardStats { rw_mean: 0.0, rl_mean: 0.0, reward_acc: 0.5, pairs: 1 };
        let err = trainer.update(&mut model, &t, &loss, &grads, rewards).unwrap_err();
        assert!(matches!(err, Error::Internal(msg) if msg.starts_with("non-finite max_lora_frob")));
        assert_eq!(snapshot(&model, &trainer)?, before);
        Ok(())
    }

    #[test]
    fn dpo_trainer_refuses_non_finite_loss_or_grad_norm_with_bitwise_rollback() -> Result<()> {
        let pair = PreferencePair::new(3, vec![1, 2, 3, 4, 5, 6], vec![1, 2, 3, 7, 8, 9])?;
        let batch = PreferenceBatch::single(pair.clone())?;
        for dev in [Device::Cpu, Device::Gpu] {
            let mut m = tiny_model(dev)?;
            let lcfg = LoraConfig {
                r: 2,
                alpha: 4.0,
                seed: 7,
                modules_to_save: vec!["input_layernorm".into()],
                ..LoraConfig::default()
            };
            m.adapter = Some(LoraAdapter::new(&m, lcfg)?);
            let mut tr = DpoTrainer::new(&m, DpoConfig::simpo(2.0, 0.5), 1e-2, 0.01)?;
            let st0 = tr.step_pair(&mut m, pair.clone())?;
            assert!(st0.loss.is_finite() && st0.grad_norm.is_finite());
            assert_eq!((tr.opt.steps(), tr.dropout_step), (1, 1));
            let before = snapshot(&m, &tr)?;

            // Isolated direct `update()` checks: finite loss + NaN/Inf grad, NaN/Inf loss + finite grad.
            let t = trainable(&m)?;
            for (l_val, g_val) in [(1.5_f32, f32::NAN), (1.5, f32::INFINITY), (f32::NAN, 0.1), (f32::INFINITY, 0.1)] {
                let l_arr = Array::scalar(l_val, dev)?;
                let grads: Vec<Array> = t
                    .masters
                    .iter()
                    .map(|p| Array::scalar(g_val, dev)?.try_broadcast_to(p.shape())?.try_contiguous())
                    .collect::<Result<_>>()?;
                let rs = RewardStats { rw_mean: 0.0, rl_mean: 0.0, reward_acc: 0.5, pairs: 1 };
                assert_dpo_refusal(tr.update(&mut m, &t, &l_arr, &grads, rs), "direct update");
                assert_eq!(snapshot(&m, &tr)?, before, "{dev:?}: direct update mutated state");
            }

            // End-to-end `step_pair`, `step_batch`, `apply` (pending kept), `step_accum` (pending cleared).
            let n_d = m.norm.weight.size();
            m.norm.weight = Array::from_slice(&vec![f32::NAN; n_d], &[n_d], dev)?;

            assert_dpo_refusal(tr.step_pair(&mut m, pair.clone()), "step_pair");
            assert_eq!(snapshot(&m, &tr)?, before);
            assert!(tr.accum.is_none());

            assert_dpo_refusal(tr.step_batch(&mut m, &batch), "step_batch");
            assert_eq!(snapshot(&m, &tr)?, before);
            assert!(tr.accum.is_none());

            tr.accumulate(&mut m, &batch)?;
            assert_eq!(tr.accum.as_ref().map(|a| (a.micro_batches, a.pairs)), Some((1, 1)));
            assert_dpo_refusal(tr.apply(&mut m), "apply");
            assert_eq!(snapshot(&m, &tr)?, before);
            assert_eq!(tr.accum.as_ref().map(|a| (a.micro_batches, a.pairs)), Some((1, 1)));
            tr.discard();
            assert!(tr.accum.is_none());

            assert_dpo_refusal(tr.step_accum(&mut m, &[batch.clone(), batch.clone()]), "step_accum");
            assert_eq!(snapshot(&m, &tr)?, before);
            assert!(tr.accum.is_none());
        }
        Ok(())
    }
}
