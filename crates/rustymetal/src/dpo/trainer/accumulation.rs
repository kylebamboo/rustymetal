//! Offline micro-batch accumulation and its single optimizer commit.

use super::{
    DpoAccum, DpoAccumulationEvent, DpoMicroBatchMetrics, DpoTrainer, PreferenceBatch, RewardStats,
    trainable,
};
use crate::dpo::DpoStepStats;
use crate::lora::leaf_ids;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, Result};

impl DpoTrainer {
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
        let mb_u32 = u32::try_from(mb_idx)
            .map_err(|_| Error::Unsupported("more than 2^32 micro-batches".into()))?;
        let (loss_sum, grads, rw, rl) =
            self.eval_batch_grad(model, batch, &t, mb_u32, pair_indices, None)?;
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
                prompts: Vec::new(),
            },
            Some(a) => DpoAccum {
                grads: a
                    .grads
                    .iter()
                    .zip(&grads)
                    .map(|(x, y)| x.try_binary(y, BinaryOp::Add))
                    .collect::<Result<_>>()?,
                loss_sum: a.loss_sum.try_binary(&loss_sum, BinaryOp::Add)?,
                rw_sum: a.rw_sum,
                rl_sum: a.rl_sum,
                wins: a.wins,
                pairs: new_pairs,
                micro_batches: a.micro_batches + 1,
                params: a.params.clone(),
                prompts: a.prompts.clone(),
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
        next.prompts.extend(
            self.rollout_prompts(batch, next.prompts.len())
                .into_iter()
                .map(<[u32]>::to_vec),
        );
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
        let a = self.accum.as_ref().ok_or_else(|| {
            Error::InvalidArgument("no accumulated preference micro-batches".into())
        })?;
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
            return Err(Error::InvalidArgument(
                "no accumulated preference micro-batches to apply".into(),
            ));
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
        let grads: Vec<Array> = a
            .grads
            .iter()
            .map(|g| g.try_binary(&inv, BinaryOp::Mul))
            .collect::<Result<_>>()?;
        let rw_mean = (a.rw_sum / pairs as f64) as f32;
        let rl_mean = (a.rl_sum / pairs as f64) as f32;
        let reward_acc = a.wins as f32 / pairs as f32;
        let rs = RewardStats {
            rw_mean,
            rl_mean,
            reward_acc,
            pairs,
        };
        let saved_prompts = a.prompts.clone();
        let prompts = saved_prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let stats =
            self.update_with_rollout(model, &t, loss, grads, rs, &prompts, &mut |_, _| false)?;
        self.accum = None;
        Ok(stats)
    }

    /// Accumulate `batches` in order and apply one AdamW update (discarding partial state on error).
    pub fn step_accum(
        &mut self,
        model: &mut LlamaModel,
        batches: &[PreferenceBatch],
    ) -> Result<DpoStepStats> {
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
            return Err(Error::InvalidArgument(
                "step_accum of no preference micro-batches".into(),
            ));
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
            return Err(Error::InvalidArgument(
                "step_accum_indexed of no preference micro-batches".into(),
            ));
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
