use super::{DpoTrainer, RewardStats};
use crate::dpo::DpoStepStats;
use crate::lora::{
    DeltaNormSummary, Trainable, UpdateFaultForTest, eval_riemannion_gradients,
    riemannion_elig::validate_riemannion_adapter, scalar_value,
};
use crate::nn::LlamaModel;
use crate::optim::OptimizerKind;
use crate::{Array, Dtype, Error, Result};

impl DpoTrainer {
    pub(super) fn update(
        &mut self,
        model: &mut LlamaModel,
        t: &Trainable,
        loss: &Array,
        grads: &[Array],
        rs: RewardStats,
    ) -> Result<DpoStepStats> {
        let next_step = self
            .dropout_step
            .checked_add(1)
            .ok_or_else(|| Error::Unsupported("more than 2^32 optimizer steps".into()))?;
        let norm = crate::optim::grad_norm(grads)?;
        if self.optimizer_kind() == OptimizerKind::Riemannion {
            let ad = model.adapter.as_ref().ok_or_else(|| {
                Error::InvalidArgument("the model has no adapter to train".into())
            })?;
            validate_riemannion_adapter(
                model,
                ad,
                self.loraplus_lr_ratio,
                self.delta_norm_clamp.is_some(),
            )?;
            eval_riemannion_gradients(grads, loss, &norm)?;
        }
        let (opt, mut new_masters) = self.opt.stage_step(&t.masters, grads)?;
        let new_saved_masters = new_masters.split_off(t.n_lora);
        let mut new_lora = new_masters;
        let delta = DeltaNormSummary::build(
            model.adapter.as_ref(),
            &mut new_lora,
            model.device,
            self.delta_norm_clamp,
        )?;
        let new_model_ws: Vec<Array> = new_saved_masters
            .iter()
            .zip(&t.saved_dtypes)
            .map(|(m, &dt)| {
                if dt == Dtype::F32 {
                    Ok(m.clone())
                } else {
                    m.try_astype(dt)?.try_contiguous()
                }
            })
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
        let (max_lora_frob, max_lora_rms_frob, clamped_lora_modules) =
            delta.resolve(&mut new_lora)?;
        let fault = self.fault_for_test.take();
        if fault == Some(UpdateFaultForTest::FailEmaCandidate) {
            return Err(Error::Internal(
                "ema: injected candidate preparation failure".into(),
            ));
        }
        let prepared_ema = self
            .ema
            .as_ref()
            .map(|ema| ema.prepare_update(u64::from(next_step), &new_lora, &new_saved_masters))
            .transpose()?;
        if fault == Some(UpdateFaultForTest::FailBeforeLiveInstall) {
            return Err(Error::Internal(
                "ema: injected live-install rejection".into(),
            ));
        }
        let stats = DpoStepStats {
            loss,
            vfdpo: None,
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
        let mut ad = model
            .adapter
            .take()
            .ok_or_else(|| Error::InvalidArgument("the model has no adapter to train".into()))?;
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
}
