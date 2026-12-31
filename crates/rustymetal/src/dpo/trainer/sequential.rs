//! The Exact sequential schedule shared by ordinary DPO and the forward parity probe.

use super::prefixflow::policy_nlls;
use super::{DpoPrefixFlowEvent, DpoTrainer, EvalHooks};
use crate::dpo::PreferenceBatch;
use crate::dpo::loss::{side_nll_sums, terms_from_nlls};
use crate::grad::{value_and_grad, vjp};
use crate::lora::{Trainable, widen_saved_grads};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Error, Result};
use std::cell::RefCell;

impl DpoTrainer {
    pub(super) fn eval_sequential(
        &self,
        model: &LlamaModel,
        batch: &PreferenceBatch,
        t: &Trainable,
        mb_idx: u32,
        refs: Option<(Array, Array)>,
        mut hooks: EvalHooks<'_, '_>,
    ) -> Result<(Array, Vec<Array>, Array, Array)> {
        let cfg = self.config;
        let step = self.dropout_step;
        let rewards_slot = RefCell::new(None);
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::PolicyForwardStart);
        }
        let (nll_w, nll_l) = policy_nlls(
            model,
            batch,
            cfg.kind,
            (step, mb_idx),
            hooks.prefixflow.as_deref_mut(),
        )?;
        (hooks.boundary)()?;
        let (loss_sum, d_nlls) = value_and_grad(
            |p| {
                let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
                let (lsum, rw, rl) = terms_from_nlls(model, batch, &cfg, ref_pair, &p[0], &p[1])?;
                *rewards_slot.borrow_mut() = Some((rw, rl));
                Ok(lsum)
            },
            &[nll_w.clone(), nll_l.clone()],
        )?;
        let (rw, rl) = rewards_slot.into_inner().ok_or_else(|| {
            Error::Internal("preference_loss_terms did not record rewards".into())
        })?;
        crate::eval(&[&loss_sum, &d_nlls[0], &d_nlls[1], &rw, &rl])?;
        (hooks.boundary)()?;
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::BackwardStart);
        }
        let (_, grads_w) = vjp(
            |_| {
                Ok(vec![side_nll_sums(
                    model,
                    batch,
                    true,
                    Some((step, mb_idx)),
                )?])
            },
            &t.leaves,
            std::slice::from_ref(&d_nlls[0]),
        )?;
        {
            let roots: Vec<&Array> = grads_w.iter().rev().collect();
            crate::eval(&roots)?;
        }
        (hooks.boundary)()?;
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::ChosenBackwardDone);
        }
        let (_, grads_l) = vjp(
            |_| {
                Ok(vec![side_nll_sums(
                    model,
                    batch,
                    false,
                    Some((step, mb_idx)),
                )?])
            },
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
        (hooks.boundary)()?;
        let grads = widen_saved_grads(grads, t.n_lora)?;
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::BackwardDone);
        }
        Ok((loss_sum, grads, rw, rl))
    }
}
