//! The Exact sequential schedule shared by ordinary DPO and the forward parity probe.

use super::prefixflow::policy_nlls;
use super::{DpoPrefixFlowEvent, DpoTrainer, EvalHooks};
use crate::dpo::{PreferenceBatch, PreferenceLossKind};
use crate::dpo::loss::{check_loss_inputs, side_scores, terms_from_scores};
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
        let ref_pair = refs.as_ref().map(|(w, l)| (w, l));
        check_loss_inputs(model, batch, &cfg, ref_pair)?;
        let step = self.dropout_step;
        let terms_slot = RefCell::new(None);
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::PolicyForwardStart);
        }
        let (w, l) = if cfg.kind == PreferenceLossKind::TokenWeighted {
            let w = side_scores(model, batch, cfg.kind, true, Some((step, mb_idx)))?;
            let l = side_scores(model, batch, cfg.kind, false, Some((step, mb_idx)))?;
            crate::eval(&[&w, &l])?;
            (w, l)
        } else {
            policy_nlls(model, batch, cfg.kind, (step, mb_idx), hooks.prefixflow.as_deref_mut())?
        };
        (hooks.boundary)()?;
        let (loss_sum, seeds) = value_and_grad(
            |p| {
                let terms = terms_from_scores(model, batch, &cfg, ref_pair, &p[0], &p[1])?;
                let loss = terms.loss.clone();
                *terms_slot.borrow_mut() = Some(terms);
                Ok(loss)
            },
            &[w, l],
        )?;
        let terms = terms_slot.into_inner().ok_or_else(|| {
            Error::Internal("preference_loss_terms did not record rewards".into())
        })?;
        terms.check_operands(batch, hooks.pair_indices)?;
        let (rw, rl) = (terms.chosen, terms.rejected);
        crate::eval(&[&loss_sum, &seeds[0], &seeds[1], &rw, &rl])?;
        (hooks.boundary)()?;
        if let Some(probe) = &mut hooks.prefixflow {
            (probe.observe)(DpoPrefixFlowEvent::BackwardStart);
        }
        let (_, grads_w) = vjp(
            |_| {
                Ok(vec![side_scores(
                    model,
                    batch,
                    cfg.kind,
                    true,
                    Some((step, mb_idx)),
                )?])
            },
            &t.leaves,
            std::slice::from_ref(&seeds[0]),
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
                Ok(vec![side_scores(
                    model,
                    batch,
                    cfg.kind,
                    false,
                    Some((step, mb_idx)),
                )?])
            },
            &t.leaves,
            std::slice::from_ref(&seeds[1]),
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
