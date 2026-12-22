//! Inkling 2 / Inkling 2 Loop 48-slot WSP probe, multi-pass candidate builder, and worst-slot
//! router-drift guard driver shared by `wsp edit` and `wsp auto-deloop`.

use super::common::{Budget, eval_mean_nll, logits_to_kl_and_nlls};
use super::{EditKind, TargetKind};
use rustymetal::inkling2::{
    WspInklingAccum, WspProbeTarget, check_inkling2_accum_router_drift, probe_inkling2_step,
};
use rustymetal::nn::LlamaModel;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget,
    MoePassSlotInput, PassSlotInput, RouterDriftConfig, TensorTarget, WeightEditSession,
    base_nll_drift_from_slices_t0, check_kl_guard_t0, check_ppl_guard_t0,
    locate_down_proj_columns_looped, locate_moe_expert_columns_looped,
};
use rustymetal::Result;

const INKLING2_PROJECT_ALPHAS: &[f32] = &[1.0, 0.7, 0.5, 0.25, 0.1];
const INKLING2_SCALE_GRID: &[f32] = &[0.5, 0.75, 0.25, 0.0];

pub struct Inkling2GuardOutcome {
    pub last_kl: f64,
    pub last_ppl_rel: Option<f64>,
    pub last_nll_drift: Option<f64>,
    pub last_router_passed: Option<bool>,
    pub accepted_any: bool,
}

fn diff_vec(neg: &[f64], pos: &[f64]) -> Vec<f64> {
    neg.iter().zip(pos).map(|(&n, &p)| n - p).collect()
}

fn mean_slot_diffs(
    neg: &WspInklingAccum,
    pos: &WspInklingAccum,
    phys_layer: usize,
) -> Option<Vec<f64>> {
    let mut sum: Option<Vec<f64>> = None;
    let mut count = 0usize;
    for (ns, ps) in neg.slots.iter().zip(&pos.slots) {
        if ns.phys_layer != phys_layer {
            continue;
        }
        let d = diff_vec(&ns.contrast_mean, &ps.contrast_mean);
        match &mut sum {
            None => sum = Some(d),
            Some(acc) => {
                for (a, v) in acc.iter_mut().zip(&d) {
                    *a += *v;
                }
            }
        }
        count += 1;
    }
    let mut out = sum?;
    let inv = 1.0_f64 / (count as f64);
    for v in &mut out {
        *v *= inv;
    }
    Some(out)
}

pub type Candidate = (TensorTarget, Vec<f64>, EditOp);

/// Optional `--protect-spans` seeding on Inkling 2 via 48-slot contrast probe.
#[allow(clippy::too_many_arguments)]
pub fn seed_inkling2_protect(
    model: &LlamaModel,
    session: &mut WeightEditSession,
    tokens: &[u32],
    neg_pos: &[usize],
    pos_pos: &[usize],
    target_layer: usize,
    eff_target: TargetKind,
    budget: &mut Budget,
) -> Result<usize> {
    if neg_pos.is_empty() || pos_pos.is_empty() || !budget.take(2) {
        return Ok(0);
    }
    let pt = if eff_target == TargetKind::Moe {
        WspProbeTarget::Moe
    } else {
        WspProbeTarget::Attention
    };
    let neg_step = probe_inkling2_step(model, tokens, neg_pos, pt)?;
    let pos_step = probe_inkling2_step(model, tokens, pos_pos, pt)?;
    if let Some(d_prot) = mean_slot_diffs(&neg_step.accum, &pos_step.accum, target_layer) {
        session.seed_protected_ffn_direction(target_layer, &d_prot)?;
        return Ok(1);
    }
    Ok(0)
}

/// Build Inkling 2 multi-pass candidate ops for `target_layer` (`AttnOut` or per-layer `MoeDown`)
/// and return `(base_neg_accum, candidates)`.
#[allow(clippy::too_many_arguments)]
pub fn build_inkling2_candidates(
    model: &LlamaModel,
    session: &WeightEditSession,
    neg_seq: &[u32],
    neg_pos: &[usize],
    pos_seq: &[u32],
    pos_pos: &[usize],
    target_layer: usize,
    eff_target: TargetKind,
    edit_kind: EditKind,
    top_cols: usize,
    budget: &mut Budget,
) -> Result<Option<(WspInklingAccum, Vec<Candidate>)>> {
    if neg_pos.is_empty() || pos_pos.is_empty() || !budget.take(2) {
        return Ok(None);
    }
    let pt = if eff_target == TargetKind::Moe {
        WspProbeTarget::Moe
    } else {
        WspProbeTarget::Attention
    };
    let neg_step = probe_inkling2_step(model, neg_seq, neg_pos, pt)?;
    let pos_step = probe_inkling2_step(model, pos_seq, pos_pos, pt)?;

    let alphas: &[f32] = match edit_kind {
        EditKind::Project => INKLING2_PROJECT_ALPHAS,
        EditKind::Scale => INKLING2_SCALE_GRID,
    };

    let mut candidates: Vec<(TensorTarget, Vec<f64>, EditOp)> = Vec::new();
    let Some(mean_d_raw) = mean_slot_diffs(&neg_step.accum, &pos_step.accum, target_layer) else {
        return Ok(Some((neg_step.accum, candidates)));
    };

    if eff_target == TargetKind::Attention {
        let Ok(d_unit) = session.project_candidate(target_layer, TensorTarget::AttnOut, &mean_d_raw)
        else {
            return Ok(Some((neg_step.accum, candidates)));
        };
        let mut slot_diffs = Vec::new();
        for (ns, ps) in neg_step.accum.slots.iter().zip(&pos_step.accum.slots) {
            if ns.phys_layer != target_layer {
                continue;
            }
            if let (Some(na), Some(pa)) = (&ns.pre_o_mean, &ps.pre_o_mean) {
                let d_il = diff_vec(&ns.contrast_mean, &ps.contrast_mean);
                let proj_il = session
                    .project_candidate(target_layer, TensorTarget::AttnOut, &d_il)
                    .unwrap_or_else(|_| d_unit.clone());
                slot_diffs.push((ns.slot_il, proj_il, na.as_slice(), pa.as_slice()));
            }
        }
        let slot_refs: Vec<PassSlotInput<'_>> = slot_diffs
            .iter()
            .map(|(il, d, na, pa)| PassSlotInput {
                slot_il: *il,
                d_eff: d.as_slice(),
                mean_act_neg: na,
                mean_act_pos: pa,
            })
            .collect();
        if !slot_refs.is_empty() {
            let scored = locate_down_proj_columns_looped(
                model,
                target_layer,
                ColumnTarget::AttnOut,
                &slot_refs,
                top_cols,
            )?;
            let cols: Vec<usize> = scored.into_iter().map(|c| c.col).collect();
            if !cols.is_empty() {
                let dir_f32: Vec<f32> = d_unit.iter().map(|&x| x as f32).collect();
                for &a in alphas {
                    let op = match edit_kind {
                        EditKind::Project => EditOp::ProjectColumns {
                            layer: target_layer,
                            target: ColumnTarget::AttnOut,
                            cols: cols.clone(),
                            dir_f32: dir_f32.clone(),
                            alpha: a,
                            norm_preserving: false,
                        },
                        EditKind::Scale => EditOp::ScaleColumns {
                            layer: target_layer,
                            target: ColumnTarget::AttnOut,
                            cols: cols.clone(),
                            scale: a,
                        },
                    };
                    candidates.push((TensorTarget::AttnOut, d_unit.clone(), op));
                }
            }
        }
    } else if eff_target == TargetKind::Moe {
        let mut slot_diffs = Vec::new();
        for (ns, ps) in neg_step.accum.slots.iter().zip(&pos_step.accum.slots) {
            if ns.phys_layer != target_layer {
                continue;
            }
            if let (Some(na), Some(pa)) = (&ns.moe_uncond_mean, &ps.moe_uncond_mean) {
                let d_il = diff_vec(&ns.contrast_mean, &ps.contrast_mean);
                let proj_il = session
                    .project_candidate(target_layer, TensorTarget::SharedDown, &d_il)
                    .unwrap_or(d_il);
                slot_diffs.push((ns.slot_il, proj_il, na.as_slice(), pa.as_slice()));
            }
        }
        let slot_refs: Vec<MoePassSlotInput<'_>> = slot_diffs
            .iter()
            .map(|(il, d, na, pa)| MoePassSlotInput {
                slot_il: *il,
                d_res: d.as_slice(),
                mean_act_neg: na,
                mean_act_pos: pa,
            })
            .collect();
        if !slot_refs.is_empty()
            && let Ok(scored) = locate_moe_expert_columns_looped(
                model,
                target_layer,
                ExpertTarget::MoeDown,
                &slot_refs,
                top_cols,
            )
            && let Some(top) = scored.first()
            && let Some(e) = top.expert
        {
            let cols: Vec<usize> = scored
                .iter()
                .filter(|c| c.expert == Some(e))
                .map(|c| c.col)
                .collect();
            if !cols.is_empty()
                && let Ok(d_unit) =
                    session.project_candidate(target_layer, TensorTarget::ExpertDown(e), &mean_d_raw)
            {
                let dir_f32: Vec<f32> = d_unit.iter().map(|&x| x as f32).collect();
                for &a in alphas {
                    let op = match edit_kind {
                        EditKind::Project => EditOp::ProjectExpertColumns {
                            layer: target_layer,
                            target: ExpertTarget::MoeDown,
                            expert: e,
                            cols: cols.clone(),
                            dir_f32: dir_f32.clone(),
                            alpha: a,
                            norm_preserving: false,
                        },
                        EditKind::Scale => EditOp::ScaleExpertColumns {
                            layer: target_layer,
                            target: ExpertTarget::MoeDown,
                            expert: e,
                            cols: cols.clone(),
                            scale: a,
                        },
                    };
                    candidates.push((TensorTarget::ExpertDown(e), d_unit.clone(), op));
                }
            }
        }
    }

    Ok(Some((neg_step.accum, candidates)))
}

/// Evaluate Inkling 2 candidate ops transactionally against KL, NLL drift, optional PPL,
/// 48-slot **worst-slot (`max`)** router drift guard, and optional extra verifier (e.g. loop rate).
#[allow(clippy::too_many_arguments)]
pub fn sweep_inkling2_candidates<F>(
    model: &mut LlamaModel,
    session: &mut WeightEditSession,
    target_layer: usize,
    candidates: Vec<(TensorTarget, Vec<f64>, EditOp)>,
    kl_seq: &[u32],
    kl_pos: usize,
    base_logits: &[f32],
    base_seq_nlls: &[f64],
    router_seq: &[u32],
    router_pos: &[usize],
    base_router_accum: &WspInklingAccum,
    corpus_ids: Option<&[u32]>,
    base_ppl_nll: Option<f64>,
    max_kl: f64,
    budget: &mut Budget,
    mut extra_check: F,
) -> Result<Inkling2GuardOutcome>
where
    F: FnMut(&LlamaModel, &mut Budget) -> Result<Option<bool>>,
{
    let mut out = Inkling2GuardOutcome {
        last_kl: 0.0,
        last_ppl_rel: None,
        last_nll_drift: None,
        last_router_passed: None,
        accepted_any: false,
    };
    let same_seq_for_router = kl_seq == router_seq;

    for (ttarget, d_unit, op) in candidates {
        if !budget.take(1) {
            break;
        }
        session.snapshot();
        if session.apply(model, &op).is_err() {
            let _ = session.rollback(model);
            continue;
        }

        let (edit_logits, edit_seq_nlls, maybe_step_accum) = if same_seq_for_router {
            let step = probe_inkling2_step(model, router_seq, router_pos, base_router_accum.target)?;
            let (l, nlls) = logits_to_kl_and_nlls(&step.logits, kl_seq, kl_pos)?;
            (l, nlls, Some(step.accum))
        } else {
            let (l, nlls) = super::common::eval_kl_and_nlls(model, kl_seq, kl_pos)?;
            (l, nlls, None)
        };

        let kl_rep = check_kl_guard_t0(base_logits, &edit_logits, max_kl)?;
        out.last_kl = kl_rep.kl;
        let nll_drift_ok =
            if base_seq_nlls.len() >= 2 && edit_seq_nlls.len() == base_seq_nlls.len() {
                let mid = base_seq_nlls.len() / 2;
                let nd = base_nll_drift_from_slices_t0(
                    &base_seq_nlls[..mid],
                    &base_seq_nlls[mid..],
                    &edit_seq_nlls[..mid],
                    &edit_seq_nlls[mid..],
                    DEFAULT_MAX_NLL_DRIFT,
                )?;
                out.last_nll_drift = Some(nd.dd_nll);
                nd.passed
            } else {
                true
            };
        if !kl_rep.passed || !nll_drift_ok {
            session.rollback(model)?;
            continue;
        }

        if let (Some(c), Some(bnll)) = (corpus_ids, base_ppl_nll) {
            if !budget.take(1) {
                session.rollback(model)?;
                break;
            }
            let enll = eval_mean_nll(model, c)?;
            let pr = check_ppl_guard_t0(bnll, enll, DEFAULT_MAX_PPL_REL_CHANGE)?;
            out.last_ppl_rel = Some(pr.rel_change);
            if !pr.passed {
                session.rollback(model)?;
                continue;
            }
        }

        let router_accum = match maybe_step_accum {
            Some(a) => a,
            None => {
                if !budget.take(1) {
                    session.rollback(model)?;
                    break;
                }
                probe_inkling2_step(model, router_seq, router_pos, base_router_accum.target)?.accum
            }
        };
        let router_rep = check_inkling2_accum_router_drift(
            base_router_accum,
            &router_accum,
            &RouterDriftConfig::default(),
        )?;
        out.last_router_passed = Some(router_rep.passed);
        if !router_rep.passed {
            session.rollback(model)?;
            continue;
        }

        match extra_check(model, budget)? {
            None => {
                session.rollback(model)?;
                break;
            }
            Some(false) => {
                session.rollback(model)?;
                continue;
            }
            Some(true) => {}
        }

        let _ = session.commit_direction(target_layer, ttarget, &d_unit);
        session.commit();
        out.accepted_any = true;
        break;
    }

    Ok(out)
}
