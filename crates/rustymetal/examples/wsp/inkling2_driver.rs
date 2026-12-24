//! Inkling 2 / Inkling 2 Loop 48-slot WSP probe, streaming multi-record T0 candidate builder,
//! and worst-slot router-drift guard driver shared by `wsp edit` and `wsp auto-deloop`.

use super::common::{
    Budget, SparseRouterSeq, bounded_positions, eval_mean_nll, logits_to_kl_and_nlls,
};
use super::w0_guards::{
    DualGuardMetrics, W0ContrastiveBaseline, check_dual_inkling2_router, check_dual_kl_and_nll,
    check_dual_ppl,
};
use super::{EditKind, TargetKind};
use rustymetal::inkling2::{
    MAX_ROUTER_ANCHORS, WspInklingAccum, WspProbeTarget, probe_inkling2_accum_only,
    probe_inkling2_accum_only_with_router, probe_inkling2_router_only, probe_inkling2_step,
};
use rustymetal::nn::LlamaModel;
use rustymetal::wsp::miner::LabeledContrastiveSpan;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, DownProjScoringCache, EditOp,
    ExpertTarget, MoePassSlotInput, MultiRecordColumnScorer, PassSlotInput, RouterDriftConfig,
    TensorTarget, WeightEditSession, score_moe_record_looped_t0,
};
use rustymetal::{Error, Result};

pub const INKLING2_PROJECT_ALPHAS: &[f32] = &[1.0, 0.7, 0.5, 0.25, 0.1];
pub const INKLING2_SCALE_GRID: &[f32] = &[0.5, 0.75, 0.25, 0.0];
const CLEAR_CACHE_EVERY_RECORDS: usize = 16;

pub type Inkling2GuardOutcome = DualGuardMetrics;

/// 48-slot baseline router snapshot for one anchor sequence (`<= MAX_ROUTER_ANCHORS` retained).
pub struct RouterAnchorSnapshot {
    pub seq: Vec<u32>,
    pub positions: Vec<usize>,
    pub slots: Vec<SparseRouterSeq>,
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
    if count > 1 {
        let inv = 1.0_f64 / (count as f64);
        for v in &mut out {
            *v *= inv;
        }
    }
    Some(out)
}

pub type Candidate = (TensorTarget, Vec<f64>, EditOp);

/// Optional `--protect-spans` seeding on Inkling 2 via logits-free layer-filtered streaming probe:
/// computes one T0 input-order mean `d_prot` across `records[..max_records]` and calls
/// `seed_protected_ffn_direction` once (no bucket vote; `clear_cache()` every 16 records and at
/// phase switch). Returns `(directions_seeded, records_used)`.
#[allow(clippy::too_many_arguments)]
pub fn seed_inkling2_protect_multirecord(
    model: &LlamaModel,
    session: &mut WeightEditSession,
    records: &[LabeledContrastiveSpan],
    max_records: usize,
    target_layer: usize,
    eff_target: TargetKind,
    budget: &mut Budget,
) -> Result<(usize, usize)> {
    let pt = if eff_target == TargetKind::Moe {
        WspProbeTarget::Moe
    } else {
        WspProbeTarget::Attention
    };
    let mut sum_prot: Option<Vec<f64>> = None;
    let mut used = 0usize;

    for rec in records.iter().take(max_records) {
        let neg_pos = bounded_positions(rec.neg_span.0, rec.neg_span.1);
        let pos_pos = bounded_positions(rec.pos_span.0, rec.pos_span.1);
        if neg_pos.is_empty() || pos_pos.is_empty() || !budget.take(2) {
            break;
        }
        // Protect seeding needs ONLY contrast_mean (`ffn_inp` or `ffn_out`) on `target_layer`;
        // `include_moe = false` avoids tapping `[Q, K, I_e]` MoE activations.
        let neg_acc = probe_inkling2_accum_only(
            model,
            rec.neg_tokens(),
            &neg_pos,
            pt,
            target_layer,
            false,
        )?;
        let pos_acc = probe_inkling2_accum_only(
            model,
            rec.pos_tokens(),
            &pos_pos,
            pt,
            target_layer,
            false,
        )?;
        if let Some(d_r) = mean_slot_diffs(&neg_acc, &pos_acc, target_layer) {
            match &mut sum_prot {
                None => sum_prot = Some(d_r),
                Some(acc) => {
                    for (dst, &v) in acc.iter_mut().zip(&d_r) {
                        *dst += v;
                    }
                }
            }
            used += 1;
        }
        drop(neg_acc);
        drop(pos_acc);
        if used > 0 && used.is_multiple_of(CLEAR_CACHE_EVERY_RECORDS) {
            rustymetal::alloc::clear_cache();
        }
    }

    // Phase switch: protect -> contrastive.
    rustymetal::alloc::clear_cache();

    if let Some(mut d_prot) = sum_prot
        && used > 0
    {
        if used > 1 {
            let inv = 1.0_f64 / (used as f64);
            for v in &mut d_prot {
                *v *= inv;
            }
        }
        session.seed_protected_ffn_direction(target_layer, &d_prot)?;
        return Ok((1, used));
    }
    Ok((0, used))
}

/// Output of streaming multi-record Inkling 2 candidate localization.
pub struct Inkling2CandidateBuild {
    pub probe_target: WspProbeTarget,
    pub router_anchors: Vec<RouterAnchorSnapshot>,
    pub candidates: Vec<Candidate>,
    pub records_used: usize,
}

/// Stream `selected_indices` one contrastive record at a time using logits-free layer-filtered
/// [`probe_inkling2_accum_only`] directly into a [`MultiRecordColumnScorer`] (`<= 5` per-bucket
/// T0 `f64` accumulators; NEVER retains `Vec<WspInklingAccum>`).
///
/// - Captures 48-slot unbiased `router_sparse` on record 0 (`ref_rec`, capped to
///   `<= MAX_ROUTER_ANCHORS`) with zero extra forwards and zero logits.
/// - Projects per-slot contrasts on the exact commit target (`AttnOut`, or `ExpertDown(e)` inside
///   [`score_moe_record_looped_t0`]) with zero silent collinear fallback.
/// - Calls `alloc::clear_cache()` every 16 records and at the contrastive -> alpha-sweep phase switch.
#[allow(clippy::too_many_arguments)]
pub fn build_inkling2_candidates_multirecord(
    model: &LlamaModel,
    session: &WeightEditSession,
    records: &[LabeledContrastiveSpan],
    selected_indices: &[usize],
    has_domain_buckets: bool,
    min_domain_consistency: Option<f64>,
    target_layer: usize,
    eff_target: TargetKind,
    edit_kind: EditKind,
    top_cols: usize,
    budget: &mut Budget,
) -> Result<Option<Inkling2CandidateBuild>> {
    if selected_indices.is_empty() {
        return Ok(None);
    }
    let pt = if eff_target == TargetKind::Moe {
        WspProbeTarget::Moe
    } else {
        WspProbeTarget::Attention
    };
    let include_moe = eff_target == TargetKind::Moe;

    let (attn_cache, moe_geom, n_cols) = if eff_target == TargetKind::Attention {
        let cache = DownProjScoringCache::new(model, target_layer, ColumnTarget::AttnOut)?;
        let d_ff = cache.d_ff();
        (Some(cache), None, d_ff)
    } else if eff_target == TargetKind::Moe {
        let ink = model
            .inkling2
            .as_ref()
            .ok_or_else(|| Error::Unsupported("inkling2 driver requires Inkling 2 model".into()))?;
        let (num_e, _) = model.moe_geometry();
        let d_ff = ink.layers[target_layer].moe.intermediate_size;
        (None, Some((num_e, d_ff)), num_e * d_ff)
    } else {
        return Ok(None);
    };

    let mut scorer = MultiRecordColumnScorer::new(n_cols, has_domain_buckets);
    let mut sum_mean_d: Option<Vec<f64>> = None;
    let mut router_anchors: Vec<RouterAnchorSnapshot> = Vec::new();
    let mut used = 0usize;

    for (step_idx, &rec_idx) in selected_indices.iter().enumerate() {
        let rec = &records[rec_idx];
        let neg_pos = bounded_positions(rec.neg_span.0, rec.neg_span.1);
        let pos_pos = bounded_positions(rec.pos_span.0, rec.pos_span.1);
        if neg_pos.is_empty() || pos_pos.is_empty() || !budget.take(2) {
            break;
        }

        // Record 0 (`ref_rec`) captures 48-slot unbiased router in the same logits-free forward
        // pass (`0` extra forwards, `<= 196 KiB`), enforcing `router_anchors.len() <= MAX_ROUTER_ANCHORS`.
        let capture_anchor = step_idx == 0 && router_anchors.len() < MAX_ROUTER_ANCHORS;
        let neg_acc = if capture_anchor {
            let (acc, slots) = probe_inkling2_accum_only_with_router(
                model,
                rec.neg_tokens(),
                &neg_pos,
                pt,
                target_layer,
                include_moe,
            )?;
            router_anchors.push(RouterAnchorSnapshot {
                seq: rec.neg_tokens().to_vec(),
                positions: neg_pos.clone(),
                slots,
            });
            acc
        } else {
            probe_inkling2_accum_only(
                model,
                rec.neg_tokens(),
                &neg_pos,
                pt,
                target_layer,
                include_moe,
            )?
        };
        let pos_acc = probe_inkling2_accum_only(
            model,
            rec.pos_tokens(),
            &pos_pos,
            pt,
            target_layer,
            include_moe,
        )?;

        if let Some(ref cache) = attn_cache {
            let mut slot_diffs = Vec::new();
            for (ns, ps) in neg_acc.slots.iter().zip(&pos_acc.slots) {
                if ns.phys_layer != target_layer {
                    continue;
                }
                if let (Some(na), Some(pa)) = (&ns.pre_o_mean, &ps.pre_o_mean) {
                    let d_il = diff_vec(&ns.contrast_mean, &ps.contrast_mean);
                    // Project on exact commit target (`AttnOut`); abort fail-closed on collinearity.
                    let proj_il =
                        session.project_candidate(target_layer, TensorTarget::AttnOut, &d_il)?;
                    slot_diffs.push((ns.slot_il, proj_il, na.as_slice(), pa.as_slice()));
                }
            }
            if !slot_diffs.is_empty() {
                let slot_refs: Vec<PassSlotInput<'_>> = slot_diffs
                    .iter()
                    .map(|(il, d, na, pa)| PassSlotInput {
                        slot_il: *il,
                        d_eff: d.as_slice(),
                        mean_act_neg: na,
                        mean_act_pos: pa,
                    })
                    .collect();
                let rec_scores = cache.score_record(model, &slot_refs)?;
                scorer.push_record(&rec_scores, rec.domain_bucket.as_deref())?;
            }
        } else if moe_geom.is_some() {
            let mut slot_diffs = Vec::new();
            for (ns, ps) in neg_acc.slots.iter().zip(&pos_acc.slots) {
                if ns.phys_layer != target_layer {
                    continue;
                }
                if let (Some(na), Some(pa)) = (&ns.moe_uncond_mean, &ps.moe_uncond_mean) {
                    let d_il = diff_vec(&ns.contrast_mean, &ps.contrast_mean);
                    slot_diffs.push((ns.slot_il, d_il, na.as_slice(), pa.as_slice()));
                }
            }
            if !slot_diffs.is_empty() {
                let slot_refs: Vec<MoePassSlotInput<'_>> = slot_diffs
                    .iter()
                    .map(|(il, d, na, pa)| MoePassSlotInput {
                        slot_il: *il,
                        d_res: d.as_slice(),
                        mean_act_neg: na,
                        mean_act_pos: pa,
                    })
                    .collect();
                // Projects each slot via `TensorTarget::ExpertDown(e)` per expert (never `SharedDown`;
                // aborts fail-closed on collinearity).
                let (_, _, rec_scores) = score_moe_record_looped_t0(
                    model,
                    session,
                    target_layer,
                    ExpertTarget::MoeDown,
                    &slot_refs,
                )?;
                scorer.push_record(&rec_scores, rec.domain_bucket.as_deref())?;
            }
        }

        if let Some(m_r) = mean_slot_diffs(&neg_acc, &pos_acc, target_layer) {
            match &mut sum_mean_d {
                None => sum_mean_d = Some(m_r),
                Some(acc) => {
                    for (dst, &v) in acc.iter_mut().zip(&m_r) {
                        *dst += v;
                    }
                }
            }
        }
        drop(neg_acc);
        drop(pos_acc);
        used += 1;

        if used.is_multiple_of(CLEAR_CACHE_EVERY_RECORDS) {
            rustymetal::alloc::clear_cache();
        }
    }

    // Phase switch: contrastive -> alpha sweep (drop host F32 weight cache and flush Metal pool).
    drop(attn_cache);
    rustymetal::alloc::clear_cache();

    if used == 0 {
        return Ok(None);
    }

    let alphas: &[f32] = match edit_kind {
        EditKind::Project => INKLING2_PROJECT_ALPHAS,
        EditKind::Scale => INKLING2_SCALE_GRID,
    };

    let mut candidates: Vec<Candidate> = Vec::new();
    let Some(mut mean_d_raw) = sum_mean_d else {
        return Ok(Some(Inkling2CandidateBuild {
            probe_target: pt,
            router_anchors,
            candidates,
            records_used: used,
        }));
    };
    if used > 1 {
        let inv = 1.0_f64 / (used as f64);
        for v in &mut mean_d_raw {
            *v *= inv;
        }
    }

    let scored = scorer.finish(min_domain_consistency, top_cols)?;
    if eff_target == TargetKind::Attention {
        // Project once on `AttnOut`; abort fail-closed on collinearity (no silent fallback).
        let d_unit = session.project_candidate(target_layer, TensorTarget::AttnOut, &mean_d_raw)?;
        let cols: Vec<usize> = scored.into_iter().map(|(c, _)| c).collect();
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
    } else if let Some((_, d_ff)) = moe_geom
        && let Some(&(top_flat, _)) = scored.first()
    {
        let e = top_flat / d_ff;
        let cols: Vec<usize> = scored
            .iter()
            .filter(|&&(fc, _)| fc / d_ff == e)
            .map(|&(fc, _)| fc % d_ff)
            .collect();
        if !cols.is_empty() {
            // Project once on exact winning commit target `ExpertDown(e)` (never `SharedDown`).
            let d_unit =
                session.project_candidate(target_layer, TensorTarget::ExpertDown(e), &mean_d_raw)?;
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

    Ok(Some(Inkling2CandidateBuild {
        probe_target: pt,
        router_anchors,
        candidates,
        records_used: used,
    }))
}

/// Single-record compatibility wrapper for `wsp auto-deloop`.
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
) -> Result<Option<Inkling2CandidateBuild>> {
    let (Some(&ns0), Some(&ns1), Some(&ps0), Some(&ps1)) =
        (neg_pos.first(), neg_pos.last(), pos_pos.first(), pos_pos.last())
    else {
        return Ok(None);
    };
    let rec = LabeledContrastiveSpan {
        prompt_tokens: neg_seq.to_vec(),
        neg_span: (ns0, ns1 + 1),
        pos_span: (ps0, ps1 + 1),
        pos_tokens: (pos_seq != neg_seq).then(|| pos_seq.to_vec()),
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    build_inkling2_candidates_multirecord(
        model,
        session,
        &[rec],
        &[0],
        false,
        None,
        target_layer,
        eff_target,
        edit_kind,
        top_cols,
        budget,
    )
}

/// Evaluate Inkling 2 candidate ops transactionally against KL, NLL drift, optional PPL,
/// 48-slot **worst-slot (`max`)** router drift guard (capped to `<= MAX_ROUTER_ANCHORS`), and
/// optional extra verifier (e.g. loop rate). Flushes Metal pool on every rollback.
#[allow(clippy::too_many_arguments)]
pub fn sweep_inkling2_candidates<F>(
    model: &mut LlamaModel,
    session: &mut WeightEditSession,
    target_layer: usize,
    candidates: Vec<Candidate>,
    kl_seq: &[u32],
    kl_pos: usize,
    base_logits: &[f32],
    base_seq_nlls: &[f64],
    router_anchors: &[RouterAnchorSnapshot],
    probe_target: WspProbeTarget,
    corpus_ids: Option<&[u32]>,
    base_ppl_nll: Option<f64>,
    max_kl: f64,
    max_cum_kl: f64,
    w0: Option<&W0ContrastiveBaseline>,
    budget: &mut Budget,
    mut extra_check: F,
) -> Result<Inkling2GuardOutcome>
where
    F: FnMut(&LlamaModel, &mut Budget) -> Result<Option<bool>>,
{
    let mut out = DualGuardMetrics::default();
    let capped_anchors = &router_anchors[..router_anchors.len().min(MAX_ROUTER_ANCHORS)];
    let primary_same_seq =
        capped_anchors.first().is_some_and(|a| a.seq.as_slice() == kl_seq);

    for (ttarget, d_unit, op) in candidates {
        if !budget.take(1) {
            break;
        }
        session.snapshot();
        if session.apply(model, &op).is_err() {
            let _ = session.rollback(model);
            rustymetal::alloc::clear_cache();
            continue;
        }

        let (edit_logits, edit_seq_nlls, primary_router_slots) = if primary_same_seq {
            let a0 = &capped_anchors[0];
            let step = probe_inkling2_step(model, &a0.seq, &a0.positions, probe_target)?;
            let (l, nlls) = logits_to_kl_and_nlls(&step.logits, kl_seq, kl_pos)?;
            let slots: Vec<SparseRouterSeq> =
                step.accum.slots.into_iter().map(|s| s.router_sparse).collect();
            (l, nlls, Some(slots))
        } else {
            let (l, nlls) = super::common::eval_kl_and_nlls(model, kl_seq, kl_pos)?;
            (l, nlls, None)
        };

        let kl_chk = check_dual_kl_and_nll(
            base_logits,
            base_seq_nlls,
            w0.map(|w| (w.logits.as_slice(), w.seq_nlls.as_slice())),
            &edit_logits,
            &edit_seq_nlls,
            max_kl,
            max_cum_kl,
            DEFAULT_MAX_NLL_DRIFT,
        )?;
        kl_chk.record_into(&mut out);
        if !kl_chk.passed {
            session.rollback(model)?;
            rustymetal::alloc::clear_cache();
            continue;
        }

        if let (Some(c), Some(bnll)) = (corpus_ids, base_ppl_nll) {
            if !budget.take(1) {
                session.rollback(model)?;
                rustymetal::alloc::clear_cache();
                break;
            }
            let enll = eval_mean_nll(model, c)?;
            if !check_dual_ppl(
                bnll,
                w0.and_then(|w| w.ppl_nll),
                enll,
                DEFAULT_MAX_PPL_REL_CHANGE,
                &mut out,
            )? {
                session.rollback(model)?;
                rustymetal::alloc::clear_cache();
                continue;
            }
        }

        let mut step_routers_ok = true;
        let mut cum_routers_ok = true;
        let mut budget_exhausted = false;
        for (ai, anchor) in capped_anchors.iter().enumerate() {
            let edit_slots = if ai == 0 {
                match primary_router_slots.as_ref() {
                    Some(s) => s.clone(),
                    None => {
                        if !budget.take(1) {
                            budget_exhausted = true;
                            break;
                        }
                        probe_inkling2_router_only(model, &anchor.seq, &anchor.positions)?
                    }
                }
            } else {
                if !budget.take(1) {
                    budget_exhausted = true;
                    break;
                }
                probe_inkling2_router_only(model, &anchor.seq, &anchor.positions)?
            };
            let w0_slots = match w0 {
                Some(w0_base) => Some(
                    w0_base
                        .find_inkling2_router(&anchor.seq, &anchor.positions)
                        .ok_or_else(|| {
                            Error::Internal(
                                "wsp edit: missing W0 Inkling 2 router anchor baseline".into(),
                            )
                        })?,
                ),
                None => None,
            };
            let (step_ok, cum_ok) = check_dual_inkling2_router(
                &anchor.slots,
                w0_slots,
                &edit_slots,
                &RouterDriftConfig::default(),
            )?;
            if !step_ok {
                step_routers_ok = false;
            }
            if !cum_ok {
                cum_routers_ok = false;
            }
            if !step_routers_ok || !cum_routers_ok {
                break;
            }
        }
        if budget_exhausted {
            session.rollback(model)?;
            rustymetal::alloc::clear_cache();
            break;
        }
        if !capped_anchors.is_empty() {
            out.last_router_passed = Some(step_routers_ok);
            out.last_cum_router_passed = Some(cum_routers_ok);
            if !step_routers_ok || !cum_routers_ok {
                session.rollback(model)?;
                rustymetal::alloc::clear_cache();
                continue;
            }
        }

        match extra_check(model, budget)? {
            None => {
                session.rollback(model)?;
                rustymetal::alloc::clear_cache();
                break;
            }
            Some(false) => {
                session.rollback(model)?;
                rustymetal::alloc::clear_cache();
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
