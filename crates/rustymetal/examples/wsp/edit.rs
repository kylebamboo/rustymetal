//! Deterministic `rustymetal wsp edit` pipeline for general non-loop behaviors (`--contrastive-spans`
//! and optional `--protect-spans`): labeled span mining, optional protected FFN direction seeding,
//! chunked pre-MLP / MLP-activation or 48-slot Inkling 2 probes, MGS basis projection, T0 `f64`
//! differential locate, transactional `WeightEditSession` sweep under T0 KL/NLL/PPL/router guards,
//! `edits.json` v2, and optional `--save-checkpoint` / `--save-gguf`.

use super::common::{
    Budget, bounded_positions, effective_vocab_size, eval_kl_and_nlls, eval_mean_nll,
    export_edited_outputs, extract_router_sparse, is_gguf_path, load_wsp_model,
    mean_nonsink_head_mass_t0, mean_vec_f64, physical_num_layers, resolve_target_and_top_cols,
    select_target_layer,
};
use super::inkling2_driver::{
    build_inkling2_candidates, seed_inkling2_protect, sweep_inkling2_candidates,
};
use super::{EditArgs, EditKind, TargetKind};
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::json::{self, Json};
use rustymetal::nn::{FeedForward, LlamaModel, Mixer};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::miner::{LabeledContrastiveSpan, mine_labeled_contrastive_spans};
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget,
    MineConfig, RouterDriftConfig, TensorTarget, WeightEditSession, base_nll_drift_from_slices_t0,
    check_kl_guard_t0, check_ppl_guard_t0, locate_attention_heads, locate_down_proj_columns,
    locate_moe_expert_columns, moe_router_drift_t0,
};
use rustymetal::{Dtype, Error, Result};

const PROJECT_ALPHAS_GEMMA4: &[f32] = &[1.0, 0.7, 1.3, 0.5, 0.25, 0.1];
const PROJECT_ALPHAS_PRENORM: &[f32] = &[1.0, 0.7, 0.5, 0.25, 0.1];
const SCALE_GRID: &[f32] = &[0.5, 0.75, 0.25, 0.0];

fn validate_token_vocab(records: &[LabeledContrastiveSpan], vocab_size: usize) -> Result<()> {
    for rec in records {
        for &tok in &rec.prompt_tokens {
            if (tok as usize) >= vocab_size {
                return Err(Error::InvalidArgument(format!(
                    "token id {tok} out of range for vocab_size {vocab_size}"
                )));
            }
        }
    }
    Ok(())
}

/// Mine `mean(h_neg) - mean(h_pos)` at `target_layer` across up to `max_records` labeled records.
fn mine_residual_direction_t0(
    model: &LlamaModel,
    records: &[LabeledContrastiveSpan],
    target_layer: usize,
    budget: &mut Budget,
    max_records: usize,
) -> Result<Option<Vec<f64>>> {
    let mined = mine_labeled_contrastive_spans(records, &MineConfig::default())?;
    let d = model.config.hidden_size;
    let mut sum_neg = vec![0.0_f64; d];
    let mut sum_pos = vec![0.0_f64; d];
    let (mut n_neg, mut n_pos) = (0usize, 0usize);

    for rq in mined.queries.iter().take(max_records.max(1)) {
        if !budget.take(1) {
            break;
        }
        let rec = &records[rq.rollout_idx];
        let pre = model.pre_mlp_states_at(&rec.prompt_tokens, &[target_layer])?;
        let vals = pre[0].try_astype(Dtype::F32)?.to_vec()?;
        for p in bounded_positions(rec.neg_span.0, rec.neg_span.1) {
            let row = &vals[p * d..(p + 1) * d];
            for (dst, &v) in sum_neg.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
            n_neg += 1;
        }
        for p in bounded_positions(rec.pos_span.0, rec.pos_span.1) {
            let row = &vals[p * d..(p + 1) * d];
            for (dst, &v) in sum_pos.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
            n_pos += 1;
        }
    }
    if n_neg == 0 || n_pos == 0 {
        return Ok(None);
    }
    let inv_neg = 1.0_f64 / (n_neg as f64);
    let inv_pos = 1.0_f64 / (n_pos as f64);
    Ok(Some(
        sum_neg
            .iter()
            .zip(&sum_pos)
            .map(|(&n, &p)| n * inv_neg - p * inv_pos)
            .collect(),
    ))
}

pub fn run(args: &EditArgs) -> Result<()> {
    if let Some(ckpt_dir) = &args.save_checkpoint {
        if is_gguf_path(&args.model) {
            return Err(Error::InvalidArgument(
                "--save-checkpoint requires a safetensors directory --model input".into(),
            ));
        }
        let _ = check_patched_export_dirs(&args.model, ckpt_dir)?;
    }

    let (mut model, tok_opt) = load_wsp_model(&args.model, args.device, args.corpus.is_some())?;
    let num_layers = physical_num_layers(&model);
    if args.layer_chunk == 0 || args.layer_chunk > num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer-chunk {} must be in 1..={num_layers}",
            args.layer_chunk
        )));
    }
    let (eff_target, eff_top_cols) =
        resolve_target_and_top_cols(&model, args.target, args.top_cols)?;

    let v_eff = effective_vocab_size(&model);
    validate_token_vocab(&args.contrastive_records, v_eff)?;
    if let Some(prot) = &args.protect_records {
        validate_token_vocab(prot, v_eff)?;
    }

    let corpus_ids: Option<Vec<u32>> = match (&args.corpus, &tok_opt) {
        (Some(p), Some(tok)) => {
            let txt = std::fs::read_to_string(p)
                .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            let ids = tok.encode(&txt, false)?;
            if ids.len() >= 2 { Some(ids) } else { None }
        }
        _ => None,
    };

    let mut budget = Budget::new(args.budget);
    let target_layer = select_target_layer(&model, eff_target);

    let ref_rec = &args.contrastive_records[0];
    let kl_anchor = ref_rec.pos_span.0.min(ref_rec.neg_span.0);
    let (base_logits, base_seq_nlls) = eval_kl_and_nlls(&model, &ref_rec.prompt_tokens, kl_anchor)?;
    let _ = budget.take(1);
    let base_ppl_nll = match &corpus_ids {
        Some(c) if budget.take(1) => Some(eval_mean_nll(&model, c)?),
        _ => None,
    };

    let mut session = WeightEditSession::new(&model)?;
    let mut protected_seeded = 0usize;
    let mut last_kl = 0.0_f64;
    let mut last_ppl_rel: Option<f64> = None;
    let mut last_nll_drift: Option<f64> = None;
    let mut last_router_passed: Option<bool> = None;
    let mut accepted_any = false;

    if model.inkling2.is_some() {
        if let Some(prot_recs) = &args.protect_records
            && let Some(pr0) = prot_recs.first()
        {
            let neg_p = bounded_positions(pr0.neg_span.0, pr0.neg_span.1);
            let pos_p = bounded_positions(pr0.pos_span.0, pr0.pos_span.1);
            protected_seeded += seed_inkling2_protect(
                &model,
                &mut session,
                &pr0.prompt_tokens,
                &neg_p,
                &pos_p,
                target_layer,
                eff_target,
                &mut budget,
            )?;
        }
        let neg_pos = bounded_positions(ref_rec.neg_span.0, ref_rec.neg_span.1);
        let pos_pos = bounded_positions(ref_rec.pos_span.0, ref_rec.pos_span.1);
        if let Some((base_accum, candidates)) = build_inkling2_candidates(
            &model,
            &session,
            &ref_rec.prompt_tokens,
            &neg_pos,
            &ref_rec.prompt_tokens,
            &pos_pos,
            target_layer,
            eff_target,
            args.edit_kind,
            eff_top_cols,
            &mut budget,
        )? {
            let outcome = sweep_inkling2_candidates(
                &mut model,
                &mut session,
                target_layer,
                candidates,
                &ref_rec.prompt_tokens,
                kl_anchor,
                &base_logits,
                &base_seq_nlls,
                &ref_rec.prompt_tokens,
                &neg_pos,
                &base_accum,
                corpus_ids.as_deref(),
                base_ppl_nll,
                args.max_kl,
                &mut budget,
                |_, _| Ok(Some(true)),
            )?;
            last_kl = outcome.last_kl;
            last_ppl_rel = outcome.last_ppl_rel;
            last_nll_drift = outcome.last_nll_drift;
            last_router_passed = outcome.last_router_passed;
            accepted_any = outcome.accepted_any;
        }
    } else {
        // 1. Optional `--protect-spans`: mine protected direction and seed layer-level FFN basis BEFORE locating.
        if let Some(prot_recs) = &args.protect_records {
            let max_prot = (budget.remaining().saturating_sub(4) / 2).max(1);
            if let Some(d_prot) =
                mine_residual_direction_t0(&model, prot_recs, target_layer, &mut budget, max_prot)?
            {
                session.seed_protected_ffn_direction(target_layer, &d_prot)?;
                protected_seeded += 1;
            }
        }

        // 2. Mine contrastive residual direction & activation taps on primary span within budget.
        let max_contrast = budget.remaining().saturating_sub(3).max(1);
        if let Some(d_raw) = mine_residual_direction_t0(
            &model,
            &args.contrastive_records,
            target_layer,
            &mut budget,
            max_contrast,
        )? && budget.take(2)
        {
            let neg_pos = bounded_positions(ref_rec.neg_span.0, ref_rec.neg_span.1);
            let pos_pos = bounded_positions(ref_rec.pos_span.0, ref_rec.pos_span.1);
            let neg_taps = model.mlp_activations_at(
                &ref_rec.prompt_tokens,
                &[target_layer],
                Some(&neg_pos),
                args.layer_chunk,
            )?;
            let pos_taps = model.mlp_activations_at(
                &ref_rec.prompt_tokens,
                &[target_layer],
                Some(&pos_pos),
                args.layer_chunk,
            )?;
            let base_router_seq = extract_router_sparse(&neg_taps[0])?;

            let alphas: &[f32] = match args.edit_kind {
                EditKind::Scale => SCALE_GRID,
                EditKind::Project => {
                    if model.gemma4.is_some() {
                        PROJECT_ALPHAS_GEMMA4
                    } else {
                        PROJECT_ALPHAS_PRENORM
                    }
                }
            };

            let mut candidates: Vec<(TensorTarget, Vec<f64>, EditOp)> = Vec::new();
            if matches!(eff_target, TargetKind::Moe) {
                let exp_target = if model.gemma4.is_some() {
                    ExpertTarget::Gemma4MoeDown
                } else {
                    ExpertTarget::MoeDown
                };
                if let Ok(d_loc) =
                    session.project_candidate(target_layer, TensorTarget::SharedDown, &d_raw)
                    && let Ok(scored) = locate_moe_expert_columns(
                        &model,
                        target_layer,
                        exp_target,
                        &d_loc,
                        &neg_taps[0],
                        &pos_taps[0],
                        eff_top_cols,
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
                            session.project_candidate(target_layer, TensorTarget::ExpertDown(e), &d_raw)
                    {
                        let dir_f32: Vec<f32> = d_unit.iter().map(|&x| x as f32).collect();
                        for &a in alphas {
                            let op = match args.edit_kind {
                                EditKind::Project => EditOp::ProjectExpertColumns {
                                    layer: target_layer,
                                    target: exp_target,
                                    expert: e,
                                    cols: cols.clone(),
                                    dir_f32: dir_f32.clone(),
                                    alpha: a,
                                    norm_preserving: false,
                                },
                                EditKind::Scale => EditOp::ScaleExpertColumns {
                                    layer: target_layer,
                                    target: exp_target,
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

            if matches!(eff_target, TargetKind::Dense)
                || (candidates.is_empty()
                    && args.target == TargetKind::Auto
                    && matches!(model.layers[target_layer].mlp, FeedForward::Dense(_)))
            {
                if let Ok(d_unit) =
                    session.project_candidate(target_layer, TensorTarget::SharedDown, &d_raw)
                {
                    let (neg_m, pos_m) = match (&neg_taps[0].kind, &pos_taps[0].kind) {
                        (MlpActivationKind::Dense { act: a }, MlpActivationKind::Dense { act: b })
                        | (
                            MlpActivationKind::Gemma4Parallel { dense_act: a, .. },
                            MlpActivationKind::Gemma4Parallel { dense_act: b, .. },
                        ) => (Some(mean_vec_f64(a)?), Some(mean_vec_f64(b)?)),
                        _ => (None, None),
                    };
                    let mut scored = locate_down_proj_columns(
                        &model,
                        target_layer,
                        ColumnTarget::DenseMlp,
                        &d_unit,
                        neg_m.as_deref(),
                        pos_m.as_deref(),
                        eff_top_cols,
                    )?;
                    if scored.is_empty() {
                        scored = locate_down_proj_columns(
                            &model,
                            target_layer,
                            ColumnTarget::DenseMlp,
                            &d_unit,
                            None,
                            None,
                            eff_top_cols,
                        )?;
                    }
                    let cols: Vec<usize> = scored.into_iter().map(|c| c.col).collect();
                    if !cols.is_empty() {
                        let dir_f32: Vec<f32> = d_unit.iter().map(|&x| x as f32).collect();
                        for &a in alphas {
                            let op = match args.edit_kind {
                                EditKind::Project => EditOp::ProjectColumns {
                                    layer: target_layer,
                                    target: ColumnTarget::DenseMlp,
                                    cols: cols.clone(),
                                    dir_f32: dir_f32.clone(),
                                    alpha: a,
                                    norm_preserving: false,
                                },
                                EditKind::Scale => EditOp::ScaleColumns {
                                    layer: target_layer,
                                    target: ColumnTarget::DenseMlp,
                                    cols: cols.clone(),
                                    scale: a,
                                },
                            };
                            candidates.push((TensorTarget::SharedDown, d_unit.clone(), op));
                        }
                    }
                }
            } else if matches!(eff_target, TargetKind::Attention)
                && matches!(model.layers[target_layer].mixer, Mixer::Attention(_))
                && let Ok(d_unit) =
                    session.project_candidate(target_layer, TensorTarget::AttnOut, &d_raw)
                && budget.take(2)
            {
                let neg_at = model.attention_weights_at(
                    &ref_rec.prompt_tokens,
                    &[target_layer],
                    &neg_pos,
                    args.layer_chunk,
                )?;
                let pos_at = model.attention_weights_at(
                    &ref_rec.prompt_tokens,
                    &[target_layer],
                    &pos_pos,
                    args.layer_chunk,
                )?;
                if let (Some(nt), Some(pt)) = (
                    neg_at.first().and_then(Option::as_ref),
                    pos_at.first().and_then(Option::as_ref),
                ) {
                    let neg_mass = mean_nonsink_head_mass_t0(nt)?;
                    let pos_mass = mean_nonsink_head_mass_t0(pt)?;
                    let heads =
                        locate_attention_heads(&model, target_layer, &d_unit, &neg_mass, &pos_mass, 1)?;
                    if let Some(h) = heads.first() {
                        for &s in SCALE_GRID {
                            candidates.push((
                                TensorTarget::AttnOut,
                                d_unit.clone(),
                                EditOp::ScaleAttentionHead { layer: target_layer, head: h.head, scale: s },
                            ));
                        }
                    }
                }
            }

            // 3. Evaluate candidates transactionally against T0 KL, NLL drift, PPL, and router guards.
            for (ttarget, d_unit, op) in candidates {
                if !budget.take(1) {
                    break;
                }
                session.snapshot();
                if session.apply(&mut model, &op).is_err() {
                    let _ = session.rollback(&mut model);
                    continue;
                }
                let (edit_logits, edit_seq_nlls) =
                    eval_kl_and_nlls(&model, &ref_rec.prompt_tokens, kl_anchor)?;
                let kl_rep = check_kl_guard_t0(&base_logits, &edit_logits, args.max_kl)?;
                last_kl = kl_rep.kl;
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
                        last_nll_drift = Some(nd.dd_nll);
                        nd.passed
                    } else {
                        true
                    };
                if !kl_rep.passed || !nll_drift_ok {
                    session.rollback(&mut model)?;
                    continue;
                }

                if let (Some(c), Some(bnll)) = (&corpus_ids, base_ppl_nll) {
                    if !budget.take(1) {
                        session.rollback(&mut model)?;
                        break;
                    }
                    let enll = eval_mean_nll(&model, c)?;
                    let pr = check_ppl_guard_t0(bnll, enll, DEFAULT_MAX_PPL_REL_CHANGE)?;
                    last_ppl_rel = Some(pr.rel_change);
                    if !pr.passed {
                        session.rollback(&mut model)?;
                        continue;
                    }
                }

                if let Some(ref base_r) = base_router_seq {
                    if !budget.take(1) {
                        session.rollback(&mut model)?;
                        break;
                    }
                    let new_taps = model.mlp_activations_at(
                        &ref_rec.prompt_tokens,
                        &[target_layer],
                        Some(&neg_pos),
                        args.layer_chunk,
                    )?;
                    if let Some(new_r) = extract_router_sparse(&new_taps[0])? {
                        let rs = moe_router_drift_t0(base_r, &new_r)?;
                        let ok = rs.passes(&RouterDriftConfig::default())?;
                        last_router_passed = Some(ok);
                        if !ok {
                            session.rollback(&mut model)?;
                            continue;
                        }
                    }
                }

                let _ = session.commit_direction(target_layer, ttarget, &d_unit);
                session.commit();
                accepted_any = true;
                break;
            }
        }
    }

    // 4. Write deterministic schema_version 2 `edits.json` and optional patched checkpoint/GGUF.
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let session_doc = json::parse(&session.edits_json())?;
    let top_ops = session_doc.get("ops").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let top_targets =
        session_doc.get("targets").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let top_applied =
        session_doc.get("applied").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(2)),
        ("model".into(), Json::String(args.model.display().to_string())),
        (
            "contrastive_spans".into(),
            Json::String(args.contrastive_spans.display().to_string()),
        ),
        (
            "protect_spans".into(),
            args.protect_spans
                .as_ref()
                .map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        ("protected_directions_seeded".into(), Json::from_u64(protected_seeded as u64)),
        ("seed".into(), Json::from_u64(args.seed)),
        ("budget".into(), Json::from_u64(args.budget as u64)),
        ("forwards_used".into(), Json::from_u64(budget.used as u64)),
        ("top_cols".into(), Json::from_u64(eff_top_cols as u64)),
        ("max_kl".into(), Json::from_f64(args.max_kl).unwrap_or(Json::Null)),
        ("max_nll_drift".into(), Json::from_f64(DEFAULT_MAX_NLL_DRIFT).unwrap_or(Json::Null)),
        (
            "guards".into(),
            Json::Object(vec![
                ("kl".into(), Json::from_f64(last_kl).unwrap_or(Json::Null)),
                ("max_kl".into(), Json::from_f64(args.max_kl).unwrap_or(Json::Null)),
                (
                    "ppl_rel".into(),
                    last_ppl_rel
                        .and_then(Json::from_f64)
                        .unwrap_or_else(|| Json::String("skipped".into())),
                ),
                ("router_passed".into(), last_router_passed.map_or(Json::Null, Json::Bool)),
                (
                    "base_nll_drift".into(),
                    last_nll_drift
                        .and_then(Json::from_f64)
                        .unwrap_or_else(|| Json::String("skipped".into())),
                ),
                ("accepted".into(), Json::Bool(accepted_any)),
            ]),
        ),
        ("targets".into(), top_targets),
        ("applied".into(), top_applied),
        ("ops".into(), top_ops),
        ("session".into(), session_doc),
    ]);
    let out_path = args.out_dir.join("edits.json");
    std::fs::write(&out_path, out_doc.to_json())
        .map_err(|e| Error::Io(format!("{}: {e}", out_path.display())))?;
    export_edited_outputs(
        &model,
        &session,
        &args.model,
        &out_path,
        args.save_checkpoint.as_deref(),
        args.save_gguf.as_deref(),
        args.copy_shards,
        accepted_any,
    )
}
