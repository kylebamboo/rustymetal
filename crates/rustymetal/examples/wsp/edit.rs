//! Deterministic `rustymetal wsp edit` pipeline for general non-loop behaviors (`--contrastive-spans`
//! and optional `--protect-spans`): labeled span mining, optional protected FFN direction seeding,
//! chunked pre-MLP / MLP-activation or 48-slot Inkling 2 probes, MGS basis projection, T0 `f64`
//! differential locate, transactional `WeightEditSession` sweep under T0 KL/NLL/PPL/router guards,
//! `edits.json` v2, and optional `--save-checkpoint` / `--save-gguf`.

use super::common::{
    Budget, bounded_positions, effective_vocab_size, eval_kl_and_nlls, eval_mean_nll,
    export_edited_outputs, extract_router_sparse, is_gguf_path, load_wsp_model, mean_vec_f64,
    physical_num_layers, resolve_target_and_top_cols, resolve_target_layer,
    scoped_detach_for_target,
};
use super::edit_nullspace::{
    build_regime1_low_rank_op, mine_residual_direction_t0, run_kv_axioms_edit,
    validate_token_vocab,
};
use super::inkling2_driver::{
    INKLING2_PROJECT_ALPHAS, INKLING2_SCALE_GRID, build_inkling2_candidates_multirecord,
    seed_inkling2_protect_multirecord, sweep_inkling2_candidates,
};
use super::{EditArgs, EditKind, TargetKind};
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::json::{self, Json};
use rustymetal::nn::{FeedForward, Mixer};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    CANONICAL_DOMAIN_BUCKETS, ColumnTarget, CovCacheReader, DEFAULT_MAX_NLL_DRIFT,
    DEFAULT_MAX_PPL_REL_CHANGE, DEFAULT_MIN_DOMAIN_CONSISTENCY, EditOp, ExpertTarget,
    RouterDriftConfig, TensorTarget, WeightEditSession, base_nll_drift_from_slices_t0,
    check_kl_guard_t0, check_ppl_guard_t0, locate_attention_heads_differential,
    locate_down_proj_columns, locate_moe_expert_columns, moe_router_drift_t0,
    select_round_robin_bucket_indices, validate_domain_buckets,
};
use rustymetal::{Error, Result};

const PROJECT_ALPHAS_GEMMA4: &[f32] = &[1.0, 0.7, 1.3, 0.5, 0.25, 0.1];
const PROJECT_ALPHAS_PRENORM: &[f32] = &[1.0, 0.7, 0.5, 0.25, 0.1];
const SCALE_GRID: &[f32] = &[0.5, 0.75, 0.25, 0.0];

pub fn run(args: &EditArgs) -> Result<()> {
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    if let Some(ckpt_dir) = &args.save_checkpoint {
        if is_gguf_path(&args.model) {
            return Err(Error::InvalidArgument(
                "--save-checkpoint requires a safetensors directory --model input".into(),
            ));
        }
        let _ = check_patched_export_dirs(&args.model, ckpt_dir)?;
    }

    let (mut model, tok_opt) = load_wsp_model(&args.model, args.device, args.corpus.is_some())?;
    if model.inkling2.is_none() && args.has_domain_buckets {
        return Err(Error::Unsupported(
            "wsp edit: domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models".into(),
        ));
    }
    let num_layers = physical_num_layers(&model);
    if args.layer_chunk == 0 || args.layer_chunk > num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer-chunk {} must be in 1..={num_layers}",
            args.layer_chunk
        )));
    }
    let (eff_target, eff_top_cols) =
        resolve_target_and_top_cols(&model, args.target, args.top_cols)?;
    let target_layer = resolve_target_layer(&model, args.layer, eff_target)?;
    let _ = scoped_detach_for_target(&mut model, target_layer, eff_target)?;

    let v_eff = effective_vocab_size(&model);
    validate_token_vocab(&args.contrastive_records, v_eff)?;
    if let Some(prot) = &args.protect_records {
        validate_token_vocab(prot, v_eff)?;
    }

    let out_path = args.out_dir.join("edits.json");
    let mut active_inputs: Vec<&std::path::Path> = vec![out_path.as_path()];
    if let Some(p) = &args.contrastive_spans {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.kv_axioms {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.load_cov {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.protect_spans {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.corpus {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.save_checkpoint {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.save_gguf {
        active_inputs.push(p.as_path());
    }
    if let Some(sp) = args.session_state.as_deref() {
        rustymetal::wsp::check_write_destination(sp, &active_inputs)?;
        if std::fs::symlink_metadata(&out_path).is_ok_and(|md| md.file_type().is_symlink()) {
            return Err(Error::InvalidArgument(format!(
                "refusing to write WSP state/cov to symlink or non-regular path: {}",
                out_path.display()
            )));
        }
        if model.w0_identity().is_none() {
            return Err(Error::Unsupported(rustymetal::wsp::MISSING_W0_IDENTITY_ERR.into()));
        }
    }

    let mut session = if let Some(patch_path) = args.wsp_patch.as_deref() {
        let _ = rustymetal::wsp::apply_wsp_patch_file(&mut model, &args.model, patch_path)?;
        WeightEditSession::new(&model)?
    } else if let Some(sp) = args.session_state.as_deref()
        && sp.exists()
    {
        WeightEditSession::load_state(&mut model, sp)?
    } else {
        WeightEditSession::new(&model)?
    };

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
    let mut protected_seeded = 0usize;
    let mut protect_records_used = 0usize;
    let mut contrastive_records_used = 0usize;
    let mut last_kl = 0.0_f64;
    let mut last_ppl_rel: Option<f64> = None;
    let mut last_nll_drift: Option<f64> = None;
    let mut last_router_passed: Option<bool> = None;
    let mut accepted_any = false;

    let eff_min_domain_consistency = if args.has_domain_buckets {
        Some(args.min_domain_consistency.unwrap_or(DEFAULT_MIN_DOMAIN_CONSISTENCY))
    } else {
        None
    };

    if !args.kv_axiom_records.is_empty() {
        let cov_p = args
            .load_cov
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("--kv-axioms requires --load-cov <path.cov>".into()))?;
        let ns = run_kv_axioms_edit(
            &mut model,
            &mut session,
            cov_p,
            &args.kv_axiom_records,
            &args.nullspace_hp,
            args.dense_nullspace,
            eff_top_cols,
            args.max_kl,
            DEFAULT_MAX_NLL_DRIFT,
            corpus_ids.as_deref(),
            &mut budget,
        )?;
        accepted_any = ns.accepted_any;
        last_kl = ns.last_kl;
        last_ppl_rel = ns.last_ppl_rel;
        last_nll_drift = ns.last_nll_drift;
        last_router_passed = ns.last_router_passed;
    } else if model.inkling2.is_some() {
        let ref_rec = &args.contrastive_records[0];
        let kl_anchor = ref_rec.kl_anchor();
        let (base_logits, base_seq_nlls) =
            eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
        let _ = budget.take(1);
        let base_ppl_nll = match &corpus_ids {
            Some(c) if budget.take(1) => Some(eval_mean_nll(&model, c)?),
            _ => None,
        };
        let alphas_len = match args.edit_kind {
            EditKind::Project => INKLING2_PROJECT_ALPHAS.len(),
            EditKind::Scale => INKLING2_SCALE_GRID.len(),
        };
        let has_corpus = usize::from(corpus_ids.is_some());
        let is_paired = usize::from(ref_rec.is_paired());
        let res_raw = alphas_len * (1 + is_paired + has_corpus);
        let protect_total = args.protect_records.as_ref().map_or(0, Vec::len);
        let contrastive_total = args.contrastive_records.len();

        if let Some(prot_recs) = &args.protect_records
            && !prot_recs.is_empty()
        {
            let rem = budget.remaining();
            let res = res_raw.min(rem.saturating_sub(2));
            let avail = rem.saturating_sub(res);
            let max_prot = if avail >= 4 {
                (avail / 4).max(1).min(prot_recs.len()).min((avail - 2) / 2)
            } else {
                0
            };
            if max_prot > 0 {
                let (seeded, p_used) = seed_inkling2_protect_multirecord(
                    &model,
                    &mut session,
                    prot_recs,
                    max_prot,
                    target_layer,
                    eff_target,
                    &mut budget,
                )?;
                protected_seeded += seeded;
                protect_records_used = p_used;
            }
        }

        let rem = budget.remaining();
        let res = res_raw.min(rem.saturating_sub(2));
        let avail = rem.saturating_sub(res);
        let max_contrast = (avail / 2).min(contrastive_total);

        let selected_indices: Vec<usize> = if max_contrast < contrastive_total {
            let base_fwds = 1 + has_corpus;
            let needed = base_fwds
                + res_raw
                + (2 * protect_total + 2 * contrastive_total).max(4 * protect_total);
            eprintln!(
                "warning: wsp edit: --budget {} capped contrastive probing to {max_contrast}/{contrastive_total} records (pass --budget >= {needed} for full sweep)",
                budget.max
            );
            if args.has_domain_buckets {
                let bucket_refs: Vec<Option<&str>> = args
                    .contrastive_records
                    .iter()
                    .map(|r| r.domain_bucket.as_deref())
                    .collect();
                let indices = select_round_robin_bucket_indices(&bucket_refs, max_contrast)?;
                let sel_buckets: Vec<Option<&str>> =
                    indices.iter().map(|&i| bucket_refs[i]).collect();
                let _ = validate_domain_buckets(&sel_buckets)?;
                indices
            } else {
                (0..max_contrast).collect()
            }
        } else {
            (0..contrastive_total).collect()
        };

        if let Some(build) = build_inkling2_candidates_multirecord(
            &model,
            &session,
            &args.contrastive_records,
            &selected_indices,
            args.has_domain_buckets,
            eff_min_domain_consistency,
            target_layer,
            eff_target,
            args.edit_kind,
            eff_top_cols,
            &mut budget,
        )? {
            contrastive_records_used = build.records_used;
            let outcome = sweep_inkling2_candidates(
                &mut model,
                &mut session,
                target_layer,
                build.candidates,
                ref_rec.pos_tokens(),
                kl_anchor,
                &base_logits,
                &base_seq_nlls,
                &build.router_anchors,
                build.probe_target,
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
        let ref_rec = &args.contrastive_records[0];
        let kl_anchor = ref_rec.kl_anchor();
        let (base_logits, base_seq_nlls) =
            eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
        let _ = budget.take(1);
        let base_ppl_nll = match &corpus_ids {
            Some(c) if budget.take(1) => Some(eval_mean_nll(&model, c)?),
            _ => None,
        };
        let cov_reader = match args.load_cov.as_deref() {
            Some(p) => Some(CovCacheReader::open(p)?),
            None => None,
        };
        // 1. Optional `--protect-spans`: mine protected direction and seed layer-level FFN basis BEFORE locating.
        if let Some(prot_recs) = &args.protect_records {
            let max_prot = (budget.remaining().saturating_sub(4) / 2).max(1);
            let (d_opt, p_used) =
                mine_residual_direction_t0(&model, prot_recs, target_layer, &mut budget, max_prot)?;
            protect_records_used = p_used;
            if let Some(d_prot) = d_opt {
                session.seed_protected_ffn_direction(target_layer, &d_prot)?;
                protected_seeded += 1;
            }
        }

        // 2. Mine contrastive residual direction & activation taps on primary span within budget.
        let max_contrast = budget.remaining().saturating_sub(3).max(1);
        let (d_raw_opt, c_used) = mine_residual_direction_t0(
            &model,
            &args.contrastive_records,
            target_layer,
            &mut budget,
            max_contrast,
        )?;
        contrastive_records_used = c_used;
        if let Some(d_raw) = d_raw_opt
            && budget.take(2)
        {
            let neg_pos = bounded_positions(ref_rec.neg_span.0, ref_rec.neg_span.1);
            let pos_pos = bounded_positions(ref_rec.pos_span.0, ref_rec.pos_span.1);
            let neg_taps = model.mlp_activations_at(
                ref_rec.neg_tokens(),
                &[target_layer],
                Some(&neg_pos),
                args.layer_chunk,
            )?;
            let pos_taps = model.mlp_activations_at(
                ref_rec.pos_tokens(),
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
                            let op = if let Some(cov) = cov_reader.as_ref()
                                && args.edit_kind == EditKind::Project
                            {
                                build_regime1_low_rank_op(
                                    &model,
                                    &session,
                                    cov,
                                    target_layer,
                                    TargetKind::Moe,
                                    Some(e),
                                    &d_unit,
                                    &cols,
                                    a,
                                    &args.nullspace_hp,
                                    args.dense_nullspace,
                                )?
                            } else {
                                match args.edit_kind {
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
                                }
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
                            let op = if let Some(cov) = cov_reader.as_ref()
                                && args.edit_kind == EditKind::Project
                            {
                                build_regime1_low_rank_op(
                                    &model,
                                    &session,
                                    cov,
                                    target_layer,
                                    TargetKind::Dense,
                                    None,
                                    &d_unit,
                                    &cols,
                                    a,
                                    &args.nullspace_hp,
                                    args.dense_nullspace,
                                )?
                            } else {
                                match args.edit_kind {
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
                                }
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
                let neg_at = model.attention_o_inputs_at(
                    ref_rec.neg_tokens(),
                    &[target_layer],
                    Some(&neg_pos),
                    args.layer_chunk,
                )?;
                let pos_at = model.attention_o_inputs_at(
                    ref_rec.pos_tokens(),
                    &[target_layer],
                    Some(&pos_pos),
                    args.layer_chunk,
                )?;
                if let (Some(nt), Some(pt)) = (
                    neg_at.first().and_then(Option::as_ref),
                    pos_at.first().and_then(Option::as_ref),
                ) {
                    let heads =
                        locate_attention_heads_differential(&model, target_layer, &d_unit, nt, pt, 1)?;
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
                    eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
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
                    rustymetal::alloc::clear_cache();
                    continue;
                }

                if let (Some(c), Some(bnll)) = (&corpus_ids, base_ppl_nll) {
                    if !budget.take(1) {
                        session.rollback(&mut model)?;
                        rustymetal::alloc::clear_cache();
                        break;
                    }
                    let enll = eval_mean_nll(&model, c)?;
                    let pr = check_ppl_guard_t0(bnll, enll, DEFAULT_MAX_PPL_REL_CHANGE)?;
                    last_ppl_rel = Some(pr.rel_change);
                    if !pr.passed {
                        session.rollback(&mut model)?;
                        rustymetal::alloc::clear_cache();
                        continue;
                    }
                }

                if let Some(ref base_r) = base_router_seq {
                    if !budget.take(1) {
                        session.rollback(&mut model)?;
                        rustymetal::alloc::clear_cache();
                        break;
                    }
                    let new_taps = model.mlp_activations_at(
                        ref_rec.neg_tokens(),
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
                            rustymetal::alloc::clear_cache();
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
    let domain_buckets_json = if args.has_domain_buckets {
        Json::Array(
            CANONICAL_DOMAIN_BUCKETS
                .iter()
                .map(|&b| Json::String(b.into()))
                .collect(),
        )
    } else {
        Json::Array(Vec::new())
    };
    let schema_ver = session_doc
        .get("schema_version")
        .and_then(Json::as_u64)
        .unwrap_or(2);
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(schema_ver)),
        ("model".into(), Json::String(args.model.display().to_string())),
        (
            "contrastive_spans".into(),
            args.contrastive_spans
                .as_ref()
                .map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        (
            "protect_spans".into(),
            args.protect_spans
                .as_ref()
                .map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        ("target_layer".into(), Json::from_u64(target_layer as u64)),
        (
            "contrastive_records_used".into(),
            Json::from_u64(contrastive_records_used as u64),
        ),
        (
            "contrastive_records_total".into(),
            Json::from_u64(args.contrastive_records.len() as u64),
        ),
        ("protect_records_used".into(), Json::from_u64(protect_records_used as u64)),
        (
            "protect_records_total".into(),
            Json::from_u64(args.protect_records.as_ref().map_or(0, Vec::len) as u64),
        ),
        ("domain_buckets_evaluated".into(), domain_buckets_json),
        (
            "min_domain_consistency".into(),
            eff_min_domain_consistency
                .and_then(Json::from_f64)
                .unwrap_or(Json::Null),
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
    )?;
    if let Some(sp) = args.session_state.as_deref()
        && accepted_any
        && session.open_snapshots() == 0
    {
        session.save_state_with_active_inputs(&model, sp, &active_inputs)?;
    }
    Ok(())
}
