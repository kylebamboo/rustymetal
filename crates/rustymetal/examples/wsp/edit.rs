//! Deterministic `rustymetal wsp edit` pipeline for general non-loop behaviors (`--contrastive-spans`
//! and optional `--protect-spans`): labeled span mining, optional protected FFN direction seeding,
//! chunked pre-MLP / MLP-activation or 48-slot Inkling 2 probes, MGS basis projection, T0 `f64`
//! differential locate, transactional `WeightEditSession` sweep under T0 KL/NLL/PPL/router guards,
//! `edits.json` v2, and optional `--save-checkpoint` / `--save-gguf`.

use super::common::{
    Budget, bounded_positions, effective_vocab_size, eval_kl_and_nlls, eval_mean_nll,
    cap_model_pool, check_edit_header, contrastive_probe_coverage, export_edited_outputs, extract_router_sparse, is_gguf_path, mean_vec_f64, open_wsp_model,
    physical_num_layers, resolve_target_and_top_cols, resolve_target_layer,
    scoped_detach_for_target,
};
use super::edit_nullspace::{
    build_regime1_low_rank_op, kv_probe_coverage, mine_residual_direction_t0, run_kv_axioms_edit,
    validate_token_vocab,
};
use super::edit_preflight::{check_looped_layer_preflight, check_probe_budget};
use super::inkling2_driver::{
    build_inkling2_candidates_multirecord,
    seed_inkling2_protect_multirecord, sweep_inkling2_candidates,
};
use super::w0_guards::{
    DualGuardMetrics, build_edit_report_json, capture_w0_baseline_if_prior,
    check_dual_kl_and_nll, check_dual_moe_router, check_dual_ppl, has_prior_edits, layer_has_moe_router,
};
use super::{EditArgs, EditKind, TargetKind};
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::nn::{FeedForward, Mixer};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::miner::{tokenize_contrastive_text_pairs, tokenize_default_protect_spans};
use rustymetal::wsp::{
    CANONICAL_DOMAIN_BUCKETS, ColumnTarget, CovCacheReader, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE,
    DEFAULT_MIN_DOMAIN_CONSISTENCY, EditOp, ExpertTarget, RouterDriftConfig, TensorTarget,
    WeightEditSession, locate_down_proj_columns,
    locate_moe_expert_columns, select_round_robin_bucket_indices, validate_domain_buckets,
};
use rustymetal::{Error, Result};

const PROJECT_ALPHAS_GEMMA4: &[f32] = &[1.0, 0.7, 1.3, 0.5, 0.25, 0.1];
const PROJECT_ALPHAS_PRENORM: &[f32] = &[1.0, 0.7, 0.5, 0.25, 0.1];
const SCALE_GRID: &[f32] = &[0.5, 0.75, 0.25, 0.0];

pub fn run(args: &mut EditArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    if let Some(ckpt_dir) = &args.save_checkpoint {
        if is_gguf_path(&args.model) {
            return Err(Error::InvalidArgument(
                "--save-checkpoint requires a safetensors directory --model input".into(),
            ));
        }
        let _ = check_patched_export_dirs(&args.model, ckpt_dir)?;
    }

    check_edit_header(args, offload)?;
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let need_tok = args.corpus.is_some() || args.contrastive_pairs.is_some();
    super::common::check_gguf_wsp_patch(&args.model, args.wsp_patch.as_deref(), offload);
    let (mut model, tok_opt) = open_wsp_model(&args.model, args.device, need_tok, offload)?;
    let num_layers = physical_num_layers(&model);
    let loop_spans = model.looped_layer_spans();
    let full_stack_loop = loop_spans.iter().any(|s| s.start == 0 && s.end_excl == num_layers);
    if full_stack_loop
        && let Some(warning) = check_looped_layer_preflight(
            &loop_spans, args.layer.unwrap_or(num_layers / 2), num_layers, args.allow_looped_layer,
        )?
    {
        eprintln!("{warning}");
    }
    rustymetal::wsp::check_wsp_supported(&model)?;
    if args.save_gguf.is_some() && model.qwen4.is_some() {
        return Err(Error::Unsupported("wsp: merged Qwen4 GGUF export is not supported".into()));
    }
    if model.inkling2.is_none() && args.has_domain_buckets {
        return Err(Error::Unsupported(
            "wsp edit: domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models".into(),
        ));
    }
    if let Some(pairs_path) = &args.contrastive_pairs {
        let tok = tok_opt.as_ref().ok_or_else(|| {
            Error::Unsupported("wsp edit: --contrastive-pairs requires a model tokenizer".into())
        })?;
        args.contrastive_records =
            tokenize_contrastive_text_pairs(&args.contrastive_text_pairs, tok, pairs_path)?;
        if args.protect_spans.is_none() && !args.no_default_protect_spans {
            args.protect_records = Some(tokenize_default_protect_spans(tok)?);
        }
    }
    if args.layer_chunk == 0 || args.layer_chunk > num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer-chunk {} must be in 1..={num_layers}",
            args.layer_chunk
        )));
    }
    let (eff_target, eff_top_cols) =
        resolve_target_and_top_cols(&model, args.target, args.top_cols)?;
    let target_layer = resolve_target_layer(&model, args.layer, eff_target)?;
    if !full_stack_loop
        && let Some(warning) = check_looped_layer_preflight(
            &loop_spans, target_layer, num_layers, args.allow_looped_layer,
        )?
    {
        eprintln!("{warning}");
    }

    let v_eff = effective_vocab_size(&model);
    validate_token_vocab(&args.contrastive_records, v_eff)?;
    if let Some(prot) = &args.protect_records {
        validate_token_vocab(prot, v_eff)?;
    }

    let out_path = args.out_dir.join("edits.json");
    let mut active_inputs = vec![out_path.as_path(), args.model.as_path()];
    active_inputs.extend(offload.ple_shards());
    if let Some(p) = &args.contrastive_spans {
        active_inputs.push(p.as_path());
    }
    if let Some(p) = &args.contrastive_pairs {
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

    let corpus_ids: Option<Vec<u32>> = match (&args.corpus, &tok_opt) {
        (Some(p), Some(tok)) => {
            let txt = std::fs::read_to_string(p)
                .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            let ids = tok.encode(&txt, false)?;
            if ids.len() >= 2 { Some(ids) } else { None }
        }
        _ => None,
    };

    let coverage = if args.kv_axiom_records.is_empty() {
        contrastive_probe_coverage(
            args, model.inkling2.is_some(), model.qwen4.is_some(),
            layer_has_moe_router(&model, target_layer), eff_target == TargetKind::Attention,
            corpus_ids.is_some(),
        )?
    } else {
        kv_probe_coverage(
            &args.kv_axiom_records, args.budget, has_prior_edits(args), corpus_ids.is_some(),
            |layer| layer_has_moe_router(&model, layer),
        )
    };
    check_probe_budget(args.budget, &coverage, args.strict_budget, |warning| eprintln!("{warning}"))?;
    let inkling2_indices = if model.inkling2.is_some() && args.kv_axiom_records.is_empty() {
        let (kept, total) = (coverage.edit, args.contrastive_records.len());
        if kept < total {
            eprintln!(
                "warning: wsp edit: --budget {} capped contrastive probing to {kept}/{total} records (pass --budget >= {} for full sweep)",
                args.budget, coverage.min_required,
            );
        }
        let indices = if args.has_domain_buckets && kept < total {
            if kept == 0 {
                return Err(Error::InvalidArgument(format!(
                    "wsp edit: domain consistency requires all 5 canonical buckets, missing {}",
                    CANONICAL_DOMAIN_BUCKETS.join(", "),
                )));
            }
            let buckets: Vec<_> = args.contrastive_records.iter().map(|r| r.domain_bucket.as_deref()).collect();
            let indices = select_round_robin_bucket_indices(&buckets, kept)?;
            let _ = validate_domain_buckets(&indices.iter().map(|&i| buckets[i]).collect::<Vec<_>>())?;
            indices
        } else {
            (0..kept).collect()
        };
        Some(indices)
    } else {
        None
    };
    cap_model_pool(args.device);
    let _ = scoped_detach_for_target(&mut model, target_layer, eff_target)?;
    if !args.kv_axiom_records.is_empty() {
        let mut kv_layers: Vec<usize> = args
            .kv_axiom_records
            .iter()
            .map(|r| r.layer)
            .filter(|&l| l < num_layers)
            .collect();
        kv_layers.sort_unstable();
        kv_layers.dedup();
        if !kv_layers.is_empty() {
            let _ = rustymetal::wsp::detach_mapped_float_wsp_targets_for(
                &mut model,
                Some(&kv_layers),
                false,
                true,
            )?;
        }
    }

    let mut budget = Budget::new(args.budget);
    let w0_baseline = capture_w0_baseline_if_prior(
        &model,
        args,
        target_layer,
        corpus_ids.as_deref(),
        &mut budget,
    )?;

    let allow_routed = args.routed_experts_only || args.allow_routed_experts
        || eff_target == TargetKind::Moe
        || args.kv_axiom_records.iter().any(|r| r.expert.is_some());
    let mut session = if let Some(patch_path) = args.wsp_patch.as_deref() {
        if args.routed_experts_only {
            rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut model, &args.model, patch_path)?;
        } else {
            rustymetal::wsp::patch::apply_wsp_patch_file_with_routed_experts(
                &mut model, &args.model, patch_path, allow_routed,
            )?;
        }
        WeightEditSession::new(&model)?
    } else if let Some(sp) = args.session_state.as_deref()
        && sp.exists()
    {
        if args.routed_experts_only {
            WeightEditSession::load_routed_experts_only_state(&mut model, sp)?
        } else {
            WeightEditSession::load_state_with_routed_experts(&mut model, sp, allow_routed)?
        }
    } else {
        WeightEditSession::new(&model)?
    };
    if allow_routed {
        session.set_allow_routed_experts(true);
    }

    session.set_routed_experts_only(args.routed_experts_only);
    let mut protected_seeded = 0usize;
    let mut protect_records_used = 0usize;
    let mut contrastive_records_used = 0usize;
    let mut metrics = DualGuardMetrics::default();

    let eff_min_domain_consistency = if args.has_domain_buckets {
        Some(args.min_domain_consistency.unwrap_or(DEFAULT_MIN_DOMAIN_CONSISTENCY))
    } else {
        None
    };

    if w0_baseline.is_incomplete() {
        // Budget exhausted before stock W0 baseline capture completed; do not mutate session.
    } else if !args.kv_axiom_records.is_empty() {
        let cov_p = args
            .load_cov
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("--kv-axioms requires --load-cov <path.cov>".into()))?;
        metrics = run_kv_axioms_edit(
            &mut model,
            &mut session,
            cov_p,
            &args.kv_axiom_records,
            &args.nullspace_hp,
            args.dense_nullspace,
            eff_top_cols,
            args.max_kl,
            args.max_cum_kl,
            DEFAULT_MAX_NLL_DRIFT,
            corpus_ids.as_deref(),
            w0_baseline.kv_axioms(),
            &mut budget,
        )?;
    } else if coverage.edit == 0 {
        // The complete probe and verification sequence for even one pair cannot fit.
    } else if let Some(selected_indices) = inkling2_indices {
        let ref_rec = &args.contrastive_records[0];
        let kl_anchor = ref_rec.kl_anchor();
        let (base_logits, base_seq_nlls) =
            eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
        let _ = budget.take(1);
        let base_ppl_nll = match &corpus_ids {
            Some(c) if budget.take(1) => Some(eval_mean_nll(&model, c)?),
            _ => None,
        };
        if let Some(prot_recs) = &args.protect_records && coverage.protect > 0 {
            (protected_seeded, protect_records_used) = seed_inkling2_protect_multirecord(
                &model, &mut session, prot_recs, coverage.protect, target_layer, eff_target, &mut budget,
            )?;
        }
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
            metrics = sweep_inkling2_candidates(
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
                args.max_cum_kl,
                w0_baseline.contrastive(),
                &mut budget,
                |_, _| Ok(Some(true)),
            )?;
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
        if let Some(prot_recs) = &args.protect_records && coverage.protect > 0 {
            let (d_opt, p_used) =
                mine_residual_direction_t0(&model, prot_recs, target_layer, &mut budget, coverage.protect, Some(eff_target))?;
            protect_records_used = p_used;
            if let Some(d_prot) = d_opt {
                session.seed_protected_ffn_direction(target_layer, &d_prot)?;
                protected_seeded += 1;
            }
        }

        // 2. Mine contrastive residual direction & activation taps on primary span within budget.
        let (d_raw_opt, c_used) = mine_residual_direction_t0(
            &model,
            &args.contrastive_records,
            target_layer,
            &mut budget,
            coverage.edit,
            None,
        )?;
        contrastive_records_used = c_used;
        if let Some(mut d_raw) = d_raw_opt
            && budget.take(if model.qwen4.is_some() && eff_target != TargetKind::Attention { 4 } else { 2 })
        {
            let neg_pos = bounded_positions(ref_rec.neg_span.0, ref_rec.neg_span.1);
            let pos_pos = bounded_positions(ref_rec.pos_span.0, ref_rec.pos_span.1);
            let neg_taps = rustymetal::wsp::probe_mlp_activations(&model,
                ref_rec.neg_tokens(),
                &[target_layer],
                Some(&neg_pos),
                args.layer_chunk,
            )?;
            let pos_taps = rustymetal::wsp::probe_mlp_activations(&model,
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
                let scored = if model.qwen4.is_some() {
                    let neg = rustymetal::qwen4::probe_ffn_pullback(
                        &model, ref_rec.neg_tokens(), target_layer, &neg_pos, &d_raw,
                    )?;
                    let pos = rustymetal::qwen4::probe_ffn_pullback(
                        &model, ref_rec.pos_tokens(), target_layer, &pos_pos, &d_raw,
                    )?;
                    d_raw = mean_vec_f64(&neg)?.into_iter().zip(mean_vec_f64(&pos)?)
                        .map(|(a, b)| (a + b) * 0.5).collect();
                    let mut ranked = Vec::new();
                    let experts = model.config.moe.as_ref().map_or(0, |m| m.num_experts);
                    for e in 0..experts {
                        ranked.extend(rustymetal::wsp::locate_qwen4_expert_columns(
                            &model, target_layer, e, (&neg_taps[0], &neg), (&pos_taps[0], &pos), eff_top_cols,
                        )?);
                    }
                    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| (a.expert, a.col).cmp(&(b.expert, b.col))));
                    ranked.truncate(eff_top_cols);
                    Some(ranked)
                } else {
                    session.project_candidate(target_layer, TensorTarget::SharedDown, &d_raw).ok()
                        .and_then(|d_loc| locate_moe_expert_columns(
                            &model, target_layer, exp_target, &d_loc, &neg_taps[0], &pos_taps[0], eff_top_cols,
                        ).ok())
                };
                if let Some(scored) = scored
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
                                    &d_raw,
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
                if model.qwen4.is_some() {
                    let neg = rustymetal::qwen4::probe_ffn_pullback(
                        &model, ref_rec.neg_tokens(), target_layer, &neg_pos, &d_raw,
                    )?;
                    let pos = rustymetal::qwen4::probe_ffn_pullback(
                        &model, ref_rec.pos_tokens(), target_layer, &pos_pos, &d_raw,
                    )?;
                    d_raw = mean_vec_f64(&neg)?.into_iter().zip(mean_vec_f64(&pos)?)
                        .map(|(a, b)| (a + b) * 0.5).collect();
                }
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
                                    &d_raw,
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
                && budget.take(2)
            {
                let best = super::common::locate_attention_edit(
                    &model, &session, target_layer, &d_raw,
                    (ref_rec.neg_tokens(), &neg_pos), (ref_rec.pos_tokens(), &pos_pos), args.layer_chunk,
                )?;
                if let Some((head, d_unit)) = best {
                    for &s in SCALE_GRID {
                        candidates.push((
                            TensorTarget::AttnOut,
                            d_unit.clone(),
                            EditOp::ScaleAttentionHead { layer: target_layer, head, scale: s },
                        ));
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
                let kl_chk = check_dual_kl_and_nll(
                    &base_logits,
                    &base_seq_nlls,
                    w0_baseline
                        .contrastive()
                        .map(|w| (w.logits.as_slice(), w.seq_nlls.as_slice())),
                    &edit_logits,
                    &edit_seq_nlls,
                    args.max_kl,
                    args.max_cum_kl,
                    DEFAULT_MAX_NLL_DRIFT,
                )?;
                kl_chk.record_into(&mut metrics);
                if !kl_chk.passed {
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
                    if !check_dual_ppl(
                        bnll,
                        w0_baseline.contrastive().and_then(|w| w.ppl_nll),
                        enll,
                        DEFAULT_MAX_PPL_REL_CHANGE,
                        &mut metrics,
                    )? {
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
                    let new_taps = rustymetal::wsp::probe_mlp_activations(&model,
                        ref_rec.neg_tokens(),
                        &[target_layer],
                        Some(&neg_pos),
                        args.layer_chunk,
                    )?;
                    if let Some(new_r) = extract_router_sparse(&new_taps[0])? {
                        let w0_r = match w0_baseline.contrastive() {
                            Some(w0_base) => Some(w0_base.moe_router.as_ref().ok_or_else(|| {
                                Error::Internal("wsp edit: missing W0 MoE router baseline".into())
                            })?),
                            None => None,
                        };
                        let (step_ok, cum_ok) = check_dual_moe_router(
                            base_r,
                            w0_r,
                            &new_r,
                            &RouterDriftConfig::default(),
                        )?;
                        metrics.last_router_passed = Some(step_ok);
                        metrics.last_cum_router_passed = Some(cum_ok);
                        if !step_ok || !cum_ok {
                            session.rollback(&mut model)?;
                            rustymetal::alloc::clear_cache();
                            continue;
                        }
                    }
                }

                let _ = session.commit_direction(target_layer, ttarget, &d_unit);
                session.commit();
                metrics.accepted_any = true;
                break;
            }
        }
    }

    // 4. Write deterministic schema_version 2 `edits.json` and optional patched checkpoint/GGUF.
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let out_doc = build_edit_report_json(
        args,
        &session,
        target_layer,
        contrastive_records_used,
        protect_records_used,
        eff_min_domain_consistency,
        protected_seeded,
        budget.used,
        eff_top_cols,
        &metrics,
    )?;
    let mut report_inputs = active_inputs[1..].to_vec();
    report_inputs.extend(args.session_state.as_deref());
    rustymetal::wsp::write_atomic_file(&out_path, "edits", out_doc.to_json().as_bytes(), &report_inputs)?;
    export_edited_outputs(
        &model,
        &session,
        &args.model,
        &out_path,
        args.save_checkpoint.as_deref(),
        args.save_gguf.as_deref(),
        args.copy_shards,
        metrics.accepted_any,
    )?;
    if let Some(sp) = args.session_state.as_deref()
        && metrics.accepted_any
        && session.open_snapshots() == 0
    {
        session.save_state_with_active_inputs(&model, sp, &active_inputs)?;
    }
    Ok(())
}
