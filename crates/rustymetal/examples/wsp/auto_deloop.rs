//! Deterministic `rustymetal wsp auto-deloop` pipeline: greedy rollouts -> loop detection &
//! contrastive mining -> chunked or 48-slot Inkling 2 probes -> T0 `f64` differential locate ->
//! transactional `WeightEditSession` alpha sweep within hard forward budget -> guard checks ->
//! `edits.json` and optional `--save-checkpoint` / `--save-gguf`.

use super::common::{
    Budget, bounded_positions, eval_kl_and_nlls, eval_mean_nll, export_edited_outputs,
    extract_router_sparse, is_gguf_path, load_wsp_model, mean_vec_f64, physical_num_layers,
    resolve_target_and_top_cols, scoped_detach_for_target, select_target_layer,
};
use super::inkling2_driver::{build_inkling2_candidates, sweep_inkling2_candidates};
use super::{AutoDeloopArgs, EditKind, TargetKind};
use rustymetal::json::{self, Json};
use rustymetal::nn::Mixer;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget,
    LoopConfig, LoopReport, MineConfig, Rollout, RouterDriftConfig, TensorTarget,
    WeightEditSession, base_nll_drift_from_slices_t0, check_kl_guard_t0, check_loop_rate_guard,
    check_ppl_guard_t0, detect_loop, locate_attention_heads_differential, locate_down_proj_columns,
    locate_moe_expert_columns, mine_contrastive_spans, moe_router_drift_t0,
};
use rustymetal::{Dtype, Error, Result};
use std::path::Path;

const GEMMA4_ALPHAS: &[f32] = &[0.7, 1.0, 1.3, 1.6, 2.0];
const PRENORM_ALPHAS: &[f32] = &[1.0, 2.0, 4.0, 6.0];
const SCALE_GRID: &[f32] = &[0.5, 0.25, 0.0];

fn load_prompt_lines(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let lines: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if lines.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "prompts file {} has no non-empty lines",
            path.display()
        )));
    }
    Ok(lines)
}

pub fn run(args: &AutoDeloopArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let prompt_strs = load_prompt_lines(&args.prompts)?;
    if let Some(ckpt_dir) = &args.save_checkpoint {
        if is_gguf_path(&args.model) {
            return Err(Error::InvalidArgument(
                "--save-checkpoint requires a safetensors directory --model input".into(),
            ));
        }
        let _ = rustymetal::finetune::export::check_patched_export_dirs(&args.model, ckpt_dir)?;
    }

    let (mut model, tok_opt) = load_wsp_model(&args.model, args.device, true, offload)?;
    let tok = tok_opt.ok_or_else(|| Error::Internal("missing tokenizer".into()))?;
    let num_layers = physical_num_layers(&model);
    if args.layer_chunk == 0 || args.layer_chunk > num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer-chunk {} must be in 1..={num_layers}",
            args.layer_chunk
        )));
    }
    let (eff_target, eff_top_cols) =
        resolve_target_and_top_cols(&model, args.target, args.top_cols)?;
    let target_layer = select_target_layer(&model, eff_target);
    let _ = scoped_detach_for_target(&mut model, target_layer, eff_target)?;

    let prompt_ids: Vec<Vec<u32>> = prompt_strs
        .iter()
        .map(|s| tok.encode(s, true))
        .collect::<Result<_>>()?;
    let corpus_ids: Option<Vec<u32>> = match &args.corpus {
        Some(p) => {
            let txt = std::fs::read_to_string(p)
                .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            let ids = tok.encode(&txt, false)?;
            if ids.len() >= 2 { Some(ids) } else { None }
        }
        None => None,
    };

    let mut budget = Budget::new(args.budget);
    let loop_cfg = LoopConfig::default();

    // 1. Baseline greedy rollouts & loop detection.
    let mut base_rollouts = Vec::with_capacity(prompt_ids.len());
    let mut base_reports: Vec<LoopReport> = Vec::with_capacity(prompt_ids.len());
    for pr in &prompt_ids {
        let generated = model.generate_greedy(pr, args.max_new_tokens, &[], |_| {})?;
        let rep = detect_loop(&generated, Some(args.max_new_tokens), &loop_cfg)?;
        base_reports.push(rep.clone());
        base_rollouts.push(Rollout {
            tokens: generated,
            text: String::new(),
            report: rep,
        });
    }
    let base_loop_count = base_reports.iter().filter(|r| r.repetition_loop).count();

    // Baseline KL reference logits + early/late per-token NLLs on first rollout sequence.
    let kl_seq = base_rollouts[0].tokens.clone();
    let kl_pos = prompt_ids[0].len().saturating_sub(1);
    let (base_logits, base_seq_nlls) = eval_kl_and_nlls(&model, &kl_seq, kl_pos)?;
    let base_ppl_nll = match &corpus_ids {
        Some(c) => Some(eval_mean_nll(&model, c)?),
        None => None,
    };

    let mut session = WeightEditSession::new(&model)?;
    if eff_target == TargetKind::Moe {
        session.set_allow_routed_experts(true);
    }
    let mut last_kl = 0.0_f64;
    let mut last_ppl_rel: Option<f64> = None;
    let mut last_nll_drift: Option<f64> = None;
    let mut last_router_passed: Option<bool> = None;
    let mut accepted_any = false;
    let mut final_loop_count = base_loop_count;

    // 2. Mine contrastive spans and run chunked or 48-slot Inkling 2 probes + candidate search.
    let mine_cfg = MineConfig { include_clean_prefixes: true, ..MineConfig::default() };
    if let Ok(mined) = mine_contrastive_spans(&base_rollouts, &mine_cfg)
        && let (Some(neg_span), Some(pos_span)) =
            (mined.loop_onset_spans.first(), mined.clean_spans.first())
        && budget.used < budget.max
    {
        let neg_seq = &base_rollouts[neg_span.rollout_idx].tokens;
        let pos_seq = &base_rollouts[pos_span.rollout_idx].tokens;
        let neg_pos = bounded_positions(neg_span.start, neg_span.end);
        let pos_pos = bounded_positions(pos_span.start, pos_span.end);

        if model.inkling2.is_some() {
            if let Some(build) = build_inkling2_candidates(
                &model,
                &session,
                neg_seq,
                &neg_pos,
                pos_seq,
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
                    build.candidates,
                    &kl_seq,
                    kl_pos,
                    &base_logits,
                    &base_seq_nlls,
                    &build.router_anchors,
                    build.probe_target,
                    corpus_ids.as_deref(),
                    base_ppl_nll,
                    args.max_kl,
                    args.max_kl,
                    None,
                    &mut budget,
                    |m, b| {
                        if !b.take(prompt_ids.len()) {
                            return Ok(None);
                        }
                        let mut edit_reports = Vec::with_capacity(prompt_ids.len());
                        for pr in &prompt_ids {
                            let generated = m.generate_greedy(pr, args.max_new_tokens, &[], |_| {})?;
                            edit_reports.push(detect_loop(
                                &generated,
                                Some(args.max_new_tokens),
                                &loop_cfg,
                            )?);
                        }
                        let lr_rep = check_loop_rate_guard(&base_reports, &edit_reports)?;
                        if lr_rep.passed {
                            final_loop_count = lr_rep.edited_loop_count;
                        }
                        Ok(Some(lr_rep.passed))
                    },
                )?;
                last_kl = outcome.last_kl;
                last_ppl_rel = outcome.last_ppl_rel;
                last_nll_drift = outcome.last_nll_drift;
                last_router_passed = outcome.last_router_passed;
                accepted_any = outcome.accepted_any;
            }
        } else if !neg_pos.is_empty() && !pos_pos.is_empty() && budget.take(4) {
            let hid_neg = model.hidden_states_at(neg_seq, &[target_layer])?;
            let hid_pos = model.hidden_states_at(pos_seq, &[target_layer])?;
            let neg_vals = hid_neg[0].try_astype(Dtype::F32)?.to_vec()?;
            let pos_vals = hid_pos[0].try_astype(Dtype::F32)?.to_vec()?;
            let d = model.config.hidden_size;
            let mut mean_neg_res = vec![0.0_f64; d];
            let mut mean_pos_res = vec![0.0_f64; d];
            for &p in &neg_pos {
                let row = &neg_vals[p * d..(p + 1) * d];
                for (dst, &v) in mean_neg_res.iter_mut().zip(row) {
                    *dst += f64::from(v);
                }
            }
            for &p in &pos_pos {
                let row = &pos_vals[p * d..(p + 1) * d];
                for (dst, &v) in mean_pos_res.iter_mut().zip(row) {
                    *dst += f64::from(v);
                }
            }
            let inv_neg = 1.0_f64 / (neg_pos.len() as f64);
            let inv_pos = 1.0_f64 / (pos_pos.len() as f64);
            let d_raw: Vec<f64> = mean_neg_res
                .iter()
                .zip(&mean_pos_res)
                .map(|(&n, &p)| n * inv_neg - p * inv_pos)
                .collect();

            let neg_taps = rustymetal::wsp::probe_mlp_activations(&model, neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
            let pos_taps = rustymetal::wsp::probe_mlp_activations(&model, pos_seq, &[target_layer], Some(&pos_pos), args.layer_chunk)?;
            let base_router_seq = extract_router_sparse(&neg_taps[0])?;

            let mut candidates: Vec<(TensorTarget, Vec<f64>, EditOp)> = Vec::new();
            let alphas: &[f32] = match args.edit_kind {
                EditKind::Scale => SCALE_GRID,
                EditKind::Project => {
                    if model.gemma4.is_some() {
                        GEMMA4_ALPHAS
                    } else {
                        PRENORM_ALPHAS
                    }
                }
            };

            match eff_target {
                TargetKind::Dense | TargetKind::Auto => {
                    if let Ok(d_unit) = session.project_candidate(target_layer, TensorTarget::SharedDown, &d_raw) {
                        let (neg_m, pos_m) = match (&neg_taps[0].kind, &pos_taps[0].kind) {
                            (MlpActivationKind::Dense { act: a }, MlpActivationKind::Dense { act: b })
                            | (
                                MlpActivationKind::Gemma4Parallel { dense_act: a, .. },
                                MlpActivationKind::Gemma4Parallel { dense_act: b, .. },
                            ) => (Some(mean_vec_f64(a)?), Some(mean_vec_f64(b)?)),
                            _ => (None, None),
                        };
                        let scored = locate_down_proj_columns(
                            &model,
                            target_layer,
                            ColumnTarget::DenseMlp,
                            &d_unit,
                            neg_m.as_deref(),
                            pos_m.as_deref(),
                            eff_top_cols,
                        )?;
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
                }
                TargetKind::Attention => {
                    if matches!(model.layers[target_layer].mixer, Mixer::Attention(_))
                        && let Ok(d_unit) = session.project_candidate(target_layer, TensorTarget::AttnOut, &d_raw)
                        && budget.take(2)
                    {
                        let neg_at = model.attention_o_inputs_at(neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
                        let pos_at = model.attention_o_inputs_at(pos_seq, &[target_layer], Some(&pos_pos), args.layer_chunk)?;
                        if let (Some(nt), Some(pt)) = (neg_at.first().and_then(Option::as_ref), pos_at.first().and_then(Option::as_ref)) {
                            let heads = locate_attention_heads_differential(&model, target_layer, &d_unit, nt, pt, 1)?;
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
                }
                TargetKind::Moe => {
                    let exp_target = if model.gemma4.is_some() {
                        ExpertTarget::Gemma4MoeDown
                    } else {
                        ExpertTarget::MoeDown
                    };
                    let d_loc = session
                        .project_candidate(target_layer, TensorTarget::SharedDown, &d_raw)
                        .unwrap_or_else(|_| d_raw.clone());
                    if let Ok(scored) = locate_moe_expert_columns(
                        &model,
                        target_layer,
                        exp_target,
                        &d_loc,
                        &neg_taps[0],
                        &pos_taps[0],
                        eff_top_cols,
                    ) && let Some(top) = scored.first()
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
            }

            // 3. Evaluate candidate edits within hard forward budget.
            for (ttarget, d_unit, op) in candidates {
                if !budget.take(1) {
                    break;
                }
                session.snapshot();
                if session.apply(&mut model, &op).is_err() {
                    let _ = session.rollback(&mut model);
                    continue;
                }

                let (edit_logits, edit_seq_nlls) = eval_kl_and_nlls(&model, &kl_seq, kl_pos)?;
                let kl_rep = check_kl_guard_t0(&base_logits, &edit_logits, args.max_kl)?;
                last_kl = kl_rep.kl;
                let nll_drift_ok = if base_seq_nlls.len() >= 2 && edit_seq_nlls.len() == base_seq_nlls.len() {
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
                    let new_taps = rustymetal::wsp::probe_mlp_activations(&model, neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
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

                if !budget.take(prompt_ids.len()) {
                    session.rollback(&mut model)?;
                    break;
                }
                let mut edit_reports = Vec::with_capacity(prompt_ids.len());
                for pr in &prompt_ids {
                    let generated = model.generate_greedy(pr, args.max_new_tokens, &[], |_| {})?;
                    edit_reports.push(detect_loop(&generated, Some(args.max_new_tokens), &loop_cfg)?);
                }
                let lr_rep = check_loop_rate_guard(&base_reports, &edit_reports)?;

                if lr_rep.passed {
                    let _ = session.commit_direction(target_layer, ttarget, &d_unit);
                    session.commit();
                    accepted_any = true;
                    final_loop_count = lr_rep.edited_loop_count;
                    break;
                } else {
                    session.rollback(&mut model)?;
                }
            }
        }
    }

    // 4. Write deterministic edits.json (`schema_version: 2`) and optional patched checkpoint/GGUF.
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let session_doc = json::parse(&session.edits_json())?;
    let top_ops = session_doc.get("ops").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(2)),
        ("model".into(), Json::String(args.model.display().to_string())),
        ("seed".into(), Json::from_u64(args.seed)),
        ("budget".into(), Json::from_u64(args.budget as u64)),
        ("forwards_used".into(), Json::from_u64(budget.used as u64)),
        ("top_cols".into(), Json::from_u64(eff_top_cols as u64)),
        ("max_kl".into(), Json::from_f64(args.max_kl).unwrap_or(Json::Null)),
        ("max_nll_drift".into(), Json::from_f64(DEFAULT_MAX_NLL_DRIFT).unwrap_or(Json::Null)),
        ("baseline_loop_count".into(), Json::from_u64(base_loop_count as u64)),
        ("final_loop_count".into(), Json::from_u64(final_loop_count as u64)),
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
        ("ops".into(), top_ops),
        ("session".into(), session_doc),
    ]);
    let out_path = args.out_dir.join("edits.json");
    let mut inputs = vec![args.model.as_path(), args.prompts.as_path()];
    inputs.extend(offload.ple_shards());
    rustymetal::wsp::write_atomic_file(&out_path, "edits", out_doc.to_json().as_bytes(), &inputs)?;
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
