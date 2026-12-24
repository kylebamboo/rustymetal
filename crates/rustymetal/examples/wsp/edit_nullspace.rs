//! Null-space (`--load-cov`) Regime-1 and Regime-2 (`--kv-axioms`) edit drivers for `wsp edit`.

use super::common::{
    Budget, SparseRouterSeq, bounded_positions, eval_kl_and_nlls, eval_mean_nll,
    extract_router_sparse,
};
use super::w0_guards::{
    DualGuardMetrics, W0KvAxiomsBaseline, capture_fresh_w0_kv_axioms_baseline,
    capture_kv_axioms_kl_baselines, check_dual_kl_and_nll, check_dual_moe_router, check_dual_ppl,
    preflight_kv_axioms, refresh_kv_axioms_step_baselines,
};
use super::TargetKind;
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::miner::{LabeledContrastiveSpan, mine_labeled_contrastive_spans};
use rustymetal::wsp::{
    ColumnTarget, CovCacheReader, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget, KvAxiomRecord,
    MAX_LOW_RANK, MineConfig, NullSpaceHyperparams, RouterDriftConfig, TargetKey, TensorTarget,
    WeightEditSession, prepare_and_factor_c0_t0, regime1_pullback_dir_t0, solve_regime1_t0,
    solve_regime2_woodbury_t0,
};
use rustymetal::{Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub fn validate_token_vocab(records: &[LabeledContrastiveSpan], vocab_size: usize) -> Result<()> {
    for rec in records {
        for &tok in rec.neg_tokens() {
            if (tok as usize) >= vocab_size {
                return Err(Error::InvalidArgument(format!(
                    "token id {tok} out of range for vocab_size {vocab_size}"
                )));
            }
        }
        if let Some(pos_toks) = &rec.pos_tokens {
            for &tok in pos_toks {
                if (tok as usize) >= vocab_size {
                    return Err(Error::InvalidArgument(format!(
                        "token id {tok} out of range for vocab_size {vocab_size}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Mine `mean(h_neg) - mean(h_pos)` at `target_layer` across up to `max_records` labeled records.
pub fn mine_residual_direction_t0(
    model: &LlamaModel,
    records: &[LabeledContrastiveSpan],
    target_layer: usize,
    budget: &mut Budget,
    max_records: usize,
) -> Result<(Option<Vec<f64>>, usize)> {
    let mined = mine_labeled_contrastive_spans(records, &MineConfig::default())?;
    let d = model.config.hidden_size;
    let mut sum_neg = vec![0.0_f64; d];
    let mut sum_pos = vec![0.0_f64; d];
    let (mut n_neg, mut n_pos) = (0usize, 0usize);
    let mut used = 0usize;

    for rq in mined.queries.iter().take(max_records.max(1)) {
        let rec = &records[rq.rollout_idx];
        let cost = if rec.is_paired() { 2 } else { 1 };
        if !budget.take(cost) {
            break;
        }
        let hid_neg = model.hidden_states_at(rec.neg_tokens(), &[target_layer])?;
        let neg_vals = hid_neg[0].try_astype(Dtype::F32)?.to_vec()?;
        for p in bounded_positions(rec.neg_span.0, rec.neg_span.1) {
            let row = &neg_vals[p * d..(p + 1) * d];
            for (dst, &v) in sum_neg.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
            n_neg += 1;
        }
        let pos_vals = if rec.is_paired() {
            let hid_pos = model.hidden_states_at(rec.pos_tokens(), &[target_layer])?;
            hid_pos[0].try_astype(Dtype::F32)?.to_vec()?
        } else {
            neg_vals
        };
        for p in bounded_positions(rec.pos_span.0, rec.pos_span.1) {
            let row = &pos_vals[p * d..(p + 1) * d];
            for (dst, &v) in sum_pos.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
            n_pos += 1;
        }
        used += 1;
    }
    if n_neg == 0 || n_pos == 0 {
        return Ok((None, used));
    }
    let inv_neg = 1.0_f64 / (n_neg as f64);
    let inv_pos = 1.0_f64 / (n_pos as f64);
    Ok((
        Some(
            sum_neg
                .iter()
                .zip(&sum_pos)
                .map(|(&n, &p)| n * inv_neg - p * inv_pos)
                .collect(),
        ),
        used,
    ))
}

pub type NullSpaceOutcome = DualGuardMetrics;

fn read_weight_f32_dense(model: &LlamaModel, layer: usize) -> Result<(Vec<f32>, usize, usize)> {
    let FeedForward::Dense(mlp) = &model.layers[layer].mlp else {
        return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Dense")));
    };
    let Linear::Dense { w, .. } = &mlp.down else {
        return Err(Error::Unsupported(format!("layer {layer} down_proj is not Linear::Dense")));
    };
    let &[rows, cols] = w.shape() else {
        return Err(Error::Internal("expected 2-D down_proj weight".into()));
    };
    let vals = w.try_astype(Dtype::F32)?.to_vec()?;
    Ok((vals, rows, cols))
}

fn read_weight_f32_expert(
    model: &LlamaModel,
    layer: usize,
    expert: usize,
) -> Result<(Vec<f32>, usize, usize, ExpertTarget, &'static str)> {
    if let Some(g4) = &model.gemma4 {
        let gl = g4.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range ({})", g4.layers.len()))
        })?;
        let Some(moe) = &gl.moe else {
            return Err(Error::InvalidArgument(format!("Gemma 4 layer {layer} has no MoE branch")));
        };
        let Experts::Dense { w } = &moe.down_exps else {
            return Err(Error::Unsupported(format!(
                "Gemma 4 layer {layer} down_exps is not Experts::Dense"
            )));
        };
        let &[num_e, rows, cols] = w.shape() else {
            return Err(Error::Internal("expected 3-D expert down weight".into()));
        };
        if expert >= num_e {
            return Err(Error::InvalidArgument(format!("expert {expert} out of range ({num_e})")));
        }
        let slice = w.try_slice(0, expert, expert + 1)?.try_reshape(&[rows, cols])?;
        let vals = slice.try_astype(Dtype::F32)?.to_vec()?;
        return Ok((vals, rows, cols, ExpertTarget::Gemma4MoeDown, "moe_down_parallel"));
    }
    let FeedForward::Moe(moe) = &model.layers[layer].mlp else {
        return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
    };
    let Experts::Dense { w } = &moe.down else {
        return Err(Error::Unsupported(format!("layer {layer} MoE down is not Experts::Dense")));
    };
    let &[num_e, rows, cols] = w.shape() else {
        return Err(Error::Internal("expected 3-D expert down weight".into()));
    };
    if expert >= num_e {
        return Err(Error::InvalidArgument(format!("expert {expert} out of range ({num_e})")));
    }
    let slice = w.try_slice(0, expert, expert + 1)?.try_reshape(&[rows, cols])?;
    let vals = slice.try_astype(Dtype::F32)?.to_vec()?;
    Ok((vals, rows, cols, ExpertTarget::MoeDown, "moe_down"))
}

/// Build a Regime-1 column-sparse (default) or full-width (`dense_nullspace == true`) `AddLowRank`
/// / `AddExpertLowRank` candidate op for `Δ_des[:, C] = -alpha * u_eff * (u_eff^T W[:, C])`,
/// applying the target's session MGS and linear pullback (`effective_dir_f64`) **exactly once**.
#[allow(clippy::too_many_arguments)]
pub fn build_regime1_low_rank_op(
    model: &LlamaModel,
    session: &WeightEditSession,
    cov: &CovCacheReader,
    layer: usize,
    eff_target: TargetKind,
    expert: Option<usize>,
    d_raw: &[f64],
    located_cols: &[usize],
    alpha: f32,
    hp: &NullSpaceHyperparams,
    dense_nullspace: bool,
) -> Result<EditOp> {
    let w0_sha = model
        .w0_identity()
        .ok_or_else(|| Error::Unsupported(rustymetal::wsp::MISSING_W0_IDENTITY_ERR.into()))?
        .w0_sha256
        .as_str();
    cov.verify_w0_sha256(w0_sha)?;
    let (w_f32, rows, d_ff, key, ttarget, tk_name, exp_target_opt) = match (eff_target, expert) {
        (TargetKind::Moe, Some(e)) => {
            let (wf, r, c, et, tk) = read_weight_f32_expert(model, layer, e)?;
            let key = match et {
                ExpertTarget::Gemma4MoeDown => TargetKey::Gemma4MoeDown(layer, e),
                ExpertTarget::MoeDown => TargetKey::MoeDown(layer, e),
            };
            (wf, r, c, key, TensorTarget::ExpertDown(e), tk, Some((et, e)))
        }
        _ => {
            let (wf, r, c) = read_weight_f32_dense(model, layer)?;
            (wf, r, c, TargetKey::DenseMlp(layer), TensorTarget::SharedDown, "dense_mlp", None)
        }
    };
    let (_, u_eff) = regime1_pullback_dir_t0(model, session, layer, ttarget, d_raw)?;
    let cols_opt: Option<Vec<u32>> = if dense_nullspace {
        None
    } else {
        let mut sorted: Vec<u32> = located_cols
            .iter()
            .filter_map(|&c| u32::try_from(c).ok())
            .collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.is_empty() {
            return Err(Error::InvalidArgument("wsp-nullspace: empty column set".into()));
        }
        Some(sorted)
    };
    let gram = cov.load_entry(layer, tk_name, exp_target_opt.map(|(_, e)| e), d_ff)?;
    let c0 = prepare_and_factor_c0_t0(
        &gram,
        cols_opt.as_deref(),
        session.committed_keys(key),
        hp,
        1,
    )?;
    let nc = c0.dim();
    let mut v_raw_c = vec![0.0_f64; nc];
    for p in 0..nc {
        let j = cols_opt.as_ref().map_or(p, |cs| cs[p] as usize);
        let mut dot = 0.0_f64;
        for m in 0..rows {
            dot += u_eff[m] * f64::from(w_f32[m * d_ff + j]);
        }
        v_raw_c[p] = -f64::from(alpha) * dot;
    }
    let factors = solve_regime1_t0(&c0, &u_eff, &v_raw_c, rows, 1, hp.lambda2, 1)?;
    match exp_target_opt {
        Some((et, e)) => Ok(EditOp::AddExpertLowRank {
            layer,
            target: et,
            expert: e,
            cols: cols_opt,
            rank: factors.rank,
            u_f64: factors.u_f64,
            v_f64: factors.v_f64,
        }),
        None => Ok(EditOp::AddLowRank {
            layer,
            target: ColumnTarget::DenseMlp,
            cols: cols_opt,
            rank: factors.rank,
            u_f64: factors.u_f64,
            v_f64: factors.v_f64,
        }),
    }
}

/// Select top-`top_cols` columns by summed `|K1[j, :]|` energy in ascending `u32` order.
pub fn select_top_key_cols(k1: &[f64], d_ff: usize, rank: usize, top_cols: usize) -> Vec<u32> {
    let mut scored: Vec<(usize, f64)> = (0..d_ff)
        .map(|j| {
            let mut e = 0.0_f64;
            for a in 0..rank {
                e += k1[j * rank + a].abs();
            }
            (j, e)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let take = top_cols.min(d_ff).max(1);
    let mut cols: Vec<u32> = scored
        .into_iter()
        .take(take)
        .map(|(j, _)| j as u32)
        .collect();
    cols.sort_unstable();
    cols
}

/// Run Regime-2 `--kv-axioms` closed-form Woodbury editing on `model` inside `session` with
/// T0 KL / NLL drift / PPL / router guards and LIFO rollback (including `committed_keys`).
#[allow(clippy::too_many_arguments)]
pub fn run_kv_axioms_edit(
    model: &mut LlamaModel,
    session: &mut WeightEditSession,
    cov_path: &Path,
    axioms: &[KvAxiomRecord],
    hp: &NullSpaceHyperparams,
    dense_nullspace: bool,
    top_cols: usize,
    max_kl: f64,
    max_cum_kl: f64,
    max_nll_drift: f64,
    corpus_ids: Option<&[u32]>,
    w0: Option<&W0KvAxiomsBaseline>,
    budget: &mut Budget,
) -> Result<NullSpaceOutcome> {
    let cov = preflight_kv_axioms(model, cov_path, axioms, hp)?;
    let mut outcome = DualGuardMetrics::default();

    // Group axioms by (layer, expert) first so fresh multi-group runs anchor stock `W0`
    // baselines before group 0 mutates weights, while single-group runs take zero extra forwards.
    let mut groups: BTreeMap<(usize, Option<usize>), Vec<&KvAxiomRecord>> = BTreeMap::new();
    for ax in axioms {
        groups.entry((ax.layer, ax.expert)).or_default().push(ax);
    }
    let num_groups = groups.len();

    // Pin step (`W_{k-1}`) KL/NLL guard baselines across EVERY distinct `(prompt_tokens, key_pos)`.
    let Some(mut kl_baselines) = capture_kv_axioms_kl_baselines(model, axioms, budget)? else {
        return Ok(outcome);
    };
    if let Some(w0_base) = w0
        && w0_base.kl_baselines.len() != kl_baselines.len()
    {
        return Err(Error::Internal(
            "wsp edit: W0 kv-axioms KL baseline count mismatch".into(),
        ));
    }
    let mut base_ppl_nll = match corpus_ids {
        Some(c) if budget.take(1) => Some(eval_mean_nll(model, c)?),
        Some(_) if w0.is_some() || num_groups > 1 => return Ok(outcome),
        _ => None,
    };

    let local_w0 = if w0.is_none() && num_groups > 1 {
        let Some(b) = capture_fresh_w0_kv_axioms_baseline(
            model, axioms, &kl_baselines, base_ppl_nll, budget,
        )? else {
            return Ok(outcome);
        };
        Some(b)
    } else {
        None
    };
    let effective_w0 = w0.or(local_w0.as_ref());

    for (group_idx, ((layer, exp_opt), recs)) in groups.into_iter().enumerate() {
        let rank = recs.len();
        if rank == 0 || rank > MAX_LOW_RANK {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: rank r={rank} must be in 1..={MAX_LOW_RANK}"
            )));
        }
        let d_model = model.config.hidden_size;
        let is_moe = matches!(model.layers[layer].mlp, FeedForward::Moe(_));
        let (w_f32, rows, d_ff, key, tk_name, exp_target) = if is_moe {
            let e = exp_opt.ok_or_else(|| {
                Error::InvalidArgument(format!("layer {layer} is MoE; axiom requires expert field"))
            })?;
            let (wf, r, c, et, tk) = read_weight_f32_expert(model, layer, e)?;
            (wf, r, c, TargetKey::MoeDown(layer, e), tk, Some((et, e)))
        } else {
            let (wf, r, c) = read_weight_f32_dense(model, layer)?;
            (wf, r, c, TargetKey::DenseMlp(layer), "dense_mlp", None)
        };

        let mut k1_mat = vec![0.0_f64; d_ff * rank];
        let mut k1_vecs: Vec<Vec<f64>> = Vec::with_capacity(rank);
        let mut v_delta_mat = vec![0.0_f64; rows * rank];
        let mut group_router_baselines: Vec<(Vec<u32>, usize, SparseRouterSeq)> = Vec::new();
        let mut budget_ok = true;

        for (a, ax) in recs.iter().enumerate() {
            let step_cost = 1 + if ax.v_delta_f64.is_none() { 2 } else { 0 };
            if !budget.take(step_cost) {
                budget_ok = false;
                break;
            }
            let taps = model.mlp_activations_at(&ax.prompt_tokens, &[layer], Some(&[ax.key_pos]), 1)?;
            if let Some(r_seq) = extract_router_sparse(&taps[0])?
                && !group_router_baselines
                    .iter()
                    .any(|(toks, pos, _)| *pos == ax.key_pos && toks == &ax.prompt_tokens)
            {
                group_router_baselines.push((ax.prompt_tokens.clone(), ax.key_pos, r_seq));
            }
            let k_vec: Vec<f64> = match &taps[0].kind {
                MlpActivationKind::Dense { act } => {
                    act.try_astype(Dtype::F32)?.to_vec()?.into_iter().map(f64::from).collect()
                }
                MlpActivationKind::Moe { idx, expert_act, .. } => {
                    let want_e = exp_opt.ok_or_else(|| {
                        Error::InvalidArgument(format!("layer {layer} is MoE; axiom requires expert field"))
                    })? as u32;
                    let idx_u32 = idx.to_bits()?;
                    let act_f32 = expert_act.try_astype(Dtype::F32)?.to_vec()?;
                    let slot = idx_u32.iter().position(|&id| id == want_e).ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "wsp-nullspace: expert {want_e} was not routed at layer {layer} pos {}",
                            ax.key_pos
                        ))
                    })?;
                    act_f32[slot * d_ff..(slot + 1) * d_ff]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect()
                }
                MlpActivationKind::Gemma4Parallel { .. } => {
                    return Err(Error::Unsupported(
                        "wsp-nullspace: axiom is pre-down output; post-norm and down_exps_scale targets are refused".into(),
                    ));
                }
            };
            if k_vec.len() != d_ff {
                return Err(Error::Internal("axiom key vector width mismatch".into()));
            }
            for j in 0..d_ff {
                k1_mat[j * rank + a] = k_vec[j];
            }
            k1_vecs.push(k_vec);

            let delta_vec: Vec<f64> = if let Some(vd) = &ax.v_delta_f64 {
                if vd.len() != d_model {
                    return Err(Error::InvalidArgument(format!(
                        "axiom v_delta_f64_bits_hex len {} != hidden_size {d_model}",
                        vd.len()
                    )));
                }
                vd.clone()
            } else {
                let h_cur = model.hidden_states_at_exact(&ax.prompt_tokens, &[layer])?[0]
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let h_tgt = model.hidden_states_at_exact(&ax.target_prompt_tokens, &[layer])?[0]
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let c_row = &h_cur[ax.key_pos * d_model..(ax.key_pos + 1) * d_model];
                let t_row = &h_tgt[ax.target_pos * d_model..(ax.target_pos + 1) * d_model];
                t_row.iter().zip(c_row).map(|(&t, &c)| f64::from(t) - f64::from(c)).collect()
            };
            for m in 0..rows {
                v_delta_mat[m * rank + a] = delta_vec[m];
            }
        }
        if !budget_ok {
            break;
        }

        // Reserve post-edit guard forward budget BEFORE mutating model weights.
        let guard_cost = kl_baselines.len()
            + usize::from(base_ppl_nll.is_some())
            + group_router_baselines.len();
        if !budget.take(guard_cost) {
            break;
        }

        let cols_opt = if dense_nullspace {
            None
        } else {
            Some(select_top_key_cols(&k1_mat, d_ff, rank, top_cols))
        };
        let gram = cov.load_entry(layer, tk_name, exp_target.map(|(_, e)| e), d_ff)?;
        let c0 = prepare_and_factor_c0_t0(
            &gram,
            cols_opt.as_deref(),
            session.committed_keys(key),
            hp,
            1,
        )?;
        let _ = w_f32;
        let factors = solve_regime2_woodbury_t0(
            &c0,
            None,
            &k1_mat,
            &v_delta_mat,
            cols_opt.as_deref(),
            rows,
            d_ff,
            rank,
            1,
        )?;
        let op = match exp_target {
            Some((et, e)) => EditOp::AddExpertLowRank {
                layer,
                target: et,
                expert: e,
                cols: cols_opt,
                rank: factors.rank,
                u_f64: factors.u_f64,
                v_f64: factors.v_f64,
            },
            None => EditOp::AddLowRank {
                layer,
                target: ColumnTarget::DenseMlp,
                cols: cols_opt,
                rank: factors.rank,
                u_f64: factors.u_f64,
                v_f64: factors.v_f64,
            },
        };

        session.snapshot();
        let step_res: Result<bool> = (|| {
            session.apply(model, &op)?;
            session.push_committed_keys(key, k1_vecs)?;

            let mut ok = true;
            let mut worst_kl = 0.0_f64;
            let mut worst_cum_kl = 0.0_f64;
            for (bi, (prompt_tokens, key_pos, base_logits, base_seq_nlls)) in
                kl_baselines.iter().enumerate()
            {
                let (edit_logits, edit_seq_nlls) = eval_kl_and_nlls(model, prompt_tokens, *key_pos)?;
                let w0_pair = effective_w0.map(|w| {
                    let (_, _, ref wl, ref wn) = w.kl_baselines[bi];
                    (wl.as_slice(), wn.as_slice())
                });
                let chk = check_dual_kl_and_nll(
                    base_logits,
                    base_seq_nlls,
                    w0_pair,
                    &edit_logits,
                    &edit_seq_nlls,
                    max_kl,
                    max_cum_kl,
                    max_nll_drift,
                )?;
                if chk.step_kl > worst_kl {
                    worst_kl = chk.step_kl;
                }
                if chk.cum_kl > worst_cum_kl {
                    worst_cum_kl = chk.cum_kl;
                }
                if let Some(d) = chk.step_nll_drift {
                    outcome.last_nll_drift = Some(d);
                }
                if let Some(d) = chk.cum_nll_drift {
                    outcome.last_cum_nll_drift = Some(d);
                }
                if !chk.passed {
                    ok = false;
                    break;
                }
            }
            outcome.last_kl = worst_kl;
            outcome.last_cum_kl = worst_cum_kl;

            if ok && let (Some(c), Some(bnll)) = (corpus_ids, base_ppl_nll) {
                let enll = eval_mean_nll(model, c)?;
                ok = check_dual_ppl(
                    bnll,
                    effective_w0.and_then(|w| w.ppl_nll),
                    enll,
                    DEFAULT_MAX_PPL_REL_CHANGE,
                    &mut outcome,
                )?;
            }
            if ok && !group_router_baselines.is_empty() {
                let mut step_all_ok = true;
                let mut cum_all_ok = true;
                for (prompt_tokens, key_pos, base_r) in &group_router_baselines {
                    let new_taps =
                        model.mlp_activations_at(prompt_tokens, &[layer], Some(&[*key_pos]), 1)?;
                    if let Some(new_r) = extract_router_sparse(&new_taps[0])? {
                        let w0_r = match effective_w0 {
                            Some(w0_base) => Some(
                                w0_base.find_router(layer, prompt_tokens, *key_pos).ok_or_else(
                                    || {
                                        Error::Internal(
                                            "wsp edit: missing W0 kv-axioms router baseline".into(),
                                        )
                                    },
                                )?,
                            ),
                            None => None,
                        };
                        let (s_ok, c_ok) = check_dual_moe_router(
                            base_r,
                            w0_r,
                            &new_r,
                            &RouterDriftConfig::default(),
                        )?;
                        if !s_ok {
                            step_all_ok = false;
                        }
                        if !c_ok {
                            cum_all_ok = false;
                        }
                        if !step_all_ok || !cum_all_ok {
                            break;
                        }
                    }
                }
                outcome.last_router_passed = Some(step_all_ok);
                outcome.last_cum_router_passed = Some(cum_all_ok);
                ok = step_all_ok && cum_all_ok;
            }
            Ok(ok)
        })();
        match step_res {
            Ok(true) => {
                let _ = session.commit();
                outcome.accepted_any = true;
                if group_idx + 1 < num_groups
                    && !refresh_kv_axioms_step_baselines(
                        model, &mut kl_baselines, corpus_ids, &mut base_ppl_nll, budget,
                    )?
                {
                    break;
                }
            }
            Ok(false) => {
                let _ = session.rollback(model)?;
                rustymetal::alloc::clear_cache();
            }
            Err(e) => {
                let rb = session.rollback(model);
                rustymetal::alloc::clear_cache();
                if let Err(rb_err) = rb {
                    return Err(Error::Internal(format!("{e}; rollback also failed: {rb_err}")));
                }
                return Err(e);
            }
        }
    }
    Ok(outcome)
}

pub const HELP: &str = "\
usage:
  rustymetal wsp auto-deloop --model <dir|file.gguf> --prompts <file> --budget <10|25|50> [options]
  rustymetal wsp edit --model <dir|file.gguf> (--contrastive-spans <jsonl> | --kv-axioms <jsonl> --load-cov <cov>) [options]
  rustymetal wsp build-cov --model <dir> --corpus <txt> --save-cov <path.cov> [--target dense|moe|auto] [--layers <spec>] [--layer-chunk <n>] [--ctx 512] [--max-tokens <n>] [--cpu]
  rustymetal wsp unlearn --model <dir|.gguf> --forget-spans <jsonl> --retain-spans <jsonl> --load-cov <path.cov> (--cov-corpus-sha256 <64-hex> | --retain-corpus <txt> [--cov-ctx 512] [--cov-max-tokens <n>]) [--session-state <p>] [--span-only] [--layer-range <a..b>] [--top-experts <n>] [--audit-layers [<spec>]] [--ple-damp <f>] [--targets routed-experts|moe|dense|auto] [--out <dir>] [--cpu]
  rustymetal wsp probe-depth --model <dir|.gguf> --spans <jsonl> [--layers <spec>] [--wsp-patch <p>] [--allow-routed-experts] [--igd-warn 0.5] [--out <p>] [--cpu]
  rustymetal wsp implant --model <dir|.gguf> --axioms <jsonl> --load-cov <path.cov> [--session-state <p>] [--targets routed-experts|moe|dense|auto] [--out <dir>] [--cpu]
  rustymetal wsp apply-edits --model <src-dir|file.gguf> --edits <edits.json|session_state.json|edit.safetensors> --out <dir|file.gguf> [options]
  rustymetal wsp export --edits <edits.json|session_state.json|edit.safetensors> --model <src-dir|file.gguf> --format <peft|gguf-lora|edit-safetensors> --out <dir|file> [options]
  rustymetal wsp verify-quant (--base-bf16 <dir> | --base-float-gguf <file.gguf>) (--edited-bf16 <dir> | --edited-float-gguf <file.gguf>) --edits <edits.json> --base-gguf <file> --edited-gguf <file> [--imatrix <path>] [--min-act-snr-db 18.0]

auto-deloop options:
  --model <dir|file.gguf>  Float safetensors directory or mixed-float .gguf file (required)
  --prompts <file>         One prompt per non-empty line (required; empty refused)
  --budget <10|25|50>      Hard forward-pass budget: 10, 25, or 50 (required)
  --top-cols <n>           Top columns per layer/target to edit (default: 24 on Inkling 2 --target attention, 64 otherwise; >= 1)
  --max-kl <f>             Max T0 KL divergence KL(base || edited) (default: 0.08, finite >= 0; note: 3-5+ chained edits on looped Inkling 2 o_proj should use --max-kl <= 0.012)
  --edit-kind <k>          Edit operation: project | scale (default: project)
  --target <t>             Target family: dense | attention | moe | auto (default: auto)
  --layer-chunk <n>        Layers tapped per probe pass (default: 2, 1..=num_layers)
  --corpus <file>          Optional text corpus for T0 PPL guard (<= 1% rel change)
  --max-new-tokens <n>     Max greedy rollout tokens per prompt (default: 128)
  --seed <u64>             Deterministic seed recorded in edits.json (default: 0)
  --out <dir>              Output directory for edits.json (default: .)
  --save-checkpoint <dir>  Export patched safetensors checkpoint directory
  --save-gguf <file>       Export APFS CoW float-patched .gguf on accept (mutually exclusive with --save-checkpoint/--copy-shards)
  --copy-shards            Copy untouched shards instead of symlinking them
  --low-mem                Cap Metal buffer pool at 256 MiB
  --cpu                    Run on CPU reference stream instead of Metal GPU

edit options:
  --model <dir|file.gguf>           Float safetensors directory or mixed-float .gguf file (required)
  --contrastive-spans <jsonl>       Token-ID contrastive spans JSONL (mutually exclusive with --contrastive-pairs/--kv-axioms)
  --contrastive-pairs <jsonl>       Plain-text contrastive pairs JSONL (mutually exclusive with --contrastive-spans/--kv-axioms)
  --kv-axioms <jsonl>               Regime-2 associative KV axioms JSONL (requires --load-cov)
  --load-cov <path.cov>             RMXWCOV v1 covariance cache for AlphaEdit null-space projection
  --null-lambda <f>                 Null-space weight lambda_null >= 0 (default: 1.0)
  --ridge-lambda <f>                Absolute ridge lambda2 > 0 (default: 1e-2)
  --prev-lambda <f>                 Prior-round K1 folding weight lambda_prev >= 0 (default: 1.0)
  --dense-nullspace                 Opt-in full-width cols:None AddLowRank (default: column-sparse C)
  --protect-spans <jsonl>           Optional token-ID spans JSONL to seed protected FFN direction
  --no-default-protect-spans        Disable bundled benign default --protect-spans anchors for --contrastive-pairs
  --layer <n>                       Optional physical target layer (default: auto-selected)
  --min-domain-consistency <f>      Min fraction of 5 canonical buckets voting positive in [0.0, 1.0] (default: 0.80 when domain_bucket set)
  --budget <10..=2000>              Hard forward-pass budget in 10..=2000 (default: 25)
  --top-cols <n>                    Top columns per layer/target to edit (default: 24 on Inkling 2 --target attention, 64 otherwise; >= 1)
  --max-kl <f>                      Max T0 KL divergence KL(base || edited) (default: 0.08, finite >= 0; note: 3-5+ chained edits on looped Inkling 2 o_proj should use --max-kl <= 0.012)
  --max-cum-kl <f>                  Max cumulative T0 KL divergence KL(W0 || edited) vs stock W0 (default: 0.06 when --max-kl <= 0.06, else --max-kl; finite >= 0)
  --edit-kind <k>                   Edit operation: project | scale (default: project)
  --target <t>                      Target family: dense | attention | moe | auto (default: auto)
  --layer-chunk <n>                 Layers tapped per probe pass (default: 2, 1..=num_layers)
  --corpus <file>                   Optional text corpus for T0 PPL guard (<= 1% rel change)
  --seed <u64>                      Deterministic seed recorded in edits.json (default: 0)
  --out <dir>                       Output directory for edits.json (default: .)
  --save-checkpoint <dir>           Export patched safetensors checkpoint directory
  --session-state <file>            Resume/persist session.json v1 atomically on accept (mutually exclusive with --wsp-patch)
  --wsp-patch <file>                Apply read-only edits.json v2/v3 or session.json v1 overlay onto W0 (mutually exclusive with --session-state)
  --allow-routed-experts            Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when replaying --wsp-patch/--session-state or editing
  --save-gguf <file>                Export APFS CoW float-patched .gguf on accept (mutually exclusive with --save-checkpoint/--copy-shards)
  --copy-shards                     Copy untouched shards instead of symlinking them
  --low-mem                         Cap Metal buffer pool at 256 MiB
  --cpu                             Run on CPU reference stream instead of Metal GPU

apply-edits options:
  --model <src-dir|file.gguf>  Source safetensors checkpoint directory or .gguf file (required)
  --edits <path>               edits.json v2/v3, session_state.json v1, or edit.safetensors (required)
  --out <dir|file.gguf>        Output patched safetensors directory or CoW .gguf file (required)
  --scale <f>                  Default / prelude gain multiplier for edit.safetensors (default: 1.0)
  --loop-scale <f>             Looped-core region gain multiplier (default: --scale)
  --coda-scale <f>             Post-loop coda region gain multiplier (default: --scale)
  --mtp-scale <f>              MTP block gain multiplier (default: --scale)
  --loop-layers <START..END>   Explicit looped layer range (auto-detected from config.json if omitted)
  --feedback-rounds <1..=16>   MXFP8/FP8 frozen-scale feedback rounds (default: 4)
  --max-scale-bump <u8>        Max UE8M0 +1 scale bumps per block (default: 1)
  --no-mtp                     Skip MTP layers (>= num_hidden_layers)
  --copy-shards                Copy untouched shards instead of symlinking/CoW-cloning them
  --dirty-shards-only          Write only modified shards + patch_manifest.json overlay (HF dir only)
  --allow-routed-experts       Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown)
  --low-mem                    Cap Metal buffer pool at 256 MiB and flush before streaming export
  --cpu                        Run on CPU reference stream instead of Metal GPU

export options (header-only, zero GPU):
  --edits <path>               edits.json v2/v3, session_state.json v1, or edit.safetensors (required)
  --model <src-dir|file.gguf>  Base safetensors directory or .gguf file for headers/shapes (required)
  --format <fmt>               Output format: peft | gguf-lora | edit-safetensors (required)
  --out <dir|file>             Output directory (peft) or file (gguf-lora / edit-safetensors) (required)
  --dtype <f32|bf16>           Export tensor dtype (default: f32)
  --scale / --loop-scale / --coda-scale / --mtp-scale / --loop-layers  Region scaling
  --include-mtp                Include MTP layers (>= num_hidden_layers) in exported adapter

verify-quant options:
  --base-bf16 <dir>               Base BF16/F16/F32 safetensors checkpoint directory (mutually exclusive with --base-float-gguf)
  --base-float-gguf <file.gguf>   Base float (F32/F16/BF16) reference .gguf file
  --edited-bf16 <dir>             Edited BF16/F16/F32 safetensors checkpoint directory (mutually exclusive with --edited-float-gguf)
  --edited-float-gguf <file.gguf> Edited float (F32/F16/BF16) reference .gguf file
  --edits <edits.json>            Session edits.json report with targets + col_indices (required)
  --base-gguf <file>              Base quantised .gguf file (required)
  --edited-gguf <file>            Edited quantised .gguf file (required)
  --imatrix <path>                Optional GGUF or legacy .dat importance matrix for T0 f64 act_edit_snr_db
  --min-act-snr-db <f>            Min pooled activation-weighted Edit-Delta SNR in dB (default: 18.0; requires --imatrix)";

/// Map Path 1 CLI argument/unsupported refusals (`wsp-unlearn:`, `wsp-implant:`, `wsp-probe:`,
/// `wsp-ple:`) to exit code 2 while preserving exit code 1 for `Format` / `Internal` / `Io`.
pub fn map_path1_cli_err(res: Result<()>) -> Result<()> {
    match res {
        Ok(()) => Ok(()),
        Err(Error::InvalidArgument(msg) | Error::Unsupported(msg))
            if msg.starts_with("wsp-unlearn:")
                || msg.starts_with("wsp-implant:")
                || msg.starts_with("wsp-probe:")
                || msg.starts_with("wsp-ple:") =>
        {
            super::die_usage(&msg)
        }
        Err(e) => Err(e),
    }
}
