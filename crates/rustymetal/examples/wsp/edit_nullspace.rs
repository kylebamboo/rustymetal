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
use super::edit_preflight::ProbeCoverage;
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
use std::collections::{BTreeMap, BTreeSet};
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
pub(super) fn residual_probe_cost(rec: &LabeledContrastiveSpan, qwen4_protect: bool) -> usize {
    1 + usize::from(rec.is_paired()) + 2 * usize::from(qwen4_protect)
}

pub fn mine_residual_direction_t0(
    model: &LlamaModel,
    records: &[LabeledContrastiveSpan],
    target_layer: usize,
    budget: &mut Budget,
    max_records: usize,
    protected_target: Option<TargetKind>,
) -> Result<(Option<Vec<f64>>, usize)> {
    let cfg = MineConfig {
        max_query_positions: MineConfig::default().max_query_positions.max(max_records),
        ..MineConfig::default()
    };
    let mined = mine_labeled_contrastive_spans(records, &cfg)?;
    let d = model.config.hidden_size;
    let mut sum_neg = vec![0.0_f64; d];
    let mut sum_pos = vec![0.0_f64; d];
    let (mut n_neg, mut n_pos) = (0usize, 0usize);
    let mut used = 0usize;
    let protected_target = protected_target.filter(|_| model.qwen4.is_some());
    let mut protected_records = Vec::new();

    for rq in mined.queries.iter().take(max_records) {
        let rec = &records[rq.rollout_idx];
        let cost = residual_probe_cost(rec, protected_target.is_some());
        if !budget.take(cost) {
            break;
        }
        if protected_target.is_some() {
            protected_records.push(rec);
        }
        let tap = |tokens| {
            if model.qwen4.is_some() {
                rustymetal::qwen4::probe_hidden_states(model, tokens, &[target_layer], None)
            } else {
                model.hidden_states_at(tokens, &[target_layer])
            }
        };
        let hid_neg = tap(rec.neg_tokens())?;
        let neg_vals = hid_neg[0].try_astype(Dtype::F32)?.to_vec()?;
        for p in bounded_positions(rec.neg_span.0, rec.neg_span.1) {
            let row = &neg_vals[p * d..(p + 1) * d];
            for (dst, &v) in sum_neg.iter_mut().zip(row) {
                *dst += f64::from(v);
            }
            n_neg += 1;
        }
        let pos_vals = if rec.is_paired() {
            let hid_pos = tap(rec.pos_tokens())?;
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
    let mut direction: Vec<_> = sum_neg.iter().zip(&sum_pos)
        .map(|(&n, &p)| n * inv_neg - p * inv_pos).collect();
    if let Some(target) = protected_target {
        let pullback = |tokens, positions: &[usize]| {
            if target == TargetKind::Attention {
                rustymetal::qwen4::probe_attention_pullback(model, tokens, target_layer, positions, &direction)
                    .map(|(_, pull)| pull)
            } else {
                rustymetal::qwen4::probe_ffn_pullback(model, tokens, target_layer, positions, &direction)
            }
        };
        let mut pulled = vec![0.0; d];
        for rec in protected_records {
            for (tokens, span, weight) in [
                (rec.neg_tokens(), rec.neg_span, 0.5 * inv_neg),
                (rec.pos_tokens(), rec.pos_span, 0.5 * inv_pos),
            ] {
                let positions = bounded_positions(span.0, span.1);
                let values = pullback(tokens, &positions)?.try_astype(Dtype::F32)?.to_vec()?;
                for row in values.chunks_exact(d) {
                    for (dst, value) in pulled.iter_mut().zip(row) {
                        *dst += f64::from(*value) * weight;
                    }
                }
            }
        }
        direction = pulled;
    }
    Ok((Some(direction), used))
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

type AxiomGroups<'a> = BTreeMap<(usize, Option<usize>), Vec<&'a KvAxiomRecord>>;

fn group_kv_axioms(axioms: &[KvAxiomRecord]) -> AxiomGroups<'_> {
    let mut groups: AxiomGroups = BTreeMap::new();
    for ax in axioms {
        groups.entry((ax.layer, ax.expert)).or_default().push(ax);
    }
    groups
}

fn axiom_probe_cost(ax: &KvAxiomRecord) -> usize {
    1 + 2 * usize::from(ax.v_delta_f64.is_none())
}

pub(super) fn kv_probe_coverage(
    axioms: &[KvAxiomRecord], budget: usize, prior: bool, has_corpus: bool,
    has_router: impl Fn(usize) -> bool,
) -> ProbeCoverage {
    let groups = group_kv_axioms(axioms);
    let kl = axioms.iter().map(|ax| (ax.prompt_tokens.as_slice(), ax.key_pos)).collect::<BTreeSet<_>>().len();
    let baseline = kl + usize::from(has_corpus);
    let stock_routers = if prior || groups.len() > 1 {
        axioms.iter().filter(|ax| has_router(ax.layer))
            .map(|ax| (ax.layer, ax.prompt_tokens.as_slice(), ax.key_pos))
            .collect::<BTreeSet<_>>().len()
    } else {
        0
    };
    let mut spent = baseline + usize::from(prior) * baseline + stock_routers;
    let mut kept = 0;
    for (index, ((layer, _), records)) in groups.iter().enumerate() {
        let routers = if has_router(*layer) {
            records.iter().map(|ax| (ax.prompt_tokens.as_slice(), ax.key_pos)).collect::<BTreeSet<_>>().len()
        } else {
            0
        };
        spent += records.iter().map(|ax| axiom_probe_cost(ax)).sum::<usize>() + baseline + routers;
        if spent <= budget {
            kept += records.len();
        }
        if index + 1 < groups.len() {
            spent += baseline; // Refresh step baselines if the group commits.
        }
    }
    ProbeCoverage { protect: 0, edit: kept, total: axioms.len(), min_required: spent }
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
    let groups = group_kv_axioms(axioms);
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
            let step_cost = axiom_probe_cost(ax);
            if !budget.take(step_cost) {
                budget_ok = false;
                break;
            }
            let taps = rustymetal::wsp::probe_mlp_activations(model, &ax.prompt_tokens, &[layer], Some(&[ax.key_pos]), 1)?;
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
                let h_cur = rustymetal::wsp::probe_hidden_states(model, &ax.prompt_tokens, &[layer])?[0]
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let h_tgt = rustymetal::wsp::probe_hidden_states(model, &ax.target_prompt_tokens, &[layer])?[0]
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
                        rustymetal::wsp::probe_mlp_activations(model, prompt_tokens, &[layer], Some(&[*key_pos]), 1)?;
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

/// Map Path 1 CLI argument/unsupported refusals (`wsp-unlearn:`, `wsp-implant:`, `wsp-probe:`,
/// `wsp-ple:`) to exit code 2 while preserving exit code 1 for `Format` / `Internal` / `Io`.
pub fn map_path1_cli_err(res: Result<()>) -> Result<()> {
    match res {
        Ok(()) => Ok(()),
        Err(Error::InvalidArgument(msg) | Error::Unsupported(msg))
            if msg.starts_with("wsp:")
                || msg.starts_with("wsp probes ")
                || msg.starts_with("wsp-unlearn:")
                || msg.starts_with("wsp-implant:")
                || msg.starts_with("wsp-probe:")
                || msg.starts_with("wsp-nullspace: Qwen4 axioms")
                || msg.starts_with("wsp-ple:") =>
        {
            super::die_usage(&msg)
        }
        Err(e) => Err(e),
    }
}
