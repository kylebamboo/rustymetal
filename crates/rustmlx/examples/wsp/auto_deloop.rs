//! Deterministic `rustmlx wsp auto-deloop` pipeline: greedy rollouts -> loop detection &
//! contrastive mining -> chunked probes -> T0 `f64` differential locate -> transactional
//! `WeightEditSession` alpha sweep within hard forward budget -> guard checks -> `edits.json`.

use super::{AutoDeloopArgs, EditKind, TargetKind};
use rustmlx::json::{self, Json};
use rustmlx::nn::{FeedForward, LlamaModel, Mixer};
use rustmlx::steer::MlpActivationKind;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget,
    LoopConfig, LoopReport, MineConfig, Rollout, RouterDriftConfig, TensorTarget,
    WeightEditSession, check_kl_guard_t0, check_loop_rate_guard, check_ppl_guard_t0,
    check_wsp_supported, detect_loop, locate_attention_heads, locate_down_proj_columns,
    locate_moe_expert_columns, mine_contrastive_spans, moe_router_drift_t0,
};
use rustmlx::{Dtype, Error, Result};
use std::path::Path;

const GEMMA4_ALPHAS: &[f32] = &[0.7, 1.0, 1.3, 1.6, 2.0];
const PRENORM_ALPHAS: &[f32] = &[1.0, 2.0, 4.0, 6.0];
const SCALE_GRID: &[f32] = &[0.5, 0.25, 0.0];
const MAX_PROBE_POSITIONS: usize = 64;

struct Budget {
    max: usize,
    used: usize,
}

impl Budget {
    fn new(max: usize) -> Self {
        Self { max, used: 0 }
    }

    fn take(&mut self, n: usize) -> bool {
        if self.used.saturating_add(n) <= self.max {
            self.used += n;
            true
        } else {
            false
        }
    }
}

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

fn has_moe_layers(model: &LlamaModel) -> bool {
    model.layers.iter().any(|b| matches!(b.mlp, FeedForward::Moe(_)))
        || model
            .gemma4
            .as_ref()
            .is_some_and(|g4| g4.layers.iter().any(|l| l.moe.is_some()))
}

fn eval_mean_nll(model: &LlamaModel, tokens: &[u32]) -> Result<f64> {
    if tokens.len() < 2 {
        return Ok(0.0);
    }
    let logits = model
        .forward(&tokens[..tokens.len() - 1], &mut model.new_cache(), false)?
        .try_astype(Dtype::F32)?
        .to_vec()?;
    let v = model.config.vocab_size;
    let n_pos = tokens.len() - 1;
    let mut sum_nll = 0.0_f64;
    for pos in 0..n_pos {
        let row = &logits[pos * v..(pos + 1) * v];
        let tgt = tokens[pos + 1] as usize;
        if tgt >= v {
            return Err(Error::InvalidArgument(format!("token id {tgt} >= vocab {v}")));
        }
        let mut mx = f64::NEG_INFINITY;
        for &x in row {
            let xf = f64::from(x);
            if xf > mx {
                mx = xf;
            }
        }
        let mut sum_exp = 0.0_f64;
        for &x in row {
            sum_exp += reference::rope::exp_f64(f64::from(x) - mx);
        }
        let lse = mx + reference::rope::ln_f64(sum_exp);
        sum_nll += lse - f64::from(row[tgt]);
    }
    Ok(sum_nll / (n_pos as f64))
}

fn mean_vec_f64(arr: &rustmlx::Array) -> Result<Vec<f64>> {
    let vals = arr.try_astype(Dtype::F32)?.to_vec()?;
    let shape = arr.shape();
    let (&rows, &cols) = match shape {
        [r, c] => (r, c),
        _ => {
            return Err(Error::InvalidArgument(format!(
                "expected 2D activation tensor, got {shape:?}"
            )));
        }
    };
    if rows == 0 {
        return Ok(vec![0.0; cols]);
    }
    let inv = 1.0_f64 / (rows as f64);
    let mut out = vec![0.0_f64; cols];
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for (dst, &v) in out.iter_mut().zip(row) {
            *dst += f64::from(v);
        }
    }
    for v in &mut out {
        *v *= inv;
    }
    Ok(out)
}

type SparseRouterSeq = Vec<Vec<(u16, f32)>>;

fn extract_router_sparse(tap: &rustmlx::steer::MlpActivationTap) -> Result<Option<SparseRouterSeq>> {
    let (idx, weights) = match &tap.kind {
        MlpActivationKind::Moe { idx, weights, .. }
        | MlpActivationKind::Gemma4Parallel { idx, weights, .. } => (idx, weights),
        MlpActivationKind::Dense { .. } => return Ok(None),
    };
    let &[t, k] = weights.shape() else { return Ok(None) };
    let idx_u32 = idx.to_bits()?;
    let w_f32 = weights.try_astype(Dtype::F32)?.to_vec()?;
    let mut seq = Vec::with_capacity(t);
    for tok in 0..t {
        let mut row = Vec::with_capacity(k);
        for s in 0..k {
            let flat = tok * k + s;
            row.push((idx_u32[flat] as u16, w_f32[flat]));
        }
        seq.push(row);
    }
    Ok(Some(seq))
}

fn bounded_positions(start: usize, end: usize) -> Vec<usize> {
    let len = end.saturating_sub(start).min(MAX_PROBE_POSITIONS);
    (start..start + len).collect()
}

pub fn run(args: &AutoDeloopArgs) -> Result<()> {
    let prompt_strs = load_prompt_lines(&args.prompts)?;
    let tok = Tokenizer::from_file(args.model.join("tokenizer.json"))?;
    let mut model = LlamaModel::load(&args.model, args.device)?;
    check_wsp_supported(&model)?;

    let num_layers = model.layers.len();
    if args.layer_chunk == 0 || args.layer_chunk > num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer-chunk {} must be in 1..={num_layers}",
            args.layer_chunk
        )));
    }
    let model_is_moe = has_moe_layers(&model);
    if args.target == TargetKind::Moe && !model_is_moe {
        return Err(Error::InvalidArgument(
            "--target moe refused: model has no MoE layers".into(),
        ));
    }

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

    // Baseline KL reference logits on first prompt (bounded to last token).
    let kl_prompt = &prompt_ids[0];
    let base_logits = model
        .forward(kl_prompt, &mut model.new_cache(), true)?
        .try_astype(Dtype::F32)?
        .to_vec()?;
    let base_ppl_nll = match &corpus_ids {
        Some(c) => Some(eval_mean_nll(&model, c)?),
        None => None,
    };

    let mut session = WeightEditSession::new(&model)?;
    let mut last_kl = 0.0_f64;
    let mut last_ppl_rel: Option<f64> = None;
    let mut last_router_passed: Option<bool> = None;
    let mut final_loop_count = base_loop_count;

    // 2. Mine contrastive spans and run chunked probes + candidate search if loops exist.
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
        let target_layer = num_layers / 2;

        // Probe pre-MLP residual direction on target_layer + chunked MLP taps.
        if !neg_pos.is_empty() && !pos_pos.is_empty() && budget.take(1) {
            let pre_neg = model.pre_mlp_states_at(neg_seq, &[target_layer])?;
            let pre_pos = model.pre_mlp_states_at(pos_seq, &[target_layer])?;
            let neg_vals = pre_neg[0].try_astype(Dtype::F32)?.to_vec()?;
            let pos_vals = pre_pos[0].try_astype(Dtype::F32)?.to_vec()?;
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

            let neg_taps = model.mlp_activations_at(neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
            let pos_taps = model.mlp_activations_at(pos_seq, &[target_layer], Some(&pos_pos), args.layer_chunk)?;
            let base_router_seq = extract_router_sparse(&neg_taps[0])?;

            let eff_target = match args.target {
                TargetKind::Auto => {
                    if model_is_moe {
                        TargetKind::Moe
                    } else {
                        TargetKind::Dense
                    }
                }
                other => other,
            };

            // Build candidate ops using read-only `project_candidate` + T0 `f64` differential locate.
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
                            args.top_cols,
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
                    {
                        let nh = model.config.num_heads;
                        let neg_mass = vec![1.0_f64; nh];
                        let pos_mass = vec![0.0_f64; nh];
                        let heads = locate_attention_heads(&model, target_layer, &d_unit, &neg_mass, &pos_mass, 1)?;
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
                TargetKind::Moe => {
                    let exp_target = if model.gemma4.is_some() {
                        ExpertTarget::Gemma4MoeDown
                    } else {
                        ExpertTarget::MoeDown
                    };
                    if let Ok(scored) = locate_moe_expert_columns(
                        &model,
                        target_layer,
                        exp_target,
                        &d_raw,
                        &neg_taps[0],
                        &pos_taps[0],
                        args.top_cols,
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
                let need_fwds = 1 + prompt_ids.len() + usize::from(corpus_ids.is_some());
                if !budget.take(need_fwds) {
                    break;
                }
                session.snapshot();
                if session.apply(&mut model, &op).is_err() {
                    let _ = session.rollback(&mut model);
                    continue;
                }

                let edit_logits = model
                    .forward(kl_prompt, &mut model.new_cache(), true)?
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let kl_rep = check_kl_guard_t0(&base_logits, &edit_logits, args.max_kl)?;

                let ppl_ok = match (&corpus_ids, base_ppl_nll) {
                    (Some(c), Some(bnll)) => {
                        let enll = eval_mean_nll(&model, c)?;
                        let pr = check_ppl_guard_t0(bnll, enll, DEFAULT_MAX_PPL_REL_CHANGE)?;
                        last_ppl_rel = Some(pr.rel_change);
                        pr.passed
                    }
                    _ => true,
                };

                let router_ok = if let Some(ref base_r) = base_router_seq {
                    let new_taps = model.mlp_activations_at(neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
                    if let Some(new_r) = extract_router_sparse(&new_taps[0])? {
                        let rs = moe_router_drift_t0(base_r, &new_r)?;
                        let ok = rs.passes(&RouterDriftConfig::default())?;
                        last_router_passed = Some(ok);
                        ok
                    } else {
                        true
                    }
                } else {
                    true
                };

                let mut edit_reports = Vec::with_capacity(prompt_ids.len());
                for pr in &prompt_ids {
                    let generated = model.generate_greedy(pr, args.max_new_tokens, &[], |_| {})?;
                    edit_reports.push(detect_loop(&generated, Some(args.max_new_tokens), &loop_cfg)?);
                }
                let lr_rep = check_loop_rate_guard(&base_reports, &edit_reports)?;
                last_kl = kl_rep.kl;

                if kl_rep.passed && ppl_ok && router_ok && lr_rep.passed {
                    let _ = session.commit_direction(target_layer, ttarget, &d_unit);
                    session.commit();
                    final_loop_count = lr_rep.edited_loop_count;
                    break;
                } else {
                    session.rollback(&mut model)?;
                }
            }
        }
    }

    // 4. Write deterministic edits.json (no weight tensors).
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let session_doc = json::parse(&session.edits_json())?;
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(1)),
        ("model".into(), Json::String(args.model.display().to_string())),
        ("seed".into(), Json::from_u64(args.seed)),
        ("budget".into(), Json::from_u64(args.budget as u64)),
        ("forwards_used".into(), Json::from_u64(budget.used as u64)),
        ("top_cols".into(), Json::from_u64(args.top_cols as u64)),
        (
            "max_kl".into(),
            Json::from_f64(args.max_kl).unwrap_or(Json::Null),
        ),
        (
            "max_nll_drift".into(),
            Json::from_f64(DEFAULT_MAX_NLL_DRIFT).unwrap_or(Json::Null),
        ),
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
                (
                    "router_passed".into(),
                    last_router_passed.map_or(Json::Null, Json::Bool),
                ),
            ]),
        ),
        ("session".into(), session_doc),
    ]);
    let out_path = args.out_dir.join("edits.json");
    std::fs::write(&out_path, out_doc.to_json())
        .map_err(|e| Error::Io(format!("{}: {e}", out_path.display())))?;
    println!("{}", out_path.display());
    Ok(())
}
