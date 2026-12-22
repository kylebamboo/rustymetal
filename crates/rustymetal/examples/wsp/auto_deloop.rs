//! Deterministic `rustymetal wsp auto-deloop` pipeline: greedy rollouts -> loop detection &
//! contrastive mining -> chunked probes -> T0 `f64` differential locate -> transactional
//! `WeightEditSession` alpha sweep within hard forward budget -> guard checks -> `edits.json`.

use super::{AutoDeloopArgs, EditKind, TargetKind};
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Mixer};
use rustymetal::steer::{AttentionWeightsTap, MlpActivationKind};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, EditOp, ExpertTarget,
    LoopConfig, LoopReport, MineConfig, Rollout, RouterDriftConfig, TensorTarget,
    WeightEditSession, base_nll_drift_from_slices_t0, check_kl_guard_t0, check_loop_rate_guard,
    check_ppl_guard_t0, check_wsp_supported, detect_loop, locate_attention_heads,
    locate_down_proj_columns, locate_moe_expert_columns, mine_contrastive_spans,
    moe_router_drift_t0,
};
use rustymetal::{Dtype, Error, Result};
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

fn check_config_not_quantized(model_dir: &Path) -> Result<()> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read(&cfg_path)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root = json::parse_bytes(&raw)?;
    let has_q = |j: &Json| {
        j.get("quantization").is_some_and(|v| !v.is_null())
            || j.get("quantization_config").is_some_and(|v| !v.is_null())
    };
    if has_q(&root) || root.get("text_config").is_some_and(has_q) {
        return Err(Error::Unsupported(
            "WSP requires dense float F32/F16/BF16 safetensors; quantized checkpoints are not supported".into(),
        ));
    }
    Ok(())
}

fn check_dense_float_weights(model: &LlamaModel) -> Result<()> {
    let bad = || -> Error {
        Error::Unsupported(
            "WSP requires dense float F32/F16/BF16 weights; quantized models are not supported".into(),
        )
    };
    if model.config.quantization.is_some() {
        return Err(bad());
    }
    let is_dense_lin = |l: &Linear| matches!(l, Linear::Dense { w, .. } if w.dtype().is_float());
    let is_dense_exp = |e: &Experts| matches!(e, Experts::Dense { w } if w.dtype().is_float());
    for blk in &model.layers {
        if let Mixer::Attention(a) = &blk.mixer
            && !is_dense_lin(&a.o)
        {
            return Err(bad());
        }
        match &blk.mlp {
            FeedForward::Dense(mlp) if !is_dense_lin(&mlp.down) => return Err(bad()),
            FeedForward::Moe(moe) => {
                if !is_dense_exp(&moe.down) {
                    return Err(bad());
                }
                if let Some(sh) = &moe.shared
                    && !is_dense_lin(&sh.mlp.down)
                {
                    return Err(bad());
                }
            }
            _ => {}
        }
    }
    if let Some(g4) = &model.gemma4 {
        for gl in &g4.layers {
            if let Some(moe) = &gl.moe
                && !is_dense_exp(&moe.down_exps)
            {
                return Err(bad());
            }
        }
    }
    Ok(())
}

fn has_moe_layers(model: &LlamaModel) -> bool {
    model.layers.iter().any(|b| matches!(b.mlp, FeedForward::Moe(_)))
        || model
            .gemma4
            .as_ref()
            .is_some_and(|g4| g4.layers.iter().any(|l| l.moe.is_some()))
}

fn row_nll_t0(row: &[f32], tgt: usize) -> Result<f64> {
    if tgt >= row.len() {
        return Err(Error::InvalidArgument(format!("token id {tgt} >= vocab {}", row.len())));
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
    Ok(lse - f64::from(row[tgt]))
}

/// Single teacher-forced forward returning `(prompt_last_logits, per_token_nlls)`.
fn eval_kl_and_nlls(model: &LlamaModel, seq: &[u32], prompt_len: usize) -> Result<(Vec<f32>, Vec<f64>)> {
    let logits = model
        .forward(seq, &mut model.new_cache(), false)?
        .try_astype(Dtype::F32)?
        .to_vec()?;
    let v = model.config.vocab_size;
    let kl_pos = prompt_len.saturating_sub(1).min(seq.len().saturating_sub(1));
    let kl_logits = logits[kl_pos * v..(kl_pos + 1) * v].to_vec();
    let n_pos = seq.len().saturating_sub(1);
    let mut nlls = Vec::with_capacity(n_pos);
    for pos in 0..n_pos {
        nlls.push(row_nll_t0(&logits[pos * v..(pos + 1) * v], seq[pos + 1] as usize)?);
    }
    Ok((kl_logits, nlls))
}

fn eval_mean_nll(model: &LlamaModel, tokens: &[u32]) -> Result<f64> {
    if tokens.len() < 2 {
        return Ok(0.0);
    }
    let (_, nlls) = eval_kl_and_nlls(model, tokens, 1)?;
    let mut sum_nll = 0.0_f64;
    for &x in &nlls {
        sum_nll += x;
    }
    Ok(sum_nll / (nlls.len() as f64))
}

fn mean_nonsink_head_mass_t0(tap: &AttentionWeightsTap) -> Result<Vec<f64>> {
    let &[h, q, tk] = tap.weights.shape() else {
        return Err(Error::InvalidArgument("expected 3D [H, Q, T_k] attention tap".into()));
    };
    let vals = tap.weights.try_astype(Dtype::F32)?.to_vec()?;
    if q == 0 || tk == 0 {
        return Ok(vec![0.0; h]);
    }
    let skip_sink = usize::from(tap.key_offset == 0 && tk > 1);
    let inv_q = 1.0_f64 / (q as f64);
    let mut out = vec![0.0_f64; h];
    for head in 0..h {
        let mut s = 0.0_f64;
        for qi in 0..q {
            let row = &vals[(head * q + qi) * tk..(head * q + qi + 1) * tk];
            for &w in &row[skip_sink..] {
                s += f64::from(w);
            }
        }
        out[head] = s * inv_q;
    }
    Ok(out)
}

fn mean_vec_f64(arr: &rustymetal::Array) -> Result<Vec<f64>> {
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

fn extract_router_sparse(tap: &rustymetal::steer::MlpActivationTap) -> Result<Option<SparseRouterSeq>> {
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
    check_config_not_quantized(&args.model)?;
    if let Some(ckpt_dir) = &args.save_checkpoint {
        let _ = rustymetal::finetune::export::check_patched_export_dirs(&args.model, ckpt_dir)?;
    }
    let tok = Tokenizer::from_file(args.model.join("tokenizer.json"))?;
    let mut model = LlamaModel::load(&args.model, args.device)?;
    check_wsp_supported(&model)?;
    check_dense_float_weights(&model)?;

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

    // Baseline KL reference logits + early/late per-token NLLs on first rollout sequence.
    let kl_seq = base_rollouts[0].tokens.clone();
    let kl_prompt_len = prompt_ids[0].len();
    let (base_logits, base_seq_nlls) = eval_kl_and_nlls(&model, &kl_seq, kl_prompt_len)?;
    let base_ppl_nll = match &corpus_ids {
        Some(c) => Some(eval_mean_nll(&model, c)?),
        None => None,
    };

    let mut session = WeightEditSession::new(&model)?;
    let mut last_kl = 0.0_f64;
    let mut last_ppl_rel: Option<f64> = None;
    let mut last_nll_drift: Option<f64> = None;
    let mut last_router_passed: Option<bool> = None;
    let mut accepted_any = false;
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

        // Probe pre-MLP residual direction on target_layer + chunked MLP taps (4 probe forwards).
        if !neg_pos.is_empty() && !pos_pos.is_empty() && budget.take(4) {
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
                        && budget.take(2)
                    {
                        let neg_at = model.attention_weights_at(neg_seq, &[target_layer], &neg_pos, args.layer_chunk)?;
                        let pos_at = model.attention_weights_at(pos_seq, &[target_layer], &pos_pos, args.layer_chunk)?;
                        if let (Some(nt), Some(pt)) = (neg_at.first().and_then(Option::as_ref), pos_at.first().and_then(Option::as_ref)) {
                            let neg_mass = mean_nonsink_head_mass_t0(nt)?;
                            let pos_mass = mean_nonsink_head_mass_t0(pt)?;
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

            // 3. Evaluate candidate edits within hard forward budget (short-circuiting on guard failure).
            for (ttarget, d_unit, op) in candidates {
                if !budget.take(1) {
                    break;
                }
                session.snapshot();
                if session.apply(&mut model, &op).is_err() {
                    let _ = session.rollback(&mut model);
                    continue;
                }

                let (edit_logits, edit_seq_nlls) = eval_kl_and_nlls(&model, &kl_seq, kl_prompt_len)?;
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
                    let new_taps = model.mlp_activations_at(neg_seq, &[target_layer], Some(&neg_pos), args.layer_chunk)?;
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

    // 4. Write deterministic edits.json (`schema_version: 2`) and optional patched checkpoint.
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let session_doc = json::parse(&session.edits_json())?;
    let top_ops = session_doc
        .get("ops")
        .cloned()
        .unwrap_or_else(|| Json::Array(Vec::new()));
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(2)),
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
    std::fs::write(&out_path, out_doc.to_json())
        .map_err(|e| Error::Io(format!("{}: {e}", out_path.display())))?;
    if let Some(ckpt_dir) = &args.save_checkpoint {
        let patches = rustymetal::wsp::report::collect_patched_tensors(&model, &args.model, &session)?;
        save_patched_safetensors(
            &args.model,
            ckpt_dir,
            &patches,
            &PatchOpts { copy_shards: args.copy_shards },
        )?;
        println!("{}", out_path.display());
        println!("checkpoint: {}", ckpt_dir.display());
    } else {
        println!("{}", out_path.display());
    }
    Ok(())
}
