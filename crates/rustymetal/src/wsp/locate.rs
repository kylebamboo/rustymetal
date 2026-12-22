//! T0 `f64` GLU-invariant signed differential localization (`wsp::locate`).
//!
//! Uses plain IEEE-754 `f64` `+ - * /` and correctly rounded IEEE-754 sqrt via
//! `reference::ops::sqrt_f64` (zero FMA), fixed ascending iteration order, deterministic
//! descending score with ascending `(layer, expert, col)` tie-break, and 1-expert-at-a-time
//! streaming for MoE layers.

use super::mutate::{check_wsp_supported, read_matrix_f32_slice};
pub use super::locate_ext::{
    locate_attention_heads_differential, locate_attention_heads_differential_t0,
    mean_attention_o_input_t0, mean_shared_expert_act_t0,
};
use super::ops::{
    ColumnTarget, ExpertTarget, effective_dir_f64, norm_f64, resolve_column_target,
    resolve_expert_target,
};
use crate::nn::{LlamaModel, Mixer};
use crate::steer::{MlpActivationKind, MlpActivationTap};
use crate::{Dtype, Error, Result};
use reference::ops::sqrt_f64;

/// Ranked down-projection or expert column candidate (`score > 0.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnScore {
    pub layer: usize,
    pub expert: Option<usize>,
    pub col: usize,
    pub score: f64,
}

/// Ranked attention head candidate (`score > 0.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadScore {
    pub layer: usize,
    pub head: usize,
    pub score: f64,
}

/// GLU-rescaling-invariant signed differential column scorer (NO `||W[:, col]||` denominator):
/// `score(col) = (d_eff^T W_down[:, col] / ||d_eff||_2) * (mean_act_neg[col] - mean_act_pos[col])`.
///
/// Returns `min(top_k, pos_scores.len())` strictly positive (`score > 0.0 && is_finite()`)
/// columns sorted descending by `total_cmp`, tie-breaking ascending by `col`.
pub fn locate_columns_differential_t0(
    w_down: &[f32],
    d_model: usize,
    d_ff: usize,
    d_eff: &[f64],
    mean_act_neg: &[f64],
    mean_act_pos: &[f64],
    top_k: usize,
) -> Result<Vec<(usize, f64)>> {
    locate_expert_columns_differential_t0(
        w_down,
        d_model,
        d_ff,
        d_eff,
        1.0_f32,
        mean_act_neg,
        mean_act_pos,
        top_k,
    )
}

/// Same as [`locate_columns_differential_t0`], multiplying `down_exps_scale_e` **exactly once**
/// into the column projection `d_eff^T (s_e * W_down[e, :, col]) / ||d_eff||_2`.
#[allow(clippy::too_many_arguments)]
pub fn locate_expert_columns_differential_t0(
    w_down: &[f32],
    d_model: usize,
    d_ff: usize,
    d_eff: &[f64],
    down_exps_scale_e: f32,
    mean_act_neg: &[f64],
    mean_act_pos: &[f64],
    top_k: usize,
) -> Result<Vec<(usize, f64)>> {
    if w_down.len() != d_model.saturating_mul(d_ff) {
        return Err(Error::InvalidArgument(format!(
            "locate_columns_differential_t0: w_down len {} != {d_model} * {d_ff}",
            w_down.len()
        )));
    }
    if d_eff.len() != d_model {
        return Err(Error::InvalidArgument(format!(
            "locate_columns_differential_t0: d_eff len {} != {d_model}",
            d_eff.len()
        )));
    }
    if mean_act_neg.len() != d_ff || mean_act_pos.len() != d_ff {
        return Err(Error::InvalidArgument(format!(
            "locate_columns_differential_t0: activation mean len ({}, {}) != {d_ff}",
            mean_act_neg.len(),
            mean_act_pos.len()
        )));
    }
    let s_e = f64::from(down_exps_scale_e);
    if !s_e.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "locate_expert_columns_differential_t0: non-finite down_exps_scale {down_exps_scale_e}"
        )));
    }

    let d_norm = norm_f64(d_eff);
    if !d_norm.is_finite() || d_norm == 0.0 || top_k == 0 {
        return Ok(Vec::new());
    }

    let mut pos_scores = Vec::new();
    for col in 0..d_ff {
        let mut dot = 0.0_f64;
        for row in 0..d_model {
            dot += d_eff[row] * (s_e * f64::from(w_down[row * d_ff + col]));
        }
        let proj = dot / d_norm;
        let delta_a = mean_act_neg[col] - mean_act_pos[col];
        let score = proj * delta_a;
        if score > 0.0 && score.is_finite() {
            pos_scores.push((col, score));
        }
    }
    pos_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pos_scores.truncate(top_k);
    Ok(pos_scores)
}

/// Unconditional router-weighted activation mean over ALL tokens in a span (`0.0` contributed
/// whenever expert `e` is not selected in top-k; eliminates `0.0 / 0.0 = NaN` on zero-fire spans):
/// `mean_act(e, col) = (1 / |T|) * sum_{t in T} r_{t,e} * a_{t,e,col}`.
///
/// NOTE: `r_{t,e}` is the pre-`down_exps_scale` router probability from `mlp_activations_at`;
/// `down_exps_scale[e]` is NOT multiplied here — it is multiplied **exactly once** inside
/// [`locate_expert_columns_differential_t0`].
pub fn unconditional_moe_mean_act_t0(
    token_fires: &[Option<(f32, &[f32])>],
    d_ff: usize,
) -> Result<Vec<f64>> {
    if token_fires.is_empty() {
        return Err(Error::InvalidArgument(
            "unconditional_moe_mean_act_t0: token_fires must be non-empty".into(),
        ));
    }
    let inv_t = 1.0_f64 / (token_fires.len() as f64);
    let mut acc = vec![0.0_f64; d_ff];
    for (ti, entry) in token_fires.iter().enumerate() {
        if let Some((pre_scale_prob, act)) = entry {
            if act.len() != d_ff {
                return Err(Error::InvalidArgument(format!(
                    "unconditional_moe_mean_act_t0: token {ti} act len {} != {d_ff}",
                    act.len()
                )));
            }
            let r_te = f64::from(*pre_scale_prob);
            if !r_te.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "unconditional_moe_mean_act_t0: non-finite router weight at token {ti}"
                )));
            }
            for j in 0..d_ff {
                acc[j] += r_te * f64::from(act[j]);
            }
        }
    }
    for v in &mut acc {
        *v *= inv_t;
    }
    Ok(acc)
}

/// Locate top-`k` strictly positive (`score > 0.0`) columns of a 2-D dense projection (`DenseMlp`,
/// `SharedExpert`, or `AttnOut`) at `layer`.
///
/// - When `(Some(mean_act_neg), Some(mean_act_pos))` are provided: uses GLU-invariant signed
///   differential displacement [`locate_columns_differential_t0`] (NO `||W[:, col]||` denominator).
/// - When activation stats are both `None`: uses explicit static alignment fallback
///   `|d_eff^T W[:, col]| / (||d_eff||_2 * ||W[:, col]||_2)`.
pub fn locate_down_proj_columns(
    model: &LlamaModel,
    layer: usize,
    target: ColumnTarget,
    d_res: &[f64],
    mean_act_neg: Option<&[f64]>,
    mean_act_pos: Option<&[f64]>,
    top_k: usize,
) -> Result<Vec<ColumnScore>> {
    check_wsp_supported(model)?;
    let (w, d_model, d_ff, _, pb) = resolve_column_target(model, layer, target)?;
    let d_eff = effective_dir_f64(model, layer, pb, d_res)?;
    let w_f32 = read_matrix_f32_slice(w, 0, d_model, d_ff)?;

    match (mean_act_neg, mean_act_pos) {
        (Some(neg), Some(pos)) => {
            let scored = locate_columns_differential_t0(&w_f32, d_model, d_ff, &d_eff, neg, pos, top_k)?;
            Ok(scored
                .into_iter()
                .map(|(col, score)| ColumnScore { layer, expert: None, col, score })
                .collect())
        }
        (None, None) => {
            if top_k == 0 {
                return Ok(Vec::new());
            }
            let d_norm = norm_f64(&d_eff);
            if !d_norm.is_finite() || d_norm == 0.0 {
                return Ok(Vec::new());
            }
            let mut col_buf = vec![0.0_f64; d_model];
            let mut scores = Vec::new();
            for col in 0..d_ff {
                let mut dot = 0.0_f64;
                for row in 0..d_model {
                    let v = f64::from(w_f32[row * d_ff + col]);
                    col_buf[row] = v;
                    dot += d_eff[row] * v;
                }
                let w_norm = norm_f64(&col_buf);
                if w_norm > 0.0 && w_norm.is_finite() {
                    let align = (dot.abs() / (d_norm * w_norm)).min(1.0);
                    if align > 0.0 && align.is_finite() {
                        scores.push(ColumnScore { layer, expert: None, col, score: align });
                    }
                }
            }
            scores.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| (a.layer, a.expert, a.col).cmp(&(b.layer, b.expert, b.col)))
            });
            scores.truncate(top_k);
            Ok(scores)
        }
        _ => Err(Error::InvalidArgument(
            "locate_down_proj_columns: mean_act_neg and mean_act_pos must both be Some or both None".into(),
        )),
    }
}

/// Locate top-`k` strictly positive attention heads at `layer` using per-head `o_proj` block
/// `[h * hd .. (h + 1) * hd)` (respecting per-layer `gl.head_dim` on Gemma 4).
/// Explicitly refuses `Mixer::Linear` layers with `Error::Unsupported`.
pub fn locate_attention_heads(
    model: &LlamaModel,
    layer: usize,
    d_res: &[f64],
    neg_head_mass: &[f64],
    pos_head_mass: &[f64],
    top_k: usize,
) -> Result<Vec<HeadScore>> {
    check_wsp_supported(model)?;
    if let Some(ink) = &model.inkling2 {
        if layer >= ink.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            )));
        }
    } else {
        let blk = model.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                model.layers.len()
            ))
        })?;
        if !matches!(blk.mixer, Mixer::Attention(_)) {
            return Err(Error::Unsupported(format!(
                "locate_attention_heads: layer {layer} is Mixer::Linear (no attention heads)"
            )));
        }
    }
    let num_heads = model.config.num_heads;
    let hd = match &model.gemma4 {
        Some(g4) => g4
            .layers
            .get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("Gemma 4 layer {layer} out of range")))?
            .head_dim,
        None => model.config.head_dim,
    };
    if neg_head_mass.len() != num_heads || pos_head_mass.len() != num_heads {
        return Err(Error::InvalidArgument(format!(
            "locate_attention_heads: head mass lens ({}, {}) != num_heads {num_heads}",
            neg_head_mass.len(),
            pos_head_mass.len()
        )));
    }
    let (w, d_model, in_features, _, pb) = resolve_column_target(model, layer, ColumnTarget::AttnOut)?;
    if in_features != num_heads * hd {
        return Err(Error::Internal(format!(
            "o_proj in_features {in_features} != num_heads ({num_heads}) * head_dim ({hd})"
        )));
    }
    let d_eff = effective_dir_f64(model, layer, pb, d_res)?;
    let d_norm = norm_f64(&d_eff);
    if !d_norm.is_finite() || d_norm == 0.0 || top_k == 0 {
        return Ok(Vec::new());
    }
    let w_f32 = read_matrix_f32_slice(w, 0, d_model, in_features)?;

    let mut scores = Vec::new();
    for h in 0..num_heads {
        let c0 = h * hd;
        let mut proj_sq = 0.0_f64;
        for col in c0..c0 + hd {
            let mut dot = 0.0_f64;
            for row in 0..d_model {
                dot += d_eff[row] * f64::from(w_f32[row * in_features + col]);
            }
            let p = dot / d_norm;
            proj_sq += p * p;
        }
        let head_proj = sqrt_f64(proj_sq);
        let delta_mass = neg_head_mass[h] - pos_head_mass[h];
        let score = head_proj * delta_mass;
        if score > 0.0 && score.is_finite() {
            scores.push(HeadScore { layer, head: h, score });
        }
    }
    scores.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (a.layer, a.head).cmp(&(b.layer, b.head)))
    });
    scores.truncate(top_k);
    Ok(scores)
}

struct MoeTapHost {
    tokens: usize,
    top_k: usize,
    d_ff: usize,
    idx_u32: Vec<u32>,
    w_f32: Vec<f32>,
    a_f32: Vec<f32>,
}

fn extract_moe_tap_host(tap: &MlpActivationTap, expected_layer: usize) -> Result<MoeTapHost> {
    if tap.layer != expected_layer {
        return Err(Error::InvalidArgument(format!(
            "locate_moe_expert_columns: tap layer {} != requested layer {expected_layer}",
            tap.layer
        )));
    }
    let (idx, weights, expert_act) = match &tap.kind {
        MlpActivationKind::Moe { idx, weights, expert_act, .. }
        | MlpActivationKind::Gemma4Parallel { idx, weights, expert_act, .. } => (idx, weights, expert_act),
        MlpActivationKind::Dense { .. } => {
            return Err(Error::InvalidArgument(format!(
                "locate_moe_expert_columns: layer {expected_layer} tap is Dense, not MoE"
            )));
        }
    };
    let &[tokens, top_k, d_ff] = expert_act.shape() else {
        return Err(Error::InvalidArgument(format!(
            "locate_moe_expert_columns: expected [T, K, I_e] expert_act, got {:?}",
            expert_act.shape()
        )));
    };
    if tokens == 0 {
        return Err(Error::InvalidArgument(
            "locate_moe_expert_columns: tap has 0 tokens".into(),
        ));
    }
    let tk = tokens.checked_mul(top_k).ok_or_else(|| {
        Error::InvalidArgument("locate_moe_expert_columns: tokens * top_k overflow".into())
    })?;
    if idx.dtype() != Dtype::U32 {
        return Err(Error::InvalidArgument(format!(
            "locate_moe_expert_columns: expected U32 idx tensor, got {:?}",
            idx.dtype()
        )));
    }
    if idx.size() != tk || weights.size() != tk {
        return Err(Error::InvalidArgument(format!(
            "locate_moe_expert_columns: idx/weights size ({}, {}) != tokens * top_k ({tk})",
            idx.size(),
            weights.size()
        )));
    }
    let idx_u32 = idx.to_bits()?;
    let w_f32 = weights.try_astype(Dtype::F32)?.to_vec()?;
    let a_f32 = expert_act.try_astype(Dtype::F32)?.to_vec()?;
    Ok(MoeTapHost { tokens, top_k, d_ff, idx_u32, w_f32, a_f32 })
}

fn accumulate_unconditional_means_all_experts(
    num_e: usize,
    tap: &MoeTapHost,
) -> Result<Vec<Vec<f64>>> {
    let inv_t = 1.0_f64 / (tap.tokens as f64);
    let mut means = vec![vec![0.0_f64; tap.d_ff]; num_e];
    for tok in 0..tap.tokens {
        for slot in 0..tap.top_k {
            let flat = tok * tap.top_k + slot;
            let e = tap.idx_u32[flat] as usize;
            if e >= num_e {
                return Err(Error::InvalidArgument(format!(
                    "locate_moe_expert_columns: expert index {e} >= {num_e}"
                )));
            }
            let r_te = f64::from(tap.w_f32[flat]);
            if !r_te.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "locate_moe_expert_columns: non-finite router weight at token {tok} slot {slot}"
                )));
            }
            let act_off = flat * tap.d_ff;
            let acc = &mut means[e];
            for (dst, &src) in acc.iter_mut().zip(&tap.a_f32[act_off..act_off + tap.d_ff]) {
                *dst += r_te * f64::from(src);
            }
        }
    }
    for acc in &mut means {
        for v in acc {
            *v *= inv_t;
        }
    }
    Ok(means)
}

/// Stream 1 expert `[D, I_e]` at a time across all `E` experts (`FeedForward::Moe` or Gemma 4
/// `Gemma4MoeBranch`), scoring each `(expert, col)` with GLU-invariant signed differential
/// displacement and unconditional router-weighted activation means.
///
/// Multiplies Gemma 4 `down_exps_scale[e]` **exactly once** (never zero or twice) and returns
/// `min(top_k, pos_scores.len())` strictly positive (`score > 0.0`) entries.
pub fn locate_moe_expert_columns(
    model: &LlamaModel,
    layer: usize,
    target: ExpertTarget,
    d_res: &[f64],
    neg_tap: &MlpActivationTap,
    pos_tap: &MlpActivationTap,
    top_k: usize,
) -> Result<Vec<ColumnScore>> {
    check_wsp_supported(model)?;
    let (w, num_e, d_model, d_ff, _, pb) = resolve_expert_target(model, layer, target, 0)?;
    let d_eff = effective_dir_f64(model, layer, pb, d_res)?;

    let neg_host = extract_moe_tap_host(neg_tap, layer)?;
    let pos_host = extract_moe_tap_host(pos_tap, layer)?;
    if neg_host.d_ff != d_ff || pos_host.d_ff != d_ff {
        return Err(Error::InvalidArgument(format!(
            "locate_moe_expert_columns: tap intermediate dim ({}, {}) != {d_ff}",
            neg_host.d_ff, pos_host.d_ff
        )));
    }
    let neg_means = accumulate_unconditional_means_all_experts(num_e, &neg_host)?;
    let pos_means = accumulate_unconditional_means_all_experts(num_e, &pos_host)?;

    let down_scales: Option<Vec<f32>> = match target {
        ExpertTarget::Gemma4MoeDown => {
            let g4 = model.gemma4.as_ref().ok_or_else(|| {
                Error::InvalidArgument("Gemma4MoeDown requires a Gemma 4 model".into())
            })?;
            let gl = g4
                .layers
                .get(layer)
                .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of range")))?;
            let moe = gl.moe.as_ref().ok_or_else(|| {
                Error::InvalidArgument(format!("Gemma 4 layer {layer} has no MoE branch"))
            })?;
            match &moe.down_exps_scale {
                Some(arr) => {
                    let v = arr.to_vec()?;
                    if v.len() != num_e {
                        return Err(Error::InvalidArgument(format!(
                            "locate_moe_expert_columns: down_exps_scale len {} != num_experts {num_e}",
                            v.len()
                        )));
                    }
                    Some(v)
                }
                None => None,
            }
        }
        ExpertTarget::MoeDown => None,
    };

    if top_k == 0 {
        return Ok(Vec::new());
    }

    let mut all_pos = Vec::new();
    let expert_stride = d_model * d_ff;
    // Stream strictly 1 expert `[D, I_e]` at a time so `[128, D, I_e]` is never materialized in F32.
    for e in 0..num_e {
        let s_e = down_scales.as_ref().map_or(1.0_f32, |v| v[e]);
        let w_e = read_matrix_f32_slice(w, e * expert_stride, d_model, d_ff)?;
        let scored = locate_expert_columns_differential_t0(
            &w_e,
            d_model,
            d_ff,
            &d_eff,
            s_e,
            &neg_means[e],
            &pos_means[e],
            top_k,
        )?;
        for (col, score) in scored {
            all_pos.push(ColumnScore { layer, expert: Some(e), col, score });
        }
    }
    all_pos.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (a.layer, a.expert, a.col).cmp(&(b.layer, b.expert, b.col)))
    });
    all_pos.truncate(top_k);
    Ok(all_pos)
}

/// Per-virtual-slot pulled direction and differential activation means for
/// [`locate_columns_multipass_t0`].
#[derive(Clone, Copy, Debug)]
pub struct PassSlotInput<'a> {
    pub slot_il: usize,
    pub d_eff: &'a [f64],
    pub mean_act_neg: &'a [f64],
    pub mean_act_pos: &'a [f64],
}

/// Signed multi-pass T0 `f64` differential column locator (`docs/FP_CONTRACT_WSP.md` §9.3).
///
/// - When `slots.len() == 1`, delegates directly to [`locate_columns_differential_t0`] and returns
///   those exact bits (`0-ULP`, zero extra `+ 0.0`).
/// - When `slots.len() > 1`, computes each pass's signed score
///   `(d_eff_il^T W[:, col] / ||d_eff_il||_2) * (mean_act_neg_il[col] - mean_act_pos_il[col])`,
///   sums in strictly ascending `slot_il` order (`total = s0; total += si`), and filters
///   `total > 0.0 && total.is_finite()` **only after** summing across all passes.
pub fn locate_columns_multipass_t0(
    w_down: &[f32],
    d_model: usize,
    d_ff: usize,
    slots: &[PassSlotInput<'_>],
    top_k: usize,
) -> Result<Vec<(usize, f64)>> {
    if slots.is_empty() {
        return Err(Error::InvalidArgument(
            "locate_columns_multipass_t0: slots must be non-empty".into(),
        ));
    }
    if slots.len() == 1 {
        let s = slots[0];
        return locate_columns_differential_t0(
            w_down,
            d_model,
            d_ff,
            s.d_eff,
            s.mean_act_neg,
            s.mean_act_pos,
            top_k,
        );
    }
    if w_down.len() != d_model.saturating_mul(d_ff) {
        return Err(Error::InvalidArgument(format!(
            "locate_columns_multipass_t0: w_down len {} != {d_model} * {d_ff}",
            w_down.len()
        )));
    }
    for s in slots {
        if s.d_eff.len() != d_model {
            return Err(Error::InvalidArgument(format!(
                "locate_columns_multipass_t0: slot {} d_eff len {} != {d_model}",
                s.slot_il,
                s.d_eff.len()
            )));
        }
        if s.mean_act_neg.len() != d_ff || s.mean_act_pos.len() != d_ff {
            return Err(Error::InvalidArgument(format!(
                "locate_columns_multipass_t0: slot {} activation mean len ({}, {}) != {d_ff}",
                s.slot_il,
                s.mean_act_neg.len(),
                s.mean_act_pos.len()
            )));
        }
    }
    if top_k == 0 {
        return Ok(Vec::new());
    }

    let mut ordered: Vec<usize> = (0..slots.len()).collect();
    ordered.sort_by_key(|&i| (slots[i].slot_il, i));
    let norms: Vec<f64> = ordered.iter().map(|&i| norm_f64(slots[i].d_eff)).collect();

    let mut pos_scores = Vec::new();
    for col in 0..d_ff {
        let mut total = 0.0_f64;
        for (ord_k, &slot_idx) in ordered.iter().enumerate() {
            let s = slots[slot_idx];
            let d_norm = norms[ord_k];
            let pass_score = if !d_norm.is_finite() {
                f64::NAN
            } else if d_norm == 0.0 {
                0.0_f64
            } else {
                let mut dot = 0.0_f64;
                for row in 0..d_model {
                    dot += s.d_eff[row] * f64::from(w_down[row * d_ff + col]);
                }
                let proj = dot / d_norm;
                let delta_a = s.mean_act_neg[col] - s.mean_act_pos[col];
                proj * delta_a
            };
            if ord_k == 0 {
                total = pass_score;
            } else {
                total += pass_score;
            }
        }
        if total > 0.0 && total.is_finite() {
            pos_scores.push((col, total));
        }
    }
    pos_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pos_scores.truncate(top_k);
    Ok(pos_scores)
}

/// Per-virtual-slot residual contrast and unconditional MoE activation means (`[E][I_e]`) for
/// [`locate_moe_expert_columns_looped`].
#[derive(Clone, Copy, Debug)]
pub struct MoePassSlotInput<'a> {
    pub slot_il: usize,
    pub d_res: &'a [f64],
    pub mean_act_neg: &'a [Vec<f64>],
    pub mean_act_pos: &'a [Vec<f64>],
}

/// Multi-pass wrapper around [`locate_columns_multipass_t0`] for a 2-D dense projection at
/// physical `layer` (`AttnOut`, `DenseMlp`, or `SharedExpert`), pulling each virtual slot's
/// residual contrast `d_eff` (= raw `d_res_il`) through [`effective_dir_f64`] before scoring.
pub fn locate_down_proj_columns_looped(
    model: &LlamaModel,
    layer: usize,
    target: ColumnTarget,
    slots: &[PassSlotInput<'_>],
    top_k: usize,
) -> Result<Vec<ColumnScore>> {
    check_wsp_supported(model)?;
    if slots.is_empty() {
        return Err(Error::InvalidArgument(
            "locate_down_proj_columns_looped: slots must be non-empty".into(),
        ));
    }
    let (w, d_model, d_ff, _, pb) = resolve_column_target(model, layer, target)?;
    let mut pulled = Vec::with_capacity(slots.len());
    for s in slots {
        pulled.push(effective_dir_f64(model, layer, pb, s.d_eff)?);
    }
    let w_f32 = read_matrix_f32_slice(w, 0, d_model, d_ff)?;
    let inputs: Vec<PassSlotInput<'_>> = slots
        .iter()
        .zip(&pulled)
        .map(|(s, d_eff)| PassSlotInput {
            slot_il: s.slot_il,
            d_eff,
            mean_act_neg: s.mean_act_neg,
            mean_act_pos: s.mean_act_pos,
        })
        .collect();
    let scored = locate_columns_multipass_t0(&w_f32, d_model, d_ff, &inputs, top_k)?;
    Ok(scored
        .into_iter()
        .map(|(col, score)| ColumnScore { layer, expert: None, col, score })
        .collect())
}

/// Multi-pass MoE expert column locator for looped Inkling 2 `Experts::Dense` layers, streaming
/// 1 expert `[D, I_e]` at a time and scoring across virtual slots via [`locate_columns_multipass_t0`].
pub fn locate_moe_expert_columns_looped(
    model: &LlamaModel,
    layer: usize,
    target: ExpertTarget,
    slots: &[MoePassSlotInput<'_>],
    top_k: usize,
) -> Result<Vec<ColumnScore>> {
    check_wsp_supported(model)?;
    if slots.is_empty() {
        return Err(Error::InvalidArgument(
            "locate_moe_expert_columns_looped: slots must be non-empty".into(),
        ));
    }
    let (w, num_e, d_model, d_ff, _, pb) = resolve_expert_target(model, layer, target, 0)?;
    let mut pulled = Vec::with_capacity(slots.len());
    for s in slots {
        if s.mean_act_neg.len() != num_e || s.mean_act_pos.len() != num_e {
            return Err(Error::InvalidArgument(format!(
                "locate_moe_expert_columns_looped: slot {} expert count ({}, {}) != {num_e}",
                s.slot_il,
                s.mean_act_neg.len(),
                s.mean_act_pos.len()
            )));
        }
        pulled.push(effective_dir_f64(model, layer, pb, s.d_res)?);
    }
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let mut all_pos = Vec::new();
    let expert_stride = d_model * d_ff;
    for e in 0..num_e {
        let w_e = read_matrix_f32_slice(w, e * expert_stride, d_model, d_ff)?;
        let inputs: Vec<PassSlotInput<'_>> = slots
            .iter()
            .zip(&pulled)
            .map(|(s, d_eff)| PassSlotInput {
                slot_il: s.slot_il,
                d_eff,
                mean_act_neg: &s.mean_act_neg[e],
                mean_act_pos: &s.mean_act_pos[e],
            })
            .collect();
        for (col, score) in locate_columns_multipass_t0(&w_e, d_model, d_ff, &inputs, top_k)? {
            all_pos.push(ColumnScore { layer, expert: Some(e), col, score });
        }
    }
    all_pos.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (a.layer, a.expert, a.col).cmp(&(b.layer, b.expert, b.col)))
    });
    all_pos.truncate(top_k);
    Ok(all_pos)
}
