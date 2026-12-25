//! Qwen4 token-wise WSP attribution in pulled-back weight space.

use super::{
    ColumnScore, Dtype, Error, ExpertTarget, LlamaModel, MlpActivationTap, Result,
    check_wsp_supported, extract_moe_tap_host, read_matrix_f32_slice, resolve_expert_target,
};

/// Score Qwen4 routed columns with a separate readout pullback per token. Routing and
/// hyper-connection writes contribute once, before aggregating over the two sets of positions.
pub fn locate_qwen4_expert_columns(
    model: &LlamaModel,
    layer: usize,
    expert: usize,
    neg: (&MlpActivationTap, &crate::Array),
    pos: (&MlpActivationTap, &crate::Array),
    top_k: usize,
) -> Result<Vec<ColumnScore>> {
    check_wsp_supported(model)?;
    let (w, _, d_model, d_ff, _, _) = resolve_expert_target(model, layer, ExpertTarget::MoeDown, expert)?;
    let w = read_matrix_f32_slice(w, expert * d_model * d_ff, d_model, d_ff)?;
    let mut scores = vec![0.0; d_ff];
    for ((tap, dirs), sign) in [(neg, 1.0_f64), (pos, -1.0_f64)] {
        let tap = extract_moe_tap_host(tap, layer)?;
        if dirs.shape() != [tap.tokens, d_model] || tap.d_ff != d_ff {
            return Err(Error::InvalidArgument("Qwen4 pullback does not match routed activation shape".into()));
        }
        let dirs = dirs.try_astype(Dtype::F32)?.to_vec()?;
        let weight = sign / tap.tokens as f64;
        for (t, dir) in dirs.chunks_exact(d_model).enumerate() {
            for k in 0..tap.top_k {
                let slot = t * tap.top_k + k;
                if tap.idx_u32[slot] as usize != expert {
                    continue;
                }
                let r = weight * f64::from(tap.w_f32[slot]);
                let acts = &tap.a_f32[slot * d_ff..(slot + 1) * d_ff];
                for (col, (score, &act)) in scores.iter_mut().zip(acts).enumerate() {
                    let mut dot = 0.0_f64;
                    for (row, &d) in dir.iter().enumerate() {
                        dot += f64::from(d) * f64::from(w[row * d_ff + col]);
                    }
                    *score += (dot * f64::from(act)) * r;
                }
            }
        }
    }
    let mut scores: Vec<_> = scores.into_iter().enumerate()
        .filter(|(_, score)| score.is_finite() && *score > 0.0)
        .map(|(col, score)| ColumnScore { layer, expert: Some(expert), col, score })
        .collect();
    scores.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.col.cmp(&b.col)));
    scores.truncate(top_k);
    Ok(scores)
}


/// Rank QSA heads using a separate attention-output pullback at each token.
pub fn locate_qwen4_attention_heads(
    model: &LlamaModel,
    layer: usize,
    neg: (&crate::steer::AttentionOInputTap, &crate::Array),
    pos: (&crate::steer::AttentionOInputTap, &crate::Array),
) -> Result<Vec<super::HeadScore>> {
    use crate::wsp::ops::{ColumnTarget, resolve_column_target};
    check_wsp_supported(model)?;
    let (w, d, width, _, _) = resolve_column_target(model, layer, ColumnTarget::AttnOut)?;
    let (heads, hd) = crate::wsp::detach::wsp_attn_head_geometry(model, layer)?;
    if width != heads * hd {
        return Err(Error::Internal("Qwen4 output projection width does not match head geometry".into()));
    }
    let w = read_matrix_f32_slice(w, 0, d, width)?;
    let mut scores = vec![0.0_f64; heads];
    for ((tap, dirs), sign) in [(neg, 1.0_f64), (pos, -1.0_f64)] {
        let rows = tap.o_input.shape()[0];
        if dirs.shape() != [rows, d] || tap.o_input.shape() != [rows, width] || rows == 0 {
            return Err(Error::InvalidArgument("Qwen4 attention pullback does not match tap shape".into()));
        }
        let dirs = dirs.try_astype(Dtype::F32)?.to_vec()?;
        let acts = tap.o_input.try_astype(Dtype::F32)?.to_vec()?;
        let weight = sign / rows as f64;
        for (dir, act) in dirs.chunks_exact(d).zip(acts.chunks_exact(width)) {
            for (head, score) in scores.iter_mut().enumerate() {
                for col in head * hd..(head + 1) * hd {
                    let mut dot = 0.0_f64;
                    for (row, &x) in dir.iter().enumerate() {
                        dot += f64::from(x) * f64::from(w[row * width + col]);
                    }
                    *score += (dot * f64::from(act[col])) * weight;
                }
            }
        }
    }
    let mut scores: Vec<_> = scores.into_iter().enumerate().filter(|(_, score)| score.is_finite() && *score > 0.0)
        .map(|(head, score)| super::HeadScore { layer, head, score }).collect();
    scores.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.head.cmp(&b.head)));
    Ok(scores)
}
