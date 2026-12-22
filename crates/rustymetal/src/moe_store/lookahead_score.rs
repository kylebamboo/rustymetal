//! Deterministic `T0` `f64` RMSNorm, activation, and non-finite-filtered group-limited top-k
//! selection helpers for [`super::lookahead_router::LookaheadRouterWeights`].

#![deny(unsafe_code)]

use super::lookahead_router::LookaheadRoutingActivation;

pub(super) fn rms_norm_t0(hidden: &[f32], gamma: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(hidden.len());
    if let Some(g) = gamma {
        let mut sum_sq = 0.0_f64;
        for &v in hidden {
            let d = f64::from(v);
            sum_sq += d * d;
        }
        let rms = reference::ops::sqrt_f64(sum_sq / (hidden.len() as f64) + eps);
        let inv_rms = if rms == 0.0 { 0.0 } else { 1.0_f64 / rms };
        for (&v, &gv) in hidden.iter().zip(g.iter()) {
            out.push(f64::from(v) * inv_rms * f64::from(gv));
        }
    } else {
        for &v in hidden {
            out.push(f64::from(v));
        }
    }
    out
}

fn sigmoid_f64_t0(x: f64) -> f64 {
    if x.is_nan() { return f64::NAN; }
    if x >= 700.0 { return 1.0; }
    if x <= -700.0 { return 0.0; }
    1.0_f64 / (1.0_f64 + reference::rope::exp_f64(-x))
}

pub(super) fn apply_activation_and_bias(
    scores: &mut [f64],
    act: LookaheadRoutingActivation,
    post_bias: Option<&[f32]>,
) {
    match act {
        LookaheadRoutingActivation::Logits => {}
        LookaheadRoutingActivation::Sigmoid => {
            for s in scores.iter_mut() { *s = sigmoid_f64_t0(*s); }
        }
        LookaheadRoutingActivation::Softmax => {
            let max_v = scores.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
            if max_v.is_finite() {
                let mut sum = 0.0_f64;
                for s in scores.iter_mut() {
                    if s.is_finite() {
                        *s = reference::rope::exp_f64(*s - max_v);
                        sum += *s;
                    } else {
                        *s = f64::NAN;
                    }
                }
                let inv = if sum > 0.0 && sum.is_finite() { 1.0_f64 / sum } else { 0.0 };
                for s in scores.iter_mut() {
                    if s.is_finite() { *s *= inv; }
                }
            } else {
                for s in scores.iter_mut() { *s = f64::NAN; }
            }
        }
    }
    if let Some(b) = post_bias {
        for (s, &bv) in scores.iter_mut().zip(b.iter()) { *s += f64::from(bv); }
    }
}

pub(super) fn select_candidates_t0(
    scores: &[f64],
    n_group: usize,
    topk_group: usize,
    group_top2: bool,
    k_candidates: usize,
) -> Vec<u16> {
    let mut eligible: Vec<(u16, f64)> = Vec::with_capacity(scores.len());
    if n_group > 1 && topk_group < n_group {
        let g_sz = scores.len() / n_group;
        let use_top2 = group_top2 && g_sz >= 2;
        let mut grp_scores: Vec<(usize, f64)> = Vec::with_capacity(n_group);
        let mut finite_g: Vec<f64> = Vec::with_capacity(g_sz);
        for g in 0..n_group {
            finite_g.clear();
            let base = g * g_sz;
            for &s in &scores[base..base + g_sz] {
                if s.is_finite() { finite_g.push(s); }
            }
            if finite_g.is_empty() { continue; }
            finite_g.sort_unstable_by(|a, b| b.total_cmp(a));
            let g_sum = if use_top2 {
                finite_g.iter().take(2).copied().sum::<f64>()
            } else {
                finite_g[0]
            };
            if g_sum.is_finite() { grp_scores.push((g, g_sum)); }
        }
        grp_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(g, _) in grp_scores.iter().take(topk_group) {
            let base = g * g_sz;
            for (off, &s) in scores[base..base + g_sz].iter().enumerate() {
                if s.is_finite() { eligible.push(((base + off) as u16, s)); }
            }
        }
    } else {
        for (e, &s) in scores.iter().enumerate() {
            if s.is_finite() { eligible.push((e as u16, s)); }
        }
    }
    eligible.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    eligible.into_iter().take(k_candidates).map(|(e, _)| e).collect()
}
