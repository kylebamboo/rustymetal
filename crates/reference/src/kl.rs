//! T0 logit distributions and KL divergence in fixed ascending index order.

use crate::rope::{exp_f64, ln_f64};

/// T0 log-softmax of a finite, nonempty logit vector.
pub fn log_softmax_t0(xs: &[f32]) -> Vec<f64> {
    let mut max_v = f64::NEG_INFINITY;
    for &x in xs {
        let xf = f64::from(x);
        if xf > max_v {
            max_v = xf;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in xs {
        sum_exp += exp_f64(f64::from(x) - max_v);
    }
    let lse = max_v + ln_f64(sum_exp);
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        out.push(f64::from(x) - lse);
    }
    out
}

/// T0 host `f64` KL divergence `KL(P || Q)` between two equal-length finite logit vectors
/// (`P = softmax(baseline)`, `Q = softmax(edited)`), computed with owned [`exp_f64`] and [`ln_f64`] in fixed ascending index order.
pub fn kl_divergence_logits_t0(baseline: &[f32], edited: &[f32]) -> Result<f64, String> {
    if baseline.is_empty() || baseline.len() != edited.len() {
        return Err(format!(
            "kl_divergence_logits_t0 length mismatch: {} vs {}",
            baseline.len(),
            edited.len()
        ));
    }
    if baseline.iter().any(|v| !v.is_finite()) || edited.iter().any(|v| !v.is_finite()) {
        return Err("kl_divergence_logits_t0 requires finite logits".into());
    }
    let lp = log_softmax_t0(baseline);
    let lq = log_softmax_t0(edited);
    let mut kl = 0.0_f64;
    for i in 0..lp.len() {
        let p = exp_f64(lp[i]);
        if p > 0.0 {
            kl += p * (lp[i] - lq[i]);
        }
    }
    Ok(if kl < 0.0 { 0.0 } else { kl })
}
