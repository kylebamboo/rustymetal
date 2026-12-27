//! T0 logit distributions and KL divergence in fixed ascending index order.

use crate::rope::{exp_f64, ln_f64};
use std::cmp::Ordering;

fn log_normalizer_t0(xs: &[f32]) -> (f64, f64) {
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
    (max_v, ln_f64(sum_exp))
}

/// T0 log-softmax of a finite, nonempty logit vector in WSP's operation order.
pub fn log_softmax_t0(xs: &[f32]) -> Vec<f64> {
    let (max_v, log_sum) = log_normalizer_t0(xs);
    let lse = max_v + log_sum;
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        out.push(f64::from(x) - lse);
    }
    out
}

/// T0 log-softmax of finite, nonempty logits, subtracting the maximum before the
/// log normalizer so large common offsets cannot round away that normalizer.
pub fn log_softmax_t0_shifted(xs: &[f32]) -> Vec<f64> {
    let (max_v, log_sum) = log_normalizer_t0(xs);
    xs.iter()
        .map(|&x| (f64::from(x) - max_v) - log_sum)
        .collect()
}

/// T0 host `f64` KL divergence `KL(P || Q)` between two equal-length finite logit vectors
/// (`P = softmax(baseline)`, `Q = softmax(edited)`), computed with owned [`exp_f64`] and [`ln_f64`] in fixed ascending index order.
pub fn kl_divergence_logits_t0(baseline: &[f32], edited: &[f32]) -> Result<f64, String> {
    kl_divergence_t0(baseline, edited, log_softmax_t0)
}

/// T0 host `f64` KL divergence `KL(P || Q)` using shifted log-softmax.
pub fn kl_divergence_logits_t0_shifted(baseline: &[f32], edited: &[f32]) -> Result<f64, String> {
    kl_divergence_t0(baseline, edited, log_softmax_t0_shifted)
}

fn kl_divergence_t0(
    baseline: &[f32],
    edited: &[f32],
    log_softmax: fn(&[f32]) -> Vec<f64>,
) -> Result<f64, String> {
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
    let lp = log_softmax(baseline);
    let lq = log_softmax(edited);
    let mut kl = 0.0_f64;
    for i in 0..lp.len() {
        let p = exp_f64(lp[i]);
        if p > 0.0 {
            kl += p * (lp[i] - lq[i]);
        }
    }
    Ok(if kl < 0.0 { 0.0 } else { kl })
}

/// T0 perplexity `exp_f64(mean_nll)` using owned [`exp_f64`].
pub fn ppl_from_mean_nll_t0(mean_nll: f64) -> Result<f64, String> {
    if !mean_nll.is_finite() {
        return Err(format!(
            "ppl_from_mean_nll_t0: mean_nll must be finite, got {mean_nll}"
        ));
    }
    let ppl = exp_f64(mean_nll);
    if !ppl.is_finite() || ppl <= 0.0 {
        return Err(format!(
            "ppl_from_mean_nll_t0: exp_f64({mean_nll}) produced non-finite or non-positive ppl ({ppl})"
        ));
    }
    Ok(ppl)
}

#[inline]
fn kl_term_nats_t0(p: f64, m: f64) -> f64 {
    if p > 0.0 && m > 0.0 {
        let ratio = p / m;
        if ratio >= f64::MIN_POSITIVE {
            p * ln_f64(ratio)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

fn normalize_sparse_into_t0(
    raw: &[(u16, f32)],
    token_idx: usize,
    side: &str,
    buf: &mut Vec<(u16, f64)>,
) -> Result<(), String> {
    buf.clear();
    for &(expert_id, w) in raw {
        if !w.is_finite() {
            return Err(format!(
                "moe_router_drift_t0: non-finite {side} weight at token {token_idx}"
            ));
        }
        if w < 0.0 {
            return Err(format!(
                "moe_router_drift_t0: negative {side} weight at token {token_idx}"
            ));
        }
        buf.push((expert_id, f64::from(w)));
    }
    buf.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.to_bits().cmp(&b.1.to_bits())));

    let mut write = 0usize;
    for read in 0..buf.len() {
        let (id, val) = buf[read];
        if write > 0 && buf[write - 1].0 == id {
            buf[write - 1].1 += val;
        } else {
            buf[write] = (id, val);
            write += 1;
        }
    }
    buf.truncate(write);
    buf.retain(|&(_, val)| val > 0.0);

    let mut mass = 0.0_f64;
    for &(_, val) in buf.iter() {
        mass += val;
    }
    if mass <= 0.0 || !mass.is_finite() {
        return Err(format!(
            "moe_router_drift_t0: zero simplex mass at token {token_idx}"
        ));
    }
    for &mut (_, ref mut val) in buf.iter_mut() {
        *val /= mass;
    }
    Ok(())
}

/// Per-sequence mean sparse MoE router drift metrics `(tokens, mean_jaccard, mean_tv, mean_d_js_nats)`
/// computed in host T0 `f64` (owned `ln_f64`, ascending `expert_id`, zero FMA).
pub fn moe_router_drift_t0<S: AsRef<[(u16, f32)]>>(
    base_seq: &[S],
    new_seq: &[S],
) -> Result<(usize, f64, f64, f64), String> {
    if base_seq.len() != new_seq.len() {
        return Err(format!(
            "moe_router_drift_t0: sequence length mismatch ({} vs {})",
            base_seq.len(),
            new_seq.len()
        ));
    }
    if base_seq.is_empty() {
        return Err("moe_router_drift_t0: sequence must be non-empty".into());
    }

    let max_k = base_seq
        .iter()
        .chain(new_seq.iter())
        .map(|s| s.as_ref().len())
        .max()
        .unwrap_or(0);
    let mut base_buf: Vec<(u16, f64)> = Vec::with_capacity(max_k);
    let mut new_buf: Vec<(u16, f64)> = Vec::with_capacity(max_k);

    let mut sum_jaccard = 0.0_f64;
    let mut sum_tv = 0.0_f64;
    let mut sum_js = 0.0_f64;

    for (t, (b_raw, n_raw)) in base_seq.iter().zip(new_seq.iter()).enumerate() {
        normalize_sparse_into_t0(b_raw.as_ref(), t, "baseline", &mut base_buf)?;
        normalize_sparse_into_t0(n_raw.as_ref(), t, "edited", &mut new_buf)?;

        let mut i = 0usize;
        let mut j = 0usize;
        let mut union_count = 0usize;
        let mut inter_count = 0usize;
        let mut tv = 0.0_f64;
        let mut js = 0.0_f64;

        while i < base_buf.len() || j < new_buf.len() {
            let (p, q) = match (base_buf.get(i), new_buf.get(j)) {
                (Some(&(bi, bp)), Some(&(ni, nq))) => match bi.cmp(&ni) {
                    Ordering::Less => {
                        i += 1;
                        (bp, 0.0)
                    }
                    Ordering::Greater => {
                        j += 1;
                        (0.0, nq)
                    }
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                        inter_count += 1;
                        (bp, nq)
                    }
                },
                (Some(&(_, bp)), None) => {
                    i += 1;
                    (bp, 0.0)
                }
                (None, Some(&(_, nq))) => {
                    j += 1;
                    (0.0, nq)
                }
                (None, None) => break,
            };
            union_count += 1;
            let m = 0.5 * (p + q);
            tv += 0.5 * (p - q).abs();
            js += 0.5 * (kl_term_nats_t0(p, m) + kl_term_nats_t0(q, m));
        }

        sum_jaccard += (inter_count as f64) / (union_count as f64);
        sum_tv += tv;
        sum_js += js;
    }

    let n = base_seq.len();
    let inv_n = 1.0_f64 / (n as f64);
    Ok((n, sum_jaccard * inv_n, sum_tv * inv_n, sum_js * inv_n))
}
