//! Deterministic T0 acceptance guards for weight-space patching (WSP).
//!
//! All transcendentals use owned `reference::rope::{exp_f64, ln_f64}` and `reference::ops::sqrt_f64`
//! (zero platform libm), with fixed ascending index accumulation so accept/reject decisions are
//! bit-exact across runs and platforms.

use super::loop_detect::LoopReport;
use crate::{Error, Result};
use reference::ops::sqrt_f64;
use reference::rope::{exp_f64, ln_f64};
use std::cmp::Ordering;

/// Default maximum KL divergence `KL(baseline || edited)` (accepted via `<=`).
pub const DEFAULT_MAX_KL: f64 = 0.08;
/// Default maximum relative perplexity increase `(edited_ppl - base_ppl) / base_ppl` (`<=`).
pub const DEFAULT_MAX_PPL_REL_CHANGE: f64 = 0.01;
/// Default maximum double-difference late-sequence base-NLL drift in nats (`<=`).
pub const DEFAULT_MAX_NLL_DRIFT: f64 = 0.35;
/// Default minimum per-token sparse MoE top-k expert-set Jaccard overlap (`>=`).
pub const DEFAULT_MIN_ROUTER_JACCARD: f64 = 0.80;
/// Default maximum per-token sparse MoE Total Variation distance (`<=`).
pub const DEFAULT_MAX_ROUTER_TV: f64 = 0.10;
/// Default maximum per-token sparse MoE Jensen-Shannon divergence in nats (`<=`).
pub const DEFAULT_MAX_ROUTER_D_JS_NATS: f64 = 0.015;

pub(crate) fn log_softmax_t0(xs: &[f32]) -> Vec<f64> {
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
/// (`P = softmax(baseline)`, `Q = softmax(edited)`), computed with owned `reference::rope::{exp_f64,
/// ln_f64}` in fixed ascending index order.
pub fn kl_divergence_logits_t0(baseline: &[f32], edited: &[f32]) -> Result<f64> {
    if baseline.is_empty() || baseline.len() != edited.len() {
        return Err(Error::InvalidArgument(format!(
            "kl_divergence_logits_t0 length mismatch: {} vs {}",
            baseline.len(),
            edited.len()
        )));
    }
    if baseline.iter().any(|v| !v.is_finite()) || edited.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "kl_divergence_logits_t0 requires finite logits".into(),
        ));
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

/// Result of checking [`kl_divergence_logits_t0`] against `max_kl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KlGuardReport {
    pub kl: f64,
    pub max_kl: f64,
    pub passed: bool,
}

/// Evaluate `kl_divergence_logits_t0(baseline, edited) <= max_kl`.
///
/// Rejects NaN, infinite, or negative `max_kl` with `Error::InvalidArgument`.
pub fn check_kl_guard_t0(
    baseline: &[f32],
    edited: &[f32],
    max_kl: f64,
) -> Result<KlGuardReport> {
    if !max_kl.is_finite() || max_kl < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "check_kl_guard_t0: max_kl must be finite and >= 0, got {max_kl}"
        )));
    }
    let kl = kl_divergence_logits_t0(baseline, edited)?;
    let passed = kl.is_finite() && kl <= max_kl;
    Ok(KlGuardReport { kl, max_kl, passed })
}

/// T0 perplexity `exp_f64(mean_nll)` using owned `reference::rope::exp_f64`.
pub fn ppl_from_mean_nll_t0(mean_nll: f64) -> Result<f64> {
    if !mean_nll.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "ppl_from_mean_nll_t0: mean_nll must be finite, got {mean_nll}"
        )));
    }
    let ppl = exp_f64(mean_nll);
    if !ppl.is_finite() || ppl <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ppl_from_mean_nll_t0: exp_f64({mean_nll}) produced non-finite or non-positive ppl ({ppl})"
        )));
    }
    Ok(ppl)
}

/// Result of checking T0 perplexity relative change against `max_rel_change`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PplGuardReport {
    pub base_ppl: f64,
    pub edited_ppl: f64,
    pub rel_change: f64,
    pub max_rel_change: f64,
    pub passed: bool,
}

/// Evaluate T0 perplexity relative change `(edited_ppl - base_ppl) / base_ppl <= max_rel_change`.
pub fn check_ppl_guard_t0(
    base_mean_nll: f64,
    edited_mean_nll: f64,
    max_rel_change: f64,
) -> Result<PplGuardReport> {
    if !max_rel_change.is_finite() || max_rel_change < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "check_ppl_guard_t0: max_rel_change must be finite and >= 0, got {max_rel_change}"
        )));
    }
    let base_ppl = ppl_from_mean_nll_t0(base_mean_nll)?;
    let edited_ppl = ppl_from_mean_nll_t0(edited_mean_nll)?;
    let rel_change = (edited_ppl - base_ppl) / base_ppl;
    let passed = rel_change.is_finite() && rel_change <= max_rel_change;
    Ok(PplGuardReport { base_ppl, edited_ppl, rel_change, max_rel_change, passed })
}

/// Loop-rate guard comparison across a fixed prompt set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopRateGuardReport {
    pub prompt_count: usize,
    pub base_loop_count: usize,
    pub edited_loop_count: usize,
    pub resolved_prompts: usize,
    pub regressed_prompts: usize,
    pub base_loop_rate: f64,
    pub edited_loop_rate: f64,
    pub base_hit_token_limit_count: usize,
    pub edited_hit_token_limit_count: usize,
    pub passed: bool,
}

/// Evaluate the loop-rate guard: loop rate strictly drops on `>= 1` prompt and no prompt gains a
/// new loop. `hit_token_limit` is recorded as a soft signal and never causes a hard rejection.
pub fn check_loop_rate_guard(
    baseline: &[LoopReport],
    edited: &[LoopReport],
) -> Result<LoopRateGuardReport> {
    if baseline.is_empty() || baseline.len() != edited.len() {
        return Err(Error::InvalidArgument(format!(
            "check_loop_rate_guard: mismatched or empty prompt sets ({} vs {})",
            baseline.len(),
            edited.len()
        )));
    }
    let mut base_loop_count = 0usize;
    let mut edited_loop_count = 0usize;
    let mut resolved_prompts = 0usize;
    let mut regressed_prompts = 0usize;
    let mut base_hit_token_limit_count = 0usize;
    let mut edited_hit_token_limit_count = 0usize;

    for (b, e) in baseline.iter().zip(edited.iter()) {
        if b.repetition_loop {
            base_loop_count += 1;
        }
        if e.repetition_loop {
            edited_loop_count += 1;
        }
        if b.repetition_loop && !e.repetition_loop {
            resolved_prompts += 1;
        }
        if !b.repetition_loop && e.repetition_loop {
            regressed_prompts += 1;
        }
        if b.hit_token_limit {
            base_hit_token_limit_count += 1;
        }
        if e.hit_token_limit {
            edited_hit_token_limit_count += 1;
        }
    }

    let n = baseline.len();
    let nf = n as f64;
    let passed = resolved_prompts >= 1 && regressed_prompts == 0;
    Ok(LoopRateGuardReport {
        prompt_count: n,
        base_loop_count,
        edited_loop_count,
        resolved_prompts,
        regressed_prompts,
        base_loop_rate: (base_loop_count as f64) / nf,
        edited_loop_rate: (edited_loop_count as f64) / nf,
        base_hit_token_limit_count,
        edited_hit_token_limit_count,
        passed,
    })
}

/// Double-difference late-sequence base-NLL drift outcome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NllDriftStats {
    pub base_early_nll: f64,
    pub base_late_nll: f64,
    pub edited_early_nll: f64,
    pub edited_late_nll: f64,
    /// `(edited_late_nll - edited_early_nll) - (base_late_nll - base_early_nll)` in nats.
    pub dd_nll: f64,
    pub max_nll_drift: f64,
    pub passed: bool,
}

/// T0 double-difference late-sequence base-NLL drift guard:
/// `dd_nll = (edited_late_nll - edited_early_nll) - (base_late_nll - base_early_nll)`.
///
/// Passes iff `dd_nll.is_finite() && dd_nll <= max_nll_drift` (default `+0.35` nats).
pub fn base_nll_drift_t0(
    base_early_nll: f64,
    base_late_nll: f64,
    edited_early_nll: f64,
    edited_late_nll: f64,
    max_nll_drift: f64,
) -> Result<NllDriftStats> {
    if !base_early_nll.is_finite()
        || !base_late_nll.is_finite()
        || !edited_early_nll.is_finite()
        || !edited_late_nll.is_finite()
    {
        return Err(Error::InvalidArgument(
            "base_nll_drift_t0 requires finite mean NLL values".into(),
        ));
    }
    if !max_nll_drift.is_finite() || max_nll_drift < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "base_nll_drift_t0: max_nll_drift must be finite and >= 0, got {max_nll_drift}"
        )));
    }
    let dd_nll = (edited_late_nll - edited_early_nll) - (base_late_nll - base_early_nll);
    let passed = dd_nll.is_finite() && dd_nll <= max_nll_drift;
    Ok(NllDriftStats {
        base_early_nll,
        base_late_nll,
        edited_early_nll,
        edited_late_nll,
        dd_nll,
        max_nll_drift,
        passed,
    })
}

fn mean_f64_t0(values: &[f64], label: &str) -> Result<f64> {
    if values.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "base_nll_drift_from_slices_t0: {label} slice must be non-empty"
        )));
    }
    let mut sum = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "base_nll_drift_from_slices_t0: non-finite value in {label}"
            )));
        }
        sum += v;
    }
    Ok(sum / (values.len() as f64))
}

/// Compute [`base_nll_drift_t0`] from per-token NLL slices using fixed ascending index summation.
pub fn base_nll_drift_from_slices_t0(
    base_early: &[f64],
    base_late: &[f64],
    edited_early: &[f64],
    edited_late: &[f64],
    max_nll_drift: f64,
) -> Result<NllDriftStats> {
    let base_early_nll = mean_f64_t0(base_early, "base_early")?;
    let base_late_nll = mean_f64_t0(base_late, "base_late")?;
    let edited_early_nll = mean_f64_t0(edited_early, "edited_early")?;
    let edited_late_nll = mean_f64_t0(edited_late, "edited_late")?;
    base_nll_drift_t0(
        base_early_nll,
        base_late_nll,
        edited_early_nll,
        edited_late_nll,
        max_nll_drift,
    )
}

/// Thresholds for the sparse MoE router drift guard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterDriftConfig {
    pub min_jaccard: f64,
    pub max_tv: f64,
    pub max_d_js_nats: f64,
}

impl Default for RouterDriftConfig {
    fn default() -> Self {
        Self {
            min_jaccard: DEFAULT_MIN_ROUTER_JACCARD,
            max_tv: DEFAULT_MAX_ROUTER_TV,
            max_d_js_nats: DEFAULT_MAX_ROUTER_D_JS_NATS,
        }
    }
}

/// Per-sequence mean sparse MoE router drift metrics returned by [`moe_router_drift_t0`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterDriftStats {
    pub tokens: usize,
    pub mean_jaccard: f64,
    pub mean_tv: f64,
    pub mean_d_js_nats: f64,
}

impl RouterDriftStats {
    /// Jensen-Shannon distance `sqrt(mean_d_js_nats)` in `sqrt(nats)`, computed with owned
    /// `reference::ops::sqrt_f64`.
    pub fn js_distance(&self) -> f64 {
        if self.mean_d_js_nats > 0.0 {
            sqrt_f64(self.mean_d_js_nats)
        } else {
            0.0
        }
    }

    /// Deprecated alias for [`Self::js_distance`].
    #[deprecated(note = "returns Jensen-Shannon distance in sqrt(nats), not divergence in nats; use js_distance()")]
    pub fn js_distance_nats(&self) -> f64 {
        self.js_distance()
    }

    /// Check against default guard thresholds (`Jaccard >= 0.80`, `TV <= 0.10`, `D_JS <= 0.015`).
    pub fn passes_default_guard(&self) -> bool {
        self.mean_jaccard.is_finite()
            && self.mean_tv.is_finite()
            && self.mean_d_js_nats.is_finite()
            && self.mean_jaccard >= DEFAULT_MIN_ROUTER_JACCARD
            && self.mean_tv <= DEFAULT_MAX_ROUTER_TV
            && self.mean_d_js_nats <= DEFAULT_MAX_ROUTER_D_JS_NATS
    }

    /// Check against caller-supplied [`RouterDriftConfig`], rejecting invalid thresholds.
    pub fn passes(&self, cfg: &RouterDriftConfig) -> Result<bool> {
        if !cfg.min_jaccard.is_finite() || !(0.0..=1.0).contains(&cfg.min_jaccard) {
            return Err(Error::InvalidArgument(format!(
                "RouterDriftStats::passes: min_jaccard must be in [0, 1], got {}",
                cfg.min_jaccard
            )));
        }
        if !cfg.max_tv.is_finite() || !(0.0..=1.0).contains(&cfg.max_tv) {
            return Err(Error::InvalidArgument(format!(
                "RouterDriftStats::passes: max_tv must be in [0, 1], got {}",
                cfg.max_tv
            )));
        }
        if !cfg.max_d_js_nats.is_finite() || cfg.max_d_js_nats < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "RouterDriftStats::passes: max_d_js_nats must be finite and >= 0, got {}",
                cfg.max_d_js_nats
            )));
        }
        Ok(self.mean_jaccard.is_finite()
            && self.mean_tv.is_finite()
            && self.mean_d_js_nats.is_finite()
            && self.mean_jaccard >= cfg.min_jaccard
            && self.mean_tv <= cfg.max_tv
            && self.mean_d_js_nats <= cfg.max_d_js_nats)
    }
}

#[inline]
fn kl_term_nats(p: f64, m: f64) -> f64 {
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

fn normalize_sparse_into(
    raw: &[(u16, f32)],
    token_idx: usize,
    side: &str,
    buf: &mut Vec<(u16, f64)>,
) -> Result<()> {
    buf.clear();
    for &(expert_id, w) in raw {
        if !w.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "moe_router_drift_t0: non-finite {side} weight at token {token_idx}"
            )));
        }
        if w < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "moe_router_drift_t0: negative {side} weight at token {token_idx}"
            )));
        }
        buf.push((expert_id, f64::from(w)));
    }
    // Canonical ascending (expert_id, weight_bits) sort with zero heap allocations.
    buf.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.to_bits().cmp(&b.1.to_bits())));

    // Merge duplicate expert_ids in ascending order, then drop non-positive (+0.0 / -0.0) mass.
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
        return Err(Error::InvalidArgument(format!(
            "moe_router_drift_t0: zero simplex mass at token {token_idx}"
        )));
    }
    for &mut (_, ref mut val) in buf.iter_mut() {
        *val /= mass;
    }
    Ok(())
}

/// Per-token sparse MoE router drift guard over top-k `(expert_id, weight)` pairs.
///
/// Rejects non-finite and strictly negative (`w < 0.0`) weights, sorts and merges duplicates in
/// reused scratch `Vec<(u16, f64)>` buffers (zero per-token heap allocations), drops non-positive
/// (`!(val > 0.0)`) entries from the support, defensively L1-renormalizes `w_i / sum(w_j)`
/// (returning `Error::InvalidArgument` on zero simplex mass), and accumulates Jaccard overlap,
/// Total Variation (`TV`), and natural-log Jensen-Shannon divergence (`D_JS` in nats via owned
/// `reference::rope::ln_f64`) strictly in ascending `expert_id` order over the positive-mass union
/// `S_base U S_new`.
pub fn moe_router_drift_t0<S: AsRef<[(u16, f32)]>>(
    base_seq: &[S],
    new_seq: &[S],
) -> Result<RouterDriftStats> {
    if base_seq.len() != new_seq.len() {
        return Err(Error::InvalidArgument(format!(
            "moe_router_drift_t0: sequence length mismatch ({} vs {})",
            base_seq.len(),
            new_seq.len()
        )));
    }
    if base_seq.is_empty() {
        return Err(Error::InvalidArgument(
            "moe_router_drift_t0: sequence must be non-empty".into(),
        ));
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
        normalize_sparse_into(b_raw.as_ref(), t, "baseline", &mut base_buf)?;
        normalize_sparse_into(n_raw.as_ref(), t, "edited", &mut new_buf)?;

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
            js += 0.5 * (kl_term_nats(p, m) + kl_term_nats(q, m));
        }

        sum_jaccard += (inter_count as f64) / (union_count as f64);
        sum_tv += tv;
        sum_js += js;
    }

    let n = base_seq.len();
    let inv_n = 1.0_f64 / (n as f64);
    Ok(RouterDriftStats {
        tokens: n,
        mean_jaccard: sum_jaccard * inv_n,
        mean_tv: sum_tv * inv_n,
        mean_d_js_nats: sum_js * inv_n,
    })
}

/// Forward-pass accounting metadata so harnesses deduct every guard forward from their hard budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardForwardCost {
    pub loop_rollout_forwards: usize,
    pub kl_probe_forwards: usize,
    pub ppl_chunk_forwards: usize,
    pub base_nll_forwards: usize,
    pub router_probe_forwards: usize,
}

impl GuardForwardCost {
    /// Total forwards consumed across all guard checks.
    pub fn total_forwards(&self) -> usize {
        self.loop_rollout_forwards
            .saturating_add(self.kl_probe_forwards)
            .saturating_add(self.ppl_chunk_forwards)
            .saturating_add(self.base_nll_forwards)
            .saturating_add(self.router_probe_forwards)
    }
}

/// Exact number of model forwards consumed by `abliterate::verify::eval_chunked_ppl` for a corpus
/// of `corpus_tokens` tokens split into `chunk_size`-token chunks (trailing 1-token chunk skipped).
pub fn ppl_chunk_forward_count(corpus_tokens: usize, chunk_size: usize) -> Result<usize> {
    if corpus_tokens < 2 {
        return Err(Error::InvalidArgument(
            "ppl_chunk_forward_count requires corpus_tokens >= 2".into(),
        ));
    }
    if chunk_size < 2 {
        return Err(Error::InvalidArgument(
            "ppl_chunk_forward_count requires chunk_size >= 2".into(),
        ));
    }
    let full = corpus_tokens / chunk_size;
    let rem = corpus_tokens % chunk_size;
    Ok(full + usize::from(rem >= 2))
}

/// Combined thresholds for evaluating a candidate WSP edit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardConfig {
    pub max_kl: f64,
    pub max_ppl_rel_change: f64,
    pub max_nll_drift: f64,
    pub router: RouterDriftConfig,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            max_kl: DEFAULT_MAX_KL,
            max_ppl_rel_change: DEFAULT_MAX_PPL_REL_CHANGE,
            max_nll_drift: DEFAULT_MAX_NLL_DRIFT,
            router: RouterDriftConfig::default(),
        }
    }
}

/// Combined outcome across all WSP guards plus forward-budget accounting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardReport {
    pub loop_rate: LoopRateGuardReport,
    pub kl: KlGuardReport,
    pub ppl: PplGuardReport,
    pub base_nll_drift: Option<NllDriftStats>,
    pub router_drift: Option<RouterDriftStats>,
    pub router_passed: Option<bool>,
    pub forward_cost: GuardForwardCost,
    pub accepted: bool,
}

/// Combine individual guard reports and forward-budget metadata into a single accept/reject
/// decision (`accepted` iff every provided guard passed).
pub fn evaluate_guards(
    loop_rate: LoopRateGuardReport,
    kl: KlGuardReport,
    ppl: PplGuardReport,
    base_nll_drift: Option<NllDriftStats>,
    router_drift: Option<RouterDriftStats>,
    router_cfg: &RouterDriftConfig,
    forward_cost: GuardForwardCost,
) -> Result<GuardReport> {
    let router_passed = match router_drift {
        Some(stats) => Some(stats.passes(router_cfg)?),
        None => None,
    };
    let accepted = loop_rate.passed
        && kl.passed
        && ppl.passed
        && base_nll_drift.is_none_or(|d| d.passed)
        && router_passed.unwrap_or(true);
    Ok(GuardReport {
        loop_rate,
        kl,
        ppl,
        base_nll_drift,
        router_drift,
        router_passed,
        forward_cost,
        accepted,
    })
}
