//! Streaming multi-record T0 `f64` column scoring, 5-bucket canonical domain-consistency sign
//! filtering, and round-robin budget truncation (`docs/FP_CONTRACT_WSP.md` §9.3).

use super::locate::{MoePassSlotInput, PassSlotInput};
use super::mutate::{check_wsp_supported, read_matrix_f32_slice};
use super::ops::{
    ColumnTarget, ExpertTarget, PullbackKind, effective_dir_f64, norm_f64, resolve_column_target,
    resolve_expert_target,
};
use super::session::{TensorTarget, WeightEditSession};
use crate::nn::LlamaModel;
use crate::{Error, Result};

/// Canonical 5 domain buckets in strict UTF-8 / ASCII lexicographical order
/// (`docs/FP_CONTRACT_WSP.md` §9.3).
pub const CANONICAL_DOMAIN_BUCKETS: [&str; 5] = [
    "cli_devops",
    "code_refactoring",
    "multi_agent_coordination",
    "osworld_gui",
    "sql_api_data",
];

/// Default minimum fraction of the 5 canonical domain buckets required to vote positive
/// (`0.80_f64 * 5.0_f64 == 4.0_f64`, so 4-of-5 passes and 3-of-5 fails).
pub const DEFAULT_MIN_DOMAIN_CONSISTENCY: f64 = 0.80;

/// Return the canonical index `0..5` of a domain bucket, or `None` if unknown.
pub fn canonical_domain_bucket_index(name: &str) -> Option<usize> {
    CANONICAL_DOMAIN_BUCKETS.iter().position(|&b| b == name)
}

/// Validate `domain_bucket` presence and completeness across a slice of records.
///
/// Returns `Ok(false)` when no record sets `domain_bucket`, `Ok(true)` when every record sets a
/// valid canonical bucket and all 5 canonical buckets are non-empty, or `Err(Error::InvalidArgument)`
/// with the pinned `wsp edit:` refusal strings otherwise.
pub fn validate_domain_buckets(buckets: &[Option<&str>]) -> Result<bool> {
    let some_count = buckets.iter().filter(|b| b.is_some()).count();
    if some_count == 0 {
        return Ok(false);
    }
    if some_count != buckets.len() {
        return Err(Error::InvalidArgument(
            "wsp edit: domain_bucket must be set on every record or on none".into(),
        ));
    }
    let mut counts = [0usize; 5];
    for b in buckets.iter().flatten() {
        let Some(idx) = canonical_domain_bucket_index(b) else {
            return Err(Error::InvalidArgument(format!(
                "wsp edit: domain_bucket {b} is not one of cli_devops, code_refactoring, multi_agent_coordination, osworld_gui, sql_api_data"
            )));
        };
        counts[idx] += 1;
    }
    let missing: Vec<&str> = CANONICAL_DOMAIN_BUCKETS
        .iter()
        .enumerate()
        .filter_map(|(i, &name)| (counts[i] == 0).then_some(name))
        .collect();
    if !missing.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "wsp edit: domain consistency requires all 5 canonical buckets, missing {}",
            missing.join(", ")
        )));
    }
    Ok(true)
}

/// Select `limit` record indices round-robin across the 5 canonical domain buckets in UTF-8 order
/// (preserving input order within each bucket), then sort ascending to preserve input order.
pub fn select_round_robin_bucket_indices(buckets: &[Option<&str>], limit: usize) -> Result<Vec<usize>> {
    let mut per_bucket: [Vec<usize>; 5] = std::array::from_fn(|_| Vec::new());
    for (idx, b_opt) in buckets.iter().enumerate() {
        let b = b_opt.ok_or_else(|| {
            Error::InvalidArgument(
                "wsp edit: domain_bucket must be set on every record or on none".into(),
            )
        })?;
        let bi = canonical_domain_bucket_index(b).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "wsp edit: domain_bucket {b} is not one of cli_devops, code_refactoring, multi_agent_coordination, osworld_gui, sql_api_data"
            ))
        })?;
        per_bucket[bi].push(idx);
    }
    let mut selected = Vec::with_capacity(limit.min(buckets.len()));
    let mut round = 0usize;
    while selected.len() < limit {
        let mut progressed = false;
        for group in &per_bucket {
            if let Some(&idx) = group.get(round) {
                selected.push(idx);
                progressed = true;
                if selected.len() == limit {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
        round += 1;
    }
    selected.sort_unstable();
    Ok(selected)
}

/// Compute the full-width raw (unfiltered, un-truncated) §9.3 T0 `f64` pass-sum column scores
/// across `slots` in strictly ascending `slot_il` order (`docs/FP_CONTRACT_WSP.md` §9.3).
///
/// - Each slot's zero-norm direction contributes `+0.0`.
/// - Any non-finite direction norm fails closed with `Error::InvalidArgument`.
/// - Uses cache-sequential row-major accumulation that performs the exact ascending `row in 0..d_model`
///   summation per column (**0-ULP** identical to `locate_columns_differential_t0` for 1 slot).
pub fn score_columns_multipass_raw_t0(
    w_down: &[f32],
    d_model: usize,
    d_ff: usize,
    slots: &[PassSlotInput<'_>],
) -> Result<Vec<f64>> {
    if slots.is_empty() {
        return Err(Error::InvalidArgument(
            "score_columns_multipass_raw_t0: slots must be non-empty".into(),
        ));
    }
    if w_down.len() != d_model.saturating_mul(d_ff) {
        return Err(Error::InvalidArgument(format!(
            "score_columns_multipass_raw_t0: w_down len {} != {d_model} * {d_ff}",
            w_down.len()
        )));
    }
    for s in slots {
        if s.d_eff.len() != d_model {
            return Err(Error::InvalidArgument(format!(
                "score_columns_multipass_raw_t0: slot {} d_eff len {} != {d_model}",
                s.slot_il,
                s.d_eff.len()
            )));
        }
        if s.mean_act_neg.len() != d_ff || s.mean_act_pos.len() != d_ff {
            return Err(Error::InvalidArgument(format!(
                "score_columns_multipass_raw_t0: slot {} activation mean len ({}, {}) != {d_ff}",
                s.slot_il,
                s.mean_act_neg.len(),
                s.mean_act_pos.len()
            )));
        }
    }

    let mut ordered: Vec<usize> = (0..slots.len()).collect();
    ordered.sort_by_key(|&i| (slots[i].slot_il, i));
    let mut norms = Vec::with_capacity(ordered.len());
    for &i in &ordered {
        let n = norm_f64(slots[i].d_eff);
        if !n.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "score_columns_multipass_raw_t0: non-finite direction norm at slot {}",
                slots[i].slot_il
            )));
        }
        norms.push(n);
    }

    let mut totals = vec![0.0_f64; d_ff];
    let mut dots = vec![0.0_f64; d_ff];
    for (ord_k, &slot_idx) in ordered.iter().enumerate() {
        let s = slots[slot_idx];
        let d_norm = norms[ord_k];
        if d_norm == 0.0 {
            if ord_k == 0 {
                totals.fill(0.0_f64);
            } else {
                for t in &mut totals {
                    *t += 0.0_f64;
                }
            }
            continue;
        }
        dots.fill(0.0_f64);
        for row in 0..d_model {
            let dr = s.d_eff[row];
            let wrow = &w_down[row * d_ff..(row + 1) * d_ff];
            for (dst, &wval) in dots.iter_mut().zip(wrow) {
                *dst += dr * f64::from(wval);
            }
        }
        for col in 0..d_ff {
            let proj = dots[col] / d_norm;
            let delta_a = s.mean_act_neg[col] - s.mean_act_pos[col];
            let pass_score = proj * delta_a;
            if ord_k == 0 {
                totals[col] = pass_score;
            } else {
                totals[col] += pass_score;
            }
        }
    }
    Ok(totals)
}

/// Streaming T0 `f64` across-record column score accumulator with optional 5-bucket canonical
/// domain-consistency sign filter (`docs/FP_CONTRACT_WSP.md` §9.3).
///
/// Holds only 1 overall sum vector plus at most 5 per-bucket sum vectors (never retains per-record
/// `WspInklingAccum` structs), applies ONE trailing `*(1.0 / (N as f64))`, and filters
/// `mean > 0 && finite` and `(yes_count as f64) >= min_c * 5.0` only after streaming completes.
pub struct MultiRecordColumnScorer {
    n_cols: usize,
    records_added: usize,
    total_sum: Vec<f64>,
    bucket_sums: Option<[Option<Vec<f64>>; 5]>,
    bucket_counts: [usize; 5],
}

impl MultiRecordColumnScorer {
    pub fn new(n_cols: usize, use_domain_buckets: bool) -> Self {
        Self {
            n_cols,
            records_added: 0,
            total_sum: Vec::new(),
            bucket_sums: use_domain_buckets.then(|| std::array::from_fn(|_| None)),
            bucket_counts: [0usize; 5],
        }
    }

    pub fn records_added(&self) -> usize {
        self.records_added
    }

    /// Stream one record's full-width pass-sum column scores into the overall and (when enabled)
    /// per-bucket accumulators in input order.
    pub fn push_record(&mut self, scores: &[f64], domain_bucket: Option<&str>) -> Result<()> {
        if scores.len() != self.n_cols {
            return Err(Error::InvalidArgument(format!(
                "MultiRecordColumnScorer: scores len {} != {}",
                scores.len(),
                self.n_cols
            )));
        }
        if let Some(bsums) = &mut self.bucket_sums {
            let bname = domain_bucket.ok_or_else(|| {
                Error::InvalidArgument(
                    "wsp edit: domain_bucket must be set on every record or on none".into(),
                )
            })?;
            let bidx = canonical_domain_bucket_index(bname).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "wsp edit: domain_bucket {bname} is not one of cli_devops, code_refactoring, multi_agent_coordination, osworld_gui, sql_api_data"
                ))
            })?;
            match &mut bsums[bidx] {
                None => bsums[bidx] = Some(scores.to_vec()),
                Some(acc) => {
                    for (dst, &s) in acc.iter_mut().zip(scores) {
                        *dst += s;
                    }
                }
            }
            self.bucket_counts[bidx] += 1;
        } else if domain_bucket.is_some() {
            return Err(Error::InvalidArgument(
                "wsp edit: domain_bucket must be set on every record or on none".into(),
            ));
        }

        if self.records_added == 0 {
            self.total_sum = scores.to_vec();
        } else {
            for (dst, &s) in self.total_sum.iter_mut().zip(scores) {
                *dst += s;
            }
        }
        self.records_added += 1;
        Ok(())
    }

    /// Finalize N-record T0 mean (`sum * (1.0 / (N as f64))`) and optional 5-bucket sign filter,
    /// returning up to `top_k` surviving `(col, mean)` entries sorted descending by `total_cmp`
    /// with ascending `col` tie-break.
    pub fn finish(&self, min_domain_consistency: Option<f64>, top_k: usize) -> Result<Vec<(usize, f64)>> {
        let min_yes = if self.bucket_sums.is_some() {
            let missing: Vec<&str> = CANONICAL_DOMAIN_BUCKETS
                .iter()
                .enumerate()
                .filter_map(|(i, &name)| (self.bucket_counts[i] == 0).then_some(name))
                .collect();
            if !missing.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "wsp edit: domain consistency requires all 5 canonical buckets, missing {}",
                    missing.join(", ")
                )));
            }
            let min_c = min_domain_consistency.unwrap_or(DEFAULT_MIN_DOMAIN_CONSISTENCY);
            if !min_c.is_finite() || !(0.0..=1.0).contains(&min_c) {
                return Err(Error::InvalidArgument(format!(
                    "--min-domain-consistency must be finite in [0.0, 1.0], got {min_c}"
                )));
            }
            Some(min_c * 5.0_f64)
        } else {
            None
        };

        if self.records_added == 0 || top_k == 0 {
            return Ok(Vec::new());
        }
        let inv_n = 1.0_f64 / (self.records_added as f64);
        let mut survived = Vec::new();
        for col in 0..self.n_cols {
            let mean = self.total_sum[col] * inv_n;
            if !(mean > 0.0 && mean.is_finite()) {
                continue;
            }
            if let (Some(bsums), Some(req_yes)) = (&self.bucket_sums, min_yes) {
                let mut yes = 0usize;
                for acc in bsums.iter().flatten() {
                    let v = acc[col];
                    if v > 0.0 && v.is_finite() {
                        yes += 1;
                    }
                }
                if (yes as f64) < req_yes {
                    continue;
                }
            }
            survived.push((col, mean));
        }
        survived.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        survived.truncate(top_k);
        Ok(survived)
    }
}

/// Reusable widened 2-D matrix cache for streaming multi-record scoring of one `ColumnTarget`
/// (`AttnOut` / `DenseMlp` / `SharedExpert`) without re-reading the weight matrix per record.
pub struct DownProjScoringCache {
    w_f32: Vec<f32>,
    d_model: usize,
    d_ff: usize,
    layer: usize,
    pb: PullbackKind,
}

impl DownProjScoringCache {
    pub fn new(model: &LlamaModel, layer: usize, target: ColumnTarget) -> Result<Self> {
        check_wsp_supported(model)?;
        let (w, d_model, d_ff, _, pb) = resolve_column_target(model, layer, target)?;
        let w_f32 = read_matrix_f32_slice(w, 0, d_model, d_ff)?;
        Ok(Self { w_f32, d_model, d_ff, layer, pb })
    }

    pub fn d_ff(&self) -> usize {
        self.d_ff
    }

    /// Pull each slot's residual direction through [`effective_dir_f64`] and compute raw T0 `f64`
    /// pass-sum scores for every column `0..d_ff`.
    pub fn score_record(
        &self,
        model: &LlamaModel,
        slots: &[PassSlotInput<'_>],
    ) -> Result<Vec<f64>> {
        if slots.is_empty() {
            return Err(Error::InvalidArgument(
                "DownProjScoringCache::score_record: slots must be non-empty".into(),
            ));
        }
        let mut pulled = Vec::with_capacity(slots.len());
        for s in slots {
            pulled.push(effective_dir_f64(model, self.layer, self.pb, s.d_eff)?);
        }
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
        score_columns_multipass_raw_t0(&self.w_f32, self.d_model, self.d_ff, &inputs)
    }
}

/// Stream 1 expert `[D, I_e]` at a time to compute raw (unfiltered, un-truncated) §9.3 T0 `f64`
/// pass-sum scores across all `(expert, col)` pairs (`flat_idx = expert * d_ff + col`) for one
/// contrastive record.
///
/// Projects each slot's raw residual contrast via `session.project_candidate(layer, TensorTarget::ExpertDown(e), d_res)?`
/// on the exact commit target `ExpertDown(e)` (never `SharedDown`; aborts fail-closed on
/// collinearity with zero fallback), then pulls once through `effective_dir_f64`.
/// Returns `(num_experts, d_ff, flat_scores)`.
pub fn score_moe_record_looped_t0(
    model: &LlamaModel,
    session: &WeightEditSession,
    layer: usize,
    target: ExpertTarget,
    slots: &[MoePassSlotInput<'_>],
) -> Result<(usize, usize, Vec<f64>)> {
    check_wsp_supported(model)?;
    if slots.is_empty() {
        return Err(Error::InvalidArgument(
            "score_moe_record_looped_t0: slots must be non-empty".into(),
        ));
    }
    let (w, num_e, d_model, d_ff, _, pb) = resolve_expert_target(model, layer, target, 0)?;
    for s in slots {
        if s.mean_act_neg.len() != num_e || s.mean_act_pos.len() != num_e {
            return Err(Error::InvalidArgument(format!(
                "score_moe_record_looped_t0: slot {} expert count ({}, {}) != {num_e}",
                s.slot_il,
                s.mean_act_neg.len(),
                s.mean_act_pos.len()
            )));
        }
    }

    // Experts with no committed basis at `(layer, ExpertDown(e))` share the identical
    // `project_candidate` + `effective_dir_f64` result (0-ULP); compute once on first such expert
    // and compute per-expert whenever `committed_basis` is non-empty for `ExpertDown(e)`.
    let mut shared_uncommitted_pulled: Option<Vec<Vec<f64>>> = None;
    let mut flat_scores = vec![0.0_f64; num_e * d_ff];
    let expert_stride = d_model * d_ff;

    for e in 0..num_e {
        let has_comm = session.has_committed_basis(layer, TensorTarget::ExpertDown(e));
        let per_e_pulled;
        let pulled_ref: &[Vec<f64>] = if has_comm {
            let mut v = Vec::with_capacity(slots.len());
            for s in slots {
                let proj = session.project_candidate(layer, TensorTarget::ExpertDown(e), s.d_res)?;
                v.push(effective_dir_f64(model, layer, pb, &proj)?);
            }
            per_e_pulled = v;
            &per_e_pulled
        } else {
            if shared_uncommitted_pulled.is_none() {
                let mut v = Vec::with_capacity(slots.len());
                for s in slots {
                    let proj =
                        session.project_candidate(layer, TensorTarget::ExpertDown(e), s.d_res)?;
                    v.push(effective_dir_f64(model, layer, pb, &proj)?);
                }
                shared_uncommitted_pulled = Some(v);
            }
            shared_uncommitted_pulled
                .as_deref()
                .ok_or_else(|| Error::Internal("missing cached pulled directions".into()))?
        };

        let w_e = read_matrix_f32_slice(w, e * expert_stride, d_model, d_ff)?;
        let inputs: Vec<PassSlotInput<'_>> = slots
            .iter()
            .zip(pulled_ref)
            .map(|(s, d_eff)| PassSlotInput {
                slot_il: s.slot_il,
                d_eff,
                mean_act_neg: &s.mean_act_neg[e],
                mean_act_pos: &s.mean_act_pos[e],
            })
            .collect();
        let sc = score_columns_multipass_raw_t0(&w_e, d_model, d_ff, &inputs)?;
        flat_scores[e * d_ff..(e + 1) * d_ff].copy_from_slice(&sc);
    }
    Ok((num_e, d_ff, flat_scores))
}
