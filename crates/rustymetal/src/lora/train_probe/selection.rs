//! Phase B monotone floor calibration and Phase C full-width Pareto bake-off for Mode-A training
//! auto-probe (`approved-spec.md` §4.3). Pure algorithmic core with injectable observation hooks so
//! CPU unit tests can verify every edge case without Metal hardware.

use super::budget::{LIVE_STOP_CAP_NUM, PCT_DEN, ProbeBudget, ProbeLiveTelemetry};
use crate::preflight::{Facts, Level, Need, assess, gt_frac};
use crate::{Error, Result};

/// Phase B anchor specification (`B = 1`, width `min(1024, max_data_width)`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PhaseBAnchor {
    pub ckpt_layers: usize,
    pub probe_width: usize,
    pub analytical_transient_bytes: u64,
}

/// Measured Phase B anchor observation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PhaseBAnchorSample {
    pub ckpt_layers: usize,
    pub probe_width: usize,
    pub analytical_transient_bytes: u64,
    pub measured_delta_bytes: u64,
    pub step_peak_bytes: u64,
}

/// Monotone floor calibration derived from Phase B anchors (never lowers the analytical floor).
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseBFloorModel {
    pub gamma_heap: f64,
    pub anchors: Vec<PhaseBAnchorSample>,
    pub m_static_max: u64,
    pub nonresident_update_reserve: u64,
}

impl PhaseBFloorModel {
    /// Compute Phase B anchor checkpoint counts: `[L]` when `L <= 1`, else `[L, L - delta_n]`
    /// where `delta_n = (L / 2).clamp(1, 4)`.
    pub fn anchor_counts(num_layers: usize) -> Vec<usize> {
        if num_layers <= 1 {
            return vec![num_layers];
        }
        let delta_n = (num_layers / 2).clamp(1, 4);
        let second = num_layers.saturating_sub(delta_n);
        if second == num_layers {
            vec![num_layers]
        } else {
            vec![num_layers, second]
        }
    }

    /// Build the monotone floor model from Phase B measured anchor samples.
    pub fn from_samples(samples: Vec<PhaseBAnchorSample>, m_static_max: u64) -> Self {
        let mut gamma_heap = 1.0_f64;
        for s in &samples {
            if s.analytical_transient_bytes > 0 && s.measured_delta_bytes > 0 {
                let ratio = (s.measured_delta_bytes as f64) / (s.analytical_transient_bytes as f64);
                if ratio.is_finite() {
                    gamma_heap = gamma_heap.max(ratio.clamp(1.0, 4.0));
                }
            }
        }
        Self {
            gamma_heap,
            anchors: samples,
            m_static_max,
            nonresident_update_reserve: 0,
        }
    }

    /// Calibrated projected total peak bytes for a candidate with `analytical_transient_bytes`
    /// (`activation_bytes + logit_bytes`) at `(batch, width, ckpt_layers)`.
    /// Strictly `>= m_static_max + analytical_transient_bytes` (monotone floor raiser) and also
    /// never below any observed anchor floor whose `(B=1, width <= cand_width, ckpt >= cand_ckpt)`
    /// has at least as much checkpointing and no wider sequence.
    pub fn projected_peak_bytes(
        &self,
        batch: usize,
        width: usize,
        ckpt_layers: usize,
        analytical_transient_bytes: u64,
    ) -> u64 {
        let scaled = ((analytical_transient_bytes as f64) * self.gamma_heap).ceil();
        let scaled_u64 = if scaled.is_finite() && scaled >= 0.0 {
            (scaled as u64).max(analytical_transient_bytes)
        } else {
            u64::MAX
        };
        let mut transient_floor = scaled_u64;
        for a in &self.anchors {
            if batch >= 1 && width >= a.probe_width && ckpt_layers <= a.ckpt_layers {
                transient_floor = transient_floor.max(a.measured_delta_bytes);
            }
        }
        self.m_static_max.saturating_add(transient_floor)
            .saturating_add(self.nonresident_update_reserve)
    }
}

/// One Phase C full-width finalist candidate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PhaseCFinalist {
    pub batch: usize,
    pub ckpt_layers: usize,
    pub predicted_peak_bytes: u64,
}

/// Completed Phase C trial measurement (`1` warmup + `2` timed steps).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PhaseCTrialResult {
    pub batch: usize,
    pub ckpt_layers: usize,
    pub predicted_peak_bytes: u64,
    pub measured_step_peak_bytes: u64,
    pub forward_rows_per_ms: f64,
}

/// Outcome of the Phase C bake-off.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseCOutcome {
    pub winner: PhaseCTrialResult,
    pub candidates_tried: usize,
    pub stopped_climb_reason: Option<String>,
}

/// Select up to 3 full-width Phase C finalists (`N = 0`, largest admissible `0 < N <= L / 2`,
/// `N = L`), picking the largest admissible `B` in `1..=4` (or pinned `--batch`) projected
/// `<= 94%` of budget, passing Dynamic-NTK filter and Phase B `!= Refuse`.
/// Deduplicated and sorted by ascending `(predicted_peak_bytes, batch, ckpt_layers)`.
#[allow(clippy::too_many_arguments)]
pub fn build_phase_c_finalists(
    num_layers: usize,
    full_width: usize,
    pinned_batch: Option<usize>,
    budget: &ProbeBudget,
    floor: &PhaseBFloorModel,
    facts: &Facts,
    mut ntk_allowed: impl FnMut(usize) -> bool,
    mut analytical_need: impl FnMut(usize, usize) -> Result<(Need, u64)>,
) -> Result<Vec<PhaseCFinalist>> {
    let batches_desc: Vec<usize> = match pinned_batch {
        Some(b) => vec![b],
        None => vec![4, 3, 2, 1],
    };

    let mut try_slot = |ckpt_layers: usize| -> Result<Option<PhaseCFinalist>> {
        for &b in &batches_desc {
            if !ntk_allowed(b) {
                continue;
            }
            let (need, analytical_transient) = analytical_need(b, ckpt_layers)?;
            if assess(&need, facts).level == Level::Refuse {
                continue;
            }
            let predicted =
                floor.projected_peak_bytes(b, full_width, ckpt_layers, analytical_transient);
            if budget.projection_admissible(predicted) {
                return Ok(Some(PhaseCFinalist {
                    batch: b,
                    ckpt_layers,
                    predicted_peak_bytes: predicted,
                }));
            }
        }
        Ok(None)
    };

    let mut finalists = Vec::with_capacity(3);
    // Slot 1: N = 0 (uncheckpointed)
    if let Some(c) = try_slot(0)? {
        finalists.push(c);
    }
    // Slot 2: largest admissible 0 < N <= L / 2
    let half = num_layers / 2;
    if half >= 1 {
        for n in (1..=half).rev() {
            if let Some(c) = try_slot(n)? {
                finalists.push(c);
                break;
            }
        }
    }
    // Slot 3: N = L (all layers checkpointed)
    if let Some(c) = try_slot(num_layers)? {
        finalists.push(c);
    }

    // Deduplicate by (batch, ckpt_layers) and sort in ascending predicted memory order
    // (ties: smaller B, then smaller N).
    finalists.sort_by_key(|c| (c.predicted_peak_bytes, c.batch, c.ckpt_layers));
    let mut deduped: Vec<PhaseCFinalist> = Vec::with_capacity(finalists.len());
    for c in finalists {
        if !deduped
            .iter()
            .any(|d| d.batch == c.batch && d.ckpt_layers == c.ckpt_layers)
        {
            deduped.push(c);
        }
    }
    Ok(deduped)
}

/// Compare two completed Phase C trials: max `forward_rows_per_ms`, ties: lower
/// `measured_step_peak_bytes`, smaller `batch`, smaller `ckpt_layers`.
pub fn trial_is_better(cand: &PhaseCTrialResult, best: &PhaseCTrialResult) -> bool {
    if cand.forward_rows_per_ms != best.forward_rows_per_ms {
        return cand.forward_rows_per_ms > best.forward_rows_per_ms;
    }
    if cand.measured_step_peak_bytes != best.measured_step_peak_bytes {
        return cand.measured_step_peak_bytes < best.measured_step_peak_bytes;
    }
    if cand.batch != best.batch {
        return cand.batch < best.batch;
    }
    cand.ckpt_layers < best.ckpt_layers
}

/// One synthetic trial observation returned by the caller's step runner.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrialStepObservation {
    pub elapsed_ms: f64,
    pub forward_rows: usize,
    pub telemetry: ProbeLiveTelemetry,
}

/// Execute Phase B anchor calibration (`N = L` and, when `L > 1`, `N = L - delta_n`), refreshing
/// live facts/headroom and enforcing Phase B assessment, live limits, and `<= 94%` projected peak
/// admission BEFORE dispatching each anchor.
#[allow(clippy::too_many_arguments)]
pub fn run_phase_b_anchors(
    cmd: &str,
    num_layers: usize,
    probe_width: usize,
    budget: &mut ProbeBudget,
    explicit_mem_budget: Option<u64>,
    nonresident_update_reserve: u64,
    mut refresh_facts: impl FnMut() -> (Facts, ProbeLiveTelemetry),
    mut analytical_need: impl FnMut(usize) -> Result<(Need, u64)>,
    mut run_anchor_step: impl FnMut(usize, &ProbeBudget) -> std::result::Result<ProbeLiveTelemetry, TrialAbort>,
) -> Result<Vec<PhaseBAnchorSample>> {
    let static_max = budget.m_static_live.max(budget.m_static_metal);
    let anchor_counts = PhaseBFloorModel::anchor_counts(num_layers);
    let mut anchor_samples = Vec::with_capacity(anchor_counts.len());

    for anchor_n in anchor_counts {
        let (fresh_facts, fresh_snap) = refresh_facts();
        budget.refresh_live_headroom(cmd, &fresh_facts, fresh_snap, explicit_mem_budget)?;
        if let Err(reason) = budget.check_live_limits(fresh_snap) {
            return Err(live_limit_error(cmd, &reason));
        }
        let (need, analytical_transient) = analytical_need(anchor_n)?;
        let projected = static_max.saturating_add(analytical_transient)
            .saturating_add(nonresident_update_reserve);
        if assess(&need, &fresh_facts).level == Level::Refuse
            || !budget.projection_admissible(projected)
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: training autotune found no plan within the memory budget"
            )));
        }
        match run_anchor_step(anchor_n, budget) {
            Ok(snap) => {
                if let Err(reason) = budget.check_live_limits(snap) {
                    return Err(live_limit_error(cmd, &reason));
                }
                let measured_delta = snap.alloc_step_peak_bytes.saturating_sub(budget.m_static_live);
                anchor_samples.push(PhaseBAnchorSample {
                    ckpt_layers: anchor_n,
                    probe_width,
                    analytical_transient_bytes: analytical_transient,
                    measured_delta_bytes: measured_delta,
                    step_peak_bytes: snap.alloc_step_peak_bytes,
                });
            }
            Err(TrialAbort::LiveLimit(reason)) => return Err(live_limit_error(cmd, &reason)),
            Err(TrialAbort::Fatal(e)) => return Err(e),
        }
    }

    Ok(anchor_samples)
}

fn winner_is_safe(w: &PhaseCTrialResult, budget: &ProbeBudget) -> bool {
    budget.effective_budget_bytes > 0
        && budget.projection_admissible(w.predicted_peak_bytes)
        && !gt_frac(
            w.measured_step_peak_bytes,
            budget.effective_budget_bytes,
            LIVE_STOP_CAP_NUM,
            PCT_DEN,
        )
}

fn best_safe_completed(completed: &[PhaseCTrialResult], budget: &ProbeBudget) -> Option<PhaseCTrialResult> {
    let mut best: Option<PhaseCTrialResult> = None;
    for &t in completed {
        if winner_is_safe(&t, budget) && best.as_ref().is_none_or(|b| trial_is_better(&t, b)) {
            best = Some(t);
        }
    }
    best
}

/// Execute Phase C trials over `finalists` (`1` warmup + `2` timed synthetic steps per finalist),
/// refreshing live headroom before each trial, rechecking `<= 94%` projected admission before
/// warmup, retaining all completed trials and choosing the highest-ranked still-safe winner
/// against the refreshed budget, and aborting on live limit violation.
#[allow(clippy::too_many_arguments)]
pub fn run_phase_c_trials(
    cmd: &str,
    num_layers: usize,
    finalists: &[PhaseCFinalist],
    budget: &mut ProbeBudget,
    explicit_mem_budget: Option<u64>,
    mut refresh_facts: impl FnMut() -> (Facts, ProbeLiveTelemetry),
    mut run_step: impl FnMut(usize, usize, &ProbeBudget) -> std::result::Result<TrialStepObservation, TrialAbort>,
    mut on_climb_stop: impl FnMut(&str),
) -> Result<PhaseCOutcome> {
    if finalists.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{cmd}: training autotune found no plan within the memory budget"
        )));
    }
    let mut completed: Vec<PhaseCTrialResult> = Vec::with_capacity(finalists.len());
    let mut candidates_tried = 0usize;
    let mut stopped_climb_reason: Option<String> = None;

    for cand in finalists {
        let (fresh_facts, fresh_snap) = refresh_facts();
        budget.refresh_live_headroom(cmd, &fresh_facts, fresh_snap, explicit_mem_budget)?;
        let safe_best_exists = best_safe_completed(&completed, budget).is_some();
        if let Err(reason) = budget.check_live_limits(fresh_snap) {
            if !safe_best_exists {
                return Err(live_limit_error(cmd, &reason));
            }
            let msg = format_climb_stop(cmd, cand.batch, cand.ckpt_layers, num_layers, &reason);
            on_climb_stop(&msg);
            stopped_climb_reason = Some(reason);
            break;
        }
        if !budget.projection_admissible(cand.predicted_peak_bytes) {
            if safe_best_exists && stopped_climb_reason.is_none() {
                let reason = format!(
                    "projected peak {:.2} GiB exceeded 94% of refreshed {:.2} GiB budget",
                    cand.predicted_peak_bytes as f64 / (1u64 << 30) as f64,
                    budget.effective_budget_bytes as f64 / (1u64 << 30) as f64,
                );
                let msg = format_climb_stop(cmd, cand.batch, cand.ckpt_layers, num_layers, &reason);
                on_climb_stop(&msg);
                stopped_climb_reason = Some(reason);
            }
            continue;
        }

        candidates_tried += 1;
        // 1 warmup + 2 timed steps
        let mut max_step_peak = 0u64;
        let mut timed_rows = 0usize;
        let mut timed_ms = 0.0_f64;
        let mut aborted: Option<String> = None;
        for step_idx in 0..3usize {
            match run_step(cand.batch, cand.ckpt_layers, budget) {
                Ok(obs) => {
                    if let Err(reason) = budget.check_live_limits(obs.telemetry) {
                        aborted = Some(reason);
                        break;
                    }
                    let peak = obs
                        .telemetry
                        .alloc_step_peak_bytes
                        .max(obs.telemetry.metal_allocated_bytes);
                    max_step_peak = max_step_peak.max(peak);
                    if step_idx >= 1 {
                        timed_rows = timed_rows.saturating_add(obs.forward_rows);
                        timed_ms += obs.elapsed_ms.max(1e-6);
                    }
                }
                Err(TrialAbort::LiveLimit(reason)) => {
                    aborted = Some(reason);
                    break;
                }
                Err(TrialAbort::Fatal(e)) => return Err(e),
            }
        }
        if let Some(reason) = aborted {
            if best_safe_completed(&completed, budget).is_none() {
                return Err(live_limit_error(cmd, &reason));
            }
            let msg = format_climb_stop(cmd, cand.batch, cand.ckpt_layers, num_layers, &reason);
            on_climb_stop(&msg);
            stopped_climb_reason = Some(reason);
            break;
        }
        let throughput = if timed_ms > 0.0 {
            (timed_rows as f64) / timed_ms
        } else {
            0.0
        };
        let trial = PhaseCTrialResult {
            batch: cand.batch,
            ckpt_layers: cand.ckpt_layers,
            predicted_peak_bytes: cand.predicted_peak_bytes,
            measured_step_peak_bytes: max_step_peak,
            forward_rows_per_ms: throughput,
        };
        completed.push(trial);
    }

    let winner = best_safe_completed(&completed, budget).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{cmd}: training autotune found no plan within the memory budget"
        ))
    })?;
    Ok(PhaseCOutcome {
        winner,
        candidates_tried,
        stopped_climb_reason,
    })
}

/// Abort reason returned by a candidate step callback.
pub enum TrialAbort {
    LiveLimit(String),
    Fatal(Error),
}

pub fn live_limit_error(cmd: &str, reason: &str) -> Error {
    Error::InvalidArgument(format!(
        "{cmd}: training autotune exceeded the live memory or swap limit ({reason}); pass --checkpoint-every 1 --batch 1 or raise --mem-budget"
    ))
}

pub fn format_climb_stop(
    cmd: &str,
    batch: usize,
    ckpt_layers: usize,
    num_layers: usize,
    reason: &str,
) -> String {
    format!(
        "{cmd}: autotune: stopped climb at candidate (batch={batch}, ckpt={ckpt_layers}/{num_layers}): {reason}"
    )
}
