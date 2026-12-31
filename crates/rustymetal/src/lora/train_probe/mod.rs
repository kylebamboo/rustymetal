//! Swap-safe Mode-A training auto-probe (`--autotune`, `--mem-budget`, `--recalibrate`,
//! `--no-autotune`) and atomic profile cache orchestration (`approved-spec.md` §4).

pub mod budget;
pub mod cli;
mod detached;
pub mod headers;
pub mod profile;
#[doc(hidden)]
pub mod optimizer_cli;
pub mod profile_key;
#[doc(hidden)]
pub mod rollout_header;
mod sac_roots;
pub mod selection;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_admission;
#[cfg(test)]
pub(crate) mod tests_fixtures;
#[cfg(test)]
mod tests_sac;

pub use budget::{
    LIVE_STOP_CAP_NUM, MAX_PROBE_SWAP_DELTA_BYTES, PCT_DEN, PROJECTION_CAP_NUM, ProbeBudget,
    ProbeLiveTelemetry, compute_live_budget,
};
pub use cli::{
    ERR_SAC_CONFLICT, ERR_SAC_NO_VALUE, TrainPlanCliConfig, adapter_dir_trains_lm_head,
    detached_fresh_ema_need, detached_null_basis_need, detached_resume_need,
    format_adapter_kernel_flags,
    resolve_detached_checkpoint_schedule, run_detached_fresh_ema_preflight,
    run_detached_fresh_plan_preflight, run_detached_resume_preflight,
    run_detached_resume_preflight_with_base_weights, run_detached_riemannion_preflight,
};
#[doc(hidden)]
pub use detached::detached_base_weight_bytes;
pub use profile::{
    TRAIN_PROFILE_MAX_BYTES, TrainProfileV1, default_train_profile_dir,
    format_cache_unavailable_warning, format_ignore_cache_warning, read_train_profile,
    revalidate_cached_profile, resolve_profile_dir_from, train_profile_path,
    write_train_profile_atomic, write_train_profile_atomic_with_hook,
};
pub use profile_key::{
    TRAIN_PROFILE_KEY_DOMAIN, TRAIN_PROFILE_SCHEMA_VERSION, TrainProfileKeyInputs,
};
pub use selection::{
    PhaseBAnchor, PhaseBAnchorSample, PhaseBFloorModel, PhaseCFinalist, PhaseCOutcome,
    PhaseCTrialResult, TrialAbort, TrialStepObservation, build_phase_c_finalists,
    format_climb_stop, live_limit_error, run_phase_b_anchors, run_phase_c_trials, trial_is_better,
};

use crate::lora::{
    DpoMemoryMode, EmaMemoryFootprint, LoraConfig, RiemannionMemory, ScheduleTrainShape,
    estimate_memory_for_schedule_with_optimizer,
};
use crate::lora::telemetry::{AutoProbeEvent, unix_time_ms};
use crate::nn::{LlamaModel, TrainingCheckpointSchedule};
use crate::preflight::{Facts, Level, Need};
use crate::{Array, Result};
use std::path::PathBuf;
use std::time::Instant;

/// RAII guard for synthetic probe steps: saves and restores `model.(checkpoint_every,
/// checkpoint_mask)`, clears the Metal buffer pool after each candidate and on Drop/error,
/// and resets `peak_bytes` / `step_peak_bytes` before real training begins.
pub struct ProbeGuard<'a> {
    model: &'a mut LlamaModel,
    saved_every: usize,
    saved_mask: Option<Vec<bool>>,
    saved_sac: bool,
    restored: bool,
}

impl<'a> ProbeGuard<'a> {
    pub fn enter(model: &'a mut LlamaModel) -> Self {
        let saved_every = model.checkpoint_every;
        let saved_mask = model.checkpoint_mask.clone();
        let saved_sac = model.sac_enabled;
        Self {
            model,
            saved_every,
            saved_mask,
            saved_sac,
            restored: false,
        }
    }

    pub fn model(&self) -> &LlamaModel {
        self.model
    }

    pub fn model_mut(&mut self) -> &mut LlamaModel {
        self.model
    }

    /// Install a candidate checkpoint schedule onto the guarded model.
    pub fn set_schedule(&mut self, schedule: TrainingCheckpointSchedule) -> Result<()> {
        self.model.apply_checkpoint_schedule(schedule)
    }

    /// Flush pooled Metal buffers (and any lazily cached untraced `-B` tensors) between candidates
    /// so peak/live measurements stay clean.
    pub fn clear_pool(&self) {
        if let Some(ad) = self.model.adapter.as_ref() {
            ad.clear_neg_b_caches();
        }
        crate::alloc::clear_cache();
    }

    /// Restore the original schedule, clear pooled buffers, and reset peak counters for real
    /// training. (Drop also restores & clears on early error return.)
    pub fn finish_and_reset_peaks(mut self) {
        self.restore_inner();
        crate::alloc::reset_peak();
        crate::alloc::reset_step_peak();
    }

    fn restore_inner(&mut self) {
        if !self.restored {
            self.model.checkpoint_every = self.saved_every;
            self.model.checkpoint_mask = self.saved_mask.take();
            self.model.sac_enabled = self.saved_sac;
            if let Some(ad) = self.model.adapter.as_ref() {
                ad.clear_neg_b_caches();
            }
            crate::alloc::clear_cache();
            self.restored = true;
        }
    }
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        self.restore_inner();
    }
}

/// Source of the resolved Mode-A training plan.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AutotuneSource {
    CacheHit,
    Calibrated,
}

impl AutotuneSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CacheHit => "cache_hit",
            Self::Calibrated => "calibrated",
        }
    }
}

/// Result of [`resolve_or_calibrate_train_plan`].
#[derive(Clone, Debug)]
pub struct TrainAutotuneResult {
    pub batch: usize,
    pub ckpt_mask: Vec<bool>,
    pub source: AutotuneSource,
    pub cache_path: Option<PathBuf>,
    pub auto_probe_event: AutoProbeEvent,
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn training_probe_need(
    model: &LlamaModel,
    config: &LoraConfig,
    batch: usize,
    width: usize,
    mask: &[bool],
    dpo: DpoMemoryMode,
    ema: Option<EmaMemoryFootprint>,
    riemannion: Option<RiemannionMemory>,
) -> Result<(Need, u64)> {
    let schedule = TrainingCheckpointSchedule::Mask(mask.to_vec());
    let shape = ScheduleTrainShape { seq_len: width, batch, dpo };
    let est = estimate_memory_for_schedule_with_optimizer(model, config, &schedule, shape, ema, riemannion)?;
    Ok((est.to_preflight_need(), est.activation_bytes.saturating_add(est.logit_bytes)))
}

/// Configuration for one Mode-A training autotune invocation.
pub struct TrainAutotuneRequest<'a> {
    pub cmd: &'static str,
    pub recalibrate: bool,
    pub explicit_mem_budget: Option<u64>,
    pub pinned_batch: Option<usize>,
    pub max_data_width: usize,
    pub profile_dir: Option<PathBuf>,
    pub key_inputs_base: TrainProfileKeyInputs,
    pub opt_state_to_materialize: &'a [&'a Array],
    /// Post-backward bytes added to the measured forward/backward peak.
    pub nonresident_update_reserve: u64,
}

/// Run Mode-A startup training autotune (cache lookup + live revalidation, or Phase B floor
/// calibration + Phase C full-width Pareto bake-off + atomic cache write).
///
/// Materializes lazy `AdamW` state and clears the buffer pool BEFORE measuring `m_static_live`
/// and `m_static_metal`. Restores model schedule and clears pooled buffers via [`ProbeGuard`] on
/// every exit path.
#[allow(clippy::too_many_arguments)]
pub fn resolve_or_calibrate_train_plan(
    model: &mut LlamaModel,
    facts: &Facts,
    req: TrainAutotuneRequest<'_>,
    ntk_allowed: impl FnMut(usize) -> bool,
    analytical_need: impl FnMut(&LlamaModel, usize, usize, &[bool]) -> Result<(Need, u64)>,
    phase_b_assessment: impl FnMut(&LlamaModel, usize, &[bool]) -> Result<(Level, u64)>,
    run_probe_step: impl FnMut(&mut LlamaModel, usize, usize, &ProbeBudget) -> std::result::Result<usize, TrialAbort>,
) -> Result<TrainAutotuneResult> {
    let fallback_cpu = facts.cpu;
    resolve_or_calibrate_train_plan_with_refresh(
        model,
        req,
        move || {
            crate::alloc::reset_step_peak();
            let f = if fallback_cpu {
                crate::preflight::probe_cpu()
            } else {
                crate::preflight::probe()
            };
            (f, ProbeLiveTelemetry::capture())
        },
        ProbeLiveTelemetry::capture,
        ntk_allowed,
        analytical_need,
        phase_b_assessment,
        run_probe_step,
    )
}

/// Test-hookable core of [`resolve_or_calibrate_train_plan`] with injectable live fact/telemetry
/// refresh closure so deterministic CPU tests can exercise post-materialization admission,
/// Phase B anchor refusal, and Phase C headroom shrink without Metal hardware.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_or_calibrate_train_plan_with_refresh(
    model: &mut LlamaModel,
    req: TrainAutotuneRequest<'_>,
    mut refresh_facts: impl FnMut() -> (Facts, ProbeLiveTelemetry),
    mut capture_step_snap: impl FnMut() -> ProbeLiveTelemetry,
    mut ntk_allowed: impl FnMut(usize) -> bool,
    mut analytical_need: impl FnMut(&LlamaModel, usize, usize, &[bool]) -> Result<(Need, u64)>,
    mut phase_b_assessment: impl FnMut(&LlamaModel, usize, &[bool]) -> Result<(Level, u64)>,
    mut run_probe_step: impl FnMut(&mut LlamaModel, usize, usize, &ProbeBudget) -> std::result::Result<usize, TrialAbort>,
) -> Result<TrainAutotuneResult> {
    let t_total = Instant::now();
    model.check_selective_checkpoint_supported(Some(req.cmd))?;
    let num_layers = model.config.num_layers;
    let probe_width = req.max_data_width.clamp(1, 1024);
    let full_width = req.max_data_width.max(1);

    // 1. Pre-probe lazy AdamW materialization + pool clear -> refresh facts & static baseline.
    if !req.opt_state_to_materialize.is_empty() {
        crate::eval(req.opt_state_to_materialize)?;
    }
    crate::alloc::clear_cache();
    let (init_facts, static_snap) = refresh_facts();
    let mut budget = ProbeBudget::initialize(req.cmd, &init_facts, static_snap, req.explicit_mem_budget)?;
    if budget.swap_unavailable {
        eprintln!("{}", ProbeBudget::swap_unavailable_warning(req.cmd));
    }
    let static_max = budget.m_static_live.max(budget.m_static_metal);

    // 2. Finalize profile key with actual validated budget.
    let mut key_inputs = req.key_inputs_base;
    key_inputs.budget_bytes = budget.initial_budget_bytes;
    let key_hex = key_inputs.compute_hex();

    let cache_dir = match req.profile_dir {
        Some(d) => Some(d),
        None => {
            eprintln!("{}", format_cache_unavailable_warning(req.cmd));
            None
        }
    };
    let cache_path = cache_dir.as_deref().map(|d| train_profile_path(d, &key_hex));

    // 3. Cache read + live headroom revalidation (skipped on --recalibrate or unset cache dir).
    if !req.recalibrate
        && let (Some(dir), Some(path)) = (cache_dir.as_deref(), cache_path.as_deref())
    {
        match read_train_profile(dir, &key_hex) {
            Ok(Some(prof)) => {
                let reval = revalidate_cached_profile(
                    &prof,
                    &key_hex,
                    num_layers,
                    req.pinned_batch,
                    &budget,
                    |count| model.deterministic_checkpoint_mask(count),
                    &mut ntk_allowed,
                    |b, mask| {
                        let (level, transient) = phase_b_assessment(model, b, mask)?;
                        let projected = (req.nonresident_update_reserve > 0)
                            .then_some((transient, req.nonresident_update_reserve));
                        Ok((level, projected))
                    },
                );
                match reval {
                    Ok(()) => {
                        let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
                        let ckpt_layers = prof.ckpt_mask.iter().filter(|&&b| b).count();
                        let event = AutoProbeEvent {
                            ts_unix_ms: unix_time_ms(),
                            trainer: req.cmd,
                            source: AutotuneSource::CacheHit.as_str(),
                            cache_path: Some(path.display().to_string()),
                            batch: prof.batch as u64,
                            ckpt_layers: ckpt_layers as u64,
                            num_layers: num_layers as u64,
                            budget_bytes: budget.effective_budget_bytes,
                            static_bytes: static_max,
                            measured_peak_bytes: prof.measured_step_peak_bytes,
                            probe_elapsed_ms: elapsed_ms,
                            candidates_tried: 0,
                            stopped_climb_reason: None,
                        };
                        return Ok(TrainAutotuneResult {
                            batch: prof.batch,
                            ckpt_mask: prof.ckpt_mask,
                            source: AutotuneSource::CacheHit,
                            cache_path,
                            auto_probe_event: event,
                        });
                    }
                    Err(reason) => {
                        eprintln!("{}", format_ignore_cache_warning(req.cmd, path, &reason));
                    }
                }
            }
            Ok(None) => {}
            Err(reason) => {
                eprintln!("{}", format_ignore_cache_warning(req.cmd, path, &reason));
            }
        }
    }

    // 4. Fresh Mode-A probe guarded by RAII ProbeGuard.
    let anchor_counts = PhaseBFloorModel::anchor_counts(num_layers);
    let mut anchor_plans: Vec<(usize, Vec<bool>, Need, u64)> = Vec::with_capacity(anchor_counts.len());
    for anchor_n in anchor_counts {
        let mask = model.deterministic_checkpoint_mask(anchor_n)?;
        let (need, analytical_transient) = analytical_need(model, 1, probe_width, &mask)?;
        anchor_plans.push((anchor_n, mask, need, analytical_transient));
    }
    let mut guard = ProbeGuard::enter(model);
    let anchor_samples = run_phase_b_anchors(
        req.cmd,
        num_layers,
        probe_width,
        &mut budget,
        req.explicit_mem_budget,
        req.nonresident_update_reserve,
        &mut refresh_facts,
        |anchor_n| {
            let (_, _, need, transient) = anchor_plans
                .iter()
                .find(|(n, _, _, _)| *n == anchor_n)
                .ok_or_else(|| crate::Error::Internal(format!("missing Phase B anchor plan for {anchor_n}")))?;
            Ok((need.clone(), *transient))
        },
        |anchor_n, cur_budget| {
            let mask = anchor_plans
                .iter()
                .find(|(n, _, _, _)| *n == anchor_n)
                .map(|(_, m, _, _)| m.clone())
                .ok_or_else(|| {
                    TrialAbort::Fatal(crate::Error::Internal(format!(
                        "missing Phase B anchor mask for {anchor_n}"
                    )))
                })?;
            guard
                .set_schedule(TrainingCheckpointSchedule::Mask(mask))
                .map_err(TrialAbort::Fatal)?;
            guard.clear_pool();
            crate::alloc::reset_step_peak();
            let step_res = run_probe_step(guard.model_mut(), 1, probe_width, cur_budget);
            let snap = capture_step_snap();
            guard.clear_pool();
            step_res.map(|_| snap)
        },
    )?;

    let mut floor = PhaseBFloorModel::from_samples(anchor_samples, static_max);
    floor.nonresident_update_reserve = req.nonresident_update_reserve;
    let (post_b_facts, _) = refresh_facts();
    let finalists = build_phase_c_finalists(
        num_layers,
        full_width,
        req.pinned_batch,
        &budget,
        &floor,
        &post_b_facts,
        ntk_allowed,
        |b, ckpt_n| {
            let mask = guard.model().deterministic_checkpoint_mask(ckpt_n)?;
            analytical_need(guard.model(), b, full_width, &mask)
        },
    )?;

    let outcome = run_phase_c_trials(
        req.cmd,
        num_layers,
        &finalists,
        &mut budget,
        req.explicit_mem_budget,
        &mut refresh_facts,
        |batch, ckpt_n, cur_budget| {
            let mask = guard
                .model()
                .deterministic_checkpoint_mask(ckpt_n)
                .map_err(TrialAbort::Fatal)?;
            guard
                .set_schedule(TrainingCheckpointSchedule::Mask(mask))
                .map_err(TrialAbort::Fatal)?;
            guard.clear_pool();
            crate::alloc::reset_step_peak();
            let t0 = Instant::now();
            let rows = run_probe_step(guard.model_mut(), batch, full_width, cur_budget)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let telemetry = capture_step_snap();
            guard.clear_pool();
            Ok(TrialStepObservation {
                elapsed_ms,
                forward_rows: rows,
                telemetry,
            })
        },
        |msg| eprintln!("{msg}"),
    )?;

    let winning_mask = guard
        .model()
        .deterministic_checkpoint_mask(outcome.winner.ckpt_layers)?;
    guard.finish_and_reset_peaks();

    let probe_elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let calibrated_ms = probe_elapsed_ms.round().max(0.0) as u64;
    let profile_doc = TrainProfileV1 {
        profile_key: key_hex,
        num_layers,
        batch: outcome.winner.batch,
        ckpt_mask: winning_mask.clone(),
        measured_static_bytes: static_max,
        measured_step_peak_bytes: outcome.winner.measured_step_peak_bytes,
        forward_rows_per_ms: outcome.winner.forward_rows_per_ms,
        calibrated_ms,
    };
    let written_path = if let Some(dir) = cache_dir.as_deref() {
        Some(write_train_profile_atomic(dir, &profile_doc)?)
    } else {
        None
    };

    let event = AutoProbeEvent {
        ts_unix_ms: unix_time_ms(),
        trainer: req.cmd,
        source: AutotuneSource::Calibrated.as_str(),
        cache_path: written_path.as_ref().map(|p| p.display().to_string()),
        batch: outcome.winner.batch as u64,
        ckpt_layers: outcome.winner.ckpt_layers as u64,
        num_layers: num_layers as u64,
        budget_bytes: budget.effective_budget_bytes,
        static_bytes: static_max,
        measured_peak_bytes: outcome.winner.measured_step_peak_bytes,
        probe_elapsed_ms,
        candidates_tried: outcome.candidates_tried as u64,
        stopped_climb_reason: outcome.stopped_climb_reason,
    };
    Ok(TrainAutotuneResult {
        batch: outcome.winner.batch,
        ckpt_mask: winning_mask,
        source: AutotuneSource::Calibrated,
        cache_path: written_path,
        auto_probe_event: event,
    })
}

/// Format an explicit Error if `run_probe_step` wants to abort on a live check mid-step.
pub fn check_probe_live_boundary(budget: &ProbeBudget) -> std::result::Result<(), TrialAbort> {
    let snap = ProbeLiveTelemetry::capture();
    budget.check_live_limits(snap).map_err(TrialAbort::LiveLimit)
}
