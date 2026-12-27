//! Bounded Fast GPU calibration of existing schedules and KV codecs.

mod schedule;

use super::profile_store::{UnifiedProfile, UnifiedProfileMode};
use super::{KvChoice, TunedServeKnobs};
use crate::{Array, Dtype, Error, Result, T1Thresholds, T1ThresholdsGuard};
use reference::rope::{exp_f64, ln_f64};
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
pub use schedule::{ScheduleKind, ScheduleShape, probe_schedules};
use std::time::Instant;

const PREFILL: usize = 3 * SEAL_ROWS;
pub const REQUIRED_CONTEXT: usize = SINK_ROWS + PREFILL + STEPS;
pub const SPARSE_TOP_K: usize = 1;
const STEPS: usize = 16;
const KL_MEAN_MAX: f64 = 0.025;
const KL_STEP_MAX: f64 = 0.05;

#[derive(Clone, Copy)]
pub enum KvProbeArm {
    Unquantised,
    Sealed,
    PhaseSmooth,
}

/// Live model hooks for the calibration protocol. The caller owns cache
/// construction and derives eligibility from its loaded decoder topology.
pub trait CalibrationModel {
    type Cache;
    fn is_fast_gpu(&self) -> bool;
    fn schedules(&self) -> Result<(T1Thresholds, Option<usize>)>;
    fn supports(&self, arm: KvProbeArm) -> bool;
    fn new_cache(&self, arm: KvProbeArm) -> Result<Self::Cache>;
    fn forward(&self, tokens: &[u32], cache: &mut Self::Cache) -> Result<Array>;
}

/// Run on a loaded Fast GPU model. Seed tokens are drawn from a real prompt by
/// the caller and repeated to fill the bounded context. Exact/CPU/disabled
/// contexts return before reading model weights or changing dispatch state.
pub fn calibrate_checkpoint(
    mode: UnifiedProfileMode,
    model: &impl CalibrationModel,
    seed_tokens: &[u32],
) -> Result<Option<UnifiedProfile>> {
    if !mode.enabled() || !model.is_fast_gpu() {
        return Ok(None);
    }
    let start = Instant::now();
    let (t1_thresholds, moe_crossover) = model.schedules()?;
    let _thresholds = T1ThresholdsGuard::new(t1_thresholds)?;
    let mut profile = UnifiedProfile {
        t1_thresholds,
        moe_crossover,
        serve_knobs: TunedServeKnobs {
            kv_quant: Some(KvChoice::F16),
            ..Default::default()
        },
        ..Default::default()
    };
    if model.supports(KvProbeArm::Sealed) {
        let mut panel = [0; SINK_ROWS + PREFILL];
        if seed_tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "calibration requires prompt tokens".into(),
            ));
        }
        for (dst, &token) in panel.iter_mut().zip(seed_tokens.iter().cycle()) {
            *dst = token;
        }
        let baseline = probe_baseline(model, &panel)?;
        if let Some(kl) = compare(model, KvProbeArm::Sealed, &panel, &baseline)? {
            profile.kv_probe_mean_kl = Some(kl.mean);
            if kl.accepted() {
                profile.serve_knobs.kv_quant = Some(KvChoice::Tq4);
                if model.supports(KvProbeArm::PhaseSmooth)
                    && let Some(kl) = compare(model, KvProbeArm::PhaseSmooth, &panel, &baseline)?
                {
                    profile.kv_probe_mean_kl = Some(kl.mean);
                    if kl.accepted() {
                        profile.kv_sparse_top_k = Some(SPARSE_TOP_K);
                        profile.kv_sparse_delta = Some("phase-smooth");
                    }
                }
            }
        }
    }
    profile.calibrated_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(Some(profile))
}

struct Baseline {
    input: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

fn prefill<M: CalibrationModel>(model: &M, cache: &mut M::Cache, panel: &[u32]) -> Result<u32> {
    let mut logits = model.forward(&panel[..SINK_ROWS], cache)?;
    logits.eval()?;
    for chunk in panel[SINK_ROWS..].as_chunks::<SEAL_ROWS>().0 {
        logits = model.forward(chunk, cache)?;
        logits.eval()?;
    }
    argmax(&logits.try_astype(Dtype::F32)?.to_vec()?)
}

fn argmax(logits: &[f32]) -> Result<u32> {
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(Error::Format("calibration requires finite logits".into()));
    }
    let index = logits
        .iter()
        .enumerate()
        .rev()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .ok_or_else(|| Error::Format("calibration requires nonempty logits".into()))?;
    u32::try_from(index).map_err(|_| Error::Format("calibration token id out of range".into()))
}

fn probe_baseline(model: &impl CalibrationModel, panel: &[u32]) -> Result<Baseline> {
    let mut cache = model.new_cache(KvProbeArm::Unquantised)?;
    let mut token = prefill(model, &mut cache, panel)?;
    let mut baseline = Baseline {
        input: Vec::with_capacity(STEPS),
        logits: Vec::with_capacity(STEPS),
    };
    for _ in 0..STEPS {
        baseline.input.push(token);
        let logits = model
            .forward(&[token], &mut cache)?
            .try_astype(Dtype::F32)?
            .to_vec()?;
        token = argmax(&logits)?;
        baseline.logits.push(logits);
    }
    Ok(baseline)
}

struct ProbeKl {
    mean: f64,
    max: f64,
}

impl ProbeKl {
    fn accepted(&self) -> bool {
        self.mean <= KL_MEAN_MAX && self.max <= KL_STEP_MAX
    }
}

fn compare(
    model: &impl CalibrationModel,
    arm: KvProbeArm,
    panel: &[u32],
    baseline: &Baseline,
) -> Result<Option<ProbeKl>> {
    let mut cache = match model.new_cache(arm) {
        Ok(cache) => cache,
        Err(Error::Unsupported(_) | Error::InvalidArgument(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    prefill(model, &mut cache, panel)?;
    let mut sum = 0.0;
    let mut max = 0.0_f64;
    for (&token, expected) in baseline.input.iter().zip(&baseline.logits) {
        let logits = model
            .forward(&[token], &mut cache)?
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let kl = centered_kl(expected, &logits)?;
        sum += kl;
        max = max.max(kl);
    }
    Ok(Some(ProbeKl {
        mean: sum / STEPS as f64,
        max,
    }))
}

fn log_normalizer(logits: &[f32]) -> Result<(f64, f64)> {
    let mut max = f64::NEG_INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return Err(Error::Format("calibration requires finite logits".into()));
        }
        max = max.max(f64::from(value));
    }
    let sum = logits
        .iter()
        .map(|&x| exp_f64(f64::from(x) - max))
        .sum::<f64>();
    Ok((max, ln_f64(sum)))
}

/// Allocation-free centered KL with the same T0 transcendental functions as reference::kl.
fn centered_kl(baseline: &[f32], candidate: &[f32]) -> Result<f64> {
    if baseline.is_empty() || baseline.len() != candidate.len() {
        return Err(Error::Format("calibration logit length mismatch".into()));
    }
    let (p_max, p_log_sum) = log_normalizer(baseline)?;
    let (q_max, q_log_sum) = log_normalizer(candidate)?;
    let mut kl = 0.0;
    for (&p, &q) in baseline.iter().zip(candidate) {
        let p_log = (f64::from(p) - p_max) - p_log_sum;
        let q_log = (f64::from(q) - q_max) - q_log_sum;
        let probability = exp_f64(p_log);
        kl += probability * (p_log - q_log);
    }
    if !kl.is_finite() {
        return Err(Error::Format("calibration KL is nonfinite".into()));
    }
    Ok(kl.max(0.0))
}

#[cfg(test)]
#[path = "calibrate_tests.rs"]
mod tests;
