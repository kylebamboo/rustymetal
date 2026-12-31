//! Detached in-RAM FP32 Tail-EMA shadow parameters and Exact separately-rounded recurrence
//! (`docs/FP_CONTRACT_LORA_RESUME.md` §2.4).
//!
//! Shadows are eagerly allocated as owned, row-major, evaluated `F32` buffers matching every
//! post-clamp trainable master in [`super::LoraAdapter::params`] (`lora_A`, `lora_B`, DoRA `m`,
//! IA³ `ia3_l`, and `modules_to_save` F32 masters). They never enter `model.adapter`,
//! `Trainable::{masters, leaves}`, or live loss/optimizer graphs, preserving `0-ULP` live-training
//! invariance between EMA-ON and EMA-OFF runs.

use crate::{Array, Dtype, Error, Result};
use std::path::Path;

/// Verbatim CLI refusal suffix when `--ema-decay` is non-finite, subnormal (DAZ), or outside `(0, 1)`.
pub const ERR_EMA_DECAY_RANGE: &str = "--ema-decay must be finite in (0, 1)";
/// Verbatim CLI refusal suffix when `--ema-start-step` is not an integer in `1..=--steps`.
pub const ERR_EMA_START_STEP_RANGE: &str = "--ema-start-step must be an integer in 1..=--steps";
/// Verbatim CLI refusal suffix when `--ema-start-step` is passed without active EMA.
pub const ERR_EMA_START_STEP_REQUIRES_DECAY: &str = "--ema-start-step requires --ema-decay";
/// Verbatim CLI refusal suffix when `--ema-decay` is passed while resuming a non-EMA checkpoint.
pub const ERR_EMA_RESUME_WITHOUT_EMA: &str =
    "--ema-decay cannot be enabled when resuming a checkpoint saved without EMA";
/// Verbatim CLI refusal suffix when explicit CLI EMA flags conflict with saved checkpoint EMA settings.
pub const ERR_EMA_RESUME_MISMATCH: &str = "CLI EMA settings do not match the saved checkpoint";
/// Verbatim CLI refusal suffix when `--save-merged` overlaps any protected EMA export directory.
pub const ERR_EMA_MERGE_OVERLAP: &str = "--save-merged must not overlap the EMA export directory";

/// Format the verbatim CLI refusal suffix for missing, malformed, or digest-mismatched EMA state.
pub fn err_resume_invalid_ema(dir: &Path) -> String {
    format!("--resume: invalid EMA state in {}", dir.display())
}

/// True iff `decay` is a finite, normal (non-subnormal under Exact DAZ) `f32` strictly in `(0, 1)`.
pub fn is_valid_ema_decay(decay: f32) -> bool {
    decay.is_normal() && decay > 0.0 && decay < 1.0
}

/// Parse a CLI `--ema-decay` string directly to `f32` and validate `0.0 < D < 1.0` after rounding/DAZ.
pub fn parse_ema_decay_str(raw: &str) -> Option<f32> {
    if raw.is_empty() || raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    let val = raw.parse::<f32>().ok()?;
    is_valid_ema_decay(val).then_some(val)
}

/// Expected persisted EMA update count for `(completed_steps, start_step)` using checked arithmetic.
/// Returns `None` if `start_step == 0` or arithmetic overflows.
pub fn expected_ema_updates(completed_steps: u64, start_step: u64) -> Option<u64> {
    if start_step == 0 {
        return None;
    }
    if completed_steps < start_step {
        Some(0)
    } else {
        completed_steps.checked_sub(start_step)?.checked_add(1)
    }
}

/// Validated Tail-EMA configuration (`decay` in exact IEEE-754 bits, 1-based global `start_step`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EmaConfig {
    decay_bits: u32,
    start_step: u64,
}

impl EmaConfig {
    /// Construct a validated [`EmaConfig`] from an `f32` decay and 1-based global `start_step`.
    pub fn new(decay: f32, start_step: u64) -> Result<Self> {
        if !is_valid_ema_decay(decay) {
            return Err(Error::InvalidArgument(ERR_EMA_DECAY_RANGE.into()));
        }
        if start_step == 0 {
            return Err(Error::InvalidArgument(ERR_EMA_START_STEP_RANGE.into()));
        }
        Ok(Self {
            decay_bits: decay.to_bits(),
            start_step,
        })
    }

    /// Construct a validated [`EmaConfig`] from raw IEEE-754 `decay_bits` and 1-based `start_step`.
    pub fn from_bits(decay_bits: u32, start_step: u64) -> Result<Self> {
        Self::new(f32::from_bits(decay_bits), start_step)
    }

    pub fn decay(&self) -> f32 {
        f32::from_bits(self.decay_bits)
    }

    pub fn decay_bits(&self) -> u32 {
        self.decay_bits
    }

    pub fn start_step(&self) -> u64 {
        self.start_step
    }
}

/// Staged candidate EMA update awaiting atomic live-parameter install.
pub(crate) struct PreparedEmaUpdate {
    next_updates: u64,
    next_shadows: Option<Vec<Array>>,
}

/// Deterministic fault injection points for atomic failed-step tests (`#[doc(hidden)]`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UpdateFaultForTest {
    /// Fail during EMA candidate preparation (before live parameter install).
    FailEmaCandidate,
    /// Fail immediately after EMA candidate preparation and before live parameter install.
    FailBeforeLiveInstall,
}

/// Detached trainer-owned FP32 Tail-EMA shadow parameters.
#[derive(Clone)]
pub struct EmaState {
    config: EmaConfig,
    updates: u64,
    shadows: Vec<Array>,
}

impl EmaState {
    /// Eagerly allocate and evaluate detached owned row-major `+0.0_f32` shadow buffers matching
    /// every trainable master in `masters` (`4 * n` logical payload bytes; physical allocator
    /// `live_bytes` delta equals the sum of per-tensor page-rounded buckets, literal `4 * n` on
    /// page-multiple shapes, with zero mmap views).
    pub fn new_for_params(config: EmaConfig, masters: &[Array]) -> Result<Self> {
        let mut max_elems = 0usize;
        for (k, m) in masters.iter().enumerate() {
            if m.dtype() != Dtype::F32 {
                return Err(Error::InvalidArgument(format!(
                    "ema: trainable parameter {k} must have dtype F32, got {:?}",
                    m.dtype()
                )));
            }
            max_elems = max_elems.max(m.size());
        }
        let zeros = vec![0.0_f32; max_elems];
        let mut shadows = Vec::with_capacity(masters.len());
        for m in masters {
            let n = m.size();
            shadows.push(Array::from_slice(&zeros[..n], m.shape(), m.device())?);
        }
        let refs: Vec<&Array> = shadows.iter().collect();
        crate::eval(&refs)?;
        Ok(Self {
            config,
            updates: 0,
            shadows,
        })
    }

    /// Validate that `masters` match optimizer first-moment tensors (`count`, `shape`, `device`)
    /// before eagerly allocating detached `+0.0_f32` shadows via [`Self::new_for_params`].
    pub(crate) fn new_for_optimizer_params(
        config: EmaConfig,
        masters: &[Array],
        opt_moments: &[Array],
    ) -> Result<Self> {
        if masters.len() != opt_moments.len() {
            return Err(Error::InvalidArgument(format!(
                "ema: model trainable parameter count {} does not match optimizer moment count {}",
                masters.len(),
                opt_moments.len()
            )));
        }
        for (k, (master, moment)) in masters.iter().zip(opt_moments).enumerate() {
            if master.shape() != moment.shape() || master.device() != moment.device() {
                return Err(Error::InvalidArgument(format!(
                    "ema: model parameter {k} does not match optimizer moment geometry or device"
                )));
            }
        }
        Self::new_for_params(config, masters)
    }

    /// Construct an [`EmaState`] from restored, verified owned `F32` shadow arrays, validating
    /// count, shape, dtype, and device against `masters`.
    pub fn from_restored(
        config: EmaConfig,
        updates: u64,
        shadows: Vec<Array>,
        masters: &[Array],
    ) -> Result<Self> {
        if shadows.len() != masters.len() {
            return Err(Error::InvalidArgument(format!(
                "ema: shadow count {} does not match trainable parameter count {}",
                shadows.len(),
                masters.len()
            )));
        }
        for (k, (s, m)) in shadows.iter().zip(masters).enumerate() {
            if s.dtype() != Dtype::F32 {
                return Err(Error::InvalidArgument(format!(
                    "ema: shadow {k} must have dtype F32, got {:?}",
                    s.dtype()
                )));
            }
            if s.shape() != m.shape() {
                return Err(Error::InvalidArgument(format!(
                    "ema: shadow {k} shape {:?} does not match parameter shape {:?}",
                    s.shape(),
                    m.shape()
                )));
            }
            if s.device() != m.device() {
                return Err(Error::InvalidArgument(format!(
                    "ema: shadow {k} device {:?} does not match parameter device {:?}",
                    s.device(),
                    m.device()
                )));
            }
        }
        let refs: Vec<&Array> = shadows.iter().collect();
        crate::eval(&refs)?;
        Ok(Self {
            config,
            updates,
            shadows,
        })
    }

    pub fn config(&self) -> EmaConfig {
        self.config
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    pub fn shadows(&self) -> &[Array] {
        &self.shadows
    }

    /// Total persistent shadow bytes (`4 * sum(numel)`).
    pub fn shadow_bytes(&self) -> u64 {
        self.shadows
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add((s.size() as u64).saturating_mul(4)))
    }

    /// Prepare candidate shadow tensors for `next_completed_step` (1-based global completed step)
    /// using post-clamp `lora_params` followed by `saved_masters` (exact `LoraAdapter::params()`
    /// order). Does NOT mutate `self`; evaluates candidates and verifies every element is finite
    /// before returning.
    pub(crate) fn prepare_update(
        &self,
        next_completed_step: u64,
        lora_params: &[Array],
        saved_masters: &[Array],
    ) -> Result<PreparedEmaUpdate> {
        let total = lora_params.len().saturating_add(saved_masters.len());
        if total != self.shadows.len() {
            return Err(Error::InvalidArgument(format!(
                "ema: post-clamp parameter count {total} does not match shadow count {}",
                self.shadows.len()
            )));
        }
        for (k, (s, m)) in self
            .shadows
            .iter()
            .zip(lora_params.iter().chain(saved_masters.iter()))
            .enumerate()
        {
            if m.dtype() != Dtype::F32 {
                return Err(Error::InvalidArgument(format!(
                    "ema: parameter {k} must have dtype F32, got {:?}",
                    m.dtype()
                )));
            }
            if m.shape() != s.shape() {
                return Err(Error::InvalidArgument(format!(
                    "ema: parameter {k} shape {:?} does not match shadow shape {:?}",
                    m.shape(),
                    s.shape()
                )));
            }
            if m.device() != s.device() {
                return Err(Error::InvalidArgument(format!(
                    "ema: parameter {k} device {:?} does not match shadow device {:?}",
                    m.device(),
                    s.device()
                )));
            }
        }

        let start = self.config.start_step;
        if next_completed_step < start {
            if self.updates != 0 {
                return Err(Error::InvalidArgument(format!(
                    "ema: inconsistent updates {} before start_step {start} at step {next_completed_step}",
                    self.updates
                )));
            }
            return Ok(PreparedEmaUpdate {
                next_updates: 0,
                next_shadows: None,
            });
        }

        let expected = expected_ema_updates(next_completed_step, start).ok_or_else(|| {
            Error::Unsupported("ema: update counter overflows u64".into())
        })?;
        let next_updates = self
            .updates
            .checked_add(1)
            .ok_or_else(|| Error::Unsupported("ema: update counter overflows u64".into()))?;
        if next_updates != expected {
            return Err(Error::InvalidArgument(format!(
                "ema: update counter mismatch at step {next_completed_step} (expected {expected}, next {next_updates})"
            )));
        }

        let mut next_shadows = Vec::with_capacity(self.shadows.len());
        let mut master_buf = Vec::<f32>::new();
        if next_completed_step == start {
            // Exact detached F32 bit-copy of post-clamp masters (preserving -0.0).
            for (k, (s, m)) in self
                .shadows
                .iter()
                .zip(lora_params.iter().chain(saved_masters.iter()))
                .enumerate()
            {
                m.read_f32_into(&mut master_buf)?;
                if let Some((idx, &v)) = master_buf.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(Error::Internal(format!(
                        "ema: non-finite master parameter at tensor {k} index {idx} ({v})"
                    )));
                }
                next_shadows.push(Array::from_slice(&master_buf, s.shape(), s.device())?);
            }
        } else {
            // Exact F32 separately-rounded RNE recurrence via reference::ops (no implicit FMA):
            //   one_minus = sub(1.0, decay)
            //   next = add(mul(decay, old), mul(one_minus, master))
            let decay = self.config.decay();
            let one_minus = reference::ops::sub(1.0, decay);
            let mut shadow_buf = Vec::<f32>::new();
            for (k, (s, m)) in self
                .shadows
                .iter()
                .zip(lora_params.iter().chain(saved_masters.iter()))
                .enumerate()
            {
                s.read_f32_into(&mut shadow_buf)?;
                m.read_f32_into(&mut master_buf)?;
                if shadow_buf.len() != master_buf.len() {
                    return Err(Error::Internal(format!(
                        "ema: tensor {k} element length mismatch ({} != {})",
                        shadow_buf.len(),
                        master_buf.len()
                    )));
                }
                for (idx, (mv, &sv)) in master_buf.iter_mut().zip(&shadow_buf).enumerate() {
                    if !sv.is_finite() || !mv.is_finite() {
                        return Err(Error::Internal(format!(
                            "ema: non-finite input at tensor {k} index {idx} (shadow={sv}, master={mv})"
                        )));
                    }
                    let lhs = reference::ops::mul(decay, sv);
                    let rhs = reference::ops::mul(one_minus, *mv);
                    let out = reference::ops::add(lhs, rhs);
                    if !out.is_finite() {
                        return Err(Error::Internal(format!(
                            "ema: non-finite output at tensor {k} index {idx} ({out})"
                        )));
                    }
                    *mv = out;
                }
                next_shadows.push(Array::from_slice(&master_buf, s.shape(), s.device())?);
            }
        }

        let refs: Vec<&Array> = next_shadows.iter().collect();
        crate::eval(&refs)?;
        Ok(PreparedEmaUpdate {
            next_updates,
            next_shadows: Some(next_shadows),
        })
    }

    /// Infallibly commit a validated [`PreparedEmaUpdate`] after live parameter installation.
    pub(crate) fn commit(&mut self, prepared: PreparedEmaUpdate) {
        self.updates = prepared.next_updates;
        if let Some(next_shadows) = prepared.next_shadows {
            self.shadows = next_shadows;
        }
    }

    /// Drive production [`Self::prepare_update`] and [`Self::commit`] directly from controlled
    /// post-clamp master arrays in bit-exact edge tests (`#[doc(hidden)]`).
    #[doc(hidden)]
    pub fn step_from_masters_for_test(
        &mut self,
        next_completed_step: u64,
        lora_params: &[Array],
        saved_masters: &[Array],
    ) -> Result<()> {
        let prepared = self.prepare_update(next_completed_step, lora_params, saved_masters)?;
        self.commit(prepared);
        Ok(())
    }
}

/// Evaluate one scalar step of the Exact Tail-EMA recurrence (identical to [`EmaState::prepare_update`]).
pub fn ema_recurrence_exact_f32(decay: f32, shadow: f32, master: f32) -> f32 {
    let one_minus = reference::ops::sub(1.0, decay);
    let lhs = reference::ops::mul(decay, shadow);
    let rhs = reference::ops::mul(one_minus, master);
    reference::ops::add(lhs, rhs)
}
