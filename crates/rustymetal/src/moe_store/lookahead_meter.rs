//! Float-free 16-prediction `u16` shift register [`TransitionAccuracyMeter`] and per-`logical_step_idx`
//! [`StepAccuracyTracker`] (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §7).

#![deny(unsafe_code)]

use std::collections::BTreeMap;

/// Default throttled steps between periodic 1-expert recovery probes.
pub const DEFAULT_RECOVERY_PROBE_INTERVAL: u32 = 16;

/// Adaptive prefetch depth regime derived strictly from integer popcount over a 16-bit window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccuracyRegime {
    Boost,
    Sustain,
    Throttled,
}

/// Float-free 16-prediction `u16` shift register controlling per-logical-step lookahead depth:
/// `>= 10/16` Boost, `>= 4/16` Sustain, `< 4/16` Throttled (`0`, with periodic 1-expert probe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionAccuracyMeter {
    history: u16,
    samples: u8,
    throttled_steps: u32,
    probe_interval: u32,
}

impl Default for TransitionAccuracyMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl TransitionAccuracyMeter {
    pub const fn new() -> Self {
        Self::with_probe_interval(DEFAULT_RECOVERY_PROBE_INTERVAL)
    }

    pub const fn with_probe_interval(probe_interval: u32) -> Self {
        Self {
            history: 0,
            samples: 0,
            throttled_steps: 0,
            probe_interval: if probe_interval == 0 { 1 } else { probe_interval },
        }
    }

    /// Shift one prediction outcome (`hit = true` -> LSB `1`, `false` -> `0`) into the 16-bit mask.
    pub fn record(&mut self, hit: bool) {
        self.history = (self.history << 1) | u16::from(hit);
        if self.samples < 16 {
            self.samples += 1;
        }
        if self.regime() != AccuracyRegime::Throttled {
            self.throttled_steps = 0;
        }
    }

    pub const fn history_bits(&self) -> u16 { self.history }
    pub const fn samples(&self) -> u8 { self.samples }
    pub const fn hits_in_window(&self) -> u32 { self.history.count_ones() }

    /// Current accuracy regime (float-free): cold start stays in `Sustain` until `< 4/16` is certain.
    pub const fn regime(&self) -> AccuracyRegime {
        let hits = self.history.count_ones();
        if hits >= 10 {
            AccuracyRegime::Boost
        } else if hits >= 4 || (self.samples < 16 && (self.samples as u32).saturating_sub(hits) <= 12) {
            AccuracyRegime::Sustain
        } else {
            AccuracyRegime::Throttled
        }
    }

    /// Return candidate budget for the next decode step (`0` when throttled, `1` on recovery probe).
    pub fn next_budget(&mut self, base_k: usize, boost_k: usize) -> usize {
        match self.regime() {
            AccuracyRegime::Boost => {
                self.throttled_steps = 0;
                boost_k.max(base_k)
            }
            AccuracyRegime::Sustain => {
                self.throttled_steps = 0;
                base_k
            }
            AccuracyRegime::Throttled => {
                self.throttled_steps = self.throttled_steps.saturating_add(1);
                if self.throttled_steps >= self.probe_interval {
                    self.throttled_steps = 0;
                    1
                } else {
                    0
                }
            }
        }
    }
}

/// Per-`logical_step_idx` tracker keeping looped MoE passes (`inkling2`, `GLM-5.4`) independent
/// while `MoeSlotDirectory` remains keyed by `phys_layer`.
#[derive(Debug, Clone)]
pub struct StepAccuracyTracker {
    meters: BTreeMap<usize, TransitionAccuracyMeter>,
    probe_interval: u32,
}

impl StepAccuracyTracker {
    pub fn new(probe_interval: u32) -> Self {
        Self { meters: BTreeMap::new(), probe_interval: probe_interval.max(1) }
    }

    pub fn meter_mut(&mut self, logical_step_idx: usize) -> &mut TransitionAccuracyMeter {
        let interval = self.probe_interval;
        self.meters
            .entry(logical_step_idx)
            .or_insert_with(|| TransitionAccuracyMeter::with_probe_interval(interval))
    }

    pub fn meter(&self, logical_step_idx: usize) -> Option<&TransitionAccuracyMeter> {
        self.meters.get(&logical_step_idx)
    }

    pub fn next_budget(&mut self, logical_step_idx: usize, base_k: usize, boost_k: usize) -> usize {
        self.meter_mut(logical_step_idx).next_budget(base_k, boost_k)
    }
}
