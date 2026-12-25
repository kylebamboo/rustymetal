//! Draft policy (greedy vs coupled stochastic), per-request MTP telemetry, right-censored
//! per-depth acceptance EWMA (`depth_accept_ema`), and adaptive draft depth with hysteresis,
//! dwell, and periodic re-probing.

/// Maximum draft depth tracked by the shared per-depth EWMA controller.
pub const MTP_MAX_EWMA_DEPTH: usize = 8;

/// Exact `f32` power-of-two smoothing factor (`1 / 8`) for [`MtpRequestStats::depth_accept_ema`].
pub const DEPTH_EMA_ALPHA: f32 = 0.125;

/// Default per-depth conditional acceptance floor for [`MtpRequestStats::effective_depth_ewma`].
pub const DEFAULT_MTP_DEPTH_FLOOR: f32 = 0.25;

/// Upward hysteresis multiplier above `depth_floor` (`depth_floor * 1.15`).
pub const DEPTH_HYSTERESIS_UP_FACTOR: f32 = 1.15;

/// Minimum warmup verify steps before per-depth EWMA tapers draft depth.
pub const MTP_WARMUP_STEPS: usize = 16;

/// Consecutive reached updates below `depth_floor` (or above `depth_floor * 1.15`) required
/// before changing depth.
pub const MTP_HYSTERESIS_UPDATES: u32 = 8;

/// Minimum decode steps between depth transitions and between periodic upward reprobes.
pub const MTP_DWELL_STEPS: usize = MTP_REPROBE_INTERVAL;

/// Explicit policy controlling whether MTP drafting uses greedy argmax or coupled Philox sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftPolicy {
    /// Always draft with greedy argmax (highest acceptance on low temperatures and tight grammars).
    Greedy,
    /// Always use coupled Philox sampling when `temperature > 0.0`.
    CoupledStochastic,
    /// Stay greedy at low temperature or under active grammar, and only enable coupled stochastic
    /// drafting when `temperature >= min_temp` and rolling acceptance rate stays `>= min_accept_rate`.
    Adaptive {
        min_temp: f32,
        min_accept_rate: f32,
        allow_under_grammar: bool,
    },
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::Adaptive {
            min_temp: 0.5,
            min_accept_rate: 0.55,
            allow_under_grammar: false,
        }
    }
}

impl DraftPolicy {
    /// Decide whether a draft step should use coupled Philox stochastic sampling vs greedy argmax.
    pub fn use_stochastic(
        self,
        temperature: f32,
        grammar_active: bool,
        rolling_accept_rate: Option<f32>,
    ) -> bool {
        if !(temperature > 0.0 && temperature.is_finite()) {
            return false;
        }
        match self {
            Self::Greedy => false,
            Self::CoupledStochastic => true,
            Self::Adaptive { min_temp, min_accept_rate, allow_under_grammar } => {
                if temperature < min_temp || (grammar_active && !allow_under_grammar) {
                    return false;
                }
                rolling_accept_rate.is_none_or(|r| r >= min_accept_rate)
            }
        }
    }
}

/// Static context-length and live-concurrency depth ceiling (`k <= 4`).
///
/// Caps `configured_k` to `<= 4`, tapers across long context lengths (`>= 32k / 64k / 128k`) to
/// bound KV read amplification, and tapers across concurrent active slots (`1 / 2 / 3..=4 / 5..=8 / >8`)
/// to bound MoE expert union fan-out.
#[inline]
pub const fn ewma_depth_cap(configured_k: usize, ctx_len: usize, active_slots: usize) -> usize {
    let configured_k = if configured_k > 4 { 4 } else { configured_k };
    bounded_depth_cap(configured_k, ctx_len, active_slots, usize::MAX, 8)
}

/// Speculative depth under a resolved live-slot and per-slot context budget.
pub const fn bounded_depth_cap(
    configured_k: usize, ctx_len: usize, active_slots: usize, max_ctx: usize, max_slots: usize,
) -> usize {
    if ctx_len > max_ctx || active_slots > max_slots || max_ctx == 0 {
        return 0;
    }
    let k_cap = if configured_k < MTP_MAX_EWMA_DEPTH {
        configured_k
    } else {
        MTP_MAX_EWMA_DEPTH
    };
    let ctx_cap = if ctx_len < 32_768 {
        MTP_MAX_EWMA_DEPTH
    } else if ctx_len < 65_536 {
        3
    } else if ctx_len < 131_072 {
        2
    } else {
        1
    };
    let conc_cap = if active_slots <= 1 {
        MTP_MAX_EWMA_DEPTH
    } else if active_slots == 2 {
        3
    } else if active_slots <= 4 {
        2
    } else {
        1
    };
    let a = if k_cap < ctx_cap { k_cap } else { ctx_cap };
    if a < conc_cap { a } else { conc_cap }
}

/// Per-request speculative MTP & forced-run telemetry (always recorded even under greedy drafting).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MtpRequestStats {
    pub proposed: usize,
    pub accepted: usize,
    pub draft_steps: usize,
    pub forced_tokens: usize,
    pub rolling_accept_ema: Option<f32>,
    /// Tokens decoded without an MTP draft since the last verify step (drives the re-probe).
    pub undrafted_tokens: usize,
    /// Right-censored per-depth conditional acceptance EWMA (`alpha = 0.125`, exact `f32`
    /// power-of-two) indexed from zero.
    pub depth_accept_ema: [Option<f32>; MTP_MAX_EWMA_DEPTH],
    /// Count of reached (non-censored) observations at each tracked depth.
    pub depth_observations: [u64; MTP_MAX_EWMA_DEPTH],
    /// Count of accepted (`1.0`) observations at each tracked depth.
    pub depth_accepted: [u64; MTP_MAX_EWMA_DEPTH],
    // Hysteresis, dwell, and periodic reprobe state for `effective_depth_ewma`.
    ewma_cur_depth: Option<usize>,
    ewma_seen_obs: [u64; MTP_MAX_EWMA_DEPTH],
    ewma_prev_ema: [Option<f32>; MTP_MAX_EWMA_DEPTH],
    ewma_below_streak: [u32; MTP_MAX_EWMA_DEPTH],
    ewma_above_streak: [u32; MTP_MAX_EWMA_DEPTH],
    ewma_has_changed: bool,
    ewma_last_change_step: usize,
    ewma_last_reprobe_step: usize,
    ewma_reprobe_step: Option<usize>,
    ewma_total_steps: usize,
}

impl MtpRequestStats {
    fn observe_depth(&mut self, depth: usize, obs: f32) {
        self.depth_observations[depth] = self.depth_observations[depth].saturating_add(1);
        if obs > 0.5 {
            self.depth_accepted[depth] = self.depth_accepted[depth].saturating_add(1);
        }
        self.depth_accept_ema[depth] = Some(match self.depth_accept_ema[depth] {
            Some(prev) => DEPTH_EMA_ALPHA * obs + (1.0 - DEPTH_EMA_ALPHA) * prev,
            None => obs,
        });
    }

    pub fn record_step(&mut self, proposed: usize, accepted: usize) {
        self.draft_steps += 1;
        self.undrafted_tokens = 0;
        self.ewma_total_steps = self.ewma_total_steps.saturating_add(1);
        self.ewma_reprobe_step = None;
        self.proposed += proposed;
        self.accepted += accepted;
        if proposed > 0 {
            let step_rate = accepted as f32 / proposed as f32;
            self.rolling_accept_ema = Some(match self.rolling_accept_ema {
                Some(prev) => 0.10 * step_rate + 0.90 * prev,
                None => step_rate,
            });
            // Right-censored per-depth conditional updates (`alpha = 0.125`):
            // - `0..accepted.min(MTP_MAX_EWMA_DEPTH)` observe `1.0`
            // - `accepted` (if `< proposed && < MTP_MAX_EWMA_DEPTH`) observes `0.0`
            // - `> accepted` are right-censored (untouched)
            let acc = accepted.min(proposed);
            for d in 0..acc.min(MTP_MAX_EWMA_DEPTH) {
                self.observe_depth(d, 1.0);
            }
            if acc < proposed && acc < MTP_MAX_EWMA_DEPTH {
                self.observe_depth(acc, 0.0);
            }
        }
    }

    /// Note one token decoded without an MTP draft (adaptive depth `0`, or another drafter).
    pub fn note_undrafted_token(&mut self) {
        self.undrafted_tokens = self.undrafted_tokens.saturating_add(1);
        self.ewma_total_steps = self.ewma_total_steps.saturating_add(1);
        self.ewma_reprobe_step = None;
    }

    /// Per-depth EWMA adaptive draft depth with:
    /// - `16`-step warmup at `cap`,
    /// - right-censored per-depth EWMA (`alpha = 0.125`),
    /// - `8`-update hysteresis below `depth_floor` / above `depth_floor * 1.15`,
    /// - `32`-step dwell between depth changes + periodic reprobe (including from `k = 0`),
    /// - NaN guard failing closed to `0` + reprobe at [`MTP_REPROBE_INTERVAL`],
    /// - context-length and live-concurrency ceiling ([`ewma_depth_cap`]).
    pub fn effective_depth_ewma(
        &mut self,
        configured_k: usize,
        min_accept: f32,
        depth_floor: f32,
        ctx_len: usize,
        active_slots: usize,
    ) -> usize {
        self.effective_depth_with_cap(ewma_depth_cap(configured_k, ctx_len, active_slots), min_accept, depth_floor)
    }

    pub(crate) fn effective_depth_with_cap(&mut self, cap: usize, min_accept: f32, depth_floor: f32) -> usize {
        if cap == 0 {
            return 0;
        }
        let any_nan = min_accept.is_nan()
            || depth_floor.is_nan()
            || self.rolling_accept_ema.is_some_and(f32::is_nan)
            || self.depth_accept_ema.iter().any(|e| e.is_some_and(f32::is_nan));
        if any_nan {
            return usize::from(self.undrafted_tokens >= MTP_REPROBE_INTERVAL);
        }

        // Fold newly reached observations into per-depth hysteresis streaks.
        let up_thresh = depth_floor * DEPTH_HYSTERESIS_UP_FACTOR;
        for d in 0..MTP_MAX_EWMA_DEPTH {
            let obs = self.depth_observations[d];
            let delta = obs.saturating_sub(self.ewma_seen_obs[d]);
            if delta == 0 {
                continue;
            }
            let delta_u32 = u32::try_from(delta).unwrap_or(u32::MAX);
            if let Some(ema) = self.depth_accept_ema[d] {
                if ema < depth_floor {
                    if delta_u32 == 1 || self.ewma_prev_ema[d].is_some_and(|p| p < depth_floor) {
                        self.ewma_below_streak[d] = self.ewma_below_streak[d].saturating_add(delta_u32);
                    } else {
                        self.ewma_below_streak[d] = 1;
                    }
                    self.ewma_above_streak[d] = 0;
                } else if ema > up_thresh {
                    if delta_u32 == 1 || self.ewma_prev_ema[d].is_some_and(|p| p > up_thresh) {
                        self.ewma_above_streak[d] = self.ewma_above_streak[d].saturating_add(delta_u32);
                    } else {
                        self.ewma_above_streak[d] = 1;
                    }
                    self.ewma_below_streak[d] = 0;
                } else {
                    // Deadband `[depth_floor, depth_floor * 1.15]`: hold steady.
                    self.ewma_below_streak[d] = 0;
                    self.ewma_above_streak[d] = 0;
                }
                self.ewma_prev_ema[d] = Some(ema);
            }
            self.ewma_seen_obs[d] = obs;
        }

        if self.draft_steps < MTP_WARMUP_STEPS {
            self.ewma_cur_depth = Some(cap);
            return cap;
        }

        let mut cur = self.ewma_cur_depth.unwrap_or(cap);
        let dwell_ok = !self.ewma_has_changed
            || self.ewma_total_steps.saturating_sub(self.ewma_last_change_step) >= MTP_DWELL_STEPS;

        // Aggregate backoff when both rolling rate and depth 0 fall below `min_accept`.
        if cur > 0
            && dwell_ok
            && self.rolling_accept_ema.is_some_and(|r| r < min_accept)
            && self.depth_accept_ema[0].is_none_or(|e| e < min_accept)
        {
            self.ewma_cur_depth = Some(0);
            self.ewma_has_changed = true;
            self.ewma_last_change_step = self.ewma_total_steps;
            self.ewma_last_reprobe_step = self.ewma_total_steps;
            self.ewma_below_streak = [0; MTP_MAX_EWMA_DEPTH];
            self.ewma_above_streak = [0; MTP_MAX_EWMA_DEPTH];
            self.ewma_reprobe_step = None;
            return usize::from(self.undrafted_tokens >= MTP_REPROBE_INTERVAL);
        }

        let eff = cur.min(cap);
        // Step down by 1 depth if any active depth `0..eff` stayed below `depth_floor` for
        // `MTP_HYSTERESIS_UPDATES` (8) reached updates and the 32-step dwell elapsed.
        if eff > 0
            && dwell_ok
            && (0..eff).any(|d| self.ewma_below_streak[d] >= MTP_HYSTERESIS_UPDATES)
        {
            cur = eff - 1;
            self.ewma_cur_depth = Some(cur);
            self.ewma_has_changed = true;
            self.ewma_last_change_step = self.ewma_total_steps;
            self.ewma_last_reprobe_step = self.ewma_total_steps;
            self.ewma_below_streak[cur] = 0;
            self.ewma_above_streak[cur] = 0;
            self.ewma_reprobe_step = None;
            return cur;
        }

        // Step up by 1 depth if depth `cur` (i.e. `cur + 1`-th draft token) stayed above
        // `depth_floor * 1.15` for `MTP_HYSTERESIS_UPDATES` (8) reached updates and dwell elapsed.
        let depth0_ok = cur > 0 || self.depth_accept_ema[0].is_some_and(|e| e >= min_accept);
        if cur < cap
            && dwell_ok
            && depth0_ok
            && self.ewma_above_streak[cur] >= MTP_HYSTERESIS_UPDATES
        {
            cur += 1;
            self.ewma_cur_depth = Some(cur);
            self.ewma_has_changed = true;
            self.ewma_last_change_step = self.ewma_total_steps;
            self.ewma_last_reprobe_step = self.ewma_total_steps;
            self.ewma_above_streak[cur - 1] = 0;
            self.ewma_below_streak[cur - 1] = 0;
            self.ewma_reprobe_step = None;
            return cur;
        }

        // Periodic reprobe every `MTP_REPROBE_INTERVAL` (32) steps, including from `k = 0`.
        if cur == 0 {
            return usize::from(self.undrafted_tokens >= MTP_REPROBE_INTERVAL);
        }
        if cur < cap {
            if self.ewma_reprobe_step == Some(self.ewma_total_steps) {
                return (cur + 1).min(cap);
            }
            if self.ewma_total_steps.saturating_sub(self.ewma_last_reprobe_step) >= MTP_REPROBE_INTERVAL {
                self.ewma_last_reprobe_step = self.ewma_total_steps;
                self.ewma_reprobe_step = Some(self.ewma_total_steps);
                return (cur + 1).min(cap);
            }
        }
        cur.min(cap)
    }

    /// Draft depth for the next single-slot step (see [`adaptive_single_mtp_k`]).
    pub fn adaptive_k(&self, configured_k: usize) -> usize {
        self.adaptive_k_with_min_accept(configured_k, DEFAULT_MTP_MIN_ACCEPT)
    }

    /// Draft depth for the next single-slot step with an explicit adaptive-backoff threshold
    /// `min_accept` (see [`adaptive_single_mtp_k_with_min_accept`]).
    pub fn adaptive_k_with_min_accept(&self, configured_k: usize, min_accept: f32) -> usize {
        adaptive_single_mtp_k_with_min_accept(
            self.draft_steps,
            self.rolling_accept_rate(),
            self.undrafted_tokens,
            configured_k,
            min_accept,
        )
    }

    pub fn accept_rate(&self) -> Option<f32> {
        (self.proposed > 0).then_some(self.accepted as f32 / self.proposed as f32)
    }

    pub fn rolling_accept_rate(&self) -> Option<f32> {
        self.rolling_accept_ema.or_else(|| self.accept_rate())
    }

    /// Mean emitted tokens per verify step (`1 + accepted / draft_steps`), or `None` if no steps.
    pub fn mean_accept_len(&self) -> Option<f32> {
        (self.draft_steps > 0)
            .then_some(1.0 + (self.accepted as f32 / self.draft_steps as f32))
    }

    pub fn log_suffix(&self) -> String {
        if self.proposed == 0 && self.forced_tokens == 0 {
            return String::new();
        }
        let pct = self.accept_rate().map_or(0.0, |r| 100.0 * r);
        match self.mean_accept_len() {
            Some(avg) => format!(
                ", mtp={}/{} ({pct:.1}%, steps={}, forced={}) avg_len={avg:.2}",
                self.accepted, self.proposed, self.draft_steps, self.forced_tokens
            ),
            None => format!(
                ", mtp={}/{} ({pct:.1}%, steps={}, forced={})",
                self.accepted, self.proposed, self.draft_steps, self.forced_tokens
            ),
        }
    }
}

/// Default rolling acceptance-rate threshold below which single-slot MTP backs off to periodic
/// one-token re-probing (`--mtp-min-accept`).
pub const DEFAULT_MTP_MIN_ACCEPT: f32 = 0.12;

/// Tokens decoded without drafting before a backed-off request probes MTP again with one token.
pub const MTP_REPROBE_INTERVAL: usize = 32;

/// Adaptive single-slot MTP draft depth based on rolling EMA acceptance rate, using
/// [`DEFAULT_MTP_MIN_ACCEPT`] (`0.12`) as the backoff threshold.
#[inline]
pub fn adaptive_single_mtp_k(
    draft_steps: usize,
    accept_rate: Option<f32>,
    undrafted_tokens: usize,
    configured_k: usize,
) -> usize {
    adaptive_single_mtp_k_with_min_accept(
        draft_steps,
        accept_rate,
        undrafted_tokens,
        configured_k,
        DEFAULT_MTP_MIN_ACCEPT,
    )
}

/// Adaptive single-slot MTP draft depth based on rolling EMA acceptance rate and an explicit
/// `min_accept` backoff threshold (`--mtp-min-accept`).
///
/// Runs a 16-step warmup at full `configured_k`, then backs off when `accept_rate < min_accept`
/// (re-probing with 1 token every [`MTP_REPROBE_INTERVAL`] undrafted tokens so predictable text
/// recovers MTP speed), otherwise applies the `>= 0.45 => configured_k`, `>= 0.25 => min(configured_k, 2)`,
/// else `1` depth ladder.
#[inline]
pub fn adaptive_single_mtp_k_with_min_accept(
    draft_steps: usize,
    accept_rate: Option<f32>,
    undrafted_tokens: usize,
    configured_k: usize,
    min_accept: f32,
) -> usize {
    if configured_k == 0 {
        return 0;
    }
    if draft_steps < 16 {
        return configured_k;
    }
    match accept_rate {
        Some(r) if r.is_nan() || min_accept.is_nan() || r < min_accept => {
            usize::from(undrafted_tokens >= MTP_REPROBE_INTERVAL)
        }
        Some(r) if r >= 0.45 => configured_k,
        Some(r) if r >= 0.25 => configured_k.min(2),
        Some(_) => 1,
        None => configured_k,
    }
}

#[cfg(test)]
mod tests;
