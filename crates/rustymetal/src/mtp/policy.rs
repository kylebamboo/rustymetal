//! Draft policy (greedy vs coupled stochastic), per-request MTP telemetry and the adaptive
//! single-slot draft depth with periodic re-probing.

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
}

impl MtpRequestStats {
    pub fn record_step(&mut self, proposed: usize, accepted: usize) {
        self.draft_steps += 1;
        self.undrafted_tokens = 0;
        self.proposed += proposed;
        self.accepted += accepted;
        if proposed > 0 {
            let step_rate = accepted as f32 / proposed as f32;
            self.rolling_accept_ema = Some(match self.rolling_accept_ema {
                Some(prev) => 0.10 * step_rate + 0.90 * prev,
                None => step_rate,
            });
        }
    }

    /// Note one token decoded without an MTP draft (adaptive depth `0`, or another drafter).
    pub fn note_undrafted_token(&mut self) {
        self.undrafted_tokens = self.undrafted_tokens.saturating_add(1);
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
mod tests {
    use super::*;

    #[test]
    fn adaptive_single_mtp_k_warmup_and_backoff() {
        assert_eq!(adaptive_single_mtp_k(0, None, 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(15, Some(0.05), 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.60), 0, 3), 3);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.30), 0, 3), 2);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.15), 0, 3), 1);
        assert_eq!(adaptive_single_mtp_k(16, Some(0.05), 0, 3), 0);
        assert_eq!(adaptive_single_mtp_k(20, Some(0.90), 0, 0), 0);
    }

    /// A backed-off request probes again and recovers once its drafts are accepted.
    #[test]
    fn adaptive_single_mtp_k_reprobes_after_backoff() {
        let mut st = MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(3, 0);
        }
        assert_eq!(st.adaptive_k(3), 0, "backed off after a rejecting warmup");
        let mut probes = 0;
        for _ in 0..(8 * MTP_REPROBE_INTERVAL) {
            match st.adaptive_k(3) {
                0 => st.note_undrafted_token(),
                k => {
                    probes += 1;
                    st.record_step(k, k);
                }
            }
        }
        assert!(probes > 0, "must probe again after {MTP_REPROBE_INTERVAL} undrafted tokens");
        assert!(st.adaptive_k(3) >= 1, "accepted probes must bring drafting back: {st:?}");
    }

    #[test]
    fn mtp_request_stats_mean_accept_len_and_suffix() {
        let mut st = MtpRequestStats::default();
        assert_eq!(st.mean_accept_len(), None);
        assert!(st.log_suffix().is_empty());
        for _ in 0..4 {
            st.record_step(3, 2);
        }
        st.forced_tokens = 5;
        assert!((st.mean_accept_len().unwrap() - 3.0).abs() < 1e-6);
        let s = st.log_suffix();
        assert!(s.contains("mtp=8/12 (66.7%, steps=4, forced=5)"));
        assert!(s.contains("avg_len=3.00"));
    }

    #[test]
    fn adaptive_single_mtp_k_with_min_accept_thresholds_and_reprobe() {
        // Warmup (< 16 steps) always keeps configured_k regardless of min_accept.
        for min_accept in [0.0f32, DEFAULT_MTP_MIN_ACCEPT, 0.50, 1.0] {
            assert_eq!(adaptive_single_mtp_k_with_min_accept(0, None, 0, 3, min_accept), 3);
            assert_eq!(adaptive_single_mtp_k_with_min_accept(15, Some(0.0), 0, 3, min_accept), 3);
            assert_eq!(adaptive_single_mtp_k_with_min_accept(20, Some(1.0), 0, 0, min_accept), 0);
        }

        // min_accept = 0.0: never pauses for any finite non-negative rate; keeps existing ladder.
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.0), 0, 3, 0.0), 1);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.24), 0, 3, 0.0), 1);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.25), 0, 3, 0.0), 2);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.45), 0, 3, 0.0), 3);

        // NaN rate or NaN threshold fails closed to periodic reprobe.
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(f32::NAN), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 0);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(f32::NAN), MTP_REPROBE_INTERVAL, 3, DEFAULT_MTP_MIN_ACCEPT), 1);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.80), 0, 3, f32::NAN), 0);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.80), MTP_REPROBE_INTERVAL, 3, f32::NAN), 1);

        // min_accept = 0.12 (DEFAULT_MTP_MIN_ACCEPT): exact equivalence with adaptive_single_mtp_k.
        for r in [None, Some(0.0), Some(0.119), Some(0.12), Some(0.249), Some(0.25), Some(0.449), Some(0.45), Some(1.0), Some(f32::NAN)] {
            for undrafted in [0, MTP_REPROBE_INTERVAL - 1, MTP_REPROBE_INTERVAL] {
                assert_eq!(
                    adaptive_single_mtp_k(16, r, undrafted, 3),
                    adaptive_single_mtp_k_with_min_accept(16, r, undrafted, 3, DEFAULT_MTP_MIN_ACCEPT)
                );
            }
        }
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.119), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 0);
        assert_eq!(
            adaptive_single_mtp_k_with_min_accept(16, Some(0.119), MTP_REPROBE_INTERVAL - 1, 3, DEFAULT_MTP_MIN_ACCEPT),
            0
        );
        assert_eq!(
            adaptive_single_mtp_k_with_min_accept(16, Some(0.119), MTP_REPROBE_INTERVAL, 3, DEFAULT_MTP_MIN_ACCEPT),
            1
        );
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.12), 0, 3, DEFAULT_MTP_MIN_ACCEPT), 1);

        // min_accept = 0.50: pauses below 0.50 (even above 0.45), full k at >= 0.50, reprobe preserved.
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.49), 0, 3, 0.50), 0);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.49), MTP_REPROBE_INTERVAL, 3, 0.50), 1);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.50), 0, 3, 0.50), 3);

        // min_accept = 1.0: pauses below 1.0, full k at 1.0, periodic reprobe preserved.
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.99), 0, 3, 1.0), 0);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(0.99), MTP_REPROBE_INTERVAL, 3, 1.0), 1);
        assert_eq!(adaptive_single_mtp_k_with_min_accept(16, Some(1.0), 0, 3, 1.0), 3);

        // MtpRequestStats::adaptive_k_with_min_accept backs off at 0.50 and recovers via reprobing.
        let mut st = MtpRequestStats::default();
        for _ in 0..20 {
            st.record_step(3, 1); // 0.333 < 0.50
        }
        assert_eq!(st.adaptive_k_with_min_accept(3, 0.50), 0);
        let mut probes = 0usize;
        for _ in 0..(12 * MTP_REPROBE_INTERVAL) {
            match st.adaptive_k_with_min_accept(3, 0.50) {
                0 => st.note_undrafted_token(),
                k => {
                    probes += 1;
                    st.record_step(k, k);
                }
            }
        }
        assert!(probes > 0, "periodic reprobe must fire at min_accept = 0.50");
        assert_eq!(st.adaptive_k_with_min_accept(3, 0.50), 3, "accepted probes must recover drafting");
    }
}
