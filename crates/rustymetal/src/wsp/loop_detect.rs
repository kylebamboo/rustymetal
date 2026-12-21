//! Pure-Rust n-gram repetition and token-limit loop detector.

use crate::{Error, Result};

/// Configuration for [`detect_loop`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopConfig {
    /// Smallest cycle period (in tokens) to search for (`>= 1`, default `1`).
    pub min_period: usize,
    /// Largest cycle period (in tokens) to search for (`>= min_period`, default `64`).
    pub max_period: usize,
    /// Minimum consecutive occurrences of a cycle required to flag a loop (`>= 2`, default `3`).
    pub min_repeats: usize,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self { min_period: 1, max_period: 64, min_repeats: 3 }
    }
}

/// Detection outcome for a single generated token stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopReport {
    /// Whether a consecutive repeated n-gram meeting `cfg` was found.
    pub repetition_loop: bool,
    /// Token index where the earliest repeated n-gram starts (`Some` iff `repetition_loop`).
    pub onset: Option<usize>,
    /// Period (in tokens) of the repeated n-gram at `onset` (`Some` iff `repetition_loop`).
    pub cycle_len: Option<usize>,
    /// Total consecutive occurrences observed at `onset` (`>= cfg.min_repeats` when looping, `0` otherwise).
    pub repeat_count: usize,
    /// Whether `tokens.len() >= max_new_tokens`; tracked as a separate soft signal.
    pub hit_token_limit: bool,
}

/// Detect the earliest consecutive n-gram repetition loop in `tokens`.
///
/// Searches positions `onset` in ascending order and periods `p in cfg.min_period..=cfg.max_period`
/// in ascending order, returning the match with the smallest `onset` (tie-broken by smallest
/// `cycle_len`).
///
/// - Fixed-period `LoopConfig { min_period: 4, max_period: 4, min_repeats: 3 }` is strictly
///   bool-equivalent to `abliterate::verify::has_repetition_loop(tokens, 4, 3)`.
/// - Default multi-period `LoopConfig { min_period: 1, max_period: 64, min_repeats: 3 }` is a
///   strict superset of `has_repetition_loop(tokens, 4, 3)`.
/// - `hit_token_limit` is computed independently from `max_new_tokens` and never folded into
///   `repetition_loop`.
pub fn detect_loop(
    tokens: &[u32],
    max_new_tokens: Option<usize>,
    cfg: &LoopConfig,
) -> Result<LoopReport> {
    if cfg.min_period == 0 {
        return Err(Error::InvalidArgument(
            "detect_loop: min_period must be >= 1".into(),
        ));
    }
    if cfg.min_period > cfg.max_period {
        return Err(Error::InvalidArgument(format!(
            "detect_loop: min_period ({}) must be <= max_period ({})",
            cfg.min_period, cfg.max_period
        )));
    }
    if cfg.min_repeats < 2 {
        return Err(Error::InvalidArgument(format!(
            "detect_loop: min_repeats ({}) must be >= 2",
            cfg.min_repeats
        )));
    }

    let hit_token_limit = max_new_tokens.is_some_and(|limit| tokens.len() >= limit);
    let len = tokens.len();

    for onset in 0..len {
        let remaining = len - onset;
        let max_p = (remaining / cfg.min_repeats).min(cfg.max_period);
        if max_p < cfg.min_period {
            break;
        }
        for period in cfg.min_period..=max_p {
            let pat = &tokens[onset..onset + period];
            let mut count = 1usize;
            let mut next = onset + period;
            while len - next >= period && &tokens[next..next + period] == pat {
                count += 1;
                next += period;
            }
            if count >= cfg.min_repeats {
                return Ok(LoopReport {
                    repetition_loop: true,
                    onset: Some(onset),
                    cycle_len: Some(period),
                    repeat_count: count,
                    hit_token_limit,
                });
            }
        }
    }

    Ok(LoopReport {
        repetition_loop: false,
        onset: None,
        cycle_len: None,
        repeat_count: 0,
        hit_token_limit,
    })
}
