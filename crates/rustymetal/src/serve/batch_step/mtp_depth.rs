//! Batch-adaptive MTP draft depth for [`super::step_ready_decode_batch`] using the right-censored
//! per-depth EWMA controller (`MtpRequestStats::effective_depth_ewma`) with live concurrency and
//! context-length caps.

#[cfg(test)]
use crate::mtp::{DEFAULT_MTP_DEPTH_FLOOR, MtpRequestStats};
use crate::serve::radix::EngineSlot;

/// Legacy static batch-size cap retained for regression unit tests.
#[cfg(test)]
pub(crate) const fn effective_batch_mtp_k(batch_slots: usize, configured_k: usize) -> usize {
    if batch_slots <= 1 {
        if configured_k < 3 { configured_k } else { 3 }
    } else {
        0
    }
}

/// Legacy rolling-acceptance tier helper retained for regression unit tests.
#[cfg(test)]
#[inline]
fn slot_batch_mtp_k(
    has_grammar: bool,
    draft_steps: usize,
    accept_rate: Option<f32>,
    undrafted_tokens: usize,
    configured_k: usize,
) -> usize {
    if configured_k == 0 {
        return 0;
    }
    let reprobe = usize::from(undrafted_tokens >= crate::mtp::MTP_REPROBE_INTERVAL);
    if has_grammar {
        if draft_steps < 8 {
            return configured_k.min(3);
        }
        match accept_rate {
            Some(r) if r >= 0.65 => configured_k.min(3),
            Some(r) if r >= 0.35 => configured_k.min(2),
            _ => reprobe,
        }
    } else if draft_steps < 4 {
        configured_k.min(2)
    } else {
        match accept_rate {
            Some(r) if r >= 0.85 => configured_k.min(3),
            Some(r) if r >= 0.65 => configured_k.min(2),
            _ => reprobe,
        }
    }
}

/// Live active serving slots across the engine (clamped to `>= 1`).
#[inline]
pub(in crate::serve) fn live_active_slots(slots: &[EngineSlot]) -> usize {
    slots.iter().filter(|s| s.active.is_some()).count().max(1)
}

/// Per-slot EWMA draft depth for batched decode: honors the `16`-verify warmup, `8`-update
/// hysteresis, `32`-step dwell and `K + 1` / `0 -> 1` reprobes, NaN backoff, and ctx/concurrency
/// caps directly without legacy rolling-rate clamping.
#[cfg(test)]
pub(crate) fn slot_batch_mtp_k_ewma(
    stats: &mut MtpRequestStats,
    configured_k: usize,
    min_accept: f32,
    ctx_len: usize,
    active_slots: usize,
) -> usize {
    stats.effective_depth_ewma(
        configured_k,
        min_accept,
        DEFAULT_MTP_DEPTH_FLOOR,
        ctx_len,
        active_slots,
    )
}

#[cfg(test)]
mod tests;
