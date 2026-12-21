//! Deterministic contrastive rollout miner producing rollout-indexed spans and bounded
//! per-rollout query positions safe for 256K-context models.

use super::loop_detect::LoopReport;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::collections::BTreeSet;

/// Pinned refusal error message when either contrast class is empty.
pub const EMPTY_CONTRAST_CLASS_ERR: &str =
    "contrastive mining requires at least one loop-onset and one clean span";

/// One generated rollout with its loop-detection report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rollout {
    pub tokens: Vec<u32>,
    pub text: String,
    pub report: LoopReport,
}

/// Half-open token span `[start, end)` in generation-token coordinates of `rollouts[rollout_idx]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TokenSpan {
    pub rollout_idx: usize,
    pub start: usize,
    pub end: usize,
}

/// Sorted, deduplicated query positions for a single rollout (`all < rollouts[rollout_idx].tokens.len()`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutQueries {
    pub rollout_idx: usize,
    pub query_positions: Vec<usize>,
}

/// Contrastive loop-onset vs. clean spans and bounded per-rollout query positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContrastiveSpans {
    pub loop_onset_spans: Vec<TokenSpan>,
    pub clean_spans: Vec<TokenSpan>,
    pub queries: Vec<RolloutQueries>,
}

/// Configuration for [`mine_contrastive_spans`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MineConfig {
    /// Minimum token length for a clean span (default `4`).
    pub min_span_tokens: usize,
    /// Maximum number of clean spans retained (default `64`).
    pub max_clean_spans: usize,
    /// Maximum query positions sampled from any single span (default `8`).
    pub max_queries_per_span: usize,
    /// Maximum total query positions summed across all rollouts (default `64`).
    pub max_query_positions: usize,
    /// When `true`, also harvest clean prefixes `[0, onset)` from looping rollouts whose length is
    /// `>= max(min_span_tokens, cycle_len)` (default `false`, so only-loop batches are refused).
    pub include_clean_prefixes: bool,
}

impl Default for MineConfig {
    fn default() -> Self {
        Self {
            min_span_tokens: 4,
            max_clean_spans: 64,
            max_queries_per_span: 8,
            max_query_positions: 64,
            include_clean_prefixes: false,
        }
    }
}

/// Sample up to `max_queries` positions from `[start, end)` in ascending order, always including
/// `start` (span anchor) and evenly spaced interior positions without floating-point arithmetic.
fn sample_span_positions(start: usize, end: usize, max_queries: usize) -> Vec<usize> {
    let len = end.saturating_sub(start);
    if len == 0 || max_queries == 0 {
        return Vec::new();
    }
    if len <= max_queries {
        return (start..end).collect();
    }
    if max_queries == 1 {
        return vec![start];
    }
    let mut out = Vec::with_capacity(max_queries);
    let span_max = (len - 1) as u128;
    let denom = (max_queries - 1) as u128;
    for j in 0..max_queries {
        let offset = ((j as u128) * span_max / denom) as usize;
        out.push(start + offset);
    }
    out
}

/// Mine contrastive `(loop_onset_spans, clean_spans)` and bounded per-rollout `queries` from a
/// batch of [`Rollout`]s.
///
/// Guarantees:
/// - Every emitted `TokenSpan` satisfies `0 <= start < end <= rollouts[rollout_idx].tokens.len()`.
/// - At most `cfg.max_queries_per_span` positions are drawn from any individual span.
/// - The sum of `rq.query_positions.len()` across `queries` is `<= cfg.max_query_positions`.
/// - Every `RolloutQueries::query_positions` is sorted ascending, deduplicated, non-empty, and
///   strictly `< rollouts[rollout_idx].tokens.len()`.
/// - Deterministic with zero RNG: identical inputs always produce identical outputs.
/// - Refuses empty inputs or an empty contrast class with `Error::InvalidArgument` carrying
///   [`EMPTY_CONTRAST_CLASS_ERR`].
pub fn mine_contrastive_spans(rollouts: &[Rollout], cfg: &MineConfig) -> Result<ContrastiveSpans> {
    if cfg.min_span_tokens == 0 {
        return Err(Error::InvalidArgument(
            "mine_contrastive_spans: min_span_tokens must be >= 1".into(),
        ));
    }
    if cfg.max_clean_spans == 0 {
        return Err(Error::InvalidArgument(
            "mine_contrastive_spans: max_clean_spans must be >= 1".into(),
        ));
    }
    if cfg.max_queries_per_span == 0 {
        return Err(Error::InvalidArgument(
            "mine_contrastive_spans: max_queries_per_span must be >= 1".into(),
        ));
    }
    if cfg.max_query_positions == 0 {
        return Err(Error::InvalidArgument(
            "mine_contrastive_spans: max_query_positions must be >= 1".into(),
        ));
    }
    if rollouts.is_empty() {
        return Err(Error::InvalidArgument(EMPTY_CONTRAST_CLASS_ERR.into()));
    }

    let mut loop_onset_spans: Vec<TokenSpan> = Vec::new();
    let mut seen_loop: BTreeSet<TokenSpan> = BTreeSet::new();
    let mut clean_spans: Vec<TokenSpan> = Vec::new();
    let mut seen_clean: BTreeSet<TokenSpan> = BTreeSet::new();

    for (rollout_idx, rollout) in rollouts.iter().enumerate() {
        let n_tokens = rollout.tokens.len();
        if rollout.report.repetition_loop {
            if let (Some(onset), Some(cycle_len)) =
                (rollout.report.onset, rollout.report.cycle_len)
                && cycle_len > 0
                && onset < n_tokens
            {
                let end = onset.saturating_add(cycle_len).min(n_tokens);
                if onset < end {
                    let span = TokenSpan { rollout_idx, start: onset, end };
                    if seen_loop.insert(span) {
                        loop_onset_spans.push(span);
                    }
                }
                if cfg.include_clean_prefixes && clean_spans.len() < cfg.max_clean_spans {
                    let min_prefix = cfg.min_span_tokens.max(cycle_len);
                    let prefix_end = onset.min(n_tokens);
                    if prefix_end >= min_prefix {
                        let span = TokenSpan { rollout_idx, start: 0, end: prefix_end };
                        if seen_clean.insert(span) {
                            clean_spans.push(span);
                        }
                    }
                }
            }
        } else if !rollout.report.hit_token_limit
            && n_tokens >= cfg.min_span_tokens
            && clean_spans.len() < cfg.max_clean_spans
        {
            let span = TokenSpan { rollout_idx, start: 0, end: n_tokens };
            if seen_clean.insert(span) {
                clean_spans.push(span);
            }
        }
    }

    if loop_onset_spans.is_empty() || clean_spans.is_empty() {
        return Err(Error::InvalidArgument(EMPTY_CONTRAST_CLASS_ERR.into()));
    }

    // Collect per-span candidate positions (each <= max_queries_per_span), prioritizing loop-onset
    // anchors and clean anchors in round-robin order so the global max_query_positions budget never
    // starves either contrast class or later rollouts.
    let mut span_candidates: Vec<(usize, Vec<usize>)> =
        Vec::with_capacity(loop_onset_spans.len() + clean_spans.len());
    for span in loop_onset_spans.iter().chain(clean_spans.iter()) {
        let positions = sample_span_positions(span.start, span.end, cfg.max_queries_per_span);
        span_candidates.push((span.rollout_idx, positions));
    }

    let mut per_rollout: Vec<Vec<usize>> = vec![Vec::new(); rollouts.len()];
    let mut selected: BTreeSet<(usize, usize)> = BTreeSet::new();

    'budget: for round in 0..cfg.max_queries_per_span {
        for (rollout_idx, positions) in &span_candidates {
            if let Some(&pos) = positions.get(round)
                && pos < rollouts[*rollout_idx].tokens.len()
                && selected.insert((*rollout_idx, pos))
            {
                per_rollout[*rollout_idx].push(pos);
                if selected.len() >= cfg.max_query_positions {
                    break 'budget;
                }
            }
        }
    }

    let mut queries = Vec::new();
    for (rollout_idx, mut query_positions) in per_rollout.into_iter().enumerate() {
        if !query_positions.is_empty() {
            query_positions.sort_unstable();
            query_positions.dedup();
            queries.push(RolloutQueries { rollout_idx, query_positions });
        }
    }

    Ok(ContrastiveSpans { loop_onset_spans, clean_spans, queries })
}

/// Extract the token slice referenced by `span` after bounds validation.
pub fn span_tokens(rollouts: &[Rollout], span: TokenSpan) -> Result<&[u32]> {
    let rollout = rollouts.get(span.rollout_idx).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "span_tokens: rollout_idx {} out of bounds (len {})",
            span.rollout_idx,
            rollouts.len()
        ))
    })?;
    if span.start >= span.end || span.end > rollout.tokens.len() {
        return Err(Error::InvalidArgument(format!(
            "span_tokens: invalid span [{}..{}) for rollout {} of len {}",
            span.start,
            span.end,
            span.rollout_idx,
            rollout.tokens.len()
        )));
    }
    Ok(&rollout.tokens[span.start..span.end])
}

/// Decode a `TokenSpan` from `rollout` via `tokenizer.decode` for text audit records.
pub fn span_text(rollout: &Rollout, span: TokenSpan, tokenizer: &Tokenizer) -> Result<String> {
    if span.start >= span.end || span.end > rollout.tokens.len() {
        return Err(Error::InvalidArgument(format!(
            "span_text: invalid span [{}..{}) for rollout of len {}",
            span.start,
            span.end,
            rollout.tokens.len()
        )));
    }
    tokenizer.decode(&rollout.tokens[span.start..span.end], false)
}
