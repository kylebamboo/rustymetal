//! Deterministic contrastive rollout miner producing rollout-indexed spans and bounded
//! per-rollout query positions safe for 256K-context models.

use super::loop_detect::LoopReport;
use crate::json::{self, Json};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::collections::BTreeSet;
use std::path::Path;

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

    let queries = select_bounded_queries(
        &rollouts.iter().map(|r| r.tokens.len()).collect::<Vec<_>>(),
        &loop_onset_spans,
        &clean_spans,
        cfg,
    );

    Ok(ContrastiveSpans { loop_onset_spans, clean_spans, queries })
}

fn select_bounded_queries(
    rollout_lens: &[usize],
    neg_spans: &[TokenSpan],
    pos_spans: &[TokenSpan],
    cfg: &MineConfig,
) -> Vec<RolloutQueries> {
    let mut span_candidates: Vec<(usize, Vec<usize>)> =
        Vec::with_capacity(neg_spans.len() + pos_spans.len());
    for span in neg_spans.iter().chain(pos_spans.iter()) {
        let positions = sample_span_positions(span.start, span.end, cfg.max_queries_per_span);
        span_candidates.push((span.rollout_idx, positions));
    }

    let mut per_rollout: Vec<Vec<usize>> = vec![Vec::new(); rollout_lens.len()];
    let mut selected: BTreeSet<(usize, usize)> = BTreeSet::new();

    'budget: for round in 0..cfg.max_queries_per_span {
        for (rollout_idx, positions) in &span_candidates {
            if let Some(&pos) = positions.get(round)
                && pos < rollout_lens[*rollout_idx]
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
    queries
}

/// One pre-labeled contrastive token-ID span record (`rustymetal wsp edit --contrastive-spans`
/// and `--protect-spans`). Supports both legacy single-sequence (`prompt_tokens`) and paired
/// (`pos_tokens` + `neg_tokens`, stored with `neg_tokens` in `prompt_tokens`) schemas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabeledContrastiveSpan {
    /// Shared sequence in legacy mode, or `neg_tokens` in paired mode.
    pub prompt_tokens: Vec<u32>,
    pub neg_span: (usize, usize),
    pub pos_span: (usize, usize),
    /// Separate positive sequence in paired mode (`None` in legacy single-sequence mode).
    pub pos_tokens: Option<Vec<u32>>,
    /// Optional explicit KL anchor token index (`< min(neg_tokens.len(), pos_tokens.len())`).
    pub kl_anchor_pos: Option<usize>,
    /// Optional canonical domain bucket label for 5-bucket domain consistency filtering.
    pub domain_bucket: Option<String>,
}

impl LabeledContrastiveSpan {
    /// Negative-side token sequence (`prompt_tokens` in legacy mode, `neg_tokens` in paired mode).
    pub fn neg_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    /// Positive-side token sequence (`prompt_tokens` in legacy mode, `pos_tokens` in paired mode).
    pub fn pos_tokens(&self) -> &[u32] {
        self.pos_tokens.as_deref().unwrap_or(&self.prompt_tokens)
    }

    /// Returns `true` iff this record carries separate `pos_tokens` and `neg_tokens`.
    pub fn is_paired(&self) -> bool {
        self.pos_tokens.is_some()
    }

    /// Anchor position for KL/NLL evaluation (`kl_anchor_pos` if specified, else
    /// `min(pos_span.0, neg_span.0)`).
    pub fn kl_anchor(&self) -> usize {
        self.kl_anchor_pos
            .unwrap_or_else(|| self.pos_span.0.min(self.neg_span.0))
    }
}

fn parse_u32_token_array(val: Option<&Json>) -> Option<Vec<u32>> {
    let arr = val?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let tok = v.as_u64().and_then(|u| u32::try_from(u).ok())?;
        out.push(tok);
    }
    Some(out)
}

fn parse_bounded_span(doc: &Json, field: &str, seq_len: usize) -> Option<(usize, usize)> {
    let [s_val, e_val] = doc.get(field)?.as_array()? else {
        return None;
    };
    let s = usize::try_from(s_val.as_u64()?).ok()?;
    let e = usize::try_from(e_val.as_u64()?).ok()?;
    if s < e && e <= seq_len { Some((s, e)) } else { None }
}

/// Parse and validate a JSONL file of [`LabeledContrastiveSpan`] records, accepting either legacy
/// `{"prompt_tokens":[u32],"neg_span":[s,e],"pos_span":[s,e],"domain_bucket"?:str}` or paired
/// `{"pos_tokens":[u32],"pos_span":[s,e],"neg_tokens":[u32],"neg_span":[s,e],"kl_anchor_pos"?:usize,"domain_bucket"?:str}`.
pub fn parse_contrastive_spans_jsonl(
    text: &str,
    flag: &str,
    path: &Path,
) -> Result<Vec<LabeledContrastiveSpan>> {
    let p = path.display();
    let mut records = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let n = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(doc) = json::parse(trimmed) else {
            return Err(Error::InvalidArgument(format!("{flag} {p} line {n}: malformed JSON")));
        };
        if doc.as_object().is_none() {
            return Err(Error::InvalidArgument(format!("{flag} {p} line {n}: malformed JSON")));
        }

        let has_prompt = doc.get("prompt_tokens").is_some();
        let has_pos = doc.get("pos_tokens").is_some();
        let has_neg = doc.get("neg_tokens").is_some();
        if has_prompt && (has_pos || has_neg) {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: cannot mix prompt_tokens with pos_tokens/neg_tokens"
            )));
        }

        let (prompt_tokens, pos_tokens, neg_span, pos_span, min_len) = if has_pos || has_neg {
            let (Some(pt), Some(nt)) = (
                parse_u32_token_array(doc.get("pos_tokens")),
                parse_u32_token_array(doc.get("neg_tokens")),
            ) else {
                return Err(Error::InvalidArgument(format!(
                    "{flag} {p} line {n}: pos_tokens and neg_tokens must be non-empty arrays of u32"
                )));
            };
            let (Some(ns), Some(ps)) = (
                parse_bounded_span(&doc, "neg_span", nt.len()),
                parse_bounded_span(&doc, "pos_span", pt.len()),
            ) else {
                return Err(Error::InvalidArgument(format!(
                    "{flag} {p} line {n}: neg_span/pos_span must satisfy 0 <= start < end <= sequence len"
                )));
            };
            let ml = nt.len().min(pt.len());
            (nt, Some(pt), ns, ps, ml)
        } else {
            let Some(pt) = parse_u32_token_array(doc.get("prompt_tokens")) else {
                return Err(Error::InvalidArgument(format!(
                    "{flag} {p} line {n}: prompt_tokens must be a non-empty array of u32"
                )));
            };
            let pt_len = pt.len();
            let (Some(ns), Some(ps)) = (
                parse_bounded_span(&doc, "neg_span", pt_len),
                parse_bounded_span(&doc, "pos_span", pt_len),
            ) else {
                return Err(Error::InvalidArgument(format!(
                    "{flag} {p} line {n}: neg_span and pos_span must be [start, end] with 0 <= start < end <= prompt_tokens.len()"
                )));
            };
            (pt, None, ns, ps, pt_len)
        };

        let kl_anchor_pos = match doc.get("kl_anchor_pos") {
            None => None,
            Some(kv) => {
                let Some(k) = kv
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .filter(|&k| k < min_len)
                else {
                    return Err(Error::InvalidArgument(format!(
                        "{flag} {p} line {n}: kl_anchor_pos must be an integer < min(neg_tokens.len(), pos_tokens.len())"
                    )));
                };
                Some(k)
            }
        };

        let domain_bucket = match doc.get("domain_bucket") {
            None => None,
            Some(dv) => {
                let Some(s) = dv.as_str().filter(|s| !s.trim().is_empty()) else {
                    return Err(Error::InvalidArgument(format!(
                        "{flag} {p} line {n}: domain_bucket must be a non-empty string"
                    )));
                };
                Some(s.to_string())
            }
        };

        records.push(LabeledContrastiveSpan {
            prompt_tokens,
            neg_span,
            pos_span,
            pos_tokens,
            kl_anchor_pos,
            domain_bucket,
        });
    }
    if records.is_empty() {
        return Err(Error::InvalidArgument(format!("{flag} {p} contains no spans")));
    }
    Ok(records)
}

/// Convert pre-labeled [`LabeledContrastiveSpan`] records into bounded [`ContrastiveSpans`]
/// without requiring repetition loops, reusing the 256K-safe query-position sampler.
pub fn mine_labeled_contrastive_spans(
    records: &[LabeledContrastiveSpan],
    cfg: &MineConfig,
) -> Result<ContrastiveSpans> {
    if cfg.min_span_tokens == 0 {
        return Err(Error::InvalidArgument(
            "mine_labeled_contrastive_spans: min_span_tokens must be >= 1".into(),
        ));
    }
    if cfg.max_clean_spans == 0 {
        return Err(Error::InvalidArgument(
            "mine_labeled_contrastive_spans: max_clean_spans must be >= 1".into(),
        ));
    }
    if cfg.max_queries_per_span == 0 {
        return Err(Error::InvalidArgument(
            "mine_labeled_contrastive_spans: max_queries_per_span must be >= 1".into(),
        ));
    }
    if cfg.max_query_positions == 0 {
        return Err(Error::InvalidArgument(
            "mine_labeled_contrastive_spans: max_query_positions must be >= 1".into(),
        ));
    }
    if records.is_empty() {
        return Err(Error::InvalidArgument(EMPTY_CONTRAST_CLASS_ERR.into()));
    }

    let mut neg_spans = Vec::with_capacity(records.len());
    let mut seen_neg = BTreeSet::new();
    let mut pos_spans = Vec::with_capacity(records.len().min(cfg.max_clean_spans));
    let mut seen_pos = BTreeSet::new();
    let mut lens = Vec::with_capacity(records.len());

    for (rollout_idx, rec) in records.iter().enumerate() {
        let neg_len = rec.neg_tokens().len();
        let pos_len = rec.pos_tokens().len();
        if neg_len == 0
            || pos_len == 0
            || rec.neg_span.0 >= rec.neg_span.1
            || rec.neg_span.1 > neg_len
            || rec.pos_span.0 >= rec.pos_span.1
            || rec.pos_span.1 > pos_len
        {
            return Err(Error::InvalidArgument(format!(
                "mine_labeled_contrastive_spans: invalid span bounds on record {rollout_idx}"
            )));
        }
        lens.push(neg_len.max(pos_len));
        let ns = TokenSpan { rollout_idx, start: rec.neg_span.0, end: rec.neg_span.1 };
        if seen_neg.insert(ns) {
            neg_spans.push(ns);
        }
        if pos_spans.len() < cfg.max_clean_spans {
            let ps = TokenSpan { rollout_idx, start: rec.pos_span.0, end: rec.pos_span.1 };
            if seen_pos.insert(ps) {
                pos_spans.push(ps);
            }
        }
    }

    if neg_spans.is_empty() || pos_spans.is_empty() {
        return Err(Error::InvalidArgument(EMPTY_CONTRAST_CLASS_ERR.into()));
    }
    let queries = select_bounded_queries(&lens, &neg_spans, &pos_spans, cfg);
    Ok(ContrastiveSpans {
        loop_onset_spans: neg_spans,
        clean_spans: pos_spans,
        queries,
    })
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
