//! Host-side zero-overhead `LoopGuard` state machine, thought-channel cycle detector,
//! `<think>` effort elasticity ceilings, protocol close-token resolution, and canonical
//! tool-call JSON AST deduplication (`docs/deferred-specs/lazy-vision-and-loop-guard.md` §B.2
//! and Addendum §2).
//!
//! Pure, zero-external-dependency, zero-`unsafe` core module. When disabled (`Option::None` on
//! the engine job), this module performs zero allocations and zero mutations.

mod capture;
mod cycle;
mod history;
mod request;
pub use capture::MAX_CAPTURE_FORCED_CLOSE_LEN;
pub(super) use capture::graph_capture_decode_active;
#[cfg(test)]
pub(in crate::serve) use capture::{ForceGraphCaptureDecodeGuard, graph_capture_decode_ready};
pub use request::GuardRequest;
pub(super) use request::Wire;

pub(super) const TRIGGER_TAGS: [&str; 5] = [
    "none", "thought_cycle", "effort_budget", "max_tokens_reserve", "dup_tool_call",
];

/// Latest outcome shared with the HTTP writer, which may send its headers early.
#[derive(Clone, Debug, Default)]
pub(super) struct GuardStatus(Arc<AtomicUsize>);

impl GuardStatus {
    pub(super) fn header(status: Option<&Self>) -> Option<&'static str> {
        status.map(|status| TRIGGER_TAGS[status.0.load(Ordering::Acquire)])
    }
}

mod tool_dedup;

pub use cycle::{
    CYCLE_RING_CAP, CycleDetector, MAX_CYCLE_PERIOD, MIN_STD_CYCLE_PERIOD,
    SHORT_CYCLE_MIN_REPEATS, SHORT_CYCLE_MIN_SPAN, ThoughtCycleObserver,
};
pub use tool_dedup::{
    CrossTurnCallKey, DEFAULT_MAX_CROSS_TURN_DUPS, DEFAULT_MAX_HISTORY_DUPS,
    DEFAULT_MAX_SAME_TURN_DUPS, HISTORY_HASH_CAP, HistoricalToolCall, TOOL_AST_DOMAIN_PREFIX,
    TOOL_OUTPUT_DOMAIN_PREFIX, ToolCallDedupTracker, canonical_tool_call_hash, tool_output_hash,
};

use super::chat::ThoughtProtocol;
use super::stream::{BRACKET_CLOSE, BRACKET_OPEN, default_stop_token_ids};
use super::tools::ParsedToolCall;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

/// Response header carrying the `LoopGuard` outcome (`none` or trigger tag).
pub const LOOP_GUARD_HEADER: &str = "X-RustyMetal-LoopGuard";
/// Default fraction of `max_new` at which an active thought channel is forcibly closed.
pub const DEFAULT_CLOSE_RATIO: f64 = 0.85;
/// Lower bound for `--loop-guard-close-ratio`.
pub const MIN_CLOSE_RATIO: f64 = 0.50;
/// Upper bound for `--loop-guard-close-ratio`.
pub const MAX_CLOSE_RATIO: f64 = 0.95;
/// Minimum `max_new` required before forced-close injection is enabled (`max_tokens: 1..31` untouched).
pub const MIN_MAX_NEW_FOR_CLOSE: usize = 32;
/// Minimum `max_new` at which the §B.2.4 effort thought floors (`64` / `128`) apply.
pub const EFFORT_FLOOR_MIN_MAX_NEW: usize = 128;
/// Accepted effort string tokens (case-insensitive ASCII).
pub const VALID_EFFORT_STRINGS: &str = "none|off|minimal|low|medium|high|max";

/// Requested host-side reasoning effort level for `<think>` elasticity (§B.2.4).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EffortLevel {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Max,
}

impl EffortLevel {
    /// Parse an effort level string (case-insensitive ASCII):
    /// `none|off|minimal|low|medium|high|max`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            _ => Err(Error::InvalidArgument(format!(
                "unknown effort level {s:?} (expected one of: {VALID_EFFORT_STRINGS})"
            ))),
        }
    }

    /// Canonical lowercase representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    /// Whether this effort level disables thinking (`none` / `off`).
    pub fn is_disabled(self) -> bool {
        matches!(self, Self::None)
    }
}

impl FromStr for EffortLevel {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Configuration for host-side `LoopGuard` and `<think>` effort elasticity (§B.2).
#[derive(Clone, Debug, PartialEq)]
pub struct LoopGuardConfig {
    /// Fraction of `max_new` at which an active thought channel is forcibly closed (`[0.50, 0.95]`).
    pub close_ratio: f64,
    /// Enable host-side effort ceiling scaling (`low`/`medium`/`high`/`max`).
    pub effort_elasticity: bool,
    /// Optional server-wide default effort level when a request omits effort controls.
    pub default_effort: Option<EffortLevel>,
    /// Maximum identical canonical calls allowed within one turn before the next identical call trips.
    pub max_same_turn_dups: usize,
    /// Maximum consecutive cross-turn repeats with unchanged prior tool output before tripping.
    pub max_cross_turn_dups: usize,
    /// Maximum historical occurrences with unchanged prior tool output before tripping.
    pub max_history_dups: usize,
    /// Emit `"loop_guard"` finish reason instead of `"stop"`/`"end_turn"` on duplicate-tool halt.
    pub extended_finish_reason: bool,
}

impl Default for LoopGuardConfig {
    fn default() -> Self {
        Self {
            close_ratio: DEFAULT_CLOSE_RATIO,
            effort_elasticity: false,
            default_effort: None,
            max_same_turn_dups: DEFAULT_MAX_SAME_TURN_DUPS,
            max_cross_turn_dups: DEFAULT_MAX_CROSS_TURN_DUPS,
            max_history_dups: DEFAULT_MAX_HISTORY_DUPS,
            extended_finish_reason: false,
        }
    }
}

impl LoopGuardConfig {
    /// Validate configuration invariants before server startup or job admission.
    pub fn validate(&self) -> Result<()> {
        if !self.close_ratio.is_finite() || !(MIN_CLOSE_RATIO..=MAX_CLOSE_RATIO).contains(&self.close_ratio) {
            return Err(Error::InvalidArgument(RATIO_REFUSAL.into()));
        }
        if self.max_same_turn_dups == 0 {
            return Err(Error::InvalidArgument("loop guard max_same_turn_dups must be >= 1".into()));
        }
        if self.max_cross_turn_dups == 0 {
            return Err(Error::InvalidArgument("loop guard max_cross_turn_dups must be >= 1".into()));
        }
        if self.max_history_dups == 0 {
            return Err(Error::InvalidArgument("loop guard max_history_dups must be >= 1".into()));
        }
        Ok(())
    }
}

/// Shared serve and daemon startup arguments.
#[derive(Default)]
pub struct LoopGuardFlags {
    pub enabled: bool,
    pub close_ratio: Option<String>,
    pub elasticity: bool,
    pub effort_default: Option<String>,
}

pub const EMBEDDINGS_REFUSAL: &str = "--loop-guard cannot be combined with --embeddings";
pub const ENCODER_REFUSAL: &str = "--loop-guard does not apply to a bidirectional encoder model";

/// Inspect only the model header. Guarded startup can refuse encoders before loading weights.
pub fn check_encoder_path(path: &std::path::Path) -> std::result::Result<(), &'static str> {
    if crate::encoder::is_encoder_path(path) { Err(ENCODER_REFUSAL) } else { Ok(()) }
}
const RATIO_REFUSAL: &str = "--loop-guard-close-ratio must be finite and in [0.50, 0.95]";

impl LoopGuardFlags {
    pub fn resolve(self, embeddings: bool) -> std::result::Result<Option<LoopGuardConfig>, String> {
        if !self.enabled {
            if self.close_ratio.is_some() {
                return Err("--loop-guard-close-ratio requires --loop-guard".into());
            }
            if self.elasticity {
                return Err("--effort-elasticity requires --loop-guard".into());
            }
        }
        if self.effort_default.is_some() && !self.elasticity {
            return Err("--effort-default requires --effort-elasticity".into());
        }
        if !self.enabled {
            return Ok(None);
        }
        if embeddings {
            return Err(EMBEDDINGS_REFUSAL.into());
        }
        let mut config = LoopGuardConfig { effort_elasticity: self.elasticity, ..Default::default() };
        if let Some(ratio) = self.close_ratio {
            config.close_ratio = ratio.parse().map_err(|_| RATIO_REFUSAL.to_string())?;
            config.validate().map_err(argument_message)?;
        }
        if let Some(level) = self.effort_default {
            config.default_effort = Some(EffortLevel::parse(&level)
                .map_err(|err| format!("--effort-default: {}", argument_message(err)))?);
        }
        Ok(Some(config))
    }
}

pub(super) fn argument_message(err: Error) -> String {
    match err {
        Error::InvalidArgument(message) => message,
        other => other.to_string(),
    }
}

/// Validate Anthropic `thinking.budget_tokens`: `budget_tokens == Some(0)` is refused when
/// `thinking.type == "enabled"`.
pub fn validate_budget_tokens(thinking_enabled: bool, budget_tokens: Option<usize>) -> Result<()> {
    if thinking_enabled && budget_tokens == Some(0) {
        return Err(Error::InvalidArgument(
            "thinking.budget_tokens must be >= 1 when thinking.type is \"enabled\"".into(),
        ));
    }
    Ok(())
}

/// Compute the effective thought-token ceiling for a request per §B.2.4:
///
/// - Returns `None` for tiny `max_new < 32` so short requests (`max_tokens: 1..31`) are untouched.
/// - Clamps every ceiling to `floor(max_new * close_ratio)` (with non-finite `close_ratio` falling
///   back to [`DEFAULT_CLOSE_RATIO`] and out-of-range ratios clamped to `[0.50, 0.95]`).
/// - Precedence: explicit `budget_tokens` > `effort` table > reserve cap (`close_ratio * max_new`).
pub fn thought_ceiling(
    max_new: usize,
    effort: Option<EffortLevel>,
    budget_tokens: Option<usize>,
    close_ratio: f64,
) -> Option<usize> {
    if max_new < MIN_MAX_NEW_FOR_CLOSE {
        return None;
    }
    let ratio = if close_ratio.is_finite() {
        close_ratio.clamp(MIN_CLOSE_RATIO, MAX_CLOSE_RATIO)
    } else {
        DEFAULT_CLOSE_RATIO
    };
    let max_new_f = max_new as f64;
    let reserve_cap = (max_new_f * ratio).floor() as usize;
    if let Some(budget) = budget_tokens {
        return Some(budget.min(reserve_cap));
    }
    let (fraction, floor_tokens) = match effort {
        Some(EffortLevel::None) => return Some(0),
        Some(EffortLevel::Minimal | EffortLevel::Low) => (0.20, 64usize),
        Some(EffortLevel::Medium) => (0.50, 128usize),
        Some(EffortLevel::High) => (0.75, 128usize),
        Some(EffortLevel::Max) | None => (ratio, 128usize),
    };
    let raw = (max_new_f * fraction).floor() as usize;
    let effort_ceiling = if max_new >= EFFORT_FLOOR_MIN_MAX_NEW {
        raw.max(floor_tokens)
    } else {
        raw
    };
    Some(effort_ceiling.min(reserve_cap))
}

/// Reason why `LoopGuard` intervened on a generation turn (§B.2.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopGuardTrigger {
    ThoughtCycle { period: usize, repeats: usize },
    EffortBudget { thought_tokens: usize, ceiling: usize },
    MaxTokensReserve { completion_tokens: usize, max_new: usize },
    DuplicateToolCall { name: String, cross_turn: bool },
}

impl LoopGuardTrigger {
    /// Pinned header/metric tag for `X-RustyMetal-LoopGuard` and Prometheus labels.
    pub fn header_tag(&self) -> &'static str {
        TRIGGER_TAGS[self.index()]
    }

    pub(super) fn index(&self) -> usize {
        match self {
            Self::ThoughtCycle { .. } => 1,
            Self::EffortBudget { .. } => 2,
            Self::MaxTokensReserve { .. } => 3,
            Self::DuplicateToolCall { .. } => 4,
        }
    }
}

/// Return the pinned `X-RustyMetal-LoopGuard` header value (`"none"` when untriggered).
pub fn header_tag_for(trigger: Option<&LoopGuardTrigger>) -> &'static str {
    trigger.map_or("none", LoopGuardTrigger::header_tag)
}

/// Current execution phase of [`LoopGuardState`] (§B.2.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardPhase {
    Monitoring,
    /// Protocol-specific close tokens queued for forced-run injection on the next step.
    InjectingClose { queue: VecDeque<u32>, reason: LoopGuardTrigger },
    /// Reasoning closed by `LoopGuard`; open-thought token IDs are suppressed for the rest of the turn.
    AnswerOnly { reason: LoopGuardTrigger, ban_open_ids: Vec<u32> },
    /// Turn halted cleanly (e.g., duplicate tool call when no answer recovery is possible).
    Halted { reason: LoopGuardTrigger },
}

/// Protocol-specific close sequence, open-thought suppression IDs, and fallback turn-stop token
/// resolved once at job admission (§B.2.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolCloseTokens {
    /// Forced token sequence to close an active thought channel and enter the answer channel.
    pub close_seq: Vec<u32>,
    /// Open-thought token IDs suppressed (`-inf`) in [`GuardPhase::AnswerOnly`].
    pub ban_open_ids: Vec<u32>,
    /// Fallback hard turn-stop token when remaining budget cannot fit `close_seq`.
    pub hard_stop_id: Option<u32>,
}

fn encode_piece(tok: &Tokenizer, text: &str) -> Vec<u32> {
    if let Some(id) = tok.token_to_id(text) {
        vec![id]
    } else {
        tok.encode(text, false).unwrap_or_default()
    }
}

/// Resolve the forced close sequence, open-thought ban list, and hard turn-stop fallback for all
/// 6 [`ThoughtProtocol`] variants (§B.2.4).
pub fn resolve_protocol_tokens(
    protocol: ThoughtProtocol,
    tok: &Tokenizer,
    stop_ids: &[u32],
) -> ProtocolCloseTokens {
    let first_stop = || {
        stop_ids
            .first()
            .copied()
            .or_else(|| default_stop_token_ids(tok).into_iter().next())
    };
    match protocol {
        ThoughtProtocol::XmlThink { .. } => {
            let close_seq = if let Some(close_id) = tok.token_to_id("</think>") {
                let mut seq = vec![close_id];
                if let Ok(nl) = tok.encode("\n\n", false) {
                    seq.extend(nl);
                }
                seq
            } else {
                tok.encode("\n</think>\n\n", false).unwrap_or_default()
            };
            let ban_open_ids = tok.token_to_id("<think>").into_iter().collect();
            ProtocolCloseTokens {
                close_seq,
                ban_open_ids,
                hard_stop_id: tok.token_to_id("<|im_end|>").or_else(first_stop),
            }
        }
        ThoughtProtocol::BracketThink { .. } => {
            let close_seq = encode_piece(tok, BRACKET_CLOSE);
            let ban_open_ids = tok.token_to_id(BRACKET_OPEN).into_iter().collect();
            let hard_stop_id = tok
                .token_to_id("</s>")
                .filter(|&id| tok.is_special_token(id))
                .or_else(|| tok.token_to_id("<|im_end|>"))
                .or_else(first_stop);
            ProtocolCloseTokens { close_seq, ban_open_ids, hard_stop_id }
        }
        ThoughtProtocol::GemmaChannel { open_id, close_id } => ProtocolCloseTokens {
            close_seq: vec![close_id],
            ban_open_ids: vec![open_id],
            hard_stop_id: tok.token_to_id("<turn|>").or_else(first_stop),
        },
        ThoughtProtocol::MuseAtem { msg_id, eot_id, eom_id } => {
            let mut close_seq = vec![eom_id.unwrap_or(eot_id)];
            if let Some(start_id) = tok.token_to_id("<|start|>") {
                close_seq.push(start_id);
            }
            close_seq.extend(encode_piece(tok, "assistant to=user"));
            close_seq.push(msg_id);
            ProtocolCloseTokens {
                close_seq,
                ban_open_ids: Vec::new(),
                hard_stop_id: Some(eot_id),
            }
        }
        ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, .. } => {
            let mut close_seq = vec![end_id, start_id];
            close_seq.extend(encode_piece(tok, "assistant"));
            close_seq.push(channel_id);
            close_seq.extend(encode_piece(tok, "final"));
            close_seq.push(message_id);
            ProtocolCloseTokens {
                close_seq,
                ban_open_ids: Vec::new(),
                hard_stop_id: tok.token_to_id("<|return|>").or_else(first_stop),
            }
        }
        ThoughtProtocol::Inkling2 { thought_id, model_id, content_id, end_msg_id, end_sample_id } => {
            let mut close_seq = vec![end_msg_id, model_id];
            if let Some(cid) = content_id {
                close_seq.push(cid);
            }
            ProtocolCloseTokens {
                close_seq,
                ban_open_ids: vec![thought_id],
                hard_stop_id: Some(end_sample_id.unwrap_or(end_msg_id)),
            }
        }
    }
}

/// Per-request host-side `LoopGuard` state machine (§B.2).
#[derive(Clone, Debug)]
pub struct LoopGuardState {
    config: LoopGuardConfig,
    phase: GuardPhase,
    protocol_tokens: ProtocolCloseTokens,
    max_new: usize,
    thought_ceiling: Option<usize>,
    reserve_ceiling: Option<usize>,
    has_explicit_effort_ceiling: bool,
    thought_tokens: usize,
    completion_tokens: usize,
    cycle: CycleDetector,
    tools: ToolCallDedupTracker,
    last_trigger: Option<LoopGuardTrigger>,
    status: Option<GuardStatus>,
    hard_stop: bool,
    eager_close_latched: bool,
}

impl LoopGuardState {
    /// Construct a validated `LoopGuardState` at request admission.
    pub fn new(
        config: LoopGuardConfig,
        protocol: ThoughtProtocol,
        tok: &Tokenizer,
        stop_ids: &[u32],
        max_new: usize,
        effort: Option<EffortLevel>,
        budget_tokens: Option<usize>,
    ) -> Result<Self> {
        config.validate()?;
        let protocol_tokens = resolve_protocol_tokens(protocol, tok, stop_ids);
        let reserve_ceiling = thought_ceiling(max_new, None, None, config.close_ratio);
        let effective_effort = if config.effort_elasticity {
            effort.or(config.default_effort)
        } else {
            None
        };
        let has_explicit_effort_ceiling = budget_tokens.is_some()
            || matches!(
                effective_effort,
                Some(
                    EffortLevel::None
                        | EffortLevel::Minimal
                        | EffortLevel::Low
                        | EffortLevel::Medium
                        | EffortLevel::High
                )
            );
        let ceiling = if has_explicit_effort_ceiling {
            thought_ceiling(max_new, effective_effort, budget_tokens, config.close_ratio)
        } else {
            reserve_ceiling
        };
        let tools = ToolCallDedupTracker::new(
            config.max_same_turn_dups,
            config.max_cross_turn_dups,
            config.max_history_dups,
        );
        Ok(Self {
            config,
            phase: GuardPhase::Monitoring,
            protocol_tokens,
            max_new,
            thought_ceiling: ceiling,
            reserve_ceiling,
            has_explicit_effort_ceiling,
            thought_tokens: 0,
            completion_tokens: 0,
            cycle: CycleDetector::new(),
            tools,
            last_trigger: None,
            status: None,
            hard_stop: false,
            eager_close_latched: false,
        })
    }

    fn report(&mut self, reason: &LoopGuardTrigger) {
        if let Some(status) = &self.status {
            status.0.store(reason.index(), Ordering::Release);
        }
        self.last_trigger = Some(reason.clone());
    }

    /// Plan a run without consuming tokens. Batch fallback may use a different run length.
    pub(super) fn close_run(&mut self, remaining: usize, max_run: usize) -> Vec<u32> {
        let GuardPhase::InjectingClose { queue, .. } = &mut self.phase else {
            return Vec::new();
        };
        if queue.len() > remaining {
            self.hard_stop = true;
            let stop = self.protocol_tokens.hard_stop_id.or_else(|| queue.front().copied());
            queue.clear();
            queue.extend(stop);
        }
        queue.iter().take(max_run).copied().collect()
    }

    /// Advance the queue for one emitted forced token. A hard stop ends the turn without
    /// feeding a partial protocol sequence into the decoder.
    pub(super) fn accept_close(&mut self, sampled: u32) -> bool {
        let GuardPhase::InjectingClose { queue, reason } = &mut self.phase else { return false };
        debug_assert_eq!(queue.front().copied(), Some(sampled));
        queue.pop_front();
        if queue.is_empty() {
            self.eager_close_latched = false;
            self.phase = GuardPhase::AnswerOnly {
                reason: reason.clone(),
                ban_open_ids: self.protocol_tokens.ban_open_ids.clone(),
            };
        }
        self.hard_stop
    }

    /// Seed cross-turn tool-call history from prior assistant/tool turns.
    pub fn seed_tool_history(&mut self, turns: &[Vec<HistoricalToolCall>]) {
        self.tools.seed_history_turns(turns);
    }

    /// Current guard phase.
    pub fn phase(&self) -> &GuardPhase {
        &self.phase
    }

    /// Active configuration.
    pub fn config(&self) -> &LoopGuardConfig {
        &self.config
    }

    /// Resolved protocol close tokens, open-thought ban list, and hard stop fallback.
    pub fn protocol_tokens(&self) -> &ProtocolCloseTokens {
        &self.protocol_tokens
    }

    /// Computed effective thought-token ceiling (`None` when `max_new < 32`).
    pub fn thought_ceiling(&self) -> Option<usize> {
        self.thought_ceiling
    }

    /// Number of thought tokens observed so far.
    pub fn thought_tokens(&self) -> usize {
        self.thought_tokens
    }

    /// Number of completion tokens observed so far.
    pub fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }

    /// Last trigger that fired, if any.
    pub fn last_trigger(&self) -> Option<&LoopGuardTrigger> {
        self.last_trigger.as_ref()
    }

    /// Pinned `X-RustyMetal-LoopGuard` header tag (`"none"` when untriggered).
    pub fn header_tag(&self) -> &'static str {
        header_tag_for(self.last_trigger.as_ref())
    }

    /// Whether forced close tokens are queued (ineligible for GPU pre-sampling / speculation).
    pub fn has_pending_forced_close(&self) -> bool {
        matches!(self.phase, GuardPhase::InjectingClose { .. })
    }

    /// Whether generation was halted cleanly by `LoopGuard`.
    pub fn is_halted(&self) -> bool {
        matches!(self.phase, GuardPhase::Halted { .. })
    }

    /// Open-thought token IDs to suppress (`-inf`) in [`GuardPhase::AnswerOnly`]; empty otherwise.
    pub fn ban_open_ids(&self) -> &[u32] {
        match &self.phase {
            GuardPhase::AnswerOnly { ban_open_ids, .. } => ban_open_ids,
            _ => &[],
        }
    }

    /// Observe one emitted completion token.
    ///
    /// - Returns `None` without side effects when already past `Monitoring`, when outside the
    ///   thought channel, when `max_new < 32`, or when `grammar_engaged` is `true` (preserving PDA
    ///   validity per §B.2.5).
    /// - On trigger, transitions to [`GuardPhase::InjectingClose`] (or directly to
    ///   [`GuardPhase::AnswerOnly`] if the protocol has no close tokens).
    pub fn on_token(
        &mut self,
        token_id: u32,
        in_thought_channel: bool,
        grammar_engaged: bool,
    ) -> Option<&LoopGuardTrigger> {
        self.observe_token(token_id, in_thought_channel, in_thought_channel, grammar_engaged)
    }

    /// An opener starts the channel and counts toward the reserve, without consuming thought budget.
    pub(super) fn observe_token(
        &mut self, token_id: u32, was_thought: bool, in_thought_channel: bool, grammar_engaged: bool,
    ) -> Option<&LoopGuardTrigger> {
        self.completion_tokens += 1;
        if !matches!(self.phase, GuardPhase::Monitoring) || !in_thought_channel {
            return None;
        }
        if was_thought {
            self.thought_tokens += 1;
        }
        let cycle = self.cycle.observe_sample(token_id, was_thought, in_thought_channel, self.max_new);
        if self.max_new < MIN_MAX_NEW_FOR_CLOSE {
            return None;
        }

        let trigger = if let Some((period, repeats)) = cycle {
            Some(LoopGuardTrigger::ThoughtCycle { period, repeats })
        } else if self.has_explicit_effort_ceiling
            && let Some(ceiling) = self.thought_ceiling
            && self.thought_tokens >= ceiling
        {
            Some(LoopGuardTrigger::EffortBudget {
                thought_tokens: self.thought_tokens,
                ceiling,
            })
        } else if let Some(reserve) = self.reserve_ceiling
            && self.completion_tokens >= reserve
        {
            Some(LoopGuardTrigger::MaxTokensReserve {
                completion_tokens: self.completion_tokens,
                max_new: self.max_new,
            })
        } else {
            None
        };

        let reason = trigger?;
        // Safety rule (§B.2.5): never inject close tokens while a grammar PDA is already engaged.
        if grammar_engaged {
            return None;
        }

        self.report(&reason);
        if self.protocol_tokens.close_seq.is_empty() {
            self.phase = GuardPhase::AnswerOnly {
                reason,
                ban_open_ids: self.protocol_tokens.ban_open_ids.clone(),
            };
        } else {
            self.eager_close_latched =
                self.protocol_tokens.close_seq.len() > MAX_CAPTURE_FORCED_CLOSE_LEN;
            self.phase = GuardPhase::InjectingClose {
                queue: self.protocol_tokens.close_seq.iter().copied().collect(),
                reason,
            };
        }
        self.last_trigger.as_ref()
    }

    /// Pop up to `max_tokens` forced close tokens from [`GuardPhase::InjectingClose`].
    ///
    /// Supports both bulk forced-run draining (`max_tokens = rem_budget`) and single-token
    /// graph-safe draining (`max_tokens = 1`, Addendum §3). Transitions to
    /// [`GuardPhase::AnswerOnly`] as soon as the queue empties.
    pub fn drain_forced_close(&mut self, max_tokens: usize) -> Vec<u32> {
        if max_tokens == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let finished_reason = match &mut self.phase {
            GuardPhase::InjectingClose { queue, reason } => {
                for _ in 0..max_tokens {
                    let Some(tok) = queue.pop_front() else {
                        break;
                    };
                    out.push(tok);
                }
                if queue.is_empty() {
                    Some(reason.clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(reason) = finished_reason {
            self.eager_close_latched = false;
            self.phase = GuardPhase::AnswerOnly {
                reason,
                ban_open_ids: self.protocol_tokens.ban_open_ids.clone(),
            };
        }
        out
    }

    /// Inspect one newly completed [`ParsedToolCall`] before streaming its deltas (§B.2.3).
    ///
    /// On duplicate detection, transitions to [`GuardPhase::Halted`] and returns the trigger.
    pub fn on_completed_tool_call(&mut self, call: &ParsedToolCall) -> Option<LoopGuardTrigger> {
        let trigger = self.tools.record_call(&call.name, &call.arguments_json)?;
        self.report(&trigger);
        self.phase = GuardPhase::Halted { reason: trigger.clone() };
        Some(trigger)
    }
}

#[cfg(test)]
mod capture_tests;
#[cfg(test)]
pub(in crate::serve) mod tests;
