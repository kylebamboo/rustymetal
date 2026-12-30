//! Canonical tool-call JSON AST hashing and same-turn / cross-turn duplicate tool-call tracking
//! with Addendum §2 stateful polling safety.

use super::LoopGuardTrigger;
use crate::sha256::Sha256;
use std::collections::{HashMap, HashSet, VecDeque};

/// Default maximum identical tool calls allowed within a single assistant turn before tripping.
pub const DEFAULT_MAX_SAME_TURN_DUPS: usize = 1;
/// Default maximum consecutive cross-turn repeats with unchanged prior output before tripping.
pub const DEFAULT_MAX_CROSS_TURN_DUPS: usize = 1;
/// Default maximum historical occurrences with unchanged prior output before tripping.
pub const DEFAULT_MAX_HISTORY_DUPS: usize = 2;
/// Cap on cross-turn historical tool-call keys retained per request.
pub const HISTORY_HASH_CAP: usize = 256;
/// Domain-separation prefix for canonical tool-call AST digests.
pub const TOOL_AST_DOMAIN_PREFIX: &[u8] = b"rmx-tool-ast-v1\0";
/// Domain-separation prefix for tool result output digests (Addendum §2 stateful polling safety).
pub const TOOL_OUTPUT_DOMAIN_PREFIX: &[u8] = b"rmx-tool-out-v1\0";

/// Compute the canonical tool-call AST digest:
/// `sha256(b"rmx-tool-ast-v1\0" || name || "\0" || canonical_json)`.
///
/// Parses `raw_args` with [`crate::json::parse`] and canonicalizes via
/// [`crate::json::Json::to_canonical_sorted_string`]. Malformed non-JSON argument strings fall
/// back deterministically to `raw_args.trim()`.
pub fn canonical_tool_call_hash(name: &str, raw_args: &str) -> [u8; 32] {
    let canonical = match crate::json::parse(raw_args) {
        Ok(ast) => ast.to_canonical_sorted_string(),
        Err(_) => raw_args.trim().to_string(),
    };
    let mut hasher = Sha256::new();
    hasher.update(TOOL_AST_DOMAIN_PREFIX);
    hasher.update(name.as_bytes());
    hasher.update(b"\0");
    hasher.update(canonical.as_bytes());
    hasher.finalize()
}

/// Deterministic SHA-256 digest of a tool result payload for Addendum §2 stateful polling safety.
pub fn tool_output_hash(output: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(TOOL_OUTPUT_DOMAIN_PREFIX);
    hasher.update(output.as_bytes());
    hasher.finalize()
}

/// One historical completed tool call (and its observed tool result output, if any) extracted from
/// a prior assistant/tool turn for cross-turn loop detection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoricalToolCall {
    pub name: String,
    pub arguments_json: String,
    /// Tool result text observed after this call completed, or `None` if unavailable.
    pub output: Option<String>,
}

/// Cross-turn deduplication key implementing Addendum §2 stateful polling safety:
/// `(tool_name + canonical_args_hash, prev_tool_output_hash)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CrossTurnCallKey {
    pub call_hash: [u8; 32],
    pub prev_output_hash: Option<[u8; 32]>,
}

pub(super) struct HashedToolCall {
    pub(super) call_hash: [u8; 32],
    pub(super) output_hash: Option<[u8; 32]>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ToolHistory {
    last_output_by_call: HashMap<[u8; 32], [u8; 32]>,
    prev_turn_counts: HashMap<CrossTurnCallKey, usize>,
    history_keys: VecDeque<CrossTurnCallKey>,
}

impl ToolHistory {
    pub(super) fn from_turns(
        turns: impl IntoIterator<Item = impl IntoIterator<Item = HashedToolCall>>,
    ) -> Self {
        let mut history = Self::default();
        for turn in turns {
            let mut turn_counts = HashMap::new();
            for HashedToolCall { call_hash, output_hash } in turn {
                let prev_output_hash = history.last_output_by_call.get(&call_hash).copied();
                let key = CrossTurnCallKey { call_hash, prev_output_hash };
                *turn_counts.entry(key).or_insert(0) += 1;
                if history.history_keys.len() == HISTORY_HASH_CAP {
                    history.history_keys.pop_front();
                }
                history.history_keys.push_back(key);
                if let Some(output_hash) = output_hash {
                    if history.last_output_by_call.len() >= HISTORY_HASH_CAP
                        && !history.last_output_by_call.contains_key(&call_hash)
                    {
                        let retained: HashSet<_> =
                            history.history_keys.iter().map(|key| key.call_hash).collect();
                        history.last_output_by_call.retain(|key, _| retained.contains(key));
                    }
                    history.last_output_by_call.insert(call_hash, output_hash);
                }
            }
            history.prev_turn_counts = turn_counts;
        }
        history
    }
}

/// Same-turn and cross-turn duplicate tool-call tracker (§B.2.3 + Addendum §2).
#[derive(Clone, Debug)]
pub struct ToolCallDedupTracker {
    max_same_turn_dups: usize,
    max_cross_turn_dups: usize,
    max_history_dups: usize,
    turn_call_counts: HashMap<[u8; 32], usize>,
    pub(super) history: ToolHistory,
}

impl ToolCallDedupTracker {
    pub fn new(max_same_turn_dups: usize, max_cross_turn_dups: usize, max_history_dups: usize) -> Self {
        Self {
            max_same_turn_dups: max_same_turn_dups.max(1),
            max_cross_turn_dups: max_cross_turn_dups.max(1),
            max_history_dups: max_history_dups.max(1),
            turn_call_counts: HashMap::new(),
            history: ToolHistory::default(),
        }
    }

    /// Seed cross-turn history from prior assistant turns (chronological order, oldest first).
    ///
    /// Each call is keyed on `(canonical_tool_call_hash, prev_output_hash)` where `prev_output_hash`
    /// is the latest tool output hash observed for that same `(name, canonical_args)` before the call.
    /// Changing tool outputs therefore produce distinct keys and never false-trip polling loops.
    pub fn seed_history_turns(&mut self, turns: &[Vec<HistoricalToolCall>]) {
        self.history = ToolHistory::from_turns(turns.iter().map(|turn| {
            turn.iter().map(|call| HashedToolCall {
                call_hash: canonical_tool_call_hash(&call.name, &call.arguments_json),
                output_hash: call.output.as_deref().map(tool_output_hash),
            })
        }));
    }

    /// Check and record one newly completed tool call emitted in the current turn.
    ///
    /// Returns `Some(LoopGuardTrigger::DuplicateToolCall { .. })` when the call exceeds either
    /// the same-turn or cross-turn/history threshold (without recording the rejected duplicate).
    pub fn record_call(&mut self, name: &str, arguments_json: &str) -> Option<LoopGuardTrigger> {
        let call_hash = canonical_tool_call_hash(name, arguments_json);

        // 1. Same-turn duplicate (independent of tool outputs; no tool has run mid-turn).
        let same_turn_seen = self.turn_call_counts.get(&call_hash).copied().unwrap_or(0);
        if same_turn_seen >= self.max_same_turn_dups {
            return Some(LoopGuardTrigger::DuplicateToolCall {
                name: name.to_string(),
                cross_turn: false,
            });
        }

        // 2. Cross-turn loop with unchanged prior tool output (Addendum §2 stateful polling safety).
        let prev_output_hash = self.history.last_output_by_call.get(&call_hash).copied();
        let key = CrossTurnCallKey { call_hash, prev_output_hash };
        let prev_turn_hits = self.history.prev_turn_counts.get(&key).copied().unwrap_or(0);
        let history_hits = self.history.history_keys.iter().filter(|&&k| k == key).count();
        if prev_turn_hits >= self.max_cross_turn_dups || history_hits >= self.max_history_dups {
            return Some(LoopGuardTrigger::DuplicateToolCall {
                name: name.to_string(),
                cross_turn: true,
            });
        }

        *self.turn_call_counts.entry(call_hash).or_insert(0) += 1;
        None
    }

    /// Number of bounded historical cross-turn keys currently stored (`<= 256`).
    pub fn history_len(&self) -> usize {
        self.history.history_keys.len()
    }
}
