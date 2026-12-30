//! Bind wire tool results and prepare deduplication keys on the request thread.

use super::request::Wire;
use super::tool_dedup::{HashedToolCall, ToolHistory, canonical_tool_call_hash, tool_output_hash};
use crate::json::Json;
use std::collections::{HashMap, VecDeque};

/// Id-less calls from the latest assistant turn. Both queues reference the same
/// entries so a result matched by one route cannot be consumed by the other.
#[derive(Default)]
struct PositionalCalls<'a> {
    pending: Vec<Option<usize>>,
    ordered: VecDeque<usize>,
    named: HashMap<&'a str, VecDeque<usize>>,
}

impl<'a> PositionalCalls<'a> {
    fn push(&mut self, name: &'a str, call: usize) {
        let entry = self.pending.len();
        self.pending.push(Some(call));
        self.ordered.push_back(entry);
        self.named.entry(name).or_default().push_back(entry);
    }

    fn take(&mut self, name: Option<&str>) -> Option<usize> {
        let queue = match name {
            Some(name) => self.named.get_mut(name)?,
            None => &mut self.ordered,
        };
        // Each entry is popped at most once per queue, even when the other queue
        // matched it first.
        while let Some(entry) = queue.pop_front() {
            if let Some(call) = self.pending[entry].take() {
                return Some(call);
            }
        }
        None
    }
}

pub(super) fn prepare(root: &Json, wire: Wire) -> Option<ToolHistory> {
    let messages = root.get("messages").and_then(Json::as_array)?;
    let mut turns: Vec<Vec<HashedToolCall>> = Vec::new();
    let mut ids = HashMap::new();
    let mut positional = PositionalCalls::default();
    for message in messages {
        let role = message.get("role").and_then(Json::as_str);
        let blocks = message.get("content").and_then(Json::as_array).unwrap_or_default();
        if role == Some("assistant") {
            positional = PositionalCalls::default();
            let calls = if wire == Wire::Anthropic {
                blocks
            } else {
                message.get("tool_calls").and_then(Json::as_array).unwrap_or_default()
            };
            let turn = turns.len();
            let mut row = Vec::new();
            for call in calls {
                let (func, args_key) = if wire == Wire::Anthropic {
                    if call.get("type").and_then(Json::as_str) != Some("tool_use") {
                        continue;
                    }
                    (call, "input")
                } else if let Some(func) = call.get("function") {
                    (func, "arguments")
                } else {
                    continue;
                };
                let Some(name) = func.get("name").and_then(Json::as_str) else { continue };
                let Some(args) = func.get(args_key) else { continue };
                if let Some(id) = call.get("id").and_then(Json::as_str) {
                    ids.insert(id, (turn, row.len()));
                } else {
                    positional.push(name, row.len());
                }
                let call_hash = match args.as_str() {
                    Some(raw) => canonical_tool_call_hash(name, raw),
                    None => canonical_tool_call_hash(name, &args.to_json()),
                };
                row.push(HashedToolCall { call_hash, output_hash: None });
            }
            turns.push(row);
        } else {
            let mut bind = |id: Option<&str>, name: Option<&str>, result: Option<&Json>| {
                let index = match id {
                    Some(id) => ids.remove(id),
                    None => positional.take(name).map(|call| (turns.len() - 1, call)),
                };
                if let (Some((turn, call)), Some(result)) = (index, result.filter(|v| !v.is_null())) {
                    turns[turn][call].output_hash = Some(tool_output_hash(&result.to_canonical_sorted_string()));
                }
            };
            if wire == Wire::Anthropic && role == Some("user") {
                for block in blocks {
                    if block.get("type").and_then(Json::as_str) == Some("tool_result") {
                        bind(block.get("tool_use_id").and_then(Json::as_str), None, block.get("content"));
                    }
                }
            } else if role == Some("tool") {
                bind(
                    message.get("tool_call_id").and_then(Json::as_str),
                    message.get("tool_name").or_else(|| message.get("name")).and_then(Json::as_str),
                    message.get("content"),
                );
            }
        }
    }
    Some(ToolHistory::from_turns(turns))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{LoopGuardTrigger, ToolCallDedupTracker};

    #[test]
    fn loop_guard_positional_matching_uses_indexed_single_consumption() {
        let names: Vec<_> = (0..1024).map(|i| format!("tool-{i}")).collect();
        let mut calls = PositionalCalls::default();
        for (i, name) in names.iter().enumerate() {
            calls.push(name, i);
        }
        for (i, name) in names.iter().enumerate().rev() {
            assert_eq!(calls.take(Some(name)), Some(i));
        }
        // Named matches use the index without traversing the ordered fallback queue.
        assert_eq!(calls.ordered.len(), names.len());
        assert!(calls.named.values().all(VecDeque::is_empty));
        assert!(calls.pending.iter().all(Option::is_none));
        assert_eq!(calls.take(None), None);
        assert!(calls.ordered.is_empty());

        for (i, name) in ["poll", "other", "poll", "poll"].into_iter().enumerate() {
            calls.push(name, i);
        }
        assert_eq!(calls.take(Some("unknown")), None);
        assert_eq!(calls.take(None), Some(0));
        assert_eq!(calls.take(Some("poll")), Some(2));
        assert_eq!(calls.take(None), Some(1));
        assert_eq!(calls.take(Some("poll")), Some(3));
        assert_eq!(calls.take(None), None);
        assert_eq!(calls.take(Some("other")), None);
    }

    #[test]
    fn loop_guard_tool_result_ids_survive_assistant_boundaries() {
        let root = crate::json::parse(r#"{"messages":[
            {"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"poll","arguments":"{\"id\":42}"}}]},
            {"role":"assistant","tool_calls":[{"id":"c2","function":{"name":"poll","arguments":{"id":42}}}]},
            {"role":"tool","tool_call_id":"c2","content":"building"},
            {"role":"tool","tool_call_id":"c1","content":"building"}
        ]}"#).unwrap();
        let mut tracker = ToolCallDedupTracker::new(1, 1, 2);
        tracker.history = prepare(&root, Wire::OpenAi).unwrap();
        assert!(matches!(tracker.record_call("poll", r#"{"id":42}"#),
            Some(LoopGuardTrigger::DuplicateToolCall { cross_turn: true, .. })));
    }
}
