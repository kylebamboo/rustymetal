//! Prefix comparison and cache-break diagnostics.

use super::{ActiveJob, EngineSlot, MIN_LEARNED_PREFIX_TOKENS, PrefixNamespace, common_prefix_len};

/// Longest common prefix between `prompt` and any peer prompt (capped at `max_reuse`).
pub(in crate::serve) fn peer_prefix_lcp(
    prompt: &[u32],
    max_reuse: usize,
    ns: &PrefixNamespace,
    peer_prompts: &[Option<(Vec<u32>, PrefixNamespace)>],
    self_idx: usize,
    slots: &[EngineSlot],
) -> usize {
    let mut best = 0usize;
    for (i, other) in peer_prompts.iter().enumerate() {
        if i != self_idx && let Some((tokens, key)) = other && key == ns {
            best = best.max(common_prefix_len(prompt, tokens).min(max_reuse));
        }
    }
    for s in slots {
        if &s.ns == ns && let Some(a) = s.active.as_ref().filter(|a| a.job.cache_prompt) {
            best = best.max(common_prefix_len(prompt, &a.job.prompt_tokens).min(max_reuse));
        }
    }
    if best >= MIN_LEARNED_PREFIX_TOKENS {
        best
    } else {
        0
    }
}

pub(in crate::serve) fn reusable_cached_tokens(slot: &EngineSlot) -> &[u32] {
    let n = slot.shifted_keep.map_or(slot.cached_tokens.len(), |k| {
        k.min(slot.cached_tokens.len())
    });
    &slot.cached_tokens[..n]
}

use crate::json::Json;
use crate::serve::chat::render::reasoning_cache::visible_hash;
use crate::serve::engine::{JobEvent, SharedScheduler};
use std::collections::VecDeque;
use std::fmt;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefixBreakReason {
    #[default]
    None,
    System,
    Tools,
    ReasoningStripped,
    HistoryEdit,
}

impl PrefixBreakReason {
    pub(in crate::serve) const ALL: [Self; 5] = [
        Self::None,
        Self::System,
        Self::Tools,
        Self::ReasoningStripped,
        Self::HistoryEdit,
    ];

    pub(in crate::serve) fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::System => "system",
            Self::Tools => "tools",
            Self::ReasoningStripped => "reasoning_stripped",
            Self::HistoryEdit => "history_edit",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixBreak {
    pub reason: PrefixBreakReason,
    pub token: usize,
}

impl fmt::Display for PrefixBreak {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.reason.label())?;
        if self.reason != PrefixBreakReason::None {
            write!(f, ";token={}", self.token)?;
        }
        Ok(())
    }
}

type Hash = [u8; 32];

#[derive(Clone, Default)]
pub(in crate::serve) struct PromptLayout {
    system: Hash,
    tools: Hash,
    assistants: Vec<(Hash, bool, Option<usize>)>,
    system_end: usize,
    tools_start: Option<usize>,
}

impl PromptLayout {
    pub(in crate::serve) fn from_request(
        root: &Json,
        tools: &[crate::serve::tools::ToolDef],
    ) -> Self {
        let messages = root.get("messages").and_then(Json::as_array).unwrap_or(&[]);
        let mut system = root.get("system").cloned().into_iter().collect::<Vec<_>>();
        let mut assistants = Vec::new();
        for message in messages {
            match message.get("role").and_then(Json::as_str) {
                Some("system" | "developer") => {
                    if let Some(content) = message.get("content") {
                        system.push(content.clone());
                    }
                }
                Some("assistant") => {
                    let mut thought = message
                        .get("reasoning_content")
                        .and_then(Json::as_str)
                        .is_some_and(|text| !text.is_empty());
                    let mut calls = message
                        .get("tool_calls")
                        .and_then(Json::as_array)
                        .unwrap_or(&[])
                        .iter()
                        .filter_map(|call| {
                            let f = call.get("function").unwrap_or(call);
                            Some((
                                f.get("name")?.as_str()?.to_string(),
                                f.get("arguments")?.clone(),
                            ))
                        })
                        .collect::<Vec<_>>();
                    let mut visible = String::new();
                    match message.get("content") {
                        Some(Json::String(text)) => visible.push_str(text),
                        Some(Json::Array(blocks)) => {
                            for block in blocks {
                                match block.get("type").and_then(Json::as_str) {
                                    Some("thinking") => thought = true,
                                    Some("tool_use") => {
                                        if let (Some(name), Some(input)) = (
                                            block.get("name").and_then(Json::as_str),
                                            block.get("input"),
                                        ) {
                                            calls.push((name.into(), input.clone()));
                                        }
                                    }
                                    _ => visible.push_str(
                                        block.get("text").and_then(Json::as_str).unwrap_or(""),
                                    ),
                                }
                            }
                        }
                        _ => {}
                    }
                    assistants.push((visible_hash(&visible, calls), thought, None));
                }
                _ => {}
            }
        }
        let tools = Json::Array(
            tools
                .iter()
                .map(|tool| {
                    Json::Array(vec![
                        Json::String(tool.name.clone()),
                        Json::String(tool.description.clone()),
                        Json::String(tool.parameters.to_json()),
                    ])
                })
                .collect(),
        );
        Self {
            system: hash_json(&Json::Array(system)),
            tools: hash_json(&tools),
            assistants,
            ..Self::default()
        }
    }

    pub(in crate::serve) fn with_boundaries(
        mut self,
        system_end: usize,
        tools_start: Option<usize>,
    ) -> Self {
        self.system_end = system_end;
        self.tools_start = tools_start;
        self
    }

    fn classify(&self, previous: &Self, token: usize) -> PrefixBreak {
        let tools_changed = self.tools != previous.tools;
        let tools_start = self
            .tools_start
            .into_iter()
            .chain(previous.tools_start)
            .min()
            .unwrap_or(self.system_end.max(previous.system_end));
        let reason = if self.system != previous.system && (!tools_changed || token < tools_start) {
            PrefixBreakReason::System
        } else if tools_changed {
            PrefixBreakReason::Tools
        } else if self.assistants.iter().zip(&previous.assistants).any(
            |((new, has_thought, _), (old, had_thought, start))| {
                new == old
                    && !has_thought
                    && *had_thought
                    && start.is_none_or(|start| token >= start)
            },
        ) {
            PrefixBreakReason::ReasoningStripped
        } else {
            PrefixBreakReason::HistoryEdit
        };
        PrefixBreak { reason, token }
    }
}

fn hash_json(value: &Json) -> Hash {
    crate::sha256::sha256(value.to_canonical_sorted_string().as_bytes())
}

#[derive(Default)]
pub(in crate::serve) struct PrefixHistory {
    candidates: VecDeque<(Vec<u32>, PrefixNamespace, PromptLayout)>,
}

impl PrefixHistory {
    pub(in crate::serve) fn classify<'a>(
        &self,
        prompt: &[u32],
        ns: &PrefixNamespace,
        layout: &PromptLayout,
        candidates: impl Iterator<Item = &'a [u32]>,
    ) -> PrefixBreak {
        let best = candidates
            .filter(|tokens| !tokens.is_empty())
            .map(|tokens| (common_prefix_len(tokens, prompt), tokens))
            .max_by_key(|(n, tokens)| (*n, tokens.len()));
        let Some((diverged_at, cached)) =
            best.filter(|(n, tokens)| *n < tokens.len().min(prompt.len()))
        else {
            return PrefixBreak::default();
        };
        // Metadata follows exact completed slot histories. Radix entries may keep a shorter
        // anchor into the same history, so match its actual token prefix instead of a request id.
        self.candidates
            .iter()
            .rev()
            .filter(|(_, key, _)| key == ns)
            .filter(|(tokens, _, _)| tokens.starts_with(cached) || cached.starts_with(tokens))
            .max_by_key(|(tokens, _, _)| common_prefix_len(tokens, cached))
            .map_or_else(PrefixBreak::default, |(_, _, previous)| {
                layout.classify(previous, diverged_at)
            })
    }

    fn record(&mut self, tokens: &[u32], ns: &PrefixNamespace, layout: PromptLayout) {
        const MAX_CANDIDATES: usize = 16;
        const MAX_TOKENS: usize = 32_768;
        if tokens.len() <= MAX_TOKENS {
            if self.candidates.len() == MAX_CANDIDATES {
                self.candidates.pop_front();
            }
            self.candidates
                .push_back((tokens.to_vec(), ns.clone(), layout));
        }
    }
}

pub(in crate::serve) fn record_finished(
    sched: &SharedScheduler,
    slot: &EngineSlot,
    act: &ActiveJob,
    excised: bool,
) {
    if !act.job.cache_prompt
        || slot.shifted_keep.is_some()
        || act.job.cancelled.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    if let Some(layout) = &act.job.cache.layout
        && let Ok(mut history) = sched.prefixes.lock()
    {
        let mut layout = layout.clone();
        if act.completion_tokens != 0 {
            let calls = act
                .tool_parser
                .completed_calls()
                .iter()
                .map(|call| (call.name.clone(), Json::String(call.arguments_json.clone())));
            layout.assistants.push((
                visible_hash(&act.job.cache.visible, calls),
                act.job.cache.thought_seen && !excised,
                act.job
                    .cache
                    .reasoning
                    .as_ref()
                    .and_then(|turn| turn.anchor),
            ));
        }
        history.record(&slot.cached_tokens, &slot.ns, layout);
    }
}

const SSE_ADMISSION_WAIT: Duration = Duration::from_millis(200);

pub(in crate::serve) struct AdmissionEvents {
    first: Option<JobEvent>,
    pub(in crate::serve) info: PrefixBreak,
    pending: bool,
    pub(in crate::serve) reused_tokens: usize,
    pub(in crate::serve) cache_enabled: bool,
}

impl AdmissionEvents {
    pub(in crate::serve) fn wait(rx: &Receiver<JobEvent>, stream: bool) -> Self {
        Self::wait_for(rx, stream, SSE_ADMISSION_WAIT)
    }

    fn wait_for(rx: &Receiver<JobEvent>, stream: bool, timeout: Duration) -> Self {
        let mut out = Self {
            first: None,
            info: PrefixBreak::default(),
            pending: false,
            reused_tokens: 0,
            cache_enabled: false,
        };
        if stream {
            match rx.recv_timeout(timeout) {
                Ok(JobEvent::Admitted {
                    reused_tokens,
                    break_info,
                    cache_enabled,
                }) => out.record(reused_tokens, break_info, cache_enabled),
                Ok(other) => out.first = Some(other),
                Err(RecvTimeoutError::Timeout) => out.pending = true,
                Err(RecvTimeoutError::Disconnected) => {}
            }
        }
        out
    }

    fn record(&mut self, reused_tokens: usize, break_info: PrefixBreak, cache_enabled: bool) {
        self.info = break_info;
        self.reused_tokens = reused_tokens;
        self.cache_enabled = cache_enabled;
    }

    pub(in crate::serve) fn header(&self) -> String {
        if self.pending {
            "pending".into()
        } else {
            self.info.to_string()
        }
    }

    pub(in crate::serve) fn recv(
        &mut self,
        rx: &Receiver<JobEvent>,
    ) -> Result<JobEvent, std::sync::mpsc::RecvError> {
        self.recv_with(|| rx.recv())
    }

    pub(in crate::serve) fn recv_with(
        &mut self,
        mut receive: impl FnMut() -> Result<JobEvent, std::sync::mpsc::RecvError>,
    ) -> Result<JobEvent, std::sync::mpsc::RecvError> {
        loop {
            let event = self.first.take().map_or_else(&mut receive, Ok)?;
            if let JobEvent::Admitted {
                reused_tokens,
                break_info,
                cache_enabled,
            } = event
            {
                self.record(reused_tokens, break_info, cache_enabled);
            } else {
                return Ok(event);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(body: &str, tool: &str) -> PromptLayout {
        let tools = [crate::serve::tools::ToolDef {
            name: tool.into(),
            description: String::new(),
            parameters: Json::Null,
            strict: false,
        }];
        PromptLayout::from_request(&crate::json::parse(body).unwrap(), &tools)
    }

    #[test]
    fn prefix_break_classifies_the_best_candidate_and_reports_token_offset() {
        for (system, tool, assistant, reason) in [
            (
                "new",
                "f",
                r#""reasoning_content":"thought","#,
                PrefixBreakReason::System,
            ),
            (
                "old",
                "g",
                r#""reasoning_content":"thought","#,
                PrefixBreakReason::Tools,
            ),
            ("old", "f", "", PrefixBreakReason::ReasoningStripped),
            (
                "old",
                "f",
                r#""reasoning_content":"changed","#,
                PrefixBreakReason::HistoryEdit,
            ),
        ] {
            let source = r#"{"system":"old","messages":[{"role":"assistant","reasoning_content":"thought","content":"ok"}]}"#;
            let target = format!(
                r#"{{"system":"{system}","messages":[{{"role":"assistant",{assistant}"content":"ok"}}]}}"#
            );
            let mut history = PrefixHistory::default();
            let key = PrefixNamespace::default();
            assert_eq!(
                history.classify(&[1, 2, 3], &key, &layout(source, "f"), std::iter::empty()),
                PrefixBreak::default()
            );
            history.record(&[1, 2, 3], &key, layout(source, "f"));
            assert_eq!(
                history.classify(
                    &[1, 2, 4],
                    &key,
                    &layout(&target, tool),
                    std::iter::once(&[1, 2, 3][..])
                ),
                PrefixBreak { reason, token: 2 }
            );
        }
    }

    #[test]
    fn sse_admission_wait_reports_pending_and_reads_late_diagnostics() {
        let (tx, rx) = std::sync::mpsc::channel();
        assert_eq!(SSE_ADMISSION_WAIT, Duration::from_millis(200));
        let begin = std::time::Instant::now();
        let mut events = AdmissionEvents::wait_for(&rx, true, Duration::from_millis(20));
        assert!(begin.elapsed() < Duration::from_secs(2));
        assert_eq!(events.header(), "pending");
        let break_info = PrefixBreak {
            reason: PrefixBreakReason::HistoryEdit,
            token: 17,
        };
        tx.send(JobEvent::Admitted {
            reused_tokens: 17,
            break_info,
            cache_enabled: true,
        })
        .unwrap();
        tx.send(JobEvent::Error {
            code: 400,
            message: "done".into(),
        })
        .unwrap();
        assert!(matches!(
            events.recv(&rx),
            Ok(JobEvent::Error { code: 400, .. })
        ));
        assert_eq!(events.info.to_string(), "history_edit;token=17");
    }
}
