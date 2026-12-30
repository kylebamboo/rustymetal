//! Built-in chat formatter support for reasoning cache policy.

use super::{
    CleanTurnRender, Hash, Json, ParsedToolCall, ReasoningCachePolicy, ReasoningState,
    ReasoningTurn, Result, Tokenizer, prefix_hash, rewind_anchor, scope_hash, tool_call_json,
    visible_hash,
};
use crate::serve::chat::{
    ChatMessage, EncodedChat, encode_chat_messages_with, template::encode_history,
};
use crate::serve::lora_set::AdapterSetKey;
use crate::serve::tools::{ToolChoice, ToolDef, ToolFamily, apply_tools_to_messages};
use std::sync::Arc;

pub(in crate::serve::chat::render) struct BuiltinHistory {
    tools: Vec<ToolDef>,
    choice: ToolChoice,
    family: ToolFamily,
    is_qwen4: bool,
    disable_thinking: bool,
    effort: Option<String>,
}

impl BuiltinHistory {
    pub(in crate::serve::chat::render) fn new(
        tools: &[ToolDef],
        choice: &ToolChoice,
        family: ToolFamily,
        is_qwen4: bool,
        disable_thinking: bool,
        effort: Option<&str>,
    ) -> Self {
        Self {
            tools: tools.to_vec(),
            choice: choice.clone(),
            family,
            is_qwen4,
            disable_thinking,
            effort: effort.map(str::to_string),
        }
    }

    fn history(
        &self,
        tok: &Tokenizer,
        messages: &[ChatMessage],
        raw: Option<&Json>,
    ) -> Result<Vec<u32>> {
        let messages =
            apply_tools_to_messages(messages, raw, &self.tools, &self.choice, self.family);
        encode_history(
            tok,
            &messages,
            self.is_qwen4,
            self.disable_thinking,
            self.effort.as_deref(),
        )
    }

    fn preserves_thought(&self, tok: &Tokenizer) -> bool {
        let mut probe = vec![
            flat("user", "probe", ""),
            flat("assistant", "answer", ""),
            flat("user", "continue", ""),
        ];
        let clean = self.history(tok, &probe, None);
        probe[1].reasoning = "rustymetal-reasoning-policy-probe".into();
        let reasoning = self.history(tok, &probe, None);
        match (clean, reasoning) {
            (Ok(a), Ok(b)) => a != b,
            _ => true,
        }
    }
}

impl ReasoningState {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve::chat::render) fn encode_builtin(
        &self,
        scope: &AdapterSetKey,
        policy: ReasoningCachePolicy,
        tok: &Tokenizer,
        messages: &[ChatMessage],
        raw: Option<&Json>,
        renderer: BuiltinHistory,
        first_media: Option<usize>,
    ) -> Result<EncodedChat> {
        let scope = scope_hash(scope);
        let policy = if policy == ReasoningCachePolicy::Auto {
            *self.default_policy.get_or_init(|| {
                if renderer.preserves_thought(tok) {
                    ReasoningCachePolicy::Rehydrate
                } else {
                    ReasoningCachePolicy::Excise
                }
            })
        } else {
            policy
        };
        let mut messages = messages.to_vec();
        let extras = raw.and_then(Json::as_array).unwrap_or(&[]);
        if policy != ReasoningCachePolicy::Off {
            for i in 0..first_media.unwrap_or(messages.len()) {
                let msg = &messages[i];
                if msg.role != "assistant" || !msg.reasoning.is_empty() {
                    continue;
                }
                let visible = visible_hash(&msg.content, calls_at(extras.get(i)));
                if self.cache.contains_visible(scope, visible)
                    && let Some(prefix) = builtin_prefix(
                        &renderer,
                        tok,
                        &messages[..i],
                        &extras[..i.min(extras.len())],
                    )
                    && let Some(trace) = self.cache.get(scope, prefix, visible)
                {
                    messages[i].reasoning = trace;
                }
            }
        }
        let rendered = apply_tools_to_messages(
            &messages,
            raw,
            &renderer.tools,
            &renderer.choice,
            renderer.family,
        );
        let mut enc = encode_chat_messages_with(
            tok,
            &rendered,
            renderer.is_qwen4,
            renderer.disable_thinking,
            renderer.effort.as_deref(),
        )?;
        if !renderer.tools.is_empty() {
            let without_tools =
                apply_tools_to_messages(&messages, raw, &[], &renderer.choice, renderer.family);
            if let Ok(without) = encode_chat_messages_with(
                tok,
                &without_tools,
                renderer.is_qwen4,
                renderer.disable_thinking,
                renderer.effort.as_deref(),
            ) {
                enc.tools_prefix_start = Some(rewind_anchor(&enc.tokens, &without.tokens));
            }
        }
        if first_media.is_none() && policy != ReasoningCachePolicy::Off
            && let Some(prefix) = builtin_prefix(&renderer, tok, &messages, extras)
        {
            let anchor = if policy == ReasoningCachePolicy::Excise {
                messages.push(flat("assistant", "", ""));
                let anchor = renderer
                    .history(tok, &messages, raw)
                    .ok()
                    .map(|history| rewind_anchor(&enc.tokens, &history));
                messages.pop();
                anchor
            } else {
                None
            };
            let render_clean: Option<CleanTurnRender> = if anchor.is_some() {
                let mut extras = extras.to_vec();
                extras.resize(messages.len(), Json::Null);
                Some(Box::new(move |tok, content, calls: &[ParsedToolCall]| {
                    let mut messages = messages.clone();
                    let mut extras = extras.clone();
                    messages.push(flat("assistant", content, ""));
                    extras.push(Json::Object(vec![(
                        "tool_calls".into(),
                        Json::Array(
                            calls
                                .iter()
                                .map(|call| tool_call_json(call, true))
                                .collect(),
                        ),
                    )]));
                    renderer
                        .history(tok, &messages, Some(&Json::Array(extras)))
                        .ok()
                }))
            } else {
                None
            };
            enc.reasoning_turn = Some(ReasoningTurn::new(
                Arc::clone(&self.cache),
                scope,
                prefix,
                anchor,
                render_clean,
            ));
        }
        Ok(enc)
    }
}

fn builtin_prefix(
    renderer: &BuiltinHistory,
    tok: &Tokenizer,
    messages: &[ChatMessage],
    extras: &[Json],
) -> Option<Hash> {
    let tokens = renderer
        .history(tok, messages, Some(&Json::Array(extras.to_vec())))
        .ok()?;
    Some(prefix_hash(&tokens))
}

fn flat(role: &str, content: &str, reasoning: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
        reasoning: reasoning.into(),
        cache_prefix_bytes: None,
    }
}

fn calls_at(message: Option<&Json>) -> impl Iterator<Item = (String, Json)> + '_ {
    message
        .and_then(|msg| msg.get("tool_calls"))
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|call| {
            let function = call.get("function").unwrap_or(call);
            Some((
                function.get("name")?.as_str()?.to_string(),
                function.get("arguments")?.clone(),
            ))
        })
}
