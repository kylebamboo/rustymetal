//! Request-local effort and history, resolved before enqueue.

use super::{EffortLevel, GuardStatus, HistoricalToolCall, LoopGuardConfig, argument_message, validate_budget_tokens};
use crate::json::Json;
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::serve) enum Wire {
    OpenAi,
    Responses,
    Anthropic,
    Ollama,
}

pub struct GuardRequest {
    pub(super) config: LoopGuardConfig,
    pub(super) effort: Option<EffortLevel>,
    pub(super) budget_tokens: Option<usize>,
    pub(super) history: Vec<Vec<HistoricalToolCall>>,
    thinking_disabled: Option<bool>,
    pub(in crate::serve) status: GuardStatus,
}

impl GuardRequest {
    pub(in crate::serve) fn resolve(
        config: Option<&LoopGuardConfig>, root: &Json, wire: Wire,
    ) -> Result<Option<Self>, (u16, &'static str, String)> {
        let Some(config) = config else { return Ok(None) };
        let mut request = resolve(config, root, wire).map_err(|message| (400, "invalid_request_error", message))?;
        if wire != Wire::Responses {
            request.set_history(root, wire);
        }
        Ok(Some(request))
    }

    pub(in crate::serve) fn thinking_disabled(&self, legacy: bool) -> bool {
        self.thinking_disabled.unwrap_or(legacy)
    }

    pub(in crate::serve) fn effort_for_responses(&self) -> Option<EffortLevel> {
        self.effort
    }

    pub(in crate::serve) fn set_history(&mut self, root: &Json, wire: Wire) {
        self.history = history(root, wire);
    }

    pub(in crate::serve) fn admit(
        self, protocol: crate::serve::chat::ThoughtProtocol, tok: &crate::tokenizer::Tokenizer,
        stop_ids: &[u32], max_new: usize,
    ) -> crate::Result<super::LoopGuardState> {
        let mut state = super::LoopGuardState::new(
            self.config, protocol, tok, stop_ids, max_new, self.effort, self.budget_tokens,
        )?;
        state.seed_tool_history(&self.history);
        state.status = Some(self.status);
        Ok(state)
    }
}

fn resolve(config: &LoopGuardConfig, root: &Json, wire: Wire) -> Result<GuardRequest, String> {
    let kwargs = root.get("chat_template_kwargs");
    let anthropic_thinking = (wire == Wire::Anthropic)
        .then(|| root.get("thinking")).flatten();
    let thinking_type = anthropic_thinking.and_then(|t| t.get("type")).and_then(Json::as_str);
    let thinking_enabled = thinking_type == Some("enabled");
    let budget = anthropic_thinking.and_then(|t| t.get("budget_tokens")).map(|v| {
        v.as_u64().and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| "\"thinking.budget_tokens\" must be a non-negative integer".to_string())
    }).transpose()?;
    validate_budget_tokens(thinking_enabled, budget).map_err(argument_message)?;

    let think = (wire == Wire::Ollama).then(|| root.get("think")).flatten();
    let strength = kwargs.and_then(|k| k.get("reasoning_strength")).and_then(Json::as_str);
    let strength_off = strength.map(|s| s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none"));
    let kwargs_thinking = kwargs.and_then(|k| k.get("enable_thinking")).and_then(Json::as_bool);
    let thinking = root.get("enable_thinking").and_then(Json::as_bool);
    let ollama_thinking = think.and_then(Json::as_bool);
    let explicit_off = thinking_type == Some("disabled") || strength_off == Some(true)
        || [kwargs_thinking, thinking, ollama_thinking].contains(&Some(false));
    let explicit_on = strength_off == Some(false)
        || [kwargs_thinking, thinking, ollama_thinking].contains(&Some(true));
    let effort = if config.effort_elasticity {
        let candidates = [
            ("chat_template_kwargs.reasoning_effort", kwargs.and_then(|k| k.get("reasoning_effort"))),
            ("reasoning.effort", (wire == Wire::Responses)
                .then(|| root.get("reasoning").and_then(|r| r.get("effort"))).flatten()),
            ("reasoning_effort", root.get("reasoning_effort")),
            ("effort", root.get("effort")),
            ("think", think.filter(|v| v.as_bool().is_none())),
        ];
        let selected = candidates.into_iter()
            .find_map(|(key, value)| value.filter(|v| !v.is_null()).map(|v| (key, v)));
        let selected = selected.map(|(key, value)| {
            let name = value.as_str().ok_or_else(|| format!("{key:?} must be a string"))?;
            EffortLevel::parse(name).map_err(argument_message)
        }).transpose()?;
        if explicit_off { Some(EffortLevel::None) } else { selected }
    } else {
        None
    };
    let thinking_disabled = if thinking_enabled {
        Some(false)
    } else if explicit_off {
        Some(true)
    } else {
        effort.map(EffortLevel::is_disabled).or_else(|| {
            if explicit_on {
                Some(false)
            } else {
                (config.effort_elasticity && config.default_effort.is_some_and(EffortLevel::is_disabled))
                    .then_some(true)
            }
        })
    };

    Ok(GuardRequest {
        config: config.clone(),
        effort,
        budget_tokens: budget.filter(|_| thinking_enabled),
        history: Vec::new(),
        thinking_disabled,
        status: GuardStatus::default(),
    })
}

fn history(root: &Json, wire: Wire) -> Vec<Vec<HistoricalToolCall>> {
    let Some(messages) = root.get("messages").and_then(Json::as_array) else { return Vec::new() };
    let mut turns: Vec<Vec<HistoricalToolCall>> = Vec::new();
    let mut ids = HashMap::new();
    let mut positional = VecDeque::new();
    for message in messages {
        let role = message.get("role").and_then(Json::as_str);
        let blocks = message.get("content").and_then(Json::as_array).unwrap_or_default();
        if role == Some("assistant") {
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
                let index = (turn, row.len());
                if let Some(id) = call.get("id").and_then(Json::as_str) {
                    ids.insert(id, index);
                } else {
                    positional.push_back((index, name));
                }
                row.push(HistoricalToolCall {
                    name: name.to_owned(),
                    arguments_json: args.as_str().map_or_else(|| args.to_json(), str::to_owned),
                    output: None,
                });
            }
            turns.push(row);
        } else {
            let mut bind = |id: Option<&str>, name: Option<&str>, result: Option<&Json>| {
                let index = if let Some(id) = id {
                    ids.remove(id)
                } else {
                    positional.iter().position(|(_, tool)| name.is_none_or(|name| *tool == name))
                        .and_then(|i| positional.remove(i)).map(|(index, _)| index)
                };
                if let (Some((turn, call)), Some(result)) = (index, result.filter(|v| !v.is_null())) {
                    turns[turn][call].output = Some(result.to_canonical_sorted_string());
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
    turns
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;
    use crate::serve::loop_guard::thought_ceiling;

    #[test]
    fn loop_guard_request_effort_precedence() {
        let config = LoopGuardConfig {
            effort_elasticity: true,
            default_effort: Some(EffortLevel::High),
            ..Default::default()
        };
        for (wire, json, expected) in [
            (Wire::Responses, r#"{"chat_template_kwargs":{"reasoning_effort":"LOW"},"reasoning":{"effort":"bogus"},"reasoning_effort":"max","effort":"medium"}"#, EffortLevel::Low),
            (Wire::Responses, r#"{"chat_template_kwargs":{"reasoning_effort":null},"reasoning":{"effort":"medium"},"reasoning_effort":"max","effort":"low"}"#, EffortLevel::Medium),
            (Wire::Responses, r#"{"reasoning":{"effort":null},"reasoning_effort":"max","effort":"low"}"#, EffortLevel::Max),
            (Wire::Ollama, r#"{"reasoning_effort":null,"effort":"low","think":"max"}"#, EffortLevel::Low),
            (Wire::Ollama, r#"{"think":"minimal"}"#, EffortLevel::Minimal),
            (Wire::OpenAi, r#"{"think":"minimal"}"#, EffortLevel::High),
            (Wire::OpenAi, r#"{"effort":"OFF"}"#, EffortLevel::None),
            (Wire::OpenAi, r#"{"enable_thinking":false,"effort":"high"}"#, EffortLevel::None),
            (Wire::Ollama, r#"{"think":false,"effort":"high"}"#, EffortLevel::None),
            (Wire::OpenAi, r#"{"chat_template_kwargs":{"reasoning_strength":"OfF"},"effort":"high"}"#, EffortLevel::None),
            (Wire::OpenAi, r#"{"chat_template_kwargs":{"reasoning_strength":"NoNe"},"effort":"high"}"#, EffortLevel::None),
            (Wire::Anthropic, r#"{"thinking":{"type":"disabled"},"effort":"high"}"#, EffortLevel::None),
        ] {
            let guard = resolve(&config, &parse(json).unwrap(), wire).unwrap();
            assert_eq!(guard.effort.or(config.default_effort), Some(expected), "{json}");
            assert_eq!(guard.thinking_disabled(false), expected.is_disabled(), "{json}");
        }

        for elasticity in [false, true] {
            let config = LoopGuardConfig { effort_elasticity: elasticity, ..config.clone() };
            let json = parse(r#"{"thinking":{"type":"enabled","budget_tokens":9},"effort":"max"}"#).unwrap();
            let guard = resolve(&config, &json, Wire::Anthropic).unwrap();
            assert_eq!(guard.budget_tokens, Some(9));
            assert_eq!(thought_ceiling(200, guard.effort, guard.budget_tokens, config.close_ratio), Some(9));
            assert!(!guard.thinking_disabled(true));
            let json = parse(r#"{"thinking":{"type":"disabled","budget_tokens":0}}"#).unwrap();
            assert_eq!(resolve(&config, &json, Wire::Anthropic).unwrap().budget_tokens, None);
        }
        let default_off = LoopGuardConfig { default_effort: Some(EffortLevel::None), ..config.clone() };
        for (wire, json) in [
            (Wire::OpenAi, r#"{"enable_thinking":true}"#),
            (Wire::OpenAi, r#"{"chat_template_kwargs":{"enable_thinking":true}}"#),
            (Wire::OpenAi, r#"{"chat_template_kwargs":{"reasoning_strength":"high"}}"#),
            (Wire::Ollama, r#"{"think":true}"#),
            (Wire::Anthropic, r#"{"thinking":{"type":"enabled"}}"#),
        ] {
            use crate::serve::{chat::ThoughtProtocol, loop_guard::tests::build_test_tokenizer};
            let guard = resolve(&default_off, &parse(json).unwrap(), wire).unwrap();
            assert!(!guard.thinking_disabled(true), "{json}");
            assert_eq!(guard.effort, None, "{json}");
            let tok = build_test_tokenizer(&["<think>", "</think>"], &[]).unwrap();
            let state = guard.admit(ThoughtProtocol::XmlThink { prefilled_open: false }, &tok, &[], 200).unwrap();
            assert_eq!(state.thought_ceiling(), Some(0), "{json}");
        }
        let default_template = resolve(&default_off, &parse("{}").unwrap(), Wire::OpenAi).unwrap();
        assert!(default_template.thinking_disabled(false));
        let omitted = resolve(&config, &parse("{}").unwrap(), Wire::Responses).unwrap();
        assert_eq!(omitted.effort_for_responses(), None);
        assert!(omitted.thinking_disabled(true), "the server ceiling must not override template defaults");
        let unset = LoopGuardConfig { default_effort: None, ..config };
        assert_eq!(resolve(&unset, &parse("{}").unwrap(), Wire::OpenAi).unwrap().effort, None);
    }

    #[test]
    fn loop_guard_request_refusals() {
        let config = LoopGuardConfig { effort_elasticity: true, ..Default::default() };
        for (wire, json, msg) in [
            (Wire::OpenAi, r#"{"effort":"bogus"}"#, r#"unknown effort level "bogus" (expected one of: none|off|minimal|low|medium|high|max)"#),
            (Wire::OpenAi, r#"{"chat_template_kwargs":{"reasoning_effort":false},"effort":"max"}"#, r#""chat_template_kwargs.reasoning_effort" must be a string"#),
            (Wire::Responses, r#"{"reasoning":{"effort":9}}"#, r#""reasoning.effort" must be a string"#),
            (Wire::OpenAi, r#"{"reasoning_effort":9}"#, r#""reasoning_effort" must be a string"#),
            (Wire::OpenAi, r#"{"effort":{}}"#, r#""effort" must be a string"#),
            (Wire::Ollama, r#"{"think":[]}"#, r#""think" must be a string"#),
            (Wire::Anthropic, r#"{"thinking":{"type":"enabled","budget_tokens":0}}"#, r#"thinking.budget_tokens must be >= 1 when thinking.type is "enabled""#),
        ] {
            let root = parse(json).unwrap();
            let Err((code, kind, message)) = GuardRequest::resolve(Some(&config), &root, wire) else {
                panic!("unexpected success: {json}");
            };
            assert_eq!((code, kind, message.as_str()), (400, "invalid_request_error", msg));
            assert!(GuardRequest::resolve(None, &root, wire).unwrap().is_none());
        }
        for budget in ["null", "-1", "1.5", "true", "\"1\"", "18446744073709551616"] {
            let root = parse(&format!(r#"{{"thinking":{{"type":"enabled","budget_tokens":{budget}}}}}"#)).unwrap();
            let Err((code, kind, message)) = GuardRequest::resolve(Some(&LoopGuardConfig::default()), &root, Wire::Anthropic) else {
                panic!("unexpected success: {budget}");
            };
            assert_eq!((code, kind, message.as_str()), (400, "invalid_request_error", r#""thinking.budget_tokens" must be a non-negative integer"#));
        }
        let root = parse(r#"{"effort":"bogus"}"#).unwrap();
        assert!(GuardRequest::resolve(Some(&LoopGuardConfig::default()), &root, Wire::OpenAi).is_ok());
    }
}
