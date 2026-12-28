//! Canonicalization of OpenAI, Anthropic, and Ollama chat messages and tool definitions into
//! Jinja2 [`Value`] structures (including pre-deserializing `tool_calls[].function.arguments`).

use super::{
    ChatMessage,
    render::{encode_rendered_cached, reasoning_cache::{render_with_msgs, rewind_anchor}},
};
use crate::Result;
use crate::json::{self, Json};
use crate::serve::tools::{
    ToolChoice, ToolDef, ToolFamily, apply_tools_to_messages, merge_system_block, tool_system_block,
};
use crate::tokenizer::{Tokenizer, jinja::{ChatTemplate, Value}};
use std::collections::HashMap;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_prefixes(
    tok: &Tokenizer,
    tmpl: &ChatTemplate,
    base_ctx: &HashMap<String, Value>,
    canon_for_prefixes: &[Value],
    flat_msgs: &[ChatMessage],
    tokens: &[u32],
    has_tools: bool,
) -> (usize, Option<usize>, Option<usize>) {
    let encode = |text: &str| encode_rendered_cached(tok, text);
    let leading_sys = flat_msgs
        .iter()
        .take_while(|m| m.role == "system" || m.role == "developer")
        .count();
    let mut system_prefix_len = 0usize;
    if leading_sys > 0 && leading_sys < canon_for_prefixes.len() {
        if let Ok(sys_str) =
            render_with_msgs(tmpl, base_ctx, &canon_for_prefixes[..leading_sys], false)
            && !sys_str.is_empty()
            && let Ok(sys_toks) = encode(&sys_str)
        {
            system_prefix_len = rewind_anchor(tokens, &sys_toks);
        }
    } else if leading_sys == 0
        && let Ok(empty_str) = render_with_msgs(tmpl, base_ctx, &[], false)
        && !empty_str.is_empty()
        && let Ok(empty_toks) = encode(&empty_str)
    {
        system_prefix_len = rewind_anchor(tokens, &empty_toks);
    }
    if system_prefix_len >= tokens.len() {
        system_prefix_len = 0;
    }

    let mut cache_control_prefix_len = None;
    if let Some((cc_idx, bp)) = flat_msgs
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, m)| m.cache_prefix_bytes.map(|b| (i, b)))
        && cc_idx < canon_for_prefixes.len()
    {
        let mut sub = canon_for_prefixes[..=cc_idx].to_vec();
        let full_content = &flat_msgs[cc_idx].content;
        if bp < full_content.len() && full_content.is_char_boundary(bp) {
            sub[cc_idx] = replace_msg_content(&sub[cc_idx], &full_content[..bp]);
        }
        if let Ok(cc_str) = render_with_msgs(tmpl, base_ctx, &sub, false)
            && (bp == 0 || !cc_str.is_empty())
            && let Ok(cc_toks) = encode(&cc_str)
        {
            let lcp = rewind_anchor(tokens, &cc_toks);
            if (bp == 0 || lcp > 0) && lcp < tokens.len() {
                cache_control_prefix_len = Some(lcp);
            }
        }
    }

    let tools_prefix_start = if has_tools {
        let mut without_tools = base_ctx.clone();
        without_tools.insert("tools".into(), Value::None);
        render_with_msgs(tmpl, &without_tools, canon_for_prefixes, true)
            .ok().and_then(|text| encode(&text).ok())
            .map(|without| rewind_anchor(tokens, &without))
    } else {
        None
    };
    (system_prefix_len, cache_control_prefix_len, tools_prefix_start)
}

fn replace_msg_content(msg: &Value, new_content: &str) -> Value {
    let Value::Map(mut entries) = msg.clone() else {
        return msg.clone();
    };
    if let Some((_, v)) = entries.iter_mut().find(|(k, _)| k == "content") {
        *v = Value::Str(new_content.to_string());
    } else {
        entries.push(("content".into(), Value::Str(new_content.to_string())));
    }
    Value::Map(entries)
}

pub(super) fn synth_json_messages(msgs: &[ChatMessage]) -> Vec<Json> {
    msgs.iter()
        .map(|m| {
            let mut fields = vec![
                ("role".into(), Json::String(m.role.clone())),
                ("content".into(), Json::String(m.content.clone())),
            ];
            if !m.reasoning.is_empty() {
                fields.push(("reasoning_content".into(), Json::String(m.reasoning.clone())));
            }
            Json::Object(fields)
        })
        .collect()
}

pub(super) fn tools_to_jinja_value(raw_tools: Option<&Json>, defs: &[ToolDef]) -> Value {
    if let Some(Json::Array(arr)) = raw_tools
        && !arr.is_empty()
    {
        let mut out = Vec::with_capacity(arr.len());
        let mut entries: Vec<_> = arr.iter().cloned().map(Some).collect();
        for def in defs {
            let Some(item) = entries.iter_mut().find_map(|entry| {
                let item = entry.as_ref()?;
                let function = item.get("function").unwrap_or(item);
                (function.get("name").and_then(Json::as_str) == Some(&def.name)).then(|| entry.take()).flatten()
            }) else { continue };
            let mut item = item;
            if let Json::Object(fields) = &mut item {
                let function = fields.iter_mut().find_map(|(k, v)| (k == "function").then_some(v));
                let fields = match function {
                    Some(Json::Object(function)) => function,
                    _ => fields,
                };
                if let Some((_, schema)) = fields.iter_mut().find(|(k, _)| matches!(k.as_str(), "parameters" | "input_schema")) {
                    *schema = def.parameters.clone();
                }
            }
            if item.get("function").is_some() {
                let mut v = Value::from_json(&item);
                if let Value::Map(ref mut entries) = v
                    && !entries.iter().any(|(k, _)| k == "type")
                {
                    entries.insert(0, ("type".into(), Value::Str("function".into())));
                }
                out.push(v);
            } else {
                out.push(Value::Map(vec![
                    ("type".into(), Value::Str("function".into())),
                    ("function".into(), Value::from_json(&item)),
                ]));
            }
        }
        return Value::List(out);
    }
    Value::List(
        defs.iter()
            .map(|t| {
                Value::Map(vec![
                    ("type".into(), Value::Str("function".into())),
                    (
                        "function".into(),
                        Value::Map(vec![
                            ("name".into(), Value::Str(t.name.clone())),
                            ("description".into(), Value::Str(t.description.clone())),
                            ("parameters".into(), Value::from_json(&t.parameters)),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

/// Normalize raw OpenAI message objects for Jinja2 templates:
/// - `"role": "developer"` -> `"system"`
/// - missing or `null` `"content"` -> `""`
/// - when `parse_tool_arg_strings == true`, parses `tool_calls[].function.arguments` JSON object
///   strings into `Value::Map` so Qwen4, Gemma 4, Inkling 2, Llama 4, and Muse-Glimmer can iterate
///   over `arguments`.
pub(super) fn canonicalize_messages(
    raw_msgs: &[Json],
    parse_tool_arg_strings: bool,
) -> (Vec<Value>, bool) {
    let mut out = Vec::with_capacity(raw_msgs.len());
    let mut parsed_any_arg_str = false;

    for item in raw_msgs {
        let Json::Object(entries) = item else {
            out.push(Value::from_json(item));
            continue;
        };
        let mut map_entries = Vec::with_capacity(entries.len() + 1);
        let mut saw_content = false;
        for (k, v) in entries {
            match k.as_str() {
                "role" => {
                    let r = match v.as_str() {
                        Some("developer") => "system",
                        Some(s) => s,
                        None => "",
                    };
                    map_entries.push(("role".into(), Value::Str(r.to_string())));
                }
                "content" => {
                    saw_content = true;
                    let cv = match v {
                        Json::Null => Value::Str(String::new()),
                        other => Value::from_json(other),
                    };
                    map_entries.push(("content".into(), cv));
                }
                "tool_calls" => {
                    if let Json::Array(tcs) = v {
                        let mut tc_vals = Vec::with_capacity(tcs.len());
                        for tc in tcs {
                            let (tcv, did_parse) =
                                canonicalize_tool_call(tc, parse_tool_arg_strings);
                            parsed_any_arg_str |= did_parse;
                            tc_vals.push(tcv);
                        }
                        map_entries.push(("tool_calls".into(), Value::List(tc_vals)));
                    } else {
                        map_entries.push(("tool_calls".into(), Value::from_json(v)));
                    }
                }
                _ => {
                    map_entries.push((k.clone(), Value::from_json(v)));
                }
            }
        }
        if !saw_content {
            map_entries.push(("content".into(), Value::Str(String::new())));
        }
        out.push(Value::Map(map_entries));
    }

    (out, parsed_any_arg_str)
}

fn canonicalize_tool_call(tc: &Json, parse_arg_str: bool) -> (Value, bool) {
    let Json::Object(entries) = tc else {
        return (Value::from_json(tc), false);
    };
    let mut converted = false;
    let mut argument = |value: &Json| {
        let owned;
        let value = match value {
            Json::String(s) if parse_arg_str && s.trim().is_empty() => {
                converted = true;
                return Value::Map(Vec::new());
            }
            Json::String(s) => {
                let Ok(parsed) = json::parse(s) else { return Value::Str(s.clone()) };
                owned = parsed;
                &owned
            }
            value => value,
        };
        if parse_arg_str && matches!(value, Json::Object(_)) {
            converted = true;
            Value::from_json(&value.canonicalized(None))
        } else {
            Value::Str(value.to_canonical_sorted_string())
        }
    };
    let out = entries.iter().map(|(key, value)| {
        let value = match (key.as_str(), value) {
            ("function", Json::Object(fields)) => Value::Map(fields.iter().map(|(key, value)| {
                let value = if key == "arguments" { argument(value) } else { Value::from_json(value) };
                (key.clone(), value)
            }).collect()),
            ("arguments", value) => argument(value),
            (_, value) => Value::from_json(value),
        };
        (key.clone(), value)
    }).collect();
    (Value::Map(out), converted)
}

/// Convert an Anthropic `/v1/messages` request JSON into canonical OpenAI `messages` (`Vec<Json>`)
/// and flat [`ChatMessage`]s for Jinja2 rendering + `cache_control` boundary tracking.
pub(super) fn anthropic_to_openai_messages(root: &Json) -> Result<(Vec<Json>, Vec<ChatMessage>)> {
    let mut json_out = Vec::new();
    let mut flat_out = Vec::new();

    if let Some(sys) = root.get("system").filter(|v| !v.is_null()) {
        let (sys_txt, cache_at) = match sys {
            Json::String(s) => (s.clone(), None),
            Json::Array(parts) => {
                let mut acc = String::new();
                let mut cc = None;
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Json::as_str) {
                        acc.push_str(t);
                    }
                    if p.get("cache_control").is_some_and(|v| !v.is_null()) {
                        cc = Some(acc.len());
                    }
                }
                (acc, cc)
            }
            _ => (String::new(), None),
        };
        if !sys_txt.is_empty() {
            json_out.push(Json::Object(vec![
                ("role".into(), Json::String("system".into())),
                ("content".into(), Json::String(sys_txt.clone())),
            ]));
            flat_out.push(ChatMessage {
                role: "system".into(),
                content: sys_txt,
                reasoning: String::new(),
                cache_prefix_bytes: cache_at,
            });
        }
    }

    if let Some(arr) = root.get("messages").and_then(Json::as_array) {
        for m in arr {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
            match m.get("content") {
                Some(Json::String(s)) => {
                    let cc = m
                        .get("cache_control")
                        .filter(|v| !v.is_null())
                        .map(|_| s.len());
                    json_out.push(Json::Object(vec![
                        ("role".into(), Json::String(role.to_string())),
                        ("content".into(), Json::String(s.clone())),
                    ]));
                    flat_out.push(ChatMessage {
                        role: role.to_string(),
                        content: s.clone(),
                        reasoning: String::new(),
                        cache_prefix_bytes: cc,
                    });
                }
                Some(Json::Array(blocks)) => {
                    let mut text = String::new();
                    let mut reasoning = String::new();
                    let mut tool_calls = Vec::new();
                    let mut tool_results = Vec::new();
                    let mut cc = None;
                    for b in blocks {
                        let bty = b.get("type").and_then(Json::as_str).unwrap_or("text");
                        match bty {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(Json::as_str) {
                                    text.push_str(t);
                                }
                                if b.get("cache_control").is_some_and(|v| !v.is_null()) {
                                    cc = Some(text.len());
                                }
                            }
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(Json::as_str) {
                                    reasoning.push_str(t);
                                }
                            }
                            "tool_use" => {
                                let id = b.get("id").and_then(Json::as_str).unwrap_or("").to_string();
                                let name = b
                                    .get("name")
                                    .and_then(Json::as_str)
                                    .unwrap_or("tool")
                                    .to_string();
                                let input = b
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| Json::Object(Vec::new()));
                                tool_calls.push(Json::Object(vec![
                                    ("id".into(), Json::String(id)),
                                    ("type".into(), Json::String("function".into())),
                                    (
                                        "function".into(),
                                        Json::Object(vec![
                                            ("name".into(), Json::String(name)),
                                            ("arguments".into(), input),
                                        ]),
                                    ),
                                ]));
                            }
                            "tool_result" => {
                                let tcid = b
                                    .get("tool_use_id")
                                    .and_then(Json::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let mut cache = None;
                                let content_str = match b.get("content") {
                                    Some(Json::String(s)) => s.clone(),
                                    Some(Json::Array(sub)) => {
                                        let mut text = String::new();
                                        for part in sub {
                                            if let Some(t) = part.get("text").and_then(Json::as_str) {
                                                text.push_str(t);
                                            }
                                            if part.get("cache_control").is_some_and(|v| !v.is_null()) {
                                                cache = Some(text.len());
                                            }
                                        }
                                        text
                                    }
                                    Some(other) => other.to_json(),
                                    None => String::new(),
                                };
                                if b.get("cache_control").is_some_and(|v| !v.is_null()) {
                                    cache = Some(content_str.len());
                                }
                                tool_results.push((tcid, content_str, cache, b.get("is_error")));
                            }
                            _ => {}
                        }
                    }

                    for (tcid, tr_txt, cache_prefix_bytes, is_error) in tool_results {
                        let mut fields = vec![
                            ("role".into(), Json::String("tool".into())),
                            ("tool_call_id".into(), Json::String(tcid)),
                            ("content".into(), Json::String(tr_txt.clone())),
                        ];
                        if let Some(is_error) = is_error {
                            fields.push(("is_error".into(), is_error.clone()));
                        }
                        json_out.push(Json::Object(fields));
                        flat_out.push(ChatMessage {
                            role: "tool".into(),
                            content: tr_txt,
                            reasoning: String::new(),
                            cache_prefix_bytes,
                        });
                    }

                    if !text.is_empty()
                        || !reasoning.is_empty()
                        || !tool_calls.is_empty()
                        || json_out.is_empty()
                    {
                        let mut fields = vec![
                            ("role".into(), Json::String(role.to_string())),
                            ("content".into(), Json::String(text.clone())),
                        ];
                        if !reasoning.is_empty() {
                            fields.push(("reasoning_content".into(), Json::String(reasoning.clone())));
                        }
                        if !tool_calls.is_empty() {
                            fields.push(("tool_calls".into(), Json::Array(tool_calls)));
                        }
                        json_out.push(Json::Object(fields));
                        flat_out.push(ChatMessage {
                            role: role.to_string(),
                            content: text,
                            reasoning,
                            cache_prefix_bytes: cc,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    Ok((json_out, flat_out))
}

/// Declare tools for a template that never reads `tools`. DeepSeek templates render native
/// tool history themselves, so only the declaration block is merged into the system message;
/// any other template gets the whole conversation rewritten by `apply_tools_to_messages`.
/// Returns the `(Jinja messages, flat messages)` pair to render.
pub(super) fn polyfill_tools(
    json_msgs: &[Json],
    flat_msgs: &[ChatMessage],
    raw_messages_json: Option<&Json>,
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
) -> (Vec<Json>, Vec<ChatMessage>) {
    if family != ToolFamily::DeepSeek {
        let mutated = apply_tools_to_messages(flat_msgs, raw_messages_json, tools, choice, family);
        return (synth_json_messages(&mutated), mutated);
    }
    let Some(block) = tool_system_block(tools, choice, family) else {
        return (json_msgs.to_vec(), flat_msgs.to_vec());
    };
    let mut flat = flat_msgs.to_vec();
    merge_system_block(&mut flat, &block);
    let mut json = json_msgs.to_vec();
    let sys = json.iter_mut().find(|m| m.get("role").and_then(Json::as_str) == Some("system"));
    match sys {
        Some(Json::Object(fields)) => match fields.iter_mut().find(|(k, _)| k == "content") {
            Some((_, Json::String(c))) => {
                if !c.is_empty() {
                    c.push_str("\n\n");
                }
                c.push_str(&block);
            }
            Some((_, Json::Array(parts))) => parts.push(Json::Object(vec![
                ("type".into(), Json::String("text".into())),
                ("text".into(), Json::String(format!("\n\n{block}"))),
            ])),
            Some((_, slot)) => *slot = Json::String(block),
            None => fields.push(("content".into(), Json::String(block))),
        },
        _ => json.insert(
            0,
            Json::Object(vec![
                ("role".into(), Json::String("system".into())),
                ("content".into(), Json::String(block)),
            ]),
        ),
    }
    (json, flat)
}

pub(in crate::serve::chat) fn inline_assistant_calls(
    content: &str, calls: &[crate::serve::tools::ParsedToolCall], family: ToolFamily, first: usize,
) -> String {
    let mut text = content.to_owned();
    if !calls.is_empty() {
        let pairs: Vec<_> = calls.iter().map(|call| (
            call.name.clone(),
            json::parse(&call.arguments_json).map_or_else(|_| call.arguments_json.clone(), |args| args.to_canonical_sorted_string()),
        )).collect();
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&crate::serve::tools::format::render_calls_from(family, &pairs, first));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_argument_object_and_raw_json_have_identical_canonical_forms() {
        let dict = json::parse(r#"{"function":{"name":"f","arguments":{"z":{"y":1,"a":0},"a":2}}}"#).unwrap();
        let raw = json::parse(r#"{"function":{"name":"f","arguments":"{ \"a\": 2, \"z\": {\"a\":0,\"y\":1} }"}}"#).unwrap();
        for parse in [true, false] {
            let (lhs, _) = canonicalize_tool_call(&dict, parse);
            let (rhs, _) = canonicalize_tool_call(&raw, parse);
            assert_eq!(lhs.to_json_with(None, None, false).unwrap(), rhs.to_json_with(None, None, false).unwrap());
        }
        let invalid = json::parse(r#"{"arguments":"{oops"}"#).unwrap();
        let (invalid, _) = canonicalize_tool_call(&invalid, false);
        assert_eq!(invalid.to_json_with(None, Some((",", ":")), false).unwrap(), r#"{"arguments":"{oops"}"#);
    }

    #[test]
    fn sorted_tools_share_schema_order_between_rendering_and_grammar() {
        let root = json::parse(r#"{"tools":[
            {"function":{"name":"z","parameters":{"type":"object","properties":{"reasoning":{"type":"string"},"action":{"type":"string"}}}}},
            {"function":{"name":"a","parameters":{"type":"object"}}}]}"#).unwrap();
        for sort in [true, false] {
            let (defs, choice) = crate::serve::tools::parse_tools_and_choice_sorted(&root, sort).unwrap();
            assert_eq!(defs[0].name, if sort { "a" } else { "z" });
            let jinja = tools_to_jinja_value(root.get("tools"), &defs).to_json_with(None, Some((",", ":")), false).unwrap();
            let fallback = tool_system_block(&defs, &choice, ToolFamily::Generic).unwrap();
            let schema = defs.iter().find(|d| d.name == "z").unwrap().parameters.to_json();
            assert!(jinja.contains(&schema));
            assert!(fallback.contains(&schema));
            assert_eq!(schema.find("action") < schema.find("reasoning"), sort);
        }
    }
}
