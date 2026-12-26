//! Tool calls on a model whose template opens `<think>` in the prompt, with reasoning not split
//! (`reasoning_format: none`): like llama-server, the tool-call parser does not try to tell
//! thoughts from the answer, so a forced call is returned as `tool_calls`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[allow(unused_imports)]
pub(crate) use crate::agentic;

use agentic::{build_agentic_tokenizer_with, build_tiny_model, http_raw};
use rustymetal::Device;
use rustymetal::json::{self, Json};
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use std::net::TcpListener;
use std::sync::mpsc;

const PREFILLED_THINK: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if tools %}<tool_call>{% endif %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

#[test]
fn forced_call_after_a_prefilled_think_is_a_tool_call_with_reasoning_not_split() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server = std::thread::spawn(move || {
        let tok = build_agentic_tokenizer_with(Some(PREFILLED_THINK));
        let model = build_tiny_model(Device::Gpu);
        let cfg = ServeConfig { slots: 1, ctx_size: 2048, default_max_tokens: 96, api_key: Some("test-key".into()), ..ServeConfig::default() };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });
    let handle = ready_rx.recv().unwrap();
    let body = r#"{"messages":[{"role":"user","content":"Check prod"}],"max_tokens":96,"temperature":0.0,
        "reasoning_format":"none",
        "tools":[{"type":"function","function":{"name":"get_status","strict":true,
            "parameters":{"type":"object","properties":{"env":{"const":"prod"}},"required":["env"],"additionalProperties":false}}}],
        "tool_choice":"required","parallel_tool_calls":false}"#;
    let (st, resp) = http_raw(handle.local_addr(), "/v1/chat/completions", body);
    assert_eq!(st, 200, "{resp}");
    let j = json::parse(&resp).unwrap();
    let ch = &j.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(ch.get("finish_reason").and_then(Json::as_str), Some("tool_calls"), "{resp}");
    let calls = ch.get("message").unwrap().get("tool_calls").and_then(Json::as_array).expect("tool_calls");
    assert_eq!(calls[0].get("function").unwrap().get("name").and_then(Json::as_str), Some("get_status"));
    handle.shutdown();
    server.join().unwrap();
}

#[test]
fn reasoning_policy_replays_clean_prefix_or_rehydrates_matching_history() {
    use crate::scripted::{Vocab, rule, scripted_model};
    use rustymetal::serve::chat::render::ReasoningCachePolicy;
    use std::time::Duration;

    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for policy in [
        ReasoningCachePolicy::Excise,
        ReasoningCachePolicy::Rehydrate,
    ] {
        let rehydrate = policy == ReasoningCachePolicy::Rehydrate;
        let template = format!(
            "{{% for m in messages %}}<|im_start|>{{{{ m.role }}}}\n{}{{{{ m.content }}}}<|im_end|>\n{{% endfor %}}\
             {{% if add_generation_prompt %}}<|im_start|>assistant\n<think>{{% endif %}}",
            if rehydrate {
                "{% if m.role == 'assistant' and m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}"
            } else {
                ""
            }
        );
        let vocab = Vocab::new(
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            &[],
            Some(&template),
        );
        let t = |piece| vocab.id(piece);
        let flags = [vec![t("~")], vec![t("Z")]];
        let rules = [
            rule(t("<think>"), t("Z"), &[], &[0]),
            rule(t("<think>"), t("</think>"), &[0], &[]),
            rule(t("Z"), t("</think>"), &[], &[]),
            rule(t("</think>"), t("A"), &[], &[0]),
            rule(t("</think>"), t("B"), &[0, 1], &[]),
            rule(t("</think>"), t("C"), &[0], &[1]),
            rule(t("A"), t("<|im_end|>"), &[], &[]),
            rule(t("B"), t("<|im_end|>"), &[], &[]),
            rule(t("C"), t("<|im_end|>"), &[], &[]),
        ];
        let clean_prefix = vocab
            .tok
            .encode_rendered_chat(
                "<|im_start|>user\noriginal<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n",
            )
            .unwrap()
            .len() as u64;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let model = scripted_model(Device::Cpu, vocab.size, &flags, &rules);
            let config = ServeConfig {
                slots: 2,
                ctx_size: 256,
                default_max_tokens: 8,
                prefill_chunk: 8,
                api_key: Some("test-key".into()),
                reasoning_cache_policy: policy,
                ..ServeConfig::default()
            };
            let (_, result) =
                serve_with_listener(listener, &model, &vocab.tok, config, Some(tx)).unwrap();
            result.unwrap();
        });
        let handle = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        let request = |messages| {
            let body = format!(r#"{{"messages":{messages},"temperature":0,"max_tokens":8}}"#);
            let (status, raw) = http_raw(handle.local_addr(), "/v1/chat/completions", &body);
            assert_eq!(status, 200, "{policy:?}: {raw}");
            json::parse(&raw).unwrap()
        };
        let initial = request(r#"[{"role":"user","content":"original"}]"#);
        let continued = request(
            r#"[{"role":"user","content":"original"},{"role":"assistant","content":"A"},{"role":"user","content":"~"}]"#,
        );
        let changed = request(
            r#"[{"role":"user","content":"modified"},{"role":"assistant","content":"A"},{"role":"user","content":"~"}]"#,
        );
        handle.shutdown();
        server.join().unwrap();

        let message = |response: &Json| {
            response.get("choices").unwrap().as_array().unwrap()[0]
                .get("message")
                .unwrap()
                .clone()
        };
        assert_eq!(
            message(&initial)
                .get("reasoning_content")
                .and_then(Json::as_str),
            Some("Z"),
            "{initial:?}"
        );
        assert_eq!(
            message(&initial).get("content").and_then(Json::as_str),
            Some("A"),
            "{initial:?}"
        );
        let expected = if rehydrate { "B" } else { "C" };
        assert_eq!(
            message(&continued).get("content").and_then(Json::as_str),
            Some(expected),
            "{policy:?}: {continued:?}"
        );
        assert_eq!(
            message(&changed).get("content").and_then(Json::as_str),
            Some("C"),
            "{policy:?}: {changed:?}"
        );
        if !rehydrate {
            let cached = continued
                .get("usage")
                .unwrap()
                .get("prompt_tokens_details")
                .unwrap()
                .get("cached_tokens")
                .and_then(Json::as_u64)
                .unwrap();
            assert!(
                cached >= clean_prefix,
                "excise must cache the visible assistant turn: {cached} < {clean_prefix}"
            );
        }
    }
}

#[test]
fn excise_rehydrates_inside_a_tool_loop_when_a_new_user_would_rewrite_history() {
    use crate::scripted::{TOOLS, Vocab, rule, scripted_model};
    use rustymetal::serve::chat::render::ReasoningCachePolicy;
    use std::time::Duration;

    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // As in Qwen's tool loop, assistant reasoning stays visible until a new user turn.
    const TEMPLATE: &str = concat!(
        "{%- if tools -%}Available tools{{ '\n' }}{%- endif -%}",
        "{%- set ns = namespace(last_user=-1) -%}",
        "{%- for m in messages -%}{%- if m.role == 'user' -%}",
        "{%- set ns.last_user = loop.index0 -%}{%- endif -%}{%- endfor -%}",
        "{%- for m in messages -%}<|im_start|>{{ m.role }}{{ '\n' }}",
        "{%- if m.role == 'assistant' and loop.index0 > ns.last_user -%}",
        "<think>{{ m.reasoning_content or '' }}</think>",
        "{%- endif -%}{{ m.content }}",
        "{%- for c in m.tool_calls -%}<tool_call>{{ c.function.name }}</tool_call>{%- endfor -%}",
        "<|im_end|>{{ '\n' }}{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant{{ '\n' }}<think>{%- endif -%}",
    );
    let call = "\n{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}\n";
    let vocab = Vocab::new(
        &[
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ],
        &[call],
        Some(TEMPLATE),
    );
    let id = |piece| vocab.id(piece);
    let flags = [vec![id("~")]];
    let rules = [
        rule(id("<think>"), id("X"), &[], &[0]),
        rule(id("<think>"), id("</think>"), &[0], &[]),
        rule(id("X"), id("</think>"), &[], &[]),
        rule(id("</think>"), id("<tool_call>"), &[], &[0]),
        rule(id("<tool_call>"), id(call), &[], &[]),
        rule(id(call), id("</tool_call>"), &[], &[]),
        rule(id("</tool_call>"), id("<|im_end|>"), &[], &[]),
        rule(id("</think>"), id("B"), &[0], &[]),
        rule(id("B"), id("<|im_end|>"), &[], &[]),
    ];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let model = scripted_model(Device::Cpu, vocab.size, &flags, &rules);
        let config = ServeConfig {
            slots: 2,
            ctx_size: 1024,
            prefill_chunk: 8,
            api_key: Some("test-key".into()),
            reasoning_cache_policy: ReasoningCachePolicy::Excise,
            ..ServeConfig::default()
        };
        let (_, result) =
            serve_with_listener(listener, &model, &vocab.tok, config, Some(tx)).unwrap();
        result.unwrap();
    });
    let handle = rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let request = |messages: &[Json]| {
        let messages = Json::Array(messages.to_vec()).to_json();
        let body =
            format!(r#"{{"messages":{messages},"tools":{TOOLS},"temperature":0,"max_tokens":10}}"#);
        let (status, raw) = http_raw(handle.local_addr(), "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{raw}");
        json::parse(&raw).unwrap()
    };
    let Json::Array(mut history) = json::parse(concat!(
        r#"[{"role":"user","content":"original"},"#,
        r#"{"role":"assistant","content":"","reasoning_content":"Z","tool_calls":[{"id":"first","type":"function","function":{"name":"shell","arguments":"{\"command\":\"pwd\"}"}}]},"#,
        r#"{"role":"tool","tool_call_id":"first","content":"first result"}]"#,
    )).unwrap() else { panic!("expected history array") };
    let first_response = request(&history);
    let choice = |response: &Json| response.get("choices").unwrap().as_array().unwrap()[0].clone();
    let first = choice(&first_response);
    assert_eq!(
        first.get("finish_reason").and_then(Json::as_str),
        Some("tool_calls"),
        "{first:?}"
    );
    let Json::Object(mut assistant) = first.get("message").unwrap().clone() else {
        panic!("expected assistant object");
    };
    let calls = first
        .get("message")
        .unwrap()
        .get("tool_calls")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0]
            .get("function")
            .unwrap()
            .get("name")
            .and_then(Json::as_str),
        Some("shell")
    );
    let tool_id = calls[0].get("id").unwrap().to_json();
    assert_eq!(
        first
            .get("message")
            .unwrap()
            .get("reasoning_content")
            .and_then(Json::as_str),
        Some("X")
    );
    let explicit = Json::Object(assistant.clone());
    assistant.retain(|(key, _)| key != "reasoning_content");
    let continued_assistant = history.len();
    history.push(Json::Object(assistant));
    history.push(
        json::parse(&format!(
            r#"{{"role":"tool","tool_call_id":{tool_id},"content":"~"}}"#
        ))
        .unwrap(),
    );
    let omitted_trace = request(&history);
    history[continued_assistant] = explicit;
    let explicit_trace = request(&history);
    handle.shutdown();
    server.join().unwrap();

    let prompt_tokens = |response: &Json| {
        response
            .get("usage")
            .unwrap()
            .get("prompt_tokens")
            .and_then(Json::as_u64)
            .unwrap()
    };
    let reused = omitted_trace
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .and_then(Json::as_u64)
        .unwrap();
    // Reuse reaches through the prior prompt, X, the think closer, and the tool opener.
    // The synthetic new-user rewind probe would diverge at the earlier Z block.
    assert_eq!(
        reused,
        prompt_tokens(&first_response) + 3,
        "{omitted_trace:?}"
    );
    assert_eq!(
        prompt_tokens(&omitted_trace),
        prompt_tokens(&explicit_trace)
    );
    let continuation = choice(&omitted_trace);
    assert_eq!(continuation, choice(&explicit_trace));
    assert_eq!(
        continuation
            .get("message")
            .unwrap()
            .get("content")
            .and_then(Json::as_str),
        Some("B")
    );
}
