use super::*;

/// Images are collected in rendering order: a tool result's image (its tool message comes
/// first) before the message's own image.
#[test]
fn images_in_tool_results_come_first_in_rendering_order() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aG8="}},
            {"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{"type":"base64","data":"aGk="}}]},
            {"type":"text","text":"q"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let mut m = crate::serve::chat::MediaParts { marker: "<M>".into(), files: Vec::new() };
    let (msgs, _, _, _) = parse_anthropic_messages(&root, ToolFamily::QwenJson, Some(&mut m), None).unwrap_or_default();
    assert_eq!(m.files, vec![b"hi".to_vec(), b"ho".to_vec()]);
    assert_eq!(msgs.iter().map(|c| c.content.as_str()).collect::<Vec<_>>(), vec!["<M>", "<M>q"]);
    let e = parse_anthropic_messages(&root, ToolFamily::QwenJson, None, None).err().map(|e| e.2).unwrap_or_default();
    assert!(e.contains("image input is not supported"), "{e}");
}

/// Kimi call ids number every call of the conversation, and a tool result names the call it answers
/// (not `functions.tool:0`) when the history has three `tool_use` blocks.
#[test]
fn kimi_history_ids_run_over_the_conversation() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"get_time","input":{}},{"type":"tool_use","id":"b","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"one"},{"type":"tool_result","tool_use_id":"b","content":"two"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"get_weather","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"three"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, extras, _, _) = parse_anthropic_messages(&root, ToolFamily::Kimi, None, None).unwrap_or_default();
    let out = super::super::tools::apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, ToolFamily::Kimi);
    let all: String = out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("|");
    for want in ["functions.get_time:0<", "functions.get_time:1<", "functions.get_weather:2<", "## Return of functions.get_time:0\none", "## Return of functions.get_time:1\ntwo", "## Return of functions.get_weather:2\nthree"] {
        assert!(all.contains(want), "{want} missing in {all}");
    }
}

/// The history's call count is the numbering the prompt got: every `tool_use` block counts, whatever the
/// message's role (the base of the ids of the new turn's Kimi calls), and a call-free history counts 0.
#[test]
fn history_calls_are_the_calls_the_prompt_numbers() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"go"},{"type":"tool_use","id":"u","name":"f","input":{}}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"f","input":{}},{"type":"tool_use","id":"b","name":"f","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"x"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, _, _, calls) = parse_anthropic_messages(&root, ToolFamily::Kimi, None, None).unwrap_or_default();
    assert_eq!(calls, 3);
    assert_eq!(crate::serve::chat::history_call_count(&root), calls, "the two counts agree");
    assert!(msgs[1].content.contains("functions.f:2"), "{}", msgs[1].content);
    let none = crate::json::parse(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap_or(Json::Null);
    assert_eq!(parse_anthropic_messages(&none, ToolFamily::Kimi, None, None).map(|p| p.3).unwrap_or(9), 0);
}

/// An Anthropic request with tool history but no declared `tools` renders its tool results through the family
/// wrapper (the calls are rendered in the family's syntax whether or not tools are declared, so a result left raw
/// would not match them), and the history renders exactly as it does when the tools are declared: a conversation's
/// prompt prefix does not change when a later request drops or adds `tools` (prefix cache reuse).
#[test]
fn tool_history_without_declared_tools_renders_through_the_family() {
    use crate::serve::tools::{apply_tools_to_messages, format::render_result};
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"noon"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let def = ToolDef { name: "get_time".into(), description: String::new(), parameters: Json::Null, strict: false };
    let families = [ToolFamily::QwenJson, ToolFamily::Qwen4Xml, ToolFamily::Kimi, ToolFamily::Harmony, ToolFamily::Mistral { args_tag: true }, ToolFamily::Generic];
    for family in families {
        let (msgs, extras, _, calls) = parse_anthropic_messages(&root, family, None, None).unwrap_or_default();
        assert_eq!(calls, 1);
        let extras = Json::Array(extras);
        let bare = apply_tools_to_messages(&msgs, Some(&extras), &[], &ToolChoice::Auto, family);
        let call_id = (family == ToolFamily::Kimi).then_some("functions.get_time:0");
        let (role, content) = render_result(family, "get_time", call_id, "noon");
        let result = bare.iter().find(|m| m.content == content).unwrap_or_else(|| panic!("{family:?}: the result is not wrapped: {bare:?}"));
        assert_eq!(result.role, role, "{family:?}");
        // declaring the tool only adds its declaration block: the history messages are the same
        let declared = apply_tools_to_messages(&msgs, Some(&extras), std::slice::from_ref(&def), &ToolChoice::Auto, family);
        let history = |v: &[ChatMessage]| v.iter().filter(|m| m.role != "system").map(|m| (m.role.clone(), m.content.clone())).collect::<Vec<_>>();
        assert_eq!(history(&bare), history(&declared), "{family:?}");
    }
}

/// A message's `tool_use` blocks render as one call section (Kimi's `<|tool_calls_section_begin|>`, DeepSeek's
/// calls block, Mistral v3's JSON array) exactly as the OpenAI path renders the same message's `tool_calls`, and
/// the ids of Kimi's calls keep counting across messages.
#[test]
fn a_messages_tool_use_blocks_render_as_one_section_like_openai_tool_calls() {
    use crate::serve::tools::apply_tools_to_messages;
    let anth = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"get_time","input":{}},{"type":"tool_use","id":"b","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"1"},{"type":"tool_result","tool_use_id":"b","content":"2"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"get_weather","input":{}}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let openai = crate::json::parse(
        r#"[{"role":"user","content":"go"},
            {"role":"assistant","content":"ok","tool_calls":[{"id":"a","function":{"name":"get_time","arguments":"{}"}},{"id":"b","function":{"name":"get_time","arguments":"{\"tz\":\"CET\"}"}}]},
            {"role":"tool","tool_call_id":"a","content":"1"},{"role":"tool","tool_call_id":"b","content":"2"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c","function":{"name":"get_weather","arguments":"{}"}}]}]"#,
    )
    .unwrap_or(Json::Null);
    let flat: Vec<ChatMessage> = openai
        .as_array()
        .unwrap_or(&[])
        .iter()
        .map(|m| ChatMessage {
            role: m.get("role").and_then(Json::as_str).unwrap_or("").into(),
            content: m.get("content").and_then(Json::as_str).unwrap_or("").into(),
            reasoning: String::new(),
            cache_prefix_bytes: None,
        })
        .collect();
    for family in [ToolFamily::Kimi, ToolFamily::DeepSeek, ToolFamily::Mistral { args_tag: false }, ToolFamily::Mistral { args_tag: true }, ToolFamily::QwenJson, ToolFamily::Harmony] {
        let (msgs, extras, _, calls) = parse_anthropic_messages(&anth, family, None, None).unwrap_or_default();
        assert_eq!(calls, 3, "{family:?}");
        let a = apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, family);
        let o = apply_tools_to_messages(&flat, Some(&openai), &[], &ToolChoice::Auto, family);
        let view = |v: &[ChatMessage]| v.iter().map(|m| (m.role.clone(), m.content.clone())).collect::<Vec<_>>();
        assert_eq!(view(&a), view(&o), "{family:?}");
    }
    let (msgs, _, _, _) = parse_anthropic_messages(&anth, ToolFamily::Kimi, None, None).unwrap_or_default();
    assert_eq!(msgs[1].content.matches("<|tool_calls_section_begin|>").count(), 1, "{}", msgs[1].content);
    assert!(msgs[1].content.contains("functions.get_time:1<"), "{}", msgs[1].content);
}

/// Block order survives: the call section sits where the first `tool_use` was, later text follows it, and a cache
/// breakpoint on that text moves with it. A `tool_use` without an `id` pairs with the next result that names no known
/// call, by position; with duplicate ids the first call wins.
#[test]
fn tool_use_keeps_block_order_and_id_less_calls_pair_by_position() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"before"},{"type":"tool_use","id":"a","name":"f","input":{}},{"type":"text","text":"after","cache_control":{"type":"ephemeral"}},{"type":"tool_use","id":"b","name":"g","input":{}}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, _, _, calls) = parse_anthropic_messages(&root, ToolFamily::Kimi, None, None).unwrap_or_default();
    assert_eq!(calls, 2);
    let c = &msgs[1].content;
    let (sec, after, end) = (c.find("<|tool_calls_section_begin|>"), c.find("after"), c.find("<|tool_calls_section_end|>"));
    assert!(c.starts_with("before\n") && sec < end && end < after && c.matches("<|tool_calls_section_begin|>").count() == 1, "{c}");
    assert!(c.contains("functions.f:0") && c.contains("functions.g:1") && c.ends_with("after"), "{c}");
    assert_eq!(msgs[1].cache_prefix_bytes, Some(c.len()), "the breakpoint follows the text it was on");
    // no ids: results pair by position; duplicate ids: the first call wins
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","name":"f","input":{}},{"type":"tool_use","name":"g","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","content":"one"},{"type":"tool_result","content":"two"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"d","name":"h","input":{}},{"type":"tool_use","id":"d","name":"i","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"d","content":"three"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, extras, _, _) = parse_anthropic_messages(&root, ToolFamily::Kimi, None, None).unwrap_or_default();
    let out = crate::serve::tools::apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, ToolFamily::Kimi);
    let all: String = out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("|");
    for want in ["## Return of functions.f:0\none", "## Return of functions.g:1\ntwo", "## Return of functions.h:2\nthree"] {
        assert!(all.contains(want), "{want} missing in {all}");
    }
}

#[test]
fn ephemeral_tool_cache_control_and_creation_usage() {
    let root = crate::json::parse(r#"{
        "tools":[{"name":"f","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"f","input":{},"cache_control":{"type":"ephemeral"}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok","cache_control":{"type":"ephemeral"}}]}]
    }"#).unwrap();
    assert_eq!(parse_anthropic_tools(&root, false).unwrap().0[0].name, "f");
    let (messages, _, _, calls) = parse_anthropic_messages(&root, ToolFamily::QwenJson, None, None).unwrap();
    assert_eq!(calls, 1);
    assert_eq!(messages.len(), 2);
    assert_eq!(cache_creation_tokens(true, 20, 12), 8);
    assert_eq!(cache_creation_tokens(true, 20, 20), 0);
    assert_eq!(cache_creation_tokens(false, 20, 0), 0);
}

#[test]
fn audio_cache_breakpoint_survives_jinja_flattening() {
    let tok = Tokenizer::from_json(&crate::json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
            "vocab":{"[UNK]":0,"user":1,"one":2,"audio":3,"two":4,"three":5,"assistant":6,"zero":7,"four":8}}
    }"###).unwrap()).unwrap();
    let render = crate::serve::chat::ChatRenderConfig::build(
        &tok, false, true,
        Some("{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %}{% if add_generation_prompt %} assistant{% endif %}"),
        None,
    ).unwrap();
    let ephemeral = r#","cache_control":{"type":"ephemeral"}"#;
    for (implicit_cache, text_cache, audio_cache, expected) in [
        (ephemeral, "", "", 2),
        ("", ephemeral, "", 3),
        ("", "", ephemeral, 4),
    ] {
        let root = crate::json::parse(&format!(r#"{{"messages":[{{"role":"user","content":[
            {{"text":"zero"{implicit_cache}}},
            {{"type":"text","text":"one"{text_cache}}},
            {{"type":"input_audio","data":"YQ==","format":"WaV"{audio_cache}}},
            {{"type":"text","text":"two"}},{{"type":0,"text":"three"}},{{"type":"text","text":"four"}}
        ]}}]}}"#)).unwrap();
        let mut audio = crate::serve::chat::AudioParts { marker: " audio ".into(), files: Vec::new() };
        let (msgs, extras, _, history_calls) = parse_anthropic_messages(&root, ToolFamily::Generic, None, Some(&mut audio)).unwrap();
        assert_eq!(msgs[0].content, "zero\none audio two\nthree\nfour");
        let flat = crate::serve::media::flatten_media_anthropic_audio(&root, None, &audio.marker);
        let enc = render.encode_anthropic_request(
            &tok, &flat, &msgs, &Json::Array(extras), &[], &ToolChoice::Auto, ToolFamily::Generic, false, history_calls,
        ).unwrap();
        assert_eq!(enc.tokens, vec![1, 7, 2, 3, 4, 5, 8, 6]);
        assert_eq!(enc.cache_control_prefix_len, Some(expected));
    }
}

#[test]
fn audio_history_tool_breakpoints_follow_rendered_order() {
    use crate::serve::media::{flatten_tagged_media, tags::MediaTags};
    let tok = Tokenizer::from_json(&crate::json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
          "vocab":{"[UNK]":0,"user":1,"tool":2,"audio":3,"tail":4,"assistant":5,
                   "user:":6,"<tool_response>":7,"</tool_response>":8,"assistant:":9}}
    }"###).unwrap()).unwrap();
    let ephemeral = r#","cache_control":{"type":"ephemeral"}"#;
    for (leading, nested, enclosing) in [("", ephemeral, ""), ("", "", ephemeral), (ephemeral, "", "")] {
        let root = crate::json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"tail"{ephemeral}}},{{"role":"user","content":[
            {{"type":"input_audio","data":"Yg==","format":"wav"}},
            {{"type":"tool_result","tool_use_id":"a","content":[
                {{"type":"text","text":""{leading}}},
                {{"type":"input_audio","data":"YQ==","format":"wav"{nested}}},
                {{"type":"text","text":"tail"}}]{enclosing}}}
        ]}}]}}"#)).unwrap();
        for jinja in [false, true] {
            let render = crate::serve::chat::ChatRenderConfig::build(
                &tok, false, jinja,
                Some("{% for m in messages %}{{ m.role }} {{ m.content }}\n{% endfor %}{% if add_generation_prompt %} assistant{% endif %}"),
                None,
            ).unwrap();
            let tags = MediaTags::new(&root, true, None, "audio ", jinja).unwrap();
            let (msgs, extras, _, history_calls) =
                parse::parse_messages(&root, ToolFamily::Generic, None, None, Some(&tags)).unwrap();
            let flat = flatten_tagged_media(&root, None, "audio ", true, &tags);
            let enc = render.encode_anthropic_media(
                &tok, &flat, &msgs, &Json::Array(extras), &[], &ToolChoice::Auto, ToolFamily::Generic,
                false, history_calls, Some(&tags), &crate::serve::AdapterSetKey::default(),
            ).unwrap();
            let mut expected = if jinja { vec![1, 4] } else { vec![6, 4] };
            expected.extend(match (jinja, leading.is_empty(), enclosing.is_empty()) {
                (true, false, _) => vec![2],
                (true, true, true) => vec![2, 3],
                (true, true, false) => vec![2, 3, 4],
                (false, false, _) => vec![6, 7],
                (false, true, true) => vec![6, 7, 3],
                (false, true, false) => vec![6, 7, 3, 4, 8],
            });
            assert_eq!(enc.cache_control_prefix_len, Some(expected.len()), "jinja={jinja} leading={leading} enclosing={enclosing}");
            assert_eq!(&enc.tokens[..expected.len()], expected, "jinja={jinja} enclosing={enclosing}");
        }
    }
}

#[test]
fn tagged_audio_requires_clean_jinja_prompt_and_clean_prefix_renders() {
    use crate::serve::media::{flatten_tagged_media, tags::MediaTags};
    let tok = Tokenizer::from_json(&crate::json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
                 "vocab":{"[UNK]":0,"clean":1,"tagged":2,"user":3,"audio":4,"tail":5}}
    }"###).unwrap()).unwrap();
    let root = crate::json::parse(r#"{"messages":[{"role":"user","content":[
        {"type":"tool_result","tool_use_id":"call","cache_control":{},"content":[
            {"type":"input_audio","format":"wav","data":"YQ=="}]},
        {"type":"text","text":"tail"}
    ]}]}"#).unwrap();
    let tags = MediaTags::new(&root, true, None, "audio ", true).unwrap();
    let (msgs, extras, _, calls) =
        parse::parse_messages(&root, ToolFamily::Generic, None, None, Some(&tags)).unwrap();
    let flat = flatten_tagged_media(&root, None, "audio ", true, &tags);
    let render = |condition: &str| {
        let template = format!(
            "{{% for m in messages %}}{{% if m.content|length > 50 {condition} %}}tagged \
             {{% else %}}clean {{% endif %}}{{{{ m.content }}}} {{% endfor %}}"
        );
        let cfg = crate::serve::chat::ChatRenderConfig::build(&tok, false, true, Some(&template), None).unwrap();
        cfg.encode_anthropic_media(
            &tok, &flat, &msgs, &Json::Array(extras.clone()), &[], &ToolChoice::Auto,
            ToolFamily::Generic, false, calls, Some(&tags), &crate::serve::AdapterSetKey::default(),
        )
    };
    let err = render("").err().unwrap();
    assert_eq!(
        crate::serve::media::tags::render_error(err).2,
        "audio placeholders do not match rendered clip order"
    );
    let enc = render("and not add_generation_prompt").unwrap();
    assert_eq!(enc.tokens, [1, 4, 1, 5]);
    assert_eq!(enc.cache_control_prefix_len, Some(2));
}

#[test]
fn tool_audio_error_status_changes_builtin_and_polyfilled_framing() {
    use crate::serve::media::{flatten_tagged_media, tags::MediaTags};
    let tok = Tokenizer::from_json(&crate::json::parse(r###"{
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
                 "vocab":{"[UNK]":0,"Tool":1,"execution":2,"failed.":3,"audio":4}}
    }"###).unwrap()).unwrap();
    let tools = crate::json::parse(r#"{"tools":[{"name":"record","input_schema":{"type":"object"}}]}"#).unwrap();
    let (tools, choice) = parse_anthropic_tools(&tools, false).unwrap();
    for jinja in [false, true] {
        let cfg = crate::serve::chat::ChatRenderConfig::build(
            &tok, false, jinja, Some("{% for m in messages %}{{ m.content }}\n{% endfor %}"), None,
        ).unwrap();
        let encode = |is_error: bool| {
            let root = crate::json::parse(&format!(r#"{{"messages":[{{"role":"user","content":[
                {{"type":"tool_result","tool_use_id":"call","is_error":{is_error},"content":[
                    {{"type":"input_audio","format":"wav","data":"YQ=="}}]}}
            ]}}]}}"#)).unwrap();
            let tags = MediaTags::new(&root, true, None, "audio ", jinja).unwrap();
            let (msgs, extras, _, calls) =
                parse::parse_messages(&root, ToolFamily::Generic, None, None, Some(&tags)).unwrap();
            let flat = flatten_tagged_media(&root, None, "audio ", true, &tags);
            cfg.encode_anthropic_media(
                &tok, &flat, &msgs, &Json::Array(extras), &tools, &choice,
                ToolFamily::Generic, false, calls, Some(&tags), &crate::serve::AdapterSetKey::default(),
            ).unwrap().tokens
        };
        let error = encode(true);
        let success = encode(false);
        assert!(error.windows(4).any(|w| w == [1, 2, 3, 4]), "{error:?}");
        assert!(!success.windows(3).any(|w| w == [1, 2, 3]), "{success:?}");
    }
}

#[test]
fn audio_history_rehydrates_only_media_free_assistant_prefixes() {
    use crate::serve::chat::{self, ChatRenderConfig, render::ReasoningCachePolicy};
    use crate::serve::media::{flatten_tagged_media, tags::MediaTags};
    let tok = Tokenizer::from_json(&crate::json::parse(r###"{
        "added_tokens":[{"id":10,"content":"<|im_start|>","special":true},
          {"id":11,"content":"<|im_end|>","special":true},
          {"id":12,"content":"<think>","special":true},
          {"id":13,"content":"</think>","special":true}],
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
          "vocab":{"[UNK]":0,"user":1,"assistant":2,"recall":3,"foreign":4,"audio":5,
                   "question":6,"answer":7,"second":8,"tail":9}}
    }"###).unwrap()).unwrap();
    let template = concat!(
        "{% for m in messages %}{{ m.role }} ",
        "{% if m.reasoning_content %}{{ m.reasoning_content }} {% endif %}{{ m.content }} ",
        "{% endfor %}assistant ",
    );
    for jinja in [false, true] {
        let mut cfg = ChatRenderConfig::build(&tok, false, jinja, Some(template), None).unwrap();
        cfg.reasoning_policy = ReasoningCachePolicy::Rehydrate;
        let encode = |root: &Json, tags: Option<&MediaTags<'_>>| {
            let msgs = if let Some(tags) = tags {
                chat::parse_messages_tagged(root, None, tags)
            } else {
                chat::parse_messages(root)
            }.unwrap();
            let flat = tags.map(|t| flatten_tagged_media(root, None, "audio ", false, t));
            cfg.encode_openai_media(
                &tok, flat.as_ref().unwrap_or(root), &msgs, &[], &ToolChoice::Auto,
                ToolFamily::Generic, false, tags, &crate::serve::AdapterSetKey::default(),
            ).unwrap()
        };
        let text = |history: &str| crate::json::parse(&format!(r#"{{"messages":[{history}]}}"#)).unwrap();
        let first = r#"{"role":"user","content":"question"}"#;
        let mut turn = encode(&text(first), None).reasoning_turn.unwrap();
        turn.observe("recall", "answer", false);
        turn.remember(&[]);

        // Make a cached text-only turn with the same placeholder prompt and visible reply.
        // A lookup after the real WAV would retrieve that unrelated trace without the cutoff.
        let prior = r#"{"role":"assistant","content":"answer","reasoning_content":"recall"}"#;
        let placeholder = r#"{"role":"user","content":"audio "}"#;
        let mut turn = encode(&text(&format!("{first},{prior},{placeholder}")), None).reasoning_turn.unwrap();
        turn.observe("foreign", "second", false);
        turn.remember(&[]);
        let trailing = r#"{"role":"assistant","content":"second"},{"role":"user","content":"tail"}"#;
        let contaminated = encode(&text(&format!("{first},{prior},{placeholder},{trailing}")), None);
        assert!(contaminated.tokens.contains(&4), "fixture must seed the placeholder collision");

        for base64 in ["YQ==", "Yg=="] {
            let root = text(&format!(r#"{first},{{"role":"assistant","content":"answer"}},
                {{"role":"user","content":[{{"type":"input_audio","data":"{base64}","format":"wav"}}]}},
                {trailing}"#));
            let tags = MediaTags::new(&root, false, None, "audio ", jinja).unwrap();
            let encoded = encode(&root, Some(&tags));
            assert!(encoded.tokens.contains(&3), "pre-media trace must rehydrate");
            assert!(!encoded.tokens.contains(&4), "placeholder-only trace must not rehydrate");
            assert!(encoded.reasoning_turn.is_none());
        }
    }
}
