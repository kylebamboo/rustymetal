//! Live Slice 2 history, tool audio, and discovery checks.

use super::audio_fixture::{b64_bytes, build_tiny_causal, http_req};
use super::http_audio_apis::fixture::{
    MESSAGES, RESPONSES, Server, assert_error, audio, audio_url, config, model, output_text,
    request, success,
};
use rustymetal::Device;
use rustymetal::audio::encode_pcm16_wav_16k;
use rustymetal::json::{Json, parse};

const INVALID: &str = "invalid_request_error";
const COUNT_ERROR: &str = "audio input is not supported on token-count endpoints";

#[test]
fn responses_audio_history_branches_and_full_replay() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "history");
    let server = Server::start(model(Device::Cpu, &dir, false), config(128));
    let wav = b64_bytes(&encode_pcm16_wav_16k(&[0.125; 1280]));
    let clip = audio(&wav);
    let text = r#"{"type":"text","text":"hello"}"#;
    let first = request(
        RESPONSES,
        &format!("{clip},{text}"),
        r#","store":true,"cache_prompt":false"#,
    );
    let saved = success(&server, RESPONSES, &first);
    let id = saved.get("id").and_then(Json::as_str).unwrap();
    let follow = |extra: &str| {
        format!(
            r#"{{"input":"world","previous_response_id":"{id}","max_output_tokens":4,"temperature":0,"cache_prompt":false{extra}}}"#
        )
    };

    assert_error(
        &server,
        "/v1/responses/input_tokens",
        &follow(""),
        INVALID,
        COUNT_ERROR,
    );
    for extra in ["", r#","store":null"#] {
        assert_error(
            &server,
            RESPONSES,
            &follow(extra),
            INVALID,
            "audio input on /v1/responses requires explicit store:true or store:false",
        );
    }
    assert_error(
        &server,
        RESPONSES,
        &follow(r#","store":"false""#),
        INVALID,
        "\"store\" must be a boolean",
    );
    assert_error(
        &server,
        RESPONSES,
        &follow(r#","store":false,"kv_spill_escalate_exact":true"#),
        INVALID,
        "audio input cannot be combined with kv_spill_escalate_exact",
    );

    let child = success(&server, RESPONSES, &follow(r#","store":true"#));
    let sibling = success(&server, RESPONSES, &follow(r#","store":false"#));
    let mut items = parse(&first)
        .unwrap()
        .get("input")
        .and_then(Json::as_array)
        .unwrap()
        .to_vec();
    items.extend_from_slice(saved.get("output").and_then(Json::as_array).unwrap());
    items.push(parse(r#"{"role":"user","content":"world"}"#).unwrap());
    let direct = success(
        &server,
        RESPONSES,
        &format!(
            r#"{{"input":{},"store":false,"max_output_tokens":4,"temperature":0,"cache_prompt":false}}"#,
            Json::Array(items).to_json(),
        ),
    );
    for response in [&child, &sibling] {
        assert_eq!(
            output_text(RESPONSES, response),
            output_text(RESPONSES, &direct)
        );
        assert_eq!(response.get("usage"), direct.get("usage"));
    }
    for (response, status) in [(&child, 400), (&sibling, 404)] {
        let child_id = response.get("id").and_then(Json::as_str).unwrap();
        let req = format!(r#"{{"input":"world","previous_response_id":"{child_id}"}}"#);
        let (got, body) = http_req(server.0, "POST", "/v1/responses/input_tokens", &req);
        assert_eq!(got, status, "{body}");
    }
    let four = [&clip; 4]
        .into_iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(",");
    let fifth = format!(
        r#"{{"input":[{{"type":"function_call_output","call_id":"c","output":[{four}]}}],"store":false,"previous_response_id":"{id}"}}"#
    );
    assert_error(
        &server,
        RESPONSES,
        &fifth,
        INVALID,
        "invalid argument: 5 audio clips in one request (at most 4)",
    );
}

#[test]
fn messages_tool_audio_render_order_and_cache_breakpoints() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "tools");
    let a = b64_bytes(&encode_pcm16_wav_16k(&[0.125; 960]));
    let b = b64_bytes(&encode_pcm16_wav_16k(&[0.5; 960]));
    let nested = audio_url(&b, "audio/x-wav");
    let top = audio(&a);
    let support = r#"{"role":"assistant","content":[{"type":"tool_use","id":"call","name":"record","input":{}}]}"#;
    let message = |tool_first: bool, cache_at: &str, extra: &str| {
        let leaf = if cache_at == "leaf" {
            nested.strip_suffix('}').unwrap().to_owned()
                + r#","cache_control":{"type":"ephemeral"}}"#
        } else {
            nested.clone()
        };
        let outer = if cache_at == "outer" {
            r#","cache_control":{"type":"ephemeral"}"#
        } else {
            ""
        };
        let tool = format!(
            r#"{{"type":"tool_result","tool_use_id":"call","is_error":true,"content":[{leaf},{{"type":"text","text":"hello"}}]{outer}}}"#
        );
        let parts = if tool_first {
            format!("{tool},{top}")
        } else {
            format!("{top},{tool}")
        };
        format!(
            r#"{{"messages":[{support},{{"role":"user","content":[{parts}]}}],"max_tokens":4,"temperature":0{extra}}}"#
        )
    };
    for jinja in [false, true] {
        let mut cfg = config(128);
        cfg.jinja = jinja;
        let server = Server::start(model(Device::Cpu, &dir, false), cfg);
        let with_leaf = success(&server, MESSAGES, &message(false, "leaf", ""));
        let with_outer = success(&server, MESSAGES, &message(true, "outer", ""));
        assert_eq!(
            output_text(MESSAGES, &with_leaf),
            output_text(MESSAGES, &with_outer)
        );
        let (code, body) = http_req(
            server.0,
            "POST",
            MESSAGES,
            &message(false, "outer", r#","stream":true"#),
        );
        assert_eq!(code, 200, "{body}");
        assert_eq!(
            body.lines()
                .filter(|line| *line == "event: message_stop")
                .count(),
            1
        );
        assert_error(
            &server,
            "/v1/messages/count_tokens",
            &message(false, "outer", ""),
            INVALID,
            COUNT_ERROR,
        );
        assert_error(
            &server,
            MESSAGES,
            &message(false, "outer", r#","kv_spill_escalate_exact":true"#),
            INVALID,
            "audio input cannot be combined with kv_spill_escalate_exact",
        );
    }
}

#[test]
fn jinja_fails_when_template_drops_duplicates_or_reverses_media() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "jinja_order");
    let normal = audio(&b64_bytes(&encode_pcm16_wav_16k(&[0.25; 960])));
    // NaN PCM would fail later if a mismatched template were allowed through.
    let nan = audio(&b64_bytes(&super::audio_fixture::encode_f32_wav_16k(
        960,
        f32::NAN,
    )));
    let nested = format!(r#"{{"type":"tool_result","tool_use_id":"call","content":[{nan}]}}"#);
    let parts = format!("{normal},{nested}");
    for template in [
        "{{ messages[1].content }} assistant",
        "{{ messages[0].content }}{{ messages[0].content }}{{ messages[1].content }} assistant",
        "{{ messages[1].content }}{{ messages[0].content }} assistant",
    ] {
        let mut cfg = config(128);
        cfg.chat_template = Some(template.into());
        let server = Server::start(model(Device::Cpu, &dir, false), cfg);
        assert_error(
            &server,
            MESSAGES,
            &request(MESSAGES, &parts, ""),
            INVALID,
            "audio placeholders do not match rendered clip order",
        );
    }
}

#[test]
fn props_exposes_attached_projectors() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "props");
    for (model, vision, audio) in [
        (build_tiny_causal(Device::Cpu, Some(128)), false, false),
        (model(Device::Cpu, &dir, false), false, true),
        (model(Device::Cpu, &dir, true), true, true),
    ] {
        let server = Server::start(model, config(128));
        let (code, body) = http_req(server.0, "GET", "/props", "");
        assert_eq!(code, 200, "{body}");
        let props = parse(&body).unwrap();
        let modalities = props.get("modalities").unwrap();
        assert_eq!(modalities.get("audio").and_then(Json::as_bool), Some(audio));
        assert_eq!(
            modalities.get("vision").and_then(Json::as_bool),
            Some(vision)
        );
    }
}
