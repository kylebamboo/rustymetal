use super::{ServeConfig, http, ingress, media, wire};
use crate::json::{self, Json};
use crate::{Device, Error, ExecMode, Result, T1Thresholds, T1ThresholdsGuard, active_t1_thresholds};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::Duration;

fn loopback_pair() -> std::io::Result<(TcpStream, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let client = TcpStream::connect(addr)?;
    let (server, _) = listener.accept()?;
    let timeout = Some(Duration::from_secs(2));
    client.set_read_timeout(timeout)?;
    client.set_write_timeout(timeout)?;
    server.set_read_timeout(timeout)?;
    server.set_write_timeout(timeout)?;
    Ok((server, client))
}

fn read_http_response(mut client: TcpStream) -> std::io::Result<(u16, String, Json)> {
    let mut raw = String::new();
    client.read_to_string(&mut raw)?;
    let Some((head, body)) = raw.split_once("\r\n\r\n") else {
        panic!("missing HTTP header separator in {raw:?}");
    };
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|tok| tok.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("malformed HTTP status line in {head:?}"));
    let parsed = json::parse(body).unwrap_or_else(|e| panic!("invalid JSON body {body:?}: {e:?}"));
    Ok((status, head.to_string(), parsed))
}

#[test]
fn single_model_t1_configuration_rejects_oob_and_scopes_bypasses() -> Result<()> {
    let mut cfg = ServeConfig {
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 4, ..T1Thresholds::DEFAULT },
        ..Default::default()
    };
    assert!(matches!(
        cfg.validate(),
        Err(Error::InvalidArgument(msg)) if msg == "eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]"
    ));
    cfg.t1_thresholds.t1_gemm_min_m = 12;
    cfg.validate()?;
    let outer = T1Thresholds { t1_gemm_min_m: 16, ..T1Thresholds::DEFAULT };
    let _outer = T1ThresholdsGuard::new(outer)?;
    for (no_tune_profile, exec_mode, device, want) in [
        (false, ExecMode::Fast, Device::Gpu, cfg.t1_thresholds),
        (true, ExecMode::Fast, Device::Gpu, T1Thresholds::DEFAULT),
        (false, ExecMode::Exact, Device::Gpu, T1Thresholds::DEFAULT),
        (false, ExecMode::Fast, Device::Cpu, T1Thresholds::DEFAULT),
    ] {
        cfg.no_tune_profile = no_tune_profile;
        {
            let _guard = cfg.t1_guard(exec_mode, device)?;
            assert_eq!(active_t1_thresholds(), want);
        }
        assert_eq!(active_t1_thresholds(), outer);
    }
    Ok(())
}

#[test]
fn messages_route_constants_and_wire_envelopes_match_baseline() -> std::io::Result<()> {
    assert_eq!(wire::MESSAGES_V1, "/v1/messages");
    assert_eq!(wire::MESSAGES_ALIAS, "/messages");

    // 1. Lane classification: canonical + alias POST go to Generation; count_tokens, unknown, and
    //    non-POST methods stay on Control.
    for (method, path, want) in [
        ("POST", "/v1/messages", ingress::Lane::Generation),
        ("POST", "/messages", ingress::Lane::Generation),
        ("POST", "/v1/messages/count_tokens", ingress::Lane::Control),
        ("POST", "/messages/count_tokens", ingress::Lane::Control),
        ("POST", "/v1/messages/unknown", ingress::Lane::Control),
        ("POST", "/messages/unknown", ingress::Lane::Control),
        ("GET", "/v1/messages", ingress::Lane::Control),
        ("GET", "/messages", ingress::Lane::Control),
        ("PUT", "/v1/messages", ingress::Lane::Control),
        ("OPTIONS", "/v1/messages", ingress::Lane::Control),
        ("OPTIONS", "/messages", ingress::Lane::Control),
    ] {
        assert_eq!(ingress::classify_decoder_lane(method, path), want, "{method} {path}");
    }

    // 2. Overloaded (429) and shutdown (503) envelopes: only canonical + alias use Anthropic
    //    envelope; count_tokens and unknown routes preserve OpenAI envelope.
    for (path, expect_anthropic) in [
        ("/v1/messages", true),
        ("/messages", true),
        ("/v1/messages/count_tokens", false),
        ("/messages/count_tokens", false),
        ("/v1/messages/unknown", false),
        ("/messages/unknown", false),
    ] {
        let (mut server, client) = loopback_pair()?;
        ingress::write_lane_full_429(&mut server, path, "server generation queue is full");
        drop(server);
        let (code, head, body) = read_http_response(client)?;
        assert_eq!(code, 429, "429 {path}");
        assert!(head.contains("Retry-After: 1"), "429 Retry-After {path}: {head}");
        if expect_anthropic {
            assert_eq!(body.get("type").and_then(Json::as_str), Some("error"), "429 {path}: {body:?}");
            assert_eq!(
                body.get("error").and_then(|e| e.get("type")).and_then(Json::as_str),
                Some("rate_limit_error"),
                "429 {path}: {body:?}"
            );
            assert!(body.get("error").and_then(|e| e.get("code")).is_none(), "429 {path}: {body:?}");
        } else {
            assert!(body.get("type").is_none(), "429 {path}: {body:?}");
            assert_eq!(body.get("error").and_then(|e| e.get("code")).and_then(Json::as_u64), Some(429));
        }

        let (mut server, client) = loopback_pair()?;
        ingress::write_shutdown_503(&mut server, path);
        drop(server);
        let (code, _head, body) = read_http_response(client)?;
        assert_eq!(code, 503, "503 {path}");
        if expect_anthropic {
            assert_eq!(body.get("type").and_then(Json::as_str), Some("error"), "503 {path}: {body:?}");
            assert_eq!(
                body.get("error").and_then(|e| e.get("type")).and_then(Json::as_str),
                Some("server_error"),
                "503 {path}: {body:?}"
            );
            assert_eq!(
                body.get("error").and_then(|e| e.get("message")).and_then(Json::as_str),
                Some("server is shutting down")
            );
        } else {
            assert!(body.get("type").is_none(), "503 {path}: {body:?}");
            assert_eq!(body.get("error").and_then(|e| e.get("code")).and_then(Json::as_u64), Some(503));
        }
    }

    // 3. HTTP ingress Anthropic-envelope detection (including 413 PayloadTooLarge path).
    for (method, path, want_anthropic) in [
        ("POST", "/v1/messages", true),
        ("POST", "/messages", true),
        ("POST", "/v1/messages/count_tokens", true),
        ("POST", "/messages/count_tokens", true),
        ("GET", "/v1/messages", false),
        ("GET", "/messages", false),
        ("POST", "/v1/messages/unknown", false),
        ("POST", "/messages/unknown", false),
    ] {
        let (server, mut client) = loopback_pair()?;
        write!(
            client,
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 33554433\r\n\r\n"
        )?;
        client.shutdown(Shutdown::Write)?;
        let mut is_anthropic = false;
        let res = http::read_request_for_ingress(&server, Duration::from_secs(2), || false, &mut is_anthropic);
        assert!(matches!(res, Err(http::ReadRequestError::PayloadTooLarge(_))), "{method} {path}: {res:?}");
        assert_eq!(is_anthropic, want_anthropic, "anthropic flag for {method} {path}");
    }

    // 4. Encoded video refusal preserves Anthropic envelope for messages + count_tokens only.
    let video_body = br#"{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"video/mp4","data":"AAAA"}}]}]}"#;
    for (method, path, expect_refused, expect_anthropic) in [
        ("POST", "/v1/messages", true, true),
        ("POST", "/messages", true, true),
        ("POST", "/v1/messages/count_tokens", true, true),
        ("POST", "/messages/count_tokens", true, true),
        ("POST", "/v1/chat/completions", true, false),
        ("POST", "/v1/messages/unknown", false, false),
        ("GET", "/v1/messages", false, false),
    ] {
        let (mut server, client) = loopback_pair()?;
        let req = http::HttpRequest {
            method: method.into(),
            path: path.into(),
            query: String::new(),
            headers: HashMap::new(),
            body: video_body.to_vec(),
        };
        let refused = media::refuse_video_outside_embeddings(&mut server, &req);
        drop(server);
        assert_eq!(refused, expect_refused, "video refusal for {method} {path}");
        if expect_refused {
            let (code, _, body) = read_http_response(client)?;
            assert_eq!(code, 400, "video refusal status for {method} {path}");
            assert_eq!(
                body.get("type").and_then(Json::as_str),
                if expect_anthropic { Some("error") } else { None },
                "video refusal envelope for {method} {path}: {body:?}"
            );
            assert_eq!(
                body.get("error").and_then(|e| e.get("message")).and_then(Json::as_str),
                Some(media::VIDEO_SLOT_ERROR)
            );
        }
    }

    Ok(())
}
