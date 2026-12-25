use super::core::{build_chatml_tokenizer, build_tiny_model};
use crate::tmp_path::TmpPath;
use rustymetal::json::{self, Json};
use rustymetal::lora::{Ia3Config, LoraAdapter, LoraConfig};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::chat::MediaParts;
use rustymetal::serve::http::{HttpRequest, ReadRequestError, read_request_classified, write_read_error};
use rustymetal::serve::media::{MAX_IMAGES_PER_REQUEST, flatten_media, image_bytes_from_url, splice};
use rustymetal::serve::{LoraSpec, ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::vision::media::{MEDIA_BIT, NO_PROJECTOR, start_id};
use rustymetal::{Device, Error};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

const IO_TIMEOUT: Duration = Duration::from_secs(5);
const BODY_LIMIT: usize = 32 << 20;

fn connect(addr: std::net::SocketAddr) -> TcpStream {
    let stream = TcpStream::connect_timeout(&addr, IO_TIMEOUT).unwrap();
    stream.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
    stream.set_write_timeout(Some(IO_TIMEOUT)).unwrap();
    stream
}

fn read_wire_request(
    bytes: &[u8],
) -> (
    std::result::Result<Option<HttpRequest>, ReadRequestError>,
    TcpStream,
    TcpStream,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = connect(listener.local_addr().unwrap());
    let (server, _) = listener.accept().unwrap();
    client.write_all(bytes).unwrap();
    client.shutdown(Shutdown::Write).unwrap();
    (read_request_classified(&server, IO_TIMEOUT, || false), server, client)
}

fn read_response(mut stream: TcpStream) -> (u16, Json) {
    let mut wire = Vec::new();
    stream.read_to_end(&mut wire).unwrap();
    let text = std::str::from_utf8(&wire).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, json::parse(body).unwrap())
}

pub(super) fn assert_error_body(body: &Json, diagnostic: &str) {
    let err = body.get("error").unwrap();
    assert_eq!(err.get("type").and_then(Json::as_str), Some("invalid_request_error"));
    let message = err.get("message").and_then(Json::as_str).unwrap();
    assert!(message.contains(diagnostic), "expected {diagnostic:?}, got {message:?}");
}

fn assert_bad_request(bytes: &[u8], diagnostic: &str) {
    let (result, _, _) = read_wire_request(bytes);
    let err = result.expect_err("malformed HTTP request was accepted");
    assert!(
        matches!(&err, ReadRequestError::BadRequest(msg) if msg.contains(diagnostic)),
        "{err:?}"
    );
}

#[test]
fn http_reader_rejects_malformed_lines_and_incomplete_framing() {
    for (bytes, diagnostic) in [
        (&b"GET /health\r\n\r\n"[..], "missing HTTP version"),
        (
            &b"GET /health HTTP/1.1 extra\r\n\r\n"[..],
            "malformed HTTP request line",
        ),
        (&b"GET /\xff HTTP/1.1\r\n\r\n"[..], "not valid UTF-8"),
        (
            &b"GET /health HTTP/1.1\r\nX-Test: yes\r\n"[..],
            "unexpected EOF in HTTP headers",
        ),
        (
            &b"GET /health HTTP/1.1\r\nmalformed\r\n\r\n"[..],
            "malformed HTTP header",
        ),
        (
            &b"POST / HTTP/1.1\r\nContent-Length: 1\r\ncOnTeNt-LeNgTh: 1\r\n\r\na"[..],
            "duplicate HTTP content-length",
        ),
        (
            &b"POST / HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 2\r\n\r\nxx"[..],
            "duplicate HTTP content-length",
        ),
        (
            &b"POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n"[..],
            "invalid Content-Length",
        ),
        (
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n"[..],
            "conflicting Transfer-Encoding and Content-Length",
        ),
        (&b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\nx"[..], "http body read"),
        (
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\ng\r\n"[..],
            "invalid chunk size",
        ),
        (
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nx"[..],
            "chunked body read",
        ),
        (
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nxjunk\r\n"[..],
            "missing CRLF delimiter",
        ),
        (
            &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n"[..],
            "unexpected EOF in chunked trailers",
        ),
    ] {
        assert_bad_request(bytes, diagnostic);
    }

    assert!(read_wire_request(b"").0.unwrap().is_none());
    let control = b"post /slots/0?action=restore HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\na\0\r\n1\r\nb\r\n0\r\nX-Trailer: complete\r\n\r\n";
    let req = read_wire_request(control).0.unwrap().unwrap();
    assert_eq!(req.method, "POST");
    assert_eq!(req.path, "/slots/0");
    assert_eq!(req.query, "action=restore");
    assert_eq!(req.body, b"a\0b");
}

#[test]
fn http_header_and_body_size_limits_classify_before_dispatch() {
    let header = |len| format!("GET /health HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(len));
    let len = (16 << 10) - "X: \r\n".len();
    let req = read_wire_request(header(len).as_bytes()).0.unwrap().unwrap();
    assert_eq!(req.headers.get("x").unwrap().len(), len);
    assert_bad_request(header(len + 1).as_bytes(), "header line exceeds 16 KiB limit");

    let headers = |count| {
        let mut request = "GET /health HTTP/1.1\r\n".to_string();
        for i in 0..count {
            use std::fmt::Write as _;
            write!(&mut request, "X-{i}: x\r\n").unwrap();
        }
        request.push_str("\r\n");
        request
    };
    assert_eq!(
        read_wire_request(headers(128).as_bytes())
            .0
            .unwrap()
            .unwrap()
            .headers
            .len(),
        128
    );
    assert_bad_request(headers(129).as_bytes(), "exceeds 128-header limit");

    let exact = format!("POST / HTTP/1.1\r\nContent-Length: {BODY_LIMIT}\r\n\r\n");
    assert_bad_request(exact.as_bytes(), "http body read");

    // Only send the headers and initial URI bytes. Admission must reject by length without reading the rest.
    let image_request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{{\"messages\":[{{\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,",
        BODY_LIMIT + 1
    );
    let chunked_request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\n{{\r\n{BODY_LIMIT:x}\r\n"
    );
    for bytes in [image_request.as_bytes(), chunked_request.as_bytes()] {
        let (result, mut server, client) = read_wire_request(bytes);
        let err = result.expect_err("body beyond the size limit was accepted");
        assert!(matches!(&err, ReadRequestError::PayloadTooLarge(msg) if msg.contains("32 MiB")));
        write_read_error(&mut server, &err);
        server.shutdown(Shutdown::Write).unwrap();
        let (status, body) = read_response(client);
        assert_eq!(status, 413);
        assert_error_body(&body, "request body exceeds 32 MiB limit");
    }
}

#[test]
fn image_inputs_reject_external_schemes_and_cap_decoded_parts() {
    for (url, diagnostic) in [
        (" file://fixture.png ", "file:// image URLs are not supported"),
        (
            "http://example.invalid/fixture.png",
            "remote image URLs are not supported",
        ),
        (
            "https://example.invalid/fixture.png",
            "remote image URLs are not supported",
        ),
    ] {
        assert!(
            matches!(
                image_bytes_from_url(url),
                Err(Error::Unsupported(msg)) if msg.contains(diagnostic)
            ),
            "{url}"
        );
    }
    for (url, diagnostic) in [
        ("data:image/png;base64", "Invalid uri-encoded base64"),
        ("data:text/plain;base64,AA==", "Invalid uri format"),
        ("data:image/png,AA==", "uri must be base64 encoded"),
        ("data:image/png;base64,AA!=", "invalid base64 character"),
        ("data:image/png;base64,==", "Invalid base64 value"),
    ] {
        assert!(
            matches!(
                image_bytes_from_url(url),
                Err(Error::InvalidArgument(msg)) if msg.contains(diagnostic)
            ),
            "{url}"
        );
    }
    assert_eq!(image_bytes_from_url("  data:image/png;base64,AP8= ").unwrap(), [0, 255]);
    assert_eq!(image_bytes_from_url("AP8=").unwrap(), [0, 255]);

    let mut media = MediaParts {
        marker: "<media>".into(),
        files: Vec::new(),
    };
    for id in 0..MAX_IMAGES_PER_REQUEST {
        media.push_url("data:image/png;base64,AP8=").unwrap();
        assert_eq!(media.files[id], [0, 255]);
    }
    let before = media.files.clone();
    let err = media.push_url("data:image/png;base64,AQ==").unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(msg) if msg.contains("more than 16 images")));
    assert_eq!(media.files, before);
}

#[test]
fn flatten_and_splice_preserve_tool_blocks_and_prefix_boundaries() {
    let root = json::parse(
        r#"{"model":"tiny","messages":[
        {"role":"user","content":[{"type":"text","text":"a"},{"type":"input_text","text":"b"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
            {"type":"text","text":"c"}]},
        {"role":"user","content":"tail","images":["AQ==","Ag=="]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":[
            {"type":"image","source":{"type":"base64","data":"Aw=="}},{"type":"text","text":"done"}]}]}
    ]}"#,
    )
    .unwrap();
    let flattened = flatten_media(&root, "<media>");
    let expected = json::parse(
        r#"{"model":"tiny","messages":[
        {"role":"user","content":"a\nb<media>c"},
        {"role":"user","content":"<media><media>tail"},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":[
            {"type":"text","text":"<media>"},{"type":"text","text":"done"}]}]}
    ]}"#,
    )
    .unwrap();
    assert_eq!(flattened, expected);

    let pad = 261;
    let original = vec![10, pad, pad, 20];
    let ids = [
        vec![start_id(1), MEDIA_BIT | 1, MEDIA_BIT | 2],
        vec![start_id(2), MEDIA_BIT | 1],
    ];
    for wrong_ids in [&ids[..1], &[]] {
        let mut tokens = original.clone();
        let (mut a, mut b) = (1, 3);
        let err = splice(&mut tokens, pad, wrong_ids, &mut [&mut a, &mut b]).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(msg) if msg.contains("2 image placeholder tokens")));
        assert_eq!(tokens, original);
        assert_eq!((a, b), (1, 3));
    }
    let mut tokens = vec![pad];
    let mut mark = 1;
    assert!(splice(&mut tokens, pad, &ids, &mut [&mut mark]).is_err());
    assert_eq!((tokens, mark), (vec![pad], 1));

    let mut tokens = original;
    let (mut at_first, mut at_second, mut after, mut end) = (1, 2, 3, 4);
    splice(
        &mut tokens,
        pad,
        &ids,
        &mut [&mut at_first, &mut at_second, &mut after, &mut end],
    )
    .unwrap();
    assert_eq!(
        tokens,
        [
            10,
            start_id(1),
            MEDIA_BIT | 1,
            MEDIA_BIT | 2,
            start_id(2),
            MEDIA_BIT | 1,
            20
        ]
    );
    assert_eq!((at_first, at_second, after, end), (1, 4, 6, 7));
}

pub(super) struct TestServer {
    pub(super) handle: ShutdownHandle,
    thread: Option<JoinHandle<()>>,
}

impl TestServer {
    pub(super) fn start(model: LlamaModel, config: ServeConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = thread::spawn(move || {
            let tok = build_chatml_tokenizer();
            let (_, result) = serve_with_listener(listener, &model, &tok, config, Some(tx)).unwrap();
            result.unwrap();
        });
        let handle = rx.recv_timeout(IO_TIMEOUT).unwrap();
        Self {
            handle,
            thread: Some(thread),
        }
    }

    pub(super) fn request(&self, method: &str, path: &str, body: &[u8]) -> (u16, Json) {
        let mut stream = connect(self.handle.local_addr());
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
        stream.write_all(body).unwrap();
        read_response(stream)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(thread) = self.thread.take() {
            let result = thread.join();
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }
}

#[test]
fn lora_update_rejections_preserve_both_global_adapter_scales() {
    let model = build_tiny_model(Device::Cpu);
    let root = TmpPath::dir("rmx_serve_boundaries", "adapters");
    let additive = root.join("additive");
    let ia3 = root.join("nonadditive");
    LoraAdapter::new(&model, LoraConfig::default())
        .unwrap()
        .save(&additive)
        .unwrap();
    LoraAdapter::new_ia3(&model, Ia3Config::default())
        .unwrap()
        .save(&ia3)
        .unwrap();
    let config = ServeConfig {
        slots: 1,
        ctx_size: 128,
        lora: vec![
            LoraSpec {
                path: additive.to_str().unwrap().into(),
                scale: 0.5,
            },
            LoraSpec {
                path: ia3.to_str().unwrap().into(),
                scale: 0.0,
            },
        ],
        ..ServeConfig::default()
    };
    let server = TestServer::start(model, config);
    let get = || {
        let (status, body) = server.request("GET", "/lora-adapters", b"");
        assert_eq!(status, 200);
        body
    };
    let before = get();
    assert_scales(&before, [0.5, 0.0]);
    for (input, diagnostic) in [
        (&br#"{}"#[..], "must be an array"),
        (&br#"[null]"#[..], "needs an integer"),
        (&br#"[{"id":0,"scale":0.25},{"id":-1}]"#[..], "needs an integer"),
        (&br#"[{"id":0,"scale":0.25},{"id":2}]"#[..], "unknown LoRA adapter id 2"),
        (
            &br#"[{"id":0,"scale":0.25},{"id":18446744073709551615}]"#[..],
            "unknown LoRA adapter id",
        ),
        (&br#"[{"id":0,"scale":"1"}]"#[..], "scale\" must be a finite number"),
        (&br#"[{"id":0,"scale":3.5e38}]"#[..], "scale\" must be a finite number"),
        (&br#"[{"id":0,"scale":-3.5e38}]"#[..], "scale\" must be a finite number"),
        (&br#"[{"id":0,"scale":1e400}]"#[..], "scale\" must be a finite number"),
        (&br#"[{"id":0,"scale":NaN}]"#[..], "invalid JSON"),
        (&br#"[{"id":1,"scale":0.5}]"#[..], "can only be active alone at scale 1"),
        (
            &br#"[{"id":0,"scale":0.25},{"id":1,"scale":1}]"#[..],
            "can only be active alone at scale 1",
        ),
        (&b"[\xff]"[..], "request body is not valid UTF-8"),
    ] {
        let (status, body) = server.request("POST", "/lora-adapters", input);
        assert_eq!(status, 400, "{body:?}");
        assert_error_body(&body, diagnostic);
        assert_eq!(get(), before);
    }
    for (valid, scales) in [
        (br#"[{"id":1,"scale":null}]"#.as_slice(), [0.0, 1.0]),
        (br#"[{"id":0,"scale":-0.25}]"#.as_slice(), [-0.25, 0.0]),
        (b"[]".as_slice(), [0.0, 0.0]),
    ] {
        let (status, body) = server.request("POST", "/v1/lora-adapters", valid);
        assert_eq!(status, 200, "{body:?}");
        assert_eq!(body.get("success").and_then(Json::as_bool), Some(true));
        assert_scales(&get(), scales);
    }
}

fn assert_scales(body: &Json, expected: [f64; 2]) {
    let adapters = body.as_array().unwrap();
    assert_eq!(adapters.len(), expected.len());
    for (id, (item, scale)) in adapters.iter().zip(expected).enumerate() {
        assert_eq!(item.get("id").and_then(Json::as_u64), Some(id as u64));
        assert_eq!(item.get("scale").and_then(Json::as_f64), Some(scale));
    }
}

#[test]
fn anthropic_rejects_malformed_blocks_and_tool_requests_then_accepts_retry() {
    let config = ServeConfig {
        slots: 1,
        ctx_size: 256,
        ..ServeConfig::default()
    };
    let server = TestServer::start(build_tiny_model(Device::Cpu), config);
    let path = "/v1/messages/count_tokens";
    for (body, diagnostic) in [
        (
            r#"{"messages":[{"role":"user","content":[]}]}"#,
            "content array must not be empty",
        ),
        (
            r#"{"system":[{"type":"image","source":{}}],"messages":[{"role":"user","content":"hi"}]}"#,
            "unsupported system block type",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"é"},{"type":"unknown"}]}]}"#,
            "unsupported Anthropic content block type",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"tool_result","content":[{"type":"image","source":{}}]}]}]}"#,
            NO_PROJECTOR,
        ),
        (
            r#"{"messages":[{"role":"assistant","content":[{"type":"tool_use","name":"demo","input":{"x":1,"x":2}}]}]}"#,
            "duplicate key",
        ),
        (
            r#"{"messages":[{"role":"assistant","content":[{"type":"tool_use","name":"demo","input":{"x":}}]}]}"#,
            "invalid JSON",
        ),
        (
            r#"{"tools":[{"name":"demo","strict":true,"input_schema":[]}],"messages":[{"role":"user","content":"hi"}]}"#,
            "schema node must be an object or boolean",
        ),
        (
            r#"{"tools":[{"name":"demo"}],"tool_choice":{"type":"tool","name":"missing"},"messages":[{"role":"user","content":"hi"}]}"#,
            "is not declared in",
        ),
    ] {
        let (status, parsed) = server.request("POST", path, body.as_bytes());
        assert_eq!(status, 400, "{parsed:?}");
        assert_eq!(parsed.get("type").and_then(Json::as_str), Some("error"));
        assert_error_body(&parsed, diagnostic);
    }

    let valid = br#"{"messages":[{"role":"user","content":"call demo"},
        {"role":"assistant","content":[{"type":"tool_use","id":"call_0","name":"demo","input":{"x":1}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":"done"}]}]}"#;
    let (status, parsed) = server.request("POST", path, valid);
    assert_eq!(status, 200, "{parsed:?}");
    let count = parsed.get("input_tokens").and_then(Json::as_u64).unwrap();
    assert!((1..=256).contains(&count));
    assert_eq!(server.request("POST", path, valid), (200, parsed));
}
