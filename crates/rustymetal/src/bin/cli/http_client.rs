//! Minimal std-only HTTP/1.1 `TcpStream` client for local `rustymetal serve` polling
//! (`/health`, `/props`, `/slots`, `/metrics`), plus a Prometheus text exposition parser.

use std::fmt;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Default connect / read / write timeout for loopback status polls.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);
/// Hard cap on response bytes read from a single status endpoint (4 MiB).
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Parsed HTTP/1.1 response from a local `serve` endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

/// Errors from the std `TcpStream` HTTP/1.1 client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpError {
    InvalidInput(String),
    Connect(String),
    Io(String),
    InvalidResponse(String),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HttpError::InvalidInput(m)
            | HttpError::Connect(m)
            | HttpError::Io(m)
            | HttpError::InvalidResponse(m) => f.write_str(m),
        }
    }
}

fn has_ctrl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn format_host_header(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Format an HTTP/1.1 `GET` request with optional `Authorization: Bearer <api_key>`.
pub fn format_get_request(
    host: &str,
    port: u16,
    path: &str,
    api_key: Option<&str>,
) -> Result<String, HttpError> {
    if host.is_empty() || has_ctrl(host) || host.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(HttpError::InvalidInput(format!("invalid host {host:?}")));
    }
    if !path.starts_with('/') || has_ctrl(path) || path.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(HttpError::InvalidInput(format!("invalid request path {path:?}")));
    }
    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: {}\r\nAccept: application/json, text/plain\r\nConnection: close\r\n",
        format_host_header(host, port)
    );
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        if has_ctrl(key) {
            return Err(HttpError::InvalidInput(
                "api_key contains forbidden control characters".into(),
            ));
        }
        req.push_str("Authorization: Bearer ");
        req.push_str(key);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    Ok(req)
}

fn resolve_first_addr(host: &str, port: u16) -> Result<SocketAddr, HttpError> {
    let target = format_host_header(host, port);
    let mut addrs = target
        .to_socket_addrs()
        .map_err(|e| HttpError::Connect(format!("resolve {target}: {e}")))?;
    addrs
        .next()
        .ok_or_else(|| HttpError::Connect(format!("no socket addresses resolved for {target}")))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, HttpError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err(HttpError::InvalidResponse(
                "truncated chunked transfer encoding header".into(),
            ));
        };
        let line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .map_err(|_| HttpError::InvalidResponse("invalid UTF-8 in chunk size".into()))?;
        let hex = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16)
            .map_err(|_| HttpError::InvalidResponse(format!("invalid chunk size {hex:?}")))?;
        pos += rel_end + 2;
        if size == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(size) > MAX_RESPONSE_BYTES {
            return Err(HttpError::InvalidResponse(
                "chunked response exceeded maximum size".into(),
            ));
        }
        if pos.saturating_add(size + 2) > raw.len() {
            return Err(HttpError::InvalidResponse(
                "truncated chunked response body".into(),
            ));
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        if &raw[pos + size..pos + size + 2] != b"\r\n" {
            return Err(HttpError::InvalidResponse(
                "missing CRLF after chunk payload".into(),
            ));
        }
        pos += size + 2;
    }
    Err(HttpError::InvalidResponse(
        "chunked transfer ended without zero terminator".into(),
    ))
}

/// Parse raw HTTP/1.1 response bytes into an [`HttpResponse`].
pub fn parse_http_response(raw: &[u8]) -> Result<HttpResponse, HttpError> {
    let Some(hdr_end) = find_header_end(raw) else {
        return Err(HttpError::InvalidResponse(
            "incomplete HTTP response headers".into(),
        ));
    };
    let head_str = std::str::from_utf8(&raw[..hdr_end - 4])
        .map_err(|_| HttpError::InvalidResponse("non-UTF-8 HTTP response headers".into()))?;
    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(HttpError::InvalidResponse("missing HTTP status line".into()));
    };
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/1.") {
        return Err(HttpError::InvalidResponse(format!(
            "unsupported HTTP status line {status_line:?}"
        )));
    }
    let status = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            HttpError::InvalidResponse(format!("invalid HTTP status code in {status_line:?}"))
        })?;

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let name = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if name == "content-length" {
                content_length = val.parse::<usize>().ok();
            } else if name == "transfer-encoding"
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((name, val));
        }
    }

    let body_slice = &raw[hdr_end..];
    let body_bytes = if is_chunked {
        decode_chunked_body(body_slice)?
    } else if let Some(len) = content_length {
        if len > MAX_RESPONSE_BYTES {
            return Err(HttpError::InvalidResponse(
                "HTTP response body exceeds maximum size".into(),
            ));
        }
        let end = len.min(body_slice.len());
        body_slice[..end].to_vec()
    } else {
        body_slice.to_vec()
    };

    let body = String::from_utf8(body_bytes)
        .map_err(|_| HttpError::InvalidResponse("non-UTF-8 HTTP response body".into()))?;
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

/// Perform a synchronous HTTP/1.1 `GET` to `host:port` over `std::net::TcpStream`.
pub fn get(
    host: &str,
    port: u16,
    path: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<HttpResponse, HttpError> {
    let req = format_get_request(host, port, path, api_key)?;
    let addr = resolve_first_addr(host, port)?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| HttpError::Connect(format!("connect {host}:{port}: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| HttpError::Io(format!("write {path}: {e}")))?;
    let _ = stream.flush();

    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_RESPONSE_BYTES + MAX_HEADER_BYTES {
                    return Err(HttpError::InvalidResponse(
                        "HTTP response exceeded maximum size".into(),
                    ));
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) && find_header_end(&raw).is_some() =>
            {
                break;
            }
            Err(e) => return Err(HttpError::Io(format!("read {path}: {e}"))),
        }
    }
    parse_http_response(&raw)
}

/// Parse unlabeled scalar lines from a Prometheus text exposition body (`name value`).
pub fn parse_prometheus_metrics(body: &str) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(metric) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        if let Ok(val) = val_str.parse::<f64>()
            && val.is_finite()
        {
            out.push((metric.to_string(), val));
        }
    }
    out
}

/// Look up the first matching Prometheus metric by exact name (without labels).
pub fn find_metric(metrics: &[(String, f64)], name: &str) -> Option<f64> {
    metrics.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
}
