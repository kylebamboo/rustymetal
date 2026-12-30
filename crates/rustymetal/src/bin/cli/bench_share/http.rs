//! Hardened `/usr/bin/curl` leaderboard submission transport and firewall/proxy/HTTP diagnostics.

use super::{SHARE_ALLOWLIST, ShareError};
use crate::cli::curl;
use std::io::Write;
use std::process::{Command, Stdio};

/// Build hardened `/usr/bin/curl` argv for submitting a signed JSON payload to `rustymetal.org`.
pub fn build_share_curl_args(url: &str) -> Result<Vec<String>, ShareError> {
    let validated = curl::validate_https_url(url, SHARE_ALLOWLIST).map_err(|e| {
        let msg = e.message().strip_prefix("models pull: ").unwrap_or(e.message());
        ShareError::Usage(format!("bench: {msg}"))
    })?;
    let mut args: Vec<String> = curl::base_curl_args().into_iter().map(String::from).collect();
    args.retain(|a| a != "--fail");
    args.extend([
        "--max-time".into(),
        "30".into(),
        "--max-filesize".into(),
        "65536".into(),
        "--user-agent".into(),
        format!("rustymetal/{}", env!("CARGO_PKG_VERSION")),
        "--request".into(),
        "POST".into(),
        "-H".into(),
        "Content-Type: application/json".into(),
        "--data-binary".into(),
        "@-".into(),
        "-w".into(),
        "\n%{http_code}".into(),
        "--".into(),
        validated.url,
    ]);
    Ok(args)
}

/// Format an actionable user-facing warning when `/usr/bin/curl` fails to reach the leaderboard
/// (e.g., outbound firewall like Little Snitch/LuLu, offline DNS, corporate proxy, or TLS interception).
pub fn classify_curl_share_error(exit_code: Option<i32>, stderr: &str) -> String {
    let detail = if stderr.trim().is_empty() {
        "no diagnostic output from curl".to_string()
    } else {
        stderr.trim().to_string()
    };
    match exit_code {
        Some(6) => format!(
            "bench: warning: could not resolve rustymetal.org (offline, DNS failure, or outbound firewall blocking DNS). \
             Your local benchmark results are unaffected; re-run with `--share --dry-run` to inspect the JSON payload locally. \
             (curl exit 6: {detail})"
        ),
        Some(7) => format!(
            "bench: warning: connection to rustymetal.org was refused or blocked (check outbound firewall such as \
             Little Snitch, LuLu, macOS Application Firewall, or corporate proxy). \
             Your local benchmark results are unaffected; re-run with `--share --dry-run` to inspect the JSON payload locally. \
             (curl exit 7: {detail})"
        ),
        Some(28) => format!(
            "bench: warning: upload to rustymetal.org timed out after 30s (outbound firewall may be silently dropping \
             packets or network is unreachable). Your local benchmark results are unaffected; re-run with \
             `--share --dry-run` to inspect the JSON payload locally. (curl exit 28: {detail})"
        ),
        Some(code @ (5 | 56)) => format!(
            "bench: warning: connection to rustymetal.org was reset or blocked by a proxy/firewall \
             (check HTTPS_PROXY or outbound firewall rules). Your local benchmark results are unaffected; \
             re-run with `--share --dry-run` to inspect the JSON payload locally. (curl exit {code}: {detail})"
        ),
        Some(code @ (35 | 51 | 58 | 60 | 77)) => format!(
            "bench: warning: TLS verification to rustymetal.org failed (possible TLS-intercepting proxy, firewall, \
             or incorrect system clock; rustymetal will not bypass certificate verification). \
             Your local benchmark results are unaffected. (curl exit {code}: {detail})"
        ),
        Some(code) => format!(
            "bench: warning: share upload to rustymetal.org failed (curl exit {code}: {detail}). \
             Your local benchmark results are unaffected; re-run with `--share --dry-run` to inspect the JSON payload locally."
        ),
        None => format!(
            "bench: warning: share upload to rustymetal.org terminated by signal ({detail}). \
             Your local benchmark results are unaffected."
        ),
    }
}

/// Format an actionable user-facing message for non-2xx HTTP responses from the leaderboard endpoint.
pub fn format_share_http_error(status: u16, body: &str) -> String {
    let body = body.trim();
    match status {
        403 => format!(
            "bench: warning: leaderboard request was blocked (HTTP 403 — check corporate proxy/firewall or Cloudflare filter). \
             Your local benchmark results are unaffected. Response: {body}"
        ),
        429 => format!(
            "bench: warning: leaderboard rate limit reached (HTTP 429 — max 3 burst / 1 per 12 min per IP). \
             Please try again later; your local benchmark results are unaffected. Response: {body}"
        ),
        413 => format!("bench: leaderboard rejected submission: payload too large (HTTP 413): {body}"),
        500..=599 => format!(
            "bench: warning: leaderboard server is temporarily unavailable (HTTP {status}). \
             Please try again later; your local benchmark results are unaffected. Response: {body}"
        ),
        _ => format!("bench: leaderboard rejected submission (HTTP {status}): {body}"),
    }
}

/// Submit signed `wire_json` over hardened system `curl` to `url` (must be on `rustymetal.org`).
pub fn submit_signed_payload(url: &str, wire_json: &str) -> Result<(u16, String), ShareError> {
    let args = build_share_curl_args(url)?;
    let curl_bin = curl::resolve_curl_bin().map_err(|e| {
        let msg = e.message().strip_prefix("models pull: ").unwrap_or(e.message());
        ShareError::Runtime(format!("bench: {msg}"))
    })?;
    let mut child = Command::new(&curl_bin)
        .args(&args)
        .env_remove("HF_TOKEN")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ShareError::Runtime(format!("bench: failed to spawn {}: {e}", curl_bin.display())))?;

    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(wire_json.as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ShareError::Runtime(format!(
                "bench: failed writing share payload to curl: {e}"
            )));
        }
        drop(stdin);
    }

    let out = child
        .wait_with_output()
        .map_err(|e| ShareError::Runtime(format!("bench: failed waiting on curl: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(ShareError::Runtime(classify_curl_share_error(
            out.status.code(),
            &stderr,
        )));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let (body, code_str) = stdout.rsplit_once('\n').unwrap_or(("", stdout.trim()));
    let status = code_str.trim().parse::<u16>().map_err(|_| {
        ShareError::Runtime(format!(
            "bench: invalid HTTP status from leaderboard: {code_str:?}"
        ))
    })?;
    Ok((status, body.trim().to_string()))
}
