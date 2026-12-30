//! Hardened `/usr/bin/curl` wrapper for zero-crate HTTPS downloads.
//!
//! Security invariants:
//! - Absolute `/usr/bin/curl` with `-q` as arg 1 (ignores `~/.curlrc`).
//! - `--proto =https --proto-redir =https --tlsv1.2 --no-netrc --fail --silent --show-error --connect-timeout 15 --max-redirs 0`.
//! - Never uses `--location` or `--location-trusted`; resolves `<= 5` redirects manually in Rust,
//!   re-validating every hop host against `DOWNLOAD_ALLOWLIST` (no `@`, `\`, or IP literals).
//! - `HF_TOKEN` is validated against control/quote chars, stripped from child env, and piped via
//!   `--config -` stdin ONLY to `huggingface.co` / `hf.co`.
//! - `.part` and target files are guarded via `symlink_metadata` + `O_NOFOLLOW` (`0x0100`), hashed
//!   in full via streaming `Sha256::update_file` (1 MiB chunks), unlinked on SHA-256 mismatch, and
//!   committed via `sync_all()` + atomic `fs::rename`.

use kernels::metal::sys::fs::{OpenNofollowOptions, create_dir_private, is_nofollow_err};
use rustymetal::sha256::Sha256;
use std::fs;
use std::io::Write;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const CURL_BIN: &str = "/usr/bin/curl";
pub const MAX_REDIRECT_HOPS: usize = 5;

const NULL_SINK: &str = if cfg!(windows) { "NUL" } else { "/dev/null" };

/// Pure resolver for the hardened system `curl` executable path.
///
/// On Unix, always returns `/usr/bin/curl`. On Windows, resolves `<System32>\curl.exe` from an
/// absolute system directory (`GetSystemDirectoryW`) and verifies it exists as a regular
/// non-reparse file, failing with an explicit platform diagnostic when absent.
pub fn resolve_curl_bin_from<F>(
    windows: bool,
    system_dir: Option<&Path>,
    mut is_regular_file: F,
) -> Result<PathBuf, CurlError>
where
    F: FnMut(&Path) -> bool,
{
    if !windows {
        return Ok(PathBuf::from(CURL_BIN));
    }
    let Some(sys_dir) = system_dir.filter(|p| !p.as_os_str().is_empty() && p.is_absolute()) else {
        return Err(CurlError::Runtime(
            "models pull: cannot locate Windows System32 curl.exe (GetSystemDirectoryW failed)"
                .into(),
        ));
    };
    let path = sys_dir.join("curl.exe");
    if !is_regular_file(&path) {
        return Err(CurlError::Runtime(format!(
            "models pull: required Windows curl binary not found at {}",
            path.display()
        )));
    }
    Ok(path)
}

/// Resolve the absolute hardened system `curl` executable for live invocations.
pub fn resolve_curl_bin() -> Result<PathBuf, CurlError> {
    let sys_dir = kernels::metal::sys::system_directory();
    resolve_curl_bin_from(cfg!(windows), sys_dir.as_deref(), |p| {
        fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
    })
}

/// Resolved curl path displayed in dry-run plan output (matches [`resolve_curl_bin`]).
pub fn resolve_curl_bin_for_plan() -> String {
    match resolve_curl_bin() {
        Ok(p) => p.display().to_string(),
        Err(_) if cfg!(windows) => kernels::metal::sys::system_directory()
            .map(|d| d.join("curl.exe").display().to_string())
            .unwrap_or_else(|| "curl.exe".to_string()),
        Err(_) => CURL_BIN.to_string(),
    }
}

pub const DOWNLOAD_ALLOWLIST: &[&str] = &[
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cas-bridge.xethub.hf.co",
];

pub const HF_AUTH_HOSTS: &[&str] = &["huggingface.co", "hf.co"];

/// Structured error distinguishing exit-code-2 safety refusals from exit-code-1 runtime failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CurlError {
    /// Safety policy refusal (exit code 2).
    Refused(String),
    /// Runtime / transport / SHA-256 mismatch error (exit code 1).
    Runtime(String),
}

impl CurlError {
    pub fn exit_code(&self) -> i32 {
        match self {
            CurlError::Refused(_) => 2,
            CurlError::Runtime(_) => 1,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            CurlError::Refused(m) | CurlError::Runtime(m) => m,
        }
    }
}

impl std::fmt::Display for CurlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// Validated HTTPS URL with extracted lowercase ASCII host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedUrl {
    pub url: String,
    pub host: String,
}

/// Outcome of one `--head --max-redirs 0` redirect probe hop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeResponse {
    pub status_code: u16,
    pub redirect_url: Option<String>,
}

/// Final validated URL after resolving `<= MAX_REDIRECT_HOPS` redirects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub final_url: String,
    pub final_host: String,
    pub hops: usize,
}

/// Verified committed download metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedDownload {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

fn refused_host(host: &str) -> CurlError {
    CurlError::Refused(format!(
        "models pull: REFUSED: host '{host}' is not in the HTTPS allowlist"
    ))
}

fn refused_token() -> CurlError {
    CurlError::Refused(
        "models pull: REFUSED: HF_TOKEN contains forbidden control/quote chars".to_string(),
    )
}

fn refused_path(path: &str) -> CurlError {
    CurlError::Refused(format!(
        "models pull: REFUSED: unsafe path or symlink at '{path}'"
    ))
}

fn is_ip_literal(host: &str) -> bool {
    if host.starts_with('[') || host.ends_with(']') || host.contains(':') {
        return true;
    }
    if host.parse::<Ipv4Addr>().is_ok() {
        return true;
    }
    // Reject decimal/octal/hex numeric-only hostnames (e.g. `2130706433`, `0x7f000001`).
    if host.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if let Some(hex) = host.strip_prefix("0x").or_else(|| host.strip_prefix("0X"))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return true;
    }
    false
}

/// Validate that `url` uses `https://`, contains no userinfo (`@`), backslashes, IP literals,
/// or control characters, and targets a host in `allowlist`.
pub fn validate_https_url(url: &str, allowlist: &[&str]) -> Result<ValidatedUrl, CurlError> {
    if url.is_empty()
        || url
            .bytes()
            .any(|b| b < 0x20 || b == 0x7f || b.is_ascii_whitespace())
    {
        return Err(refused_host(url));
    }
    let Some(rest) = url.strip_prefix("https://") else {
        let display_host = url
            .split("://")
            .nth(1)
            .and_then(|after| after.split(['/', '?', '#']).next())
            .filter(|s| !s.is_empty())
            .unwrap_or(url);
        return Err(refused_host(display_host));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(refused_host(authority));
    }
    let host_raw = if authority.starts_with('[') {
        return Err(refused_host(authority));
    } else if let Some((h, port_str)) = authority.split_once(':') {
        if port_str != "443" {
            return Err(refused_host(authority));
        }
        h
    } else {
        authority
    };
    if host_raw.is_empty() || is_ip_literal(host_raw) {
        return Err(refused_host(host_raw));
    }
    let host = host_raw.to_ascii_lowercase();
    if !allowlist.contains(&host.as_str()) {
        return Err(refused_host(&host));
    }
    Ok(ValidatedUrl {
        url: url.to_string(),
        host,
    })
}

/// Validate `HF_TOKEN` against forbidden control or curl-config quote/escape characters.
pub fn validate_hf_token(token: &str) -> Result<(), CurlError> {
    if token
        .bytes()
        .any(|b| b < 0x20 || b == 0x7f || b == b'"' || b == b'\\')
    {
        return Err(refused_token());
    }
    Ok(())
}

/// True only for primary Hugging Face hosts where `HF_TOKEN` is permitted.
pub fn should_send_hf_token(host: &str) -> bool {
    HF_AUTH_HOSTS.contains(&host)
}

/// Build the `--config -` stdin payload for `host`, validating `token` even if `host` does not
/// receive auth so poisoned tokens always fail closed.
pub fn build_auth_stdin_config(
    host: &str,
    token: Option<&str>,
) -> Result<Option<String>, CurlError> {
    let Some(tok) = token.filter(|t| !t.is_empty()) else {
        return Ok(None);
    };
    validate_hf_token(tok)?;
    if should_send_hf_token(host) {
        Ok(Some(format!("header = \"Authorization: Bearer {tok}\"\n")))
    } else {
        Ok(None)
    }
}

/// Validate a single-component filename (no traversal, separators, NUL, colon, or control chars).
pub fn validate_safe_filename(name: &str) -> Result<(), CurlError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains("..")
        || name
            .bytes()
            .any(|b| b < 0x20 || b == 0x7f || matches!(b, b'/' | b'\\' | b':' | b'\0'))
    {
        return Err(refused_path(name));
    }
    Ok(())
}

/// Extract and validate the target filename from an HTTPS URL path.
pub fn filename_from_url(url: &str) -> Result<String, CurlError> {
    let without_query = url.split(['?', '#']).next().unwrap_or(url);
    let last = without_query.rsplit('/').next().unwrap_or("");
    validate_safe_filename(last)?;
    Ok(last.to_string())
}

/// Base hardened `/usr/bin/curl` arguments (`-q` MUST be arg 1).
pub fn base_curl_args() -> Vec<&'static str> {
    vec![
        "-q",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--no-netrc",
        "--fail",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "15",
        "--max-redirs",
        "0",
    ]
}

/// Build argv for a single redirect-probing `HEAD` request (never includes secret headers).
pub fn head_probe_args(url: &str, use_stdin_config: bool) -> Vec<String> {
    let mut args: Vec<String> = base_curl_args().into_iter().map(String::from).collect();
    args.extend([
        "--head".into(),
        "--output".into(),
        NULL_SINK.into(),
        "-w".into(),
        "%{http_code}\n%{redirect_url}\n".into(),
    ]);
    if use_stdin_config {
        args.push("--config".into());
        args.push("-".into());
    }
    args.push("--".into());
    args.push(url.to_string());
    args
}

/// Build argv for downloading the final redirect-resolved URL to `part_path`.
pub fn download_args(
    url: &str,
    part_path: &Path,
    resume: bool,
    use_stdin_config: bool,
) -> Vec<String> {
    let mut args: Vec<String> = base_curl_args().into_iter().map(String::from).collect();
    if resume {
        args.push("--continue-at".into());
        args.push("-".into());
    }
    args.push("--output".into());
    args.push(part_path.display().to_string());
    if use_stdin_config {
        args.push("--config".into());
        args.push("-".into());
    }
    args.push("--".into());
    args.push(url.to_string());
    args
}

/// Parse `%{http_code}\n%{redirect_url}\n` output from `--head`.
pub fn parse_probe_output(stdout: &str) -> Result<ProbeResponse, CurlError> {
    let mut lines = stdout.lines();
    let code_line = lines
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| CurlError::Runtime("models pull: empty curl probe response".into()))?;
    let status_code = code_line.parse::<u16>().map_err(|_| {
        CurlError::Runtime(format!("models pull: invalid HTTP status {code_line:?}"))
    })?;
    let redirect_url = lines
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    Ok(ProbeResponse {
        status_code,
        redirect_url,
    })
}

/// Resolve up to `MAX_REDIRECT_HOPS` redirects manually using caller-supplied probe callback,
/// enforcing `allowlist` on every hop.
pub fn resolve_redirects_with<F>(
    initial_url: &str,
    allowlist: &[&str],
    mut probe: F,
) -> Result<ResolvedTarget, CurlError>
where
    F: FnMut(&str, &str) -> Result<ProbeResponse, CurlError>,
{
    let mut current = validate_https_url(initial_url, allowlist)?;
    for hop in 0..=MAX_REDIRECT_HOPS {
        let resp = probe(&current.url, &current.host)?;
        if matches!(resp.status_code, 301 | 302 | 303 | 307 | 308) {
            if hop == MAX_REDIRECT_HOPS {
                return Err(CurlError::Runtime(format!(
                    "models pull: too many redirects (limit {MAX_REDIRECT_HOPS})"
                )));
            }
            let Some(raw_next) = resp.redirect_url else {
                return Err(CurlError::Runtime(format!(
                    "models pull: redirect {} missing Location header",
                    resp.status_code
                )));
            };
            let next_url = if raw_next.starts_with('/') {
                format!("https://{}{raw_next}", current.host)
            } else {
                raw_next
            };
            current = validate_https_url(&next_url, allowlist)?;
            continue;
        }
        if (200..=299).contains(&resp.status_code) {
            return Ok(ResolvedTarget {
                final_url: current.url,
                final_host: current.host,
                hops: hop,
            });
        }
        return Err(CurlError::Runtime(format!(
            "models pull: HTTP {} for {}",
            resp.status_code, current.url
        )));
    }
    Err(CurlError::Runtime(format!(
        "models pull: too many redirects (limit {MAX_REDIRECT_HOPS})"
    )))
}

fn run_curl_command(args: &[String], stdin_cfg: Option<&str>) -> Result<String, CurlError> {
    let curl_bin = resolve_curl_bin()?;
    let mut cmd = Command::new(&curl_bin);
    cmd.args(args)
        .env_remove("HF_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_cfg.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().map_err(|e| {
        CurlError::Runtime(format!(
            "models pull: failed to spawn {}: {e}",
            curl_bin.display()
        ))
    })?;
    if let Some(cfg) = stdin_cfg {
        let Some(mut stdin) = child.stdin.take() else {
            return Err(CurlError::Runtime(
                "models pull: missing curl stdin pipe".into(),
            ));
        };
        if let Err(e) = stdin.write_all(cfg.as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(CurlError::Runtime(format!(
                "models pull: failed writing curl config stdin: {e}"
            )));
        }
        drop(stdin);
    }
    let out = child.wait_with_output().map_err(|e| {
        CurlError::Runtime(format!("models pull: failed waiting on curl: {e}"))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("curl exited with {}", out.status)
        } else {
            stderr
        };
        return Err(CurlError::Runtime(format!("models pull: {detail}")));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Ensure destination directory exists (creating with `0o700`) and is not a symlink.
pub fn ensure_safe_dir(dir: &Path) -> Result<(), CurlError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(refused_path(&dir.display().to_string()));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => create_dir_private(dir, true)
            .map_err(|err| {
                CurlError::Runtime(format!("models pull: cannot create {}: {err}", dir.display()))
            }),
        Err(e) => Err(CurlError::Runtime(format!(
            "models pull: cannot stat {}: {e}",
            dir.display()
        ))),
    }
}

/// Refuse symlinks or non-regular files at `path`. Returns `Ok(true)` if a regular file exists.
pub fn guard_non_symlink(path: &Path) -> Result<bool, CurlError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(refused_path(&path.display().to_string()));
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(CurlError::Runtime(format!(
            "models pull: cannot stat {}: {e}",
            path.display()
        ))),
    }
}

/// Open `part_path` with `O_NOFOLLOW` (`0x0100`), refusing symlinks atomically.
pub fn open_part_nofollow(part_path: &Path, create: bool) -> Result<fs::File, CurlError> {
    guard_non_symlink(part_path)?;
    OpenNofollowOptions::new()
        .read(true)
        .write(true)
        .create(create)
        .mode(0o600)
        .open(part_path)
        .map_err(|e| {
            if is_nofollow_err(&e) {
                refused_path(&part_path.display().to_string())
            } else {
                CurlError::Runtime(format!(
                    "models pull: cannot open {}: {e}",
                    part_path.display()
                ))
            }
        })
}

/// Hash the full `.part` file via streaming `Sha256::update_reader` on the already-open
/// `O_NOFOLLOW` descriptor, unlink on mismatch, or `sync_all()` + atomic `rename` on match.
pub fn verify_and_commit_part(
    part_path: &Path,
    final_path: &Path,
    filename: &str,
    expected_sha256: Option<&str>,
) -> Result<VerifiedDownload, CurlError> {
    guard_non_symlink(final_path)?;
    let mut part_file = open_part_nofollow(part_path, false)?;

    let mut hasher = Sha256::new();
    let bytes = hasher
        .update_reader(&mut part_file)
        .map_err(|e| CurlError::Runtime(format!("models pull: failed hashing {filename}: {e}")))?;
    let got = hasher.finalize_hex();

    if let Some(exp_raw) = expected_sha256 {
        let exp = exp_raw.to_ascii_lowercase();
        if got != exp {
            drop(part_file);
            let _ = fs::remove_file(part_path);
            return Err(CurlError::Runtime(format!(
                "models pull: ERROR: sha256 mismatch for {filename} (expected {exp}, got {got}); removed partial file"
            )));
        }
    }

    part_file.sync_all().map_err(|e| {
        CurlError::Runtime(format!(
            "models pull: sync_all failed for {}: {e}",
            part_path.display()
        ))
    })?;
    drop(part_file);

    guard_non_symlink(final_path)?;
    fs::rename(part_path, final_path).map_err(|e| {
        CurlError::Runtime(format!(
            "models pull: rename {} -> {} failed: {e}",
            part_path.display(),
            final_path.display()
        ))
    })?;

    Ok(VerifiedDownload {
        path: final_path.to_path_buf(),
        bytes,
        sha256: got,
    })
}

/// End-to-end hardened HTTPS download to `dest_dir/filename` via `.part` + streaming SHA-256.
pub fn download_verified(
    url: &str,
    dest_dir: &Path,
    filename: &str,
    expected_sha256: Option<&str>,
    hf_token: Option<&str>,
) -> Result<VerifiedDownload, CurlError> {
    validate_safe_filename(filename)?;
    if let Some(tok) = hf_token.filter(|t| !t.is_empty()) {
        validate_hf_token(tok)?;
    }
    ensure_safe_dir(dest_dir)?;

    let final_path = dest_dir.join(filename);
    let part_path = dest_dir.join(format!("{filename}.part"));
    guard_non_symlink(&final_path)?;
    let resume = guard_non_symlink(&part_path)?;

    let resolved = resolve_redirects_with(url, DOWNLOAD_ALLOWLIST, |hop_url, hop_host| {
        let cfg = build_auth_stdin_config(hop_host, hf_token)?;
        let args = head_probe_args(hop_url, cfg.is_some());
        let stdout = run_curl_command(&args, cfg.as_deref())?;
        parse_probe_output(&stdout)
    })?;

    // Ensure `.part` is created/opened with O_NOFOLLOW before curl writes to it.
    let _pre = open_part_nofollow(&part_path, true)?;
    drop(_pre);

    let cfg = build_auth_stdin_config(&resolved.final_host, hf_token)?;
    let args = download_args(&resolved.final_url, &part_path, resume, cfg.is_some());
    let _ = run_curl_command(&args, cfg.as_deref())?;

    verify_and_commit_part(&part_path, &final_path, filename, expected_sha256)
}
