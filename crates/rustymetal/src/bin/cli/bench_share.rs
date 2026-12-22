//! Canonical `rustymetal-lb-v1` JSON serializer, `payload_sha256` signer, client zero-PII
//! self-check, MoE `active_bytes` calculator, and hardened `/usr/bin/curl` leaderboard submitter.
//!
//! Dedicated canonical serializer (NEVER reuses `rustymetal::json` writer):
//! - Recursive UTF-8 byte-sorted object keys, compact `,`/`:`, raw UTF-8, no trailing newline.
//! - Fixed 3dp floats (`{:.3}` IEEE-754 half-to-even), normalizing `-0.000` -> `0.000`.
//! - Rejects `NaN`/`±Inf`/`< 0.0` metrics and any control character `< 0x20` fail-closed.
//! - Strictly excludes client-derived `PublicScoreCard`/`FeelTier` and local `offload_mode`.

use crate::cli::curl::{self, CURL_BIN};
use crate::cli::eval_gates::{self, EvalGateResult};
use rustymetal::gguf::Gguf;
use rustymetal::sha256::sha256_hex;
use std::io::Write;
use std::net::IpAddr;
use std::process::{Command, Stdio};

pub const SCHEMA_VERSION: &str = "rustymetal-lb-v1";
pub const PROVENANCE_COMMUNITY_CLI: &str = "community_cli";
pub const SHARE_ALLOWLIST: &[&str] = &["rustymetal.org"];
pub const DEFAULT_SHARE_URL: &str = "https://rustymetal.org/api/v1/leaderboard";

/// Verbatim refusal when `--share` runs non-interactively without `--yes` (exit `2`).
pub const NON_TTY_SHARE_REFUSAL: &str =
    "bench: --share requires interactive confirmation or explicit --yes";

/// Structured error for share flow distinguishing exit-code-2 usage/confirmation refusals
/// from exit-code-1 runtime/validation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShareError {
    Usage(String),
    Runtime(String),
}

impl ShareError {
    pub fn exit_code(&self) -> i32 {
        match self {
            ShareError::Usage(_) => 2,
            ShareError::Runtime(_) => 1,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            ShareError::Usage(m) | ShareError::Runtime(m) => m,
        }
    }
}

/// Canonical JSON value tree for deterministic cross-language serialization.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum CanonVal {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    /// Fixed 3dp float (`-0.000` -> `0.000`). `require_non_neg` rejects `< 0.0` when true.
    Float3dp { val: f64, require_non_neg: bool },
    Str(String),
    Array(Vec<CanonVal>),
    Object(Vec<(String, CanonVal)>),
}

/// Format any finite `f64` to fixed 3dp (half-to-even), normalizing `-0.000` -> `0.000`.
pub fn fmt_f64_3dp(val: f64) -> Result<String, String> {
    if !val.is_finite() {
        return Err("bench: metric value must be finite".into());
    }
    let s = format!("{val:.3}");
    if s == "-0.000" {
        Ok("0.000".to_string())
    } else {
        Ok(s)
    }
}

/// Format a non-negative metric `f64` to fixed 3dp, failing closed on `NaN`/`±Inf`/`< 0.0`.
pub fn fmt_metric_3dp(val: f64, metric_name: &str) -> Result<String, String> {
    if !val.is_finite() || val < 0.0 {
        return Err(format!(
            "bench: metric {metric_name} must be finite and >= 0"
        ));
    }
    fmt_f64_3dp(val)
}

fn write_canon_str(s: &str, field_name: &str, out: &mut String) -> Result<(), String> {
    if s.chars().any(|c| (c as u32) < 0x20) {
        return Err(format!(
            "bench: field {field_name} contains a control character"
        ));
    }
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

fn serialize_into(val: &CanonVal, path: &str, out: &mut String) -> Result<(), String> {
    match val {
        CanonVal::Null => out.push_str("null"),
        CanonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        CanonVal::Int(n) => out.push_str(&n.to_string()),
        CanonVal::Uint(n) => out.push_str(&n.to_string()),
        CanonVal::Float3dp { val, require_non_neg } => {
            let formatted = if *require_non_neg {
                fmt_metric_3dp(*val, path)?
            } else {
                fmt_f64_3dp(*val).map_err(|_| {
                    format!("bench: metric {path} must be finite and >= 0")
                })?
            };
            out.push_str(&formatted);
        }
        CanonVal::Str(s) => write_canon_str(s, path, out)?,
        CanonVal::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let child = format!("{path}[{i}]");
                serialize_into(item, &child, out)?;
            }
            out.push(']');
        }
        CanonVal::Object(entries) => {
            let mut sorted: Vec<(&str, &CanonVal)> =
                entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
            sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            out.push('{');
            for (i, (k, v)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let child = if path.is_empty() {
                    k.to_string()
                } else {
                    format!("{path}.{k}")
                };
                write_canon_str(k, &child, out)?;
                out.push(':');
                serialize_into(v, &child, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serialize a [`CanonVal`] tree into canonical UTF-8 JSON matching `lb_server.py:canonical_json`.
pub fn serialize_canonical(val: &CanonVal) -> Result<String, String> {
    let mut out = String::new();
    serialize_into(val, "", &mut out)?;
    Ok(out)
}

/// Hardware block of `rustymetal-lb-v1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareInfo {
    pub chip: String,
    pub model_id: String,
    pub ram_gb: u64,
    pub macos_version: String,
    pub gpu_cores: u64,
}

/// Engine block of `rustymetal-lb-v1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineInfo {
    pub rustymetal_version: String,
    pub git_sha: String,
    pub exec_mode: String,
    pub kv_quant: String,
    pub spec_mode: String,
}

/// Model block of `rustymetal-lb-v1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub model_name: String,
    pub model_family: String,
    pub quant: String,
    pub format: String,
    pub file_bytes: u64,
    pub active_bytes: u64,
}

/// Metrics block of `rustymetal-lb-v1`.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricsInfo {
    pub decode_tps: f64,
    pub decode_long_tps: Option<f64>,
    pub prefill_tps: f64,
    pub ctx_len: u64,
    pub hot_ttft_ms: Option<f64>,
    pub peak_rss_mb: f64,
    pub swap_mb: f64,
    pub llama_cpp_ratio: Option<f64>,
}

/// Complete unsigned `rustymetal-lb-v1` submission (strictly NO `scorecard` or `offload_mode`).
#[derive(Clone, Debug, PartialEq)]
pub struct LbSubmission {
    pub schema_version: String,
    pub client_ts: u64,
    pub provenance_tier: String,
    pub hardware: HardwareInfo,
    pub engine: EngineInfo,
    pub model: ModelInfo,
    pub metrics: MetricsInfo,
    pub eval_suite_version: String,
    pub eval_gates: Vec<EvalGateResult>,
}

/// Signed canonical submission ready for dry-run inspection or HTTPS `POST`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedSubmission {
    pub eval_sha256: String,
    pub payload_sha256: String,
    pub canonical_preimage_json: String,
    pub wire_json: String,
}

fn opt_metric_val(v: Option<f64>) -> CanonVal {
    match v {
        Some(n) => CanonVal::Float3dp {
            val: n,
            require_non_neg: true,
        },
        None => CanonVal::Null,
    }
}

/// Canonicalize and sign a [`LbSubmission`], computing both `eval_sha256` and `payload_sha256`.
pub fn build_signed_submission(sub: &LbSubmission) -> Result<SignedSubmission, String> {
    let mut gates = sub.eval_gates.clone();
    gates.sort_by(|a, b| a.gate_id.as_bytes().cmp(b.gate_id.as_bytes()));
    let eval_sha256 = eval_gates::compute_eval_sha256(&gates)?;
    let passed_count: u64 = gates.iter().map(|g| u64::from(g.passed)).sum();
    let total_count = gates.len() as u64;

    let gate_vals: Vec<CanonVal> = gates
        .iter()
        .map(|g| {
            CanonVal::Object(vec![
                (
                    "elapsed_ms".into(),
                    CanonVal::Float3dp {
                        val: g.elapsed_ms,
                        require_non_neg: true,
                    },
                ),
                ("gate_id".into(), CanonVal::Str(g.gate_id.clone())),
                ("output_sha256".into(), CanonVal::Str(g.output_sha256.clone())),
                ("passed".into(), CanonVal::Uint(u64::from(g.passed))),
                ("suite_version".into(), CanonVal::Str(g.suite_version.clone())),
                (
                    "tokens_generated".into(),
                    CanonVal::Uint(u64::from(g.tokens_generated)),
                ),
            ])
        })
        .collect();

    let base_entries = vec![
        ("client_ts".into(), CanonVal::Uint(sub.client_ts)),
        (
            "engine".into(),
            CanonVal::Object(vec![
                ("exec_mode".into(), CanonVal::Str(sub.engine.exec_mode.clone())),
                ("git_sha".into(), CanonVal::Str(sub.engine.git_sha.clone())),
                ("kv_quant".into(), CanonVal::Str(sub.engine.kv_quant.clone())),
                (
                    "rustymetal_version".into(),
                    CanonVal::Str(sub.engine.rustymetal_version.clone()),
                ),
                ("spec_mode".into(), CanonVal::Str(sub.engine.spec_mode.clone())),
            ]),
        ),
        (
            "eval".into(),
            CanonVal::Object(vec![
                ("eval_sha256".into(), CanonVal::Str(eval_sha256.clone())),
                ("gates".into(), CanonVal::Array(gate_vals)),
                ("passed".into(), CanonVal::Uint(passed_count)),
                (
                    "suite_version".into(),
                    CanonVal::Str(sub.eval_suite_version.clone()),
                ),
                ("total".into(), CanonVal::Uint(total_count)),
            ]),
        ),
        (
            "hardware".into(),
            CanonVal::Object(vec![
                ("chip".into(), CanonVal::Str(sub.hardware.chip.clone())),
                ("gpu_cores".into(), CanonVal::Uint(sub.hardware.gpu_cores)),
                (
                    "macos_version".into(),
                    CanonVal::Str(sub.hardware.macos_version.clone()),
                ),
                ("model_id".into(), CanonVal::Str(sub.hardware.model_id.clone())),
                ("ram_gb".into(), CanonVal::Uint(sub.hardware.ram_gb)),
            ]),
        ),
        (
            "metrics".into(),
            CanonVal::Object(vec![
                ("ctx_len".into(), CanonVal::Uint(sub.metrics.ctx_len)),
                (
                    "decode_long_tps".into(),
                    opt_metric_val(sub.metrics.decode_long_tps),
                ),
                (
                    "decode_tps".into(),
                    CanonVal::Float3dp {
                        val: sub.metrics.decode_tps,
                        require_non_neg: true,
                    },
                ),
                ("hot_ttft_ms".into(), opt_metric_val(sub.metrics.hot_ttft_ms)),
                (
                    "llama_cpp_ratio".into(),
                    opt_metric_val(sub.metrics.llama_cpp_ratio),
                ),
                (
                    "peak_rss_mb".into(),
                    CanonVal::Float3dp {
                        val: sub.metrics.peak_rss_mb,
                        require_non_neg: true,
                    },
                ),
                (
                    "prefill_tps".into(),
                    CanonVal::Float3dp {
                        val: sub.metrics.prefill_tps,
                        require_non_neg: true,
                    },
                ),
                (
                    "swap_mb".into(),
                    CanonVal::Float3dp {
                        val: sub.metrics.swap_mb,
                        require_non_neg: true,
                    },
                ),
            ]),
        ),
        (
            "model".into(),
            CanonVal::Object(vec![
                ("active_bytes".into(), CanonVal::Uint(sub.model.active_bytes)),
                ("file_bytes".into(), CanonVal::Uint(sub.model.file_bytes)),
                ("format".into(), CanonVal::Str(sub.model.format.clone())),
                (
                    "model_family".into(),
                    CanonVal::Str(sub.model.model_family.clone()),
                ),
                ("model_name".into(), CanonVal::Str(sub.model.model_name.clone())),
                ("quant".into(), CanonVal::Str(sub.model.quant.clone())),
            ]),
        ),
        (
            "provenance_tier".into(),
            CanonVal::Str(sub.provenance_tier.clone()),
        ),
        (
            "schema_version".into(),
            CanonVal::Str(sub.schema_version.clone()),
        ),
    ];

    let canonical_preimage_json = serialize_canonical(&CanonVal::Object(base_entries.clone()))?;
    let payload_sha256 = sha256_hex(canonical_preimage_json.as_bytes());

    let mut wire_entries = base_entries;
    wire_entries.push(("payload_sha256".into(), CanonVal::Str(payload_sha256.clone())));
    let wire_json = serialize_canonical(&CanonVal::Object(wire_entries))?;

    Ok(SignedSubmission {
        eval_sha256,
        payload_sha256,
        canonical_preimage_json,
        wire_json,
    })
}

fn percent_decode_once(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_ip_token(raw: &str) -> bool {
    let mut cand = raw.trim();
    if cand.is_empty() {
        return false;
    }
    if let Some(rest) = cand.strip_prefix('[') {
        if let Some((host, port)) = rest.split_once("]:") {
            if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
                cand = host;
            }
        } else if let Some(host) = rest.strip_suffix(']') {
            cand = host;
        }
    } else if cand.matches(':').count() == 1
        && cand.contains('.')
        && let Some((host, port)) = cand.rsplit_once(':')
        && !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
    {
        cand = host;
    }
    if cand.contains(':')
        && let Some((base, _zone)) = cand.split_once('%')
    {
        cand = base;
    }
    cand.parse::<IpAddr>().is_ok()
}

fn has_drive_or_scheme(s: &str) -> bool {
    let b = s.as_bytes();
    b.windows(2)
        .any(|w| w[0].is_ascii_alphabetic() && w[1] == b':')
}

fn has_local_domain(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for suffix in ["local", "lan", "internal", "home.arpa"] {
        for (idx, _) in lower.match_indices(suffix) {
            let before_ok = idx == 0 || lower.as_bytes()[idx - 1] == b'.';
            let after_idx = idx + suffix.len();
            let after_ok = after_idx == lower.len()
                || !lower.as_bytes()[after_idx].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

fn has_word_token(s: &str, needle: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for (idx, _) in lower.match_indices(needle) {
        let before_ok = idx == 0 || !lower.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let after_idx = idx + needle.len();
        let after_ok = after_idx == lower.len()
            || !lower.as_bytes()[after_idx].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// Check a single string against the zero-PII denylist, returning the matched rule name if any.
pub fn match_pii_rule(value: &str) -> Option<&'static str> {
    if value.contains('/') || value.contains('\\') || value.contains('~') || value.contains('@') {
        return Some("path_or_user_char");
    }
    let lower = value.to_ascii_lowercase();
    if ["%2f", "%5c", "%7e", "%40", "%00"]
        .iter()
        .any(|pat| lower.contains(pat))
    {
        return Some("percent_encoded");
    }
    let unquoted = percent_decode_once(&percent_decode_once(value));
    if unquoted != value
        && (unquoted.contains('/')
            || unquoted.contains('\\')
            || unquoted.contains('~')
            || unquoted.contains('@'))
    {
        return Some("percent_encoded");
    }
    if is_ip_token(value)
        || value
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')'))
            .any(is_ip_token)
    {
        return Some("ip_address");
    }
    if has_drive_or_scheme(value) {
        return Some("drive_or_scheme");
    }
    if has_local_domain(value) {
        return Some("local_domain");
    }
    if has_word_token(value, "users") || has_word_token(value, "home") {
        return Some("home_or_users_token");
    }
    None
}

/// Client-side zero-PII self-check across every string field in a [`LbSubmission`].
pub fn check_submission_pii(sub: &LbSubmission) -> Result<(), String> {
    let fields: [(&str, &str); 15] = [
        ("schema_version", &sub.schema_version),
        ("provenance_tier", &sub.provenance_tier),
        ("hardware.chip", &sub.hardware.chip),
        ("hardware.model_id", &sub.hardware.model_id),
        ("hardware.macos_version", &sub.hardware.macos_version),
        ("engine.rustymetal_version", &sub.engine.rustymetal_version),
        ("engine.git_sha", &sub.engine.git_sha),
        ("engine.exec_mode", &sub.engine.exec_mode),
        ("engine.kv_quant", &sub.engine.kv_quant),
        ("engine.spec_mode", &sub.engine.spec_mode),
        ("model.model_name", &sub.model.model_name),
        ("model.model_family", &sub.model.model_family),
        ("model.quant", &sub.model.quant),
        ("model.format", &sub.model.format),
        ("eval.suite_version", &sub.eval_suite_version),
    ];
    for (field, val) in fields {
        if let Some(rule) = match_pii_rule(val) {
            return Err(format!(
                "bench: refused to share: PII rule \"{rule}\" matched field \"{field}\""
            ));
        }
    }
    for (i, g) in sub.eval_gates.iter().enumerate() {
        for (sub_k, val) in [
            ("gate_id", g.gate_id.as_str()),
            ("suite_version", g.suite_version.as_str()),
            ("output_sha256", g.output_sha256.as_str()),
        ] {
            if let Some(rule) = match_pii_rule(val) {
                return Err(format!(
                    "bench: refused to share: PII rule \"{rule}\" matched field \"eval.gates[{i}].{sub_k}\""
                ));
            }
        }
    }
    Ok(())
}

/// Enforce interactive confirmation or explicit `--yes` before `--share` transmits anything.
/// Returns `Ok(true)` if `--yes` was set (no prompt needed), `Ok(false)` if caller must prompt on TTY.
pub fn check_share_confirmation(is_tty: bool, assume_yes: bool) -> Result<bool, ShareError> {
    if assume_yes {
        return Ok(true);
    }
    if !is_tty {
        return Err(ShareError::Usage(NON_TTY_SHARE_REFUSAL.to_string()));
    }
    Ok(false)
}

/// Pure MoE active-bytes formula (`docs/FP_CONTRACT_EVAL.md` §3.4):
/// `dense_and_shared_bytes + (top_k / n_experts) * expert_bytes`, clamped to `1..=file_bytes`
/// without header/padding rescaling.
pub fn compute_moe_active_bytes(
    dense_and_shared_bytes: u128,
    expert_bytes: u128,
    top_k: u64,
    n_experts: u64,
    file_bytes: u64,
) -> u64 {
    let cap = file_bytes.max(1);
    if n_experts == 0 || top_k == 0 || top_k >= n_experts || expert_bytes == 0 {
        return cap;
    }
    let active_tensors = dense_and_shared_bytes
        .saturating_add(expert_bytes.saturating_mul(u128::from(top_k)) / u128::from(n_experts));
    u64::try_from(active_tensors).unwrap_or(u64::MAX).clamp(1, cap)
}

/// Compute `model.active_bytes` (`<= file_bytes`) from GGUF header metadata.
///
/// For dense models, returns `file_bytes`. For MoE models (`expert_count > 0` and
/// `0 < expert_used_count < expert_count`), partitions tensor bytes into dense/shared vs
/// routed expert tensors (`_exps.` / `_exp.`) and evaluates [`compute_moe_active_bytes`].
pub fn compute_gguf_active_bytes(gguf: &Gguf, file_bytes: u64) -> u64 {
    let file_bytes = file_bytes.max(1);
    let Some(arch) = gguf.get("general.architecture").and_then(|v| v.as_str()) else {
        return file_bytes;
    };
    let n_experts = gguf
        .get(&format!("{arch}.expert_count"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let top_k = gguf
        .get(&format!("{arch}.expert_used_count"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if n_experts == 0 || top_k == 0 || top_k >= n_experts {
        return file_bytes;
    }

    let mut dense_bytes: u128 = 0;
    let mut expert_bytes: u128 = 0;
    for t in gguf.tensors() {
        let shape = t.shape();
        let rows: u128 = if shape.len() > 1 {
            shape[..shape.len() - 1]
                .iter()
                .fold(1u128, |acc, &d| acc.saturating_mul(d as u128))
        } else {
            1
        };
        let bytes = rows.saturating_mul(t.row_bytes() as u128);
        if t.name.contains("_exps.") || t.name.contains("_exp.") {
            expert_bytes = expert_bytes.saturating_add(bytes);
        } else {
            dense_bytes = dense_bytes.saturating_add(bytes);
        }
    }
    compute_moe_active_bytes(dense_bytes, expert_bytes, top_k, n_experts, file_bytes)
}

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

/// Submit signed `wire_json` over hardened `/usr/bin/curl` to `url` (must be on `rustymetal.org`).
pub fn submit_signed_payload(url: &str, wire_json: &str) -> Result<(u16, String), ShareError> {
    let args = build_share_curl_args(url)?;
    let mut child = Command::new(CURL_BIN)
        .args(&args)
        .env_remove("HF_TOKEN")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ShareError::Runtime(format!("bench: failed to spawn {CURL_BIN}: {e}")))?;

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
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(ShareError::Runtime(format!("bench: share upload failed: {stderr}")));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_active_bytes_unscaled_with_header_gap_and_clamping() {
        // Header + alignment padding gap: total_tensors = 49_000_000_000 < file_bytes = 52_000_000_000.
        // Unscaled contract sum: 1_000_000_000 + (8 / 128) * 48_000_000_000 = 4_000_000_000 exact.
        let active = compute_moe_active_bytes(1_000_000_000, 48_000_000_000, 8, 128, 52_000_000_000);
        assert_eq!(active, 4_000_000_000);
        // Clamp upper bound to `file_bytes` when tensor sum exceeds file_bytes.
        assert_eq!(compute_moe_active_bytes(900, 800, 2, 4, 1_000), 1_000);
        // Clamp lower bound to 1 when dense == 0 and integer division yields 0.
        assert_eq!(compute_moe_active_bytes(0, 4, 1, 8, 1_000), 1);
        // Dense / invalid expert params fall back to `file_bytes`.
        assert_eq!(compute_moe_active_bytes(500, 0, 2, 8, 1_000), 1_000);
        assert_eq!(compute_moe_active_bytes(500, 500, 8, 8, 1_000), 1_000);
    }

    #[test]
    fn share_curl_args_strips_models_pull_prefix_and_sets_max_time() {
        let args = match build_share_curl_args(DEFAULT_SHARE_URL) {
            Ok(a) => a,
            Err(e) => panic!("unexpected err: {e:?}"),
        };
        assert!(args.windows(2).any(|w| w == ["--max-time", "30"]));
        let err = build_share_curl_args("https://evil.example/api/v1/leaderboard");
        assert_eq!(
            err,
            Err(ShareError::Usage(
                "bench: REFUSED: host 'evil.example' is not in the HTTPS allowlist".into()
            ))
        );
    }
}
