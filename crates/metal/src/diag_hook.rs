//! Shared fail-open diagnostic hook guard and single-line emitter (`C0 metal::host::diag_hook`).
//!
//! Provides the single thread-local re-entry guard (`HOOK_ACTIVE`), CR/LF escaping, prefix
//! deduplication, best-effort fallible `Write` helper, and `W_KV_MLA_BYPASS` downgrade emitter
//! shared across `preflight::check::hook`, `kvcache`, and `offload` without reverse module edges.

use std::cell::Cell;
use std::io::Write;

/// Pinned diagnostic code for MLA TQ4/TqK8V4 runtime downgrade bypass.
pub const MLA_BYPASS_CODE: &str = "W_KV_MLA_BYPASS";

/// Pinned remediation hint for MLA TQ4/TqK8V4 runtime downgrade bypass.
pub const MLA_BYPASS_RECOMMENDATION: &str =
    "omit --kv-quant on MLA checkpoints or use dense bf16/f16";

thread_local! {
    static HOOK_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// RAII re-entry guard that clears [`HOOK_ACTIVE`] on drop (even across panics).
pub struct HookGuard {
    _private: (),
}

impl Drop for HookGuard {
    fn drop(&mut self) {
        HOOK_ACTIVE.set(false);
    }
}

/// Acquire the thread-local hook re-entry guard, returning `None` if already active.
pub fn enter_guard() -> Option<HookGuard> {
    if HOOK_ACTIVE.replace(true) {
        None
    } else {
        Some(HookGuard { _private: () })
    }
}

/// Escape carriage returns and line feeds so one finding always stays on one terminal line.
pub fn escape_hook_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// Format one diagnostic as the pinned single-line hook string:
/// `check[<severity>]: <code>: <message> | fix: <recommendation>` (deduplicating when `message`
/// already begins with `<code>:`).
pub fn format_hook_line_parts(
    severity: &str,
    code: &str,
    message: &str,
    recommendation: &str,
) -> String {
    let msg = escape_hook_text(message);
    let rec = escape_hook_text(recommendation);
    if msg.starts_with(code) && msg.as_bytes().get(code.len()) == Some(&b':') {
        format!("check[{severity}]: {msg} | fix: {rec}")
    } else {
        format!("check[{severity}]: {code}: {msg} | fix: {rec}")
    }
}

/// Best-effort single-line writer that ignores I/O failures so logging never panics or masks errors.
pub fn emit_line_to<W: Write>(sink: &mut W, line: &str) {
    let _ = writeln!(sink, "{line}");
}

/// Format and write one escaped single-line hook notice for a confirmed runtime downgrade to `sink`,
/// guarded by the shared thread-local [`HOOK_ACTIVE`] re-entry lock.
pub fn emit_downgrade_to<W: Write>(
    sink: &mut W,
    code: &str,
    message: &str,
    recommendation: Option<&str>,
) {
    let Some(_guard) = enter_guard() else {
        return;
    };
    let rec = recommendation.unwrap_or("see `rustymetal check` for recommended settings");
    let line = format_hook_line_parts("SUBOPTIMAL_FALLBACK", code, message, rec);
    emit_line_to(sink, &line);
}

/// Emit one escaped single-line hook notice for a confirmed runtime downgrade to `stderr`.
pub fn emit_downgrade(code: &str, message: &str, recommendation: Option<&str>) {
    emit_downgrade_to(&mut std::io::stderr(), code, message, recommendation);
}

/// Emit the single-line `W_KV_MLA_BYPASS` downgrade notice from a raw `resolve_kv_config` notice
/// string to `sink`, sharing [`HOOK_ACTIVE`] re-entry suppression with all other hooks.
pub fn emit_mla_bypass_notice_to<W: Write>(sink: &mut W, raw_notice: &str) {
    let body = raw_notice.strip_prefix("preflight: note: ").unwrap_or(raw_notice);
    emit_downgrade_to(sink, MLA_BYPASS_CODE, body, Some(MLA_BYPASS_RECOMMENDATION));
}

/// Emit the single-line `W_KV_MLA_BYPASS` downgrade notice to `stderr`.
pub fn emit_mla_bypass_notice(raw_notice: &str) {
    emit_mla_bypass_notice_to(&mut std::io::stderr(), raw_notice);
}
