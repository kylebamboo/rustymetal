//! Safe fail-open auto-invoke hook for `serve` (direct + routed) and `generate` (§2).
//!
//! Runs read-only `preflight::check::inspect_and_diagnose` once per model-load attempt on typed
//! refusal or confirmed runtime downgrade, emitting one CR/LF-escaped stderr line without ever
//! masking the original error, recursing, or mutating runtime config/quant/context/Exact mode.

use super::{CheckRequest, DeviceRequest, Diagnostic, Severity, inspect_and_diagnose_with};
use crate::{Device, ExecMode};
use kernels::metal::host::probe::DeviceProbeProps;
use reference::kvcache::Quant;
use std::cell::Cell;
use std::path::Path;

thread_local! {
    static HOOK_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

struct HookGuard;
impl Drop for HookGuard {
    fn drop(&mut self) {
        HOOK_ACTIVE.set(false);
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
/// `check[<severity>]: <code>: <message> | fix: <recommendation>`.
pub fn format_hook_line(d: &Diagnostic) -> String {
    format!(
        "check[{}]: {}: {} | fix: {}",
        d.severity.as_str(),
        d.code,
        escape_hook_text(&d.message),
        escape_hook_text(&d.recommendation),
    )
}

/// Caller context forwarded into the fail-open model-load diagnostic hook.
#[derive(Clone, Debug)]
pub struct ModelLoadHookContext<'a> {
    pub path: &'a Path,
    pub device: Device,
    pub exec_mode: ExecMode,
    /// `None` for `generate` pre-prompt (never fabricates the standalone `check` default `32768`).
    pub ctx_tokens: Option<usize>,
    pub kv_quant: Option<Quant>,
    pub slots: usize,
}

/// Compute at most one supplementary hook line for a failed model-load attempt without ever
/// panicking, recursing, or mutating caller state. Returns `None` when re-entered or when no
/// actionable `BLOCKED`/`SUBOPTIMAL_FALLBACK` finding applies.
pub fn diagnose_load_failure_with<F>(
    ctx: &ModelLoadHookContext<'_>,
    probe: F,
) -> Option<String>
where
    F: FnOnce() -> DeviceProbeProps,
{
    if HOOK_ACTIVE.replace(true) {
        return None;
    }
    let _guard = HookGuard;
    let req = CheckRequest {
        path: ctx.path.to_path_buf(),
        device: if ctx.device == Device::Cpu {
            DeviceRequest::ExplicitMetal
        } else {
            DeviceRequest::Auto
        },
        ctx_tokens: ctx.ctx_tokens,
        kv_quant: ctx.kv_quant,
        slots: ctx.slots.max(1),
        exec_mode: ctx.exec_mode,
        prefill_chunk: 512,
    };
    let report = inspect_and_diagnose_with(&req, probe, None);
    let top = report
        .diagnostics
        .iter()
        .find(|d| matches!(d.severity, Severity::Blocked | Severity::SuboptimalFallback))?;
    Some(format_hook_line(top))
}

/// Fail-open single-line stderr hook for typed model-load/admission/KV refusals.
/// Never alters or masks the caller's original `Error` or HTTP status/body.
pub fn emit_on_load_refusal(ctx: &ModelLoadHookContext<'_>) {
    if let Some(line) = diagnose_load_failure_with(ctx, || kernels::metal::Device::probe_props(0)) {
        eprintln!("{line}");
    }
}

/// Emit one escaped single-line hook notice for a confirmed runtime downgrade (e.g. MLA TQ4 bypass).
pub fn emit_on_downgrade(code: &'static str, message: &str, recommendation: &str) {
    if HOOK_ACTIVE.replace(true) {
        return;
    }
    let _guard = HookGuard;
    let d = Diagnostic {
        severity: Severity::SuboptimalFallback,
        code,
        message: message.to_string(),
        recommendation: recommendation.to_string(),
    };
    eprintln!("{}", format_hook_line(&d));
}
