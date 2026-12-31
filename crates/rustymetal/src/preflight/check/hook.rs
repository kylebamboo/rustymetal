//! Safe fail-open auto-invoke hook for `serve` (direct + routed) and `generate` (§2).
//!
//! Runs read-only `preflight::check::inspect_and_diagnose` once per model-load attempt on typed
//! refusal or confirmed runtime downgrade, emitting one CR/LF-escaped stderr line via best-effort
//! fallible `Write` without ever panicking, masking the original error, recursing, or mutating
//! runtime config/quant/context/Exact mode.

use super::headers::{HeaderRefusal, inspect_model_headers};
use super::kv::{KvEvalInput, KvEvalOutcome, evaluate_kv};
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
/// `check[<severity>]: <code>: <message> | fix: <recommendation>` (deduplicating when `message`
/// already begins with `<code>:`).
pub fn format_hook_line(d: &Diagnostic) -> String {
    let msg = escape_hook_text(&d.message);
    let rec = escape_hook_text(&d.recommendation);
    if msg.starts_with(d.code) && msg.as_bytes().get(d.code.len()) == Some(&b':') {
        format!("check[{}]: {msg} | fix: {rec}", d.severity.as_str())
    } else {
        format!("check[{}]: {}: {msg} | fix: {rec}", d.severity.as_str(), d.code)
    }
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

fn header_refusal_to_diagnostic(refusal: HeaderRefusal) -> Diagnostic {
    match refusal {
        HeaderRefusal::ModelHeader { message, recommendation, .. } => Diagnostic {
            severity: Severity::Blocked,
            code: "E_MODEL_HEADER",
            message,
            recommendation,
        },
        HeaderRefusal::UnsupportedArch { arch, .. } => Diagnostic {
            severity: Severity::Blocked,
            code: "E_UNSUPPORTED_ARCH",
            message: format!("unsupported model architecture \"{arch}\""),
            recommendation: "use a model checkpoint with a supported architecture".into(),
        },
        HeaderRefusal::MissingScaleTensor { tensor, expected, .. } => Diagnostic {
            severity: Severity::Blocked,
            code: "E_MISSING_SCALE_TENSOR",
            message: format!("missing companion scale tensor for \"{tensor}\""),
            recommendation: format!("re-convert or restore companion scale tensor ({expected})"),
        },
    }
}

/// CPU-safe diagnostic path: validates checkpoint headers, scales, architecture, and KV mode
/// compatibility without GPU hardware probing or Metal/CUDA advisories.
fn diagnose_cpu_load_failure(ctx: &ModelLoadHookContext<'_>) -> Option<String> {
    let model = match inspect_model_headers(ctx.path, None) {
        Ok(m) => m,
        Err(refusal) => return Some(format_hook_line(&header_refusal_to_diagnostic(refusal))),
    };
    let kv_eval = evaluate_kv(
        &model.kv_topology,
        &model.inventory,
        &KvEvalInput {
            requested: ctx.kv_quant,
            ctx_tokens: ctx.ctx_tokens,
            slots: ctx.slots.max(1),
            prefill_chunk: 512,
            usable_bytes: None,
            weight_and_scratch_bytes: None,
        },
    );
    match kv_eval {
        KvEvalOutcome::Unsupported { reason } => Some(format_hook_line(&Diagnostic {
            severity: Severity::Blocked,
            code: "E_KV_UNSUPPORTED",
            message: reason,
            recommendation: "pass --kv-quant none or a KV quantisation mode supported by this architecture".into(),
        })),
        KvEvalOutcome::Computed { .. } | KvEvalOutcome::Unavailable { .. } => None,
    }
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
    if ctx.device == Device::Cpu {
        return diagnose_cpu_load_failure(ctx);
    }
    let req = CheckRequest {
        path: ctx.path.to_path_buf(),
        device: DeviceRequest::Auto,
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

/// Best-effort single-line writer that ignores I/O failures so logging never panics or masks errors.
pub(crate) fn emit_line_to<W: std::io::Write>(sink: &mut W, line: &str) {
    let _ = writeln!(sink, "{line}");
}

/// Fail-open single-line stderr hook for typed model-load/admission/KV refusals.
/// Never alters or masks the caller's original `Error` or HTTP status/body.
pub fn emit_on_load_refusal(ctx: &ModelLoadHookContext<'_>) {
    if let Some(line) = diagnose_load_failure_with(ctx, || kernels::metal::Device::probe_props(0)) {
        emit_line_to(&mut std::io::stderr(), &line);
    }
}

/// Format and write one escaped single-line hook notice for a confirmed runtime downgrade to `sink`.
pub fn emit_on_downgrade_to<W: std::io::Write>(
    sink: &mut W,
    code: &'static str,
    message: &str,
    recommendation: Option<&str>,
) {
    if HOOK_ACTIVE.replace(true) {
        return;
    }
    let _guard = HookGuard;
    let d = Diagnostic {
        severity: Severity::SuboptimalFallback,
        code,
        message: message.to_string(),
        recommendation: recommendation
            .unwrap_or("see `rustymetal check` for recommended settings")
            .to_string(),
    };
    emit_line_to(sink, &format_hook_line(&d));
}

/// Emit one escaped single-line hook notice for a confirmed runtime downgrade (e.g. MLA TQ4 bypass).
pub fn emit_on_downgrade(code: &'static str, message: &str, recommendation: Option<&str>) {
    emit_on_downgrade_to(&mut std::io::stderr(), code, message, recommendation);
}
