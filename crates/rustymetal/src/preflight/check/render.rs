//! Schema-v1 JSON and human-readable text renderers for [`CheckReport`].

use super::{CheckReport, Severity};
use crate::json::Json;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

pub(crate) fn fmt_gib2(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / GIB as f64)
}

fn opt_str_json(v: Option<&str>) -> Json {
    v.map_or(Json::Null, |s| Json::String(s.to_string()))
}

fn opt_u64_json(v: Option<u64>) -> Json {
    v.map_or(Json::Null, Json::from_u64)
}

fn opt_i32_json(v: Option<i32>) -> Json {
    v.map_or(Json::Null, |n| {
        u64::try_from(n)
            .map(Json::from_u64)
            .unwrap_or_else(|_| Json::from_f64(f64::from(n)).unwrap_or(Json::Null))
    })
}

/// Render `report` as strict schema-v1 RFC 8259 JSON (fixed key order, 1 line, no trailing LF).
pub fn render_json(r: &CheckReport) -> String {
    let device_obj = Json::Object(vec![
        ("requested".into(), Json::String(r.device.requested.clone())),
        ("resolved".into(), opt_str_json(r.device.resolved.as_deref())),
        ("source".into(), Json::String(r.device.source.to_string())),
        ("driver_version".into(), opt_i32_json(r.device.driver_version)),
        ("ptx_version".into(), opt_str_json(r.device.ptx_version.as_deref())),
    ]);
    let kv_obj = Json::Object(vec![
        ("requested".into(), Json::String(r.kv_quant.requested.clone())),
        ("resolved".into(), opt_str_json(r.kv_quant.resolved.as_deref())),
    ]);
    let memory_obj = Json::Object(vec![
        ("weight_bytes".into(), opt_u64_json(r.memory.weight_bytes)),
        ("kv_bytes".into(), opt_u64_json(r.memory.kv_bytes)),
        ("scratch_bytes".into(), Json::from_u64(r.memory.scratch_bytes)),
        ("total_bytes".into(), opt_u64_json(r.memory.total_bytes)),
        ("usable_bytes".into(), opt_u64_json(r.memory.usable_bytes)),
        ("fit".into(), Json::String(r.memory.fit.as_str().to_string())),
        ("mtp_weight_bytes".into(), Json::from_u64(r.memory.mtp_weight_bytes)),
    ]);
    let diags: Vec<Json> = r
        .diagnostics
        .iter()
        .map(|d| {
            Json::Object(vec![
                ("severity".into(), Json::String(d.severity.as_str().to_string())),
                ("code".into(), Json::String(d.code.to_string())),
                ("message".into(), Json::String(d.message.clone())),
                ("recommendation".into(), Json::String(d.recommendation.clone())),
            ])
        })
        .collect();

    Json::Object(vec![
        ("schema_version".into(), Json::from_u64(u64::from(r.schema_version))),
        ("status".into(), Json::String(r.status.as_str().to_string())),
        ("path".into(), Json::String(r.path.clone())),
        ("format".into(), opt_str_json(r.format)),
        ("arch".into(), opt_str_json(r.arch.as_deref())),
        ("device".into(), device_obj),
        ("ctx_tokens".into(), opt_u64_json(r.ctx_tokens.map(|n| n as u64))),
        ("kv_quant".into(), kv_obj),
        ("memory".into(), memory_obj),
        ("diagnostics".into(), Json::Array(diags)),
    ])
    .to_json()
}

/// Render human-readable `(stdout_text, stderr_text)` for `rustymetal check`.
///
/// Success summary (`AUTO_TUNED`) goes to stdout; `SUBOPTIMAL_FALLBACK` warnings and `BLOCKED`
/// errors go to stderr.
pub fn render_text(r: &CheckReport) -> (String, String) {
    let mut out = String::new();
    let mut err = String::new();
    let fmt_opt_bytes = |b: Option<u64>| {
        b.map_or_else(|| "unknown".into(), |v| format!("{} GiB ({} MiB)", fmt_gib2(v), v / MIB))
    };
    let summary = format!(
        "status: {}\npath: {}\nformat: {}\narch: {}\ndevice: {} -> {} ({})\nmemory: weights={}, kv={}, scratch={} MiB, total={}, usable={}, fit={}, mtp_weights={} MiB\n",
        r.status.as_str(),
        r.path,
        r.format.unwrap_or("unknown"),
        r.arch.as_deref().unwrap_or("unknown"),
        r.device.requested,
        r.device.resolved.as_deref().unwrap_or("unavailable"),
        r.device.source,
        fmt_opt_bytes(r.memory.weight_bytes),
        fmt_opt_bytes(r.memory.kv_bytes),
        r.memory.scratch_bytes / MIB,
        fmt_opt_bytes(r.memory.total_bytes),
        fmt_opt_bytes(r.memory.usable_bytes),
        r.memory.fit.as_str(),
        r.memory.mtp_weight_bytes / MIB,
    );
    if r.status == Severity::Blocked {
        err.push_str(&summary);
    } else {
        out.push_str(&summary);
    }
    for d in &r.diagnostics {
        let line = if d.message.starts_with(d.code) {
            format!("[{}] {} | fix: {}\n", d.severity.as_str(), d.message, d.recommendation)
        } else {
            format!("[{}] {}: {} | fix: {}\n", d.severity.as_str(), d.code, d.message, d.recommendation)
        };
        match d.severity {
            Severity::AutoTuned => out.push_str(&line),
            Severity::SuboptimalFallback | Severity::Blocked => err.push_str(&line),
        }
    }
    (out, err)
}
