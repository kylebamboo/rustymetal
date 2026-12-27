//! 1-line compact JSON `stdout` receipts (`schema: "rustymetal.extent/1"`) and canonical exit code
//! classification (`approved-spec.md` §0, §5, §6, §8.4).
//!
//! Exit code contract:
//! - With 1-line JSON receipt on `stdout` (logs on `stderr`): `0` ready/pass/sealed,
//!   `10` staged (`doc_count < seal_at_docs`), `20` exam remediation (`failing_doc_ids`),
//!   `30` guard breach rolled back.
//! - Without JSON receipt (`stderr` only): `2` CLI/flag/FP-contract faults; `1` safety/mount/IO/
//!   format/preflight/rollback-fatal errors.

use crate::Error;
use crate::json::json_quote;

pub const EXTENT_RECEIPT_SCHEMA: &str = "rustymetal.extent/1";

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_USAGE_OR_FP: i32 = 2;
pub const EXIT_STAGED: i32 = 10;
pub const EXIT_EXAM_FAILED: i32 = 20;
pub const EXIT_ROLLED_BACK: i32 = 30;

fn fmt_str_arr(items: &[String]) -> String {
    format!(
        "[{}]",
        items.iter().map(|s| json_quote(s)).collect::<Vec<_>>().join(",")
    )
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".into() }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(|| "null".into(), |x| format!("{x}"))
}

fn fmt_f32(v: f32) -> String {
    if v.is_finite() { format!("{v}") } else { "null".into() }
}

/// Receipt payload for `rustymetal extent init` (`exit 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct InitReceipt {
    pub extent_id: String,
    pub workspace: String,
    pub core_arch: String,
    pub core_fingerprint_sha256: String,
    pub layers: [u32; 2],
    pub experts_per_layer: u32,
    pub seal_at_docs: u32,
}

impl InitReceipt {
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"schema\":{},\"cmd\":\"init\",\"status\":\"ok\",\"exit_code\":0,\"extent_id\":{},\"workspace\":{},\"core_arch\":{},\"core_fingerprint_sha256\":{},\"layers\":[{},{}],\"experts_per_layer\":{},\"seal_at_docs\":{}}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.extent_id),
            json_quote(&self.workspace),
            json_quote(&self.core_arch),
            json_quote(&self.core_fingerprint_sha256),
            self.layers[0],
            self.layers[1],
            self.experts_per_layer,
            self.seal_at_docs,
        )
    }
}

/// Receipt payload for `rustymetal extent cache-teacher` (`exit 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTeacherReceipt {
    pub extent_id: String,
    pub doc_id: String,
    pub doc_sha256: String,
    pub tokens: usize,
    pub top_k: usize,
    pub cache_bytes: u64,
}

impl CacheTeacherReceipt {
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"schema\":{},\"cmd\":\"cache-teacher\",\"status\":\"ok\",\"exit_code\":0,\"extent_id\":{},\"doc_id\":{},\"doc_sha256\":{},\"tokens\":{},\"top_k\":{},\"cache_bytes\":{}}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.extent_id),
            json_quote(&self.doc_id),
            json_quote(&self.doc_sha256),
            self.tokens,
            self.top_k,
            self.cache_bytes,
        )
    }
}

/// Receipt payload for `rustymetal extent step` (`exit 0 | 10 | 20 | 30`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepReceipt {
    pub status: String,
    pub exit_code: i32,
    pub extent_id: String,
    pub exec_mode: String,
    pub generation: u64,
    pub step_seq: u64,
    pub doc_count: u32,
    pub seal_at_docs: u32,
    pub loss_kl: f32,
    pub loss_margin: f32,
    pub loss_anchor: f32,
    pub lambda_margin: f32,
    pub lambda_feat: f32,
    pub lambda_router: f32,
    pub guard_kl: f64,
    pub guard_ppl_rel: f64,
    pub guard_router_tv: f64,
    pub guard_router_jaccard: f64,
    pub guard_router_js: f64,
    pub rolled_back: bool,
    pub breached_guards: Vec<String>,
    pub failing_doc_ids: Vec<String>,
}

impl StepReceipt {
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"schema\":{},\"cmd\":\"step\",\"status\":{},\"exit_code\":{},\"extent_id\":{},\"exec_mode\":{},\"generation\":{},\"step_seq\":{},\"doc_count\":{},\"seal_at_docs\":{},\"loss_kl\":{},\"loss_margin\":{},\"loss_anchor\":{},\"lambda_margin\":{},\"lambda_feat\":{},\"lambda_router\":{},\"guard_kl\":{},\"guard_ppl_rel\":{},\"guard_router_tv\":{},\"guard_router_jaccard\":{},\"guard_router_js\":{},\"rolled_back\":{},\"breached_guards\":{},\"failing_doc_ids\":{}}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.status),
            self.exit_code,
            json_quote(&self.extent_id),
            json_quote(&self.exec_mode),
            self.generation,
            self.step_seq,
            self.doc_count,
            self.seal_at_docs,
            fmt_f32(self.loss_kl),
            fmt_f32(self.loss_margin),
            fmt_f32(self.loss_anchor),
            fmt_f32(self.lambda_margin),
            fmt_f32(self.lambda_feat),
            fmt_f32(self.lambda_router),
            fmt_f64(self.guard_kl),
            fmt_f64(self.guard_ppl_rel),
            fmt_f64(self.guard_router_tv),
            fmt_f64(self.guard_router_jaccard),
            fmt_f64(self.guard_router_js),
            self.rolled_back,
            fmt_str_arr(&self.breached_guards),
            fmt_str_arr(&self.failing_doc_ids),
        )
    }
}

/// Per-document score entry in [`ExamReceipt`].
#[derive(Clone, Debug, PartialEq)]
pub struct PerDocExamScore {
    pub doc_id: String,
    pub score: f64,
    pub hits: usize,
    pub total: usize,
}

/// Receipt payload for `rustymetal extent exam` (`exit 0 | 20`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExamReceipt {
    pub status: String,
    pub exit_code: i32,
    pub extent_id: String,
    pub exam_score: f64,
    pub min_exam_score: f64,
    pub min_doc_recall: f64,
    pub docs_passed: usize,
    pub docs_total: usize,
    pub failing_doc_ids: Vec<String>,
    pub per_doc: Vec<PerDocExamScore>,
}

impl ExamReceipt {
    pub fn to_json_line(&self) -> String {
        let per_doc_json: Vec<String> = self
            .per_doc
            .iter()
            .map(|d| {
                format!(
                    "{{\"doc_id\":{},\"score\":{},\"hits\":{},\"total\":{}}}",
                    json_quote(&d.doc_id),
                    fmt_f64(d.score),
                    d.hits,
                    d.total
                )
            })
            .collect();
        format!(
            "{{\"schema\":{},\"cmd\":\"exam\",\"status\":{},\"exit_code\":{},\"extent_id\":{},\"exam_score\":{},\"min_exam_score\":{},\"min_doc_recall\":{},\"docs_passed\":{},\"docs_total\":{},\"failing_doc_ids\":{},\"per_doc\":[{}]}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.status),
            self.exit_code,
            json_quote(&self.extent_id),
            fmt_f64(self.exam_score),
            fmt_f64(self.min_exam_score),
            fmt_f64(self.min_doc_recall),
            self.docs_passed,
            self.docs_total,
            fmt_str_arr(&self.failing_doc_ids),
            per_doc_json.join(","),
        )
    }
}

/// Receipt payload for `rustymetal extent seal` (`exit 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct SealReceipt {
    pub extent_id: String,
    pub output: String,
    pub output_sha256: String,
    pub quant: String,
    pub doc_count: u32,
    pub exam_score_at_seal: f32,
    pub bytes: u64,
}

impl SealReceipt {
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"schema\":{},\"cmd\":\"seal\",\"status\":\"ok\",\"exit_code\":0,\"extent_id\":{},\"output\":{},\"output_sha256\":{},\"quant\":{},\"doc_count\":{},\"exam_score_at_seal\":{},\"bytes\":{}}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.extent_id),
            json_quote(&self.output),
            json_quote(&self.output_sha256),
            json_quote(&self.quant),
            self.doc_count,
            fmt_f32(self.exam_score_at_seal),
            self.bytes,
        )
    }
}

/// Receipt payload for `rustymetal extent compact` (`exit 0 | 30`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompactReceipt {
    pub status: String,
    pub exit_code: i32,
    pub extent_id: String,
    pub output: String,
    pub inputs_count: usize,
    pub experts_before: usize,
    pub experts_after: usize,
    pub guard_kl: Option<f64>,
    pub guard_router_tv: Option<f64>,
    pub rolled_back: bool,
    pub breached_guards: Vec<String>,
}

impl CompactReceipt {
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"schema\":{},\"cmd\":\"compact\",\"status\":{},\"exit_code\":{},\"extent_id\":{},\"output\":{},\"inputs_count\":{},\"experts_before\":{},\"experts_after\":{},\"guard_kl\":{},\"guard_router_tv\":{},\"rolled_back\":{},\"breached_guards\":{}}}",
            json_quote(EXTENT_RECEIPT_SCHEMA),
            json_quote(&self.status),
            self.exit_code,
            json_quote(&self.extent_id),
            json_quote(&self.output),
            self.inputs_count,
            self.experts_before,
            self.experts_after,
            fmt_opt_f64(self.guard_kl),
            fmt_opt_f64(self.guard_router_tv),
            self.rolled_back,
            fmt_str_arr(&self.breached_guards),
        )
    }
}

fn error_inner_msg(err: &Error) -> Option<&str> {
    match err {
        Error::Unsupported(m)
        | Error::InvalidArgument(m)
        | Error::Internal(m)
        | Error::Io(m)
        | Error::Format(m) => Some(m.as_str()),
        _ => None,
    }
}

/// Classify a library [`Error`] into canonical `extent` exit code `2` (CLI / flag / FP contract)
/// vs `1` (safety / mount / IO / format / preflight / rollback-fatal) (`approved-spec.md` §6, §8.4).
pub fn classify_error_exit_code(err: &Error) -> i32 {
    let inner = error_inner_msg(err).unwrap_or("");
    if inner.starts_with("extent: REFUSED:")
        || inner.starts_with("extent: FATAL:")
        || inner.starts_with("preflight: REFUSED:")
    {
        return EXIT_ERROR;
    }
    if inner.contains("requires ExecMode::Exact (T2)")
        || inner.starts_with("extent init:")
        || inner.starts_with("extent cache-teacher:")
        || inner.starts_with("extent step:")
        || inner.starts_with("extent exam:")
        || inner.starts_with("extent compact:")
        || inner.starts_with("bad --layers")
        || inner.starts_with("unknown seal --quant type")
        || inner.starts_with("--mount-staging requires --slots 1")
        || inner.starts_with("--extent cannot be combined with")
        || inner.starts_with("offload: training/backward requires --grad-checkpoint 1")
    {
        EXIT_USAGE_OR_FP
    } else {
        EXIT_ERROR
    }
}
