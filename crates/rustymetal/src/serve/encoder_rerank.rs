//! `POST /v1/rerank` and `POST /rerank` on the encoder server.
//!
//! Same request checks and response JSON as the decoder `handle_rerank`, except a
//! non-empty `instruction` is `400` (absent or empty scores `(query, document)` only)
//! and `usage` counts the sum of the pair lengths. One `forward_with_types` per pair.
//! The decoder scheduler, `pending_rerank`, and the Qwen3 prompt are not used.

use super::super::chat::json_quote;
use super::super::http::{HttpRequest, write_json};
use super::super::parse_json_body;
use super::{ConnCtx, EncoderWork, check_request_size};
use crate::encoder::EncoderModel;
use crate::json::Json;
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

pub(super) type RerankScores = std::result::Result<Vec<(usize, f32)>, (u16, String)>;

pub(super) struct RerankJob {
    pub pairs: Vec<(Vec<u32>, Vec<u32>)>,
    pub top_n: usize,
    pub tx: mpsc::Sender<RerankScores>,
}

pub(super) fn run_rerank(model: &EncoderModel, job: &RerankJob) -> RerankScores {
    let mut scores = Vec::with_capacity(job.pairs.len());
    for (ids, types) in &job.pairs {
        let score = model.relevance_score(ids, types).map_err(|e| {
            let code = match e {
                crate::Error::Unsupported(_) | crate::Error::InvalidArgument(_) | crate::Error::Format(_) => 400,
                _ => 500,
            };
            (code, e.to_string())
        })?;
        scores.push(score);
    }
    Ok(crate::embed::sort_rerank_scores(&scores, job.top_n))
}

pub(super) fn handle(
    stream: &mut TcpStream,
    req: &HttpRequest,
    job_tx: &mpsc::Sender<EncoderWork>,
    ctx: &ConnCtx,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let Some(query) = root.get("query").and_then(Json::as_str) else {
        return Err(bad("missing string \"query\" field".into()));
    };
    let Some(doc_arr) = root.get("documents").and_then(Json::as_array) else {
        return Err(bad("missing array \"documents\" field".into()));
    };
    if doc_arr.is_empty() {
        return Err(bad("\"documents\" array must not be empty".into()));
    }
    let mut documents = Vec::with_capacity(doc_arr.len());
    for (i, item) in doc_arr.iter().enumerate() {
        match item {
            Json::String(s) => documents.push(s.clone()),
            Json::Object(_) => {
                let Some(t) = item.get("text").and_then(Json::as_str) else {
                    return Err(bad(format!("documents[{i}] object missing string \"text\" field")));
                };
                documents.push(t.to_string());
            }
            _ => return Err(bad(format!("documents[{i}] must be a string or {{\"text\": ...}} object"))),
        }
    }
    let top_n = match root.get("top_n").or_else(|| root.get("top_k")).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"top_n\" must be a positive integer".into()))?;
            let n = usize::try_from(u).map_err(|_| bad("\"top_n\" integer overflow".into()))?;
            if n == 0 {
                return Err(bad("\"top_n\" must be >= 1".into()));
            }
            Some(n)
        }
    };
    let return_documents = root.get("return_documents").and_then(Json::as_bool).unwrap_or(false);
    let instruction = match root.get("instruction").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_str().ok_or_else(|| bad("\"instruction\" must be a string".into()))?),
    };
    if instruction.is_some_and(|s| !s.is_empty()) {
        return Err(bad("\"instruction\" is not supported for a cross-encoder".into()));
    }

    let mut pairs = Vec::with_capacity(documents.len());
    for (di, doc) in documents.iter().enumerate() {
        let (ids, types) = ctx.tok.encode_pair(query, doc).map_err(|e| bad(e.to_string()))?;
        if ids.is_empty() {
            return Err(bad(format!("documents[{di}] encoded to 0 tokens")));
        }
        if ids.len() > ctx.max_seq {
            return Err(bad(format!(
                "context_length_exceeded: rerank document[{di}] requires {} tokens, exceeding server --ctx-size ({})",
                ids.len(),
                ctx.max_seq
            )));
        }
        pairs.push((ids, types));
    }
    let encoded: Vec<Vec<u32>> = pairs.iter().map(|(ids, _)| ids.clone()).collect();
    check_request_size(&encoded, ctx)?;

    let total_tokens: usize = pairs.iter().map(|(ids, _)| ids.len()).sum();
    let keep = top_n.unwrap_or(documents.len());
    let docs_copy = return_documents.then(|| documents.clone());
    let req_id = ctx.next_req.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = mpsc::channel();
    job_tx
        .send(EncoderWork::Rerank(RerankJob { pairs, top_n: keep, tx }))
        .map_err(|_| (503, "server_error", "encoder worker unavailable".into()))?;
    let ranked = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            return Err((code, if code == 400 { "invalid_request_error" } else { "server_error" }, msg));
        }
        Err(_) => return Err((500, "server_error", "encoder worker channel closed".into())),
    };

    let mut results_json = Vec::with_capacity(ranked.len());
    for (idx, score) in ranked {
        let doc_field = match &docs_copy {
            Some(ds) => format!(",\"document\":{{\"text\":{}}}", json_quote(&ds[idx])),
            None => String::new(),
        };
        results_json.push(format!("{{\"index\":{idx},\"relevance_score\":{score}{doc_field}}}"));
    }
    let model_q = json_quote(&ctx.alias);
    let id_q = json_quote(&format!("rerank-rx-{req_id}"));
    let body = format!(
        "{{\"id\":{id_q},\"model\":{model_q},\"results\":[{}],\"usage\":{{\"prompt_tokens\":{total_tokens},\"total_tokens\":{total_tokens}}}}}",
        results_json.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}
