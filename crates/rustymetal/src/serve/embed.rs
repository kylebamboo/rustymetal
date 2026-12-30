//! OpenAI-compatible `POST /v1/embeddings` (`/embeddings`) and Cohere/Jina/reference-server-compatible
//! `POST /v1/rerank` (`/rerank`) HTTP handlers and GPU scheduler jobs.
//!
//! Specification: `docs/FP_CONTRACT_EMBED_RERANK.md`.

use super::chat::json_quote;
use super::embed_parse::{CausalEmbedGuards, ParsedEmbedInput, as_media_spans, materialize_span_arrays, parse_embed_inputs_causal, parse_encoding_format};
use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_json};
use super::parse_json_body;
use crate::embed::{
    EmbedOptions, EmbedPooling, check_causal_embed_inputs_supported, embed_inputs_embeds,
    embed_tokens, encode_f32_le_base64,
};
use crate::json::Json;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::vision::media::{NO_AUDIO_PROJECTOR, NO_PROJECTOR};
use crate::{Error, Result};
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::{Arc, mpsc};

pub(crate) fn resolve_causal_default_pooling(
    cli: Option<crate::bert::Pooling>,
    gguf_pooling_type: Option<u32>,
) -> Result<EmbedPooling> {
    match cli {
        Some(crate::bert::Pooling::Last) => Ok(EmbedPooling::Last),
        Some(crate::bert::Pooling::Mean) => Ok(EmbedPooling::Mean),
        Some(other) => Err(Error::InvalidArgument(format!(
            "unsupported pooling {other:?} for causal model (expected \"last\" or \"mean\")"
        ))),
        None => match gguf_pooling_type {
            Some(1) => Ok(EmbedPooling::Mean),
            Some(3) | None => Ok(EmbedPooling::Last),
            Some(other) => Err(Error::Unsupported(format!(
                "causal model pooling_type = {other} is not supported (expected 1=mean or 3=last)"
            ))),
        },
    }
}

/// Wire format for OpenAI `/v1/embeddings`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EmbedEncodingFormat {
    #[default]
    Float,
    Base64,
}

pub type EmbedReply = std::result::Result<Vec<Vec<f32>>, (u16, String)>;
pub type RerankReply = std::result::Result<(Vec<(usize, f32)>, usize), (u16, String)>;

/// Embedding batch job queued onto the GPU owner thread.
pub struct EmbedJob {
    pub req_id: u64,
    pub inputs: Vec<ParsedEmbedInput>,
    pub opts: EmbedOptions,
    pub tx: mpsc::Sender<EmbedReply>,
}

/// Pre-decode causal host-admission refusal message for `SharedScheduler` setup.
pub(super) fn causal_embed_inputs_refusal(model: &LlamaModel) -> Option<String> {
    check_causal_embed_inputs_supported(model).err().map(|e| e.to_string())
}

/// Evaluate one parsed causal embedding item (text-only or multimodal vision/video) on the GPU thread.
pub(crate) fn run_causal_embed_item(
    model: &LlamaModel,
    item: &mut ParsedEmbedInput,
    opts: EmbedOptions,
) -> Result<Vec<f32>> {
    if item.spans.is_empty() {
        return embed_tokens(model, &item.tokens, opts);
    }
    check_causal_embed_inputs_supported(model)?;
    let max_pos = match model.max_position_embeddings {
        Some(0) => 0,
        other => crate::embed::require_causal_multimodal_max_pos(other)?,
    };
    if max_pos == 0 || item.tokens.len() > max_pos {
        return Err(Error::InvalidArgument(format!(
            "multimodal sequence length {} exceeds max_position_embeddings {max_pos}",
            item.tokens.len()
        )));
    }
    let store = model.media.as_deref().ok_or_else(|| {
        let msg = if item.spans.iter().any(|s| s.modality == crate::mmproj::Modality::Audio) {
            NO_AUDIO_PROJECTOR
        } else {
            NO_PROJECTOR
        };
        Error::InvalidArgument(msg.into())
    })?;
    let mats = materialize_span_arrays(store, &mut item.spans)?;
    let spans = as_media_spans(&mats);
    embed_inputs_embeds(model, &item.tokens, &spans, opts)
}

/// Rerank batch job queued onto the GPU owner thread.
pub struct RerankJob {
    pub req_id: u64,
    pub query: String,
    pub documents: Vec<String>,
    pub instruction: Option<String>,
    pub top_n: Option<usize>,
    pub tx: mpsc::Sender<RerankReply>,
}

/// Handle `POST /v1/embeddings` and `POST /embeddings`.
pub fn handle_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let add_special = root.get("add_special").and_then(Json::as_bool).unwrap_or(true);
    let input_val = root.get("input").or_else(|| root.get("content"));
    let inputs = parse_embed_inputs_causal(
        input_val,
        tok,
        CausalEmbedGuards {
            max_seq: sched.effective_embed_max_seq(),
            host_refusal: sched.causal_embed_inputs_err(),
            missing_model_max_pos: !sched.has_max_position_embeddings(),
        },
        add_special,
        sched.vision(),
        sched.audio(),
    )?;
    let encoding_format = parse_encoding_format(&root)?;

    let pooling = match root.get("pooling_type").or_else(|| root.get("pooling")).filter(|v| !v.is_null()) {
        None => sched.default_embed_pooling(),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| bad("\"pooling_type\" must be a string".into()))?;
            EmbedPooling::parse(s).map_err(|e| bad(e.to_string()))?
        }
    };

    let dimensions = match root.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"dimensions\" must be a positive integer".into()))?;
            let d = usize::try_from(u).map_err(|_| bad("\"dimensions\" integer overflow".into()))?;
            if d == 0 {
                return Err(bad("\"dimensions\" must be >= 1".into()));
            }
            Some(d)
        }
    };

    let normalize = match root.get("normalize").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"normalize\" must be a boolean".into()))?,
    };

    let prompt_tokens: usize = inputs.iter().map(|it| it.tokens.len()).sum();
    let req_id = sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue_embed(EmbedJob {
            req_id,
            inputs,
            opts: EmbedOptions { pooling, dimensions, normalize },
            tx,
        })
        .map_err(|e| e.to_http())?;

    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 {
                if msg.contains("exceeds max_position_embeddings") {
                    "context_length_exceeded"
                } else {
                    "invalid_request_error"
                }
            } else {
                "server_error"
            };
            return Err((code, super::media::vision_error_type(code, &msg, kind), msg));
        }
        Err(_) => return Err((500, "server_error", "scheduler channel closed unexpectedly".into())),
    };

    let mut data_items = Vec::with_capacity(vectors.len());
    for (idx, vec) in vectors.iter().enumerate() {
        let emb_repr = match encoding_format {
            EmbedEncodingFormat::Float => {
                let mut buf = String::with_capacity(vec.len() * 12 + 2);
                buf.push('[');
                for (j, &val) in vec.iter().enumerate() {
                    if j > 0 {
                        buf.push(',');
                    }
                    let _ = write!(buf, "{val}");
                }
                buf.push(']');
                buf
            }
            EmbedEncodingFormat::Base64 => json_quote(&encode_f32_le_base64(vec)),
        };
        data_items.push(format!(
            "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":{emb_repr}}}"
        ));
    }
    let model_q = json_quote(&sched.alias);
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{model_q},\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        data_items.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}

/// Handle `POST /v1/rerank` and `POST /rerank` (Cohere / Jina / reference-server schema).
pub fn handle_rerank(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    if sched.paged_kv() {
        return Err(bad(super::paged::ERR_PAGED_RERANK.into()));
    }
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
    let return_documents = root
        .get("return_documents")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let instruction = match root.get("instruction").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| bad("\"instruction\" must be a string".into()))?
                .to_string(),
        ),
    };

    let (pfx, sufs) = crate::embed::encode_rerank_prompts(
        tok,
        query,
        &documents,
        instruction.as_deref(),
    )
    .map_err(|e| bad(e.to_string()))?;
    for (di, suf) in sufs.iter().enumerate() {
        let need = pfx.len().saturating_add(suf.len());
        if need > sched.ctx_size {
            return Err(bad(format!(
                "context_length_exceeded: rerank document[{di}] requires {need} tokens, exceeding server --ctx-size ({})",
                sched.ctx_size
            )));
        }
    }

    let docs_copy = if return_documents {
        Some(documents.clone())
    } else {
        None
    };

    let req_id = sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue_rerank(RerankJob {
            req_id,
            query: query.to_string(),
            documents,
            instruction,
            top_n,
            tx,
        })
        .map_err(|e| e.to_http())?;

    let (ranked, total_tokens) = match rx.recv() {
        Ok(Ok(res)) => res,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
            return Err((code, kind, msg));
        }
        Err(_) => return Err((500, "server_error", "scheduler channel closed unexpectedly".into())),
    };

    let mut results_json = Vec::with_capacity(ranked.len());
    for (idx, score) in ranked {
        let doc_field = match &docs_copy {
            Some(ds) => format!(",\"document\":{{\"text\":{}}}", json_quote(&ds[idx])),
            None => String::new(),
        };
        results_json.push(format!(
            "{{\"index\":{idx},\"relevance_score\":{score}{doc_field}}}"
        ));
    }
    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&format!("rerank-rx-{req_id}"));
    let body = format!(
        "{{\"id\":{id_q},\"model\":{model_q},\"results\":[{}],\"usage\":{{\"prompt_tokens\":{total_tokens},\"total_tokens\":{total_tokens}}}}}",
        results_json.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}
