//! Dedicated OpenAI- & Ollama-compatible HTTP server for bidirectional [`EncoderModel`]
//! checkpoints (`POST /v1/embeddings`, `POST /embeddings`, `POST /api/embed`,
//! `POST /v1/rerank`, `POST /rerank`, `GET /health`, `GET /v1/models`).
//!
//! Connections go through a bounded queue to a fixed pool of HTTP workers (as the decoder
//! server); one model thread runs the forwards. Every request is bounded ([`EncoderLimits`]):
//! input count, total tokens, and the attention score memory of each forward (requests are
//! split into micro-batches that fit; a single input that cannot fit is refused with `413`).

use super::chat::json_quote;
use super::embed::EmbedEncodingFormat;
use super::embed_parse::{ParsedEmbedInput, as_media_spans, materialize_span_arrays, parse_embed_inputs_media_with_check, parse_encoding_format};
use super::engine::{AudioFront, VisionFront};
use super::http::{DEFAULT_REQUEST_READ_TIMEOUT, HttpRequest, write_error, write_json};
use super::ingress::{self, IngressHandler, IngressSizing, IngressSpec, Lane};
use super::{ServeConfig, check_auth, parse_json_body};
use crate::bert::Pooling;
use crate::embed::encode_f32_le_base64;
use crate::encoder::EncoderModel;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::vision::media::MediaStore;
use crate::{Error, Result};
use std::fmt::Write as _;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

type EncoderReply = std::result::Result<Vec<Vec<f32>>, (u16, String)>;

mod control;

#[path = "encoder_rerank.rs"]
mod encoder_rerank;

enum EncoderWork {
    Embed(EncoderJob),
    Rerank(encoder_rerank::RerankJob),
}

struct EncoderJob {
    inputs: Vec<ParsedEmbedInput>,
    pooling: Option<Pooling>,
    dimensions: Option<usize>,
    normalize: Option<bool>,
    tx: mpsc::Sender<EncoderReply>,
}

/// Per-server bounds of the encoder HTTP server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderLimits {
    /// HTTP worker threads (each serves one connection at a time).
    pub http_workers: usize,
    /// Accepted connections waiting for a worker; beyond it new connections get `503`.
    pub max_queued_conns: usize,
    /// Inputs per request (`413` above).
    pub max_inputs: usize,
    /// Tokens per request, summed over its inputs (`413` above).
    pub max_total_tokens: usize,
    /// Bytes of attention scores one forward may materialise
    /// (see `attention_scratch_bytes`); larger requests run in micro-batches,
    /// a single input over it is refused (`413`).
    pub attn_bytes_budget: usize,
}

impl EncoderLimits {
    /// The defaults for `cfg`: `max(4 * slots, 8)` work workers (no 32-worker cap), 4 queued
    /// connections per worker, 2048 inputs / 300k tokens per request (the OpenAI limits), and
    /// 8 GiB of attention scores per forward.
    pub fn for_config(cfg: &ServeConfig) -> EncoderLimits {
        let http_workers = cfg.slots.saturating_mul(4).clamp(8, ingress::MAX_GENERATION_WORKERS);
        EncoderLimits {
            http_workers,
            max_queued_conns: http_workers.saturating_mul(4),
            max_inputs: 2048,
            max_total_tokens: 300_000,
            attn_bytes_budget: 8 << 30,
        }
    }
}

/// Decoder-only options an encoder server cannot honour: refused instead of ignored.
pub fn refuse_decoder_options(cfg: &ServeConfig) -> Result<()> {
    let kv = &cfg.kv_config;
    for (set, what) in [
        (cfg.loop_guard.is_some(), "--loop-guard"),
        (!cfg.lora.is_empty() || cfg.lora_init_without_apply, "--lora (LoRA adapters)"),
        (cfg.fuse_adapter.is_some(), "--fuse-adapter"),
        (cfg.wsp_patch.is_some() || cfg.wsp_scales.is_any_set(), "WSP patch / scale options"),
        (cfg.mtp_draft_k.is_some(), "--mtp (MTP drafting)"),
        (cfg.mtp_model.is_some(), "--mtp-model"),
        (
            cfg.pruned_draft_head.is_enabled() || cfg.pruned_draft_head_table.is_some(),
            "--pruned-draft-head (MTP pruned draft head)",
        ),
        (cfg.persist.slot_save_path.is_some(), "--slot-save-path"),
        (cfg.persist.cache_disk.is_some(), "--cache-disk"),
        (cfg.persist.context_shift, "--context-shift"),
        (cfg.reasoning_cache_policy != Default::default(), "--reasoning-cache-policy"),
        (cfg.sort_tools, "--sort-tools"),
        (cfg.rewind_slots.is_some() || cfg.rewind_budget_mib.is_some(), "--rewind-*"),
        (cfg.profile != super::ServeProfile::Auto || cfg.coop_prefill_chunk.is_some(), "--profile / --coop-prefill-chunk"),
        (!cfg.arch_sampling_defaults, "--no-arch-sampling-defaults"),
        (!cfg.sampling_defaults.is_empty(), "sampling default options (--temp/--top-p/--top-k/--min-p/--presence-penalty)"),
        (cfg.paged_kv, "--paged-kv"),
        (cfg.persist.kv_spill.enabled() || cfg.persist.kv_spill.explicit, "KV spill options (--kv-spill-*)"),
        (cfg.loop_passes.is_some(), "--loop-passes"),
        (cfg.autotune || cfg.recalibrate, "--autotune / --recalibrate"),
        (kv.window.is_some() || kv.sinks != 0 || kv.quant.is_some() || kv.store_dtype.is_some() || kv.dyadic_sparse.is_some(), "KV cache options (--kv-*)"),
    ] {
        if set {
            return Err(Error::InvalidArgument(format!("{what} does not apply to a bidirectional encoder model")));
        }
    }
    Ok(())
}

/// Serve a bidirectional [`EncoderModel`] on `listener` until `shutdown` is signalled, with
/// [`EncoderLimits::for_config`].
pub fn serve_encoder_with_listener(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let limits = EncoderLimits::for_config(&cfg);
    serve_encoder_with_limits_and_vision(model, tok, cfg, None, listener, shutdown, limits)
}

/// Serve a bidirectional [`EncoderModel`] with an optional attached vision [`crate::vision::media::MediaStore`].
pub fn serve_encoder_with_vision(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    vision_store: Option<Arc<crate::vision::media::MediaStore>>,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let limits = EncoderLimits::for_config(&cfg);
    serve_encoder_with_limits_and_vision(model, tok, cfg, vision_store, listener, shutdown, limits)
}

/// [`serve_encoder_with_listener`] with explicit [`EncoderLimits`].
pub fn serve_encoder_with_limits(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
    limits: EncoderLimits,
) -> Result<()> {
    serve_encoder_with_limits_and_vision(model, tok, cfg, None, listener, shutdown, limits)
}

/// [`serve_encoder_with_vision`] with explicit [`EncoderLimits`].
pub fn serve_encoder_with_limits_and_vision(
    model: EncoderModel,
    tok: Tokenizer,
    cfg: ServeConfig,
    vision_store: Option<Arc<crate::vision::media::MediaStore>>,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
    limits: EncoderLimits,
) -> Result<()> {
    refuse_decoder_options(&cfg)?;
    if cfg.default_pooling == Some(Pooling::None) {
        return Err(Error::InvalidArgument(
            "pooling_type \"none\" is not supported on /v1/embeddings".into(),
        ));
    }
    if limits.http_workers == 0 || limits.max_inputs == 0 || limits.max_total_tokens == 0 {
        return Err(Error::InvalidArgument("encoder server limits must be >= 1".into()));
    }
    let vision = match &vision_store {
        Some(store) if store.config().is_some() => {
            let cfg = store.config().ok_or_else(|| Error::Internal("media store without a projector".into()))?;
            let (_, pad, _) = cfg.kind.marker_parts();
            let pad_id = tok.token_to_id(pad).ok_or_else(|| Error::Format(format!("the tokenizer has no {pad} token")))?;
            Some(VisionFront { store: store.clone(), marker: cfg.kind.prompt_marker(), pad_id })
        }
        _ => None,
    };
    let audio = match &vision_store {
        Some(store) => match (store.audio_prompt_marker(), store.audio_marker_ids()) {
            (Some(marker), Some((_, pad_id, _))) => Some(AudioFront { store: store.clone(), marker: marker.to_string(), pad_id }),
            _ => None,
        },
        None => None,
    };
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let ctx = ConnCtx {
        tok,
        next_req: AtomicU64::new(1),
        alias: cfg.alias.clone(),
        api_key: cfg.api_key.clone(),
        max_seq: model.max_seq_len().min(cfg.ctx_size),
        limits,
        heads: model.num_heads(),
        always_unfused: model.attention_always_unfused(),
        default_pooling: cfg.default_pooling,
        vision,
        audio,
    };
    let read_timeout = cfg.request_read_timeout.unwrap_or(DEFAULT_REQUEST_READ_TIMEOUT);
    let spec = IngressSpec {
        sizing: IngressSizing::for_encoder(limits.http_workers, limits.max_queued_conns),
        write_timeout: Duration::from_secs(60),
        ingress_full_error: (503, "server_busy", "too many concurrent HTTP connections"),
    };
    let (job_tx, job_rx) = mpsc::channel::<EncoderWork>();
    std::thread::scope(|outer| {
        let model_store = vision_store.clone();
        outer.spawn(move || {
            let idle_interval = model_store.as_deref().and_then(MediaStore::vision_idle_poll_interval);
            loop {
                let next = match idle_interval {
                    Some(interval) => job_rx.recv_timeout(interval),
                    None => job_rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
                };
                if let Some(store) = model_store.as_deref() {
                    store.evict_idle_encoders(Instant::now());
                }
                let work = match next {
                    Ok(work) => work,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                };
                match work {
                    EncoderWork::Embed(mut job) => {
                        let res = run_encoder_job(&model, model_store.as_deref(), &mut job, limits.attn_bytes_budget);
                        let _ = job.tx.send(res);
                    }
                    EncoderWork::Rerank(job) => {
                        let res = encoder_rerank::run_rerank(&model, &job);
                        let _ = job.tx.send(res);
                    }
                }
            }
        });
        {
            let handler = EncoderIngress {
                job_tx: Mutex::new(job_tx),
                ctx: &ctx,
                shutdown: &shutdown,
                read_timeout,
                metrics: cfg.metrics,
            };
            std::thread::scope(|inner| {
                let queues = ingress::spawn_dual_lane(inner, listener, spec, &handler);
                while !shutdown.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                queues.close();
                ingress::wake_listener(addr);
            });
        }
    });
    Ok(())
}

struct EncoderIngress<'a> {
    job_tx: Mutex<mpsc::Sender<EncoderWork>>,
    ctx: &'a ConnCtx,
    shutdown: &'a AtomicBool,
    read_timeout: Duration,
    metrics: bool,
}

impl IngressHandler for EncoderIngress<'_> {
    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    fn read_timeout(&self) -> Duration {
        self.read_timeout
    }

    fn check_auth(&self, req: &HttpRequest) -> bool {
        check_auth(req, self.ctx.api_key.as_deref())
    }

    fn unauth_message(&self) -> &'static str {
        "invalid or missing API key"
    }

    fn classify(&self, method: &str, path: &str) -> Lane {
        ingress::classify_encoder_lane(method, path)
    }

    fn handle_control(&self, stream: &mut TcpStream, req: HttpRequest) {
        control::handle_encoder_control(stream, &req, self.ctx, self.metrics);
    }

    fn handle_generation(&self, stream: &mut TcpStream, req: HttpRequest) {
        let Ok(tx) = self.job_tx.lock().map(|g| g.clone()) else {
            let _ = write_error(stream, 500, "server_error", "encoder queue lock poisoned");
            return;
        };
        handle_encoder_work(stream, &req, &tx, self.ctx);
    }

    fn on_generation_full(&self, stream: &mut TcpStream, req: &HttpRequest) {
        ingress::write_lane_full_429(stream, &req.path, "encoder request queue is full");
    }
}

/// What every HTTP worker shares.
struct ConnCtx {
    tok: Tokenizer,
    /// First rerank response id is `rerank-rx-1`.
    next_req: AtomicU64,
    alias: String,
    api_key: Option<String>,
    max_seq: usize,
    limits: EncoderLimits,
    heads: usize,
    always_unfused: bool,
    default_pooling: Option<Pooling>,
    vision: Option<VisionFront>,
    audio: Option<AudioFront>,
}

/// `F32` attention-score bytes one forward over `b` sequences padded to `t` materialises
/// (scores + probabilities, plus the shared bias), when it takes the unfused path: always for
/// biased models (ALiBi, T5), else only for a ragged batch. `0` for the fused attention.
pub(crate) fn attention_scratch_bytes(heads: usize, always_unfused: bool, b: usize, t: usize, ragged: bool) -> usize {
    if !always_unfused && !ragged {
        return 0;
    }
    let per = heads.saturating_mul(t).saturating_mul(t).saturating_mul(4);
    per.saturating_mul(2 * b + usize::from(always_unfused))
}

/// Contiguous micro-batches of `inputs` whose forwards fit `budget` (a lone input always
/// forms its own batch; the caller has refused inputs that cannot fit alone).
fn micro_batches(lens: &[usize], heads: usize, always_unfused: bool, budget: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = vec![];
    let mut start = 0;
    while start < lens.len() {
        let mut end = start + 1;
        while end < lens.len() {
            let window = &lens[start..=end];
            let t = window.iter().copied().max().unwrap_or(0);
            let ragged = window.iter().any(|&l| l != t);
            if attention_scratch_bytes(heads, always_unfused, window.len(), t, ragged) > budget {
                break;
            }
            end += 1;
        }
        out.push(start..end);
        start = end;
    }
    out
}

fn run_encoder_job(
    model: &EncoderModel,
    vision_store: Option<&crate::vision::media::MediaStore>,
    job: &mut EncoderJob,
    budget: usize,
) -> EncoderReply {
    let lens: Vec<usize> = job.inputs.iter().map(|it| it.tokens.len()).collect();
    let mut rows = Vec::with_capacity(job.inputs.len());
    let (pooling, dimensions, normalize) = (job.pooling, job.dimensions, job.normalize);
    for r in micro_batches(&lens, model.num_heads(), model.attention_always_unfused(), budget) {
        rows.extend(run_encoder_batch(model, vision_store, &mut job.inputs[r], pooling, dimensions, normalize)?);
    }
    Ok(rows)
}

fn run_encoder_batch(
    model: &EncoderModel,
    vision_store: Option<&crate::vision::media::MediaStore>,
    inputs: &mut [ParsedEmbedInput],
    pooling: Option<Pooling>,
    dimensions: Option<usize>,
    normalize: Option<bool>,
) -> EncoderReply {
    let any_media = inputs.iter().any(|it| !it.spans.is_empty());
    let arr = if !any_media {
        if inputs.len() == 1 {
            model
                .embed(&inputs[0].tokens, pooling, dimensions, normalize)
                .map_err(|e| (400, e.to_string()))?
        } else {
            let refs: Vec<&[u32]> = inputs.iter().map(|it| it.tokens.as_slice()).collect();
            model
                .embed_batch(&refs, pooling, dimensions, normalize)
                .map_err(|e| (400, e.to_string()))?
        }
    } else {
        let store = vision_store.ok_or_else(|| (400u16, crate::vision::media::NO_PROJECTOR.to_string()))?;
        let mut mat_all = Vec::with_capacity(inputs.len());
        for it in inputs.iter_mut() {
            let has_vision = it.spans.iter().any(|span| span.modality == crate::mmproj::Modality::Vision);
            let arrays = materialize_span_arrays(store, &mut it.spans).map_err(|e| {
                if has_vision { super::media::vision_worker_error(e) } else { (400, e.to_string()) }
            })?;
            mat_all.push(arrays);
        }
        let span_vecs: Vec<Vec<crate::embed::MediaSpan<'_>>> = mat_all.iter().map(|m| as_media_spans(m)).collect();
        if inputs.len() == 1 {
            model
                .embed_inputs_embeds(&inputs[0].tokens, &span_vecs[0], pooling, dimensions, normalize)
                .map_err(|e| (400, e.to_string()))?
        } else {
            let items: Vec<(&[u32], &[crate::embed::MediaSpan<'_>])> = inputs
                .iter()
                .zip(&span_vecs)
                .map(|(it, sp)| (it.tokens.as_slice(), sp.as_slice()))
                .collect();
            model
                .embed_batch_inputs_embeds(&items, pooling, dimensions, normalize)
                .map_err(|e| (400, e.to_string()))?
        }
    };
    let vals = arr.to_vec().map_err(|e| (500, e.to_string()))?;
    if vals.iter().any(|x| !x.is_finite()) {
        return Err((500, "encoder readout produced non-finite values".into()));
    }
    if inputs.len() == 1 {
        Ok(vec![vals])
    } else {
        let d = arr.shape()[1];
        Ok(vals.chunks_exact(d).map(|c| c.to_vec()).collect())
    }
}

/// `413` for a request over the per-request bounds (input count, total tokens, or an input
/// whose own forward exceeds the attention budget).
fn check_request_lengths(lens: &[usize], ctx: &ConnCtx) -> std::result::Result<(), (u16, &'static str, String)> {
    let too_large = |m: String| (413u16, "request_too_large", m);
    let l = &ctx.limits;
    if lens.len() > l.max_inputs {
        return Err(too_large(format!("{} inputs exceed the limit of {} per request", lens.len(), l.max_inputs)));
    }
    let total: usize = lens.iter().copied().sum();
    if total > l.max_total_tokens {
        return Err(too_large(format!("{total} tokens exceed the limit of {} per request", l.max_total_tokens)));
    }
    if let Some(&longest) = lens.iter().max() {
        let need = attention_scratch_bytes(ctx.heads, ctx.always_unfused, 1, longest, false);
        if need > l.attn_bytes_budget {
            return Err(too_large(format!(
                "an input of {longest} tokens needs {need} bytes of attention scores, over the budget of {}",
                l.attn_bytes_budget
            )));
        }
    }
    Ok(())
}

fn check_request_size(inputs: &[Vec<u32>], ctx: &ConnCtx) -> std::result::Result<(), (u16, &'static str, String)> {
    let lens: Vec<usize> = inputs.iter().map(Vec::len).collect();
    check_request_lengths(&lens, ctx)
}

fn handle_encoder_work(stream: &mut TcpStream, req: &HttpRequest, job_tx: &mpsc::Sender<EncoderWork>, ctx: &ConnCtx) {
    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("POST", "/v1/rerank" | "/rerank") => {
            if !super::media::refuse_video_outside_embeddings(stream, req)
                && let Err((code, kind, msg)) = encoder_rerank::handle(stream, req, job_tx, ctx)
            {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/embeddings" | "/embeddings") => {
            if let Err((code, kind, msg)) = handle_openai_embeddings(stream, req, job_tx, ctx) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/api/embed") => {
            if let Err((code, kind, msg)) = handle_ollama_embed(stream, req, job_tx, ctx) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        _ => {
            let _ = write_error(stream, 404, "not_found", &format!("unknown endpoint {} {path}", req.method));
        }
    }
}

fn handle_openai_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    job_tx: &mpsc::Sender<EncoderWork>,
    ctx: &ConnCtx,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let root = parse_json_body(req)?;
    let add_special = root.get("add_special").and_then(Json::as_bool).unwrap_or(true);
    let inputs = parse_embed_inputs_media_with_check(
        root.get("input").or_else(|| root.get("content")),
        &ctx.tok,
        ctx.max_seq,
        add_special,
        ctx.vision.as_ref(),
        ctx.audio.as_ref(),
        |lens| check_request_lengths(lens, ctx),
    )?;
    let encoding_format = parse_encoding_format(&root)?;
    let pooling = match root.get("pooling_type").or_else(|| root.get("pooling")).filter(|v| !v.is_null()) {
        None => ctx.default_pooling,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| bad("\"pooling_type\" must be a string".into()))?;
            let p = Pooling::parse(s).map_err(|e| bad(e.to_string()))?;
            if p == Pooling::None {
                return Err(bad("pooling_type \"none\" is not supported on /v1/embeddings".into()));
            }
            Some(p)
        }
    };
    let dimensions = match root.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad("\"dimensions\" must be a positive integer".into()))?;
            let d = usize::try_from(u).map_err(|_| bad("\"dimensions\" overflow".into()))?;
            if d == 0 {
                return Err(bad("\"dimensions\" must be >= 1".into()));
            }
            Some(d)
        }
    };
    let normalize = match root.get("normalize").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_bool().ok_or_else(|| bad("\"normalize\" must be a boolean".into()))?),
    };

    let prompt_tokens: usize = inputs.iter().map(|it| it.tokens.len()).sum();
    let (tx, rx) = mpsc::channel();
    job_tx
        .send(EncoderWork::Embed(EncoderJob { inputs, pooling, dimensions, normalize, tx }))
        .map_err(|_| (503, "server_error", "encoder worker unavailable".into()))?;
    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
            return Err((code, super::media::vision_error_type(code, &msg, kind), msg));
        }
        Err(_) => return Err((500, "server_error", "encoder worker channel closed".into())),
    };

    let mut data_items = Vec::with_capacity(vectors.len());
    for (idx, vec) in vectors.iter().enumerate() {
        let emb_repr = match encoding_format {
            EmbedEncodingFormat::Float => format_f32_array(vec),
            EmbedEncodingFormat::Base64 => json_quote(&encode_f32_le_base64(vec)),
        };
        data_items.push(format!("{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":{emb_repr}}}"));
    }
    let model_q = json_quote(&ctx.alias);
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{model_q},\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        data_items.join(",")
    );
    let _ = write_json(stream, 200, &body);
    Ok(())
}

fn handle_ollama_embed(
    stream: &mut TcpStream,
    req: &HttpRequest,
    job_tx: &mpsc::Sender<EncoderWork>,
    ctx: &ConnCtx,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let inputs = parse_embed_inputs_media_with_check(
        root.get("input"),
        &ctx.tok,
        ctx.max_seq,
        true,
        ctx.vision.as_ref(),
        ctx.audio.as_ref(),
        |lens| check_request_lengths(lens, ctx),
    )?;
    let (tx, rx) = mpsc::channel();
    job_tx
        .send(EncoderWork::Embed(EncoderJob { inputs, pooling: ctx.default_pooling, dimensions: None, normalize: None, tx }))
        .map_err(|_| (503, "server_error", "encoder worker unavailable".into()))?;
    let vectors = match rx.recv() {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
            return Err((code, super::media::vision_error_type(code, &msg, kind), msg));
        }
        Err(_) => return Err((500, "server_error", "encoder worker channel closed".into())),
    };
    let rows: Vec<String> = vectors.iter().map(|v| format_f32_array(v)).collect();
    let body = format!("{{\"model\":{},\"embeddings\":[{}]}}", json_quote(&ctx.alias), rows.join(","));
    let _ = write_json(stream, 200, &body);
    Ok(())
}

fn format_f32_array(vec: &[f32]) -> String {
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

#[cfg(test)]
#[path = "../../tests/multimodal/encoded_video_http/admission.rs"]
mod video_admission_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_sparse_kv_on_encoder() {
        let cfg = ServeConfig {
            kv_config: crate::kvcache::KvCacheConfig {
                dyadic_sparse: Some(crate::kvcache::DyadicSparseConfig::new(8)),
                ..Default::default()
            },
            ..ServeConfig::default()
        };
        assert!(matches!(
            refuse_decoder_options(&cfg),
            Err(Error::InvalidArgument(msg)) if msg.contains("KV cache options (--kv-*)")
        ));
    }

    #[test]
    fn refuses_mtp_model_on_encoder() {
        let err = refuse_decoder_options(&ServeConfig {
            mtp_model: Some("/tmp/mtp.gguf".into()),
            ..ServeConfig::default()
        })
        .unwrap_err();
        assert_eq!(
            err,
            Error::InvalidArgument("--mtp-model does not apply to a bidirectional encoder model".into())
        );
    }

    #[test]
    fn refuses_explicit_rewind_allows_default() {
        assert!(refuse_decoder_options(&ServeConfig::default()).is_ok());
        for bad_cfg in [
            ServeConfig { rewind_slots: Some(4), ..ServeConfig::default() },
            ServeConfig { rewind_slots: Some(0), ..ServeConfig::default() },
            ServeConfig { rewind_budget_mib: Some(512), ..ServeConfig::default() },
            ServeConfig { rewind_budget_mib: Some(0), ..ServeConfig::default() },
        ] {
            let err = refuse_decoder_options(&bad_cfg).unwrap_err();
            assert!(
                matches!(err, Error::InvalidArgument(ref m) if m == "--rewind-* does not apply to a bidirectional encoder model"),
                "{err:?}"
            );
        }
    }

    #[test]
    fn refuses_explicit_reasoning_policy_and_tool_sorting() {
        use crate::serve::chat::render::ReasoningCachePolicy;
        for (cfg, flag) in [
            (ServeConfig { reasoning_cache_policy: ReasoningCachePolicy::Off, ..ServeConfig::default() }, "--reasoning-cache-policy"),
            (ServeConfig { sort_tools: true, ..ServeConfig::default() }, "--sort-tools"),
        ] {
            let err = refuse_decoder_options(&cfg).unwrap_err();
            assert!(matches!(err, Error::InvalidArgument(ref message)
                if message == &format!("{flag} does not apply to a bidirectional encoder model")));
        }
    }

    #[test]
    fn refuses_profile_and_coop_chunk() {
        const WANT: &str = "--profile / --coop-prefill-chunk does not apply to a bidirectional encoder model";
        assert!(refuse_decoder_options(&ServeConfig::default()).is_ok());
        for profile in [
            super::super::ServeProfile::Interactive,
            super::super::ServeProfile::Code,
            super::super::ServeProfile::Desktop,
            super::super::ServeProfile::Team,
            super::super::ServeProfile::Batch,
        ] {
            let err = refuse_decoder_options(&ServeConfig { profile, ..ServeConfig::default() }).unwrap_err();
            assert!(matches!(err, Error::InvalidArgument(ref m) if m == WANT), "{profile:?}: {err:?}");
        }
        let err = refuse_decoder_options(&ServeConfig {
            coop_prefill_chunk: Some(256),
            ..ServeConfig::default()
        })
        .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(ref m) if m == WANT), "{err:?}");
    }

    #[test]
    fn refuses_paged_kv() {
        let err = refuse_decoder_options(&ServeConfig {
            paged_kv: true,
            ..ServeConfig::default()
        })
        .unwrap_err();
        assert_eq!(
            err,
            Error::InvalidArgument("--paged-kv does not apply to a bidirectional encoder model".into())
        );
    }

    #[test]
    fn refuses_loop_passes() {
        let err = refuse_decoder_options(&ServeConfig {
            loop_passes: Some(2),
            ..ServeConfig::default()
        })
        .unwrap_err();
        assert_eq!(
            err,
            Error::InvalidArgument("--loop-passes does not apply to a bidirectional encoder model".into())
        );
    }

    #[test]
    fn refuses_fuse_adapter_on_encoder() {
        let err = refuse_decoder_options(&ServeConfig {
            fuse_adapter: Some("/tmp/ad".into()),
            ..ServeConfig::default()
        })
        .unwrap_err();
        assert_eq!(
            err,
            Error::InvalidArgument("--fuse-adapter does not apply to a bidirectional encoder model".into())
        );
    }

    #[test]
    fn refuses_autotune_and_recalibrate() {
        const WANT: &str = "--autotune / --recalibrate does not apply to a bidirectional encoder model";
        assert!(refuse_decoder_options(&ServeConfig::default()).is_ok());
        for cfg in [
            ServeConfig { autotune: true, ..ServeConfig::default() },
            ServeConfig { recalibrate: true, ..ServeConfig::default() },
        ] {
            let err = refuse_decoder_options(&cfg).unwrap_err();
            assert_eq!(err, Error::InvalidArgument(WANT.into()));
        }
    }
}
