//! Cooperative single-GPU-thread multi-slot inference scheduler (`--slots N`).
//!
//! One owner thread holds [`LlamaModel`], [`Tokenizer`], and `N` independent [`KvCache`] slots in
//! unified memory (`1x` model weight footprint regardless of `--slots`). Active slots interleave
//! chunked prompt prefill (`prefill_chunk` tokens/tick) and single-token decode (`1` token/tick)
//! round-robin, materializing `slot.cache.arrays()` via [`crate::eval`] on every tick, with
//! automatic multi-turn prefix KV cache reuse and LRU slot eviction.

use super::chat::{ChatRenderConfig, ThoughtProtocol};
use super::embed::{EmbedJob, RerankJob};
use super::tools::{ParsedToolCall, ToolCallDelta, ToolDef, ToolFamily};
use super::watcher::{DisconnectGuard, DisconnectWatcher};
use crate::grammar::{Grammar, GrammarActivation};
use crate::random::SamplerChainParams;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

mod admit;
#[path = "aux_lane.rs"]
pub(super) mod aux_lane;
pub(in crate::serve) mod slot_ops;
pub(in crate::serve) mod tick;

pub use tick::run_engine_loop;
pub use super::radix::prefix_diag::{PrefixBreak, PrefixBreakReason};

#[derive(Default)]
pub struct GenerationCache {
    lane: aux_lane::RequestLane,
    pub(super) layout: Option<super::radix::prefix_diag::PromptLayout>,
    pub(super) visible: String,
    pub(super) thought_seen: bool,
    pub(super) reasoning: Option<super::chat::render::reasoning_cache::ReasoningTurn>,
    pub(super) completion: Option<JobEvent>,
    pub(super) response_anchor: Option<Arc<super::responses::store::PendingAnchor>>,
    pub(super) kv_spill: Option<Arc<super::ctx_shift::RequestSpillState>>,
    pub(super) escalate_exact: bool,
    pub(super) loop_depth: Option<usize>,
    pub subspace: crate::steer::bank::SubspaceOverlay,
}

impl GenerationCache {
    pub(super) fn lane_only(req: &super::http::HttpRequest, root: &crate::json::Json) -> Self {
        Self { lane: aux_lane::classify(req, root), ..Self::default() }
    }

    pub(super) fn request(
        req: &super::http::HttpRequest, root: &crate::json::Json, tools: &[ToolDef],
        encoded: &mut super::chat::EncodedChat, original_len: usize,
    ) -> Self {
        let lane = aux_lane::classify(req, root);
        let reasoning = encoded.reasoning_turn.take()
            .filter(|_| lane != aux_lane::RequestLane::Aux && encoded.tokens.len() == original_len);
        let layout = super::radix::prefix_diag::PromptLayout::from_request(root, tools)
            .with_boundaries(encoded.system_prefix_len, encoded.tools_prefix_start);
        Self { lane, layout: Some(layout), reasoning, ..Self::default() }
    }
}


/// Streaming / completion events emitted by a slot to its waiting HTTP connection.
#[derive(Debug)]
pub enum JobEvent {
    Admitted { reused_tokens: usize, break_info: PrefixBreak, cache_enabled: bool },
    Delta {
        reasoning: String,
        content: String,
        tool_calls: Vec<ToolCallDelta>,
        /// Per-token logprobs for the tokens behind this delta (empty unless requested).
        logprobs: Vec<super::logprobs::TokenLogprob>,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        reused_tokens: usize,
        completion_tokens: usize,
        tool_calls: Vec<ParsedToolCall>,
    },
    Error {
        code: u16,
        message: String,
    },
}

/// Request queued from an HTTP worker thread onto the GPU scheduler.
pub struct GenerationJob {
    pub cache: GenerationCache,
    pub req_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub system_prefix_len: usize,
    /// Tool calls already in the prompt's history (Kimi numbers new call ids after them).
    pub history_calls: usize,
    pub explicit_prefix_len: Option<usize>,
    pub cache_prompt: bool,
    pub stream: bool,
    pub protocol: ThoughtProtocol,
    pub split_reasoning: bool,
    pub max_new: usize,
    pub params: SamplerChainParams,
    pub custom_dry_breakers: bool,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub grammar: Option<(Grammar, GrammarActivation)>,
    pub tools: Option<(ToolFamily, Vec<ToolDef>)>,
    /// `logit_bias` + logprob capture (`Default` = neither).
    pub ext: super::logprobs::SampleExt,
    /// LoRA adapter set the request runs with (empty: the base model / `model.adapter`).
    pub lora: super::lora_set::AdapterSetKey,
    /// Images of the prompt (their media ids are in `prompt_tokens`); encoded at admission.
    pub media: Vec<crate::vision::media::PendingImage>,
    /// Audio clips of the prompt (their `AUDIO_BIT` media ids are in `prompt_tokens`); encoded at admission.
    pub audio: Vec<crate::vision::media::PendingAudio>,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

impl GenerationJob {
    pub fn has_media(&self) -> bool { !self.media.is_empty() || !self.audio.is_empty() }
    pub(super) fn is_aux(&self) -> bool { self.cache.lane == aux_lane::RequestLane::Aux }
    pub(super) fn allow_spec(&self) -> bool { self.allow_native_mtp() && self.cache.subspace.is_off() }
    pub(super) fn allow_native_mtp(&self) -> bool { !self.is_aux() && self.cache.loop_depth.is_none() }
    pub(super) fn needs_slot_step(&self) -> bool { self.is_aux() || self.cache.loop_depth.is_some() || !self.cache.subspace.is_off() }

    pub(super) fn max_prefix_reuse(&self) -> usize {
        // Always replay the final prompt token under the current request readout.
        let end = self.prompt_tokens.len().saturating_sub(1);
        self.cache.reasoning.as_ref().and_then(|turn| turn.anchor).map_or(end, |anchor| {
            end.min(anchor.saturating_sub(1))
        })
    }
}

/// Public snapshot of one server slot (`GET /slots`).
#[derive(Clone, Debug)]
pub struct SlotStatus {
    pub id: usize,
    pub is_processing: bool,
    pub req_id: Option<u64>,
    pub n_ctx: usize,
    pub n_past: usize,
    pub n_decoded: usize,
    pub rewind_ring_entries: usize,
    pub rewind_ring_cap: usize,
    pub rewind_ring_bytes: usize,
    pub rewind_ring_hits: u64,
    pub rewind_anchor_tokens: usize,
}

struct AtomicSlotStatus {
    id: usize,
    n_ctx: usize,
    is_processing: AtomicBool,
    req_id: AtomicU64, // 0 => None
    n_past: AtomicUsize,
    n_decoded: AtomicUsize,
    rewind_ring_entries: AtomicUsize,
    rewind_ring_cap: AtomicUsize,
    rewind_ring_bytes: AtomicUsize,
    rewind_ring_hits: AtomicU64,
    rewind_anchor_tokens: AtomicUsize,
}

impl AtomicSlotStatus {
    fn new(id: usize, n_ctx: usize) -> Self {
        AtomicSlotStatus {
            id,
            n_ctx,
            is_processing: AtomicBool::new(false),
            req_id: AtomicU64::new(0),
            n_past: AtomicUsize::new(0),
            n_decoded: AtomicUsize::new(0),
            rewind_ring_entries: AtomicUsize::new(0),
            rewind_ring_cap: AtomicUsize::new(0),
            rewind_ring_bytes: AtomicUsize::new(0),
            rewind_ring_hits: AtomicU64::new(0),
            rewind_anchor_tokens: AtomicUsize::new(0),
        }
    }

    fn store(&self, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        self.req_id.store(req_id.unwrap_or(0), Ordering::Relaxed);
        self.n_past.store(n_past, Ordering::Relaxed);
        self.n_decoded.store(n_decoded, Ordering::Relaxed);
        self.is_processing.store(is_processing, Ordering::Release);
    }

    fn store_rewind(&self, st: super::radix::SlotRewindStatus) {
        self.rewind_ring_entries.store(st.entries, Ordering::Relaxed);
        self.rewind_ring_cap.store(st.cap, Ordering::Relaxed);
        self.rewind_ring_bytes.store(st.bytes, Ordering::Relaxed);
        self.rewind_ring_hits.store(st.hits, Ordering::Relaxed);
        self.rewind_anchor_tokens.store(st.anchor_tokens, Ordering::Relaxed);
    }

    fn snapshot(&self) -> SlotStatus {
        let is_processing = self.is_processing.load(Ordering::Acquire);
        let raw_id = self.req_id.load(Ordering::Relaxed);
        SlotStatus {
            id: self.id,
            is_processing,
            req_id: (raw_id != 0).then_some(raw_id),
            n_ctx: self.n_ctx,
            n_past: self.n_past.load(Ordering::Relaxed),
            n_decoded: self.n_decoded.load(Ordering::Relaxed),
            rewind_ring_entries: self.rewind_ring_entries.load(Ordering::Relaxed),
            rewind_ring_cap: self.rewind_ring_cap.load(Ordering::Relaxed),
            rewind_ring_bytes: self.rewind_ring_bytes.load(Ordering::Relaxed),
            rewind_ring_hits: self.rewind_ring_hits.load(Ordering::Relaxed),
            rewind_anchor_tokens: self.rewind_anchor_tokens.load(Ordering::Relaxed),
        }
    }
}

/// Reason an enqueue onto a model's [`SharedScheduler`] was rejected.
#[derive(Debug, Clone)]
pub enum EnqueueError {
    /// Per-model `max_queue_depth` reached (HTTP 429 for this model only).
    QueueFull { limit: usize },
    /// Server or model is shutting down / draining (HTTP 503).
    Shutdown,
    /// Internal lock error (HTTP 500).
    Internal(String),
}

impl EnqueueError {
    pub fn to_http(&self) -> (u16, &'static str, String) {
        match self {
            EnqueueError::QueueFull { limit } => (
                429,
                "rate_limit_error",
                format!("model request queue is full (limit={limit})"),
            ),
            EnqueueError::Shutdown => (503, "server_error", "server is shutting down".into()),
            EnqueueError::Internal(m) => (500, "server_error", m.clone()),
        }
    }
}

pub(super) struct QueueInner {
    pending: VecDeque<(GenerationJob, Instant)>,
    pending_bg: VecDeque<(GenerationJob, Instant)>,
    bg_retry: Option<Instant>,
    pending_embed: VecDeque<EmbedJob>,
    pending_rerank: VecDeque<RerankJob>,
    pending_slot_ops: VecDeque<super::slot_store::SlotOp>,
    shutdown: bool,
}

/// Thread-safe handle shared between HTTP connection threads and the GPU scheduler loop.
pub struct SharedScheduler {
    pub(super) inner: Mutex<QueueInner>,
    cv: Condvar,
    slots: Vec<AtomicSlotStatus>,
    watcher: Option<Arc<DisconnectWatcher>>,
    next_req_id: AtomicU64,
    max_queue_depth: AtomicUsize,
    wake_hook: std::sync::OnceLock<Arc<dyn Fn() + Send + Sync>>,
    pub alias: String,
    pub ctx_size: usize,
    pub num_slots: usize,
    pub default_max_tokens: usize,
    pub reasoning_split: bool,
    pub api_key: Option<String>,
    pub is_qwen4: bool,
    pub exec_mode: crate::ExecMode,
    pub chat_render: Arc<ChatRenderConfig>,
    pub(super) responses: super::responses::store::ResponseStore,
    pub(crate) metrics: super::metrics::ServeMetrics,
    pub(super) prefixes: Mutex<super::radix::prefix_diag::PrefixHistory>,
    spec_counters: super::spec::SpecCounters,
    /// KV persistence / context-shift options (set once by `serve_with_listener`).
    persist: std::sync::OnceLock<super::slot_store::PersistConfig>,
    /// Turn-boundary rewind ring sizing `(effective_slots, effective_budget_mib)`.
    rewind_options: std::sync::OnceLock<(usize, u64)>,
    /// Runtime LoRA adapters (`--lora`), their global scales and resolved per-request sets.
    pub(crate) lora: super::lora_set::LoraBank,
    /// Image input (`--mmproj`): the model's media store, set once at load.
    vision: std::sync::OnceLock<VisionFront>,
    /// Audio input (`--mmproj` with `clip.has_audio_encoder`): shared `MediaStore`, set once at load.
    audio: std::sync::OnceLock<AudioFront>,
    /// Server-level resolved sampling defaults (`L2` CLI/config, `L3` HF `generation_config.json`, `L4` arch table).
    sampling: std::sync::OnceLock<super::sampling::ResolvedSamplingConfig>,
    /// Causal zero-KV embeddings-only mode (`--embeddings`).
    embeddings_only: AtomicBool,
    /// Block-paged KV scheduler mode (`--paged-kv`).
    paged_kv: AtomicBool,
    /// Test-only block pool capacity override (`0` = default).
    paged_kv_test_blocks: AtomicUsize,
    /// Optional model `max_position_embeddings` used to bound `/v1/embeddings` pre-decode (`min(max_pos, ctx_size)`).
    max_pos: std::sync::OnceLock<usize>,
    pub(super) nanbeige_depth: std::sync::OnceLock<usize>,
    /// Pre-decode refusal message when the causal host does not support `hidden_from_embeds`.
    causal_embed_inputs_err: std::sync::OnceLock<String>,
    /// Default causal pooling mode (`--pooling` or GGUF `{arch}.pooling_type`).
    default_embed_pooling: std::sync::OnceLock<crate::embed::EmbedPooling>,
    /// Concrete KV quantisation label reported by `GET /props`.
    kv_quant: std::sync::OnceLock<String>,
    /// Configured serving profile reported by `GET /props`.
    profile: std::sync::OnceLock<super::profile::ServeProfile>,
    /// Mounted MoE extents / staging summary reported by `GET /props`.
    mounted_extents: std::sync::OnceLock<crate::extent::MountedExtentSummary>,
    /// Load-time fused PEFT adapter summary reported by `GET /props`.
    fused_adapter: std::sync::OnceLock<super::fuse_adapter::FusedAdapterSummary>,
    /// Opaque owner ID scoping `rustymetal:model_radix_trunk_*` metrics to this model instance.
    radix_owner_id: u64,
}

/// What request threads need for image input: the store (decode, hash, token grid, handles),
/// the placeholder text each image part becomes, and that text's token id.
pub struct VisionFront {
    pub store: Arc<crate::vision::media::MediaStore>,
    pub marker: String,
    pub pad_id: u32,
}

/// What request threads need for audio input: the shared `MediaStore` (WAV header plan/decode,
/// `AUDIO_BIT` handles), the audio placeholder text, and its pad token id.
pub struct AudioFront {
    pub store: Arc<crate::vision::media::MediaStore>,
    pub marker: String,
    pub pad_id: u32,
}

impl SharedScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        alias: String,
        ctx_size: usize,
        num_slots: usize,
        default_max_tokens: usize,
        reasoning_split: bool,
        api_key: Option<String>,
        is_qwen4: bool,
        exec_mode: crate::ExecMode,
        chat_render: Arc<ChatRenderConfig>,
    ) -> Arc<Self> {
        Self::new_with_watcher(
            alias,
            ctx_size,
            num_slots,
            default_max_tokens,
            reasoning_split,
            api_key,
            is_qwen4,
            exec_mode,
            chat_render,
            DisconnectWatcher::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_watcher(
        alias: String,
        ctx_size: usize,
        num_slots: usize,
        default_max_tokens: usize,
        reasoning_split: bool,
        api_key: Option<String>,
        is_qwen4: bool,
        exec_mode: crate::ExecMode,
        chat_render: Arc<ChatRenderConfig>,
        watcher: Option<Arc<DisconnectWatcher>>,
    ) -> Arc<Self> {
        let slots = (0..num_slots).map(|id| AtomicSlotStatus::new(id, ctx_size)).collect();
        Arc::new(SharedScheduler {
            inner: Mutex::new(QueueInner {
                pending: VecDeque::new(),
                pending_bg: VecDeque::new(),
                bg_retry: None,
                pending_embed: VecDeque::new(),
                pending_rerank: VecDeque::new(),
                pending_slot_ops: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            slots,
            watcher,
            next_req_id: AtomicU64::new(1),
            max_queue_depth: AtomicUsize::new(0),
            wake_hook: std::sync::OnceLock::new(),
            alias,
            ctx_size,
            num_slots,
            default_max_tokens,
            reasoning_split,
            api_key,
            is_qwen4,
            exec_mode,
            chat_render,
            responses: super::responses::store::ResponseStore::default(),
            metrics: super::metrics::ServeMetrics::default(),
            prefixes: Mutex::default(),
            spec_counters: super::spec::SpecCounters::default(),
            persist: std::sync::OnceLock::new(),
            rewind_options: std::sync::OnceLock::new(),
            lora: super::lora_set::LoraBank::default(),
            vision: std::sync::OnceLock::new(),
            audio: std::sync::OnceLock::new(),
            sampling: std::sync::OnceLock::new(),
            embeddings_only: AtomicBool::new(false),
            paged_kv: AtomicBool::new(false),
            paged_kv_test_blocks: AtomicUsize::new(0),
            max_pos: std::sync::OnceLock::new(),
            nanbeige_depth: std::sync::OnceLock::new(),
            causal_embed_inputs_err: std::sync::OnceLock::new(),
            default_embed_pooling: std::sync::OnceLock::new(),
            kv_quant: std::sync::OnceLock::new(),
            profile: std::sync::OnceLock::new(),
            mounted_extents: std::sync::OnceLock::new(),
            fused_adapter: std::sync::OnceLock::new(),
            radix_owner_id: crate::kvcache::next_radix_trunk_owner_id(),
        })
    }

    pub(crate) fn radix_owner_id(&self) -> u64 { self.radix_owner_id }
    pub fn set_embeddings_only(&self, on: bool) { self.embeddings_only.store(on, Ordering::Release); }
    pub fn embeddings_only(&self) -> bool { self.embeddings_only.load(Ordering::Acquire) }
    pub fn set_paged_kv(&self, on: bool) { self.paged_kv.store(on, Ordering::Release); }
    pub fn paged_kv(&self) -> bool { self.paged_kv.load(Ordering::Acquire) }
    pub(crate) fn set_paged_kv_test_blocks(&self, n: Option<usize>) { self.paged_kv_test_blocks.store(n.unwrap_or(0), Ordering::Release); }
    pub(crate) fn paged_kv_test_blocks(&self) -> Option<usize> {
        let n = self.paged_kv_test_blocks.load(Ordering::Acquire);
        (n > 0).then_some(n)
    }
    pub fn set_max_position_embeddings(&self, max_pos: Option<usize>) {
        if let Some(m) = max_pos { let _ = self.max_pos.set(m); }
    }
    pub fn has_max_position_embeddings(&self) -> bool { self.max_pos.get().is_some() }
    pub fn set_causal_embed_inputs_err(&self, err: Option<String>) {
        if let Some(msg) = err { let _ = self.causal_embed_inputs_err.set(msg); }
    }
    pub fn causal_embed_inputs_err(&self) -> Option<&str> { self.causal_embed_inputs_err.get().map(String::as_str) }
    pub fn effective_embed_max_seq(&self) -> usize { self.max_pos.get().copied().map_or(self.ctx_size, |m| m.min(self.ctx_size)) }
    pub fn set_default_embed_pooling(&self, p: crate::embed::EmbedPooling) { let _ = self.default_embed_pooling.set(p); }
    pub fn default_embed_pooling(&self) -> crate::embed::EmbedPooling { self.default_embed_pooling.get().copied().unwrap_or(crate::embed::EmbedPooling::Last) }
    pub(crate) fn set_kv_quant(&self, q: Option<crate::kvcache::KvQuant>) { let _ = self.kv_quant.set(crate::kvcache::kv_quant_name(q)); }
    pub(crate) fn kv_quant(&self) -> &str { self.kv_quant.get().map_or("none", String::as_str) }
    pub(crate) fn set_profile(&self, p: super::profile::ServeProfile) { let _ = self.profile.set(p); }
    pub(crate) fn profile(&self) -> super::profile::ServeProfile { self.profile.get().copied().unwrap_or(super::profile::ServeProfile::Auto) }
    pub(crate) fn set_mounted_extents(&self, e: Option<crate::extent::MountedExtentSummary>) {
        if let Some(s) = e { let _ = self.mounted_extents.set(s); }
    }
    pub(crate) fn mounted_extents(&self) -> Option<&crate::extent::MountedExtentSummary> { self.mounted_extents.get() }
    pub(crate) fn set_fused_adapter(&self, f: Option<super::fuse_adapter::FusedAdapterSummary>) {
        if let Some(s) = f { let _ = self.fused_adapter.set(s); }
    }
    pub(crate) fn fused_adapter(&self) -> Option<&super::fuse_adapter::FusedAdapterSummary> { self.fused_adapter.get() }

    /// Enable image input (first call wins).
    pub fn set_vision(&self, v: VisionFront) {
        let _ = self.vision.set(v);
    }

    /// The image input front, when a vision projector is loaded.
    pub fn vision(&self) -> Option<&VisionFront> {
        self.vision.get()
    }

    /// Enable audio input (first call wins).
    pub fn set_audio(&self, a: AudioFront) {
        let _ = self.audio.set(a);
    }

    /// The audio input front, when an audio projector is loaded.
    pub fn audio(&self) -> Option<&AudioFront> {
        self.audio.get()
    }

    /// Install the persistence options (first call wins).
    pub(crate) fn set_persist(&self, cfg: super::slot_store::PersistConfig) {
        let _ = self.persist.set(cfg);
    }

    /// The persistence / context-shift options (defaults when never set).
    pub(crate) fn persist(&self) -> &super::slot_store::PersistConfig {
        static DEFAULT: std::sync::OnceLock<super::slot_store::PersistConfig> = std::sync::OnceLock::new();
        self.persist.get().unwrap_or_else(|| DEFAULT.get_or_init(super::slot_store::PersistConfig::default))
    }

    /// Install effective turn-rewind ring options `(slots, budget_mib)` (first call wins).
    pub(crate) fn set_rewind_options(&self, slots: usize, budget_mib: u64) {
        let _ = self.rewind_options.set((slots, budget_mib));
    }

    /// Effective `(slots, budget_mib)` for the turn-rewind ring (defaults when unset).
    pub(crate) fn rewind_options(&self) -> (usize, u64) {
        self.rewind_options
            .get()
            .copied()
            .unwrap_or((super::DEFAULT_REWIND_SLOTS, super::DEFAULT_REWIND_BUDGET_MIB))
    }

    /// Install server-level sampling defaults (first call wins).
    pub(crate) fn set_sampling(&self, cfg: super::sampling::ResolvedSamplingConfig) {
        let _ = self.sampling.set(cfg);
    }

    /// Resolved server-level sampling defaults (empty `L2`/`L3`/`L4` when unset).
    pub(crate) fn sampling(&self) -> &super::sampling::ResolvedSamplingConfig {
        static DEFAULT: std::sync::OnceLock<super::sampling::ResolvedSamplingConfig> = std::sync::OnceLock::new();
        self.sampling.get().unwrap_or_else(|| DEFAULT.get_or_init(super::sampling::ResolvedSamplingConfig::default))
    }

    /// Configure a per-model bounded queue depth (`0` = unbounded).
    pub(crate) fn set_max_queue_depth(&self, limit: usize) {
        self.max_queue_depth.store(limit, Ordering::Relaxed);
    }

    /// Install a router-level wake callback invoked whenever work is enqueued onto this model.
    pub(crate) fn set_wake_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.wake_hook.set(hook);
    }

    fn notify_engine(&self) {
        self.cv.notify_one();
        if let Some(hook) = self.wake_hook.get() {
            hook();
        }
    }

    /// Queue a slot save / restore / erase for the engine thread.
    pub fn enqueue_slot_op(&self, op: super::slot_store::SlotOp) -> Result<()> {
        let mut g = self.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(Error::Io("server is shutting down".into()));
        }
        g.pending_slot_ops.push_back(op);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub(crate) fn watch_disconnect(
        &self,
        stream: &std::net::TcpStream,
        cancelled: &Arc<AtomicBool>,
    ) -> Option<DisconnectGuard> {
        self.watcher.as_ref()?.watch(stream, cancelled)
    }

    pub(crate) fn watcher(&self) -> Option<Arc<DisconnectWatcher>> {
        self.watcher.clone()
    }

    pub fn alloc_req_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    fn check_queue_limit(&self, g: &QueueInner) -> std::result::Result<(), EnqueueError> {
        let limit = self.max_queue_depth.load(Ordering::Relaxed);
        if limit > 0 && (g.pending.len() + g.pending_bg.len() + g.pending_embed.len() + g.pending_rerank.len()) >= limit {
            self.metrics.inc_rejected_429();
            return Err(EnqueueError::QueueFull { limit });
        }
        Ok(())
    }

    pub fn try_enqueue(&self, mut job: GenerationJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        if job.is_aux() {
            job.cache_prompt = false;
            g.pending_bg.push_back((job, Instant::now()));
        } else {
            g.pending.push_back((job, Instant::now()));
        }
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn try_enqueue_embed(&self, job: EmbedJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        g.pending_embed.push_back(job);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn try_enqueue_rerank(&self, job: RerankJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        g.pending_rerank.push_back(job);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn enqueue(&self, job: GenerationJob) -> Result<()> {
        self.try_enqueue(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    pub fn enqueue_embed(&self, job: EmbedJob) -> Result<()> {
        self.try_enqueue_embed(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    pub fn enqueue_rerank(&self, job: RerankJob) -> Result<()> {
        self.try_enqueue_rerank(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    /// Fail every queued job with `code`/`msg` (used on shutdown, drain-abort, or unhealthy isolation).
    pub(crate) fn fail_queued_jobs(&self, code: u16, msg: &str, set_shutdown: bool) {
        let (gen_jobs, embed_jobs, rerank_jobs, slot_ops) = {
            let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if set_shutdown {
                g.shutdown = true;
            }
            self.cv.notify_all();
            (
                std::mem::take(&mut g.pending).into_iter().chain(std::mem::take(&mut g.pending_bg)),
                std::mem::take(&mut g.pending_embed),
                std::mem::take(&mut g.pending_rerank),
                std::mem::take(&mut g.pending_slot_ops),
            )
        };
        for op in slot_ops {
            let _ = op.tx.send(Err((code, msg.into())));
        }
        for (job, _) in gen_jobs {
            let _ = job.tx.send(JobEvent::Error { code, message: msg.into() });
        }
        for job in embed_jobs {
            let _ = job.tx.send(Err((code, msg.into())));
        }
        for job in rerank_jobs {
            let _ = job.tx.send(Err((code, msg.into())));
        }
    }

    /// Stop accepting work and answer every queued job with 503: the engine never pops them
    /// after shutdown, and their HTTP workers would otherwise wait on the reply forever (and
    /// `serve_with_listener`, which joins the workers, would never return).
    pub fn signal_shutdown(&self) {
        self.fail_queued_jobs(503, "server is shutting down", true);
        if let Some(hook) = self.wake_hook.get() {
            hook();
        }
    }

    /// Total pending jobs across generation, embedding, and rerank queues.
    pub(crate) fn total_queue_depth(&self) -> usize {
        self.inner
            .lock()
            .map_or(0, |g| g.pending.len() + g.pending_bg.len() + g.pending_embed.len() + g.pending_rerank.len())
    }

    /// Whether this scheduler has any queued work waiting to be popped.
    pub(crate) fn has_queued_work(&self) -> bool {
        self.inner.lock().is_ok_and(|mut g| {
            let bg_ready = g.background_ready(Instant::now());
            !g.pending.is_empty()
                || bg_ready
                || !g.pending_embed.is_empty()
                || !g.pending_rerank.is_empty()
                || !g.pending_slot_ops.is_empty()
        })
    }

    pub(super) fn background_retry(&self) -> Option<Instant> {
        self.inner.lock().ok().and_then(|g| g.bg_retry)
    }

    pub fn is_shutdown(&self) -> bool {
        self.inner.lock().map_or(true, |g| g.shutdown)
    }

    /// Server-wide speculative decoding counters (draft model / n-gram steps, drafted, accepted).
    pub fn spec_counters(&self) -> super::spec::SpecCountersSnapshot {
        self.spec_counters.snapshot()
    }

    pub(super) fn spec_counters_ref(&self) -> &super::spec::SpecCounters {
        &self.spec_counters
    }

    pub fn slot_snapshots(&self) -> Vec<SlotStatus> {
        self.slots.iter().map(AtomicSlotStatus::snapshot).collect()
    }

    pub(super) fn pending_len(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.pending.len() + g.pending_bg.len())
    }

    pub(super) fn update_slot(&self, id: usize, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        if let Some(s) = self.slots.get(id) {
            s.store(is_processing, req_id, n_past, n_decoded);
        }
    }

    pub(super) fn update_slot_rewind(&self, id: usize, st: super::radix::SlotRewindStatus) {
        if let Some(s) = self.slots.get(id) {
            s.store_rewind(st);
        }
    }
}

impl Drop for SharedScheduler {
    fn drop(&mut self) {
        crate::eval::fast_radix_trunk::drop_radix_trunk_owner_stats(self.radix_owner_id);
    }
}

/// Pick at most one prefilling slot per tick (fewest remaining tokens, earliest `started_at`, lowest `slot_id`).
pub(super) fn pick_next_prefill_slot(candidates: impl IntoIterator<Item = (usize, usize, Instant, usize)>) -> Option<usize> {
    candidates.into_iter().filter(|&(_, rem, _, _)| rem > 0).min_by_key(|&(_, r, t, id)| (r, t, id)).map(|(i, ..)| i)
}

#[cfg(test)]
mod tests {
    use super::pick_next_prefill_slot;
    use std::time::{Duration, Instant};

    #[test]
    fn shortest_remaining_prefill_finishes_cold_burst_sequentially() {
        let (t0, mut rem, mut order) = (Instant::now(), [8192usize; 8], Vec::new());
        while rem.iter().any(|&r| r > 0) {
            let Some(c) = pick_next_prefill_slot((0..8).map(|i| (i, rem[i], t0 + Duration::from_millis(i as u64), i))) else { break };
            rem[c] = rem[c].saturating_sub(2048);
            if rem[c] == 0 { order.push(c); }
        }
        assert_eq!(order, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(pick_next_prefill_slot([(0, 0, t0, 0), (1, 0, t0, 1)]), None);
    }
}
