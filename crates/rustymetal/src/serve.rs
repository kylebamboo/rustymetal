//! Zero-dependency OpenAI- and reference-server-compatible multi-slot HTTP inference server.
//!
//! Shares a single [`LlamaModel`] in unified memory across `--slots N` concurrent [`KvCache`]
//! slots via [`engine::run_engine_loop`], exposing:
//! - `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
//! - `POST /v1/chat/completions` (`stream: false` JSON and `stream: true` SSE, with `<think>`
//!   `reasoning_content` splitting and multi-turn KV prefix reuse)
//! - `POST /v1/completions` / `POST /completion` (`stream: false` and `stream: true`)
//! - `POST /tokenize`, `POST /detokenize`, `POST /apply-template`, `GET /metrics` (`--metrics`)

pub mod anthropic;
mod audio_parts;
mod batch_prefill;
mod batch_profile;
mod batch_sample;
mod batch_step;
pub mod profile;
pub use profile::{CoopChunkPolicy, ServeProfile, ServeProfilePolicy};
pub mod chat;
pub mod config;
pub use config::{
    LoadedRouterFile, check_models_config_cli_flags, load_router_config_file, parse_byte_size,
    parse_model_spec, parse_pruned_draft_head, parse_router_config_json,
};
mod coordinator;
pub mod admission;
mod ctx_shift;
mod disk_cache;
#[cfg(test)]
#[path = "../tests/multimodal/http_audio_apis/exact.rs"]
mod http_audio_exact;
pub mod embed;
pub mod embed_parse;
pub mod encoder;
pub use encoder::{
    EncoderLimits, refuse_decoder_options, serve_encoder_with_limits,
    serve_encoder_with_limits_and_vision, serve_encoder_with_listener, serve_encoder_with_vision,
};
pub mod engine;
pub mod extent;
pub mod fuse_adapter;
pub mod http;
pub mod ingress;
mod loader;
mod loop_depth;
pub mod media;
pub mod logprobs;
mod metrics;
mod lora_set;
pub use lora_set::{AdapterSetKey, LoraSpec};
pub mod ollama;
mod openai;
pub mod paged;
pub mod params;
pub(crate) mod radix;
mod responses;
pub mod router;
pub use router::{DrainReason, ModelEntryConfig, ModelHandle, ModelState, PreloadedModel, Router, RouterConfig, StepHook};
mod router_serve;
pub use router_serve::{RouterShutdownHandle, serve_router_blocking, serve_router_preloaded, serve_router_with_listener};
pub mod sampling;
pub use sampling::{
    MAX_GENERATION_CONFIG_BYTES, ResolvedSamplingConfig, SamplingArch, SamplingContext, SamplingDefaults, ValidationMode,
    format_props_json, load_generation_config, load_generation_config_with_warnings, parse_cli_sampling_flag,
    validate_serve_sampling,
};
pub mod slot_store;
pub mod spill_arena;
pub use slot_store::PersistConfig;
mod slots;
mod spec;
mod spec_sidecar;
pub use spec::{
    MAX_DRAFT_VOCAB_DIFF, MAX_SERVE_DRAFT, SpecConfig, SpecCounters, SpecCountersSnapshot, SpecSourceStats,
    check_draft_arch, check_draft_model, fail_batched_draft_steps_for_tests, fail_draft_picks_after_token_for_tests,
    fail_next_draft_cache_resets_for_tests, fail_next_lone_draft_steps_for_tests,
};
pub use slots::{AutoSlots, MAX_AUTO_SLOTS, auto_slots, auto_slots_from, usable_memory};
pub mod stream;
pub mod tokenize;
pub mod tools;
mod watcher;
pub mod wsp_mount;

use crate::json::{self, Json};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use chat::json_quote;
use engine::SharedScheduler;
use http::{DEFAULT_REQUEST_READ_TIMEOUT, HttpRequest, write_error, write_json};
use ingress::{IngressHandler, IngressSizing, IngressSpec, Lane};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// Default turn-boundary rewind ring depth per slot (`--rewind-slots`).
pub const DEFAULT_REWIND_SLOTS: usize = 4;
/// Maximum allowed `--rewind-slots` value (`0..=16`).
pub const MAX_REWIND_SLOTS: usize = 16;
/// Default pageable host-RAM rewind ring budget in MiB (`--rewind-budget-mib`).
pub const DEFAULT_REWIND_BUDGET_MIB: u64 = 512;
/// `--low-mem` effective default `--rewind-slots` unless explicitly overridden.
pub const LOW_MEM_REWIND_SLOTS: usize = 1;
/// `--low-mem` effective default `--rewind-budget-mib` unless explicitly overridden.
pub const LOW_MEM_REWIND_BUDGET_MIB: u64 = 128;

/// Configuration for [`serve_with_listener`] / [`serve_blocking`].
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub slots: usize,
    pub ctx_size: usize,
    pub prefill_chunk: usize,
    pub profile: ServeProfile,
    pub coop_prefill_chunk: Option<usize>,
    pub default_max_tokens: usize,
    pub alias: String,
    pub api_key: Option<String>,
    pub reasoning_split: bool,
    pub kv_config: KvCacheConfig,
    /// Optional NextN/MTP speculative draft depth override (`None` = default `3`; `Some(0)` disables).
    pub mtp_draft_k: Option<usize>,
    /// Optional external NemoChonk MTP sidecar GGUF (`--mtp-model PATH` / `"mtp_model"`).
    pub mtp_model: Option<std::path::PathBuf>,
    /// Stop an MTP draft before appending a token whose top-1 probability is below this value (`[0, 1]`).
    pub mtp_draft_p_min: f32,
    /// Rolling EMA acceptance threshold for single-slot MTP backoff (`--mtp-min-accept`, default `0.12`).
    pub mtp_min_accept: f32,
    /// Pruned MTP draft LM head mode (`--pruned-draft-head off|256|512|auto`, default `off`).
    pub pruned_draft_head: crate::mtp::PrunedDraftHeadMode,
    /// Optional explicit `RMVF` frequency table path (`--pruned-draft-head-table PATH`).
    pub pruned_draft_head_table: Option<std::path::PathBuf>,
    /// Enable pure-Rust Jinja2 rendering of `tokenizer.chat_template` (default `true`).
    pub jinja: bool,
    /// Optional Jinja2 template source or preset name override (`--chat-template` / `--chat-template-file`).
    pub chat_template: Option<String>,
    /// Optional JSON object of default Jinja2 context kwargs (`--chat-template-kwargs`).
    pub chat_template_kwargs: Option<String>,
    pub reasoning_cache_policy: chat::render::ReasoningCachePolicy,
    pub sort_tools: bool,
    /// Expose Prometheus `GET /metrics` (`--metrics`, default off).
    pub metrics: bool,
    /// Speculative decoding knobs (`--draft-*`, `--spec-ngram*`).
    pub spec: SpecConfig,
    pub draft_head: Option<std::path::PathBuf>,
    /// Slot save/restore, disk prompt cache and context shift (`slot_store::PersistConfig`).
    pub persist: PersistConfig,
    /// Runtime LoRA adapters (`--lora`, `--lora-scaled`), selectable per request by index.
    pub lora: Vec<LoraSpec>,
    /// Load every `lora` adapter with global scale 0 (`--lora-init-without-apply`).
    pub lora_init_without_apply: bool,
    /// Optional PEFT/Unsloth/rustymetal LoRA/DoRA adapter directory merged into dense weights at load (`--fuse-adapter`).
    pub fuse_adapter: Option<std::path::PathBuf>,
    /// Verified metadata and SHA-256 digest of the fused adapter for `GET /props` and KV fingerprints.
    pub fused_adapter: Option<fuse_adapter::FusedAdapterSummary>,
    /// Optional read-only `wsp-lowrank-edit-v1` overlay path (`--wsp-patch`).
    pub wsp_patch: Option<std::path::PathBuf>,
    #[doc(hidden)]
    pub wsp_model_path: Option<std::path::PathBuf>,
    /// Per-region scale overrides for `.safetensors` `--wsp-patch` overlays.
    pub wsp_scales: crate::wsp::WspScaleArgs,
    /// Per-model bounded scheduler queue depth (`0` = unbounded; default `64`).
    pub max_queue_depth: usize,
    /// Optional override for the whole-request HTTP read deadline (headers + body).
    pub request_read_timeout: Option<Duration>,
    /// Explicit override for per-slot turn-end rewind ring depth (`--rewind-slots N`, `0..=16`).
    pub rewind_slots: Option<usize>,
    /// Explicit override for pageable host-RAM rewind ring budget in MiB (`--rewind-budget-mib MIB`).
    pub rewind_budget_mib: Option<u64>,
    /// Enable model-aware sampling defaults (`--no-arch-sampling-defaults` disables `L3` and `L4`).
    pub arch_sampling_defaults: bool,
    /// Server-level sampling defaults (`L2`).
    pub sampling_defaults: SamplingDefaults,
    /// Causal zero-KV embeddings-only mode (`--embeddings` / `--embedding`).
    pub embeddings_only: bool,
    /// Block-paged KV cache scheduler (`--paged-kv`, Fast GPU or Exact/CPU).
    pub paged_kv: bool,
    #[doc(hidden)]
    pub paged_kv_test_blocks: Option<usize>,
    /// Optional server default pooling mode (`--pooling auto|mean|cls|last|none`; `None` = auto).
    pub default_pooling: Option<crate::bert::Pooling>,
    /// Skip `tune_profile.json` and unified profiles, forcing [`crate::T1Thresholds::DEFAULT`]
    /// (`--no-tune-profile` / `--no-autotune`).
    pub no_tune_profile: bool,
    /// Run bounded Fast GPU checkpoint calibration on unified profile cache miss (`--autotune`).
    pub autotune: bool,
    /// Force fresh bounded Fast GPU checkpoint calibration and atomic overwrite (`--recalibrate`).
    pub recalibrate: bool,
    /// Explicit CLI or models-config fields protected from cached serve knobs.
    pub explicit_tune_overrides: config::ExplicitServeOverrides,
    /// Resolved thresholds for this model's inference.
    pub t1_thresholds: crate::T1Thresholds,
    /// Optional clamped loop-pass count `1..=P` for looped decoders (`--loop-passes`).
    pub loop_passes: Option<usize>,
    /// Mounted read-only MoE extents / staging summary exposed on `GET /props` and KV fingerprints.
    pub mounted_extents: Option<crate::extent::MountedExtentSummary>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig {
            host: "127.0.0.1".into(),
            port: 8080,
            slots: 2,
            ctx_size: 32768,
            prefill_chunk: 2048,
            profile: ServeProfile::Auto,
            coop_prefill_chunk: None,
            default_max_tokens: 512,
            alias: "rustymetal".into(),
            api_key: None,
            reasoning_split: true,
            kv_config: KvCacheConfig::default(),
            mtp_draft_k: None,
            mtp_model: None,
            mtp_draft_p_min: 0.0,
            mtp_min_accept: crate::mtp::DEFAULT_MTP_MIN_ACCEPT,
            pruned_draft_head: crate::mtp::PrunedDraftHeadMode::Off,
            pruned_draft_head_table: None,
            jinja: true,
            chat_template: None,
            chat_template_kwargs: None,
            reasoning_cache_policy: Default::default(),
            sort_tools: false,
            metrics: false,
            spec: SpecConfig::default(),
            draft_head: None,
            persist: PersistConfig::default(),
            lora: Vec::new(),
            lora_init_without_apply: false,
            fuse_adapter: None,
            fused_adapter: None,
            wsp_patch: None,
            wsp_model_path: None,
            wsp_scales: crate::wsp::WspScaleArgs::default(),
            max_queue_depth: 64,
            request_read_timeout: None,
            rewind_slots: None,
            rewind_budget_mib: None,
            arch_sampling_defaults: true,
            sampling_defaults: SamplingDefaults::default(),
            embeddings_only: false,
            paged_kv: false,
            paged_kv_test_blocks: None,
            default_pooling: None,
            no_tune_profile: false,
            autotune: false,
            recalibrate: false,
            explicit_tune_overrides: config::ExplicitServeOverrides::default(),
            t1_thresholds: crate::T1Thresholds::DEFAULT,
            loop_passes: None,
            mounted_extents: None,
        }
    }
}

impl ServeConfig {
    pub fn effective_rewind_slots(&self) -> usize { self.rewind_slots.unwrap_or(DEFAULT_REWIND_SLOTS) }
    pub fn effective_rewind_budget_mib(&self) -> u64 { self.rewind_budget_mib.unwrap_or(DEFAULT_REWIND_BUDGET_MIB) }

    pub fn validate(&self) -> Result<()> {
        if !self.embeddings_only && self.slots == 0 {
            return Err(Error::InvalidArgument("--slots must be >= 1".into()));
        }
        if self.ctx_size < 2 {
            return Err(Error::InvalidArgument("--ctx-size must be >= 2".into()));
        }
        if self.prefill_chunk == 0 {
            return Err(Error::InvalidArgument("--prefill-chunk must be >= 1".into()));
        }
        if self.coop_prefill_chunk == Some(0) {
            return Err(Error::InvalidArgument("--coop-prefill-chunk must be >= 1".into()));
        }
        if self.loop_passes == Some(0) {
            return Err(Error::InvalidArgument("--loop-passes must be >= 1".into()));
        }
        if !(0.0..=1.0).contains(&self.mtp_draft_p_min) {
            return Err(Error::InvalidArgument("--mtp-p-min must be in [0, 1]".into()));
        }
        if !(0.0..=1.0).contains(&self.mtp_min_accept) {
            return Err(Error::InvalidArgument("--mtp-min-accept must be in [0, 1]".into()));
        }
        if self.rewind_slots.is_some_and(|n| n > MAX_REWIND_SLOTS) {
            return Err(Error::InvalidArgument("--rewind-slots must be in 0..=16".into()));
        }
        self.wsp_scales.validate()?;
        if self.wsp_patch.is_none() && self.wsp_scales.is_any_set() {
            return Err(Error::InvalidArgument(crate::wsp::WSP_SCALES_REQUIRE_PATCH_CLI_ERR.into()));
        }
        self.t1_thresholds.validate()?;
        self.sampling_defaults.validate_server_config()?;
        self.spec.validate()
    }

    fn t1_guard(&self, exec_mode: crate::ExecMode, device: crate::Device) -> Result<crate::T1ThresholdsGuard> {
        let eff_t1 = if self.no_tune_profile || exec_mode == crate::ExecMode::Exact || device == crate::Device::Cpu {
            crate::T1Thresholds::DEFAULT
        } else {
            self.t1_thresholds
        };
        crate::T1ThresholdsGuard::new(eff_t1)
    }
}

/// Handle capable of cleanly stopping a running [`serve_with_listener`] instance.
#[derive(Clone)]
pub struct ShutdownHandle {
    addr: SocketAddr,
    sched: Arc<SharedScheduler>,
}

impl ShutdownHandle {
    pub fn local_addr(&self) -> SocketAddr { self.addr }
    /// Server-wide speculative decoding counters (draft model / n-gram).
    pub fn spec_counters(&self) -> SpecCountersSnapshot { self.sched.spec_counters() }
    pub fn shutdown(&self) {
        self.sched.signal_shutdown();
        ingress::wake_listener(self.addr);
    }
}

/// Bind `cfg.host:cfg.port` and run the multi-slot server on the calling thread until shutdown.
pub fn serve_blocking(model: &LlamaModel, tok: &Tokenizer, cfg: ServeConfig) -> Result<()> {
    cfg.validate()?;
    let effective_slots = if cfg.embeddings_only { 0 } else { cfg.slots };
    if effective_slots > 1
        && model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::SingleSlotOnly
    {
        return Err(Error::Unsupported(
            "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet".into(),
        ));
    }
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("bind {bind_addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    eprintln!(
        "rustymetal serve listening on http://{local} (alias={:?}, slots={}, ctx_size={}, prefill_chunk={})",
        cfg.alias, cfg.slots, cfg.ctx_size, cfg.prefill_chunk
    );
    let (_handle, res) = serve_with_listener(listener, model, tok, cfg, None)?;
    res
}

/// Run the multi-slot HTTP server on an already-bound [`TcpListener`].
/// If `on_ready` is provided, sends the [`ShutdownHandle`] immediately once the acceptor starts.
pub fn serve_with_listener(
    listener: TcpListener,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: ServeConfig,
    on_ready: Option<mpsc::Sender<ShutdownHandle>>,
) -> Result<(ShutdownHandle, Result<()>)> {
    serve_with_listener_spec(listener, model, None, tok, cfg, on_ready)
}

/// [`serve_with_listener`] with an optional `--draft-model` for speculative decoding (checked with
/// [`check_draft_arch`]; vocab checks are the caller's ([`check_draft_model`])). A draft model
/// disables automatic MTP and is incompatible with a positive `cfg.mtp_draft_k`.
pub fn serve_with_listener_spec(
    listener: TcpListener,
    model: &LlamaModel,
    draft: Option<&LlamaModel>,
    tok: &Tokenizer,
    cfg: ServeConfig,
    on_ready: Option<mpsc::Sender<ShutdownHandle>>,
) -> Result<(ShutdownHandle, Result<()>)> {
    cfg.validate()?;
    if cfg.draft_head.is_some() && (draft.is_some() || cfg.mtp_draft_k.is_some_and(|k| k > 0)) {
        return Err(Error::InvalidArgument("--draft-head cannot be combined with --mtp K > 0 or --draft-model".into()));
    }
    if cfg.fuse_adapter.is_some() && cfg.draft_head.is_some() {
        return Err(Error::InvalidArgument(fuse_adapter::FUSE_DRAFT_HEAD_ERR.into()));
    }
    if cfg.embeddings_only && (draft.is_some() || cfg.draft_head.is_some()) {
        return Err(Error::InvalidArgument(
            "--embeddings cannot be combined with --draft-model".into(),
        ));
    }
    if cfg.mtp_draft_k.is_some_and(|k| k > 0) && draft.is_some() {
        return Err(Error::InvalidArgument(
            "--mtp cannot be combined with --draft-model (choose one speculative decoder)".into(),
        ));
    }
    let effective_slots = if cfg.embeddings_only { 0 } else { cfg.slots };
    if effective_slots > 1
        && model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::SingleSlotOnly
    {
        return Err(Error::Unsupported(
            "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet".into(),
        ));
    }
    config::validate_paged_kv_config(
        &cfg, model.attn_impl, model.exec_mode, model.device, draft.is_some(), false, model.media.is_some(),
    )?;
    let mut kv_cfg = crate::offload::cli::resolve_kv_at_load_for_paged(
        "serve", model, cfg.kv_config, None, cfg.ctx_size, effective_slots,
        cfg.explicit_tune_overrides.contains(config::ExplicitServeOverrides::TQ4_BOUNDARIES),
        cfg.paged_kv,
    )?;
    kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(cfg.prefill_chunk));
    paged::validate_paged_kv_model(model, &cfg, &kv_cfg)?;
    if let Some(dm) = draft {
        check_draft_arch(model, dm, kv_cfg.for_draft())?;
    }
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let is_qwen4 = model.qwen4.is_some();
    let chat_render = Arc::new(cfg.build_chat_render(tok, is_qwen4)?);
    let sched = SharedScheduler::new(
        cfg.alias.clone(),
        cfg.ctx_size,
        effective_slots,
        cfg.default_max_tokens,
        cfg.reasoning_split,
        cfg.api_key.clone(),
        is_qwen4,
        model.exec_mode,
        chat_render,
    );
    sched.set_embeddings_only(cfg.embeddings_only);
    sched.set_nanbeige_depth(model.nanbeige.map(|schedule| schedule.loops));
    sched.set_paged_kv(cfg.paged_kv);
    sched.set_paged_kv_test_blocks(cfg.paged_kv_test_blocks);
    sched.set_max_position_embeddings(model.max_position_embeddings);
    sched.set_causal_embed_inputs_err(embed::causal_embed_inputs_refusal(model));
    sched.set_default_embed_pooling(resolve_causal_default_pooling(cfg.default_pooling, model.pooling_type)?);
    sched.set_kv_quant(kv_cfg.quant);
    sched.set_profile(cfg.profile);
    sched.set_mounted_extents(cfg.mounted_extents.clone());
    sched.set_fused_adapter(cfg.fused_adapter.clone());
    sched.metrics.set_enabled(cfg.metrics);
    media::attach_front(&sched, model, tok)?;
    let mut persist = cfg.persist.clone();
    extent::fold_extent_identity(&mut persist.model_id, cfg.mounted_extents.as_ref());
    fuse_adapter::fold_fuse_adapter_identity(&mut persist.model_id, cfg.fused_adapter.as_ref());
    wsp_mount::install_serve_adapters(&sched, model, &cfg, &mut persist, draft.is_some())?;
    let handle = ShutdownHandle { addr, sched: Arc::clone(&sched) };
    if cfg.persist.context_shift
        && let Some(why) = crate::kvcache::context_shift_unsupported(model, &kv_cfg)
    {
        return Err(Error::Unsupported(format!("--context-shift: {why}")));
    }
    if let Some(dir) = &cfg.persist.slot_save_path {
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("--slot-save-path {}: {e}", dir.display())))?;
    }
    sched.set_persist(persist);
    sched.set_rewind_options(cfg.effective_rewind_slots(), cfg.effective_rewind_budget_mib());
    sched.set_max_queue_depth(cfg.max_queue_depth);
    sched.set_sampling(ResolvedSamplingConfig::build(
        model.effective_sampling_arch(),
        model.source_dir.as_deref(),
        cfg.arch_sampling_defaults,
        cfg.sampling_defaults,
    ));

    let digest = sched.lora.static_slot_lora().key.lowrank().map(|(sha, _)| sha);
    let sidecar = cfg.draft_head.as_deref().map(|path| spec_sidecar::load(path, model, tok, &cfg, digest)).transpose()?;
    let mtp_k = if cfg.paged_kv || draft.is_some() || sidecar.is_some() || cfg.mounted_extents.is_some() || cfg.fuse_adapter.is_some() { 0 } else { model.effective_mtp_draft_k(cfg.mtp_draft_k) };
    let pruned_draft_head = if cfg.pruned_draft_head.is_enabled()
        && !cfg.embeddings_only
        && draft.is_none()
        && sidecar.is_none()
        && cfg.mounted_extents.is_none()
        && cfg.fuse_adapter.is_none()
        && cfg.mtp_draft_k != Some(0)
    {
        let (head, warn) = crate::mtp::PrunedDraftHead::load_for_model(
            cfg.pruned_draft_head,
            cfg.pruned_draft_head_table.as_deref(),
            model.source_dir.as_deref(),
            model,
            tok,
        )?;
        if let Some(w) = warn {
            eprintln!("{w}");
        }
        head
    } else {
        None
    };

    let sizing = IngressSizing::for_single_model(cfg.slots.max(1), cfg.max_queue_depth);
    let read_timeout = cfg.request_read_timeout.unwrap_or(DEFAULT_REQUEST_READ_TIMEOUT);
    let spec = IngressSpec {
        sizing,
        write_timeout: Duration::from_secs(30),
        ingress_full_error: (429, "rate_limit_error", "too many concurrent HTTP connections"),
    };
    let ingress_handler = SingleModelIngress { sched: &sched, tok, read_timeout };
    let prefill_chunk = cfg.prefill_chunk;

    let _thresholds = cfg.t1_guard(model.exec_mode, model.device)?;
    let engine_res = std::thread::scope(|scope| {
        if let Some(watcher) = sched.watcher() {
            let sched_watch = Arc::clone(&sched);
            scope.spawn(move || watcher.run_loop(|| sched_watch.is_shutdown()));
        }
        let queues = ingress::spawn_dual_lane(scope, listener, spec, &ingress_handler);

        if let Some(tx) = on_ready {
            let _ = tx.send(handle.clone());
        }

        let res = engine::tick::run_engine_loop_with_pruned_head(
            model, tok, &sched, kv_cfg, prefill_chunk, cfg.profile, cfg.coop_prefill_chunk, mtp_k,
            cfg.mtp_draft_p_min, cfg.mtp_min_accept, pruned_draft_head.as_ref(), draft, sidecar.as_ref(), cfg.spec,
        );
        sched.signal_shutdown();
        queues.close();
        ingress::wake_listener(addr);
        res
    });
    Ok((handle, engine_res))
}

struct SingleModelIngress<'a> {
    sched: &'a Arc<SharedScheduler>,
    tok: &'a Tokenizer,
    read_timeout: Duration,
}

impl IngressHandler for SingleModelIngress<'_> {
    fn is_shutdown(&self) -> bool { self.sched.is_shutdown() }
    fn read_timeout(&self) -> Duration { self.read_timeout }
    fn check_auth(&self, req: &HttpRequest) -> bool { check_auth(req, self.sched.api_key.as_deref()) }
    fn classify(&self, method: &str, path: &str) -> Lane { ingress::classify_decoder_lane(method, path) }
    fn handle_control(&self, stream: &mut TcpStream, req: HttpRequest) { handle_control_request(stream, &req, self.sched, self.tok); }
    fn handle_generation(&self, stream: &mut TcpStream, req: HttpRequest) { handle_generation_request(stream, &req, self.sched, self.tok); }
    fn on_generation_full(&self, stream: &mut TcpStream, req: &HttpRequest) {
        self.sched.metrics.inc_rejected_429();
        ingress::write_lane_full_429(stream, &req.path, "server generation queue is full");
    }
}

fn check_auth(req: &HttpRequest, expected: Option<&str>) -> bool {
    let Some(key) = expected.filter(|k| !k.is_empty()) else {
        return true;
    };
    if let Some(h) = req.headers.get("authorization")
        && let Some(tok) = h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer "))
    {
        return tok.trim() == key;
    }
    if let Some(h) = req.headers.get("x-api-key") {
        return h.trim() == key;
    }
    false
}

fn handle_control_request(stream: &mut TcpStream, req: &HttpRequest, sched: &Arc<SharedScheduler>, tok: &Tokenizer) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health" | "/v1/health") => {
            let _ = write_json(stream, 200, "{\"status\":\"ok\"}");
        }
        ("GET", "/v1/models" | "/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"rustymetal\"}}]}}",
                json_quote(&sched.alias)
            );
            let _ = write_json(stream, 200, &body);
        }
        ("GET", "/props") => {
            let body = sampling::format_props_json(sched);
            let _ = write_json(stream, 200, &body);
        }
        ("GET", "/slots") => {
            let snaps = sched.slot_snapshots();
            let mut items = Vec::with_capacity(snaps.len());
            for s in snaps {
                let task = s.req_id.map_or_else(|| "null".into(), |id| id.to_string());
                items.push(format!(
                    "{{\"id\":{},\"is_processing\":{},\"id_task\":{task},\"n_ctx\":{},\"n_past\":{},\"n_decoded\":{},\"rewind_ring_entries\":{},\"rewind_ring_cap\":{},\"rewind_ring_bytes\":{},\"rewind_ring_hits\":{},\"rewind_anchor_tokens\":{}}}",
                    s.id, s.is_processing, s.n_ctx, s.n_past, s.n_decoded,
                    s.rewind_ring_entries, s.rewind_ring_cap, s.rewind_ring_bytes,
                    s.rewind_ring_hits, s.rewind_anchor_tokens
                ));
            }
            let body = format!("[{}]", items.join(","));
            let _ = write_json(stream, 200, &body);
        }
        ("GET" | "POST", "/lora-adapters" | "/v1/lora-adapters") => lora_set::handle_lora_adapters(stream, req, sched),
        ("POST", "/v1/messages/count_tokens" | "/messages/count_tokens") => {
            if let Err((code, kind, msg)) = anthropic::handle_count_tokens(stream, req, sched, tok) {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
            if let Err((code, kind, msg)) = responses::handle_input_tokens(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/tokenize") => {
            if let Err((code, kind, msg)) = tokenize::handle_tokenize(stream, req, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/detokenize") => {
            if let Err((code, kind, msg)) = tokenize::handle_detokenize(stream, req, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/apply-template") => {
            if let Err((code, kind, msg)) = tokenize::handle_apply_template(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET", "/metrics") => metrics::handle_metrics(stream, sched),
        ("GET", "/api/version") => ollama::handle_version(stream),
        ("GET", "/api/tags") => ollama::handle_tags(stream, sched),
        ("GET", "/api/ps") => ollama::handle_ps(stream, sched),
        ("POST", p) if p.starts_with("/slots/") => {
            if let Err((code, kind, msg)) = slot_store::handle_slot_action(stream, req, sched, &p["/slots/".len()..]) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET" | "POST", _) => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
        _ => {
            let _ = write_error(stream, 405, "invalid_request_error", &format!("unsupported method {}", req.method));
        }
    }
}

const EMBEDDINGS_ONLY_REFUSAL: &str = "server started with --embeddings (use POST /v1/embeddings)";

pub(crate) use embed::resolve_causal_default_pooling;

fn handle_generation_request(stream: &mut TcpStream, req: &HttpRequest, sched: &Arc<SharedScheduler>, tok: &Tokenizer) {
    if sched.embeddings_only() {
        match (req.method.as_str(), req.path.as_str()) {
            ("POST", "/v1/embeddings" | "/embeddings" | "/api/embed" | "/api/embeddings") => {}
            ("POST", "/v1/messages" | "/messages") => {
                anthropic::write_anthropic_error(stream, 400, "invalid_request_error", EMBEDDINGS_ONLY_REFUSAL);
                return;
            }
            ("POST", "/api/chat" | "/api/generate") => {
                ollama::write_ollama_error(stream, 400, EMBEDDINGS_ONLY_REFUSAL);
                return;
            }
            ("POST", "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions" | "/completion" | "/v1/responses" | "/responses" | "/v1/rerank" | "/rerank") => {
                let _ = write_error(stream, 400, "invalid_request_error", EMBEDDINGS_ONLY_REFUSAL);
                return;
            }
            _ => {}
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/embeddings" | "/embeddings") => {
            if let Err((code, kind, msg)) = embed::handle_embeddings(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/rerank" | "/rerank") => {
            if let Err((code, kind, msg)) = embed::handle_rerank(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/messages" | "/messages") => {
            if let Err((code, kind, msg)) = anthropic::handle_messages(stream, req, sched, tok) {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            if let Err((code, kind, msg)) = openai::handle_chat_completions(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses" | "/responses") => {
            if let Err((code, kind, msg)) = responses::handle_responses(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/completions" | "/completions" | "/completion") => {
            if let Err((code, kind, msg)) = openai::handle_raw_completions(stream, req, sched, tok) {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/api/chat") => {
            if let Err((code, msg)) = ollama::handle_chat(stream, req, sched, tok) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/generate") => {
            if let Err((code, msg)) = ollama::handle_generate(stream, req, sched, tok) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/embed") => {
            if let Err((code, msg)) = ollama::handle_embed(stream, req, sched, tok, false) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        ("POST", "/api/embeddings") => {
            if let Err((code, msg)) = ollama::handle_embed(stream, req, sched, tok, true) {
                ollama::write_ollama_error(stream, code, &msg);
            }
        }
        _ => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
    }
}

fn parse_json_body(req: &HttpRequest) -> std::result::Result<Json, (u16, &'static str, String)> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| (400, "invalid_request_error", "request body is not valid UTF-8".into()))?;
    json::parse(text).map_err(|e| (400, "invalid_request_error", format!("invalid JSON: {e:?}")))
}

#[cfg(test)]
mod tests {
    use super::ServeConfig;
    use crate::{Device, Error, ExecMode, Result, T1Thresholds, T1ThresholdsGuard, active_t1_thresholds};

    #[test]
    fn single_model_t1_configuration_rejects_oob_and_scopes_bypasses() -> Result<()> {
        let mut cfg = ServeConfig {
            t1_thresholds: T1Thresholds { t1_gemm_min_m: 4, ..T1Thresholds::DEFAULT },
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(Error::InvalidArgument(msg)) if msg == "eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]"
        ));
        cfg.t1_thresholds.t1_gemm_min_m = 12;
        cfg.validate()?;
        let outer = T1Thresholds { t1_gemm_min_m: 16, ..T1Thresholds::DEFAULT };
        let _outer = T1ThresholdsGuard::new(outer)?;
        for (no_tune_profile, exec_mode, device, want) in [
            (false, ExecMode::Fast, Device::Gpu, cfg.t1_thresholds),
            (true, ExecMode::Fast, Device::Gpu, T1Thresholds::DEFAULT),
            (false, ExecMode::Exact, Device::Gpu, T1Thresholds::DEFAULT),
            (false, ExecMode::Fast, Device::Cpu, T1Thresholds::DEFAULT),
        ] {
            cfg.no_tune_profile = no_tune_profile;
            {
                let _guard = cfg.t1_guard(exec_mode, device)?;
                assert_eq!(active_t1_thresholds(), want);
            }
            assert_eq!(active_t1_thresholds(), outer);
        }
        Ok(())
    }
}
