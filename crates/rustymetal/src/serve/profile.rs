//! Serving intent profiles (`--profile auto|interactive|code|desktop|team|batch`),
//! load-time [`ServeProfilePolicy`], and Pillar 3 tile-slack cooperative prefill chunk sizing
//! ([`CoopChunkPolicy`]).

use super::ServeConfig;
use super::radix::EngineSlot;
use crate::kvcache::{KvCacheConfig, KvQuant};
use crate::nn::LlamaModel;
use crate::preflight::autotune::{
    KvChoice, TuneProfileKey, TunedServeKnobs, apply_serve_tune_profile_entry,
    current_tune_profile_key, detect_model_arch,
};
pub use crate::preflight::autotune::ServeProfile;
use crate::{Device, ExecMode, T1Thresholds};
use std::path::Path;

/// Bounded `RadixPrefixCache` entry cap under `--profile code`.
pub const CODE_RADIX_CAP: usize = 32;
/// Bounded grammar DFA LRU cache cap under `--profile code`.
pub const CODE_GRAMMAR_DFA_LRU_CAP: usize = 32;
/// Minimum byte budget for `RadixPrefixCache` (`128 MiB`).
pub const RADIX_MIN_BYTES: usize = 128 << 20;
/// Maximum byte budget for `RadixPrefixCache` (`8 GiB`).
pub const RADIX_MAX_BYTES: usize = 8 << 30;
const EIGHT_GIB_U64: u64 = 8 << 30;
/// Tile-slack minimum prefill floor (`>= 16` tokens, clamped to `ceil` / `slot_chunk`).
pub const TILE_SLACK_MIN_CHUNK: usize = 16;
/// GEMM M-tile width (`BM = 64`) used by Pillar 3 tile-slack piggybacking.
pub const TILE_SLACK_TILE_M: usize = 64;

/// Explicit single-model `serve` CLI flags that take strict L1 precedence over
/// `tune_profile.json` `serve_knobs`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExplicitServeFlags {
    pub mtp: bool,
    pub kv_quant: bool,
    pub kv_dtype: bool,
    pub slots: bool,
    pub slots_auto: bool,
    pub prefill_chunk: bool,
    pub profile: bool,
    pub pruned_draft_head: bool,
    pub low_mem: bool,
    pub draft_model: bool,
}

/// Model capability flags gating which persisted `serve_knobs` may safely apply.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ServeModelCapabilities {
    pub has_mtp: bool,
    pub has_rmvf_table: bool,
    pub requires_single_slot: bool,
    pub supports_tq4_kv: bool,
}

impl ServeModelCapabilities {
    /// Inspect a loaded single-model `serve` instance and its model path (zero weight mutation).
    pub fn for_model(model: &LlamaModel, model_path: &Path, cfg: &ServeConfig) -> Self {
        let has_mtp = model.mtp_head().is_some() && model.adapter.is_none();
        let has_rmvf_table = cfg
            .pruned_draft_head_table
            .as_ref()
            .map_or_else(|| crate::mtp::default_pruned_head_table_path(Some(model_path)), Clone::clone)
            .is_file();
        let requires_single_slot =
            model.gemma4.as_ref().is_some_and(|g| g.config.has_ple_or_kv_sharing());
        let supports_tq4_kv = model.deepseek2.is_none()
            && model.glm5.is_none()
            && cfg.kv_config.window.is_none()
            && model
                .new_cache_with(KvCacheConfig { quant: Some(KvQuant::Tq4), ..cfg.kv_config })
                .is_ok();
        Self { has_mtp, has_rmvf_table, requires_single_slot, supports_tq4_kv }
    }
}

/// Apply validated `tune_profile.json` `serve_knobs` strictly below explicit CLI flags,
/// `--low-mem`, `--embeddings`, `--slots auto`, and model capability gates.
///
/// Returns the ordered list of `key=value` entries actually applied for 1-line provenance logging.
pub fn apply_tuned_serve_knobs(
    cfg: &mut ServeConfig,
    knobs: &TunedServeKnobs,
    explicit: ExplicitServeFlags,
    caps: ServeModelCapabilities,
) -> Vec<String> {
    if cfg.embeddings_only {
        return Vec::new();
    }
    let mut applied = Vec::new();
    if let Some(k) = knobs.spec_k
        && !explicit.mtp
        && !explicit.draft_model
        && caps.has_mtp
        && !(k > 0 && cfg.kv_config.quant.is_some_and(|q| q.is_tq4()))
    {
        cfg.mtp_draft_k = Some(k);
        applied.push(format!("spec_k={k}"));
    }
    if let Some(choice) = knobs.kv_quant
        && !explicit.kv_quant
        && !explicit.low_mem
    {
        match choice {
            KvChoice::F16 => {
                cfg.kv_config.quant = None;
                applied.push("kv_quant=none".into());
            }
            KvChoice::Tq4 => {
                let mtp_or_draft_active =
                    explicit.draft_model || (caps.has_mtp && cfg.mtp_draft_k != Some(0));
                if caps.supports_tq4_kv && cfg.kv_config.window.is_none() && !mtp_or_draft_active {
                    cfg.kv_config.quant = Some(KvQuant::Tq4);
                    applied.push("kv_quant=tq4".into());
                }
            }
        }
    }
    if let Some(slots) = knobs.slots
        && !explicit.slots
        && !explicit.slots_auto
        && (!caps.requires_single_slot || slots == 1)
    {
        cfg.slots = slots;
        applied.push(format!("slots={slots}"));
    }
    if let Some(chunk) = knobs.prefill_chunk
        && !explicit.prefill_chunk
        && !explicit.low_mem
    {
        cfg.prefill_chunk = chunk;
        cfg.kv_config.prefill_chunk = Some(chunk);
        applied.push(format!("prefill_chunk={chunk}"));
    }
    if let Some(prof) = knobs.profile
        && !explicit.profile
    {
        cfg.profile = prof;
        applied.push(format!("profile={}", prof.as_str()));
    }
    if let Some(raw_pdh) = knobs.pruned_draft_head
        && !explicit.pruned_draft_head
        && !explicit.draft_model
        && caps.has_mtp
        && let Ok(mode) = crate::mtp::PrunedDraftHeadMode::parse(raw_pdh)
        && (!mode.is_enabled() || (caps.has_rmvf_table && cfg.mtp_draft_k != Some(0)))
    {
        cfg.pruned_draft_head = mode;
        applied.push(format!("pruned_draft_head={}", mode.as_str()));
    }
    applied
}

/// Format the verbatim 1-line stderr provenance log when `tune_profile.json` is applied.
pub fn format_applied_tune_profile_notice(
    arch: &str,
    t1: T1Thresholds,
    applied_knobs: &[String],
) -> String {
    let t1_state = if t1 == T1Thresholds::DEFAULT { "default" } else { "custom" };
    let knobs = if applied_knobs.is_empty() { "none".to_string() } else { applied_knobs.join(", ") };
    format!("serve: applied tune_profile.json (arch={arch}; t1={t1_state}; serve_knobs: {knobs})")
}

/// Resolve and apply `tune_profile.json` (Tier T1 thresholds + non-overridden `serve_knobs`) for
/// single-model `rustymetal serve`, returning any 1-line stderr provenance/warning message.
pub fn apply_serve_tune_profile_for_model(
    profile_path: Option<&Path>,
    model_path: &Path,
    model: &LlamaModel,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
    exec_mode: ExecMode,
    cpu: bool,
) -> Option<String> {
    if cfg.no_tune_profile || cpu || exec_mode == ExecMode::Exact {
        let empty = TuneProfileKey {
            chip_name: String::new(), macos_build: String::new(),
            rustymetal_git_sha: String::new(), model_arch: String::new(),
        };
        return apply_serve_tune_profile_entry(profile_path, &empty, exec_mode, cpu, cfg.no_tune_profile).notice;
    }
    let arch = detect_model_arch(model_path)?;
    let key = current_tune_profile_key(arch.clone());
    let res = apply_serve_tune_profile_entry(profile_path, &key, exec_mode, cpu, cfg.no_tune_profile);
    if !res.applied { return res.notice; }
    let applied_knobs = res.serve_knobs.as_ref().map_or_else(Vec::new, |knobs| {
        let caps = ServeModelCapabilities::for_model(model, model_path, cfg);
        apply_tuned_serve_knobs(cfg, knobs, explicit, caps)
    });
    Some(format_applied_tune_profile_notice(&arch, res.t1_thresholds, &applied_knobs))
}

/// Boot-time serving policy derived strictly from [`ServeProfile`] and load-time model geometry
/// (`model.moe_geometry()`, `has_mtp`, `is_recurrent_model` — never a model-architecture flag).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ServeProfilePolicy {
    pub profile: ServeProfile,
    /// Tile-slack multiplier `c` in `((64 * c) - M_decode).max(16).min(ceil).min(slot_chunk)`.
    /// `None` preserves existing `Auto` / `Interactive` / `Batch` contracts verbatim.
    pub tile_slack_cap_c: Option<usize>,
    /// When `true` (`Desktop`), enforce `c = 1` whenever *any* `stream: true` slot is actively
    /// decoding (slot-index independent; avoids any `select_idle_slot` slot-0 race).
    pub foreground_stream_priority: bool,
    /// Whether host P-core/AMX drafting is permitted (`false` on `Desktop`, `true` otherwise).
    pub allow_host_cpu_draft: bool,
    /// Optional `RadixPrefixCache` entry cap override (`Some(32)` on `Code`).
    pub radix_cap: Option<usize>,
    /// Optional `RadixPrefixCache` byte budget override (`Code`).
    pub radix_max_bytes: Option<usize>,
    /// Optional grammar DFA LRU cap override (`Some(32)` on `Code`).
    pub grammar_dfa_lru_cap: Option<usize>,
    /// Whether to pre-warm `cached_compile_json_object_grammar()` at engine startup (`Code`).
    pub prewarm_json_object_grammar: bool,
    /// Load-time MoE geometry `(num_experts, active_experts)` (`(1, 1)` for dense).
    pub moe_geometry: (usize, usize),
    /// Whether the loaded model exposes an MTP speculative head.
    pub has_mtp: bool,
    /// Whether the loaded model carries recurrent / hybrid state.
    pub is_recurrent_model: bool,
}

/// Bounded `RadixPrefixCache` byte cap for `--profile code`:
/// `(headroom / 4).min(8 GiB)`, clamped `<= default_max_bytes` when `headroom < 8 GiB`,
/// with a `128 MiB` floor.
pub fn code_radix_max_bytes(headroom_bytes: u64, default_max_bytes: usize) -> usize {
    let quarter = usize::try_from(headroom_bytes / 4).unwrap_or(RADIX_MAX_BYTES);
    let raw = quarter.min(RADIX_MAX_BYTES);
    let capped = if headroom_bytes < EIGHT_GIB_U64 {
        raw.min(default_max_bytes)
    } else {
        raw
    };
    capped.max(RADIX_MIN_BYTES)
}

/// Whether `model` carries hybrid / recurrent state (GDN, ShortConv, Mamba, etc.).
pub(super) fn is_recurrent_model(model: &LlamaModel) -> bool {
    model.config.hybrid.is_some()
        || model.qwen4.is_some()
        || model.inkling2.is_some()
        || model.glm5.is_some()
        || model.nemotron_h.is_some()
        || model.nemochonk.is_some()
}

impl ServeProfilePolicy {
    /// Derive the serving policy from `profile`, load-time model geometry, and memory headroom.
    pub fn derive(
        profile: ServeProfile,
        moe_geometry: (usize, usize),
        has_mtp: bool,
        is_recurrent_model: bool,
        headroom_bytes: u64,
        default_radix_max_bytes: usize,
    ) -> Self {
        let tile_slack_cap_c = match profile {
            ServeProfile::Desktop => Some(1),
            ServeProfile::Code | ServeProfile::Team => Some(2),
            ServeProfile::Auto | ServeProfile::Interactive | ServeProfile::Batch => None,
        };
        let foreground_stream_priority = matches!(profile, ServeProfile::Desktop);
        let allow_host_cpu_draft = !matches!(profile, ServeProfile::Desktop);
        let (radix_cap, radix_max_bytes, grammar_dfa_lru_cap, prewarm_json_object_grammar) =
            if matches!(profile, ServeProfile::Code) {
                (
                    Some(CODE_RADIX_CAP),
                    Some(code_radix_max_bytes(headroom_bytes, default_radix_max_bytes)),
                    Some(CODE_GRAMMAR_DFA_LRU_CAP),
                    true,
                )
            } else {
                (None, None, None, false)
            };
        ServeProfilePolicy {
            profile,
            tile_slack_cap_c,
            foreground_stream_priority,
            allow_host_cpu_draft,
            radix_cap,
            radix_max_bytes,
            grammar_dfa_lru_cap,
            prewarm_json_object_grammar,
            moe_geometry,
            has_mtp,
            is_recurrent_model,
        }
    }

    pub(super) fn for_model(
        model: &LlamaModel,
        profile: ServeProfile,
        headroom_bytes: u64,
    ) -> Self {
        Self::derive(
            profile,
            model.moe_geometry(),
            model.mtp_head().is_some(),
            is_recurrent_model(model),
            headroom_bytes,
            super::radix::default_radix_max_bytes(),
        )
    }
}

/// Startup-resolved cooperative prefill chunk sizing policy.
#[derive(Copy, Clone, Debug)]
pub struct CoopChunkPolicy {
    pub profile: ServeProfile,
    pub explicit_override: Option<usize>,
    pub prefill_chunk: usize,
    pub arch_floor: usize,
    pub mem_ceiling: usize,
}

/// Minimum GPU-efficient prefill chunk from model MoE geometry (`(1, 1)` for dense -> `512`;
/// `(E, k)` for any MoE -> `((32 * E) / k).next_power_of_two().clamp(512, 2048)`).
pub(super) fn arch_prefill_floor(model: &LlamaModel) -> usize {
    let (e, k) = model.moe_geometry();
    ((32 * e) / k.max(1)).next_power_of_two().clamp(512, 2048)
}

/// Cap prefill chunk on memory-tight systems (`< 4 GiB => 512`, `< 8 GiB => 1024`, else `2048`).
pub fn memory_headroom_ceiling(available_bytes: u64, used_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    let headroom = available_bytes.saturating_sub(used_bytes);
    if headroom < 4 * GIB {
        512
    } else if headroom < 8 * GIB {
        1024
    } else {
        2048
    }
}

fn estimate_slot_kv_bytes(model: &LlamaModel, ctx_size: usize, kv_cfg: KvCacheConfig) -> u64 {
    model
        .kv_estimate(ctx_size, ctx_size, &kv_cfg, crate::kvcache::KvUse::PromptThenDecode)
        .bytes as u64
}

/// Estimate remaining working-set headroom after loaded weights and `slots` full-context KV caches.
pub(super) fn estimate_memory_headroom_bytes(
    model: &LlamaModel,
    slots: usize,
    ctx_size: usize,
    kv_cfg: KvCacheConfig,
) -> u64 {
    if model.device == Device::Gpu {
        let avail = crate::device_info().map_or(u64::MAX, |i| i.recommended_working_set);
        // every owned buffer of the process (other models, draft / projector weights, caches, scratch) plus the
        // quantised weights every loaded model views in place from a mapped file (`mapped_view_bytes`), or this
        // model's own mapped bytes if more (float tensors too): `live_bytes` would count each mapped file whole,
        // next to the tensors copied out of it
        let mapped = (crate::alloc::mapped_view_bytes().max(0) as u64).max(model.weight_bytes_split().1 as u64);
        let weights = (crate::alloc::owned_bytes().max(0) as u64).saturating_add(mapped);
        let kv_all = estimate_slot_kv_bytes(model, ctx_size, kv_cfg).saturating_mul(slots as u64);
        avail.saturating_sub(weights.saturating_add(kv_all))
    } else {
        crate::device_info()
            .ok()
            .and_then(|d| d.physical_memory)
            .unwrap_or(EIGHT_GIB_U64)
    }
}

impl CoopChunkPolicy {
    pub(super) fn for_model(
        model: &LlamaModel,
        slots: usize,
        ctx_size: usize,
        kv_cfg: KvCacheConfig,
        prefill_chunk: usize,
        profile: ServeProfile,
        explicit_override: Option<usize>,
    ) -> (Self, ServeProfilePolicy) {
        let arch_floor = arch_prefill_floor(model);
        let headroom = estimate_memory_headroom_bytes(model, slots, ctx_size, kv_cfg);
        let mem_ceiling = if model.device == Device::Gpu {
            memory_headroom_ceiling(headroom, 0)
        } else {
            2048
        };
        let chunk_policy = CoopChunkPolicy {
            profile,
            explicit_override: explicit_override.map(|n| n.max(1)),
            prefill_chunk: prefill_chunk.max(1),
            arch_floor,
            mem_ceiling,
        };
        let profile_policy = ServeProfilePolicy::for_model(model, profile, headroom);
        (chunk_policy, profile_policy)
    }

    /// Whether this policy uses Pillar 3 tile-slack capping on ticks with active decode.
    pub const fn uses_tile_slack(self, has_active_decode: bool) -> bool {
        has_active_decode
            && self.explicit_override.is_none()
            && matches!(self.profile, ServeProfile::Desktop | ServeProfile::Code | ServeProfile::Team)
    }

    /// Resolve the cooperative prefill chunk for a scheduler tick.
    ///
    /// - Explicit `--coop-prefill-chunk` pins `prefill_chunk.min(pinned)` while decoding (unchanged).
    /// - `Interactive`, `Batch`, and `Auto` preserve their existing `arch_floor` / `ceil` contracts verbatim.
    /// - `Desktop` (`c = 1` whenever *any* `stream: true` slot is actively decoding; `c = 2` otherwise),
    ///   `Code` (`c = 2`), and `Team` (`c = 2`) apply Pillar 3 tile-slack:
    ///   `((64 * c).saturating_sub(active_decode_rows)).max(16).min(ceil).min(slot_chunk)`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunk_for_tick(
        self,
        has_active_decode: bool,
        pending_queue: usize,
        active_slots: usize,
        total_slots: usize,
        any_non_stream: bool,
        any_long_prompt: bool,
        active_decode_rows: usize,
        any_active_stream_decode: bool,
        slot_chunk: Option<usize>,
    ) -> usize {
        let cap_slot = |n: usize| slot_chunk.map_or(n, |sc| n.min(sc.max(1)));
        if let Some(pinned) = self.explicit_override {
            let base = if has_active_decode {
                self.prefill_chunk.min(pinned)
            } else {
                self.prefill_chunk
            };
            return cap_slot(base);
        }
        let ceil = self.prefill_chunk.min(self.mem_ceiling);
        if !has_active_decode {
            return cap_slot(ceil);
        }
        let floor = self.arch_floor.min(ceil);
        let raw = match self.profile {
            ServeProfile::Interactive => floor,
            ServeProfile::Batch => ceil,
            ServeProfile::Auto => {
                let batch_pressure = pending_queue > 0
                    || any_non_stream
                    || (total_slots > 0 && active_slots >= total_slots && any_long_prompt);
                if batch_pressure { ceil } else { floor }
            }
            ServeProfile::Desktop => {
                let c = if any_active_stream_decode { 1usize } else { 2usize };
                ((TILE_SLACK_TILE_M * c).saturating_sub(active_decode_rows))
                    .max(TILE_SLACK_MIN_CHUNK)
                    .min(ceil)
            }
            ServeProfile::Code | ServeProfile::Team => {
                let c = 2usize;
                ((TILE_SLACK_TILE_M * c).saturating_sub(active_decode_rows))
                    .max(TILE_SLACK_MIN_CHUNK)
                    .min(ceil)
            }
        };
        cap_slot(raw)
    }

    pub(super) fn chunk_for_slots(self, slots: &[EngineSlot], pending_queue: usize) -> usize {
        let (
            mut active,
            mut decoding,
            mut decode_rows,
            mut any_stream_decode,
            mut non_stream,
            mut long_prompt,
        ) = (0usize, false, 0usize, false, false, false);
        for s in slots {
            if let Some(a) = s.active.as_ref() {
                active += 1;
                if a.prefill_pos >= a.job.prompt_tokens.len() {
                    decoding = true;
                    decode_rows += 1;
                    any_stream_decode |= a.job.stream;
                }
                non_stream |= !a.job.stream;
                long_prompt |= a.job.prompt_tokens.len() > 2048;
            }
        }
        self.chunk_for_tick(
            decoding,
            pending_queue,
            active,
            slots.len(),
            non_stream,
            long_prompt,
            decode_rows,
            any_stream_decode,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{CoopChunkPolicy, ServeProfile, memory_headroom_ceiling};

    #[test]
    fn memory_headroom_caps_tight_systems() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(memory_headroom_ceiling(32 * GIB, 29 * GIB), 512);
        assert_eq!(memory_headroom_ceiling(32 * GIB, 26 * GIB), 1024);
        assert_eq!(memory_headroom_ceiling(96 * GIB, 40 * GIB), 2048);
    }

    #[test]
    fn auto_profile_switches_between_interactive_floor_and_batch_ceiling() {
        let p = CoopChunkPolicy {
            profile: ServeProfile::Auto,
            explicit_override: None,
            prefill_chunk: 2048,
            arch_floor: 1024,
            mem_ceiling: 2048,
        };
        // Interactive streaming with spare slots -> architecture floor (1024 for 256E MoE).
        assert_eq!(p.chunk_for_tick(true, 0, 2, 4, false, true, 1, true, None), 1024);
        // Queued requests -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 1, 2, 4, false, false, 1, true, None), 2048);
        // All slots saturated with long prompts -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 0, 4, 4, false, true, 2, true, None), 2048);
        // Non-streaming request -> ramp to batch ceiling (2048).
        assert_eq!(p.chunk_for_tick(true, 0, 2, 4, true, false, 1, false, None), 2048);
        // Explicit override pins deterministically regardless of profile/pressure.
        let pinned = CoopChunkPolicy { explicit_override: Some(768), ..p };
        assert_eq!(pinned.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 768);
        assert_eq!(pinned.chunk_for_tick(false, 5, 4, 4, true, true, 0, false, None), 2048);
        // Interactive profile always pins floor while decoding.
        let inter = CoopChunkPolicy { profile: ServeProfile::Interactive, ..p };
        assert_eq!(inter.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 1024);
        // Batch profile always pins ceiling (respecting mem_ceiling).
        let tight = CoopChunkPolicy { profile: ServeProfile::Batch, mem_ceiling: 1024, ..p };
        assert_eq!(tight.chunk_for_tick(true, 0, 1, 4, false, false, 1, true, None), 1024);
    }

    #[test]
    fn desktop_stream_priority_on_nonzero_slot_and_code_bounds() {
        use crate::kvcache::{KvCache, KvCacheConfig};
        use crate::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
        use crate::serve::engine::GenerationJob;
        use crate::serve::radix::{ActiveJob, EngineSlot, RadixPrefixCache, RewindRingConfig, SlotRewindRing};
        use crate::serve::tools::{ToolFamily, ToolStreamParser};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let make_job = |req_id: u64, prompt_len: usize, prefill_pos: usize, stream: bool| -> ActiveJob {
            let (tx, _rx) = std::sync::mpsc::channel();
            ActiveJob {
                job: GenerationJob {
                    req_id,
                    prompt_tokens: vec![1; prompt_len],
                    system_prefix_len: 0,
                    history_calls: 0,
                    explicit_prefix_len: None,
                    cache_prompt: false,
                    stream,
                    protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
                    split_reasoning: false,
                    max_new: 16,
                    params: Default::default(),
                    custom_dry_breakers: false,
                    seed: 0,
                    stop_strings: Vec::new(),
                    grammar: None,
                    tools: None,
                    ext: Default::default(),
                    lora: Default::default(),
                    media: Vec::new(),
                    cancelled: Arc::new(AtomicBool::new(false)),
                    tx,
                },
                reused_tokens: 0,
                prefill_pos,
                sys_anchor_at: None,
                shared_anchor_at: None,
                body_anchor_at: None,
                prompt_anchor_at: None,
                next_logits: None,
                pending_token: None,
                sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
                completion_tokens: 0,
                decoder: TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new()),
                emitted_answer: String::new(),
                grammar_session: None,
                tool_parser: ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), 1),
                call_opener: None,
                enqueued_at: Instant::now(),
                started_at: Instant::now(),
                prefill_done_at: None,
                first_token_at: None,
                last_token_at: None,
                pld_miss: false,
                mtp_stats: Default::default(),
                spec_stats: Default::default(),
            }
        };
        let make_slot = |id: usize, active: Option<ActiveJob>| -> EngineSlot {
            EngineSlot {
                id,
                cache: KvCache::new(1, KvCacheConfig::default()),
                mtp_state: None,
                mtp_last_hc: None,
                draft: None,
                cached_tokens: Vec::new(),
                system_anchor: None,
                shared_anchor: None,
                body_anchor: None,
                prompt_anchor: None,
                last_used: 0,
                active,
                shifted_keep: None,
                lora: Default::default(),
                cache_gen: 0,
                rewind_ring: SlotRewindRing::new(id, RewindRingConfig::default()),
            }
        };

        let desk = CoopChunkPolicy {
            profile: ServeProfile::Desktop,
            explicit_override: None,
            prefill_chunk: 2048,
            arch_floor: 512,
            mem_ceiling: 2048,
        };
        // Slot 0 prefilling non-stream, slot 1 idle, slot 2 decoding stream: true -> MUST enforce c = 1 (63).
        let slots_stream_s2 = vec![
            make_slot(0, Some(make_job(1, 200, 0, false))),
            make_slot(1, None),
            make_slot(2, Some(make_job(2, 10, 10, true))),
        ];
        assert_eq!(desk.chunk_for_slots(&slots_stream_s2, 3), 63);

        // Slot 2 decoding stream: false (no streaming foreground slot) -> relaxes to c = 2 (127).
        let slots_bg_only = vec![
            make_slot(0, Some(make_job(1, 200, 0, false))),
            make_slot(1, None),
            make_slot(2, Some(make_job(2, 10, 10, false))),
        ];
        assert_eq!(desk.chunk_for_slots(&slots_bg_only, 0), 127);

        // Code profile RadixPrefixCache bounds: cap = 32, max_bytes clamped to [128 MiB, 8 GiB].
        let pol = super::ServeProfilePolicy::derive(
            ServeProfile::Code,
            (1, 1),
            false,
            false,
            16 << 30,
            2 << 30,
        );
        let radix = RadixPrefixCache::new_with_limits(4, pol.radix_cap, pol.radix_max_bytes);
        assert_eq!(radix.cap(), super::CODE_RADIX_CAP);
        assert_eq!(radix.max_bytes(), 4 << 30);
    }

    #[test]
    fn tuned_serve_knobs_precedence_caps_and_provenance() {
        use super::{
            ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs,
            format_applied_tune_profile_notice,
        };
        use crate::kvcache::KvQuant;
        use crate::mtp::PrunedDraftHeadMode;
        use crate::preflight::autotune::{KvChoice, TunedServeKnobs};
        use crate::serve::ServeConfig;
        use crate::T1Thresholds;

        let knobs = TunedServeKnobs {
            spec_k: Some(2), kv_quant: Some(KvChoice::Tq4), slots: Some(4),
            prefill_chunk: Some(512), profile: Some(ServeProfile::Code), pruned_draft_head: Some("auto"),
        };
        let all_caps = ServeModelCapabilities {
            has_mtp: true, has_rmvf_table: true, requires_single_slot: false, supports_tq4_kv: true,
        };

        // 1. MTP active (spec_k=2) forbids TQ4 KV even when supports_tq4_kv=true; other 5 knobs apply.
        let mut cfg = ServeConfig::default();
        let applied = apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), all_caps);
        assert_eq!(applied, vec!["spec_k=2", "slots=4", "prefill_chunk=512", "profile=code", "pruned_draft_head=auto"]);
        assert_eq!((cfg.mtp_draft_k, cfg.kv_config.quant, cfg.slots, cfg.prefill_chunk, cfg.profile, cfg.pruned_draft_head),
            (Some(2), None, 4, 512, ServeProfile::Code, PrunedDraftHeadMode::Auto));
        assert_eq!(
            format_applied_tune_profile_notice("qwen3", T1Thresholds::DEFAULT, &applied),
            "serve: applied tune_profile.json (arch=qwen3; t1=default; serve_knobs: spec_k=2, slots=4, prefill_chunk=512, profile=code, pruned_draft_head=auto)"
        );

        // 2. Non-MTP model skips spec_k & pruned_draft_head, applies TQ4 when supported, skips when MLA/unsupported.
        let mut cfg_dense = ServeConfig::default();
        let dense_caps = ServeModelCapabilities { has_mtp: false, ..all_caps };
        let app_dense = apply_tuned_serve_knobs(&mut cfg_dense, &knobs, ExplicitServeFlags::default(), dense_caps);
        assert_eq!(app_dense, vec!["kv_quant=tq4", "slots=4", "prefill_chunk=512", "profile=code"]);
        assert_eq!(cfg_dense.kv_config.quant, Some(KvQuant::Tq4));
        let mut cfg_mla = ServeConfig::default();
        let mla_caps = ServeModelCapabilities { has_mtp: false, supports_tq4_kv: false, ..all_caps };
        assert_eq!(apply_tuned_serve_knobs(&mut cfg_mla, &knobs, ExplicitServeFlags::default(), mla_caps),
            vec!["slots=4", "prefill_chunk=512", "profile=code"]);

        // 3. Explicit CLI flags, --low-mem, --slots auto, --embeddings, --draft-model, and caps all win.
        let mut cfg_cli = ServeConfig {
            slots: 1, prefill_chunk: 1024, profile: ServeProfile::Desktop, mtp_draft_k: Some(1),
            pruned_draft_head: PrunedDraftHeadMode::Blocks256, ..ServeConfig::default()
        };
        let all_exp = ExplicitServeFlags {
            mtp: true, kv_quant: true, kv_dtype: false, slots: true, slots_auto: false,
            prefill_chunk: true, profile: true, pruned_draft_head: true, low_mem: false, draft_model: false,
        };
        assert!(apply_tuned_serve_knobs(&mut cfg_cli, &knobs, all_exp, all_caps).is_empty());
        assert_eq!((cfg_cli.slots, cfg_cli.prefill_chunk, cfg_cli.profile, cfg_cli.mtp_draft_k, cfg_cli.pruned_draft_head),
            (1, 1024, ServeProfile::Desktop, Some(1), PrunedDraftHeadMode::Blocks256));

        let mut cfg_low = ServeConfig { prefill_chunk: 512, ..ServeConfig::default() };
        let app_low = apply_tuned_serve_knobs(&mut cfg_low, &knobs, ExplicitServeFlags { low_mem: true, slots_auto: true, ..Default::default() }, dense_caps);
        assert_eq!(app_low, vec!["profile=code"]);
        assert_eq!((cfg_low.kv_config.quant, cfg_low.slots, cfg_low.prefill_chunk), (None, 2, 512));

        let mut cfg_emb = ServeConfig { embeddings_only: true, ..ServeConfig::default() };
        assert!(apply_tuned_serve_knobs(&mut cfg_emb, &knobs, ExplicitServeFlags::default(), all_caps).is_empty());
        let custom_t1 = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
        assert_eq!(format_applied_tune_profile_notice("glm5", custom_t1, &[]),
            "serve: applied tune_profile.json (arch=glm5; t1=custom; serve_knobs: none)");

        // 4. Gemma 4 single-slot gate & missing RMVF table gate & explicit TQ4 vs tuned spec_k.
        let mut cfg_g4 = ServeConfig::default();
        let g4_caps = ServeModelCapabilities { has_mtp: true, has_rmvf_table: false, requires_single_slot: true, supports_tq4_kv: true };
        let app_g4 = apply_tuned_serve_knobs(&mut cfg_g4, &knobs, ExplicitServeFlags::default(), g4_caps);
        assert_eq!(app_g4, vec!["spec_k=2", "prefill_chunk=512", "profile=code"]);
        assert_eq!((cfg_g4.slots, cfg_g4.pruned_draft_head), (2, PrunedDraftHeadMode::Off));
        let mut cfg_tq4 = ServeConfig::default();
        cfg_tq4.kv_config.quant = Some(KvQuant::Tq4);
        let app_tq4 = apply_tuned_serve_knobs(&mut cfg_tq4, &knobs, ExplicitServeFlags { kv_quant: true, ..Default::default() }, all_caps);
        assert!(!app_tq4.iter().any(|s| s.starts_with("spec_k=")));
        assert_eq!(cfg_tq4.mtp_draft_k, None);
    }
}
