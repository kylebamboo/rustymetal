//! Serving intent profiles (`--profile auto|interactive|code|desktop|team|batch`),
//! load-time [`ServeProfilePolicy`], and Pillar 3 tile-slack cooperative prefill chunk sizing
//! ([`CoopChunkPolicy`]).

pub mod unified;

use super::ServeConfig;
use super::config::ExplicitServeOverrides;
use super::radix::EngineSlot;
use crate::kvcache::{KvCacheConfig, KvQuant};
use crate::nn::LlamaModel;
use crate::preflight::autotune::{
    AppliedServeTuneEntry, KvChoice, TunedServeKnobs, detect_model_arch, resolve_checkpoint_tune_profile,
};
pub use crate::preflight::autotune::ServeProfile;
use crate::{AttnImpl, Device, ExecMode, T1Thresholds};
use std::path::Path;

/// Bounded `RadixPrefixCache` entry cap under `--profile code`.
pub const CODE_RADIX_CAP: usize = 32;

/// Effective radix cache entry cap override for a [`ServeProfile`].
pub const fn effective_radix_cap(profile: ServeProfile) -> Option<usize> {
    match profile {
        ServeProfile::Code => Some(CODE_RADIX_CAP),
        _ => None,
    }
}
/// Bounded grammar DFA LRU cache cap under `--profile code`.
pub const CODE_GRAMMAR_DFA_LRU_CAP: usize = 128;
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
        let has_mtp = model.effective_mtp_draft_k(None) > 0
            && model.adapter.is_none()
            && cfg.fuse_adapter.is_none()
            && cfg.mounted_extents.is_none();
        let has_rmvf_table = cfg
            .pruned_draft_head_table
            .as_ref()
            .map_or_else(|| crate::mtp::default_pruned_head_table_path(Some(model_path)), Clone::clone)
            .is_file();
        let arch_caps = model.arch_caps();
        let requires_single_slot =
            arch_caps.depth.native_batch_decode == crate::nn::NativeBatchKind::SingleSlotOnly;
        let supports_tq4_kv = !arch_caps.kv.bypass_tq4_to_latent
            && !cfg.persist.context_shift
            && cfg.kv_config.window.is_none()
            && model
                .new_cache_with(KvCacheConfig { quant: Some(crate::offload::cli::tq4_mode_for_model(model, &cfg.kv_config)), ..cfg.kv_config })
                .is_ok();
        Self { has_mtp, has_rmvf_table, requires_single_slot, supports_tq4_kv }
    }
}

/// Resolve the effective inline depth from the same cache snapshot used for admission.
#[doc(hidden)]
pub fn preopen_mtp_depth(
    cfg: &ServeConfig, tune: &AppliedServeTuneEntry, draft_model: bool, inline_blocked: bool,
) -> Option<usize> {
    if inline_blocked || draft_model || cfg.paged_kv || cfg.embeddings_only
        || cfg.draft_head.is_some() || cfg.fuse_adapter.is_some() || cfg.mtp_model.is_some()
    {
        return Some(0);
    }
    cfg.mtp_draft_k.or_else(|| {
        if cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::SPEC_K) || !cfg.lora.is_empty() {
            return None;
        }
        tune.serve_knobs.as_ref().and_then(|k| k.spec_k)
            .filter(|&k| k == 0 || !cfg.kv_config.quant.is_some_and(|q| q.is_tq4()))
    })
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
    if cfg.embeddings_only || cfg.paged_kv {
        return Vec::new();
    }
    use ExplicitServeOverrides as Explicit;
    let mask = cfg.explicit_tune_overrides;
    let mut applied = Vec::new();
    if let Some(k) = knobs.spec_k
        && !explicit.mtp
        && !mask.contains(Explicit::SPEC_K)
        && !explicit.draft_model
        && caps.has_mtp
        && cfg.lora.is_empty()
        && cfg.fuse_adapter.is_none()
        && cfg.mounted_extents.is_none()
        && !(k > 0 && cfg.kv_config.quant.is_some_and(|q| q.is_tq4()))
    {
        cfg.mtp_draft_k = Some(k);
        applied.push(format!("spec_k={k}"));
    }
    if let Some(choice) = knobs.kv_quant
        && !explicit.kv_quant
        && !mask.contains(Explicit::KV_QUANT)
        && !mask.contains(Explicit::KV_SPARSE_TOP_K)
        && !explicit.kv_dtype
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
                if caps.supports_tq4_kv
                    && !cfg.persist.context_shift
                    && cfg.kv_config.window.is_none()
                    && !mtp_or_draft_active
                {
                    cfg.kv_config.quant = Some(KvQuant::Tq4);
                    applied.push("kv_quant=tq4".into());
                }
            }
        }
    }
    if let Some(slots) = knobs.slots
        && !explicit.slots
        && !mask.contains(Explicit::SLOTS)
        && !explicit.slots_auto
        && !explicit.low_mem
        && (!caps.requires_single_slot || slots == 1)
    {
        cfg.slots = slots;
        applied.push(format!("slots={slots}"));
    }
    if let Some(chunk) = knobs.prefill_chunk
        && !explicit.prefill_chunk
        && !mask.contains(Explicit::PREFILL_CHUNK)
        && !explicit.low_mem
    {
        cfg.prefill_chunk = chunk;
        cfg.kv_config.prefill_chunk = Some(chunk);
        applied.push(format!("prefill_chunk={chunk}"));
    }
    if let Some(prof) = knobs.profile
        && !explicit.profile
        && !mask.contains(Explicit::PROFILE)
    {
        cfg.profile = prof;
        applied.push(format!("profile={}", prof.as_str()));
    }
    if let Some(raw_pdh) = knobs.pruned_draft_head
        && !explicit.pruned_draft_head
        && !mask.contains(Explicit::PRUNED_DRAFT_HEAD)
        && !explicit.draft_model
        && !cfg.kv_config.quant.is_some_and(|q| q.is_tq4())
        && caps.has_mtp
        && cfg.lora.is_empty()
        && cfg.fuse_adapter.is_none()
        && cfg.mounted_extents.is_none()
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
    let res = resolve_checkpoint_tune_profile(profile_path, model_path, cfg.profile, exec_mode, cpu, cfg.no_tune_profile);
    apply_resolved_knobs(res, model_path, model, cfg, explicit, None)
}

/// Apply a matching tune profile, including its attention implementation, to a serving model.
pub fn apply_serve_tune_profile_with_attn(
    profile_path: Option<&Path>,
    model_path: &Path,
    model: &mut LlamaModel,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Option<String> {
    let res = resolve_checkpoint_tune_profile(
        profile_path, model_path, cfg.profile, model.exec_mode, model.device == Device::Cpu, cfg.no_tune_profile,
    );
    apply_resolved_serve_tune_profile(res, model_path, model, cfg, explicit)
}

/// Whether the model and resolved KV configuration admit the Flash attention implementation.
pub fn supports_flash_attention(model: &LlamaModel, kv: &KvCacheConfig) -> bool {
    model.qwen4.is_none()
        && model.deepseek2.is_none()
        && model.deepseek41.is_none()
        && model.glm5.is_none()
        && model.nemochonk.is_none()
        && model.inkling2.is_none()
        && model.gpt_oss.is_none()
        && !model.llama4.as_ref().is_some_and(|l4| l4.config.attn_chunk_size > 0)
        && model.config.head_dim <= crate::flash::MAX_D
        && !model.gemma4.as_ref().is_some_and(|g| {
            g.config.head_dim_global.max(g.config.head_dim_swa) > crate::flash::MAX_D
        })
        && crate::kvcache::check_flash_kv(kv.window.is_some(), kv.quant).is_ok()
}

/// Resolve an optional CLI `--attn` override (`None` = `auto`) after `exec_mode` is known.
///
/// Explicit `--attn exact` or `--attn flash` is preserved verbatim (keeping fail-closed checks
/// intact). Under `auto`, `ExecMode::Fast` selects `AttnImpl::Flash` whenever the loaded model
/// and KV config support it, while `ExecMode::Exact` (`--exact` / `--t2` / `--cpu`) selects
/// `AttnImpl::Exact`.
pub fn resolve_attn_for_model(
    explicit: Option<AttnImpl>,
    exec_mode: ExecMode,
    model: &LlamaModel,
    kv: &KvCacheConfig,
) -> AttnImpl {
    if let Some(a) = explicit {
        return a;
    }
    let mut resolved_kv = crate::kvcache::resolve_kv_config(model, *kv).0;
    if resolved_kv.window.is_some() && resolved_kv.quant == Some(KvQuant::Auto) {
        resolved_kv.quant = None;
    }
    if exec_mode == ExecMode::Fast && supports_flash_attention(model, &resolved_kv) {
        AttnImpl::Flash
    } else {
        AttnImpl::Exact
    }
}

/// Resolve router-entry attention once the model is loaded: explicit `--attn` / JSON `"attn"`
/// stays fail-closed, while omitted / `"auto"` selects `Flash` in `ExecMode::Fast` when supported
/// (including `paged_kv` with `head_dim <= 512`), and `Exact` under `ExecMode::Exact` or non-Flash
/// models.
pub(super) fn resolve_router_attn(model: &LlamaModel, requested: AttnImpl, cfg: &ServeConfig) -> AttnImpl {
    if cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN) {
        requested
    } else if model.exec_mode == ExecMode::Exact {
        AttnImpl::Exact
    } else {
        resolve_attn_for_model(None, model.exec_mode, model, &cfg.kv_config)
    }
}

pub(super) fn apply_resolved_serve_tune_profile(
    res: AppliedServeTuneEntry,
    model_path: &Path,
    model: &mut LlamaModel,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Option<String> {
    let mut attn = model.attn_impl;
    let notice = apply_resolved_knobs(res, model_path, model, cfg, explicit, Some(&mut attn));
    model.attn_impl = attn;
    notice
}

fn apply_resolved_knobs(
    res: AppliedServeTuneEntry,
    model_path: &Path,
    model: &LlamaModel,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
    attn: Option<&mut AttnImpl>,
) -> Option<String> {
    cfg.t1_thresholds = res.t1_thresholds;
    if !res.applied { return res.notice; }
    let applied_knobs = res.serve_knobs.as_ref().map_or_else(Vec::new, |knobs| {
        let caps = ServeModelCapabilities::for_model(model, model_path, cfg);
        let mut applied = apply_tuned_serve_knobs(cfg, knobs, explicit, caps);
        if let (Some(attn), Some(tuned)) = (attn, knobs.attn)
            && !cfg.embeddings_only
            && !cfg.paged_kv
            && !explicit.low_mem
            && !cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN)
            && (tuned == AttnImpl::Exact
                || supports_flash_attention(model, &crate::kvcache::resolve_kv_config(model, cfg.kv_config).0))
        {
            *attn = tuned;
            let name = match tuned { AttnImpl::Exact => "exact", AttnImpl::Flash => "flash" };
            applied.push(format!("attn={name}"));
        }
        applied
    });
    let arch = detect_model_arch(model_path).unwrap_or_else(|| "unknown".into());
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
    /// Optional grammar DFA LRU cap override (`Some(128)` on `Code`).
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
    model.arch_caps().kv.has_recurrent_state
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

    /// Bounded prefill chunk for legacy TQ4/TqK8V4 state rebuilds: caps `kv_cfg.prefill_chunk`
    /// against the serving memory ceiling (`min(prefill_chunk, mem_ceiling)`).
    pub(crate) fn replay_prefill_chunk(model: &LlamaModel, kv_cfg: KvCacheConfig, tokens_len: usize) -> usize {
        let mem_ceiling = if model.device == Device::Gpu {
            let headroom = estimate_memory_headroom_bytes(model, 1, tokens_len.max(1), kv_cfg);
            memory_headroom_ceiling(headroom, 0)
        } else {
            2048
        };
        kv_cfg.prefill_chunk.unwrap_or(mem_ceiling).min(mem_ceiling).max(1)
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
mod tests;
