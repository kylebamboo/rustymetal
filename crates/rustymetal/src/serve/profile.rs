//! Serving intent profiles (`--profile auto|interactive|code|desktop|team|batch`),
//! load-time [`ServeProfilePolicy`], and Pillar 3 tile-slack cooperative prefill chunk sizing
//! ([`CoopChunkPolicy`]).

use super::radix::EngineSlot;
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::{Device, Error, Result};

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

/// Adaptive serving throughput vs. latency profile
/// (`--profile auto|interactive|code|desktop|team|batch`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ServeProfile {
    /// Switch automatically between the architecture-aware interactive floor and full batch
    /// prefill based on pending queue depth, slot saturation, and streaming mode.
    #[default]
    Auto,
    /// Pin cooperative prefill to the architecture-aware floor (`512` dense, `512..=2048` MoE)
    /// for smooth interactive SSE inter-token latency.
    Interactive,
    /// Multi-agent coding swarm profile: tile-slack `c = 2`, bounded larger `RadixPrefixCache`
    /// (`cap = 32`, `max_bytes <= 8 GiB`), grammar DFA LRU `<= 32`, and pre-warmed JSON grammar.
    Code,
    /// Always-on personal desktop profile: foreground `stream: true` priority (`c = 1` whenever
    /// any streaming slot is actively decoding) and zero host-CPU drafting contention.
    Desktop,
    /// Small-team multi-connection profile: tile-slack `c = 2` with host-CPU drafting enabled.
    Team,
    /// Pin cooperative prefill to the full chunk size (up to `2048`, capped by memory headroom)
    /// for maximum batch throughput (`filings/hr`).
    Batch,
}

impl ServeProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(ServeProfile::Auto),
            "interactive" => Ok(ServeProfile::Interactive),
            "code" => Ok(ServeProfile::Code),
            "desktop" => Ok(ServeProfile::Desktop),
            "team" => Ok(ServeProfile::Team),
            "batch" => Ok(ServeProfile::Batch),
            other => Err(Error::InvalidArgument(format!(
                "unknown --profile {other:?} (expected auto, interactive, code, desktop, team, or batch)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ServeProfile::Auto => "auto",
            ServeProfile::Interactive => "interactive",
            ServeProfile::Code => "code",
            ServeProfile::Desktop => "desktop",
            ServeProfile::Team => "team",
            ServeProfile::Batch => "batch",
        }
    }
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
}
