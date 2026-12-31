//! CUDA graph decode eligibility, [`CaptureKey`] LRU cache (capacity = 8), boundary tracking,
//! and RoPE / `H5`–`H11` capture gates.

use reference::rope::Scaling;
use crate::{Error, Result};
use kernels::metal::cuda::{ERR_CAPTURE_DYNAMIC_NTK, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC};
use kernels::step_control::MAX_GRAPH_SLOTS;
use std::collections::VecDeque;

/// Maximum entries retained in [`DecodeGraphCache`] before LRU eviction.
pub const DECODE_GRAPH_CACHE_CAP: usize = 8;

/// Maximum `LoopGuard` forced-close sequence length drained 1 token per `[B, 1]` captured graph
/// step. Shared single source of truth between graph classification and `serve::loop_guard`.
pub const MAX_CAPTURE_FORCED_CLOSE_LEN: usize = 8;

/// Full SCB-indexed Fast T1 CUDA decode kernel set required before live `[B, 1]` CUDA graph
/// capture can activate (`cuda-s5a-t1-fast-kernels` dependency gate).
pub const REQUIRED_CUDA_GRAPH_PIPELINES: [&str; 7] = [
    "t1_scb_embed_f32",
    "t1_scb_rope_f32",
    "t1_scb_kv_append_f32",
    "t1_scb_flash_decode_f32",
    "t1_scb_paged_attend_f32",
    "t1_lora_moe_shrink_f32",
    "t1_lora_moe_expand_add_f32",
];

/// Pinned fail-closed diagnostic when forced capture reaches the static SCB decode seam before
/// `cuda-s5a` lands its SCB-indexed T1 decode kernels.
pub const ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE: &str =
    "cuda_graph: static SCB decode encoder requires landed CUDA T1 SCB kernels (cuda-s5a)";

pub use super::graph_exec::{CapturedDecodePlan, DecodeGraphExecutor};

/// KV storage layout participating in [`CaptureKey`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KvMode {
    Contiguous,
    Swa,
    Paged,
    DyadicTq4,
}

/// Exact graph cache identity key matching `approved-spec.md` §1 (including LoRA dispatch
/// topology hash so fixed-bucket graphs never alias mismatched adapter topologies).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CaptureKey {
    pub model_id: u64,
    pub bucket: usize,
    pub loop_depth: u32,
    pub kv_mode: KvMode,
    pub bank_gen: u64,
    pub lora_topology_hash: u64,
    pub kv_epoch: u64,
    pub paged_cap: usize,
    pub dyadic_cap: usize,
}

/// Exact reason why a decode tick takes the uncaptured eager boundary path.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GraphBoundaryReason {
    /// H5: KV cache capacity growth / reallocation.
    H5KvGrowth,
    /// H8: 64-token dyadic seal + `sync_gpu`.
    H8DyadicSeal,
    /// H10: Paged CoW block-fork prologue.
    H10CowPrologue,
    /// H11: Ragged `t != 1`, prefill, speculative verification, DoRA/IA3, or unsupported bank.
    H11RaggedOrUnsupported,
    /// Dynamic NTK RoPE (`Scaling::Dynamic`).
    DynamicNtkRope,
    /// `LoopGuard` forced-close sequence longer than 8 tokens (latched eager until empty).
    LoopGuardLongClose,
    /// Explicit capture-disabled / non-CUDA backend.
    CaptureDisabled,
}

/// Outcome of graph eligibility planning for one decode tick.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CaptureDecision {
    /// Eligible for captured `[bucket, 1]` replay (with inactive lanes padded).
    Captured { bucket: usize },
    /// Must run uncaptured eager decode for `reason`.
    Uncaptured { reason: GraphBoundaryReason, bump_kv_epoch: bool },
}

/// Per-tick inputs governing `H5` / `H8` / `H10` / `H11` / `LoopGuard` capture eligibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeEligibilityInput {
    pub active_slots: usize,
    pub tokens_per_slot: Vec<usize>,
    pub has_prefill: bool,
    pub has_speculative: bool,
    pub is_dynamic_ntk: bool,
    pub has_dora_or_ia3: bool,
    pub needs_kv_growth: bool,
    pub needs_dyadic_seal: bool,
    pub needs_cow_prologue: bool,
    pub kv_address_changed: bool,
    pub loop_guard_eager_latched: bool,
    pub loop_guard_close_len: usize,
}

impl Default for DecodeEligibilityInput {
    fn default() -> Self {
        Self {
            active_slots: 1,
            tokens_per_slot: vec![1],
            has_prefill: false,
            has_speculative: false,
            is_dynamic_ntk: false,
            has_dora_or_ia3: false,
            needs_kv_growth: false,
            needs_dyadic_seal: false,
            needs_cow_prologue: false,
            kv_address_changed: false,
            loop_guard_eager_latched: false,
            loop_guard_close_len: 0,
        }
    }
}

/// Validate that `scaling` is eligible for static position-indexed graph capture.
///
/// Refuses [`Scaling::Dynamic`] (dynamic NTK RoPE) with the exact pinned diagnostic
/// `Error::Unsupported("cuda_graph: dynamic NTK RoPE is unsupported for graph capture")`.
pub fn validate_rope_for_capture(scaling: &Scaling) -> Result<()> {
    if matches!(scaling, Scaling::Dynamic { .. }) {
        Err(Error::Unsupported(ERR_CAPTURE_DYNAMIC_NTK.into()))
    } else {
        Ok(())
    }
}

/// Classify a decode tick into either captured `[bucket, 1]` replay or an explicit uncaptured
/// boundary (validating `active_slots in 1..=16` up front).
pub fn classify_decode_step(input: &DecodeEligibilityInput) -> Result<CaptureDecision> {
    if !(1..=MAX_GRAPH_SLOTS).contains(&input.active_slots) {
        return Err(Error::InvalidArgument("step control: batch size must be in 1..=16".into()));
    }
    if input.tokens_per_slot.len() != input.active_slots {
        return Err(Error::InvalidArgument(
            "cuda_graph: tokens_per_slot length must equal active_slots".into(),
        ));
    }
    if input.is_dynamic_ntk {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::DynamicNtkRope,
            bump_kv_epoch: false,
        });
    }
    if input.has_prefill
        || input.has_speculative
        || input.has_dora_or_ia3
        || input.tokens_per_slot.iter().any(|&t| t != 1)
    {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H11RaggedOrUnsupported,
            bump_kv_epoch: input.kv_address_changed,
        });
    }
    if input.loop_guard_eager_latched || input.loop_guard_close_len > MAX_CAPTURE_FORCED_CLOSE_LEN {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::LoopGuardLongClose,
            bump_kv_epoch: input.kv_address_changed,
        });
    }
    if input.needs_kv_growth {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H5KvGrowth,
            bump_kv_epoch: true,
        });
    }
    if input.needs_dyadic_seal {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H8DyadicSeal,
            // Stable seal without capacity/address change does NOT bump kv_epoch.
            bump_kv_epoch: input.kv_address_changed,
        });
    }
    if input.needs_cow_prologue {
        return Ok(CaptureDecision::Uncaptured {
            reason: GraphBoundaryReason::H10CowPrologue,
            // Stable-base CoW without capacity/address change does NOT bump kv_epoch.
            bump_kv_epoch: input.kv_address_changed,
        });
    }
    Ok(CaptureDecision::Captured { bucket: input.active_slots.next_power_of_two() })
}

/// Separate counters for cache hits, misses, recaptures, evictions, and uncaptured boundaries.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub recaptures: u64,
    pub evictions: u64,
    pub boundaries: u64,
}

struct CacheEntry<E> {
    key: CaptureKey,
    address_fingerprint: u64,
    exec: E,
}

/// 8-entry LRU cache of captured graph executables keyed by [`CaptureKey`] with address-identity
/// verification and explicit drain-before-retirement on eviction or epoch invalidation.
pub struct DecodeGraphCache<E> {
    capacity: usize,
    entries: VecDeque<CacheEntry<E>>,
    stats: GraphCacheStats,
}

impl<E> Default for DecodeGraphCache<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> DecodeGraphCache<E> {
    pub fn new() -> Self {
        Self::with_capacity(DECODE_GRAPH_CACHE_CAP)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), entries: VecDeque::new(), stats: GraphCacheStats::default() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> GraphCacheStats {
        self.stats
    }

    pub fn record_boundary(&mut self) {
        self.stats.boundaries += 1;
    }

    /// Look up `key` verifying exact `address_fingerprint`.
    ///
    /// - Matching key + matching address -> moves to MRU, increments `hits`, returns `Some(&E)`.
    /// - Matching key + changed address -> retires stale entry via `retire_exec`, increments
    ///   `recaptures`, returns `None` so caller recaptures.
    /// - Missing key -> increments `misses`, returns `None`.
    pub fn get_or_retire_stale(
        &mut self,
        key: CaptureKey,
        address_fingerprint: u64,
        mut retire_exec: impl FnMut(E),
    ) -> Option<&E> {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if self.entries[pos].address_fingerprint == address_fingerprint {
                if let Some(entry) = self.entries.remove(pos) {
                    self.entries.push_back(entry);
                }
                self.stats.hits += 1;
                return self.entries.back().map(|e| &e.exec);
            }
            if let Some(stale) = self.entries.remove(pos) {
                retire_exec(stale.exec);
            }
            self.stats.recaptures += 1;
            return None;
        }
        self.stats.misses += 1;
        None
    }

    /// Insert a newly captured executable for `key`, evicting and draining the LRU entry if full.
    pub fn insert(
        &mut self,
        key: CaptureKey,
        address_fingerprint: u64,
        exec: E,
        mut retire_exec: impl FnMut(E),
    ) {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key)
            && let Some(old) = self.entries.remove(pos)
        {
            retire_exec(old.exec);
        }
        while self.entries.len() >= self.capacity {
            if let Some(victim) = self.entries.pop_front() {
                self.stats.evictions += 1;
                retire_exec(victim.exec);
            }
        }
        self.entries.push_back(CacheEntry { key, address_fingerprint, exec });
    }

    /// Drain and retire every entry whose `kv_epoch` differs from `live_epoch` (for `model_id`).
    pub fn retire_stale_kv_epoch(
        &mut self,
        model_id: u64,
        live_epoch: u64,
        mut retire_exec: impl FnMut(E),
    ) -> usize {
        let mut removed = 0usize;
        let mut kept = VecDeque::with_capacity(self.entries.len());
        while let Some(entry) = self.entries.pop_front() {
            if entry.key.model_id == model_id && entry.key.kv_epoch != live_epoch {
                retire_exec(entry.exec);
                removed += 1;
            } else {
                kept.push_back(entry);
            }
        }
        self.entries = kept;
        removed
    }

    /// Drain and retire every entry whose `bank_gen` differs from `live_bank_gen` (for `model_id`).
    pub fn retire_stale_bank_gen(
        &mut self,
        model_id: u64,
        live_bank_gen: u64,
        mut retire_exec: impl FnMut(E),
    ) -> usize {
        let mut removed = 0usize;
        let mut kept = VecDeque::with_capacity(self.entries.len());
        while let Some(entry) = self.entries.pop_front() {
            if entry.key.model_id == model_id && entry.key.bank_gen != live_bank_gen {
                retire_exec(entry.exec);
                removed += 1;
            } else {
                kept.push_back(entry);
            }
        }
        self.entries = kept;
        removed
    }

    /// Drain and retire every entry in the cache.
    pub fn clear_with(&mut self, mut retire_exec: impl FnMut(E)) {
        while let Some(entry) = self.entries.pop_front() {
            retire_exec(entry.exec);
        }
    }
}

/// Probe whether the active CUDA context actually has the Fast/SCB CUDA kernels required for
/// `[B, 1]` graph capture & replay (cached once per process; always `false` on non-CUDA builds).
pub fn cuda_fast_graph_kernels_available() -> bool {
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    {
        static PROBED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *PROBED.get_or_init(|| {
            let Ok(ctx) = crate::context() else { return false };
            REQUIRED_CUDA_GRAPH_PIPELINES.iter().all(|name| ctx.pipeline(name).is_ok())
        })
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
    {
        false
    }
}

/// Fail closed with an explicit `Error::Unsupported` when a caller forces CUDA graph capture
/// without landed Fast/SCB CUDA kernel artifacts.
pub fn require_cuda_fast_graph_kernels() -> Result<()> {
    if !kernels::CUDA_BACKEND {
        return Err(Error::Unsupported("cuda_graph: CUDA backend is not active".into()));
    }
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    {
        let ctx = crate::context()?;
        for name in REQUIRED_CUDA_GRAPH_PIPELINES {
            if let Err(e) = ctx.pipeline(name) {
                return Err(Error::Unsupported(format!(
                    "cuda_graph: required CUDA Fast/SCB kernel `{name}` unavailable: {e}"
                )));
            }
        }
        Ok(())
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
    {
        Err(Error::Unsupported("cuda_graph: CUDA backend is not active".into()))
    }
}

/// Whether the active backend supports live `[B, 1]` CUDA graph capture (requires both the CUDA
/// backend AND landed Fast/SCB CUDA kernels — never returns `true` on missing kernels).
pub fn cuda_graph_decode_enabled() -> bool {
    kernels::CUDA_BACKEND && cuda_fast_graph_kernels_available()
}

/// Whether the full-model static SCB-indexed CUDA decode encoder (`cuda-s5a`) is landed and active.
#[inline]
pub const fn cuda_static_scb_decode_encoder_available() -> bool {
    false
}

/// Fail closed with [`ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE`] until `cuda-s5a` lands its
/// static SCB-indexed decode encoder.
pub fn require_cuda_static_scb_decode_encoder() -> Result<()> {
    if cuda_static_scb_decode_encoder_available() {
        Ok(())
    } else {
        Err(Error::Unsupported(ERR_STATIC_SCB_DECODE_ENCODER_UNAVAILABLE.into()))
    }
}

/// Fail closed with the pinned `CAPTURE_NO_ALLOC` diagnostic if called during capture.
pub fn forbid_in_capture() -> Result<()> {
    if kernels::metal::capture_no_alloc_active() {
        Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
