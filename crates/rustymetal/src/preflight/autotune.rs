//! Header-only model inventory, static roofline solver, and tune profile support.
//!
//! The inventory and static solver operate on bounded header reads. Checkpoint
//! fingerprinting samples two weight windows, and explicit calibration runs
//! bounded Fast GPU probes.

use super::{Facts, GIB};
use crate::{Error, Result};
use std::path::Path;

pub mod calibrate;
pub mod fingerprint;
pub(crate) mod gguf_headers;
pub(crate) mod headers;
pub mod profile_store;
mod tune_profile;
mod caps;
use caps::model_kv_quant_cap;
pub use caps::{ArchTuneCaps, KvQuantCap};

pub use headers::detect_model_arch;
pub use fingerprint::{CheckpointFingerprint, CheckpointProfileIdentity, compute_checkpoint_fingerprint};
pub(crate) use fingerprint::fingerprint_from_gguf_plan;
pub use profile_store::{
    ProfileSummary, UnifiedProfile, UnifiedProfileKnobs, UnifiedProfileMode, UnifiedProfileStore,
    apply_unified_profile_overrides,
};
pub use tune_profile::{
    AppliedServeTuneEntry, LoadedTuneProfileEntry, ServeProfile, TUNE_PROFILE_MAX_BYTES,
    TUNE_PROFILE_SCHEMA_VERSION, TuneProfileBypassReason, TuneProfileEntryOutcome, TuneProfileKey, TuneProfileKeyV2,
    TuneProfileLoadOutcome, TunedServeKnobs, apply_serve_tune_profile,
    apply_serve_tune_profile_entry, current_tune_profile_key, default_tune_profile_path,
    default_tune_profile_path_from,
    format_ignore_warning, format_skip_notice, resolve_checkpoint_tune_profile, resolve_checkpoint_tune_profile_with_inventory, resolve_tune_profile, resolve_tune_profile_entry, wired_ram_bucket_gib,
};

#[cfg(test)]
mod roofline_tests;
#[cfg(test)]
mod tests;

/// Allowed `BM = 64`-aligned prefill chunk buckets for autotune knob solving.
pub const PREFILL_CHUNK_BUCKETS: [usize; 6] = [64, 128, 256, 512, 1024, 2048];

/// Parse a binary byte size string (`123`, `64K`, `512M`, `48G`, `1T`).
pub fn parse_byte_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mul) = match s.char_indices().last()? {
        (i, 'k' | 'K') => (&s[..i], 1u64 << 10),
        (i, 'm' | 'M') => (&s[..i], 1 << 20),
        (i, 'g' | 'G') => (&s[..i], 1 << 30),
        (i, 't' | 'T') => (&s[..i], 1 << 40),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok()?.checked_mul(mul)
}

/// Conservative roofline bandwidth and parallelism seeds by Metal device name.
fn gpu_roofline(facts: &Facts, min_kv_heads: usize) -> (f64, usize) {
    let mut words = facts.gpu.split_whitespace();
    let apple_silicon = words.next() == Some("Apple")
        && words.next().is_some_and(|chip| {
            chip.strip_prefix('M').is_some_and(|n| n.parse::<u32>().is_ok())
        });
    let (bw, narrow, wide) = match (apple_silicon, words.next()) {
        (true, Some("Ultra")) => (650e9, 512, 256),
        (true, Some("Max")) => (400e9, 256, 192),
        (true, Some("Pro")) => (200e9, 256, 128),
        (true, None) => (150e9, 128, 128),
        _ => (400e9, 256, 128),
    };
    (bw, if (1..=4).contains(&min_kv_heads) { narrow } else { wide })
}

/// Byte accounting for one architectural execution region (e.g. non-looped body, looped cycle
/// region, or MTP draft head).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionWeightBytes {
    /// Number of visits to this region per forward step (`>= 1` for active regions; e.g.
    /// `num_loops` / `loop_cycles` for looped architectures).
    pub cycles: usize,
    /// Dense (always-read) weight bytes read on each visit to this region.
    pub dense_bytes: u64,
    /// Total routed-expert weight pool bytes across all `n_experts` in this region.
    pub routed_expert_pool_bytes: u64,
    /// Total number of routed experts in this region (`0` if dense-only).
    pub n_experts: usize,
    /// Active routed experts selected per token (`top_k`; `0` if dense-only).
    pub top_k: usize,
}

impl RegionWeightBytes {
    /// Unique resident weight bytes held by this region (dense + routed expert pool).
    pub fn resident_bytes(&self) -> u64 {
        self.dense_bytes.saturating_add(self.routed_expert_pool_bytes)
    }

    /// Expected weight bytes read from this region in one forward step over `active_rows`
    /// (`R = (k + 1) * streams`) rows, multiplying by `cycles` visits.
    pub fn step_read_bytes(&self, active_rows: usize) -> u64 {
        if self.cycles == 0 {
            return 0;
        }
        let routed_read = if self.routed_expert_pool_bytes > 0
            && self.n_experts > 0
            && self.top_k > 0
            && active_rows > 0
        {
            let frac = union_fraction(self.top_k, self.n_experts, active_rows);
            let est = (self.routed_expert_pool_bytes as f64 * frac).round();
            if est.is_finite() && est >= 0.0 {
                (est as u64).min(self.routed_expert_pool_bytes)
            } else {
                self.routed_expert_pool_bytes
            }
        } else {
            0
        };
        (self.cycles as u64).saturating_mul(self.dense_bytes.saturating_add(routed_read))
    }
}

/// Expected fraction of `n_experts` touched at least once across `r` independent uniform
/// `top_k`-of-`n_experts` token selections: `1 - (1 - a / n)^r`, computed stably via
/// `ln_1p` / `exp_m1` with exact endpoints (`0`, `1`, `a / n`) and clamped to
/// `[a / n, min(n, a * r) / n]` for `r > 0`.
pub fn union_fraction(top_k: usize, n_experts: usize, r: usize) -> f64 {
    if n_experts == 0 || top_k == 0 || r == 0 {
        return 0.0;
    }
    if top_k >= n_experts {
        return 1.0;
    }
    let a = top_k as f64;
    let n = n_experts as f64;
    let p = a / n;
    if r == 1 {
        return p;
    }
    let lo = p;
    let hi = (n_experts.min(top_k.saturating_mul(r)) as f64) / n;
    let raw = -((r as f64) * (-p).ln_1p()).exp_m1();
    if raw.is_finite() {
        raw.clamp(lo, hi)
    } else {
        hi
    }
}

/// Expected count of distinct experts touched across `r` rows, bounded in
/// `a..=min(n, a * r)` for `r > 0` (`0.0` when `r == 0 || top_k == 0 || n_experts == 0`).
pub fn expected_distinct_experts(top_k: usize, n_experts: usize, r: usize) -> f64 {
    if n_experts == 0 || top_k == 0 || r == 0 {
        return 0.0;
    }
    let lo = top_k.min(n_experts) as f64;
    let hi = n_experts.min(top_k.saturating_mul(r)) as f64;
    (union_fraction(top_k, n_experts, r) * (n_experts as f64)).clamp(lo, hi)
}

/// Header-only weight & KV geometry inventory for a safetensors directory, single `.safetensors`
/// file, or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelByteInventory {
    /// Architecture and topology derived from checkpoint headers.
    pub arch_caps: ArchTuneCaps,
    /// Additional weights in an explicitly attached sidecar draft head.
    pub draft_head_region: Option<RegionWeightBytes>,
    /// Per-slot storage for the sidecar's 1,024-token KV ring.
    pub draft_swa_kv_bytes_per_slot: u64,
    /// Shortlist size for an attached sidecar draft head.
    pub draft_shortlist_k: Option<usize>,
    /// Model architecture identifier (`model_type` or GGUF `general.architecture`).
    pub model_arch: String,
    /// Unique resident Metal weight bytes (deduping tied `embed_tokens` / `lm_head`, excluding
    /// skipped multimodal towers and host-only PLE tables).
    pub resident_weight_bytes: u64,
    /// Host-only PLE table bytes (counted separately from Metal wired residency when mapped).
    pub host_only_ple_bytes: u64,
    /// True when `lm_head` is tied to `embed_tokens` (counted once in `resident_weight_bytes`,
    /// while `lm_head_read_bytes` still counts its read per forward visit).
    pub tied_embeddings: bool,
    /// Token embedding table bytes (resident once).
    pub embed_bytes: u64,
    /// Output LM head bytes read per forward visit (equals `embed_bytes` when tied).
    pub lm_head_read_bytes: u64,
    /// Body regions (single region for non-looped models; prelude / loop / coda for looped models).
    pub regions: Vec<RegionWeightBytes>,
    /// Optional MTP / NextN draft head weight bytes.
    pub mtp_region: Option<RegionWeightBytes>,
    /// Total logical transformer layers.
    pub num_layers: usize,
    /// Number of hybrid recurrent / SSM / linear-attention layers.
    pub num_hybrid_layers: usize,
    /// Estimated recurrent state bytes per slot snapshot across all hybrid layers.
    pub hybrid_state_bytes_per_slot_snapshot: u64,
    /// Estimated F16/BF16 KV cache bytes per token across all attention layers.
    pub f16_kv_bytes_per_token: u64,
    /// Global attention KV bytes per token, excluding indexer keys.
    pub global_f16_kv_bpt: u64,
    /// Sliding-window attention KV bytes per token, at the same precision as global KV.
    pub swa_f16_kv_bpt: u64,
    /// DSA indexer key bytes per token. Compressed KPool rows are billed separately.
    pub dsa_index_bpt: u64,
    /// DSA global attention's token budget.
    pub dsa_top_k: Option<usize>,
    /// Raw TQ4 (`34 B / 64 dims`) estimate per token (`None` for MLA).
    /// Use `arch_caps.kv_quant_cap` to determine whether TQ4 is legal.
    pub tq4_kv_bytes_per_token: Option<u64>,
    /// True when checkpoint headers include MTP / NextN draft layers.
    pub has_mtp: bool,
    /// True when the checkpoint uses MLA (bypasses TQ4 KV quantisation).
    pub is_mla: bool,
}

impl ModelByteInventory {
    /// Inspect a sidecar's config and weight headers without loading any weights.
    pub fn attach_draft_head_header(&mut self, path: &Path) -> Result<()> {
        let (shortlist, region, kv_bytes) = headers::draft_head_header(path)?;
        self.draft_shortlist_k = Some(shortlist);
        self.draft_head_region = Some(region);
        self.draft_swa_kv_bytes_per_slot = kv_bytes;
        Ok(())
    }

    /// Cache identity of the speculative draft topology, independent of filesystem paths.
    pub fn draft_key(&self) -> String {
        self.draft_shortlist_k.map_or_else(
            || if self.has_mtp { "inline_mtp".into() } else { "none".into() },
            |k| format!("sidecar:{k}"),
        )
    }

    /// Inspect `path` (safetensors dir, single `.safetensors`, or `.gguf` / split GGUF) using
    /// header-only file reads (zero `mmap`, zero runtime probes).
    pub fn from_path(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        if meta.is_dir() {
            headers::inventory_from_safetensors_dir(path)
        } else if !meta.is_file() {
            Err(Error::Format(format!(
                "{}: expected a regular model file or safetensors directory",
                path.display()
            )))
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            gguf_headers::inventory_from_gguf(path)
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            headers::inventory_from_safetensors_file(path)
        } else {
            Err(Error::Format(format!(
                "{}: unsupported model format for header-only inventory (expected safetensors dir/file or .gguf)",
                path.display()
            )))
        }
    }

    #[doc(hidden)]
    pub fn from_gguf_plan(plan: &crate::gguf::GgufHeaderPlan) -> Result<Self> {
        gguf_headers::inventory_from_gguf_plan(plan)
    }

    /// Non-streamable resident weight bytes, independent of region visit counts.
    pub fn spine_resident_bytes(&self) -> u64 {
        let head = if self.tied_embeddings { 0 } else { self.lm_head_read_bytes };
        let body = self.regions.iter().fold(self.embed_bytes.saturating_add(head), |sum, region| {
            sum.saturating_add(region.dense_bytes)
        });
        self.mtp_region.iter().chain(self.draft_head_region.iter())
            .filter(|region| region.cycles > 0)
            .fold(body, |sum, region| sum.saturating_add(region.resident_bytes()))
    }

    fn kv_planes(&self, choice: KvChoice) -> (u64, u64) {
        let (global, swa) = if self.global_f16_kv_bpt == 0
            && self.swa_f16_kv_bpt == 0 && self.dsa_index_bpt == 0
        {
            (self.f16_kv_bytes_per_token, 0)
        } else {
            (self.global_f16_kv_bpt, self.swa_f16_kv_bpt)
        };
        if choice == KvChoice::F16 {
            return (global, swa);
        }
        let quant = self.tq4_kv_bytes_per_token.unwrap_or(0);
        let total = u128::from(global) + u128::from(swa);
        let quant_swa = (u128::from(quant) * u128::from(swa))
            .checked_div(total).unwrap_or(0) as u64;
        (quant - quant_swa, quant_swa)
    }

    fn index_residency_bytes(&self, ctx: usize) -> u64 {
        let rows = match self.arch_caps.index_kpool {
            Some(1) if ctx > 0 => ctx.checked_next_power_of_two().unwrap_or(usize::MAX).max(64),
            Some(kpool) if kpool > 1 => ctx.saturating_add(ctx / kpool),
            _ => caps::kv_backing_rows(ctx),
        };
        self.dsa_index_bpt.saturating_mul(rows as u64)
    }

    /// KV backing bytes at the chosen chunk and context. Flat SWA keeps the full backing.
    pub fn kv_residency_bytes(&self, ctx: usize, slots: usize, choice: KvChoice, prefill_chunk: usize) -> u64 {
        let (global, swa) = self.kv_planes(choice);
        let rows = caps::kv_backing_rows(ctx);
        let swa_rows = self.swa_ring_rows(rows, prefill_chunk).unwrap_or(rows);
        global.saturating_mul(rows as u64)
            .saturating_add(swa.saturating_mul(swa_rows as u64))
            .saturating_add(self.index_residency_bytes(ctx))
            .saturating_mul(slots as u64)
    }

    pub(crate) fn auto_kv_candidates(&self, ctx: usize, chunk: usize) -> [u64; 3] {
        [
            self.kv_residency_bytes(ctx, 1, KvChoice::F16, chunk),
            self.sealed_kv_residency_bytes(ctx, chunk, 6),
            self.sealed_kv_residency_bytes(ctx, chunk, 5),
        ]
    }

    pub(crate) fn sealed_kv_residency_bytes(&self, ctx: usize, chunk: usize, code_bits: u64) -> u64 {
        use reference::tq4::{SEAL_ROWS, SINK_ROWS, TAIL_ROWS};
        let dense = self.kv_residency_bytes(ctx, 1, KvChoice::F16, chunk);
        let (global, _) = self.kv_planes(KvChoice::F16);
        let full = global.saturating_mul(caps::kv_backing_rows(ctx) as u64);
        let fixed = global.saturating_mul((SINK_ROWS + TAIL_ROWS) as u64);
        let sealed = ctx.saturating_sub(SINK_ROWS) / SEAL_ROWS * SEAL_ROWS;
        let rows = if sealed == 0 { SEAL_ROWS } else { caps::kv_backing_rows(sealed) };
        // Both halves contribute an F16 scale per 64 channels and an F16 mean per 64 tokens.
        dense.saturating_sub(full).saturating_add(fixed)
            .saturating_add(global.saturating_mul(rows as u64).saturating_mul(code_bits + 1) / 32)
    }

    fn swa_ring_rows(&self, rows: usize, prefill_chunk: usize) -> Option<usize> {
        self.arch_caps.swa_window.filter(|_| self.arch_caps.swa_storage_is_ring).map(|window| {
            rows.min(caps::swa_ring_rows(window, prefill_chunk))
        })
    }

    /// KV traffic for a decode step, including a full prefix read for GLM Loop's first bank.
    pub fn kv_decode_step_bytes(&self, ctx: usize, slots: usize, choice: KvChoice) -> u64 {
        let (global, swa) = self.kv_planes(choice);
        let global_rows = ctx.min(self.dsa_top_k.unwrap_or(ctx));
        let mut swa_rows = ctx.min(self.arch_caps.swa_window.unwrap_or(ctx));
        if self.is_mla && !self.arch_caps.swa_storage_is_ring && swa > 0 && self.dsa_top_k.is_some() {
            swa_rows = swa_rows.saturating_add(ctx);
        }
        global.saturating_mul(global_rows as u64)
            .saturating_add(swa.saturating_mul(swa_rows as u64))
            .saturating_add(self.dsa_index_bpt.saturating_mul(ctx as u64))
            .saturating_mul(slots as u64)
    }

    /// Estimated weight bytes read during one forward step over `active_rows` rows.
    pub fn step_weight_read_bytes(&self, active_rows: usize, include_mtp: bool) -> u64 {
        let mut total = self.lm_head_read_bytes;
        for r in &self.regions {
            total = total.saturating_add(r.step_read_bytes(active_rows));
        }
        if include_mtp && let Some(ref mtp) = self.mtp_region {
            total = total.saturating_add(mtp.step_read_bytes(active_rows));
        }
        total
    }
}

/// KV cache precision / quantisation choice returned by [`solve_knobs`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvChoice {
    /// 16-bit (`F16` / `BF16`) KV cache (`quant = None`).
    F16,
    /// 4-bit TurboQuant (`KvQuant::Tq4`) on compatible cache and verification paths.
    Tq4,
}

/// Inputs to the static roofline knob solver [`solve_knobs`].
#[derive(Clone, Debug, PartialEq)]
pub struct KnobSolveRequest {
    /// Desired concurrent serving slots (`>= 1`).
    pub target_slots: usize,
    /// Desired context length per slot in tokens (`>= 2`).
    pub target_ctx: usize,
    /// Candidate speculative / MTP draft depth (`0..=4`).
    pub spec_k: usize,
    /// True when serving runs with an MTP head or external draft model.
    pub uses_mtp_or_draft: bool,
    /// True when TQ4 KV quantisation is supported for the target model & attention mode.
    pub tq4_supported: bool,
    /// Additional fixed resident bytes (buffer pool cap, mmproj, scratch floor, etc.).
    pub extra_resident_bytes: u64,
    /// Per-token prefill scratch bytes used to size the prefill chunk bucket in
    /// `{64, 128, 256, 512, 1024, 2048}`.
    pub prefill_scratch_bytes_per_token: u64,
    /// Optional conservative chunk latency ceiling in ms (`None` = scratch-only sizing).
    pub max_chunk_ms: Option<f64>,
    /// Optional effective memory bandwidth in bytes/sec (defaults to a conservative Metal device tier).
    pub effective_bw_bytes_per_sec: Option<f64>,
    /// Minimum acceptable context length when shrinking context to fit (defaults to `min(256, target_ctx)`).
    pub min_ctx: Option<usize>,
    /// Optional TQ4 codec penalty expressed in equivalent byte-transfer overhead per token
    /// (compared against `f16_kv - tq4_kv` transfer savings when both F16 and TQ4 fit).
    pub tq4_codec_overhead_bytes_per_token: Option<u64>,
}

impl Default for KnobSolveRequest {
    fn default() -> Self {
        Self {
            target_slots: 2,
            target_ctx: 32768,
            spec_k: 0,
            uses_mtp_or_draft: false,
            tq4_supported: true,
            extra_resident_bytes: 0,
            prefill_scratch_bytes_per_token: 0,
            max_chunk_ms: None,
            effective_bw_bytes_per_sec: None,
            min_ctx: None,
            tq4_codec_overhead_bytes_per_token: None,
        }
    }
}

/// Output of [`solve_knobs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolvedKnobs {
    pub slots: usize,
    pub ctx_size: usize,
    pub spec_k: usize,
    pub kv_choice: KvChoice,
    pub prefill_chunk: usize,
    /// Suggested Flash decode split-K threadgroup target.
    pub recommended_splitk_target_tgs: usize,
    /// Pageable host memory for four hybrid or SWA turn checkpoints.
    pub recommended_rewind_budget_mib: usize,
    /// Speculative serving limits. Zero means no eligible workload at this limit.
    pub spec_max_slots: usize,
    pub spec_max_ctx: usize,
    /// Total memory ceiling: `min(effective_wired_limit, ram - max(2 GiB, ram / 20))`.
    pub memory_budget_bytes: u64,
    /// Remaining pool budget after subtracting `resident_weight_bytes + extra_resident_bytes`.
    pub pool_budget_bytes: u64,
    /// Hybrid / recurrent state pool residency: `eff_slots * (best_k + 2) * snapshot_bytes`.
    pub hybrid_state_pool_bytes: u64,
    /// Total KV residency for `(slots, ctx_size, kv_choice)`.
    pub kv_total_bytes: u64,
    /// Estimated base weight bytes read per decode/verify step.
    pub base_weight_step_bytes: u64,
    /// Estimated KV bytes read per decode/verify step.
    pub kv_step_bytes: u64,
    /// True if `slots` or `ctx_size` was reduced below the requested targets to fit.
    pub reduced_to_fit: bool,
}

/// Memory budget for static roofline solving:
/// `min(effective_wired_limit, ram - max(2 GiB, ram / 20))`.
pub fn autotune_memory_budget(facts: &Facts) -> Option<u64> {
    let ram_budget = facts
        .physical_memory
        .filter(|&ram| ram > 0)
        .map(|ram| ram.saturating_sub((2 * GIB).max(ram / 20)));
    let wired = facts.effective_wired_limit();
    match (wired, ram_budget) {
        (Some(w), Some(r)) => Some(w.min(r)),
        (w, r) => w.or(r),
    }
}

fn knob_pool_budget(facts: &Facts, fixed_residency: u64) -> Result<(u64, u64)> {
    let memory_budget = autotune_memory_budget(facts).ok_or_else(|| {
        Error::Unsupported("preflight: unable to determine host memory budget for autotune".into())
    })?;
    if fixed_residency >= memory_budget {
        return Err(Error::Unsupported(format!(
            "preflight: fixed residency ({fixed_residency} B) exceeds memory budget ({memory_budget} B)"
        )));
    }
    Ok((memory_budget, memory_budget - fixed_residency))
}

/// Solve serving knobs `(slots, ctx_size, kv_choice, prefill_chunk)` analytically from
/// header-only [`ModelByteInventory`] and [`Facts`] without mapping weights or running probes.
pub fn solve_knobs(
    inv: &ModelByteInventory,
    facts: &Facts,
    req: &KnobSolveRequest,
) -> Result<SolvedKnobs> {
    if req.target_slots == 0 {
        return Err(Error::InvalidArgument("preflight: target_slots must be >= 1".into()));
    }
    if req.target_ctx < 2 {
        return Err(Error::InvalidArgument("preflight: target_ctx must be >= 2".into()));
    }
    if inv.num_layers == 0
        || (inv.num_hybrid_layers < inv.num_layers && inv.f16_kv_bytes_per_token == 0)
    {
        return Err(Error::Format(
            "preflight: missing KV geometry in model inventory (cannot size slots/context with zero KV bytes)".into(),
        ));
    }
    let best_k = req.spec_k.min(4);
    let verify_rows = best_k + 1;
    let draft_requested = req.uses_mtp_or_draft
        || (best_k > 0 && (inv.has_mtp || inv.draft_head_region.is_some()));
    let spec_active = best_k > 0 && draft_requested;
    let draft = inv.draft_head_region.as_ref().filter(|region| spec_active && region.cycles > 0);
    let draft_weights = draft.map_or(0, RegionWeightBytes::resident_bytes);
    let fixed_residency = inv.resident_weight_bytes.saturating_add(req.extra_resident_bytes)
        .saturating_add(draft_weights);
    let (memory_budget, pool_budget) = knob_pool_budget(facts, fixed_residency)?;
    let min_chunk_scratch = req
        .prefill_scratch_bytes_per_token
        .saturating_mul(PREFILL_CHUNK_BUCKETS[0] as u64);
    if min_chunk_scratch > pool_budget {
        return Err(Error::Unsupported(format!(
            "preflight: minimum prefill chunk scratch ({min_chunk_scratch} B) exceeds pool budget ({pool_budget} B)"
        )));
    }
    // Inventories assembled by callers can omit topology and supply legality in the request.
    let sealed_verify = matches!(
        inv.arch_caps.kv_quant_cap, KvQuantCap::SealedTq4 { supports_spec_verify: true }
    ) && verify_rows <= 16;
    let tq4_allowed = req.tq4_supported
        && (inv.arch_caps.topology_key.is_empty() || inv.arch_caps.kv_quant_cap.supports_tq4())
        && (!draft_requested || sealed_verify)
        && !inv.is_mla
        && inv.tq4_kv_bytes_per_token.is_some();

    let runtime_overhead = |slots: usize| {
        let hybrid = (slots as u64).saturating_mul((best_k + 2) as u64)
            .saturating_mul(inv.hybrid_state_bytes_per_slot_snapshot);
        let spec = if spec_active {
            let verify_scratch = (verify_rows as u64)
                .saturating_mul(req.prefill_scratch_bytes_per_token);
            verify_scratch.saturating_add(inv.draft_swa_kv_bytes_per_slot).saturating_mul(slots as u64)
        } else {
            0
        };
        (hybrid, spec)
    };

    let min_chunk = PREFILL_CHUNK_BUCKETS[0];
    let try_fit = |slots: usize, ctx: usize| {
        let (hybrid, spec) = runtime_overhead(slots);
        let overhead = hybrid.saturating_add(spec);
        let kv_budget = pool_budget.checked_sub(overhead)?.checked_sub(min_chunk_scratch)?;
        let active_rows = slots.saturating_mul(verify_rows);
        let base_step = inv.step_weight_read_bytes(active_rows, draft_requested)
            .saturating_add(draft.map_or(0, |r| r.step_read_bytes(active_rows)));

        let f16_kv = inv.kv_residency_bytes(ctx, slots, KvChoice::F16, min_chunk);
        let f16_step = inv.kv_decode_step_bytes(ctx, slots, KvChoice::F16);
        let f16_fits = f16_kv <= kv_budget;
        let f16_under_75 = u128::from(f16_kv.saturating_add(overhead)) * 4 <= u128::from(pool_budget) * 3;
        let f16_bw_light = u128::from(f16_step) * 20 < u128::from(base_step) * 3;
        if f16_fits && f16_under_75 && f16_bw_light {
            return Some((KvChoice::F16, base_step, f16_step));
        }

        if tq4_allowed && inv.kv_residency_bytes(ctx, slots, KvChoice::Tq4, min_chunk) <= kv_budget {
            let tq4_step = inv.kv_decode_step_bytes(ctx, slots, KvChoice::Tq4);
            let codec_overhead = req.tq4_codec_overhead_bytes_per_token.unwrap_or(0)
                .saturating_mul(ctx as u64)
                .saturating_mul(slots as u64);
            if !f16_fits || f16_step.saturating_sub(tq4_step) > codec_overhead {
                return Some((KvChoice::Tq4, base_step, tq4_step));
            }
        }
        f16_fits.then_some((KvChoice::F16, base_step, f16_step))
    };

    // Keep the requested context if any slot count fits. Residency is monotone in context,
    // including when SWA saturates at the ring capacity.
    let chosen = (1..=req.target_slots).rev()
        .find_map(|s| try_fit(s, req.target_ctx).map(|fit| (s, req.target_ctx, fit)))
        .or_else(|| {
            let min_ctx = req.min_ctx.unwrap_or(256).clamp(2, req.target_ctx);
            let mut low = min_ctx;
            let mut high = req.target_ctx;
            let mut best = None;
            while low <= high {
                let ctx = low + (high - low) / 2;
                if let Some(fit) = try_fit(1, ctx) {
                    best = Some((1, ctx, fit));
                    if ctx == high {
                        break;
                    }
                    low = ctx + 1;
                } else {
                    high = ctx - 1;
                }
            }
            best
        });
    let Some((eff_slots, eff_ctx, (kv_choice, base_step, kv_step))) = chosen else {
        return Err(Error::Unsupported(format!(
            "preflight: neither F16 nor eligible TQ4 KV fits in pool budget ({pool_budget} B) even after reducing slots/context"
        )));
    };
    let (hybrid_pool, spec_bytes) = runtime_overhead(eff_slots);
    let (device_bw, splitk_target) = gpu_roofline(facts, inv.arch_caps.min_kv_heads);
    let bw = req.effective_bw_bytes_per_sec.filter(|b| b.is_finite() && *b > 0.0).unwrap_or(device_bw);
    let max_chunk_ms = req.max_chunk_ms.filter(|m| m.is_finite() && *m > 0.0);
    let (global, swa) = inv.kv_planes(kv_choice);

    let prefill_chunk = PREFILL_CHUNK_BUCKETS.into_iter().rev().find(|&bucket| {
        let scratch = req.prefill_scratch_bytes_per_token.saturating_mul(bucket as u64);
        let kv_bytes = inv.kv_residency_bytes(eff_ctx, eff_slots, kv_choice, bucket);
        if scratch.saturating_add(kv_bytes).saturating_add(hybrid_pool).saturating_add(spec_bytes) > pool_budget {
            return false;
        }
        max_chunk_ms.is_none_or(|cap_ms| {
            let weight_bytes = inv.step_weight_read_bytes(bucket, false);
            let pooled_rows = inv.arch_caps.index_kpool.filter(|&k| k > 1).map_or(0, |k| bucket / k);
            let index_bytes = inv.dsa_index_bpt.saturating_mul((bucket + pooled_rows) as u64);
            let kv_bytes = global.saturating_add(swa).saturating_mul(bucket as u64)
                .saturating_add(index_bytes);
            let sparse_penalty: f64 = inv.regions.iter()
                .filter(|r| r.cycles > 0 && r.n_experts > 0 && r.top_k > 0 && r.routed_expert_pool_bytes > 0)
                .map(|r| {
                    let rows_per_expert = (bucket as f64 * r.top_k as f64) / r.n_experts as f64;
                    let penalty = (1.0 - rows_per_expert / 16.0).max(0.0);
                    let routed_read = r.step_read_bytes(bucket)
                        .saturating_sub(r.dense_bytes.saturating_mul(r.cycles as u64));
                    routed_read as f64 * penalty
                })
                .sum();
            ((weight_bytes.saturating_add(kv_bytes) as f64 + sparse_penalty) / bw) * 1000.0 <= cap_ms
        })
    }).unwrap_or(min_chunk);
    let kv_total = inv.kv_residency_bytes(eff_ctx, eff_slots, kv_choice, prefill_chunk);

    let swa_checkpoint = inv.swa_ring_rows(caps::kv_backing_rows(eff_ctx), prefill_chunk)
        .map_or(0, |rows| swa.saturating_mul(rows as u64));
    let rewind = inv.hybrid_state_bytes_per_slot_snapshot.saturating_add(swa_checkpoint)
        .saturating_mul(eff_slots as u64).saturating_mul(4).div_ceil(1 << 20);
    let (spec_max_slots, spec_max_ctx) = if spec_active {
        let slots = (12 / verify_rows).clamp(1, eff_slots).min(32 / verify_rows);
        let (hybrid, verify) = runtime_overhead(slots);
        let ctx = [32_768, 65_536, 98_304, eff_ctx].into_iter().filter(|&ctx| {
            let needed = inv.kv_residency_bytes(ctx, slots, kv_choice, prefill_chunk)
                .saturating_add(hybrid).saturating_add(verify);
            u128::from(needed) * 10 <= u128::from(pool_budget) * 9
        }).max().unwrap_or(0);
        (slots, ctx)
    } else {
        (0, 0)
    };

    Ok(SolvedKnobs {
        slots: eff_slots,
        ctx_size: eff_ctx,
        spec_k: best_k,
        kv_choice,
        prefill_chunk,
        recommended_splitk_target_tgs: splitk_target,
        recommended_rewind_budget_mib: usize::try_from(rewind).unwrap_or(usize::MAX),
        spec_max_slots,
        spec_max_ctx,
        memory_budget_bytes: memory_budget,
        pool_budget_bytes: pool_budget,
        hybrid_state_pool_bytes: hybrid_pool,
        kv_total_bytes: kv_total,
        base_weight_step_bytes: base_step,
        kv_step_bytes: kv_step,
        reduced_to_fit: eff_slots < req.target_slots || eff_ctx < req.target_ctx,
    })
}

fn auto_kv_pool_and_dense_ok(
    inv: &ModelByteInventory, facts: &Facts, ctx: usize, slots: usize, dense_total: u64, extra_resident_bytes: u64,
) -> Result<(u64, bool)> {
    let req = KnobSolveRequest {
        target_slots: slots,
        target_ctx: ctx.max(2),
        min_ctx: Some(2),
        extra_resident_bytes,
        tq4_supported: false,
        ..Default::default()
    };
    let pool = match solve_knobs(inv, facts, &req) {
        Ok(knobs) => knobs.pool_budget_bytes,
        // The smallest dense allocation can exceed this budget while sealed storage still fits.
        Err(_) => knob_pool_budget(facts, inv.resident_weight_bytes.saturating_add(extra_resident_bytes))?.1,
    };
    Ok((pool, auto_kv_prefers_dense(inv, ctx, slots, dense_total, pool)))
}

pub(crate) fn auto_kv_prefers_dense(inv: &ModelByteInventory, ctx: usize, slots: usize, dense_total: u64, pool: u64) -> bool {
    let f16_step = inv.kv_decode_step_bytes(ctx, slots, KvChoice::F16);
    let base_step = inv.step_weight_read_bytes(slots, false);
    u128::from(dense_total) * 4 < u128::from(pool) * 3
        && u128::from(f16_step) * 20 < u128::from(base_step) * 3
}

/// Apply the sealed policy at the requested endpoint using runtime plane estimates,
/// including page rounding, fixed sinks/tail and lossless SWA allocations.
pub(crate) fn solve_auto_kv(
    inv: &ModelByteInventory, facts: &Facts, ctx: usize, slots: usize, per_slot: [u64; 3], extra_resident_bytes: u64,
) -> Result<(Option<reference::kvcache::Quant>, u64)> {
    use reference::kvcache::Quant;
    let totals = per_slot.map(|n| n.saturating_mul(slots as u64));
    if !matches!(inv.arch_caps.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) || inv.is_mla {
        return Ok((None, totals[0]));
    }
    let (pool, dense_ok) = auto_kv_pool_and_dense_ok(inv, facts, ctx, slots, totals[0], extra_resident_bytes)?;
    if dense_ok {
        return Ok((None, totals[0]));
    }
    if totals[1] <= pool {
        return Ok((Some(Quant::TqK4V2), totals[1]));
    }
    if totals[2] <= pool {
        return Ok((Some(Quant::TqK3V2), totals[2]));
    }
    Err(Error::Unsupported(format!(
        "preflight: sealed KV does not fit for ctx={ctx}, slots={slots} (pool budget {pool} B)"
    )))
}

/// Conservative sealed policy for narrow-bottleneck or shared-`K=V` topologies: keeps dense (`None`)
/// when lightweight, otherwise prefers 4-bit [`Quant::SealedTq4`] and skips 2-bit V (`V2b`).
pub(crate) fn solve_auto_kv_conservative(
    inv: &ModelByteInventory, facts: &Facts, ctx: usize, slots: usize, per_slot: [u64; 2], extra_resident_bytes: u64,
) -> Result<(Option<reference::kvcache::Quant>, u64)> {
    use reference::kvcache::Quant;
    let totals = per_slot.map(|n| n.saturating_mul(slots as u64));
    if !matches!(inv.arch_caps.kv_quant_cap, KvQuantCap::SealedTq4 { .. }) || inv.is_mla {
        return Ok((None, totals[0]));
    }
    let (pool, dense_ok) = auto_kv_pool_and_dense_ok(inv, facts, ctx, slots, totals[0], extra_resident_bytes)?;
    if dense_ok {
        return Ok((None, totals[0]));
    }
    if totals[1] <= pool {
        return Ok((Some(Quant::SealedTq4), totals[1]));
    }
    if totals[0] <= pool {
        return Ok((None, totals[0]));
    }
    Err(Error::Unsupported(format!(
        "preflight: sealed KV does not fit for ctx={ctx}, slots={slots} (pool budget {pool} B)"
    )))
}
