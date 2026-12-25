//! Header-only model byte inventory, static roofline knob solver, and `tune_profile.json` loader.
//!
//! All inspection in this module is strictly header-only (plain `std::fs::File` reads via
//! `safetensors::parse_header_from_file` and `gguf::parse_header_from_file`): zero `mmap`,
//! zero weight page faults, and zero runtime GPU probes.

use super::{Facts, GIB};
use crate::{Error, Result};
use std::path::Path;

mod gguf_headers;
mod headers;
mod tune_profile;
mod caps;
use caps::model_kv_quant_cap;
pub use caps::{ArchTuneCaps, KvQuantCap};

pub use headers::detect_model_arch;
pub use tune_profile::{
    AppliedServeTuneEntry, LoadedTuneProfileEntry, ServeProfile, TUNE_PROFILE_MAX_BYTES,
    TUNE_PROFILE_SCHEMA_VERSION, TuneProfileBypassReason, TuneProfileEntryOutcome, TuneProfileKey, TuneProfileKeyV2,
    TuneProfileLoadOutcome, TunedServeKnobs, apply_serve_tune_profile,
    apply_serve_tune_profile_entry, current_tune_profile_key, default_tune_profile_path,
    format_ignore_warning, format_skip_notice, resolve_checkpoint_tune_profile, resolve_tune_profile, resolve_tune_profile_entry, wired_ram_bucket_gib,
};

#[cfg(test)]
mod tests;

/// Allowed `BM = 64`-aligned prefill chunk buckets for autotune knob solving.
pub const PREFILL_CHUNK_BUCKETS: [usize; 5] = [64, 128, 256, 512, 1024];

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

/// Default conservative effective memory bandwidth (400 GB/s) when caller does not specify one.
const DEFAULT_EFFECTIVE_BW_BPS: f64 = 400e9;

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
    /// 4-bit TurboQuant (`KvQuant::Tq4`), never chosen on MTP/draft or MLA architectures.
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
    /// True when serving runs with an MTP head or external draft model (forbids TQ4 KV).
    pub uses_mtp_or_draft: bool,
    /// True when TQ4 KV quantisation is supported for the target model & attention mode.
    pub tq4_supported: bool,
    /// Additional fixed resident bytes (buffer pool cap, mmproj, scratch floor, etc.).
    pub extra_resident_bytes: u64,
    /// Per-token prefill scratch bytes used to size the prefill chunk bucket in
    /// `{64, 128, 256, 512, 1024}`.
    pub prefill_scratch_bytes_per_token: u64,
    /// Optional conservative chunk latency ceiling in ms (`None` = scratch-only sizing).
    pub max_chunk_ms: Option<f64>,
    /// Optional effective memory bandwidth in bytes/sec (defaults to 400 GB/s).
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
    let memory_budget = autotune_memory_budget(facts).ok_or_else(|| {
        Error::Unsupported("preflight: unable to determine host memory budget for autotune".into())
    })?;
    let fixed_residency = inv.resident_weight_bytes.saturating_add(req.extra_resident_bytes);
    if fixed_residency >= memory_budget {
        return Err(Error::Unsupported(format!(
            "preflight: fixed residency ({fixed_residency} B) exceeds memory budget ({memory_budget} B)"
        )));
    }
    let pool_budget = memory_budget.saturating_sub(fixed_residency);
    let min_chunk_scratch = req
        .prefill_scratch_bytes_per_token
        .saturating_mul(PREFILL_CHUNK_BUCKETS[0] as u64);
    if min_chunk_scratch > pool_budget {
        return Err(Error::Unsupported(format!(
            "preflight: minimum prefill chunk scratch ({min_chunk_scratch} B) exceeds pool budget ({pool_budget} B)"
        )));
    }
    let mtp_or_draft_active = req.uses_mtp_or_draft || (inv.has_mtp && best_k > 0);
    // Inventories assembled by callers can omit topology and supply legality in the request.
    let tq4_allowed = req.tq4_supported
        && (inv.arch_caps.topology_key.is_empty() || inv.arch_caps.kv_quant_cap.supports_tq4())
        && !mtp_or_draft_active
        && !inv.is_mla
        && inv.tq4_kv_bytes_per_token.is_some();
    let tq4_bpt = inv.tq4_kv_bytes_per_token.unwrap_or(0);

    let try_fit = |eff_slots: usize, eff_ctx: usize| -> Option<(KvChoice, u64, u64, u64, u64)> {
        let hybrid_snapshots = (eff_slots as u64).saturating_mul((best_k as u64).saturating_add(2));
        let hybrid_pool = hybrid_snapshots.saturating_mul(inv.hybrid_state_bytes_per_slot_snapshot);
        let active_rows = eff_slots.saturating_mul(best_k.saturating_add(1));
        let base_weight_step = inv.step_weight_read_bytes(active_rows, mtp_or_draft_active);

        let f16_kv = inv
            .f16_kv_bytes_per_token
            .saturating_mul(eff_ctx as u64)
            .saturating_mul(eff_slots as u64);
        let f16_total = f16_kv.saturating_add(hybrid_pool);
        let f16_fits = f16_total.saturating_add(min_chunk_scratch) <= pool_budget;

        // Prefer F16 iff f16_total <= 0.75 * pool_budget && kv_step_bytes < 0.15 * base_weight_step.
        let f16_under_75 = u128::from(f16_total) * 4 <= u128::from(pool_budget) * 3;
        let f16_bw_light = u128::from(f16_kv) * 20 < u128::from(base_weight_step) * 3;
        if f16_fits && f16_under_75 && f16_bw_light {
            return Some((KvChoice::F16, hybrid_pool, f16_kv, base_weight_step, f16_kv));
        }

        if tq4_allowed {
            let tq4_kv = tq4_bpt
                .saturating_mul(eff_ctx as u64)
                .saturating_mul(eff_slots as u64);
            let tq4_total = tq4_kv.saturating_add(hybrid_pool);
            let tq4_fits = tq4_total.saturating_add(min_chunk_scratch) <= pool_budget;
            if tq4_fits {
                let codec_overhead = req
                    .tq4_codec_overhead_bytes_per_token
                    .unwrap_or(0)
                    .saturating_mul(eff_ctx as u64)
                    .saturating_mul(eff_slots as u64);
                let transfer_savings = f16_kv.saturating_sub(tq4_kv);
                if !f16_fits || transfer_savings > codec_overhead {
                    return Some((KvChoice::Tq4, hybrid_pool, tq4_kv, base_weight_step, tq4_kv));
                }
            }
        }

        if f16_fits {
            return Some((KvChoice::F16, hybrid_pool, f16_kv, base_weight_step, f16_kv));
        }
        None
    };

    // 1. Try target slots down to 1 at target_ctx.
    let mut chosen: Option<(usize, usize, KvChoice, u64, u64, u64, u64)> = None;
    for s in (1..=req.target_slots).rev() {
        if let Some((kv_choice, hybrid_pool, kv_total, base_step, kv_step)) = try_fit(s, req.target_ctx) {
            chosen = Some((s, req.target_ctx, kv_choice, hybrid_pool, kv_total, base_step, kv_step));
            break;
        }
    }

    // 2. If 1 slot at target_ctx still cannot fit, reduce context down to min_ctx (or reject).
    if chosen.is_none() {
        let min_ctx = req.min_ctx.unwrap_or(256).min(req.target_ctx).max(2);
        let hybrid_snapshots = (best_k as u64).saturating_add(2);
        let hybrid_pool = hybrid_snapshots.saturating_mul(inv.hybrid_state_bytes_per_slot_snapshot);
        let avail_for_kv = pool_budget
            .saturating_sub(hybrid_pool)
            .saturating_sub(min_chunk_scratch);
        let min_bpt = if tq4_allowed {
            tq4_bpt.min(inv.f16_kv_bytes_per_token)
        } else {
            inv.f16_kv_bytes_per_token
        };
        let max_ctx_fit = avail_for_kv
            .checked_div(min_bpt)
            .map_or(req.target_ctx, |q| usize::try_from(q).unwrap_or(req.target_ctx))
            .min(req.target_ctx);
        if max_ctx_fit >= min_ctx
            && let Some((kv_choice, hp, kv_total, base_step, kv_step)) = try_fit(1, max_ctx_fit)
        {
            chosen = Some((1, max_ctx_fit, kv_choice, hp, kv_total, base_step, kv_step));
        }
    }

    let Some((eff_slots, eff_ctx, kv_choice, hybrid_pool, kv_total, base_step, kv_step)) = chosen else {
        return Err(Error::Unsupported(format!(
            "preflight: neither F16 nor eligible TQ4 KV fits in pool budget ({pool_budget} B) even after reducing slots/context"
        )));
    };

    let remaining_scratch = pool_budget.saturating_sub(kv_total.saturating_add(hybrid_pool));
    let bw = req
        .effective_bw_bytes_per_sec
        .filter(|b| b.is_finite() && *b > 0.0)
        .unwrap_or(DEFAULT_EFFECTIVE_BW_BPS);
    let max_chunk_ms = req.max_chunk_ms.filter(|m| m.is_finite() && *m > 0.0);
    let kv_bpt_selected = match kv_choice {
        KvChoice::F16 => inv.f16_kv_bytes_per_token,
        KvChoice::Tq4 => tq4_bpt,
    };

    let mut prefill_chunk = PREFILL_CHUNK_BUCKETS[0];
    for &bucket in PREFILL_CHUNK_BUCKETS.iter().rev() {
        let scratch_need = req.prefill_scratch_bytes_per_token.saturating_mul(bucket as u64);
        if scratch_need > remaining_scratch {
            continue;
        }
        if let Some(cap_ms) = max_chunk_ms {
            let chunk_bytes = inv
                .step_weight_read_bytes(bucket, false)
                .saturating_add(kv_bpt_selected.saturating_mul(bucket as u64));
            let est_ms = (chunk_bytes as f64 / bw) * 1000.0;
            if est_ms > cap_ms {
                continue;
            }
        }
        prefill_chunk = bucket;
        break;
    }

    Ok(SolvedKnobs {
        slots: eff_slots,
        ctx_size: eff_ctx,
        spec_k: best_k,
        kv_choice,
        prefill_chunk,
        memory_budget_bytes: memory_budget,
        pool_budget_bytes: pool_budget,
        hybrid_state_pool_bytes: hybrid_pool,
        kv_total_bytes: kv_total,
        base_weight_step_bytes: base_step,
        kv_step_bytes: kv_step,
        reduced_to_fit: eff_slots < req.target_slots || eff_ctx < req.target_ctx,
    })
}
