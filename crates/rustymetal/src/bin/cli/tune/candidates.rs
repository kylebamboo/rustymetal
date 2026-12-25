use super::ServeProfile;
use super::TuneConfig;
use super::profile_io::ServeKnobs;
use rustymetal::preflight::autotune::PREFILL_CHUNK_BUCKETS;

/// Closed candidate sets for Tier T1 dispatch thresholds (strictly inside `eval/t1_thresholds.rs`
/// tested bounds; `slc_strip_budget_mib` stays locked at `0`).
pub const T1_GEMM_MIN_M_CANDIDATES: [u32; 4] = [5, 8, 12, 16];
pub const T1_GEMM_MM64_MIN_M_CANDIDATES: [u32; 4] = [24, 32, 48, 64];
pub const T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES: [usize; 4] = [24, 32, 48, 64];
pub const T1_MOE_MM_MIN_ROWS_CANDIDATES: [usize; 4] = [4, 8, 16, 32];
pub const FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES: [usize; 3] = [128, 256, 512];

/// Closed candidate sets for opt-in `serve` knobs.
pub const SPEC_K_CANDIDATES: [usize; 5] = [0, 1, 2, 3, 4];
pub const KV_QUANT_CANDIDATES: [&str; 2] = ["none", "tq4"];
pub const SLOTS_CANDIDATES: [usize; 3] = [1, 2, 4];
pub const PREFILL_CHUNK_CANDIDATES: [usize; 6] = PREFILL_CHUNK_BUCKETS;
#[cfg(test)]
pub const PROFILE_CANDIDATES: [&str; 6] = ServeProfile::ALL_NAMES;
pub const PRUNED_DRAFT_HEAD_CANDIDATES: [&str; 4] = ["off", "256", "512", "auto"];

pub(super) const LEVER_ORDER: [&str; 11] = [
    "slots",
    "spec_k",
    "pruned_draft_head",
    "attn",
    "kv_quant",
    "prefill_chunk",
    "flash_decode_splitk_target_tgs",
    "t1_gemm_min_m",
    "t1_gemm_mm64_min_m",
    "t1_gguf_act_mm64_min_rows",
    "t1_moe_mm_min_rows",
];

pub(super) fn decode_primary(profile: ServeProfile) -> bool {
    !matches!(profile, ServeProfile::Interactive | ServeProfile::Desktop)
}

/// Capabilities/bounds constraining which serve knobs are legal for a specific model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModelKnobBounds {
    pub has_mtp: bool,
    pub max_spec_k: usize,
    pub has_rmvf_table: bool,
    pub tq4_supported: bool,
    pub mtp_eval_wired: bool,
    pub is_gguf: bool,
    pub is_moe: bool,
    pub supports_batched_decode: bool,
    pub supports_flash: bool,
    pub has_flash_splitk: bool,
    pub metric_profile: ServeProfile,
    pub max_slots: usize,
}

impl Default for ModelKnobBounds {
    fn default() -> Self {
        Self {
            has_mtp: false,
            max_spec_k: SPEC_K_CANDIDATES[SPEC_K_CANDIDATES.len() - 1],
            has_rmvf_table: false,
            tq4_supported: false,
            mtp_eval_wired: false,
            is_gguf: false,
            is_moe: false,
            supports_batched_decode: false,
            supports_flash: false,
            has_flash_splitk: false,
            metric_profile: ServeProfile::Auto,
            max_slots: 4,
        }
    }
}

/// One single-lever candidate step in the closed search space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeverCandidate {
    pub lever: &'static str,
    pub value_label: String,
    pub config: TuneConfig,
}

/// Generate all legal one-lever-at-a-time candidate moves from `current` inside the closed set.
pub fn closed_lever_candidates(
    current: &TuneConfig,
    bounds: ModelKnobBounds,
) -> Vec<LeverCandidate> {
    LEVER_ORDER
        .into_iter()
        .flat_map(|lever| candidates_for(lever, current, bounds))
        .collect()
}

pub(super) fn candidates_for(
    lever: &'static str,
    current: &TuneConfig,
    bounds: ModelKnobBounds,
) -> Vec<LeverCandidate> {
    let mut out = Vec::new();
    let serve = &current.serve;
    // Candidate edits start from the current winner, including any earlier shape changes.
    macro_rules! moves {
        ($values:expr, $part:ident, $field:ident) => {
            for value in $values {
                if value != current.$part.$field {
                    let mut config = current.clone();
                    config.$part.$field = value.into();
                    out.push(LeverCandidate {
                        lever,
                        value_label: value.to_string(),
                        config,
                    });
                }
            }
        };
    }
    match lever {
        "slots" if bounds.supports_batched_decode => {
            moves!(
                SLOTS_CANDIDATES
                    .into_iter()
                    .filter(|&v| v <= bounds.max_slots),
                serve,
                slots
            );
        }
        "spec_k" if bounds.has_mtp && bounds.mtp_eval_wired => {
            moves!(
                SPEC_K_CANDIDATES
                    .into_iter()
                    .filter(|&v| v <= bounds.max_spec_k && (v == 0 || serve.kv_quant != "tq4")),
                serve,
                spec_k
            );
        }
        "pruned_draft_head"
            if bounds.has_mtp
                && bounds.mtp_eval_wired
                && bounds.has_rmvf_table
                && serve.spec_k > 0 =>
        {
            moves!(PRUNED_DRAFT_HEAD_CANDIDATES, serve, pruned_draft_head);
        }
        "attn" if bounds.supports_flash => {
            moves!(["exact", "flash"], serve, attn);
        }
        "kv_quant" => {
            moves!(
                KV_QUANT_CANDIDATES
                    .into_iter()
                    .filter(|&v| v != "tq4" || (bounds.tq4_supported && serve.spec_k == 0)),
                serve,
                kv_quant
            );
        }
        "prefill_chunk" => {
            moves!(PREFILL_CHUNK_CANDIDATES, serve, prefill_chunk);
        }
        "flash_decode_splitk_target_tgs" if bounds.has_flash_splitk => {
            moves!(
                FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES,
                t1,
                flash_decode_splitk_target_tgs
            );
        }
        "t1_gemm_min_m"
            if !decode_primary(bounds.metric_profile) || effective_decode_m(serve, bounds) >= 5 =>
        {
            // GGUF thresholds >= 8 are equivalent: rows > 7 always take fused T1 GEMM.
            let values = if bounds.is_gguf {
                &[5, 8][..]
            } else {
                &T1_GEMM_MIN_M_CANDIDATES
            };
            moves!(values.iter().copied(), t1, t1_gemm_min_m);
        }
        "t1_gemm_mm64_min_m" => {
            moves!(T1_GEMM_MM64_MIN_M_CANDIDATES, t1, t1_gemm_mm64_min_m);
        }
        "t1_gguf_act_mm64_min_rows" if bounds.is_gguf => {
            moves!(
                T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES,
                t1,
                t1_gguf_act_mm64_min_rows
            );
        }
        "t1_moe_mm_min_rows" if bounds.is_moe => {
            moves!(T1_MOE_MM_MIN_ROWS_CANDIDATES, t1, t1_moe_mm_min_rows);
        }
        _ => {}
    }
    out
}

fn effective_decode_m(serve: &ServeKnobs, bounds: ModelKnobBounds) -> usize {
    let batch = if bounds.supports_batched_decode {
        serve.slots.max(1)
    } else {
        1
    };
    batch.saturating_mul(serve.spec_k.min(bounds.max_spec_k).saturating_add(1))
}
