#[cfg(test)]
use super::ServeProfile;
use super::TuneConfig;
use rustymetal::preflight::autotune::PREFILL_CHUNK_BUCKETS;

/// Closed candidate sets for Tier T1 dispatch thresholds (strictly inside `eval/t1_thresholds.rs`
/// tested bounds; `slc_strip_budget_mib` stays locked at `0`).
pub const T1_GEMM_MIN_M_CANDIDATES: [u32; 4] = [5, 8, 12, 16];
pub const T1_GEMM_MM64_MIN_M_CANDIDATES: [u32; 4] = [24, 32, 48, 64];
pub const T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES: [usize; 4] = [24, 32, 48, 64];
pub const FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES: [usize; 3] = [128, 256, 512];

/// Closed candidate sets for opt-in `serve` knobs.
pub const SPEC_K_CANDIDATES: [usize; 5] = [0, 1, 2, 3, 4];
pub const KV_QUANT_CANDIDATES: [&str; 2] = ["none", "tq4"];
pub const SLOTS_CANDIDATES: [usize; 3] = [1, 2, 4];
pub const PREFILL_CHUNK_CANDIDATES: [usize; 5] = PREFILL_CHUNK_BUCKETS;
#[cfg(test)]
pub const PROFILE_CANDIDATES: [&str; 6] = ServeProfile::ALL_NAMES;
pub const PRUNED_DRAFT_HEAD_CANDIDATES: [&str; 4] = ["off", "256", "512", "auto"];

/// Capabilities/bounds constraining which serve knobs are legal for a specific model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModelKnobBounds {
    pub has_mtp: bool,
    pub has_rmvf_table: bool,
    pub tq4_supported: bool,
    pub mtp_eval_wired: bool,
    pub is_gguf: bool,
    pub max_slots: usize,
}

impl Default for ModelKnobBounds {
    fn default() -> Self {
        Self {
            has_mtp: false,
            has_rmvf_table: false,
            tq4_supported: false,
            mtp_eval_wired: false,
            is_gguf: false,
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
    let mut out = Vec::new();
    // On GGUF models, rows M > 7 always take fused T1 GEMM (`T1_GGUF_QMV_MAX_M = 7`), so
    // `t1_gemm_min_m` values >= 8 are dispatch-equivalent; omit 12 and 16 to avoid noise promotion.
    let gemm_min_m_cands: &[u32] = if bounds.is_gguf {
        &[5, 8]
    } else {
        &T1_GEMM_MIN_M_CANDIDATES
    };
    for &v in gemm_min_m_cands {
        if v != current.t1.t1_gemm_min_m {
            let mut next = current.clone();
            next.t1.t1_gemm_min_m = v;
            out.push(LeverCandidate {
                lever: "t1_gemm_min_m",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &T1_GEMM_MM64_MIN_M_CANDIDATES {
        if v != current.t1.t1_gemm_mm64_min_m {
            let mut next = current.clone();
            next.t1.t1_gemm_mm64_min_m = v;
            out.push(LeverCandidate {
                lever: "t1_gemm_mm64_min_m",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &T1_GGUF_ACT_MM64_MIN_ROWS_CANDIDATES {
        if bounds.is_gguf && v != current.t1.t1_gguf_act_mm64_min_rows {
            let mut next = current.clone();
            next.t1.t1_gguf_act_mm64_min_rows = v;
            out.push(LeverCandidate {
                lever: "t1_gguf_act_mm64_min_rows",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &FLASH_DECODE_SPLITK_TARGET_TGS_CANDIDATES {
        if v != current.t1.flash_decode_splitk_target_tgs {
            let mut next = current.clone();
            next.t1.flash_decode_splitk_target_tgs = v;
            out.push(LeverCandidate {
                lever: "flash_decode_splitk_target_tgs",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    if bounds.has_mtp && bounds.mtp_eval_wired {
        for &v in &SPEC_K_CANDIDATES {
            if v != current.serve.spec_k && !(v > 0 && current.serve.kv_quant == "tq4") {
                let mut next = current.clone();
                next.serve.spec_k = v;
                out.push(LeverCandidate {
                    lever: "spec_k",
                    value_label: v.to_string(),
                    config: next,
                });
            }
        }
    }
    for &v in &KV_QUANT_CANDIDATES {
        let tq4_forbidden =
            v == "tq4" && (!bounds.tq4_supported || bounds.has_mtp || current.serve.spec_k > 0);
        if v != current.serve.kv_quant && !tq4_forbidden {
            let mut next = current.clone();
            next.serve.kv_quant = v.into();
            out.push(LeverCandidate {
                lever: "kv_quant",
                value_label: v.into(),
                config: next,
            });
        }
    }
    for &v in &SLOTS_CANDIDATES {
        if v != current.serve.slots && v <= bounds.max_slots.max(1) {
            let mut next = current.clone();
            next.serve.slots = v;
            out.push(LeverCandidate {
                lever: "slots",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    for &v in &PREFILL_CHUNK_CANDIDATES {
        if v != current.serve.prefill_chunk {
            let mut next = current.clone();
            next.serve.prefill_chunk = v;
            out.push(LeverCandidate {
                lever: "prefill_chunk",
                value_label: v.to_string(),
                config: next,
            });
        }
    }
    if bounds.has_mtp && bounds.mtp_eval_wired && bounds.has_rmvf_table && current.serve.spec_k > 0
    {
        for &v in &PRUNED_DRAFT_HEAD_CANDIDATES {
            if v != current.serve.pruned_draft_head {
                let mut next = current.clone();
                next.serve.pruned_draft_head = v.into();
                out.push(LeverCandidate {
                    lever: "pruned_draft_head",
                    value_label: v.into(),
                    config: next,
                });
            }
        }
    }
    out
}
