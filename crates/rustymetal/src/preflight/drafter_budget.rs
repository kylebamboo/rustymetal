//! Pure header-only inline-MTP VRAM squeeze advisor (`M5 preflight::drafter_budget`).
//!
//! Shared single source of truth between `cuda-check-s1` (`rustymetal check`) and
//! `spec-dfly2-s1-sparse-kv-sidecar`. Zero I/O, zero device probes, zero allocations;
//! all byte arithmetic is checked `u64` safe up to `u64::MAX`.

use crate::preflight::autotune::{ModelByteInventory, RegionWeightBytes};

const MIB: u64 = 1 << 20;

/// Recommended external draft-head target family for `--no-mtp --draft-head <path>`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DrafterTargetKind {
    /// Non-sparse KV architectures (`<dflash2-path>`).
    Dflash2,
    /// Sparse-KV DSA families (`deepseek41` / `glm5` DSA: `<dfly2-path>`).
    Dfly2,
}

impl DrafterTargetKind {
    /// Resolve target guidance family from a format-neutral architecture tag and DSA header facts.
    pub fn from_arch(arch: Option<&str>, has_dsa: bool) -> Self {
        let Some(tag) = arch else {
            return if has_dsa { Self::Dfly2 } else { Self::Dflash2 };
        };
        let sparse_family = matches!(
            tag,
            "deepseek41"
                | "glm5"
                | "glm_5"
                | "glm5next"
                | "glm5-next"
                | "glm4_moe_dsa"
                | "glm_moe_dsa"
                | "glm_loop"
                | "glm_loop_text"
        );
        if sparse_family || (has_dsa && tag.starts_with("glm")) {
            Self::Dfly2
        } else {
            Self::Dflash2
        }
    }

    pub const fn placeholder(self) -> &'static str {
        match self {
            Self::Dflash2 => "<dflash2-path>",
            Self::Dfly2 => "<dfly2-path>",
        }
    }
}

/// Deterministic inline-MTP VRAM squeeze diagnostic payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterSqueezeAdvice {
    /// Resident inline MTP weight bytes.
    pub mtp_weight_bytes: u64,
    /// Deterministic inline MTP auxiliary bytes (`SwaRing` + `AuxTapCapture`, or `0` for pure head).
    pub inline_mtp_aux_bytes: u64,
    /// Total bytes reclaimed by `--no-mtp` (`mtp_weight_bytes + inline_mtp_aux_bytes`, capped at `u64::MAX`).
    pub save_bytes: u64,
    /// Safe usable VRAM budget in bytes.
    pub safe_bytes: u64,
    /// Whole MiB of inline MTP weights (`mtp_weight_bytes / 1_048_576`).
    pub mtp_mib: u64,
    /// Whole MiB of safe VRAM (`safe_bytes / 1_048_576`).
    pub safe_mib: u64,
    /// Whole MiB saved (`save_bytes / 1_048_576`, divided once after summing weight + aux).
    pub save_mib: u64,
}

impl DrafterSqueezeAdvice {
    /// Verbatim `E_DRAFTER_VRAM_SQUEEZE` diagnostic message (`approved-spec.md` §6).
    pub fn format_message(&self, target: DrafterTargetKind) -> String {
        format!(
            "E_DRAFTER_VRAM_SQUEEZE: inline MTP ({} MiB) > safe VRAM ({} MiB); use --no-mtp (-{} MiB) or --no-mtp --draft-head {}",
            self.mtp_mib,
            self.safe_mib,
            self.save_mib,
            target.placeholder(),
        )
    }

    /// Actionable CLI recommendation field for JSON/text diagnostics.
    pub fn format_recommendation(&self, target: DrafterTargetKind) -> String {
        format!(
            "use --no-mtp (-{} MiB) or --no-mtp --draft-head {}",
            self.save_mib,
            target.placeholder(),
        )
    }
}

impl ModelByteInventory {
    /// Resident GPU weight bytes attributable to bundled inline MTP tensors (`0` when absent).
    ///
    /// Reuses [`RegionWeightBytes::resident_bytes`] (dense + full routed pool) and excludes
    /// visit counts, top-k, attached `draft_head_region`, and `host_only_ple_bytes`.
    pub fn mtp_weight_bytes(&self) -> u64 {
        self.mtp_region
            .as_ref()
            .map_or(0, RegionWeightBytes::resident_bytes)
    }
}

/// Evaluate whether bundled inline MTP pushes an otherwise-fitting model past `safe_bytes`.
///
/// Fires iff `inv.has_mtp && mtp_weight > 0 && base + non_weight <= safe < base + mtp_weight + aux + non_weight`,
/// where `base = inv.resident_weight_bytes.saturating_sub(mtp_weight)`.
pub fn check_vram_squeeze(
    inv: &ModelByteInventory,
    non_weight_bytes: u64,
    safe_bytes: u64,
    inline_mtp_aux_bytes: u64,
) -> Option<DrafterSqueezeAdvice> {
    if !inv.has_mtp {
        return None;
    }
    let mtp_weight_bytes = inv.mtp_weight_bytes();
    if mtp_weight_bytes == 0 {
        return None;
    }
    let base_resident = inv.resident_weight_bytes.saturating_sub(mtp_weight_bytes);
    let rem_after_base = safe_bytes.checked_sub(base_resident)?;
    let headroom = rem_after_base.checked_sub(non_weight_bytes)?;
    let overflows_headroom = match headroom.checked_sub(mtp_weight_bytes) {
        None => true,
        Some(after_mtp) => inline_mtp_aux_bytes > after_mtp,
    };
    if !overflows_headroom {
        return None;
    }
    let save_bytes = mtp_weight_bytes.saturating_add(inline_mtp_aux_bytes);
    Some(DrafterSqueezeAdvice {
        mtp_weight_bytes,
        inline_mtp_aux_bytes,
        save_bytes,
        safe_bytes,
        mtp_mib: mtp_weight_bytes / MIB,
        safe_mib: safe_bytes / MIB,
        save_mib: save_bytes / MIB,
    })
}

#[cfg(test)]
#[path = "drafter_budget/tests.rs"]
mod tests;
