//! Automatic NVMe SSD offload tier planner (`Rung 0..3`) and auto-MTP gating
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6).

#![deny(unsafe_code)]

use super::OffloadRung;
use crate::kvcache::KvEstimate;
use crate::preflight::OffloadMemory;
use crate::{Error, Result};

/// Apple Silicon VM page granularity used for conservative planner slot-stride accounting.
pub const APPLE_VM_PAGE_BYTES: u64 = 16_384;
/// Maximum bounded host hot-row cache for streamed PLE / Engram lookup tables (128 MiB).
pub const MAX_ENGRAM_ROW_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub(crate) const INSUFFICIENT_BUDGET_PREFIX: &str = "offload: insufficient memory budget";

/// Hardware and CLI memory limits sourced from [`crate::preflight::offload_memory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreflightMemoryLimits {
    pub metal_working_set_budget_bytes: u64,
    pub system_free_ram_bytes: u64,
    pub safety_margin_bytes: u64,
}

impl PreflightMemoryLimits {
    /// Build planner limits directly from live `preflight.rs` probes (never a hardcoded
    /// `0.75 * hw.memsize`), honoring an explicit `--mem-budget-mib` override when provided.
    pub fn from_preflight(
        mem: &OffloadMemory,
        override_budget_mib: Option<u64>,
        safety_margin_bytes: u64,
    ) -> Result<Self> {
        let metal_working_set_budget_bytes = match override_budget_mib {
            Some(mib) => mib
                .checked_mul(1 << 20)
                .ok_or_else(|| Error::InvalidArgument(format!("--mem-budget-mib {mib} overflows bytes")))?,
            None => mem.usable_budget_bytes.ok_or_else(|| {
                Error::Unsupported(
                    "offload: --offload auto needs system memory limits (probe failed); pass --mem-budget-mib"
                        .into(),
                )
            })?,
        };
        Ok(Self {
            metal_working_set_budget_bytes,
            system_free_ram_bytes: mem.free_ram_bytes.unwrap_or(u64::MAX),
            safety_margin_bytes,
        })
    }
}

/// Planned placement rung and sizing parameters from [`plan_auto_offload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadPlan {
    AllResident,
    HostEmbedTable,
    StreamEngramOnly {
        engram_row_cache_bytes: u64,
    },
    HybridMoePool {
        engram_row_cache_bytes: u64,
        resident_moe_layers: usize,
        pool_slots: usize,
        slot_stride_bytes: u64,
        enable_f_nocache: bool,
    },
    SequentialLayerDoubleBuffer {
        staging_buffer_bytes: u64,
    },
}

impl OffloadPlan {
    /// Coarse rung identifier (`Rung 0..3`).
    pub const fn rung(&self) -> OffloadRung {
        match self {
            Self::AllResident | Self::HostEmbedTable => OffloadRung::AllResident,
            Self::StreamEngramOnly { .. } => OffloadRung::StreamEngramOnly,
            Self::HybridMoePool { .. } => OffloadRung::HybridMoePool,
            Self::SequentialLayerDoubleBuffer { .. } => OffloadRung::SequentialLayerDoubleBuffer,
        }
    }

    /// Number of MoE layers offloaded under this plan.
    pub const fn offloaded_moe_layers(&self, total_moe_layers: usize) -> usize {
        match self {
            Self::AllResident | Self::HostEmbedTable | Self::StreamEngramOnly { .. } => 0,
            Self::HybridMoePool { resident_moe_layers, .. } => {
                total_moe_layers.saturating_sub(*resident_moe_layers)
            }
            Self::SequentialLayerDoubleBuffer { .. } => total_moe_layers,
        }
    }
}

/// Model memory footprint inputs to [`plan_auto_offload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMemoryFootprint {
    pub fixed_backbone_bytes: u64,
    pub untied_embed_bytes: u64,
    pub kv_and_scratch_bytes: u64,
    pub engram_table_bytes: u64,
    pub moe_layers: usize,
    pub experts_per_layer: usize,
    pub top_k_per_token: usize,
    pub bytes_per_expert: u64,
    pub max_layer_bytes: u64,
}

impl ModelMemoryFootprint {
    /// Populate `kv_and_scratch_bytes` directly from [`crate::kvcache::KvEstimate`] (hybrid KV,
    /// Mamba-2, GDN, KDA, ShortConv, MLA, sliding-window, QSA-indexer, and scratch).
    pub fn with_kv_estimate(mut self, est: &KvEstimate) -> Self {
        self.kv_and_scratch_bytes = est.peak_bytes as u64;
        self
    }

    /// Add additional non-KV scratch bytes (e.g. NemoChonk `T = 4` `KvSpecSteps` GDP snapshots)
    /// to `kv_and_scratch_bytes` with saturating arithmetic.
    pub fn with_extra_scratch(mut self, extra_bytes: u64) -> Self {
        self.kv_and_scratch_bytes = self.kv_and_scratch_bytes.saturating_add(extra_bytes);
        self
    }
}

/// Typed planner failures with verbatim contract messages (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffloadPlanError {
    InvalidExpertGeometry {
        moe_layers: usize,
        bytes_per_expert: u64,
        top_k_per_token: usize,
    },
    SlotStrideOverflow {
        bytes_per_expert: u64,
    },
    InvalidLayerGeometry {
        max_layer_bytes: u64,
    },
    BudgetTooSmallForDoubleBuffer {
        required: u64,
        budget: u64,
    },
}

impl core::fmt::Display for OffloadPlanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::InvalidExpertGeometry {
                moe_layers,
                bytes_per_expert,
                top_k_per_token,
            } => write!(
                f,
                "offload: invalid expert geometry (moe_layers={moe_layers}, bytes_per_expert={bytes_per_expert}, top_k_per_token={top_k_per_token})"
            ),
            Self::SlotStrideOverflow { bytes_per_expert } => {
                write!(f, "offload: slot stride overflow (bytes_per_expert={bytes_per_expert})")
            }
            Self::InvalidLayerGeometry { max_layer_bytes } => {
                write!(f, "offload: invalid layer geometry (max_layer_bytes={max_layer_bytes})")
            }
            Self::BudgetTooSmallForDoubleBuffer { required, budget } => write!(
                f,
                "{INSUFFICIENT_BUDGET_PREFIX} for SequentialLayerDoubleBuffer (required={required}, budget={budget})"
            ),
        }
    }
}

impl From<OffloadPlanError> for Error {
    fn from(e: OffloadPlanError) -> Self {
        match e {
            OffloadPlanError::BudgetTooSmallForDoubleBuffer { .. } => Error::Unsupported(e.to_string()),
            _ => Error::InvalidArgument(e.to_string()),
        }
    }
}

/// Choose the highest fitting offload rung (`AllResident` -> `StreamEngramOnly` ->
/// `HybridMoePool` -> `SequentialLayerDoubleBuffer`) with checked arithmetic and upfront geometry
/// validation before Rung 0.
pub fn plan_auto_offload(
    m: &ModelMemoryFootprint,
    limits: &PreflightMemoryLimits,
) -> core::result::Result<OffloadPlan, OffloadPlanError> {
    if m.max_layer_bytes == 0 {
        return Err(OffloadPlanError::InvalidLayerGeometry { max_layer_bytes: 0 });
    }
    let invalid_exp = || OffloadPlanError::InvalidExpertGeometry {
        moe_layers: m.moe_layers,
        bytes_per_expert: m.bytes_per_expert,
        top_k_per_token: m.top_k_per_token,
    };
    let (slot_stride, per_layer_moe, total_moe) = if m.moe_layers > 0 {
        if m.experts_per_layer == 0
            || m.bytes_per_expert == 0
            || m.top_k_per_token == 0
            || m.top_k_per_token > m.experts_per_layer
        {
            return Err(invalid_exp());
        }
        let stride = m
            .bytes_per_expert
            .checked_next_multiple_of(APPLE_VM_PAGE_BYTES)
            .ok_or(OffloadPlanError::SlotStrideOverflow {
                bytes_per_expert: m.bytes_per_expert,
            })?;
        let layer_bytes = (m.experts_per_layer as u64)
            .checked_mul(m.bytes_per_expert)
            .ok_or_else(invalid_exp)?;
        let all_moe = (m.moe_layers as u64)
            .checked_mul(layer_bytes)
            .ok_or_else(invalid_exp)?;
        (stride, layer_bytes, all_moe)
    } else if m.experts_per_layer > 0 || m.top_k_per_token > 0 || m.bytes_per_expert > 0 {
        return Err(invalid_exp());
    } else {
        (0, 0, 0)
    };

    let usable = limits
        .metal_working_set_budget_bytes
        .saturating_sub(limits.safety_margin_bytes);
    let fixed = m
        .fixed_backbone_bytes
        .checked_add(m.kv_and_scratch_bytes)
        .ok_or(OffloadPlanError::InvalidLayerGeometry {
            max_layer_bytes: m.max_layer_bytes,
        })?;
    let total_all = fixed
        .checked_add(total_moe)
        .and_then(|v| v.checked_add(m.engram_table_bytes))
        .ok_or(OffloadPlanError::InvalidLayerGeometry {
            max_layer_bytes: m.max_layer_bytes,
        })?;

    if total_all <= usable {
        return Ok(OffloadPlan::AllResident);
    }

    let engram_cache = m.engram_table_bytes.min(MAX_ENGRAM_ROW_CACHE_BYTES);
    let stream_engram = |fixed: u64| {
        let available = usable.saturating_sub(fixed.saturating_add(total_moe));
        let cache = engram_cache.min(available);
        (m.engram_table_bytes > 0 && (cache >= APPLE_VM_PAGE_BYTES || cache == m.engram_table_bytes))
            .then_some(OffloadPlan::StreamEngramOnly { engram_row_cache_bytes: cache })
    };
    if let Some(plan) = stream_engram(fixed) {
        return Ok(plan);
    }
    if should_auto_offload_embed(total_all, 0, m.untied_embed_bytes, usable)
        && total_all.saturating_sub(m.untied_embed_bytes) <= usable
    {
        return Ok(OffloadPlan::HostEmbedTable);
    }
    // Hybrid and sequential plans keep the full backbone. The GGUF caller can
    // place the embedding first and supplies a reduced backbone in that case.
    let fixed_plus_engram = fixed
        .checked_add(engram_cache)
        .ok_or(OffloadPlanError::InvalidLayerGeometry {
            max_layer_bytes: m.max_layer_bytes,
        })?;

    if m.moe_layers > 0 {
        let total_experts = m
            .moe_layers
            .checked_mul(m.experts_per_layer)
            .ok_or_else(invalid_exp)?;
        let min_slots = m
            .top_k_per_token
            .saturating_mul(8)
            .max(32)
            .min(total_experts);
        let min_pool_bytes = (min_slots as u64)
            .checked_mul(slot_stride)
            .ok_or(OffloadPlanError::SlotStrideOverflow {
                bytes_per_expert: m.bytes_per_expert,
            })?;
        let base_needed = fixed_plus_engram
            .checked_add(min_pool_bytes)
            .ok_or(OffloadPlanError::InvalidLayerGeometry {
                max_layer_bytes: m.max_layer_bytes,
            })?;

        if base_needed <= usable {
            let mut spare = usable - fixed_plus_engram;
            let target_pool_floor = per_layer_moe.saturating_mul(2).max(min_pool_bytes);
            let mut resident_moe_layers = 0_usize;
            while resident_moe_layers < m.moe_layers
                && spare >= per_layer_moe.saturating_add(target_pool_floor)
            {
                spare -= per_layer_moe;
                resident_moe_layers += 1;
            }

            let offloaded_layers = m.moe_layers - resident_moe_layers;
            let max_useful_slots = offloaded_layers.saturating_mul(m.experts_per_layer);
            let pool_slots = usize::try_from(spare / slot_stride)
                .unwrap_or(max_useful_slots)
                .max(min_slots)
                .min(max_useful_slots);

            let offloaded_moe_bytes = (offloaded_layers as u64).saturating_mul(per_layer_moe);
            let enable_f_nocache =
                (offloaded_moe_bytes as u128) * 5 > (limits.system_free_ram_bytes as u128) * 6;

            return Ok(OffloadPlan::HybridMoePool {
                engram_row_cache_bytes: engram_cache,
                resident_moe_layers,
                pool_slots,
                slot_stride_bytes: slot_stride,
                enable_f_nocache,
            });
        }
    }

    if m.max_layer_bytes == 0 {
        return Err(OffloadPlanError::InvalidLayerGeometry { max_layer_bytes: 0 });
    }
    let double_buf = m
        .max_layer_bytes
        .checked_mul(2)
        .ok_or(OffloadPlanError::InvalidLayerGeometry {
            max_layer_bytes: m.max_layer_bytes,
        })?;
    let min_stream = m
        .kv_and_scratch_bytes
        .checked_add(double_buf)
        .ok_or(OffloadPlanError::InvalidLayerGeometry {
            max_layer_bytes: m.max_layer_bytes,
        })?;
    if min_stream > usable {
        return Err(OffloadPlanError::BudgetTooSmallForDoubleBuffer {
            required: min_stream,
            budget: usable,
        });
    }
    Ok(OffloadPlan::SequentialLayerDoubleBuffer {
        staging_buffer_bytes: double_buf,
    })
}

/// Auto-MTP draft width gating: default `draft_num_predict = 0` on Rung 2/3 whenever
/// `offloaded_moe_layers > 0`, while keeping MTP enabled on Rung 0/1 and always honoring an
/// explicit CLI `--mtp` / `--no-mtp` override.
pub const fn effective_mtp_draft_k(
    explicit_cli: Option<usize>,
    model_default_k: usize,
    rung: OffloadRung,
    offloaded_moe_layers: usize,
) -> usize {
    if let Some(k) = explicit_cli {
        return k;
    }
    if matches!(
        rung,
        OffloadRung::HybridMoePool | OffloadRung::SequentialLayerDoubleBuffer
    ) && offloaded_moe_layers > 0
    {
        return 0;
    }
    model_default_k
}

/// Prefer host placement once the fully resident working set exceeds the Metal cap.
pub(crate) fn should_auto_offload_embed(resident: u64, reserve: u64, untied_embed: u64, cap: u64) -> bool {
    untied_embed != 0 && resident.saturating_add(reserve) > cap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_embed_auto_budget_boundary() {
        let m = ModelMemoryFootprint {
            fixed_backbone_bytes: 32 << 20,
            untied_embed_bytes: 8 << 20,
            kv_and_scratch_bytes: 4 << 20,
            engram_table_bytes: 0,
            moe_layers: 0,
            experts_per_layer: 0,
            top_k_per_token: 0,
            bytes_per_expert: 0,
            max_layer_bytes: 4 << 20,
        };
        let limit = |metal| PreflightMemoryLimits {
            metal_working_set_budget_bytes: metal,
            system_free_ram_bytes: 512 << 20,
            safety_margin_bytes: 0,
        };
        assert_eq!(plan_auto_offload(&m, &limit(36 << 20)), Ok(OffloadPlan::AllResident));
        assert_eq!(plan_auto_offload(&m, &limit((36 << 20) + 1)), Ok(OffloadPlan::AllResident));
        assert_eq!(plan_auto_offload(&m, &limit((36 << 20) - 1)), Ok(OffloadPlan::HostEmbedTable));
        assert_eq!(plan_auto_offload(&m, &limit(28 << 20)), Ok(OffloadPlan::HostEmbedTable));
        assert_ne!(plan_auto_offload(&m, &limit((28 << 20) - 1)), Ok(OffloadPlan::HostEmbedTable));
        assert!(!should_auto_offload_embed(32 << 20, 4 << 20, 0, 28 << 20));
    }
}
