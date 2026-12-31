//! NVMe SSD MoE hot-expert slot pool and sequential layer double-buffer subsystem (`moe_store`,
//! `docs/FP_CONTRACT_SSD_OFFLOAD.md` §6).
//!
//! Zero `unsafe` code: arenas are `Unpooled` `Storage::from_host_mem(HostMem::zeroed(bytes)?)`
//! owned under a model-level `Mutex` and mutated strictly via `Arc::get_mut` + safe
//! `Storage::write`. Zero new MSL shaders and zero new `Prim`s.

#![deny(unsafe_code)]

pub mod arena;
mod decode_exec;
pub mod dispatch_arch;
pub mod eval_node;
pub mod format_ops;
pub(crate) mod gguf_load;
pub(crate) mod gguf_scan;
pub mod layout;
mod loader;
pub mod lookahead;
mod lookahead_attach;
mod lookahead_meter;
mod lookahead_router;
mod lookahead_runtime;
mod lookahead_score;
mod lookahead_staging;
mod lookahead_worker;
mod partition;
mod prefill_bank;
pub mod prefill_ring;
mod prefill_worker;
pub mod repack;

pub use arena::{
    HostSharedComponentPlanes, MetalComponentPlanes, SharedComponentPlanes,
    carve_and_load_misses_lba, partition_tokens_by_slot_cap,
};
pub(crate) use decode_exec::{PreparedDecodeSpan, handle_for_gguf_tensor, split_gate_up_handles};
pub use eval_node::{MoeOffloadStore, OffloadedExpert};
pub use format_ops::{Nvfp4Scales, cast_dense_expert_bytes, classify_nvfp4_scales};
pub use layout::{
    ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource, ComponentSpec,
    MAX_MOE_BUCKET_SLOTS, METAL_BUFFER_OFFSET_ALIGN, MoeArchKind, MoeTopologyKind,
    PartitionedMoePlan, PhysicalMoeLayerDesc, PoolHardwareCaps, PrefillStagingMode,
    ResolvedExpertSource, VirtualExpertSegment, partition_moe_layers, use_fused_gate_up_arena,
};
pub use lookahead::{
    AccuracyRegime, DEFAULT_BASE_PREFETCH_K, DEFAULT_BOOST_PREFETCH_K, DEFAULT_MAX_HOP_DISTANCE,
    DEFAULT_RECOVERY_PROBE_INTERVAL, DEFAULT_STAGING_POOL_BYTES, LookaheadConfig,
    LookaheadRouterWeights, LookaheadRoutingActivation, LookaheadScheduleStep,
    LookaheadStagingPool, LookaheadStats, LookaheadTarget, MAX_STAGING_POOL_BYTES,
    MIN_STAGING_POOL_BYTES, RouterWeightSource, StagedComponentBytes, StagedExpertPlanes,
    StepAccuracyTracker, TransitionAccuracyMeter, build_logical_schedule,
    fold_gemma4_router_scale, resolve_lookahead_target,
};
pub use lookahead_attach::attach_model_lookahead;
pub use prefill_ring::{
    BankPlaneBinding, DirectoryLifecycle, GlobalPrefillBank, GpuFenceTicket, GpuStreamSync,
    PrefillStagingRing,
};
pub use repack::repack_expert_bytes;

use crate::Error;
use crate::offload::INSUFFICIENT_BUDGET_PREFIX;

/// Typed errors emitted by `moe_store` with verbatim contract messages
/// (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeStoreError {
    DuplicateLayerId { phys_layer: u16 },
    UnknownPinnedLayer { phys_layer: u16, valid: Vec<u16> },
    TopologyComponentMismatch { phys_layer: u16 },
    InvalidComponentSpec { phys_layer: u16, comp_idx: usize },
    InvalidExpertGeometry { phys_layer: u16 },
    ArithmeticOverflow,
    PinnedLayersExceedBudget { pinned_bytes: u64, budget_bytes: u64 },
    InsufficientPoolBudget { required_min_bytes: u64, budget_bytes: u64 },
    PoolCapExceeded { need: usize },
    PoolExhaustedByActiveStep { requested_unique: usize, capacity: usize },
    InvalidComponentBytes,
    DuplicateTargetSlot { slot: usize },
    SlotOutOfBounds { slot: usize, total_slots: usize },
    UnknownLayer { layer: u16 },
    ExpertOutOfBounds { layer: u16, expert: u16, num_experts: usize },
    ComponentCountMismatch,
    ComponentStrideMismatch { expected_qs: usize, expected_meta: usize },
    ArenaBufferTooSmall,
    ArenaInUse { strong_count: usize },
    SlotOffsetUnaligned { name: String, byte_offset: usize },
    UnsupportedStreamFormat { name: String, fmt: String },
    TrainingUnsupported,
    WspUnpinnedLayer { layer: usize },
    WorkerPanicked,
    ShortPread { offset: u64, expected: usize, got: u64, detail: String },
    IoFailure { source_id: usize, offset: u64, msg: String },
    RepackFailure { layer: u16, expert: u16, comp_idx: usize, msg: String },
}

pub(super) fn map_blob_io_err(
    blob: &dyn crate::ple_store::RandomAccessBlob,
    source_id: usize,
    offset: u64,
    expected: usize,
    err: Error,
) -> MoeStoreError {
    let msg = err.to_string();
    let len = blob.byte_len();
    let short = msg.contains("truncated read")
        || len.is_some_and(|l| offset.saturating_add(expected as u64) > l);
    if short {
        let got = len.map_or(0, |l| l.saturating_sub(offset).min(expected as u64));
        MoeStoreError::ShortPread { offset, expected, got, detail: msg }
    } else {
        MoeStoreError::IoFailure { source_id, offset, msg }
    }
}

impl core::fmt::Display for MoeStoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicateLayerId { phys_layer } => {
                write!(f, "offload: duplicate physical MoE layer id {phys_layer}")
            }
            Self::UnknownPinnedLayer { phys_layer, valid } => {
                write!(f, "offload: unknown pinned MoE layer {phys_layer} (valid: {valid:?})")
            }
            Self::TopologyComponentMismatch { phys_layer } => {
                write!(f, "offload: MoE layer {phys_layer} component count does not match topology")
            }
            Self::InvalidComponentSpec { phys_layer, comp_idx } => {
                write!(f, "offload: invalid component spec for MoE layer {phys_layer} component {comp_idx}")
            }
            Self::InvalidExpertGeometry { phys_layer } => {
                write!(f, "offload: invalid expert geometry for MoE layer {phys_layer}")
            }
            Self::ArithmeticOverflow => write!(f, "offload: moe_store byte arithmetic overflow"),
            Self::PinnedLayersExceedBudget { pinned_bytes, budget_bytes } => write!(
                f,
                "{INSUFFICIENT_BUDGET_PREFIX} for HybridMoePool (pinned_bytes={pinned_bytes}, budget_bytes={budget_bytes})"
            ),
            Self::InsufficientPoolBudget { required_min_bytes, budget_bytes } => write!(
                f,
                "{INSUFFICIENT_BUDGET_PREFIX} for HybridMoePool (required_min_bytes={required_min_bytes}, budget_bytes={budget_bytes})"
            ),
            Self::PoolCapExceeded { need } => {
                write!(f, "moe_arena: required active slots ({need}) exceed MAX_EXPERTS (4096)")
            }
            Self::PoolExhaustedByActiveStep { requested_unique, capacity } => write!(
                f,
                "offload: pool exhausted by active step (requested_unique={requested_unique}, capacity={capacity})"
            ),
            Self::InvalidComponentBytes => write!(f, "offload: invalid zero component stride"),
            Self::DuplicateTargetSlot { slot } => {
                write!(f, "offload: duplicate target arena slot {slot}")
            }
            Self::SlotOutOfBounds { slot, total_slots } => {
                write!(f, "offload: arena slot {slot} out of bounds ({total_slots})")
            }
            Self::UnknownLayer { layer } => write!(f, "offload: unknown MoE layer {layer}"),
            Self::ExpertOutOfBounds { layer, expert, num_experts } => {
                write!(f, "offload: layer {layer} expert {expert} >= {num_experts}")
            }
            Self::ComponentCountMismatch => write!(f, "offload: MoE component count mismatch"),
            Self::ComponentStrideMismatch { expected_qs, expected_meta } => write!(
                f,
                "offload: component stride mismatch (expected qs={expected_qs}, meta={expected_meta})"
            ),
            Self::ArenaBufferTooSmall => write!(f, "offload: slot arena buffer too small"),
            Self::ArenaInUse { strong_count } => {
                let n = strong_count.saturating_sub(1);
                write!(
                    f,
                    "offload: slot arena referenced by live Array or in-flight GPU batch (strong_count={strong_count}); moe_arena: attempted CPU write while {n} GPU command buffers hold this arena"
                )
            }
            Self::SlotOffsetUnaligned { name, byte_offset } => {
                write!(f, "offload: {name:?} slot offset {byte_offset} is not 4-byte aligned")
            }
            Self::UnsupportedStreamFormat { name, fmt } => write!(
                f,
                "offload: cannot stream {name:?}: {fmt} is not readable verbatim or by single-expert repack"
            ),
            Self::TrainingUnsupported => write!(
                f,
                "offload: training/backward unsupported on Rung 2/3 MoE offload; use --offload none|engram"
            ),
            Self::WspUnpinnedLayer { layer } => write!(
                f,
                "offload: WSP unsupported on unpinned offloaded layer {layer}; pin via --pin-moe-layers {layer} or use --offload none|engram"
            ),
            Self::WorkerPanicked => write!(f, "offload: moe prefill worker panicked"),
            Self::ShortPread { offset, expected, got, detail } => write!(
                f,
                "moe_store: short pread at offset {offset}: expected {expected} B, got {got} B ({detail})"
            ),
            Self::IoFailure { source_id, offset, msg } => {
                write!(f, "offload: MoE shard[{source_id}] read failed at offset {offset}: {msg}")
            }
            Self::RepackFailure { layer, expert, comp_idx, msg } => write!(
                f,
                "offload: repack failed for layer {layer} expert {expert} comp {comp_idx}: {msg}"
            ),
        }
    }
}

impl From<MoeStoreError> for Error {
    fn from(e: MoeStoreError) -> Self {
        match e {
            MoeStoreError::IoFailure { .. } | MoeStoreError::ShortPread { .. } => {
                Error::Io(e.to_string())
            }
            MoeStoreError::ArenaInUse { .. } | MoeStoreError::WorkerPanicked => {
                Error::Internal(e.to_string())
            }
            MoeStoreError::TrainingUnsupported
            | MoeStoreError::WspUnpinnedLayer { .. }
            | MoeStoreError::PoolCapExceeded { .. }
            | MoeStoreError::PinnedLayersExceedBudget { .. }
            | MoeStoreError::InsufficientPoolBudget { .. }
            | MoeStoreError::UnsupportedStreamFormat { .. } => Error::Unsupported(e.to_string()),
            _ => Error::InvalidArgument(e.to_string()),
        }
    }
}
