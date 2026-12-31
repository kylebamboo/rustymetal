//! Apple Silicon NVMe SSD weight & PLE/Engram offloading options, weight formats, and CLI helpers
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md`).

#![deny(unsafe_code)]

pub mod cli;
pub mod plan;
pub mod report;
pub mod slot_dir;

pub(crate) use plan::INSUFFICIENT_BUDGET_PREFIX;
pub use plan::{
    APPLE_VM_PAGE_BYTES, MAX_ENGRAM_ROW_CACHE_BYTES, ModelMemoryFootprint, OffloadPlan,
    OffloadPlanError, PreflightMemoryLimits, effective_mtp_draft_k, plan_auto_offload,
};
pub use report::OffloadReport;
pub use slot_dir::{
    ExpertKey, MoeSlotDirectory, PendingSlotBatch, SlotBatchResolution, SlotDirSnapshot,
    SlotPoolError,
};

use crate::gguf::GgmlType;
use crate::{Dtype, Error, GgufFormat, Result};
use std::path::{Path, PathBuf};

/// Requested SSD offload mode (`--offload`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum OffloadMode {
    #[default]
    Auto,
    None,
    Engram,
    Moe,
    Layer,
}

impl OffloadMode {
    /// Parse `--offload` mode name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "none" => Some(Self::None),
            "engram" => Some(Self::Engram),
            "moe" => Some(Self::Moe),
            "layer" => Some(Self::Layer),
            _ => None,
        }
    }

    /// Canonical CLI name (`"auto"`, `"none"`, `"engram"`, `"moe"`, `"layer"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Engram => "engram",
            Self::Moe => "moe",
            Self::Layer => "layer",
        }
    }

    /// True when the mode explicitly requests post-load NVMe streaming (`engram`, `moe`, `layer`).
    pub const fn requires_streaming(self) -> bool {
        matches!(self, Self::Engram | Self::Moe | Self::Layer)
    }
}

/// Planned offload execution rung (`Rung 0..3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OffloadRung {
    AllResident,
    StreamEngramOnly,
    HybridMoePool,
    SequentialLayerDoubleBuffer,
}

impl core::fmt::Display for OffloadRung {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::AllResident => "AllResident",
            Self::StreamEngramOnly => "StreamEngramOnly",
            Self::HybridMoePool => "HybridMoePool",
            Self::SequentialLayerDoubleBuffer => "SequentialLayerDoubleBuffer",
        };
        f.write_str(s)
    }
}

/// Non-`Copy` offload and external PLE/Engram shard configuration for
/// [`crate::gguf::Gguf::open_with_offload`] and [`crate::gguf::Gguf::load_model_with_offload`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffloadOptions {
    pub mode: OffloadMode,
    pub mem_budget_mib: Option<u64>,
    /// Force host gather for an untied GGUF token table. False uses automatic placement.
    pub offload_embed: bool,
    pub moe_cache_mib: u64,
    pub ple_shard: Option<PathBuf>,
    pub engram_shard: Option<PathBuf>,
    pub extra_ple_shards: Vec<PathBuf>,
    pub extra_engram_shards: Vec<PathBuf>,
    /// Physical MoE layer IDs explicitly pinned resident (`--pin-moe-layers`).
    pub pin_moe_layers: Vec<u16>,
}

impl OffloadOptions {
    /// True when all offload options equal `OffloadOptions::default()`.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Record an external `--ple` / `--shard` path without clobbering earlier shard overrides.
    pub fn push_ple_shard(&mut self, path: impl Into<PathBuf>) {
        let p = path.into();
        if self.ple_shard.is_none() {
            self.ple_shard = Some(p);
        } else {
            self.extra_ple_shards.push(p);
        }
    }

    /// Record an external `--engram` path without clobbering earlier shard overrides.
    pub fn push_engram_shard(&mut self, path: impl Into<PathBuf>) {
        let p = path.into();
        if self.engram_shard.is_none() {
            self.engram_shard = Some(p);
        } else {
            self.extra_engram_shards.push(p);
        }
    }

    /// All configured `--ple` / `--shard` paths in CLI order.
    pub fn ple_shards(&self) -> Vec<&Path> {
        let mut out = Vec::new();
        if let Some(p) = &self.ple_shard {
            out.push(p.as_path());
        }
        out.extend(self.extra_ple_shards.iter().map(PathBuf::as_path));
        out
    }

    /// All configured `--engram` paths in CLI order.
    pub fn engram_shards(&self) -> Vec<&Path> {
        let mut out = Vec::new();
        if let Some(p) = &self.engram_shard {
            out.push(p.as_path());
        }
        out.extend(self.extra_engram_shards.iter().map(PathBuf::as_path));
        out
    }

    /// Whether any external `--ple` / `--shard` / `--engram` override is present.
    pub fn has_external_shards(&self) -> bool {
        self.ple_shard.is_some()
            || self.engram_shard.is_some()
            || !self.extra_ple_shards.is_empty()
            || !self.extra_engram_shards.is_empty()
    }
}

/// Exact storage format of an offloaded weight or lookup table (reusing the full 26-variant
/// [`GgufFormat`] directly without truncated intermediate enums).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OffloadWeightFormat {
    Dense(Dtype),
    F8E4M3,
    Gguf(GgufFormat),
}

impl PartialOrd for OffloadWeightFormat {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OffloadWeightFormat {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl OffloadWeightFormat {
    /// Deterministic sort key so `ComponentPoolKey` can be stored in `BTreeMap`.
    pub fn sort_key(self) -> (u8, u32) {
        match self {
            Self::Dense(Dtype::F32) => (0, 0),
            Self::Dense(Dtype::F16) => (0, 1),
            Self::Dense(Dtype::BF16) => (0, 2),
            Self::Dense(Dtype::U32) => (0, 3),
            Self::F8E4M3 => (1, 43),
            Self::Gguf(f) => (2, f.ggml_type()),
        }
    }

    /// Class 1: verbatim single-plane (`Dense(F32|F16|BF16)` or `Gguf(Q4_0|Q8_0|Q4K|Q5K|Q6K|Q1_0)`) — direct `pread`.
    pub const fn is_verbatim_single_plane(self) -> bool {
        match self {
            Self::Dense(Dtype::F32 | Dtype::F16 | Dtype::BF16) => true,
            Self::Gguf(f) => f.verbatim(),
            Self::Dense(Dtype::U32) | Self::F8E4M3 => false,
        }
    }

    /// Class 2: repacked interleaved single-plane — `meta == 0`, requires repack.
    pub const fn is_repacked_single_plane(self) -> bool {
        match self {
            Self::Gguf(f) => f.interleaved() && !f.verbatim(),
            Self::Dense(_) | Self::F8E4M3 => false,
        }
    }

    /// Class 3: repacked split-plane `(qs, meta)` (all non-interleaved `GgufFormat` variants).
    pub const fn is_repacked_split_plane(self) -> bool {
        match self {
            Self::Gguf(f) => !f.interleaved(),
            Self::Dense(_) | Self::F8E4M3 => false,
        }
    }

    /// Map a [`GgmlType`] to its [`OffloadWeightFormat`], if supported.
    pub fn from_ggml_type(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::F32 => Some(Self::Dense(Dtype::F32)),
            GgmlType::F16 => Some(Self::Dense(Dtype::F16)),
            GgmlType::BF16 => Some(Self::Dense(Dtype::BF16)),
            GgmlType::F8_E4M3 => Some(Self::F8E4M3),
            _ => GgufFormat::from_ggml_type(ty.id()).map(Self::Gguf),
        }
    }

    /// Corresponding [`GgmlType`].
    pub fn ggml_type(self) -> GgmlType {
        match self {
            Self::Dense(Dtype::F32) => GgmlType::F32,
            Self::Dense(Dtype::F16) => GgmlType::F16,
            Self::Dense(Dtype::BF16) => GgmlType::BF16,
            Self::Dense(Dtype::U32) => GgmlType::I32,
            Self::F8E4M3 => GgmlType::F8_E4M3,
            Self::Gguf(f) => GgmlType::from_id(f.ggml_type()).unwrap_or(GgmlType::Q8_0),
        }
    }

    /// Elements per block (`1` for float/FP8, `32..=256` for block-quantised GGUF).
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Dense(_) | Self::F8E4M3 => 1,
            Self::Gguf(f) => f.block_elems(),
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Dense(dt) => dt.size(),
            Self::F8E4M3 => 1,
            Self::Gguf(f) => f.block_bytes(),
        }
    }

    /// Checked bytes per row of `cols` elements (`None` when `cols == 0`, misaligned, or overflows).
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let bs = self.block_elems();
        if cols == 0 || bs == 0 || !cols.is_multiple_of(bs) {
            return None;
        }
        (cols / bs).checked_mul(self.block_bytes())
    }

    /// Decode one raw row `src` (`cols` elements) into `dst` (`f32`), applying optional `scale`
    /// via `reference::ops::mul` (`0-ULP` identical to `PleTable::gather`).
    pub fn decode_row_f32(self, dst: &mut [f32], src: &[u8], scale: Option<f32>) -> Result<()> {
        let cols = dst.len();
        if self.row_bytes(cols) != Some(src.len()) {
            return Err(Error::Format(format!(
                "offload: row byte length {} does not match {cols} cols of {:?}",
                src.len(),
                self
            )));
        }
        match self {
            Self::Dense(Dtype::F32) => {
                for (o, &c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                    *o = reference::fp::canon(f32::from_le_bytes(c));
                }
            }
            Self::Dense(Dtype::F16) => {
                for (o, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *o = reference::fp::f16_to_f32(u16::from_le_bytes(c));
                }
            }
            Self::Dense(Dtype::BF16) => {
                for (o, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *o = reference::fp::bf16_to_f32(u16::from_le_bytes(c));
                }
            }
            Self::Dense(Dtype::U32) => {
                return Err(Error::Unsupported("PLE/Engram row decode does not accept U32".into()));
            }
            Self::F8E4M3 => {
                for (o, &b) in dst.iter_mut().zip(src) {
                    *o = reference::fp::f8_e4m3_to_f32(b);
                }
            }
            Self::Gguf(GgufFormat::Q8_0) => {
                for (blk, out32) in src.as_chunks::<34>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
                    let d = reference::fp::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..32 {
                        out32[j] = reference::ops::mul(d, (blk[2 + j] as i8) as f32);
                    }
                }
            }
            Self::Gguf(GgufFormat::IQ4NL) => {
                // Direct raw 18-byte IQ4_NL block decode (zero heap allocations): exact 0-ULP
                // identity with `reference::gguf::dequant_f32(GgufFormat::IQ4NL)`.
                for (blk, out32) in src.as_chunks::<18>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
                    let d = reference::fp::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..16 {
                        let q = blk[2 + j];
                        out32[j] = reference::ops::mul(
                            d,
                            reference::gguf::KVALUES_IQ4NL[(q & 0xf) as usize] as f32,
                        );
                        out32[j + 16] = reference::ops::mul(
                            d,
                            reference::gguf::KVALUES_IQ4NL[(q >> 4) as usize] as f32,
                        );
                    }
                }
            }
            Self::Gguf(GgufFormat::NVFP4) => {
                let sc = scale.ok_or_else(|| {
                    Error::Unsupported(
                        "GGUF NVFP4 PLE/Engram row decode requires a finite F32 [1] .scale tensor"
                            .into(),
                    )
                })?;
                let mut planes =
                    reference::gguf::repack(GgufFormat::NVFP4, src, 1, cols).map_err(Error::Format)?;
                reference::gguf::apply_nvfp4_scales(&mut planes.meta, 1, cols, &[sc])
                    .map_err(Error::Format)?;
                for (c, o) in dst.iter_mut().enumerate() {
                    *o = reference::gguf::dequant_f32(GgufFormat::NVFP4, &planes, cols, 0, c);
                }
                return Ok(());
            }
            Self::Gguf(f) => {
                let planes = reference::gguf::repack(f, src, 1, cols).map_err(Error::Format)?;
                for (c, o) in dst.iter_mut().enumerate() {
                    *o = reference::gguf::dequant_f32(f, &planes, cols, 0, c);
                }
            }
        }
        if let Some(sc) = scale {
            for v in dst.iter_mut() {
                *v = reference::ops::mul(*v, sc);
            }
        }
        Ok(())
    }
}
