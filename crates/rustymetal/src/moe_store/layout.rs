//! Per-component [`ComponentPoolKey`] descriptors, 3-way [`OffloadWeightFormat`] validation, and
//! fused `gate_up` vs planar 3-arena classification (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.1).

#![deny(unsafe_code)]

pub use super::format_ops::{
    ComponentRole, MoeArchKind, MoeTopologyKind, Nvfp4Scales, use_fused_gate_up_arena,
};
use super::MoeStoreError;
pub use super::partition::{
    ComponentPoolAllocation, PartitionedMoePlan, PoolHardwareCaps, PrefillStagingMode,
    partition_moe_layers,
};
use crate::offload::OffloadWeightFormat;
use crate::ple_store::RandomAccessBlob;
use crate::Dtype;
use std::sync::Arc;

pub const METAL_BUFFER_OFFSET_ALIGN: usize = 256;
pub const MAX_MOE_BUCKET_SLOTS: usize = 65_535;

/// Per-component pool key preventing 64 GB dynamic-quant fragmentation (`UD-IQ1_M`, `Q4_K_M`, WSP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentPoolKey {
    pub format: OffloadWeightFormat,
    pub rows: usize,
    pub cols: usize,
}

/// Dense Metal `(qs, meta)` plane strides and on-disk raw stride for one MoE projection component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ComponentSpec {
    pub format: OffloadWeightFormat,
    pub rows: usize,
    pub cols: usize,
    pub raw_expert_bytes: usize,
    pub arena_qs_expert_bytes: usize,
    pub arena_meta_expert_bytes: usize,
}

impl ComponentSpec {
    /// Derive exact raw and dense `(qs, meta)` plane strides across all 26 `GgufFormat` variants
    /// and dense float dtypes.
    pub fn from_format(
        name: &str,
        format: OffloadWeightFormat,
        rows: usize,
        cols: usize,
    ) -> Result<Self, MoeStoreError> {
        if rows == 0 || cols == 0 {
            return Err(MoeStoreError::InvalidComponentBytes);
        }
        match format {
            OffloadWeightFormat::Dense(dt @ (Dtype::F32 | Dtype::F16 | Dtype::BF16)) => {
                let b = rows.checked_mul(cols).and_then(|n| n.checked_mul(dt.size()))
                    .ok_or(MoeStoreError::ArithmeticOverflow)?;
                Ok(Self {
                    format, rows, cols, raw_expert_bytes: b, arena_qs_expert_bytes: b, arena_meta_expert_bytes: 0,
                })
            }
            OffloadWeightFormat::Gguf(fmt) => {
                let raw = fmt.raw_len(rows, cols).map_err(|_| MoeStoreError::InvalidComponentBytes)?;
                let qs = rows.checked_mul(fmt.qs_per_row(cols))
                    .and_then(|e| e.checked_mul(fmt.qs_dtype().size()))
                    .ok_or(MoeStoreError::ArithmeticOverflow)?;
                let meta = rows.checked_mul(fmt.meta_per_row(cols))
                    .and_then(|e| e.checked_mul(fmt.meta_dtype().size()))
                    .ok_or(MoeStoreError::ArithmeticOverflow)?;
                Ok(Self {
                    format, rows, cols, raw_expert_bytes: raw, arena_qs_expert_bytes: qs, arena_meta_expert_bytes: meta,
                })
            }
            other => Err(MoeStoreError::UnsupportedStreamFormat { name: name.to_owned(), fmt: format!("{other:?}") }),
        }
    }

    /// Derive spec for a dense float component whose on-disk dtype (`raw_dt`) is cast on load to
    /// the resident arena dtype (`target_dt`).
    pub fn from_dense_cast(
        name: &str, raw_dt: Dtype, target_dt: Dtype, rows: usize, cols: usize,
    ) -> Result<Self, MoeStoreError> {
        if rows == 0 || cols == 0 { return Err(MoeStoreError::InvalidComponentBytes); }
        if !matches!(raw_dt, Dtype::F32 | Dtype::F16 | Dtype::BF16) || !matches!(target_dt, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return Err(MoeStoreError::UnsupportedStreamFormat { name: name.to_owned(), fmt: format!("{raw_dt:?}->{target_dt:?}") });
        }
        let elems = rows.checked_mul(cols).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let raw = elems.checked_mul(raw_dt.size()).ok_or(MoeStoreError::ArithmeticOverflow)?;
        let qs = elems.checked_mul(target_dt.size()).ok_or(MoeStoreError::ArithmeticOverflow)?;
        Ok(Self { format: OffloadWeightFormat::Dense(target_dt), rows, cols, raw_expert_bytes: raw, arena_qs_expert_bytes: qs, arena_meta_expert_bytes: 0 })
    }

    pub const fn pool_key(&self) -> ComponentPoolKey {
        ComponentPoolKey { format: self.format, rows: self.rows, cols: self.cols }
    }

    /// 3-way validation: verbatim (`qs == raw && meta == 0`, or dense float cast), repacked-interleaved
    /// (`qs > 0 && meta == 0`), or repacked-split (`qs > 0 && meta > 0`).
    pub fn validate(&self) -> bool {
        if self.rows == 0 || self.cols == 0 || self.raw_expert_bytes == 0 {
            return false;
        }
        if let OffloadWeightFormat::Dense(dt @ (Dtype::F32 | Dtype::F16 | Dtype::BF16)) = self.format {
            let Some(elems) = self.rows.checked_mul(self.cols) else { return false };
            let raw_ok = elems.checked_mul(2) == Some(self.raw_expert_bytes)
                || elems.checked_mul(4) == Some(self.raw_expert_bytes);
            return raw_ok
                && elems.checked_mul(dt.size()) == Some(self.arena_qs_expert_bytes)
                && self.arena_meta_expert_bytes == 0;
        }
        if self.format.is_verbatim_single_plane() {
            self.arena_qs_expert_bytes == self.raw_expert_bytes && self.arena_meta_expert_bytes == 0
        } else if self.format.is_repacked_single_plane() {
            self.arena_qs_expert_bytes > 0 && self.arena_meta_expert_bytes == 0
        } else if self.format.is_repacked_split_plane() {
            self.arena_qs_expert_bytes > 0 && self.arena_meta_expert_bytes > 0
        } else {
            false
        }
    }

    pub fn arena_total_expert_bytes(&self) -> Option<usize> {
        self.arena_qs_expert_bytes.checked_add(self.arena_meta_expert_bytes)
    }

    pub const fn plane_count(&self) -> usize { if self.arena_meta_expert_bytes > 0 { 2 } else { 1 } }
    pub fn max_plane_bytes_per_expert(&self) -> usize { self.arena_qs_expert_bytes.max(self.arena_meta_expert_bytes) }

    pub fn max_elems_per_expert(&self) -> Option<usize> {
        match self.format {
            OffloadWeightFormat::Dense(_) => self.rows.checked_mul(self.cols),
            OffloadWeightFormat::Gguf(fmt) => {
                Some(self.rows.checked_mul(fmt.qs_per_row(self.cols))?.max(self.rows.checked_mul(fmt.meta_per_row(self.cols))?))
            }
            OffloadWeightFormat::F8E4M3 => None,
        }
    }
}

#[derive(Clone)]
pub struct ComponentSource {
    pub role: ComponentRole,
    pub source_id: usize,
    pub tensor_data_offset: u64,
    pub expert_file_stride_bytes: usize,
    pub expert_inner_offset_bytes: usize,
    pub spec: ComponentSpec,
    pub nvfp4_scales: Option<Nvfp4Scales>,
    /// On-disk float dtype when a dense expert must be cast on load (`None` = identical to `spec.format`).
    pub raw_dense_dtype: Option<Dtype>,
    pub blob: Arc<dyn RandomAccessBlob>,
}

impl ComponentSource {
    pub fn expert_file_offset(&self, expert: u16) -> Option<u64> {
        let base = u64::from(expert).checked_mul(self.expert_file_stride_bytes as u64)?;
        self.tensor_data_offset.checked_add(base)?.checked_add(self.expert_inner_offset_bytes as u64)
    }

    pub fn needs_dense_cast(&self) -> bool {
        self.raw_dense_dtype.is_some_and(|rd| OffloadWeightFormat::Dense(rd) != self.spec.format)
    }
}

#[derive(Clone)]
pub struct PhysicalMoeLayerDesc {
    pub phys_layer: u16,
    pub visit_count_per_forward: u8,
    pub topology: MoeTopologyKind,
    pub num_experts: usize,
    pub top_k: usize,
    pub components: Vec<ComponentSource>,
}

impl PhysicalMoeLayerDesc {
    pub fn total_arena_expert_bytes(&self) -> Option<usize> {
        self.components.iter().try_fold(0_usize, |acc, c| acc.checked_add(c.spec.arena_total_expert_bytes()?))
    }

    pub fn layer_arena_bytes(&self) -> Option<u64> {
        (self.num_experts as u64).checked_mul(u64::try_from(self.total_arena_expert_bytes()?).ok()?)
    }

    pub fn aligned_bank_bytes(&self) -> Option<u64> {
        let mut off = 0_usize;
        for c in &self.components {
            off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
            off = off.checked_add(self.num_experts.checked_mul(c.spec.arena_qs_expert_bytes)?)?;
            if c.spec.arena_meta_expert_bytes > 0 {
                off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
                off = off.checked_add(self.num_experts.checked_mul(c.spec.arena_meta_expert_bytes)?)?;
            }
        }
        u64::try_from(off).ok()
    }
}
