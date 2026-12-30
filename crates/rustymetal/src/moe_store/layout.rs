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

    /// True when `self` and `other` share identical resident arena geometry (`pool_key`,
    /// `arena_qs_expert_bytes`, `arena_meta_expert_bytes`), even if on-disk `raw_expert_bytes`
    /// differs due to `from_dense_cast`.
    pub fn arena_compatible(&self, other: &Self) -> bool {
        self.pool_key() == other.pool_key()
            && self.arena_qs_expert_bytes == other.arena_qs_expert_bytes
            && self.arena_meta_expert_bytes == other.arena_meta_expert_bytes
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

/// One appended read-only MoE extent segment (`expert_start..expert_start + expert_count`)
/// backed by its own `PreadFile` + `F_NOCACHE` blob.
#[derive(Clone)]
pub struct VirtualExpertSegment {
    pub expert_start: usize,
    pub expert_count: usize,
    pub source_id: usize,
    pub tensor_data_offset: u64,
    pub expert_file_stride_bytes: usize,
    pub expert_inner_offset_bytes: usize,
    pub spec: ComponentSpec,
    pub raw_dense_dtype: Option<Dtype>,
    pub blob: Arc<dyn RandomAccessBlob>,
}

impl VirtualExpertSegment {
    pub fn expert_file_offset(&self, local_expert: usize) -> Option<u64> {
        if local_expert >= self.expert_count {
            return None;
        }
        let base = (local_expert as u64).checked_mul(self.expert_file_stride_bytes as u64)?;
        self.tensor_data_offset
            .checked_add(base)?
            .checked_add(self.expert_inner_offset_bytes as u64)
    }

    pub fn needs_dense_cast(&self) -> bool {
        self.raw_dense_dtype.is_some_and(|rd| OffloadWeightFormat::Dense(rd) != self.spec.format)
    }
}

/// Resolved `(blob, source_id, file_offset, local_expert, spec, raw_dense_dtype)` for one virtual
/// expert ID (`O(1)` Core / `O(log M)` appended extent segments).
#[derive(Clone, Copy)]
pub struct ResolvedExpertSource<'a> {
    pub source_id: usize,
    pub tensor_data_offset: u64,
    pub expert_file_stride_bytes: usize,
    pub expert_inner_offset_bytes: usize,
    pub local_expert: usize,
    pub file_offset: u64,
    pub spec: ComponentSpec,
    pub nvfp4_scales: Option<&'a Nvfp4Scales>,
    pub raw_dense_dtype: Option<Dtype>,
    pub blob: &'a Arc<dyn RandomAccessBlob>,
}

impl ResolvedExpertSource<'_> {
    pub fn needs_dense_cast(&self) -> bool {
        self.raw_dense_dtype.is_some_and(|rd| OffloadWeightFormat::Dense(rd) != self.spec.format)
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
    /// Sorted contiguous virtual expert segments appended by mounted `.extent.gguf` sidecars.
    pub extent_segments: Vec<VirtualExpertSegment>,
}

impl ComponentSource {
    /// Number of Core experts preceding the first extent segment (`None` if no extent segments).
    pub fn core_expert_limit(&self) -> Option<usize> {
        self.extent_segments.first().map(|s| s.expert_start)
    }

    /// Resolve virtual expert `expert` in `O(1)` for Core and `O(log M)` for appended extents.
    pub fn resolve_expert(&self, expert: u16) -> Option<ResolvedExpertSource<'_>> {
        let e = usize::from(expert);
        let core_end = self.extent_segments.first().map_or(usize::MAX, |s| s.expert_start);
        if e < core_end {
            let base = u64::from(expert).checked_mul(self.expert_file_stride_bytes as u64)?;
            let file_offset = self
                .tensor_data_offset
                .checked_add(base)?
                .checked_add(self.expert_inner_offset_bytes as u64)?;
            return Some(ResolvedExpertSource {
                source_id: self.source_id,
                tensor_data_offset: self.tensor_data_offset,
                expert_file_stride_bytes: self.expert_file_stride_bytes,
                expert_inner_offset_bytes: self.expert_inner_offset_bytes,
                local_expert: e,
                file_offset,
                spec: self.spec,
                nvfp4_scales: self.nvfp4_scales.as_ref(),
                raw_dense_dtype: self.raw_dense_dtype,
                blob: &self.blob,
            });
        }
        let idx = self
            .extent_segments
            .binary_search_by(|seg| {
                if e < seg.expert_start {
                    std::cmp::Ordering::Greater
                } else if e >= seg.expert_start.saturating_add(seg.expert_count) {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .ok()?;
        let seg = &self.extent_segments[idx];
        let local_expert = e - seg.expert_start;
        let file_offset = seg.expert_file_offset(local_expert)?;
        Some(ResolvedExpertSource {
            source_id: seg.source_id,
            tensor_data_offset: seg.tensor_data_offset,
            expert_file_stride_bytes: seg.expert_file_stride_bytes,
            expert_inner_offset_bytes: seg.expert_inner_offset_bytes,
            local_expert,
            file_offset,
            spec: seg.spec,
            nvfp4_scales: None,
            raw_dense_dtype: seg.raw_dense_dtype,
            blob: &seg.blob,
        })
    }

    pub fn expert_file_offset(&self, expert: u16) -> Option<u64> {
        self.resolve_expert(expert).map(|r| r.file_offset)
    }

    pub fn validate_append_extent_segment(
        &self,
        seg: &VirtualExpertSegment,
        expected_start_override: Option<usize>,
    ) -> Result<(), MoeStoreError> {
        if seg.expert_count == 0 || !seg.spec.validate() {
            return Err(MoeStoreError::InvalidComponentBytes);
        }
        if !seg.spec.arena_compatible(&self.spec) {
            return Err(MoeStoreError::ComponentStrideMismatch {
                expected_qs: self.spec.arena_qs_expert_bytes,
                expected_meta: self.spec.arena_meta_expert_bytes,
            });
        }
        let end = seg
            .expert_start
            .checked_add(seg.expert_count)
            .ok_or(MoeStoreError::ArithmeticOverflow)?;
        if end > crate::moe::MAX_EXPERTS || end > usize::from(u16::MAX) {
            return Err(MoeStoreError::ArithmeticOverflow);
        }
        if let Some(expected_start) = expected_start_override {
            if seg.expert_start != expected_start {
                return Err(MoeStoreError::InvalidComponentBytes);
            }
        } else if let Some(last) = self.extent_segments.last() {
            let expected_start = last
                .expert_start
                .checked_add(last.expert_count)
                .ok_or(MoeStoreError::ArithmeticOverflow)?;
            if seg.expert_start != expected_start {
                return Err(MoeStoreError::InvalidComponentBytes);
            }
        }
        Ok(())
    }

    pub fn append_extent_segment(&mut self, seg: VirtualExpertSegment) -> Result<(), MoeStoreError> {
        self.validate_append_extent_segment(&seg, None)?;
        self.extent_segments.push(seg);
        Ok(())
    }

    pub fn needs_dense_cast(&self) -> bool {
        self.raw_dense_dtype.is_some_and(|rd| OffloadWeightFormat::Dense(rd) != self.spec.format)
    }
}

/// Metadata-only physical MoE layer descriptor (zero `mmap` / zero `PreadFile` handles),
/// shared between pre-load admission planning and `Gguf` offload store construction.
#[derive(Debug, Clone)]
pub(crate) struct MoeLayerMetaDesc {
    pub phys_layer: u16,
    pub visit_count_per_forward: u8,
    pub topology: MoeTopologyKind,
    pub num_experts: usize,
    pub top_k: usize,
    pub components: Vec<ComponentSpec>,
}

impl MoeLayerMetaDesc {
    pub fn total_arena_expert_bytes(&self) -> Option<usize> {
        self.components.iter().try_fold(0_usize, |acc, c| acc.checked_add(c.arena_total_expert_bytes()?))
    }

    pub fn layer_arena_bytes(&self) -> Option<u64> {
        (self.num_experts as u64).checked_mul(u64::try_from(self.total_arena_expert_bytes()?).ok()?)
    }

    pub fn aligned_bank_bytes(&self) -> Option<u64> {
        self.aligned_bank_bytes_for(self.num_experts)
    }

    pub fn aligned_bank_bytes_for(&self, num_experts: usize) -> Option<u64> {
        let mut off = 0_usize;
        for c in &self.components {
            off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
            off = off.checked_add(num_experts.checked_mul(c.arena_qs_expert_bytes)?)?;
            if c.arena_meta_expert_bytes > 0 {
                off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
                off = off.checked_add(num_experts.checked_mul(c.arena_meta_expert_bytes)?)?;
            }
        }
        u64::try_from(off).ok()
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
    pub(crate) fn meta_desc(&self) -> MoeLayerMetaDesc {
        MoeLayerMetaDesc {
            phys_layer: self.phys_layer,
            visit_count_per_forward: self.visit_count_per_forward,
            topology: self.topology,
            num_experts: self.num_experts,
            top_k: self.top_k,
            components: self.components.iter().map(|c| c.spec).collect(),
        }
    }

    pub fn total_arena_expert_bytes(&self) -> Option<usize> {
        self.components.iter().try_fold(0_usize, |acc, c| acc.checked_add(c.spec.arena_total_expert_bytes()?))
    }

    pub fn layer_arena_bytes(&self) -> Option<u64> {
        (self.num_experts as u64).checked_mul(u64::try_from(self.total_arena_expert_bytes()?).ok()?)
    }

    pub fn aligned_bank_bytes(&self) -> Option<u64> {
        self.aligned_bank_bytes_for(self.num_experts)
    }

    pub fn aligned_bank_bytes_for(&self, num_experts: usize) -> Option<u64> {
        let mut off = 0_usize;
        for c in &self.components {
            off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
            off = off.checked_add(num_experts.checked_mul(c.spec.arena_qs_expert_bytes)?)?;
            if c.spec.arena_meta_expert_bytes > 0 {
                off = off.checked_next_multiple_of(METAL_BUFFER_OFFSET_ALIGN)?;
                off = off.checked_add(num_experts.checked_mul(c.spec.arena_meta_expert_bytes)?)?;
            }
        }
        u64::try_from(off).ok()
    }
}
