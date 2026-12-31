//! Checked multi-shard physical layout (`ShardMap`, `TableLayout`), single-shard `8 KiB`
//! coalesced scatter planning (`build_coalesced_reads`), and multi-page wide-row fragmentation.

#![deny(unsafe_code)]

use super::cache_2q::RowKey;
use super::shard_resolver::PleTensorDescriptor;
use super::PleStoreError;
use crate::offload::OffloadWeightFormat;
use crate::Error;
use kernels::metal::sys::scatter::{
    AlignedDiskRead, BOUNCE_SLOT_STRIDE, DIRECT_ALIGN, ScatterSpanRequest,
    build_coalesced_4k_reads, outward_align_direct_window,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Deterministic deduplicated table of distinct shard files ordered by exact path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardMap {
    paths: Vec<PathBuf>,
    lens: Vec<u64>,
    path_to_idx: BTreeMap<PathBuf, u16>,
}

impl ShardMap {
    pub fn from_descriptors(descs: &BTreeMap<u16, PleTensorDescriptor>) -> Result<Self, PleStoreError> {
        let mut unique: BTreeMap<PathBuf, u64> = BTreeMap::new();
        for desc in descs.values() {
            let need_end = (desc.rows as u64)
                .checked_mul(desc.row_bytes as u64)
                .and_then(|tb| desc.data_offset.checked_add(tb))
                .ok_or(PleStoreError::DimensionOverflow {
                    table_id: desc.table_id,
                    row: desc.rows as u64,
                    col_cursor: 0,
                    seg_cols: desc.row_bytes,
                    total_out_cols: desc.cols,
                })?;
            unique
                .entry(desc.shard_path.clone())
                .and_modify(|e| *e = (*e).max(need_end))
                .or_insert(need_end);
        }
        let mut paths = Vec::with_capacity(unique.len());
        let mut lens = Vec::with_capacity(unique.len());
        let mut path_to_idx = BTreeMap::new();
        for (idx, (path, min_len)) in unique.into_iter().enumerate() {
            let file_idx = u16::try_from(idx).map_err(|_| {
                PleStoreError::Backend(Error::Format("offload: too many PLE shard files (> u16::MAX)".into()))
            })?;
            path_to_idx.insert(path.clone(), file_idx);
            paths.push(path);
            lens.push(min_len);
        }
        Ok(Self { paths, lens, path_to_idx })
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn lens(&self) -> &[u64] {
        &self.lens
    }

    pub fn path_of(&self, file_idx: u16) -> Option<&Path> {
        self.paths.get(file_idx as usize).map(PathBuf::as_path)
    }

    pub fn index_of(&self, path: &Path) -> Option<u16> {
        self.path_to_idx.get(path).copied()
    }

    /// Update verified shard lengths from an opened [`kernels::metal::sys::scatter::ScatterReadBackend`].
    pub fn apply_verified_lens(&mut self, lens: &[u64]) -> Result<(), PleStoreError> {
        if lens.len() != self.paths.len() {
            return Err(PleStoreError::Backend(Error::Format(format!(
                "offload: scatter backend shard count {} != expected {}",
                lens.len(),
                self.paths.len()
            ))));
        }
        self.lens.copy_from_slice(lens);
        Ok(())
    }
}

/// Validated table extent bound to a stable `file_idx` in [`ShardMap`].
#[derive(Clone, Debug, PartialEq)]
pub struct TableExtent {
    pub table_id: u16,
    pub file_idx: u16,
    pub data_offset: u64,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub format: OffloadWeightFormat,
    pub scale: Option<f32>,
}

/// Resolved physical byte location for one row.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PhysicalRowSpan {
    pub key: RowKey,
    pub file_idx: u16,
    pub byte_offset: u64,
    pub row_bytes: usize,
}

/// Copy fragment placing bytes from one [`AlignedDiskRead`] into a row's raw byte buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RowReadFragment {
    pub read_idx: usize,
    pub row_slot: usize,
    pub src_offset: usize,
    pub dst_offset: usize,
    pub len: usize,
}

/// Complete validated scatter plan covering both `<= 8 KiB` coalesced rows and `> 8 KiB` wide rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedScatterBatch {
    pub reads: Vec<AlignedDiskRead>,
    pub expected_valid: Vec<usize>,
    pub rows: Vec<PhysicalRowSpan>,
    /// Fragments grouped by `read_idx` (same length as `reads`).
    pub read_fragments: Vec<Vec<RowReadFragment>>,
}

/// Multi-shard checked geometry and scatter read planner.
#[derive(Clone, Debug)]
pub struct TableLayout {
    shards: ShardMap,
    tables: BTreeMap<u16, TableExtent>,
}

impl TableLayout {
    pub fn from_descriptors(
        descs: &BTreeMap<u16, PleTensorDescriptor>,
        verified_lens: Option<&[u64]>,
    ) -> Result<Self, PleStoreError> {
        let mut shards = ShardMap::from_descriptors(descs)?;
        if let Some(lens) = verified_lens {
            shards.apply_verified_lens(lens)?;
        }
        let mut tables = BTreeMap::new();
        for (&tid, desc) in descs {
            let file_idx = shards.index_of(&desc.shard_path).ok_or(PleStoreError::UnknownTable {
                table_id: tid,
            })?;
            tables.insert(
                tid,
                TableExtent {
                    table_id: tid,
                    file_idx,
                    data_offset: desc.data_offset,
                    rows: desc.rows,
                    cols: desc.cols,
                    row_bytes: desc.row_bytes,
                    format: desc.format,
                    scale: desc.scale,
                },
            );
        }
        Ok(Self { shards, tables })
    }

    pub fn shards(&self) -> &ShardMap {
        &self.shards
    }

    pub fn table(&self, table_id: u16) -> Option<&TableExtent> {
        self.tables.get(&table_id)
    }

    /// Checked physical byte address resolution for `key`.
    pub fn resolve_physical(&self, key: RowKey) -> Result<PhysicalRowSpan, PleStoreError> {
        let t = self
            .tables
            .get(&key.table_id)
            .ok_or(PleStoreError::UnknownTable { table_id: key.table_id })?;
        if key.row_idx >= t.rows as u64 {
            return Err(PleStoreError::RowOutOfRange { row: key.row_idx, rows: t.rows });
        }
        let byte_offset = key
            .row_idx
            .checked_mul(t.row_bytes as u64)
            .and_then(|o| t.data_offset.checked_add(o))
            .ok_or(PleStoreError::DimensionOverflow {
                table_id: key.table_id,
                row: key.row_idx,
                col_cursor: 0,
                seg_cols: t.row_bytes,
                total_out_cols: t.cols,
            })?;
        let end = byte_offset
            .checked_add(t.row_bytes as u64)
            .ok_or(PleStoreError::DimensionOverflow {
                table_id: key.table_id,
                row: key.row_idx,
                col_cursor: 0,
                seg_cols: t.row_bytes,
                total_out_cols: t.cols,
            })?;
        let Some(&shard_len) = self.shards.lens().get(t.file_idx as usize) else {
            return Err(PleStoreError::UnknownTable { table_id: key.table_id });
        };
        if end > shard_len {
            let path = self
                .shards
                .path_of(t.file_idx)
                .map_or_else(|| "<unknown>".to_string(), |p| p.display().to_string());
            return Err(PleStoreError::Backend(Error::Io(format!(
                "offload: external shard {path}: truncated read at offset {byte_offset} (expected {} bytes)",
                t.row_bytes
            ))));
        }
        Ok(PhysicalRowSpan { key, file_idx: t.file_idx, byte_offset, row_bytes: t.row_bytes })
    }

    /// Exact upper bound on physical `AlignedDiskRead` fragments needed for one row before coalescing.
    pub fn estimate_read_count(&self, key: RowKey) -> Result<usize, PleStoreError> {
        let span = self.resolve_physical(key)?;
        if span.row_bytes == 0 {
            return Ok(0);
        }
        let shard_len = self.shards.lens()[span.file_idx as usize];
        let win = outward_align_direct_window(
            span.byte_offset,
            span.row_bytes,
            shard_len,
            DIRECT_ALIGN,
        )
        .map_err(PleStoreError::Backend)?;
        if win.direct_read_len <= BOUNCE_SLOT_STRIDE {
            Ok(1)
        } else {
            Ok(win.direct_read_len.div_ceil(BOUNCE_SLOT_STRIDE))
        }
    }

    /// Build a validated scatter read batch for `keys`, coalescing normal `<= 8 KiB` aligned spans
    /// within each shard via upstream `build_coalesced_4k_reads` and splitting wider spans across
    /// bounded `<= 8 KiB` page-aligned fragments.
    pub fn build_coalesced_reads(&self, keys: &[RowKey]) -> Result<PlannedScatterBatch, PleStoreError> {
        let mut rows = Vec::with_capacity(keys.len());
        let mut normal_row_slots: Vec<usize> = Vec::new();
        let mut normal_reqs: Vec<ScatterSpanRequest> = Vec::new();
        let mut wide_row_slots: Vec<usize> = Vec::new();

        for (row_slot, &key) in keys.iter().enumerate() {
            let span = self.resolve_physical(key)?;
            let shard_len = self.shards.lens()[span.file_idx as usize];
            let win = outward_align_direct_window(
                span.byte_offset,
                span.row_bytes,
                shard_len,
                DIRECT_ALIGN,
            )
            .map_err(PleStoreError::Backend)?;
            if span.row_bytes == 0 {
                rows.push(span);
                continue;
            }
            if win.direct_read_len <= BOUNCE_SLOT_STRIDE {
                let byte_len = u32::try_from(span.row_bytes).map_err(|_| {
                    PleStoreError::DimensionOverflow {
                        table_id: key.table_id,
                        row: key.row_idx,
                        col_cursor: 0,
                        seg_cols: span.row_bytes,
                        total_out_cols: 0,
                    }
                })?;
                normal_row_slots.push(row_slot);
                normal_reqs.push(ScatterSpanRequest {
                    file_idx: span.file_idx,
                    byte_offset: span.byte_offset,
                    byte_len,
                });
            } else {
                wide_row_slots.push(row_slot);
            }
            rows.push(span);
        }

        let mut reads: Vec<AlignedDiskRead> = Vec::new();
        let mut expected_valid: Vec<usize> = Vec::new();
        let mut read_fragments: Vec<Vec<RowReadFragment>> = Vec::new();

        if !normal_reqs.is_empty() {
            let plan = build_coalesced_4k_reads(&normal_reqs, self.shards.lens())
                .map_err(|e| PleStoreError::Backend(Error::Io(e.to_string())))?;
            reads.reserve(plan.reads.len());
            expected_valid.reserve(plan.reads.len());
            read_fragments.resize_with(plan.reads.len(), Vec::new);
            for r in &plan.reads {
                let shard_len = self.shards.lens()[r.file_idx as usize];
                let valid = (shard_len - r.aligned_offset).min(u64::from(r.aligned_len)) as usize;
                reads.push(*r);
                expected_valid.push(valid);
            }
            for mapping in plan.mappings {
                let Some(read_idx) = mapping.read_idx else {
                    continue;
                };
                let row_slot = normal_row_slots[mapping.request_idx];
                let valid = expected_valid[read_idx];
                if mapping
                    .slice_offset
                    .checked_add(mapping.slice_len)
                    .is_none_or(|end| end > valid)
                {
                    let span = rows[row_slot];
                    return Err(PleStoreError::DimensionOverflow {
                        table_id: span.key.table_id,
                        row: span.key.row_idx,
                        col_cursor: mapping.slice_offset,
                        seg_cols: mapping.slice_len,
                        total_out_cols: valid,
                    });
                }
                read_fragments[read_idx].push(RowReadFragment {
                    read_idx,
                    row_slot,
                    src_offset: mapping.slice_offset,
                    dst_offset: 0,
                    len: mapping.slice_len,
                });
            }
        }

        // Wide / multi-page rows (`row_bytes > 8192` or aligned footprint `> 8192`):
        // split at page boundaries into bounded `<= BOUNCE_SLOT_STRIDE` aligned reads.
        let align_u64 = DIRECT_ALIGN as u64;
        let stride_u64 = BOUNCE_SLOT_STRIDE as u64;
        for row_slot in wide_row_slots {
            let span = rows[row_slot];
            let shard_len = self.shards.lens()[span.file_idx as usize];
            let row_end = span.byte_offset + span.row_bytes as u64;
            let mut cur_aligned = span.byte_offset & !(align_u64 - 1);
            let mut dst_off = 0usize;
            while cur_aligned < row_end {
                let remaining_end = row_end
                    .div_ceil(align_u64)
                    .checked_mul(align_u64)
                    .ok_or(PleStoreError::DimensionOverflow {
                        table_id: span.key.table_id,
                        row: span.key.row_idx,
                        col_cursor: dst_off,
                        seg_cols: span.row_bytes,
                        total_out_cols: 0,
                    })?;
                let chunk_aligned_len = (remaining_end - cur_aligned).min(stride_u64);
                let chunk_end = cur_aligned + chunk_aligned_len;
                let copy_start = span.byte_offset.max(cur_aligned);
                let copy_end = row_end.min(chunk_end);
                let src_offset = (copy_start - cur_aligned) as usize;
                let copy_len = (copy_end - copy_start) as usize;
                let valid = (shard_len - cur_aligned).min(chunk_aligned_len) as usize;
                if src_offset
                    .checked_add(copy_len)
                    .is_none_or(|e| e > valid)
                {
                    return Err(PleStoreError::DimensionOverflow {
                        table_id: span.key.table_id,
                        row: span.key.row_idx,
                        col_cursor: src_offset,
                        seg_cols: copy_len,
                        total_out_cols: valid,
                    });
                }
                let read_idx = reads.len();
                reads.push(AlignedDiskRead {
                    file_idx: span.file_idx,
                    flags_reserved: 0,
                    aligned_len: chunk_aligned_len as u32,
                    aligned_offset: cur_aligned,
                });
                expected_valid.push(valid);
                read_fragments.push(vec![RowReadFragment {
                    read_idx,
                    row_slot,
                    src_offset,
                    dst_offset: dst_off,
                    len: copy_len,
                }]);
                dst_off += copy_len;
                cur_aligned = chunk_end;
            }
            if dst_off != span.row_bytes {
                return Err(PleStoreError::DimensionOverflow {
                    table_id: span.key.table_id,
                    row: span.key.row_idx,
                    col_cursor: dst_off,
                    seg_cols: span.row_bytes,
                    total_out_cols: span.row_bytes,
                });
            }
        }

        Ok(PlannedScatterBatch { reads, expected_valid, rows, read_fragments })
    }
}
