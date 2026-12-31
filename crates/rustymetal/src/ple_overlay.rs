//! Copy-on-Read overlay methods, batched optional-row gather facade, and scoped Metal UMA ring
//! consumer retirement (`PleStepTicket::finish_with_metal_consumer`) on [`super::PleTable`].
//!
//! Kept as a child of `M1 ple.rs` so `M4 qwen4` and `M4 deepseek41` access unified addressing and
//! batched gathers via `M4 -> M1` (`+0` downward DAG paths) while keeping `ple.rs <= 735L`.

#![deny(unsafe_code)]

use super::{
    DeviceTableBinding, EvalTicket, MetalUmaTableChannel, PAR_PLE_MAX_THREADS, PAR_PLE_MIN_ROWS,
    PleBacking, PleStepTicket, PleTable, UnpooledArrayStorage, decode_mapped_row, eval_submit,
    upload_ple_f32,
};
use crate::ple_store::{
    RowKey, apply_overlay_entries, array_from_packed_bytes, offload_format_ggml_name,
    offload_format_is_dense_float, restore_overlay_entries,
};
use crate::{Array, Device, Dtype, Error, Result};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};

/// Result of [`PleStepTicket::finish_with_metal_consumer`], recording whether a reusable Metal
/// UMA ring slot backed the row leaf (`Some(binding)`) or owned fallback storage was used (`None`).
#[allow(dead_code)]
pub(crate) struct MetalConsumerOutcome<T> {
    pub output: T,
    pub ring_binding: Option<DeviceTableBinding>,
    pub rows_storage_id: Option<usize>,
}

#[allow(dead_code)]
impl PleStepTicket<'_> {
    /// Publish gathered rows into `ring` (`MetalUmaTableChannel`) when eligible on `Device::Gpu`
    /// (falling back to owned `Array` storage if both slots are unavailable/aliased or bytes exceed
    /// slot capacity), invoke `build_consumer` to build real downstream roots, submit them via
    /// `eval_submit`, await that exact `EvalTicket::wait()`, and retire (or poison on error) the
    /// matching slot generation.
    pub(crate) fn finish_with_metal_consumer<T, F>(
        self,
        dev: Device,
        ring: &Mutex<MetalUmaTableChannel<UnpooledArrayStorage>>,
        build_consumer: F,
    ) -> Result<MetalConsumerOutcome<T>>
    where
        F: FnOnce(&Array) -> Result<(Vec<Array>, T)>,
    {
        self.finish_with_metal_consumer_impl(
            dev,
            ring,
            build_consumer,
            false,
            EvalTicket::wait,
            |cap| UnpooledArrayStorage::alloc_unpooled(cap).map_err(|e| e.to_string()),
        )
    }

    /// Crate-private test hook exercising the exact production adapter with deterministic wait
    /// error injection or lease abandonment (without manufacturing a dummy/leaf evaluation).
    #[cfg(test)]
    pub(crate) fn finish_with_metal_consumer_for_test<T, F, W>(
        self,
        dev: Device,
        ring: &Mutex<MetalUmaTableChannel<UnpooledArrayStorage>>,
        build_consumer: F,
        abandon_before_retire: bool,
        wait_ticket: W,
    ) -> Result<MetalConsumerOutcome<T>>
    where
        F: FnOnce(&Array) -> Result<(Vec<Array>, T)>,
        W: FnOnce(EvalTicket) -> Result<()>,
    {
        self.finish_with_metal_consumer_impl(
            dev,
            ring,
            build_consumer,
            abandon_before_retire,
            wait_ticket,
            |cap| UnpooledArrayStorage::alloc_unpooled(cap).map_err(|e| e.to_string()),
        )
    }

    /// Crate-private test hook injecting a UMA ring allocation/publication failure to prove
    /// W-TinyLFU recency/sketch/admission remains uncommitted on publication fault.
    #[cfg(test)]
    pub(crate) fn finish_with_metal_consumer_alloc_for_test<T, F, A>(
        self,
        dev: Device,
        ring: &Mutex<MetalUmaTableChannel<UnpooledArrayStorage>>,
        build_consumer: F,
        alloc_storage: A,
    ) -> Result<MetalConsumerOutcome<T>>
    where
        F: FnOnce(&Array) -> Result<(Vec<Array>, T)>,
        A: FnMut(usize) -> core::result::Result<UnpooledArrayStorage, String>,
    {
        self.finish_with_metal_consumer_impl(
            dev,
            ring,
            build_consumer,
            false,
            EvalTicket::wait,
            alloc_storage,
        )
    }

    fn finish_with_metal_consumer_impl<T, F, W, A>(
        mut self,
        dev: Device,
        ring: &Mutex<MetalUmaTableChannel<UnpooledArrayStorage>>,
        build_consumer: F,
        abandon_before_retire: bool,
        wait_ticket: W,
        alloc_storage: A,
    ) -> Result<MetalConsumerOutcome<T>>
    where
        F: FnOnce(&Array) -> Result<(Vec<Array>, T)>,
        W: FnOnce(EvalTicket) -> Result<()>,
        A: FnMut(usize) -> core::result::Result<UnpooledArrayStorage, String>,
    {
        let mut g = self
            .0
            .take()
            .ok_or_else(|| Error::Internal("PleStepTicket already consumed".into()))?;
        let staged = g.finish_step_staged()?;
        let (dt, shape, bytes) = (staged.dt, staged.shape, staged.bytes);

        let active_elems = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::InvalidArgument("offload: ple_ring shape overflow".into()))?;

        let (rows_arr, ring_binding) = if dev == Device::Gpu {
            let published = {
                let mut ch = ring.lock().unwrap_or_else(PoisonError::into_inner);
                ch.try_publish_bytes(dt, active_elems, &bytes, alloc_storage)
                    .map_err(|e| Error::Internal(e.to_string()))?
            };
            match published {
                Some(pub_slot) => {
                    match Array::from_unpooled_ring_storage(pub_slot.storage, dt, &shape, dev) {
                        Ok(arr) => (arr, Some(pub_slot.binding)),
                        Err(err) => {
                            let mut ch = ring.lock().unwrap_or_else(PoisonError::into_inner);
                            let _ = ch.poison_generation(
                                pub_slot.binding.slot,
                                pub_slot.binding.generation,
                            );
                            return Err(err);
                        }
                    }
                }
                None => (array_from_packed_bytes(&bytes, dt, &shape, dev)?, None),
            }
        } else {
            (array_from_packed_bytes(&bytes, dt, &shape, dev)?, None)
        };
        g.commit_staged_cache(staged.cache_commit, staged.overlay_version);
        drop(g);

        let rows_storage_id = rows_arr.ready_storage_id();
        let (roots, output) = build_consumer(&rows_arr)?;
        if roots.is_empty() {
            return Err(Error::InvalidArgument(
                "finish_with_metal_consumer requires >= 1 downstream consuming root".into(),
            ));
        }

        let root_refs: Vec<&Array> = roots.iter().collect();
        let ticket = match eval_submit(&root_refs) {
            Ok(t) => t,
            Err(err) => {
                if let Some(b) = ring_binding {
                    let mut ch = ring.lock().unwrap_or_else(PoisonError::into_inner);
                    let _ = ch.poison_generation(b.slot, b.generation);
                }
                return Err(err);
            }
        };

        if abandon_before_retire {
            // Abandon this generation without calling `retire_generation`: drop `ticket` (which
            // safely awaits GPU memory lifetimes via `InFlight::drop`), drop leaf/root handles, and
            // leave the ring slot permanently `AwaitingFence` (ineligible for reuse).
            drop(ticket);
            drop(roots);
            drop(rows_arr);
            return Ok(MetalConsumerOutcome { output, ring_binding, rows_storage_id });
        }

        if let Err(err) = wait_ticket(ticket) {
            if let Some(b) = ring_binding {
                let mut ch = ring.lock().unwrap_or_else(PoisonError::into_inner);
                let _ = ch.poison_generation(b.slot, b.generation);
            }
            drop(roots);
            drop(rows_arr);
            return Err(err);
        }

        drop(roots);
        drop(rows_arr);

        if let Some(b) = ring_binding {
            let mut ch = ring.lock().unwrap_or_else(PoisonError::into_inner);
            ch.retire_generation(b.slot, b.generation)
                .map_err(|e| Error::Internal(e.to_string()))?;
        }
        Ok(MetalConsumerOutcome { output, ring_binding, rows_storage_id })
    }
}

impl PleTable {
    #[cfg(test)]
    pub(crate) fn from_streamed_store_for_test(
        store: crate::ple_store::StreamedPleStore,
        rows: usize,
        cols: usize,
    ) -> Self {
        Self {
            backing: PleBacking::Streamed(std::sync::Arc::new(Mutex::new(store))),
            rows,
            cols,
            overlay_id: super::next_overlay_id(),
            overlay: std::sync::Arc::new(Mutex::new((0, std::collections::BTreeMap::new()))),
            shard_header_sha256: None,
        }
    }

    pub fn shard_header_sha256(&self) -> Option<&str> {
        self.shard_header_sha256.as_deref()
    }

    pub fn format_ggml_name(&self) -> String {
        match &self.backing {
            PleBacking::Dense(_) => "F32".into(),
            PleBacking::HostMap { fmt, .. } => offload_format_ggml_name(*fmt),
            PleBacking::Streamed(m) => m
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .table_descriptor(0)
                .map_or_else(|| "UNKNOWN".into(), |d| offload_format_ggml_name(d.format)),
        }
    }

    pub fn is_dense_float(&self) -> bool {
        match &self.backing {
            PleBacking::Dense(_) => true,
            PleBacking::HostMap { fmt, .. } => offload_format_is_dense_float(*fmt),
            PleBacking::Streamed(m) => m
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .table_descriptor(0)
                .is_some_and(|d| offload_format_is_dense_float(d.format)),
        }
    }

    pub fn overlay_len(&self) -> usize {
        self.overlay_state().0
    }

    /// Atomically capture `(overlay_len, overlay_epoch)` under the overlay lock so callers can
    /// detect any concurrent apply-and-restore cycle (even when `overlay_len` returns to `0`).
    pub(crate) fn overlay_state(&self) -> (usize, u64) {
        match &self.backing {
            PleBacking::Streamed(m) => {
                let st = m.lock().unwrap_or_else(PoisonError::into_inner);
                let ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
                (st.overlay_len(), ov.0)
            }
            _ => {
                let ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
                (ov.1.len(), ov.0)
            }
        }
    }

    pub fn streamed_cache_contains(&self, table_id: u16, row_idx: u64) -> Option<bool> {
        let PleBacking::Streamed(m) = &self.backing else {
            return None;
        };
        Some(
            m.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .cache_contains(&RowKey { table_id, row_idx }),
        )
    }

    #[cfg(test)]
    pub(crate) fn streamed_cache_policy_snapshot_for_test(
        &self,
    ) -> Option<crate::ple_store::CachePolicySnapshot> {
        let PleBacking::Streamed(m) = &self.backing else {
            return None;
        };
        Some(
            m.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .cache_policy_snapshot_for_test(),
        )
    }

    /// Submit a batched optional-row step (`Option<u64>` per slot; `None` -> canonical `+0.0`).
    /// Returns `Ok(None)` for resident tables (`HostMap` / `Dense`).
    #[allow(dead_code)]
    pub(crate) fn submit_step_rows<'a>(
        &'a self,
        table_id: u16,
        rows: &[Option<u64>],
        b: usize,
        t: usize,
        out_cols: usize,
        dt: Dtype,
    ) -> Result<Option<PleStepTicket<'a>>> {
        let PleBacking::Streamed(m) = &self.backing else {
            return Ok(None);
        };
        let reqs: Vec<(u16, Option<u64>)> = rows.iter().map(|&opt| (table_id, opt)).collect();
        let mut guard = m.lock().unwrap_or_else(PoisonError::into_inner);
        guard.submit_step(&reqs, b, t, out_cols, dt)?;
        Ok(Some(PleStepTicket(Some(guard))))
    }

    /// Batched gather over `Option<u64>` row indices (`None` emits canonical `+0.0` in `dt` with
    /// zero table/cache/I/O lookup). Works identically across `Dense`, `HostMap`, and `Streamed`.
    pub fn gather_rows_opt(
        &self,
        row_ids: &[Option<u64>],
        dt: Dtype,
        dev: Device,
    ) -> Result<Array> {
        for &opt in row_ids {
            if let Some(row) = opt
                && row >= self.rows as u64
            {
                return Err(Error::Format(format!(
                    "PLE N-gram row {row} >= table rows {}",
                    self.rows
                )));
            }
        }
        let total = row_ids.len();
        let cols = self.cols;
        if let PleBacking::Streamed(m) = &self.backing {
            let reqs: Vec<(u16, Option<u64>)> = row_ids.iter().map(|&opt| (0u16, opt)).collect();
            let mut guard = m.lock().unwrap_or_else(PoisonError::into_inner);
            guard.submit_step(&reqs, 1, total, cols, dt)?;
            return guard.finish_step(dev)?.try_reshape(&[total, cols]);
        }
        let n_elems = total
            .checked_mul(cols)
            .ok_or_else(|| Error::InvalidArgument("PLE gather size overflow".into()))?;
        let mut vals = vec![0.0_f32; n_elems];
        match &self.backing {
            PleBacking::Dense(data) => {
                for (ri, &opt) in row_ids.iter().enumerate() {
                    if let Some(r_u64) = opt {
                        let r = r_u64 as usize;
                        vals[ri * cols..(ri + 1) * cols]
                            .copy_from_slice(&data[r * cols..(r + 1) * cols]);
                    }
                }
            }
            PleBacking::Streamed(_) => unreachable!("handled above"),
            PleBacking::HostMap { data, offset, fmt, scale, warm_done } => {
                let bytes = data.as_bytes();
                let rb = (cols / fmt.block_elems()) * fmt.block_bytes();
                let (off, fmt_v, sc_v) = (*offset, *fmt, *scale);
                if !warm_done.load(Ordering::Relaxed) {
                    for &opt in row_ids {
                        if let Some(r_u64) = opt {
                            data.advise_willneed(off + (r_u64 as usize) * rb, rb);
                        }
                    }
                }
                let threads = if total >= PAR_PLE_MIN_ROWS {
                    std::thread::available_parallelism()
                        .map_or(4, |p| p.get().clamp(1, PAR_PLE_MAX_THREADS))
                        .min(total)
                } else {
                    1
                };
                if threads <= 1 {
                    for (ri, &opt) in row_ids.iter().enumerate() {
                        if let Some(r_u64) = opt {
                            let r = r_u64 as usize;
                            let s = &bytes[off + r * rb..off + (r + 1) * rb];
                            decode_mapped_row(&mut vals[ri * cols..(ri + 1) * cols], s, fmt_v, sc_v)?;
                        }
                    }
                } else {
                    let rows_per_chunk = total.div_ceil(threads).max(1);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for (ci, out_chunk) in vals.chunks_mut(rows_per_chunk * cols).enumerate() {
                            let lo = ci * rows_per_chunk;
                            let ids = &row_ids[lo..(lo + rows_per_chunk).min(total)];
                            handles.push(scope.spawn(move || -> Result<()> {
                                for (local_i, &opt) in ids.iter().enumerate() {
                                    if let Some(r_u64) = opt {
                                        let r = r_u64 as usize;
                                        let s = &bytes[off + r * rb..off + (r + 1) * rb];
                                        decode_mapped_row(
                                            &mut out_chunk[local_i * cols..(local_i + 1) * cols],
                                            s,
                                            fmt_v,
                                            sc_v,
                                        )?;
                                    }
                                }
                                Ok(())
                            }));
                        }
                        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
                        for j in joined {
                            j.map_err(|_| Error::Internal("PLE gather worker thread panicked".into()))??;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        self.apply_host_overlay_to_opt_rows(row_ids, &mut vals);
        upload_ple_f32(vals, &[total, cols], dt, dev)
    }

    /// Non-destructive Copy-on-Read row damping overlay (never mutates `--ple` on disk); invalidates
    /// touched rows in `ShardedRowCache` and returns prior overlay entries for 0-ULP LIFO rollback.
    pub fn apply_row_damping(
        &self,
        table_id: u16,
        rows: &[u64],
        scale: f32,
    ) -> Result<Vec<(RowKey, Option<f32>)>> {
        if let PleBacking::Streamed(m) = &self.backing {
            let mut st = m.lock().unwrap_or_else(PoisonError::into_inner);
            let undo = st.apply_overlay(table_id, rows, scale)?;
            if !undo.is_empty() {
                let mut ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
                ov.0 = ov.0.wrapping_add(1);
            }
            return Ok(undo);
        }
        let mut ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
        let fmt_name = self.format_ggml_name();
        let undo = apply_overlay_entries(
            &mut ov.1,
            table_id,
            self.rows,
            rows,
            scale,
            self.is_dense_float(),
            &fmt_name,
        )?;
        if !undo.is_empty() {
            ov.0 = ov.0.wrapping_add(1);
        }
        Ok(undo)
    }

    /// Restore prior Copy-on-Read overlay entries in LIFO order and evict touched rows from cache.
    pub fn restore_row_overlay(&self, prev: &[(RowKey, Option<f32>)]) {
        if let PleBacking::Streamed(m) = &self.backing {
            let mut st = m.lock().unwrap_or_else(PoisonError::into_inner);
            st.restore_overlay(prev);
            if !prev.is_empty() {
                let mut ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
                ov.0 = ov.0.wrapping_add(1);
            }
            return;
        }
        let mut ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
        restore_overlay_entries(&mut ov.1, prev);
        if !prev.is_empty() {
            ov.0 = ov.0.wrapping_add(1);
        }
    }

    fn apply_host_overlay_to_opt_rows(&self, row_ids: &[Option<u64>], vals: &mut [f32]) {
        let ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
        if ov.1.is_empty() {
            return;
        }
        let cols = self.cols;
        for (ri, &opt) in row_ids.iter().enumerate() {
            if let Some(r) = opt
                && let Some(&damp) = ov.1.get(&RowKey { table_id: 0, row_idx: r })
            {
                let seg = &mut vals[ri * cols..(ri + 1) * cols];
                if damp == 0.0 {
                    seg.fill(0.0_f32);
                } else {
                    for v in seg.iter_mut() {
                        *v = reference::ops::mul(*v, damp);
                    }
                }
            }
        }
    }

    pub(super) fn apply_host_overlay_to_tokens(&self, tokens: &[u32], vals: &mut [f32]) {
        let ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
        if ov.1.is_empty() {
            return;
        }
        let cols = self.cols;
        let rows = self.rows;
        for (ri, &tok) in tokens.iter().enumerate() {
            if (tok as i32) >= 0
                && !crate::vision::media::is_media(tok)
                && (tok as usize) < rows
                && let Some(&damp) = ov.1.get(&RowKey { table_id: 0, row_idx: u64::from(tok) })
            {
                let seg = &mut vals[ri * cols..(ri + 1) * cols];
                if damp == 0.0 {
                    seg.fill(0.0_f32);
                } else {
                    for v in seg.iter_mut() {
                        *v = reference::ops::mul(*v, damp);
                    }
                }
            }
        }
    }
}
