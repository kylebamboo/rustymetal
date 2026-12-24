//! Copy-on-Read overlay methods on [`super::PleTable`] (kept separate from `ple.rs` to stay
//! well under the single-read file-size cap).

#![deny(unsafe_code)]

use super::{PleBacking, PleTable};
use crate::ple_store::{
    RowKey, apply_overlay_entries, offload_format_ggml_name, offload_format_is_dense_float,
    restore_overlay_entries,
};
use crate::Result;
use std::sync::PoisonError;

impl PleTable {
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

    /// Atomically capture `(overlay_len, overlay_gen)` under the overlay lock so callers can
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

    /// Non-destructive Copy-on-Read row damping overlay (never mutates `--ple` on disk); invalidates
    /// touched rows in `PleRowCache2Q` and returns prior overlay entries for 0-ULP LIFO rollback.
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

    /// Restore prior Copy-on-Read overlay entries in LIFO order and evict touched rows from 2Q.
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

    pub(super) fn apply_host_overlay_to_rows(&self, row_ids: &[usize], vals: &mut [f32]) {
        let ov = self.overlay.lock().unwrap_or_else(PoisonError::into_inner);
        if ov.1.is_empty() {
            return;
        }
        let cols = self.cols;
        for (ri, &r) in row_ids.iter().enumerate() {
            if let Some(&damp) = ov.1.get(&RowKey { table_id: 0, row_idx: r as u64 }) {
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
