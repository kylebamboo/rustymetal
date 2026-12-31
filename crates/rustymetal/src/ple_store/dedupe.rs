//! Zero-steady-state-allocation per-step row deduplicator and intrusive fan-out arena
//! (`DedupeArena`).
//!
//! Uses generation (`epoch`) stamping for `O(1)` reset without clearing or reallocating open-address
//! hash slots, deduplicating repeated `(table_id, row_idx)` keys within a batch so each unique miss
//! is fetched and decoded once and fanned out to every occurrence in original token/head order.

#![deny(unsafe_code)]

use super::cache_2q::RowKey;

const EMPTY_NEXT: u32 = u32::MAX;
const MIN_TABLE_SLOTS: usize = 16;

#[derive(Copy, Clone, Debug, Default)]
struct HashSlot {
    epoch: u32,
    key: RowKeySlot,
    unique_idx: u32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct RowKeySlot {
    table_id: u16,
    row_idx: u64,
}

impl From<RowKey> for RowKeySlot {
    #[inline]
    fn from(k: RowKey) -> Self {
        Self { table_id: k.table_id, row_idx: k.row_idx }
    }
}

/// One fan-out destination occurrence referencing a unique row.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RowOccurrence {
    pub dst_elem_offset: usize,
    pub seg_cols: usize,
    pub next: u32,
}

/// Reusable per-step deduplication table and linked fan-out index.
pub struct DedupeArena {
    epoch: u32,
    table: Vec<HashSlot>,
    unique_keys: Vec<RowKey>,
    unique_cols: Vec<usize>,
    unique_head: Vec<u32>,
    occurrences: Vec<RowOccurrence>,
    /// Output spans `(dst_elem_offset, seg_cols)` explicitly filled with canonical `+0.0`
    /// (`InactiveBatchPad` / `Option<u64>::None` or exact `0.0` WSP damp).
    zero_spans: Vec<(usize, usize)>,
}

impl Default for DedupeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl DedupeArena {
    pub fn new() -> Self {
        Self {
            epoch: 1,
            table: Vec::new(),
            unique_keys: Vec::new(),
            unique_cols: Vec::new(),
            unique_head: Vec::new(),
            occurrences: Vec::new(),
            zero_spans: Vec::new(),
        }
    }

    /// Pre-reserve all internal buffers so subsequent steps up to `(max_occurrences, max_unique)`
    /// perform zero heap allocations.
    pub fn reserve(&mut self, max_occurrences: usize, max_unique: usize) {
        let want_slots = max_unique
            .saturating_mul(2)
            .max(MIN_TABLE_SLOTS)
            .next_power_of_two();
        if self.table.len() < want_slots {
            self.table.resize(want_slots, HashSlot::default());
            self.clear_stamps_in_place();
        }
        if self.unique_keys.capacity() < max_unique {
            self.unique_keys.reserve(max_unique - self.unique_keys.len());
        }
        if self.unique_cols.capacity() < max_unique {
            self.unique_cols.reserve(max_unique - self.unique_cols.len());
        }
        if self.unique_head.capacity() < max_unique {
            self.unique_head.reserve(max_unique - self.unique_head.len());
        }
        if self.occurrences.capacity() < max_occurrences {
            self.occurrences.reserve(max_occurrences - self.occurrences.len());
        }
        if self.zero_spans.capacity() < max_occurrences {
            self.zero_spans.reserve(max_occurrences - self.zero_spans.len());
        }
    }

    /// `O(1)` step reset via `epoch` increment (wraps safely in place with zero allocations).
    pub fn reset(&mut self) {
        self.unique_keys.clear();
        self.unique_cols.clear();
        self.unique_head.clear();
        self.occurrences.clear();
        self.zero_spans.clear();
        if self.epoch == u32::MAX {
            self.clear_stamps_in_place();
        } else {
            self.epoch += 1;
        }
    }

    /// Force an `epoch` near `u32::MAX` for wrap-around testing.
    #[doc(hidden)]
    pub fn set_epoch_for_test(&mut self, epoch: u32) {
        self.epoch = epoch.max(1);
    }

    fn clear_stamps_in_place(&mut self) {
        for s in &mut self.table {
            s.epoch = 0;
        }
        self.epoch = 1;
    }

    fn ensure_load_factor(&mut self) {
        let need_grow = self.table.is_empty()
            || (self.unique_keys.len() + 1).saturating_mul(2) > self.table.len();
        if !need_grow {
            return;
        }
        let next_cap = self
            .table
            .len()
            .saturating_mul(2)
            .max(MIN_TABLE_SLOTS)
            .next_power_of_two();
        self.table.clear();
        self.table.resize(next_cap, HashSlot::default());
        self.epoch = 1;
        let mask = self.table.len() - 1;
        for (uidx, &k) in self.unique_keys.iter().enumerate() {
            let mut pos = (hash_key(k) as usize) & mask;
            while self.table[pos].epoch == self.epoch {
                pos = (pos + 1) & mask;
            }
            self.table[pos] = HashSlot {
                epoch: self.epoch,
                key: RowKeySlot::from(k),
                unique_idx: uidx as u32,
            };
        }
    }

    /// Record a skipped (`None`) or exact `0.0`-damped output span.
    #[inline]
    pub fn record_zero_span(&mut self, dst_elem_offset: usize, seg_cols: usize) {
        self.zero_spans.push((dst_elem_offset, seg_cols));
    }

    /// Record a live row occurrence and return its deduplicated `unique_idx` (`0..unique_len()`).
    pub fn record_live(&mut self, key: RowKey, dst_elem_offset: usize, seg_cols: usize) -> usize {
        let target = RowKeySlot::from(key);
        let h = hash_key(key) as usize;
        let uidx = if let Some(existing) = self.find_existing_slot(target, h) {
            existing
        } else {
            self.ensure_load_factor();
            let mask = self.table.len() - 1;
            let mut pos = h & mask;
            while self.table[pos].epoch == self.epoch {
                pos = (pos + 1) & mask;
            }
            let fresh = self.unique_keys.len();
            self.table[pos] = HashSlot {
                epoch: self.epoch,
                key: target,
                unique_idx: fresh as u32,
            };
            self.unique_keys.push(key);
            self.unique_cols.push(seg_cols);
            self.unique_head.push(EMPTY_NEXT);
            fresh
        };
        let occ_idx = self.occurrences.len() as u32;
        let prev_head = self.unique_head[uidx];
        self.occurrences.push(RowOccurrence {
            dst_elem_offset,
            seg_cols,
            next: prev_head,
        });
        self.unique_head[uidx] = occ_idx;
        uidx
    }

    #[inline]
    fn find_existing_slot(&self, target: RowKeySlot, hash: usize) -> Option<usize> {
        if self.table.is_empty() {
            return None;
        }
        let mask = self.table.len() - 1;
        let mut pos = hash & mask;
        loop {
            let slot = self.table[pos];
            if slot.epoch != self.epoch {
                return None;
            }
            if slot.key == target {
                return Some(slot.unique_idx as usize);
            }
            pos = (pos + 1) & mask;
        }
    }

    pub fn unique_keys(&self) -> &[RowKey] {
        &self.unique_keys
    }

    pub fn unique_cols(&self) -> &[usize] {
        &self.unique_cols
    }

    pub fn zero_spans(&self) -> &[(usize, usize)] {
        &self.zero_spans
    }

    pub fn unique_len(&self) -> usize {
        self.unique_keys.len()
    }

    pub fn occurrence_len(&self) -> usize {
        self.occurrences.len()
    }

    /// Visit every `(dst_elem_offset, seg_cols)` destination for `unique_idx` with zero allocations.
    #[inline]
    pub fn for_each_destination(&self, unique_idx: usize, mut f: impl FnMut(usize, usize)) {
        let Some(&head) = self.unique_head.get(unique_idx) else {
            return;
        };
        let mut cur = head;
        while cur != EMPTY_NEXT {
            let Some(occ) = self.occurrences.get(cur as usize) else {
                break;
            };
            f(occ.dst_elem_offset, occ.seg_cols);
            cur = occ.next;
        }
    }
}

#[inline]
fn hash_key(key: RowKey) -> u64 {
    reference::tq4::splitmix64(
        key.row_idx ^ u64::from(key.table_id).wrapping_mul(0x9e37_79b9_7f4a_7c15),
    )
}
