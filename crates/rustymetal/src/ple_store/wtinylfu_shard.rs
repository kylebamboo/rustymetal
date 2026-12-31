//! Internal per-shard W-TinyLFU storage (`WayMeta`, `Set`, `FrequencySketch`, `Shard`).

#![deny(unsafe_code)]

use super::cache_2q::{RowKey, RowWords};
use super::wtinylfu::{NARROW_SLAB_CELL_BYTES, WTINYLFU_WAYS_PER_SET};
use crate::Dtype;

pub(super) const PROTECTED_MAX_WAYS: usize = 12;
pub(super) const CMS_ROWS: usize = 4;
const CMS_MAX_COUNT: u8 = 15;
const MIN_SKETCH_WIDTH: usize = 64;
const MAX_SKETCH_WIDTH: usize = 16_384;
const RESET_WINDOW_MULT: usize = 10;
const KEY_MIX_TABLE_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;
const CMS_SEEDS: [u64; CMS_ROWS] = [
    0x517c_c1b7_2722_0a95, 0x94d0_49bb_1331_11eb, 0xbf58_476d_1ce4_e5b9, 0xd6e8_feb8_6659_fd93,
];

pub(super) const TIER_EMPTY: u8 = 0;
pub(super) const TIER_WINDOW: u8 = 1;
pub(super) const TIER_PROBATION: u8 = 2;
pub(super) const TIER_PROTECTED: u8 = 3;

const FLAG_TIER_MASK: u16 = 0x0003;
const FLAG_WIDE_BIT: u16 = 0x0004;
const FLAG_LEN_SHIFT: u16 = 3;
const FLAG_LEN_MASK: u16 = 0x01ff;
const FLAG_RECENCY_SHIFT: u16 = 12;
const FLAG_RECENCY_MASK: u16 = 0x000f;
const FREE_LIST_END: u32 = u32::MAX;

enum WideSlot {
    Occupied(RowWords),
    Free { next: u32 },
}

/// Compact 16-byte way descriptor (const-asserted size).
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(super) struct WayMeta {
    pub(super) row_idx: u64,
    pub(super) table_id: u16,
    flags: u16,
    pub(super) slot_idx: u32,
}
const _: () = assert!(core::mem::size_of::<WayMeta>() == 16);

impl WayMeta {
    #[inline] pub(super) fn tier(self) -> u8 { (self.flags & FLAG_TIER_MASK) as u8 }
    #[inline] pub(super) fn is_empty(self) -> bool { self.tier() == TIER_EMPTY }
    #[inline] pub(super) fn is_wide(self) -> bool { (self.flags & FLAG_WIDE_BIT) != 0 }
    #[inline] pub(super) fn narrow_len(self) -> usize { ((self.flags >> FLAG_LEN_SHIFT) & FLAG_LEN_MASK) as usize }
    #[inline] pub(super) fn recency(self) -> u8 { ((self.flags >> FLAG_RECENCY_SHIFT) & FLAG_RECENCY_MASK) as u8 }
    #[inline] pub(super) fn set_tier(&mut self, tier: u8) {
        self.flags = (self.flags & !FLAG_TIER_MASK) | (u16::from(tier) & FLAG_TIER_MASK);
    }
    #[inline] pub(super) fn set_recency(&mut self, rank: u8) {
        let cleared = self.flags & !(FLAG_RECENCY_MASK << FLAG_RECENCY_SHIFT);
        self.flags = cleared | ((u16::from(rank) & FLAG_RECENCY_MASK) << FLAG_RECENCY_SHIFT);
    }
    #[inline] pub(super) fn matches(self, key: RowKey) -> bool {
        !self.is_empty() && self.table_id == key.table_id && self.row_idx == key.row_idx
    }
    #[inline]
    pub(super) fn pack(
        key: RowKey, tier: u8, is_wide: bool, narrow_len: usize, recency: u8, slot_idx: u32,
    ) -> Self {
        let flags = (u16::from(tier) & FLAG_TIER_MASK)
            | if is_wide { FLAG_WIDE_BIT } else { 0 }
            | (((narrow_len as u16) & FLAG_LEN_MASK) << FLAG_LEN_SHIFT)
            | ((u16::from(recency) & FLAG_RECENCY_MASK) << FLAG_RECENCY_SHIFT);
        Self { row_idx: key.row_idx, table_id: key.table_id, flags, slot_idx }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Set {
    pub(super) ways: [WayMeta; WTINYLFU_WAYS_PER_SET],
}

impl Set {
    pub(super) fn empty() -> Self {
        Self { ways: [WayMeta::default(); WTINYLFU_WAYS_PER_SET] }
    }

    pub(super) fn find(&self, key: RowKey) -> Option<usize> {
        self.ways.iter().position(|w| w.matches(key))
    }

    pub(super) fn touch_mru(&mut self, hit_idx: usize) {
        let old_rank = self.ways[hit_idx].recency();
        for (i, w) in self.ways.iter_mut().enumerate() {
            if i != hit_idx && !w.is_empty() && w.recency() > old_rank {
                w.set_recency(w.recency().saturating_sub(1));
            }
        }
        self.ways[hit_idx].set_recency((WTINYLFU_WAYS_PER_SET - 1) as u8);
    }

    pub(super) fn lru_in_tier(&self, tier: u8, exclude: Option<usize>) -> Option<usize> {
        let mut best: Option<(u8, usize)> = None;
        for (i, w) in self.ways.iter().enumerate() {
            if Some(i) == exclude || w.tier() != tier {
                continue;
            }
            let r = w.recency();
            if best.is_none_or(|(br, bi)| r < br || (r == br && i < bi)) {
                best = Some((r, i));
            }
        }
        best.map(|(_, i)| i)
    }

    pub(super) fn count_tier(&self, tier: u8) -> usize {
        self.ways.iter().filter(|w| w.tier() == tier).count()
    }
}

pub(super) struct FrequencySketch {
    width: usize,
    mask: usize,
    nibbles: Vec<u8>,
    doorkeeper: Vec<u8>,
    accesses: usize,
    reset_at: usize,
}

impl FrequencySketch {
    pub(super) fn new(width: usize, reset_at: usize) -> Self {
        let w = width
            .min(MAX_SKETCH_WIDTH)
            .next_power_of_two()
            .max(MIN_SKETCH_WIDTH);
        Self {
            width: w,
            mask: w - 1,
            nibbles: vec![0_u8; CMS_ROWS * (w / 2)],
            doorkeeper: vec![0_u8; w / 8],
            accesses: 0,
            reset_at: reset_at.max(MIN_SKETCH_WIDTH),
        }
    }

    #[inline]
    fn counter_at(&self, row: usize, idx: usize) -> u8 {
        let byte = self.nibbles[row * (self.width / 2) + (idx >> 1)];
        if (idx & 1) == 0 { byte & 0x0f } else { byte >> 4 }
    }

    #[inline]
    fn inc_at(&mut self, row: usize, idx: usize) {
        let pos = row * (self.width / 2) + (idx >> 1);
        let b = self.nibbles[pos];
        if (idx & 1) == 0 {
            let next = (b & 0x0f).saturating_add(1).min(CMS_MAX_COUNT);
            self.nibbles[pos] = (b & 0xf0) | next;
        } else {
            let next = (b >> 4).saturating_add(1).min(CMS_MAX_COUNT);
            self.nibbles[pos] = (b & 0x0f) | (next << 4);
        }
    }

    pub(super) fn estimate(&self, hash: u64) -> u8 {
        let dk_idx = (hash as usize) & self.mask;
        let in_dk = (self.doorkeeper[dk_idx >> 3] & (1_u8 << (dk_idx & 7))) != 0;
        let mut min_c = CMS_MAX_COUNT;
        for (row, &seed) in CMS_SEEDS.iter().enumerate() {
            let idx = (reference::tq4::splitmix64(hash ^ seed) as usize) & self.mask;
            min_c = min_c.min(self.counter_at(row, idx));
        }
        min_c.saturating_add(u8::from(in_dk)).min(CMS_MAX_COUNT)
    }

    pub(super) fn record(&mut self, hash: u64) {
        self.accesses = self.accesses.saturating_add(1);
        let dk_idx = (hash as usize) & self.mask;
        let bit = 1_u8 << (dk_idx & 7);
        if (self.doorkeeper[dk_idx >> 3] & bit) == 0 {
            self.doorkeeper[dk_idx >> 3] |= bit;
        } else {
            for (row, &seed) in CMS_SEEDS.iter().enumerate() {
                let idx = (reference::tq4::splitmix64(hash ^ seed) as usize) & self.mask;
                self.inc_at(row, idx);
            }
        }
        if self.accesses >= self.reset_at {
            for b in &mut self.nibbles {
                *b = (*b >> 1) & 0x77;
            }
            self.doorkeeper.fill(0);
            self.accesses = 0;
        }
    }
}

pub(super) struct Shard {
    pub(super) sets: Vec<Set>,
    pub(super) sketch: FrequencySketch,
    narrow_slab: Vec<u8>,
    free_narrow_head: u32,
    wide_pool: Vec<WideSlot>,
    free_wide_head: u32,
    fixed_meta_bytes: usize,
    payload_budget: usize,
    active_narrow_cells: usize,
    wide_bytes_used: usize,
    pub(super) live_entries: usize,
    evict_cursor: usize,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShardPolicySnapshot {
    pub(crate) sets: Vec<[(u16, u64, u8, u8); WTINYLFU_WAYS_PER_SET]>,
    pub(crate) sketch_nibbles: Vec<u8>,
    pub(crate) sketch_doorkeeper: Vec<u8>,
    pub(crate) sketch_accesses: usize,
}

impl Shard {
    pub(super) fn new(sets_per_shard: usize, shard_budget: usize) -> Option<Self> {
        let sketch_w = sketch_width_for_sets(sets_per_shard);
        let fixed_meta = shard_fixed_meta_bytes(sets_per_shard, sketch_w);
        if shard_budget < fixed_meta + NARROW_SLAB_CELL_BYTES {
            return None;
        }
        let payload_budget = shard_budget - fixed_meta;
        let reset_at = sets_per_shard
            .saturating_mul(WTINYLFU_WAYS_PER_SET)
            .saturating_mul(RESET_WINDOW_MULT);
        let mut sets = Vec::new();
        sets.reserve_exact(sets_per_shard);
        for _ in 0..sets_per_shard {
            sets.push(Set::empty());
        }
        Some(Self {
            sets,
            sketch: FrequencySketch::new(sketch_w, reset_at),
            narrow_slab: Vec::new(),
            free_narrow_head: FREE_LIST_END,
            wide_pool: Vec::new(),
            free_wide_head: FREE_LIST_END,
            fixed_meta_bytes: fixed_meta,
            payload_budget,
            active_narrow_cells: 0,
            wide_bytes_used: 0,
            live_entries: 0,
            evict_cursor: 0,
        })
    }

    #[inline]
    pub(super) fn active_payload_bytes(&self) -> usize {
        self.active_narrow_cells
            .saturating_mul(NARROW_SLAB_CELL_BYTES)
            .saturating_add(self.wide_bytes_used)
    }

    #[inline]
    fn charged_backing_bytes(&self) -> usize {
        self.narrow_slab
            .capacity()
            .saturating_add(self.wide_bytes_used)
            .saturating_add(
                self.wide_pool
                    .capacity()
                    .saturating_mul(core::mem::size_of::<WideSlot>()),
            )
    }

    pub(super) fn total_footprint_bytes(&self) -> usize {
        self.fixed_meta_bytes
            .saturating_add(self.charged_backing_bytes())
    }

    #[cfg(test)]
    pub(super) fn policy_snapshot_for_test(&self) -> ShardPolicySnapshot {
        let sets = self
            .sets
            .iter()
            .map(|set| {
                core::array::from_fn(|i| {
                    let w = set.ways[i];
                    (w.table_id, w.row_idx, w.tier(), w.recency())
                })
            })
            .collect();
        ShardPolicySnapshot {
            sets,
            sketch_nibbles: self.sketch.nibbles.clone(),
            sketch_doorkeeper: self.sketch.doorkeeper.clone(),
            sketch_accesses: self.sketch.accesses,
        }
    }

    pub(super) fn set_index(&self, h2: u64) -> usize {
        ((u128::from(h2) * (self.sets.len() as u128)) >> 64) as usize
    }

    pub(super) fn read_way_words(&self, way: WayMeta, dt: Dtype) -> Option<RowWords> {
        if way.is_empty() {
            return None;
        }
        if way.is_wide() {
            return match self.wide_pool.get(way.slot_idx as usize)? {
                WideSlot::Occupied(rw) => Some(rw.clone()),
                WideSlot::Free { .. } => None,
            };
        }
        let byte_len = way.narrow_len();
        let base = (way.slot_idx as usize).checked_mul(NARROW_SLAB_CELL_BYTES)?;
        let raw = self.narrow_slab.get(base..base.checked_add(byte_len)?)?;
        decode_packed_row_words(raw, dt)
    }

    pub(super) fn copy_way_into_bytes(&self, way: WayMeta, dst: &mut [u8]) -> bool {
        if way.is_empty() {
            return false;
        }
        if way.is_wide() {
            let Some(WideSlot::Occupied(rw)) = self.wide_pool.get(way.slot_idx as usize) else {
                return false;
            };
            return write_row_words_into_bytes(rw, dst);
        }
        let byte_len = way.narrow_len();
        let Some(base) = (way.slot_idx as usize).checked_mul(NARROW_SLAB_CELL_BYTES) else {
            return false;
        };
        let Some(raw) = self.narrow_slab.get(base..base.saturating_add(byte_len)) else {
            return false;
        };
        if dst.len() != raw.len() {
            return false;
        }
        dst.copy_from_slice(raw);
        true
    }

    fn push_free_narrow(&mut self, cell: u32) {
        let base = (cell as usize) * NARROW_SLAB_CELL_BYTES;
        if let Some(dst) = self.narrow_slab.get_mut(base..base + 4) {
            dst.copy_from_slice(&self.free_narrow_head.to_le_bytes());
            self.free_narrow_head = cell;
        }
    }

    fn pop_free_narrow(&mut self) -> Option<u32> {
        if self.free_narrow_head == FREE_LIST_END {
            return None;
        }
        let cell = self.free_narrow_head;
        let base = (cell as usize) * NARROW_SLAB_CELL_BYTES;
        let raw = self.narrow_slab.get(base..base + 4)?;
        let next = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        self.free_narrow_head = next;
        Some(cell)
    }

    pub(super) fn free_way_storage(&mut self, way: WayMeta) {
        if way.is_empty() {
            return;
        }
        self.live_entries = self.live_entries.saturating_sub(1);
        if way.is_wide() {
            if let Some(slot) = self.wide_pool.get_mut(way.slot_idx as usize)
                && matches!(slot, WideSlot::Occupied(_))
            {
                let prev = core::mem::replace(slot, WideSlot::Free { next: self.free_wide_head });
                if let WideSlot::Occupied(rw) = prev {
                    self.wide_bytes_used = self.wide_bytes_used.saturating_sub(rw.byte_len());
                }
                self.free_wide_head = way.slot_idx;
            }
        } else {
            self.active_narrow_cells = self.active_narrow_cells.saturating_sub(1);
            self.push_free_narrow(way.slot_idx);
        }
    }

    fn reclaim_unused_backing_if_empty(&mut self) {
        if self.active_narrow_cells == 0 && !self.narrow_slab.is_empty() {
            self.narrow_slab = Vec::new();
            self.free_narrow_head = FREE_LIST_END;
        }
        if self.wide_bytes_used == 0 && !self.wide_pool.is_empty() {
            self.wide_pool = Vec::new();
            self.free_wide_head = FREE_LIST_END;
        }
    }

    fn evict_one_for_budget(&mut self, skip_set: usize, skip_way: Option<usize>) -> bool {
        let n_sets = self.sets.len();
        for offset in 0..n_sets {
            let s_idx = (self.evict_cursor + offset) % n_sets;
            let excl = if s_idx == skip_set { skip_way } else { None };
            let victim = self.sets[s_idx]
                .lru_in_tier(TIER_PROBATION, excl)
                .or_else(|| self.sets[s_idx].lru_in_tier(TIER_WINDOW, excl))
                .or_else(|| self.sets[s_idx].lru_in_tier(TIER_PROTECTED, excl));
            if let Some(w_idx) = victim {
                let old = core::mem::take(&mut self.sets[s_idx].ways[w_idx]);
                self.free_way_storage(old);
                self.evict_cursor = (s_idx + 1) % n_sets;
                self.reclaim_unused_backing_if_empty();
                return true;
            }
        }
        false
    }

    pub(super) fn store_row_payload(
        &mut self,
        row: RowWords,
        target_set: usize,
        protect_way: Option<usize>,
    ) -> Option<(bool, usize, u32)> {
        let blen = row.byte_len();
        if blen == 0 {
            return None;
        }
        if blen <= NARROW_SLAB_CELL_BYTES {
            if let Some(cell) = self.pop_free_narrow() {
                let base = (cell as usize) * NARROW_SLAB_CELL_BYTES;
                if write_row_words_into_bytes(&row, &mut self.narrow_slab[base..base + blen]) {
                    self.active_narrow_cells += 1;
                    return Some((false, blen, cell));
                }
                self.push_free_narrow(cell);
                return None;
            }
            if self.charged_backing_bytes().saturating_add(NARROW_SLAB_CELL_BYTES) > self.payload_budget {
                self.reclaim_unused_backing_if_empty();
            }
            while self.charged_backing_bytes().saturating_add(NARROW_SLAB_CELL_BYTES) > self.payload_budget {
                if self.free_narrow_head != FREE_LIST_END {
                    break;
                }
                if !self.evict_one_for_budget(target_set, protect_way) {
                    return None;
                }
            }
            if let Some(cell) = self.pop_free_narrow() {
                let base = (cell as usize) * NARROW_SLAB_CELL_BYTES;
                if write_row_words_into_bytes(&row, &mut self.narrow_slab[base..base + blen]) {
                    self.active_narrow_cells += 1;
                    return Some((false, blen, cell));
                }
                self.push_free_narrow(cell);
                return None;
            }
            let new_cell_idx = self.narrow_slab.len() / NARROW_SLAB_CELL_BYTES;
            let needed = self.narrow_slab.len().saturating_add(NARROW_SLAB_CELL_BYTES);
            if needed > self.narrow_slab.capacity() {
                let extra = needed - self.narrow_slab.len();
                let rem_budget = self.payload_budget.saturating_sub(self.charged_backing_bytes());
                if extra > rem_budget {
                    return None;
                }
                self.narrow_slab.reserve_exact(extra);
            }
            let base = self.narrow_slab.len();
            self.narrow_slab.resize(base + NARROW_SLAB_CELL_BYTES, 0);
            if !write_row_words_into_bytes(&row, &mut self.narrow_slab[base..base + blen]) {
                self.narrow_slab.truncate(base);
                return None;
            }
            self.active_narrow_cells += 1;
            Some((false, blen, new_cell_idx as u32))
        } else {
            let need_now = |s: &Self| {
                let slot_meta = if s.free_wide_head == FREE_LIST_END {
                    core::mem::size_of::<WideSlot>()
                } else {
                    0
                };
                blen.saturating_add(slot_meta)
            };
            if blen > self.payload_budget {
                return None;
            }
            if self.charged_backing_bytes().saturating_add(need_now(self)) > self.payload_budget {
                self.reclaim_unused_backing_if_empty();
            }
            if need_now(self) > self.payload_budget {
                return None;
            }
            while self.charged_backing_bytes().saturating_add(need_now(self)) > self.payload_budget {
                if !self.evict_one_for_budget(target_set, protect_way) {
                    return None;
                }
            }
            if self.free_wide_head != FREE_LIST_END {
                let idx = self.free_wide_head;
                if let WideSlot::Free { next } = self.wide_pool[idx as usize] {
                    self.free_wide_head = next;
                }
                self.wide_pool[idx as usize] = WideSlot::Occupied(row);
                self.wide_bytes_used = self.wide_bytes_used.saturating_add(blen);
                Some((true, 0, idx))
            } else {
                if self.wide_pool.len() == self.wide_pool.capacity() {
                    self.wide_pool.reserve_exact(1);
                }
                let idx = self.wide_pool.len() as u32;
                self.wide_pool.push(WideSlot::Occupied(row));
                self.wide_bytes_used = self.wide_bytes_used.saturating_add(blen);
                Some((true, 0, idx))
            }
        }
    }
}

#[inline]
pub(super) fn hash_row_key(key: RowKey) -> (u64, u64) {
    let h1 = reference::tq4::splitmix64(
        key.row_idx ^ u64::from(key.table_id).wrapping_mul(KEY_MIX_TABLE_STRIDE),
    );
    let h2 = reference::tq4::splitmix64(h1 ^ (u64::from(key.table_id) << 48));
    (h1, h2)
}

#[inline]
pub(super) fn sketch_width_for_sets(sets_per_shard: usize) -> usize {
    sets_per_shard
        .saturating_mul(WTINYLFU_WAYS_PER_SET)
        .min(MAX_SKETCH_WIDTH)
        .next_power_of_two()
        .max(MIN_SKETCH_WIDTH)
}

#[inline]
pub(super) fn shard_fixed_meta_bytes(sets_per_shard: usize, sketch_width: usize) -> usize {
    core::mem::size_of::<Shard>()
        .saturating_add(sets_per_shard.saturating_mul(core::mem::size_of::<Set>()))
        .saturating_add(CMS_ROWS.saturating_mul(sketch_width / 2))
        .saturating_add(sketch_width / 8)
}

pub(super) fn write_row_words_into_bytes(rw: &RowWords, dst: &mut [u8]) -> bool {
    match rw {
        RowWords::B32(words) => {
            if dst.len() != words.len().saturating_mul(4) {
                return false;
            }
            for (chunk, &w) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
                *chunk = w.to_le_bytes();
            }
            true
        }
        RowWords::B16(words) => {
            if dst.len() != words.len().saturating_mul(2) {
                return false;
            }
            for (chunk, &w) in dst.as_chunks_mut::<2>().0.iter_mut().zip(words.iter()) {
                *chunk = w.to_le_bytes();
            }
            true
        }
    }
}

fn decode_packed_row_words(raw: &[u8], dt: Dtype) -> Option<RowWords> {
    match dt {
        Dtype::F32 if raw.len().is_multiple_of(4) => {
            let w: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
            Some(RowWords::B32(w.into_boxed_slice()))
        }
        Dtype::F16 | Dtype::BF16 if raw.len().is_multiple_of(2) => {
            let w: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
            Some(RowWords::B16(w.into_boxed_slice()))
        }
        _ => None,
    }
}
