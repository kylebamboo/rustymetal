//! 64-shard, 16-way set-associative W-TinyLFU host row cache (`ShardedRowCache`) storing
//! decoded PLE/Engram rows in the active float dtype (`F32`, `F16`, or `BF16`).

#![deny(unsafe_code)]

use super::cache_2q::{RowKey, RowWords};
#[cfg(test)]
use super::wtinylfu_shard::ShardPolicySnapshot;
use super::wtinylfu_shard::{
    PROTECTED_MAX_WAYS, Set, Shard, TIER_PROBATION, TIER_PROTECTED, TIER_WINDOW, WayMeta,
    hash_row_key, shard_fixed_meta_bytes, sketch_width_for_sets,
};
use crate::{Dtype, Error, Result};

/// Fixed shard count (`64 = 2^6`) selected by 6 independent hash bits.
pub const WTINYLFU_SHARDS: usize = 64;
/// Fixed associativity per set (`1` Window way + `15` Main SLRU ways).
pub const WTINYLFU_WAYS_PER_SET: usize = 16;
/// Fixed narrow slab cell size in bytes (`256 B`).
pub const NARROW_SLAB_CELL_BYTES: usize = 256;

/// 64-shard, 16-way set-associative W-TinyLFU row cache.
pub struct ShardedRowCache {
    budget_bytes: usize,
    dt: Dtype,
    sets_per_shard: usize,
    shards: Vec<Shard>,
    hits: u64,
    misses: u64,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CachePolicySnapshot {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) bytes_used: usize,
    pub(crate) live_entries: usize,
    pub(crate) shards: Vec<ShardPolicySnapshot>,
}

impl ShardedRowCache {
    /// Minimum positive byte budget required to instantiate the 64-shard 1-set W-TinyLFU geometry.
    pub fn min_active_budget_bytes() -> usize {
        let one_set_meta = shard_fixed_meta_bytes(1, sketch_width_for_sets(1));
        let per_shard = one_set_meta.saturating_add(WTINYLFU_WAYS_PER_SET * NARROW_SLAB_CELL_BYTES);
        per_shard.saturating_mul(WTINYLFU_SHARDS)
    }

    /// Construct a 64-shard W-TinyLFU cache strictly bounded by `budget_bytes`.
    ///
    /// At `budget_bytes == 0` (or below [`Self::min_active_budget_bytes`]), returns an empty
    /// disabled cache with `shards: Vec::new()` (`0 B` heap allocated).
    pub fn with_budget_bytes(budget_bytes: usize, dt: Dtype) -> Result<Self> {
        if !dt.is_float() {
            return Err(Error::InvalidArgument(format!(
                "ShardedRowCache requires float dtype, got {dt:?}"
            )));
        }
        if budget_bytes == 0 {
            return Ok(Self {
                budget_bytes: 0,
                dt,
                sets_per_shard: 0,
                shards: Vec::new(),
                hits: 0,
                misses: 0,
            });
        }
        let budget_per_shard = budget_bytes / WTINYLFU_SHARDS;
        let per_set_target =
            core::mem::size_of::<Set>() + WTINYLFU_WAYS_PER_SET * NARROW_SLAB_CELL_BYTES;
        let mut sets_per_shard = budget_per_shard / per_set_target;
        while sets_per_shard > 0 {
            let fixed = shard_fixed_meta_bytes(sets_per_shard, sketch_width_for_sets(sets_per_shard));
            let min_payload =
                sets_per_shard.saturating_mul(WTINYLFU_WAYS_PER_SET * NARROW_SLAB_CELL_BYTES);
            if fixed.saturating_add(min_payload) <= budget_per_shard {
                break;
            }
            sets_per_shard -= 1;
        }
        if sets_per_shard == 0 {
            return Ok(Self {
                budget_bytes,
                dt,
                sets_per_shard: 0,
                shards: Vec::new(),
                hits: 0,
                misses: 0,
            });
        }
        let mut shards = Vec::new();
        shards.reserve_exact(WTINYLFU_SHARDS);
        for _ in 0..WTINYLFU_SHARDS {
            let Some(shard) = Shard::new(sets_per_shard, budget_per_shard) else {
                return Ok(Self {
                    budget_bytes,
                    dt,
                    sets_per_shard: 0,
                    shards: Vec::new(),
                    hits: 0,
                    misses: 0,
                });
            };
            shards.push(shard);
        }
        Ok(Self { budget_bytes, dt, sets_per_shard, shards, hits: 0, misses: 0 })
    }

    pub const fn dtype(&self) -> Dtype {
        self.dt
    }

    pub const fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub const fn sets_per_shard(&self) -> usize {
        self.sets_per_shard
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub const fn hits(&self) -> u64 {
        self.hits
    }

    pub const fn misses(&self) -> u64 {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.live_entries).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes_used(&self) -> usize {
        self.shards.iter().map(Shard::active_payload_bytes).sum()
    }

    pub fn total_footprint_bytes(&self) -> usize {
        self.shards.iter().map(Shard::total_footprint_bytes).sum()
    }

    #[cfg(test)]
    pub(crate) fn policy_snapshot_for_test(&self) -> CachePolicySnapshot {
        CachePolicySnapshot {
            hits: self.hits,
            misses: self.misses,
            bytes_used: self.bytes_used(),
            live_entries: self.len(),
            shards: self
                .shards
                .iter()
                .map(Shard::policy_snapshot_for_test)
                .collect(),
        }
    }

    /// Deterministic `(shard_idx, set_idx)` location for `key` (useful for same-set eviction tests).
    pub fn key_location(&self, key: RowKey) -> Option<(usize, usize)> {
        if self.shards.is_empty() {
            return None;
        }
        let (h1, h2) = hash_row_key(key);
        let shard_idx = (h1 as usize) & (WTINYLFU_SHARDS - 1);
        let set_idx = self.shards[shard_idx].set_index(h2);
        Some((shard_idx, set_idx))
    }

    pub fn contains_key(&self, key: &RowKey) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let (h1, h2) = hash_row_key(*key);
        let shard = &self.shards[(h1 as usize) & (WTINYLFU_SHARDS - 1)];
        let set_idx = shard.set_index(h2);
        shard.sets[set_idx].find(*key).is_some()
    }

    /// Read-only peek without mutating recency, sketch counters, or hit/miss stats.
    pub fn peek(&self, key: &RowKey) -> Option<RowWords> {
        if self.shards.is_empty() {
            return None;
        }
        let (h1, h2) = hash_row_key(*key);
        let shard = &self.shards[(h1 as usize) & (WTINYLFU_SHARDS - 1)];
        let set_idx = shard.set_index(h2);
        let way_idx = shard.sets[set_idx].find(*key)?;
        shard.read_way_words(shard.sets[set_idx].ways[way_idx], self.dt)
    }

    /// Copy a resident row's packed bytes into `dst` without allocating or mutating recency,
    /// sketch counters, or hit/miss stats.
    pub fn peek_into_bytes(&self, key: RowKey, dst: &mut [u8]) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let (h1, h2) = hash_row_key(key);
        let shard = &self.shards[(h1 as usize) & (WTINYLFU_SHARDS - 1)];
        let set_idx = shard.set_index(h2);
        let Some(way_idx) = shard.sets[set_idx].find(key) else {
            return false;
        };
        shard.copy_way_into_bytes(shard.sets[set_idx].ways[way_idx], dst)
    }

    /// Commit a previously peeked cache hit (updates sketch, recency, tier, and hit counter).
    pub fn record_hit(&mut self, key: RowKey) -> bool {
        self.lookup_and_promote(key).is_some()
    }

    /// Commit staged cache misses to the miss counter (for disabled or post-publish accounting).
    pub fn record_misses_count(&mut self, count: u64) {
        self.misses = self.misses.saturating_add(count);
    }

    /// Copy a resident row's packed bytes into `dst` without allocating, updating W-TinyLFU recency.
    pub fn get_into_bytes(&mut self, key: RowKey, dst: &mut [u8]) -> bool {
        let Some((shard_idx, set_idx, way_idx)) = self.lookup_and_promote(key) else {
            return false;
        };
        let way = self.shards[shard_idx].sets[set_idx].ways[way_idx];
        self.shards[shard_idx].copy_way_into_bytes(way, dst)
    }

    /// Look up `key`, promoting `Probation -> Protected` and updating frequency/recency on hit.
    pub fn get(&mut self, key: RowKey) -> Option<RowWords> {
        let (shard_idx, set_idx, way_idx) = self.lookup_and_promote(key)?;
        let way = self.shards[shard_idx].sets[set_idx].ways[way_idx];
        self.shards[shard_idx].read_way_words(way, self.dt)
    }

    fn lookup_and_promote(&mut self, key: RowKey) -> Option<(usize, usize, usize)> {
        if self.shards.is_empty() {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        let (h1, h2) = hash_row_key(key);
        let shard_idx = (h1 as usize) & (WTINYLFU_SHARDS - 1);
        let shard = &mut self.shards[shard_idx];
        shard.sketch.record(h1);
        let set_idx = shard.set_index(h2);
        let Some(way_idx) = shard.sets[set_idx].find(key) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        self.hits = self.hits.saturating_add(1);
        let set = &mut shard.sets[set_idx];
        if set.ways[way_idx].tier() == TIER_PROBATION {
            if set.count_tier(TIER_PROTECTED) >= PROTECTED_MAX_WAYS
                && let Some(demote) = set.lru_in_tier(TIER_PROTECTED, Some(way_idx))
            {
                set.ways[demote].set_tier(TIER_PROBATION);
            }
            set.ways[way_idx].set_tier(TIER_PROTECTED);
        }
        set.touch_mru(way_idx);
        Some((shard_idx, set_idx, way_idx))
    }

    /// Evict `key` if present, reclaiming its narrow cell or wide entry immediately.
    pub fn invalidate(&mut self, key: RowKey) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let (h1, h2) = hash_row_key(key);
        let shard = &mut self.shards[(h1 as usize) & (WTINYLFU_SHARDS - 1)];
        let set_idx = shard.set_index(h2);
        let Some(way_idx) = shard.sets[set_idx].find(key) else {
            return false;
        };
        let old = core::mem::take(&mut shard.sets[set_idx].ways[way_idx]);
        shard.free_way_storage(old);
        true
    }

    /// Commit decoded misses in deterministic sorted `RowKey` order through W-TinyLFU admission.
    pub fn insert_sorted_misses(&mut self, misses: impl IntoIterator<Item = (RowKey, RowWords)>) {
        if self.shards.is_empty() {
            return;
        }
        for (key, row) in misses {
            self.insert_one(key, row);
        }
    }

    fn insert_one(&mut self, key: RowKey, row: RowWords) {
        let (h1, h2) = hash_row_key(key);
        let shard = &mut self.shards[(h1 as usize) & (WTINYLFU_SHARDS - 1)];
        shard.sketch.record(h1);
        let set_idx = shard.set_index(h2);
        if let Some(existing) = shard.sets[set_idx].find(key) {
            shard.sets[set_idx].touch_mru(existing);
            return;
        }
        let Some((is_wide, narrow_len, slot_idx)) = shard.store_row_payload(row, set_idx, None)
        else {
            return;
        };
        let new_way = WayMeta::pack(key, TIER_WINDOW, is_wide, narrow_len, 0, slot_idx);
        let cur_win = shard.sets[set_idx].lru_in_tier(TIER_WINDOW, None);
        let empty_way = shard.sets[set_idx].ways.iter().position(|w| w.is_empty());

        match (cur_win, empty_way) {
            (None, Some(slot)) => {
                shard.sets[set_idx].ways[slot] = new_way;
                shard.live_entries += 1;
                shard.sets[set_idx].touch_mru(slot);
            }
            (Some(win_idx), Some(slot)) => {
                let mut displaced = shard.sets[set_idx].ways[win_idx];
                displaced.set_tier(TIER_PROBATION);
                shard.sets[set_idx].ways[slot] = displaced;
                shard.sets[set_idx].ways[win_idx] = new_way;
                shard.live_entries += 1;
                shard.sets[set_idx].touch_mru(win_idx);
            }
            (Some(win_idx), None) => {
                let displaced = shard.sets[set_idx].ways[win_idx];
                let victim_idx = shard.sets[set_idx]
                    .lru_in_tier(TIER_PROBATION, Some(win_idx))
                    .or_else(|| shard.sets[set_idx].lru_in_tier(TIER_PROTECTED, Some(win_idx)));
                shard.sets[set_idx].ways[win_idx] = new_way;
                shard.live_entries += 1;
                shard.sets[set_idx].touch_mru(win_idx);
                if let Some(v_idx) = victim_idx {
                    let victim = shard.sets[set_idx].ways[v_idx];
                    let cand_key = RowKey { table_id: displaced.table_id, row_idx: displaced.row_idx };
                    let vic_key = RowKey { table_id: victim.table_id, row_idx: victim.row_idx };
                    let cand_freq = shard.sketch.estimate(hash_row_key(cand_key).0);
                    let vic_freq = shard.sketch.estimate(hash_row_key(vic_key).0);
                    if cand_freq > vic_freq {
                        let mut promoted = displaced;
                        promoted.set_tier(TIER_PROBATION);
                        shard.sets[set_idx].ways[v_idx] = promoted;
                        shard.free_way_storage(victim);
                    } else {
                        shard.free_way_storage(displaced);
                    }
                } else {
                    shard.free_way_storage(displaced);
                }
            }
            (None, None) => {
                let victim_idx = shard.sets[set_idx]
                    .lru_in_tier(TIER_PROBATION, None)
                    .or_else(|| shard.sets[set_idx].lru_in_tier(TIER_PROTECTED, None));
                if let Some(v_idx) = victim_idx {
                    let victim = shard.sets[set_idx].ways[v_idx];
                    shard.sets[set_idx].ways[v_idx] = new_way;
                    shard.live_entries += 1;
                    shard.free_way_storage(victim);
                    shard.sets[set_idx].touch_mru(v_idx);
                } else {
                    shard.free_way_storage(new_way);
                }
            }
        }
    }
}
