//! Bounded scan-resistant Segmented 2Q-LRU row cache storing decoded PLE/Engram rows in the
//! active model dtype (`F32`, `F16`, or `BF16`) via `reference::dtype::Dtype::store`.

#![deny(unsafe_code)]

use crate::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;

/// Default host 2Q row-cache capacity (`128 MiB`).
pub const DEFAULT_PLE_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Unique row identifier `(table_id, row_idx)` sorted in LBA-monotone order per table.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowKey {
    pub table_id: u16,
    pub row_idx: u64,
}

/// Cached row bits stored in the active model's float dtype (`F32`, `F16`, or `BF16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowWords {
    B32(Box<[u32]>),
    B16(Box<[u16]>),
}

impl RowWords {
    /// Convert `f32` row values into `dt` bits via `reference::dtype::Dtype::store` (`0-ULP`).
    pub fn from_f32_slice(vals: &[f32], dt: Dtype) -> Result<Self> {
        match dt {
            Dtype::F32 => {
                let rdt = reference::dtype::Dtype::F32;
                Ok(Self::B32(vals.iter().map(|&v| rdt.store(v)).collect::<Vec<_>>().into_boxed_slice()))
            }
            Dtype::F16 | Dtype::BF16 => {
                let rdt = if dt == Dtype::F16 { reference::dtype::Dtype::F16 } else { reference::dtype::Dtype::BF16 };
                Ok(Self::B16(vals.iter().map(|&v| rdt.store(v) as u16).collect::<Vec<_>>().into_boxed_slice()))
            }
            Dtype::U32 => Err(Error::InvalidArgument("PleRowCache2Q requires float dtype, got U32".into())),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self { Self::B32(w) => w.len() * 4, Self::B16(w) => w.len() * 2 }
    }

    pub fn cols(&self) -> usize {
        match self { Self::B32(w) => w.len(), Self::B16(w) => w.len() }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Tier { Probation = 0, Protected = 1 }

struct Entry { row: RowWords, tier: Tier, tick: u64 }

/// Deterministic scan-resistant 2Q-LRU row cache (75% Protected / 25% Probation).
pub struct PleRowCache2Q {
    cap_bytes: usize,
    protected_cap_bytes: usize,
    bytes_used: usize,
    protected_bytes: usize,
    dt: Dtype,
    tick: u64,
    hits: u64,
    misses: u64,
    entries: BTreeMap<RowKey, Entry>,
    order: BTreeMap<(Tier, u64, RowKey), ()>,
}

impl PleRowCache2Q {
    pub fn new(cap_bytes: usize, dt: Dtype) -> Result<Self> {
        if !dt.is_float() {
            return Err(Error::InvalidArgument(format!("PleRowCache2Q requires float dtype, got {dt:?}")));
        }
        Ok(Self {
            cap_bytes,
            protected_cap_bytes: (cap_bytes / 4) * 3 + ((cap_bytes % 4) * 3) / 4,
            bytes_used: 0, protected_bytes: 0, dt, tick: 0, hits: 0, misses: 0,
            entries: BTreeMap::new(), order: BTreeMap::new(),
        })
    }

    pub const fn dtype(&self) -> Dtype { self.dt }
    pub const fn cap_bytes(&self) -> usize { self.cap_bytes }
    pub const fn bytes_used(&self) -> usize { self.bytes_used }
    pub const fn protected_bytes(&self) -> usize { self.protected_bytes }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub const fn hits(&self) -> u64 { self.hits }
    pub const fn misses(&self) -> u64 { self.misses }
    pub fn contains_key(&self, key: &RowKey) -> bool { self.entries.contains_key(key) }
    pub fn peek(&self, key: &RowKey) -> Option<&RowWords> { self.entries.get(key).map(|e| &e.row) }

    /// Evict `key` from the 2Q cache if present, updating `bytes_used` and `protected_bytes`.
    pub fn invalidate(&mut self, key: RowKey) -> bool {
        let Some(removed) = self.entries.remove(&key) else {
            return false;
        };
        self.order.remove(&(removed.tier, removed.tick, key));
        let blen = removed.row.byte_len();
        self.bytes_used = self.bytes_used.saturating_sub(blen);
        if removed.tier == Tier::Protected {
            self.protected_bytes = self.protected_bytes.saturating_sub(blen);
        }
        true
    }

    fn next_tick(&mut self) -> u64 {
        if self.tick == u64::MAX {
            let ordered: Vec<(Tier, u64, RowKey)> = self.order.keys().copied().collect();
            self.order.clear();
            let mut next = 1u64;
            for (tier, _, k) in ordered {
                if let Some(e) = self.entries.get_mut(&k) {
                    e.tick = next;
                    self.order.insert((tier, next, k), ());
                    next += 1;
                }
            }
            self.tick = next;
            return next;
        }
        self.tick += 1;
        self.tick
    }

    /// Look up `key`, promoting `Probation -> Protected` on hit and keeping `bytes_used <= cap`.
    pub fn get(&mut self, key: RowKey) -> Option<&RowWords> {
        if !self.entries.contains_key(&key) {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        self.hits = self.hits.saturating_add(1);
        let t = self.next_tick();
        let e0 = self.entries.get(&key)?;
        let (old_tier, old_tick, byte_len) = (e0.tier, e0.tick, e0.row.byte_len());
        self.order.remove(&(old_tier, old_tick, key));
        let new_tier = if old_tier == Tier::Probation && byte_len <= self.protected_cap_bytes {
            self.protected_bytes = self.protected_bytes.saturating_add(byte_len);
            Tier::Protected
        } else {
            old_tier
        };
        if let Some(e) = self.entries.get_mut(&key) {
            e.tier = new_tier;
            e.tick = t;
            self.order.insert((new_tier, t, key), ());
        }
        while self.protected_bytes > self.protected_cap_bytes {
            let (lo, hi) = (RowKey { table_id: 0, row_idx: 0 }, RowKey { table_id: u16::MAX, row_idx: u64::MAX });
            let victim = self.order.range((Tier::Protected, 0, lo)..=(Tier::Protected, u64::MAX, hi)).map(|(&ord, _)| ord).find(|&(_, _, k)| k != key);
            let Some((_, vtick, vk)) = victim else { break };
            self.order.remove(&(Tier::Protected, vtick, vk));
            if let Some(ve) = self.entries.get_mut(&vk) {
                self.protected_bytes = self.protected_bytes.saturating_sub(ve.row.byte_len());
                ve.tier = Tier::Probation;
                self.order.insert((Tier::Probation, vtick, vk), ());
            }
        }
        self.entries.get(&key).map(|e| &e.row)
    }

    /// Insert decoded cold misses in deterministic sorted `RowKey` order into `Probation`.
    pub fn insert_sorted_misses(&mut self, misses: impl IntoIterator<Item = (RowKey, RowWords)>) {
        for (key, row) in misses {
            let blen = row.byte_len();
            if blen == 0 || blen > self.cap_bytes || self.entries.contains_key(&key) { continue; }
            while self.bytes_used.saturating_add(blen) > self.cap_bytes {
                let Some((&(vtier, vtick, vk), _)) = self.order.iter().next() else { break };
                self.order.remove(&(vtier, vtick, vk));
                if let Some(removed) = self.entries.remove(&vk) {
                    let rlen = removed.row.byte_len();
                    self.bytes_used = self.bytes_used.saturating_sub(rlen);
                    if vtier == Tier::Protected { self.protected_bytes = self.protected_bytes.saturating_sub(rlen); }
                }
            }
            let t = self.next_tick();
            self.bytes_used = self.bytes_used.saturating_add(blen);
            self.entries.insert(key, Entry { row, tier: Tier::Probation, tick: t });
            self.order.insert((Tier::Probation, t, key), ());
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_step_array(
    cache: &mut PleRowCache2Q,
    fresh: &BTreeMap<RowKey, RowWords>,
    saved_hits: &BTreeMap<RowKey, RowWords>,
    submitted_damps: &BTreeMap<RowKey, Option<f32>>,
    plan: &[(u16, Option<u64>, usize)],
    plan_elems: usize,
    shape: &[usize],
    dev: Device,
) -> Result<Array> {
    let total_elems = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::InvalidArgument("offload: ple_store output shape overflow".into()))?;
    if total_elems != plan_elems {
        return Err(Error::InvalidArgument(format!(
            "offload: ple_store output shape {shape:?} ({total_elems} elems) != planned {plan_elems}"
        )));
    }
    match cache.dtype() {
        Dtype::F32 => {
            let (mut out, mut off) = (vec![0.0f32; total_elems], 0usize);
            for &(tid, opt_row, seg_cols) in plan {
                let dst_seg = out
                    .get_mut(off..off.saturating_add(seg_cols))
                    .ok_or_else(|| Error::Internal("offload: ple_store F32 segment out of bounds".into()))?;
                if let Some(r_idx) = opt_row {
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    if submitted_damps.get(&rk).copied().flatten() == Some(0.0) {
                        off += seg_cols;
                        continue;
                    }
                    let rw = if let Some(hit) = saved_hits.get(&rk) {
                        Some(hit)
                    } else if cache.contains_key(&rk) {
                        cache.get(rk)
                    } else {
                        fresh.get(&rk)
                    }
                    .ok_or_else(|| Error::Internal("offload: missing decoded F32 PLE row".into()))?;
                    let RowWords::B32(words) = rw else {
                        return Err(Error::Internal("offload: mismatched cache dtype".into()));
                    };
                    if words.len() != seg_cols {
                        return Err(Error::Internal(format!(
                            "offload: cached F32 row width {} != {seg_cols}",
                            words.len()
                        )));
                    }
                    for (dst, &w) in dst_seg.iter_mut().zip(words.iter()) {
                        *dst = f32::from_bits(w);
                    }
                }
                off += seg_cols;
            }
            Array::from_slice(&out, shape, dev)
        }
        dt @ (Dtype::F16 | Dtype::BF16) => {
            let (mut out, mut off) = (vec![0u16; total_elems], 0usize);
            for &(tid, opt_row, seg_cols) in plan {
                let dst_seg = out
                    .get_mut(off..off.saturating_add(seg_cols))
                    .ok_or_else(|| Error::Internal("offload: ple_store 16-bit segment out of bounds".into()))?;
                if let Some(r_idx) = opt_row {
                    let rk = RowKey { table_id: tid, row_idx: r_idx };
                    if submitted_damps.get(&rk).copied().flatten() == Some(0.0) {
                        off += seg_cols;
                        continue;
                    }
                    let rw = if let Some(hit) = saved_hits.get(&rk) {
                        Some(hit)
                    } else if cache.contains_key(&rk) {
                        cache.get(rk)
                    } else {
                        fresh.get(&rk)
                    }
                    .ok_or_else(|| Error::Internal("offload: missing decoded 16-bit PLE row".into()))?;
                    let RowWords::B16(words) = rw else {
                        return Err(Error::Internal("offload: mismatched cache dtype".into()));
                    };
                    if words.len() != seg_cols {
                        return Err(Error::Internal(format!(
                            "offload: cached 16-bit row width {} != {seg_cols}",
                            words.len()
                        )));
                    }
                    dst_seg.copy_from_slice(words);
                }
                off += seg_cols;
            }
            Array::from_bits16(&out, shape, dt, dev)
        }
        Dtype::U32 => Err(Error::InvalidArgument("PLE gather requires float dtype".into())),
    }
}
