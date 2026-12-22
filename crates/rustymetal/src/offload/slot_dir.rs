//! Deterministic 2Q-LRU [`MoeSlotDirectory`] with two-pass hit pinning, tick renumbering at
//! `u64::MAX`, `step_id` wrap-skip-0, and atomic two-phase `reserve` / `commit` / `rollback_misses`
//! (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.2).

#![deny(unsafe_code)]

use crate::Error;
use std::collections::BTreeMap;

/// Physical `(layer, expert)` identity for a cached MoE expert slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier {
    Free,
    Probation,
    Protected,
}

impl Tier {
    const fn rank(self) -> u8 {
        match self {
            Self::Free => 0,
            Self::Probation => 1,
            Self::Protected => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    key: Option<ExpertKey>,
    tier: Tier,
    last_touch_tick: u64,
    pinned_step: u64, // 0 = never pinned; active steps strictly in 1..=u64::MAX
}

/// Completed slot resolution mapping each requested expert to its physical slot index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotBatchResolution {
    pub slot_ids: Vec<usize>,
    pub misses_to_load: Vec<(ExpertKey, usize)>,
}

/// Two-phase reservation returned by [`MoeSlotDirectory::reserve_layer_batch`]; caller MUST finish
/// with [`MoeSlotDirectory::commit_loaded_slots`] after I/O succeeds or
/// [`MoeSlotDirectory::rollback_misses`] if I/O or arena mutation fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingSlotBatch {
    cur_step: u64,
    pub slot_ids: Vec<usize>,
    pub misses_to_load: Vec<(ExpertKey, usize)>,
}

impl PendingSlotBatch {
    /// Extract the corresponding [`SlotBatchResolution`].
    pub fn resolution(&self) -> SlotBatchResolution {
        SlotBatchResolution {
            slot_ids: self.slot_ids.clone(),
            misses_to_load: self.misses_to_load.clone(),
        }
    }
}

/// Error returned when a single step requires more distinct experts than the pool holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotPoolError {
    PoolExhaustedByActiveStep {
        requested_unique: usize,
        capacity: usize,
    },
}

impl core::fmt::Display for SlotPoolError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::PoolExhaustedByActiveStep {
                requested_unique,
                capacity,
            } => write!(
                f,
                "offload: pool exhausted by active step (requested_unique={requested_unique}, capacity={capacity})"
            ),
        }
    }
}

impl From<SlotPoolError> for Error {
    fn from(e: SlotPoolError) -> Self {
        Error::InvalidArgument(e.to_string())
    }
}

/// Read-only full-state snapshot of [`MoeSlotDirectory`] for determinism & lookahead invariance tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotDirSnapshot {
    pub tick: u64,
    pub step_id: u64,
    pub protected_cap: usize,
    pub protected_count: usize,
    pub index: BTreeMap<ExpertKey, usize>,
    /// Per-slot `(key, tier_rank, last_touch_tick, pinned_step)`.
    pub slots: Vec<(Option<ExpertKey>, u8, u64, u64)>,
}

/// Deterministic 2Q-LRU directory over `n_slots` physical expert slots.
pub struct MoeSlotDirectory {
    slots: Vec<SlotMeta>,
    index: BTreeMap<ExpertKey, usize>,
    tick: u64,
    step_id: u64,
    protected_cap: usize,
    protected_count: usize,
}

impl MoeSlotDirectory {
    pub fn new(n_slots: usize) -> Self {
        Self::with_initial_step_id(n_slots, 0)
    }

    pub fn with_initial_step_id(n_slots: usize, initial_step_id: u64) -> Self {
        let protected_cap = (n_slots * 3) / 4;
        Self {
            slots: vec![
                SlotMeta {
                    key: None,
                    tier: Tier::Free,
                    last_touch_tick: 0,
                    pinned_step: 0,
                };
                n_slots
            ],
            index: BTreeMap::new(),
            tick: 1,
            step_id: initial_step_id,
            protected_cap,
            protected_count: 0,
        }
    }

    /// Construct a directory starting at an explicit `initial_tick` (for `u64::MAX` wrap tests).
    pub fn with_initial_tick(n_slots: usize, initial_tick: u64) -> Self {
        let mut dir = Self::new(n_slots);
        dir.tick = initial_tick;
        dir
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn resident_count(&self) -> usize {
        self.index.len()
    }

    pub fn slot_of(&self, key: ExpertKey) -> Option<usize> {
        self.index.get(&key).copied()
    }

    pub fn is_protected(&self, key: ExpertKey) -> bool {
        self.index.get(&key).is_some_and(|&s| self.slots[s].tier == Tier::Protected)
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn step_id(&self) -> u64 {
        self.step_id
    }

    /// Capture a complete read-only snapshot of every slot, tier, tick, and index entry.
    pub fn snapshot(&self) -> SlotDirSnapshot {
        SlotDirSnapshot {
            tick: self.tick,
            step_id: self.step_id,
            protected_cap: self.protected_cap,
            protected_count: self.protected_count,
            index: self.index.clone(),
            slots: self
                .slots
                .iter()
                .map(|m| (m.key, m.tier.rank(), m.last_touch_tick, m.pinned_step))
                .collect(),
        }
    }

    #[inline]
    fn advance_step_id(&mut self) -> u64 {
        let next = self.step_id.wrapping_add(1);
        self.step_id = if next == 0 { 1 } else { next };
        self.step_id
    }

    /// Monotone tick increment; renumbers all occupied slots in `(tier, last_touch_tick, slot_id)`
    /// order if `self.tick == u64::MAX` so relative LRU order never saturates or wraps.
    fn bump_tick(&mut self) -> u64 {
        if self.tick == u64::MAX {
            let mut live: Vec<(u8, u64, usize)> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, m)| m.tier != Tier::Free)
                .map(|(idx, m)| (m.tier.rank(), m.last_touch_tick, idx))
                .collect();
            live.sort_unstable();
            let mut next_tick = 0_u64;
            for (_, _, idx) in live {
                next_tick += 1;
                self.slots[idx].last_touch_tick = next_tick;
            }
            self.tick = next_tick;
        }
        self.tick += 1;
        self.tick
    }

    /// Two-phase Phase 1: atomically validates capacity, pins/promotes all warm hits (Pass 1),
    /// and reserves victim slots for misses (Pass 2) WITHOUT inserting misses into `index` yet.
    pub fn reserve_layer_batch(
        &mut self,
        active_experts: &[ExpertKey],
    ) -> core::result::Result<PendingSlotBatch, SlotPoolError> {
        let mut unique_keys = active_experts.to_vec();
        unique_keys.sort();
        unique_keys.dedup();
        if unique_keys.len() > self.slots.len() {
            return Err(SlotPoolError::PoolExhaustedByActiveStep {
                requested_unique: unique_keys.len(),
                capacity: self.slots.len(),
            });
        }
        if active_experts.is_empty() {
            return Ok(PendingSlotBatch {
                cur_step: self.step_id,
                slot_ids: Vec::new(),
                misses_to_load: Vec::new(),
            });
        }

        let cur_step = self.advance_step_id();

        // Pass 1: Pin and promote all warm hits in `active_experts` BEFORE any eviction.
        for &ek in active_experts {
            if let Some(&slot) = self.index.get(&ek)
                && self.slots[slot].pinned_step != cur_step
            {
                let t = self.bump_tick();
                self.slots[slot].last_touch_tick = t;
                self.slots[slot].pinned_step = cur_step;
                if self.slots[slot].tier == Tier::Probation && self.protected_cap > 0 {
                    self.slots[slot].tier = Tier::Protected;
                    self.protected_count += 1;
                    self.demote_oldest_protected_if_over_cap(cur_step, slot);
                }
            }
        }

        // Pass 2: Reserve victims for misses without publishing them to `index` until commit.
        let mut slot_ids = Vec::with_capacity(active_experts.len());
        let mut misses_to_load = Vec::new();
        let mut reserved_misses: BTreeMap<ExpertKey, usize> = BTreeMap::new();
        for &ek in active_experts {
            if let Some(&slot) = self.index.get(&ek) {
                slot_ids.push(slot);
            } else if let Some(&slot) = reserved_misses.get(&ek) {
                slot_ids.push(slot);
            } else {
                let victim = self.pick_victim_slot(cur_step).ok_or(
                    SlotPoolError::PoolExhaustedByActiveStep {
                        requested_unique: unique_keys.len(),
                        capacity: self.slots.len(),
                    },
                )?;
                if let Some(old_key) = self.slots[victim].key.take() {
                    if self.slots[victim].tier == Tier::Protected {
                        self.protected_count = self.protected_count.saturating_sub(1);
                    }
                    self.index.remove(&old_key);
                }
                self.slots[victim] = SlotMeta {
                    key: None,
                    tier: Tier::Free,
                    last_touch_tick: 0,
                    pinned_step: cur_step,
                };
                reserved_misses.insert(ek, victim);
                misses_to_load.push((ek, victim));
                slot_ids.push(victim);
            }
        }

        Ok(PendingSlotBatch {
            cur_step,
            slot_ids,
            misses_to_load,
        })
    }

    /// Two-phase Phase 2 (success): publish loaded miss slots into `Probation` and `index`.
    pub fn commit_loaded_slots(&mut self, batch: PendingSlotBatch) {
        for (ek, slot) in batch.misses_to_load {
            let t = self.bump_tick();
            self.slots[slot] = SlotMeta {
                key: Some(ek),
                tier: Tier::Probation,
                last_touch_tick: t,
                pinned_step: batch.cur_step,
            };
            self.index.insert(ek, slot);
        }
    }

    /// Two-phase Phase 2 (error rollback): revert reserved/failed miss slots to `Free` and keep
    /// them absent from `index` so half-written bytes can never be served as a warm hit.
    pub fn rollback_misses(&mut self, batch: PendingSlotBatch) {
        for (ek, slot) in batch.misses_to_load {
            self.index.remove(&ek);
            if self.slots[slot].tier == Tier::Protected {
                self.protected_count = self.protected_count.saturating_sub(1);
            }
            self.slots[slot] = SlotMeta {
                key: None,
                tier: Tier::Free,
                last_touch_tick: 0,
                pinned_step: 0,
            };
        }
    }

    /// Single-step reserve + commit helper (when no fallible I/O runs in between).
    pub fn acquire_layer_batch(
        &mut self,
        active_experts: &[ExpertKey],
    ) -> core::result::Result<SlotBatchResolution, SlotPoolError> {
        let pending = self.reserve_layer_batch(active_experts)?;
        let res = pending.resolution();
        self.commit_loaded_slots(pending);
        Ok(res)
    }

    /// Clear all slot metadata and indices (used on `Decode -> Prefill` and mid-prefill errors).
    pub fn clear_all(&mut self) {
        self.slots.fill(SlotMeta {
            key: None,
            tier: Tier::Free,
            last_touch_tick: 0,
            pinned_step: 0,
        });
        self.index.clear();
        self.protected_count = 0;
    }

    /// Invalidate specific `(layer, expert)` keys, reverting their slots to `Free`.
    pub fn invalidate_keys(&mut self, keys: &[ExpertKey]) {
        for &ek in keys {
            if let Some(slot) = self.index.remove(&ek) {
                if self.slots[slot].tier == Tier::Protected {
                    self.protected_count = self.protected_count.saturating_sub(1);
                }
                self.slots[slot] = SlotMeta {
                    key: None,
                    tier: Tier::Free,
                    last_touch_tick: 0,
                    pinned_step: 0,
                };
            }
        }
    }

    /// Seed completed prefill banks (`bank0` / `bank1`) into `Probation` on `Prefill -> Decode`.
    /// Silently ignores any bank whose `num_experts > u16::MAX` or does not fit in `self.slots`.
    pub fn seed_prefill_banks(
        &mut self,
        bank0: Option<(u16, usize)>,
        bank1: Option<(u16, usize)>,
        num_experts: usize,
    ) {
        self.clear_all();
        if num_experts > usize::from(u16::MAX) {
            return;
        }
        for bank in [bank0, bank1].into_iter().flatten() {
            let (layer, base) = bank;
            if base.checked_add(num_experts).is_none_or(|end| end > self.slots.len()) {
                continue;
            }
            for e in 0..num_experts {
                let slot = base + e;
                let ek = ExpertKey {
                    layer,
                    expert: e as u16,
                };
                if let Some(old) = self.slots[slot].key.take() {
                    self.index.remove(&old);
                }
                let t = self.bump_tick();
                self.slots[slot] = SlotMeta {
                    key: Some(ek),
                    tier: Tier::Probation,
                    last_touch_tick: t,
                    pinned_step: 0,
                };
                self.index.insert(ek, slot);
            }
        }
    }

    fn demote_oldest_protected_if_over_cap(&mut self, cur_step: u64, just_promoted: usize) {
        while self.protected_count > self.protected_cap {
            let mut oldest_unpinned: Option<(usize, u64)> = None;
            let mut oldest_any: Option<(usize, u64)> = None;
            for (idx, m) in self.slots.iter().enumerate() {
                if m.tier == Tier::Protected && idx != just_promoted {
                    if oldest_any.is_none_or(|(_, bt)| m.last_touch_tick < bt) {
                        oldest_any = Some((idx, m.last_touch_tick));
                    }
                    if m.pinned_step != cur_step
                        && oldest_unpinned.is_none_or(|(_, bt)| m.last_touch_tick < bt)
                    {
                        oldest_unpinned = Some((idx, m.last_touch_tick));
                    }
                }
            }
            if let Some((idx, _)) = oldest_unpinned.or(oldest_any) {
                self.slots[idx].tier = Tier::Probation;
                self.protected_count = self.protected_count.saturating_sub(1);
            } else {
                break;
            }
        }
    }

    fn pick_victim_slot(&self, cur_step: u64) -> Option<usize> {
        if let Some((idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, m)| m.tier == Tier::Free && m.pinned_step != cur_step)
        {
            return Some(idx);
        }
        let mut best_prob: Option<(usize, u64)> = None;
        for (idx, m) in self.slots.iter().enumerate() {
            if m.tier == Tier::Probation
                && m.pinned_step != cur_step
                && best_prob.is_none_or(|(_, bt)| m.last_touch_tick < bt)
            {
                best_prob = Some((idx, m.last_touch_tick));
            }
        }
        if let Some((idx, _)) = best_prob {
            return Some(idx);
        }
        let mut best_prot: Option<(usize, u64)> = None;
        for (idx, m) in self.slots.iter().enumerate() {
            if m.pinned_step != cur_step && best_prot.is_none_or(|(_, bt)| m.last_touch_tick < bt) {
                best_prot = Some((idx, m.last_touch_tick));
            }
        }
        best_prot.map(|(idx, _)| idx)
    }
}
