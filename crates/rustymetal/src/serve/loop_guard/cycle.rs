//! Fixed-memory (`4 KiB`) SplitMix64 polynomial rolling suffix-hash cycle detector for
//! thought-channel token streams (`§B.2.2`).

/// Fixed ring capacity (in tokens) for the thought-channel cycle detector (`512 * 4 B = 2 KiB`).
pub const CYCLE_RING_CAP: usize = 512;
/// Maximum candidate cycle period `L` checked by the rolling suffix-hash detector.
pub const MAX_CYCLE_PERIOD: usize = 64;
/// Minimum standard cycle period `L` (`16..=64`).
pub const MIN_STD_CYCLE_PERIOD: usize = 16;
/// Minimum span (in tokens) required for short-period (`1..=15`) stutter detection.
pub const SHORT_CYCLE_MIN_SPAN: usize = 16;
/// Minimum repeat count required for short-period (`1..=15`) stutter detection.
pub const SHORT_CYCLE_MIN_REPEATS: usize = 4;

/// Power-of-two ring mask for [`CYCLE_RING_CAP`] (`512`).
const RING_MASK: usize = CYCLE_RING_CAP - 1;
/// Rolling prefix-hash ring size (`256 * 8 B = 2 KiB`; ring + hash = `4 KiB`).
/// Holds up to 255 prefix hashes, exceeding the maximum lookback span `2 * 64 = 128`.
const HASH_CAP: usize = 256;
const HASH_MASK: usize = HASH_CAP - 1;
/// Odd 64-bit polynomial rolling-hash multiplier (coprime to `2^64`).
const HASH_BASE: u64 = 0x517c_c1b7_2722_0a95;

const fn build_pow_table() -> [u64; MAX_CYCLE_PERIOD + 1] {
    let mut table = [0u64; MAX_CYCLE_PERIOD + 1];
    table[0] = 1;
    let mut i = 1;
    while i <= MAX_CYCLE_PERIOD {
        table[i] = table[i - 1].wrapping_mul(HASH_BASE);
        i += 1;
    }
    table
}

const POW: [u64; MAX_CYCLE_PERIOD + 1] = build_pow_table();

/// SplitMix64 mixer mapping a 32-bit token ID into a well-distributed 64-bit hash word.
#[inline]
fn mix64(tok: u32) -> u64 {
    let mut z = u64::from(tok).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Fixed-memory (`4 KiB`) SplitMix64 polynomial rolling suffix-hash cycle detector (§B.2.2).
///
/// Tracks the most recent `512` thought token IDs (`2 KiB`) and `256` rolling 64-bit prefix
/// hashes (`2 KiB`). Checks:
/// - short periods `L in 1..=15` requiring `>= 4` repeats and total span `>= 16` tokens;
/// - standard periods `L in 16..=31` requiring `3` contiguous repeats (`span >= 48`);
/// - long periods `L in 32..=64` requiring `2` contiguous repeats (`span >= 64`).
///
/// Every hash match is verified against raw `u32` token slices to eliminate collision false positives.
#[derive(Clone, Debug)]
pub struct CycleDetector {
    tokens: Vec<u32>,
    hashes: Vec<u64>,
    total: usize,
}

impl Default for CycleDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl CycleDetector {
    pub fn new() -> Self {
        Self {
            tokens: vec![0u32; CYCLE_RING_CAP],
            hashes: vec![0u64; HASH_CAP],
            total: 0,
        }
    }

    /// Clear ring state without reallocating.
    pub fn clear(&mut self) {
        self.total = 0;
        self.hashes[0] = 0;
    }

    /// Total thought tokens observed since creation or [`Self::clear`].
    pub fn total_tokens(&self) -> usize {
        self.total
    }

    /// Number of tokens currently retained in the ring (`<= 512`).
    pub fn ring_len(&self) -> usize {
        self.total.min(CYCLE_RING_CAP)
    }

    /// Required contiguous repeat count for candidate period `period`, or `None` if out of range.
    #[inline]
    pub fn min_repeats_for_period(period: usize) -> Option<usize> {
        match period {
            1..=15 => Some(SHORT_CYCLE_MIN_REPEATS.max(SHORT_CYCLE_MIN_SPAN.div_ceil(period))),
            16..=31 => Some(3),
            32..=64 => Some(2),
            _ => None,
        }
    }

    #[inline]
    fn range_hash(&self, start: usize, len: usize) -> u64 {
        let end = start + len;
        let h_end = self.hashes[end & HASH_MASK];
        let h_start = self.hashes[start & HASH_MASK];
        h_end.wrapping_sub(h_start.wrapping_mul(POW[len]))
    }

    #[inline]
    fn slices_equal(&self, a: usize, b: usize, len: usize) -> bool {
        for i in 0..len {
            if self.tokens[(a + i) & RING_MASK] != self.tokens[(b + i) & RING_MASK] {
                return false;
            }
        }
        true
    }

    /// Push one thought token ID and check whether a confirmed suffix cycle now ends at this token.
    /// Returns `Some((period, repeats))` for the smallest confirmed period `L in 1..=64`.
    pub fn push(&mut self, token: u32) -> Option<(usize, usize)> {
        let prev_hash = self.hashes[self.total & HASH_MASK];
        self.tokens[self.total & RING_MASK] = token;
        self.total += 1;
        self.hashes[self.total & HASH_MASK] = prev_hash.wrapping_mul(HASH_BASE).wrapping_add(mix64(token));
        self.detect_suffix_cycle()
    }

    /// Inspect the current suffix for a confirmed repeating cycle across `L in 1..=64`.
    pub fn detect_suffix_cycle(&self) -> Option<(usize, usize)> {
        let end = self.total;
        if end < SHORT_CYCLE_MIN_SPAN {
            return None;
        }
        for period in 1..=MAX_CYCLE_PERIOD {
            let Some(min_repeats) = Self::min_repeats_for_period(period) else {
                continue;
            };
            let span = period * min_repeats;
            if end < span {
                continue;
            }
            let ref_start = end - period;
            let ref_hash = self.range_hash(ref_start, period);
            let mut hash_match = true;
            for k in 2..=min_repeats {
                if self.range_hash(end - k * period, period) != ref_hash {
                    hash_match = false;
                    break;
                }
            }
            if !hash_match {
                continue;
            }
            // Exact raw `u32` slice verification eliminates 100% of hash-collision false positives.
            let mut exact = true;
            for k in 2..=min_repeats {
                if !self.slices_equal(end - k * period, ref_start, period) {
                    exact = false;
                    break;
                }
            }
            if exact {
                return Some((period, min_repeats));
            }
        }
        None
    }

    #[cfg(test)]
    pub(super) fn hash_at_for_test(&self, pos: usize) -> u64 {
        self.hashes[pos & HASH_MASK]
    }

    #[cfg(test)]
    pub(super) fn set_hash_at_for_test(&mut self, pos: usize, val: u64) {
        self.hashes[pos & HASH_MASK] = val;
    }

    #[cfg(test)]
    pub(super) fn range_hash_for_test(&self, start: usize, len: usize) -> u64 {
        self.range_hash(start, len)
    }

    #[cfg(test)]
    pub(super) fn pow_for_test(len: usize) -> u64 {
        POW[len]
    }
}

/// Independent thought-cycle observation without serving phase changes.
pub struct ThoughtCycleObserver {
    cycle: CycleDetector,
    max_new: usize,
    thought_tokens: usize,
}

impl ThoughtCycleObserver {
    pub fn new(max_new: usize) -> Self {
        Self { cycle: CycleDetector::new(), max_new, thought_tokens: 0 }
    }

    /// Observe a sampled action using the decoder state on each side of the action.
    pub fn on_token(
        &mut self, token: u32, was_thought: bool, in_thought: bool,
    ) -> Option<super::LoopGuardTrigger> {
        if in_thought && was_thought {
            self.thought_tokens += 1;
        }
        self.cycle.observe_sample(token, was_thought, in_thought, self.max_new)
            .map(|(period, repeats)| super::LoopGuardTrigger::ThoughtCycle { period, repeats })
    }

    pub fn thought_tokens(&self) -> usize {
        self.thought_tokens
    }
}

impl CycleDetector {
    pub(super) fn observe_sample(
        &mut self, token: u32, was_thought: bool, in_thought: bool, max_new: usize,
    ) -> Option<(usize, usize)> {
        if !in_thought {
            return None;
        }
        if !was_thought {
            self.clear();
            return None;
        }
        if max_new < super::MIN_MAX_NEW_FOR_CLOSE {
            return None;
        }
        self.push(token)
    }
}
