use super::DyadicRope;
use reference::ops::{add, div, fma, mul, sub};
use reference::tq4::{BLOCK, SEAL_ROWS, h64_forward, splitmix64};
use std::collections::VecDeque;
use std::mem::size_of;

pub(super) const MAX_RECENT_BLOCKS: usize = 128;

/// A head-major table of packed block signs. Growth preserves each head's contiguous row.
pub(super) struct SignSketchTable {
    words: Vec<u32>,
    heads: usize,
    words_per_head: usize,
    blocks: usize,
    capacity: usize,
}

impl SignSketchTable {
    pub fn new(heads: usize, dim: usize) -> Self {
        Self { words: Vec::new(), heads, words_per_head: dim.div_ceil(32), blocks: 0, capacity: 0 }
    }

    pub(super) fn from_head_words(
        heads: usize,
        dim: usize,
        blocks: usize,
        per_head: &[Vec<u32>],
    ) -> crate::Result<Self> {
        let wph = dim.div_ceil(32);
        let expected = blocks.saturating_mul(wph);
        if per_head.len() != heads || per_head.iter().any(|w| w.len() != expected) {
            return Err(crate::Error::Format("dyadic sketch table geometry mismatch".into()));
        }
        let capacity = blocks.max(1);
        let stride = capacity * wph;
        let mut words = vec![0u32; heads * stride];
        for (h, src) in per_head.iter().enumerate() {
            words[h * stride..h * stride + expected].copy_from_slice(src);
        }
        Ok(Self { words, heads, words_per_head: wph, blocks, capacity })
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    pub fn append(&mut self, block: &[u32]) {
        debug_assert_eq!(block.len(), self.heads * self.words_per_head);
        if self.blocks == self.capacity {
            let capacity = (self.capacity * 2).max(1);
            let stride = capacity * self.words_per_head;
            let mut words = vec![0; self.heads * stride];
            for (head, row) in words.chunks_exact_mut(stride).enumerate() {
                let old = self.head_words(head);
                row[..old.len()].copy_from_slice(old);
            }
            self.words = words;
            self.capacity = capacity;
        }
        let stride = self.capacity * self.words_per_head;
        let start = self.blocks * self.words_per_head;
        for (row, sketch) in self.words.chunks_exact_mut(stride).zip(block.chunks_exact(self.words_per_head)) {
            row[start..start + self.words_per_head].copy_from_slice(sketch);
        }
        self.blocks += 1;
    }

    pub fn head_words(&self, head: usize) -> &[u32] {
        let start = head * self.capacity * self.words_per_head;
        &self.words[start..start + self.blocks * self.words_per_head]
    }

    pub fn get(&self, block: usize, head: usize) -> &[u32] {
        let start = block * self.words_per_head;
        &self.head_words(head)[start..start + self.words_per_head]
    }

    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u32>()
    }
}

pub(super) fn sketch(rope: &DyadicRope, row: &[f32]) -> Vec<u32> {
    let mut projected = row.to_vec();
    for (a, b, theta) in rope.pairs() {
        if mul(theta, (SEAL_ROWS - 1) as f32) >= std::f32::consts::FRAC_PI_2 {
            projected[a] = 0.0;
            projected[b] = 0.0;
        }
    }
    sign_words(&projected)
}

pub(super) fn sign_words(row: &[f32]) -> Vec<u32> {
    walsh(row)
        .chunks(32)
        .map(|word| {
            word.iter().enumerate().fold(0, |acc, (bit, &x)| {
                acc | (u32::from(x.is_finite() && x >= 0.0) << bit)
            })
        })
        .collect()
}

pub(in crate::kvcache::tq4) fn walsh(row: &[f32]) -> Vec<f32> {
    let mut transformed = Vec::with_capacity(row.len());
    for (group, chunk) in row.chunks(BLOCK).enumerate() {
        let mut padded = [0.0; BLOCK];
        padded[..chunk.len()].copy_from_slice(chunk);
        let h = h64_forward(&padded, splitmix64(group as u64));
        transformed.extend_from_slice(&h[..chunk.len()]);
    }
    let groups = row.len() / BLOCK;
    if groups.is_power_of_two() {
        for stage in 0..groups.ilog2() {
            let span = BLOCK << stage;
            for pair in transformed.chunks_exact_mut(2 * span) {
                let (low, high) = pair.split_at_mut(span);
                for (a, b) in low.iter_mut().zip(high) {
                    (*a, *b) = (add(*a, *b), sub(*a, *b));
                }
            }
        }
    }
    transformed
}

#[derive(Default)]
pub(super) struct LruRouteState {
    // Least recently selected first. pi estimates the previous selections' hit rate.
    recent: VecDeque<usize>,
    pi: f32,
}

impl LruRouteState {
    pub fn select(
        &self,
        table: &SignSketchTable,
        head: usize,
        queries: &[Vec<u32>],
        dim: usize,
        top_k: usize,
    ) -> Vec<usize> {
        let blocks = table.blocks();
        let k = top_k.min(blocks);
        if k == 0 || k == blocks {
            return (0..k).collect();
        }
        let lambda = mul(dim as f32, mul(0.25, sub(1.0, self.pi)));
        let mut scores: Vec<_> = (0..blocks)
            .map(|block| {
                let key = table.get(block, head);
                let distance = queries
                    .iter()
                    .map(|query| {
                        query
                            .iter()
                            .zip(key)
                            .map(|(q, k)| (q ^ k).count_ones())
                            .sum::<u32>()
                    })
                    .min()
                    .unwrap_or(dim as u32);
                let agreement = dim as i32 - 2 * distance as i32;
                let score =
                    reference::ops::add(agreement as f32, if self.recent.contains(&block) { lambda } else { 0.0 });
                (block, score)
            })
            .collect();
        scores.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut selected: Vec<_> = scores[..k].iter().map(|&(block, _)| block).collect();
        selected.sort_unstable();
        selected
    }

    pub fn record(&mut self, selected: &[usize], blocks: usize) {
        if selected.is_empty() {
            return;
        }
        let hits = selected.iter().filter(|block| self.recent.contains(block)).count();
        self.pi = fma(0.125, sub(div(hits as f32, selected.len() as f32), self.pi), self.pi);
        let limit = selected.len().saturating_mul(2).min(blocks).min(MAX_RECENT_BLOCKS);
        // Simultaneously selected blocks have the same age. Keep the lower IDs on overflow.
        let selected = &selected[..selected.len().min(limit)];
        self.recent.retain(|block| selected.binary_search(block).is_err());
        self.recent.drain(..self.recent.len().saturating_sub(limit - selected.len()));
        self.recent.extend(selected);
    }

    pub fn read(packed: &[u32]) -> Self {
        let (len, pi) = (packed[0] as usize, f32::from_bits(packed[1]));
        Self {
            recent: packed[2..2 + len.min(MAX_RECENT_BLOCKS)]
                .iter()
                .map(|&id| id as usize)
                .collect(),
            pi,
        }
    }

    pub fn write(&self, packed: &mut [u32]) {
        packed[0] = self.recent.len() as u32;
        packed[1] = self.pi.to_bits();
        for (dst, &id) in packed[2..].iter_mut().zip(&self.recent) {
            *dst = id as u32;
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.recent.capacity() * size_of::<usize>()
    }

    pub(super) fn lambda(&self, dim: usize) -> f32 {
        mul(dim as f32, mul(0.25, sub(1.0, self.pi)))
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        self.recent.contains(&block)
    }
}
