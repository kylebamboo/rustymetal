//! F32 population moments. The forest indexes whole sealed blocks.

use reference::ops::{add, div, fma, mul, sub};
use reference::tq4::SEAL_ROWS;
use std::mem::size_of;

#[derive(Clone, Debug)]
pub(in crate::kvcache::tq4) struct Moments {
    pub mass: usize,
    pub position: f32,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub key_m2: Vec<f32>,
}

impl Moments {
    pub fn empty(dim: usize) -> Self {
        Self { mass: 0, position: 0.0, key: vec![0.0; dim], value: vec![0.0; dim], key_m2: vec![0.0; dim] }
    }

    pub fn push(&mut self, position: f32, key: &[f32], value: &[f32]) {
        let weight = div(1.0, (self.mass + 1) as f32);
        self.position = fma(weight, sub(position, self.position), self.position);
        for (c, (&k, &v)) in key.iter().zip(value).enumerate() {
            let delta = sub(k, self.key[c]);
            self.key[c] = fma(weight, delta, self.key[c]);
            self.key_m2[c] = fma(delta, sub(k, self.key[c]), self.key_m2[c]);
            self.value[c] = fma(weight, sub(v, self.value[c]), self.value[c]);
        }
        self.mass += 1;
    }

    pub fn merge(&mut self, rhs: &Self) {
        if rhs.mass == 0 {
            return;
        }
        if self.mass == 0 {
            self.clone_from(rhs);
            return;
        }
        let weight = div(rhs.mass as f32, (self.mass + rhs.mass) as f32);
        let cross = mul(self.mass as f32, weight);
        self.position = fma(weight, sub(rhs.position, self.position), self.position);
        for c in 0..self.key.len() {
            let delta = sub(rhs.key[c], self.key[c]);
            self.key[c] = fma(weight, delta, self.key[c]);
            self.key_m2[c] = fma(cross, mul(delta, delta), add(self.key_m2[c], rhs.key_m2[c]));
            self.value[c] = fma(weight, sub(rhs.value[c], self.value[c]), self.value[c]);
        }
        self.mass += rhs.mass;
    }

    // The caller supplies the moments of a subset of this population.
    pub fn remainder(&self, removed: &Self) -> Option<Self> {
        if removed.mass >= self.mass {
            return None;
        }
        if removed.mass == 0 {
            return Some(self.clone());
        }
        let mut rest = self.clone();
        rest.mass -= removed.mass;
        let weight = div(removed.mass as f32, rest.mass as f32);
        let cross = mul(self.mass as f32, weight);
        rest.position = fma(weight, sub(self.position, removed.position), self.position);
        for c in 0..self.key.len() {
            let delta = sub(self.key[c], removed.key[c]);
            rest.key[c] = fma(weight, delta, self.key[c]);
            rest.key_m2[c] = fma(-cross, mul(delta, delta), sub(self.key_m2[c], removed.key_m2[c])).max(0.0);
            rest.value[c] = fma(weight, sub(self.value[c], removed.value[c]), self.value[c]);
        }
        Some(rest)
    }

    fn heap_bytes(&self) -> usize {
        (self.key.capacity() + self.value.capacity() + self.key_m2.capacity()) * size_of::<f32>()
    }
}

pub(in crate::kvcache::tq4) struct DyadicSummaryNode {
    pub start: usize,
    pub blocks: usize,
    pub heads: Vec<Moments>,
}

impl DyadicSummaryNode {
    pub fn push_block(forest: &mut Vec<Self>, block: usize, heads: Vec<Moments>) {
        debug_assert!(heads.iter().all(|m| m.mass == SEAL_ROWS));
        let mut node = Self { start: block, blocks: 1, heads };
        while forest.last().is_some_and(|prev| prev.blocks == node.blocks) {
            let Some(mut prev) = forest.pop() else { break };
            debug_assert_eq!(prev.start + prev.blocks, node.start);
            for (left, right) in prev.heads.iter_mut().zip(node.heads) {
                left.merge(&right);
            }
            prev.blocks *= 2;
            node = prev;
        }
        forest.push(node);
    }

    pub fn heap_bytes(&self) -> usize {
        self.heads.capacity() * size_of::<Moments>() + self.heads.iter().map(Moments::heap_bytes).sum::<usize>()
    }
}
