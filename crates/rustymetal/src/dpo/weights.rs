//! Completion-order weights and the packed rows consumed by the Exact objective.

use super::{PreferenceBatch, PreferencePair};
use crate::lora::Batch;
use crate::sha256::Sha256;
use crate::{Error, Result};

fn invalid_weights(pair: usize, side: &str) -> Error {
    Error::InvalidArgument(format!("dpo-train: invalid token weights for pair {pair}, {side}"))
}

#[derive(Clone, Debug, PartialEq)]
struct CompletionWeights {
    canonical: Vec<f32>,
    active: Vec<f32>,
    mass: f32,
}

impl CompletionWeights {
    fn new(
        len: usize,
        mut input: Vec<f32>,
        ignore: &[bool],
        pair: usize,
        side: &str,
    ) -> Result<Self> {
        let invalid = || invalid_weights(pair, side);
        if input.len() != len || (!ignore.is_empty() && ignore.len() != len) {
            return Err(invalid());
        }
        let mut active = Vec::new();
        for (pos, weight) in input.iter_mut().enumerate() {
            let a = reference::fp::flush(*weight);
            if !a.is_finite() || a < 0.0 {
                return Err(invalid());
            }
            *weight = if a == 0.0 || ignore.get(pos) == Some(&true) {
                0.0
            } else {
                a
            };
            if *weight > 0.0 {
                active.push(*weight);
            }
        }
        let mass = reference::reduce::sum_row_f32(&active);
        if !mass.is_finite() || mass <= 0.0 {
            return Err(invalid());
        }
        Ok(Self {
            canonical: input,
            active,
            mass,
        })
    }

    fn mask(&self, prompt: usize) -> Vec<bool> {
        std::iter::repeat_n(false, prompt)
            .chain(self.canonical.iter().map(|&w| w > 0.0))
            .collect()
    }
}

/// A validated pair with immutable completion weights and its 1-based dataset ordinal.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedPreferencePair {
    pair: PreferencePair,
    chosen: CompletionWeights,
    rejected: CompletionWeights,
    ordinal: usize,
}

impl WeightedPreferencePair {
    pub fn new(
        pair: PreferencePair,
        chosen: Vec<f32>,
        rejected: Vec<f32>,
        ordinal: usize,
    ) -> Result<Self> {
        Self::with_ignored(pair, [chosen, rejected], [&[], &[]], ordinal)
    }

    /// Explicit completion ignore masks remove labels while preserving the causal token input.
    pub fn with_ignored(
        pair: PreferencePair,
        [chosen, rejected]: [Vec<f32>; 2],
        ignore: [&[bool]; 2],
        ordinal: usize,
    ) -> Result<Self> {
        let pair = PreferencePair::new(pair.prompt_len, pair.chosen_tokens, pair.rejected_tokens)?;
        let chosen = CompletionWeights::new(
            pair.chosen_tokens.len() - pair.prompt_len,
            chosen,
            ignore[0],
            ordinal,
            "chosen",
        )?;
        let rejected = CompletionWeights::new(
            pair.rejected_tokens.len() - pair.prompt_len,
            rejected,
            ignore[1],
            ordinal,
            "rejected",
        )?;
        Ok(Self {
            pair,
            chosen,
            rejected,
            ordinal,
        })
    }

    /// Validate only consumed completion labels against the effective output head width.
    pub fn validate_target_vocab(&self, vocab: usize) -> Result<()> {
        let prompt = self.pair.prompt_len;
        for (side, tokens, weights) in [
            ("chosen", &self.pair.chosen_tokens, &self.chosen),
            ("rejected", &self.pair.rejected_tokens, &self.rejected),
        ] {
            if tokens[prompt..].iter().zip(&weights.canonical)
                .any(|(&id, &a)| a > 0.0 && id as usize >= vocab)
            {
                return Err(invalid_weights(self.ordinal, side));
            }
        }
        Ok(())
    }

    pub fn pair(&self) -> &PreferencePair {
        &self.pair
    }
}

/// Hash the original dataset order and completion positions, including excluded +0 entries.
pub fn weights_sha256(pairs: &[WeightedPreferencePair]) -> String {
    let mut hash = Sha256::new();
    hash.update_len_prefixed(b"preference-completion-weights-v1");
    hash.update_u64_le(pairs.len() as u64);
    for pair in pairs {
        for side in [&pair.chosen, &pair.rejected] {
            hash.update_u64_le(side.canonical.len() as u64);
            for &weight in &side.canonical {
                hash.update_u32_le(weight.to_bits());
            }
        }
    }
    hash.finalize_hex()
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct WeightedSegment {
    pub(super) weights: Vec<f32>,
    pub(super) mass: f32,
    pub(super) ordinal: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct WeightedRows {
    pub(super) chosen: Vec<WeightedSegment>,
    pub(super) rejected: Vec<WeightedSegment>,
}

impl PreferenceBatch {
    pub fn new_weighted(pairs: Vec<WeightedPreferencePair>, pad_id: u32) -> Result<Self> {
        let mut chosen_seqs = Vec::with_capacity(pairs.len());
        let mut rejected_seqs = Vec::with_capacity(pairs.len());
        let mut chosen = Vec::with_capacity(pairs.len());
        let mut rejected = Vec::with_capacity(pairs.len());
        let singleton_prompt_len = (pairs.len() == 1).then(|| pairs[0].pair.prompt_len);
        let mut prompt_lens = Vec::with_capacity(pairs.len());
        for p in pairs {
            let prompt = p.pair.prompt_len;
            prompt_lens.push(prompt);
            chosen_seqs.push((p.pair.chosen_tokens, p.chosen.mask(prompt)));
            rejected_seqs.push((p.pair.rejected_tokens, p.rejected.mask(prompt)));
            chosen.push(WeightedSegment {
                weights: p.chosen.active,
                mass: p.chosen.mass,
                ordinal: p.ordinal,
            });
            rejected.push(WeightedSegment {
                weights: p.rejected.active,
                mass: p.rejected.mass,
                ordinal: p.ordinal,
            });
        }
        Ok(Self {
            chosen: Batch::new(chosen_seqs, pad_id)?,
            rejected: Batch::new(rejected_seqs, pad_id)?,
            chosen_counts: chosen.iter().map(|s| s.weights.len()).collect(),
            rejected_counts: rejected.iter().map(|s| s.weights.len()).collect(),
            singleton_prompt_len,
            prompt_lens,
            weighted: Some(WeightedRows { chosen, rejected }),
        })
    }

    pub(super) fn with_unit_probe_weights(mut self) -> Self {
        let segments = |counts: &[usize]| {
            counts
                .iter()
                .enumerate()
                .map(|(i, &n)| WeightedSegment {
                    weights: vec![1.0; n],
                    mass: n as f32,
                    ordinal: i + 1,
                })
                .collect()
        };
        self.weighted = Some(WeightedRows {
            chosen: segments(&self.chosen_counts),
            rejected: segments(&self.rejected_counts),
        });
        self
    }
}
